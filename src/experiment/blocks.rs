//! Blocks under the runner: the journal's view of each (arm, block) key, the write path, adoption after a crash,
//! set-aside, the resume matrix and the measuring loop. A block reaches `RUN/blocks/` only after its `block_started`,
//! as a temp in `RUN/tmp/` that is fsynced, renamed and its directory fsynced; nothing else ever lands there, so
//! `verdict --run-dir RUN/blocks` reads exactly the measured keys.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{Value, json};

use super::adapter::{Identity, argv_sha256};
use super::{Attempt, Fail, Measured, Runner, Setup, fail, journal};
use crate::bench::measure::{self, MeasureOptions, MeasureRun};
use crate::bench::plan::Layout;
use crate::bench::receipt::{Receipt, Recipe};
use crate::bench::score::sha256_bytes;
use crate::bench::verdict::Outcome;
use crate::check::{self, Ctx};
use crate::http::{Client, Deadline, round3};
use crate::release::is_digest;
use crate::schema::{Status, TargetProfile};

/// One key as the journal leaves it: its last start (a retry starts again), then measured or set aside.
#[derive(Debug, Clone, Default)]
pub struct Key {
    pub attempt: u64,
    pub boot_id: String,
    pub image_digest: String,
    /// `block_started`'s time: an adopted file's block cannot have started before it.
    pub started_unix_s: f64,
    /// The file's sha256, once measured.
    pub sha256: Option<String>,
    /// When `block_measured` was journaled, unless the block was adopted.
    pub measured_unix_s: Option<f64>,
    pub set_aside: bool,
}

/// Whether the key is journaled measured.
fn done(keys: &BTreeMap<(String, u64), Key>, k: &(String, u64)) -> bool {
    keys.get(k).is_some_and(|b| b.sha256.is_some())
}

pub fn fold(records: &[Value]) -> BTreeMap<(String, u64), Key> {
    let mut out = BTreeMap::new();
    for r in records {
        let (Some(arm), Some(k)) = (r["arm"].as_str(), r["block"].as_u64()) else { continue };
        let s = |f: &str| r[f].as_str().unwrap_or_default().to_string();
        let key = (arm.to_string(), k);
        match (r["kind"].as_str().unwrap_or_default(), out.get_mut(&key)) {
            ("block_started", _) => {
                let (attempt, started_unix_s) = (r["attempt"].as_u64().unwrap_or(0), r["unix_s"].as_f64());
                let started_unix_s = started_unix_s.unwrap_or(f64::INFINITY);
                let (boot_id, image_digest) = (s("boot_id"), s("image_digest"));
                out.insert(key, Key { attempt, boot_id, image_digest, started_unix_s, ..Default::default() });
            }
            ("block_measured", Some(b)) => {
                let at = r["unix_s"].as_f64().filter(|_| r["adopted"] != true);
                (b.sha256, b.measured_unix_s, b.set_aside) = (Some(s("sha256")), at, false)
            }
            // A block set aside after it was measured (its verify failed) is measured no more.
            ("block_set_aside", Some(b)) => (b.sha256, b.set_aside) = (None, true),
            _ => {}
        }
    }
    out
}

/// The file's sha256 when it is the journaled key's block, else the reason code: it validates, its boot id came as an
/// argument and is the journal's, as are its run, seed, index, arm, key hashes and image; it started no earlier than
/// `block_started`; and every shape has a summary.
fn adoptable(path: &Path, h: &Value, (arm, k): (&str, u64), key: &Key) -> Result<String, &'static str> {
    let bytes = std::fs::read(path).map_err(|_| "unreadable")?;
    let r: Receipt = serde_json::from_slice(&bytes).map_err(|_| "invalid")?;
    r.validate().map_err(|_| "invalid")?;
    let b = r.measure.as_ref().ok_or("not_a_block")?;
    let same = |v: &str, f: &str| h[f].as_str() == Some(v);
    if b.run.as_deref() != h["run"].as_str() || !same(&b.seed, "seed") || u64::from(b.block) != k || b.arm != arm {
        return Err("other_block");
    }
    let hashes = [(&b.key.shapes_sha256, "shapes_sha256"), (&b.key.request_sha256, "request_sha256")];
    if !hashes.into_iter().chain([(&b.key.verdict_sha256, "verdict_sha256")]).all(|(v, f)| same(v, f)) {
        return Err("key_mismatch");
    }
    let boot = b.boot.as_ref().is_some_and(|x| x.source == "argument" && x.id == key.boot_id);
    if !boot || b.key.image_digest.as_deref() != Some(key.image_digest.as_str()) {
        return Err("boot_mismatch");
    }
    if b.started_unix_s < key.started_unix_s {
        return Err("started_early");
    }
    if !b.shapes.iter().all(|s| s.summary.is_some()) {
        return Err("unmeasured");
    }
    Ok(sha256_bytes(&bytes))
}

pub(super) fn write_synced(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    std::fs::create_dir_all(path.parent().unwrap_or(Path::new(".")))?;
    let mut f = std::fs::File::create(path)?;
    f.write_all(bytes)?;
    f.sync_all()
}

/// A rename, then both directories fsynced, so the move is as durable as the bytes: a block landed in `RUN/blocks/`,
/// or a file set aside out of it, cannot reappear after a power loss.
fn move_synced(from: &Path, to: &Path) -> std::io::Result<()> {
    let dirs = [to.parent(), from.parent()].map(|d| d.unwrap_or(Path::new(".")).to_path_buf());
    std::fs::create_dir_all(&dirs[0])?;
    std::fs::rename(from, to)?;
    dirs.iter().try_for_each(|d| std::fs::File::open(d)?.sync_all())
}

/// The measure task's outcome: a panic inside the library is a failure like an error, never an unwind past the
/// restore.
fn joined<T>(r: Result<anyhow::Result<T>, tokio::task::JoinError>) -> Result<T, (&'static str, String)> {
    match r {
        Ok(Ok(t)) => Ok(t),
        Ok(Err(e)) => Err(("measure_error", format!("{e:#}"))),
        Err(e) if e.is_panic() => Err(("measure_panicked", e.to_string())),
        Err(e) => Err(("measure_error", e.to_string())),
    }
}

/// One block measured in-process against the arm's listener, as `measure --run-dir RUN/blocks` would, with the
/// adapter's boot id (so `boot.source` is `argument`), its checked image digest and this run's id; never `force`.
/// Owned, so it runs as its own task.
async fn measure_block(
    profile: TargetProfile,
    opts: MeasureOptions,
    ready: Value,
    budget_s: f64,
) -> anyhow::Result<MeasureRun> {
    let field = |f: &str| ready[f].as_str().unwrap_or_default();
    let digest = Some(field("image_digest")).filter(|d| is_digest(d));
    let digest = digest.ok_or_else(|| anyhow::anyhow!("{}: no sha256:<64 hex> image digest journaled", opts.arm))?;
    let deadline = Deadline::after(budget_s.max(1.0));
    let client = Client::new(
        field("base_url"),
        field("model"),
        ready["api_key_env"].as_str(),
        profile.read_timeout_s,
        deadline,
    )?;
    let d = check::discover(&client, Some(field("model"))).await?;
    let recipe = Recipe {
        name: d.model.clone(),
        image_digest: Some(digest.into()),
        variant: profile.variant.clone(),
        ..Default::default()
    };
    let ctx = Ctx::new(client.with_model(&d.model), profile, false, d.max_model_len);
    let opts = MeasureOptions { recipe, boot_id: Some(field("boot_id").into()), ..opts };
    let r = measure::run(&ctx, &opts).await?;
    r.receipt.validate().map_err(anyhow::Error::msg)?;
    Ok(r)
}

/// The block's place in the comparison: `measure --run-dir RUN/blocks --run RUN --seed --block --arm --class`.
fn options(s: &Setup, dir: &Path, run: &str, (arm, k): (&str, u64)) -> anyhow::Result<MeasureOptions> {
    Ok(MeasureOptions {
        seed: s.plan.inputs.seed.clone(),
        block: u32::try_from(k)?,
        arm: arm.into(),
        class: s.plan.blocks.class.unwrap_or_default(),
        run_dir: Some(dir.join("blocks")),
        run: Some(run.into()),
        ..Default::default()
    })
}

impl Runner {
    fn block_path(&self, sub: &str, arm: &str, k: u64) -> PathBuf {
        self.dir.join(sub).join(format!("{arm}-b{k}.json"))
    }

    /// Sets a key aside with its reason code: its file, if any, moves to `RUN/set-aside/`, out of measure's and
    /// verdict's reach. A move that fails is an error and is not journaled as done: the run stops rather than go on
    /// with a rejected file where they read.
    fn aside(&mut self, attempt: u64, arm: &str, k: u64, file: Option<&Path>, reason: &str) -> Result<(), String> {
        let name = format!("{arm}-b{k}.{}.json", self.j.records.len());
        if let Some(f) = file {
            let moved = move_synced(f, &self.dir.join("set-aside").join(&name));
            moved.map_err(|e| format!("{}: cannot set it aside ({reason}): {e}", f.display()))?;
        }
        say!("block {arm} b{k}: set aside ({reason})");
        let file = file.map(|_| format!("set-aside/{name}"));
        let rec = json!({"attempt": attempt, "arm": arm, "block": k, "reason": reason, "file": file});
        self.note("block_set_aside", rec);
        Ok(())
    }

    /// Sets the key aside and stops with `f`, or with `set_aside_failed` when its file cannot be moved.
    fn aside_then(&mut self, a: &Attempt, (arm, k): (&str, u64), file: Option<&Path>, reason: &str, f: Fail) -> Fail {
        match self.aside(a.n, arm, k, file, reason) {
            Ok(()) => f,
            Err(e) => fail("measure", "set_aside_failed", e),
        }
    }

    /// Reconcile step 1, before the host: a measured key's file must still hash as journaled (else refused); a key
    /// only started adopts its file from `blocks/` or `tmp/` once ([`adoptable`]), and anything else is set aside.
    pub(super) fn reconcile_blocks(&mut self) -> Result<(), String> {
        let h = self.j.header().clone();
        for ((arm, k), key) in fold(&self.j.records) {
            let (landed, tmp) = (self.block_path("blocks", &arm, k), self.block_path("tmp", &arm, k));
            if let Some(sha) = &key.sha256 {
                match std::fs::read(&landed).map(|b| sha256_bytes(&b)) {
                    Ok(got) if got == *sha => continue,
                    Ok(got) => return Err(format!("blocks/{arm}-b{k}.json: sha256 {got}, journaled {sha}")),
                    Err(e) => return Err(format!("blocks/{arm}-b{k}.json, journaled measured: {e}")),
                }
            }
            if key.set_aside {
                // A move out of `blocks/` lost to a power loss: the key stays aside.
                if landed.exists() {
                    self.aside(key.attempt, &arm, k, Some(&landed), "stray")?;
                }
                continue;
            }
            let (mut adopted, mut seen) = (false, false);
            for path in [&landed, &tmp].into_iter().filter(|p| p.exists()) {
                seen = true;
                match adoptable(path, &h, (&arm, k), &key) {
                    Ok(sha) if !adopted => {
                        if *path == tmp {
                            move_synced(&tmp, &landed).map_err(|e| format!("adopting {}: {e}", tmp.display()))?;
                        }
                        say!("block {arm} b{k}: adopted");
                        let rec =
                            json!({"attempt": key.attempt, "arm": arm, "block": k, "sha256": sha, "adopted": true});
                        self.note("block_measured", rec);
                        adopted = true;
                    }
                    Ok(_) => self.aside(key.attempt, &arm, k, Some(path), "duplicate")?,
                    Err(reason) => self.aside(key.attempt, &arm, k, Some(path), reason)?,
                }
            }
            if !seen {
                self.aside(key.attempt, &arm, k, None, "not_written")?;
            }
        }
        Ok(())
    }

    /// The schedule's keys not yet measured.
    pub(super) fn pending(&self, s: &Setup) -> usize {
        let keys = fold(&self.j.records);
        s.schedule.iter().filter(|k| !done(&keys, k)).count()
    }

    /// Both arms' block `k` measured: a pair verdict can read.
    fn paired_at(&self, s: &Setup, k: u64) -> bool {
        let (keys, i) = (fold(&self.j.records), &s.plan.inputs);
        [&i.base, &i.candidate].iter().all(|arm| done(&keys, &((*arm).clone(), k)))
    }

    pub(super) fn paired(&self, s: &Setup) -> bool {
        (0..s.pairs as u64).any(|k| self.paired_at(s, k))
    }

    /// An arm that has blocks must still have the image digest, argv and model of the boot they were measured on.
    pub(super) fn stale(&self, arm: &str, want: &Identity) -> Result<(), Fail> {
        let keys = fold(&self.j.records);
        let Some((_, b)) = keys.iter().find(|((x, _), b)| x == arm && b.sha256.is_some()) else { return Ok(()) };
        let had = journal::ready(&self.j.records, b.attempt, Some(arm)).cloned().unwrap_or_default();
        let now = [("image_digest", want.image_digest.clone()), ("argv_sha256", argv_sha256(&want.argv))];
        let now = now.into_iter().chain([("model", want.model.clone())]);
        match now.into_iter().find(|(f, v)| had[*f].as_str() != Some(v.as_str())) {
            Some((field, new)) => {
                let detail = format!("{arm} {field}: its blocks have {}, a boot now gives {new:?}", had[field]);
                Err(fail("dry_run", "stale_arm", detail))
            }
            None => Ok(()),
        }
    }

    /// Before a key, once a look exists: a PASS, FAIL or VOID ends the measurement; under MORE the key must be
    /// verdict's next, and on one boot a new pair starts only when the budget past `pairs_low` and the hold cover the
    /// largest pair seen (a cost neither the run nor the plan knows never extends the run past `pairs_low`).
    fn before(&mut self, a: &Attempt, s: &Setup, (arm, k): (&str, u64)) -> Result<Option<Measured>, Fail> {
        let Some(v) = &self.look else { return Ok(None) };
        if v.outcome != Outcome::More {
            return Ok(Some(Measured::Complete));
        }
        if !v.next.as_ref().is_some_and(|n| n.block as u64 == k && n.arms.iter().any(|x| x == arm)) {
            let detail = format!("verdict's next is {:?}, the schedule's {arm} b{k}", v.next);
            return Err(fail("verdict", "next_mismatch", detail));
        }
        let i = &s.plan.inputs;
        let other = if arm == i.base { &i.candidate } else { &i.base };
        if i.boot_layout != Layout::SameBoot || done(&fold(&self.j.records), &(other.clone(), k)) {
            return Ok(None);
        }
        let (cost, restore) = (self.pair_cost(s), s.plan.cost("restore").unwrap_or(0.0));
        let (spent, budget, left) = (self.spent(a), i.budget_minutes * 60.0, self.remaining(s.hold_s));
        let stop = match cost {
            c if k as usize >= s.plan.estimate.pairs_low && !c.is_some_and(|c| spent + c + restore <= budget) => {
                Some(Measured::Budget)
            }
            Some(c) if left < c + restore => Some(Measured::Hold),
            _ => None,
        };
        let rec = json!({"attempt": a.n, "block": k, "pair_s": cost, "restore_s": restore, "spent_s": round3(spent),
            "budget_s": budget, "left_s": round3(left), "stop": stop.and_then(|m| m.label().1)});
        self.note("pair_checked", rec);
        Ok(stop)
    }

    /// The resume matrix, from the journal alone: a boot never comes back, so the blocks of any attempt but `live` (the
    /// one reconcile continued) are stranded, except, one boot per arm, a complete base arm while the candidate has
    /// none. Err: this run cannot be completed (`next: new_run`).
    pub(super) fn stranded(&self, s: &Setup, live: Option<u64>) -> Result<(), String> {
        let keys = fold(&self.j.records);
        let measured = |k: &(String, u64)| done(&keys, k);
        let old: Vec<_> = keys.iter().filter(|(_, b)| b.sha256.is_some() && Some(b.attempt) != live).collect();
        let base = &s.plan.inputs.base;
        let base_done = s.schedule.iter().filter(|(a, _)| a == base).all(measured);
        let kept = |((a, k), _): &(&(String, u64), &Key)| a == base && s.schedule.contains(&(a.clone(), *k));
        let one_boot = s.plan.inputs.boot_layout == Layout::OneBootPerArm;
        match old.first() {
            None => Ok(()),
            _ if s.schedule.iter().all(measured) || (one_boot && base_done && old.iter().all(kept)) => Ok(()),
            Some(((arm, k), b)) => Err(format!(
                "block {arm} b{k} was measured on boot {} of attempt {}, which is gone: start a new run",
                b.boot_id, b.attempt
            )),
        }
    }

    /// `--pairs N`: before the lease is acquired, every arm's dry run against the boot its blocks were measured on
    /// (stale: refused) and through preflight; then each key not yet measured, on its verified arm, inside the hold,
    /// with a look after each block that completes a pair ([`Runner::before`] acts on it). An unmeasured block is
    /// retried at once, before the pair's other arm; unmeasured again, the run stops.
    pub(super) async fn measure_all(&mut self, a: &Attempt, s: &Setup) -> Result<Measured, Fail> {
        let promised = self.dry_runs(a, s).await?;
        let keys = fold(&self.j.records);
        for (arm, want) in &promised {
            self.stale(arm, want)?;
            let argv = serde_json::to_string(&want.argv).unwrap_or_default();
            let rows = crate::preflight::run_preflight_text_with(&argv, &s.profile, None, None);
            let failed: Vec<_> = rows.iter().filter(|f| f.status == Status::Fail).collect();
            say!("preflight {arm}: {} rows, {} fail", rows.len(), failed.len());
            self.note(
                "preflight_checked",
                json!({"attempt": a.n, "arm": arm, "rows": rows.len(), "fail": failed.len()}),
            );
            if !failed.is_empty() {
                for f in &failed {
                    tell!("FAIL [{}] {}: {}", f.id, f.location, f.detail);
                }
                return Err(fail("preflight", "preflight_fail", format!("{arm}: preflight FAIL on its dry-run argv")));
            }
        }
        // measure's own refusal (a stray file in blocks/, blocks it cannot compare) costs no lease either.
        if let Some((arm, k)) = s.schedule.iter().find(|k| !done(&keys, k)) {
            let checked = options(s, &self.dir, &self.run, (arm, *k)).and_then(|o| measure::precheck(&s.profile, &o));
            checked.map_err(|e| fail("precheck", "precheck_refused", format!("{e:#}")))?;
        }
        // A continued attempt looks at the pairs it already has before its next block.
        if self.look.is_none() && self.paired(s) {
            self.look(s)?;
        }
        for (arm, k) in &s.schedule {
            let mut retried = false;
            loop {
                let keys = fold(&self.j.records);
                if done(&keys, &(arm.clone(), *k)) {
                    break;
                }
                if let Some(stop) = self.before(a, s, (arm, *k))? {
                    return Ok(stop);
                }
                if self.serving.as_ref().is_none_or(|r| r["arm"] != arm.as_str()) {
                    // One boot per arm: an arm whose blocks are on another boot never boots again.
                    if s.plan.inputs.boot_layout == Layout::OneBootPerArm
                        && keys.iter().any(|((x, _), b)| x == arm && b.sha256.is_some())
                    {
                        return Err(fail("boot", "stranded", format!("{arm} has blocks on a boot that is gone")));
                    }
                    let want = promised.iter().find(|(x, _)| x == arm).map(|(_, w)| w.clone());
                    self.boot_arm(a, s, arm, &want.ok_or_else(|| fail("boot", "adapter_unknown", "no dry run"))?)
                        .await?;
                }
                if !self.verified {
                    self.verify_arm(a).await?;
                }
                self.gate(a, s, "block", arm, s.plan.cost(&format!("measurement.{arm}")))?;
                if self.block(a, s, arm, *k).await? {
                    // The block ran on its boot only if a verify after it still shows the arm there; that verify also
                    // checks an arm before the run leaves it.
                    if let Err(f) = self.verify_arm(a).await {
                        let landed = self.block_path("blocks", arm, *k);
                        return Err(self.aside_then(a, (arm, *k), Some(&landed), "verify_failed", f));
                    }
                    self.unconfirmed(a, arm);
                    self.requests_failed(a.n, (arm, *k))?;
                    if self.paired_at(s, *k) {
                        self.look(s)?;
                    }
                    break;
                }
                if std::mem::replace(&mut retried, true) {
                    return Err(fail("measure", "unmeasured", format!("{arm} b{k}: unmeasured again on its retry")));
                }
                self.requests_failed(a.n, (arm, *k))?;
            }
        }
        match self.verified {
            true => Ok(Measured::Complete),
            false => self.verify_arm(a).await.map(|()| Measured::Complete),
        }
    }

    /// One block: `block_started` durable first, then `measure` in-process (dropped, and the block set aside, on a
    /// signal), then the write path. Ok(false): a shape went unmeasured and the block is set aside.
    async fn block(&mut self, a: &Attempt, s: &Setup, arm: &str, k: u64) -> Result<bool, Fail> {
        let ready = self.serving.clone().unwrap_or_default();
        // No request outlives the hold left before the restore.
        let budget_s = self.remaining(s.hold_s) - s.plan.cost("restore").unwrap_or(0.0);
        let started = json!({"attempt": a.n, "arm": arm, "block": k, "boot_id": ready["boot_id"],
            "image_digest": ready["image_digest"]});
        let opts =
            options(s, &self.dir, &self.run, (arm, k)).map_err(|e| fail("measure", "measure_error", e.to_string()))?;
        let seq = self.j.records.len() as u64;
        self.note("block_started", started).ok_or_else(|| fail("measure", "journal_unwritable", "block_started"))?;
        self.verified = false;
        let t0 = Instant::now();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let opts = MeasureOptions { failures: Some(tx), ..opts };
        // Its own task: a panic in the library comes back as a JoinError, and the restore still runs.
        let mut task = tokio::spawn(measure_block(s.profile.clone(), opts, ready, budget_s));
        let abort = task.abort_handle();
        // Each failed request is journaled as it comes, and any still queued once the block ends.
        let measured = loop {
            let f = tokio::select! {
                r = &mut task => break joined(r),
                sig = self.sig.recv() => {
                    abort.abort();
                    break Err(("interrupted", format!("{sig} during block {arm} b{k}")));
                }
                Some(f) = rx.recv() => f,
            };
            self.request_failed(a.n, (arm, k), seq, f);
        };
        while let Ok(f) = rx.try_recv() {
            self.request_failed(a.n, (arm, k), seq, f);
        }
        let run = match measured {
            Ok(run) => run,
            Err((kind, detail)) => {
                self.interrupted |= kind == "interrupted";
                return Err(self.aside_then(
                    a,
                    (arm, k),
                    None,
                    kind,
                    fail("measure", kind, format!("{arm} b{k}: {detail}")),
                ));
            }
        };
        let wall = t0.elapsed().as_secs_f64();
        self.observed.entry("block").and_modify(|x| *x = x.max(wall)).or_insert(wall);
        let shapes = &run.block().shapes;
        let unmeasured = shapes.iter().any(|m| m.summary.is_none() || m.unmeasured.is_some());
        let void: Vec<&str> = shapes.iter().filter(|m| m.void.is_some()).map(|m| m.shape.id.as_str()).collect();
        let (tmp, landed) = (self.block_path("tmp", arm, k), self.block_path("blocks", arm, k));
        let bytes = serde_json::to_vec_pretty(&run.receipt).map_err(std::io::Error::from);
        let written = bytes.and_then(|b| write_synced(&tmp, &b).map(|()| b));
        if unmeasured && written.is_ok() {
            // An unmeasured block never lands in `blocks/`.
            self.aside(a.n, arm, k, Some(&tmp), "unmeasured").map_err(|e| fail("measure", "set_aside_failed", e))?;
            return Ok(false);
        }
        let bytes = match written.and_then(|b| move_synced(&tmp, &landed).map(|()| b)) {
            Ok(b) => b,
            Err(e) => {
                let file = [&landed, &tmp].into_iter().find(|p| p.exists()).cloned();
                let f = fail("measure", "block_unwritable", format!("{arm} b{k}: {e}"));
                return Err(self.aside_then(a, (arm, k), file.as_deref(), "unwritable", f));
            }
        };
        say!("block {arm} b{k}: measured in {wall:.1} s{}", if void.is_empty() { "" } else { ", void shape kept" });
        let rec = json!({"attempt": a.n, "arm": arm, "block": k, "sha256": sha256_bytes(&bytes), "adopted": false,
            "wall_s": round3(wall), "void": void});
        self.note("block_measured", rec);
        Ok(true)
    }

    /// A failed measure request of block `started` (its `block_started` seq): whole in the private journal, its reply
    /// text included; on stdout its enums only.
    fn request_failed(&mut self, n: u64, (arm, k): (&str, u64), started: u64, mut f: Value) {
        say!(
            "block {arm} b{k}: request failed {}",
            json!([f["phase"], f["error_kind"], f["status"], f["error_category"]])
        );
        (f["attempt"], f["arm"], f["block"], f["started"]) = (n.into(), arm.into(), k.into(), started.into());
        self.note("request_failed", f);
    }

    /// A second block (any start, a retry's included) with a failed request in attempt `n` stops the run: incomplete,
    /// exit 4. An earlier invocation's attempts never count.
    fn requests_failed(&self, n: u64, (arm, k): (&str, u64)) -> Result<(), Fail> {
        let failed = self.j.records.iter().filter(|r| r["kind"] == "request_failed" && r["attempt"] == n);
        let blocks: std::collections::BTreeSet<u64> = failed.filter_map(|r| r["started"].as_u64()).collect();
        match blocks.len() {
            ..2 => Ok(()),
            n => Err(fail("measure", "requests_failed", format!("{arm} b{k}: {n} blocks with a failed request"))),
        }
    }
}

#[cfg(test)]
mod tests {
    async fn panics() -> anyhow::Result<()> {
        panic!("inside measure")
    }

    #[tokio::test]
    async fn a_panic_in_the_measure_task_is_a_failure_not_an_unwind() {
        let (kind, detail) = super::joined(tokio::spawn(panics()).await).unwrap_err();
        assert_eq!(kind, "measure_panicked");
        assert!(detail.contains("panicked"), "{detail}");
        let (kind, _) = super::joined::<()>(Ok(Err(anyhow::anyhow!("refused")))).unwrap_err();
        assert_eq!(kind, "measure_error");
    }
}
