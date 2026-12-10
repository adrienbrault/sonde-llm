//! `sonde-llm experiment`: a saved plan run against a host through its adapter, resumably. This slice holds the
//! adapter protocol, the attempt journal, the host half of reconcile, the conformance run (`--pairs 0`: lease, boot
//! each arm, verify, restore, check the route, zero requests) and `status`. The runner sequences and journals; it
//! computes no statistic, verdict or score of its own. Stdout carries labels, enums, numbers and journal seqs only;
//! adapter free text stays in the private journal, `RUN/adapter/` and stderr.

/// Prints that never panic: a closed pipe (EPIPE) or a hung-up terminal (EIO) must never stop a restore. `say!`
/// writes stdout (labels, enums, numbers, seqs), `tell!` stderr (free text).
macro_rules! say {
    ($($t:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stdout().lock(), $($t)*);
    }};
}

macro_rules! tell {
    ($($t:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr().lock(), $($t)*);
    }};
}

pub mod adapter;
pub mod journal;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{Value, json};

use adapter::{ADAPTER_SCHEMA, Adapter, BootRequest, Holder, Interrupts, LeaseState, Reply, RestoreStatus};
use adapter::{Request, ServingKind, Unknown, Verb, argv_sha256};
use journal::{Attempt, JOURNAL_SCHEMA, Journal, State};

use crate::bench::plan::{Layout, PLAN_SCHEMA};
use crate::bench::receipt::{ChangeClass, valid_variant};
use crate::bench::score::sha256_bytes;
use crate::http::round3;
use crate::schema::TOOL_BUILD;

/// Exit codes: the first matching row of the design's table that this slice reaches.
pub const EXIT_OK: i32 = 0;
pub const EXIT_REFUSED: i32 = 2;
pub const EXIT_INCOMPLETE: i32 = 4;
pub const EXIT_OUTSTANDING: i32 = 5;
/// The default hold's margin over the conformance run's own priced steps.
const HOLD_MARGIN: f64 = 1.25;
/// No timeout beyond 30 days: a larger one is a typo, and would overflow a timer.
const MAX_TIMEOUT_S: f64 = 2_592_000.0;
#[derive(Debug, Clone, Copy)]
pub struct Timeouts {
    pub acquire_s: f64,
    pub boot_s: f64,
    pub verify_s: f64,
    pub restore_s: f64,
}

pub struct RunArgs {
    pub plan: PathBuf,
    pub profile: PathBuf,
    pub workload: PathBuf,
    pub adapter: PathBuf,
    pub run_dir: PathBuf,
    pub pairs: Option<usize>,
    pub hold_s: Option<f64>,
    pub timeouts: Timeouts,
}

/// The plan fields the runner reads; never `decision.objective_best`.
#[derive(Deserialize)]
struct PlanView {
    schema: String,
    tool_build: String,
    inputs: EchoView,
    decision: DecisionView,
    blocks: BlocksView,
    estimate: EstimateView,
}

#[derive(Deserialize)]
struct EchoView {
    profile_sha256: String,
    workload_sha256: String,
    shapes_sha256: String,
    request_sha256: String,
    verdict_sha256: String,
    base: String,
    candidate: String,
    boot_layout: Layout,
    seed: String,
}

#[derive(Deserialize)]
struct DecisionView {
    readiness: String,
}

#[derive(Deserialize)]
struct BlocksView {
    class: Option<ChangeClass>,
    order: Vec<Value>,
}

#[derive(Deserialize)]
struct EstimateView {
    components: Vec<ComponentView>,
}

#[derive(Deserialize)]
struct ComponentView {
    name: String,
    seconds: Option<f64>,
    /// `measured`, `declared`, `lower_bound` or `unknown`.
    label: String,
}

impl PlanView {
    fn cost(&self, name: &str) -> Option<f64> {
        self.estimate.components.iter().find(|c| c.name == name).and_then(|c| c.seconds)
    }

    /// The cost of the candidate's step after the base boot: a runtime switch on one boot, else its own boot.
    fn second_step(&self) -> String {
        match self.inputs.boot_layout {
            Layout::SameBoot => "switch".into(),
            Layout::OneBootPerArm => format!("boot.{}", self.inputs.candidate),
        }
    }

    /// The conformance run's default hold: both boots (or a boot and a switch), two verifies at their timeout and
    /// the restore, +25 %; none unless each is priced and none is a lower bound.
    fn conformance_hold(&self, verify_s: f64) -> Option<f64> {
        let priced = |name: &str| {
            let c = self.estimate.components.iter().find(|c| c.name == name)?;
            c.seconds.filter(|_| c.label != "lower_bound")
        };
        let steps = priced(&format!("boot.{}", self.inputs.base))? + priced(&self.second_step())? + priced("restore")?;
        Some(((steps + 2.0 * verify_s) * HOLD_MARGIN).ceil())
    }
}

struct Setup {
    plan: PlanView,
    plan_bytes: Vec<u8>,
    header: Value,
    hold_s: f64,
    /// `flag` or `plan`.
    hold_from: &'static str,
}

/// The run id (RUN's name), the adapter and the timeouts: all a reconcile needs.
fn target(a: &RunArgs) -> Result<String, String> {
    let name = a.run_dir.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    if !valid_variant(name) {
        return Err(format!("--run-dir {}: its name is the run id, letters, digits, `.`, `_`, `+` or `-`", name));
    }
    if !a.adapter.is_file() {
        return Err(format!("--adapter {}: no such file", a.adapter.display()));
    }
    let t = a.timeouts;
    if ![t.acquire_s, t.boot_s, t.verify_s, t.restore_s].iter().all(|s| *s > 0.0 && *s <= MAX_TIMEOUT_S) {
        return Err(format!("every timeout is seconds in (0, {MAX_TIMEOUT_S}]"));
    }
    Ok(name.to_string())
}

/// The inputs, their pins and the hold; any refusal here comes before a lease.
fn setup(a: &RunArgs, run: &str) -> Result<Setup, String> {
    let read = |p: &Path| std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()));
    let (plan_bytes, profile, workload) = (read(&a.plan)?, read(&a.profile)?, read(&a.workload)?);
    let plan: PlanView =
        serde_json::from_slice(&plan_bytes).map_err(|e| format!("--plan: not a {PLAN_SCHEMA}: {e}"))?;
    let i = &plan.inputs;
    if plan.schema != PLAN_SCHEMA {
        return Err(format!("--plan: schema {:?}, not {PLAN_SCHEMA}", plan.schema));
    }
    for (what, ours, theirs) in [
        ("--profile", sha256_bytes(&profile), &i.profile_sha256),
        ("--workload", sha256_bytes(&workload), &i.workload_sha256),
    ] {
        if ours != *theirs {
            return Err(format!("{what} sha256 {ours} is not the plan's {theirs}: plan again from these files"));
        }
    }
    if !valid_variant(&i.base) || !valid_variant(&i.candidate) || i.base == i.candidate {
        return Err("the plan's arm labels must differ, in a variant's characters".into());
    }
    match (plan.decision.readiness.as_str(), plan.blocks.class) {
        ("blocked", _) => return Err("the plan is blocked: run its next action first".into()),
        (_, None) => return Err("the plan has no runnable cell (blocks.class is null)".into()),
        (_, Some(ChangeClass::Kernel)) => {
            return Err("class kernel needs a judged KL report: no runner step yet".into());
        }
        _ if plan.blocks.order.is_empty() => return Err("the plan schedules no block (blocks.order is empty)".into()),
        _ => {}
    }
    if a.pairs != Some(0) {
        return Err("this build runs --pairs 0 only, the adapter conformance run; measurement is not here yet".into());
    }
    let (hold_s, hold_from) = match a.hold_s {
        Some(h) if h.is_finite() && h > 0.0 => (h, "flag"),
        Some(h) => return Err(format!("--hold {h}: seconds > 0")),
        None => match plan.conformance_hold(a.timeouts.verify_s) {
            Some(h) => (h, "plan"),
            None => {
                let what = format!("boot.{}, {} and restore", i.base, plan.second_step());
                return Err(format!("the plan does not price {what} (or one is a lower bound): pass --hold SECONDS"));
            }
        },
    };
    let header = json!({
        "schema": JOURNAL_SCHEMA,
        "run": run,
        "profile_sha256": i.profile_sha256,
        "workload_sha256": i.workload_sha256,
        "plan_tool_build": plan.tool_build,
        "tool_build": TOOL_BUILD,
        "seed": i.seed,
        "class": plan.blocks.class,
        "base": i.base,
        "candidate": i.candidate,
        "boot_layout": i.boot_layout,
        "shapes_sha256": i.shapes_sha256,
        "request_sha256": i.request_sha256,
        "verdict_sha256": i.verdict_sha256,
        "adapter_sha256": read(&a.adapter).map(|b| sha256_bytes(&b)).ok(),
        // Last, so a pin mismatch names the field that changed before the plan's whole hash.
        "plan_sha256": sha256_bytes(&plan_bytes),
    });
    Ok(Setup { plan, plan_bytes, header, hold_s, hold_from })
}

/// A pinned header field this invocation changed, named with both values; the adapter's sha256 is provenance only.
fn pins(old: &Value, new: &Value) -> Result<(), String> {
    let mut pinned = new.as_object().into_iter().flatten().filter(|(k, _)| *k != "adapter_sha256");
    match pinned.find(|(k, v)| old[k.as_str()] != **v) {
        Some((k, v)) => {
            Err(format!("the journal pins {k} {} and this invocation has {v}: use a new run directory", old[k]))
        }
        None => Ok(()),
    }
}

/// The attempt's first failure: `phase` and `kind` are enums, `detail` private free text.
#[derive(Debug)]
struct Fail {
    phase: &'static str,
    kind: &'static str,
    detail: String,
}

fn fail(phase: &'static str, kind: &'static str, detail: impl Into<String>) -> Fail {
    Fail { phase, kind, detail: detail.into() }
}

impl Fail {
    /// A refusal (exit 2 once restored), as opposed to an incomplete run (exit 4).
    fn refused(&self) -> bool {
        matches!(self.kind, "argv_mismatch" | "identity_mismatch" | "layout_mismatch" | "wrong_arm")
    }
}

/// A restore's outcome from its reply: `restored` only with the route serving as declared, `deferred` only to a named
/// other holder (no route check: the route is down by design), both only for a lease that held; `not_held` only for
/// one that never did; an expired lease judged from the envelope; a lease still held or queued is never clean.
fn judge(r: &Reply) -> Result<(&'static str, bool), &'static str> {
    let s = &r.serving;
    let route = s.kind == ServingKind::Route
        && s.id.as_deref() == Some(r.route_target.id.as_str())
        && s.image_digest.as_deref() == Some(r.route_target.image_digest.as_str());
    let other = r.holder == Holder::Other && r.holder_name.as_deref().is_some_and(|n| !n.trim().is_empty());
    match (r.state, r.status) {
        (LeaseState::Held | LeaseState::Queued, _) => Err("restore_failed"),
        (LeaseState::Expired, _) if route || other => Ok(("expired", route)),
        (_, Some(RestoreStatus::Restored)) if route && r.held => Ok(("restored", true)),
        (_, Some(RestoreStatus::Deferred)) if other && r.held => Ok(("deferred", false)),
        (LeaseState::None | LeaseState::Released, Some(RestoreStatus::NotHeld)) if !r.held => Ok(("not_held", false)),
        _ => Err("restore_failed"),
    }
}

struct Runner {
    j: Journal,
    _lock: std::fs::File,
    adapter: Adapter,
    sig: Interrupts,
    t: Timeouts,
    /// A journal write failed: nothing after it can be shown clean.
    broken: bool,
    interrupted: bool,
    /// The lease's remaining hold as last reported, and when.
    hold: Option<(f64, Instant)>,
    /// The longest boot and switch seen in this run, acquisition wait excluded.
    observed: BTreeMap<&'static str, f64>,
}

impl Runner {
    fn note(&mut self, kind: &str, fields: Value) -> Option<u64> {
        match self.j.append(kind, fields) {
            Ok(seq) => Some(seq),
            Err(e) => {
                tell!("FAIL: journal write: {e}");
                self.broken = true;
                None
            }
        }
    }

    fn remaining(&self, hold_s: f64) -> f64 {
        self.hold.map_or(hold_s, |(left, at)| left - at.elapsed().as_secs_f64())
    }

    /// One verb: its intent journaled first (a restore runs even when that write fails), the call, the result. An
    /// unknown effect becomes the attempt's failure, which always leads to a restore.
    async fn call(&mut self, a: &Attempt, verb: Verb, mut boot: Option<BootRequest>) -> Result<Reply, Fail> {
        let shield = verb == Verb::Restore;
        let phase = if boot.as_ref().is_some_and(|b| b.dry_run) { "dry_run" } else { verb.as_str() };
        if !shield && let Some(s) = self.sig.pending() {
            self.interrupted = true;
            return Err(fail(phase, "interrupted", format!("{s} before the {phase}")));
        }
        let mut intent = json!({"attempt": a.n});
        if let Some(b) = &boot {
            intent["arm"] = b.arm.clone().into();
            intent["dry_run"] = b.dry_run.into();
        }
        let seq = match self.note(&format!("{}_started", verb.as_str()), intent) {
            Some(s) => s,
            None if shield => self.j.records.len() as u64,
            None => return Err(fail(phase, "journal_unwritable", "the intent record could not be written")),
        };
        let t = self.t;
        let (timeout_s, wait_s) = match (verb, &boot) {
            (Verb::Boot, Some(b)) if !b.dry_run => (t.boot_s, t.boot_s + t.acquire_s),
            (Verb::Restore, _) => (t.restore_s, t.restore_s),
            _ => (t.verify_s, t.verify_s),
        };
        if let Some(b) = boot.as_mut() {
            b.call = seq;
        }
        let req = Request { schema: ADAPTER_SCHEMA, verb, lease: a.lease.clone(), timeout_s, boot };
        let c = self.adapter.call(seq, &req, Duration::from_secs_f64(wait_s), &mut self.sig, shield).await;
        let mut done = json!({"attempt": a.n, "call": seq, "wall_s": round3(c.wall_s)});
        match &c.reply {
            Ok(r) => {
                done["result"] = "reply".into();
                done["reply"] = r.summary();
            }
            Err(u) => {
                done["result"] = "unknown".into();
                done["reason"] = json!(u);
                done["detail"] = c.detail.clone().into();
            }
        }
        self.note(&format!("{}_finished", verb.as_str()), done);
        for s in std::mem::take(&mut self.sig.ignored) {
            // Ignored means the restore is not cut short, never that the stop request is dropped.
            self.interrupted = true;
            self.note("signal_ignored", json!({"attempt": a.n, "signal": s, "call": seq}));
        }
        match c.reply {
            Ok(r) => {
                if let (LeaseState::Held, Some(left)) = (r.state, r.lease_remaining_s) {
                    self.hold = Some((left, Instant::now()));
                }
                Ok(r)
            }
            Err(Unknown::Interrupted) => {
                self.interrupted = true;
                Err(fail(phase, "interrupted", c.detail.unwrap_or_default()))
            }
            Err(_) => Err(fail(phase, "adapter_unknown", c.detail.unwrap_or_default())),
        }
    }

    /// Restores the attempt's lease and journals it closed or outstanding; true when closed clean.
    async fn restore(&mut self, a: &Attempt) -> bool {
        let reply = self.call(a, Verb::Restore, None).await;
        match reply.as_ref().map_err(|_| "restore_unknown").and_then(judge) {
            Ok((outcome, route_verified)) => {
                let holder = reply.ok().and_then(|r| r.holder_name).filter(|_| outcome != "restored");
                if let Some(h) = &holder {
                    tell!("attempt {}: {outcome}, the host passed to {h}", a.n);
                }
                let closed = json!({"attempt": a.n, "outcome": outcome, "route_verified": route_verified,
                    "holder_name": holder});
                self.note("attempt_closed", closed);
                !self.broken
            }
            Err(reason) => {
                self.note("attempt_outstanding", json!({"attempt": a.n, "reason": reason}));
                false
            }
        }
    }

    /// The host half of reconcile, first on every invocation: each attempt the journal leaves open is verified, then
    /// restored. Block reconcile (slice B) goes before this and may continue a `serving` attempt whose arm and boot
    /// verify; this slice keeps no block, so it restores. Returns the attempts still outstanding.
    async fn reconcile(&mut self) -> Result<Vec<Attempt>, String> {
        let open = |a: &Attempt| !matches!(a.state, State::Closed(_));
        for a in journal::attempts(&self.j.records)?.into_iter().filter(open) {
            tell!("reconcile: attempt {} was left {}", a.n, a.state.label());
            if a.failure.is_none() && !matches!(a.state, State::Outstanding(_)) {
                let detail = format!("the runner stopped with the attempt {}", a.state.label());
                self.note(
                    "failure",
                    json!({"attempt": a.n, "phase": "reconcile", "failure": "runner_lost", "detail": detail}),
                );
            }
            let _ = self.call(&a, Verb::Verify, None).await;
            self.restore(&a).await;
        }
        Ok(journal::attempts(&self.j.records)?.into_iter().filter(open).collect())
    }

    /// `--pairs 0`: the pre-run serving as evidence, every arm's dry run, then each arm booted (its identity and argv
    /// byte for byte the dry run's, its boot id as the layout says) and verified; no request to any arm.
    async fn conform(&mut self, a: &Attempt, plan: &PlanView, hold_s: f64) -> Result<(), Fail> {
        let (i, same_boot) = (&plan.inputs, plan.inputs.boot_layout == Layout::SameBoot);
        let acquire_timeout_s = self.t.acquire_s;
        let req = |arm: &str, dry_run| BootRequest { arm: arm.into(), call: 0, dry_run, hold_s, acquire_timeout_s };
        self.call(a, Verb::Verify, None).await?;
        let mut promised = Vec::new();
        for arm in [&i.base, &i.candidate] {
            let r = self.call(a, Verb::Boot, Some(req(arm, true))).await?;
            promised.push(r.identity().ok_or_else(|| fail("dry_run", "adapter_unknown", "no identity"))?);
        }
        let mut last_boot: Option<String> = None;
        for (k, arm) in [&i.base, &i.candidate].into_iter().enumerate() {
            let step = if k > 0 && same_boot { "switch" } else { "boot" };
            let known = plan.cost(&if step == "switch" { "switch".into() } else { format!("boot.{arm}") });
            let (observed, restore) = (self.observed.get(step).copied(), plan.cost("restore"));
            // An unknown cost counts as 0 here; the record shows when the gate had nothing to go on.
            let need = known.unwrap_or(0.0).max(observed.unwrap_or(0.0)) + restore.unwrap_or(0.0);
            let left = self.remaining(hold_s);
            let gate = json!({"attempt": a.n, "step": step, "arm": arm, "known_s": known, "observed_s": observed,
                "restore_s": restore, "left_s": round3(left), "need_s": round3(need)});
            self.note("hold_checked", gate);
            if left < need {
                return Err(fail(step, "hold_exhausted", format!("{left:.0} s of hold left, {need:.0} s needed")));
            }
            let started = Instant::now();
            let r = self.call(a, Verb::Boot, Some(req(arm, false))).await?;
            match (r.state, r.held) {
                (LeaseState::Held, true) => {}
                (LeaseState::Expired | LeaseState::Released, _) => {
                    return Err(fail("boot", "lease_lost", format!("lease {:?}: the boot had no effect", r.state)));
                }
                _ => return Err(fail("boot", "not_acquired", format!("{:?} after the acquire timeout", r.state))),
            }
            let took = started.elapsed().as_secs_f64() - r.waited_s.unwrap_or(0.0);
            self.observed.entry(step).and_modify(|s| *s = s.max(took)).or_insert(took);
            let (got, want) =
                (r.identity().ok_or_else(|| fail("boot", "adapter_unknown", "no identity"))?, &promised[k]);
            if got.argv != want.argv {
                let (g, w) = (argv_sha256(&got.argv), argv_sha256(&want.argv));
                return Err(fail("boot", "argv_mismatch", format!("{arm} booted argv {g}, its dry run said {w}")));
            }
            if got != *want {
                let detail = format!(
                    "{arm} booted {} {}, its dry run said {} {}",
                    got.image_digest, got.model, want.image_digest, want.model
                );
                return Err(fail("boot", "identity_mismatch", detail));
            }
            let boot_id = r.boot_id.unwrap_or_default();
            if let Some(prev) = &last_boot
                && (*prev == boot_id) != same_boot
            {
                let detail = format!("boot ids {prev} then {boot_id} contradict the plan's {:?}", i.boot_layout);
                return Err(fail("boot", "layout_mismatch", detail));
            }
            let ready = json!({"attempt": a.n, "arm": arm, "boot_id": boot_id, "image_digest": got.image_digest,
                "argv_sha256": argv_sha256(&got.argv), "model": got.model});
            self.note("arm_ready", ready);
            let v = self.call(a, Verb::Verify, None).await?;
            if matches!(v.state, LeaseState::Expired | LeaseState::Released) {
                return Err(fail("verify", "lease_lost", format!("lease {:?} at the verify after the boot", v.state)));
            }
            let s = &v.serving;
            if !(v.state == LeaseState::Held
                && s.kind == ServingKind::Arm
                && s.id.as_deref() == Some(arm.as_str())
                && s.boot_id.as_deref() == Some(boot_id.as_str())
                && s.image_digest.as_deref() == Some(got.image_digest.as_str()))
            {
                let detail = format!("verify shows {:?} {:?} on {:?}, not {arm} on {boot_id}", s.kind, s.id, s.boot_id);
                return Err(fail("verify", "wrong_arm", detail));
            }
            last_boot = Some(boot_id);
        }
        Ok(())
    }

    /// One attempt under a new lease key, `<run>.<nonce>.<attempt>`, journaled before its first call; restore on every
    /// path. A signal during the final restore of a passing run is journaled; with nothing left to stop, it exits 0.
    async fn attempt(&mut self, s: &Setup) -> i32 {
        let h = self.j.header();
        let (Ok(done), Some(run), Some(nonce)) =
            (journal::attempts(&self.j.records), h["run"].as_str(), h["nonce"].as_str())
        else {
            tell!("invalid input: the journal has no run id or nonce, or its attempts cannot be read");
            return self.finish(EXIT_REFUSED);
        };
        let n = done.len() as u64 + 1;
        // The nonce keeps keys unique across run directories that share a name.
        let lease = format!("{run}.{nonce}.{n}");
        let a = Attempt { n, lease, state: State::Open, seq: 0, failure: None };
        // A reconciled lease's remaining hold is not this one's.
        self.hold = None;
        say!(
            "attempt {n}: hold {} s (from the {}); preflight not run: --pairs 0 boots each arm without it",
            s.hold_s,
            s.hold_from
        );
        let opened = json!({"attempt": n, "lease": a.lease, "hold_s": s.hold_s, "hold_from": s.hold_from, "pairs": 0});
        if self.note("attempt_opened", opened).is_none() {
            return EXIT_INCOMPLETE;
        }
        let outcome = self.conform(&a, &s.plan, s.hold_s).await;
        if let Err(f) = &outcome {
            tell!("attempt {n}: {} {}: {}", f.phase, f.kind, f.detail);
            say!("attempt {n}: failure {} {}", f.phase, f.kind);
            self.note("failure", json!({"attempt": n, "phase": f.phase, "failure": f.kind, "detail": f.detail}));
        }
        let clean = self.restore(&a).await;
        if let Some(a) = journal::attempts(&self.j.records).ok().and_then(|v| v.into_iter().find(|x| x.n == n)) {
            say!("attempt {n}: {} (seq {})", a.state.label(), a.seq);
        }
        self.finish(match (&outcome, clean) {
            (_, false) => EXIT_OUTSTANDING,
            (Err(f), true) if f.refused() => EXIT_REFUSED,
            (Err(_), true) => EXIT_INCOMPLETE,
            (Ok(()), true) => EXIT_OK,
        })
    }

    fn finish(&mut self, code: i32) -> i32 {
        self.note("run_finished", json!({"exit": code}));
        let code = if self.broken { EXIT_OUTSTANDING } else { code };
        say!("exit {code}");
        code
    }
}

/// `experiment run`: reconcile first, then one attempt. Every error is journaled and mapped to an exit code here,
/// never left to `main`'s generic 1.
pub async fn run(a: RunArgs) -> i32 {
    let refuse = |e: String| {
        tell!("invalid input: {e}");
        EXIT_REFUSED
    };
    let sig = match Interrupts::new() {
        Ok(s) => s,
        Err(e) => return refuse(format!("cannot watch signals: {e}")),
    };
    let run = match target(&a) {
        Ok(r) => r,
        Err(e) => return refuse(e),
    };
    let path = a.run_dir.join("journal.jsonl");
    let fresh = !path.exists();
    let s = if fresh {
        match setup(&a, &run) {
            Ok(s) => Some(s),
            Err(e) => return refuse(e),
        }
    } else {
        None
    };
    let opened =
        std::fs::create_dir_all(a.run_dir.join("adapter")).map_err(|e| format!("{}: {e}", a.run_dir.display()));
    let opened = opened.and_then(|()| journal::lock(&a.run_dir)).and_then(|lock| match &s {
        Some(s) => {
            let mut header = s.header.clone();
            header["nonce"] = crate::workload::nonce().into();
            let j = Journal::create(&path, header)?;
            std::fs::write(a.run_dir.join("plan.json"), &s.plan_bytes).map_err(|e| format!("RUN/plan.json: {e}"))?;
            Ok((lock, j))
        }
        None => Ok((lock, Journal::open(&path)?)),
    });
    let (lock, j) = match opened {
        Ok(x) => x,
        Err(e) => return refuse(e),
    };
    let adapter = Adapter { exe: a.adapter.clone(), dir: a.run_dir.join("adapter") };
    let mut r = Runner {
        j,
        _lock: lock,
        adapter,
        sig,
        t: a.timeouts,
        broken: false,
        interrupted: false,
        hold: None,
        observed: BTreeMap::new(),
    };
    if let Some(s) = &s {
        return r.attempt(s).await;
    }
    let outstanding = match r.reconcile().await {
        Ok(o) => o,
        Err(e) => return refuse(e),
    };
    if !outstanding.is_empty() {
        for a in &outstanding {
            say!("outstanding: attempt {} {} (seq {})", a.n, a.state.label(), a.seq);
        }
        tell!("cleanup outstanding: no boot until a later run's reconcile restores it (see experiment status)");
        return r.finish(EXIT_OUTSTANDING);
    }
    if r.interrupted {
        return r.finish(EXIT_INCOMPLETE);
    }
    match setup(&a, &run).and_then(|s| pins(r.j.header(), &s.header).map(|()| s)) {
        Ok(s) => r.attempt(&s).await,
        Err(e) => {
            tell!("invalid input: {e}");
            r.finish(EXIT_REFUSED)
        }
    }
}

/// `experiment status`: offline and read-only (it ignores a torn tail and only probes the lock). Each attempt's
/// state, the outstanding cleanup and the next action on stdout; failure details on stderr. Exits 0; 5 with cleanup
/// outstanding or an attempt a gone runner left open; 2 when the journal cannot be read.
pub fn status(run_dir: &Path) -> i32 {
    let path = run_dir.join("journal.jsonl");
    let read = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()));
    let parsed = read.and_then(|b| {
        let (records, tail) = journal::parse(&b)?;
        Ok((journal::attempts(&records)?, tail.len(), records))
    });
    let (attempts, torn, records) =
        match parsed.and_then(|x| if x.2.is_empty() { Err("no header".into()) } else { Ok(x) }) {
            Ok(x) => x,
            Err(e) => {
                tell!("invalid input: {}: {e}", path.display());
                return EXIT_REFUSED;
            }
        };
    let live = journal::runner_live(run_dir);
    say!("runner: {}", if live { "live" } else { "none" });
    for a in &attempts {
        let failure = a.failure.as_ref().map_or(String::new(), |(p, k)| format!(", failure {p} {k}"));
        say!("attempt {}: {} (seq {}){failure}", a.n, a.state.label(), a.seq);
    }
    for r in records.iter().filter(|r| r["kind"] == "failure") {
        tell!("attempt {} failure: {}", r["attempt"], r["detail"].as_str().unwrap_or_default());
    }
    let outstanding = attempts.iter().filter(|a| matches!(a.state, State::Outstanding(_))).count();
    let open = attempts.iter().filter(|a| !matches!(a.state, State::Closed(_) | State::Outstanding(_))).count();
    say!("outstanding: {outstanding}");
    if open > 0 && !live {
        // A crashed runner: the host may still be held until a reconcile restores it.
        say!("reconcile needed: {open} attempt(s) left open");
    }
    if torn > 0 && !live {
        say!("torn tail: {torn} bytes, dropped by the next run");
    }
    let last_exit = records.iter().rev().find(|r| r["kind"] == "run_finished").and_then(|r| r["exit"].as_i64());
    let next = match () {
        _ if live => "wait_for_runner",
        _ if outstanding > 0 => "clear_cleanup",
        _ if attempts.iter().any(|a| !matches!(a.state, State::Closed(_))) => "reconcile",
        _ if last_exit == Some(0) => "next_block",
        _ => "run",
    };
    say!("next: {next}");
    if outstanding > 0 || (open > 0 && !live) { EXIT_OUTSTANDING } else { EXIT_OK }
}
