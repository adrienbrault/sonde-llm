//! `sonde-llm experiment`: a saved plan run against a host through its adapter, resumably: the adapter protocol, the
//! attempt journal, reconcile, the conformance run (`--pairs 0`: lease, boot each arm, verify, restore, check the
//! route, zero requests), block measurement under the lease ([`blocks`]) and `status`. The runner sequences and
//! journals; it computes no statistic, verdict or score of its own. Stdout carries labels, enums, numbers and journal
//! seqs only; adapter free text stays in the private journal, `RUN/adapter/` and stderr.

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
pub mod blocks;
pub mod journal;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{Value, json};

use adapter::{ADAPTER_SCHEMA, Adapter, BootRequest, Holder, Interrupts, LeaseState, Reply, RestoreStatus};
use adapter::{Identity, Request, ServingKind, Unknown, Verb, argv_sha256};
use journal::{Attempt, JOURNAL_SCHEMA, Journal, State};

use crate::bench::plan::{Layout, PLAN_SCHEMA};
use crate::bench::receipt::{ChangeClass, valid_variant};
use crate::bench::score::sha256_bytes;
use crate::http::round3;
use crate::schema::{TOOL_BUILD, TargetProfile};
use crate::stats::rule::{ArmOrder, pair_order};

/// Exit codes: the first matching row of the design's table that this slice reaches.
pub const EXIT_OK: i32 = 0;
pub const EXIT_REFUSED: i32 = 2;
/// Every requested block measured and the restore clean; no verdict yet (`verdict --run-dir RUN/blocks` decides).
pub const EXIT_MEASURED: i32 = 3;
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
    order: Vec<OrderView>,
}

#[derive(Deserialize)]
struct OrderView {
    block: usize,
    arms: [String; 2],
}

#[derive(Deserialize)]
struct EstimateView {
    pairs_high: usize,
    components: Vec<ComponentView>,
}

#[derive(Deserialize)]
struct ComponentView {
    name: String,
    seconds: Option<f64>,
    /// `block`, `switch` or `run`: what one `seconds` buys.
    per: String,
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

    /// A measuring run's default hold: the plan's components priced at the requested schedule (each arm's blocks,
    /// its switches, the boots and the restore) +25 %; none unless each is priced and none is a lower bound.
    fn measuring_hold(&self, schedule: &[(String, u64)]) -> Option<f64> {
        let switches = schedule.windows(2).filter(|w| w[0].0 != w[1].0).count();
        let priced = self.estimate.components.iter().map(|c| {
            let seconds = c.seconds.filter(|_| c.label != "lower_bound")?;
            let count = match (c.per.as_str(), c.name.strip_prefix("measurement.")) {
                ("block", Some(arm)) => schedule.iter().filter(|(a, _)| a == arm).count(),
                ("switch", _) => switches,
                ("run", _) => 1,
                _ => return None,
            };
            Some(seconds * count as f64)
        });
        priced.sum::<Option<f64>>().map(|s| (s * HOLD_MARGIN).ceil())
    }

    /// The blocks of `pairs` pairs in measuring order. Same boot: pair by pair in the seed's arm order (the plan's
    /// `blocks.order`, which must be that order, continued past `pairs_low`). One boot per arm: the base arm's blocks,
    /// then the candidate's.
    fn schedule(&self, pairs: usize) -> Result<Vec<(String, u64)>, String> {
        let i = &self.inputs;
        let pair = |k: usize| match pair_order(&i.seed, k) {
            ArmOrder::BaseFirst => [i.base.clone(), i.candidate.clone()],
            ArmOrder::CandidateFirst => [i.candidate.clone(), i.base.clone()],
        };
        if self.blocks.order.iter().enumerate().any(|(k, o)| o.block != k || o.arms != pair(k)) {
            return Err("the plan's blocks.order is not its seed's pair order".into());
        }
        let blocks = |arm: &String| (0..pairs as u64).map(|k| (arm.clone(), k)).collect::<Vec<_>>();
        Ok(match i.boot_layout {
            Layout::SameBoot => (0..pairs).flat_map(|k| pair(k).map(|arm| (arm, k as u64))).collect(),
            Layout::OneBootPerArm => [blocks(&i.base), blocks(&i.candidate)].concat(),
        })
    }
}

struct Setup {
    plan: PlanView,
    plan_bytes: Vec<u8>,
    profile: TargetProfile,
    header: Value,
    /// 0: the conformance run.
    pairs: usize,
    schedule: Vec<(String, u64)>,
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
    let pairs = match a.pairs {
        Some(n) if n <= plan.estimate.pairs_high => n,
        Some(n) => return Err(format!("--pairs {n}: more than the plan's pairs_high {}", plan.estimate.pairs_high)),
        None => return Err("--pairs N: 0 for the adapter conformance run, else the pairs to measure".into()),
    };
    let schedule = plan.schedule(pairs)?;
    let profile = TargetProfile::load(&a.profile).and_then(|p| p.validate().map(|()| p));
    let profile = profile.map_err(|e| format!("--profile: {e}"))?;
    let (hold_s, hold_from) = match a.hold_s {
        Some(h) if h.is_finite() && h > 0.0 => (h, "flag"),
        Some(h) => return Err(format!("--hold {h}: seconds > 0")),
        None if pairs > 0 => match plan.measuring_hold(&schedule) {
            Some(h) => (h, "plan"),
            None => {
                return Err("the plan leaves a cost of this run unknown or a lower bound: pass --hold SECONDS".into());
            }
        },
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
    Ok(Setup { plan, plan_bytes, profile, header, pairs, schedule, hold_s, hold_from })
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
        matches!(
            self.kind,
            "argv_mismatch"
                | "identity_mismatch"
                | "layout_mismatch"
                | "image_mismatch"
                | "set_aside_failed"
                | "wrong_arm"
                | "stale_arm"
                | "stranded"
                | "preflight_fail"
                | "precheck_refused"
        )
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
    /// RUN/ and the run id (its name).
    dir: PathBuf,
    run: String,
    /// A journal write failed: nothing after it can be shown clean.
    broken: bool,
    interrupted: bool,
    /// The lease's remaining hold as last reported, and when.
    hold: Option<(f64, Instant)>,
    /// The longest boot, switch and block seen in this run, acquisition wait excluded.
    observed: BTreeMap<&'static str, f64>,
    /// The `arm_ready` record of the arm the attempt serves now.
    serving: Option<Value>,
    /// A verify has shown that arm on its boot since its last boot or block.
    verified: bool,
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

    /// The host half of reconcile, after the blocks' ([`Runner::reconcile_blocks`]), first on every invocation: each
    /// attempt the journal leaves open is verified. With `resume`, one left serving whose lease still holds its
    /// journaled arm on its journaled boot continues (a crash inside the hold); every other one is restored. Returns
    /// the attempts still outstanding, and the one continued.
    async fn reconcile(&mut self, resume: bool) -> Result<(Vec<Attempt>, Option<Attempt>), String> {
        let open = |a: &Attempt| !matches!(a.state, State::Closed(_));
        let mut continued: Option<Attempt> = None;
        for a in journal::attempts(&self.j.records)?.into_iter().filter(open) {
            tell!("reconcile: attempt {} was left {}", a.n, a.state.label());
            let v = self.call(&a, Verb::Verify, None).await;
            let ready = journal::ready(&self.j.records, a.n, None).cloned();
            let resumable = resume && continued.is_none() && matches!(a.state, State::Serving(_));
            if let (true, Ok(v), Some(r)) = (resumable, &v, &ready)
                && serves(v, r)
            {
                say!("reconcile: attempt {} continues: its arm still serves on its boot", a.n);
                self.note("attempt_continued", json!({"attempt": a.n, "arm": r["arm"], "boot_id": r["boot_id"]}));
                (self.serving, self.verified) = (ready, false);
                continued = Some(a);
                continue;
            }
            if a.failure.is_none() && !matches!(a.state, State::Outstanding(_)) {
                let detail = format!("the runner stopped with the attempt {}", a.state.label());
                self.note(
                    "failure",
                    json!({"attempt": a.n, "phase": "reconcile", "failure": "runner_lost", "detail": detail}),
                );
            }
            self.restore(&a).await;
        }
        let live = continued.as_ref().map(|c| c.n);
        let left = journal::attempts(&self.j.records)?.into_iter().filter(|a| open(a) && Some(a.n) != live);
        Ok((left.collect(), continued))
    }

    /// No step starts unless the remaining hold covers its cost (the larger of the plan's figure and the longest seen
    /// in this run; one neither knows counts as 0, which the record shows) plus the restore.
    fn gate(&mut self, a: &Attempt, s: &Setup, step: &'static str, arm: &str, known: Option<f64>) -> Result<(), Fail> {
        let (observed, restore) = (self.observed.get(step).copied(), s.plan.cost("restore"));
        let need = known.unwrap_or(0.0).max(observed.unwrap_or(0.0)) + restore.unwrap_or(0.0);
        let left = self.remaining(s.hold_s);
        let gate = json!({"attempt": a.n, "step": step, "arm": arm, "known_s": known, "observed_s": observed,
            "restore_s": restore, "left_s": round3(left), "need_s": round3(need)});
        self.note("hold_checked", gate);
        if left < need {
            return Err(fail(step, "hold_exhausted", format!("{left:.0} s of hold left, {need:.0} s needed")));
        }
        Ok(())
    }

    /// The pre-run `serving` as evidence, then each arm's dry run: the identity and argv its real boot must deliver.
    /// On one boot both arms must report one image, as verdict reads a boot id: refused before the lease otherwise.
    async fn dry_runs(&mut self, a: &Attempt, s: &Setup) -> Result<Vec<(String, Identity)>, Fail> {
        self.call(a, Verb::Verify, None).await?;
        let mut promised = Vec::new();
        for arm in [&s.plan.inputs.base, &s.plan.inputs.candidate] {
            let (hold_s, acquire_timeout_s) = (s.hold_s, self.t.acquire_s);
            let req = BootRequest { arm: arm.clone(), call: 0, dry_run: true, hold_s, acquire_timeout_s };
            let r = self.call(a, Verb::Boot, Some(req)).await?;
            promised
                .push((arm.clone(), r.identity().ok_or_else(|| fail("dry_run", "adapter_unknown", "no identity"))?));
        }
        let (base, candidate) = (&promised[0].1.image_digest, &promised[1].1.image_digest);
        if s.plan.inputs.boot_layout == Layout::SameBoot && base != candidate {
            let detail = format!("same-boot arms report images {base} and {candidate}: one process serves one image");
            return Err(fail("dry_run", "image_mismatch", detail));
        }
        Ok(promised)
    }

    /// Boots `arm`, or switches to it on one boot, once the hold gate passes: its identity and argv byte for byte its
    /// dry run's, its boot id as the plan's layout says. Journals `arm_ready`, the arm now served.
    async fn boot_arm(&mut self, a: &Attempt, s: &Setup, arm: &str, want: &Identity) -> Result<(), Fail> {
        let (base, same_boot) = (&s.plan.inputs.base, s.plan.inputs.boot_layout == Layout::SameBoot);
        let prev = self.serving.as_ref().and_then(|r| r["boot_id"].as_str()).map(str::to_string);
        let step = if prev.is_some() && same_boot { "switch" } else { "boot" };
        // On one boot the plan prices that boot as the base's, whichever arm it starts with.
        let priced = match step {
            "switch" => "switch".into(),
            _ => format!("boot.{}", if same_boot { base } else { arm }),
        };
        self.gate(a, s, step, arm, s.plan.cost(&priced))?;
        let started = Instant::now();
        let (hold_s, acquire_timeout_s) = (s.hold_s, self.t.acquire_s);
        let req = BootRequest { arm: arm.into(), call: 0, dry_run: false, hold_s, acquire_timeout_s };
        let r = self.call(a, Verb::Boot, Some(req)).await?;
        match (r.state, r.held) {
            (LeaseState::Held, true) => {}
            (LeaseState::Expired | LeaseState::Released, _) => {
                return Err(fail("boot", "lease_lost", format!("lease {:?}: the boot had no effect", r.state)));
            }
            _ => return Err(fail("boot", "not_acquired", format!("{:?} after the acquire timeout", r.state))),
        }
        let took = started.elapsed().as_secs_f64() - r.waited_s.unwrap_or(0.0);
        self.observed.entry(step).and_modify(|s| *s = s.max(took)).or_insert(took);
        let got = r.identity().ok_or_else(|| fail("boot", "adapter_unknown", "no identity"))?;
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
        let boot_id = r.boot_id.clone().unwrap_or_default();
        if let Some(prev) = &prev
            && (*prev == boot_id) != same_boot
        {
            let detail =
                format!("boot ids {prev} then {boot_id} contradict the plan's {:?}", s.plan.inputs.boot_layout);
            return Err(fail("boot", "layout_mismatch", detail));
        }
        let ready = json!({"attempt": a.n, "arm": arm, "boot_id": boot_id, "image_digest": got.image_digest,
            "argv_sha256": argv_sha256(&got.argv), "model": got.model, "base_url": r.base_url,
            "api_key_env": r.api_key_env});
        self.note("arm_ready", ready.clone());
        (self.serving, self.verified) = (Some(ready), false);
        Ok(())
    }

    /// The attempt still serves its journaled arm on its journaled boot: checked after each boot, before each block
    /// and after the last. A lease expired or released is lost; anything else is the wrong arm, refused.
    async fn verify_arm(&mut self, a: &Attempt) -> Result<(), Fail> {
        let Some(ready) = self.serving.clone() else { return Ok(()) };
        let v = self.call(a, Verb::Verify, None).await?;
        if matches!(v.state, LeaseState::Expired | LeaseState::Released) {
            return Err(fail("verify", "lease_lost", format!("lease {:?} at a verify", v.state)));
        }
        if !serves(&v, &ready) {
            let (s, arm, boot) = (&v.serving, &ready["arm"], &ready["boot_id"]);
            let detail = format!("verify shows {:?} {:?} on {:?}, not {arm} on {boot}", s.kind, s.id, s.boot_id);
            return Err(fail("verify", "wrong_arm", detail));
        }
        self.verified = true;
        Ok(())
    }

    /// `--pairs 0`: the pre-run serving as evidence, every arm's dry run, then each arm booted and verified, base
    /// first; no request to any arm.
    async fn conform(&mut self, a: &Attempt, s: &Setup) -> Result<(), Fail> {
        for (arm, want) in self.dry_runs(a, s).await? {
            self.boot_arm(a, s, &arm, &want).await?;
            self.verify_arm(a).await?;
        }
        Ok(())
    }

    /// One attempt, under a new lease key `<run>.<nonce>.<attempt>` journaled before its first call, or the one
    /// reconcile continued: the conformance run or the blocks, then a restore on every path. `pre` is a stop found
    /// before any step, with which a continued attempt is restored. A signal during the final restore of a passing run
    /// is journaled; with nothing left to stop, the exit stands.
    async fn attempt(&mut self, s: &Setup, continued: Option<Attempt>, pre: Option<Fail>) -> i32 {
        let a = match continued {
            Some(a) => a,
            None => {
                let h = self.j.header();
                let (Ok(done), Some(run), Some(nonce)) =
                    (journal::attempts(&self.j.records), h["run"].as_str(), h["nonce"].as_str())
                else {
                    tell!("invalid input: the journal has no run id or nonce, or its attempts cannot be read");
                    return self.finish(EXIT_REFUSED, None);
                };
                let n = done.len() as u64 + 1;
                // The nonce keeps keys unique across run directories that share a name.
                let lease = format!("{run}.{nonce}.{n}");
                let a = Attempt { n, lease, state: State::Open, seq: 0, failure: None };
                // A reconciled lease's remaining hold and arm are not this one's.
                (self.hold, self.serving, self.verified) = (None, None, false);
                let preflight = if s.pairs == 0 { "not run: --pairs 0 boots each arm without it" } else { "each arm" };
                say!("attempt {n}: hold {} s (from the {}); preflight {preflight}", s.hold_s, s.hold_from);
                let opened = json!({"attempt": n, "lease": a.lease, "hold_s": s.hold_s, "hold_from": s.hold_from,
                    "pairs": s.pairs});
                if self.note("attempt_opened", opened).is_none() {
                    return EXIT_INCOMPLETE;
                }
                a
            }
        };
        let n = a.n;
        let outcome = match pre {
            Some(f) => Err(f),
            None if s.pairs == 0 => self.conform(&a, s).await,
            None => self.measure_all(&a, s).await,
        };
        if let Err(f) = &outcome {
            tell!("attempt {n}: {} {}: {}", f.phase, f.kind, f.detail);
            say!("attempt {n}: failure {} {}", f.phase, f.kind);
            self.note("failure", json!({"attempt": n, "phase": f.phase, "failure": f.kind, "detail": f.detail}));
        }
        let clean = self.restore(&a).await;
        if let Some(a) = journal::attempts(&self.j.records).ok().and_then(|v| v.into_iter().find(|x| x.n == n)) {
            say!("attempt {n}: {} (seq {})", a.state.label(), a.seq);
        }
        let code = match (&outcome, clean) {
            (_, false) => EXIT_OUTSTANDING,
            (Err(f), true) if f.refused() => EXIT_REFUSED,
            (Err(_), true) => EXIT_INCOMPLETE,
            (Ok(()), true) if s.pairs == 0 => EXIT_OK,
            (Ok(()), true) => EXIT_MEASURED,
        };
        // A boot that is gone strands its blocks: a stale arm, or what the resume matrix cannot complete, ends the run.
        let next = match &outcome {
            _ if s.pairs == 0 || !clean => None,
            Ok(()) => Some("verdict"),
            Err(f) if ["stale_arm", "stranded"].contains(&f.kind) => Some("new_run"),
            Err(_) => self.stranded(s, None).err().map(|_| "new_run"),
        };
        self.finish(code, next)
    }

    /// Journals and prints the exit, and the next action when this run knows it (`verdict`, with the command on
    /// stderr, or `new_run`).
    fn finish(&mut self, code: i32, next: Option<&str>) -> i32 {
        self.note("run_finished", json!({"exit": code, "next": next}));
        let code = if self.broken { EXIT_OUTSTANDING } else { code };
        if let Some(next) = next {
            say!("next: {next}");
        }
        if next == Some("verdict") {
            let label = |k: &str| self.j.header()[k].as_str().unwrap_or_default().to_string();
            let (base, candidate, blocks) = (label("base"), label("candidate"), self.dir.join("blocks"));
            tell!("next step: sonde-llm verdict --run-dir {blocks:?} --base {base} --candidate {candidate}");
        }
        say!("exit {code}");
        code
    }
}

/// The reply shows this lease holding the host with the `arm_ready` record's arm, boot and image serving.
fn serves(v: &Reply, ready: &Value) -> bool {
    let s = &v.serving;
    v.state == LeaseState::Held
        && s.kind == ServingKind::Arm
        && s.id.as_deref() == ready["arm"].as_str()
        && s.boot_id.as_deref() == ready["boot_id"].as_str()
        && s.image_digest.as_deref() == ready["image_digest"].as_str()
}

/// `experiment run`: reconcile first (blocks, then the host), then one attempt. Every error is journaled and mapped to
/// an exit code here, never left to `main`'s generic 1.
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
        dir: a.run_dir.clone(),
        run: run.clone(),
        broken: false,
        interrupted: false,
        hold: None,
        observed: BTreeMap::new(),
        serving: None,
        verified: false,
    };
    if let Some(s) = &s {
        return r.attempt(s, None, None).await;
    }
    // Pins and inputs first (no call), but acted on only after the host is reconciled.
    let s = setup(&a, &run).and_then(|s| pins(r.j.header(), &s.header).map(|()| s));
    let blocks = r.reconcile_blocks();
    let resume = blocks.is_ok() && s.as_ref().is_ok_and(|s| s.pairs > 0);
    let (outstanding, continued) = match r.reconcile(resume).await {
        Ok(o) => o,
        Err(e) => return refuse(e),
    };
    if !outstanding.is_empty() {
        for a in &outstanding {
            say!("outstanding: attempt {} {} (seq {})", a.n, a.state.label(), a.seq);
        }
        tell!("cleanup outstanding: no boot until a later run's reconcile restores it (see experiment status)");
        return r.finish(EXIT_OUTSTANDING, None);
    }
    if r.interrupted && continued.is_none() {
        return r.finish(EXIT_INCOMPLETE, None);
    }
    let s = match s.and_then(|s| blocks.map(|()| s)) {
        Ok(s) => s,
        Err(e) => {
            tell!("invalid input: {e}");
            return r.finish(EXIT_REFUSED, None);
        }
    };
    // Staleness the journal predicts, before any lease: blocks a gone boot stranded end the run (zero boots).
    let pre = match r.stranded(&s, continued.as_ref().map(|c| c.n)) {
        _ if r.interrupted => Some(fail("reconcile", "interrupted", "a signal during reconcile")),
        Err(e) => Some(fail("reconcile", "stranded", e)),
        Ok(()) => None,
    };
    match (continued, pre) {
        (None, Some(f)) => {
            tell!("refused: {}", f.detail);
            r.finish(EXIT_REFUSED, Some("new_run"))
        }
        (None, None) if s.pairs > 0 && r.pending(&s) == 0 => {
            say!("every requested block is measured: nothing to boot");
            r.finish(EXIT_MEASURED, Some("verdict"))
        }
        (c, pre) => r.attempt(&s, c, pre).await,
    }
}

/// `experiment status`: offline and read-only (it ignores a torn tail and only probes the lock). Each attempt's
/// state, the outstanding cleanup and the next action on stdout (the last run's own when it named one: `verdict`,
/// `new_run`); failure details on stderr. Exits 0; 5 with cleanup outstanding or an attempt a gone runner left open; 2
/// when the journal cannot be read.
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
    let last = records.iter().rev().find(|r| r["kind"] == "run_finished");
    let (last_exit, last_next) = (last.and_then(|r| r["exit"].as_i64()), last.and_then(|r| r["next"].as_str()));
    let next = match () {
        _ if live => "wait_for_runner",
        _ if outstanding > 0 => "clear_cleanup",
        _ if attempts.iter().any(|a| !matches!(a.state, State::Closed(_))) => "reconcile",
        _ if last_exit == Some(0) => "next_block",
        _ => last_next.unwrap_or("run"),
    };
    say!("next: {next}");
    if outstanding > 0 || (open > 0 && !live) { EXIT_OUTSTANDING } else { EXIT_OK }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_hold_prices_the_requested_pairs_not_pairs_high() {
        let c = |name: &str, seconds: f64, per: &str| json!({"name": name, "seconds": seconds, "per": per, "label": "declared"});
        let inputs = json!({"profile_sha256": "", "workload_sha256": "", "shapes_sha256": "", "request_sha256": "",
            "verdict_sha256": "", "base": "base", "candidate": "candidate", "boot_layout": "same-boot",
            "seed": "runner-seed"});
        let components = [c("measurement.base", 10.0, "block"), c("measurement.candidate", 20.0, "block")];
        let components =
            [&components[..], &[c("boot.base", 60.0, "run"), c("switch", 5.0, "switch"), c("restore", 30.0, "run")]]
                .concat();
        let mut plan = json!({"schema": PLAN_SCHEMA, "tool_build": "t", "inputs": inputs,
            "decision": {"readiness": "decidable"}, "blocks": {"class": "identical", "order": []},
            "estimate": {"pairs_high": 12, "components": components}});
        let view = |p: &Value| serde_json::from_value::<PlanView>(p.clone()).unwrap();
        let hold = |p: &PlanView, n| p.measuring_hold(&p.schedule(n).unwrap());
        // One pair, base first: 10 + 20 + the boot 60 + one switch 5 + the restore 30 = 125 s, +25 %.
        assert_eq!(hold(&view(&plan), 1), Some(157.0));
        // Two pairs, the second candidate first: two switches, so 20 + 40 + 60 + 10 + 30 = 160 s, +25 %.
        assert_eq!(hold(&view(&plan), 2), Some(200.0));
        // A lower bound anywhere leaves the hold to --hold.
        plan["estimate"]["components"][2]["label"] = "lower_bound".into();
        assert_eq!(hold(&view(&plan), 1), None);
    }
}
