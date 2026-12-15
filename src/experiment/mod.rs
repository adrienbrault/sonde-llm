//! `sonde-llm experiment`: a saved plan run against a host through its adapter, resumably: the adapter protocol, the
//! attempt journal, reconcile, the conformance run (`--pairs 0`: lease, boot each arm, verify, restore, check the
//! route, zero requests), block measurement under the lease ([`blocks`]) with a verdict look after each pair and score
//! on a PASS ([`looks`]), qualification under `--qualify` ([`qualify`]), the shareable report ([`report`]),
//! `status`, and `adapter-test` ([`adapter_test`]). Each itemized check of a verify is judged on its own, a restore's
//! by a verify after it, and a dry run's forced values against what the engine reports. The runner sequences and
//! journals; verdict and score decide, and it computes no statistic of its own.
//! Stdout carries labels, enums, numbers and journal seqs only; adapter free text stays in the private journal,
//! `RUN/adapter/` and stderr.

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
pub mod adapter_test;
pub mod blocks;
pub mod journal;
pub mod looks;
pub mod qualify;
pub mod report;
pub mod slot;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{Value, json};

use adapter::{ADAPTER_SCHEMA, Adapter, BootRequest, Holder, Interrupts, LeaseState, Reply, RestoreStatus};
use adapter::{Check, Identity, Request, ServingKind, Unknown, Verb, argv_sha256, same_value};
use journal::{Attempt, JOURNAL_SCHEMA, Journal, State};

use crate::bench::plan::{Layout, PLAN_SCHEMA};
use crate::bench::receipt::{ChangeClass, valid_variant};
use crate::bench::score::{self, BlockFile, ScoreOutput, sha256_bytes};
use crate::bench::verdict::{Input, Outcome, Verdict};
use crate::http::round3;
use crate::schema::{TOOL_BUILD, TargetProfile};
use crate::stats::rule::{ArmOrder, pair_order};

/// Exit codes, the first matching row: 5 cleanup outstanding, 4 measurement incomplete or qualification stopped before
/// its judgement, 2 refused, 6 qualification failed, 1 FAIL or VOID (or a PASS on a descriptive plan), 3 MORE (a stop
/// on budget or hold included), 0 PASS.
pub const EXIT_OK: i32 = 0;
pub const EXIT_FAIL: i32 = 1;
pub const EXIT_REFUSED: i32 = 2;
pub const EXIT_MORE: i32 = 3;
pub const EXIT_INCOMPLETE: i32 = 4;
pub const EXIT_OUTSTANDING: i32 = 5;
pub const EXIT_QUALIFY_FAILED: i32 = 6;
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
    /// Qualify an eligible candidate.
    pub qualify: bool,
    /// On clean success, skip the final daily-restore step so a chained next experiment can start immediately;
    /// on any error, failure, or signal/abort, always restore as before.
    pub keep_down: bool,
}

/// The plan fields the runner reads; never `decision.objective_best`.
#[derive(Deserialize)]
struct PlanView {
    schema: String,
    tool_build: String,
    inputs: EchoView,
    decision: DecisionView,
    cells: Vec<CellView>,
    blocks: BlocksView,
    coverage: CoverageView,
    estimate: EstimateView,
}

#[derive(Deserialize)]
struct CellView {
    shape: String,
    guard: bool,
}

#[derive(Deserialize)]
struct CoverageView {
    share: f64,
    status: String,
    uncovered: Vec<String>,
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
    budget_minutes: f64,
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
    pairs_low: usize,
    pairs_high: usize,
    components: Vec<ComponentView>,
    low: TotalView,
    high: TotalView,
}

#[derive(Deserialize)]
struct TotalView {
    known_s: f64,
    unknown: Vec<String>,
    lower_bound: bool,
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

    /// The plan's components priced at a schedule (each arm's blocks, its switches, the boots and the restore).
    /// `strict`: none unless each is priced and none is a lower bound; else the known part.
    fn priced(&self, schedule: &[(String, u64)], strict: bool) -> Option<f64> {
        let switches = schedule.windows(2).filter(|w| w[0].0 != w[1].0).count();
        let priced = self.estimate.components.iter().map(|c| {
            let count = match (c.per.as_str(), c.name.strip_prefix("measurement.")) {
                ("block", Some(arm)) => schedule.iter().filter(|(a, _)| a == arm).count(),
                ("switch", _) => switches,
                ("run", _) => 1,
                _ => return None,
            };
            match c.seconds.filter(|_| !strict || c.label != "lower_bound") {
                Some(seconds) => Some(seconds * count as f64),
                None => (!strict).then_some(0.0),
            }
        });
        priced.sum::<Option<f64>>()
    }

    /// A measuring run's default hold: the requested schedule priced strictly, +25 %.
    fn measuring_hold(&self, schedule: &[(String, u64)]) -> Option<f64> {
        self.priced(schedule, true).map(|s| (s * HOLD_MARGIN).ceil())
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
    /// The profile the qualification's children read, and the workload score weighs blocks by.
    profile_path: PathBuf,
    workload_path: PathBuf,
    workload: score::Profile,
    qualify: bool,
    keep_down: bool,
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
        (r, _) if r != "decidable" && r != "descriptive" => return Err(format!("--plan: readiness {r:?}")),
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
    // One boot per arm fixes its pairs up front: their known cost must fit the plan's budget.
    let (known, budget_s) = (plan.priced(&schedule, false).unwrap_or(0.0), i.budget_minutes * 60.0);
    if pairs > 0 && i.boot_layout == Layout::OneBootPerArm && known > budget_s {
        return Err(format!("--pairs {pairs}: its known cost {known:.0} s exceeds the plan's budget {budget_s:.0} s"));
    }
    let profile = TargetProfile::load(&a.profile).and_then(|p| p.validate().map(|()| p));
    let profile = profile.map_err(|e| format!("--profile: {e}"))?;
    let (workload, _, _) = score::Profile::read(&a.workload)?;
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
    let (profile_path, workload_path, qualify, keep_down) =
        (a.profile.clone(), a.workload.clone(), a.qualify, a.keep_down);
    Ok(Setup {
        plan,
        plan_bytes,
        profile,
        profile_path,
        workload_path,
        workload,
        qualify,
        keep_down,
        header,
        pairs,
        schedule,
        hold_s,
        hold_from,
    })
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

/// The attempt's first failure: `phase` and `kind` are enums, `detail` and the failed `checks`' ids private free text.
#[derive(Debug, Clone)]
struct Fail {
    phase: &'static str,
    kind: &'static str,
    detail: String,
    checks: Vec<String>,
}

fn fail(phase: &'static str, kind: &'static str, detail: impl Into<String>) -> Fail {
    Fail { phase, kind, detail: detail.into(), checks: Vec::new() }
}

/// A verify reply's itemized checks, each judged on its own: every `ok: false` fails, named by id, and an aggregate
/// `ok` that disagrees with the items is a contradiction. A null check does not apply to what serves, and passes.
fn checked(r: &Reply, phase: &'static str) -> Result<(), Fail> {
    let failed: Vec<&Check> = r.checks.iter().flatten().filter(|c| c.ok == Some(false)).collect();
    let detail = |c: &Check| shown(&c.detail.as_deref().unwrap_or("no detail").chars().take(200).collect::<String>());
    let named = failed.iter().map(|c| format!("{} ({})", shown(&c.id), detail(c)));
    let named = named.collect::<Vec<_>>().join(", ");
    let (kind, detail) = match r.ok {
        Some(ok) if ok != failed.is_empty() => {
            ("checks_contradict", format!("the reply says ok: {ok}; failed: [{named}]"))
        }
        _ if !failed.is_empty() => ("check_failed", format!("failed checks: {named}")),
        _ => return Ok(()),
    };
    Err(Fail { phase, kind, detail, checks: failed.iter().map(|c| c.id.clone()).collect() })
}

/// An adapter's check id or detail as stderr and the journal's detail show it: control characters escaped.
fn shown(s: &str) -> String {
    s.escape_debug().to_string()
}

/// What the host's own checks and forced values raise: a refusal (exit 2) before or after the lease, in a measuring
/// or a qualify attempt alike, since the host or the inputs must be fixed before any retry.
const HOST_REFUSALS: [&str; 5] =
    ["check_failed", "checks_contradict", "checks_missing", "forced_unsupported", "forced_not_effective"];

impl Fail {
    /// A failure that takes precedence over a verify's failing checks (a lost lease, an unknown effect, a reconcile's
    /// lost runner) still names them.
    fn with_checks(mut self, items: Result<(), Fail>) -> Fail {
        if let Err(c) = items
            && !c.checks.is_empty()
        {
            self.detail = format!("{}; {}", self.detail, c.detail);
            self.checks.extend(c.checks);
        }
        self
    }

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
                | "not_comparable"
                | "floor_missing"
                | "next_mismatch"
        ) || HOST_REFUSALS.contains(&self.kind)
    }
}

/// How a measurement ended: the report's `status.measurement` (and `stopped_by`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Measured {
    /// Verdict decided, or every requested pair was measured.
    Complete,
    Budget,
    Hold,
    Incomplete,
    Refused,
}

impl Measured {
    fn label(self) -> (&'static str, Option<&'static str>) {
        match self {
            Measured::Complete => ("complete", None),
            Measured::Budget => ("stopped", Some("budget")),
            Measured::Hold => ("stopped", Some("hold")),
            Measured::Incomplete => ("incomplete", None),
            Measured::Refused => ("refused", None),
        }
    }
}

/// The route target serves: its id and image digest.
fn routed(r: &Reply) -> bool {
    let s = &r.serving;
    s.kind == ServingKind::Route
        && s.id.as_deref() == Some(r.route_target.id.as_str())
        && s.image_digest.as_deref() == Some(r.route_target.image_digest.as_str())
}

/// A restore's outcome from its reply: `restored` only with the route serving as declared, `deferred` only to a named
/// other holder (no route check: the route is down by design), both only for a lease that held; `not_held` only for
/// one that never did; an expired lease judged from the envelope; a lease still held or queued is never clean.
fn judge(r: &Reply) -> Result<(&'static str, bool), &'static str> {
    let route = routed(r);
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
    /// Each arm's dry-run identity in this attempt: what its boot delivers, its argv the qualification's launcher.
    promised: Vec<(String, Identity)>,
    /// Each arm's forced values from its dry run, which a known effective value must equal, each with whether a
    /// reading in this attempt confirmed it (or the verify after the arm's first block found it unconfirmed), what a
    /// continued attempt's journal holds included.
    forced: BTreeMap<String, BTreeMap<String, (Value, bool)>>,
    /// The last look, and the blocks it read with their audit records.
    look: Option<Verdict>,
    inputs: Vec<Input>,
    files: Vec<BlockFile>,
    scored: Option<ScoreOutput>,
    /// Qualification's judgement, passed or failed: write-once, the journal's first `qualified`.
    qualification: Option<bool>,
    /// A qualification this invocation stopped before its judgement: why (`not_run`, retried by a later run).
    aborted: Option<&'static str>,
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

    async fn call(&mut self, a: &Attempt, verb: Verb, boot: Option<BootRequest>) -> Result<Reply, Fail> {
        self.call_as(a, verb, boot, verb == Verb::Restore).await
    }

    /// One verb: its intent journaled first (a restore runs even when that write fails), the call, the result. An
    /// unknown effect becomes the attempt's failure, which always leads to a restore. A `shield`ed verb (a restore,
    /// and the verify that judges it) is not cut short by a signal.
    async fn call_as(
        &mut self,
        a: &Attempt,
        verb: Verb,
        mut boot: Option<BootRequest>,
        shield: bool,
    ) -> Result<Reply, Fail> {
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
        let req = Request { schema: ADAPTER_SCHEMA, verb, lease: a.lease.clone(), timeout_s, boot, inject: None };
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
                if let Some(r) = &c.exited {
                    done["reply"] = r.summary();
                }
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
            Err(_) => {
                let items = c.exited.as_ref().map_or(Ok(()), |r| checked(r, phase));
                Err(fail(phase, "adapter_unknown", c.detail.unwrap_or_default()).with_checks(items))
            }
        }
    }

    /// A verify whose itemized checks are judged ([`Runner::items`]).
    async fn verify(&mut self, a: &Attempt, shield: bool) -> Result<Reply, Fail> {
        let v = self.call_as(a, Verb::Verify, None, shield).await?;
        self.items(a.n, &v, "verify").map(|()| v)
    }

    /// The check ids of attempt `n`'s first itemized verify, as journaled: a later invocation reads them too. Until it
    /// has one, the run's last itemized set: an attempt that never itemizes is still held to it.
    fn ids(&self, n: u64) -> Option<Vec<String>> {
        let verified = self.j.records.iter().filter(|r| r["kind"] == "verify_finished");
        let mut itemized =
            verified.filter_map(|r| Some((r, r["reply"]["checks"].as_array().filter(|c| !c.is_empty())?)));
        let (_, set) = itemized.clone().find(|(r, _)| r["attempt"] == n).or_else(|| itemized.next_back())?;
        Some(set.iter().filter_map(|c| c["id"].as_str().map(str::to_string)).collect())
    }

    /// A verify's checks, each judged ([`checked`]), against the ids its attempt's first itemized verify fixed: one
    /// left out never passes (`checks_missing`), `checks: []` and no `checks` included.
    fn items(&self, n: u64, v: &Reply, phase: &'static str) -> Result<(), Fail> {
        let got: BTreeSet<&str> = v.checks.iter().flatten().map(|c| c.id.as_str()).collect();
        let missing: Vec<String> = self.ids(n).into_iter().flatten().filter(|i| !got.contains(i.as_str())).collect();
        if missing.is_empty() {
            return checked(v, phase);
        }
        let detail =
            format!("the verify leaves out {}", missing.iter().map(|i| shown(i)).collect::<Vec<_>>().join(", "));
        Err(Fail { phase, kind: "checks_missing", detail, checks: missing }.with_checks(checked(v, phase)))
    }

    /// A verify while the attempt holds its lease: a lost lease first, incomplete (4) even beside a failing check,
    /// which it still names; then [`Runner::items`].
    fn held(&self, n: u64, v: &Reply, phase: &'static str) -> Result<(), Fail> {
        let items = self.items(n, v, phase);
        if matches!(v.state, LeaseState::Expired | LeaseState::Released) {
            return Err(fail(phase, "lease_lost", format!("lease {:?} at a verify", v.state)).with_checks(items));
        }
        items
    }

    /// Restores the attempt's lease and journals it closed or outstanding; true when closed clean. A restore that
    /// shows the route, or one left `restore_check_failed`, of an attempt the journal shows itemized, is judged by its
    /// post-conditions too: a shielded verify after it, whose every check must pass, so a check fixed by hand clears
    /// at a later reconcile, and only then. One left so clears only with the route shown: under another holder its
    /// check reads null, never judged.
    async fn restore(&mut self, a: &Attempt) -> bool {
        let reply = self.call(a, Verb::Restore, None).await;
        let judged = reply.as_ref().map_err(|_| "restore_unknown").and_then(judge);
        let left = a.state == State::Outstanding("restore_check_failed".into());
        // An attempt a `failed` restore left outstanding, its route then fixed by hand: a later reconcile that sees the
        // lease held and released and the route target serving calls it `recovered`, verified below as `restored` is,
        // so only for an adapter that itemizes checks. (An expired lease with the route is `expired` already.)
        let later = (left || a.state == State::Outstanding("restore_failed".into())) && self.ids(a.n).is_some();
        let fixed = |r: &Reply| later && r.held && matches!(r.state, LeaseState::Released) && routed(r);
        let judged = match (&reply, judged) {
            (Ok(r), Err("restore_failed")) if fixed(r) => Ok(("recovered", true)),
            (_, judged) => judged,
        };
        let unjudged =
            || fail("restore", "route_not_shown", "the restore shows no route: a check left failing is unjudged");
        if let Ok((_, route)) = judged
            && (route || left)
            && self.ids(a.n).is_some()
            && let Err(f) = self.verify(a, true).await.and_then(|_| if route { Ok(()) } else { Err(unjudged()) })
        {
            tell!("attempt {}: the verify after the restore: {} {}: {}", a.n, f.phase, f.kind, f.detail);
            let rec = json!({"attempt": a.n, "reason": "restore_check_failed", "verify_failure": f.kind,
                "checks": f.checks, "detail": f.detail});
            self.note("attempt_outstanding", rec);
            return false;
        }
        match judged {
            Ok((outcome, route_verified)) => {
                let holder =
                    reply.ok().and_then(|r| r.holder_name).filter(|_| !matches!(outcome, "restored" | "recovered"));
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
            let judged = v.as_ref().map_err(Fail::clone).and_then(|r| self.items(a.n, r, "reconcile"));
            if let Err(f) = &judged
                && !f.checks.is_empty()
            {
                tell!("reconcile: attempt {}: {} {}: {}", a.n, f.phase, f.kind, f.detail);
            }
            let ready = journal::ready(&self.j.records, a.n, None).cloned();
            let qualifying = self.j.records.iter().any(|r| r["attempt"] == a.n && r["purpose"] == "qualify");
            let resumable = resume && continued.is_none() && !qualifying && matches!(a.state, State::Serving(_));
            if let (true, Ok(v), Some(r), Ok(())) = (resumable, &v, &ready, &judged)
                && serves(v, r)
            {
                say!("reconcile: attempt {} continues: its arm still serves on its boot", a.n);
                self.note("attempt_continued", json!({"attempt": a.n, "arm": r["arm"], "boot_id": r["boot_id"]}));
                (self.serving, self.verified) = (ready, false);
                continued = Some(a);
                continue;
            }
            if a.failure.is_none() && !matches!(a.state, State::Outstanding(_)) {
                // A failing check is why an attempt that could continue does not; any other still names it.
                let lost = fail(
                    "reconcile",
                    "runner_lost",
                    format!("the runner stopped with the attempt {}", a.state.label()),
                );
                let f = match (&v, judged) {
                    (Ok(v), Err(f)) if resumable && ready.as_ref().is_some_and(|r| serves(v, r)) => f,
                    (_, judged) => lost.with_checks(judged),
                };
                self.record(&a, &f);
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

    /// One arm's dry run: the identity and argv its real boot must deliver.
    async fn dry_run(&mut self, a: &Attempt, s: &Setup, arm: &str) -> Result<Identity, Fail> {
        let (hold_s, acquire_timeout_s) = (s.hold_s, self.t.acquire_s);
        let req = BootRequest { arm: arm.into(), call: 0, dry_run: true, hold_s, acquire_timeout_s };
        let r = self.call(a, Verb::Boot, Some(req)).await?;
        if let Some(x) = &r.refused {
            let (value, supported) = (&x.value, json!(x.supported));
            let detail = format!("{arm} would force {} {value}, outside the engine's supported {supported}", x.param);
            return Err(fail("dry_run", "forced_unsupported", detail));
        }
        let forced = r.forced.clone().unwrap_or_default();
        if !forced.is_empty() {
            say!("dry run {arm}: {} forced value(s)", forced.len());
            tell!("dry run {arm}: forces {}", json!(forced));
        }
        // A continued attempt keeps what its journal settled: a reading of this arm that confirmed the value (the
        // boot's included), or the `forced_unconfirmed` record that already named it.
        let settled = |p: &String, want: &Value| {
            self.j.records.iter().filter(|r| r["attempt"] == a.n).any(|r| match r["kind"].as_str() {
                Some("forced_unconfirmed") => {
                    r["arm"] == arm && r["params"].as_array().is_some_and(|x| x.contains(&json!(p)))
                }
                _ => {
                    let (s, read) = (&r["reply"]["serving"], &r["reply"]["effective"][p]);
                    let mine = r["result"] == "reply" && s["kind"] == "arm" && s["id"] == arm;
                    mine && !read.is_null() && same_value(read, want)
                }
            })
        };
        let forced = forced.iter().map(|(p, v)| (p.clone(), (v.clone(), settled(p, v)))).collect();
        self.forced.insert(arm.into(), forced);
        r.identity().ok_or_else(|| fail("dry_run", "adapter_unknown", "no identity"))
    }

    /// A forced value the engine reports otherwise: a known effective value must equal the arm's dry-run `forced`,
    /// and one that does confirms it; one still null or absent (not observable yet) is checked again at the next verify.
    fn effective(&mut self, arm: &str, r: &Reply, phase: &'static str) -> Result<(), Fail> {
        let (Some(forced), Some(effective)) = (self.forced.get_mut(arm), &r.effective) else { return Ok(()) };
        for (p, (want, confirmed)) in forced.iter_mut() {
            match effective.get(p).filter(|v| !v.is_null()) {
                Some(got) if !same_value(got, want) => {
                    let detail = format!("{arm} forces {p} {want}, the engine reports {got}");
                    return Err(fail(phase, "forced_not_effective", detail));
                }
                Some(_) => *confirmed = true,
                None => {}
            }
        }
        Ok(())
    }

    /// After the verify that follows the arm's first block: each forced value no reading confirmed is journaled
    /// `forced_unconfirmed`, once, with its count on stdout and its names on stderr. Not a blocker.
    fn unconfirmed(&mut self, a: &Attempt, arm: &str) {
        let mut open = Vec::new();
        for (p, (_, confirmed)) in self.forced.get_mut(arm).into_iter().flatten() {
            if !std::mem::replace(confirmed, true) {
                open.push(p.clone());
            }
        }
        if !open.is_empty() {
            say!("{arm}: {} forced value(s) unconfirmed after its first block", open.len());
            tell!("{arm}: no effective reading of {}", open.join(", "));
            self.note("forced_unconfirmed", json!({"attempt": a.n, "arm": arm, "params": open}));
        }
    }

    /// The pre-run `serving` as evidence, then each arm's dry run. On one boot both arms must report one image, as
    /// verdict reads a boot id: refused before the lease otherwise.
    async fn dry_runs(&mut self, a: &Attempt, s: &Setup) -> Result<Vec<(String, Identity)>, Fail> {
        // A continued attempt's lease may be lost by now.
        let v = self.call(a, Verb::Verify, None).await?;
        self.held(a.n, &v, "verify")?;
        let mut promised = Vec::new();
        for arm in [&s.plan.inputs.base, &s.plan.inputs.candidate] {
            promised.push((arm.clone(), self.dry_run(a, s, arm).await?));
        }
        let (base, candidate) = (&promised[0].1.image_digest, &promised[1].1.image_digest);
        if s.plan.inputs.boot_layout == Layout::SameBoot && base != candidate {
            let detail = format!("same-boot arms report images {base} and {candidate}: one process serves one image");
            return Err(fail("dry_run", "image_mismatch", detail));
        }
        self.promised = promised.clone();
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
        self.effective(arm, &r, "boot")?;
        let boot_log_text = r.boot_log.as_deref().and_then(|log| read_boot_log(&self.adapter.dir, log));
        let ready_s = boot_log_text.as_deref().and_then(|text| crate::bootaudit::audit(text).phases.ready_s);
        if let Some(text) = &boot_log_text {
            let log_path = self.dir.join("qualify").join(format!("{}-{arm}-boot.log", a.n));
            if let Some(parent) = log_path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(log_path, text);
        }
        let ready = json!({"attempt": a.n, "arm": arm, "boot_id": boot_id, "image_digest": got.image_digest,
            "argv_sha256": argv_sha256(&got.argv), "model": got.model, "base_url": r.base_url,
            "api_key_env": r.api_key_env, "priced": priced, "wall_s": round3(took), "waited_s": r.waited_s,
            "ready_s": ready_s});
        self.note("arm_ready", ready.clone());
        (self.serving, self.verified) = (Some(ready), false);
        Ok(())
    }

    /// The attempt still serves its journaled arm on its journaled boot: checked after each boot, before each block
    /// and after the last. A lease expired or released is lost ([`Runner::held`]), then a failing check refuses, which
    /// keeps a wrong arm beside it in its detail; then any other arm is the wrong arm, refused.
    async fn verify_arm(&mut self, a: &Attempt) -> Result<(), Fail> {
        let Some(ready) = self.serving.clone() else { return Ok(()) };
        let v = self.call(a, Verb::Verify, None).await?;
        let (s, arm, boot) = (&v.serving, &ready["arm"], &ready["boot_id"]);
        let detail = format!("verify shows {:?} {:?} on {:?}, not {arm} on {boot}", s.kind, s.id, s.boot_id);
        self.held(a.n, &v, "verify").map_err(|f| match serves(&v, &ready) || f.kind == "lease_lost" {
            true => f,
            false => Fail { detail: format!("{}; {detail}", f.detail), ..f },
        })?;
        if !serves(&v, &ready) {
            return Err(fail("verify", "wrong_arm", detail));
        }
        self.effective(ready["arm"].as_str().unwrap_or_default(), &v, "verify")?;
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

    /// A new attempt under a new lease key `<run>.<nonce>.<attempt>`, journaled before its first call: `measure` (the
    /// conformance run or the blocks) or `qualify`. Err: the exit when it cannot be opened.
    fn open(&mut self, s: &Setup, purpose: &str) -> Result<Attempt, i32> {
        let h = self.j.header();
        let (Ok(done), Some(run), Some(nonce)) =
            (journal::attempts(&self.j.records), h["run"].as_str(), h["nonce"].as_str())
        else {
            tell!("invalid input: the journal has no run id or nonce, or its attempts cannot be read");
            return Err(EXIT_REFUSED);
        };
        let n = done.len() as u64 + 1;
        // The nonce keeps keys unique across run directories that share a name.
        let lease = format!("{run}.{nonce}.{n}");
        let a = Attempt { n, lease, state: State::Open, seq: 0, failure: None };
        // A reconciled lease's remaining hold and arm are not this one's.
        (self.hold, self.serving, self.verified) = (None, None, false);
        let preflight = match (purpose, s.pairs) {
            ("qualify", _) => "by the gate",
            (_, 0) => "not run: --pairs 0 boots each arm without it",
            _ => "each arm",
        };
        say!("attempt {n} ({purpose}): hold {} s (from the {}); preflight {preflight}", s.hold_s, s.hold_from);
        let opened = json!({"attempt": n, "lease": a.lease, "purpose": purpose, "hold_s": s.hold_s,
            "hold_from": s.hold_from, "pairs": s.pairs});
        self.note("attempt_opened", opened).map(|_| a).ok_or(EXIT_INCOMPLETE)
    }

    /// The attempt's failure: enums on stdout, the detail on stderr and in the journal (its first is kept).
    fn failed(&mut self, a: &Attempt, f: &Fail) {
        tell!("attempt {}: {} {}: {}", a.n, f.phase, f.kind, f.detail);
        say!("attempt {}: failure {} {}", a.n, f.phase, f.kind);
        self.record(a, f);
    }

    /// The failure record, with the ids of the checks that failed.
    fn record(&mut self, a: &Attempt, f: &Fail) {
        let mut rec = json!({"attempt": a.n, "phase": f.phase, "failure": f.kind, "detail": f.detail});
        if !f.checks.is_empty() {
            rec["checks"] = json!(f.checks);
        }
        self.note("failure", rec);
    }

    /// Closes an attempt without restoring the daily (`--keep-down` on clean success), recording `kept_down` in the
    /// journal so a chained next experiment can start immediately.
    pub(super) fn keep_down_close(&mut self, a: &Attempt) -> bool {
        say!("attempt {}: kept_down (daily restore skipped by --keep-down)", a.n);
        let closed = json!({"attempt": a.n, "outcome": "kept_down", "route_verified": false, "kept_down": true});
        self.note("attempt_closed", closed);
        !self.broken
    }

    /// One attempt, new or the one reconcile continued: the conformance run or the blocks, score on a PASS and, one
    /// boot per arm, qualification on the candidate's live boot; then a restore on every path (skipped only on clean
    /// success when `--keep-down` is set). `pre` is a stop found before any step, with which a continued attempt is
    /// restored. A measuring run ends in [`Runner::conclude`].
    async fn attempt(&mut self, s: &Setup, continued: Option<Attempt>, pre: Option<Fail>) -> i32 {
        let a = match continued.map_or_else(|| self.open(s, "measure"), Ok) {
            Ok(a) => a,
            Err(code) => return self.finish(code, None),
        };
        let outcome = match pre {
            Some(f) => Err(f),
            None if s.pairs == 0 => self.conform(&a, s).await.map(|()| Measured::Complete),
            None => self.measure_all(&a, s).await,
        };
        let outcome = outcome.and_then(|m| self.score(s).map(|()| m));
        if let Ok(m) = outcome
            && s.qualify
            && s.plan.inputs.boot_layout == Layout::OneBootPerArm
            && self.qualification.is_none()
            && self.eligible(s, m)
            && let Err(f) = self.qualify_here(&a, s).await
        {
            self.failed(&a, &f);
        }
        if let Err(f) = &outcome {
            self.failed(&a, f);
        }
        // Only skip the final restore when `--keep-down` is set AND the run finished cleanly (success) with no signal,
        // error, failure, or pending same-boot qualification attempt that needs a fresh lease.
        let needs_same_boot_qualify = s.pairs > 0
            && s.qualify
            && s.plan.inputs.boot_layout == Layout::SameBoot
            && self.qualification.is_none()
            && matches!(outcome, Ok(m) if self.eligible(s, m));
        let clean_success = matches!(outcome, Ok(Measured::Complete))
            && !self.interrupted
            && self.sig.pending().is_none()
            && !self.broken
            && self.aborted.is_none()
            && self.qualification != Some(false)
            && (s.pairs == 0
                || (self.look.as_ref().is_some_and(|v| v.outcome == Outcome::Pass)
                    && s.plan.decision.readiness == "decidable"));
        let clean = if s.keep_down && clean_success && !needs_same_boot_qualify {
            self.keep_down_close(&a)
        } else {
            self.restore(&a).await
        };
        if let Some(x) = journal::attempts(&self.j.records).ok().and_then(|v| v.into_iter().find(|x| x.n == a.n)) {
            say!("attempt {}: {} (seq {})", a.n, x.state.label(), x.seq);
        }
        if s.pairs > 0 {
            return self.conclude(s, outcome).await;
        }
        let code = match (&outcome, clean) {
            (_, false) => EXIT_OUTSTANDING,
            (Err(f), true) if f.refused() => EXIT_REFUSED,
            (Err(_), true) => EXIT_INCOMPLETE,
            (Ok(_), true) => EXIT_OK,
        };
        self.finish(code, None)
    }

    /// No attempt the journal shows outstanding, and the journal whole.
    fn clean(&self) -> bool {
        let attempts = journal::attempts(&self.j.records);
        !self.broken && attempts.is_ok_and(|v| v.iter().all(|a| !matches!(a.state, State::Outstanding(_))))
    }

    /// A measuring run's end, after its attempt's restore or with no lease when its blocks already decide: the
    /// measurement's state, qualification when eligible and asked (same boot, or a candidate boot that is gone: the
    /// candidate alone on a new lease, once the cleanup is clear), the report, and the exit by the first matching row.
    async fn conclude(&mut self, s: &Setup, outcome: Result<Measured, Fail>) -> i32 {
        let m = match &outcome {
            Ok(m) => *m,
            // The hold ran out after a look: a stop, the last look's MORE; before any look, incomplete.
            Err(f) if f.kind == "hold_exhausted" && self.look.is_some() => Measured::Hold,
            Err(f) if f.refused() => Measured::Refused,
            Err(_) => Measured::Incomplete,
        };
        let eligible = self.eligible(s, m);
        if eligible && s.qualify && self.qualification.is_none() && self.aborted.is_none() {
            if self.interrupted {
                self.aborted = Some("interrupted");
            } else if self.clean() {
                self.qualify_attempt(s).await;
            }
        } else if s.qualify && !eligible {
            tell!("qualification not run: the candidate is not eligible");
        }
        let (verdict, decidable) = (self.look.as_ref().map(|v| v.outcome), s.plan.decision.readiness == "decidable");
        let code = match (m, self.qualification, verdict) {
            _ if !self.clean() => EXIT_OUTSTANDING,
            (Measured::Incomplete, ..) => EXIT_INCOMPLETE,
            _ if self.aborted.is_some_and(|k| HOST_REFUSALS.contains(&k)) => EXIT_REFUSED,
            _ if self.aborted.is_some() => EXIT_INCOMPLETE,
            (Measured::Refused, ..) => EXIT_REFUSED,
            (_, Some(false), _) => EXIT_QUALIFY_FAILED,
            (_, _, Some(Outcome::Fail | Outcome::Void)) => EXIT_FAIL,
            (_, _, Some(Outcome::Pass)) if !decidable => EXIT_FAIL,
            (_, _, Some(Outcome::More)) => EXIT_MORE,
            (Measured::Complete, _, Some(Outcome::Pass)) => EXIT_OK,
            _ => EXIT_INCOMPLETE,
        };
        // A boot that is gone strands its blocks: a stale arm, or what the resume matrix cannot complete, ends the run.
        let next = match (code, &outcome) {
            (EXIT_OUTSTANDING, _) => Some("clear_cleanup"),
            // A qualification stopped before its judgement is retried by a later run, unless the candidate is stale.
            _ if self.aborted == Some("stale_arm") => Some("new_run"),
            _ if eligible && self.qualification.is_none() => Some("qualify"),
            (EXIT_REFUSED, Err(f)) if f.kind == "floor_missing" => Some("calibrate_floor"),
            (EXIT_REFUSED | EXIT_INCOMPLETE, Err(f)) if ["stale_arm", "stranded"].contains(&f.kind) => Some("new_run"),
            (EXIT_REFUSED | EXIT_INCOMPLETE, _) => self.stranded(s, None).err().map(|_| "new_run"),
            (EXIT_MORE, _) => Some("new_run"),
            _ => None,
        };
        let qualification = self.qualification.map_or("not_run", |q| if q { "passed" } else { "failed" });
        let (measurement, stopped_by) = m.label();
        self.write_report(s, &report::Status { measurement, stopped_by, qualification, eligible, next });
        self.finish(code, next)
    }

    /// Journals and prints the exit, and the next action when this run knows it (with `qualify`, how on stderr).
    fn finish(&mut self, code: i32, next: Option<&str>) -> i32 {
        let kept_down = journal::attempts(&self.j.records)
            .ok()
            .and_then(|v| v.last().map(|a| a.state == State::Closed("kept_down".into())))
            .unwrap_or(false);
        let mut rec = json!({"exit": code, "next": next});
        if kept_down {
            rec["kept_down"] = true.into();
        }
        self.note("run_finished", rec);
        let code = if self.broken { EXIT_OUTSTANDING } else { code };
        if let Some(next) = next {
            say!("next: {next}");
        }
        if next == Some("qualify") {
            tell!("next step: the same command with --qualify");
        }
        say!("exit {code}");
        code
    }
}

/// Boot log text returned by a boot: its inline text, or a file the adapter wrote under `RUN/adapter/`.
fn read_boot_log(dir: &Path, log: &str) -> Option<String> {
    let rel = Path::new(log);
    let local = !log.contains('\n') && rel.components().all(|c| matches!(c, std::path::Component::Normal(_)));
    match dir.join(rel) {
        file if local && file.is_file() => std::fs::read_to_string(file).ok(),
        _ => Some(log.to_string()),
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
        promised: Vec::new(),
        forced: BTreeMap::new(),
        look: None,
        inputs: Vec::new(),
        files: Vec::new(),
        scored: None,
        qualification: None,
        aborted: None,
    };
    r.qualification = r.j.records.iter().find(|x| x["kind"] == "qualified").map(|x| x["status"] == "passed");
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
    // Blocks that already decide, or every requested block measured, end the run here: no lease.
    if continued.is_none() && s.pairs > 0 && !r.interrupted && r.paired(&s) {
        let looked = r.look(&s);
        let decided = looked.is_err() || r.look.as_ref().is_some_and(|v| v.outcome != Outcome::More);
        if decided || r.pending(&s) == 0 {
            say!("the measured blocks are read: nothing to boot");
            let read = looked.and_then(|()| r.score(&s)).map(|()| Measured::Complete);
            return r.conclude(&s, read).await;
        }
    }
    // Staleness the journal predicts, before any lease: blocks a gone boot stranded end the run (zero boots).
    let pre = match r.stranded(&s, continued.as_ref().map(|c| c.n)) {
        _ if r.interrupted => Some(fail("reconcile", "interrupted", "a signal during reconcile")),
        Err(e) => Some(fail("reconcile", "stranded", e)),
        Ok(()) => None,
    };
    match (continued, pre) {
        (None, Some(f)) => {
            tell!("refused: {}", f.detail);
            r.conclude(&s, Err(f)).await
        }
        (c, pre) => r.attempt(&s, c, pre).await,
    }
}

/// `experiment status`: offline and read-only (it ignores a torn tail and only probes the lock). Each attempt's
/// state, the outstanding cleanup and the next action on stdout (the last run's own when it named one: `qualify`,
/// `new_run`, `calibrate_floor`; `none` after a decided run); failure details on stderr. Exits 0; 5 with cleanup outstanding or an attempt a gone runner left open; 2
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
    let kept_down = attempts.last().is_some_and(|a| a.state == State::Closed("kept_down".into()));
    say!("outstanding: {outstanding}");
    if kept_down {
        say!("kept_down: true");
    }
    if open > 0 && !live {
        // A crashed runner: the host may still be held until a reconcile restores it.
        say!("reconcile needed: {open} attempt(s) left open");
    }
    if torn > 0 && !live {
        say!("torn tail: {torn} bytes, dropped by the next run");
    }
    let last = records.iter().rev().find(|r| r["kind"] == "run_finished");
    let (last_exit, last_next) = (last.and_then(|r| r["exit"].as_i64()), last.and_then(|r| r["next"].as_str()));
    let conformance = records.iter().rev().find(|r| r["kind"] == "attempt_opened").is_some_and(|r| r["pairs"] == 0);
    let next = match () {
        _ if live => "wait_for_runner",
        _ if outstanding > 0 => "clear_cleanup",
        _ if attempts.iter().any(|a| !matches!(a.state, State::Closed(_))) => "reconcile",
        _ if conformance && last_exit == Some(0) => "next_block",
        _ => last_next.unwrap_or(if matches!(last_exit, Some(0 | 1 | 6)) { "none" } else { "run" }),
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
            "budget_minutes": 60.0, "seed": "runner-seed"});
        let components = [c("measurement.base", 10.0, "block"), c("measurement.candidate", 20.0, "block")];
        let components =
            [&components[..], &[c("boot.base", 60.0, "run"), c("switch", 5.0, "switch"), c("restore", 30.0, "run")]]
                .concat();
        let total = json!({"known_s": 0.0, "unknown": [], "lower_bound": false});
        let mut plan = json!({"schema": PLAN_SCHEMA, "tool_build": "t", "inputs": inputs,
            "decision": {"readiness": "decidable"}, "cells": [], "blocks": {"class": "identical", "order": []},
            "coverage": {"share": 1.0, "status": "complete", "uncovered": []},
            "estimate": {"pairs_low": 3, "pairs_high": 12, "components": components, "low": total, "high": total}});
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
