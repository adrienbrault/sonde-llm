//! `sonde-llm plan`: an offline plan for a paired comparison, written before any GPU time. From the profile, a private
//! workload profile, declared costs and optional evidence (measure blocks, declared legacy pairs) it says which cells a
//! run can decide, what it costs, which faults stand and the one next action. It adds selection and readiness checks
//! only: decisions stay with [`verdict`], weights with [`score`], statistics with [`crate::stats`]. Inert: it reads the
//! bytes it is given and opens no socket. Its output carries labels, shape ids, hashes and numbers, never a path,
//! model, boot id or free text from an input.
//!
//! [`verdict`]: crate::bench::verdict

mod cost;
mod decide;
mod evidence;
mod floors;
mod legacy;
mod markdown;
mod table;

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

pub use cost::{BlockOrder, BlockRow, Component, Estimate, PlannedBlocks, ShapeCost, Total};
pub use decide::{ArmCosts, CellRecord, Decision, Next, Runner};
pub use evidence::{EvidenceRecord, FileRecord, Observed, ScoreRead, ShapeRead};
pub use floors::{Boots, Calibration, FloorRecord, shape_sha256};
pub use legacy::LEGACY_PAIR_SCHEMA;
pub use markdown::to_markdown;
pub use table::{Cache, CellRequest, CellStatistic, Layout, Prompts, Row, RowState, row};

use super::measure::key_hashes;
use super::receipt::{Block, ChangeClass, valid_variant};
use super::score::{self, Objective, sha256_bytes};
use crate::http::round3;
use crate::schema::TOOL_BUILD;

pub const PLAN_SCHEMA: &str = "sonde-llm/experiment-plan/v1";
const NO_INTERVAL: &str = "descriptive: no interval";

/// Everything a plan is made from; the caller reads the files and keeps their paths.
#[derive(Debug, Clone)]
pub struct PlanInputs {
    pub profile: crate::schema::TargetProfile,
    pub profile_bytes: Vec<u8>,
    pub workload: score::Profile,
    pub workload_bytes: Vec<u8>,
    pub base: String,
    pub candidate: String,
    pub objective: Objective,
    pub margin_s_per_request_hour: Option<f64>,
    pub layout: Layout,
    pub budget_minutes: f64,
    pub seed: String,
    pub cells: Vec<CellRequest>,
    /// `--fixed-class`: the class of fixed-prompt rows, identical or kernel.
    pub fixed_class: Option<ChangeClass>,
    pub base_image_digest: Option<String>,
    /// `--boot-audit ARM=FILE`: the arm and the file's bytes (an audit JSON or a raw log).
    pub boot_audits: Vec<(String, Vec<u8>)>,
    pub costs: Vec<(String, f64)>,
    /// Evidence files: a name for error messages only, and the bytes.
    pub evidence: Vec<(String, Vec<u8>)>,
    pub assume: Vec<(String, f64)>,
    /// `--keep SHAPE`: cells selected whatever their weight (`guard: true` in the plan, never `verdict --guard`).
    pub keep: Vec<String>,
    /// The plan's only clock reading; tests pass it frozen.
    pub created_utc: String,
}

/// How much a fault limits the cells it touches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Design,
    Blocking,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Readiness {
    Decidable,
    Descriptive,
    Blocked,
}

impl Readiness {
    /// 0 decidable, 1 descriptive or blocked; invalid input is 2 before any plan exists.
    pub fn exit_code(self) -> i32 {
        i32::from(self != Readiness::Decidable)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Fault {
    pub code: &'static str,
    pub severity: Severity,
    /// The shape it touches; absent for the whole plan.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shape: Option<String>,
    pub detail: String,
    /// Binding keys, sampler keys, evidence hashes or cost components it names.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub keys: Vec<String>,
}

fn fault(code: &'static str, shape: Option<&str>, detail: impl Into<String>, keys: Vec<String>) -> Fault {
    let severity = match code {
        "sampler_drift" | "history_drift" | "evidence_incomparable" | "over_budget" | "nothing_selected" => {
            Severity::Blocking
        }
        "unsupported_combination"
        | "not_decidable"
        | "floor_missing"
        | "floor_binding_missing"
        | "floor_binding_mismatch" => Severity::Design,
        _ => Severity::Info,
    };
    Fault { code, severity, shape: shape.map(str::to_string), detail: detail.into(), keys }
}

fn round6(x: f64) -> f64 {
    (x * 1e6).round() / 1e6
}

/// `sonde-llm/experiment-plan/v1`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Plan {
    pub schema: &'static str,
    pub tool_build: &'static str,
    pub created_utc: String,
    pub inputs: Echo,
    pub decision: Decision,
    pub cells: Vec<CellRecord>,
    pub blocks: PlannedBlocks,
    pub coverage: Coverage,
    pub boots: Boots,
    pub faults: Vec<Fault>,
    pub limits: BTreeSet<String>,
    pub estimate: Estimate,
    pub next: Next,
    pub evidence: EvidenceRecord,
}

/// The inputs as hashes, labels and numbers: no path and no file content.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Echo {
    pub profile_sha256: String,
    pub workload_sha256: String,
    pub shapes_sha256: String,
    pub request_sha256: String,
    pub verdict_sha256: String,
    pub base: String,
    pub candidate: String,
    pub objective: Objective,
    pub margin_s_per_request_hour: Option<f64>,
    pub boot_layout: Layout,
    pub budget_minutes: f64,
    pub seed: String,
    pub fixed_class: Option<ChangeClass>,
    pub base_image_digest_given: bool,
    pub cells: Vec<String>,
    /// `--keep` shapes.
    pub guards: BTreeSet<String>,
    pub assume: BTreeMap<String, f64>,
    pub costs: BTreeMap<String, f64>,
    pub boot_audits: Vec<AuditRecord>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AuditRecord {
    pub arm: String,
    pub sha256: String,
    pub ready_s: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Coverage {
    pub total_weight: f64,
    pub covered_weight: f64,
    pub share: f64,
    pub status: &'static str,
    pub uncovered: Vec<String>,
}

/// The plan and its readiness, or why these inputs make none (exit 2).
pub fn plan(i: &PlanInputs) -> Result<(Plan, Readiness), String> {
    let class = validate(i)?;
    let bench = &i.profile.bench;
    let rule = &bench.verdict;
    let (shapes_sha256, request_sha256, verdict_sha256) = key_hashes(&i.profile);
    let costs: BTreeMap<String, f64> = i.costs.iter().cloned().collect();
    let assume: BTreeMap<String, f64> = i.assume.iter().cloned().collect();
    let mut faults = Vec::new();
    let mut limits =
        BTreeSet::from(["verdict does not read BootFloor.calibration yet: only this plan checks it".into()]);

    let hashes = [&shapes_sha256, &request_sha256, &verdict_sha256];
    let evidence::Evidence { blocks, own, pairs, mut files } = evidence::read(i, class, hashes)?;
    // This run's own blocks: verdict, statistics, the base build and the planned files read these alone.
    let own_blocks = &blocks[..own];
    for f in files.iter().filter(|f| !f.legacy.is_empty()) {
        let detail = format!("a {} is legacy ({}): read, descriptive only", f.kind, f.legacy.join(", "));
        faults.push(fault("legacy_evidence", None, detail, vec![f.sha256.clone()]));
    }
    let mut record = EvidenceRecord::of("not_run");
    let mut statistics = evidence::Statistics::new();
    if !blocks.is_empty() {
        let detail = "measure prefills every prompt set and runs an untimed warm-up pass: its ttft_s_p50 is warm, the \
                      first timed pass included, never cold";
        faults.push(fault("ttft_warm", None, detail, Vec::new()));
        let keys: BTreeSet<&str> = blocks.iter().flat_map(|x| evidence::mismatch(i, &x.block, class, hashes)).collect();
        if !keys.is_empty() {
            let detail = "the evidence differs from this run: it is judged on its own copied rule and cannot join this \
                          run's directory";
            faults.push(fault("evidence_mismatch", None, detail, keys.iter().map(|k| k.to_string()).collect()));
        }
        record = evidence::read_blocks(i, own_blocks, class, &mut statistics, &mut faults);
    }
    legacy::drift(&pairs, &mut faults, &mut limits);

    // Labels are not receipts: the base build comes from a flag or the base arm's evidence.
    let base_blocks: Vec<&Block> = own_blocks.iter().map(|x| &x.block).filter(|b| b.arm == i.base).collect();
    let base_model = base_blocks.first().map(|b| b.key.model.clone()).or_else(|| i.profile.model.clone());
    let base_image =
        i.base_image_digest.clone().or_else(|| base_blocks.iter().find_map(|b| b.key.image_digest.clone()));

    let total_weight = i.workload.total_weight();
    let run_costs = cost::shape_costs(i, &blocks, class);
    let mut cells = decide::cells(i, &statistics, &run_costs, &assume, &mut faults);
    if !cells.iter().any(|c| c.selected) {
        let detail = "no cell can move the objective: each has an assumed effect 0 or no workload weight, none kept";
        faults.push(fault("nothing_selected", None, detail, vec![]));
    }

    // Pairs: the first look, or the most verdict estimates a selected shape still needs.
    let needed = cells
        .iter()
        .filter(|c| c.selected)
        .filter_map(|c| statistics.get(&c.req.shape).and_then(|r| r.pairs_to_decide))
        .max();
    let (low, pairs_source) = match needed {
        Some(n) => (n.max(rule.min_pairs), "the largest pairs_to_decide verdict estimates from the evidence"),
        None => (rule.min_pairs, "the profile's min_pairs, the first look"),
    };
    let high = rule.max_pairs.max(low);

    let (floors, open_classes) = match i.layout {
        Layout::OneBootPerArm => {
            floors::check(i, &cells, (class, &statistics), (&base_model, &base_image), &mut faults, &mut limits)
        }
        Layout::SameBoot => (Vec::new(), Vec::new()),
    };

    // The estimate: a missing source is unknown, never 0.
    let budget_s = i.budget_minutes * 60.0;
    let components = cost::components(i, &run_costs, class, (low, high), &costs);
    let (low_total, high_total) =
        (cost::total(&components, |c| c.count_low), cost::total(&components, |c| c.count_high));
    let fits = if low_total.known_s > budget_s {
        let detail = format!(
            "the known part of the first look ({:.1} s) exceeds the budget ({budget_s:.0} s)",
            low_total.known_s
        );
        faults.push(fault("over_budget", None, detail, vec![]));
        "no"
    } else if low_total.unknown.is_empty() && !low_total.lower_bound {
        "yes"
    } else {
        "unknown"
    };
    for c in components.iter().filter(|c| c.seconds.is_none()) {
        faults.push(fault("cost_unknown", None, format!("{}: {}", c.name, c.source), vec![c.name.clone()]));
    }
    let calibration = (!open_classes.is_empty())
        .then(|| floors::calibration(i, &blocks, (&open_classes, class), &run_costs, &components));

    // Coverage over the selected shapes, by exact id.
    let chosen: BTreeSet<String> = cells.iter().filter(|c| c.selected).map(|c| c.req.shape.clone()).collect();
    let weight_of =
        |of: &dyn Fn(&str) -> bool| i.workload.weights.iter().filter(|(id, _)| of(id)).fold(0.0, |a, w| a + w.1);
    let covered = weight_of(&|id| chosen.contains(id));
    let uncovered: Vec<String> = i.workload.weights.keys().filter(|id| !chosen.contains(*id)).cloned().collect();
    let share = covered / total_weight;
    if !uncovered.is_empty() {
        let detail = format!("the selected cells cover {:.1} % of the workload weight", share * 100.0);
        faults.push(fault("coverage_partial", None, detail, uncovered.clone()));
    }

    let objective = decide::objective(i, class);
    let conditions = decide::conditions(i, &cells, (class, &statistics));

    faults.sort_by(|a, b| b.severity.cmp(&a.severity).then(a.code.cmp(b.code)).then(a.shape.cmp(&b.shape)));
    let decision = decide::decide(&mut cells, &faults, conditions, objective);
    let readiness = decision.readiness;
    let next = decide::next_action(&cells, &faults, &costs, calibration.as_ref());
    files.sort_by(|a, b| (a.kind, &a.arm, a.block, &a.sha256).cmp(&(b.kind, &b.arm, b.block, &b.sha256)));
    record.files = files;

    // What the blocks show: this run's own, or else the others, never a mix paired by index.
    let shown = if own_blocks.is_empty() { &blocks[..] } else { own_blocks };
    let cell_records: Vec<CellRecord> = cells
        .iter()
        .map(|c| {
            let observed = evidence::observed(shown, i, &c.req.shape).into_iter();
            let observed = observed.chain(legacy::observed(&pairs, &c.req.shape)).collect();
            c.record(i, assume.get(&c.req.shape).copied(), observed)
        })
        .collect();
    let audits = i.boot_audits.iter();
    let audits = audits.map(|(arm, b)| AuditRecord {
        arm: arm.clone(),
        sha256: sha256_bytes(b),
        ready_s: cost::ready_s(b).ok().flatten(),
    });
    let plan = Plan {
        schema: PLAN_SCHEMA,
        tool_build: TOOL_BUILD,
        created_utc: i.created_utc.clone(),
        inputs: Echo {
            profile_sha256: sha256_bytes(&i.profile_bytes),
            workload_sha256: sha256_bytes(&i.workload_bytes),
            shapes_sha256,
            request_sha256,
            verdict_sha256,
            base: i.base.clone(),
            candidate: i.candidate.clone(),
            objective: i.objective,
            margin_s_per_request_hour: i.workload.margin_s_per_request_hour,
            boot_layout: i.layout,
            budget_minutes: i.budget_minutes,
            seed: i.seed.clone(),
            fixed_class: i.fixed_class,
            base_image_digest_given: i.base_image_digest.is_some(),
            cells: i.cells.iter().map(CellRequest::given).collect(),
            guards: i.keep.iter().cloned().collect(),
            assume,
            costs,
            boot_audits: audits.collect(),
        },
        decision,
        cells: cell_records,
        blocks: cost::planned_blocks(i, class, low, &chosen, own_blocks),
        coverage: Coverage {
            total_weight: round6(total_weight),
            covered_weight: round6(covered),
            share: round6(share),
            status: if uncovered.is_empty() { "complete" } else { "partial" },
            uncovered,
        },
        boots: Boots { layout: i.layout, boots_per_arm_per_run: 1, shapes: floors },
        faults,
        limits,
        estimate: Estimate {
            pairs_low: low,
            pairs_high: high,
            pairs_source,
            components,
            low: low_total,
            high: high_total,
            budget_s: round3(budget_s),
            fits_budget: fits,
            calibration,
        },
        next,
        evidence: record,
    };
    Ok((plan, readiness))
}

/// Refuses what no plan can be made from, and returns the run's one class (none when no cell is runnable).
fn validate(i: &PlanInputs) -> Result<Option<ChangeClass>, String> {
    for (what, label) in [("--base", &i.base), ("--candidate", &i.candidate)] {
        if !valid_variant(label) {
            return Err(format!("{what} {label:?} must be letters, digits, `.`, `_`, `+` or `-`"));
        }
    }
    if i.base == i.candidate || i.seed.trim().is_empty() || !(i.budget_minutes.is_finite() && i.budget_minutes > 0.0) {
        return Err("--base and --candidate must differ, --seed be non-empty and --budget-minutes positive".into());
    }
    let w = &i.workload;
    if i.objective != w.objective || i.margin_s_per_request_hour.is_some_and(|m| Some(m) != w.margin_s_per_request_hour)
    {
        let margin = w.margin_s_per_request_hour.map_or("no margin".into(), |m| format!("margin {m}"));
        return Err(format!(
            "--objective and its margin must be the workload profile's ({}, {margin}): score reads the profile",
            w.objective.as_str()
        ));
    }
    if let Some(d) = i.base_image_digest.as_deref().filter(|d| !crate::release::is_digest(d)) {
        return Err(format!("--base-image-digest {d} is not sha256:<64 hex>"));
    }
    if i.fixed_class == Some(ChangeClass::Numerics) {
        return Err("--fixed-class is identical or kernel: numerics draws fresh prompts".into());
    }
    let shapes = &i.profile.bench.shapes;
    let (mut seen, mut classes) = (BTreeSet::new(), Vec::new());
    for c in &i.cells {
        if !shapes.iter().any(|s| s.id == c.shape) || !seen.insert(c.shape.as_str()) {
            return Err(format!("--cell {}: one cell per shape of the profile's bench.shapes", c.shape));
        }
        if c.prompts == Prompts::Fixed && i.fixed_class.is_none() {
            return Err(format!("--cell {} reuses fixed prompts: say --fixed-class identical or kernel", c.shape));
        }
        let r = row(c.prompts, c.cache, c.statistic);
        if let Some(k) = (r.state != RowState::Unsupported).then(|| r.class(i.fixed_class)).flatten()
            && !classes.contains(&k)
        {
            classes.push(k);
        }
    }
    if seen.is_empty() || classes.len() > 1 {
        return Err("name at least one --cell, all of one class: one plan is one run (plan each class apart)".into());
    }
    if let Some(s) = i.keep.iter().chain(i.assume.iter().map(|(s, _)| s)).find(|s| !seen.contains(s.as_str())) {
        return Err(format!("--keep or --assume {s}: name the shape with --cell too"));
    }
    if let Some((s, a)) = i.assume.iter().find(|(_, a)| !a.is_finite()) {
        return Err(format!("--assume {s}={a}: a finite log ratio"));
    }
    let arms = [i.base.as_str(), i.candidate.as_str()];
    let mut names = BTreeSet::new();
    for (name, s) in &i.costs {
        let known = ["switch", "restore"].contains(&name.as_str());
        let ok = known || name.strip_prefix("boot.").is_some_and(|a| arms.contains(&a));
        if !ok || !(s.is_finite() && *s >= 0.0) || !names.insert(name.clone()) {
            return Err(format!("--cost {name}={s}: once each of boot.ARM, switch or restore, in seconds >= 0"));
        }
    }
    let mut audited = BTreeSet::new();
    for (arm, bytes) in &i.boot_audits {
        if !arms.contains(&arm.as_str()) || !audited.insert(arm) || names.contains(&format!("boot.{arm}")) {
            return Err(format!("--boot-audit {arm}: one per arm label, and not beside --cost boot.{arm}"));
        }
        cost::ready_s(bytes).map_err(|e| format!("--boot-audit {arm}: {e}"))?;
    }
    Ok(classes.first().copied())
}
