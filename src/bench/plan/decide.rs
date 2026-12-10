//! Selection, readiness and the one next action.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

use super::cost::ShapeCost;
use super::evidence::{Observed, Statistics, deciding};
use super::floors::Calibration;
use super::table::{
    Cache, CellRequest, CellStatistic, Prompts, Row, RowState, class_statistic, command, preparation, restate, row,
    verdict_statistic, wire,
};
use super::{Fault, Layout, PlanInputs, Readiness, Severity, fault, round6};
use crate::bench::receipt::ChangeClass;
use crate::bench::verdict::Statistic;
use crate::http::round3;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CellRecord {
    pub shape: String,
    pub selected: bool,
    pub selection: String,
    pub guard: bool,
    pub weight: Option<f64>,
    pub share: Option<f64>,
    pub prompts: Prompts,
    pub cache: Cache,
    pub cache_preparation: &'static str,
    pub statistic: CellStatistic,
    pub runner: Runner,
    pub class: Option<ChangeClass>,
    pub deciding_statistic: Option<Statistic>,
    pub passes: Option<usize>,
    pub assumed_log_ratio: Option<f64>,
    pub effect_s_per_request_hour: Option<f64>,
    pub cost_per_block: ArmCosts,
    pub observed: Vec<Observed>,
    pub readiness: Readiness,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Runner {
    pub row: u8,
    pub state: RowState,
    pub command: Option<String>,
    pub reason: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ArmCosts {
    pub base: ShapeCost,
    pub candidate: ShapeCost,
}

/// Cells chosen besides the kept ones: the two or three most likely to move the objective.
const MAX_SELECTED: usize = 3;

/// A requested cell as the plan reads it.
pub(super) struct Cell {
    pub req: CellRequest,
    pub row: Row,
    pub class: Option<ChangeClass>,
    /// What verdict decides this shape on: the evidence's `ShapeVerdict.statistic`, else the row class's.
    pub deciding: Option<Statistic>,
    pub weight: Option<f64>,
    pub effect: Option<f64>,
    pub cost: [ShapeCost; 2],
    /// Kept with `--keep` whatever its weight.
    pub guard: bool,
    pub selected: bool,
    pub selection: String,
    pub readiness: Readiness,
}

impl Cell {
    fn cost(&self) -> Option<f64> {
        self.cost[0].seconds.zip(self.cost[1].seconds).map(|(b, c)| b + c)
    }
    /// The statistic a floor for this shape must be bound to: what verdict decides a decidable row on, else the
    /// cell's own (its decidable row is the one to restate to), else the class's.
    pub fn required(&self) -> Option<Statistic> {
        match self.row.state {
            RowState::Decidable => self.deciding,
            _ => verdict_statistic(self.req.statistic).or(self.class.map(class_statistic)),
        }
    }
}

/// The requested cells in profile order, each with its row, class, deciding statistic, weight, effect and cost, and
/// its row's fault; then selected.
pub(super) fn cells(
    i: &PlanInputs,
    statistics: &Statistics,
    run_costs: &[[ShapeCost; 2]],
    assume: &BTreeMap<String, f64>,
    faults: &mut Vec<Fault>,
) -> Vec<Cell> {
    let mut cells: Vec<Cell> = Vec::new();
    for (s, cost) in i.profile.bench.shapes.iter().zip(run_costs) {
        let Some(req) = i.cells.iter().find(|c| c.shape == s.id) else { continue };
        let row = row(req.prompts, req.cache, req.statistic);
        let cls = (row.state != RowState::Unsupported).then(|| row.class(i.fixed_class)).flatten();
        let read = statistics.get(&s.id);
        let deciding = cls.map(|k| read.map_or(class_statistic(k), |r| r.statistic));
        let weight = i.workload.weights.get(&s.id).copied();
        let effect = match (weight, assume.get(&s.id)) {
            (None, _) => Some(0.0),
            (Some(w), Some(a)) => Some(round3((w * (1.0 - (-a).exp())).abs())),
            (Some(_), None) => None,
        };
        match row.state {
            RowState::Unsupported => faults.push(fault("unsupported_combination", Some(&s.id), row.reason, vec![])),
            RowState::Descriptive => faults.push(fault("not_decidable", Some(&s.id), row.reason, vec![])),
            RowState::Decidable => {
                if let Some(r) = read.filter(|r| Some(r.statistic) != verdict_statistic(req.statistic)) {
                    let detail =
                        format!("verdict decided this shape's evidence on {}: {}", wire(&r.statistic), r.reason);
                    faults.push(fault("not_decidable", Some(&s.id), detail, vec![]));
                }
            }
        }
        cells.push(Cell {
            req: req.clone(),
            row,
            class: cls,
            deciding,
            weight,
            effect,
            cost: *cost,
            guard: i.keep.contains(&s.id),
            selected: false,
            selection: String::new(),
            readiness: Readiness::Decidable,
        });
    }
    select(&mut cells);
    cells
}

impl Cell {
    /// The cell as the plan prints it.
    pub fn record(&self, i: &PlanInputs, assumed: Option<f64>, observed: Vec<Observed>) -> CellRecord {
        let total_weight = i.workload.total_weight();
        CellRecord {
            shape: self.req.shape.clone(),
            selected: self.selected,
            selection: self.selection.clone(),
            guard: self.guard,
            weight: self.weight,
            share: self.weight.map(|w| round6(w / total_weight)),
            prompts: self.req.prompts,
            cache: self.req.cache,
            cache_preparation: preparation(self.req.cache),
            statistic: self.req.statistic,
            runner: Runner {
                row: self.row.number,
                state: self.row.state,
                command: command(self.class),
                reason: self.row.reason,
            },
            class: self.class,
            deciding_statistic: self.deciding,
            passes: i.profile.bench.shapes.iter().find(|s| s.id == self.req.shape).map(|s| s.passes),
            assumed_log_ratio: assumed,
            effect_s_per_request_hour: self.effect,
            cost_per_block: ArmCosts { base: self.cost[0], candidate: self.cost[1] },
            observed,
            readiness: self.readiness,
        }
    }
}

/// The cheapest cells whose weighted effect can move the objective, up to [`MAX_SELECTED`], and every kept one. An
/// unknown cost is ranked after every known one; ties go to the larger effect, then the shape id.
fn select(cells: &mut [Cell]) {
    let key = |c: &Cell| (c.cost().is_none(), c.cost().unwrap_or(0.0), -c.effect.unwrap_or(-1.0));
    let mut rank: Vec<usize> = (0..cells.len()).filter(|&k| cells[k].effect != Some(0.0)).collect();
    rank.sort_by(|&x, &y| {
        let (a, b) = (key(&cells[x]), key(&cells[y]));
        let ids = cells[x].req.shape.cmp(&cells[y].req.shape);
        a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.total_cmp(&b.2)).then(ids)
    });
    for c in cells.iter_mut() {
        c.selection = "assumed effect 0 or no workload weight: cannot move the objective".into();
    }
    for (n, &k) in rank.iter().enumerate() {
        let c = &mut cells[k];
        let how = if c.cost().is_some() { "measured cost" } else { "cost unknown, ranked after every known cost" };
        c.selected = n < MAX_SELECTED;
        let below = if c.selected { String::new() } else { format!(", below the {MAX_SELECTED} cheapest") };
        c.selection = format!("rank {} of {} ({how}){below}", n + 1, rank.len());
    }
    for c in cells.iter_mut().filter(|c| c.guard) {
        c.selection = format!("kept (--keep) whatever its weight; {}", c.selection);
        c.selected = true;
    }
}

/// The best score decision a run can reach, and what limits it. Score's `decided` needs one boot, every weighted shape
/// measured (measure runs every profile shape) and no modeled decode term, which only usage on every frame gives.
pub(super) fn objective(i: &PlanInputs, class: Option<ChangeClass>) -> (&'static str, Vec<String>) {
    let bench = &i.profile.bench;
    let w = &i.workload;
    let measured =
        w.weights.iter().filter(|(id, _)| bench.shapes.iter().any(|s| &s.id == *id)).fold(0.0, |a, x| a + x.1);
    let mut limits = Vec::new();
    if bench.continuous_usage {
        limits.push(
            "bench.continuous_usage asks for usage on every frame: when the server sends it, measure models the \
             decode term"
                .to_string(),
        );
    }
    limits.extend((i.layout == Layout::OneBootPerArm).then(|| "one boot per arm".to_string()));
    if measured < w.total_weight() {
        let share = measured / w.total_weight() * 100.0;
        limits.push(format!("the profile's shapes carry {share:.1} % of the workload weight"));
    }
    limits.extend(class.is_none().then(|| "no runnable cell: nothing is measured".to_string()));
    (if limits.is_empty() { "decided" } else { "covered" }, limits)
}

/// What a pre-run `decidable` rests on: a selected cell decided on step time, and across boots every other measured
/// shape, whose floor is bound to its statistic, needs no frames flag to switch it to decode rate; one bound to decode
/// rate because same-class evidence was flagged needs the flag to stay (else verdict decides it on step time).
pub(super) fn conditions(
    i: &PlanInputs,
    cells: &[Cell],
    (class, statistics): (Option<ChangeClass>, &Statistics),
) -> Vec<String> {
    let (step, decode) = (Some(Statistic::StepMsExStalls), Some(Statistic::DecodeTokS));
    let flagged = class.is_some_and(|k| class_statistic(k) != Statistic::DecodeTokS);
    let mut out = Vec::new();
    for id in i.profile.bench.shapes.iter().map(|s| s.id.as_str()) {
        let on = match cells.iter().find(|c| c.req.shape == id && c.selected) {
            Some(c) => c.deciding,
            None if i.layout == Layout::OneBootPerArm => deciding(statistics, class, id),
            None => None,
        };
        if on == step {
            out.push(format!("{id}: no frames flag switches step time to decode rate"));
        } else if on == decode && flagged {
            out.push(format!("{id}: frames stay flagged as in the evidence, so verdict keeps deciding on decode rate"));
        }
    }
    out
}

/// Readiness is verdict-level; score's limit sits beside it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Decision {
    pub readiness: Readiness,
    pub reasons: Vec<String>,
    pub conditional: Vec<String>,
    pub meaning: &'static str,
    pub objective_best: &'static str,
    pub objective_limits: Vec<String>,
}

/// Each cell takes the worst of its own faults, the plan's, any blocking fault of any shape, and any floor fault of a
/// measured shape no selected cell names: measure has no shape filter, so the run measures every profile shape and
/// verdict reads them all. A `decidable` plan prints the `conditions` it rests on.
pub(super) fn decide(
    cells: &mut [Cell],
    faults: &[Fault],
    conditions: Vec<String>,
    (objective_best, objective_limits): (&'static str, Vec<String>),
) -> Decision {
    let chosen: BTreeSet<String> = cells.iter().filter(|c| c.selected).map(|c| c.req.shape.clone()).collect();
    let applies = |f: &Fault, shape: &str| {
        let elsewhere =
            |s: &str| f.severity == Severity::Blocking || (f.code.starts_with("floor_") && !chosen.contains(s));
        f.shape.as_deref().is_none_or(|s| s == shape || elsewhere(s))
    };
    for c in cells.iter_mut() {
        c.readiness = match faults.iter().filter(|f| applies(f, &c.req.shape)).map(|f| f.severity).max() {
            Some(Severity::Blocking) => Readiness::Blocked,
            Some(Severity::Design) => Readiness::Descriptive,
            _ => Readiness::Decidable,
        };
    }
    let readiness = cells.iter().filter(|c| c.selected).map(|c| c.readiness).max().unwrap_or(Readiness::Blocked);
    let mut reasons: Vec<String> = faults
        .iter()
        .filter(|f| f.severity > Severity::Info && (chosen.iter().any(|s| applies(f, s)) || chosen.is_empty()))
        .map(|f| f.shape.as_ref().map_or_else(|| f.code.to_string(), |s| format!("{} {s}", f.code)))
        .collect();
    reasons.dedup();
    let conditional = if readiness == Readiness::Decidable { conditions } else { Vec::new() };
    Decision {
        readiness,
        reasons,
        conditional,
        meaning: "verdict-level: whether verdict can decide every selected shape; not a measurement decision",
        objective_best,
        objective_limits,
    }
}

/// The one action, with what it buys.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Next {
    pub action: &'static str,
    pub detail: String,
    pub buys: &'static str,
}

/// One action, the first that applies in a fixed order.
pub(super) fn next_action(
    cells: &[Cell],
    faults: &[Fault],
    costs: &BTreeMap<String, f64>,
    calibration: Option<&Calibration>,
) -> Next {
    let has = |code: &str| faults.iter().any(|f| f.code == code);
    let next = |action, detail: String, buys| Next { action, detail, buys };
    if has("sampler_drift") || has("history_drift") {
        let detail = "rerun both arms on identical frozen inputs with a common sampler and fixed token budgets, which \
                      needs a replay runner this tool does not have yet";
        return next(
            "confirm_pinned",
            detail.into(),
            "a fixed-work comparison; no verdict or promotion from this evidence",
        );
    }
    if faults.iter().any(|f| f.code == "evidence_incomparable" && f.severity == Severity::Blocking) {
        let detail = "measure both arms again in one run directory, with one class and seed";
        return next("remeasure", detail.into(), "blocks verdict can pair");
    }
    if has("over_budget") {
        return next(
            "stop",
            "the known part of the first look exceeds the budget".into(),
            "no look that cannot finish",
        );
    }
    if has("nothing_selected") {
        let detail = "name a cell of a weighted shape with a nonzero --assume, or keep one with --keep";
        return next("select_cell", detail.into(), "a run that can move the objective");
    }
    let limited = |c: &&Cell| {
        let own = |f: &Fault| f.shape.as_ref() == Some(&c.req.shape) && f.severity == Severity::Design;
        faults.iter().any(|f| own(f) && !f.code.starts_with("floor_"))
    };
    let restate: Vec<String> = cells
        .iter()
        .filter(|c| c.selected)
        .filter(limited)
        .map(|c| {
            let id = &c.req.shape;
            match if c.row.state == RowState::Decidable { c.deciding } else { verdict_statistic(c.req.statistic) } {
                Some(s) => format!("{id}={}", restate(s)),
                None => {
                    format!("drop {id} or keep it descriptive: no decidable row measures {}", wire(&c.req.statistic))
                }
            }
        })
        .collect();
    if !restate.is_empty() {
        let buys = "rows verdict decides on; across boots their floors still need a binding, priced under calibration";
        return next("restate_cell", format!("restate {}", restate.join("; ")), buys);
    }
    if faults.iter().any(|f| f.code.starts_with("floor_")) {
        if let Some(s) = costs.get("switch") {
            let detail = format!("plan again with --boot-layout same-boot: both arms in one process, {s} s per switch");
            return next("same_boot_switch", detail, "no floor: boot variance cancels within every pair");
        }
        let (boots, blocks, text) = calibration.map_or(("null".into(), "null".into(), "unpriced"), |c| {
            (c.boots.to_string(), c.blocks_per_boot.to_string(), c.total.text.as_str())
        });
        let detail = format!(
            "measure the base build on {boots} boots, {blocks} blocks each with this seed, and give each shape's boot \
             floor its calibration binding ({text})"
        );
        return next("calibrate_floor", detail, "a bound floor per shape, which one boot per arm needs to decide");
    }
    let unknown = faults.iter().filter(|f| f.code == "cost_unknown").flat_map(|f| f.keys.iter().map(String::as_str));
    let (measure, declare): (Vec<&str>, Vec<&str>) = unknown.partition(|n| n.starts_with("measurement."));
    if !measure.is_empty() || !declare.is_empty() {
        // `--cost` takes boot, switch and restore only: measurement comes from blocks.
        let mut detail = Vec::new();
        detail.extend((!declare.is_empty()).then(|| format!("audit or declare {}", declare.join(", "))));
        detail.extend(
            (!measure.is_empty()).then(|| format!("measure one block per arm (evidence) for {}", measure.join(", "))),
        );
        return next("supply_cost", detail.join("; "), "a total and a budget answer");
    }
    next("run", "measure the planned blocks in the printed arm order, then verdict and score".into(), "the first look")
}
