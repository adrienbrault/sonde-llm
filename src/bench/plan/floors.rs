//! Boot floors against the binding one boot per arm needs, and their calibration, priced apart from the run.

use std::collections::BTreeSet;

use serde::Serialize;
use serde_json::json;

use super::cost::{Component, ShapeCost, Total, shape_cost, total};
use super::decide::Cell;
use super::evidence::{Statistics, deciding};
use super::table::{deciding_class, wire};
use super::{Fault, PlanInputs, fault, round6};
use crate::bench::measure::sha256_json;
use crate::bench::receipt::ChangeClass;
use crate::bench::verdict::Statistic;
use crate::http::round3;
use crate::schema::{BootFloor, ShapeConfig, TOOL_BUILD, TargetProfile};
use crate::stats::rule::floor_upper_bound;

/// sha256 of one shape's definition with the window settings: the floor binding key a subset profile keeps.
pub fn shape_sha256(profile: &TargetProfile, shape: &ShapeConfig) -> String {
    let b = &profile.bench;
    sha256_json(&json!({"shape": shape, "skip_steps": b.skip_steps, "continuous_usage": b.continuous_usage}))
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Boots {
    pub layout: super::Layout,
    pub boots_per_arm_per_run: usize,
    pub shapes: Vec<FloorRecord>,
}

/// The binding a shape's floor needs: its deciding statistic, that statistic's class, the shape's definition hash.
pub(super) type Binding = (Option<Statistic>, Option<ChangeClass>, String);

/// The binding as required: the match keys, whether the base build's model and image are known (never their values),
/// and the provenance a calibration would record.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Required {
    pub statistic: Option<Statistic>,
    pub class: Option<ChangeClass>,
    pub shape_sha256: String,
    pub model: &'static str,
    pub image_digest: &'static str,
    pub seed: String,
    pub blocks: usize,
}

/// One shape's floor: `missing`, `legacy` (shape-only) or `bound`, with what it needs and how it differs.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FloorRecord {
    pub shape: String,
    pub floor: &'static str,
    pub required: Required,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sd: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boots: Option<usize>,
    /// The floor's one-sided upper bound; null when it cannot be computed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bound: Option<Option<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provenance_differs: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mismatched: Option<Vec<String>>,
}

/// Across boots verdict needs a floor for every measured shape, bound to its statistic, class and the base build:
/// each shape's record, and the classes whose floors are still open. A selected cell's floor is bound to the row the
/// cell decides on or is restated to; any other measured shape's to what verdict decides it on in this run (the
/// same-class evidence's statistic, else the class's) and the run's class.
pub(super) fn check(
    i: &PlanInputs,
    cells: &[Cell],
    (class, statistics): (Option<ChangeClass>, &Statistics),
    base: (&Option<String>, &Option<String>),
    faults: &mut Vec<Fault>,
    limits: &mut BTreeSet<String>,
) -> (Vec<FloorRecord>, Vec<ChangeClass>) {
    let rule = &i.profile.bench.verdict;
    let (mut floors, mut open_classes) = (Vec::new(), Vec::new());
    for s in &i.profile.bench.shapes {
        let (statistic, k) = match cells.iter().find(|c| c.req.shape == s.id && c.selected) {
            Some(c) => (c.required(), c.required().and_then(|x| deciding_class(x, i.fixed_class))),
            None => (deciding(statistics, class, &s.id), class),
        };
        let req = (statistic, k, shape_sha256(&i.profile, s));
        let (record, open) = floor_record(rule.boot_floors.get(&s.id), &s.id, &req, base, i, faults);
        if open && let Some(k) = req.1.filter(|k| !open_classes.contains(k)) {
            open_classes.push(k);
        }
        floors.push(record);
        if (rule.guard || i.fixed_class == Some(ChangeClass::Kernel)) && statistic == Some(Statistic::StepMsExStalls) {
            limits.insert(format!(
                "{}: under a guard rule or class kernel, verdict's refuse-only decode look reads the step-time floor: \
                 that look is unbound",
                s.id
            ));
        }
    }
    (floors, open_classes)
}

/// A shape's floor against the binding it needs; every gap is a fault naming key names, never values. Returns the
/// record and whether the floor leaves the shape undecidable across boots.
fn floor_record(
    floor: Option<&BootFloor>,
    id: &str,
    req: &Binding,
    base: (&Option<String>, &Option<String>),
    i: &PlanInputs,
    faults: &mut Vec<Fault>,
) -> (FloorRecord, bool) {
    // Calibration runs the first look per boot: `min_pairs` blocks.
    let blocks = i.profile.bench.verdict.min_pairs;
    let need = match req {
        (Some(s), Some(k), _) => {
            format!("a floor bound to {}, class {}, this shape and the base build", wire(s), k.as_str())
        }
        _ => "a deciding statistic and class, which this cell does not give".into(),
    };
    let known = |x: &Option<String>| if x.is_some() { "known" } else { "unknown" };
    let required = Required {
        statistic: req.0,
        class: req.1,
        shape_sha256: req.2.clone(),
        model: known(base.0),
        image_digest: known(base.1),
        seed: i.seed.clone(),
        blocks,
    };
    let mut rec = FloorRecord {
        shape: id.into(),
        floor: "missing",
        required,
        sd: None,
        boots: None,
        bound: None,
        provenance_differs: None,
        mismatched: None,
    };
    let Some(f) = floor else {
        faults.push(fault("floor_missing", Some(id), format!("no boot floor; one boot per arm needs {need}"), vec![]));
        return (rec, true);
    };
    (rec.sd, rec.boots) = (Some(f.sd), Some(f.boots));
    rec.bound = Some(floor_upper_bound(f.sd, f.boots).ok().map(round6));
    let Some(c) = &f.calibration else {
        rec.floor = "legacy";
        let detail =
            format!("a shape-only floor, its statistic, class and build unknown; one boot per arm needs {need}");
        faults.push(fault("floor_binding_missing", Some(id), detail, vec![]));
        return (rec, true);
    };
    let differ =
        |checks: &[(bool, &str)]| -> Vec<String> { checks.iter().filter(|c| c.0).map(|c| c.1.into()).collect() };
    let mismatched = differ(&[
        (req.0 != Some(c.statistic), "statistic"),
        (req.1 != Some(c.class), "class"),
        (req.2 != c.shape_sha256, "shape_sha256"),
        (base.0.as_deref() != Some(c.model.as_str()), "model"),
        (base.1.as_deref() != Some(c.image_digest.as_str()), "image_digest"),
    ]);
    let provenance =
        [(c.tool_build != TOOL_BUILD, "tool_build"), (c.seed != i.seed, "seed"), (c.blocks != blocks, "blocks")];
    rec.floor = "bound";
    rec.provenance_differs = Some(differ(&provenance));
    rec.mismatched = Some(mismatched.clone());
    if mismatched.is_empty() {
        return (rec, false);
    }
    let what = mismatched.join(", ");
    let detail = format!("the binding differs, or the base build is unknown, in {what}; one boot per arm needs {need}");
    faults.push(fault("floor_binding_mismatch", Some(id), detail, mismatched));
    (rec, true)
}

/// Calibration, priced apart from the run.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Calibration {
    pub class: Option<ChangeClass>,
    pub boots: usize,
    pub blocks_per_boot: usize,
    pub components: Vec<Component>,
    pub per_boot: Total,
    pub total: Total,
    /// `floor_upper_bound(1, k)` for k boots.
    pub bound_factor_by_boots: Vec<(usize, Option<f64>)>,
}

/// Two boots of the base build at least, each one boot plus the base arm's first-look blocks of the class the floors
/// need. The base arm's spans are the run's when that class is the run's, else read for that class.
pub(super) fn calibration(
    i: &PlanInputs,
    blocks: &[crate::bench::verdict::Input],
    (classes, run_class): (&[ChangeClass], Option<ChangeClass>),
    run_costs: &[[ShapeCost; 2]],
    components: &[Component],
) -> Calibration {
    const BOOTS: usize = 2;
    let low = i.profile.bench.verdict.min_pairs;
    let class = (classes.len() == 1).then(|| classes[0]);
    let bench = &i.profile.bench;
    let base_cost = |k: ChangeClass| -> Option<f64> {
        if Some(k) == run_class {
            return run_costs.iter().map(|x| x[0].seconds).sum();
        }
        bench.shapes.iter().map(|s| shape_cost(blocks, &i.base, s, bench.skip_steps, Some(k)).seconds).sum()
    };
    let seconds = class.and_then(base_cost).map(round3);
    let mut parts: Vec<Component> =
        components.iter().filter(|c| c.name == format!("boot.{}", i.base)).cloned().collect();
    parts.push(Component {
        name: format!("measurement.{}", i.base),
        seconds,
        per: "block",
        count_low: low,
        count_high: low,
        label: if seconds.is_some() { "measured" } else { "unknown" },
        source: class
            .map_or("the floors need two classes".into(), |k| format!("{} evidence of the base arm", k.as_str())),
    });
    Calibration {
        class,
        boots: BOOTS,
        blocks_per_boot: low,
        per_boot: total(&parts, |c| c.count_low),
        total: total(&parts, |c| c.count_low * BOOTS),
        components: parts,
        bound_factor_by_boots: (2..=5).map(|k| (k, floor_upper_bound(1.0, k).ok().map(round3))).collect(),
    }
}
