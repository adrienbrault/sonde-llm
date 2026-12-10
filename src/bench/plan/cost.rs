//! The estimate: per-shape spans from evidence, computed once per arm and shape, the run's components, and the one
//! rendering of a total that keeps an unknown part unknown.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

use super::{Layout, PlanInputs};
use crate::bench::receipt::{Block, ChangeClass};
use crate::bench::verdict::Input;
use crate::http::round3;
use crate::schema::ShapeConfig;
use crate::stats::mean;
use crate::stats::rule::{ArmOrder, pair_order};

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Estimate {
    pub pairs_low: usize,
    pub pairs_high: usize,
    pub pairs_source: &'static str,
    pub components: Vec<Component>,
    pub low: Total,
    pub high: Total,
    pub budget_s: f64,
    pub fits_budget: &'static str,
    pub calibration: Option<super::Calibration>,
}

/// One cost component: seconds per unit (null when unknown), the units at the low and high pair counts, and where the
/// number came from.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Component {
    pub name: String,
    pub seconds: Option<f64>,
    pub per: &'static str,
    pub count_low: usize,
    pub count_high: usize,
    /// `measured`, `lower_bound`, `declared` or `unknown`.
    pub label: &'static str,
    pub source: String,
}

/// One arm's cost of a shape: mean seconds per block, the blocks it is over, and how many were retried.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ShapeCost {
    pub seconds: Option<f64>,
    pub blocks: usize,
    pub retried: usize,
}

/// Seconds per block of each shape: from the previous shape's last pass end (or the block start) to its own last pass
/// end, the last shape closed at the block end, so a retry kept behind its first attempt is still inside the block.
fn shape_spans(b: &Block) -> Vec<Option<f64>> {
    let mut prev = Some(b.started_unix_s);
    let n = b.shapes.len();
    let mut out = Vec::new();
    for (k, m) in b.shapes.iter().enumerate() {
        let last = m.passes.last().map(|p| p.ended_unix_s);
        let end = last.map(|e| if k + 1 == n { b.ended_unix_s } else { e });
        out.push(prev.zip(end).map(|(s, e)| e - s).filter(|d| d.is_finite() && *d >= 0.0));
        prev = last;
    }
    out
}

/// One arm's mean span of a shape over its blocks of a class and the same shape definition.
pub(super) fn shape_cost(
    blocks: &[Input],
    arm: &str,
    shape: &ShapeConfig,
    skip: usize,
    class: Option<ChangeClass>,
) -> ShapeCost {
    let (mut spans, mut retried) = (Vec::new(), 0);
    for b in blocks.iter().map(|x| &x.block).filter(|b| b.arm == arm && Some(b.class) == class && b.skip_steps == skip)
    {
        if let Some(k) = b.shapes.iter().position(|m| &m.shape == shape) {
            retried += usize::from(b.shapes[k].retried);
            spans.extend(shape_spans(b)[k]);
        }
    }
    ShapeCost { seconds: mean(&spans).map(round3), blocks: spans.len(), retried }
}

/// Both arms' cost of every profile shape under the run's class, in profile order: computed once, read by the cells,
/// the measurement components and the calibration.
pub(super) fn shape_costs(i: &PlanInputs, blocks: &[Input], class: Option<ChangeClass>) -> Vec<[ShapeCost; 2]> {
    let bench = &i.profile.bench;
    let of = |s: &ShapeConfig| [&i.base, &i.candidate].map(|arm| shape_cost(blocks, arm, s, bench.skip_steps, class));
    bench.shapes.iter().map(of).collect()
}

/// The run's components: both arms' measurement per block, one boot per arm (one on the same boot), arm switches on
/// the same boot from the `pair_order` schedule, and one restore.
pub(super) fn components(
    i: &PlanInputs,
    per_shape: &[[ShapeCost; 2]],
    class: Option<ChangeClass>,
    (low, high): (usize, usize),
    costs: &BTreeMap<String, f64>,
) -> Vec<Component> {
    let c = |name, seconds, per, (count_low, count_high), label, source| Component {
        name,
        seconds,
        per,
        count_low,
        count_high,
        label,
        source,
    };
    let mut out = Vec::new();
    for (n, arm) in [&i.base, &i.candidate].into_iter().enumerate() {
        let per: Vec<ShapeCost> = per_shape.iter().map(|x| x[n]).collect();
        let seconds = per.iter().map(|x| x.seconds).sum::<Option<f64>>().map(round3);
        let source = match (class, seconds) {
            (None, _) => "no runnable cell: nothing to measure".to_string(),
            (Some(k), None) => format!("no {} evidence of this arm with the profile's shape definitions", k.as_str()),
            (Some(_), Some(_)) => format!(
                "evidence: shape spans over {} block(s), {} shape(s) retried",
                per.iter().map(|x| x.blocks).min().unwrap_or(0),
                per.iter().map(|x| x.retried).sum::<usize>()
            ),
        };
        let label = if seconds.is_some() { "measured" } else { "unknown" };
        out.push(c(format!("measurement.{arm}"), seconds, "block", (low, high), label, source));
    }
    let booted = if i.layout == Layout::SameBoot { vec![&i.base] } else { vec![&i.base, &i.candidate] };
    for arm in booted {
        let name = format!("boot.{arm}");
        let audit = i.boot_audits.iter().find(|(a, _)| a == arm).map(|(_, b)| ready_s(b).ok().flatten());
        let (seconds, label, source) = match (audit, costs.get(&name)) {
            (Some(Some(s)), _) => (Some(s), "lower_bound", "boot audit ready_s, from the first timestamped line"),
            (Some(None), _) => (None, "unknown", "the boot audit has no ready_s: its log has no timestamps"),
            (None, Some(s)) => (Some(*s), "declared", "--cost"),
            (None, None) => (None, "unknown", "no --boot-audit or --cost for this arm"),
        };
        out.push(c(name, seconds, "run", (1, 1), label, source.into()));
    }
    let declared = |name: &str| match costs.get(name) {
        Some(s) => (Some(*s), "declared", "--cost".to_string()),
        None => (None, "unknown", format!("no --cost {name}= (no receipt records it)")),
    };
    if i.layout == Layout::SameBoot {
        let switches = |n: usize| {
            let first: Vec<bool> = (0..n).map(|k| pair_order(&i.seed, k) == ArmOrder::BaseFirst).collect();
            let arms: Vec<bool> = first.iter().flat_map(|b| [*b, !b]).collect();
            arms.windows(2).filter(|w| w[0] != w[1]).count()
        };
        let (s, label, source) = declared("switch");
        out.push(c("switch".into(), s, "switch", (switches(low), switches(high)), label, source));
    }
    let (s, label, source) = declared("restore");
    out.push(c("restore".into(), s, "run", (1, 1), label, source));
    out
}

/// `ready_s` of a boot audit's JSON, or of the raw log audited here (none without timestamps); nothing else is copied
/// out. Other JSON, or a log that never reaches its ready line, is no boot timing: refused.
pub(super) fn ready_s(bytes: &[u8]) -> Result<Option<f64>, &'static str> {
    use crate::bootaudit::{Audit, SCHEMA, audit};
    if let Ok(v) = serde_json::from_slice::<serde_json::Value>(bytes) {
        return match serde_json::from_value::<Audit>(v) {
            Ok(a) if a.schema == SCHEMA => Ok(a.phases.ready_s),
            _ => Err("a JSON file that is not a sonde-llm/boot-audit/v1 audit"),
        };
    }
    let a = audit(&String::from_utf8_lossy(bytes));
    if a.ready { Ok(a.phases.ready_s) } else { Err("neither a boot audit nor a boot log that reaches its ready line") }
}

/// A total at one pair count: the known seconds, the unknown components' names, whether a counted part is a lower
/// bound, and the one rendering.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Total {
    pub known_s: f64,
    pub unknown: Vec<String>,
    pub lower_bound: bool,
    /// `>= KNOWN s, unknown: [names]` also when every component is unknown; `>= KNOWN s` when a counted part is a
    /// lower bound; else `KNOWN s`.
    pub text: String,
}

pub(super) fn total(components: &[Component], count: impl Fn(&Component) -> usize) -> Total {
    let (mut known, mut unknown, mut bound) = (0.0, Vec::new(), false);
    for c in components.iter().filter(|c| count(c) > 0) {
        match c.seconds {
            Some(s) => known += s * count(c) as f64,
            None => unknown.push(c.name.clone()),
        }
        bound |= c.label == "lower_bound";
    }
    let known_s = round3(known);
    let at_least = if bound || !unknown.is_empty() { ">= " } else { "" };
    let names = if unknown.is_empty() { String::new() } else { format!(", unknown: [{}]", unknown.join(", ")) };
    Total { known_s, text: format!("{at_least}{known_s:.1} s{names}"), unknown, lower_bound: bound }
}

/// The planned blocks: arm order per index and one row per (block, arm, measured shape) naming its file, since
/// measure has no shape filter.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlannedBlocks {
    pub seed: String,
    pub class: Option<ChangeClass>,
    pub order: Vec<BlockOrder>,
    pub rows: Vec<BlockRow>,
    pub unselected_measured: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BlockOrder {
    pub block: usize,
    pub arms: [String; 2],
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BlockRow {
    pub block: usize,
    pub arm: String,
    pub shape: String,
    pub passes: usize,
    pub file: String,
    pub evidence: bool,
}

/// The planned blocks: arm order per index and one row per (block, arm, profile shape) naming its file.
pub(super) fn planned_blocks(
    i: &PlanInputs,
    class: Option<ChangeClass>,
    low: usize,
    chosen: &BTreeSet<String>,
    evidence: &[Input],
) -> PlannedBlocks {
    let shapes = &i.profile.bench.shapes;
    let (mut order, mut rows) = (Vec::new(), Vec::new());
    for k in (0..low).filter(|_| class.is_some()) {
        let arms = match pair_order(&i.seed, k) {
            ArmOrder::BaseFirst => [i.base.clone(), i.candidate.clone()],
            ArmOrder::CandidateFirst => [i.candidate.clone(), i.base.clone()],
        };
        for arm in &arms {
            let have = evidence.iter().any(|x| &x.block.arm == arm && x.block.block as usize == k);
            rows.extend(shapes.iter().map(|s| BlockRow {
                block: k,
                arm: arm.clone(),
                shape: s.id.clone(),
                passes: s.passes,
                file: format!("{arm}-b{k}.json"),
                evidence: have,
            }));
        }
        order.push(BlockOrder { block: k, arms });
    }
    let unselected = shapes.iter().map(|s| s.id.clone()).filter(|id| !chosen.contains(id)).collect();
    PlannedBlocks { seed: i.seed.clone(), class, order, rows, unselected_measured: unselected }
}
