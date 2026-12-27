//! Receipt against receipt: what moved per cell, which cells or gate rows appeared or vanished, how determinism
//! changed, how a concurrency sweep's knee, peak and stop moved, and which of it is a regression (so a CLI can exit
//! nonzero). Throughput metrics regress when they fall by more than the threshold; errors regress when they rise at
//! all; a knee regresses when it moves to fewer streams and its old level lost throughput too (or went unmeasured);
//! a sweep regresses when it broke off where the base did not; a vanished cell, gate row, determinism block or
//! sweep regresses because missing coverage never passes. Two sweeps measured under different settings are not
//! compared at all ([`comparable`]). Receipts of different workloads are compared, under a note naming what differs.

use std::fmt::Write as _;

use serde::Serialize;

use super::receipt::{Cell, Determinism, Receipt, StopReason, Sweep, SweepLevel, Workload};
use crate::schema::Status;

/// A drop of more than this many percent in per-stream decode, decode aggregate or prefill rate, or a rise in TTFT
/// p50, is a regression.
pub const DEFAULT_THRESHOLD_PCT: f64 = 3.0;

#[derive(Clone, Copy, PartialEq)]
enum Rule {
    /// Shown, never a regression.
    Info,
    /// Higher is better; a fall past the threshold (or the value vanishing) regresses.
    Drop,
    /// Lower is better; a rise past the threshold (or the value vanishing) regresses.
    Grow,
    /// Any rise regresses.
    Rise,
}

struct Metric {
    name: &'static str,
    get: fn(&Cell) -> Option<f64>,
    rule: Rule,
}

const METRICS: &[Metric] = &[
    Metric { name: "requests", get: |c| Some(c.requests as f64), rule: Rule::Info },
    Metric { name: "errors", get: |c| Some(c.errors as f64), rule: Rule::Rise },
    Metric { name: "decode_tok_s_p50", get: |c| c.decode_tok_s_p50, rule: Rule::Drop },
    Metric { name: "decode_tok_s_p10", get: |c| c.decode_tok_s_p10, rule: Rule::Info },
    Metric { name: "thinking_decode_tok_s_p50", get: |c| c.thinking_decode_tok_s_p50, rule: Rule::Info },
    Metric { name: "thinking_decode_tok_s_p10", get: |c| c.thinking_decode_tok_s_p10, rule: Rule::Info },
    Metric { name: "long_decode_tok_s_p50", get: |c| c.long_decode_tok_s_p50, rule: Rule::Info },
    Metric { name: "decode_aggregate_tok_s", get: |c| c.decode_aggregate_tok_s, rule: Rule::Drop },
    Metric { name: "burst_tok_s", get: |c| c.burst_tok_s, rule: Rule::Info },
    Metric { name: "ttft_s_p50", get: |c| c.ttft_s_p50, rule: Rule::Grow },
    Metric { name: "ttft_s_p99", get: |c| c.ttft_s_p99, rule: Rule::Info },
    Metric { name: "step_ms_p50", get: |c| c.step_ms_p50, rule: Rule::Info },
    Metric { name: "tokens_per_step", get: |c| c.tokens_per_step, rule: Rule::Info },
    Metric { name: "prefill_tok_s", get: |c| c.prefill_tok_s, rule: Rule::Drop },
    Metric { name: "prompt_tokens_p50", get: |c| c.prompt_tokens_p50, rule: Rule::Info },
    Metric { name: "max_tokens", get: |c| c.max_tokens.map(|n| n as f64), rule: Rule::Info },
    Metric { name: "gen_tokens_p50", get: |c| c.gen_tokens_p50, rule: Rule::Info },
    Metric { name: "early_stops", get: |c| Some(c.early_stops as f64), rule: Rule::Info },
    Metric { name: "wall_s", get: |c| Some(c.wall_s), rule: Rule::Info },
    Metric { name: "kv_peak_pct", get: |c| c.pressure.as_ref()?.kv_peak_pct, rule: Rule::Info },
    Metric { name: "preemptions", get: |c| c.pressure.as_ref()?.preemptions, rule: Rule::Info },
];

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MetricDelta {
    pub metric: &'static str,
    pub base: Option<f64>,
    pub new: Option<f64>,
    pub delta: Option<f64>,
    pub pct: Option<f64>,
    pub regression: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CellDiff {
    pub id: String,
    /// The cell preempted on either side: its rate drops are reported as notes, not regressions.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub capacity_bound: bool,
    pub metrics: Vec<MetricDelta>,
}

impl CellDiff {
    pub fn regression(&self) -> bool {
        self.metrics.iter().any(|m| m.regression)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GateChange {
    pub command: String,
    pub layer: String,
    pub id: String,
    /// None: the row is absent from that receipt.
    pub base: Option<Status>,
    pub new: Option<Status>,
    pub regression: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DeterminismChange {
    pub base: Option<Determinism>,
    pub new: Option<Determinism>,
    /// The greedy output itself changed (both receipts carry a digest and they differ).
    pub digest_changed: bool,
    pub regression: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Diff {
    pub threshold_pct: f64,
    pub base_label: String,
    pub new_label: String,
    pub base_mode: String,
    pub new_mode: String,
    /// Cells present in both receipts, in the new receipt's order.
    pub cells: Vec<CellDiff>,
    pub added: Vec<String>,
    /// Cells the new receipt adds whose requests failed: coverage arrived already broken, never a clean addition.
    pub added_failures: Vec<(String, u32)>,
    pub removed: Vec<String>,
    /// Gate rows whose status changed, appeared or vanished.
    pub gates: Vec<GateChange>,
    /// Present only when something about determinism changed.
    pub determinism: Option<DeterminismChange>,
    /// Present when either receipt holds a sweep.
    pub sweep: Option<SweepDiff>,
    /// Whether both receipts asked the server for the same work.
    pub workload: WorkloadChange,
    /// Moves explained by the server itself, such as a drop on a cell that preempted: shown, never counted as a
    /// regression.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// The builds that wrote the receipts, when recorded.
    pub base_build: Option<String>,
    pub new_build: Option<String>,
}

/// The two receipts' workloads ([`Receipt::workload`]).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum WorkloadChange {
    Same,
    /// Each component that differs, with its value on either side (None where a side lacks it).
    Changed {
        components: Vec<ComponentChange>,
    },
    /// A receipt written before workloads were recorded: whether each side records one.
    Unknown {
        base: bool,
        new: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ComponentChange {
    pub path: String,
    pub base: Option<serde_json::Value>,
    pub new: Option<serde_json::Value>,
}

fn is_sampling_component(path: &str) -> bool {
    let leaf = path.rsplit('.').next().unwrap_or(path);
    matches!(
        leaf,
        "temperature" | "top_p" | "top_k" | "min_p" | "floor_temperature" | "sampled_concurrency" | "sampled_request"
    )
}

fn workload_change(base: Option<&Workload>, new: Option<&Workload>) -> WorkloadChange {
    match (base, new) {
        (Some(b), Some(n)) if b.sha256 == n.sha256 => WorkloadChange::Same,
        (Some(b), Some(n)) => WorkloadChange::Changed {
            components: b
                .differences(n)
                .into_iter()
                .map(|path| ComponentChange { base: b.get(&path).cloned(), new: n.get(&path).cloned(), path })
                .collect(),
        },
        (b, n) => WorkloadChange::Unknown { base: b.is_some(), new: n.is_some() },
    }
}

/// Two sweeps compared where they matter: the knee, the peak throughput, the base's knee level, errors at the levels
/// both measured, and how each stopped.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SweepDiff {
    pub base_knee: Option<u32>,
    pub new_knee: Option<u32>,
    /// The knee moved to fewer streams and the base's knee level lost throughput past the threshold or was not
    /// measured: a knee that moved by noise alone does not count.
    pub knee_regression: bool,
    pub base_peak_at: Option<u32>,
    pub new_peak_at: Option<u32>,
    /// The peak throughput, which regresses like a cell's.
    pub peak: MetricDelta,
    /// Throughput and per-stream decode p50 at the base's knee concurrency in both sweeps; absent without a base
    /// knee. A new sweep that never measured that level is not compared there.
    pub at_base_knee: Option<AtKnee>,
    /// Levels both sweeps measured where the new one had more failed requests: (concurrency, base, new).
    pub errors: Vec<(u32, u32, u32)>,
    pub base_stop: Option<StopReason>,
    pub new_stop: Option<StopReason>,
    /// The new sweep broke off (errors, preemptions, queueing, budget) or vanished where the base one did not.
    pub stop_regression: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AtKnee {
    pub concurrency: u32,
    pub throughput: MetricDelta,
    pub decode_tok_s_p50: MetricDelta,
}

impl SweepDiff {
    pub fn regression(&self) -> bool {
        self.knee_regression
            || self.peak.regression
            || self.at_base_knee.as_ref().is_some_and(|k| k.throughput.regression || k.decode_tok_s_p50.regression)
            || !self.errors.is_empty()
            || self.stop_regression
    }
}

/// Two sweeps compare only under the same settings, request length and prefix: otherwise their knees and rates
/// measure different things. A measure block never compares here; other receipts always do.
pub fn comparable(base: &Receipt, new: &Receipt) -> Result<(), String> {
    if base.measure.is_some() || new.measure.is_some() {
        return Err("a measure block is one half of a paired comparison: decide it with the other blocks through \
                    `sonde-llm verdict <block receipts...>`, not diff"
            .into());
    }
    let (Some(b), Some(n)) = (&base.sweep, &new.sweep) else { return Ok(()) };
    let mut differ = Vec::new();
    for (name, x, y) in
        [("max_tokens", b.max_tokens, n.max_tokens), ("prefix_tokens", b.prefix_tokens, n.prefix_tokens)]
    {
        if x != y {
            differ.push(format!("{name} ({x} vs {y})"));
        }
    }
    let json = |s: &crate::schema::SweepConfig| serde_json::to_value(s).unwrap_or_default();
    let (bs, ns) = (json(&b.settings), json(&n.settings));
    if let (Some(bs), Some(ns)) = (bs.as_object(), ns.as_object()) {
        for (k, v) in bs {
            let w = ns.get(k).unwrap_or(&serde_json::Value::Null);
            if v != w {
                differ.push(format!("settings.{k} ({v} vs {w})"));
            }
        }
    }
    if differ.is_empty() {
        Ok(())
    } else {
        Err(format!("the two sweeps are not comparable: they differ in {}", differ.join(", ")))
    }
}

/// Compare `new` against `base`; `threshold_pct` (e.g. [`DEFAULT_THRESHOLD_PCT`]) sets how far a throughput metric
/// may fall before it counts as a regression.
pub fn diff(base: &Receipt, new: &Receipt, threshold_pct: f64) -> Diff {
    let threshold_pct = threshold_pct.abs();
    let mut notes = Vec::new();
    let cells = new
        .cells
        .iter()
        .filter_map(|n| base.cell(&n.id).map(|b| (b, n)))
        .map(|(b, n)| {
            let capacity_bound = b.capacity_bound() || n.capacity_bound();
            let metrics: Vec<MetricDelta> = METRICS
                .iter()
                .map(|m| {
                    let mut d = delta(m.name, m.rule, (m.get)(b), (m.get)(n), threshold_pct);
                    // A measured preemption explains a slower rate: report it, but never count it as a regression.
                    if capacity_bound && d.regression && matches!(m.rule, Rule::Drop | Rule::Grow) {
                        d.regression = false;
                        let side = match (b.capacity_bound(), n.capacity_bound()) {
                            (true, true) => "both sides",
                            (true, false) => "the base side",
                            _ => "the new side",
                        };
                        notes.push(format!(
                            "{} {}: {} -> {}{} — capacity-bound on {side} (measured preemptions), not a regression",
                            n.id,
                            m.name,
                            num(d.base),
                            num(d.new),
                            pct_note(d.pct)
                        ));
                    }
                    d
                })
                .collect();
            CellDiff { id: n.id.clone(), capacity_bound, metrics }
        })
        .collect();
    Diff {
        threshold_pct,
        base_label: label(base),
        new_label: label(new),
        base_mode: base.mode.clone(),
        new_mode: new.mode.clone(),
        cells,
        added: new.cells.iter().filter(|c| base.cell(&c.id).is_none() && c.errors == 0).map(|c| c.id.clone()).collect(),
        added_failures: new
            .cells
            .iter()
            .filter(|c| base.cell(&c.id).is_none() && c.errors > 0)
            .map(|c| (c.id.clone(), c.errors))
            .collect(),
        removed: base.cells.iter().filter(|c| new.cell(&c.id).is_none()).map(|c| c.id.clone()).collect(),
        gates: gate_changes(base, new),
        determinism: determinism_change(base.determinism.as_ref(), new.determinism.as_ref()),
        sweep: sweep_diff(base.sweep.as_ref(), new.sweep.as_ref(), threshold_pct),
        workload: workload_change(base.workload.as_ref(), new.workload.as_ref()),
        notes,
        base_build: base.tool_build.clone(),
        new_build: new.tool_build.clone(),
    }
}

fn sweep_diff(base: Option<&Sweep>, new: Option<&Sweep>, threshold_pct: f64) -> Option<SweepDiff> {
    if base.is_none() && new.is_none() {
        return None;
    }
    let knee = |s: Option<&Sweep>| s.and_then(|s| s.knee);
    let peak_at = |s: Option<&Sweep>| s.and_then(|s| s.peak);
    let peak = |s: Option<&Sweep>| s.and_then(|s| s.level(s.peak?)?.throughput_tok_s);
    let (base_knee, new_knee) = (knee(base), knee(new));
    let at_base_knee = base_knee.map(|c| {
        let at = |s: Option<&Sweep>, get: fn(&SweepLevel) -> Option<f64>| s.and_then(|s| get(s.level(c)?));
        let compare = |name, get: fn(&SweepLevel) -> Option<f64>| {
            let mut d = delta(name, Rule::Drop, at(base, get), at(new, get), threshold_pct);
            d.regression &= d.new.is_some();
            d
        };
        AtKnee {
            concurrency: c,
            throughput: compare("throughput_tok_s", |l| l.throughput_tok_s),
            decode_tok_s_p50: compare("decode_tok_s_p50", |l| l.decode_tok_s_p50),
        }
    });
    let lost_knee_level = at_base_knee.as_ref().is_some_and(|k| k.throughput.new.is_none() || k.throughput.regression);
    let errors = match (base, new) {
        (Some(b), Some(n)) => n
            .sorted()
            .into_iter()
            // A level the base never measured counts as error-free there.
            .map(|l| (l.concurrency, b.level(l.concurrency).map_or(0, |bl| bl.errors), l.errors))
            .filter(|(_, b, n)| n > b)
            .collect(),
        _ => Vec::new(),
    };
    let (base_stop, new_stop) = (base.map(|s| s.stop_reason), new.map(|s| s.stop_reason));
    let broke_off = |s: Option<StopReason>| s.is_none_or(StopReason::incomplete);
    Some(SweepDiff {
        base_knee,
        new_knee,
        knee_regression: base_knee.zip(new_knee).is_some_and(|(b, n)| n < b) && lost_knee_level,
        base_peak_at: peak_at(base),
        new_peak_at: peak_at(new),
        peak: delta("peak_throughput_tok_s", Rule::Drop, peak(base), peak(new), threshold_pct),
        at_base_knee,
        errors,
        base_stop,
        new_stop,
        stop_regression: base_stop.is_some() && !broke_off(base_stop) && broke_off(new_stop),
    })
}

fn delta(name: &'static str, rule: Rule, base: Option<f64>, new: Option<f64>, threshold_pct: f64) -> MetricDelta {
    let both = base.zip(new);
    let delta = both.map(|(b, n)| n - b);
    let pct = both.filter(|(b, _)| *b != 0.0).map(|(b, n)| (n - b) / b * 100.0);
    let regression = match rule {
        Rule::Info => false,
        Rule::Drop => pct.is_some_and(|p| p < -threshold_pct) || (base.is_some() && new.is_none()),
        Rule::Grow => pct.is_some_and(|p| p > threshold_pct) || (base.is_some() && new.is_none()),
        Rule::Rise => delta.is_some_and(|d| d > 0.0),
    };
    MetricDelta { metric: name, base, new, delta, pct, regression }
}

/// The image digest (shortened) when recorded, else the image reference, else the creation time.
fn label(r: &Receipt) -> String {
    match (&r.recipe.image_digest, &r.recipe.image) {
        (Some(d), _) => d.chars().take(19).collect(),
        (None, Some(i)) => i.clone(),
        (None, None) => r.created_utc.clone(),
    }
}

fn gate_rows(r: &Receipt) -> Vec<((String, String, String), Status)> {
    r.gates
        .iter()
        .flat_map(|g| g.rows.iter().map(|row| ((g.command.clone(), row.layer.clone(), row.id.clone()), row.status)))
        .collect()
}

fn gate_changes(base: &Receipt, new: &Receipt) -> Vec<GateChange> {
    let (b, n) = (gate_rows(base), gate_rows(new));
    let find = |rows: &[((String, String, String), Status)], k: &(String, String, String)| {
        rows.iter().find(|(key, _)| key == k).map(|(_, s)| *s)
    };
    let mut keys: Vec<&(String, String, String)> = n.iter().map(|(k, _)| k).collect();
    keys.extend(b.iter().map(|(k, _)| k).filter(|k| find(&n, k).is_none()));
    keys.into_iter()
        .filter_map(|k| {
            let (bs, ns) = (find(&b, k), find(&n, k));
            if bs == ns {
                return None;
            }
            // Status orders PASS < SKIP < WARN < FAIL: anything later, or a vanished row, is worse.
            let regression = match (bs, ns) {
                (Some(x), Some(y)) => y > x,
                (Some(_), None) => true,
                // A row that arrives already warning or failing is a regression the base did not have.
                (None, Some(y)) => matches!(y, Status::Warn | Status::Fail),
                (None, None) => false,
            };
            Some(GateChange {
                command: k.0.clone(),
                layer: k.1.clone(),
                id: k.2.clone(),
                base: bs,
                new: ns,
                regression,
            })
        })
        .collect()
}

fn determinism_change(base: Option<&Determinism>, new: Option<&Determinism>) -> Option<DeterminismChange> {
    if base == new {
        return None;
    }
    let digest_changed = matches!((base, new), (Some(b), Some(n)) if b.digest != n.digest);
    let regression = match (base, new) {
        (Some(_), None) => true,
        // A receipt whose profile declares determinism advisory forks by chance: not a regression.
        (Some(_), Some(n)) if n.advisory.is_some() => false,
        (Some(b), Some(n)) => {
            (b.repeat_identical && !n.repeat_identical)
                || (n.matches_reference == Some(false) && b.matches_reference != Some(false))
        }
        (None, Some(n)) => n.advisory.is_none() && (!n.repeat_identical || n.matches_reference == Some(false)),
        (None, None) => false,
    };
    Some(DeterminismChange { base: base.cloned(), new: new.cloned(), digest_changed, regression })
}

/// A component value on one line, cut at 60 characters; `absent` where a side lacks it.
fn value(v: &Option<serde_json::Value>) -> String {
    let text = v.as_ref().map_or_else(|| "absent".to_string(), serde_json::Value::to_string);
    if text.chars().count() > 60 { format!("{}…", text.chars().take(59).collect::<String>()) } else { text }
}

/// Inline code that survives backticks in the value.
fn md_code(s: &str) -> String {
    let fence = if s.contains('`') { "``" } else { "`" };
    let pad = if s.starts_with('`') || s.ends_with('`') { " " } else { "" };
    format!("{fence}{pad}{s}{pad}{fence}")
}

fn num(x: Option<f64>) -> String {
    match x {
        None => "-".into(),
        Some(v) if v.fract() == 0.0 && v.abs() < 1e15 => format!("{v:.0}"),
        Some(v) => format!("{v:.2}"),
    }
}

fn pct_note(pct: Option<f64>) -> String {
    pct.map(|p| format!(" ({p:+.1} %)")).unwrap_or_default()
}

/// `c<n>`, or `none` for a sweep without that level.
fn at(c: Option<u32>) -> String {
    c.map_or_else(|| "none".into(), |c| format!("c{c}"))
}

fn stop_text(s: Option<StopReason>) -> &'static str {
    s.map_or("absent", StopReason::as_str)
}

/// The sweep's rows: label, base, new, delta, delta %, regression; only those that changed when `changed_only`.
fn sweep_rows(s: &SweepDiff, changed_only: bool) -> Vec<[String; 6]> {
    let mut rows = Vec::new();
    let blank = String::new;
    if !changed_only || s.base_knee != s.new_knee {
        rows.push(["knee".into(), at(s.base_knee), at(s.new_knee), blank(), blank(), flag(s.knee_regression)]);
    }
    let p = &s.peak;
    if !changed_only || p.base != p.new || s.base_peak_at != s.new_peak_at {
        rows.push([
            "peak throughput".into(),
            format!("{} ({})", num(p.base), at(s.base_peak_at)),
            format!("{} ({})", num(p.new), at(s.new_peak_at)),
            signed(p.delta, ""),
            signed(p.pct, " %"),
            flag(p.regression),
        ]);
    }
    if let Some(k) = &s.at_base_knee {
        for d in [&k.throughput, &k.decode_tok_s_p50] {
            if !changed_only || d.base != d.new {
                rows.push([
                    format!("{} at c{}", d.metric, k.concurrency),
                    num(d.base),
                    if d.new.is_none() { "not measured".into() } else { num(d.new) },
                    signed(d.delta, ""),
                    signed(d.pct, " %"),
                    flag(d.regression),
                ]);
            }
        }
    }
    for (c, b, n) in &s.errors {
        rows.push([
            format!("errors at c{c}"),
            b.to_string(),
            n.to_string(),
            format!("{:+}", n - b),
            blank(),
            flag(true),
        ]);
    }
    if !changed_only || s.base_stop != s.new_stop {
        let (b, n) = (stop_text(s.base_stop), stop_text(s.new_stop));
        rows.push(["stop".into(), b.into(), n.into(), blank(), blank(), flag(s.stop_regression)]);
    }
    rows
}

fn flag(regression: bool) -> String {
    if regression { "REGRESSION".into() } else { String::new() }
}

fn signed(x: Option<f64>, unit: &str) -> String {
    x.map_or_else(|| "-".into(), |v| format!("{v:+.2}{unit}"))
}

fn status(s: Option<Status>) -> &'static str {
    s.map_or("absent", Status::as_str)
}

fn det_text(d: Option<&Determinism>) -> String {
    match d {
        None => "absent".into(),
        Some(d) => {
            let reference = match (&d.reference, d.matches_reference) {
                (_, Some(true)) => ", matches reference",
                (_, Some(false)) => ", differs from reference",
                (Some(_), None) => ", reference of other evidence not compared",
                (None, None) => "",
            };
            let repeat = match (d.repeat_identical, &d.advisory) {
                (true, _) => "repeatable",
                (false, None) => "NOT repeatable",
                (false, Some(_)) => "NOT repeatable, advisory",
            };
            let hex: String = d.digest.rsplit(':').next().unwrap_or(&d.digest).chars().take(12).collect();
            format!("{hex} by {} ({repeat}{reference})", d.evidence)
        }
    }
}

impl Diff {
    /// One line per regression, in report order.
    pub fn regressions(&self) -> Vec<String> {
        let mut out = Vec::new();
        for c in &self.cells {
            for m in c.metrics.iter().filter(|m| m.regression) {
                out.push(format!("{} {}: {} -> {}{}", c.id, m.metric, num(m.base), num(m.new), pct_note(m.pct)));
            }
        }
        out.extend(self.added_failures.iter().map(|(id, n)| format!("added cell {id}: {n} failed request(s)")));
        out.extend(self.removed.iter().map(|id| format!("cell {id} vanished")));
        for g in self.gates.iter().filter(|g| g.regression) {
            out.push(format!("gate {} {}/{}: {} -> {}", g.command, g.layer, g.id, status(g.base), status(g.new)));
        }
        if let Some(d) = self.determinism.as_ref().filter(|d| d.regression) {
            out.push(format!("determinism: {} -> {}", det_text(d.base.as_ref()), det_text(d.new.as_ref())));
        }
        if let Some(s) = &self.sweep {
            if s.knee_regression {
                out.push(format!("sweep knee: {} -> {}", at(s.base_knee), at(s.new_knee)));
            }
            if s.peak.regression {
                out.push(format!(
                    "sweep peak throughput: {} ({}) -> {} ({}){}",
                    num(s.peak.base),
                    at(s.base_peak_at),
                    num(s.peak.new),
                    at(s.new_peak_at),
                    pct_note(s.peak.pct)
                ));
            }
            for (c, d) in s
                .at_base_knee
                .iter()
                .flat_map(|k| [(k.concurrency, &k.throughput), (k.concurrency, &k.decode_tok_s_p50)])
            {
                if d.regression {
                    out.push(format!(
                        "sweep {} at c{c}: {} -> {}{}",
                        d.metric,
                        num(d.base),
                        num(d.new),
                        pct_note(d.pct)
                    ));
                }
            }
            for (c, b, n) in &s.errors {
                out.push(format!("sweep errors at c{c}: {b} -> {n}"));
            }
            if s.stop_regression {
                out.push(format!("sweep stop: {} -> {}", stop_text(s.base_stop), stop_text(s.new_stop)));
            }
        }
        out
    }

    pub fn has_regressions(&self) -> bool {
        !self.regressions().is_empty()
    }

    fn header(&self) -> String {
        let mut h = format!("{} ({}) -> {} ({})", self.base_label, self.base_mode, self.new_label, self.new_mode);
        if self.base_mode != self.new_mode {
            h.push_str("; modes differ, counts are not comparable");
        }
        h
    }

    /// What sits right under the header, as (label, text): sampling-regime mismatch (when temperature/top_p/top_k or
    /// sampled settings differ), the workload note (none when both ran one workload), then the builds when they differ.
    /// `code` formats a component path or value for the output.
    fn workload_notes(&self, code: fn(&str) -> String) -> Vec<(&'static str, String)> {
        let mut out = Vec::new();
        match &self.workload {
            WorkloadChange::Same => {}
            WorkloadChange::Changed { components } => {
                let sampling: Vec<String> = components
                    .iter()
                    .filter(|c| is_sampling_component(&c.path))
                    .map(|c| format!("{} ({} -> {})", code(&c.path), code(&value(&c.base)), code(&value(&c.new))))
                    .collect();
                if !sampling.is_empty() {
                    out.push((
                        "Sampling regime changed",
                        format!(
                            "greedy vs sampled settings differ ({}); speculative acceptance and decode rates are not \
                             apples-to-apples",
                            sampling.join(", ")
                        ),
                    ));
                }
                let named: Vec<String> = components
                    .iter()
                    .map(|c| format!("{} ({} -> {})", code(&c.path), code(&value(&c.base)), code(&value(&c.new))))
                    .collect();
                out.push((
                    "Workload changed",
                    format!(
                        "the receipts measured different workloads, so their numbers do not compare; differing \
                         components: {}",
                        named.join(", ")
                    ),
                ));
            }
            WorkloadChange::Unknown { base, new } => {
                let which = match (base, new) {
                    (false, false) => "neither receipt records one",
                    (false, true) => "the base receipt records none",
                    _ => "the new receipt records none",
                };
                out.push((
                    "Workload unknown",
                    format!(
                        "{which} (written before workloads were recorded), so whether both measured the same \
                         workload cannot be told"
                    ),
                ));
            }
        }
        if self.base_build != self.new_build {
            let build = |b: &Option<String>| code(b.as_deref().unwrap_or("unrecorded"));
            out.push(("Builds", format!("{} -> {}", build(&self.base_build), build(&self.new_build))));
        }
        out
    }

    /// Plain-text report for a terminal: changed metrics per cell, then coverage, gates, determinism and a verdict.
    pub fn terminal(&self) -> String {
        let mut out = format!(
            "diff {} (regression: a rate falling or TTFT p50 rising by more than {} %)\n",
            self.header(),
            self.threshold_pct
        );
        for (label, text) in self.workload_notes(|s| s.to_string()) {
            // Upper case for the workload/sampling notes, so they stand out above the metric lines.
            let label = if label.starts_with("Workload") || label.starts_with("Sampling") {
                label.to_uppercase()
            } else {
                label.to_lowercase()
            };
            let _ = writeln!(out, "  {label}: {text}");
        }
        for note in &self.notes {
            let _ = writeln!(out, "  note: {note}");
        }
        for c in &self.cells {
            for m in c.metrics.iter().filter(|m| m.base != m.new) {
                let flag = if m.regression { "  REGRESSION" } else { "" };
                let _ = writeln!(
                    out,
                    "  {:<16} {:<18} {:>10} -> {:<10} {:>10} {:>10}{flag}",
                    c.id,
                    m.metric,
                    num(m.base),
                    num(m.new),
                    signed(m.delta, ""),
                    signed(m.pct, " %"),
                );
            }
        }
        for id in &self.added {
            let _ = writeln!(out, "  added cell {id}");
        }
        for (id, n) in &self.added_failures {
            let _ = writeln!(out, "  added cell {id}: {n} failed request(s)  REGRESSION");
        }
        for id in &self.removed {
            let _ = writeln!(out, "  removed cell {id}  REGRESSION");
        }
        for g in &self.gates {
            let flag = if g.regression { "  REGRESSION" } else { "" };
            let _ = writeln!(
                out,
                "  gate {} {}/{}: {} -> {}{flag}",
                g.command,
                g.layer,
                g.id,
                status(g.base),
                status(g.new)
            );
        }
        if let Some(d) = &self.determinism {
            let flag = if d.regression { "  REGRESSION" } else { "" };
            let _ = writeln!(out, "  determinism: {} -> {}{flag}", det_text(d.base.as_ref()), det_text(d.new.as_ref()));
        }
        for [label, b, n, d, p, flag] in self.sweep.as_ref().map(|s| sweep_rows(s, true)).unwrap_or_default() {
            let line = format!("  sweep {label:<28} {b:>14} -> {n:<14} {d:>10} {p:>10}  {flag}");
            let _ = writeln!(out, "{}", line.trim_end());
        }
        let n = self.regressions().len();
        let _ = writeln!(out, "{}", if n == 0 { "no regressions".to_string() } else { format!("{n} regression(s)") });
        out
    }
}

/// Markdown report: one table row per cell metric present on either side, then coverage, gates and determinism.
pub fn to_markdown(d: &Diff) -> String {
    let mut out = format!("## Benchmark diff\n\n{}\n\n", d.header());
    for (label, text) in d.workload_notes(md_code) {
        let quote = if label.starts_with("Workload") { "> " } else { "" };
        let _ = write!(out, "{quote}**{label}:** {text}\n\n");
    }
    let _ = write!(out, "Regression threshold: −{} %.\n\n", d.threshold_pct);
    for note in &d.notes {
        let _ = write!(out, "> **Note:** {note}\n\n");
    }
    out.push_str("| Cell | Metric | Base | New | Δ | Δ % | |\n|---|---|---:|---:|---:|---:|---|\n");
    for c in &d.cells {
        for m in c.metrics.iter().filter(|m| m.base.is_some() || m.new.is_some()) {
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {} | {} | {} |",
                c.id,
                m.metric,
                num(m.base),
                num(m.new),
                signed(m.delta, ""),
                signed(m.pct, " %"),
                if m.regression { "**regression**" } else { "" }
            );
        }
    }
    if !d.added.is_empty() || !d.added_failures.is_empty() || !d.removed.is_empty() {
        out.push('\n');
        for id in &d.added {
            let _ = writeln!(out, "- Added cell `{id}`");
        }
        for (id, n) in &d.added_failures {
            let _ = writeln!(out, "- Added cell `{id}` with {n} failed request(s) (**regression**)");
        }
        for id in &d.removed {
            let _ = writeln!(out, "- Removed cell `{id}` (**regression**: coverage lost)");
        }
    }
    if !d.gates.is_empty() {
        out.push_str("\n| Gate | Row | Base | New | |\n|---|---|---|---|---|\n");
        for g in &d.gates {
            let _ = writeln!(
                out,
                "| {} | {}/{} | {} | {} | {} |",
                g.command,
                g.layer,
                g.id,
                status(g.base),
                status(g.new),
                if g.regression { "**regression**" } else { "" }
            );
        }
    }
    if let Some(det) = &d.determinism {
        let _ = writeln!(
            out,
            "\nDeterminism: {} → {}{}",
            det_text(det.base.as_ref()),
            det_text(det.new.as_ref()),
            if det.regression { " (**regression**)" } else { "" }
        );
    }
    if let Some(s) = &d.sweep {
        out.push_str("\n| Sweep | Base | New | Δ | Δ % | |\n|---|---:|---:|---:|---:|---|\n");
        for [label, b, n, delta, pct, flag] in sweep_rows(s, false) {
            let flag = if flag.is_empty() { String::new() } else { "**regression**".into() };
            let _ = writeln!(out, "| {label} | {b} | {n} | {delta} | {pct} | {flag} |");
        }
    }
    let n = d.regressions().len();
    let _ =
        writeln!(out, "\n{}", if n == 0 { "No regressions.".to_string() } else { format!("**{n} regression(s).**") });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::receipt::{CellKind, GateSummary, Hardware, Pressure, RECEIPT_SCHEMA, Recipe, RowSummary};
    use crate::schema::Counts;

    fn cell(id: &str, decode: f64, aggregate: f64) -> Cell {
        Cell {
            id: id.into(),
            kind: CellKind::Floor,
            concurrency: 4,
            requests: 120,
            errors: 0,
            wall_s: 600.0,
            max_tokens: Some(1024),
            gen_tokens_p50: Some(1024.0),
            early_stops: 0,
            prompt_tokens_p50: Some(2400.0),
            target_tokens: None,
            long_prompt_tokens: None,
            long_decode_tok_s_p50: None,
            cached_tokens_p50: None,
            decode_tok_s_p50: Some(decode),
            decode_tok_s_p10: Some(decode * 0.9),
            thinking_decode_tok_s_p50: None,
            thinking_decode_tok_s_p10: None,
            decode_aggregate_tok_s: Some(aggregate),
            burst_tok_s: Some(aggregate * 0.8),
            ttft_s_p50: Some(0.8),
            ttft_s_p99: Some(2.5),
            ttfa_s_p50: None,
            ttfa_samples: 0,
            thinking_truncated: 0,
            decode_tok_s_samples: Vec::new(),
            step_ms_p50: Some(30.0),
            tokens_per_step: Some(1.9),
            prefill_tok_s: None,
            pressure: None,
        }
    }

    fn receipt(cells: Vec<Cell>) -> Receipt {
        Receipt {
            schema: RECEIPT_SCHEMA.into(),
            tool: "sonde-llm test".into(),
            tool_build: None,
            created_utc: "2026-01-01T00:00:00Z".into(),
            recipe: Recipe { name: "r".into(), model: "m".into(), ..Default::default() },
            hardware: Hardware::default(),
            mode: "qualify".into(),
            gates: Vec::new(),
            cells,
            determinism: None,
            notes: Vec::new(),
            sweep: None,
            measure: None,
            kl: None,
            kl_reports: Vec::new(),
            kv_pool_tokens: None,
            vision: None,
            workload: None,
            prompt_set: None,
            workloads: Vec::new(),
            speculative: None,
        }
    }

    fn det(digest: &str, repeat: bool) -> Determinism {
        Determinism {
            digest: digest.into(),
            evidence: "token_ids".into(),
            repeat_identical: repeat,
            reference: None,
            matches_reference: None,
            advisory: None,
            divergence: None,
        }
    }

    #[test]
    fn a_drop_past_the_threshold_is_a_regression_and_a_small_one_is_not() {
        let base = receipt(vec![cell("floor@c4", 100.0, 300.0)]);
        let new = receipt(vec![cell("floor@c4", 95.0, 298.0)]);
        let d = diff(&base, &new, DEFAULT_THRESHOLD_PCT);
        let m = |name: &str| d.cells[0].metrics.iter().find(|m| m.metric == name).unwrap().clone();
        assert!(m("decode_tok_s_p50").regression);
        assert_eq!(m("decode_tok_s_p50").pct, Some(-5.0));
        assert!(!m("decode_aggregate_tok_s").regression, "-0.7 % is within 3 %");
        // decode p10 fell 5 % too, but it is informational.
        assert!(!m("decode_tok_s_p10").regression);
        assert_eq!(d.regressions().len(), 1, "{:?}", d.regressions());
        assert!(d.terminal().contains("REGRESSION"));
        assert!(to_markdown(&d).contains("**regression**"));
        // A looser threshold accepts the same drop; an improvement never regresses.
        assert!(!diff(&base, &new, 10.0).has_regressions());
        assert!(!diff(&new, &base, DEFAULT_THRESHOLD_PCT).has_regressions());
    }

    #[test]
    fn a_slower_first_token_is_a_regression() {
        let base = receipt(vec![cell("floor@c4", 100.0, 300.0)]);
        let mut slower = cell("floor@c4", 100.0, 300.0);
        slower.ttft_s_p50 = slower.ttft_s_p50.map(|t| t * 1.1);
        let d = diff(&base, &receipt(vec![slower.clone()]), DEFAULT_THRESHOLD_PCT);
        let flagged: Vec<&str> = d.cells[0].metrics.iter().filter(|m| m.regression).map(|m| m.metric).collect();
        assert_eq!(flagged, ["ttft_s_p50"]);
        // Faster is never a regression.
        assert!(!diff(&receipt(vec![slower]), &base, DEFAULT_THRESHOLD_PCT).has_regressions());
    }

    #[test]
    fn errors_rising_and_values_vanishing_regress() {
        let base = receipt(vec![cell("floor@c4", 100.0, 300.0)]);
        let mut c = cell("floor@c4", 100.0, 300.0);
        c.errors = 2;
        c.decode_aggregate_tok_s = None;
        // The end-to-end burst figure is informational: halving it alone regresses nothing.
        c.burst_tok_s = c.burst_tok_s.map(|v| v / 2.0);
        let d = diff(&base, &receipt(vec![c]), DEFAULT_THRESHOLD_PCT);
        let flagged: Vec<&str> = d.cells[0].metrics.iter().filter(|m| m.regression).map(|m| m.metric).collect();
        assert_eq!(flagged, ["errors", "decode_aggregate_tok_s"]);
    }

    #[test]
    fn an_added_cell_that_failed_requests_is_a_regression() {
        let base = receipt(vec![cell("floor@c1", 90.0, 90.0)]);
        let mut added = cell("ceiling@c4", 100.0, 400.0);
        added.errors = 3;
        let d = diff(&base, &receipt(vec![cell("floor@c1", 90.0, 90.0), added]), DEFAULT_THRESHOLD_PCT);
        assert!(d.added.is_empty(), "{:?}", d.added);
        assert_eq!(d.added_failures, [("ceiling@c4".to_string(), 3)]);
        assert_eq!(d.regressions(), ["added cell ceiling@c4: 3 failed request(s)"]);
        assert!(d.has_regressions());
        assert!(d.terminal().contains("added cell ceiling@c4: 3 failed request(s)  REGRESSION"));
    }

    fn prefill(id: &str, prompt: f64) -> Cell {
        let mut c = cell(id, 0.0, 0.0);
        c.kind = CellKind::Prefill;
        c.concurrency = 1;
        c.decode_tok_s_p50 = None;
        c.decode_tok_s_p10 = None;
        c.decode_aggregate_tok_s = None;
        c.prefill_tok_s = Some(100.0);
        c.prompt_tokens_p50 = Some(prompt);
        c
    }

    #[test]
    fn a_very_long_context_rung_keeps_its_historical_id_across_receipts() {
        let mut seen = std::collections::BTreeSet::new();
        let first = crate::bench::prefill::rung_id(1_048_576, &mut seen);
        let second = crate::bench::prefill::rung_id(2_054_185, &mut seen);
        assert_eq!((first.as_str(), second.as_str()), ("prefill@1024k", "prefill@2006k"));
        // An old receipt's IDs and one written now join, so neither cell is reported added or removed.
        let old = receipt(vec![prefill("prefill@1024k", 1_040_000.0), prefill("prefill@2006k", 2_040_000.0)]);
        let new = receipt(vec![prefill(&first, 1_040_000.0), prefill(&second, 2_040_000.0)]);
        let d = diff(&old, &new, DEFAULT_THRESHOLD_PCT);
        assert!(d.added.is_empty() && d.removed.is_empty(), "{:?} / {:?}", d.added, d.removed);
        assert_eq!(d.cells.len(), 2);
    }

    #[test]
    fn a_preempted_cells_drop_is_a_note_not_a_regression() {
        let base = receipt(vec![cell("floor@c8", 100.0, 300.0)]);
        let mut bound = cell("floor@c8", 80.0, 240.0);
        bound.pressure = Some(Pressure { samples: 3, kv_peak_pct: Some(96.0), preemptions: Some(2.0) });
        assert!(bound.capacity_bound());
        let d = diff(&base, &receipt(vec![bound.clone()]), DEFAULT_THRESHOLD_PCT);
        // The drop is real and shown, but the server's own preemptions explain it.
        assert!(!d.has_regressions(), "{:?}", d.regressions());
        assert!(d.cells[0].capacity_bound);
        let note = d.notes.first().unwrap_or_else(|| panic!("no note in {d:?}"));
        assert!(note.contains("decode_tok_s_p50") && note.contains("capacity-bound on the new side"), "{note}");
        assert!(d.terminal().contains("note:") && d.terminal().contains("not a regression"), "{}", d.terminal());
        assert!(to_markdown(&d).contains("capacity-bound on the new side"), "{}", to_markdown(&d));
        // The base side being bound explains a new drop too.
        let mut bound_base = cell("floor@c8", 100.0, 300.0);
        bound_base.pressure = Some(Pressure { samples: 3, kv_peak_pct: Some(96.0), preemptions: Some(2.0) });
        let d = diff(&receipt(vec![bound_base]), &receipt(vec![cell("floor@c8", 80.0, 240.0)]), DEFAULT_THRESHOLD_PCT);
        assert!(!d.has_regressions() && d.notes.iter().any(|n| n.contains("the base side")), "{:?}", d.notes);
        // Failed requests are not a rate drop: still a regression on a bound cell.
        let mut failing = bound;
        failing.errors = 1;
        let d = diff(&base, &receipt(vec![failing]), DEFAULT_THRESHOLD_PCT);
        assert_eq!(d.regressions(), ["floor@c8 errors: 0 -> 1"]);
        // Pressure without the preemption counter claims nothing.
        let mut unmeasured = cell("floor@c8", 80.0, 240.0);
        unmeasured.pressure = Some(Pressure { samples: 1, kv_peak_pct: Some(96.0), preemptions: None });
        let d = diff(&base, &receipt(vec![unmeasured]), DEFAULT_THRESHOLD_PCT);
        assert!(d.has_regressions() && d.notes.is_empty(), "{:?}", d.regressions());
    }

    #[test]
    fn added_and_removed_cells() {
        let base = receipt(vec![cell("floor@c1", 90.0, 90.0), cell("floor-long@c8", 40.0, 280.0)]);
        let new = receipt(vec![cell("floor@c1", 90.0, 90.0), cell("ceiling@c1", 170.0, 168.0)]);
        let d = diff(&base, &new, DEFAULT_THRESHOLD_PCT);
        assert_eq!(d.added, ["ceiling@c1"]);
        assert_eq!(d.removed, ["floor-long@c8"]);
        assert_eq!(d.cells.len(), 1);
        assert_eq!(d.regressions(), ["cell floor-long@c8 vanished"]);
        let md = to_markdown(&d);
        assert!(md.contains("Added cell `ceiling@c1`") && md.contains("Removed cell `floor-long@c8`"), "{md}");
    }

    /// A sweep receipt from (concurrency, throughput, per-stream p50) levels.
    fn sweep(levels: &[(u32, f64, f64)], knee: Option<u32>, peak: Option<u32>) -> Receipt {
        let level = |&(c, thr, p50): &(u32, f64, f64)| SweepLevel {
            concurrency: c,
            refinement: false,
            window_s: 15.0,
            rse: Some(0.01),
            throughput_tok_s: Some(thr),
            decode_aggregate_tok_s: Some(p50 * f64::from(c)),
            decode_tok_s_p50: Some(p50),
            decode_tok_s_p10: Some(p50 * 0.9),
            ttft_s_p50: Some(0.3),
            ttft_s_p90: Some(0.6),
            requests: 10,
            errors: 0,
            preemptions: None,
            inconclusive: false,
            cut: false,
        };
        let mut r = receipt(vec![]);
        r.mode = "sweep".into();
        r.sweep = Some(Sweep {
            levels: levels.iter().map(level).collect(),
            knee,
            knee_not_reached_above: None,
            peak,
            stop_reason: StopReason::Saturated,
            stop_detail: "flat".into(),
            stop_confirmed: true,
            max_tokens: 256,
            prefix_tokens: 2048,
            wall_s: 120.0,
            settings: crate::schema::SweepConfig::default(),
        });
        r.validate().unwrap();
        r
    }

    #[test]
    fn a_lower_knee_or_peak_is_a_sweep_regression() {
        let base =
            sweep(&[(1, 100.0, 100.0), (4, 380.0, 95.0), (8, 700.0, 88.0), (12, 710.0, 59.0)], Some(8), Some(12));
        let same = diff(&base, &base, DEFAULT_THRESHOLD_PCT);
        assert!(same.sweep.is_some() && !same.has_regressions(), "{:?}", same.regressions());
        assert!(same.terminal().ends_with("no regressions\n"), "{}", same.terminal());

        // The knee moved down to 4, and the old knee level lost half its throughput and per-stream decode.
        let worse = sweep(&[(1, 100.0, 100.0), (4, 380.0, 95.0), (8, 390.0, 49.0)], Some(4), Some(8));
        let d = diff(&base, &worse, DEFAULT_THRESHOLD_PCT);
        let s = d.sweep.as_ref().unwrap();
        assert!(s.knee_regression && s.peak.regression, "{s:?}");
        assert_eq!(
            d.regressions(),
            [
                "sweep knee: c8 -> c4",
                "sweep peak throughput: 710 (c12) -> 390 (c8) (-45.1 %)",
                "sweep throughput_tok_s at c8: 700 -> 390 (-44.3 %)",
                "sweep decode_tok_s_p50 at c8: 88 -> 49 (-44.3 %)"
            ]
        );
        assert!(d.terminal().contains("REGRESSION") && to_markdown(&d).contains("| knee | c8 | c4 |"), "{d:?}");
        // The other way round everything improved.
        assert!(!diff(&worse, &base, DEFAULT_THRESHOLD_PCT).has_regressions());

        // Only the peak fell, past the threshold: one regression.
        let lower_peak =
            sweep(&[(1, 100.0, 100.0), (4, 380.0, 95.0), (8, 700.0, 88.0), (12, 680.0, 57.0)], Some(8), Some(8));
        let d = diff(&base, &lower_peak, DEFAULT_THRESHOLD_PCT);
        assert!(!d.has_regressions(), "-1.4 % is inside the threshold: {:?}", d.regressions());
        assert!(diff(&base, &lower_peak, 1.0).has_regressions());
    }

    #[test]
    fn a_knee_that_moved_by_noise_alone_is_not_a_regression() {
        // The base's knee at 12 gained 5.1 %; the new run's 12 gained 4.9 % (inside the noise) and its knee reads 8,
        // but the throughput at 12 is within the threshold: no regression.
        let base =
            sweep(&[(1, 100.0, 100.0), (4, 380.0, 95.0), (8, 700.0, 88.0), (12, 736.0, 61.0)], Some(12), Some(12));
        let noisy =
            sweep(&[(1, 100.0, 100.0), (4, 380.0, 95.0), (8, 702.0, 88.0), (12, 736.0, 61.0)], Some(8), Some(12));
        let d = diff(&base, &noisy, DEFAULT_THRESHOLD_PCT);
        let s = d.sweep.as_ref().unwrap();
        assert!(!s.knee_regression && !d.has_regressions(), "{:?}", d.regressions());
        assert!(d.terminal().contains("sweep knee") && !d.terminal().contains("REGRESSION"), "{}", d.terminal());
        // A lower knee whose old level the new sweep never measured counts (that level is not compared itself).
        let skipped = sweep(&[(1, 100.0, 100.0), (4, 380.0, 95.0), (8, 740.0, 88.0)], Some(8), Some(8));
        let d = diff(&base, &skipped, DEFAULT_THRESHOLD_PCT);
        assert_eq!(d.regressions(), ["sweep knee: c12 -> c8"]);
        assert!(d.terminal().contains("not measured"), "{}", d.terminal());
    }

    #[test]
    fn errors_at_a_level_the_base_never_measured_regress() {
        let base = sweep(&[(1, 100.0, 100.0), (4, 380.0, 95.0), (8, 700.0, 88.0)], Some(8), Some(8));
        let mut refined =
            sweep(&[(1, 100.0, 100.0), (4, 380.0, 95.0), (6, 560.0, 90.0), (8, 700.0, 88.0)], Some(8), Some(8));
        let s = refined.sweep.as_mut().unwrap();
        (s.levels[2].refinement, s.levels[2].errors) = (true, 3);
        refined.validate().unwrap();
        let d = diff(&base, &refined, DEFAULT_THRESHOLD_PCT);
        assert_eq!(d.regressions(), ["sweep errors at c6: 0 -> 3"]);
    }

    #[test]
    fn rising_errors_and_a_sweep_that_broke_off_regress() {
        let base = sweep(&[(1, 100.0, 100.0), (4, 380.0, 95.0), (8, 700.0, 88.0)], Some(8), Some(8));
        let mut failing = base.clone();
        let s = failing.sweep.as_mut().unwrap();
        s.levels[2].errors = 2;
        (s.stop_reason, s.knee, s.knee_not_reached_above) = (StopReason::Errors, None, Some(4));
        s.peak = Some(4);
        failing.validate().unwrap();
        let d = diff(&base, &failing, DEFAULT_THRESHOLD_PCT);
        let regressions = d.regressions();
        assert!(regressions.contains(&"sweep errors at c8: 0 -> 2".to_string()), "{regressions:?}");
        assert!(regressions.contains(&"sweep stop: saturated -> errors".to_string()), "{regressions:?}");
        assert!(to_markdown(&d).contains("| errors at c8 | 0 | 2 | +2 |"), "{}", to_markdown(&d));
        // Both broke off: the stop is no regression by itself (the errors still are).
        let d = diff(&failing, &failing, DEFAULT_THRESHOLD_PCT);
        assert!(!d.has_regressions(), "{:?}", d.regressions());
        // A budget stop where the base saturated regresses; the reverse does not.
        let mut cut = base.clone();
        cut.sweep.as_mut().unwrap().stop_reason = StopReason::Budget;
        assert_eq!(diff(&base, &cut, DEFAULT_THRESHOLD_PCT).regressions(), ["sweep stop: saturated -> budget"]);
        assert!(!diff(&cut, &base, DEFAULT_THRESHOLD_PCT).has_regressions());
        // A vanished sweep regresses; receipts without sweeps carry no sweep comparison.
        let mut gone = base.clone();
        (gone.mode, gone.sweep) = ("screen".into(), None);
        let d = diff(&base, &gone, DEFAULT_THRESHOLD_PCT);
        assert!(d.regressions().iter().any(|r| r == "sweep stop: saturated -> absent"), "{:?}", d.regressions());
        assert!(diff(&receipt(vec![]), &receipt(vec![]), DEFAULT_THRESHOLD_PCT).sweep.is_none());
    }

    #[test]
    fn sweeps_under_other_settings_are_not_comparable() {
        let base = sweep(&[(1, 100.0, 100.0), (8, 700.0, 88.0)], Some(8), Some(8));
        comparable(&base, &base).unwrap();
        comparable(&base, &receipt(vec![])).unwrap();
        let mut other = base.clone();
        let s = other.sweep.as_mut().unwrap();
        (s.max_tokens, s.settings.min_gain, s.settings.levels) = (1024, 0.1, vec![1, 8]);
        let e = comparable(&base, &other).unwrap_err();
        assert!(e.contains("max_tokens (256 vs 1024)") && e.contains("settings.min_gain (0.05 vs 0.1)"), "{e}");
        assert!(e.contains("settings.levels ([1,2,4,8,12,16,24,32,48,64] vs [1,8])") && !e.contains("prefix"), "{e}");
    }

    #[test]
    fn gate_and_determinism_changes() {
        let gate = |status: Status| GateSummary {
            command: "gate".into(),
            status,
            counts: Counts::default(),
            rows: vec![RowSummary { layer: "cliff".into(), id: "long-concurrency".into(), need: "N14".into(), status }],
        };
        let mut base = receipt(vec![]);
        base.gates = vec![gate(Status::Pass)];
        base.determinism = Some(det("token_ids:sha256:aa", true));
        let mut new = receipt(vec![]);
        new.gates = vec![gate(Status::Fail)];
        new.determinism = Some(det("token_ids:sha256:bb", true));
        let d = diff(&base, &new, DEFAULT_THRESHOLD_PCT);
        assert_eq!(d.gates.len(), 1);
        assert!(d.gates[0].regression);
        let det_change = d.determinism.as_ref().unwrap();
        // A new digest alone is a reported change (a kernel update may move greedy output), not a regression.
        assert!(det_change.digest_changed && !det_change.regression);
        assert_eq!(d.regressions().len(), 1);

        new.determinism = Some(det("token_ids:sha256:bb", false));
        assert!(diff(&base, &new, DEFAULT_THRESHOLD_PCT).determinism.unwrap().regression);
        // Declared advisory: the fork is shown, not counted as a regression.
        new.determinism.as_mut().unwrap().advisory = Some("not batch-invariant".into());
        let advisory = diff(&base, &new, DEFAULT_THRESHOLD_PCT).determinism.unwrap();
        assert!(!advisory.regression && det_text(advisory.new.as_ref()).contains("NOT repeatable, advisory"));
        let same = diff(&base, &base, DEFAULT_THRESHOLD_PCT);
        assert!(same.gates.is_empty() && same.determinism.is_none() && !same.has_regressions());
        assert!(same.terminal().ends_with("no regressions\n"));
    }

    #[test]
    fn diff_highlights_sampling_regime_changes() {
        let mut base = receipt(vec![]);
        let mut new = receipt(vec![]);
        let make_wl = |req: serde_json::Value, sha: &str| {
            let mut components = serde_json::Map::new();
            components.insert("request".into(), req);
            Workload { sha256: sha.into(), components }
        };
        base.workload = Some(make_wl(serde_json::json!({"temperature": 0}), "sha256:base"));
        new.workload = Some(make_wl(serde_json::json!({"temperature": 1.0, "top_p": 0.95}), "sha256:new"));
        let d = diff(&base, &new, DEFAULT_THRESHOLD_PCT);
        let term = d.terminal();
        assert!(term.contains("SAMPLING REGIME CHANGED:"), "{term}");
        assert!(term.contains("request.temperature (0 -> 1.0)"), "{term}");
        assert!(term.contains("request.top_p"), "{term}");
        let md = to_markdown(&d);
        assert!(md.contains("Sampling regime changed"), "{md}");
    }
}
