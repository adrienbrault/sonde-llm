//! `sonde-llm screen`: fast workload-weighted screening over the top-weight shapes of a private workload profile,
//! optionally paired with an interleaved in-boot A/B capture, Prometheus telemetry, and a fast teacher-forced KL
//! canary. Prints one decision line (`KEEP` / `KILL` / `ESCALATE`) with the workload-time delta and KL canary summary.

use std::collections::BTreeSet;
use std::path::PathBuf;

use serde::Serialize;

use super::measure::{self, InbootOptions, InbootToggle};
use super::receipt::{ChangeClass, Recipe};
use super::score;
use super::verdict::{self, MetricOverride, Options as VerdictOptions, Verdict};
use crate::check::Ctx;
use crate::kl::{self, Thresholds};
use crate::schema::{TargetProfile, config_err};
use crate::stats::rule::{Decision as RuleDecision, Rule};

pub const SCREEN_SCHEMA: &str = "sonde-llm/screen/v1";
pub const DEFAULT_TOP_CELLS: usize = 3;
pub const DEFAULT_CANARY_MAX_KL: f64 = 0.05;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ScreenDecision {
    Keep,
    Kill,
    Escalate,
}

impl ScreenDecision {
    pub fn as_str(self) -> &'static str {
        match self {
            ScreenDecision::Keep => "KEEP",
            ScreenDecision::Kill => "KILL",
            ScreenDecision::Escalate => "ESCALATE",
        }
    }

    /// Exit codes: 0 KEEP, 1 KILL, 3 ESCALATE.
    pub fn exit_code(self) -> i32 {
        match self {
            ScreenDecision::Keep => 0,
            ScreenDecision::Kill => 1,
            ScreenDecision::Escalate => 3,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ScreenOptions {
    pub workload_path: PathBuf,
    pub top_cells: usize,
    pub seed: String,
    pub class: ChangeClass,
    pub inboot_pairs: usize,
    pub base_arm: String,
    pub candidate_arm: String,
    pub toggle: InbootToggle,
    pub telemetry: bool,
    pub metrics_url: Option<String>,
    pub profile_hook: Option<String>,
    pub metric: Option<MetricOverride>,
    pub boot_id: Option<String>,
    pub run_dir: Option<PathBuf>,
    pub force: bool,
    pub kl_canary: Option<usize>,
    pub kl_ref: Option<PathBuf>,
    pub max_kl: f64,
    pub max_pos_kl: Option<f64>,
    pub recipe: Recipe,
    pub hardware_notes: Vec<String>,
    /// Warn when a concurrent shape's steady overlap is shorter than this many seconds. `0` disables it.
    pub min_overlap_s: f64,
    /// Reuse the first pair's prompt prefix across the screen's pairs.
    pub reuse_prefix: bool,
    /// Rewrite this JSON file after each screen pair.
    pub status_file: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SelectedCell {
    pub id: String,
    pub weight: f64,
    pub weight_share: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision: Option<RuleDecision>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CanarySummary {
    pub positions: usize,
    pub mean_kl: f64,
    pub max_kl: f64,
    pub p95_kl: f64,
    pub top1_agreement: f64,
    pub max_kl_limit: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_pos_kl_limit: Option<f64>,
    pub passed: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub breaches: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ScreenReport {
    pub schema: String,
    pub decision: ScreenDecision,
    pub reasons: Vec<String>,
    /// Workload-weighted fractional time saved in percent (positive = faster, negative = slower).
    pub workload_time_pct: f64,
    /// Paired half-width in percent (same units as `workload_time_pct`).
    pub half_width_pct: f64,
    /// Share of the workload profile's total weight covered by the selected top cells.
    pub covered_weight_share: f64,
    pub pairs: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub planned_pairs: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metric: Option<MetricOverride>,
    pub cells: Vec<SelectedCell>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub canary: Option<CanarySummary>,
}

impl ScreenReport {
    /// One clear headline decision line: `KEEP`/`KILL`/`ESCALATE`, workload time delta, and KL canary summary.
    pub fn headline(&self) -> String {
        let canary = match &self.canary {
            Some(c) => format!(
                "KL canary: mean {:.4} nats, max {:.4} nats ({} pos, {})",
                c.mean_kl,
                c.max_kl,
                c.positions,
                if c.passed { "pass" } else { "FAIL" }
            ),
            None => "KL canary: skipped".to_string(),
        };
        format!(
            "{}: {:+.2}% workload time (±{:.2}%) | {canary}",
            self.decision.as_str(),
            self.workload_time_pct,
            self.half_width_pct
        )
    }

    pub fn terminal(&self) -> String {
        let mut out = format!("{}\n", self.headline());
        let pairs_desc = match self.planned_pairs {
            Some(planned) if self.pairs < planned => {
                format!("{} of {planned} pair(s) ({} unrun, stopped early)", self.pairs, planned - self.pairs)
            }
            _ => format!("{} pair(s)", self.pairs),
        };
        out.push_str(&format!(
            "screen: {pairs_desc}, covered {:.1}% of workload weight across {} cell(s){}\n",
            self.covered_weight_share * 100.0,
            self.cells.len(),
            self.metric.map_or(String::new(), |m| format!(" (metric {})", m.as_str()))
        ));
        for c in &self.cells {
            let pct = c.mean_pct.map_or_else(|| "—".to_string(), |v| format!("{v:+.2}%"));
            let dec = c.decision.map_or("undecided", |d| d.as_str());
            out.push_str(&format!(
                "  {:<18} weight={:>6.1}%  delta={:>8}  {}\n",
                c.id,
                c.weight_share * 100.0,
                pct,
                dec
            ));
        }
        for r in &self.reasons {
            out.push_str(&format!("  reason: {r}\n"));
        }
        out
    }
}

/// Select the top `top_cells` shapes present in both `profile.bench.shapes` and `workload.weights`, ordered by weight
/// descending (tie-broken by shape ID), and return a filtered copy of `profile` whose `bench.shapes` and
/// `bench.verdict` reference only those shapes.
pub fn select_top_shapes(
    profile: &TargetProfile,
    workload: &score::Profile,
    top_cells: usize,
) -> Result<(TargetProfile, Vec<(String, f64)>), String> {
    if top_cells == 0 {
        return Err("--top-cells must be at least 1".into());
    }
    let mut ranked: Vec<(String, f64)> =
        profile.bench.shapes.iter().filter_map(|s| workload.weights.get(&s.id).map(|w| (s.id.clone(), *w))).collect();
    if ranked.is_empty() {
        return Err("none of the profile's bench.shapes appear in --workload-profile weights: nothing to screen".into());
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(top_cells);
    let keep: BTreeSet<&str> = ranked.iter().map(|(id, _)| id.as_str()).collect();
    let mut filtered = profile.clone();
    filtered.bench.shapes.retain(|s| keep.contains(s.id.as_str()));
    filtered.bench.verdict.shape_margins.retain(|k, _| keep.contains(k.as_str()));
    filtered.bench.verdict.boot_floors.retain(|k, _| keep.contains(k.as_str()));
    filtered.bench.verdict.gain_shapes.retain(|k| keep.contains(k.as_str()));
    Ok((filtered, ranked))
}

/// Score a completed screen verdict against the selected workload weights and optional KL canary, producing a
/// `KEEP` / `KILL` / `ESCALATE` decision.
pub fn score_screen(
    v: &Verdict,
    selected: &[(String, f64)],
    total_workload_weight: f64,
    metric: Option<MetricOverride>,
    canary: Option<CanarySummary>,
) -> Result<ScreenReport, String> {
    let selected_weight: f64 = selected.iter().map(|(_, w)| *w).sum();
    if !(selected_weight > 0.0 && total_workload_weight > 0.0) {
        return Err("screen needs positive selected workload weight".into());
    }
    let mut shape_series: Vec<(&str, f64, &verdict::ShapeVerdict, std::collections::BTreeMap<usize, f64>)> = Vec::new();
    for (id, w) in selected {
        if let Some(sv) = v.shapes.iter().find(|s| s.id == *id)
            && !sv.d.is_empty()
        {
            let indices: Vec<usize> = if sv.void.base.is_empty() && sv.void.candidate.is_empty() {
                (0..sv.d.len()).collect()
            } else {
                (0..v.pairs)
                    .filter(|&k| !sv.void.base.contains(&(k as u32)) && !sv.void.candidate.contains(&(k as u32)))
                    .collect()
            };
            let by_pair: std::collections::BTreeMap<usize, f64> = if indices.len() == sv.d.len() {
                indices.into_iter().zip(sv.d.iter().copied()).collect()
            } else {
                sv.d.iter().copied().enumerate().collect()
            };
            shape_series.push((id.as_str(), *w, sv, by_pair));
        }
    }
    let common_pairs: Vec<usize> = match shape_series.first() {
        Some((_, _, _, first)) => {
            first.keys().copied().filter(|k| shape_series[1..].iter().all(|(_, _, _, m)| m.contains_key(k))).collect()
        }
        None => Vec::new(),
    };
    let covered_weight: f64 = shape_series.iter().map(|(_, w, _, _)| *w).sum();
    if shape_series.is_empty() || common_pairs.is_empty() || !covered_weight.is_finite() || covered_weight <= 0.0 {
        return Err("no usable paired blocks were measured for the selected screen cells".into());
    }
    // Per-pair weighted fractional workload time saved: sum(w_s * (1 - exp(-d_{i,s}))) / sum(w_s).
    let mut pair_deltas = Vec::with_capacity(common_pairs.len());
    for pair_idx in &common_pairs {
        let saved: f64 = shape_series.iter().map(|(_, w, _, m)| *w * (1.0 - (-m[pair_idx]).exp())).sum();
        pair_deltas.push(saved / covered_weight);
    }
    let rule = Rule::inboot(0.01, 0.05, v.max_pairs.max(common_pairs.len()))?;
    let look = rule.look(&pair_deltas);
    let (mean_frac, hw_frac) = match look {
        Some(l) => (l.summary.mean, l.half_width),
        None => {
            let m = crate::stats::mean(&pair_deltas).unwrap_or(0.0);
            (m, f64::NAN)
        }
    };
    let workload_time_pct = mean_frac * 100.0;
    let half_width_pct = if hw_frac.is_finite() { hw_frac * 100.0 } else { 0.0 };

    let mut reasons = Vec::new();
    let canary_failed = canary.as_ref().is_some_and(|c| !c.passed);
    if let Some(c) = canary.as_ref().filter(|c| !c.passed) {
        reasons.push(format!(
            "KL canary failed (mean {:.4} nats, max {:.4} nats, limit {:.4} nats)",
            c.mean_kl, c.max_kl, c.max_kl_limit
        ));
    }
    let shape_regressions: Vec<String> = shape_series
        .iter()
        .filter(|(_, _, sv, _)| sv.decision.is_some_and(|d| d.decision == RuleDecision::Regression))
        .map(|(id, _, _, _)| (*id).to_string())
        .collect();
    if !shape_regressions.is_empty() {
        reasons.push(format!("shape regression on {}", shape_regressions.join(", ")));
    }
    let credible_loss = look.is_some_and(|l| l.summary.mean + l.half_width < 0.0);
    let credible_gain = look.is_some_and(|l| l.summary.mean - l.half_width > 0.0);
    if credible_loss {
        reasons.push(format!("credible workload regression ({workload_time_pct:+.2}% ±{half_width_pct:.2}%)"));
    }

    let pairs_used = common_pairs.len();
    let decision = if canary_failed || credible_loss || !shape_regressions.is_empty() {
        ScreenDecision::Kill
    } else if credible_gain {
        reasons.push(format!("credible workload gain ({workload_time_pct:+.2}% ±{half_width_pct:.2}%)"));
        ScreenDecision::Keep
    } else {
        reasons.push(format!(
            "inconclusive at {pairs_used} pair(s) ({workload_time_pct:+.2}% ±{half_width_pct:.2}%): escalate to full run"
        ));
        ScreenDecision::Escalate
    };

    let cells = selected
        .iter()
        .map(|(id, w)| {
            let sv = v.shapes.iter().find(|s| s.id == *id);
            let mean_pct = sv.and_then(|s| crate::stats::mean(&s.d)).map(|d| (1.0 - (-d).exp()) * 100.0);
            SelectedCell {
                id: id.clone(),
                weight: *w,
                weight_share: *w / total_workload_weight,
                mean_pct,
                decision: sv.and_then(|s| s.decision.map(|l| l.decision)),
            }
        })
        .collect();

    Ok(ScreenReport {
        schema: SCREEN_SCHEMA.into(),
        decision,
        reasons,
        workload_time_pct,
        half_width_pct,
        covered_weight_share: covered_weight / total_workload_weight,
        pairs: pairs_used,
        planned_pairs: None,
        metric,
        cells,
        canary,
    })
}

fn kl_fail_report(
    canary: CanarySummary,
    selected: &[(String, f64)],
    total_workload_weight: f64,
    planned_pairs: usize,
    metric: Option<MetricOverride>,
) -> ScreenReport {
    let breach_note =
        if canary.breaches.is_empty() { String::new() } else { format!(" ({})", canary.breaches.join("; ")) };
    let reason = format!(
        "KL_FAIL: mean {:.4} nats, max {:.4} nats, limit {:.4} nats{breach_note}; skipped {planned_pairs} speed pair(s)",
        canary.mean_kl, canary.max_kl, canary.max_kl_limit
    );
    let cells = selected
        .iter()
        .map(|(id, w)| SelectedCell {
            id: id.clone(),
            weight: *w,
            weight_share: if total_workload_weight > 0.0 { *w / total_workload_weight } else { 0.0 },
            mean_pct: None,
            decision: None,
        })
        .collect();
    ScreenReport {
        schema: SCREEN_SCHEMA.into(),
        decision: ScreenDecision::Kill,
        reasons: vec![reason],
        workload_time_pct: 0.0,
        half_width_pct: 0.0,
        covered_weight_share: 0.0,
        pairs: 0,
        planned_pairs: Some(planned_pairs),
        metric,
        cells,
        canary: Some(canary),
    }
}

fn verdict_inputs(runs: &[(PathBuf, measure::MeasureRun)]) -> Vec<verdict::Input> {
    runs.iter()
        .map(|(path, run)| {
            let tool_build = run.receipt.tool_build.clone();
            let gpus = run.receipt.hardware.gpus.clone();
            let notes = run.receipt.notes.clone();
            let block = run.receipt.measure.clone().expect("measure run carries a block");
            verdict::Input { name: path.display().to_string(), block, gpus, notes, tool_build }
        })
        .collect()
}

/// Run the fast screen workflow end-to-end against a running server.
pub async fn run(ctx: &Ctx, opts: &ScreenOptions) -> anyhow::Result<ScreenReport> {
    if opts.inboot_pairs < 2 {
        return Err(config_err("screen needs --inboot-pairs >= 2"));
    }
    if opts.kl_canary.is_some() && opts.kl_ref.is_none() {
        return Err(config_err("--kl-canary requires --kl-ref <PATH>"));
    }
    let (workload, _, _) = score::Profile::read(&opts.workload_path).map_err(config_err)?;
    let (filtered_profile, selected) =
        select_top_shapes(&ctx.profile, &workload, opts.top_cells).map_err(config_err)?;
    let mut filtered_ctx = ctx.clone();
    filtered_ctx.profile = filtered_profile.into();

    let kl_reference = match &opts.kl_ref {
        Some(p) => Some(kl::io::read_record(p).map_err(config_err)?),
        None => None,
    };

    // Run the cheap KL canary first so a broken quant/kernel aborts before burning GPU minutes on speed pairs.
    let canary = if let (Some(max_pos), Some(ref_rec)) = (opts.kl_canary, &kl_reference) {
        let (off, on) = match &opts.toggle {
            InbootToggle::File { off_val, on_val, .. } | InbootToggle::Cmd { off_val, on_val, .. } => {
                (off_val.as_str(), on_val.as_str())
            }
            InbootToggle::None => ("", ""),
        };
        measure::apply_inboot_toggle(&opts.toggle, &opts.candidate_arm, on, 0).await?;
        let thresholds = Thresholds { max_kl: Some(opts.max_kl), ..Default::default() };
        let canary_res = kl::canary(&filtered_ctx, ref_rec, max_pos, thresholds).await;
        let comp = match canary_res {
            Ok(Ok(c)) => c,
            Ok(Err(e)) => {
                let _ = measure::apply_inboot_toggle(&opts.toggle, &opts.base_arm, off, 0).await;
                return Err(anyhow::anyhow!("KL canary failed: {e}"));
            }
            Err(e) => {
                let _ = measure::apply_inboot_toggle(&opts.toggle, &opts.base_arm, off, 0).await;
                return Err(e.into());
            }
        };
        let mut breaches = comp.breaches.clone();
        if let Some(lim) = opts.max_pos_kl
            && comp.max_kl > lim
        {
            breaches.push(format!("max position KL {:.4} nats > {:.4} nats", comp.max_kl, lim));
        }
        let passed = breaches.is_empty() && comp.mean_kl <= opts.max_kl && comp.positions > 0;
        let summary = CanarySummary {
            positions: comp.positions,
            mean_kl: comp.mean_kl,
            max_kl: comp.max_kl,
            p95_kl: comp.p95_kl,
            top1_agreement: comp.top1_agreement,
            max_kl_limit: opts.max_kl,
            max_pos_kl_limit: opts.max_pos_kl,
            passed,
            breaches,
        };
        if !summary.passed {
            let _ = measure::apply_inboot_toggle(&opts.toggle, &opts.base_arm, off, 0).await;
            return Ok(kl_fail_report(summary, &selected, workload.total_weight(), opts.inboot_pairs, opts.metric));
        }
        Some(summary)
    } else {
        None
    };

    let _tmp;
    let run_dir = match &opts.run_dir {
        Some(dir) => dir.clone(),
        None => {
            _tmp = tempfile::tempdir()?;
            _tmp.path().to_path_buf()
        }
    };
    let inboot_opts = InbootOptions {
        seed: opts.seed.clone(),
        start_block: 0,
        pairs: opts.inboot_pairs,
        base_arm: opts.base_arm.clone(),
        candidate_arm: opts.candidate_arm.clone(),
        class: opts.class,
        recipe: opts.recipe.clone(),
        hardware_notes: opts.hardware_notes.clone(),
        boot_id: opts.boot_id.clone(),
        run_dir: run_dir.clone(),
        run: Some("screen".into()),
        force: opts.force,
        toggle: opts.toggle.clone(),
        telemetry: opts.telemetry,
        metrics_url: opts.metrics_url.clone(),
        profile_hook: opts.profile_hook.clone(),
        pre_shape_cmd: None,
        post_shape_cmd: None,
        reuse_prefix: opts.reuse_prefix,
        matrix: Vec::new(),
        toggle_base: None,
        min_overlap_s: opts.min_overlap_s,
        status_file: opts.status_file.clone(),
        status_phase: "screen".into(),
        target_rse: None,
    };
    let vopts = VerdictOptions {
        base: opts.base_arm.clone(),
        candidate: Some(opts.candidate_arm.clone()),
        waive_gpu_state: !ctx.profile.telemetry.nvidia_smi,
        inboot: true,
        metric: opts.metric,
        ..Default::default()
    };
    let total_weight = workload.total_weight();
    let mut stopped_early_at: Option<usize> = None;
    let runs = measure::run_inboot_until(&filtered_ctx, &inboot_opts, |completed, so_far| {
        if completed < 2 || completed >= opts.inboot_pairs {
            return false;
        }
        let inputs = verdict_inputs(so_far);
        let Ok(v) = verdict::verdict(&inputs, &vopts) else {
            return false;
        };
        let stop = v.outcome == verdict::Outcome::Fail
            || score_screen(&v, &selected, total_weight, opts.metric, canary.clone())
                .is_ok_and(|rep| rep.decision == ScreenDecision::Kill);
        if stop {
            stopped_early_at = Some(completed);
        }
        stop
    })
    .await?;
    let inputs = verdict_inputs(&runs);
    let v = verdict::verdict(&inputs, &vopts).map_err(config_err)?;
    let mut report = score_screen(&v, &selected, total_weight, opts.metric, canary).map_err(config_err)?;
    if let Some(completed) = stopped_early_at {
        let unrun = opts.inboot_pairs.saturating_sub(completed);
        report.planned_pairs = Some(opts.inboot_pairs);
        report.reasons.push(format!(
            "stopped early after {completed} of {} pairs on decisive regression ({unrun} unrun)",
            opts.inboot_pairs
        ));
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::receipt::{Block, Boot, Comparability, MeasuredShape, PassRecord, PassStats, ShapeSummary};
    use crate::schema::VerdictConfig;
    use serde_json::json;

    #[test]
    fn select_top_shapes_picks_highest_weights_and_prunes_verdict() {
        let profile: TargetProfile = serde_json::from_value(json!({
            "bench": {
                "shapes": [
                    {"id": "small", "concurrency": 1, "context_tokens": 64, "content": "prose", "answer_tokens": 32, "passes": 2},
                    {"id": "mid", "concurrency": 2, "context_tokens": 64, "content": "prose", "answer_tokens": 32, "passes": 2},
                    {"id": "big", "concurrency": 4, "context_tokens": 64, "content": "prose", "answer_tokens": 32, "passes": 2},
                    {"id": "extra", "concurrency": 8, "context_tokens": 64, "content": "prose", "answer_tokens": 32, "passes": 2}
                ],
                "verdict": {
                    "shape_margins": {"small": 0.02, "big": 0.01},
                    "gain_shapes": ["small", "big"]
                }
            }
        }))
        .unwrap();
        let workload: score::Profile = serde_json::from_value(json!({
            "schema": "sonde-llm/workload/v1",
            "name": "test",
            "objective": "improvement",
            "min_coverage": 0.5,
            "weights": {"small": 100.0, "mid": 500.0, "big": 1000.0}
        }))
        .unwrap();
        let (filtered, selected) = select_top_shapes(&profile, &workload, 2).unwrap();
        assert_eq!(selected, vec![("big".into(), 1000.0), ("mid".into(), 500.0)]);
        let ids: Vec<&str> = filtered.bench.shapes.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, vec!["mid", "big"]);
        assert_eq!(filtered.bench.verdict.gain_shapes, vec!["big"]);
        assert!(filtered.bench.verdict.shape_margins.contains_key("big"));
        assert!(!filtered.bench.verdict.shape_margins.contains_key("small"));
    }

    fn dummy_input(arm: &str, k: u32, started: f64, step_ms: f64, cfg: &VerdictConfig) -> verdict::Input {
        let shape = serde_json::from_value(json!({
            "id": "big", "concurrency": 4, "context_tokens": 64, "content": "prose", "answer_tokens": 32, "passes": 2
        }))
        .unwrap();
        let pass = PassRecord {
            index: 0,
            started_unix_s: started,
            ended_unix_s: started + 1.0,
            stats: Some(PassStats {
                window_s: 1.0,
                gaps: 100,
                step_ms,
                step_ms_p50: step_ms,
                stalls: 0,
                step_ms_ex_stalls: step_ms,
                clocks: 1,
                missing_frames: 0.0,
                double_gaps: 0.0,
                lone_gaps: Some(100),
                bunched: 0.0,
                tokens_per_step: 2.0,
                tokens_per_step_exact: true,
                decode_tok_s_p50: 2000.0 / step_ms,
                decode_in_window: true,
                decode_aggregate_tok_s: Some(8000.0 / step_ms),
                tail_share: 0.0,
                ttft_s_p50: 0.1,
                gen_tokens: 200,
                frames: 100,
                stream_steps: 100,
            }),
            unmeasured: None,
        };
        let summary = ShapeSummary {
            passes: 1,
            step_ms,
            step_ms_cv: Some(0.001),
            step_ms_ex_stalls: step_ms,
            stalls: 0,
            missing_frames: 0.0,
            double_gaps: 0.0,
            tokens_per_step: 2.0,
            tokens_per_step_exact: true,
            decode_tok_s: 2000.0 / step_ms,
            decode_tok_s_cv: Some(0.001),
            decode_in_window: true,
            decode_aggregate_tok_s: Some(8000.0 / step_ms),
            tail_share: 0.0,
            ttft_s_p50: 0.1,
        };
        verdict::Input {
            name: format!("{arm}-b{k}.json"),
            block: Block {
                seed: "s".into(),
                block: k,
                arm: arm.into(),
                run: None,
                class: ChangeClass::Identical,
                key: Comparability {
                    model: "m".into(),
                    image_digest: None,
                    power_limits_w: Vec::new(),
                    shapes_sha256: "sha256:s".into(),
                    request_sha256: "sha256:r".into(),
                    verdict_sha256: measure::sha256_json(cfg),
                },
                verdict: Some(cfg.clone()),
                boot: Some(Boot { id: "b1".into(), source: "inboot".into() }),
                inboot: true,
                telemetry: None,
                started_unix_s: started,
                ended_unix_s: started + 2.0,
                skip_steps: 16,
                gpu_before: Vec::new(),
                gpu_after: Vec::new(),
                shapes: vec![MeasuredShape {
                    shape,
                    context_units: 50,
                    prompt_tokens_p50: Some(64.0),
                    prompts_sha256: format!("sha256:p{k}"),
                    passes: vec![pass],
                    summary: Some(summary),
                    unmeasured: None,
                    flags: Vec::new(),
                    counters: None,
                    retried: false,
                    void: None,
                    void_kind: None,
                    prefix: None,
                    contention: None,
                    profile: None,
                }],
            },
            gpus: Vec::new(),
            notes: Vec::new(),
            tool_build: Some("abc".into()),
        }
    }

    #[test]
    fn score_screen_decides_keep_kill_and_escalate() {
        let cfg = VerdictConfig::default();
        // Follow pair_order("s", k) for timestamps.
        let mut inputs = Vec::new();
        for (k, (sb, sc)) in [(0u32, (10.00, 9.70)), (1, (10.01, 9.71))] {
            let t = f64::from(k) * 20.0;
            let (tb, tc) = match crate::stats::rule::pair_order("s", k as usize) {
                crate::stats::rule::ArmOrder::BaseFirst => (t, t + 5.0),
                crate::stats::rule::ArmOrder::CandidateFirst => (t + 5.0, t),
            };
            inputs.push(dummy_input("base", k, tb, sb, &cfg));
            inputs.push(dummy_input("candidate", k, tc, sc, &cfg));
        }
        let vopts = VerdictOptions {
            waive_gpu_state: true,
            inboot: true,
            metric: Some(MetricOverride::StepMs),
            ..Default::default()
        };
        let v = verdict::verdict(&inputs, &vopts).unwrap();
        let selected = vec![("big".into(), 1000.0)];

        // 3% step-time win + passing canary -> KEEP.
        let ok_canary = CanarySummary {
            positions: 64,
            mean_kl: 0.002,
            max_kl: 0.01,
            p95_kl: 0.008,
            top1_agreement: 0.99,
            max_kl_limit: 0.05,
            max_pos_kl_limit: None,
            passed: true,
            breaches: Vec::new(),
        };
        let rep = score_screen(&v, &selected, 1500.0, Some(MetricOverride::StepMs), Some(ok_canary)).unwrap();
        assert_eq!(rep.decision, ScreenDecision::Keep, "{}", rep.terminal());
        assert!(rep.headline().starts_with("KEEP: +"), "{}", rep.headline());
        assert!(rep.headline().contains("KL canary: mean 0.0020 nats"), "{}", rep.headline());

        // Same speed win + failing canary -> KILL.
        let bad_canary = CanarySummary {
            positions: 64,
            mean_kl: 0.25,
            max_kl: 1.5,
            p95_kl: 0.8,
            top1_agreement: 0.5,
            max_kl_limit: 0.05,
            max_pos_kl_limit: None,
            passed: false,
            breaches: vec!["mean KL above limit".into()],
        };
        let rep_kill = score_screen(&v, &selected, 1500.0, Some(MetricOverride::StepMs), Some(bad_canary)).unwrap();
        assert_eq!(rep_kill.decision, ScreenDecision::Kill, "{}", rep_kill.terminal());
    }

    #[test]
    fn kl_fail_report_records_kl_fail_and_unrun_pairs() {
        let canary = CanarySummary {
            positions: 16,
            mean_kl: 0.25,
            max_kl: 1.2,
            p95_kl: 0.9,
            top1_agreement: 0.5,
            max_kl_limit: 0.05,
            max_pos_kl_limit: None,
            passed: false,
            breaches: vec!["mean KL 0.2500 > 0.0500".into()],
        };
        let selected = vec![("big".into(), 1000.0)];
        let rep = kl_fail_report(canary, &selected, 1500.0, 4, Some(MetricOverride::StepMs));
        assert_eq!(rep.decision, ScreenDecision::Kill);
        assert_eq!(rep.pairs, 0);
        assert_eq!(rep.planned_pairs, Some(4));
        assert!(rep.reasons[0].starts_with("KL_FAIL:"), "{:?}", rep.reasons);
        let term = rep.terminal();
        assert!(term.contains("0 of 4 pair(s) (4 unrun, stopped early)"), "{term}");
        assert!(term.contains("KL_FAIL:"), "{term}");
    }
}
