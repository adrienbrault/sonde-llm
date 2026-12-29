//! `sonde-llm profile what-if`: trace-driven critical-path, multi-stream overlap, launch-queue starvation, and
//! perturbation impact estimator for PyTorch Kineto / Chrome traces.
//!
//! Instead of assuming isolated microbenchmark speedups translate 1:1 to serving wall time, this replays recorded
//! multi-stream GPU timelines to separate **exposed** (critical-path) time from **overlapped** (hidden behind a
//! sibling stream) time, flags cross-stream launch-queue / SM starvation (`cuda_runtime` -> `kernel` correlation
//! gaps while another stream occupies the GPU), and estimates active-union wall-time impact under `--scale` and
//! `--delta` kernel perturbations.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::PathBuf;

use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::http::round3;

use super::{
    RuleSpec, TOP_KERNELS, classify, compile_rules, expand_trace_inputs, is_gpu_kernel, is_step_marker, pct_of,
    read_trace_json, timeline_stats, unmatched_bucket,
};

pub const PROFILE_WHAT_IF_SCHEMA: &str = "sonde-llm/profile-what-if/v1";
pub const PROFILE_TARGETS_SCHEMA: &str = "sonde-llm/profile-targets/v1";
/// Default threshold (microseconds) for flagging unexplained cross-stream launch-queue waits.
pub const DEFAULT_STARVATION_US: f64 = 100.0;
/// Maximum gap (microseconds) treated as a tight cross-stream join dependency during replay.
const CROSS_STREAM_JOIN_US: f64 = 50.0;
/// Kernels with mean duration under this threshold (us) and high call count are launch/fusion bound.
const LAUNCH_BOUND_MEAN_US: f64 = 15.0;

/// One kernel duration perturbation applied during `profile what-if` replay.
#[derive(Debug, Clone)]
pub enum Perturbation {
    /// Multiply matched kernel durations by `factor` (e.g. `0.5` = 2x faster, `1.2` = 20% slower).
    Scale { spec: String, regex: Regex, factor: f64 },
    /// Add signed `delta_us` microseconds to each matched kernel call (clamped at 0).
    Delta { spec: String, regex: Regex, delta_us: f64 },
}

impl Perturbation {
    /// Parse `--scale <REGEX=FACTOR>` (splitting on the last `=` so regexes containing `=` work).
    pub fn parse_scale(raw: &str) -> Result<Self, String> {
        let (pat, val) = raw
            .rsplit_once('=')
            .ok_or_else(|| format!("invalid --scale {raw:?}: expected REGEX=FACTOR (e.g. \"nccl|allreduce=0.5\")"))?;
        let pat = pat.trim();
        if pat.is_empty() {
            return Err(format!("invalid --scale {raw:?}: empty regex before '='"));
        }
        let factor: f64 = val
            .trim()
            .parse()
            .map_err(|_| format!("invalid --scale {raw:?}: factor {:?} is not a number", val.trim()))?;
        if !(factor.is_finite() && factor >= 0.0) {
            return Err(format!("invalid --scale {raw:?}: factor must be finite and >= 0 (got {factor})"));
        }
        let regex = RegexBuilder::new(pat)
            .case_insensitive(true)
            .build()
            .map_err(|e| format!("invalid --scale regex {pat:?}: {e}"))?;
        Ok(Perturbation::Scale { spec: raw.trim().to_string(), regex, factor })
    }

    /// Parse `--delta <REGEX=±Nus|ms>` (e.g. `"quant_local=+15us"`, `"rms_norm=-0.05ms"`).
    pub fn parse_delta(raw: &str) -> Result<Self, String> {
        let (pat, val) = raw
            .rsplit_once('=')
            .ok_or_else(|| format!("invalid --delta {raw:?}: expected REGEX=±Nus|ms (e.g. \"quant_local=+15us\")"))?;
        let pat = pat.trim();
        if pat.is_empty() {
            return Err(format!("invalid --delta {raw:?}: empty regex before '='"));
        }
        let v = val.trim();
        let lower = v.to_ascii_lowercase();
        let (num_str, mult) = if let Some(s) = lower.strip_suffix("ms") {
            (s.trim(), 1000.0)
        } else if let Some(s) = lower.strip_suffix("us") {
            (s.trim(), 1.0)
        } else if let Some(s) = v.strip_suffix("µs").or_else(|| v.strip_suffix("μs")) {
            (s.trim(), 1.0)
        } else {
            return Err(format!("invalid --delta {raw:?}: duration {:?} must end with `us` or `ms`", v));
        };
        let n: f64 =
            num_str.parse().map_err(|_| format!("invalid --delta {raw:?}: duration {:?} is not a finite number", v))?;
        if !n.is_finite() {
            return Err(format!("invalid --delta {raw:?}: duration must be finite"));
        }
        let regex = RegexBuilder::new(pat)
            .case_insensitive(true)
            .build()
            .map_err(|e| format!("invalid --delta regex {pat:?}: {e}"))?;
        Ok(Perturbation::Delta { spec: raw.trim().to_string(), regex, delta_us: n * mult })
    }

    pub fn spec(&self) -> &str {
        match self {
            Perturbation::Scale { spec, .. } | Perturbation::Delta { spec, .. } => spec,
        }
    }

    pub fn matches(&self, name: &str) -> bool {
        match self {
            Perturbation::Scale { regex, .. } | Perturbation::Delta { regex, .. } => regex.is_match(name),
        }
    }

    pub fn apply(&self, dur_us: f64) -> f64 {
        match self {
            Perturbation::Scale { factor, .. } => (dur_us * factor).max(0.0),
            Perturbation::Delta { delta_us, .. } => (dur_us + delta_us).max(0.0),
        }
    }
}

/// Exposed vs overlapped time for one kernel classification bucket.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BucketOverlap {
    pub bucket: String,
    pub calls: u64,
    pub total_us: f64,
    pub exposed_us: f64,
    pub overlapped_us: f64,
    pub exposed_pct: f64,
    pub total_ms: f64,
    pub exposed_ms: f64,
    pub overlapped_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_step_exposed_ms: Option<f64>,
    pub share_of_active_pct: f64,
}

/// Exposed vs overlapped time for one kernel name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KernelOverlap {
    pub name: String,
    pub bucket: String,
    pub calls: u64,
    pub total_us: f64,
    pub exposed_us: f64,
    pub overlapped_us: f64,
    pub exposed_pct: f64,
    pub total_ms: f64,
    pub exposed_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_step_exposed_ms: Option<f64>,
}

/// Aggregated multi-stream launch-queue / SM starvation finding for one `(kernel, stream)` pair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StarvationRow {
    pub kernel: String,
    pub bucket: String,
    pub stream: String,
    pub events: u64,
    pub total_wait_us: f64,
    pub max_wait_us: f64,
    pub top_interferer: String,
}

/// Summary of cross-stream launch-queue waits where a sibling stream occupied the GPU while this stream was idle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StarvationSummary {
    pub threshold_us: f64,
    pub correlated_kernels: u64,
    pub starved_events: u64,
    /// Cross-stream waits preceded by an explicit `cudaStreamWaitEvent`/`hipStreamWaitEvent` call (excluded from
    /// `starved_events` because they reflect intentional event synchronization rather than SM starvation).
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub event_waits_excluded: u64,
    pub total_wait_ms: f64,
    pub max_wait_us: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rows: Vec<StarvationRow>,
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

/// Per-perturbation match coverage and naive delta.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerturbationImpact {
    pub spec: String,
    pub matched_kernels: usize,
    pub matched_calls: u64,
    pub matched_total_ms: f64,
    pub matched_exposed_ms: f64,
    pub matched_exposed_pct: f64,
    pub naive_delta_ms: f64,
}

/// Modeled wall-time impact of `--scale` / `--delta` perturbations on the multi-stream GPU timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSummary {
    pub matched_kernels: usize,
    pub matched_calls: u64,
    /// Naive sum-of-kernels delta (what an isolated single-stream microbenchmark predicts).
    pub naive_delta_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub naive_delta_per_step_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub naive_delta_pct: Option<f64>,
    /// Exact conservative bound changing only non-overlapped exposed segments.
    pub exposed_bound_delta_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposed_bound_delta_per_step_ms: Option<f64>,
    /// Multi-stream replay active-union baseline and modeled durations (ms).
    pub baseline_active_ms: f64,
    pub modeled_active_ms: f64,
    pub modeled_delta_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modeled_delta_per_step_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modeled_delta_pct: Option<f64>,
    /// Percentage of the naive sum-of-kernels delta realized in multi-stream active wall time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub realization_pct: Option<f64>,
    pub perturbations: Vec<PerturbationImpact>,
}

/// Ranked Amdahl + Kineto Speed-of-Light (SOL) optimization target (AutoKernel / Atrex-Bench style) telling
/// engineers and coding agents which exposed kernels move serving wall time vs which are hidden or launch-bound.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptTarget {
    pub rank: usize,
    pub name: String,
    pub bucket: String,
    pub calls: u64,
    pub mean_call_us: f64,
    pub total_ms: f64,
    pub exposed_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_step_exposed_ms: Option<f64>,
    pub exposed_pct: f64,
    pub active_share_pct: f64,
    /// Exact Amdahl's Law maximum serving speedup (`active / (active - exposed)`) if this kernel became infinitely fast.
    pub amdahl_max_speedup_x: f64,
    /// Estimated serving wall-time gain (%) if this kernel sped up 2x (`0.5 * exposed / active * 100`).
    pub amdahl_at_2x_gain_pct: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub achieved_occupancy_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registers_per_thread: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_mem_bytes: Option<u64>,
    /// `primary_target`, `secondary_target`, `launch_bound_fuse`, or `overlapped_skip`.
    pub action: String,
    pub reason: String,
}

/// Compact agent-ready manifest written by `profile what-if --targets-out` (`sonde-llm/profile-targets/v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetsManifest {
    pub schema: String,
    pub traces: usize,
    pub active_gpu_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_gpu_per_step_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u64>,
    pub overlap_ratio: f64,
    pub targets: Vec<OptTarget>,
}

/// Complete `sonde-llm/profile-what-if/v1` report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WhatIfReport {
    pub schema: String,
    pub traces: usize,
    pub devices: usize,
    pub streams: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u64>,
    pub sum_kernel_ms: f64,
    pub active_gpu_ms: f64,
    pub overlap_ms: f64,
    pub overlap_ratio: f64,
    pub wall_span_ms: f64,
    pub idle_gap_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sum_kernel_per_step_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_gpu_per_step_ms: Option<f64>,
    /// Explicit cross-stream `cudaEventRecord` -> `cudaStreamWaitEvent` causal edges applied during replay.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub explicit_event_edges: u64,
    pub buckets: Vec<BucketOverlap>,
    pub top_kernels: Vec<KernelOverlap>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub targets: Vec<OptTarget>,
    pub starvation: StarvationSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<ModelSummary>,
}

struct RawKernel {
    name: String,
    bucket: String,
    stream: String,
    ts: f64,
    dur: f64,
    end: f64,
    correlation: Option<u64>,
    occupancy_pct: Option<f64>,
    grid: Option<String>,
    block: Option<String>,
    registers_per_thread: Option<u64>,
    shared_mem_bytes: Option<u64>,
}

struct RuntimeEventSync {
    is_record: bool,
    event_id: String,
    stream: String,
    ts: f64,
}

fn value_id_str(v: Option<&Value>) -> Option<String> {
    match v? {
        Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

fn is_runtime_launch(ev: &Value) -> bool {
    if ev.get("ph").and_then(Value::as_str) != Some("X") {
        return false;
    }
    let cat = ev.get("cat").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
    cat.contains("cuda_runtime") || cat.contains("hip_runtime") || cat == "runtime"
}

fn is_stream_wait_event(ev: &Value) -> bool {
    if !is_runtime_launch(ev) {
        return false;
    }
    let name = ev.get("name").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
    name.contains("streamwaitevent")
}

fn is_event_record(ev: &Value) -> bool {
    if !is_runtime_launch(ev) {
        return false;
    }
    let name = ev.get("name").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
    name.contains("eventrecord")
}

fn event_sync_of(ev: &Value, ts_origin: f64) -> Option<RuntimeEventSync> {
    let is_record = if is_event_record(ev) {
        true
    } else if is_stream_wait_event(ev) {
        false
    } else {
        return None;
    };
    let ts = ev.get("ts").and_then(Value::as_f64).filter(|t| t.is_finite())?;
    let dur = ev.get("dur").and_then(Value::as_f64).unwrap_or(0.0).max(0.0);
    let event_id = value_id_str(ev.pointer("/args/event"))
        .or_else(|| value_id_str(ev.pointer("/args/event_id")))
        .or_else(|| value_id_str(ev.pointer("/args/ev")))?;
    let stream = value_id_str(ev.pointer("/args/stream"))?;
    Some(RuntimeEventSync { is_record, event_id, stream, ts: (ts - ts_origin) + dur })
}

fn shape_dim_str(v: Option<&Value>) -> Option<String> {
    match v? {
        Value::Array(arr) if !arr.is_empty() => {
            let parts: Vec<String> = arr
                .iter()
                .filter_map(|x| match x {
                    Value::Number(n) => Some(n.to_string()),
                    Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
                    _ => None,
                })
                .collect();
            (!parts.is_empty()).then(|| format!("[{}]", parts.join(",")))
        }
        Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
        _ => None,
    }
}

fn correlation_id(ev: &Value) -> Option<u64> {
    ev.pointer("/args/correlation").and_then(Value::as_u64)
}

/// Resolve explicit `cudaEventRecord(event, stream_A)` -> `cudaStreamWaitEvent(stream_B, event)` pairs into
/// kernel-index causal edges `(producer_kernel_idx, consumer_kernel_idx)` on one device.
fn resolve_event_edges(
    kernels: &[RawKernel],
    launches: &BTreeMap<u64, f64>,
    syncs: &[RuntimeEventSync],
) -> Vec<(usize, usize)> {
    if kernels.is_empty() || syncs.is_empty() {
        return Vec::new();
    }
    // Group kernel indices by stream, ordered by CPU launch time (when correlated) else GPU ts.
    let mut by_stream: BTreeMap<&str, Vec<(f64, usize)>> = BTreeMap::new();
    for (idx, k) in kernels.iter().enumerate() {
        let launch_t = k.correlation.and_then(|c| launches.get(&c).copied()).unwrap_or(k.ts);
        by_stream.entry(k.stream.as_str()).or_default().push((launch_t, idx));
    }
    for list in by_stream.values_mut() {
        list.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    }

    let mut ordered_syncs: Vec<&RuntimeEventSync> = syncs.iter().collect();
    ordered_syncs.sort_by(|a, b| a.ts.total_cmp(&b.ts));

    // Latest EventRecord per event_id -> (stream, producer_kernel_idx).
    let mut recorded: BTreeMap<&str, (&str, usize)> = BTreeMap::new();
    let mut edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for s in ordered_syncs {
        if s.is_record {
            if let Some(list) = by_stream.get(s.stream.as_str()) {
                // Last kernel launched on `s.stream` at or before `s.ts`.
                let pos = list.partition_point(|&(t, _)| t <= s.ts);
                if pos > 0 {
                    recorded.insert(s.event_id.as_str(), (s.stream.as_str(), list[pos - 1].1));
                }
            }
        } else if let Some(&(rec_stream, prod_idx)) = recorded.get(s.event_id.as_str())
            && rec_stream != s.stream.as_str()
            && let Some(list) = by_stream.get(s.stream.as_str())
        {
            // First kernel launched on `s.stream` at or after `s.ts`.
            let pos = list.partition_point(|&(t, _)| t < s.ts);
            if let Some(&(_, cons_idx)) = list.get(pos)
                && prod_idx != cons_idx
            {
                edges.insert((prod_idx, cons_idx));
            }
        }
    }
    edges.into_iter().collect()
}

/// Compute exact exposed (active_count == 1) and active-union durations via an O(N log N) sweep-line.
fn sweep_exposed(kernels: &[RawKernel]) -> (Vec<f64>, f64, f64, f64) {
    let n = kernels.len();
    if n == 0 {
        return (Vec::new(), 0.0, 0.0, 0.0);
    }
    // (time, kind: 0 = end, 1 = start, kernel_idx) — ends before starts at identical timestamps.
    let mut events: Vec<(f64, u8, usize)> = Vec::with_capacity(n * 2);
    let mut min_start = f64::INFINITY;
    let mut max_end = f64::NEG_INFINITY;
    for (i, k) in kernels.iter().enumerate() {
        // Guard against degenerate zero-width intervals (e.g. sub-ULP durations) so an end event can never sort
        // before its own start event and desynchronize `active_count` / `active_xor`.
        if k.end.partial_cmp(&k.ts) != Some(std::cmp::Ordering::Greater) {
            continue;
        }
        min_start = min_start.min(k.ts);
        max_end = max_end.max(k.end);
        events.push((k.ts, 1, i));
        events.push((k.end, 0, i));
    }
    if events.is_empty() {
        return (vec![0.0; n], 0.0, 0.0, 0.0);
    }
    events.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));

    let mut exposed = vec![0.0_f64; n];
    let mut active_count: usize = 0;
    let mut active_xor: usize = 0;
    let mut prev_t = events[0].0;
    let mut active_union = 0.0_f64;
    let mut overlap_union = 0.0_f64;

    for (t, kind, idx) in events {
        if active_count > 0 && t > prev_t {
            let dt = t - prev_t;
            active_union += dt;
            if active_count == 1 {
                exposed[active_xor] += dt;
            } else {
                overlap_union += dt;
            }
        }
        prev_t = t;
        active_xor ^= idx;
        if kind == 1 {
            active_count += 1;
        } else {
            active_count = active_count.saturating_sub(1);
        }
    }
    let wall_span = (max_end - min_start).max(0.0);
    (exposed, active_union, overlap_union, wall_span)
}

/// Replay a multi-stream device timeline with perturbed kernel durations, preserving same-stream ordering/gaps,
/// explicit `cudaEventRecord` -> `cudaStreamWaitEvent` causal edges, and tight cross-stream join dependencies
/// (`<= CROSS_STREAM_JOIN_US`). Returns modeled active-union microseconds.
fn replay_device_active_us(kernels: &[RawKernel], new_durs: &[f64], explicit_edges: &[(usize, usize)]) -> f64 {
    let n = kernels.len();
    if n == 0 {
        return 0.0;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        kernels[a]
            .ts
            .total_cmp(&kernels[b].ts)
            .then_with(|| kernels[a].end.total_cmp(&kernels[b].end))
            .then_with(|| a.cmp(&b))
    });

    // Map consumer kernel index -> explicit producer kernel indices from CUDA EventRecord/StreamWaitEvent.
    let mut explicit_preds: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &(prod, cons) in explicit_edges {
        explicit_preds.entry(cons).or_default().push(prod);
    }
    let mut new_end_by_idx: Vec<Option<f64>> = vec![None; n];

    // Map stream name -> compact index for O(streams) cross-stream predecessor lookup.
    let mut stream_ids: BTreeMap<&str, usize> = BTreeMap::new();
    let mut kernel_stream: Vec<usize> = vec![0; n];
    for (i, k) in kernels.iter().enumerate() {
        let next_id = stream_ids.len();
        let sid = *stream_ids.entry(k.stream.as_str()).or_insert(next_id);
        kernel_stream[i] = sid;
    }
    // Per stream: list of (orig_end, new_end) in execution order.
    let mut history: Vec<Vec<(f64, f64)>> = vec![Vec::new(); stream_ids.len()];
    let mut intervals: Vec<(f64, f64)> = Vec::with_capacity(n);

    for idx in order {
        let k = &kernels[idx];
        let sid = kernel_stream[idx];
        let mut constrained: Option<f64> = None;

        // 1. Same-stream ordering + preserved inter-kernel gap.
        if let Some(&(prev_orig_end, prev_new_end)) = history[sid].last() {
            let gap = (k.ts - prev_orig_end).max(0.0);
            constrained = Some(prev_new_end + gap);
        }

        // 2. Explicit `cudaEventRecord` -> `cudaStreamWaitEvent` causal edges (even across gaps > CROSS_STREAM_JOIN_US).
        if let Some(preds) = explicit_preds.get(&idx) {
            for &p_idx in preds {
                if let Some(p_new_end) = new_end_by_idx[p_idx] {
                    let cross_gap = (k.ts - kernels[p_idx].end).max(0.0);
                    let cand = p_new_end + cross_gap;
                    constrained = Some(constrained.map_or(cand, |c| c.max(cand)));
                }
            }
        }

        // 3. Heuristic tight cross-stream predecessors when explicit event IDs are absent from the trace.
        for (other_sid, hist) in history.iter().enumerate() {
            if other_sid == sid {
                continue;
            }
            if let Some(&(p_orig_end, p_new_end)) = hist.iter().rev().find(|&&(oe, _)| oe <= k.ts) {
                let cross_gap = k.ts - p_orig_end;
                if cross_gap <= CROSS_STREAM_JOIN_US {
                    let cand = p_new_end + cross_gap;
                    constrained = Some(constrained.map_or(cand, |c| c.max(cand)));
                }
            }
        }

        let new_ts = constrained.unwrap_or(k.ts);
        let dur = new_durs[idx].max(0.0);
        let new_end = new_ts + dur;
        new_end_by_idx[idx] = Some(new_end);
        history[sid].push((k.end, new_end));
        if dur > 0.0 {
            intervals.push((new_ts, new_end));
        }
    }

    timeline_stats(&mut intervals).map_or(0.0, |(_, active, _)| active)
}

#[derive(Default)]
struct StarveAcc {
    events: u64,
    total_wait_us: f64,
    max_wait_us: f64,
    interferers: BTreeMap<String, f64>,
}

/// Detect cross-stream launch-queue / SM starvation on one `(trace, device)`: a kernel whose CPU launch completed
/// while its own stream was idle, yet waited `>= threshold_us` to begin while another stream held the GPU.
/// Launches immediately preceded by a `cudaStreamWaitEvent`/`hipStreamWaitEvent` on the CPU timeline are counted
/// separately in `event_waits_excluded` rather than flagged as SM starvation.
fn detect_starvation(
    kernels: &[RawKernel],
    launches: &BTreeMap<u64, f64>,
    wait_events_sorted: &[f64],
    threshold_us: f64,
    correlated_out: &mut u64,
    event_waits_excluded: &mut u64,
    acc: &mut BTreeMap<(String, String, String), StarveAcc>,
) {
    if kernels.is_empty() || launches.is_empty() {
        return;
    }
    let mut by_ts: Vec<usize> = (0..kernels.len()).collect();
    by_ts.sort_by(|&a, &b| {
        kernels[a].ts.total_cmp(&kernels[b].ts).then_with(|| kernels[a].end.total_cmp(&kernels[b].end))
    });

    // Track each stream's previous end time and previous launch time in chronological order.
    let mut prev_stream_end: BTreeMap<&str, f64> = BTreeMap::new();
    let mut prev_stream_launch: BTreeMap<&str, f64> = BTreeMap::new();
    // Maintain prefix max end so we can scan overlapping sibling kernels cleanly.
    let mut prefix_max_end: Vec<f64> = Vec::with_capacity(by_ts.len());
    let mut run_max = f64::NEG_INFINITY;
    for &idx in &by_ts {
        run_max = run_max.max(kernels[idx].end);
        prefix_max_end.push(run_max);
    }

    for (pos, &idx) in by_ts.iter().enumerate() {
        let k = &kernels[idx];
        let prev_same = prev_stream_end.get(k.stream.as_str()).copied().unwrap_or(f64::NEG_INFINITY);
        prev_stream_end.insert(k.stream.as_str(), prev_same.max(k.end));

        let Some(cid) = k.correlation else { continue };
        let Some(&launch_end) = launches.get(&cid) else { continue };
        let prev_launch = prev_stream_launch.get(k.stream.as_str()).copied().unwrap_or(launch_end - 1000.0);
        prev_stream_launch.insert(k.stream.as_str(), launch_end);
        *correlated_out += 1;

        let ready_ts = launch_end.max(prev_same);
        let wait_us = k.ts - ready_ts;
        if !(wait_us.is_finite() && wait_us >= threshold_us) {
            continue;
        }

        // If an explicit `cudaStreamWaitEvent`/`hipStreamWaitEvent` was issued between the previous launch on this
        // stream and this launch, the wait reflects intentional event synchronization rather than SM starvation.
        if !wait_events_sorted.is_empty() {
            let lo = prev_launch.min(launch_end - 1000.0);
            let idx_w = wait_events_sorted.partition_point(|&t| t < lo);
            if wait_events_sorted.get(idx_w).is_some_and(|&t| t <= launch_end) {
                *event_waits_excluded += 1;
                continue;
            }
        }

        // Find sibling-stream kernels overlapping [ready_ts, k.ts].
        // Any kernel with `other.ts < k.ts` sits at index < pos (in ts-sorted order).
        // Stop scanning backward once `prefix_max_end[j] <= ready_ts`.
        let mut best_interferer: Option<(&str, f64)> = None;
        let mut j = pos;
        while j > 0 {
            j -= 1;
            if prefix_max_end[j] <= ready_ts {
                break;
            }
            let other = &kernels[by_ts[j]];
            if other.stream == k.stream || other.end <= ready_ts {
                continue;
            }
            let ov = other.end.min(k.ts) - other.ts.max(ready_ts);
            if ov > 0.0 && best_interferer.is_none_or(|(_, best)| ov > best) {
                best_interferer = Some((other.name.as_str(), ov));
            }
        }
        if let Some((interferer, ov)) = best_interferer {
            let entry = acc.entry((k.name.clone(), k.bucket.clone(), k.stream.clone())).or_default();
            entry.events += 1;
            entry.total_wait_us += wait_us;
            entry.max_wait_us = entry.max_wait_us.max(wait_us);
            *entry.interferers.entry(interferer.to_string()).or_insert(0.0) += ov;
        }
    }
}

/// Analyze one or more Kineto / Chrome trace files (or directories) for critical-path exposed vs overlapped time,
/// multi-stream launch-queue starvation, and optional `--scale`/`--delta` perturbation impact.
pub fn analyze_files(
    paths: &[PathBuf],
    rules: &[RuleSpec],
    steps_override: Option<u64>,
    perturbations: &[Perturbation],
    starvation_us: f64,
) -> Result<WhatIfReport, String> {
    if !(starvation_us.is_finite() && starvation_us > 0.0) {
        return Err(format!("--starvation-us must be a positive finite number (got {starvation_us})"));
    }
    let expanded = expand_trace_inputs(paths)?;
    if expanded.is_empty() {
        return Err("profile what-if needs at least one trace file".into());
    }
    let compiled = compile_rules(rules)?;
    let unmatched = unmatched_bucket(rules);

    let mut detected_steps: u64 = 0;
    let mut total_devices: usize = 0;
    let mut all_streams: BTreeSet<String> = BTreeSet::new();

    let mut sum_kernel_us = 0.0_f64;
    let mut active_gpu_us = 0.0_f64;
    let mut overlap_us = 0.0_f64;
    let mut wall_span_us = 0.0_f64;
    let mut explicit_event_edges: u64 = 0;

    // bucket -> (calls, total_us, exposed_us)
    let mut bucket_acc: BTreeMap<String, (u64, f64, f64)> = BTreeMap::new();
    // (name, bucket) -> (calls, total_us, exposed_us)
    let mut kernel_acc: BTreeMap<(String, String), (u64, f64, f64)> = BTreeMap::new();
    #[derive(Default)]
    struct KernelMetaAcc {
        occ_weighted_sum: f64,
        occ_weight_us: f64,
        grids: BTreeMap<String, u64>,
        blocks: BTreeMap<String, u64>,
        regs: Option<u64>,
        smem: Option<u64>,
    }
    let mut meta_acc: BTreeMap<(String, String), KernelMetaAcc> = BTreeMap::new();

    // Starvation tracking across all traces & devices.
    let mut correlated_kernels: u64 = 0;
    let mut event_waits_excluded: u64 = 0;
    let mut starve_acc: BTreeMap<(String, String, String), StarveAcc> = BTreeMap::new();

    // Perturbation modeling accumulators.
    let has_model = !perturbations.is_empty();
    let mut matched_names: BTreeSet<String> = BTreeSet::new();
    let mut matched_calls: u64 = 0;
    let mut naive_delta_us = 0.0_f64;
    let mut exposed_bound_delta_us = 0.0_f64;
    let mut modeled_active_us = 0.0_f64;
    // Per-perturbation: (matched_names, calls, total_us, exposed_us, naive_delta_us)
    let mut pert_acc: Vec<(BTreeSet<String>, u64, f64, f64, f64)> =
        (0..perturbations.len()).map(|_| (BTreeSet::new(), 0, 0.0, 0.0, 0.0)).collect();

    for (trace_idx, path) in expanded.iter().enumerate() {
        let v = read_trace_json(path)?;
        let events = v
            .get("traceEvents")
            .and_then(Value::as_array)
            .or_else(|| v.as_array())
            .ok_or_else(|| format!("{}: expected Chrome trace object with traceEvents array", path.display()))?;

        // Rebase trace timestamps to 0 so large Unix-epoch microsecond `f64` timestamps (~1.77e15, ULP ~0.25 us)
        // never lose sub-microsecond kernel durations (`ts + dur == ts`) during sweep-line arithmetic.
        let min_ts = events
            .iter()
            .filter(|ev| is_gpu_kernel(ev) || is_runtime_launch(ev))
            .filter_map(|ev| ev.get("ts").and_then(Value::as_f64).filter(|t| t.is_finite()))
            .fold(f64::INFINITY, f64::min);
        let ts_origin = if min_ts.is_finite() { min_ts } else { 0.0 };

        // Collect CPU runtime launches (correlation -> launch end timestamp), explicit stream wait / record events,
        // and GPU kernels grouped by device.
        let mut launches: BTreeMap<u64, f64> = BTreeMap::new();
        let mut wait_events: Vec<f64> = Vec::new();
        let mut sync_events: Vec<RuntimeEventSync> = Vec::new();
        let mut by_device: BTreeMap<String, Vec<RawKernel>> = BTreeMap::new();

        for ev in events {
            if is_step_marker(ev) {
                detected_steps += 1;
                continue;
            }
            if is_runtime_launch(ev) {
                if let Some(sync) = event_sync_of(ev, ts_origin) {
                    sync_events.push(sync);
                }
                if let Some(ts) = ev.get("ts").and_then(Value::as_f64).filter(|t| t.is_finite()) {
                    let dur = ev.get("dur").and_then(Value::as_f64).unwrap_or(0.0).max(0.0);
                    if dur.is_finite() {
                        let rel_end = (ts - ts_origin) + dur;
                        if is_stream_wait_event(ev) {
                            wait_events.push(rel_end);
                        }
                        if let Some(cid) = correlation_id(ev) {
                            launches.insert(cid, rel_end);
                        }
                    }
                }
                continue;
            }
            if !is_gpu_kernel(ev) {
                continue;
            }
            let Some(name) = ev.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                continue;
            };
            let Some(ts) = ev.get("ts").and_then(Value::as_f64).filter(|t| t.is_finite()) else {
                continue;
            };
            let dur = ev.get("dur").and_then(Value::as_f64).unwrap_or(0.0);
            if !(dur.is_finite() && dur > 0.0) {
                continue;
            }
            let rel_ts = ts - ts_origin;
            let device = value_id_str(ev.pointer("/args/device"))
                .or_else(|| value_id_str(ev.get("pid")))
                .unwrap_or_else(|| "0".to_string());
            let stream = value_id_str(ev.pointer("/args/stream"))
                .or_else(|| value_id_str(ev.get("tid")))
                .unwrap_or_else(|| "default".to_string());
            all_streams.insert(format!("t{trace_idx}:d{device}:s{stream}"));
            let bucket = classify(&compiled, name, unmatched).to_string();
            let occupancy_pct = ev
                .pointer("/args/est. achieved occupancy %")
                .or_else(|| ev.pointer("/args/achieved occupancy %"))
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0);
            let grid = shape_dim_str(ev.pointer("/args/grid"));
            let block = shape_dim_str(ev.pointer("/args/block"));
            let registers_per_thread = ev.pointer("/args/registers per thread").and_then(Value::as_u64);
            let shared_mem_bytes = ev.pointer("/args/shared memory").and_then(Value::as_u64);
            by_device.entry(device).or_default().push(RawKernel {
                name: name.to_string(),
                bucket,
                stream,
                ts: rel_ts,
                dur,
                end: rel_ts + dur,
                correlation: correlation_id(ev),
                occupancy_pct,
                grid,
                block,
                registers_per_thread,
                shared_mem_bytes,
            });
        }
        wait_events.sort_by(f64::total_cmp);

        for kernels in by_device.values() {
            if kernels.is_empty() {
                continue;
            }
            total_devices += 1;
            let (exposed, active, overlap, wall) = sweep_exposed(kernels);
            active_gpu_us += active;
            overlap_us += overlap;
            wall_span_us += wall;
            let dev_edges = resolve_event_edges(kernels, &launches, &sync_events);
            explicit_event_edges += dev_edges.len() as u64;

            detect_starvation(
                kernels,
                &launches,
                &wait_events,
                starvation_us,
                &mut correlated_kernels,
                &mut event_waits_excluded,
                &mut starve_acc,
            );

            let mut new_durs: Vec<f64> = if has_model { Vec::with_capacity(kernels.len()) } else { Vec::new() };
            for (i, k) in kernels.iter().enumerate() {
                let exp = exposed[i];
                sum_kernel_us += k.dur;
                let b = bucket_acc.entry(k.bucket.clone()).or_insert((0, 0.0, 0.0));
                b.0 += 1;
                b.1 += k.dur;
                b.2 += exp;

                let key = (k.name.clone(), k.bucket.clone());
                let ke = kernel_acc.entry(key.clone()).or_insert((0, 0.0, 0.0));
                ke.0 += 1;
                ke.1 += k.dur;
                ke.2 += exp;

                let meta = meta_acc.entry(key).or_default();
                if let Some(occ) = k.occupancy_pct {
                    meta.occ_weighted_sum += occ * k.dur;
                    meta.occ_weight_us += k.dur;
                }
                if let Some(ref g) = k.grid {
                    *meta.grids.entry(g.clone()).or_insert(0) += 1;
                }
                if let Some(ref bl) = k.block {
                    *meta.blocks.entry(bl.clone()).or_insert(0) += 1;
                }
                if let Some(r) = k.registers_per_thread {
                    meta.regs = Some(meta.regs.map_or(r, |cur| cur.max(r)));
                }
                if let Some(sm) = k.shared_mem_bytes {
                    meta.smem = Some(meta.smem.map_or(sm, |cur| cur.max(sm)));
                }

                if has_model {
                    let mut cur_dur = k.dur;
                    let mut any_match = false;
                    for (pi, pert) in perturbations.iter().enumerate() {
                        if pert.matches(&k.name) {
                            any_match = true;
                            let next_dur = pert.apply(cur_dur);
                            let p = &mut pert_acc[pi];
                            p.0.insert(k.name.clone());
                            p.1 += 1;
                            p.2 += cur_dur;
                            p.3 += exp;
                            p.4 += next_dur - cur_dur;
                            cur_dur = next_dur;
                        }
                    }
                    if any_match {
                        matched_names.insert(k.name.clone());
                        matched_calls += 1;
                        let delta = cur_dur - k.dur;
                        naive_delta_us += delta;
                        if delta < 0.0 {
                            exposed_bound_delta_us -= delta.abs().min(exp);
                        } else if exp > 0.0 {
                            exposed_bound_delta_us += delta;
                        }
                    }
                    new_durs.push(cur_dur);
                }
            }

            if has_model {
                modeled_active_us += replay_device_active_us(kernels, &new_durs, &dev_edges);
            }
        }
    }

    // `--steps` specifies steps per trace/rank (matching `detected_steps`, which sums across all traces).
    let steps = steps_override
        .map(|s| s.saturating_mul(expanded.len() as u64))
        .or_else(|| (detected_steps > 0).then_some(detected_steps));
    let per_step = |us: f64| steps.filter(|&s| s > 0).map(|s| round3(us / 1000.0 / s as f64));
    let idle_gap_us = (wall_span_us - active_gpu_us).max(0.0);
    let overlap_ratio = if active_gpu_us > 0.0 { round3(sum_kernel_us / active_gpu_us) } else { 0.0 };

    let mut buckets: Vec<BucketOverlap> = bucket_acc
        .into_iter()
        .map(|(bucket, (calls, total_us, exposed_us))| {
            let overlapped_us = (total_us - exposed_us).max(0.0);
            BucketOverlap {
                bucket,
                calls,
                total_us: round3(total_us),
                exposed_us: round3(exposed_us),
                overlapped_us: round3(overlapped_us),
                exposed_pct: pct_of(exposed_us, total_us),
                total_ms: round3(total_us / 1000.0),
                exposed_ms: round3(exposed_us / 1000.0),
                overlapped_ms: round3(overlapped_us / 1000.0),
                per_step_exposed_ms: per_step(exposed_us),
                share_of_active_pct: pct_of(exposed_us, active_gpu_us),
            }
        })
        .collect();
    buckets.sort_by(|a, b| b.exposed_us.total_cmp(&a.exposed_us).then_with(|| a.bucket.cmp(&b.bucket)));

    let mut top_kernels: Vec<KernelOverlap> = kernel_acc
        .into_iter()
        .map(|((name, bucket), (calls, total_us, exposed_us))| {
            let overlapped_us = (total_us - exposed_us).max(0.0);
            KernelOverlap {
                name,
                bucket,
                calls,
                total_us: round3(total_us),
                exposed_us: round3(exposed_us),
                overlapped_us: round3(overlapped_us),
                exposed_pct: pct_of(exposed_us, total_us),
                total_ms: round3(total_us / 1000.0),
                exposed_ms: round3(exposed_us / 1000.0),
                per_step_exposed_ms: per_step(exposed_us),
            }
        })
        .collect();
    top_kernels.sort_by(|a, b| {
        b.exposed_us
            .total_cmp(&a.exposed_us)
            .then_with(|| b.total_us.total_cmp(&a.total_us))
            .then_with(|| a.name.cmp(&b.name))
    });
    top_kernels.truncate(TOP_KERNELS);

    let mode_of = |m: &BTreeMap<String, u64>| -> Option<String> {
        m.iter().max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0))).map(|(k, _)| k.clone())
    };
    let targets: Vec<OptTarget> = top_kernels
        .iter()
        .enumerate()
        .map(|(i, k)| {
            let mean_call_us = if k.calls > 0 { round3(k.total_us / k.calls as f64) } else { 0.0 };
            let active_share_pct = pct_of(k.exposed_us, active_gpu_us);
            let rem = (active_gpu_us - k.exposed_us).max(1e-6);
            let amdahl_max_speedup_x =
                if active_gpu_us > 0.0 { round3((active_gpu_us / rem).min(100.0)) } else { 1.0 };
            let amdahl_at_2x_gain_pct =
                if active_gpu_us > 0.0 { round3(0.5 * k.exposed_us * 100.0 / active_gpu_us) } else { 0.0 };
            let meta = meta_acc.get(&(k.name.clone(), k.bucket.clone()));
            let achieved_occupancy_pct = meta
                .filter(|m| m.occ_weight_us > 0.0)
                .map(|m| round3(m.occ_weighted_sum / m.occ_weight_us));
            let grid = meta.and_then(|m| mode_of(&m.grids));
            let block = meta.and_then(|m| mode_of(&m.blocks));
            let registers_per_thread = meta.and_then(|m| m.regs);
            let shared_mem_bytes = meta.and_then(|m| m.smem);

            let (action, reason) = if k.exposed_pct < 25.0 {
                (
                    "overlapped_skip".to_string(),
                    format!("only {:.1}% exposed (hidden behind sibling stream); do not optimize in isolation", k.exposed_pct),
                )
            } else if mean_call_us < LAUNCH_BOUND_MEAN_US && k.calls >= 8 {
                (
                    "launch_bound_fuse".to_string(),
                    format!(
                        "{} calls averaging {mean_call_us:.1} us ({active_share_pct:.1}% active share); fuse or capture in CUDA graph",
                        k.calls
                    ),
                )
            } else if active_share_pct >= 5.0 && k.exposed_pct >= 50.0 {
                let occ_note = achieved_occupancy_pct
                    .filter(|&o| o < 50.0)
                    .map_or_else(String::new, |o| format!(", low occupancy {o:.0}%"));
                (
                    "primary_target".to_string(),
                    format!(
                        "{active_share_pct:.1}% exposed active share (Amdahl 2x gain +{amdahl_at_2x_gain_pct:.1}%, ceiling {amdahl_max_speedup_x:.2}x{occ_note})"
                    ),
                )
            } else {
                (
                    "secondary_target".to_string(),
                    format!("{active_share_pct:.1}% exposed share (Amdahl 2x gain +{amdahl_at_2x_gain_pct:.1}%)"),
                )
            };

            OptTarget {
                rank: i + 1,
                name: k.name.clone(),
                bucket: k.bucket.clone(),
                calls: k.calls,
                mean_call_us,
                total_ms: k.total_ms,
                exposed_ms: k.exposed_ms,
                per_step_exposed_ms: k.per_step_exposed_ms,
                exposed_pct: k.exposed_pct,
                active_share_pct,
                amdahl_max_speedup_x,
                amdahl_at_2x_gain_pct,
                achieved_occupancy_pct,
                grid,
                block,
                registers_per_thread,
                shared_mem_bytes,
                action,
                reason,
            }
        })
        .collect();

    let mut starved_events = 0u64;
    let mut total_starve_us = 0.0_f64;
    let mut max_starve_us = 0.0_f64;
    let mut starve_rows: Vec<StarvationRow> = starve_acc
        .into_iter()
        .map(|((kernel, bucket, stream), st)| {
            starved_events += st.events;
            total_starve_us += st.total_wait_us;
            max_starve_us = max_starve_us.max(st.max_wait_us);
            let top_interferer = st
                .interferers
                .into_iter()
                .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .map_or_else(String::new, |(name, _)| name);
            StarvationRow {
                kernel,
                bucket,
                stream,
                events: st.events,
                total_wait_us: round3(st.total_wait_us),
                max_wait_us: round3(st.max_wait_us),
                top_interferer,
            }
        })
        .collect();
    starve_rows.sort_by(|a, b| b.total_wait_us.total_cmp(&a.total_wait_us).then_with(|| a.kernel.cmp(&b.kernel)));
    starve_rows.truncate(10);

    let starvation = StarvationSummary {
        threshold_us: round3(starvation_us),
        correlated_kernels,
        starved_events,
        event_waits_excluded,
        total_wait_ms: round3(total_starve_us / 1000.0),
        max_wait_us: round3(max_starve_us),
        rows: starve_rows,
    };

    let model = if has_model {
        let modeled_delta_us = modeled_active_us - active_gpu_us;
        let realization_pct = (naive_delta_us.abs() > 1e-6).then(|| round3(modeled_delta_us * 100.0 / naive_delta_us));
        let pert_rows: Vec<PerturbationImpact> = perturbations
            .iter()
            .zip(pert_acc)
            .map(|(p, (names, calls, tot_us, exp_us, delta_us))| PerturbationImpact {
                spec: p.spec().to_string(),
                matched_kernels: names.len(),
                matched_calls: calls,
                matched_total_ms: round3(tot_us / 1000.0),
                matched_exposed_ms: round3(exp_us / 1000.0),
                matched_exposed_pct: pct_of(exp_us, tot_us),
                naive_delta_ms: round3(delta_us / 1000.0),
            })
            .collect();
        Some(ModelSummary {
            matched_kernels: matched_names.len(),
            matched_calls,
            naive_delta_ms: round3(naive_delta_us / 1000.0),
            naive_delta_per_step_ms: per_step(naive_delta_us),
            naive_delta_pct: (sum_kernel_us > 0.0).then(|| round3(naive_delta_us * 100.0 / sum_kernel_us)),
            exposed_bound_delta_ms: round3(exposed_bound_delta_us / 1000.0),
            exposed_bound_delta_per_step_ms: per_step(exposed_bound_delta_us),
            baseline_active_ms: round3(active_gpu_us / 1000.0),
            modeled_active_ms: round3(modeled_active_us / 1000.0),
            modeled_delta_ms: round3(modeled_delta_us / 1000.0),
            modeled_delta_per_step_ms: per_step(modeled_delta_us),
            modeled_delta_pct: (active_gpu_us > 0.0).then(|| round3(modeled_delta_us * 100.0 / active_gpu_us)),
            realization_pct,
            perturbations: pert_rows,
        })
    } else {
        None
    };

    Ok(WhatIfReport {
        schema: PROFILE_WHAT_IF_SCHEMA.into(),
        traces: expanded.len(),
        devices: total_devices,
        streams: all_streams.len(),
        steps,
        sum_kernel_ms: round3(sum_kernel_us / 1000.0),
        active_gpu_ms: round3(active_gpu_us / 1000.0),
        overlap_ms: round3(overlap_us / 1000.0),
        overlap_ratio,
        wall_span_ms: round3(wall_span_us / 1000.0),
        idle_gap_ms: round3(idle_gap_us / 1000.0),
        sum_kernel_per_step_ms: per_step(sum_kernel_us),
        active_gpu_per_step_ms: per_step(active_gpu_us),
        explicit_event_edges,
        buckets,
        top_kernels,
        targets,
        starvation,
        model,
    })
}

impl WhatIfReport {
    /// Export the ranked Amdahl optimization target queue as a standalone `sonde-llm/profile-targets/v1` manifest.
    pub fn targets_manifest(&self) -> TargetsManifest {
        TargetsManifest {
            schema: PROFILE_TARGETS_SCHEMA.into(),
            traces: self.traces,
            active_gpu_ms: self.active_gpu_ms,
            active_gpu_per_step_ms: self.active_gpu_per_step_ms,
            steps: self.steps,
            overlap_ratio: self.overlap_ratio,
            targets: self.targets.clone(),
        }
    }

    pub fn markdown(&self) -> String {
        let mut out = String::new();
        let step_str = match (self.steps, self.active_gpu_per_step_ms) {
            (Some(st), Some(ms)) => format!(", {st} step(s), {ms:.3} ms/step active"),
            _ => String::new(),
        };
        let _ = writeln!(
            out,
            "### GPU Critical-Path & What-If ({} trace(s), {} device(s), {} stream(s){step_str})\n",
            self.traces, self.devices, self.streams
        );
        let _ = writeln!(
            out,
            "GPU timeline: active union {:.3} ms vs kernel sum {:.3} ms ({:.2}x overlap ratio, {:.3} ms concurrent), \
             wall span {:.3} ms, idle gap {:.3} ms\n",
            self.active_gpu_ms,
            self.sum_kernel_ms,
            self.overlap_ratio,
            self.overlap_ms,
            self.wall_span_ms,
            self.idle_gap_ms
        );

        if let Some(ref m) = self.model {
            let _ = writeln!(out, "### What-If Perturbation Estimate\n");
            let naive_pct = m.naive_delta_pct.map_or_else(|| "—".into(), |p| format!("{p:+.2}%"));
            let mod_pct = m.modeled_delta_pct.map_or_else(|| "—".into(), |p| format!("{p:+.2}%"));
            let real = m.realization_pct.map_or_else(|| "—".into(), |p| format!("{p:.1}%"));
            let unit_ps = |opt: Option<f64>| opt.map_or_else(|| "—".into(), |v| format!("{v:+.3}"));
            let _ = writeln!(out, "| Metric | Total ms | ms/step | Delta % |");
            let _ = writeln!(out, "|---|---:|---:|---:|");
            let _ = writeln!(
                out,
                "| Naive kernel-sum delta (isolated microbench) | {:+.3} | {} | {} |",
                m.naive_delta_ms,
                unit_ps(m.naive_delta_per_step_ms),
                naive_pct
            );
            let _ = writeln!(
                out,
                "| Exposed-only lower bound | {:+.3} | {} | — |",
                m.exposed_bound_delta_ms,
                unit_ps(m.exposed_bound_delta_per_step_ms)
            );
            let _ = writeln!(
                out,
                "| Multi-stream replay active-union delta | {:+.3} | {} | {} |",
                m.modeled_delta_ms,
                unit_ps(m.modeled_delta_per_step_ms),
                mod_pct
            );
            let _ = writeln!(
                out,
                "\nActive union: {:.3} ms -> {:.3} ms ({} kernel(s), {} call(s) matched; realization: {real} of naive delta).",
                m.baseline_active_ms, m.modeled_active_ms, m.matched_kernels, m.matched_calls
            );
            if m.realization_pct.is_some_and(|r| r < 25.0) && m.naive_delta_ms < 0.0 {
                let _ = writeln!(
                    out,
                    "Note: <25% realization — matched kernels are mostly overlapped behind sibling streams; \
                     speeding them up alone will barely move serving wall time."
                );
            }
            if !m.perturbations.is_empty() {
                let _ =
                    writeln!(out, "\n| Spec | Kernels | Calls | Matched ms | Exposed ms | Exposed % | Naive Δ ms |");
                let _ = writeln!(out, "|---|---:|---:|---:|---:|---:|---:|");
                for p in &m.perturbations {
                    let spec = p.spec.replace('|', "\\|");
                    let _ = writeln!(
                        out,
                        "| `{spec}` | {} | {} | {:.3} | {:.3} | {:.1}% | {:+.3} |",
                        p.matched_kernels,
                        p.matched_calls,
                        p.matched_total_ms,
                        p.matched_exposed_ms,
                        p.matched_exposed_pct,
                        p.naive_delta_ms
                    );
                }
            }
            out.push('\n');
        }

        let _ = writeln!(out, "### Critical Path by Bucket (Exposed vs Overlapped)\n");
        let _ = writeln!(out, "| Bucket | Calls | Total ms | Exposed ms | Overlapped ms | Exposed % | Active Share |");
        let _ = writeln!(out, "|---|---:|---:|---:|---:|---:|---:|");
        for b in &self.buckets {
            let _ = writeln!(
                out,
                "| {} | {} | {:.3} | {:.3} | {:.3} | {:.1}% | {:.1}% |",
                b.bucket, b.calls, b.total_ms, b.exposed_ms, b.overlapped_ms, b.exposed_pct, b.share_of_active_pct
            );
        }

        let _ = writeln!(out, "\n### Top Kernels by Exposed Time\n");
        let _ = writeln!(out, "| Kernel | Bucket | Calls | Total ms | Exposed ms | Exposed % |");
        let _ = writeln!(out, "|---|---|---:|---:|---:|---:|");
        for k in &self.top_kernels {
            let name = k.name.replace('|', "\\|");
            let _ = writeln!(
                out,
                "| `{name}` | {} | {} | {:.3} | {:.3} | {:.1}% |",
                k.bucket, k.calls, k.total_ms, k.exposed_ms, k.exposed_pct
            );
        }

        if !self.targets.is_empty() {
            let _ = writeln!(out, "\n### Amdahl Optimization Priority Queue\n");
            let _ =
                writeln!(out, "| # | Action | Kernel | Active % | 2x Gain | Amdahl Max | Mean us | Occ % | Shape |");
            let _ = writeln!(out, "|---:|---|---|---:|---:|---:|---:|---:|---|");
            for t in &self.targets {
                let name = t.name.replace('|', "\\|");
                let occ = t.achieved_occupancy_pct.map_or_else(|| "—".into(), |v| format!("{v:.0}%"));
                let shape = match (&t.grid, &t.block) {
                    (Some(g), Some(b)) => format!("g={g} b={b}"),
                    (Some(g), None) => format!("g={g}"),
                    (None, Some(b)) => format!("b={b}"),
                    (None, None) => "—".into(),
                };
                let _ = writeln!(
                    out,
                    "| {} | `{}` | `{name}` | {:.1}% | +{:.1}% | {:.2}x | {:.1} | {occ} | {shape} |",
                    t.rank,
                    t.action,
                    t.active_share_pct,
                    t.amdahl_at_2x_gain_pct,
                    t.amdahl_max_speedup_x,
                    t.mean_call_us
                );
            }
        }

        let _ = writeln!(out, "\n### Multi-Stream Launch-Queue / SM Starvation\n");
        if self.starvation.correlated_kernels == 0 {
            let _ = writeln!(
                out,
                "No `cuda_runtime`/`hip_runtime` launch correlations found in trace (capture CUDA runtime events to \
                 detect cross-stream queue starvation)."
            );
        } else if self.starvation.starved_events == 0 {
            let excl = if self.starvation.event_waits_excluded > 0 {
                format!(" ({} explicit StreamWaitEvent wait(s) excluded)", self.starvation.event_waits_excluded)
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "0 starved launches >= {:.1} us across {} correlated GPU kernel(s){excl}.",
                self.starvation.threshold_us, self.starvation.correlated_kernels
            );
        } else {
            let excl = if self.starvation.event_waits_excluded > 0 {
                format!(", {} explicit StreamWaitEvent wait(s) excluded", self.starvation.event_waits_excluded)
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "Flagged {} starved launch(es) >= {:.1} us across {} correlated kernel(s) (total wait {:.3} ms, max {:.1} us{excl}):\n",
                self.starvation.starved_events,
                self.starvation.threshold_us,
                self.starvation.correlated_kernels,
                self.starvation.total_wait_ms,
                self.starvation.max_wait_us
            );
            let _ = writeln!(
                out,
                "| Kernel | Bucket | Stream | Events | Total wait us | Max wait us | Top interfering sibling |"
            );
            let _ = writeln!(out, "|---|---|---|---:|---:|---:|---|");
            for r in &self.starvation.rows {
                let k = r.kernel.replace('|', "\\|");
                let i = r.top_interferer.replace('|', "\\|");
                let _ = writeln!(
                    out,
                    "| `{k}` | {} | {} | {} | {:.1} | {:.1} | `{i}` |",
                    r.bucket, r.stream, r.events, r.total_wait_us, r.max_wait_us
                );
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::preset_rules;
    use serde_json::json;

    fn write_trace(dir: &tempfile::TempDir, name: &str, events: Value) -> PathBuf {
        let p = dir.path().join(name);
        std::fs::write(&p, serde_json::to_vec(&json!({"traceEvents": events})).unwrap()).unwrap();
        p
    }

    #[test]
    fn hidden_overlapped_kernel_has_zero_exposed_time_and_zero_wall_savings() {
        let dir = tempfile::tempdir().unwrap();
        // Stream 7 runs a 2000 us MoE kernel [0, 2000]; Stream 14 runs an 800 us AllReduce [200, 1000]
        // completely overlapped inside the MoE kernel.
        let p = write_trace(
            &dir,
            "overlap.json",
            json!([
                {"name": "ProfilerStep#1", "cat": "user_annotation", "ph": "X", "ts": 0, "dur": 2000},
                {"name": "fused_moe_kernel", "cat": "kernel", "ph": "X", "ts": 0, "dur": 2000, "args": {"device": 0, "stream": 7}},
                {"name": "ncclDevKernel_AllReduce_Sum", "cat": "kernel", "ph": "X", "ts": 200, "dur": 800, "args": {"device": 0, "stream": 14}}
            ]),
        );

        let pert = Perturbation::parse_scale("nccl|allreduce=0.5").unwrap();
        let report = analyze_files(&[p], &preset_rules("moe-sm80").unwrap(), None, &[pert], 100.0).unwrap();

        assert_eq!(report.active_gpu_ms, 2.0);
        assert_eq!(report.sum_kernel_ms, 2.8);
        assert_eq!(report.overlap_ms, 0.8);
        assert_eq!(report.overlap_ratio, 1.4);

        let comm = report.buckets.iter().find(|b| b.bucket == "allreduce_comm").unwrap();
        assert_eq!(comm.exposed_ms, 0.0);
        assert_eq!(comm.overlapped_ms, 0.8);
        assert_eq!(comm.exposed_pct, 0.0);

        let moe = report.buckets.iter().find(|b| b.bucket == "moe_gemm").unwrap();
        assert_eq!(moe.exposed_ms, 1.2);
        assert_eq!(moe.overlapped_ms, 0.8);

        let m = report.model.as_ref().unwrap();
        // Naive microbench claims -0.4 ms saved; multi-stream replay shows 0.0 ms saved (0% realization)!
        assert_eq!(m.naive_delta_ms, -0.4);
        assert_eq!(m.exposed_bound_delta_ms, 0.0);
        assert_eq!(m.modeled_delta_ms, 0.0);
        assert_eq!(m.realization_pct, Some(0.0));
        let md = report.markdown();
        assert!(md.contains("<25% realization"), "{md}");
    }

    #[test]
    fn exposed_serial_kernel_realizes_full_speedup_and_spillover_regression_is_caught() {
        let dir = tempfile::tempdir().unwrap();
        // Stream 7: A [0, 1000] then C [1002, 1502] (2 us launch gap).
        // Stream 14: B [100, 600] (hidden under A, 400 us headroom).
        let p = write_trace(
            &dir,
            "serial_and_spill.json",
            json!([
                {"name": "fused_moe_kernel", "cat": "kernel", "ph": "X", "ts": 0, "dur": 1000, "args": {"device": 0, "stream": 7}},
                {"name": "ncclDevKernel_AllReduce_Sum", "cat": "kernel", "ph": "X", "ts": 100, "dur": 500, "args": {"device": 0, "stream": 14}},
                {"name": "rms_norm_kernel", "cat": "kernel", "ph": "X", "ts": 1002, "dur": 500, "args": {"device": 0, "stream": 7}}
            ]),
        );

        // 1. Halving serial exposed rms_norm saves exact 250 us (100% realization).
        let p1 = Perturbation::parse_scale("rms_norm=0.5").unwrap();
        let r1 =
            analyze_files(std::slice::from_ref(&p), &preset_rules("default").unwrap(), Some(1), &[p1], 100.0).unwrap();
        let m1 = r1.model.as_ref().unwrap();
        assert_eq!(m1.naive_delta_ms, -0.25);
        assert_eq!(m1.modeled_delta_ms, -0.25);
        assert_eq!(m1.realization_pct, Some(100.0));

        // 2. Slowing hidden B by +1.5 ms (500 -> 2000 us, interval [100, 2100]) spills past C's end (1502)
        //    by +598 us, extending active union from 1500 us -> 2100 us (+600 us, since [1000, 1002] gap is also filled)!
        let p2 = Perturbation::parse_delta("allreduce=+1.5ms").unwrap();
        let r2 = analyze_files(&[p], &preset_rules("default").unwrap(), Some(1), &[p2], 100.0).unwrap();
        let m2 = r2.model.as_ref().unwrap();
        assert_eq!(m2.baseline_active_ms, 1.5);
        assert_eq!(m2.modeled_active_ms, 2.1);
        assert_eq!(m2.modeled_delta_ms, 0.6);
    }

    #[test]
    fn detects_cross_stream_launch_queue_starvation_while_ignoring_same_stream_queueing() {
        let dir = tempfile::tempdir().unwrap();
        // Stream 7 (compute): launches heavy quant_local_all4 [100, 1100] (1000 us).
        // Stream 7 also queues a back-to-back kernel launched at 150, running [1102, 1202] -> SAME-stream queue,
        // NOT cross-stream starvation!
        // Stream 14 (copy_s) is IDLE, launches copy_barrier at CPU ts=200..205, yet GPU does not start it until
        // ts=900 (wait = 695 us >= 100 us) while quant_local_all4 on Stream 7 occupies the GPU!
        let p = write_trace(
            &dir,
            "starve.json",
            json!([
                {"name": "cudaLaunchKernel", "cat": "cuda_runtime", "ph": "X", "ts": 95, "dur": 5, "args": {"correlation": 1}},
                {"name": "cudaLaunchKernel", "cat": "cuda_runtime", "ph": "X", "ts": 150, "dur": 5, "args": {"correlation": 2}},
                {"name": "cudaLaunchKernel", "cat": "cuda_runtime", "ph": "X", "ts": 200, "dur": 5, "args": {"correlation": 3}},
                {"name": "quant_local_all4", "cat": "kernel", "ph": "X", "ts": 100, "dur": 1000, "args": {"device": 0, "stream": 7, "correlation": 1}},
                {"name": "rms_norm_kernel", "cat": "kernel", "ph": "X", "ts": 1102, "dur": 100, "args": {"device": 0, "stream": 7, "correlation": 2}},
                {"name": "copy_barrier_kernel", "cat": "kernel", "ph": "X", "ts": 900, "dur": 100, "args": {"device": 0, "stream": 14, "correlation": 3}}
            ]),
        );

        let report = analyze_files(&[p], &preset_rules("default").unwrap(), None, &[], 100.0).unwrap();
        assert_eq!(report.starvation.correlated_kernels, 3);
        assert_eq!(report.starvation.starved_events, 1, "{:?}", report.starvation);
        assert_eq!(report.starvation.rows.len(), 1);
        let row = &report.starvation.rows[0];
        assert_eq!(row.kernel, "copy_barrier_kernel");
        assert_eq!(row.stream, "14");
        assert_eq!(row.max_wait_us, 695.0);
        assert_eq!(row.top_interferer, "quant_local_all4");
        let md = report.markdown();
        assert!(md.contains("copy_barrier_kernel") && md.contains("quant_local_all4"), "{md}");
    }

    #[test]
    fn perturbation_parsers_validate_inputs() {
        assert!(Perturbation::parse_scale("nccl=0.5").is_ok());
        assert!(Perturbation::parse_scale("a=b=0.75").is_ok());
        assert!(Perturbation::parse_scale("nccl=-1").is_err());
        assert!(Perturbation::parse_scale("no_equals").is_err());
        assert!(Perturbation::parse_scale("=0.5").is_err());

        assert!(Perturbation::parse_delta("quant=+15us").is_ok());
        assert!(Perturbation::parse_delta("quant=-0.25ms").is_ok());
        assert!(Perturbation::parse_delta("quant=+15").is_err());
        assert!(Perturbation::parse_delta("quant=abcms").is_err());
    }

    #[test]
    fn epoch_timestamps_with_sub_ulp_kernels_and_stream_wait_events_stay_exact() {
        let dir = tempfile::tempdir().unwrap();
        // Real Kineto traces use Unix-epoch microsecond floats (~1.77e15), where 1 f64 ULP is 0.25 us.
        // Without rebasing, `epoch + 0.1 == epoch`, which would invert end/start and corrupt active_count!
        let epoch: f64 = 1_766_935_000_000_000.0;
        let p1 = write_trace(
            &dir,
            "rank0.json",
            json!([
                {"name": "cudaLaunchKernel", "cat": "cuda_runtime", "ph": "X", "ts": epoch + 100.0, "dur": 5.0, "args": {"correlation": 1}},
                {"name": "cudaStreamWaitEvent", "cat": "cuda_runtime", "ph": "X", "ts": epoch + 190.0, "dur": 2.0},
                {"name": "cudaLaunchKernel", "cat": "cuda_runtime", "ph": "X", "ts": epoch + 200.0, "dur": 5.0, "args": {"correlation": 2}},
                {"name": "tiny_memset", "cat": "kernel", "ph": "X", "ts": epoch, "dur": 0.1, "args": {"device": 0, "stream": 7}},
                {"name": "fused_moe_kernel", "cat": "kernel", "ph": "X", "ts": epoch + 100.0, "dur": 1000.0, "args": {"device": 0, "stream": 7, "correlation": 1}},
                {"name": "ncclDevKernel_AllReduce_Sum", "cat": "kernel", "ph": "X", "ts": epoch + 900.0, "dur": 200.0, "args": {"device": 0, "stream": 14, "correlation": 2}},
                {"name": "rms_norm_kernel", "cat": "kernel", "ph": "X", "ts": epoch + 5000.0, "dur": 500.0, "args": {"device": 0, "stream": 7}}
            ]),
        );
        let p2 = write_trace(
            &dir,
            "rank1.json",
            json!([
                {"name": "fused_moe_kernel", "cat": "kernel", "ph": "X", "ts": epoch + 100.0, "dur": 1000.0, "args": {"device": 0, "stream": 7}},
                {"name": "rms_norm_kernel", "cat": "kernel", "ph": "X", "ts": epoch + 5000.0, "dur": 500.0, "args": {"device": 0, "stream": 7}}
            ]),
        );

        // Single trace: active union must NOT include the [1100, 5000] idle gap (3900 us)!
        // Active = 0.1 + 1000 + 500 = 1500.1 us (1.5 ms), NOT 5.5 ms!
        let r1 =
            analyze_files(std::slice::from_ref(&p1), &preset_rules("default").unwrap(), Some(2), &[], 100.0).unwrap();
        assert!((r1.active_gpu_ms - 1.5).abs() < 0.01, "sub-ULP kernel corrupted active_gpu_ms: {r1:?}");
        assert!((r1.idle_gap_ms - 4.0).abs() < 0.05, "idle gap lost: {r1:?}");
        // Deliberate cudaStreamWaitEvent before correlation 2 must be excluded from starvation.
        assert_eq!(r1.starvation.starved_events, 0, "{:?}", r1.starvation);
        assert_eq!(r1.starvation.event_waits_excluded, 1, "{:?}", r1.starvation);

        // Multi-rank `--steps 2` means 2 steps per rank (4 total rank-steps), so per-step active stays ~0.75 ms,
        // NOT inflated 2x to ~1.5 ms!
        let r2 = analyze_files(&[p1, p2], &preset_rules("default").unwrap(), Some(2), &[], 100.0).unwrap();
        assert_eq!(r2.steps, Some(4));
        assert!((r2.active_gpu_per_step_ms.unwrap() - 0.75).abs() < 0.01, "{r2:?}");
    }

    #[test]
    fn explicit_event_edges_and_amdahl_targets_classify_primary_fuse_and_overlapped() {
        let dir = tempfile::tempdir().unwrap();
        // Stream 7 launches prod_gemm [0, 1000] (60% occupancy, grid [64,1,1], block [256,1,1]), then records event 99.
        // Stream 14 waits on event 99 and launches cons_norm [1200, 1700] — original gap is 200 us (> 50 us heuristic!),
        // so only an explicit EventRecord -> StreamWaitEvent edge propagates prod_gemm's delay (+500 us) into cons_norm!
        // Also include an overlapped hidden_copy [100, 600] on stream 21 and 10 tiny 5 us launch-bound elementwise calls.
        let mut evs = vec![
            json!({"name": "cudaLaunchKernel", "cat": "cuda_runtime", "ph": "X", "ts": 0, "dur": 2, "args": {"correlation": 1}}),
            json!({"name": "cudaEventRecord", "cat": "cuda_runtime", "ph": "X", "ts": 5, "dur": 1, "args": {"event": 99, "stream": 7}}),
            json!({"name": "cudaStreamWaitEvent", "cat": "cuda_runtime", "ph": "X", "ts": 10, "dur": 1, "args": {"event": 99, "stream": 14}}),
            json!({"name": "cudaLaunchKernel", "cat": "cuda_runtime", "ph": "X", "ts": 15, "dur": 2, "args": {"correlation": 2}}),
            json!({"name": "fused_moe_kernel", "cat": "kernel", "ph": "X", "ts": 0, "dur": 1000, "args": {"device": 0, "stream": 7, "correlation": 1, "est. achieved occupancy %": 38.0, "grid": [64, 1, 1], "block": [256, 1, 1], "registers per thread": 96, "shared memory": 32768}}),
            json!({"name": "hidden_copy_kernel", "cat": "kernel", "ph": "X", "ts": 100, "dur": 500, "args": {"device": 0, "stream": 21}}),
            json!({"name": "cons_norm_kernel", "cat": "kernel", "ph": "X", "ts": 1200, "dur": 500, "args": {"device": 0, "stream": 14, "correlation": 2}}),
        ];
        for i in 0..10 {
            evs.push(json!({"name": "tiny_cast_kernel", "cat": "kernel", "ph": "X", "ts": 2000 + i * 10, "dur": 5, "args": {"device": 0, "stream": 7}}));
        }
        let p = write_trace(&dir, "dag_and_targets.json", Value::Array(evs));
        let pert = Perturbation::parse_delta("fused_moe=+500us").unwrap();
        let report = analyze_files(&[p], &preset_rules("moe-sm80").unwrap(), Some(1), &[pert], 100.0).unwrap();

        assert_eq!(report.explicit_event_edges, 1);
        // Active baseline = 1000 + 500 + 50 = 1550 us (1.55 ms). Adding +500 us to fused_moe pushes cons_norm right
        // along the explicit event edge so active increases by full +0.5 ms to 2.05 ms!
        let m = report.model.as_ref().unwrap();
        assert_eq!(m.baseline_active_ms, 1.55);
        assert_eq!(m.modeled_active_ms, 2.05);
        assert_eq!(m.modeled_delta_ms, 0.5);

        let t_moe = report.targets.iter().find(|t| t.name == "fused_moe_kernel").unwrap();
        assert_eq!(t_moe.action, "primary_target");
        assert_eq!(t_moe.achieved_occupancy_pct, Some(38.0));
        assert_eq!(t_moe.grid.as_deref(), Some("[64,1,1]"));
        assert_eq!(t_moe.block.as_deref(), Some("[256,1,1]"));
        assert_eq!(t_moe.registers_per_thread, Some(96));
        assert_eq!(t_moe.shared_mem_bytes, Some(32768));

        let t_hidden = report.targets.iter().find(|t| t.name == "hidden_copy_kernel").unwrap();
        assert_eq!(t_hidden.action, "overlapped_skip");

        let t_tiny = report.targets.iter().find(|t| t.name == "tiny_cast_kernel").unwrap();
        assert_eq!(t_tiny.action, "launch_bound_fuse");

        let manifest = report.targets_manifest();
        assert_eq!(manifest.schema, PROFILE_TARGETS_SCHEMA);
        assert!(report.markdown().contains("Amdahl Optimization Priority Queue"));
    }
}
