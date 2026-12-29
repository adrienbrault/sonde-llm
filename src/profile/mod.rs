//! `sonde-llm profile`: offline PyTorch Kineto / Chrome-trace reducer, diff, and critical-path what-if simulator.
//!
//! Reads one or more `.json` or `.json.gz` Chrome-trace files, aggregates GPU kernel durations (per step when
//! `ProfilerStep` markers or `--steps` are present, else total), and classifies kernels with regex rules.
//! `--preset` selects an architecture map (`default`, `moe-sm80`, `moe-sm120`, `dense-cuda`); `--buckets` reads a
//! custom JSON array of `{bucket, patterns}` in priority order. Without either, the legacy generic rules apply.
//! JSON output (`sonde-llm/profile-reduce/v1`) carries `step_ms`, `buckets`, `bucket_rows` (`us`, `pct`, `count`,
//! `top_kernels`) and `top_kernels`, so `--profile-hook` can write it to `$SONDE_OUT_DIR/profile-summary.json`.

pub mod what_if;

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use flate2::read::GzDecoder;
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::bench::receipt::KernelStat;
use crate::http::round3;

pub const PROFILE_SCHEMA: &str = "sonde-llm/profile-reduce/v1";
pub const PROFILE_DIFF_SCHEMA: &str = "sonde-llm/profile-diff/v1";
pub(crate) const TOP_KERNELS: usize = 15;
const TOP_BUCKET_KERNELS: usize = 3;
/// Built-in `--preset` names, in help order.
pub const PRESET_NAMES: &[&str] = &["default", "moe-sm80", "moe-sm120", "dense-cuda"];

/// One regex classification rule: the first matching rule assigns the kernel to `bucket`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuleSpec {
    pub bucket: String,
    pub pattern: String,
}

/// Built-in generic bucket classification rules, in priority order (case-insensitive).
pub fn default_rules() -> Vec<RuleSpec> {
    [
        ("All-Gather", r"allgather|all_gather|reduce_scatter|reducescatter"),
        (
            "Collectives/All-Reduce",
            r"nccl|allreduce|all_reduce|all2all|all_to_all|broadcast|p2p|custom_all_reduce|triton_all_reduce",
        ),
        ("MoE", r"moe|grouped_gemm|fused_moe|expert|topk_gating|routing|dispatch|combine"),
        ("Attention/Indexer", r"flash|fmha|attention|attn|paged_attn|mla|indexer|rope|rotary|kv_cache|reshape_and_cache"),
        ("Drafter/Sampling", r"draft|spec_decode|speculative|eagle|mtp|reject_sample|sampling|top_p|top_k|argmax|multinomial"),
        ("Dense GEMM", r"gemm|cutlass|cublas|nvjet|matmul|sgemm|hgemm|bf16gemm|fp8.*gemm|fp4.*gemm|marlin|w4a16|w8a8"),
        (
            "Norms/Elementwise",
            r"rms_norm|layernorm|layer_norm|silu|gelu|swiglu|act_and_mul|add_rms|elementwise|cast|quant|dequant|copy|memset|memcpy",
        ),
    ]
    .into_iter()
    .map(|(bucket, pattern)| RuleSpec { bucket: bucket.into(), pattern: pattern.into() })
    .collect()
}

/// One bucket in a `--buckets` file or a built-in preset: patterns are tried in order, then the next bucket.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
struct BucketSpec {
    bucket: String,
    patterns: Vec<String>,
}

// Preset patterns are case-insensitive. Buckets are listed in priority order: the first match wins, so a name that
// contains both `attn` and `indexer` stays an indexer, and an expert GEMM that also says `gemm` stays `moe_gemm`.
const COMM: &[&str] = &[
    r"nccl",
    r"allreduce|all_reduce",
    r"allgather|all_gather",
    r"reduce_scatter|reducescatter",
    r"all2all|all_to_all",
    r"custom_all_reduce|triton_all_reduce",
];
const INDEXER: &[&str] = &[r"indexer", r"topk_softmax|topk_gating|moe_align", r"topk(?:_|$)"];
const ATTENTION: &[&str] = &[
    r"flash_?mla|flashmla",
    r"flashinfer",
    r"flash|fmha",
    r"paged_attn",
    r"attention|attn",
    r"kv_cache|reshape_and_cache",
];
const SAMPLING: &[&str] = &[
    r"spec_decode|speculative",
    r"reject_sample|rejection_sampl",
    r"eagle|mtp",
    r"sampling|top_p|top_k|argmax|multinomial",
];
const NORM: &[&str] = &[r"rms_?norm|layernorm|layer_norm", r"silu|gelu|swiglu|act_and_mul", r"rope|rotary"];
const DENSE: &[&str] = &[r"gemm|cutlass|cublas|nvjet|matmul", r"wmma"];
const MEM: &[&str] = &[r"memcpy|memset", r"mem_copy|device_copy"];
/// Explicit MoE / Triton expert kernels. Architecture presets add the quantized GEMMs that stack uses for experts.
const MOE_EXPLICIT: &[&str] = &[r"fused_moe|grouped_gemm", r"triton_moe|_moe(?:_|$)"];
/// Ampere MoE: MARLIN and FP8/w4a16/w8a8 expert GEMMs. NVFP4 is not an expert path here.
const MOE_SM80_EXTRA: &[&str] = &[r"marlin", r"w4a16|w8a8", r"fp8_.*(?:moe|gemm)|(?:moe|gemm).*fp8"];
/// Blackwell MoE: NVFP4/FP4 and SM120-tagged GEMMs. A plain FP8 GEMM without those tags stays dense.
const MOE_SM120_EXTRA: &[&str] = &[r"marlin", r"nvfp4|fp4", r"sm120"];
/// `default` is the union of both expert paths (MARLIN, FP8 GEMM, NVFP4) without treating every SM120 GEMM as MoE.
const MOE_DEFAULT_EXTRA: &[&str] = &[r"marlin", r"nvfp4|fp4", r"w4a16|w8a8", r"fp8_.*(?:moe|gemm)|(?:moe|gemm).*fp8"];
/// Dense CUDA files those same quantized GEMMs under `dense_gemm` unless the name is an explicit MoE kernel.
const DENSE_QUANT: &[&str] = &[r"marlin", r"nvfp4|fp4|scaled_mm", r"w4a16|w8a8", r"fp8"];
/// So an SM80 trace still puts NVFP4 somewhere clean (`dense_gemm`) instead of `other`.
const DENSE_NVFP4: &[&str] = &[r"nvfp4|fp4|scaled_mm"];

fn chain<'a>(parts: &[&'a [&'a str]]) -> Vec<&'a str> {
    parts.iter().copied().flatten().copied().collect()
}

fn rules_from(rows: &[(&str, &[&str])]) -> Vec<RuleSpec> {
    rows.iter()
        .flat_map(|(bucket, patterns)| {
            patterns.iter().map(|pattern| RuleSpec { bucket: (*bucket).to_string(), pattern: (*pattern).to_string() })
        })
        .collect()
}

fn preset_rows(name: &str) -> Result<Vec<RuleSpec>, String> {
    let moe_default = chain(&[MOE_EXPLICIT, MOE_DEFAULT_EXTRA]);
    let moe_sm80 = chain(&[MOE_EXPLICIT, MOE_SM80_EXTRA]);
    let moe_sm120 = chain(&[MOE_EXPLICIT, MOE_SM120_EXTRA]);
    let dense_quant = chain(&[DENSE, DENSE_QUANT]);
    let dense_sm80 = chain(&[DENSE, DENSE_NVFP4]);
    // Quantized GEMMs that are not this preset's expert path still need a clean bucket, so they are appended to
    // `dense_gemm` instead of falling through to `other`.
    match name {
        "default" => Ok(shared_preset(&moe_default, DENSE)),
        "moe-sm80" => Ok(shared_preset(&moe_sm80, &dense_sm80)),
        "moe-sm120" => Ok(shared_preset(&moe_sm120, DENSE)),
        "dense-cuda" => Ok(shared_preset(MOE_EXPLICIT, &dense_quant)),
        other => Err(format!("unknown profile preset {other:?}; expected {}", PRESET_NAMES.join(", "))),
    }
}

fn shared_preset(moe: &[&str], dense: &[&str]) -> Vec<RuleSpec> {
    rules_from(&[
        ("allreduce_comm", COMM),
        ("indexer_topk", INDEXER),
        ("moe_gemm", moe),
        ("attention", ATTENTION),
        ("sampling_spec", SAMPLING),
        ("norm_rope_act", NORM),
        ("dense_gemm", dense),
        ("mem_copy", MEM),
    ])
}

/// Regex rules for a built-in architecture preset. Names are `default`, `moe-sm80`, `moe-sm120`, `dense-cuda`.
pub fn preset_rules(name: &str) -> Result<Vec<RuleSpec>, String> {
    let specs = preset_rows(name)?;
    compile_rules(&specs)?;
    Ok(specs)
}

pub(crate) struct CompiledRule {
    pub(crate) bucket: String,
    pub(crate) re: Regex,
}

#[derive(Default)]
struct KernelAcc {
    count: u64,
    us: f64,
    kernels: Vec<(String, u64, f64)>,
}

pub(crate) fn compile_rules(specs: &[RuleSpec]) -> Result<Vec<CompiledRule>, String> {
    specs
        .iter()
        .map(|s| {
            if s.bucket.trim().is_empty() {
                return Err("profile rule bucket must be non-empty".into());
            }
            let re = RegexBuilder::new(&s.pattern)
                .case_insensitive(true)
                .build()
                .map_err(|e| format!("invalid regex for bucket {:?}: {e}", s.bucket))?;
            Ok(CompiledRule { bucket: s.bucket.clone(), re })
        })
        .collect()
}

/// Read a rules JSON file: either an array `[{"bucket": ..., "pattern": ...}]` or `{"rules": [...]}`.
pub fn read_rules(path: &Path) -> Result<Vec<RuleSpec>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let specs: Vec<RuleSpec> = if v.is_array() {
        serde_json::from_value(v).map_err(|e| format!("{}: {e}", path.display()))?
    } else if let Some(arr) = v.get("rules") {
        serde_json::from_value(arr.clone()).map_err(|e| format!("{}: {e}", path.display()))?
    } else {
        return Err(format!(
            "{}: expected a JSON array of {{bucket, pattern}} or {{\"rules\": [...]}}",
            path.display()
        ));
    };
    compile_rules(&specs)?;
    Ok(specs)
}

/// Read a `--buckets` file: a JSON array of `{"bucket", "patterns"}` (or `{"buckets": [...]}`), priority order.
pub fn read_buckets(path: &Path) -> Result<Vec<RuleSpec>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let specs: Vec<BucketSpec> = if v.is_array() {
        serde_json::from_value(v).map_err(|e| format!("{}: {e}", path.display()))?
    } else if let Some(arr) = v.get("buckets") {
        serde_json::from_value(arr.clone()).map_err(|e| format!("{}: {e}", path.display()))?
    } else {
        return Err(format!(
            "{}: expected a JSON array of {{bucket, patterns}} or {{\"buckets\": [...]}}",
            path.display()
        ));
    };
    if specs.is_empty() {
        return Err(format!("{}: buckets file has no buckets", path.display()));
    }
    let mut rules = Vec::new();
    for spec in specs {
        if spec.bucket.trim().is_empty() {
            return Err(format!("{}: bucket name must be non-empty", path.display()));
        }
        if spec.patterns.is_empty() {
            return Err(format!("{}: bucket {:?} needs a non-empty patterns array", path.display(), spec.bucket));
        }
        for pattern in spec.patterns {
            rules.push(RuleSpec { bucket: spec.bucket.clone(), pattern });
        }
    }
    compile_rules(&rules)?;
    Ok(rules)
}

/// One kernel inside a bucket's top-3, by GPU time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BucketKernel {
    pub name: String,
    pub count: u64,
    /// Sum of Chrome-trace `dur` (microseconds).
    pub us: f64,
    pub total_ms: f64,
    /// Share of total GPU time, in percent.
    pub pct: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BucketRow {
    pub bucket: String,
    pub count: u64,
    /// Sum of Chrome-trace `dur` (microseconds).
    pub us: f64,
    /// Share of total GPU time, in percent. Same value as `share_pct`.
    pub pct: f64,
    pub total_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_step_ms: Option<f64>,
    pub share_pct: f64,
    /// The three longest kernels in this bucket.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_kernels: Vec<BucketKernel>,
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceSummary {
    pub trace: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u64>,
    pub total_gpu_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_ms: Option<f64>,
    /// Percentage slower than the fastest trace in the set (0.0 for the fastest rank/trace).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skew_vs_min_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_span_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_gpu_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_gap_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_util_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub dtoh_syncs: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileReport {
    pub schema: String,
    pub traces: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u64>,
    pub total_gpu_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_ms: Option<f64>,
    /// Total GPU timeline wall span (`max(end) - min(start)`, summed per trace) in ms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_span_ms: Option<f64>,
    /// Interval-union GPU active wall time (overlapping streams merged, summed per trace) in ms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_gpu_ms: Option<f64>,
    /// Unoccupied GPU idle gap (`wall_span_ms - active_gpu_ms`, e.g. host launch/DtoH sync bubbles) in ms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_gap_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_gap_per_step_ms: Option<f64>,
    /// `active_gpu_ms / wall_span_ms * 100`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_util_pct: Option<f64>,
    /// Number of GPU DtoH memcpy events (host-sync / `.item()` stalls).
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub dtoh_syncs: u64,
    /// Total duration of GPU DtoH memcpy events in ms.
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub dtoh_ms: f64,
    /// Bucket -> per-step ms when `steps` is known, else total ms (compatible with `ProfileSummary`).
    pub buckets: BTreeMap<String, f64>,
    pub bucket_rows: Vec<BucketRow>,
    pub top_kernels: Vec<KernelStat>,
    /// Per-trace totals and TP rank skew when more than one trace file was reduced together.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_trace: Vec<TraceSummary>,
}

impl ProfileReport {
    pub fn markdown(&self) -> String {
        let mut out = String::new();
        let header = match (self.steps, self.step_ms) {
            (Some(st), Some(ms)) => {
                format!(
                    "### GPU Profile ({} trace(s), {} step(s), {:.3} ms/step, {:.3} ms total)\n\n",
                    self.traces, st, ms, self.total_gpu_ms
                )
            }
            _ => format!("### GPU Profile ({} trace(s), {:.3} ms total)\n\n", self.traces, self.total_gpu_ms),
        };
        out.push_str(&header);
        if let (Some(wall), Some(active), Some(idle), Some(util)) =
            (self.wall_span_ms, self.active_gpu_ms, self.idle_gap_ms, self.gpu_util_pct)
        {
            let idle_step = self.idle_gap_per_step_ms.map_or_else(String::new, |v| format!(" ({v:.3} ms/step)"));
            let dtoh = if self.dtoh_syncs > 0 {
                format!(", DtoH syncs: {} ({:.3} ms)", self.dtoh_syncs, self.dtoh_ms)
            } else {
                ", DtoH syncs: 0".to_string()
            };
            out.push_str(&format!(
                "GPU timeline: wall {wall:.3} ms, active {active:.3} ms ({util:.1}% util), idle gap {idle:.3} ms{idle_step}{dtoh}\n\n"
            ));
        }
        out.push_str("| Bucket | Calls | us | Total ms | ms/step | Share |\n");
        out.push_str("|---|---:|---:|---:|---:|---:|\n");
        for b in &self.bucket_rows {
            let ps = b.per_step_ms.map_or_else(|| "—".to_string(), |v| format!("{v:.3}"));
            out.push_str(&format!(
                "| {} | {} | {} | {:.3} | {} | {:.1}% |\n",
                b.bucket,
                b.count,
                fmt_us(b.us),
                b.total_ms,
                ps,
                b.share_pct
            ));
        }
        if self.bucket_rows.iter().any(|b| !b.top_kernels.is_empty()) {
            out.push_str("\n### Top Kernels By Bucket\n\n");
            out.push_str("| Bucket | Kernel | Calls | us | Share |\n");
            out.push_str("|---|---|---:|---:|---:|\n");
            for b in &self.bucket_rows {
                for k in &b.top_kernels {
                    let name = k.name.replace('|', "\\|");
                    out.push_str(&format!(
                        "| {} | `{}` | {} | {} | {:.1}% |\n",
                        b.bucket,
                        name,
                        k.count,
                        fmt_us(k.us),
                        k.pct
                    ));
                }
            }
        }
        if self.per_trace.len() > 1 {
            out.push_str("\n### Per-Trace / Rank Skew\n\n");
            out.push_str("| Trace | Steps | Total ms | ms/step | Skew vs min | GPU util | Idle ms | DtoH |\n");
            out.push_str("|---|---:|---:|---:|---:|---:|---:|---:|\n");
            for t in &self.per_trace {
                let st = t.steps.map_or_else(|| "—".to_string(), |v| v.to_string());
                let ps = t.step_ms.map_or_else(|| "—".to_string(), |v| format!("{v:.3}"));
                let sk = t.skew_vs_min_pct.map_or_else(|| "—".to_string(), |v| format!("{v:+.1}%"));
                let ut = t.gpu_util_pct.map_or_else(|| "—".to_string(), |v| format!("{v:.1}%"));
                let id = t.idle_gap_ms.map_or_else(|| "—".to_string(), |v| format!("{v:.3}"));
                let name = t.trace.replace('|', "\\|");
                out.push_str(&format!(
                    "| `{name}` | {st} | {:.3} | {ps} | {sk} | {ut} | {id} | {} |\n",
                    t.total_gpu_ms, t.dtoh_syncs
                ));
            }
        }
        out.push_str("\n### Top Kernels\n\n");
        out.push_str("| Kernel | Bucket | Calls | Total ms | ms/step | Share |\n");
        out.push_str("|---|---|---:|---:|---:|---:|\n");
        for k in &self.top_kernels {
            let ps = k.per_step_ms.map_or_else(|| "—".to_string(), |v| format!("{v:.3}"));
            let sh = k.share_pct.map_or_else(|| "—".to_string(), |v| format!("{v:.1}%"));
            let name = k.name.replace('|', "\\|");
            out.push_str(&format!(
                "| `{}` | {} | {} | {:.3} | {} | {} |\n",
                name, k.bucket, k.count, k.total_ms, ps, sh
            ));
        }
        out
    }
}

fn read_trace_reader<R: std::io::Read>(mut r: R, label: &str) -> Result<Value, String> {
    use std::io::{BufReader, Cursor};
    const TRACE_LIMIT: u64 = 512 << 20;
    let mut magic = [0u8; 2];
    let mut got = 0usize;
    while got < 2 {
        let n = r.read(&mut magic[got..]).map_err(|e| format!("{label}: {e}"))?;
        if n == 0 {
            break;
        }
        got += n;
    }
    let chained = Cursor::new(magic[..got].to_vec()).chain(r);
    if got == 2 && magic == [0x1f, 0x8b] {
        let dec = GzDecoder::new(BufReader::new(chained)).take(TRACE_LIMIT);
        serde_json::from_reader(BufReader::new(dec)).map_err(|e| format!("{label}: invalid trace JSON: {e}"))
    } else {
        serde_json::from_reader(BufReader::new(chained.take(TRACE_LIMIT)))
            .map_err(|e| format!("{label}: invalid trace JSON: {e}"))
    }
}

pub(crate) fn read_trace_json(path: &Path) -> Result<Value, String> {
    if path == Path::new("-") {
        let stdin = std::io::stdin();
        return read_trace_reader(stdin.lock(), "<stdin>");
    }
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    read_trace_reader(f, &path.display().to_string())
}

pub(crate) fn is_gpu_kernel(ev: &Value) -> bool {
    if ev.get("ph").and_then(Value::as_str) != Some("X") {
        return false;
    }
    let dur = ev.get("dur").and_then(Value::as_f64).unwrap_or(0.0);
    if !(dur.is_finite() && dur > 0.0) {
        return false;
    }
    let cat = ev.get("cat").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
    if cat.contains("kernel")
        || cat.contains("gpu_op")
        || cat.contains("gpu_memcpy")
        || cat.contains("gpu_memset")
        || cat.contains("nccl")
        || cat == "gpu"
    {
        return true;
    }
    // Fallback: events carrying a GPU device arg outside CPU/Python/annotation categories.
    let cpu = cat.contains("cpu") || cat.contains("python") || cat.contains("annotation") || cat.contains("runtime");
    !cpu && ev.pointer("/args/device").is_some()
}

fn is_dtoh_memcpy(ev: &Value, name: &str) -> bool {
    let cat = ev.get("cat").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
    let lower = name.to_ascii_lowercase();
    let is_memcpy = cat.contains("memcpy") || lower.contains("memcpy");
    is_memcpy
        && (lower.contains("dtoh")
            || lower.contains("d2h")
            || lower.contains("device -> pinned")
            || lower.contains("device -> pageable")
            || lower.contains("device to host"))
}

/// Merge overlapping GPU intervals `[start, end]` into `(wall_span_us, active_us, idle_gap_us)`.
pub(crate) fn timeline_stats(intervals: &mut [(f64, f64)]) -> Option<(f64, f64, f64)> {
    if intervals.is_empty() {
        return None;
    }
    intervals.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let min_start = intervals[0].0;
    let mut max_end = intervals[0].1;
    let mut cur_s = intervals[0].0;
    let mut cur_e = intervals[0].1;
    let mut active = 0.0;
    for &(s, e) in &intervals[1..] {
        if e > max_end {
            max_end = e;
        }
        if s <= cur_e {
            if e > cur_e {
                cur_e = e;
            }
        } else {
            active += cur_e - cur_s;
            cur_s = s;
            cur_e = e;
        }
    }
    active += cur_e - cur_s;
    let wall_span = (max_end - min_start).max(0.0);
    let idle_gap = (wall_span - active).max(0.0);
    Some((wall_span, active, idle_gap))
}

/// Expand positional trace arguments: pass `-` (stdin) and files through; recursively collect `.json`/`.json.gz` from directories.
pub fn expand_trace_inputs(inputs: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::with_capacity(inputs.len());
    for p in inputs {
        if p == Path::new("-") {
            out.push(p.clone());
        } else if p.is_dir() {
            let found = collect_trace_files(p, None)?;
            if found.is_empty() {
                return Err(format!("{}: no .json or .json.gz trace files found", p.display()));
            }
            out.extend(found);
        } else {
            out.push(p.clone());
        }
    }
    Ok(out)
}

pub(crate) fn is_step_marker(ev: &Value) -> bool {
    if ev.get("ph").and_then(Value::as_str) != Some("X") {
        return false;
    }
    let name = ev.get("name").and_then(Value::as_str).unwrap_or("");
    let cat = ev.get("cat").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
    name.starts_with("ProfilerStep") || (cat == "user_annotation" && name.starts_with("step"))
}

pub(crate) fn pct_of(part: f64, total: f64) -> f64 {
    if total > 0.0 { round3(part * 100.0 / total) } else { 0.0 }
}

fn fmt_us(us: f64) -> String {
    if us.fract() == 0.0 && us.abs() < 1e15 { format!("{us:.0}") } else { format!("{us:.3}") }
}

/// Legacy rules use title-case labels (`MoE`, `Other`). Architecture presets and snake_case custom buckets use `other`.
pub(crate) fn unmatched_bucket(rules: &[RuleSpec]) -> &'static str {
    if rules.iter().any(|r| r.bucket.chars().any(|c| c.is_ascii_uppercase())) { "Other" } else { "other" }
}

pub(crate) fn classify<'a>(rules: &'a [CompiledRule], name: &str, unmatched: &'a str) -> &'a str {
    rules.iter().find(|r| r.re.is_match(name)).map(|r| r.bucket.as_str()).unwrap_or(unmatched)
}

/// Reduce one or more Kineto / Chrome trace files (or directories of `.json`/`.json.gz`) into bucket, timeline, and top-kernel summaries.
pub fn reduce_files(
    paths: &[std::path::PathBuf],
    rules: &[RuleSpec],
    steps_override: Option<u64>,
) -> Result<ProfileReport, String> {
    let expanded = expand_trace_inputs(paths)?;
    if expanded.is_empty() {
        return Err("profile reduce needs at least one trace file".into());
    }
    let compiled = compile_rules(rules)?;
    let unmatched = unmatched_bucket(rules);
    // (name, bucket) -> (count, microseconds). Chrome-trace `dur` is already microseconds.
    let mut kernels: BTreeMap<(String, String), (u64, f64)> = BTreeMap::new();
    let mut detected_steps: u64 = 0;
    struct RawTrace {
        label: String,
        steps: u64,
        gpu_us: f64,
        timeline: Option<(f64, f64, f64)>,
        dtoh_syncs: u64,
    }
    let mut raw_traces: Vec<RawTrace> = Vec::with_capacity(expanded.len());
    let mut total_wall_span_us = 0.0_f64;
    let mut total_active_us = 0.0_f64;
    let mut total_idle_gap_us = 0.0_f64;
    let mut any_timeline = false;
    let mut total_dtoh_syncs: u64 = 0;
    let mut total_dtoh_us = 0.0_f64;

    for path in &expanded {
        let v = read_trace_json(path)?;
        let events = v
            .get("traceEvents")
            .and_then(Value::as_array)
            .or_else(|| v.as_array())
            .ok_or_else(|| format!("{}: expected Chrome trace object with traceEvents array", path.display()))?;
        let mut trace_steps: u64 = 0;
        let mut trace_us: f64 = 0.0;
        let mut trace_dtoh_syncs: u64 = 0;
        let mut raw_intervals: Vec<(f64, f64)> = Vec::new();
        for ev in events {
            if is_step_marker(ev) {
                detected_steps += 1;
                trace_steps += 1;
                continue;
            }
            if !is_gpu_kernel(ev) {
                continue;
            }
            let Some(name) = ev.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                continue;
            };
            let dur_us = ev.get("dur").and_then(Value::as_f64).unwrap_or(0.0);
            trace_us += dur_us;
            if let Some(ts) = ev.get("ts").and_then(Value::as_f64).filter(|t| t.is_finite()) {
                raw_intervals.push((ts, dur_us.max(0.0)));
            }
            if is_dtoh_memcpy(ev, name) {
                trace_dtoh_syncs += 1;
                total_dtoh_syncs += 1;
                total_dtoh_us += dur_us;
            }
            let bucket = classify(&compiled, name, unmatched).to_string();
            let e = kernels.entry((name.to_string(), bucket)).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += dur_us;
        }
        // Rebase trace timestamps to minimum `ts` before adding `dur_us` so sub-0.25 µs kernels on epoch-microsecond
        // (~1.7e15) clocks do not lose precision to f64 ULP rounding.
        let mut intervals: Vec<(f64, f64)> =
            if let Some(min_ts) = raw_intervals.iter().map(|(ts, _)| *ts).reduce(f64::min) {
                raw_intervals
                    .into_iter()
                    .map(|(ts, dur)| {
                        let s = ts - min_ts;
                        (s, s + dur)
                    })
                    .collect()
            } else {
                Vec::new()
            };
        let timeline = timeline_stats(&mut intervals);
        if let Some((w, a, g)) = timeline {
            any_timeline = true;
            total_wall_span_us += w;
            total_active_us += a;
            total_idle_gap_us += g;
        }
        let label = if path == Path::new("-") {
            "<stdin>".to_string()
        } else {
            path.file_name().and_then(|s| s.to_str()).unwrap_or_else(|| path.to_str().unwrap_or("")).to_string()
        };
        raw_traces.push(RawTrace {
            label,
            steps: trace_steps,
            gpu_us: trace_us,
            timeline,
            dtoh_syncs: trace_dtoh_syncs,
        });
    }

    let per_trace: Vec<TraceSummary> = if raw_traces.len() > 1 {
        let basis_ms: Vec<f64> = raw_traces
            .iter()
            .map(|rt| {
                let total_ms = rt.gpu_us / 1000.0;
                let s = steps_override.or_else(|| (rt.steps > 0).then_some(rt.steps));
                s.filter(|&n| n > 0).map_or(total_ms, |n| total_ms / n as f64)
            })
            .collect();
        let min_basis = basis_ms.iter().copied().filter(|v| *v > 0.0).fold(f64::INFINITY, f64::min);
        raw_traces
            .into_iter()
            .zip(basis_ms)
            .map(|(rt, basis)| {
                let total_gpu_ms = round3(rt.gpu_us / 1000.0);
                let st_opt = steps_override.or_else(|| (rt.steps > 0).then_some(rt.steps));
                let step_ms = st_opt.filter(|&n| n > 0).map(|n| round3(rt.gpu_us / 1000.0 / n as f64));
                let skew = (min_basis.is_finite() && min_basis > 0.0 && basis > 0.0)
                    .then(|| round3((basis - min_basis) * 100.0 / min_basis));
                let (wall_span_ms, active_gpu_ms, idle_gap_ms, gpu_util_pct) = match rt.timeline {
                    Some((w, a, g)) => (
                        Some(round3(w / 1000.0)),
                        Some(round3(a / 1000.0)),
                        Some(round3(g / 1000.0)),
                        (w > 0.0).then(|| round3(a * 100.0 / w)),
                    ),
                    None => (None, None, None, None),
                };
                TraceSummary {
                    trace: rt.label,
                    steps: st_opt,
                    total_gpu_ms,
                    step_ms,
                    skew_vs_min_pct: skew,
                    wall_span_ms,
                    active_gpu_ms,
                    idle_gap_ms,
                    gpu_util_pct,
                    dtoh_syncs: rt.dtoh_syncs,
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    // `--steps` specifies steps per trace/rank (matching `detected_steps` and `per_trace`, which divide each rank by
    // `steps_override`).
    let steps = steps_override
        .map(|s| s.saturating_mul(expanded.len() as u64))
        .or_else(|| (detected_steps > 0).then_some(detected_steps));
    let total_us: f64 = kernels.values().map(|(_, us)| *us).sum();
    let total_gpu_ms = total_us / 1000.0;
    let step_ms = steps.filter(|&s| s > 0).map(|s| round3(total_gpu_ms / s as f64));
    let per_step = |us: f64| steps.filter(|&s| s > 0).map(|s| round3(us / 1000.0 / s as f64));
    let (wall_span_ms, active_gpu_ms, idle_gap_ms, idle_gap_per_step_ms, gpu_util_pct) = if any_timeline {
        (
            Some(round3(total_wall_span_us / 1000.0)),
            Some(round3(total_active_us / 1000.0)),
            Some(round3(total_idle_gap_us / 1000.0)),
            per_step(total_idle_gap_us),
            (total_wall_span_us > 0.0).then(|| round3(total_active_us * 100.0 / total_wall_span_us)),
        )
    } else {
        (None, None, None, None, None)
    };

    let mut grouped: BTreeMap<String, KernelAcc> = BTreeMap::new();
    for ((name, bucket), (count, us)) in kernels {
        let e = grouped.entry(bucket).or_default();
        e.count += count;
        e.us += us;
        e.kernels.push((name, count, us));
    }

    let mut top_kernels: Vec<KernelStat> = grouped
        .iter()
        .flat_map(|(bucket, acc)| {
            acc.kernels.iter().map(|(name, count, us)| KernelStat {
                name: name.clone(),
                bucket: bucket.clone(),
                count: *count,
                total_ms: round3(us / 1000.0),
                per_step_ms: per_step(*us),
                share_pct: Some(pct_of(*us, total_us)),
            })
        })
        .collect();
    top_kernels.sort_by(|a, b| b.total_ms.total_cmp(&a.total_ms).then_with(|| a.name.cmp(&b.name)));
    top_kernels.truncate(TOP_KERNELS);

    let mut bucket_rows: Vec<BucketRow> = grouped
        .into_iter()
        .map(|(bucket, mut acc)| {
            acc.kernels.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
            acc.kernels.truncate(TOP_BUCKET_KERNELS);
            let pct = pct_of(acc.us, total_us);
            let top = acc
                .kernels
                .into_iter()
                .map(|(name, count, us)| BucketKernel {
                    name,
                    count,
                    us: round3(us),
                    total_ms: round3(us / 1000.0),
                    pct: pct_of(us, total_us),
                })
                .collect();
            BucketRow {
                bucket,
                count: acc.count,
                us: round3(acc.us),
                pct,
                total_ms: round3(acc.us / 1000.0),
                per_step_ms: per_step(acc.us),
                share_pct: pct,
                top_kernels: top,
            }
        })
        .collect();
    bucket_rows.sort_by(|a, b| b.us.total_cmp(&a.us).then_with(|| a.bucket.cmp(&b.bucket)));

    let buckets: BTreeMap<String, f64> =
        bucket_rows.iter().map(|b| (b.bucket.clone(), b.per_step_ms.unwrap_or(b.total_ms))).collect();

    Ok(ProfileReport {
        schema: PROFILE_SCHEMA.into(),
        traces: expanded.len(),
        steps,
        total_gpu_ms: round3(total_gpu_ms),
        step_ms,
        wall_span_ms,
        active_gpu_ms,
        idle_gap_ms,
        idle_gap_per_step_ms,
        gpu_util_pct,
        dtoh_syncs: total_dtoh_syncs,
        dtoh_ms: round3(total_dtoh_us / 1000.0),
        buckets,
        bucket_rows,
        top_kernels,
        per_trace,
    })
}

/// Read a `sonde-llm/profile-reduce/v1` JSON report produced by `profile reduce --json-out`.
pub fn read_report(path: &Path) -> Result<ProfileReport, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let report: ProfileReport = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    if report.schema != PROFILE_SCHEMA {
        return Err(format!("{}: schema {:?}, expected {PROFILE_SCHEMA:?}", path.display(), report.schema));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BucketDelta {
    pub bucket: String,
    pub base_ms: f64,
    pub candidate_ms: f64,
    pub delta_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_pct: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KernelDelta {
    pub name: String,
    pub bucket: String,
    pub base_ms: f64,
    pub candidate_ms: f64,
    pub delta_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_pct: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileDiff {
    pub schema: String,
    pub base: String,
    pub candidate: String,
    /// `"ms/step"` when both reports have step counts, else `"total_ms"`.
    pub unit: String,
    pub base_total_ms: f64,
    pub candidate_total_ms: f64,
    pub delta_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_gpu_util_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_gpu_util_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_idle_gap_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_idle_gap_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_idle_gap_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_dtoh_syncs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_dtoh_syncs: Option<u64>,
    pub buckets: Vec<BucketDelta>,
    pub top_kernel_deltas: Vec<KernelDelta>,
}

/// Compare two `profile reduce` reports side by side: overall step time, every bucket, and top kernel movers.
pub fn diff_reports(base: &ProfileReport, cand: &ProfileReport, base_label: &str, cand_label: &str) -> ProfileDiff {
    let per_step = base.step_ms.is_some() && cand.step_ms.is_some();
    let unit = if per_step { "ms/step" } else { "total_ms" }.to_string();
    let base_total = if per_step { base.step_ms.unwrap() } else { base.total_gpu_ms };
    let cand_total = if per_step { cand.step_ms.unwrap() } else { cand.total_gpu_ms };
    let delta_pct = |b: f64, c: f64| (b > 0.0).then(|| round3((c - b) * 100.0 / b));

    let bucket_val = |r: &ProfileReport, name: &str| -> f64 {
        r.bucket_rows
            .iter()
            .find(|b| b.bucket == name)
            .map_or(0.0, |b| if per_step { b.per_step_ms.unwrap_or(b.total_ms) } else { b.total_ms })
    };
    let mut bucket_names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for b in base.bucket_rows.iter().chain(cand.bucket_rows.iter()) {
        bucket_names.insert(b.bucket.clone());
    }
    let mut buckets: Vec<BucketDelta> = bucket_names
        .into_iter()
        .map(|name| {
            let bm = bucket_val(base, &name);
            let cm = bucket_val(cand, &name);
            BucketDelta {
                bucket: name,
                base_ms: round3(bm),
                candidate_ms: round3(cm),
                delta_ms: round3(cm - bm),
                delta_pct: delta_pct(bm, cm),
            }
        })
        .collect();
    buckets.sort_by(|a, b| b.delta_ms.abs().total_cmp(&a.delta_ms.abs()).then_with(|| a.bucket.cmp(&b.bucket)));

    let mut k_map: BTreeMap<String, (String, f64, f64)> = BTreeMap::new();
    for k in &base.top_kernels {
        let v = if per_step { k.per_step_ms.unwrap_or(k.total_ms) } else { k.total_ms };
        k_map.insert(k.name.clone(), (k.bucket.clone(), v, 0.0));
    }
    for k in &cand.top_kernels {
        let v = if per_step { k.per_step_ms.unwrap_or(k.total_ms) } else { k.total_ms };
        k_map.entry(k.name.clone()).and_modify(|e| e.2 = v).or_insert_with(|| (k.bucket.clone(), 0.0, v));
    }
    let mut top_kernel_deltas: Vec<KernelDelta> = k_map
        .into_iter()
        .map(|(name, (bucket, bm, cm))| KernelDelta {
            name,
            bucket,
            base_ms: round3(bm),
            candidate_ms: round3(cm),
            delta_ms: round3(cm - bm),
            delta_pct: delta_pct(bm, cm),
        })
        .filter(|d| d.delta_ms.abs() >= 0.001)
        .collect();
    top_kernel_deltas.sort_by(|a, b| b.delta_ms.abs().total_cmp(&a.delta_ms.abs()).then_with(|| a.name.cmp(&b.name)));
    top_kernel_deltas.truncate(TOP_KERNELS);

    let base_idle_gap_ms = if per_step { base.idle_gap_per_step_ms } else { base.idle_gap_ms };
    let candidate_idle_gap_ms = if per_step { cand.idle_gap_per_step_ms } else { cand.idle_gap_ms };
    let delta_idle_gap_ms = match (base_idle_gap_ms, candidate_idle_gap_ms) {
        (Some(b), Some(c)) => Some(round3(c - b)),
        _ => None,
    };
    let (base_dtoh_syncs, candidate_dtoh_syncs) = if base.wall_span_ms.is_some() || cand.wall_span_ms.is_some() {
        (Some(base.dtoh_syncs), Some(cand.dtoh_syncs))
    } else {
        (None, None)
    };

    ProfileDiff {
        schema: PROFILE_DIFF_SCHEMA.into(),
        base: base_label.into(),
        candidate: cand_label.into(),
        unit,
        base_total_ms: round3(base_total),
        candidate_total_ms: round3(cand_total),
        delta_ms: round3(cand_total - base_total),
        delta_pct: delta_pct(base_total, cand_total),
        base_gpu_util_pct: base.gpu_util_pct,
        candidate_gpu_util_pct: cand.gpu_util_pct,
        base_idle_gap_ms,
        candidate_idle_gap_ms,
        delta_idle_gap_ms,
        base_dtoh_syncs,
        candidate_dtoh_syncs,
        buckets,
        top_kernel_deltas,
    }
}

impl ProfileDiff {
    pub fn markdown(&self) -> String {
        let mut out = String::new();
        let pct_str = self.delta_pct.map_or_else(|| "—".to_string(), |p| format!("{p:+.1}%"));
        out.push_str(&format!(
            "### GPU Profile Diff: `{}` vs `{}` ({}: {:.3} -> {:.3}, {:+.3} / {})\n\n",
            self.base, self.candidate, self.unit, self.base_total_ms, self.candidate_total_ms, self.delta_ms, pct_str
        ));
        if let (Some(bu), Some(cu), Some(bi), Some(ci), Some(di)) = (
            self.base_gpu_util_pct,
            self.candidate_gpu_util_pct,
            self.base_idle_gap_ms,
            self.candidate_idle_gap_ms,
            self.delta_idle_gap_ms,
        ) {
            let dtoh = match (self.base_dtoh_syncs, self.candidate_dtoh_syncs) {
                (Some(bd), Some(cd)) => format!(", DtoH syncs {bd} -> {cd}"),
                _ => String::new(),
            };
            out.push_str(&format!(
                "GPU timeline: util {bu:.1}% -> {cu:.1}%, idle gap {bi:.3} -> {ci:.3} {} ({di:+.3}){dtoh}\n\n",
                self.unit
            ));
        }
        out.push_str(&format!("| Bucket | Base ({}) | Cand ({}) | Delta | Delta % |\n", self.unit, self.unit));
        out.push_str("|---|---:|---:|---:|---:|\n");
        for b in &self.buckets {
            let p = b.delta_pct.map_or_else(|| "—".to_string(), |v| format!("{v:+.1}%"));
            out.push_str(&format!(
                "| {} | {:.3} | {:.3} | {:+.3} | {} |\n",
                b.bucket, b.base_ms, b.candidate_ms, b.delta_ms, p
            ));
        }
        if !self.top_kernel_deltas.is_empty() {
            out.push_str("\n### Top Kernel Movers\n\n");
            out.push_str(&format!(
                "| Kernel | Bucket | Base ({}) | Cand ({}) | Delta | Delta % |\n",
                self.unit, self.unit
            ));
            out.push_str("|---|---|---:|---:|---:|---:|\n");
            for k in &self.top_kernel_deltas {
                let p = k.delta_pct.map_or_else(|| "—".to_string(), |v| format!("{v:+.1}%"));
                let name = k.name.replace('|', "\\|");
                out.push_str(&format!(
                    "| `{name}` | {} | {:.3} | {:.3} | {:+.3} | {} |\n",
                    k.bucket, k.base_ms, k.candidate_ms, k.delta_ms, p
                ));
            }
        }
        out
    }
}

/// Collect `.json` and `.json.gz` trace files under `dir` (recursively), sorted by path.
pub fn collect_trace_files(dir: &Path, exclude: Option<&Path>) -> Result<Vec<PathBuf>, String> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    if !dir.is_dir() {
        return Err(format!("{}: not a directory", dir.display()));
    }
    let excluded = exclude.and_then(|p| p.canonicalize().ok().or_else(|| Some(p.to_path_buf())));
    let mut files = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let entries = std::fs::read_dir(&cur).map_err(|e| format!("{}: {e}", cur.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{}: {e}", cur.display()))?;
            let path = entry.path();
            let ft = entry.file_type().map_err(|e| format!("{}: {e}", path.display()))?;
            if ft.is_dir() {
                stack.push(path);
                continue;
            }
            if !ft.is_file() {
                continue;
            }
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !(name.ends_with(".json") || name.ends_with(".json.gz")) {
                continue;
            }
            if let Some(ex) = &excluded {
                let canon = path.canonicalize().unwrap_or_else(|_| path.clone());
                if &canon == ex || Some(path.as_path()) == exclude {
                    continue;
                }
            }
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

/// Scan `dir` for `.json` / `.json.gz` Chrome-trace files and reduce them with `preset`.
/// Returns `Ok(None)` when `dir` does not exist or contains no trace files.
pub fn reduce_dir(dir: &Path, preset: &str, exclude: Option<&Path>) -> Result<Option<ProfileReport>, String> {
    let rules = preset_rules(preset)?;
    let files = collect_trace_files(dir, exclude)?;
    if files.is_empty() {
        return Ok(None);
    }
    reduce_files(&files, &rules, None).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use serde_json::json;
    use std::io::Write as _;

    #[test]
    fn reduce_classifies_kernels_across_plain_and_gzip_traces() {
        let dir = tempfile::tempdir().unwrap();
        let trace1 = json!({
            "traceEvents": [
                {"name": "ProfilerStep#1", "cat": "user_annotation", "ph": "X", "ts": 0, "dur": 10000},
                {"name": "ProfilerStep#2", "cat": "user_annotation", "ph": "X", "ts": 10000, "dur": 10000},
                {"name": "fused_moe_kernel_fp8", "cat": "kernel", "ph": "X", "ts": 100, "dur": 4000},
                {"name": "ncclDevKernel_AllReduce_Sum_bf16", "cat": "kernel", "ph": "X", "ts": 4200, "dur": 2000},
                {"name": "ncclDevKernel_AllGather_RING", "cat": "kernel", "ph": "X", "ts": 6300, "dur": 1000},
                {"name": "flash_fwd_splitkv_kernel", "cat": "kernel", "ph": "X", "ts": 7400, "dur": 1500},
                {"name": "cutlass_gemm_bf16", "cat": "kernel", "ph": "X", "ts": 9000, "dur": 500},
                {"name": "rms_norm_kernel", "cat": "kernel", "ph": "X", "ts": 9600, "dur": 300},
                {"name": "spec_decode_reject_sample", "cat": "kernel", "ph": "X", "ts": 9900, "dur": 200},
                {"name": "mystery_custom_op", "cat": "kernel", "ph": "X", "ts": 10100, "dur": 500},
                {"name": "aten::linear", "cat": "cpu_op", "ph": "X", "ts": 0, "dur": 99999}
            ]
        });
        let p1 = dir.path().join("t1.json");
        std::fs::write(&p1, serde_json::to_vec(&trace1).unwrap()).unwrap();
        // Write a gzipped second trace with the same events.
        let p2 = dir.path().join("t2.json.gz");
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(&serde_json::to_vec(&trace1).unwrap()).unwrap();
        std::fs::write(&p2, gz.finish().unwrap()).unwrap();

        let report = reduce_files(&[p1, p2], &default_rules(), None).unwrap();
        assert_eq!(report.traces, 2);
        assert_eq!(report.steps, Some(4));
        // Each trace has 10.0 ms of GPU kernels -> 20.0 ms total, 5.0 ms/step.
        assert!((report.total_gpu_ms - 20.0).abs() < 1e-3, "{report:?}");
        assert!((report.step_ms.unwrap() - 5.0).abs() < 1e-3, "{report:?}");
        assert_eq!(report.buckets["MoE"], 2.0);
        assert_eq!(report.buckets["Collectives/All-Reduce"], 1.0);
        assert_eq!(report.buckets["All-Gather"], 0.5);
        assert_eq!(report.buckets["Attention/Indexer"], 0.75);
        assert_eq!(report.buckets["Dense GEMM"], 0.25);
        assert_eq!(report.buckets["Norms/Elementwise"], 0.15);
        assert_eq!(report.buckets["Drafter/Sampling"], 0.1);
        assert_eq!(report.buckets["Other"], 0.25);
        let md = report.markdown();
        assert!(md.contains("| MoE |") && md.contains("fused_moe_kernel_fp8"), "{md}");
    }

    #[test]
    fn custom_rules_override_default_buckets() {
        let dir = tempfile::tempdir().unwrap();
        let trace = json!([
            {"name": "my_special_kernel", "cat": "kernel", "ph": "X", "ts": 0, "dur": 2500}
        ]);
        let tp = dir.path().join("t.json");
        std::fs::write(&tp, serde_json::to_vec(&trace).unwrap()).unwrap();
        let rp = dir.path().join("rules.json");
        std::fs::write(&rp, r#"[{"bucket": "CustomBucket", "pattern": "my_special"}]"#).unwrap();
        let rules = read_rules(&rp).unwrap();
        let report = reduce_files(&[tp], &rules, Some(2)).unwrap();
        assert_eq!(report.buckets.get("CustomBucket"), Some(&1.25));
        assert_eq!(report.top_kernels[0].bucket, "CustomBucket");
    }

    fn kern(name: &str, dur_us: u64) -> Value {
        json!({"name": name, "cat": "kernel", "ph": "X", "ts": 0, "dur": dur_us})
    }

    fn reduce_preset(preset: &str, events: Vec<Value>) -> ProfileReport {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.json");
        std::fs::write(&path, serde_json::to_vec(&json!({"traceEvents": events})).unwrap()).unwrap();
        reduce_files(&[path], &preset_rules(preset).unwrap(), None).unwrap()
    }

    fn kernel_bucket<'a>(report: &'a ProfileReport, name: &str) -> &'a str {
        if let Some(k) = report.top_kernels.iter().find(|k| k.name == name) {
            return k.bucket.as_str();
        }
        for b in &report.bucket_rows {
            if b.top_kernels.iter().any(|k| k.name == name) {
                return b.bucket.as_str();
            }
        }
        panic!("{name} not in {report:?}");
    }

    fn row<'a>(report: &'a ProfileReport, bucket: &str) -> &'a BucketRow {
        report.bucket_rows.iter().find(|b| b.bucket == bucket).unwrap_or_else(|| panic!("no {bucket} in {report:?}"))
    }

    #[test]
    fn every_named_preset_compiles_and_unknown_names_fail() {
        for name in PRESET_NAMES {
            assert!(preset_rules(name).is_ok(), "{name}");
        }
        assert!(preset_rules("sm90").unwrap_err().contains("moe-sm80"));
    }

    #[test]
    fn architecture_presets_split_quantized_gemms_by_arch() {
        // Same kernel, four presets. Explicit MoE stays moe_gemm everywhere; MARLIN / FP8 / NVFP4 / SM120 tags move.
        let cases = [
            ("fused_moe_kernel", "moe_gemm", "moe_gemm", "moe_gemm", "moe_gemm"),
            ("triton_moe_fused_experts", "moe_gemm", "moe_gemm", "moe_gemm", "moe_gemm"),
            ("marlin_qqq_gemm", "moe_gemm", "moe_gemm", "moe_gemm", "dense_gemm"),
            ("cutlass_fp8_gemm", "moe_gemm", "moe_gemm", "dense_gemm", "dense_gemm"),
            ("nvfp4_scaled_mm", "moe_gemm", "dense_gemm", "moe_gemm", "dense_gemm"),
            ("cutlass_gemm_sm120", "dense_gemm", "dense_gemm", "moe_gemm", "dense_gemm"),
            ("cublas_hgemm", "dense_gemm", "dense_gemm", "dense_gemm", "dense_gemm"),
            ("flash_mla_fwd_kernel", "attention", "attention", "attention", "attention"),
            ("flashinfer_batch_prefill", "attention", "attention", "attention", "attention"),
            ("sparse_attn_indexer", "indexer_topk", "indexer_topk", "indexer_topk", "indexer_topk"),
            ("topk_softmax_kernel", "indexer_topk", "indexer_topk", "indexer_topk", "indexer_topk"),
            ("ncclDevKernel_AllReduce_Sum", "allreduce_comm", "allreduce_comm", "allreduce_comm", "allreduce_comm"),
            ("triton_poi_fused_add_rms_norm", "norm_rope_act", "norm_rope_act", "norm_rope_act", "norm_rope_act"),
            ("rotary_embedding_kernel", "norm_rope_act", "norm_rope_act", "norm_rope_act", "norm_rope_act"),
            ("silu_and_mul_kernel", "norm_rope_act", "norm_rope_act", "norm_rope_act", "norm_rope_act"),
            ("rejection_sampler_kernel", "sampling_spec", "sampling_spec", "sampling_spec", "sampling_spec"),
            ("spec_decode_reject_sample", "sampling_spec", "sampling_spec", "sampling_spec", "sampling_spec"),
            ("memcpy_async_kernel", "mem_copy", "mem_copy", "mem_copy", "mem_copy"),
            ("mystery_custom_op", "other", "other", "other", "other"),
        ];
        for (name, default_b, sm80, sm120, dense) in cases {
            let event = vec![kern(name, 1000)];
            assert_eq!(kernel_bucket(&reduce_preset("default", event.clone()), name), default_b, "{name}");
            assert_eq!(kernel_bucket(&reduce_preset("moe-sm80", event.clone()), name), sm80, "{name}");
            assert_eq!(kernel_bucket(&reduce_preset("moe-sm120", event.clone()), name), sm120, "{name}");
            assert_eq!(kernel_bucket(&reduce_preset("dense-cuda", event), name), dense, "{name}");
        }
    }

    #[test]
    fn preset_moe_sm80_summary_has_us_pct_count_and_top_kernels() {
        let report = reduce_preset(
            "moe-sm80",
            vec![
                kern("marlin_qqq_gemm", 5000),
                kern("cutlass_fp8_gemm", 3000),
                kern("triton_moe_fused_experts", 1500),
                kern("w4a16_marlin_kernel", 800),
                kern("cublas_hgemm", 2200),
                kern("nvfp4_scaled_mm", 1800),
                kern("flash_fwd_splitkv_kernel", 2500),
                kern("ncclDevKernel_AllReduce_Sum", 2100),
                kern("rms_norm_kernel", 300),
                kern("rotary_embedding_kernel", 150),
                kern("rejection_sampler_kernel", 80),
                kern("memcpy_async_kernel", 40),
                kern("mystery_custom_op", 60),
            ],
        );
        let moe = row(&report, "moe_gemm");
        assert_eq!((moe.count, moe.us), (4, 10300.0));
        assert_eq!(moe.pct, moe.share_pct);
        assert_eq!(
            moe.top_kernels.iter().map(|k| k.name.as_str()).collect::<Vec<_>>(),
            vec!["marlin_qqq_gemm", "cutlass_fp8_gemm", "triton_moe_fused_experts"]
        );
        assert!(moe.top_kernels.iter().all(|k| k.name != "w4a16_marlin_kernel"));
        assert_eq!(kernel_bucket(&report, "nvfp4_scaled_mm"), "dense_gemm");
        assert_eq!(kernel_bucket(&report, "w4a16_marlin_kernel"), "moe_gemm");
        assert_eq!(row(&report, "other").us, 60.0);
        assert_eq!(row(&report, "mem_copy").us, 40.0);
        let v = serde_json::to_value(&report).unwrap();
        let json_row = v["bucket_rows"].as_array().unwrap().iter().find(|r| r["bucket"] == "moe_gemm").unwrap();
        assert_eq!(json_row["us"], json!(10300.0));
        assert_eq!(json_row["count"], json!(4));
        assert!(json_row["pct"].is_number());
        assert_eq!(json_row["top_kernels"].as_array().unwrap().len(), 3);
        let summary = report.markdown().split("### Top").next().unwrap().to_string();
        let moe_at = summary.find("| moe_gemm |").unwrap();
        let dense_at = summary.find("| dense_gemm |").unwrap();
        assert!(moe_at < dense_at, "buckets are sorted by time\n{summary}");
        assert!(summary.contains("| us |"), "{summary}");
    }

    #[test]
    fn preset_moe_sm120_buckets_nvfp4_flashmla_and_indexer() {
        let report = reduce_preset(
            "moe-sm120",
            vec![
                kern("nvfp4_grouped_gemm", 8000),
                kern("cutlass_gemm_sm120", 2500),
                kern("fused_moe_kernel", 1000),
                kern("flash_mla_fwd_kernel", 3000),
                kern("flashinfer_batch_prefill", 1200),
                kern("sparse_attn_indexer", 700),
                kern("ncclDevKernel_AllGather_RING", 900),
                kern("fused_add_rms_norm", 250),
                kern("silu_and_mul_kernel", 150),
                kern("spec_decode_reject_sample", 120),
                kern("cuda_memcpy_kernel", 40),
                kern("cutlass_fp8_gemm", 2000),
            ],
        );
        assert_eq!(kernel_bucket(&report, "nvfp4_grouped_gemm"), "moe_gemm");
        assert_eq!(kernel_bucket(&report, "cutlass_gemm_sm120"), "moe_gemm");
        assert_eq!(kernel_bucket(&report, "cutlass_fp8_gemm"), "dense_gemm");
        assert_eq!(kernel_bucket(&report, "flash_mla_fwd_kernel"), "attention");
        assert_eq!(kernel_bucket(&report, "flashinfer_batch_prefill"), "attention");
        assert_eq!(kernel_bucket(&report, "sparse_attn_indexer"), "indexer_topk");
        assert_eq!(kernel_bucket(&report, "ncclDevKernel_AllGather_RING"), "allreduce_comm");
        assert_eq!(kernel_bucket(&report, "fused_add_rms_norm"), "norm_rope_act");
        assert_eq!(kernel_bucket(&report, "silu_and_mul_kernel"), "norm_rope_act");
        assert_eq!(kernel_bucket(&report, "spec_decode_reject_sample"), "sampling_spec");
        assert_eq!(kernel_bucket(&report, "cuda_memcpy_kernel"), "mem_copy");
        let moe = row(&report, "moe_gemm");
        assert_eq!((moe.count, moe.us), (3, 11500.0));
        assert_eq!(moe.top_kernels.len(), 3);
        assert_eq!(report.bucket_rows[0].bucket, "moe_gemm");
        let md = report.markdown();
        assert!(md.find("| moe_gemm |").unwrap() < md.find("| attention |").unwrap(), "{md}");
    }

    #[test]
    fn custom_buckets_json_is_priority_order_and_keeps_top3() {
        let dir = tempfile::tempdir().unwrap();
        let buckets = dir.path().join("buckets.json");
        std::fs::write(
            &buckets,
            r#"[
                {"bucket": "alpha", "patterns": ["alpha_", "shared_"]},
                {"bucket": "beta", "patterns": ["beta_", "shared_"]}
            ]"#,
        )
        .unwrap();
        let rules = read_buckets(&buckets).unwrap();
        let trace = json!({"traceEvents": [
            {"name": "alpha_a", "cat": "kernel", "ph": "X", "ts": 0, "dur": 1000},
            {"name": "alpha_b", "cat": "kernel", "ph": "X", "ts": 0, "dur": 4000},
            {"name": "alpha_c", "cat": "kernel", "ph": "X", "ts": 0, "dur": 3000},
            {"name": "alpha_d", "cat": "kernel", "ph": "X", "ts": 0, "dur": 2000},
            {"name": "shared_op", "cat": "kernel", "ph": "X", "ts": 0, "dur": 500},
            {"name": "beta_kernel", "cat": "kernel", "ph": "X", "ts": 0, "dur": 5000},
            {"name": "unknown_op", "cat": "kernel", "ph": "X", "ts": 0, "dur": 1000}
        ]});
        let tp = dir.path().join("t.json");
        std::fs::write(&tp, serde_json::to_vec(&trace).unwrap()).unwrap();
        let report = reduce_files(&[tp], &rules, None).unwrap();
        assert_eq!(kernel_bucket(&report, "shared_op"), "alpha");
        assert_eq!(kernel_bucket(&report, "beta_kernel"), "beta");
        assert_eq!(kernel_bucket(&report, "unknown_op"), "other");
        let alpha = row(&report, "alpha");
        // 1000+4000+3000+2000+500. The 500us shared kernel is outside the top 3, and so is the 1000us one.
        assert_eq!((alpha.count, alpha.us, alpha.pct), (5, 10500.0, pct_of(10500.0, 16500.0)));
        assert_eq!(
            alpha.top_kernels.iter().map(|k| k.name.as_str()).collect::<Vec<_>>(),
            vec!["alpha_b", "alpha_c", "alpha_d"]
        );
        assert_eq!(row(&report, "beta").us, 5000.0);
        assert_eq!(report.bucket_rows[0].bucket, "alpha");
        let bad = dir.path().join("bad.json");
        std::fs::write(&bad, r#"[{"bucket": "x", "patterns": ["("]}]"#).unwrap();
        assert!(read_buckets(&bad).unwrap_err().contains("invalid regex"));
        std::fs::write(&bad, r#"{"nope": true}"#).unwrap();
        assert!(read_buckets(&bad).unwrap_err().contains("patterns"));
    }

    #[test]
    fn read_trace_reader_handles_plain_and_gzip_streams_and_reports_rank_skew_and_diff() {
        let dir = tempfile::tempdir().unwrap();
        let make_trace = |moe_us: u64, attn_us: u64| {
            json!({
                "traceEvents": [
                    {"name": "ProfilerStep#1", "cat": "user_annotation", "ph": "X", "ts": 0, "dur": 10000},
                    {"name": "ProfilerStep#2", "cat": "user_annotation", "ph": "X", "ts": 10000, "dur": 10000},
                    {"name": "fused_moe_kernel_fp8", "cat": "kernel", "ph": "X", "ts": 100, "dur": moe_us},
                    {"name": "flash_fwd_splitkv_kernel", "cat": "kernel", "ph": "X", "ts": 5000, "dur": attn_us}
                ]
            })
        };

        // Reader auto-detects both plain and gzip streams (the `-` stdin codepath).
        let raw_bytes = serde_json::to_vec(&make_trace(4000, 1000)).unwrap();
        let v_plain = read_trace_reader(std::io::Cursor::new(&raw_bytes), "<stdin>").unwrap();
        assert!(v_plain.get("traceEvents").is_some());
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(&raw_bytes).unwrap();
        let gz_bytes = gz.finish().unwrap();
        let v_gz = read_trace_reader(std::io::Cursor::new(&gz_bytes), "<stdin>").unwrap();
        assert_eq!(v_plain, v_gz);

        // Multi-rank reduction populates per_trace with TP straggler skew vs fastest rank.
        let r0 = dir.path().join("rank0.json");
        let r1 = dir.path().join("rank1.json");
        std::fs::write(&r0, serde_json::to_vec(&make_trace(4000, 1000)).unwrap()).unwrap();
        std::fs::write(&r1, serde_json::to_vec(&make_trace(6000, 1000)).unwrap()).unwrap();
        let base_report = reduce_files(&[r0.clone(), r1.clone()], &preset_rules("moe-sm80").unwrap(), None).unwrap();
        assert_eq!(base_report.per_trace.len(), 2);
        assert_eq!(base_report.per_trace[0].skew_vs_min_pct, Some(0.0));
        assert_eq!(base_report.per_trace[1].skew_vs_min_pct, Some(40.0));
        // Passing `--steps 2` on 2 rank traces must match auto-detected 2 steps/rank (4 total rank-steps), not 2x.
        let override_report = reduce_files(&[r0, r1], &preset_rules("moe-sm80").unwrap(), Some(2)).unwrap();
        assert_eq!(override_report.steps, base_report.steps);
        assert_eq!(override_report.step_ms, base_report.step_ms);
        let md = base_report.markdown();
        assert!(md.contains("### Per-Trace / Rank Skew") && md.contains("+40.0%"), "{md}");

        // Profile diff compares two saved profile-reduce/v1 JSON reports side by side.
        let base_path = dir.path().join("w16.json");
        let cand_trace = dir.path().join("cand.json");
        let cand_path = dir.path().join("w17.json");
        std::fs::write(&base_path, serde_json::to_vec_pretty(&base_report).unwrap()).unwrap();
        std::fs::write(&cand_trace, serde_json::to_vec(&make_trace(3000, 1000)).unwrap()).unwrap();
        let cand_report = reduce_files(&[cand_trace], &preset_rules("moe-sm80").unwrap(), None).unwrap();
        std::fs::write(&cand_path, serde_json::to_vec_pretty(&cand_report).unwrap()).unwrap();

        let b_in = read_report(&base_path).unwrap();
        let c_in = read_report(&cand_path).unwrap();
        let diff = diff_reports(&b_in, &c_in, "w16", "w17");
        assert_eq!(diff.unit, "ms/step");
        assert!(diff.delta_ms < 0.0, "{diff:?}");
        let dmd = diff.markdown();
        assert!(dmd.contains("### GPU Profile Diff: `w16` vs `w17`"), "{dmd}");
        assert!(dmd.contains("moe_gemm") && dmd.contains("fused_moe_kernel_fp8"), "{dmd}");
    }

    #[test]
    fn gpu_timeline_interval_union_idle_gap_dtoh_and_directory_input() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("traces");
        std::fs::create_dir_all(&sub).unwrap();
        // Two overlapping kernels [1000, 3000] and [2000, 4000] -> active union 3000 us,
        // then a 2000 us host-sync idle gap [4000, 6000], then a 500 us DtoH memcpy [6000, 6500],
        // then a 1500 us kernel [6500, 8000].
        // Total wall span = 8000 - 1000 = 7000 us (7.0 ms).
        // Active union = 3000 + 500 + 1500 = 5000 us (5.0 ms).
        // Idle gap = 2000 us (2.0 ms). GPU util = 5000/7000 = 71.429%.
        let trace = json!({
            "traceEvents": [
                {"name": "ProfilerStep#1", "cat": "user_annotation", "ph": "X", "ts": 1000, "dur": 7000},
                {"name": "nvfp4_grouped_gemm", "cat": "kernel", "ph": "X", "ts": 1000, "dur": 2000},
                {"name": "flash_mla_fwd_kernel", "cat": "kernel", "ph": "X", "ts": 2000, "dur": 2000},
                {"name": "Memcpy DtoH (Device -> Pinned)", "cat": "gpu_memcpy", "ph": "X", "ts": 6000, "dur": 500},
                {"name": "rms_norm_kernel", "cat": "kernel", "ph": "X", "ts": 6500, "dur": 1500}
            ]
        });
        std::fs::write(sub.join("rank0.json"), serde_json::to_vec(&trace).unwrap()).unwrap();

        // Directory passed directly as input expands recursively.
        let report = reduce_files(&[sub], &preset_rules("moe-sm120").unwrap(), None).unwrap();
        assert_eq!(report.traces, 1);
        assert_eq!(report.wall_span_ms, Some(7.0));
        assert_eq!(report.active_gpu_ms, Some(5.0));
        assert_eq!(report.idle_gap_ms, Some(2.0));
        assert_eq!(report.idle_gap_per_step_ms, Some(2.0));
        assert_eq!(report.gpu_util_pct, Some(71.429));
        assert_eq!(report.dtoh_syncs, 1);
        assert_eq!(report.dtoh_ms, 0.5);
        let md = report.markdown();
        assert!(md.contains("GPU timeline: wall 7.000 ms, active 5.000 ms (71.4% util), idle gap 2.000 ms"), "{md}");
        assert!(md.contains("DtoH syncs: 1 (0.500 ms)"), "{md}");
    }

    #[test]
    fn gpu_timeline_rebases_epoch_microsecond_timestamps_for_sub_quarter_us_kernels() {
        let dir = tempfile::tempdir().unwrap();
        let epoch_us = 1_770_000_000_000_000.0_f64;
        // 1000 non-overlapping 0.1 us kernels separated by 1.0 us; without rebasing, epoch_us + 0.1 == epoch_us!
        let mut events =
            vec![json!({"name": "ProfilerStep#1", "cat": "user_annotation", "ph": "X", "ts": epoch_us, "dur": 1000.0})];
        for i in 0..1000 {
            events.push(json!({
                "name": "tiny_elemwise_kernel",
                "cat": "kernel",
                "ph": "X",
                "ts": epoch_us + i as f64,
                "dur": 0.1
            }));
        }
        let path = dir.path().join("epoch.json");
        std::fs::write(&path, serde_json::to_vec(&json!({"traceEvents": events})).unwrap()).unwrap();
        let report = reduce_files(&[path], &preset_rules("moe-sm120").unwrap(), None).unwrap();
        let active = report.active_gpu_ms.expect("active gpu ms");
        assert!((active - 0.1).abs() < 0.005, "expected ~0.100 ms active time after rebasing, got {active}");
    }
}
