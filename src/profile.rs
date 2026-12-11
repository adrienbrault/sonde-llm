//! `sonde-llm profile reduce`: offline PyTorch Kineto / Chrome-trace reducer.
//!
//! Reads one or more `.json` or `.json.gz` Chrome-trace files, aggregates GPU kernel durations (per step when
//! `ProfilerStep` markers or `--steps` are present, else total), classifies kernels into standard generic buckets
//! using configurable regex rules, and renders a Markdown bucket table + top-15 kernels table. Its JSON output
//! (`sonde-llm/profile-reduce/v1`) carries top-level `step_ms`, `buckets`, and `top_kernels` so `--profile-hook` can
//! write it directly to `$SONDE_OUT_DIR/profile-summary.json`.

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::Path;

use flate2::read::GzDecoder;
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::bench::receipt::KernelStat;
use crate::http::round3;

pub const PROFILE_SCHEMA: &str = "sonde-llm/profile-reduce/v1";
const TOP_KERNELS: usize = 15;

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

struct CompiledRule {
    bucket: String,
    re: Regex,
}

fn compile_rules(specs: &[RuleSpec]) -> Result<Vec<CompiledRule>, String> {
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BucketRow {
    pub bucket: String,
    pub count: u64,
    pub total_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_step_ms: Option<f64>,
    pub share_pct: f64,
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
    /// Bucket -> per-step ms when `steps` is known, else total ms (compatible with `ProfileSummary`).
    pub buckets: BTreeMap<String, f64>,
    pub bucket_rows: Vec<BucketRow>,
    pub top_kernels: Vec<KernelStat>,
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
        out.push_str("| Bucket | Calls | Total ms | ms/step | Share |\n");
        out.push_str("|---|---:|---:|---:|---:|\n");
        for b in &self.bucket_rows {
            let ps = b.per_step_ms.map_or_else(|| "—".to_string(), |v| format!("{v:.3}"));
            out.push_str(&format!(
                "| {} | {} | {:.3} | {} | {:.1}% |\n",
                b.bucket, b.count, b.total_ms, ps, b.share_pct
            ));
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

fn read_trace_json(path: &Path) -> Result<Value, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let plain = if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        let mut dec = GzDecoder::new(&bytes[..]);
        let mut buf = Vec::new();
        dec.read_to_end(&mut buf).map_err(|e| format!("{}: invalid gzip: {e}", path.display()))?;
        buf
    } else {
        bytes
    };
    serde_json::from_slice(&plain).map_err(|e| format!("{}: invalid trace JSON: {e}", path.display()))
}

fn is_gpu_kernel(ev: &Value) -> bool {
    if ev.get("ph").and_then(Value::as_str) != Some("X") {
        return false;
    }
    let dur = ev.get("dur").and_then(Value::as_f64).unwrap_or(0.0);
    if !(dur.is_finite() && dur > 0.0) {
        return false;
    }
    let cat = ev.get("cat").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
    if cat.contains("kernel") || cat.contains("gpu_op") || cat.contains("nccl") || cat == "gpu" {
        return true;
    }
    // Fallback: events carrying a GPU device arg outside CPU/Python/annotation categories.
    let cpu = cat.contains("cpu") || cat.contains("python") || cat.contains("annotation") || cat.contains("runtime");
    !cpu && ev.pointer("/args/device").is_some()
}

fn is_step_marker(ev: &Value) -> bool {
    if ev.get("ph").and_then(Value::as_str) != Some("X") {
        return false;
    }
    let name = ev.get("name").and_then(Value::as_str).unwrap_or("");
    let cat = ev.get("cat").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
    name.starts_with("ProfilerStep") || (cat == "user_annotation" && name.starts_with("step"))
}

fn classify<'a>(rules: &'a [CompiledRule], name: &str) -> &'a str {
    rules.iter().find(|r| r.re.is_match(name)).map_or("Other", |r| r.bucket.as_str())
}

/// Reduce one or more Kineto / Chrome trace files (`.json` or `.json.gz`) into bucket and top-kernel summaries.
pub fn reduce_files(
    paths: &[std::path::PathBuf],
    rules: &[RuleSpec],
    steps_override: Option<u64>,
) -> Result<ProfileReport, String> {
    if paths.is_empty() {
        return Err("profile reduce needs at least one trace file".into());
    }
    let compiled = compile_rules(rules)?;
    let mut kernels: BTreeMap<(String, String), (u64, f64)> = BTreeMap::new();
    let mut detected_steps: u64 = 0;

    for path in paths {
        let v = read_trace_json(path)?;
        let events = v
            .get("traceEvents")
            .and_then(Value::as_array)
            .or_else(|| v.as_array())
            .ok_or_else(|| format!("{}: expected Chrome trace object with traceEvents array", path.display()))?;
        for ev in events {
            if is_step_marker(ev) {
                detected_steps += 1;
                continue;
            }
            if !is_gpu_kernel(ev) {
                continue;
            }
            let Some(name) = ev.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                continue;
            };
            let dur_ms = ev.get("dur").and_then(Value::as_f64).unwrap_or(0.0) / 1000.0;
            let bucket = classify(&compiled, name).to_string();
            let e = kernels.entry((name.to_string(), bucket)).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += dur_ms;
        }
    }

    let steps = steps_override.or_else(|| (detected_steps > 0).then_some(detected_steps));
    let total_gpu_ms: f64 = kernels.values().map(|(_, ms)| *ms).sum();
    let step_ms = steps.filter(|&s| s > 0).map(|s| round3(total_gpu_ms / s as f64));

    let mut by_bucket: BTreeMap<String, (u64, f64)> = BTreeMap::new();
    for ((_, bucket), (count, ms)) in &kernels {
        let e = by_bucket.entry(bucket.clone()).or_insert((0, 0.0));
        e.0 += *count;
        e.1 += *ms;
    }

    let mut bucket_rows: Vec<BucketRow> = by_bucket
        .into_iter()
        .map(|(bucket, (count, ms))| BucketRow {
            bucket,
            count,
            total_ms: round3(ms),
            per_step_ms: steps.filter(|&s| s > 0).map(|s| round3(ms / s as f64)),
            share_pct: if total_gpu_ms > 0.0 { round3(ms * 100.0 / total_gpu_ms) } else { 0.0 },
        })
        .collect();
    bucket_rows.sort_by(|a, b| b.total_ms.total_cmp(&a.total_ms).then_with(|| a.bucket.cmp(&b.bucket)));

    let buckets: BTreeMap<String, f64> =
        bucket_rows.iter().map(|b| (b.bucket.clone(), b.per_step_ms.unwrap_or(b.total_ms))).collect();

    let mut top_kernels: Vec<KernelStat> = kernels
        .into_iter()
        .map(|((name, bucket), (count, ms))| KernelStat {
            name,
            bucket,
            count,
            total_ms: round3(ms),
            per_step_ms: steps.filter(|&s| s > 0).map(|s| round3(ms / s as f64)),
            share_pct: Some(if total_gpu_ms > 0.0 { round3(ms * 100.0 / total_gpu_ms) } else { 0.0 }),
        })
        .collect();
    top_kernels.sort_by(|a, b| b.total_ms.total_cmp(&a.total_ms).then_with(|| a.name.cmp(&b.name)));
    top_kernels.truncate(TOP_KERNELS);

    Ok(ProfileReport {
        schema: PROFILE_SCHEMA.into(),
        traces: paths.len(),
        steps,
        total_gpu_ms: round3(total_gpu_ms),
        step_ms,
        buckets,
        bucket_rows,
        top_kernels,
    })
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
}
