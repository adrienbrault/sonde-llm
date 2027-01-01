//! `sonde-llm numerics`: deterministic multi-stream decode-path KL numerics gate.
//!
//! Captures greedy (`temperature = 0`, `ignore_eos = true`) multi-stream decode trajectories with top-k logprobs
//! against an OpenAI-compatible server, saves a compact JSON reference (`--save-ref`), and/or compares against one
//! or more baseline references (`--ref A1.json --ref A2.json`) along each stream's common prefix (up to and
//! including the first token fork).
//!
//! Computes exact forward KL(P_ref || P_cand) in nats (mean, p95, max), top-1 agreement %, mean |delta logprob|,
//! identical stream count, and median first-fork token, then emits an automatic `WITHIN_FLOOR` / `SHIFT` verdict.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use futures_util::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::http::{Client, Deadline, round3};
use crate::workload::code_text;

pub const NUMERICS_SCHEMA: &str = "sonde-llm/numerics/v1";
pub const VERDICT_SCHEMA: &str = "sonde-llm/numerics-verdict/v1";

pub const DEFAULT_STREAMS: usize = 16;
pub const DEFAULT_BATCH_SIZE: usize = 4;
pub const DEFAULT_PRIME_CONCURRENCY: usize = 2;
pub const DEFAULT_DEPTH_TOKENS: usize = 128_000;
pub const DEFAULT_GEN_TOKENS: usize = 512;
pub const DEFAULT_TOP_LOGPROBS: u32 = 20;
pub const DEFAULT_SEED: &str = "numerics-v1";

/// Default daily floor thresholds (16-stream 128K decode-KL gate) used when only one `--ref` is provided
/// or when all baseline reference pairs are token-identical.
pub const DEFAULT_MAX_MEAN_KL: f64 = 0.00637;
pub const DEFAULT_MIN_TOP1_PCT: f64 = 97.98;
pub const DEFAULT_MIN_MEDIAN_FORK: f64 = 18.5;

const CHARS_PER_TOKEN: f64 = 4.07;

const QUESTIONS: &[&str] = &[
    "Explain how a ring all-reduce overlaps communication and computation across four GPUs.",
    "Describe the trade-offs between paged KV caches and contiguous KV caches under variable batch sizes.",
    "Summarize why speculative decoding acceptance drops at higher batch concurrency.",
    "Write a concise technical explanation of CUDA graph capture constraints for dynamic shapes.",
    "Compare FP8 E4M3 and E5M2 dynamic range and precision for transformer activations.",
    "Explain why prefix caching requires deterministic prompt serialization and cache salts.",
    "Describe how tensor parallelism splits attention heads and MLP projections across ranks.",
    "Outline the steps needed to diagnose a sudden decode throughput cliff at long context lengths.",
    "Explain the difference between teacher-forced prompt KL and autoregressive decode KL.",
    "Describe how radix trees or block hashing identify reusable KV cache blocks.",
    "Explain why greedy decoding can still diverge across runs on GPU floating-point reductions.",
    "Summarize the memory bandwidth bottlenecks of low-batch transformer decode steps.",
    "Describe how fused MoE kernels group tokens by expert to improve GPU utilization.",
    "Explain the role of RMSNorm and rotary positional embeddings in modern decoder layers.",
    "Compare continuous batching with static batching for mixed prefill and decode workloads.",
    "Explain how chunked prefill reduces inter-token latency stalls for concurrent decode streams.",
    "Describe how quantization group size affects both memory footprint and numerical drift.",
    "Explain why warp-level reductions are sensitive to block scheduling order.",
    "Outline how a scheduler balances speculative draft length against verification step cost.",
    "Describe how KV cache eviction policies interact with multi-turn agentic sessions.",
    "Explain the difference between forward KL divergence and Jensen-Shannon divergence.",
    "Describe what causes PCIe Gen3 x16 all-reduce latency to scale with payload size.",
    "Explain how top-k token selection behaves near probability ties during greedy decoding.",
    "Summarize how asynchronous host-to-device transfers hide metadata overhead in serving loops.",
    "Describe how flash attention tiles Q, K, and V blocks in SRAM to avoid HBM round-trips.",
    "Explain why small-batch GEMMs are memory-bound while large-batch GEMMs are compute-bound.",
    "Describe the invariants required for safe lock-free ring buffers in low-latency systems.",
    "Explain how profiler step markers isolate steady-state decode kernels from warmup overhead.",
    "Compare row-sharded and head-sharded attention indexing strategies at 128K context.",
    "Describe how temperature-zero sampling selects tokens and why tie-breaking matters.",
    "Explain how NVLink and PCIe peer-to-peer transfers differ for collective operations.",
    "Summarize the verification steps needed before promoting a quantized serving checkpoint.",
];

/// A token identifier: numeric token ID when the server supports `return_tokens_as_token_ids`,
/// falling back to the raw token string otherwise.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Token {
    Id(i64),
    Text(String),
}

impl Token {
    pub fn parse(raw: &str) -> Self {
        if let Some(rest) = raw.strip_prefix("token_id:")
            && let Ok(id) = rest.trim().parse::<i64>()
        {
            return Token::Id(id);
        }
        Token::Text(raw.to_string())
    }
}

/// One `(token, logprob)` entry in a position's top-k distribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopEntry(pub Token, pub f64);

/// One captured decode stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamRecord {
    pub i: usize,
    pub prompt_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached: Option<u64>,
    pub ids: Vec<Token>,
    pub top: Vec<Vec<TopEntry>>,
}

/// One decode batch's wall-clock timing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchMeta {
    pub streams: Vec<usize>,
    pub decode_wall_s: f64,
}

/// Compact JSON capture record (`sonde-llm/numerics/v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptureRecord {
    #[serde(default = "default_schema")]
    pub schema: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub depth_tokens: usize,
    pub max_tokens: usize,
    pub top: u32,
    #[serde(default)]
    pub seed: String,
    #[serde(default)]
    pub prime_s: f64,
    #[serde(default)]
    pub batch: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub batches: Vec<BatchMeta>,
    #[serde(default)]
    pub at: String,
    pub streams: Vec<StreamRecord>,
}

fn default_schema() -> String {
    NUMERICS_SCHEMA.to_string()
}

/// Capture options for live execution against `--base-url`.
#[derive(Debug, Clone)]
pub struct CaptureOpts {
    pub base_url: String,
    pub model: Option<String>,
    pub api_key_env: Option<String>,
    pub label: String,
    pub streams: usize,
    pub batch_size: usize,
    pub prime_concurrency: usize,
    pub depth_tokens: usize,
    pub gen_tokens: usize,
    pub top_logprobs: u32,
    pub seed: String,
    pub budget_s: f64,
    /// POST `/reset_prefix_cache` on the server root before priming.
    pub reset_prefix_cache: bool,
}

/// KL and top-1 summary over a subset of positions (`pos 0` prefill parity vs `pos 1..N` decode rollout).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PositionSlice {
    pub positions: usize,
    pub mean_kl: f64,
    pub p95_kl: f64,
    pub max_kl: f64,
    pub top1: f64,
    pub top1_pct: f64,
    pub top1_matches: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_abs_dlogprob: Option<f64>,
}

/// Pairwise comparison metrics between a reference capture and a candidate capture.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairComparison {
    pub r#ref: String,
    pub cand: String,
    pub positions: usize,
    pub mean_kl: f64,
    pub p95_kl: f64,
    pub max_kl: f64,
    pub top1: f64,
    pub top1_pct: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_abs_dlogprob: Option<f64>,
    pub identical_streams: usize,
    pub streams: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_fork: Option<f64>,
    pub effective_fork: f64,
    pub forks: Vec<Option<usize>>,
    /// Position 0 only (pure prefill logit parity across streams before any decode step).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_pos0: Option<PositionSlice>,
    /// Positions 1..N up to and including each stream's first fork (autoregressive decode rollout).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_pos1_plus: Option<PositionSlice>,
}

/// Floor thresholds applied to candidate pairs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerdictBounds {
    pub max_mean_kl: f64,
    pub min_top1_pct: f64,
    pub min_median_fork: f64,
    pub source: String,
}

/// Optional explicit threshold overrides from CLI flags.
#[derive(Debug, Clone, Default)]
pub struct BoundsOverride {
    pub max_mean_kl: Option<f64>,
    pub min_top1_pct: Option<f64>,
    pub min_median_fork: Option<f64>,
}

impl BoundsOverride {
    pub fn validate(&self) -> Result<(), String> {
        if let Some(v) = self.max_mean_kl
            && (!v.is_finite() || v < 0.0)
        {
            return Err(format!("max_mean_kl must be finite and >= 0 (got {v})"));
        }
        if let Some(v) = self.min_top1_pct
            && (!v.is_finite() || !(0.0..=100.0).contains(&v))
        {
            return Err(format!("min_top1_pct must be finite and in [0, 100] (got {v})"));
        }
        if let Some(v) = self.min_median_fork
            && (!v.is_finite() || v < 0.0)
        {
            return Err(format!("min_median_fork must be finite and >= 0 (got {v})"));
        }
        Ok(())
    }
}

/// Resolved live capture shape (explicit overrides -> `refs[0]` -> compiled defaults).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptureShape {
    pub streams: usize,
    pub batch_size: usize,
    pub depth_tokens: usize,
    pub gen_tokens: usize,
    pub top_logprobs: u32,
    pub seed: String,
}

/// Verify multiple baseline `--ref` records share compatible stream count, depth, and seed before live capture.
pub fn validate_refs_compatible(refs: &[CaptureRecord]) -> Result<(), String> {
    let Some(first) = refs.first() else {
        return Ok(());
    };
    if first.streams.is_empty() {
        return Err(format!("reference {:?} contains 0 streams", first.label));
    }
    for other in &refs[1..] {
        if other.streams.len() != first.streams.len() {
            return Err(format!(
                "incompatible --ref records: {:?} has {} streams, {:?} has {}",
                first.label,
                first.streams.len(),
                other.label,
                other.streams.len()
            ));
        }
        if first.depth_tokens > 0 && other.depth_tokens > 0 && other.depth_tokens != first.depth_tokens {
            return Err(format!(
                "incompatible --ref records: {:?} has depth_tokens={}, {:?} has {}",
                first.label, first.depth_tokens, other.label, other.depth_tokens
            ));
        }
        if !first.seed.is_empty() && !other.seed.is_empty() && other.seed != first.seed {
            return Err(format!(
                "incompatible --ref records: {:?} has seed {:?}, {:?} has {:?}",
                first.label, first.seed, other.label, other.seed
            ));
        }
    }
    Ok(())
}

/// Resolve live capture shape by falling back from explicit CLI overrides -> `refs[0]` -> compiled defaults.
pub fn resolve_capture_shape(
    refs: &[CaptureRecord],
    streams: Option<usize>,
    batch_size: Option<usize>,
    depth_tokens: Option<usize>,
    gen_tokens: Option<usize>,
    top_logprobs: Option<u32>,
    seed: Option<String>,
) -> CaptureShape {
    let r = refs.first();
    let streams = streams.unwrap_or_else(|| r.map(|x| x.streams.len()).filter(|&n| n > 0).unwrap_or(DEFAULT_STREAMS));
    let batch_size = batch_size.unwrap_or_else(|| r.map(|x| x.batch).filter(|&n| n > 0).unwrap_or(DEFAULT_BATCH_SIZE));
    let depth_tokens =
        depth_tokens.unwrap_or_else(|| r.map(|x| x.depth_tokens).filter(|&n| n > 0).unwrap_or(DEFAULT_DEPTH_TOKENS));
    let gen_tokens =
        gen_tokens.unwrap_or_else(|| r.map(|x| x.max_tokens).filter(|&n| n > 0).unwrap_or(DEFAULT_GEN_TOKENS));
    let top_logprobs =
        top_logprobs.unwrap_or_else(|| r.map(|x| x.top).filter(|&n| n > 0).unwrap_or(DEFAULT_TOP_LOGPROBS));
    let seed = seed
        .unwrap_or_else(|| r.map(|x| x.seed.as_str()).filter(|s| !s.is_empty()).unwrap_or(DEFAULT_SEED).to_string());
    CaptureShape { streams, batch_size, depth_tokens, gen_tokens, top_logprobs, seed }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Verdict {
    WithinFloor,
    Shift,
}

impl Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Verdict::WithinFloor => "WITHIN_FLOOR",
            Verdict::Shift => "SHIFT",
        }
    }
}

/// Full comparison and verdict report (`sonde-llm/numerics-verdict/v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerdictReport {
    pub schema: String,
    pub verdict: Verdict,
    pub bounds: VerdictBounds,
    pub floor_pairs: Vec<PairComparison>,
    pub candidate_pairs: Vec<PairComparison>,
}

/// Build deterministic synthetic code prompts of ~`depth_tokens` tokens for `streams` slots.
pub fn build_prompts(streams: usize, depth_tokens: usize, seed: &str) -> Vec<String> {
    let target_chars = ((depth_tokens as f64) * CHARS_PER_TOKEN).round() as usize;
    let prefix = if target_chars == 0 {
        String::new()
    } else {
        // Generate a reusable deterministic code block (~12K chars) and repeat with part markers
        // so building 128K-token prompts stays fast (<20 ms) while remaining 100% deterministic.
        let chunk = code_text(220, &format!("{seed}:corpus"));
        let mut body = String::with_capacity(target_chars + 128);
        let mut part = 0usize;
        while body.len() < target_chars {
            body.push_str(&format!("\n# ---- part {part} ----\n"));
            body.push_str(&chunk);
            part += 1;
        }
        // Truncate safely on a UTF-8 char boundary.
        let mut end = target_chars.min(body.len());
        while end > 0 && !body.is_char_boundary(end) {
            end -= 1;
        }
        format!("Repository source snapshot.\n{}", &body[..end])
    };

    (0..streams)
        .map(|i| {
            let q = QUESTIONS[i % QUESTIONS.len()];
            if prefix.is_empty() {
                format!("[slot {i}] {q}")
            } else {
                format!("{prefix}\n\n[slot {i}] Answer without referring to the code above.\n{q}")
            }
        })
        .collect()
}

/// Deterministic per-slot cache salt (SHA-256 hex digest of seed, depth, and slot index).
pub fn cache_salt(seed: &str, depth_tokens: usize, slot: usize) -> String {
    let input = format!("{seed}:L{depth_tokens}:{slot}");
    hex::encode(Sha256::digest(input.as_bytes()))
}

/// Forward KL(P_ref || P_cand) in nats over `ref_top` plus one bucket for the remaining probability mass.
///
/// Both sides are normalized onto the same `(ref_top + tail)` simplex: a reference token missing from `cand_top`
/// receives `max(min(q_kth, q_rest / (|missing| + 1)), 1e-12)`, and `cand`'s tail bucket gets `1 - sum(q over ref_top)`
/// (preserving mass placed on `cand`-only top-k tokens so the partition sums to 1).
pub fn position_kl(ref_top: &[TopEntry], cand_top: &[TopEntry]) -> f64 {
    if ref_top.is_empty() || cand_top.is_empty() {
        return 0.0;
    }
    // Merge duplicate keys (e.g. distinct BPE IDs decoding to identical text) before normalizing, matching kl::distribution.
    let mut p_map: HashMap<&Token, f64> = HashMap::with_capacity(ref_top.len());
    let mut p_sum = 0.0;
    for TopEntry(tok, lp) in ref_top {
        if !lp.is_finite() || *lp > 1e-6 {
            continue;
        }
        let prob = lp.exp();
        if !prob.is_finite() {
            continue;
        }
        *p_map.entry(tok).or_insert(0.0) += prob;
        p_sum += prob;
    }
    if p_map.is_empty() {
        return 0.0;
    }
    let p_scale = if p_sum > 1.0 { 1.0 / p_sum } else { 1.0 };

    let mut q: HashMap<&Token, f64> = HashMap::with_capacity(cand_top.len());
    let mut q_raw_sum = 0.0;
    for TopEntry(tok, lp) in cand_top {
        if !lp.is_finite() || *lp > 1e-6 {
            continue;
        }
        let prob = lp.exp();
        if !prob.is_finite() {
            continue;
        }
        *q.entry(tok).or_insert(0.0) += prob;
        q_raw_sum += prob;
    }
    let q_scale = if q_raw_sum > 1.0 { 1.0 / q_raw_sum } else { 1.0 };
    let q_kth = q.values().copied().fold(f64::INFINITY, f64::min);
    let q_kth = if q_kth.is_finite() { q_kth * q_scale } else { 1e-12 };

    let q_rest = (1.0 - (q_raw_sum * q_scale).min(1.0)).max(0.0);
    let missing_count = p_map.keys().filter(|tok| !q.contains_key(*tok)).count();
    let share = q_rest / (missing_count as f64 + 1.0);
    let missing_prob = q_kth.min(share).max(1e-12);

    let mut kl = 0.0;
    let mut covered = 0.0;
    for (tok, pt_raw) in &p_map {
        let pt = pt_raw * p_scale;
        let qt = match q.get(tok) {
            Some(&v) => (v * q_scale).max(1e-12),
            None => missing_prob,
        };
        covered += qt;
        if pt > 0.0 {
            kl += pt * (pt / qt).ln();
        }
    }

    let p_rest = (1.0 - p_sum * p_scale).max(0.0);
    let q_left = (1.0 - covered).max(1e-12);
    if p_rest > 1e-9 {
        kl += p_rest * (p_rest / q_left).ln();
    }
    kl.max(0.0)
}

fn argmax_token(top: &[TopEntry]) -> Option<&Token> {
    top.iter().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)).map(|e| &e.0)
}

fn build_slice(kls: &[f64], top1_matches: usize, dlps: &[f64]) -> Option<PositionSlice> {
    if kls.is_empty() {
        return None;
    }
    let positions = kls.len();
    let mean_kl = crate::stats::mean(kls).unwrap_or(0.0);
    let p95_kl = crate::stats::percentile(kls, 0.95).unwrap_or(0.0);
    let max_kl = kls.iter().copied().fold(0.0_f64, f64::max);
    let top1 = top1_matches as f64 / positions as f64;
    Some(PositionSlice {
        positions,
        mean_kl,
        p95_kl,
        max_kl,
        top1,
        top1_pct: top1 * 100.0,
        top1_matches,
        mean_abs_dlogprob: crate::stats::mean(dlps),
    })
}

/// Compare two capture records stream by stream along their common prefix (up to and including each stream's first fork).
pub fn compare(ref_rec: &CaptureRecord, cand_rec: &CaptureRecord) -> Result<PairComparison, String> {
    if ref_rec.streams.len() != cand_rec.streams.len() {
        return Err(format!(
            "stream count mismatch ({} has {}, {} has {})",
            ref_rec.label,
            ref_rec.streams.len(),
            cand_rec.label,
            cand_rec.streams.len()
        ));
    }
    if ref_rec.streams.is_empty() {
        return Err("records contain zero streams".into());
    }
    if ref_rec.top == 0 || cand_rec.top == 0 {
        return Err(format!(
            "top_logprobs must be >= 1 ({} has top={}, {} has top={})",
            ref_rec.label, ref_rec.top, cand_rec.label, cand_rec.top
        ));
    }
    if !ref_rec.seed.is_empty() && !cand_rec.seed.is_empty() && ref_rec.seed != cand_rec.seed {
        return Err(format!(
            "seed mismatch ({:?} in {} vs {:?} in {})",
            ref_rec.seed, ref_rec.label, cand_rec.seed, cand_rec.label
        ));
    }
    if ref_rec.depth_tokens > 0 && cand_rec.depth_tokens > 0 && ref_rec.depth_tokens != cand_rec.depth_tokens {
        return Err(format!(
            "depth_tokens mismatch ({} in {} vs {} in {})",
            ref_rec.depth_tokens, ref_rec.label, cand_rec.depth_tokens, cand_rec.label
        ));
    }

    let mut kls = Vec::new();
    let mut top1_matches = 0usize;
    let mut dlps = Vec::new();
    let mut pos0_kls = Vec::with_capacity(ref_rec.streams.len());
    let mut pos0_top1 = 0usize;
    let mut pos0_dlps = Vec::with_capacity(ref_rec.streams.len());
    let mut pos1_kls = Vec::new();
    let mut pos1_top1 = 0usize;
    let mut pos1_dlps = Vec::new();
    let mut forks = Vec::with_capacity(ref_rec.streams.len());

    for (rs, cs) in ref_rec.streams.iter().zip(cand_rec.streams.iter()) {
        if rs.i != cs.i {
            return Err(format!("stream index mismatch ({} vs {})", rs.i, cs.i));
        }
        if rs.prompt_tokens != cs.prompt_tokens {
            return Err(format!(
                "stream {}: prompt_tokens differ ({} vs {})",
                rs.i, rs.prompt_tokens, cs.prompt_tokens
            ));
        }
        if rs.ids.is_empty() || rs.ids.len() != rs.top.len() {
            return Err(format!(
                "stream {}: reference record is incomplete (ids={}, top={})",
                rs.i,
                rs.ids.len(),
                rs.top.len()
            ));
        }
        if cs.ids.len() != rs.ids.len() || cs.top.len() != rs.ids.len() {
            return Err(format!(
                "stream {}: candidate token count ({} ids, {} top) does not match reference ({})",
                rs.i,
                cs.ids.len(),
                cs.top.len(),
                rs.ids.len()
            ));
        }
        let len = rs.ids.len();
        let mut fork = None;
        for j in 0..len {
            let r_top = &rs.top[j];
            let c_top = &cs.top[j];
            if r_top.is_empty() || c_top.is_empty() {
                return Err(format!(
                    "stream {} pos {j}: empty top_logprobs (ref={}, cand={})",
                    rs.i,
                    r_top.len(),
                    c_top.len()
                ));
            }
            if r_top.iter().any(|e| !e.1.is_finite() || e.1 > 1e-6) {
                return Err(format!(
                    "stream {} pos {j}: reference top_logprobs contains non-finite or positive logprob",
                    rs.i
                ));
            }
            if c_top.iter().any(|e| !e.1.is_finite() || e.1 > 1e-6) {
                return Err(format!(
                    "stream {} pos {j}: candidate top_logprobs contains non-finite or positive logprob",
                    rs.i
                ));
            }
            let kl = position_kl(r_top, c_top);
            let matched = argmax_token(r_top) == argmax_token(c_top);
            let chosen = &rs.ids[j];
            let dlp = match (r_top.iter().find(|e| &e.0 == chosen), c_top.iter().find(|e| &e.0 == chosen)) {
                (Some(r_entry), Some(c_entry)) => Some((r_entry.1 - c_entry.1).abs()),
                _ => None,
            };

            kls.push(kl);
            if matched {
                top1_matches += 1;
            }
            if let Some(d) = dlp {
                dlps.push(d);
            }

            if j == 0 {
                pos0_kls.push(kl);
                if matched {
                    pos0_top1 += 1;
                }
                if let Some(d) = dlp {
                    pos0_dlps.push(d);
                }
            } else {
                pos1_kls.push(kl);
                if matched {
                    pos1_top1 += 1;
                }
                if let Some(d) = dlp {
                    pos1_dlps.push(d);
                }
            }

            if rs.ids[j] != cs.ids[j] {
                fork = Some(j);
                break;
            }
        }
        forks.push(fork);
    }

    if kls.is_empty() {
        return Err("no comparable token positions found".into());
    }

    let positions = kls.len();
    let mean_kl = crate::stats::mean(&kls).unwrap_or(0.0);
    let p95_kl = crate::stats::percentile(&kls, 0.95).unwrap_or(0.0);
    let max_kl = kls.iter().copied().fold(0.0_f64, f64::max);
    let top1 = top1_matches as f64 / positions as f64;
    let top1_pct = top1 * 100.0;
    let mean_abs_dlogprob = crate::stats::mean(&dlps);
    let identical_streams = forks.iter().filter(|f| f.is_none()).count();
    let fallback_len = ref_rec.max_tokens.max(1) as f64;
    // Right-censor non-forking streams at `max_tokens` so 15/16 identical streams + 1 early fork does not collapse
    // `effective_fork` to that single outlier's fork index.
    let censored_forks: Vec<f64> = forks.iter().map(|f| f.map_or(fallback_len, |v| v as f64)).collect();
    let median_fork = (identical_streams < forks.len()).then(|| crate::stats::median(&censored_forks)).flatten();
    let effective_fork = crate::stats::median(&censored_forks).unwrap_or(fallback_len);

    Ok(PairComparison {
        r#ref: ref_rec.label.clone(),
        cand: cand_rec.label.clone(),
        positions,
        mean_kl,
        p95_kl,
        max_kl,
        top1,
        top1_pct,
        mean_abs_dlogprob,
        identical_streams,
        streams: forks.len(),
        median_fork,
        effective_fork,
        forks,
        prefill_pos0: build_slice(&pos0_kls, pos0_top1, &pos0_dlps),
        decode_pos1_plus: build_slice(&pos1_kls, pos1_top1, &pos1_dlps),
    })
}

/// Compute active verdict bounds and baseline floor pairs upfront (offline, before live capture).
pub fn resolve_bounds(
    refs: &[CaptureRecord],
    overrides: &BoundsOverride,
) -> Result<(VerdictBounds, Vec<PairComparison>), String> {
    if refs.is_empty() {
        return Err("at least one --ref is required to compute a verdict".into());
    }
    let mut floor_pairs = Vec::new();
    for i in 0..refs.len() {
        for j in (i + 1)..refs.len() {
            floor_pairs.push(compare(&refs[i], &refs[j])?);
        }
    }
    let all_floor_identical = !floor_pairs.is_empty() && floor_pairs.iter().all(|p| p.identical_streams == p.streams);
    let (mut max_mean_kl, mut min_top1_pct, mut min_median_fork, mut source) =
        if !floor_pairs.is_empty() && !all_floor_identical {
            let worst_kl = floor_pairs.iter().map(|p| p.mean_kl).fold(0.0_f64, f64::max);
            let worst_top1 = floor_pairs.iter().map(|p| p.top1).fold(1.0_f64, f64::min);
            let worst_fork = floor_pairs.iter().map(|p| p.effective_fork).fold(f64::INFINITY, f64::min);
            (1.5 * worst_kl, (worst_top1 - 0.01).max(0.0) * 100.0, 0.5 * worst_fork, "empirical_floor".to_string())
        } else {
            let src = if floor_pairs.is_empty() { "default_floor" } else { "default_floor_identical_refs" };
            (DEFAULT_MAX_MEAN_KL, DEFAULT_MIN_TOP1_PCT, DEFAULT_MIN_MEDIAN_FORK, src.to_string())
        };
    let mut overridden = false;
    if let Some(v) = overrides.max_mean_kl {
        max_mean_kl = v;
        overridden = true;
    }
    if let Some(v) = overrides.min_top1_pct {
        min_top1_pct = v;
        overridden = true;
    }
    if let Some(v) = overrides.min_median_fork {
        min_median_fork = v;
        overridden = true;
    }
    if overridden {
        source.push_str("+override");
    }
    Ok((VerdictBounds { max_mean_kl, min_top1_pct, min_median_fork, source }, floor_pairs))
}

/// Evaluate a candidate against one or more baseline references and produce a `WITHIN_FLOOR` / `SHIFT` verdict.
pub fn evaluate(
    refs: &[CaptureRecord],
    cand: &CaptureRecord,
    overrides: &BoundsOverride,
) -> Result<VerdictReport, String> {
    let (bounds, floor_pairs) = resolve_bounds(refs, overrides)?;
    let mut candidate_pairs = Vec::with_capacity(refs.len());
    for r in refs {
        candidate_pairs.push(compare(r, cand)?);
    }

    let ok = candidate_pairs.iter().all(|c| {
        let fork_ok = c.median_fork.is_none() || c.effective_fork >= bounds.min_median_fork;
        // Allow integer flip ceiling on finite common-prefix counts so e.g. 10/470 flips (97.87% vs 97.98%, where
        // 470 * 0.0202 = 9.494) does not trigger a sub-1-token discretization false SHIFT.
        let matches = (c.top1 * c.positions as f64).round() as usize;
        let flips = c.positions.saturating_sub(matches);
        let max_allowed_flips = ((1.0 - bounds.min_top1_pct / 100.0).max(0.0) * c.positions as f64).ceil() as usize;
        let top1_ok = c.top1_pct >= bounds.min_top1_pct || flips <= max_allowed_flips;
        c.mean_kl <= bounds.max_mean_kl && top1_ok && fork_ok
    });

    Ok(VerdictReport {
        schema: VERDICT_SCHEMA.into(),
        verdict: if ok { Verdict::WithinFloor } else { Verdict::Shift },
        bounds,
        floor_pairs,
        candidate_pairs,
    })
}

fn fmt_fork(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 { format!("{}", v.round() as i64) } else { format!("{v:.1}") }
}

impl PairComparison {
    pub fn format_line(&self) -> String {
        let dlp = self.mean_abs_dlogprob.map(|v| format!("{v:.5}")).unwrap_or_else(|| "n/a".into());
        let fork = self.median_fork.map(fmt_fork).unwrap_or_else(|| "none".into());
        format!(
            "NUMERICS {} -> {}: {} positions, mean KL {:.6}, p95 {:.6}, max {:.4} nats, top-1 {:.2} %, |dlogprob| {}, identical {}/{}, median fork {}",
            self.r#ref,
            self.cand,
            self.positions,
            self.mean_kl,
            self.p95_kl,
            self.max_kl,
            self.top1_pct,
            dlp,
            self.identical_streams,
            self.streams,
            fork
        )
    }
    pub fn format_pos_split(&self) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(p0) = &self.prefill_pos0 {
            parts.push(format!(
                "pos0 (prefill): mean KL {:.6}, max {:.4}, top-1 {}/{} ({:.2} %)",
                p0.mean_kl, p0.max_kl, p0.top1_matches, p0.positions, p0.top1_pct
            ));
        }
        if let Some(d1) = &self.decode_pos1_plus {
            parts.push(format!(
                "pos1+ (decode): {} pos, mean KL {:.6}, max {:.4}, top-1 {}/{} ({:.2} %)",
                d1.positions, d1.mean_kl, d1.max_kl, d1.top1_matches, d1.positions, d1.top1_pct
            ));
        }
        (!parts.is_empty()).then(|| parts.join("; "))
    }
}

impl VerdictReport {
    pub fn format_summary(&self) -> String {
        let mut lines = Vec::new();
        for p in &self.floor_pairs {
            lines.push(format!("[floor] {}", p.format_line()));
            if let Some(split) = p.format_pos_split() {
                lines.push(format!("        {split}"));
            }
        }
        for p in &self.candidate_pairs {
            lines.push(format!("[cand]  {}", p.format_line()));
            if let Some(split) = p.format_pos_split() {
                lines.push(format!("        {split}"));
            }
        }
        let cand_brief: Vec<String> = self
            .candidate_pairs
            .iter()
            .map(|c| {
                format!(
                    "{}->{} KL {:.6} max {:.4} top-1 {:.2}% fork {}",
                    c.r#ref,
                    c.cand,
                    c.mean_kl,
                    c.max_kl,
                    c.top1_pct,
                    fmt_fork(c.effective_fork)
                )
            })
            .collect();
        lines.push(format!(
            "NUMERICS_VERDICT {}: bounds ({}) mean KL <= {:.6}, top-1 >= {:.2} %, median fork >= {}; {}",
            self.verdict.as_str(),
            self.bounds.source,
            self.bounds.max_mean_kl,
            self.bounds.min_top1_pct,
            fmt_fork(self.bounds.min_median_fork),
            cand_brief.join("; ")
        ));
        lines.join("\n") + "\n"
    }
}

fn parse_stream_reply(i: usize, gen_tokens: usize, resp: &Value) -> Result<StreamRecord, String> {
    let prompt_tokens = resp
        .pointer("/usage/prompt_tokens")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("stream {i}: missing usage.prompt_tokens"))?;
    let cached = resp.pointer("/usage/prompt_tokens_details/cached_tokens").and_then(Value::as_u64);
    let content = resp
        .pointer("/choices/0/logprobs/content")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("stream {i}: missing choices[0].logprobs.content"))?;
    if content.len() != gen_tokens {
        return Err(format!("stream {i}: got {} of {gen_tokens} positions", content.len()));
    }

    let mut ids = Vec::with_capacity(content.len());
    let mut top = Vec::with_capacity(content.len());
    for (pos, entry) in content.iter().enumerate() {
        let tok_raw =
            entry.get("token").and_then(Value::as_str).ok_or_else(|| format!("stream {i} pos {pos}: missing token"))?;
        ids.push(Token::parse(tok_raw));

        let top_arr = entry
            .get("top_logprobs")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("stream {i} pos {pos}: missing top_logprobs"))?;
        let mut entries = Vec::with_capacity(top_arr.len());
        for t in top_arr {
            let t_raw = t
                .get("token")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("stream {i} pos {pos}: missing top_logprobs[].token"))?;
            let lp = t
                .get("logprob")
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("stream {i} pos {pos}: missing top_logprobs[].logprob"))?;
            if !lp.is_finite() || lp > 1e-6 {
                return Err(format!("stream {i} pos {pos}: invalid logprob {lp} (expected finite <= 0)"));
            }
            entries.push(TopEntry(Token::parse(t_raw), lp));
        }
        if entries.is_empty() {
            return Err(format!("stream {i} pos {pos}: empty top_logprobs"));
        }
        top.push(entries);
    }

    Ok(StreamRecord { i, prompt_tokens, cached, ids, top })
}

fn chat_request_body(
    model: &str,
    prompt: &str,
    request_id: &str,
    salt: &str,
    max_tokens: usize,
    top_logprobs: Option<u32>,
) -> Value {
    let mut body = json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "request_id": request_id,
        "cache_salt": salt,
        "temperature": 0,
        "seed": 7,
        "ignore_eos": true,
        "max_tokens": max_tokens,
    });
    if let Some(k) = top_logprobs {
        let obj = body.as_object_mut().expect("object");
        obj.insert("logprobs".into(), Value::Bool(true));
        obj.insert("top_logprobs".into(), json!(k));
        obj.insert("return_tokens_as_token_ids".into(), Value::Bool(true));
    }
    body
}

/// Run a live deterministic multi-stream decode capture against `opts.base_url`.
pub async fn capture(opts: &CaptureOpts) -> Result<CaptureRecord, String> {
    if opts.streams == 0 {
        return Err("--streams must be >= 1".into());
    }
    if opts.gen_tokens == 0 {
        return Err("--gen-tokens must be >= 1".into());
    }
    if opts.top_logprobs == 0 {
        return Err("--top-logprobs must be >= 1".into());
    }
    let batch_size = opts.batch_size.max(1).min(opts.streams);
    let prime_conc = opts.prime_concurrency.max(1).min(opts.streams);
    let deadline = Deadline::after(opts.budget_s);

    // Resolve model ID if not explicitly specified.
    let probe_client = Client::new(&opts.base_url, "", opts.api_key_env.as_deref(), 60.0, deadline)
        .map_err(|e| format!("client init: {e}"))?;
    let model = match &opts.model {
        Some(m) if !m.trim().is_empty() => m.clone(),
        _ => {
            let models = probe_client.models().await.map_err(|e| format!("discover /models: {e}"))?;
            models
                .into_iter()
                .next()
                .map(|m| m.id)
                .ok_or_else(|| "server /models returned an empty list; pass --model".to_string())?
        }
    };

    let read_timeout_s = opts.budget_s.clamp(60.0, 1800.0);
    let client = Arc::new(
        Client::new(&opts.base_url, &model, opts.api_key_env.as_deref(), read_timeout_s, deadline)
            .map_err(|e| format!("client init: {e}"))?,
    );

    let prompts = Arc::new(build_prompts(opts.streams, opts.depth_tokens, &opts.seed));
    let salts: Arc<Vec<String>> =
        Arc::new((0..opts.streams).map(|i| cache_salt(&opts.seed, opts.depth_tokens, i)).collect());

    if opts.reset_prefix_cache {
        client
            .post_root_text("/reset_prefix_cache", &json!({}), &[], Some(std::time::Duration::from_secs(30)))
            .await
            .map_err(|e| format!("--reset-prefix-cache POST /reset_prefix_cache failed: {e}"))?;
        eprintln!("NUMERICS {} reset prefix cache via POST /reset_prefix_cache", opts.label);
    }

    // 1. Prime all stream prefixes (max_tokens = 1, prime_conc in flight).
    let prime_t0 = Instant::now();
    let prime_results: Vec<Result<u64, String>> = stream::iter(0..opts.streams)
        .map(|i| {
            let client = Arc::clone(&client);
            let prompts = Arc::clone(&prompts);
            let salts = Arc::clone(&salts);
            let model = model.clone();
            let label = opts.label.clone();
            async move {
                let req_id = format!("sonde-numerics-{label}-prime-{i}");
                let body = chat_request_body(&model, &prompts[i], &req_id, &salts[i], 1, None);
                let resp =
                    client.post_json("/chat/completions", &body).await.map_err(|e| format!("prime stream {i}: {e}"))?;
                let pt = resp
                    .pointer("/usage/prompt_tokens")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| format!("prime stream {i}: missing usage.prompt_tokens"))?;
                Ok(pt)
            }
        })
        .buffer_unordered(prime_conc)
        .collect()
        .await;

    let mut primed_tokens = Vec::with_capacity(opts.streams);
    for r in prime_results {
        primed_tokens.push(r?);
    }
    let prime_s = round3(prime_t0.elapsed().as_secs_f64());
    let min_pt = primed_tokens.iter().copied().min().unwrap_or(0);
    let max_pt = primed_tokens.iter().copied().max().unwrap_or(0);
    eprintln!(
        "NUMERICS {} primed {} contexts in {:.1} s (prompt tokens {}-{})",
        opts.label, opts.streams, prime_s, min_pt, max_pt
    );

    // 2. Decode in batches of `batch_size` streams concurrently.
    let mut streams_out = Vec::with_capacity(opts.streams);
    let mut batches = Vec::new();
    for b0 in (0..opts.streams).step_by(batch_size) {
        let b1 = (b0 + batch_size).min(opts.streams);
        let idx: Vec<usize> = (b0..b1).collect();
        let t1 = Instant::now();

        let mut futs = Vec::with_capacity(idx.len());
        for &i in &idx {
            let client = Arc::clone(&client);
            let prompts = Arc::clone(&prompts);
            let salts = Arc::clone(&salts);
            let model = model.clone();
            let label = opts.label.clone();
            let gen_tokens = opts.gen_tokens;
            let top_k = opts.top_logprobs;
            futs.push(async move {
                let req_id = format!("sonde-numerics-{label}-{i}");
                let body = chat_request_body(&model, &prompts[i], &req_id, &salts[i], gen_tokens, Some(top_k));
                let resp = client
                    .post_json("/chat/completions", &body)
                    .await
                    .map_err(|e| format!("decode stream {i}: {e}"))?;
                parse_stream_reply(i, gen_tokens, &resp)
            });
        }

        let batch_res = futures_util::future::try_join_all(futs).await?;
        let wall = round3(t1.elapsed().as_secs_f64());
        eprintln!(
            "NUMERICS {} batch {} streams {}-{} decoded in {:.2} s",
            opts.label,
            b0 / batch_size,
            idx[0],
            idx[idx.len() - 1],
            wall
        );
        batches.push(BatchMeta { streams: idx, decode_wall_s: wall });
        streams_out.extend(batch_res);
    }

    streams_out.sort_by_key(|s| s.i);
    let at = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    Ok(CaptureRecord {
        schema: NUMERICS_SCHEMA.into(),
        label: opts.label.clone(),
        image_digest: None,
        // Never write endpoint URLs/IPs into saved reference artifacts; the field remains readable on legacy files.
        base_url: None,
        model,
        depth_tokens: opts.depth_tokens,
        max_tokens: opts.gen_tokens,
        top: opts.top_logprobs,
        seed: opts.seed.clone(),
        prime_s,
        batch: batch_size,
        batches,
        at,
        streams: streams_out,
    })
}

/// Live numerics capture with batch-by-batch priming & decoding and deterministic / severe-shift early stopping
/// against `refs`: avoids priming and decoding later batches once batch 0 already proves a `SHIFT`.
/// Returns `(record, early_stop_reason)`. When `early_stop_reason` is `Some`, `record.streams` holds only the
/// completed prefix batches; pass trimmed refs with explicit bounds from full `refs` to [`evaluate`].
pub async fn capture_early_stop(
    opts: &CaptureOpts,
    refs: &[CaptureRecord],
    overrides: &BoundsOverride,
) -> Result<(CaptureRecord, Option<String>, BoundsOverride), String> {
    if refs.is_empty() {
        return Err("--early-stop requires at least one --ref".into());
    }
    if opts.streams == 0 {
        return Err("--streams must be >= 1".into());
    }
    if opts.gen_tokens == 0 {
        return Err("--gen-tokens must be >= 1".into());
    }
    if opts.top_logprobs == 0 {
        return Err("--top-logprobs must be >= 1".into());
    }

    // Resolve full-reference bounds upfront so trimming refs on an early abort preserves exact floor thresholds.
    let (pre_bounds, _) = resolve_bounds(refs, overrides)?;
    let resolved_bounds = BoundsOverride {
        max_mean_kl: Some(pre_bounds.max_mean_kl),
        min_top1_pct: Some(pre_bounds.min_top1_pct),
        min_median_fork: Some(pre_bounds.min_median_fork),
    };
    let max_kl = pre_bounds.max_mean_kl;
    let min_top1_pct = pre_bounds.min_top1_pct;

    let batch_size = opts.batch_size.max(1).min(opts.streams);
    let prime_conc = opts.prime_concurrency.max(1).min(batch_size);
    let deadline = Deadline::after(opts.budget_s);

    let probe_client = Client::new(&opts.base_url, "", opts.api_key_env.as_deref(), 60.0, deadline)
        .map_err(|e| format!("client init: {e}"))?;
    let model = match &opts.model {
        Some(m) if !m.trim().is_empty() => m.clone(),
        _ => {
            let models = probe_client.models().await.map_err(|e| format!("discover /models: {e}"))?;
            models
                .into_iter()
                .next()
                .map(|m| m.id)
                .ok_or_else(|| "server /models returned an empty list; pass --model".to_string())?
        }
    };
    let read_timeout_s = opts.budget_s.clamp(60.0, 1800.0);
    let client = Arc::new(
        Client::new(&opts.base_url, &model, opts.api_key_env.as_deref(), read_timeout_s, deadline)
            .map_err(|e| format!("client init: {e}"))?,
    );
    let prompts = Arc::new(build_prompts(opts.streams, opts.depth_tokens, &opts.seed));
    let salts: Arc<Vec<String>> =
        Arc::new((0..opts.streams).map(|i| cache_salt(&opts.seed, opts.depth_tokens, i)).collect());

    if opts.reset_prefix_cache {
        client
            .post_root_text("/reset_prefix_cache", &json!({}), &[], Some(std::time::Duration::from_secs(30)))
            .await
            .map_err(|e| format!("--reset-prefix-cache POST /reset_prefix_cache failed: {e}"))?;
        eprintln!("NUMERICS {} reset prefix cache via POST /reset_prefix_cache", opts.label);
    }

    let total_planned_pos = (opts.streams * opts.gen_tokens) as f64;
    let mut prime_s_total = 0.0_f64;
    let mut streams_out = Vec::with_capacity(opts.streams);
    let mut batches = Vec::new();
    let mut stop_reason: Option<String> = None;

    for b0 in (0..opts.streams).step_by(batch_size) {
        let b1 = (b0 + batch_size).min(opts.streams);
        let idx: Vec<usize> = (b0..b1).collect();

        // Prime only this batch so an early stop skips priming all remaining 128K prefixes.
        let pt0 = Instant::now();
        let prime_res: Vec<Result<u64, String>> = stream::iter(idx.iter().copied())
            .map(|i| {
                let client = Arc::clone(&client);
                let prompts = Arc::clone(&prompts);
                let salts = Arc::clone(&salts);
                let model = model.clone();
                let label = opts.label.clone();
                async move {
                    let req_id = format!("sonde-numerics-{label}-prime-{i}");
                    let body = chat_request_body(&model, &prompts[i], &req_id, &salts[i], 1, None);
                    let resp = client
                        .post_json("/chat/completions", &body)
                        .await
                        .map_err(|e| format!("prime stream {i}: {e}"))?;
                    resp.pointer("/usage/prompt_tokens")
                        .and_then(Value::as_u64)
                        .ok_or_else(|| format!("prime stream {i}: missing usage.prompt_tokens"))
                }
            })
            .buffer_unordered(prime_conc)
            .collect()
            .await;
        for r in prime_res {
            let _ = r?;
        }
        prime_s_total += pt0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let mut futs = Vec::with_capacity(idx.len());
        for &i in &idx {
            let client = Arc::clone(&client);
            let prompts = Arc::clone(&prompts);
            let salts = Arc::clone(&salts);
            let model = model.clone();
            let label = opts.label.clone();
            let gen_tokens = opts.gen_tokens;
            let top_k = opts.top_logprobs;
            futs.push(async move {
                let req_id = format!("sonde-numerics-{label}-{i}");
                let body = chat_request_body(&model, &prompts[i], &req_id, &salts[i], gen_tokens, Some(top_k));
                let resp = client
                    .post_json("/chat/completions", &body)
                    .await
                    .map_err(|e| format!("decode stream {i}: {e}"))?;
                parse_stream_reply(i, gen_tokens, &resp)
            });
        }
        let batch_res = futures_util::future::try_join_all(futs).await?;
        let wall = round3(t1.elapsed().as_secs_f64());
        eprintln!(
            "NUMERICS {} batch {} streams {}-{} decoded in {:.2} s",
            opts.label,
            b0 / batch_size,
            idx[0],
            idx[idx.len() - 1],
            wall
        );
        batches.push(BatchMeta { streams: idx, decode_wall_s: wall });
        streams_out.extend(batch_res);

        // Check early-stop against refs[0] while later batches remain.
        if b1 < opts.streams && refs[0].streams.len() >= b1 {
            let mut ref_prefix = refs[0].clone();
            ref_prefix.streams.truncate(b1);
            let mut cand_prefix_streams = streams_out.clone();
            cand_prefix_streams.sort_by_key(|s| s.i);
            let cand_prefix = CaptureRecord {
                schema: NUMERICS_SCHEMA.into(),
                label: opts.label.clone(),
                image_digest: None,
                base_url: None,
                model: model.clone(),
                depth_tokens: opts.depth_tokens,
                max_tokens: opts.gen_tokens,
                top: opts.top_logprobs,
                seed: opts.seed.clone(),
                prime_s: round3(prime_s_total),
                batch: batch_size,
                batches: batches.clone(),
                at: String::new(),
                streams: cand_prefix_streams,
            };
            let pair = compare(&ref_prefix, &cand_prefix)?;
            let cum_kl = pair.mean_kl * pair.positions as f64;
            let cum_miss = (1.0 - pair.top1) * pair.positions as f64;
            if cum_kl > max_kl * total_planned_pos {
                stop_reason = Some(format!(
                    "early-stopped SHIFT after {b1}/{} streams (deterministic): cumulative KL {:.4} already exceeds \
                     full-run budget {:.4} (mean_kl {:.5} > max {max_kl:.5})",
                    opts.streams,
                    cum_kl,
                    max_kl * total_planned_pos,
                    pair.mean_kl
                ));
            } else if cum_miss > (1.0 - min_top1_pct / 100.0) * total_planned_pos {
                stop_reason = Some(format!(
                    "early-stopped SHIFT after {b1}/{} streams (deterministic): {:.0} top-1 misses already breach \
                     min_top1 {:.2}%",
                    opts.streams, cum_miss, min_top1_pct
                ));
            } else if b1 >= 4 && pair.mean_kl > 2.0 * max_kl && pair.top1_pct < min_top1_pct - 2.0 {
                stop_reason = Some(format!(
                    "early-stopped SHIFT after {b1}/{} streams: mean_kl {:.5} (>2x floor {max_kl:.5}) and top1 \
                     {:.2}% (< {:.2}%)",
                    opts.streams, pair.mean_kl, pair.top1_pct, min_top1_pct
                ));
            }
            if let Some(ref why) = stop_reason {
                eprintln!("NUMERICS {} {why}", opts.label);
                break;
            }
        }
    }

    streams_out.sort_by_key(|s| s.i);
    let at = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let rec = CaptureRecord {
        schema: NUMERICS_SCHEMA.into(),
        label: opts.label.clone(),
        image_digest: None,
        base_url: None,
        model,
        depth_tokens: opts.depth_tokens,
        max_tokens: opts.gen_tokens,
        top: opts.top_logprobs,
        seed: opts.seed.clone(),
        prime_s: round3(prime_s_total),
        batch: batch_size,
        batches,
        at,
        streams: streams_out,
    };
    Ok((rec, stop_reason, resolved_bounds))
}

/// Read a saved `CaptureRecord` JSON file.
pub fn read_record(path: &Path) -> Result<CaptureRecord, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let rec: CaptureRecord =
        serde_json::from_str(&text).map_err(|e| format!("{}: invalid numerics record: {e}", path.display()))?;
    if rec.schema != NUMERICS_SCHEMA {
        return Err(format!("{}: expected schema {NUMERICS_SCHEMA}, got {}", path.display(), rec.schema));
    }
    Ok(rec)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_top(pairs: &[(i64, f64)]) -> Vec<TopEntry> {
        pairs.iter().map(|&(id, lp)| TopEntry(Token::Id(id), lp)).collect()
    }

    fn mk_record(label: &str, streams: Vec<StreamRecord>, max_tokens: usize) -> CaptureRecord {
        CaptureRecord {
            schema: NUMERICS_SCHEMA.into(),
            label: label.into(),
            image_digest: None,
            base_url: None,
            model: "test-model".into(),
            depth_tokens: 128_000,
            max_tokens,
            top: 20,
            seed: DEFAULT_SEED.into(),
            prime_s: 1.0,
            batch: 4,
            batches: vec![],
            at: "2026-12-11T00:00:00Z".into(),
            streams,
        }
    }

    #[test]
    fn prompts_and_salts_are_deterministic() {
        let p1 = build_prompts(4, 200, "seed-a");
        let p2 = build_prompts(4, 200, "seed-a");
        assert_eq!(p1, p2);
        assert_eq!(p1.len(), 4);
        assert_ne!(p1[0], p1[1]);
        assert_eq!(cache_salt("seed-a", 128_000, 0), cache_salt("seed-a", 128_000, 0));
        assert_ne!(cache_salt("seed-a", 128_000, 0), cache_salt("seed-a", 128_000, 1));
    }

    #[test]
    fn token_parse_handles_vllm_ids_and_text() {
        assert_eq!(Token::parse("token_id:12345"), Token::Id(12345));
        assert_eq!(Token::parse("hello"), Token::Text("hello".into()));
    }

    #[test]
    fn position_kl_zero_for_identical_distributions() {
        let d = mk_top(&[(10, (0.7_f64).ln()), (20, (0.2_f64).ln()), (30, (0.05_f64).ln())]);
        let kl = position_kl(&d, &d);
        assert!(kl.abs() < 1e-12, "expected ~0 KL, got {kl}");
    }

    #[test]
    fn position_kl_matches_exact_formula_with_missing_token() {
        let r = mk_top(&[(1, (0.6_f64).ln()), (2, (0.3_f64).ln())]);
        let c = mk_top(&[(1, (0.5_f64).ln()), (3, (0.4_f64).ln())]);
        // p_rest = 0.1, q_rest = 0.1, missing = [2] (len 1), share = 0.1 / 2 = 0.05, q_kth = 0.4 -> qq[2] = 0.05
        // covered = 0.5 + 0.05 = 0.55 -> q_left = 1.0 - 0.55 = 0.45 (preserves Q-only token 3's 0.40 + 0.05 tail).
        let expected = 0.6 * (0.6 / 0.5_f64).ln() + 0.3 * (0.3 / 0.05_f64).ln() + 0.1 * (0.1 / 0.45_f64).ln();
        let got = position_kl(&r, &c);
        assert!((got - expected).abs() < 1e-12, "got {got}, expected {expected}");
    }

    #[test]
    fn right_censored_median_fork_does_not_penalize_near_identical_candidate() {
        let top_same = mk_top(&[(1, (0.95_f64).ln()), (2, (0.05_f64).ln())]);
        let top_flip = mk_top(&[(2, (0.55_f64).ln()), (1, (0.45_f64).ln())]);
        let mk_s = |i: usize, fork_at: Option<usize>| {
            let mut ids = vec![Token::Id(1); 128];
            let mut top = vec![top_same.clone(); 128];
            if let Some(pos) = fork_at {
                ids[pos] = Token::Id(2);
                top[pos] = top_flip.clone();
            }
            StreamRecord { i, prompt_tokens: 1000, cached: Some(1000), ids, top }
        };
        let ref_rec = mk_record("R", (0..16).map(|i| mk_s(i, None)).collect(), 128);
        // 15/16 identical streams, only stream 0 forks early at pos 5: right-censored median is 128, not 5.
        let cand_rec = mk_record("C", (0..16).map(|i| mk_s(i, (i == 0).then_some(5))).collect(), 128);
        let cmp = compare(&ref_rec, &cand_rec).unwrap();
        assert_eq!(cmp.identical_streams, 15);
        assert_eq!(cmp.effective_fork, 128.0);
        assert_eq!(cmp.median_fork, Some(128.0));
    }

    #[test]
    fn compare_stops_at_first_fork_inclusive() {
        let top_same = mk_top(&[(1, (0.9_f64).ln()), (2, (0.1_f64).ln())]);
        let top_flip = mk_top(&[(2, (0.55_f64).ln()), (1, (0.45_f64).ln())]);
        let top_wild = mk_top(&[(99, (0.99_f64).ln())]);

        let s_ref = StreamRecord {
            i: 0,
            prompt_tokens: 1000,
            cached: Some(1000),
            ids: vec![Token::Id(1), Token::Id(1), Token::Id(1), Token::Id(1)],
            top: vec![top_same.clone(), top_same.clone(), top_same.clone(), top_same.clone()],
        };
        let s_cand = StreamRecord {
            i: 0,
            prompt_tokens: 1000,
            cached: Some(1000),
            ids: vec![Token::Id(1), Token::Id(1), Token::Id(2), Token::Id(99)],
            top: vec![top_same.clone(), top_same.clone(), top_flip.clone(), top_wild],
        };

        let cmp = compare(&mk_record("R", vec![s_ref], 4), &mk_record("C", vec![s_cand], 4)).unwrap();
        // Positions 0, 1, 2 included (fork at index 2); position 3 (wild) excluded.
        assert_eq!(cmp.positions, 3);
        assert_eq!(cmp.forks, vec![Some(2)]);
        assert_eq!(cmp.median_fork, Some(2.0));
        assert_eq!(cmp.identical_streams, 0);
        assert!((cmp.top1 - 2.0 / 3.0).abs() < 1e-12);
        // pos 0 is pure prefill (exact match here), while pos 1..=2 carries the decode fork.
        let p0 = cmp.prefill_pos0.as_ref().unwrap();
        assert_eq!((p0.positions, p0.top1_matches), (1, 1));
        assert!(p0.mean_kl.abs() < 1e-12);
        let d1 = cmp.decode_pos1_plus.as_ref().unwrap();
        assert_eq!((d1.positions, d1.top1_matches), (2, 1));
        assert!(d1.mean_kl > 0.0);
        let split = cmp.format_pos_split().unwrap();
        assert!(
            split.contains("pos0 (prefill): mean KL 0.000000") && split.contains("pos1+ (decode): 2 pos"),
            "{split}"
        );
    }

    #[test]
    fn verdict_empirical_floor_within_and_shift() {
        // Construct two slightly differing refs (A1, A2) that fork at pos 20 with small KL,
        // a good candidate (within floor), and a shifted candidate (large KL / early fork).
        let make_stream = |i: usize, fork_at: Option<usize>, shift_p: f64| {
            let mut ids = Vec::new();
            let mut top = Vec::new();
            for pos in 0..40 {
                if fork_at == Some(pos) {
                    ids.push(Token::Id(2));
                    top.push(mk_top(&[(2, (0.5 + shift_p).ln()), (1, (0.5 - shift_p).ln())]));
                } else {
                    ids.push(Token::Id(1));
                    top.push(mk_top(&[(1, (0.95 - shift_p).ln()), (2, (0.05 + shift_p).ln())]));
                }
            }
            StreamRecord { i, prompt_tokens: 128_000, cached: Some(128_000), ids, top }
        };

        let a1 = mk_record("A1", (0..4).map(|i| make_stream(i, None, 0.0)).collect(), 40);
        let a2 = mk_record("A2", (0..4).map(|i| make_stream(i, Some(24), 0.005)).collect(), 40);
        let good = mk_record("GOOD", (0..4).map(|i| make_stream(i, Some(22), 0.004)).collect(), 40);
        let bad = mk_record("BAD", (0..4).map(|i| make_stream(i, Some(2), 0.35)).collect(), 40);

        let v_good = evaluate(&[a1.clone(), a2.clone()], &good, &BoundsOverride::default()).unwrap();
        assert_eq!(v_good.verdict, Verdict::WithinFloor);
        assert_eq!(v_good.bounds.source, "empirical_floor");

        let v_bad = evaluate(&[a1, a2], &bad, &BoundsOverride::default()).unwrap();
        assert_eq!(v_bad.verdict, Verdict::Shift);
    }

    #[test]
    fn verdict_uses_default_floor_when_single_ref_or_identical_refs() {
        let top_a = mk_top(&[(1, (0.95_f64).ln()), (2, (0.05_f64).ln())]);
        let s = StreamRecord {
            i: 0,
            prompt_tokens: 128_000,
            cached: Some(128_000),
            ids: vec![Token::Id(1); 32],
            top: vec![top_a; 32],
        };
        let a1 = mk_record("A1", vec![s.clone()], 32);
        let a2 = mk_record("A2", vec![s.clone()], 32);
        let cand = mk_record("S", vec![s], 32);

        let v_single = evaluate(std::slice::from_ref(&a1), &cand, &BoundsOverride::default()).unwrap();
        assert_eq!(v_single.verdict, Verdict::WithinFloor);
        assert_eq!(v_single.bounds.source, "default_floor");
        assert!((v_single.bounds.max_mean_kl - DEFAULT_MAX_MEAN_KL).abs() < 1e-12);
        assert!((v_single.bounds.min_top1_pct - DEFAULT_MIN_TOP1_PCT).abs() < 1e-12);
        assert!((v_single.bounds.min_median_fork - DEFAULT_MIN_MEDIAN_FORK).abs() < 1e-12);

        let v_ident = evaluate(&[a1, a2], &cand, &BoundsOverride::default()).unwrap();
        assert_eq!(v_ident.verdict, Verdict::WithinFloor);
        assert_eq!(v_ident.bounds.source, "default_floor_identical_refs");

        // Sub-1-token discrete rounding on shorter common prefixes (e.g. 460/470 = 97.87% vs 97.98%, where
        // ceil(470 * 0.0202) = 10 flips) must not false-SHIFT when KL and fork are well within floor, while
        // 10/400 flips (97.50%, ceil(400 * 0.0202) = 9 flips) still shifts.
        let top_ref = mk_top(&[(1, (0.51_f64).ln()), (2, (0.49_f64).ln())]);
        let top_flip = mk_top(&[(2, (0.51_f64).ln()), (1, (0.49_f64).ln())]);
        let mk_grid = |len: usize, flipped_streams: usize| {
            let mut streams = Vec::new();
            for s_idx in 0..10 {
                let mut ids = vec![Token::Id(1); len];
                let mut top = vec![top_ref.clone(); len];
                if s_idx < flipped_streams {
                    ids[len - 1] = Token::Id(2);
                    top[len - 1] = top_flip.clone();
                }
                streams.push(StreamRecord { i: s_idx, prompt_tokens: 4096, cached: Some(4096), ids, top });
            }
            mk_record("C", streams, len)
        };
        // 10 streams * 47 tokens = 470 positions, 10 flips = 97.872% (ceil(470 * 0.0202) = 10 -> WITHIN_FLOOR).
        let r_470 = mk_grid(47, 0);
        let c_470 = mk_grid(47, 10);
        let v10 = evaluate(std::slice::from_ref(&r_470), &c_470, &BoundsOverride::default()).unwrap();
        assert_eq!(v10.verdict, Verdict::WithinFloor, "{:?}", v10.candidate_pairs);
        // 10 streams * 40 tokens = 400 positions, 10 flips = 97.50% (ceil(400 * 0.0202) = 9 < 10 -> SHIFT).
        let r_400 = mk_grid(40, 0);
        let c_400 = mk_grid(40, 10);
        assert_eq!(
            evaluate(std::slice::from_ref(&r_400), &c_400, &BoundsOverride::default()).unwrap().verdict,
            Verdict::Shift
        );
    }

    #[test]
    fn position_kl_merges_duplicate_text_tokens_without_double_counting() {
        // Two distinct BPE tokens decoding to the same string ("\u{FFFD}") must sum their probability mass rather
        // than overwriting the first entry while double-counting q_raw_sum.
        let merged =
            vec![TopEntry(Token::Text("x".into()), 0.6_f64.ln()), TopEntry(Token::Text("y".into()), 0.3_f64.ln())];
        let split = vec![
            TopEntry(Token::Text("x".into()), 0.35_f64.ln()),
            TopEntry(Token::Text("x".into()), 0.25_f64.ln()),
            TopEntry(Token::Text("y".into()), 0.3_f64.ln()),
        ];
        assert!(position_kl(&merged, &split) < 1e-12, "merged vs split: {}", position_kl(&merged, &split));
        assert!(position_kl(&split, &merged) < 1e-12, "split vs merged: {}", position_kl(&split, &merged));
    }

    #[test]
    fn compare_rejects_truncated_candidate_empty_logprobs_and_stream_mismatch() {
        let top_a = mk_top(&[(1, (0.95_f64).ln()), (2, (0.05_f64).ln())]);
        let full = StreamRecord {
            i: 0,
            prompt_tokens: 4096,
            cached: Some(4096),
            ids: vec![Token::Id(1); 64],
            top: vec![top_a.clone(); 64],
        };
        let one_tok = StreamRecord {
            i: 0,
            prompt_tokens: 4096,
            cached: Some(4096),
            ids: vec![Token::Id(1)],
            top: vec![top_a.clone()],
        };
        let a1 = mk_record("A1", vec![full.clone()], 64);
        let trunc = mk_record("TRUNC", vec![one_tok], 64);
        // 1-token candidate against 64-token ref must be rejected, never pass as WITHIN_FLOOR.
        let err = evaluate(std::slice::from_ref(&a1), &trunc, &BoundsOverride::default()).unwrap_err();
        assert!(err.contains("1 ids") && err.contains("64"), "{err}");

        // Empty top_logprobs at any position must be rejected.
        let mut no_top = full.clone();
        no_top.top[0].clear();
        let bad_top = mk_record("NO_TOP", vec![no_top], 64);
        let err = evaluate(std::slice::from_ref(&a1), &bad_top, &BoundsOverride::default()).unwrap_err();
        assert!(err.contains("empty top_logprobs"), "{err}");

        // Truncated top vec shorter than ids must be rejected.
        let mut short_top = full.clone();
        short_top.top.truncate(10);
        let bad_len = mk_record("SHORT_TOP", vec![short_top], 64);
        let err = evaluate(std::slice::from_ref(&a1), &bad_len, &BoundsOverride::default()).unwrap_err();
        assert!(err.contains("10 top") && err.contains("64"), "{err}");

        // Mismatched stream index must be rejected.
        let mut wrong_idx = full.clone();
        wrong_idx.i = 7;
        let bad_idx = mk_record("WRONG_IDX", vec![wrong_idx], 64);
        let err = evaluate(std::slice::from_ref(&a1), &bad_idx, &BoundsOverride::default()).unwrap_err();
        assert!(err.contains("stream index"), "{err}");

        // Raw positive logits (> 1e-6) must be rejected instead of collapsing to 0.0 KL / WITHIN_FLOOR.
        let mut raw_logits = full.clone();
        raw_logits.top[0] = mk_top(&[(1, 14.2), (2, 10.1)]);
        let bad_lp = mk_record("RAW_LOGITS", vec![raw_logits], 64);
        let err = evaluate(std::slice::from_ref(&a1), &bad_lp, &BoundsOverride::default()).unwrap_err();
        assert!(err.contains("positive logprob"), "{err}");

        // top == 0, mismatched seed, or mismatched depth_tokens must be rejected.
        let mut zero_k = mk_record("ZERO_K", vec![full.clone()], 64);
        zero_k.top = 0;
        assert!(
            evaluate(std::slice::from_ref(&a1), &zero_k, &BoundsOverride::default())
                .unwrap_err()
                .contains("top_logprobs")
        );
        let mut bad_seed = mk_record("BAD_SEED", vec![full], 64);
        bad_seed.seed = "different-seed".into();
        assert!(evaluate(&[a1], &bad_seed, &BoundsOverride::default()).unwrap_err().contains("seed mismatch"));
    }
}
