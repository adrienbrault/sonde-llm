//! On-policy / long-context KL corpus sampling (`sonde-llm kl sample`) and loading (`kl record --corpus`).
//!
//! Short frozen corpora (< 2K tokens) measure weight quantization well, but never exercise KV-cache quantization or
//! sparse-attention / indexer top-K selection at depth. `sample` builds deterministic code and prose prompts at
//! configured token depths (e.g. 16K, 64K), samples completions from a reference server (BF16 weights or BF16 KV),
//! and saves the exact `prompt_token_ids` and `completion_token_ids` under a canonical `corpus_sha256`. `kl record
//! --corpus` then teacher-forces only the completion positions on any candidate server so `kl compare` breaks down
//! KL, p95, and top-1 agreement per `(kind, depth)` category.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::check::Ctx;
use crate::http::ApiError;

pub const SAMPLED_CORPUS_SCHEMA: &str = "sonde-llm/kl-corpus/v1";

const CODE_TASK: &str = "Above is an excerpt of a code base. Walk through how its main components fit together, naming \
    the functions and the data that flows between them, in the order a reader should study them.";

const PROSE_TASK: &str = "Above is an excerpt of an operations notebook. List its key decisions in order, each with \
    the reason given for it and the evidence cited, quoting the numbers.";

const SHORT_CODE_PROMPTS: &[&str] = &[
    "Write a Rust function that merges overlapping intervals and explain its time and space complexity.",
    "Implement an LRU cache in Python with O(1) get and put without using OrderedDict, and show a brief test.",
    "Write a SQL query returning, for each customer, their three most recent orders from customers(id, name) and orders(id, customer_id, created_at, total).",
    "Explain why mutating a list while iterating over it by index raises IndexError and show two clean fixes.",
];

const SHORT_PROSE_PROMPTS: &[&str] = &[
    "What are the main trade-offs between PostgreSQL and SQLite for a small single-node web service?",
    "Summarize the causes and consequences of the 1973 oil crisis in three concise paragraphs.",
    "Explain to a curious teenager why the sky is blue during the day and orange-red at sunset.",
    "Outline a practical two-week plan to finish a stalled technical writing project.",
];

/// One sampled corpus item: exact prompt and completion token IDs so every server is teacher-forced on identical IDs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SampledItem {
    pub id: String,
    pub category: String,
    #[serde(default)]
    pub thinking: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_target: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub messages: Option<Value>,
    pub prompt_token_ids: Vec<u64>,
    pub completion_token_ids: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

/// A sampled KL corpus written by `kl sample` (or compatible external tools) and consumed by `kl record --corpus`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SampledCorpus {
    pub schema: String,
    pub created_utc: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    pub corpus_sha256: String,
    pub items: Vec<SampledItem>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut s = String::with_capacity(7 + digest.len() * 2);
    s.push_str("sha256:");
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Canonical SHA-256 over the corpus's `(id, category, prompt_token_ids, completion_token_ids)`.
pub fn sampled_corpus_sha256(items: &[SampledItem]) -> String {
    let canon: Vec<Value> = items
        .iter()
        .map(|it| json!([it.id, it.category, it.prompt_token_ids, it.completion_token_ids]))
        .collect();
    let bytes = serde_json::to_vec(&canon).expect("canonical JSON serialization");
    sha256_hex(&bytes)
}

/// Load a sampled corpus JSON file and verify its `corpus_sha256` against its token IDs.
pub fn load_corpus(path: &Path) -> Result<SampledCorpus, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("cannot read corpus {}: {e}", path.display()))?;
    let corpus: SampledCorpus =
        serde_json::from_str(&raw).map_err(|e| format!("invalid sampled corpus {}: {e}", path.display()))?;
    if corpus.items.is_empty() {
        return Err(format!("sampled corpus {} has no items", path.display()));
    }
    for it in &corpus.items {
        if it.prompt_token_ids.is_empty() {
            return Err(format!("sampled corpus item {} has empty prompt_token_ids", it.id));
        }
        if it.completion_token_ids.is_empty() {
            return Err(format!("sampled corpus item {} has empty completion_token_ids", it.id));
        }
    }
    let expected = sampled_corpus_sha256(&corpus.items);
    if corpus.corpus_sha256 != expected {
        return Err(format!(
            "sampled corpus {} hash mismatch: file says {}, token IDs hash to {expected}",
            path.display(),
            corpus.corpus_sha256
        ));
    }
    Ok(corpus)
}

#[derive(Debug, Clone)]
pub struct SampleOptions {
    /// Target prompt token depths (e.g. `[16_000, 64_000]`). Depth `0` uses short built-in prompts.
    pub depths: Vec<u64>,
    /// Number of items per `(kind, depth)` pair.
    pub per: usize,
    /// Completion tokens to sample per item.
    pub max_tokens: u64,
    /// Enable thinking mode (`chat_template_kwargs.enable_thinking`).
    pub thinking: bool,
    /// Optional code source files; if empty, deterministic synthetic code modules are generated.
    pub code_files: Vec<PathBuf>,
    /// Optional prose source files; if empty, deterministic synthetic operations notebook entries are generated.
    pub prose_files: Vec<PathBuf>,
}

impl Default for SampleOptions {
    fn default() -> Self {
        Self {
            depths: vec![16_000, 64_000],
            per: 2,
            max_tokens: 512,
            thinking: false,
            code_files: Vec::new(),
            prose_files: Vec::new(),
        }
    }
}

fn depth_tag(depth: u64) -> String {
    if depth == 0 {
        "short".into()
    } else if depth.is_multiple_of(1000) {
        format!("{}k", depth / 1000)
    } else {
        format!("{depth}")
    }
}

/// Deterministic synthetic code corpus so `kl sample --depths ...` works out of the box with no external files.
fn synthetic_code(min_chars: usize, rot: usize) -> String {
    let modules = [
        "scheduler", "kv_pool", "router", "spec_verify", "cache_index", "batch_plan", "metrics", "admission",
    ];
    let mut out = String::with_capacity(min_chars + 4096);
    let mut idx = 0usize;
    while out.len() < min_chars {
        let m = modules[(idx + rot) % modules.len()];
        let ver = (idx / modules.len()) + 1;
        let cap = 256 + ((idx * 97 + rot * 31) % 2048);
        let thresh = 4 + ((idx * 13 + rot * 7) % 60);
        out.push_str(&format!(
            "===== {m}_v{ver}.rs =====\n\
             pub struct {m}_{ver}_State {{\n\
                 pub active_slots: usize,\n\
                 pub capacity: usize,\n\
                 pub watermark: usize,\n\
                 pub epoch: u64,\n\
             }}\n\n\
             pub fn {m}_{ver}_admit(state: &mut {m}_{ver}_State, need: usize, priority: u32) -> Result<usize, &'static str> {{\n\
                 if need == 0 {{\n\
                     return Ok(0);\n\
                 }}\n\
                 let headroom = state.capacity.saturating_sub(state.active_slots);\n\
                 if need > headroom && priority < {thresh} {{\n\
                     return Err(\"backpressure: queue exceeds watermark\");\n\
                 }}\n\
                 let granted = need.min(headroom).min({cap});\n\
                 state.active_slots += granted;\n\
                 state.epoch += 1;\n\
                 Ok(granted)\n\
             }}\n\n\
             pub fn {m}_{ver}_release(state: &mut {m}_{ver}_State, freed: usize) -> usize {{\n\
                 let actual = freed.min(state.active_slots);\n\
                 state.active_slots -= actual;\n\
                 state.watermark = state.watermark.max(state.active_slots);\n\
                 actual\n\
             }}\n\n"
        ));
        idx += 1;
    }
    out
}

/// Deterministic synthetic operations notebook so prose long-context sampling needs no external files.
fn synthetic_prose(min_chars: usize, rot: usize) -> String {
    let hosts = ["node-alpha", "node-beta", "node-gamma", "node-delta", "edge-west", "edge-east"];
    let subsystems = ["prefix cache", "KV allocator", "PCIe link", "drafter head", "batch scheduler", "ingress proxy"];
    let mut out = String::with_capacity(min_chars + 4096);
    let mut idx = 0usize;
    while out.len() < min_chars {
        let host = hosts[(idx + rot) % hosts.len()];
        let sub = subsystems[(idx * 3 + rot) % subsystems.len()];
        let day = 1 + (idx % 28);
        let before = 120 + ((idx * 17 + rot * 11) % 380);
        let after = before + 12 + ((idx * 7 + rot * 5) % 45);
        let mem = 1800 + ((idx * 131 + rot * 53) % 4200);
        let kl = 15 + ((idx * 19 + rot * 3) % 40);
        out.push_str(&format!(
            "## Entry {idx:04} — 2026-11-{day:02} — {host} ({sub})\n\
             Decision: kept the {sub} tuning on {host} after verifying steady throughput rose from {before} tok/s \
             to {after} tok/s across 16 concurrent streams.\n\
             Evidence: three paired blocks showed a consistent gain with zero dropped requests, KV pool held at \
             {mem},000 tokens, and teacher-forced divergence stayed at 0.0{kl} nats against the BF16 reference.\n\
             Follow-up: monitor tail latency during cold 64K prefills before folding the change into the weekly image.\n\n"
        ));
        idx += 1;
    }
    out
}

fn load_sources(paths: &[PathBuf], rot: usize) -> Result<String, String> {
    let mut parts = Vec::with_capacity(paths.len());
    for p in paths {
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("source");
        let text = std::fs::read_to_string(p).map_err(|e| format!("cannot read {}: {e}", p.display()))?;
        parts.push(format!("===== {name} =====\n{text}"));
    }
    let k = rot % parts.len();
    let mut rotated = Vec::with_capacity(parts.len());
    rotated.extend_from_slice(&parts[k..]);
    rotated.extend_from_slice(&parts[..k]);
    Ok(rotated.join("\n\n"))
}

fn build_messages(excerpt: &str, is_code: bool) -> Value {
    let task = if is_code { CODE_TASK } else { PROSE_TASK };
    json!([{"role": "user", "content": format!("{excerpt}\n\n===== end of excerpt =====\n\n{task}")}])
}

fn slice_chars(s: &str, max_chars: usize) -> &str {
    if max_chars >= s.len() {
        return s;
    }
    let mut end = max_chars;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

async fn fit_depth(
    ctx: &Ctx,
    source: &str,
    is_code: bool,
    depth: u64,
    thinking: bool,
) -> Result<Result<(Value, Vec<u64>), String>, ApiError> {
    let mut tok_extra = Map::new();
    tok_extra.insert("chat_template_kwargs".into(), json!({"enable_thinking": thinking}));
    let cpt = if is_code { 3.2 } else { 4.0 };
    let mut chars = ((depth as f64) * cpt).round() as usize;
    let mut last_msgs = Value::Null;
    let mut last_tokens = Vec::new();
    for _ in 0..4 {
        if chars > source.len() {
            return Ok(Err(format!(
                "source text ({} chars) is too short for target depth {depth} tokens (needed ~{chars} chars)",
                source.len()
            )));
        }
        let msgs = build_messages(slice_chars(source, chars), is_code);
        let tok = ctx.client.tokenize_messages(&msgs, &tok_extra, None).await?;
        let Some(ids) = tok.tokens else {
            return Ok(Err("/tokenize returned no token IDs".into()));
        };
        let n = ids.len() as u64;
        last_msgs = msgs;
        last_tokens = ids;
        if (n as f64) >= 0.98 * (depth as f64) && n <= depth {
            return Ok(Ok((last_msgs, last_tokens)));
        }
        if n == 0 {
            return Ok(Err("/tokenize returned 0 tokens".into()));
        }
        chars = ((chars as f64) * (depth as f64) * 0.99 / (n as f64)).round().max(64.0) as usize;
    }
    Ok(Ok((last_msgs, last_tokens)))
}

fn ids_of(v: &Value) -> Option<Vec<u64>> {
    v.as_array()?.iter().map(Value::as_u64).collect()
}

/// Sample a deterministic on-policy corpus from the target server at the requested context depths.
pub async fn sample(ctx: &Ctx, opts: &SampleOptions) -> Result<Result<SampledCorpus, String>, ApiError> {
    if opts.depths.is_empty() {
        return Ok(Err("depths list is empty".into()));
    }
    if opts.per == 0 {
        return Ok(Err("--per must be at least 1".into()));
    }
    if opts.max_tokens == 0 {
        return Ok(Err("--max-tokens must be at least 1".into()));
    }

    let mut items = Vec::new();
    let mut seed_counter = 2000u64;

    for &depth in &opts.depths {
        for is_code in [true, false] {
            let kind = if is_code { "code" } else { "prose" };
            let category = format!("{kind}{}", depth_tag(depth));
            for r in 0..opts.per {
                let id = format!("{category}-{r}");
                let seed = seed_counter;
                seed_counter += 1;

                let (msgs, expected_prompt_ids) = if depth == 0 {
                    let bank = if is_code { SHORT_CODE_PROMPTS } else { SHORT_PROSE_PROMPTS };
                    let msgs = json!([{"role": "user", "content": bank[r % bank.len()]}]);
                    let mut tok_extra = Map::new();
                    tok_extra.insert("chat_template_kwargs".into(), json!({"enable_thinking": opts.thinking}));
                    let tok = ctx.client.tokenize_messages(&msgs, &tok_extra, None).await?;
                    let Some(ids) = tok.tokens else {
                        return Ok(Err(format!("{id}: /tokenize returned no token IDs")));
                    };
                    (msgs, ids)
                } else {
                    let rot = r * 3 + (depth as usize % 7);
                    let source = if is_code && !opts.code_files.is_empty() {
                        match load_sources(&opts.code_files, rot) {
                            Ok(s) => s,
                            Err(e) => return Ok(Err(e)),
                        }
                    } else if !is_code && !opts.prose_files.is_empty() {
                        match load_sources(&opts.prose_files, rot) {
                            Ok(s) => s,
                            Err(e) => return Ok(Err(e)),
                        }
                    } else {
                        let min_chars = ((depth as f64) * 5.5) as usize;
                        if is_code { synthetic_code(min_chars, rot) } else { synthetic_prose(min_chars, rot) }
                    };
                    match fit_depth(ctx, &source, is_code, depth, opts.thinking).await? {
                        Ok(pair) => pair,
                        Err(e) => return Ok(Err(format!("{id}: {e}"))),
                    }
                };

                let body = json!({
                    "model": ctx.client.model,
                    "messages": msgs,
                    "max_tokens": opts.max_tokens,
                    "seed": seed,
                    "stream": false,
                    "return_token_ids": true,
                    "chat_template_kwargs": {"enable_thinking": opts.thinking},
                });
                let resp = ctx.client.post_json("/chat/completions", &body).await?;
                let prompt_ids = ["/prompt_token_ids", "/choices/0/prompt_token_ids"]
                    .iter()
                    .find_map(|p| resp.pointer(p).and_then(ids_of))
                    .unwrap_or_else(|| expected_prompt_ids.clone());
                if prompt_ids != expected_prompt_ids {
                    return Ok(Err(format!(
                        "{id}: prompt_token_ids ({}) differ from /tokenize ({})",
                        prompt_ids.len(),
                        expected_prompt_ids.len()
                    )));
                }
                let Some(comp_ids) = resp.pointer("/choices/0/token_ids").and_then(ids_of) else {
                    return Ok(Err(format!(
                        "{id}: server returned no completion token_ids (return_token_ids requires vLLM Python frontend or equivalent)"
                    )));
                };
                if comp_ids.is_empty() {
                    return Ok(Err(format!("{id}: server returned empty completion token_ids")));
                }
                let finish_reason = resp.pointer("/choices/0/finish_reason").and_then(Value::as_str).map(str::to_string);
                items.push(SampledItem {
                    id,
                    category: category.clone(),
                    thinking: opts.thinking,
                    seed: Some(seed),
                    depth_target: (depth > 0).then_some(depth),
                    messages: Some(msgs),
                    prompt_token_ids: prompt_ids,
                    completion_token_ids: comp_ids,
                    finish_reason,
                });
            }
        }
    }

    let corpus_sha256 = sampled_corpus_sha256(&items);
    Ok(Ok(SampledCorpus {
        schema: SAMPLED_CORPUS_SCHEMA.into(),
        created_utc: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        model: ctx.client.model.clone(),
        max_tokens: Some(opts.max_tokens),
        corpus_sha256,
        items,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_hash_matches_python_schema() {
        let items = vec![SampledItem {
            id: "code16k-0".into(),
            category: "code16k".into(),
            thinking: false,
            seed: Some(2000),
            depth_target: Some(16000),
            messages: None,
            prompt_token_ids: vec![1, 2, 3],
            completion_token_ids: vec![4, 5],
            finish_reason: Some("stop".into()),
        }];
        let h = sampled_corpus_sha256(&items);
        // Must match hashlib.sha256(b'[["code16k-0","code16k",[1,2,3],[4,5]]]').hexdigest()
        let direct = sha256_hex(br#"[["code16k-0","code16k",[1,2,3],[4,5]]]"#);
        assert_eq!(h, direct);
    }

    #[test]
    fn load_corpus_validates_hash_and_rejects_tampering() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("corpus.json");
        let items = vec![SampledItem {
            id: "code16k-0".into(),
            category: "code16k".into(),
            thinking: false,
            seed: Some(2000),
            depth_target: Some(16000),
            messages: None,
            prompt_token_ids: vec![10, 20, 30],
            completion_token_ids: vec![40, 50],
            finish_reason: Some("stop".into()),
        }];
        let mut corpus = SampledCorpus {
            schema: SAMPLED_CORPUS_SCHEMA.into(),
            created_utc: "2026-12-08T00:00:00Z".into(),
            model: "test-model".into(),
            max_tokens: Some(512),
            corpus_sha256: sampled_corpus_sha256(&items),
            items,
        };
        std::fs::write(&path, serde_json::to_string(&corpus).unwrap()).unwrap();
        let loaded = load_corpus(&path).unwrap();
        assert_eq!(loaded.corpus_sha256, corpus.corpus_sha256);

        corpus.items[0].completion_token_ids[0] = 99;
        std::fs::write(&path, serde_json::to_string(&corpus).unwrap()).unwrap();
        let err = load_corpus(&path).unwrap_err();
        assert!(err.contains("hash mismatch"), "{err}");
    }

    #[test]
    fn synthetic_generators_reach_target_size() {
        assert!(synthetic_code(200_000, 0).len() >= 200_000);
        assert!(synthetic_prose(200_000, 1).len() >= 200_000);
        assert_ne!(synthetic_code(2000, 0), synthetic_code(2000, 1));
        assert_ne!(synthetic_prose(2000, 0), synthetic_prose(2000, 1));
    }
}
