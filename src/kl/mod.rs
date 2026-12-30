//! Teacher-forced logprob divergence (N12). `record` scores a frozen corpus (code, math and reasoning, JSON and tool
//! syntax, prose) through `/v1/completions` and keeps, at every corpus token, the token's own logprob and the top-k
//! next-token logprobs given everything before it. `compare` measures how far a candidate's distributions sit from a
//! reference's at the same positions: forward KL(P_ref || P_cand) (mean and p95), top-1 and top-5 agreement, the mean
//! shift of each corpus token's logprob, and the positions that diverge most.
//!
//! Teacher forcing feeds both servers the same tokens, so every position compares the same context, where greedy
//! output stops comparing at its first fork. It needs prompt logprobs: vLLM's `prompt_logprobs`, else `echo` with
//! `logprobs` (the legacy completions API). A server with neither (a chat-only one) cannot be scored this way, and
//! `record` says so instead of measuring something weaker under the same name.

pub mod corpus;
pub mod diff;
pub mod export;
pub mod io;
pub mod sampled;
pub mod select;
pub mod table;

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::check::Ctx;
use crate::http::ApiError;
use crate::schema::{Status, ToolInfo};
use crate::session::Tier;
pub use corpus::{CORPUS, CorpusPreset, EXTENDED, corpus_sha256, preset_for_sha256, preset_items, preset_sha256};

pub const SCHEMA: &str = "sonde-llm/kl/v1";
const LEGACY_SCHEMA: &str = "serve-kit/kl/v1";
pub const COMPARE_SCHEMA: &str = "sonde-llm/kl-compare/v1";
const LEGACY_COMPARE_SCHEMA: &str = "serve-kit/kl-compare/v1";
pub const NEED: &str = "N12";
pub const DEFAULT_TOP_LOGPROBS: u32 = 20;
/// Top-5 agreement needs five alternatives on each side.
pub const MIN_TOP_LOGPROBS: u32 = 5;
/// vLLM's `prompt_logprobs` on the completions route.
pub const PROMPT_LOGPROBS: &str = "prompt_logprobs";
/// `echo` with `logprobs`: the legacy completions API returning the prompt's tokens with their logprobs.
pub const ECHO: &str = "echo";
/// Positions listed as diverging most, and the corpus tokens shown before each.
const WORST: usize = 5;
const CONTEXT_TOKENS: usize = 12;
/// The least probability a term may use, so a token one side never ranked keeps the divergence finite.
const FLOOR: f64 = 1e-10;
/// Reference top-1 probability cutoff for counting high-confidence argmax flips (`p_ref >= 0.90`).
pub const HIGH_CONF_THRESHOLD: f64 = 0.90;
/// Reference top-1 vs runner-up logit margin cutoff (nats) for margin-confident flips (`ln(p1 / p2) >= 1.0`,
/// i.e. `p1 / p2 >= e ≈ 2.72`), matching `optiq-quality`'s confident-flip definition.
pub const MARGIN_CONF_NATS: f64 = 1.0;
/// Overlap floor `1 - TV` used when accumulating per-answer overlap nats (`-ln max(1 - TV, 1e-6)`).
const OVERLAP_FLOOR: f64 = 1e-6;
/// Number of deterministic item-level bootstrap resamples for `BootstrapSe`.
const BOOTSTRAP_RESAMPLES: usize = 200;
const BOOTSTRAP_SEED: u64 = 0x504E_4445_424F_4F54;
/// Upper tolerance on a valid log-probability (allows tiny BF16/FP32 rounding above `ln(1) = 0`, rejects raw logits).
const MAX_LOGPROB: f64 = 1e-4;
/// Upper tolerance on the sum of `exp(logprob)` across a position's top-k before rejecting invalid probability mass.
const MAX_PROB_SUM: f64 = 1.02;

/// One candidate next token.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Alt {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    pub logprob: f64,
}

/// One corpus token: the token, its logprob given everything before it, and the top-k next tokens there.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Position {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprob: Option<f64>,
    /// Most likely first; empty where the server gave none (the first token has no context).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top: Vec<Alt>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Item {
    pub id: String,
    pub category: String,
    pub positions: Vec<Position>,
}

/// Who computed a record's logprobs, and how: what a comparison needs to tell an engine difference from a
/// quantization one. Every field is optional. Keys this build does not know are kept as written (`extra`), so an
/// external producer's provenance survives a read and reaches the comparison report.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Producer {
    /// The software that computed the logprobs, as it names itself (`owned_by` on `/v1/models` for a server).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_version: Option<String>,
    /// How the distributions were obtained: [`PROMPT_LOGPROBS`] or [`ECHO`] through a serving route, or another path
    /// such as `reference-forward` (a forward pass outside the serving engine).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<String>,
    /// The weights scored: `org/repo@revision`, a file's `sha256:...`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<String>,
    /// What drove the engine, and how (device, batch size, activation route).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harness: Option<String>,
    /// What the numbers do not cover, in the producer's words.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub caveats: Vec<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// How one side's logprobs were computed: the engine, when named, and the execution path (the producer's, else the
/// record's method).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct Harness {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    pub execution: String,
}

impl Harness {
    pub fn of(producer: Option<&Producer>, method: &str) -> Harness {
        Harness {
            engine: producer.and_then(|p| p.engine.clone()),
            execution: producer.and_then(|p| p.execution.clone()).unwrap_or_else(|| method.to_string()),
        }
    }

    /// The same execution path, and no two named engines that differ: an unnamed engine is no evidence of another.
    pub fn matches(&self, other: &Harness) -> bool {
        self.execution == other.execution && !matches!((&self.engine, &other.engine), (Some(a), Some(b)) if a != b)
    }

    /// `by <engine> via <execution>`.
    pub fn show(&self) -> String {
        format!("by {} via {}", self.engine.as_deref().unwrap_or("an unnamed engine"), self.execution)
    }
}

/// Top-level keys of a [`Record`] file, the ones this build reads.
pub const RECORD_FIELDS: [&str; 12] = [
    "schema",
    "tool",
    "created_utc",
    "model",
    "label",
    "image_digest",
    "method",
    "corpus_sha256",
    "top_logprobs",
    "items",
    "producer",
    "text_tier",
];

/// `kl record` output.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub schema: String,
    pub tool: ToolInfo,
    pub created_utc: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_digest: Option<String>,
    /// [`PROMPT_LOGPROBS`] or [`ECHO`].
    pub method: String,
    pub corpus_sha256: String,
    /// Alternatives asked for at each position.
    pub top_logprobs: u32,
    pub items: Vec<Item>,
    /// Who computed these logprobs and how; absent in records written before it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub producer: Option<Producer>,
    /// The scored corpus's text tier; absent: public.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_tier: Option<Tier>,
    /// Top-level keys of the file outside [`RECORD_FIELDS`], listed by [`io::read_record`] so a comparison says they
    /// were not read instead of dropping them unseen.
    #[serde(skip)]
    pub unknown_fields: Vec<String>,
}

impl Record {
    /// Deterministic SHA-256 fingerprint of this record's scored distributions (`corpus_sha256`, `top_logprobs`, and
    /// all item positions/logprobs), independent of timestamps, labels, and host metadata. Used by `kl diff` to
    /// guarantee two candidate comparisons were measured against the exact same reference distributions.
    pub fn distributions_sha256(&self) -> String {
        let payload = json!({
            "corpus_sha256": &self.corpus_sha256,
            "top_logprobs": self.top_logprobs,
            "items": &self.items,
        });
        format!("sha256:{}", hex::encode(Sha256::digest(sampled::canonical_json(&payload))))
    }
}

/// What sonde knows of the producer of a record it scores: the execution path, and the engine as the server names
/// it (`owned_by` of the model on `/v1/models`, `version` on `/version` as vLLM serves it), each only when reported.
async fn producer(ctx: &Ctx, method: &str) -> Producer {
    let engine = match ctx.client.get("/models", false).await {
        Ok((200, v)) => v["data"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|m| m["id"].as_str() == Some(ctx.client.model.as_str()))
            .and_then(|m| m["owned_by"].as_str())
            .map(str::to_string),
        _ => None,
    };
    let engine_version = match ctx.client.get("/version", true).await {
        Ok((200, v)) => v["version"].as_str().map(str::to_string),
        _ => None,
    };
    Producer { engine, engine_version, execution: Some(method.into()), ..Default::default() }
}

/// The request that scores `text` by `method`: one generated token, greedy.
fn request(model: &str, text: &str, method: &str, k: u32) -> Value {
    let mut b = json!({"model": model, "prompt": text, "max_tokens": 1, "temperature": 0, "stream": false});
    if method == PROMPT_LOGPROBS {
        b["prompt_logprobs"] = json!(k);
    } else {
        b["echo"] = json!(true);
        b["logprobs"] = json!(k);
    }
    b
}

fn ids_of(v: &Value) -> Option<Vec<u64>> {
    v.as_array()?.iter().map(Value::as_u64).collect()
}

/// vLLM's `choices[0].prompt_logprobs`: per prompt token, null (the first) or `{token_id: {logprob, rank,
/// decoded_token}}`, the top-k by rank plus the prompt token itself when it ranks below them. `ids` are the prompt's
/// token IDs when known; otherwise a token is known only where it ranked below the top-k (the one entry past them).
pub fn parse_prompt_logprobs(body: &Value, k: u32, ids: Option<&[u64]>) -> Option<Vec<Position>> {
    let list = body.pointer("/choices/0/prompt_logprobs")?.as_array()?;
    if list.len() < 2 {
        return None;
    }
    let ids = ids.filter(|ids| ids.len() == list.len());
    let mut out = Vec::with_capacity(list.len());
    for (i, entry) in list.iter().enumerate() {
        let known = ids.map(|ids| ids[i]);
        let Some(map) = entry.as_object() else {
            out.push(Position { id: known, ..Default::default() });
            continue;
        };
        let mut entries: Vec<(u64, Option<u64>, Alt)> = Vec::with_capacity(map.len());
        for (key, v) in map {
            let id: u64 = key.parse().ok()?;
            let logprob = v.get("logprob")?.as_f64()?;
            let rank = v.get("rank").and_then(Value::as_u64);
            let text = v.get("decoded_token").and_then(Value::as_str).map(str::to_string);
            entries.push((id, rank, Alt { id: Some(id), text, logprob }));
        }
        entries.sort_by(|a, b| b.2.logprob.total_cmp(&a.2.logprob));
        let in_top = |rank: Option<u64>, at: usize| rank.map_or(at < k as usize, |r| r <= k as u64);
        let top: Vec<Alt> = entries
            .iter()
            .enumerate()
            .filter(|(at, e)| in_top(e.1, *at))
            .map(|(_, e)| e.2.clone())
            .take(k as usize)
            .collect();
        let below: Vec<&(u64, Option<u64>, Alt)> =
            entries.iter().enumerate().filter(|(at, e)| !in_top(e.1, *at)).map(|(_, e)| e).collect();
        let actual = known.or_else(|| (below.len() == 1).then(|| below[0].0));
        let own = actual.and_then(|a| entries.iter().find(|e| e.0 == a)).map(|e| &e.2);
        out.push(Position { id: actual, text: own.and_then(|a| a.text.clone()), logprob: own.map(|a| a.logprob), top });
    }
    Some(out)
}

/// The legacy completions `logprobs` of an `echo` request: `tokens`, `token_logprobs` and `top_logprobs` (text to
/// logprob) over the prompt, then the generated token. The prompt is the first `usage.prompt_tokens` entries.
pub fn parse_echo(body: &Value, k: u32) -> Option<Vec<Position>> {
    let lp = body.pointer("/choices/0/logprobs")?;
    let tokens = lp.get("tokens")?.as_array()?;
    let values = lp.get("token_logprobs")?.as_array()?;
    let tops = lp.get("top_logprobs")?.as_array()?;
    if tokens.len() != values.len() || tokens.len() != tops.len() {
        return None;
    }
    let prompt = body.pointer("/usage/prompt_tokens").and_then(Value::as_u64).map(|n| n as usize);
    let generated = body.pointer("/usage/completion_tokens").and_then(Value::as_u64).map(|n| n as usize);
    let n = match (prompt, generated) {
        (Some(p), _) if p <= tokens.len() => p,
        (Some(_), _) => return None,
        (None, Some(g)) if g < tokens.len() => tokens.len() - g,
        _ => tokens.len().saturating_sub(1),
    };
    if n < 2 {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut top: Vec<Alt> = match &tops[i] {
            Value::Object(m) => m
                .iter()
                .filter_map(|(t, v)| Some(Alt { id: None, text: Some(t.clone()), logprob: v.as_f64()? }))
                .collect(),
            _ => Vec::new(),
        };
        top.sort_by(|a, b| b.logprob.total_cmp(&a.logprob));
        top.truncate(k as usize);
        out.push(Position { id: None, text: tokens[i].as_str().map(str::to_string), logprob: values[i].as_f64(), top });
    }
    Some(out)
}

/// One corpus item scored by `method`: every position after the first with its top-k and its own token and logprob,
/// or `Ok(Err(reason))` when the response carried no prompt logprobs or left tokens unplaced.
async fn score(ctx: &Ctx, text: &str, method: &str, k: u32) -> Result<Result<Vec<Position>, String>, ApiError> {
    let req = request(&ctx.client.model, text, method, k);
    let positions = if method == PROMPT_LOGPROBS {
        // The prompt's token IDs place each position's own token when it ranks inside the top-k: vLLM's
        // return_token_ids (dropped on a 400 or 422), else /tokenize as the completions route encodes a prompt.
        let mut with_ids = req.clone();
        with_ids["return_token_ids"] = json!(true);
        let body = match ctx.client.post_json("/completions", &with_ids).await {
            Err(e) if matches!(e.status(), Some(400 | 422)) => ctx.client.post_json("/completions", &req).await?,
            other => other?,
        };
        let mut ids =
            ["/choices/0/prompt_token_ids", "/prompt_token_ids"].iter().find_map(|p| body.pointer(p).and_then(ids_of));
        if ids.is_none() {
            ids = ctx.client.tokenize_prompt(text).await.ok().and_then(|t| t.tokens);
        }
        parse_prompt_logprobs(&body, k, ids.as_deref())
    } else {
        parse_echo(&ctx.client.post_json("/completions", &req).await?, k)
    };
    let Some(ps) = positions else {
        return Ok(Err(format!("{method}: no prompt logprobs in the response")));
    };
    let unplaced = ps.iter().skip(1).filter(|p| p.top.is_empty() || p.logprob.is_none()).count();
    if unplaced > 0 {
        return Ok(Err(format!(
            "{method}: {unplaced} of {} prompt tokens came back without their top-k or their own logprob (no prompt \
             token IDs in the response, none from /tokenize)",
            ps.len() - 1
        )));
    }
    Ok(Ok(ps))
}

/// Scores the default frozen corpus (`CorpusPreset::default()`, i.e. `Extended`), one item at a time.
pub async fn record(
    ctx: &Ctx,
    k: u32,
    label: Option<String>,
    image_digest: Option<String>,
    prefer: Option<&str>,
) -> Result<Result<Record, String>, ApiError> {
    record_preset(ctx, CorpusPreset::default(), k, label, image_digest, prefer).await
}

/// Scores a built-in frozen corpus preset (`standard` or `extended`), one item at a time. The first item decides the
/// method: `prefer` first (a reference's, so a candidate scores the same way), then [`PROMPT_LOGPROBS`], then
/// [`ECHO`]. `Ok(Err(reason))` when the server offers no teacher-forced prompt logprobs; transport and server errors
/// are `Err`.
pub async fn record_preset(
    ctx: &Ctx,
    preset: CorpusPreset,
    k: u32,
    label: Option<String>,
    image_digest: Option<String>,
    prefer: Option<&str>,
) -> Result<Result<Record, String>, ApiError> {
    record_preset_concurrent(ctx, preset, k, label, image_digest, prefer, 1).await
}

/// Like [`record_preset`], scoring items after the first with up to `concurrency` in-flight `/v1/completions`
/// requests (preserving exact item order). Keep `concurrency = 1` for strictly batch-invariant reference captures.
pub async fn record_preset_concurrent(
    ctx: &Ctx,
    preset: CorpusPreset,
    k: u32,
    label: Option<String>,
    image_digest: Option<String>,
    prefer: Option<&str>,
    concurrency: usize,
) -> Result<Result<Record, String>, ApiError> {
    let corpus = preset_items(preset);
    let mut methods = vec![PROMPT_LOGPROBS, ECHO];
    if let Some(p) = prefer.filter(|p| *p == ECHO) {
        methods = vec![p, PROMPT_LOGPROBS];
    }
    let (first_id, first_category, first_text) = corpus[0];
    let mut tried = Vec::new();
    let mut chosen = None;
    for m in methods {
        match score(ctx, first_text, m, k).await {
            Ok(Ok(ps)) => {
                chosen = Some((m, ps));
                break;
            }
            Ok(Err(reason)) => tried.push(reason),
            Err(e) if matches!(e.status(), Some(404 | 405 | 501)) => {
                return Ok(Err(format!(
                    "the server has no /v1/completions route (HTTP {}): teacher-forced KL scores the corpus there; a \
                     chat-only server can be compared on greedy output with `identity`",
                    e.status().unwrap_or_default()
                )));
            }
            Err(e) if matches!(e.status(), Some(400 | 422)) => tried.push(format!("{m}: refused ({e})")),
            Err(e) => return Err(e),
        }
    }
    let Some((method, first)) = chosen else {
        return Ok(Err(format!(
            "no teacher-forced prompt logprobs on /v1/completions ({}): KL needs the model's distribution at every corpus \
             token; a server without them can be compared on greedy output with `identity`",
            tried.join("; ")
        )));
    };
    let mut items = vec![Item { id: first_id.into(), category: first_category.into(), positions: first }];
    let conc = concurrency.max(1);
    if conc == 1 {
        for (id, category, text) in &corpus[1..] {
            match score(ctx, text, method, k).await? {
                Ok(positions) => items.push(Item { id: (*id).into(), category: (*category).into(), positions }),
                Err(reason) => return Ok(Err(format!("{id}: {reason}"))),
            }
        }
    } else {
        use futures_util::stream::{self, StreamExt};
        let rest: Vec<Result<Result<Item, String>, ApiError>> = stream::iter(corpus[1..].iter())
            .map(|(id, category, text)| async move {
                match score(ctx, text, method, k).await? {
                    Ok(positions) => Ok(Ok(Item { id: (*id).into(), category: (*category).into(), positions })),
                    Err(reason) => Ok(Err(format!("{id}: {reason}"))),
                }
            })
            .buffered(conc)
            .collect()
            .await;
        for res in rest {
            match res? {
                Ok(item) => items.push(item),
                Err(reason) => return Ok(Err(reason)),
            }
        }
    }
    Ok(Ok(Record {
        schema: SCHEMA.into(),
        tool: ToolInfo::default(),
        created_utc: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        model: ctx.client.model.clone(),
        label,
        image_digest,
        method: method.into(),
        corpus_sha256: preset_sha256(preset),
        top_logprobs: k,
        items,
        producer: Some(producer(ctx, method).await),
        text_tier: None,
        unknown_fields: Vec::new(),
    }))
}

/// Scores one item from a sampled corpus by teacher-forcing `[prompt_token_ids..., completion_token_ids...]` through
/// `/v1/completions` with `prompt_logprobs = k` and keeping only the completion positions.
async fn score_sampled_item(ctx: &Ctx, it: &sampled::SampledItem, k: u32) -> Result<Result<Item, String>, ApiError> {
    let mut full_ids = Vec::with_capacity(it.prompt_token_ids.len() + it.completion_token_ids.len());
    full_ids.extend_from_slice(&it.prompt_token_ids);
    full_ids.extend_from_slice(&it.completion_token_ids);
    let req = json!({
        "model": ctx.client.model,
        "prompt": full_ids,
        "max_tokens": 1,
        "temperature": 0,
        "stream": false,
        "prompt_logprobs": k,
    });
    let body = match ctx.client.post_json("/completions", &req).await {
        Ok(b) => b,
        Err(e) if matches!(e.status(), Some(404 | 405 | 501)) => {
            return Ok(Err(format!(
                "the server has no /v1/completions route (HTTP {}): teacher-forced KL needs /v1/completions with \
                 prompt_logprobs",
                e.status().unwrap_or_default()
            )));
        }
        Err(e) if matches!(e.status(), Some(400 | 422)) => {
            return Ok(Err(format!("{}: /v1/completions refused token-ID prompt_logprobs ({e})", it.id)));
        }
        Err(e) => return Err(e),
    };
    let Some(all_pos) = parse_prompt_logprobs(&body, k, Some(&full_ids)) else {
        return Ok(Err(format!("{}: prompt_logprobs missing or malformed in response", it.id)));
    };
    if all_pos.len() != full_ids.len() {
        return Ok(Err(format!(
            "{}: expected {} prompt_logprobs positions, got {}",
            it.id,
            full_ids.len(),
            all_pos.len()
        )));
    }
    let comp_pos: Vec<Position> = all_pos.into_iter().skip(it.prompt_token_ids.len()).collect();
    let unplaced = comp_pos.iter().filter(|p| p.top.is_empty() || p.logprob.is_none()).count();
    if unplaced > 0 {
        return Ok(Err(format!(
            "{}: {unplaced} of {} completion positions lacked their own logprob or top-k",
            it.id,
            comp_pos.len()
        )));
    }
    let category = if it.thinking && !it.category.ends_with("-think") {
        format!("{}-think", it.category)
    } else {
        it.category.clone()
    };
    Ok(Ok(Item { id: it.id.clone(), category, positions: comp_pos }))
}

/// Scores a sampled corpus (from `kl sample` or compatible tools) by teacher-forcing `[prompt_token_ids...,
/// completion_token_ids...]` through `/v1/completions` with `prompt_logprobs = k` and keeping only the completion
/// positions. Every server sees identical token IDs at the same depth.
pub async fn record_sampled(
    ctx: &Ctx,
    corpus: &sampled::SampledCorpus,
    k: u32,
    label: Option<String>,
    image_digest: Option<String>,
) -> Result<Result<Record, String>, ApiError> {
    record_sampled_concurrent(ctx, corpus, k, label, image_digest, 1).await
}

/// Like [`record_sampled`], scoring items with up to `concurrency` in-flight requests (auto-clamped to `1` when any
/// item has `>= 16_384` total tokens so deep KV prefills never contend). Preserves exact item order.
pub async fn record_sampled_concurrent(
    ctx: &Ctx,
    corpus: &sampled::SampledCorpus,
    k: u32,
    label: Option<String>,
    image_digest: Option<String>,
    concurrency: usize,
) -> Result<Result<Record, String>, ApiError> {
    let has_deep = corpus.items.iter().any(|it| it.prompt_token_ids.len() + it.completion_token_ids.len() >= 16_384);
    let conc = if has_deep { 1 } else { concurrency.max(1) };
    let mut items = Vec::with_capacity(corpus.items.len());
    if conc == 1 {
        for it in &corpus.items {
            match score_sampled_item(ctx, it, k).await? {
                Ok(item) => items.push(item),
                Err(reason) => return Ok(Err(reason)),
            }
        }
    } else {
        use futures_util::stream::{self, StreamExt};
        let scored: Vec<Result<Result<Item, String>, ApiError>> =
            stream::iter(corpus.items.iter()).map(|it| score_sampled_item(ctx, it, k)).buffered(conc).collect().await;
        for res in scored {
            match res? {
                Ok(item) => items.push(item),
                Err(reason) => return Ok(Err(reason)),
            }
        }
    }
    Ok(Ok(Record {
        schema: SCHEMA.into(),
        tool: ToolInfo::default(),
        created_utc: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        model: ctx.client.model.clone(),
        label,
        image_digest,
        method: PROMPT_LOGPROBS.into(),
        corpus_sha256: corpus.corpus_sha256.clone(),
        top_logprobs: k,
        items,
        producer: Some(producer(ctx, PROMPT_LOGPROBS).await),
        text_tier: corpus.text_tier,
        unknown_fields: Vec::new(),
    }))
}

/// Configuration for anytime-valid early stopping during `kl score --early-stop`.
#[derive(Debug, Clone, Copy)]
pub struct EarlyStopConfig {
    /// Anytime-valid Type-I error budget $\alpha \in (0, 0.5]$ for the betting e-process.
    pub alpha: f64,
    /// Minimum items scored before an e-process rejection can abort (deterministic impossibility can abort at item 1).
    pub min_items: usize,
}

impl Default for EarlyStopConfig {
    fn default() -> Self {
        Self { alpha: crate::stats::eprocess::DEFAULT_ALPHA, min_items: crate::stats::eprocess::DEFAULT_MIN_ITEMS }
    }
}

/// Result of [`score_early_stop`]: the scored candidate record (full or partial), its comparison, and stop details.
#[derive(Debug, Clone)]
pub struct EarlyStopOutcome {
    pub record: Record,
    pub comparison: Comparison,
    pub stopped_early: bool,
    pub items_scored: usize,
    pub total_items: usize,
    pub stop_reason: Option<String>,
}

/// Score a server against `reference` item-by-item with exact deterministic fail-fast bounds plus an anytime-valid
/// empirical-Bernstein betting e-process (`src/stats/eprocess.rs`). Never certifies `PASS` early on incomplete
/// coverage: healthy candidates always score the full corpus, while broken quant/kernel candidates abort as `FAIL`
/// after only a few items.
#[allow(clippy::too_many_arguments)]
pub async fn score_early_stop(
    ctx: &Ctx,
    reference: &Record,
    corpus: Option<&sampled::SampledCorpus>,
    preset: CorpusPreset,
    label: Option<String>,
    image_digest: Option<String>,
    thresholds: Thresholds,
    cfg: EarlyStopConfig,
) -> Result<Result<EarlyStopOutcome, String>, ApiError> {
    use crate::stats::eprocess::BettingEProcess;
    use sha2::Digest as _;

    if let Err(e) = thresholds.validate() {
        return Ok(Err(e));
    }
    if !thresholds.is_judged() {
        return Ok(Err("--early-stop requires --max-kl, --min-top1, --max-tv, or --max-cvar1-tv".into()));
    }
    if !(cfg.alpha.is_finite() && cfg.alpha > 0.0 && cfg.alpha <= 0.5) {
        return Ok(Err(format!("--early-stop-alpha must be in (0, 0.5], got {}", cfg.alpha)));
    }

    let k = reference.top_logprobs.max(MIN_TOP_LOGPROBS);
    let total_items = match corpus {
        Some(c) => c.items.len(),
        None => preset_items(preset).len(),
    };
    let total_ref_positions: usize =
        reference.items.iter().flat_map(|it| &it.positions).filter(|p| !p.top.is_empty()).count();
    let avg_pos =
        if total_items > 0 && total_ref_positions > 0 { total_ref_positions as f64 / total_items as f64 } else { 1.0 };
    let max_weight = reference
        .items
        .iter()
        .map(|it| it.positions.iter().filter(|p| !p.top.is_empty()).count() as f64 / avg_pos)
        .fold(1.0_f64, f64::max);

    // Split alpha across active e-processes (Bonferroni union bound) so simultaneous threshold testing
    // still controls overall anytime false-alarm probability <= cfg.alpha.
    let active_eps = usize::from(thresholds.max_kl.is_some())
        + usize::from(thresholds.min_top1.is_some())
        + usize::from(thresholds.max_tv.is_some());
    let ep_alpha = if active_eps >= 2 { cfg.alpha / active_eps as f64 } else { cfg.alpha };

    let mut kl_ep = thresholds
        .max_kl
        .and_then(|m| BettingEProcess::upper_kl(m, ep_alpha, cfg.min_items))
        .map(|ep| ep.with_population_size(total_items));
    let mut t1_ep = thresholds
        .min_top1
        .and_then(|m| BettingEProcess::lower_rate(m, ep_alpha, cfg.min_items))
        .map(|ep| ep.with_population_size(total_items));
    let mut tv_ep = thresholds
        .max_tv
        .and_then(|m| BettingEProcess::upper_rate(m, ep_alpha, cfg.min_items))
        .map(|ep| ep.with_population_size(total_items));

    // Fresh per-run random Fisher-Yates shuffle over corpus indices so the without-replacement e-process's
    // Ville Type-I guarantee holds across runs (never frozen to one fixed permutation for a built-in corpus);
    // the chosen seed is logged for reproducibility and original order is restored before Record output.
    let mut order: Vec<usize> = (0..total_items).collect();
    let mut seed_bytes = [0u8; 8];
    let shuffle_seed = if getrandom::fill(&mut seed_bytes).is_ok() {
        u64::from_le_bytes(seed_bytes)
    } else {
        let digest = sha2::Sha256::digest(reference.corpus_sha256.as_bytes());
        u64::from_le_bytes(digest[..8].try_into().unwrap_or([0; 8]))
    };
    if total_items > 1 {
        let mut state = shuffle_seed;
        for i in (1..order.len()).rev() {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let j = ((z ^ (z >> 31)) as usize) % (i + 1);
            order.swap(i, j);
        }
        eprintln!("[kl early-stop] permutation seed=0x{shuffle_seed:016x} ({total_items} items)");
    }

    let mut kl_sum_total = 0.0_f64;
    let mut tv_sum_total = 0.0_f64;
    let mut all_tvs_seen: Vec<f64> = Vec::with_capacity(total_ref_positions);
    let mut top1_misses_total = 0usize;
    let mut scored_pairs: Vec<(usize, Item)> = Vec::with_capacity(total_items);
    let mut stop_reason: Option<String> = None;
    let mut chosen_method = PROMPT_LOGPROBS.to_string();

    let preset_list = preset_items(preset);
    for (step, &idx) in order.iter().enumerate() {
        let cand_item = match corpus {
            Some(c) => match score_sampled_item(ctx, &c.items[idx], k).await? {
                Ok(it) => it,
                Err(reason) => return Ok(Err(reason)),
            },
            None => {
                let (id, cat, text) = preset_list[idx];
                if step == 0 {
                    let mut methods = vec![PROMPT_LOGPROBS, ECHO];
                    if reference.method == ECHO {
                        methods = vec![ECHO, PROMPT_LOGPROBS];
                    }
                    let mut tried = Vec::new();
                    let mut got = None;
                    for m in methods {
                        match score(ctx, text, m, k).await {
                            Ok(Ok(ps)) => {
                                chosen_method = m.into();
                                got = Some(ps);
                                break;
                            }
                            Ok(Err(reason)) => tried.push(reason),
                            Err(e) if matches!(e.status(), Some(404 | 405 | 501)) => {
                                return Ok(Err(format!(
                                    "the server has no /v1/completions route (HTTP {}): teacher-forced KL needs \
                                     /v1/completions with prompt_logprobs",
                                    e.status().unwrap_or_default()
                                )));
                            }
                            Err(e) if matches!(e.status(), Some(400 | 422)) => {
                                tried.push(format!("{m}: refused ({e})"));
                            }
                            Err(e) => return Err(e),
                        }
                    }
                    let Some(positions) = got else {
                        return Ok(Err(format!("no teacher-forced prompt logprobs ({})", tried.join("; "))));
                    };
                    Item { id: id.into(), category: cat.into(), positions }
                } else {
                    match score(ctx, text, &chosen_method, k).await? {
                        Ok(positions) => Item { id: id.into(), category: cat.into(), positions },
                        Err(reason) => return Ok(Err(format!("{id}: {reason}"))),
                    }
                }
            }
        };

        // Score this item immediately against its matching reference item.
        if let Some(ri) = reference.items.iter().find(|r| r.id == cand_item.id)
            && ri.positions.len() == cand_item.positions.len()
        {
            let use_ids = ri.positions.iter().flat_map(|p| &p.top).all(|a| a.id.is_some())
                && cand_item.positions.iter().flat_map(|p| &p.top).all(|a| a.id.is_some());
            let mut item_kl_sum = 0.0_f64;
            let mut item_tv_sum = 0.0_f64;
            let mut item_t1_miss = 0usize;
            let mut item_scored = 0usize;
            for (a, b) in ri.positions.iter().zip(&cand_item.positions) {
                if a.top.is_empty() || b.top.is_empty() {
                    continue;
                }
                let (Some(p), Some(q)) =
                    (distribution(&a.top, k as usize, use_ids), distribution(&b.top, k as usize, use_ids))
                else {
                    continue;
                };
                let (Some(d), Some(tm)) = (kl_divergence(&p.probs, &q.probs), tv_distance(&p, &q)) else { continue };
                let same1 = p.probs.first().map(|x| &x.0) == q.probs.first().map(|x| &x.0);
                item_kl_sum += d;
                item_tv_sum += tm.tv_lower;
                all_tvs_seen.push(tm.tv_lower);
                if !same1 {
                    item_t1_miss += 1;
                }
                item_scored += 1;
            }
            if item_scored > 0 {
                kl_sum_total += item_kl_sum;
                tv_sum_total += item_tv_sum;
                top1_misses_total += item_t1_miss;
                let item_mean_kl = item_kl_sum / item_scored as f64;
                let item_mean_tv = item_tv_sum / item_scored as f64;
                let item_top1 = 1.0 - item_t1_miss as f64 / item_scored as f64;
                let item_weight = item_scored as f64 / avg_pos;
                let e_kl = kl_ep.as_mut().map(|ep| ep.observe_weighted(item_mean_kl, item_weight, max_weight));
                let e_t1 = t1_ep.as_mut().map(|ep| ep.observe_weighted(item_top1, item_weight, max_weight));
                let e_tv = tv_ep.as_mut().map(|ep| ep.observe_weighted(item_mean_tv, item_weight, max_weight));
                let mut e_parts = Vec::new();
                if let Some(a) = e_kl {
                    e_parts.push(format!("e_kl={a:.1}"));
                }
                if let Some(b) = e_t1 {
                    e_parts.push(format!("e_top1={b:.1}"));
                }
                if let Some(c) = e_tv {
                    e_parts.push(format!("e_tv={c:.1}"));
                }
                let e_tag = if e_parts.is_empty() { String::new() } else { format!("  {}", e_parts.join("  ")) };
                let done = step + 1;
                eprintln!(
                    "[kl {done}/{total_items}] {}  mean_kl={item_mean_kl:.4}  tv={:.2}%  top1={:.1}%{e_tag}",
                    cand_item.id,
                    item_mean_tv * 100.0,
                    item_top1 * 100.0
                );

                if done < total_items {
                    if let Some(max_kl) = thresholds.max_kl
                        && total_ref_positions > 0
                        && kl_sum_total > max_kl * total_ref_positions as f64
                    {
                        let min_possible = kl_sum_total / total_ref_positions as f64;
                        stop_reason = Some(format!(
                            "early-stopped FAIL after {done}/{total_items} items (deterministic): cumulative KL \
                             already guarantees full-corpus mean KL >= {min_possible:.4} > --max-kl {max_kl}"
                        ));
                    } else if let Some(min_top1) = thresholds.min_top1
                        && total_ref_positions > 0
                        && (top1_misses_total as f64) > (1.0 - min_top1) * total_ref_positions as f64
                    {
                        let max_possible = 1.0 - top1_misses_total as f64 / total_ref_positions as f64;
                        stop_reason = Some(format!(
                            "early-stopped FAIL after {done}/{total_items} items (deterministic): {top1_misses_total} \
                             top-1 misses already cap full-corpus top-1 <= {:.2} % < --min-top1 {min_top1}",
                            max_possible * 100.0
                        ));
                    } else if let Some(max_tv) = thresholds.max_tv
                        && total_ref_positions > 0
                        && tv_sum_total > max_tv * total_ref_positions as f64
                    {
                        let min_possible = tv_sum_total / total_ref_positions as f64;
                        stop_reason = Some(format!(
                            "early-stopped FAIL after {done}/{total_items} items (deterministic): cumulative TV \
                             already guarantees full-corpus mean TV >= {:.2} % > --max-tv {:.2} %",
                            min_possible * 100.0,
                            max_tv * 100.0
                        ));
                    } else if let Some(max_cvar1) = thresholds.max_cvar1_tv
                        && total_ref_positions > 0
                    {
                        // Adding more items can never reduce the sum of the k_full largest TVs: if the top k_full
                        // positions already average above max_cvar1, full-corpus CVaR 1% is guaranteed to breach.
                        let k_full =
                            ((total_ref_positions as f64 * 0.01).ceil() as usize).clamp(1, total_ref_positions);
                        if let Some(min_cvar1) = top_k_mean_over_denom(&all_tvs_seen, k_full)
                            && min_cvar1 > max_cvar1
                        {
                            stop_reason = Some(format!(
                                "early-stopped FAIL after {done}/{total_items} items (deterministic): worst {k_full} \
                                 positions already guarantee full-corpus CVaR 1% TV >= {:.2} % > --max-cvar1-tv {:.2} %",
                                min_cvar1 * 100.0,
                                max_cvar1 * 100.0
                            ));
                        }
                    }
                    if stop_reason.is_none() {
                        if let Some(ref ep) = kl_ep
                            && ep.rejected()
                        {
                            stop_reason = Some(format!(
                                "early-stopped FAIL after {done}/{total_items} items (anytime-valid e-process: \
                                 E={:.1} >= {:.1} at alpha={}, mean KL exceeds --max-kl {})",
                                ep.e_value(),
                                ep.rejection_level(),
                                ep.alpha(),
                                ep.threshold()
                            ));
                        } else if let Some(ref ep) = t1_ep
                            && ep.rejected()
                        {
                            stop_reason = Some(format!(
                                "early-stopped FAIL after {done}/{total_items} items (anytime-valid e-process: \
                                 E={:.1} >= {:.1} at alpha={}, top-1 below --min-top1 {})",
                                ep.e_value(),
                                ep.rejection_level(),
                                ep.alpha(),
                                ep.threshold()
                            ));
                        } else if let Some(ref ep) = tv_ep
                            && ep.rejected()
                        {
                            stop_reason = Some(format!(
                                "early-stopped FAIL after {done}/{total_items} items (anytime-valid e-process: \
                                 E={:.1} >= {:.1} at alpha={}, mean TV exceeds --max-tv {})",
                                ep.e_value(),
                                ep.rejection_level(),
                                ep.alpha(),
                                ep.threshold()
                            ));
                        }
                    }
                }
            }
        }

        scored_pairs.push((idx, cand_item));
        if stop_reason.is_some() {
            break;
        }
    }

    scored_pairs.sort_by_key(|(idx, _)| *idx);
    let scored_items: Vec<Item> = scored_pairs.into_iter().map(|(_, it)| it).collect();
    let items_scored = scored_items.len();
    let stopped_early = stop_reason.is_some();
    let mut record = Record {
        schema: SCHEMA.into(),
        tool: ToolInfo::default(),
        created_utc: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        model: ctx.client.model.clone(),
        label,
        image_digest,
        method: chosen_method.clone(),
        corpus_sha256: reference.corpus_sha256.clone(),
        top_logprobs: k,
        items: scored_items,
        producer: Some(producer(ctx, &chosen_method).await),
        text_tier: reference.text_tier,
        unknown_fields: Vec::new(),
    };
    let mut ref_used = reference.clone();
    if stopped_early {
        let kept_ids: std::collections::BTreeSet<&str> = record.items.iter().map(|it| it.id.as_str()).collect();
        ref_used.items.retain(|it| kept_ids.contains(it.id.as_str()));
    }
    let mut comparison = match compare(&ref_used, &record, thresholds) {
        Ok(c) => c,
        Err(e) => return Ok(Err(e)),
    };
    if stopped_early {
        // Mark truncated records and comparisons distinctly so partial runs can never masquerade as full coverage.
        let partial_sha = format!("partial:{items_scored}/{total_items}:{}", reference.corpus_sha256);
        record.corpus_sha256 = partial_sha.clone();
        comparison.corpus_sha256 = partial_sha;
        comparison.notes.push(format!("early-stop permutation seed=0x{shuffle_seed:016x}"));
    }
    if let Some(ref why) = stop_reason {
        comparison.status = Status::Fail;
        comparison.notes.push(why.clone());
        if comparison.breaches.is_empty() {
            comparison.breaches.push(why.clone());
        }
    }
    Ok(Ok(EarlyStopOutcome { record, comparison, stopped_early, items_scored, total_items, stop_reason }))
}

/// `kl compare` limits; each one absent is not judged.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Thresholds {
    /// The highest accepted mean KL, in nats.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_kl: Option<f64>,
    /// The lowest accepted top-1 agreement, a fraction in [0, 1].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_top1: Option<f64>,
    /// The highest accepted mean Total Variation distance, a fraction in [0, 1] (0.05 for 5 %).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tv: Option<f64>,
    /// The highest accepted CVaR 1 % Total Variation distance, a fraction in [0, 1] (0.40 for 40 %).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cvar1_tv: Option<f64>,
}

impl Thresholds {
    pub fn is_judged(&self) -> bool {
        self.max_kl.is_some() || self.min_top1.is_some() || self.max_tv.is_some() || self.max_cvar1_tv.is_some()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.max_kl.is_some_and(|m| !m.is_finite() || m < 0.0) {
            return Err("--max-kl must be a finite number of nats, at least 0".into());
        }
        if self.min_top1.is_some_and(|m| !(0.0..=1.0).contains(&m)) {
            return Err("--min-top1 must be a fraction in [0, 1] (0.95 for 95 %)".into());
        }
        if self.max_tv.is_some_and(|m| !(0.0..=1.0).contains(&m)) {
            return Err("--max-tv must be a fraction in [0, 1] (0.05 for 5 %)".into());
        }
        if self.max_cvar1_tv.is_some_and(|m| !(0.0..=1.0).contains(&m)) {
            return Err("--max-cvar1-tv must be a fraction in [0, 1] (0.40 for 40 %)".into());
        }
        Ok(())
    }
}

/// Sequence-level (item-level) bootstrap standard errors (`±` SE across 200 deterministic resamples over items,
/// treating each prompt/continuation as the independent sampling unit rather than autocorrelated tokens).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BootstrapSe {
    pub items: usize,
    pub resamples: usize,
    pub mean_kl: f64,
    pub mean_tv: f64,
    pub cvar10_tv: f64,
    pub cvar1_tv: f64,
}

/// One token as shown in a report: its text, else its ID; on the raw tier its ID only, since the text is private.
fn shown(id: Option<u64>, text: Option<&str>, raw: bool) -> String {
    match (text.filter(|_| !raw), id) {
        (Some(t), _) => t.to_string(),
        (None, Some(i)) => format!("#{i}"),
        (None, None) => "?".into(),
    }
}

/// An alternative and its probability, as listed beside a diverging position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Shown {
    pub token: String,
    pub prob: f64,
}

/// A position among those diverging most.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Worst {
    pub item: String,
    pub category: String,
    pub position: usize,
    pub kl: f64,
    /// The corpus token at this position, and the text of the tokens before it (absent on the raw tier).
    pub token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
    pub reference_top: Vec<Shown>,
    pub candidate_top: Vec<Shown>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoryStats {
    pub category: String,
    pub positions: usize,
    pub mean_kl: f64,
    pub top1_agreement: f64,
    /// Mean Total Variation distance over this category's positions (`[0, 1]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_tv: Option<f64>,
    /// Mean TV on the worst 10 % of this category's positions (`[0, 1]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cvar10_tv: Option<f64>,
    /// Mean TV on the worst 1 % of this category's positions (`[0, 1]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cvar1_tv: Option<f64>,
    /// Positions in this category where the reference's top-1 probability was >= [`HIGH_CONF_THRESHOLD`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high_conf_positions: Option<usize>,
    /// High-confidence positions where the candidate's top-1 token disagreed with the reference's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high_conf_flips: Option<usize>,
    /// Positions where the reference's top-1 token led its runner-up by >= [`MARGIN_CONF_NATS`] (1 nat).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_conf_positions: Option<usize>,
    /// Margin-confident positions where the candidate's top-1 token disagreed with the reference's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_conf_flips: Option<usize>,
}

/// KL grouped by prompt token length (`short (<128)` vs `long (>=128)`), catching thresholded prefill bugs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LengthBucketStats {
    pub bucket: String,
    pub positions: usize,
    pub mean_kl: f64,
    pub top1_agreement: f64,
}

/// KL grouped by 1-based scored token position within each item (`pos 1..5`, `pos 6..15`, `pos 16..50`, `pos 51+`),
/// isolating startup-boundary / missing-BOS artifacts from steady-state divergence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PositionBucketStats {
    pub bucket: String,
    pub positions: usize,
    pub mean_kl: f64,
    pub max_kl: f64,
    pub top1_agreement: f64,
}

/// Hesitation / backtracking discourse-marker drift (Lotfi et al., arXiv:2606.00206): quantized reasoning models
/// tend to shift probability mass onto hesitation tokens ("wait", "but", "alternatively", ...) at high-entropy
/// positions, inflating chain-of-thought length while degrading accuracy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HesitationStats {
    pub positions: usize,
    pub mean_kl: f64,
    pub ref_mass: f64,
    pub cand_mass: f64,
    pub delta_mass: f64,
    pub mass_ratio: f64,
}

/// Normalized hesitation / backtracking markers linked to quantized reasoning overthinking (Lotfi et al., 2026).
const HESITATION_MARKERS: [&str; 10] =
    ["wait", "but", "however", "actually", "alternatively", "hmm", "instead", "hold", "recheck", "oops"];

/// Returns `true` when `raw` (a single subword token string) normalizes to one of [`HESITATION_MARKERS`].
pub fn is_hesitation_token(raw: &str) -> bool {
    let trimmed = raw
        .trim_matches(|c: char| c.is_whitespace() || c == '\u{2581}' || c == '\u{0120}' || c.is_ascii_punctuation())
        .to_ascii_lowercase();
    HESITATION_MARKERS.contains(&trimmed.as_str())
}

/// Token-length cutoff separating short items from thresholded prefill kernels (e.g. `M >= 128`).
pub const LENGTH_BUCKET_CUTOFF: usize = 128;

/// `kl compare` output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Comparison {
    pub schema: String,
    pub need: String,
    /// FAIL: a threshold breached; WARN: a position after the first lacked logprobs on a side, or none compared;
    /// PASS otherwise (measured, not judged, without thresholds: see `thresholds`).
    pub status: Status,
    pub reference_model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_label: Option<String>,
    pub candidate_model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_image_digest: Option<String>,
    /// Canonical SHA-256 fingerprint of the reference record's scored distributions (`Record::distributions_sha256`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_record_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_image_digest: Option<String>,
    /// The records' producers as written, unknown keys included.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_producer: Option<Producer>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_producer: Option<Producer>,
    pub corpus_sha256: String,
    /// [method of the reference, method of the candidate].
    pub methods: [String; 2],
    /// Alternatives compared at each position: the smaller of the two records' top_logprobs.
    pub top_logprobs: u32,
    /// Alternatives matched by token ID, else by token text.
    pub matched_by: String,
    pub positions: usize,
    /// Positions after the first where either side had no logprobs.
    pub uncovered: usize,
    pub mean_kl: f64,
    pub p95_kl: f64,
    pub max_kl: f64,
    /// Guaranteed lower bound on mean full-vocabulary Total Variation distance in `[0, 1]`
    /// (`mean_tv <= TV_exact <= mean_tv_upper`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_tv: Option<f64>,
    /// Guaranteed upper bound on mean full-vocabulary Total Variation distance in `[0, 1]`
    /// (`1 - mean_i sum_{k in P_k ∩ Q_k} min(p_k, q_k)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_tv_upper: Option<f64>,
    /// Guaranteed lower bound on CVaR 10 % of Total Variation distance (`[0, 1]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cvar10_tv: Option<f64>,
    /// Guaranteed upper bound on CVaR 10 % of Total Variation distance (`[0, 1]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cvar10_tv_upper: Option<f64>,
    /// Guaranteed lower bound on CVaR 1 % of Total Variation distance (`[0, 1]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cvar1_tv: Option<f64>,
    /// Guaranteed upper bound on CVaR 1 % of Total Variation distance (`[0, 1]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cvar1_tv_upper: Option<f64>,
    /// Mean per-item overlap nats `mean_item sum_t -ln max(1 - TV_lower_t, 1e-6)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer_nats: Option<f64>,
    /// Mean probability mass retained inside the reference's top-k logprobs (`[0, 1]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_retained_mass: Option<f64>,
    /// Width of the mean top-k TV uncertainty interval (`mean_tv_upper - mean_tv` in `[0, 1]`):
    /// `mean_tv <= mean_tv_exact <= mean_tv + mean_tv_tail_bound`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_tv_tail_bound: Option<f64>,
    pub top1_agreement: f64,
    /// Mean share of the reference's top 5 tokens also in the candidate's top 5.
    pub top5_agreement: f64,
    /// Positions where the reference's top-1 probability was >= [`HIGH_CONF_THRESHOLD`] (0.90).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high_conf_positions: Option<usize>,
    /// High-confidence positions where the candidate's top-1 token disagreed with the reference's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high_conf_flips: Option<usize>,
    /// Share of high-confidence positions that flipped (`high_conf_flips / high_conf_positions`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high_conf_flip_rate: Option<f64>,
    /// Positions where the reference's top-1 led its runner-up by >= [`MARGIN_CONF_NATS`] (1.0 nat, `p1/p2 >= e`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_conf_positions: Option<usize>,
    /// Margin-confident positions where the candidate's top-1 disagreed with the reference's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_conf_flips: Option<usize>,
    /// Share of margin-confident positions that flipped (`margin_conf_flips / margin_conf_positions`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_conf_flip_rate: Option<f64>,
    /// Number of items with at least one scored position.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scored_items: Option<usize>,
    /// Number of scored items with zero top-1 (greedy) flips across all scored positions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub greedy_preserved_items: Option<usize>,
    /// Number of scored items that contained at least one margin-confident (`>= 1 nat`) position.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence_assessed_items: Option<usize>,
    /// Number of confidence-assessed items with zero margin-confident (`>= 1 nat`) flips.
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "preserved_items")]
    pub confidence_preserved_items: Option<usize>,
    /// Item-level bootstrap standard errors (`±` SE across 200 deterministic resamples over items).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap_se: Option<BootstrapSe>,
    /// Reference perplexity `exp(-mean(logprob))` over corpus tokens scored on both sides.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_ppl: Option<f64>,
    /// Candidate perplexity `exp(-mean(logprob))` over the same corpus tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_ppl: Option<f64>,
    /// Relative perplexity change `(candidate_ppl - reference_ppl) / reference_ppl * 100`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_ppl_pct: Option<f64>,
    /// Mean |logprob_ref - logprob_cand| of each corpus token, over the positions where both gave it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_abs_delta_logprob: Option<f64>,
    pub delta_positions: usize,
    pub categories: Vec<CategoryStats>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub length_buckets: Vec<LengthBucketStats>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub position_buckets: Vec<PositionBucketStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hesitation: Option<HesitationStats>,
    pub worst: Vec<Worst>,
    pub thresholds: Thresholds,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub breaches: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// The records' text tier; absent: public. A raw-tier report names tokens by ID only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_tier: Option<Tier>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Key {
    Id(u64),
    Text(String),
}

/// Validated top-k distribution at one position: `(key, probability)` pairs sorted most-likely first, plus an
/// optional upper bound on any unseen token's probability (`Some(kth_prob)` only when matching by exact token ID and
/// all `k` distinct token IDs were present).
struct ParsedDist {
    probs: Vec<(Key, f64)>,
    kth_cap: Option<f64>,
}

/// Validates a single position's scalar and top-k logprobs, rejecting non-finite, materially positive (`> MAX_LOGPROB`),
/// or super-unit (`sum > MAX_PROB_SUM`) probability distributions rather than silently normalizing corrupt inputs.
fn validate_position_logprobs(pos: &Position, k: usize, item_id: &str, pi: usize, side: &str) -> Result<(), String> {
    if let Some(lp) = pos.logprob
        && (!lp.is_finite() || lp > MAX_LOGPROB)
    {
        return Err(format!("invalid {side} logprob {lp} at {item_id} token {pi} (must be finite and <= 0)"));
    }
    let mut sum = 0.0_f64;
    for a in pos.top.iter().take(k) {
        if !a.logprob.is_finite() || a.logprob > MAX_LOGPROB {
            return Err(format!(
                "invalid {side} top-k logprob {} at {item_id} token {pi} (must be finite and <= 0)",
                a.logprob
            ));
        }
        let p = a.logprob.exp();
        if !p.is_finite() {
            return Err(format!("invalid {side} top-k probability at {item_id} token {pi}"));
        }
        sum += p;
    }
    if sum > MAX_PROB_SUM {
        return Err(format!("invalid {side} top-k probability sum {sum:.4} > {MAX_PROB_SUM} at {item_id} token {pi}"));
    }
    Ok(())
}

/// One side's top-k as validated [`ParsedDist`] (merged by key when two IDs decode alike), most likely first.
/// Rejects non-finite, positive (`> MAX_LOGPROB`), or super-unit (`sum > MAX_PROB_SUM`) distributions.
fn distribution(alts: &[Alt], k: usize, by_id: bool) -> Option<ParsedDist> {
    if k == 0 {
        return None;
    }
    let mut merged: BTreeMap<Key, f64> = BTreeMap::new();
    let mut raw_sum = 0.0_f64;
    for a in alts.iter().take(k) {
        if !a.logprob.is_finite() || a.logprob > MAX_LOGPROB {
            return None;
        }
        let p = a.logprob.exp();
        if !p.is_finite() {
            return None;
        }
        raw_sum += p;
        let key = if by_id { Key::Id(a.id?) } else { Key::Text(a.text.clone()?) };
        *merged.entry(key).or_insert(0.0) += p;
    }
    if merged.is_empty() || !raw_sum.is_finite() || raw_sum > MAX_PROB_SUM {
        return None;
    }
    let mut v: Vec<(Key, f64)> = merged.into_iter().collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    // Only bound unseen tokens by the k-th probability when we have k distinct token IDs (never on text fallback or
    // truncated lists, where an unseen token could exceed the smallest returned entry).
    let kth_cap = if by_id && v.len() == k { v.last().map(|x| x.1) } else { None };
    Some(ParsedDist { probs: v, kth_cap })
}

/// Forward KL(P || Q) over P's top-k and one bucket for the rest of each distribution. A P token missing from Q's top-k
/// gets at most Q's k-th probability, and at most an even share of the mass Q left outside its top-k; the remainder is
/// Q's tail bucket. Both bucketings sum to one, so the result is a proper divergence (never below zero). Returns
/// `None` if any probability or the resulting divergence is non-finite rather than silently collapsing NaN to `0.0`.
fn kl_divergence(p: &[(Key, f64)], q: &[(Key, f64)]) -> Option<f64> {
    if p.iter().any(|x| !x.1.is_finite() || x.1 < 0.0) || q.iter().any(|x| !x.1.is_finite() || x.1 < 0.0) {
        return None;
    }
    let p_sum: f64 = p.iter().map(|x| x.1).sum();
    let scale = if p_sum > 1.0 { 1.0 / p_sum } else { 1.0 };
    let p_tail = (1.0 - p_sum * scale).max(0.0);
    let q_raw_sum: f64 = q.iter().map(|x| x.1).sum();
    let q_scale = if q_raw_sum > 1.0 { 1.0 / q_raw_sum } else { 1.0 };
    let qs: HashMap<&Key, f64> = q.iter().map(|(k, v)| (k, *v * q_scale)).collect();
    let q_sum: f64 = (q_raw_sum * q_scale).min(1.0);
    let q_kth = q.last().map_or(0.0, |x| x.1 * q_scale);
    let missing = p.iter().filter(|(k, _)| !qs.contains_key(k)).count();
    let unseen = ((1.0 - q_sum) / (missing as f64 + 1.0)).min(q_kth);
    let mut covered = 0.0;
    let mut kl = 0.0;
    for (key, prob) in p {
        let pi = prob * scale;
        let qi = qs.get(key).copied().unwrap_or(unseen).max(FLOOR);
        covered += qi;
        if pi > 0.0 {
            kl += pi * (pi / qi).ln();
        }
    }
    if p_tail > 0.0 {
        kl += p_tail * (p_tail / (1.0 - covered).max(FLOOR)).ln();
    }
    kl.is_finite().then(|| kl.max(0.0))
}

#[derive(Debug, Clone, Copy)]
struct TvPosition {
    tv_lower: f64,
    tv_upper: f64,
    retained_mass: f64,
}

/// Exact tight lower and upper bounds `[tv_lower, tv_upper]` on full-vocabulary Total Variation distance from two
/// truncated top-k distributions `(P_k, Q_k)`:
///
/// Partition the vocabulary into `S = P_k ∩ Q_k`, `A = P_k \ Q_k`, `B = Q_k \ P_k`, and unseen tail `R`.
/// - Overlap on `S` is fixed: `O_S = sum_{i in S} min(p_i, q_i)`.
/// - On `A`, each `q_i <= q_cap` (`q_(k)` when `Q_k` has `k` distinct IDs, else `q_rest`), so `O_A <= min(C_A, q_rest)`
///   with `C_A = sum_{i in A} min(p_i, q_cap)`; symmetrically `O_B <= min(C_B, p_rest)` with `C_B = sum_{i in B} min(q_i, p_cap)`.
/// - Maximizing `O_S + O_A + O_B + O_R` subject to `O_R <= min(p_rest - p_B, q_rest - q_A)` yields the exact corner
///   optimum `O_max = O_S + min(p_rest + min(C_A, q_rest), q_rest + min(C_B, p_rest))`, so `tv_lower = 1 - O_max`.
/// - Minimizing overlap (disjoint unseen tails) gives `O_min = O_S`, so `tv_upper = 1 - O_S`.
///
/// Guaranteed `0 <= tv_lower <= TV_exact <= tv_upper <= 1`, symmetric, exact on full vocab, and never widens as `k`
/// increases.
fn tv_distance(p: &ParsedDist, q: &ParsedDist) -> Option<TvPosition> {
    if p.probs.iter().any(|x| !x.1.is_finite() || x.1 < 0.0) || q.probs.iter().any(|x| !x.1.is_finite() || x.1 < 0.0) {
        return None;
    }
    let p_sum: f64 = p.probs.iter().map(|x| x.1).sum();
    let p_scale = if p_sum > 1.0 { 1.0 / p_sum } else { 1.0 };
    let retained_mass = (p_sum * p_scale).clamp(0.0, 1.0);
    let p_rest = (1.0 - retained_mass).max(0.0);

    let q_sum: f64 = q.probs.iter().map(|x| x.1).sum();
    let q_scale = if q_sum > 1.0 { 1.0 / q_sum } else { 1.0 };
    let q_retained = (q_sum * q_scale).clamp(0.0, 1.0);
    let q_rest = (1.0 - q_retained).max(0.0);

    let p_cap = p.kth_cap.map_or(p_rest, |c| (c * p_scale).min(p_rest));
    let q_cap = q.kth_cap.map_or(q_rest, |c| (c * q_scale).min(q_rest));

    let qs: HashMap<&Key, f64> = q.probs.iter().map(|(k, v)| (k, *v * q_scale)).collect();
    let ps: HashMap<&Key, f64> = p.probs.iter().map(|(k, v)| (k, *v * p_scale)).collect();

    let mut o_s = 0.0_f64;
    let mut c_a = 0.0_f64;
    for (k, v) in &p.probs {
        let pi = *v * p_scale;
        if let Some(&qi) = qs.get(k) {
            o_s += pi.min(qi);
        } else {
            c_a += pi.min(q_cap);
        }
    }
    let mut c_b = 0.0_f64;
    for (k, v) in &q.probs {
        if !ps.contains_key(k) {
            let qi = *v * q_scale;
            c_b += qi.min(p_cap);
        }
    }
    let extra_overlap = (p_rest + c_a.min(q_rest)).min(q_rest + c_b.min(p_rest));
    let o_max = (o_s + extra_overlap).clamp(0.0, 1.0);
    let o_min = o_s.clamp(0.0, 1.0);
    let tv_lower = (1.0 - o_max).clamp(0.0, 1.0);
    let tv_upper = (1.0 - o_min).clamp(tv_lower, 1.0);
    (tv_lower.is_finite() && tv_upper.is_finite()).then_some(TvPosition { tv_lower, tv_upper, retained_mass })
}

/// Conditional Value-at-Risk: exact mean of the largest `ceil(alpha * n).clamp(1, n)` values in `O(n)` time.
pub fn cvar(values: &[f64], alpha: f64) -> Option<f64> {
    if values.is_empty() || !alpha.is_finite() || alpha <= 0.0 || alpha > 1.0 {
        return None;
    }
    let mut buf = values.to_vec();
    let k = ((buf.len() as f64 * alpha).ceil() as usize).clamp(1, buf.len());
    let idx = buf.len() - k;
    buf.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
    let sum: f64 = buf[idx..].iter().sum();
    let m = sum / k as f64;
    m.is_finite().then_some(m)
}

/// Lower bound on full-corpus CVaR over `k_full` tail positions using only the values seen so far:
/// `(sum of min(values.len(), k_full) largest values) / k_full`. Monotonic in new observations.
fn top_k_mean_over_denom(values: &[f64], k_full: usize) -> Option<f64> {
    if values.is_empty() || k_full == 0 {
        return None;
    }
    let sum: f64 = if values.len() <= k_full {
        values.iter().sum()
    } else {
        let mut buf = values.to_vec();
        let idx = buf.len() - k_full;
        buf.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
        buf[idx..].iter().sum()
    };
    let m = sum / k_full as f64;
    m.is_finite().then_some(m)
}

/// Deterministic item-level bootstrap standard errors over `item_pairs` (`(kl, tv)` per scored position of each item).
fn item_bootstrap_se(item_pairs: &[Vec<(f64, f64)>], resamples: usize) -> Option<BootstrapSe> {
    let m = item_pairs.len();
    if m < 2 || resamples < 2 {
        return None;
    }
    let mut state = BOOTSTRAP_SEED;
    let mut next_idx = || -> usize {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) as usize) % m
    };
    let total_cap: usize = item_pairs.iter().map(Vec::len).sum();
    let mut tv_buf: Vec<f64> = Vec::with_capacity(total_cap);
    let (mut b_kl, mut b_tv, mut b_c10, mut b_c1) = (
        Vec::with_capacity(resamples),
        Vec::with_capacity(resamples),
        Vec::with_capacity(resamples),
        Vec::with_capacity(resamples),
    );
    for _ in 0..resamples {
        tv_buf.clear();
        let mut kl_sum = 0.0_f64;
        let mut tv_sum = 0.0_f64;
        for _ in 0..m {
            for &(kl, tv) in &item_pairs[next_idx()] {
                kl_sum += kl;
                tv_sum += tv;
                tv_buf.push(tv);
            }
        }
        if tv_buf.is_empty() {
            continue;
        }
        let n = tv_buf.len() as f64;
        b_kl.push(kl_sum / n);
        b_tv.push(tv_sum / n);
        b_c10.push(cvar(&tv_buf, 0.10).unwrap_or(0.0));
        b_c1.push(cvar(&tv_buf, 0.01).unwrap_or(0.0));
    }
    let sd = |xs: &[f64]| -> Option<f64> { crate::stats::stdev(xs) };
    Some(BootstrapSe {
        items: m,
        resamples: b_kl.len(),
        mean_kl: sd(&b_kl)?,
        mean_tv: sd(&b_tv)?,
        cvar10_tv: sd(&b_c10)?,
        cvar1_tv: sd(&b_c1)?,
    })
}

/// Guaranteed lower bound on full-vocabulary Total Variation distance in `[0, 1]` for one position's top-k logprobs.
pub fn position_tv(reference: &[Alt], candidate: &[Alt], k: usize) -> Option<f64> {
    position_tv_bounds(reference, candidate, k).map(|(lo, _)| lo)
}

/// Guaranteed `[tv_lower, tv_upper]` enclosure on full-vocabulary Total Variation distance in `[0, 1]` for one position.
pub fn position_tv_bounds(reference: &[Alt], candidate: &[Alt], k: usize) -> Option<(f64, f64)> {
    if reference.is_empty() || candidate.is_empty() || k == 0 {
        return None;
    }
    let use_ids = reference.iter().all(|a| a.id.is_some()) && candidate.iter().all(|a| a.id.is_some());
    let p = distribution(reference, k, use_ids)?;
    let q = distribution(candidate, k, use_ids)?;
    tv_distance(&p, &q).map(|t| (t.tv_lower, t.tv_upper))
}

/// `<engine> <version> via <execution>` of a record, for the provenance note.
fn describe(r: &Record) -> String {
    let p = r.producer.as_ref();
    let engine = p.and_then(|p| p.engine.as_deref()).unwrap_or("an unnamed engine");
    let version = p.and_then(|p| p.engine_version.as_deref()).map(|v| format!(" {v}")).unwrap_or_default();
    format!("{engine}{version} via {}", Harness::of(p, &r.method).execution)
}

fn same_token(a: &Position, b: &Position) -> Option<bool> {
    match (a.id, b.id, &a.text, &b.text) {
        (Some(x), Some(y), _, _) => Some(x == y),
        (_, _, Some(x), Some(y)) => Some(x == y),
        _ => None,
    }
}

/// The tier two inputs share, or an error naming both: a public input never mixes with a private one.
pub fn same_tier(a: Option<Tier>, b: Option<Tier>, what: &str) -> Result<Option<Tier>, String> {
    let name = |t: Option<Tier>| match t {
        None => "public",
        Some(Tier::Raw) => "raw",
        Some(Tier::Synthetic) => "synthetic",
    };
    match a == b {
        true => Ok(a),
        false => Err(format!("{what}: text tiers differ ({} vs {})", name(a), name(b))),
    }
}

/// Compares a candidate record with a reference. Records of another corpus or tier, or tokenized differently
/// (another token count, or another token at any position where both name it), are not comparable: an error.
/// Forward KL(P_ref || P_cand) in nats for a single position's top-k logprobs, matching by token ID when both sides
/// carry IDs, else by token text.
pub fn position_kl(reference: &[Alt], candidate: &[Alt], k: usize) -> Option<f64> {
    if reference.is_empty() || candidate.is_empty() || k == 0 {
        return None;
    }
    let use_ids = reference.iter().all(|a| a.id.is_some()) && candidate.iter().all(|a| a.id.is_some());
    let p = distribution(reference, k, use_ids)?;
    let q = distribution(candidate, k, use_ids)?;
    kl_divergence(&p.probs, &q.probs)
}

/// Fast KL canary: scores only enough built-in corpus items to cover `max_positions` scored positions against a
/// reference [`Record`], then trims both records to those positions and compares them.
pub async fn canary(
    ctx: &Ctx,
    reference: &Record,
    max_positions: usize,
    thresholds: Thresholds,
) -> Result<Result<Comparison, String>, ApiError> {
    if max_positions == 0 {
        return Ok(Err("kl canary needs max_positions >= 1".into()));
    }
    let k = reference.top_logprobs.max(MIN_TOP_LOGPROBS);
    let mut ref_items = Vec::new();
    let mut cand_items = Vec::new();
    let mut scored_total = 0usize;
    let method = if reference.method == ECHO { ECHO } else { PROMPT_LOGPROBS };
    for ri in &reference.items {
        if scored_total >= max_positions {
            break;
        }
        let Some(&(_, _, text)) = CORPUS.iter().chain(EXTENDED.iter()).find(|(id, _, _)| *id == ri.id.as_str()) else {
            return Ok(Err(format!(
                "reference item {:?} is not in the built-in KL corpus (fast canary requires a built-in corpus ref)",
                ri.id
            )));
        };
        let mut cand_positions = match score(ctx, text, method, k).await? {
            Ok(ps) => ps,
            Err(reason) => return Ok(Err(format!("{}: {reason}", ri.id))),
        };
        let mut ref_positions = ri.positions.clone();
        // Keep enough positions in this item so total scored positions (those with non-empty top-k) <= max_positions.
        let remaining = max_positions - scored_total;
        let mut kept = 0usize;
        let mut cut = ref_positions.len().min(cand_positions.len());
        for (idx, pos) in ref_positions.iter().take(cut).enumerate() {
            if !pos.top.is_empty() {
                kept += 1;
                if kept == remaining {
                    cut = idx + 1;
                    break;
                }
            }
        }
        ref_positions.truncate(cut);
        cand_positions.truncate(cut);
        scored_total += kept;
        ref_items.push(Item { id: ri.id.clone(), category: ri.category.clone(), positions: ref_positions });
        cand_items.push(Item { id: ri.id.clone(), category: ri.category.clone(), positions: cand_positions });
    }
    let mut ref_trimmed = reference.clone();
    ref_trimmed.items = ref_items;
    let cand_record = Record {
        schema: SCHEMA.into(),
        tool: ToolInfo::default(),
        created_utc: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        model: ctx.client.model.clone(),
        label: Some("canary".into()),
        image_digest: None,
        method: method.into(),
        corpus_sha256: reference.corpus_sha256.clone(),
        top_logprobs: k,
        items: cand_items,
        producer: Some(producer(ctx, method).await),
        text_tier: reference.text_tier,
        unknown_fields: Vec::new(),
    };
    Ok(compare(&ref_trimmed, &cand_record, thresholds))
}

pub fn compare(r: &Record, c: &Record, t: Thresholds) -> Result<Comparison, String> {
    for (x, which) in [(r, "reference"), (c, "candidate")] {
        if !io::RECORD_SCHEMAS.contains(&x.schema.as_str()) {
            return Err(format!("the {which} is not a {SCHEMA} record (schema {:?})", x.schema));
        }
    }
    t.validate()?;
    let tier = same_tier(r.text_tier, c.text_tier, "not comparable")?;
    let raw = crate::session::is_raw(tier);
    if r.corpus_sha256 != c.corpus_sha256 {
        return Err(match raw {
            true => "not comparable: the records scored two corpora".into(),
            false => format!("not comparable: corpus {} vs {}", r.corpus_sha256, c.corpus_sha256),
        });
    }
    if r.top_logprobs == 0 || c.top_logprobs == 0 {
        return Err(format!(
            "not comparable: top_logprobs must be at least 1 (reference {}, candidate {})",
            r.top_logprobs, c.top_logprobs
        ));
    }
    let k = r.top_logprobs.min(c.top_logprobs) as usize;
    let by_id = |x: &Record| x.items.iter().flat_map(|i| &i.positions).flat_map(|p| &p.top).all(|a| a.id.is_some());
    let ids = by_id(r) && by_id(c);
    let mut notes = Vec::new();
    if r.model != c.model {
        notes.push(format!("model {} vs {}", r.model, c.model));
    }
    if r.method != c.method {
        notes.push(format!("scored by {} vs {}", r.method, c.method));
    }
    let (rh, ch) = (Harness::of(r.producer.as_ref(), &r.method), Harness::of(c.producer.as_ref(), &c.method));
    if !rh.matches(&ch) {
        notes.push(format!(
            "engine or execution path differs: reference {}, candidate {}: this KL mixes engine and quantization \
             differences unless a same-harness control is given (the reference's checkpoint run the candidate's way, \
             compared against this reference; `kl table` reads both reports)",
            describe(r),
            describe(c)
        ));
    }
    for (x, which) in [(r, "reference"), (c, "candidate")] {
        if !x.unknown_fields.is_empty() {
            notes.push(format!(
                "the {which} carries fields outside {SCHEMA} ({}): not read; provenance belongs under `producer`",
                x.unknown_fields.join(", ")
            ));
        }
    }
    let (mut kls, mut tvs_lower, mut tvs_upper, mut top1, mut top5, mut deltas) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut retained_mass_sum = 0.0_f64;
    let mut item_pairs: Vec<Vec<(f64, f64)>> = Vec::with_capacity(r.items.len());
    let mut item_overlap_nats: Vec<f64> = Vec::with_capacity(r.items.len());
    let (mut scored_items, mut greedy_preserved_items, mut confidence_assessed_items, mut confidence_preserved_items) =
        (0usize, 0usize, 0usize, 0usize);
    let (mut ref_nll_sum, mut cand_nll_sum, mut ppl_positions) = (0.0f64, 0.0f64, 0usize);
    let (mut high_conf_positions, mut high_conf_flips) = (0usize, 0usize);
    let (mut margin_conf_positions, mut margin_conf_flips) = (0usize, 0usize);
    #[derive(Default)]
    struct CatAcc {
        kls: Vec<f64>,
        tvs: Vec<f64>,
        top1: Vec<f64>,
        hc_pos: usize,
        hc_flips: usize,
        mc_pos: usize,
        mc_flips: usize,
    }
    let mut cats: BTreeMap<String, CatAcc> = BTreeMap::new();
    let mut short_bucket: (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let mut long_bucket: (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    // 1-based scored position within each item: 0=pos 1..5, 1=pos 6..15, 2=pos 16..50, 3=pos 51+.
    let mut pos_buckets: [(Vec<f64>, Vec<f64>); 4] = Default::default();
    let mut hes_kls: Vec<f64> = Vec::new();
    let (mut hes_ref_mass_sum, mut hes_cand_mass_sum) = (0.0_f64, 0.0_f64);
    let mut ranked: Vec<(f64, usize, usize)> = Vec::new();
    let (mut uncovered, mut unverified) = (0usize, 0usize);
    for (ii, ri) in r.items.iter().enumerate() {
        let ci =
            c.items.iter().find(|x| x.id == ri.id).ok_or_else(|| format!("the candidate has no item {}", ri.id))?;
        if ri.positions.len() != ci.positions.len() {
            return Err(format!(
                "tokenized differently: {} is {} tokens in the reference and {} in the candidate",
                ri.id,
                ri.positions.len(),
                ci.positions.len()
            ));
        }
        let mut item_scored = 0usize;
        let mut cur_item_pairs: Vec<(f64, f64)> = Vec::new();
        let mut cur_overlap_nats = 0.0_f64;
        let mut item_had_top1_flip = false;
        let mut item_had_margin_pos = false;
        let mut item_had_margin_flip = false;
        for (pi, (a, b)) in ri.positions.iter().zip(&ci.positions).enumerate() {
            match same_token(a, b) {
                Some(false) => {
                    return Err(format!(
                        "tokenized differently: {} token {pi} is {:?} in the reference and {:?} in the candidate",
                        ri.id,
                        shown(a.id, a.text.as_deref(), raw),
                        shown(b.id, b.text.as_deref(), raw)
                    ));
                }
                None => unverified += 1,
                Some(true) => {}
            }
            validate_position_logprobs(a, k, &ri.id, pi, "reference")?;
            validate_position_logprobs(b, k, &ri.id, pi, "candidate")?;
            if let (Some(x), Some(y)) = (a.logprob, b.logprob)
                && x.is_finite()
                && y.is_finite()
            {
                deltas.push((x - y).abs());
                if x <= MAX_LOGPROB && y <= MAX_LOGPROB {
                    ref_nll_sum += (-x).max(0.0);
                    cand_nll_sum += (-y).max(0.0);
                    ppl_positions += 1;
                }
            }
            // Only the first token has no context; any other position without logprobs is a gap.
            if a.top.is_empty() || b.top.is_empty() {
                uncovered += usize::from(pi > 0 || a.top.is_empty() != b.top.is_empty());
                continue;
            }
            let (Some(p), Some(q)) = (distribution(&a.top, k, ids), distribution(&b.top, k, ids)) else {
                uncovered += 1;
                continue;
            };
            let (Some(d), Some(tm)) = (kl_divergence(&p.probs, &q.probs), tv_distance(&p, &q)) else {
                uncovered += 1;
                continue;
            };
            item_scored += 1;
            let same1 = p.probs.first().map(|x| &x.0) == q.probs.first().map(|x| &x.0);
            if !same1 {
                item_had_top1_flip = true;
            }
            let high_conf = p.probs.first().is_some_and(|x| x.1 >= HIGH_CONF_THRESHOLD);
            let flipped_hc = high_conf && !same1;
            if high_conf {
                high_conf_positions += 1;
                if flipped_hc {
                    high_conf_flips += 1;
                }
            }
            // Margin-confident flip (ln(p1 / p2) >= 1.0 nat, i.e. p1 / p2 >= e): requires k >= 2 so the runner-up is known.
            let margin_conf = k >= 2 && {
                let p_sum: f64 = p.probs.iter().map(|x| x.1).sum();
                let p_scale = if p_sum > 1.0 { 1.0 / p_sum } else { 1.0 };
                let p0 = p.probs.first().map_or(0.0, |x| x.1) * p_scale;
                let p_rest = (1.0 - tm.retained_mass).max(0.0);
                let p1 = p.probs.get(1).map_or(p_rest, |x| x.1 * p_scale);
                p0 > 0.0 && (p1 <= 0.0 || (p0 / p1).ln() >= MARGIN_CONF_NATS)
            };
            let flipped_mc = margin_conf && !same1;
            if margin_conf {
                margin_conf_positions += 1;
                item_had_margin_pos = true;
                if flipped_mc {
                    margin_conf_flips += 1;
                    item_had_margin_flip = true;
                }
            }
            let n5 = p.probs.len().min(q.probs.len()).clamp(1, 5);
            let shared5 =
                p.probs.iter().take(5).filter(|(key, _)| q.probs.iter().take(5).any(|(o, _)| o == key)).count();
            kls.push(d);
            tvs_lower.push(tm.tv_lower);
            tvs_upper.push(tm.tv_upper);
            retained_mass_sum += tm.retained_mass;
            cur_item_pairs.push((d, tm.tv_lower));
            cur_overlap_nats += -((1.0 - tm.tv_lower).max(OVERLAP_FLOOR)).ln();
            top1.push(f64::from(u8::from(same1)));
            top5.push((shared5 as f64 / n5 as f64).min(1.0));
            let e = cats.entry(ri.category.clone()).or_default();
            e.kls.push(d);
            e.tvs.push(tm.tv_lower);
            e.top1.push(f64::from(u8::from(same1)));
            if high_conf {
                e.hc_pos += 1;
                if flipped_hc {
                    e.hc_flips += 1;
                }
            }
            if margin_conf {
                e.mc_pos += 1;
                if flipped_mc {
                    e.mc_flips += 1;
                }
            }
            let bucket = if ri.positions.len() >= LENGTH_BUCKET_CUTOFF { &mut long_bucket } else { &mut short_bucket };
            bucket.0.push(d);
            bucket.1.push(f64::from(u8::from(same1)));
            let pb = match item_scored {
                1..=5 => &mut pos_buckets[0],
                6..=15 => &mut pos_buckets[1],
                16..=50 => &mut pos_buckets[2],
                _ => &mut pos_buckets[3],
            };
            pb.0.push(d);
            pb.1.push(f64::from(u8::from(same1)));
            // Track probability mass shift onto hesitation/backtracking markers (arXiv:2606.00206).
            if a.top.iter().take(k).any(|alt| alt.text.as_deref().is_some_and(is_hesitation_token)) {
                let mass_of = |alts: &[Alt]| -> f64 {
                    let raw_sum: f64 =
                        alts.iter().take(k).filter(|x| x.logprob.is_finite()).map(|x| x.logprob.exp()).sum();
                    let sc = if raw_sum > 1.0 { 1.0 / raw_sum } else { 1.0 };
                    alts.iter()
                        .take(k)
                        .filter(|x| x.text.as_deref().is_some_and(is_hesitation_token) && x.logprob.is_finite())
                        .map(|x| x.logprob.exp() * sc)
                        .sum()
                };
                let rm = mass_of(&a.top);
                if rm > 0.0 {
                    hes_kls.push(d);
                    hes_ref_mass_sum += rm;
                    hes_cand_mass_sum += mass_of(&b.top);
                }
            }
            ranked.push((d, ii, pi));
        }
        if item_scored > 0 {
            scored_items += 1;
            if !item_had_top1_flip {
                greedy_preserved_items += 1;
            }
            if k >= 2 && item_had_margin_pos {
                confidence_assessed_items += 1;
                if !item_had_margin_flip {
                    confidence_preserved_items += 1;
                }
            }
            item_pairs.push(cur_item_pairs);
            item_overlap_nats.push(cur_overlap_nats);
        }
    }
    if unverified > 0 {
        notes.push(format!(
            "{unverified} positions name no token on one side: tokenization checked on the token count there"
        ));
    }
    if !ids {
        notes.push("alternatives matched by token text (a record without token IDs)".into());
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    let worst = ranked
        .iter()
        .take(WORST)
        .map(|&(d, ii, pi)| {
            let (ri, ci) = (&r.items[ii], c.items.iter().find(|x| x.id == r.items[ii].id).expect("matched above"));
            let at = &ri.positions[pi];
            let context: Option<String> = (!raw).then(|| {
                ri.positions[pi.saturating_sub(CONTEXT_TOKENS)..pi]
                    .iter()
                    .map(|p| p.text.as_deref().unwrap_or_default())
                    .collect()
            });
            let top3 = |p: &Position| {
                p.top
                    .iter()
                    .take(3)
                    .map(|a| Shown {
                        token: shown(a.id, a.text.as_deref(), raw),
                        prob: crate::http::round3(a.logprob.exp()),
                    })
                    .collect()
            };
            Worst {
                item: ri.id.clone(),
                category: ri.category.clone(),
                position: pi,
                kl: d,
                token: shown(at.id, at.text.as_deref(), raw),
                context,
                reference_top: top3(at),
                candidate_top: top3(&ci.positions[pi]),
            }
        })
        .collect();
    let mean = |v: &[f64]| crate::stats::mean(v).unwrap_or(0.0);
    let (mean_kl, top1_agreement) = (mean(&kls), mean(&top1));
    let mean_tv_opt = (!tvs_lower.is_empty()).then(|| mean(&tvs_lower));
    let mean_tv_upper_opt = (!tvs_upper.is_empty()).then(|| mean(&tvs_upper));
    let cvar10_tv_opt = cvar(&tvs_lower, 0.10);
    let cvar10_tv_upper_opt = cvar(&tvs_upper, 0.10);
    let cvar1_tv_opt = cvar(&tvs_lower, 0.01);
    let cvar1_tv_upper_opt = cvar(&tvs_upper, 0.01);
    let answer_nats_opt = (!item_overlap_nats.is_empty()).then(|| mean(&item_overlap_nats));
    let mean_retained_mass_opt = (!tvs_lower.is_empty()).then_some(retained_mass_sum / tvs_lower.len() as f64);
    let mean_tv_tail_bound_opt = mean_tv_opt.zip(mean_tv_upper_opt).map(|(lo, hi)| (hi - lo).max(0.0));
    let bootstrap_se = item_bootstrap_se(&item_pairs, BOOTSTRAP_RESAMPLES);
    let mut breaches = Vec::new();
    let mut tv_inconclusive = false;
    if kls.is_empty() {
        notes.push("no position carried logprobs on both sides".into());
    } else {
        if let Some(m) = t.max_kl.filter(|m| mean_kl > *m) {
            breaches.push(format!("mean KL {mean_kl:.4} nats above --max-kl {m}"));
        }
        if let Some(m) = t.min_top1.filter(|m| top1_agreement < *m) {
            breaches.push(format!("top-1 agreement {:.2} % below --min-top1 {m}", top1_agreement * 100.0));
        }
        if let (Some(m), Some(lo), Some(hi)) = (t.max_tv, mean_tv_opt, mean_tv_upper_opt) {
            if lo > m {
                breaches.push(format!("mean TV lower bound {:.2} % above --max-tv {:.2} %", lo * 100.0, m * 100.0));
            } else if hi > m {
                tv_inconclusive = true;
                notes.push(format!(
                    "inconclusive --max-tv {:.2} %: exact full-vocab mean TV lies in [{:.2} %, {:.2} %] (increase \
                     --top-logprobs or score full-vocab logits)",
                    m * 100.0,
                    lo * 100.0,
                    hi * 100.0
                ));
            }
        }
        if let (Some(m), Some(lo), Some(hi)) = (t.max_cvar1_tv, cvar1_tv_opt, cvar1_tv_upper_opt) {
            if lo > m {
                breaches.push(format!(
                    "CVaR 1 % TV lower bound {:.2} % above --max-cvar1-tv {:.2} %",
                    lo * 100.0,
                    m * 100.0
                ));
            } else if hi > m {
                tv_inconclusive = true;
                notes.push(format!(
                    "inconclusive --max-cvar1-tv {:.2} %: exact full-vocab CVaR 1 % TV lies in [{:.2} %, {:.2} %] \
                     (increase --top-logprobs or score full-vocab logits)",
                    m * 100.0,
                    lo * 100.0,
                    hi * 100.0
                ));
            }
        }
    }
    if !t.is_judged() {
        notes.push("no --max-kl, --min-top1, --max-tv, or --max-cvar1-tv: measured, not judged".into());
    }
    // Only emit position buckets when items span at least two position ranges (otherwise a single `pos 1..5` bucket
    // duplicates the overall summary on tiny fixtures).
    let non_empty_pos = pos_buckets.iter().filter(|(d, _)| !d.is_empty()).count();
    let position_buckets: Vec<PositionBucketStats> = if non_empty_pos >= 2 {
        ["pos 1..5", "pos 6..15", "pos 16..50", "pos 51+"]
            .into_iter()
            .zip(pos_buckets)
            .filter(|(_, (d, _))| !d.is_empty())
            .map(|(bucket, (d, t1))| PositionBucketStats {
                bucket: bucket.into(),
                positions: d.len(),
                mean_kl: mean(&d),
                max_kl: d.iter().copied().fold(0.0, f64::max),
                top1_agreement: mean(&t1),
            })
            .collect()
    } else {
        Vec::new()
    };
    if let (Some(early), Some(tail)) = (
        position_buckets.iter().find(|b| b.bucket == "pos 1..5"),
        position_buckets.iter().find(|b| b.bucket == "pos 51+"),
    ) && early.mean_kl >= 0.10
        && early.mean_kl >= 5.0 * tail.mean_kl.max(1e-6)
    {
        let ratio = early.mean_kl / tail.mean_kl.max(1e-6);
        notes.push(format!(
            "early positions (pos 1..5) mean KL {:.4} is {:.1}x higher than pos 51+ ({:.4}): likely a missing-BOS or \
             startup-boundary artifact on raw /v1/completions prompts; prefer chat-templated `kl sample` corpora for \
             models with add_bos_token=false",
            early.mean_kl, ratio, tail.mean_kl
        ));
    }
    let hesitation = if !hes_kls.is_empty() && hes_ref_mass_sum > 0.0 {
        let n_h = hes_kls.len() as f64;
        let ref_mass = hes_ref_mass_sum / n_h;
        let cand_mass = hes_cand_mass_sum / n_h;
        let delta_mass = cand_mass - ref_mass;
        let mass_ratio = cand_mass / ref_mass;
        if hes_kls.len() >= 5 && delta_mass >= 0.02 && mass_ratio >= 1.15 {
            notes.push(format!(
                "hesitation-token probability mass rose from {:.1}% to {:.1}% ({mass_ratio:.2}x across {} positions): \
                 quantization may inflate reasoning/CoT length via overthinking markers (arXiv:2606.00206)",
                ref_mass * 100.0,
                cand_mass * 100.0,
                hes_kls.len()
            ));
        }
        Some(HesitationStats {
            positions: hes_kls.len(),
            mean_kl: mean(&hes_kls),
            ref_mass,
            cand_mass,
            delta_mass,
            mass_ratio,
        })
    } else {
        None
    };
    let status = if !breaches.is_empty() {
        Status::Fail
    } else if kls.is_empty() || uncovered > 0 || tv_inconclusive {
        Status::Warn
    } else {
        Status::Pass
    };
    let (reference_ppl, candidate_ppl, delta_ppl_pct) = if ppl_positions > 0 {
        let rp = (ref_nll_sum / ppl_positions as f64).exp();
        let cp = (cand_nll_sum / ppl_positions as f64).exp();
        if rp.is_finite() && cp.is_finite() && rp > 0.0 {
            (Some(rp), Some(cp), Some(((cp - rp) / rp) * 100.0))
        } else {
            (None, None, None)
        }
    } else {
        (None, None, None)
    };
    let (hc_pos_opt, hc_flips_opt, hc_rate_opt) = if !kls.is_empty() {
        let rate = (high_conf_positions > 0).then_some(high_conf_flips as f64 / high_conf_positions as f64);
        (Some(high_conf_positions), Some(high_conf_flips), rate)
    } else {
        (None, None, None)
    };
    let (mc_pos_opt, mc_flips_opt, mc_rate_opt) = if !kls.is_empty() && k >= 2 {
        let rate = (margin_conf_positions > 0).then_some(margin_conf_flips as f64 / margin_conf_positions as f64);
        (Some(margin_conf_positions), Some(margin_conf_flips), rate)
    } else {
        (None, None, None)
    };
    let scored_items_opt = (scored_items > 0).then_some(scored_items);
    let greedy_preserved_opt = (scored_items > 0).then_some(greedy_preserved_items);
    let confidence_assessed_opt = (scored_items > 0 && k >= 2).then_some(confidence_assessed_items);
    let confidence_preserved_opt = (scored_items > 0 && k >= 2).then_some(confidence_preserved_items);
    Ok(Comparison {
        schema: COMPARE_SCHEMA.into(),
        need: NEED.into(),
        status,
        reference_model: r.model.clone(),
        reference_label: r.label.clone(),
        candidate_model: c.model.clone(),
        candidate_label: c.label.clone(),
        reference_image_digest: r.image_digest.clone(),
        reference_record_sha256: Some(r.distributions_sha256()),
        candidate_image_digest: c.image_digest.clone(),
        reference_producer: r.producer.clone(),
        candidate_producer: c.producer.clone(),
        corpus_sha256: r.corpus_sha256.clone(),
        methods: [r.method.clone(), c.method.clone()],
        top_logprobs: k as u32,
        matched_by: if ids { "token_id" } else { "token_text" }.into(),
        positions: kls.len(),
        uncovered,
        mean_kl,
        p95_kl: crate::stats::percentile(&kls, 0.95).unwrap_or(0.0),
        max_kl: kls.iter().copied().fold(0.0, f64::max),
        mean_tv: mean_tv_opt,
        mean_tv_upper: mean_tv_upper_opt,
        cvar10_tv: cvar10_tv_opt,
        cvar10_tv_upper: cvar10_tv_upper_opt,
        cvar1_tv: cvar1_tv_opt,
        cvar1_tv_upper: cvar1_tv_upper_opt,
        answer_nats: answer_nats_opt,
        mean_retained_mass: mean_retained_mass_opt,
        mean_tv_tail_bound: mean_tv_tail_bound_opt,
        top1_agreement,
        top5_agreement: mean(&top5),
        high_conf_positions: hc_pos_opt,
        high_conf_flips: hc_flips_opt,
        high_conf_flip_rate: hc_rate_opt,
        margin_conf_positions: mc_pos_opt,
        margin_conf_flips: mc_flips_opt,
        margin_conf_flip_rate: mc_rate_opt,
        scored_items: scored_items_opt,
        greedy_preserved_items: greedy_preserved_opt,
        confidence_assessed_items: confidence_assessed_opt,
        confidence_preserved_items: confidence_preserved_opt,
        bootstrap_se,
        reference_ppl,
        candidate_ppl,
        delta_ppl_pct,
        mean_abs_delta_logprob: crate::stats::mean(&deltas),
        delta_positions: deltas.len(),
        categories: cats
            .into_iter()
            .map(|(category, acc)| CategoryStats {
                category,
                positions: acc.kls.len(),
                mean_kl: mean(&acc.kls),
                top1_agreement: mean(&acc.top1),
                mean_tv: (!acc.tvs.is_empty()).then(|| mean(&acc.tvs)),
                cvar10_tv: cvar(&acc.tvs, 0.10),
                cvar1_tv: cvar(&acc.tvs, 0.01),
                high_conf_positions: Some(acc.hc_pos),
                high_conf_flips: Some(acc.hc_flips),
                margin_conf_positions: (k >= 2).then_some(acc.mc_pos),
                margin_conf_flips: (k >= 2).then_some(acc.mc_flips),
            })
            .collect(),
        length_buckets: if !short_bucket.0.is_empty() && !long_bucket.0.is_empty() {
            [("<128 tok", short_bucket), (">=128 tok", long_bucket)]
                .into_iter()
                .map(|(bucket, (d, t1))| LengthBucketStats {
                    bucket: bucket.into(),
                    positions: d.len(),
                    mean_kl: mean(&d),
                    top1_agreement: mean(&t1),
                })
                .collect()
        } else {
            Vec::new()
        },
        position_buckets,
        hesitation,
        worst,
        thresholds: t,
        breaches,
        notes,
        text_tier: tier,
    })
}

impl Comparison {
    pub fn terminal(&self) -> String {
        let side = |m: &str, l: &Option<String>| match l {
            Some(l) => format!("{m} ({l})"),
            None => m.to_string(),
        };
        let corpus = if crate::session::is_raw(self.text_tier) { "not shown (raw tier)" } else { &self.corpus_sha256 };
        let mut s = format!(
            "kl: candidate {} against reference {}, corpus {corpus}, top-{} by {}\n",
            side(&self.candidate_model, &self.candidate_label),
            side(&self.reference_model, &self.reference_label),
            self.top_logprobs,
            self.matched_by
        );
        s += &format!(
            "positions {}{}: mean KL {:.4} nats, p95 {:.4}, max {:.4}; top-1 agreement {:.2} %, top-5 {:.2} %",
            self.positions,
            if self.uncovered > 0 {
                format!(" ({} more without logprobs on a side)", self.uncovered)
            } else {
                String::new()
            },
            self.mean_kl,
            self.p95_kl,
            self.max_kl,
            self.top1_agreement * 100.0,
            self.top5_agreement * 100.0
        );
        if let Some(d) = self.mean_abs_delta_logprob {
            s += &format!("; mean |Δ logprob| {d:.4} over {} corpus tokens", self.delta_positions);
        }
        s += "\n";
        if let Some(tv) = self.mean_tv {
            let se = self.bootstrap_se.as_ref();
            let fmt_interval = |lo: f64, hi: Option<f64>, se_v: Option<f64>| {
                let core = match hi {
                    Some(u) if (u - lo) >= 0.0005 => format!("{:.2}..{:.2}", lo * 100.0, u * 100.0),
                    _ => format!("{:.2}", lo * 100.0),
                };
                match se_v {
                    Some(e) => format!("{core} ± {:.2} %", e * 100.0),
                    None => format!("{core} %"),
                }
            };
            s += &format!("TV: mean {}", fmt_interval(tv, self.mean_tv_upper, se.map(|b| b.mean_tv)));
            if let Some(c10) = self.cvar10_tv {
                s += &format!(", CVaR 10% {}", fmt_interval(c10, self.cvar10_tv_upper, se.map(|b| b.cvar10_tv)));
            }
            if let Some(c1) = self.cvar1_tv {
                s += &format!(", CVaR 1% {}", fmt_interval(c1, self.cvar1_tv_upper, se.map(|b| b.cvar1_tv)));
            }
            if let Some(an) = self.answer_nats {
                s += &format!("; answer nats {an:.3}");
            }
            if let (Some(rm), Some(tb)) = (self.mean_retained_mass, self.mean_tv_tail_bound) {
                s += &format!(" (retained {:.1} %, tail <= {:.2} %)", rm * 100.0, tb * 100.0);
            }
            s += "\n";
        }
        if let (Some(mcp), Some(mcf)) = (self.margin_conf_positions, self.margin_conf_flips)
            && mcp > 0
        {
            let rate = self.margin_conf_flip_rate.unwrap_or(mcf as f64 / mcp as f64) * 100.0;
            s += &format!("confident flips (margin >= {:.1} nat): {rate:.4} % ({mcf}/{mcp})", MARGIN_CONF_NATS);
            if let (Some(pres), Some(assessed)) = (self.confidence_preserved_items, self.confidence_assessed_items)
                && assessed > 0
            {
                let unassessed = self.scored_items.unwrap_or(assessed).saturating_sub(assessed);
                let extra = if unassessed > 0 { format!(", {unassessed} unassessed") } else { String::new() };
                s += &format!(
                    "; confidence-preserved {pres}/{assessed} ({:.1} %{extra})",
                    pres as f64 * 100.0 / assessed as f64
                );
            }
            if let (Some(gp), Some(tot)) = (self.greedy_preserved_items, self.scored_items)
                && tot > 0
            {
                s += &format!("; greedy-preserved {gp}/{tot}");
            }
            s += "\n";
        } else if let (Some(gp), Some(tot)) = (self.greedy_preserved_items, self.scored_items)
            && tot > 0
        {
            s += &format!(
                "greedy-preserved items: {gp}/{tot} ({:.1} %); confidence-preserved: unassessed (0 eligible)\n",
                gp as f64 * 100.0 / tot as f64
            );
        }
        if let (Some(hcp), Some(hcf)) = (self.high_conf_positions, self.high_conf_flips)
            && hcp > 0
        {
            let rate = self.high_conf_flip_rate.unwrap_or(hcf as f64 / hcp as f64) * 100.0;
            s += &format!("high-conf flips (p >= {:.2}): {rate:.4} % ({hcf}/{hcp})", HIGH_CONF_THRESHOLD);
            if let (Some(cp), Some(rp), Some(dp)) = (self.candidate_ppl, self.reference_ppl, self.delta_ppl_pct) {
                s += &format!("; perplexity {cp:.3} vs {rp:.3} ({dp:+.2} %)");
            }
            s += "\n";
        } else if let (Some(cp), Some(rp), Some(dp)) = (self.candidate_ppl, self.reference_ppl, self.delta_ppl_pct) {
            s += &format!("perplexity: {cp:.3} vs {rp:.3} ({dp:+.2} %)\n");
        }
        for c in &self.categories {
            let tv_str = match (c.mean_tv, c.cvar1_tv) {
                (Some(tv), Some(c1)) => format!("  TV {:.2}% (cvar1 {:.1}%)", tv * 100.0, c1 * 100.0),
                (Some(tv), None) => format!("  TV {:.2}%", tv * 100.0),
                _ => String::new(),
            };
            let flips = match (c.high_conf_positions, c.high_conf_flips) {
                (Some(p), Some(f)) if p > 0 => format!("  hc-flips {f}/{p}"),
                _ => String::new(),
            };
            s += &format!(
                "  {:<12} {:>5} positions  mean KL {:.4}  top-1 {:.2} %{tv_str}{flips}\n",
                c.category,
                c.positions,
                c.mean_kl,
                c.top1_agreement * 100.0
            );
        }
        for b in &self.length_buckets {
            s += &format!(
                "  {:<11} {:>5} positions  mean KL {:.4}  top-1 {:.2} %\n",
                b.bucket,
                b.positions,
                b.mean_kl,
                b.top1_agreement * 100.0
            );
        }
        for b in &self.position_buckets {
            s += &format!(
                "  {:<11} {:>5} positions  mean KL {:.4}  max {:.4}  top-1 {:.2} %\n",
                b.bucket,
                b.positions,
                b.mean_kl,
                b.max_kl,
                b.top1_agreement * 100.0
            );
        }
        if let Some(ref h) = self.hesitation {
            s += &format!(
                "hesitation: {} positions  mean KL {:.4}  mass ref {:.1}% -> cand {:.1}% (Δ {:+.1}%, {:.2}x)\n",
                h.positions,
                h.mean_kl,
                h.ref_mass * 100.0,
                h.cand_mass * 100.0,
                h.delta_mass * 100.0,
                h.mass_ratio
            );
        }
        let list =
            |v: &[Shown]| v.iter().map(|a| format!("{:?} {:.3}", a.token, a.prob)).collect::<Vec<_>>().join(", ");
        for w in &self.worst {
            let after = w.context.as_ref().map(|c| format!(" after {c:?}")).unwrap_or_default();
            s += &format!(
                "  KL {:.4} at {} token {} {:?}{after}: reference {} | candidate {}\n",
                w.kl,
                w.item,
                w.position,
                w.token,
                list(&w.reference_top),
                list(&w.candidate_top)
            );
        }
        for n in &self.notes {
            s += &format!("note: {n}\n");
        }
        for b in &self.breaches {
            s += &format!("breach: {b}\n");
        }
        let verdict = if !self.breaches.is_empty() {
            "threshold breached"
        } else if !self.thresholds.is_judged() {
            "measured, not judged"
        } else {
            "within the thresholds"
        };
        s += &format!("{}: {verdict} (need {NEED})\n", self.status);
        s
    }
}

/// A `kl compare` report as `bench --kl-report` attaches it to a receipt: the candidate's divergence beside its speed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KlSummary {
    pub status: Status,
    pub reference_model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_label: Option<String>,
    pub candidate_model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_image_digest: Option<String>,
    pub corpus_sha256: String,
    pub top_logprobs: u32,
    /// What `status` was judged against; both absent: measured, not judged.
    pub thresholds: Thresholds,
    pub positions: usize,
    pub uncovered: usize,
    pub mean_kl: f64,
    pub p95_kl: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_tv: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_tv_upper: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cvar10_tv: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cvar10_tv_upper: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cvar1_tv: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cvar1_tv_upper: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer_nats: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_retained_mass: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_tv_tail_bound: Option<f64>,
    pub top1_agreement: f64,
    pub top5_agreement: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_abs_delta_logprob: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high_conf_positions: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high_conf_flips: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_conf_positions: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_conf_flips: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scored_items: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub greedy_preserved_items: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence_assessed_items: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "preserved_items")]
    pub confidence_preserved_items: Option<usize>,
    /// Mean candidate-minus-reference negative log-likelihood in nats (`ln(candidate_ppl / reference_ppl)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_nll: Option<f64>,
    /// True when computed over full-vocabulary exact logits (e.g. external exact-KL scorer).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_vocab: Option<bool>,
    /// The report's text tier; absent: public. On the raw tier `corpus_sha256` is keyed (`hmac-sha256:`), the salt
    /// kept beside the report in its marked directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_tier: Option<Tier>,
}

/// The name a bare `bench --kl-report PATH` gives its report, and a receipt's single legacy `kl` reads as.
pub const DEFAULT_KL_NAME: &str = "kl";

/// A `kl compare` report on a receipt, under the name `bench --kl-report NAME=PATH` gave it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NamedKl {
    pub name: String,
    #[serde(flatten)]
    pub summary: KlSummary,
}

impl From<&Comparison> for KlSummary {
    fn from(c: &Comparison) -> Self {
        let delta_nll = match (c.candidate_ppl, c.reference_ppl) {
            (Some(cp), Some(rp)) if cp > 0.0 && rp > 0.0 && cp.is_finite() && rp.is_finite() => {
                let d = (cp / rp).ln();
                d.is_finite().then_some(d)
            }
            _ => None,
        };
        KlSummary {
            status: c.status,
            reference_model: c.reference_model.clone(),
            reference_label: c.reference_label.clone(),
            candidate_model: c.candidate_model.clone(),
            candidate_label: c.candidate_label.clone(),
            candidate_image_digest: c.candidate_image_digest.clone(),
            corpus_sha256: c.corpus_sha256.clone(),
            top_logprobs: c.top_logprobs,
            thresholds: c.thresholds,
            positions: c.positions,
            uncovered: c.uncovered,
            mean_kl: c.mean_kl,
            p95_kl: c.p95_kl,
            mean_tv: c.mean_tv,
            mean_tv_upper: c.mean_tv_upper,
            cvar10_tv: c.cvar10_tv,
            cvar10_tv_upper: c.cvar10_tv_upper,
            cvar1_tv: c.cvar1_tv,
            cvar1_tv_upper: c.cvar1_tv_upper,
            answer_nats: c.answer_nats,
            mean_retained_mass: c.mean_retained_mass,
            mean_tv_tail_bound: c.mean_tv_tail_bound,
            top1_agreement: c.top1_agreement,
            top5_agreement: c.top5_agreement,
            mean_abs_delta_logprob: c.mean_abs_delta_logprob,
            high_conf_positions: c.high_conf_positions,
            high_conf_flips: c.high_conf_flips,
            margin_conf_positions: c.margin_conf_positions,
            margin_conf_flips: c.margin_conf_flips,
            scored_items: c.scored_items,
            greedy_preserved_items: c.greedy_preserved_items,
            confidence_assessed_items: c.confidence_assessed_items,
            confidence_preserved_items: c.confidence_preserved_items,
            delta_nll,
            exact_vocab: None,
            text_tier: c.text_tier,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alts(ps: &[(u64, f64)]) -> Vec<Alt> {
        ps.iter().map(|&(id, p)| Alt { id: Some(id), text: Some(format!("t{id}")), logprob: p.ln() }).collect()
    }

    fn dist(ps: &[(u64, f64)]) -> Vec<(Key, f64)> {
        distribution(&alts(ps), 20, true).unwrap().probs
    }

    #[test]
    fn divergence_is_zero_on_itself_and_exact_when_the_top_k_covers_everything() {
        let p = dist(&[(1, 0.5), (2, 0.3), (3, 0.2)]);
        assert!(kl_divergence(&p, &p).unwrap().abs() < 1e-12);
        // Both top-ks cover all the mass: the textbook value.
        let q = dist(&[(1, 0.3), (2, 0.5), (3, 0.2)]);
        let exact = 0.5 * (0.5f64 / 0.3).ln() + 0.3 * (0.3f64 / 0.5).ln();
        assert!((kl_divergence(&p, &q).unwrap() - exact).abs() < 1e-12);
        // Non-finite input returns None instead of silently collapsing to 0.0.
        assert!(kl_divergence(&[(Key::Id(1), f64::NAN)], &q).is_none());
    }

    #[test]
    fn a_token_missing_from_the_other_top_k_is_bounded_and_finite() {
        // Q's top-2 left 0.2 outside it; token 3 gets at most Q's 2nd probability and an even share of that mass.
        let p = dist(&[(1, 0.5), (2, 0.3), (3, 0.15)]);
        let q = dist(&[(1, 0.5), (2, 0.3)]);
        let d = kl_divergence(&p, &q).unwrap();
        let unseen = 0.2 / 2.0;
        let tail_q = 1.0 - (0.5 + 0.3 + unseen);
        let expect = 0.15 * (0.15f64 / unseen).ln() + 0.05 * (0.05f64 / tail_q).ln();
        assert!((d - expect).abs() < 1e-12, "{d} vs {expect}");
        // A candidate that gives the reference's top token nothing: large, still finite.
        let q = dist(&[(7, 0.6), (8, 0.399_999_999_99)]);
        let d = kl_divergence(&p, &q).unwrap();
        assert!(d.is_finite() && d > 5.0, "{d}");
    }

    #[test]
    fn prompt_logprobs_place_the_token_by_id_or_by_its_rank_below_the_top_k() {
        let body = json!({"choices": [{"prompt_logprobs": [
            null,
            {"5": {"logprob": -0.1, "rank": 1, "decoded_token": "a"}, "6": {"logprob": -2.5, "rank": 2, "decoded_token": "b"},
             "9": {"logprob": -4.0, "rank": 7, "decoded_token": "z"}},
            {"5": {"logprob": -0.2, "rank": 1, "decoded_token": "a"}, "6": {"logprob": -1.9, "rank": 2, "decoded_token": "b"}}
        ]}]});
        // Without IDs: the entry past the top-2 is the token itself; inside the top-2 it is unknown.
        let ps = parse_prompt_logprobs(&body, 2, None).unwrap();
        assert_eq!(ps.len(), 3);
        assert_eq!((ps[1].id, ps[1].logprob, ps[1].top.len()), (Some(9), Some(-4.0), 2));
        assert_eq!((ps[2].id, ps[2].logprob), (None, None));
        // With the prompt's IDs every token is placed.
        let ps = parse_prompt_logprobs(&body, 2, Some(&[1, 9, 6])).unwrap();
        assert_eq!((ps[2].id, ps[2].text.as_deref(), ps[2].logprob), (Some(6), Some("b"), Some(-1.9)));
        assert!(ps[0].top.is_empty());
        // A response without the field, or with only one token, carries no prompt logprobs.
        assert!(parse_prompt_logprobs(&json!({"choices": [{"text": "x"}]}), 2, None).is_none());
    }

    #[test]
    fn echo_keeps_the_prompt_part_only() {
        let body = json!({
            "choices": [{"logprobs": {
                "tokens": ["The", " cat", " sat", " down"],
                "token_logprobs": [null, -1.0, -0.5, -0.2],
                "top_logprobs": [null, {" cat": -1.0, " dog": -1.5}, {" sat": -0.5, " ran": -1.2}, {" down": -0.2}]
            }}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1}
        });
        let ps = parse_echo(&body, 5).unwrap();
        assert_eq!(ps.len(), 3);
        assert_eq!((ps[1].text.as_deref(), ps[1].logprob), (Some(" cat"), Some(-1.0)));
        assert_eq!(ps[1].top[0].text.as_deref(), Some(" cat"));
        // Logprobs for the generated token only: no prompt coverage.
        let gen_only = json!({"choices": [{"logprobs": {"tokens": ["x"], "token_logprobs": [-0.1], "top_logprobs": [{"x": -0.1}]}}],
                              "usage": {"prompt_tokens": 3, "completion_tokens": 1}});
        assert!(parse_echo(&gen_only, 5).is_none());
    }

    fn record(shift: f64) -> Record {
        let pos = |i: u64| Position {
            id: Some(i),
            text: Some(format!("t{i}")),
            logprob: Some(-0.5 - shift),
            top: alts(&[(i, 0.6 - shift), (i + 100, 0.3 + shift), (i + 200, 0.05)]),
        };
        Record {
            schema: SCHEMA.into(),
            tool: ToolInfo::default(),
            created_utc: "2026-01-01T00:00:00Z".into(),
            model: "m".into(),
            label: None,
            image_digest: None,
            method: PROMPT_LOGPROBS.into(),
            corpus_sha256: corpus_sha256(),
            top_logprobs: 20,
            items: vec![Item {
                id: "code-python".into(),
                category: "code".into(),
                positions: std::iter::once(Position { id: Some(0), ..Default::default() })
                    .chain((1..40).map(pos))
                    .collect(),
            }],
            ..Default::default()
        }
    }

    #[test]
    fn compare_measures_judges_and_refuses_what_is_not_comparable() {
        let (r, same) = (record(0.0), record(0.0));
        let c =
            compare(&r, &same, Thresholds { max_kl: Some(0.01), min_top1: Some(0.99), ..Default::default() }).unwrap();
        assert_eq!((c.status, c.positions, c.uncovered, c.top1_agreement), (Status::Pass, 39, 0, 1.0));
        assert!(c.mean_kl.abs() < 1e-12 && c.mean_abs_delta_logprob == Some(0.0));
        // The top two swap places: every position disagrees on top-1 and diverges.
        let swapped = record(0.31);
        let c = compare(&r, &swapped, Thresholds { max_kl: Some(0.01), ..Default::default() }).unwrap();
        assert_eq!((c.status, c.top1_agreement, c.top5_agreement), (Status::Fail, 0.0, 1.0));
        assert!(c.mean_kl > 0.01 && c.breaches[0].contains("above --max-kl"), "{c:?}");
        assert_eq!(c.worst.len(), WORST);
        let w = &c.worst[0];
        assert_eq!((w.token.clone(), w.context.as_deref()), (format!("t{}", w.position), Some("")), "{w:?}");
        let later = c.worst.iter().find(|w| w.position == 5).unwrap();
        assert_eq!(later.context.as_deref(), Some("t1t2t3t4"));
        // Without thresholds: measured, not judged.
        let c = compare(&r, &swapped, Thresholds::default()).unwrap();
        assert_eq!(c.status, Status::Pass);
        assert!(c.terminal().contains("measured, not judged"));
        // Logprobs on one side only: WARN.
        let mut gap = record(0.0);
        gap.items[0].positions[5].top.clear();
        assert_eq!(compare(&r, &gap, Thresholds::default()).unwrap().status, Status::Warn);
        // Even on both sides: only the first token goes without.
        let mut both = record(0.0);
        both.items[0].positions[5].top.clear();
        let c = compare(&gap, &both, Thresholds::default()).unwrap();
        assert_eq!((c.status, c.uncovered), (Status::Warn, 1));
        // Another token, another length, another corpus: not comparable.
        let mut other = record(0.0);
        other.items[0].positions[3].id = Some(999);
        assert!(compare(&r, &other, Thresholds::default()).unwrap_err().contains("tokenized differently"));
        other.items[0].positions.pop();
        assert!(compare(&r, &other, Thresholds::default()).unwrap_err().contains("tokens in the reference"));
        other.corpus_sha256 = "sha256:00".into();
        assert!(compare(&r, &other, Thresholds::default()).unwrap_err().contains("corpus"));
        assert!(
            compare(&r, &same, Thresholds { min_top1: Some(95.0), ..Default::default() })
                .unwrap_err()
                .contains("fraction")
        );
    }

    #[test]
    fn record_fields_lists_every_key_a_record_writes() {
        let mut r = record(0.0);
        (r.label, r.image_digest, r.producer) = (Some("l".into()), Some("sha256:00".into()), Some(Producer::default()));
        r.text_tier = Some(Tier::Synthetic);
        let v = serde_json::to_value(&r).unwrap();
        assert_eq!(v.as_object().unwrap().keys().map(String::as_str).collect::<Vec<_>>(), RECORD_FIELDS);
    }

    #[test]
    fn the_corpus_covers_its_four_kinds_with_unique_ids() {
        let ids: std::collections::BTreeSet<&str> = CORPUS.iter().map(|c| c.0).collect();
        assert_eq!(ids.len(), CORPUS.len());
        let kinds: std::collections::BTreeSet<&str> = CORPUS.iter().map(|c| c.1).collect();
        assert_eq!(kinds.into_iter().collect::<Vec<_>>(), ["code", "math", "prose", "structured"]);
        assert!(corpus_sha256().starts_with("sha256:"));
    }

    #[test]
    fn extended_corpus_covers_eight_domains_and_round_trips_preset() {
        let ids: std::collections::BTreeSet<&str> = EXTENDED.iter().map(|c| c.0).collect();
        assert_eq!(ids.len(), EXTENDED.len());
        let kinds: std::collections::BTreeSet<&str> = EXTENDED.iter().map(|c| c.1).collect();
        assert_eq!(
            kinds.into_iter().collect::<Vec<_>>(),
            ["agentic", "chat", "code", "long_context", "multilingual", "raw_anchor", "stem", "structured"]
        );
        let std_sha = preset_sha256(CorpusPreset::Standard);
        let ext_sha = preset_sha256(CorpusPreset::Extended);
        assert_eq!(std_sha, corpus_sha256());
        assert_ne!(std_sha, ext_sha);
        assert_eq!(preset_for_sha256(&std_sha), Some(CorpusPreset::Standard));
        assert_eq!(preset_for_sha256(&ext_sha), Some(CorpusPreset::Extended));
        assert_eq!(preset_for_sha256("sha256:0000"), None);
    }

    #[test]
    fn compare_computes_high_confidence_flips_and_perplexity_delta() {
        let pos = |id: u64, lp: f64, p1: f64, top_id: u64, alt_id: u64| Position {
            id: Some(id),
            text: Some(format!("t{id}")),
            logprob: Some(lp),
            top: vec![
                Alt { id: Some(top_id), text: Some(format!("t{top_id}")), logprob: p1.ln() },
                Alt { id: Some(alt_id), text: Some(format!("t{alt_id}")), logprob: (1.0 - p1).ln() },
            ],
        };
        let make_rec = |items: Vec<Item>| Record {
            schema: SCHEMA.into(),
            tool: ToolInfo::default(),
            created_utc: "2026-12-27T00:00:00Z".into(),
            model: "m".into(),
            label: None,
            image_digest: None,
            method: PROMPT_LOGPROBS.into(),
            corpus_sha256: "sha256:test".into(),
            top_logprobs: 5,
            items,
            producer: None,
            text_tier: None,
            unknown_fields: Vec::new(),
        };
        // Position 0: high-conf (0.95) matches; Position 1: high-conf (0.95) flips; Position 2: low-conf (0.60) flips.
        let r = make_rec(vec![Item {
            id: "a".into(),
            category: "code".into(),
            positions: vec![pos(1, -0.5, 0.95, 1, 2), pos(2, -0.5, 0.95, 2, 3), pos(3, -0.5, 0.60, 3, 4)],
        }]);
        let c = make_rec(vec![Item {
            id: "a".into(),
            category: "code".into(),
            positions: vec![pos(1, -0.6, 0.95, 1, 2), pos(2, -0.6, 0.55, 3, 2), pos(3, -0.6, 0.55, 4, 3)],
        }]);
        let cmp = compare(&r, &c, Thresholds::default()).unwrap();
        assert_eq!(cmp.high_conf_positions, Some(2));
        assert_eq!(cmp.high_conf_flips, Some(1));
        assert!((cmp.high_conf_flip_rate.unwrap() - 0.5).abs() < 1e-12);
        assert_eq!(cmp.categories[0].high_conf_positions, Some(2));
        assert_eq!(cmp.categories[0].high_conf_flips, Some(1));
        let exp_rp = 0.5_f64.exp();
        let exp_cp = 0.6_f64.exp();
        assert!((cmp.reference_ppl.unwrap() - exp_rp).abs() < 1e-9);
        assert!((cmp.candidate_ppl.unwrap() - exp_cp).abs() < 1e-9);
        assert!((cmp.delta_ppl_pct.unwrap() - ((exp_cp - exp_rp) / exp_rp * 100.0)).abs() < 1e-6);
        let term = cmp.terminal();
        assert!(term.contains("high-conf flips (p >= 0.90): 50.0000 % (1/2)"), "{term}");
        assert!(term.contains("perplexity "), "{term}");
        assert!(term.contains("hc-flips 1/2"), "{term}");
    }

    #[test]
    fn position_kl_accepts_exact_ties_and_flags_divergent_distributions() {
        let alt = |tok: &str, lp: f64| Alt { id: None, text: Some(tok.into()), logprob: lp };
        // Exact tie where greedy argmax flips from "a" to "b": KL is essentially 0.
        let r = vec![alt("a", -0.70), alt("b", -0.7001), alt("c", -10.0)];
        let tie_flip = vec![alt("b", -0.70), alt("a", -0.7001), alt("c", -10.0)];
        let kl_tie = position_kl(&r, &tie_flip, 3).unwrap();
        assert!(kl_tie < 1e-4, "tie flip must have near-zero KL, got {kl_tie}");
        // Corrupted distribution where mass shifts to an unrelated token: high KL.
        let corrupt = vec![alt("z", -0.01), alt("y", -5.0), alt("x", -8.0)];
        let kl_bad = position_kl(&r, &corrupt, 3).unwrap();
        assert!(kl_bad > 1.0, "corrupt distribution must have high KL, got {kl_bad}");
        // Slightly over-normalized Q (FP16/BF16 rounding) must not collapse Q's tail to FLOOR.
        let p_tail = vec![alt("a", -0.1053605), alt("b", -3.0)]; // ~0.90 + 0.05 = 0.95, p_tail = 0.05
        let q_over = vec![alt("a", -0.04), alt("b", -3.0)]; // ~0.9608 + 0.0498 = 1.0106 > 1.0
        let kl_over = position_kl(&p_tail, &q_over, 2).unwrap();
        assert!(kl_over < 1.5, "renormalized Q must not trigger 1e-12 tail collapse, got {kl_over}");
        // Non-finite logprobs must return None (uncovered), never silently 0.0 KL.
        let nan_q = vec![alt("a", f64::NAN)];
        assert!(position_kl(&r, &nan_q, 3).is_none());
        let inf_q = vec![alt("a", f64::INFINITY)];
        assert!(position_kl(&r, &inf_q, 3).is_none());
    }

    #[test]
    fn compare_reports_position_buckets_and_flags_startup_boundary_spike() {
        let mk_pos = |id: u64, shift: f64| Position {
            id: Some(id),
            text: Some(format!("t{id}")),
            logprob: Some(-0.5),
            top: alts(&[(id, 0.85 - shift), (id + 1000, 0.10 + shift), (id + 2000, 0.05)]),
        };
        let make_rec = |early_shift: f64, tail_shift: f64| Record {
            schema: SCHEMA.into(),
            tool: ToolInfo::default(),
            created_utc: "2026-12-28T00:00:00Z".into(),
            model: "m".into(),
            label: None,
            image_digest: None,
            method: PROMPT_LOGPROBS.into(),
            corpus_sha256: "sha256:pos-test".into(),
            top_logprobs: 5,
            items: vec![Item {
                id: "item-0".into(),
                category: "code".into(),
                positions: std::iter::once(Position { id: Some(0), ..Default::default() })
                    .chain((1..=70u64).map(|i| mk_pos(i, if i <= 5 { early_shift } else { tail_shift })))
                    .collect(),
            }],
            producer: None,
            text_tier: None,
            unknown_fields: Vec::new(),
        };
        let r = make_rec(0.0, 0.0);
        // Flat tiny shift across all positions: 4 buckets populated, no missing-BOS note.
        let flat = make_rec(0.01, 0.01);
        let cmp_flat = compare(&r, &flat, Thresholds::default()).unwrap();
        let names: Vec<(&str, usize)> =
            cmp_flat.position_buckets.iter().map(|b| (b.bucket.as_str(), b.positions)).collect();
        assert_eq!(names, [("pos 1..5", 5), ("pos 6..15", 10), ("pos 16..50", 35), ("pos 51+", 20)]);
        assert!(!cmp_flat.notes.iter().any(|n| n.contains("missing-BOS")), "{:?}", cmp_flat.notes);

        // Large early spike (pos 1..5) with tiny pos 51+ tail triggers the startup-boundary note.
        let spike = make_rec(0.60, 0.01);
        let cmp_spike = compare(&r, &spike, Thresholds::default()).unwrap();
        assert!(
            cmp_spike.notes.iter().any(|n| n.contains("missing-BOS") && n.contains("kl sample")),
            "{:?}",
            cmp_spike.notes
        );
        let term = cmp_spike.terminal();
        assert!(term.contains("pos 1..5") && term.contains("pos 51+"), "{term}");
    }

    #[test]
    fn compare_tracks_hesitation_token_drift_and_flags_overthinking() {
        let pos_h = |p_wait: f64| Position {
            id: Some(1),
            text: Some("So".into()),
            logprob: Some((1.0 - p_wait).ln()),
            top: vec![
                Alt { id: Some(1), text: Some("So".into()), logprob: (1.0 - p_wait).ln() },
                Alt { id: Some(2), text: Some("▁Wait".into()), logprob: p_wait.ln() },
                Alt { id: Some(3), text: Some("x".into()), logprob: -20.0 },
                Alt { id: Some(4), text: Some("y".into()), logprob: -21.0 },
                Alt { id: Some(5), text: Some("z".into()), logprob: -22.0 },
            ],
        };
        let make = |p_wait: f64| Record {
            schema: SCHEMA.into(),
            tool: ToolInfo::default(),
            created_utc: "2026-12-28T00:00:00Z".into(),
            model: "m".into(),
            label: None,
            image_digest: None,
            method: PROMPT_LOGPROBS.into(),
            corpus_sha256: "sha256:hes-test".into(),
            top_logprobs: 5,
            items: vec![Item {
                id: "think-0".into(),
                category: "math".into(),
                positions: std::iter::once(Position { id: Some(0), ..Default::default() })
                    .chain((0..6).map(|_| pos_h(p_wait)))
                    .collect(),
            }],
            producer: None,
            text_tier: None,
            unknown_fields: Vec::new(),
        };
        // Reference puts 10% on "▁Wait", quantized candidate shifts it up to 35% (3.5x -> CoT overthinking risk!).
        let cmp = compare(&make(0.10), &make(0.35), Thresholds::default()).unwrap();
        let h = cmp.hesitation.as_ref().expect("hesitation stats populated");
        assert_eq!(h.positions, 6);
        assert!((h.ref_mass - 0.10).abs() < 1e-6 && (h.cand_mass - 0.35).abs() < 1e-6, "{h:?}");
        assert!(h.mass_ratio > 3.0, "{h:?}");
        assert!(cmp.notes.iter().any(|n| n.contains("2606.00206")), "{:?}", cmp.notes);
        assert!(cmp.terminal().contains("hesitation: 6 positions"), "{}", cmp.terminal());
    }

    #[test]
    fn compare_refuses_zero_top_logprobs_and_empty_distribution() {
        let mut r = record(0.0);
        let mut c = record(0.31);
        r.top_logprobs = 0;
        let err =
            compare(&r, &c, Thresholds { max_kl: Some(0.01), min_top1: Some(0.99), ..Default::default() }).unwrap_err();
        assert!(err.contains("top_logprobs must be at least 1"), "{err}");

        r.top_logprobs = 5;
        c.top_logprobs = 0;
        let err =
            compare(&r, &c, Thresholds { max_kl: Some(0.01), min_top1: Some(0.99), ..Default::default() }).unwrap_err();
        assert!(err.contains("top_logprobs must be at least 1"), "{err}");

        assert!(distribution(&[], 0, true).is_none());
        assert!(distribution(&[Alt { id: Some(1), text: Some("a".into()), logprob: 0.0 }], 0, true).is_none());
    }

    #[test]
    fn tv_cvar_tail_bound_margin_flips_preserved_and_bootstrap_se() {
        // 1. Exact TV, symmetry, Pinsker's inequality (TV <= sqrt(KL / 2)), and tight truncation enclosure:
        //    TV_lower <= TV_exact <= TV_upper.
        let p_full = distribution(&alts(&[(1, 0.50), (2, 0.30), (3, 0.15), (4, 0.05)]), 4, true).unwrap();
        let q_full = distribution(&alts(&[(1, 0.35), (2, 0.35), (3, 0.25), (4, 0.05)]), 4, true).unwrap();
        let tv_exact = tv_distance(&p_full, &q_full).unwrap();
        let tv_sym = tv_distance(&q_full, &p_full).unwrap();
        let kl_exact = kl_divergence(&p_full.probs, &q_full.probs).unwrap();
        assert!((tv_exact.tv_lower - 0.15).abs() < 1e-12, "exact TV={}", tv_exact.tv_lower);
        assert!((tv_exact.tv_upper - 0.15).abs() < 1e-12, "exact TV upper={}", tv_exact.tv_upper);
        assert!((tv_exact.tv_lower - tv_sym.tv_lower).abs() < 1e-12, "TV must be symmetric");
        assert!(
            tv_exact.tv_lower <= (kl_exact / 2.0).sqrt() + 1e-12,
            "Pinsker violated: tv={} kl={kl_exact}",
            tv_exact.tv_lower
        );

        // Truncated to top-2: O_S = 0.35 + 0.30 = 0.65, p_rest = 0.20, q_rest = 0.30 -> [0.15, 0.35].
        let p_top2 = distribution(&alts(&[(1, 0.50), (2, 0.30)]), 2, true).unwrap();
        let q_top2 = distribution(&alts(&[(1, 0.35), (2, 0.35)]), 2, true).unwrap();
        let tv_trunc = tv_distance(&p_top2, &q_top2).unwrap();
        assert!((tv_trunc.tv_lower - 0.15).abs() < 1e-12 && (tv_trunc.tv_upper - 0.35).abs() < 1e-12, "{tv_trunc:?}");
        assert!(
            tv_trunc.tv_lower <= tv_exact.tv_lower + 1e-12 && tv_exact.tv_lower <= tv_trunc.tv_upper + 1e-12,
            "truncation bound failed: lower={} exact={} upper={}",
            tv_trunc.tv_lower,
            tv_exact.tv_lower,
            tv_trunc.tv_upper
        );

        // 2. CVaR exact O(n) selection & monotonicity: cvar1 >= cvar10 >= mean_tv.
        let vals: Vec<f64> = (1..=100).map(|i| i as f64 / 100.0).collect();
        assert!((cvar(&vals, 0.01).unwrap() - 1.00).abs() < 1e-12);
        assert!((cvar(&vals, 0.10).unwrap() - 0.955).abs() < 1e-12);
        assert!((cvar(&vals, 1.00).unwrap() - 0.505).abs() < 1e-12);
        assert!((top_k_mean_over_denom(&[0.9, 0.8, 0.1], 2).unwrap() - 0.85).abs() < 1e-12);
        assert!((top_k_mean_over_denom(&[0.9], 2).unwrap() - 0.45).abs() < 1e-12);

        // 3. Margin >= 1 nat catches confident flips missed by p >= 0.90 (e.g. p1=0.65 vs p2=0.15 -> margin=1.47 nats)
        //    and counts preserved continuations accurately across items, with deterministic item-level bootstrap SE.
        let pos = |p1: f64, p2: f64, swap: bool| {
            let (id1, id2) = if swap { (2, 1) } else { (1, 2) };
            let rest = (1.0 - p1 - p2).max(1e-6);
            Position {
                id: Some(1),
                text: Some("a".into()),
                logprob: Some(p1.ln()),
                top: vec![
                    Alt { id: Some(id1), text: Some(format!("t{id1}")), logprob: p1.ln() },
                    Alt { id: Some(id2), text: Some(format!("t{id2}")), logprob: p2.ln() },
                    Alt { id: Some(3), text: Some("t3".into()), logprob: rest.ln() },
                ],
            }
        };
        let mk_rec = |items: Vec<Item>| Record {
            schema: SCHEMA.into(),
            tool: ToolInfo::default(),
            created_utc: "2026-12-30T00:00:00Z".into(),
            model: "m".into(),
            label: None,
            image_digest: None,
            method: PROMPT_LOGPROBS.into(),
            corpus_sha256: "sha256:optiq-test".into(),
            top_logprobs: 5,
            items,
            producer: None,
            text_tier: None,
            unknown_fields: Vec::new(),
        };
        // Item 0: clean (no flips, small TV). Item 1: flips a p1=0.65 vs p2=0.15 position (margin=1.47 >= 1.0, p1 < 0.90!).
        let r = mk_rec(vec![
            Item {
                id: "clean".into(),
                category: "code".into(),
                positions: vec![
                    Position { id: Some(0), ..Default::default() },
                    pos(0.95, 0.04, false),
                    pos(0.92, 0.06, false),
                ],
            },
            Item {
                id: "flipped".into(),
                category: "prose".into(),
                positions: vec![
                    Position { id: Some(0), ..Default::default() },
                    pos(0.65, 0.15, false),
                    pos(0.55, 0.40, false),
                ],
            },
        ]);
        let c = mk_rec(vec![
            Item {
                id: "clean".into(),
                category: "code".into(),
                positions: vec![
                    Position { id: Some(0), ..Default::default() },
                    pos(0.94, 0.05, false),
                    pos(0.91, 0.07, false),
                ],
            },
            Item {
                id: "flipped".into(),
                category: "prose".into(),
                positions: vec![
                    Position { id: Some(0), ..Default::default() },
                    pos(0.60, 0.25, true),
                    pos(0.52, 0.43, true),
                ],
            },
        ]);
        let cmp = compare(&r, &c, Thresholds::default()).unwrap();
        // p >= 0.90 only saw the 2 positions in item 0 (0 flips!), while margin >= 1 nat caught the 0.65 vs 0.15 flip!
        assert_eq!((cmp.high_conf_positions, cmp.high_conf_flips), (Some(2), Some(0)));
        assert_eq!((cmp.margin_conf_positions, cmp.margin_conf_flips), (Some(3), Some(1)));
        // 1 of 2 items confidence-preserved and 1 of 2 greedy-preserved (item 0 clean, item 1 flipped).
        assert_eq!(
            (
                cmp.scored_items,
                cmp.greedy_preserved_items,
                cmp.confidence_assessed_items,
                cmp.confidence_preserved_items
            ),
            (Some(2), Some(1), Some(2), Some(1))
        );
        // CVaR monotonicity & answer nats > 0.
        let (mtv, mtv_u, c10, c1, c1_u) = (
            cmp.mean_tv.unwrap(),
            cmp.mean_tv_upper.unwrap(),
            cmp.cvar10_tv.unwrap(),
            cmp.cvar1_tv.unwrap(),
            cmp.cvar1_tv_upper.unwrap(),
        );
        assert!(
            mtv_u >= mtv && c1_u >= c1 && c1 >= c10 && c10 >= mtv && mtv > 0.0,
            "mtv={mtv}..{mtv_u} c10={c10} c1={c1}..{c1_u}"
        );
        assert!(cmp.answer_nats.unwrap() > 0.0);
        // Item-level bootstrap SE is populated and deterministic across calls.
        let se = cmp.bootstrap_se.as_ref().expect("bootstrap_se over 2 items");
        assert_eq!((se.items, se.resamples), (2, BOOTSTRAP_RESAMPLES));
        assert!(se.mean_tv > 0.0 && se.mean_kl > 0.0);
        assert_eq!(cmp.bootstrap_se, compare(&r, &c, Thresholds::default()).unwrap().bootstrap_se);

        // --max-tv and --max-cvar1-tv judge and fail properly.
        let fail_tv = compare(&r, &c, Thresholds { max_tv: Some(0.05), ..Default::default() }).unwrap();
        assert_eq!(fail_tv.status, Status::Fail);
        assert!(fail_tv.breaches[0].contains("--max-tv"), "{:?}", fail_tv.breaches);

        let fail_cvar = compare(&r, &c, Thresholds { max_cvar1_tv: Some(0.10), ..Default::default() }).unwrap();
        assert_eq!(fail_cvar.status, Status::Fail);
        assert!(fail_cvar.breaches[0].contains("--max-cvar1-tv"), "{:?}", fail_cvar.breaches);

        let term = cmp.terminal();
        assert!(term.contains("TV: mean") && term.contains("CVaR 10%") && term.contains("CVaR 1%"), "{term}");
        assert!(
            term.contains("confident flips (margin >= 1.0 nat)")
                && term.contains("confidence-preserved 1/2")
                && term.contains("greedy-preserved 1/2"),
            "{term}"
        );
    }

    #[test]
    fn tv_bounds_enclose_exact_tv_and_satisfy_all_randomized_invariants() {
        // 1. Exact 21-token top-20 turnover counterexample: tokens 1..19 = 5%, token 20/21 swap 2.51% <-> 2.49%.
        // Exact full-vocab TV is 0.02% (0.0002), NOT 2.51%!
        let mut p20: Vec<Alt> =
            (1..=19u64).map(|id| Alt { id: Some(id), text: Some(format!("t{id}")), logprob: 0.05f64.ln() }).collect();
        p20.push(Alt { id: Some(20), text: Some("t20".into()), logprob: 0.0251f64.ln() });
        let mut q20: Vec<Alt> =
            (1..=19u64).map(|id| Alt { id: Some(id), text: Some(format!("t{id}")), logprob: 0.05f64.ln() }).collect();
        q20.push(Alt { id: Some(21), text: Some("t21".into()), logprob: 0.0251f64.ln() });
        let (lo, hi) = position_tv_bounds(&p20, &q20, 20).unwrap();
        let exact = 0.0002;
        assert!((lo - exact).abs() < 1e-12, "lower bound should be exact 0.0002, got {lo}");
        assert!(lo <= exact + 1e-12 && exact <= hi + 1e-12, "enclosure failed: [{lo}, {hi}] vs {exact}");

        // 2. Identical top-20 holding 90% mass + 10% unseen tail: TV lies in [0%, 10%], so --max-tv 1% MUST WARN.
        let top20_90: Vec<Alt> =
            (1..=20u64).map(|id| Alt { id: Some(id), text: Some(format!("t{id}")), logprob: 0.045f64.ln() }).collect();
        let mk_single = |top: Vec<Alt>| Record {
            schema: SCHEMA.into(),
            tool: ToolInfo::default(),
            created_utc: "2026-12-30T00:00:00Z".into(),
            model: "m".into(),
            label: None,
            image_digest: None,
            method: PROMPT_LOGPROBS.into(),
            corpus_sha256: "sha256:tail-warn".into(),
            top_logprobs: 20,
            items: vec![Item {
                id: "tail".into(),
                category: "prose".into(),
                positions: vec![
                    Position { id: Some(0), ..Default::default() },
                    Position { id: Some(1), text: Some("t1".into()), logprob: Some(0.045f64.ln()), top },
                ],
            }],
            producer: None,
            text_tier: None,
            unknown_fields: Vec::new(),
        };
        let r_tail = mk_single(top20_90.clone());
        let c_tail = mk_single(top20_90);
        let warn_cmp = compare(&r_tail, &c_tail, Thresholds { max_tv: Some(0.01), ..Default::default() }).unwrap();
        assert_eq!(warn_cmp.status, Status::Warn, "inconclusive [0%, 10%] vs 1% must WARN, not PASS");
        assert!(warn_cmp.notes.iter().any(|n| n.contains("inconclusive --max-tv")), "{:?}", warn_cmp.notes);
        assert!((warn_cmp.mean_tv.unwrap() - 0.0).abs() < 1e-12);
        assert!((warn_cmp.mean_tv_upper.unwrap() - 0.10).abs() < 1e-12);
        // When threshold >= upper bound (10%), it certifies PASS!
        let pass_cmp = compare(&r_tail, &c_tail, Thresholds { max_tv: Some(0.11), ..Default::default() }).unwrap();
        assert_eq!(pass_cmp.status, Status::Pass);

        // 3. Invalid positive logprob (+3.2) and super-unit sum must be rejected (Err on compare, None on distribution).
        let mut bad_rec = r_tail.clone();
        bad_rec.items[0].positions[1].top[0].logprob = 3.2;
        assert!(distribution(&bad_rec.items[0].positions[1].top, 20, true).is_none());
        let err = compare(&bad_rec, &bad_rec, Thresholds::default()).unwrap_err();
        assert!(err.contains("invalid") && err.contains("logprob"), "{err}");

        // 4. [0.51, 0.49] -> [0.49, 0.51]: 0% top-1, 0 margin-confident positions -> greedy 0/1, confidence unassessed (0/0).
        let r_tie = mk_single(alts(&[(1, 0.51), (2, 0.49)]));
        let c_tie = mk_single(alts(&[(2, 0.51), (1, 0.49)]));
        let tie_cmp = compare(&r_tie, &c_tie, Thresholds::default()).unwrap();
        assert_eq!(tie_cmp.top1_agreement, 0.0);
        assert_eq!(tie_cmp.margin_conf_positions, Some(0));
        assert_eq!(
            (
                tie_cmp.scored_items,
                tie_cmp.greedy_preserved_items,
                tie_cmp.confidence_assessed_items,
                tie_cmp.confidence_preserved_items
            ),
            (Some(1), Some(0), Some(0), Some(0))
        );
        assert!(
            tie_cmp.terminal().contains("greedy-preserved items: 0/1") && tie_cmp.terminal().contains("unassessed")
        );

        // 5. Randomized full-vocabulary property tests over 200 Zipf + Dirichlet-like 200-token distributions across
        //    k in {5, 10, 20, 50, 100, 200}: enclosure, monotonicity in k, full-vocab exactness, identity zero lower,
        //    symmetry, and CVaR enclosure.
        let mut rng: u64 = 0xD157_A4CE_2026_0112;
        let mut next_u64 = || -> u64 {
            rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut next_f64 = || -> f64 { ((next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) };

        let vocab = 200usize;
        let ks = [5usize, 10, 20, 50, 100, vocab];
        let trials = 200usize;
        let mut exact_tvs = Vec::with_capacity(trials);
        let mut lo_by_k: Vec<Vec<f64>> = vec![Vec::with_capacity(trials); ks.len()];
        let mut hi_by_k: Vec<Vec<f64>> = vec![Vec::with_capacity(trials); ks.len()];

        for t in 0..trials {
            // Mix heavy-tail Zipf (alpha ~ 0.8..2.2) with random small/large logit noise so top-k turnover occurs often.
            let alpha = 0.8 + 1.4 * next_f64();
            let noise_scale = if t % 3 == 0 {
                0.15
            } else if t % 3 == 1 {
                0.8
            } else {
                2.5
            };
            let mut p_full = Vec::with_capacity(vocab);
            let mut q_full = Vec::with_capacity(vocab);
            let (mut ps, mut qs) = (0.0, 0.0);
            for i in 0..vocab {
                let base = ((i + 1) as f64).powf(-alpha);
                let l_p = base.ln() + (next_f64() - 0.5) * 0.5;
                let l_q = l_p + (next_f64() - 0.5) * noise_scale;
                let ep = l_p.exp();
                let eq = l_q.exp();
                p_full.push(ep);
                q_full.push(eq);
                ps += ep;
                qs += eq;
            }
            for x in &mut p_full {
                *x /= ps;
            }
            for x in &mut q_full {
                *x /= qs;
            }
            let exact_tv: f64 = 0.5 * p_full.iter().zip(&q_full).map(|(a, b)| (a - b).abs()).sum::<f64>();
            exact_tvs.push(exact_tv);

            let mut p_alts: Vec<Alt> = p_full
                .iter()
                .enumerate()
                .map(|(i, &prob)| Alt { id: Some(i as u64), text: Some(format!("t{i}")), logprob: prob.ln() })
                .collect();
            let mut q_alts: Vec<Alt> = q_full
                .iter()
                .enumerate()
                .map(|(i, &prob)| Alt { id: Some(i as u64), text: Some(format!("t{i}")), logprob: prob.ln() })
                .collect();
            p_alts.sort_by(|a, b| b.logprob.total_cmp(&a.logprob));
            q_alts.sort_by(|a, b| b.logprob.total_cmp(&a.logprob));

            let mut prev_lo = 0.0_f64;
            let mut prev_hi = 1.0_f64;
            for (ki, &k) in ks.iter().enumerate() {
                let (lo, hi) = position_tv_bounds(&p_alts[..k], &q_alts[..k], k).unwrap();
                // Enclosure: lo <= exact <= hi
                assert!(
                    lo <= exact_tv + 1e-11 && exact_tv <= hi + 1e-11,
                    "trial {t} k={k}: [{lo}, {hi}] failed to enclose exact {exact_tv}"
                );
                // Monotonicity: increasing k never widens the interval
                assert!(
                    lo + 1e-11 >= prev_lo && hi <= prev_hi + 1e-11,
                    "trial {t} k={k}: interval [{lo}, {hi}] widened vs [{prev_lo}, {prev_hi}]"
                );
                // Symmetry: TV(P, Q) == TV(Q, P)
                let (lo_sym, hi_sym) = position_tv_bounds(&q_alts[..k], &p_alts[..k], k).unwrap();
                assert!((lo - lo_sym).abs() < 1e-12 && (hi - hi_sym).abs() < 1e-12, "symmetry violated at k={k}");
                // Identical distributions have zero lower bound
                let (lo_id, _) = position_tv_bounds(&p_alts[..k], &p_alts[..k], k).unwrap();
                assert!(lo_id <= 1e-12, "identical distribution lower bound {lo_id} > 0 at k={k}");
                // Full vocabulary is exact
                if k == vocab {
                    assert!(
                        (lo - exact_tv).abs() < 1e-10 && (hi - exact_tv).abs() < 1e-10,
                        "full vocab not exact: [{lo}, {hi}] vs {exact_tv}"
                    );
                }
                prev_lo = lo;
                prev_hi = hi;
                lo_by_k[ki].push(lo);
                hi_by_k[ki].push(hi);
            }
        }
        // CVaR 10% and CVaR 1% enclosure across all k
        for alpha in [0.10, 0.01] {
            let exact_cvar = cvar(&exact_tvs, alpha).unwrap();
            for (ki, &k) in ks.iter().enumerate() {
                let lo_cvar = cvar(&lo_by_k[ki], alpha).unwrap();
                let hi_cvar = cvar(&hi_by_k[ki], alpha).unwrap();
                assert!(
                    lo_cvar <= exact_cvar + 1e-11 && exact_cvar <= hi_cvar + 1e-11,
                    "CVaR({alpha}) at k={k}: [{lo_cvar}, {hi_cvar}] failed to enclose exact {exact_cvar}"
                );
            }
        }
    }
}
