//! `replay run --mode frozen`: a session corpus replayed as fixed work against one serving arm, one request at a time,
//! into a private run record (`sonde-llm/session-replay-run/v1`, docs/replay.md). Every turn is sent from its recorded
//! history, never from the arm's own replies, with the corpus's sampler, its recorded output count forced through the
//! mechanism a probe established, and a leading tag and seed fixed by (seed, block, turn): two arms send byte-identical
//! requests. The record keeps counts, timings, finish reasons, hashes and error categories, never model output,
//! reasoning, tool arguments or an error body. Live mode ([`live`]) instead feeds each arm its own replies; a warm
//! cache ([`cohort`]) replays a steady cohort of turns at concurrency.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::bench::measure::CACHE_PAGE_TOKENS;
use crate::bench::patient;
use crate::check::{Ctx, vision};
use crate::http::{self, ApiError, ApiResult, Completion, Tokenized, opts, round3};
use crate::kl::sampled::{canonical_json, sha256_hex};
use crate::schema::{TOOL_BUILD, TargetProfile, config_err};
use crate::session::{self, Corpus, History, Tier, Turn};

pub mod cohort;
pub mod live;
pub mod pair;

pub const RUN_SCHEMA: &str = "sonde-llm/session-replay-run/v1";

/// The forwarded request fields, closed lists: every other recorded key is counted as not forwarded, never sent.
const SAMPLER: [&str; 7] =
    ["temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty"];
const THINKING: [&str; 4] =
    ["reasoning_effort", "chat_template_kwargs", "thinking_token_budget", "reasoning_budget_tokens"];
const TOOLING: [&str; 4] = ["tools", "tool_choice", "parallel_tool_calls", "response_format"];
/// Request keys recorded by name when not forwarded: OpenAI chat fields and common engine extras. Any other name is
/// corpus text, counted as `unlisted_key` without it.
const NAMED: &str = "model messages max_tokens max_completion_tokens seed stream stream_options n user metadata store \
                     logprobs top_logprobs logit_bias modalities audio prediction service_tier functions function_call \
                     web_search_options verbosity prompt_cache_key safety_identifier reasoning thinking \
                     include_reasoning min_tokens ignore_eos stop_token_ids skip_special_tokens \
                     include_stop_str_in_output add_generation_prompt continue_final_message structured_outputs \
                     priority";
/// Read by the chat template: a token-ID arm renders them into its IDs through `/tokenize`, and an append preparation
/// sends them so its prompt renders as the measured turn's prefix.
const TEMPLATE: [&str; 3] = ["tools", "chat_template_kwargs", "reasoning_effort"];
/// The forcing probe: a prompt that stops early, sent twice at `PROBE_CAP` tokens, unforced then forced. The control
/// must stop by half the cap, so the forced request runs past its stop by at least as many tokens again.
const PROBE_PROMPT: &str = "Reply with the single word OK.";
const PROBE_CAP: u64 = 1024;
/// An append turn may leave this share of its preparation's prompt uncached, or one page, whichever is more: `measure`'s
/// eviction rule (`bench::runner::cache_missed_past`).
const APPEND_MISS: f64 = 0.1;
const NO_FORCING: &str = "frozen mode refuses a server without a forcing mechanism it honours (bench.length_field, or \
                          cliff.request ignore_eos true): unforced, only turns where both arms ran long would pair. \
                          Replay this corpus in live mode instead (`--mode live`)";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cache {
    Cold,
    Append,
    /// A steady cohort's timed request, its exact prompt warmed and probed first ([`cohort`]).
    Warm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ForceInput {
    Auto,
    Require,
    Never,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Evidence {
    TokenIds,
    Text,
}

/// How a turn's output count is forced: `bench.length_field` set to it, or `ignore_eos: true`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Forcing {
    LengthField(String),
    IgnoreEos,
}

impl Forcing {
    pub fn label(&self) -> String {
        match self {
            Forcing::LengthField(f) => format!("length_field:{f}"),
            Forcing::IgnoreEos => "ignore_eos".into(),
        }
    }
    fn key(&self) -> &str {
        match self {
            Forcing::LengthField(f) => f,
            Forcing::IgnoreEos => "ignore_eos",
        }
    }
    fn apply(&self, m: &mut Map<String, Value>, budget: u64) {
        let v = if *self == Forcing::IgnoreEos { json!(true) } else { json!(budget) };
        m.insert(self.key().into(), v);
    }
}

/// The mechanisms a profile declares, in probe order: `bench.length_field`, then `ignore_eos` when `cliff.request`
/// sets it to the boolean `true`. No other key of that map is read.
pub fn declared(profile: &TargetProfile) -> Vec<Forcing> {
    let mut out: Vec<Forcing> = profile.bench.length_field.iter().cloned().map(Forcing::LengthField).collect();
    if profile.cliff.request.get("ignore_eos") == Some(&Value::Bool(true)) {
        out.push(Forcing::IgnoreEos);
    }
    out
}

/// A raw-tier corpus is sent only to the profile's endpoint: `--base-url` on the profile's `server_port`, at a loopback
/// host or the profile's `server_host`. A synthetic corpus goes anywhere.
pub fn endpoint_allowed(tier: Tier, profile: &TargetProfile, base_url: &str) -> Result<(), String> {
    let url = http::check_base_url(base_url).map_err(|e| e.to_string())?;
    let host = url.host_str().unwrap_or_default().trim_matches(['[', ']']).to_ascii_lowercase();
    let loopback = host == "localhost" || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback());
    let declared =
        profile.server_host.as_deref().is_some_and(|h| h.trim_matches(['[', ']']).eq_ignore_ascii_case(&host));
    match (tier, profile.server_port) {
        (Tier::Synthetic, _) => Ok(()),
        (Tier::Raw, Some(p)) if url.port_or_known_default() == Some(p) && (loopback || declared) => Ok(()),
        _ => Err("a raw-tier corpus is sent only to the profile's endpoint: --base-url must use the profile's \
                  server_port, at a loopback host or the profile's server_host"
            .into()),
    }
}

pub struct Options {
    pub arm: String,
    pub seed: String,
    pub block: u32,
    pub cache: Cache,
    pub force_input: ForceInput,
    /// The serving key of this arm, compared with each turn's recorded one.
    pub serving_key: Option<String>,
    pub corpus_sha256: String,
    /// Where a turn's image `private_ref` resolves.
    pub private_dir: PathBuf,
}

#[derive(Debug, Clone, Serialize)]
pub struct Input {
    pub requested: ForceInput,
    pub evidence: Evidence,
    /// sha256 of the IDs the server renders for a fixed conversation (a tool, a thinking block, and an image when the
    /// profile declares vision), or `unknown`, which equals nothing.
    pub template_sha256: String,
    /// Why the arm sends text: `never_requested`, `no_tokenize`, `token_prompt_refused` or `token_prompt_unproven`.
    pub text_reason: Option<&'static str>,
    /// On a token-ID arm, whether `/tokenize` renders `reasoning_effort` (two efforts give two prompts); a turn that
    /// sets it where it does not records `reasoning_effort_not_rendered`.
    pub reasoning_effort_rendered: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Completed,
    EarlyStop,
    CachePrepViolated,
    ImageUnavailable,
    ImageOnTokenInput,
    NoFrozenBudget,
    Untaggable,
    UnsupportedPart,
    NoUsage,
    Error,
    /// A cohort's timed request read less than its probe's expected hit.
    PrefixMiss,
    /// A cohort's timed request reported no cached tokens: its hit is unknown.
    NoCachedTokens,
}

impl Status {
    pub const ALL: [Status; 12] = [
        Status::Completed,
        Status::EarlyStop,
        Status::CachePrepViolated,
        Status::ImageUnavailable,
        Status::ImageOnTokenInput,
        Status::NoFrozenBudget,
        Status::Untaggable,
        Status::UnsupportedPart,
        Status::NoUsage,
        Status::Error,
        Status::PrefixMiss,
        Status::NoCachedTokens,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Status::Completed => "completed",
            Status::EarlyStop => "early_stop",
            Status::CachePrepViolated => "cache_prep_violated",
            Status::ImageUnavailable => "image_unavailable",
            Status::ImageOnTokenInput => "image_on_token_input",
            Status::NoFrozenBudget => "no_frozen_budget",
            Status::Untaggable => "untaggable",
            Status::UnsupportedPart => "unsupported_part",
            Status::NoUsage => "no_usage",
            Status::Error => "error",
            Status::PrefixMiss => "prefix_miss",
            Status::NoCachedTokens => "no_cached_tokens",
        }
    }
}

/// One turn of the run record. `fixed_work` only when completed: every other status is a gap, never paired work.
#[derive(Debug, Clone, Serialize)]
pub struct TurnRecord {
    pub line: usize,
    pub turn_index: u64,
    pub corpus_request_sha256: String,
    /// The turn's lineage group as an ordinal ([`session::turn_groups`]): what a pair report's floor counts.
    pub lineage_group: usize,
    pub history: &'static str,
    pub cache_preparation: Cache,
    pub budget: Value,
    /// Where the tag starts in the rendered prompt, from `/tokenize` under two tags, or `unknown` without it.
    pub tag_position: Value,
    /// The corpus's sampler fields as sent, or `missing` (the server's defaults then apply in both arms).
    pub sampler: Value,
    pub request_deviation: Vec<&'static str>,
    pub not_forwarded: Vec<String>,
    pub input_evidence: Evidence,
    pub input_token_sha256: Option<String>,
    pub sent_request_sha256: Option<String>,
    pub sent_request_sha256_without_forcing: Option<String>,
    pub status: &'static str,
    pub fixed_work: bool,
    pub error_category: Option<String>,
    pub concurrency: u32,
    pub recorded_class_split_describes_replayed_tokens: bool,
    pub prep_prompt_tokens: Option<u64>,
    pub prompt_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub finish_reason: Option<&'static str>,
    pub ttft_s: Option<f64>,
    pub wall_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    /// A cohort row's repetition, stream, expected hit (its probes' cached tokens) and decode rate inside the
    /// repetition's all-stream window; absent at c1.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repetition: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_cached_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window_decode_tok_s: Option<f64>,
}

impl TurnRecord {
    /// A sent request's usage, finish and timings.
    fn observe(&mut self, c: &Completion) {
        (self.prompt_tokens, self.cached_tokens, self.completion_tokens) =
            (c.prompt_tokens(), c.cached_tokens(), c.gen_tokens());
        self.finish_reason = finish_label(c.finish.as_deref());
        (self.ttft_s, self.wall_s, self.decode_tok_s) =
            (c.ttft_s.map(round3), Some(round3(c.wall_s)), c.decode_tok_s().map(round3));
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Run {
    pub schema: &'static str,
    pub tool: &'static str,
    pub created_utc: String,
    pub mode: &'static str,
    pub text_tier: Tier,
    pub corpus_sha256: String,
    pub arm: String,
    pub seed: String,
    pub block: u32,
    pub model: String,
    pub concurrency: u32,
    pub cache: Cache,
    pub forcing: String,
    pub input: Input,
    pub serving_key: Option<String>,
    pub recorded_class_split_describes_replayed_tokens: bool,
    pub counts: BTreeMap<&'static str, u64>,
    pub not_forwarded: BTreeMap<String, u64>,
    pub request_deviations: BTreeMap<&'static str, u64>,
    pub turns: Vec<TurnRecord>,
    /// A steady cohort's regime, declaration, selection, warm-ups and repetitions (`session-replay-run/v2`).
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub cohort: Option<cohort::Steady>,
}

impl Run {
    pub fn gaps(&self) -> u64 {
        self.turns.iter().filter(|t| !t.fixed_work).count() as u64
    }

    /// No gap, and for a cohort nothing that keeps its pair from `ok`: what exit 0 says.
    pub fn clean(&self) -> bool {
        self.gaps() == 0 && self.cohort.as_ref().is_none_or(cohort::Steady::clean)
    }

    /// Counts and closed labels only: no hash, key name, ID or text.
    pub fn terminal(&self) -> String {
        let join = |v: Vec<String>| if v.is_empty() { "none".to_string() } else { v.join(", ") };
        let gaps = self.counts.iter().filter(|(k, _)| **k != "completed").map(|(k, n)| format!("{k} {n}")).collect();
        let deviations = self.request_deviations.iter().map(|(k, n)| format!("{k} {n}")).collect();
        let evidence = if self.input.evidence == Evidence::TokenIds { "token_ids" } else { "text" };
        let cache = match self.cache {
            Cache::Cold => "cold",
            Cache::Append => "append",
            Cache::Warm => "warm",
        };
        format!(
            "replay frozen: arm {}, block {}, cache {cache}, forcing {}, input {evidence}\n\
             turns {}: {} completed as fixed work; gaps: {}\n\
             request keys not forwarded: {}; request deviations: {}\n{}",
            self.arm,
            self.block,
            self.forcing,
            self.turns.len(),
            self.turns.len() as u64 - self.gaps(),
            join(gaps),
            self.not_forwarded.values().sum::<u64>(),
            join(deviations),
            match self.counts.contains_key("cache_prep_violated") {
                true =>
                    "note: a cache holding an earlier run of this seed and block reads it warm. Only records of one \
                     seed and block pair, so replay each arm on a fresh server process, any disk cache tier cleared or \
                     off (as `experiment run` boots each arm); a new --block means replaying the other arm at it too\n",
                false => "",
            },
        ) + &self.cohort.as_ref().map_or_else(String::new, cohort::Steady::terminal)
    }
}

/// `sent_request_sha256`: the sent body without `model`, so two checkpoints served under different names pair; the
/// tag, the seed and the forcing field stay in. `drop` leaves one more key out (the forcing key, for a pair of
/// engines that force differently).
pub fn sent_sha256(body: &Value, drop: Option<&str>) -> String {
    let mut b = body.clone();
    if let Some(o) = b.as_object_mut() {
        o.remove("model");
        drop.map(|k| o.remove(k));
    }
    sha256_hex(&canonical_json(&b))
}

fn ids_sha256(ids: &[u64]) -> String {
    sha256_hex(&canonical_json(&json!(ids)))
}

/// A closed label for an error: an HTTP status with its body's category, never the body.
fn category(e: &ApiError) -> String {
    match e {
        ApiError::Http { status, category, .. } => format!("HTTP {status} ({category})"),
        ApiError::Timeout(_) => "timeout".into(),
        ApiError::Transport(_) => "transport".into(),
        ApiError::Protocol(_) => "protocol".into(),
        ApiError::Config(_) => "config".into(),
    }
}

fn finish_label(f: Option<&str>) -> Option<&'static str> {
    f.map(|f| match f {
        "stop" => "stop",
        "length" => "length",
        "tool_calls" => "tool_calls",
        "eos" => "eos",
        _ => "other",
    })
}

/// One streamed request: on a text arm the chat body; on a token-ID arm the IDs `/tokenize` renders for the same
/// messages and template fields, sent to `/completions`. The body sent (none when tokenizing failed), the IDs' hash
/// and the outcome.
async fn generate(
    ctx: &Ctx,
    token: bool,
    messages: &Value,
    template: &Map<String, Value>,
    gen_fields: &Map<String, Value>,
) -> (Option<Value>, Option<String>, ApiResult<Completion>) {
    match build(ctx, token, messages, template, gen_fields).await {
        Ok(b) => {
            let out = ctx.client.send(b.path, b.body.clone(), patient(ctx)).await;
            (Some(b.body), b.ids, out)
        }
        Err(e) => (None, None, Err(e)),
    }
}

/// A request built and not yet sent: its route, its body and, on a token-ID arm, the rendered IDs' hash.
struct Built {
    path: &'static str,
    body: Value,
    ids: Option<String>,
}

/// The body [`generate`] sends: a cohort builds every stream's before the first is sent.
async fn build(
    ctx: &Ctx,
    token: bool,
    messages: &Value,
    template: &Map<String, Value>,
    gen_fields: &Map<String, Value>,
) -> ApiResult<Built> {
    if !token {
        let mut b = Map::new();
        b.insert("model".into(), json!(ctx.client.model));
        b.insert("messages".into(), messages.clone());
        b.extend(template.iter().chain(gen_fields).map(|(k, v)| (k.clone(), v.clone())));
        http::stream_usage(&mut b);
        return Ok(Built { path: "/chat/completions", body: Value::Object(b), ids: None });
    }
    let ids = rendered(ctx, messages, template).await?;
    Ok(Built { path: "/completions", body: ctx.client.ids_body(&ids, gen_fields), ids: Some(ids_sha256(&ids)) })
}

/// The IDs `/tokenize` renders for chat messages and template fields, generation prompt added.
async fn rendered(ctx: &Ctx, messages: &Value, template: &Map<String, Value>) -> ApiResult<Vec<u64>> {
    match ctx.client.tokenize_messages(messages, template, None).await? {
        Tokenized { tokens: Some(ids), .. } if !ids.is_empty() => Ok(ids),
        _ => Err(ApiError::Protocol("no token IDs".into())),
    }
}

/// The fixed conversation whose rendered IDs identify a template: a tool, a thinking block in history, and an image
/// when the profile declares vision.
fn probe_conversation(vision_served: bool) -> Value {
    let mut user = vec![json!({"type": "text", "text": "Describe the image, then read the file."})];
    if vision_served {
        user.push(vision::image_part());
    }
    let call = json!({"id": "call_0", "type": "function",
        "function": {"name": "read_file", "arguments": "{\"path\": \"README.md\"}"}});
    json!([
        {"role": "system", "content": "You are a careful assistant."},
        {"role": "user", "content": user},
        {"role": "assistant", "content": "", "reasoning_content": "The file holds the answer.", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_0", "content": "ok"},
        {"role": "user", "content": "Thanks."}
    ])
}

/// The input evidence, negotiated once per run: the template identity, then a streamed token-ID generation that
/// must take the IDs as given and report usage with cached tokens. Anything less is a text arm, which `require`
/// refuses before any turn is sent.
async fn negotiate(ctx: &Ctx, want: ForceInput) -> anyhow::Result<Input> {
    let conv = probe_conversation(ctx.profile.vision == Some(true));
    let template = |effort: Option<&str>| {
        let mut t = opts(&[("tools", http::tools())]);
        t.extend(effort.map(|e| ("reasoning_effort".to_string(), json!(e))));
        t
    };
    let ids = rendered(ctx, &conv, &template(None)).await.ok();
    let reason = match (&ids, want) {
        (_, ForceInput::Never) => Some("never_requested"),
        (None, _) => Some("no_tokenize"),
        (Some(ids), _) => {
            let body = ctx.client.ids_body(ids, &opts(&[("max_tokens", json!(1))]));
            match ctx.client.send("/completions", body, patient(ctx)).await {
                Err(_) => Some("token_prompt_refused"),
                Ok(c) if c.prompt_tokens() != Some(ids.len() as u64) || c.cached_tokens().is_none() => {
                    Some("token_prompt_unproven")
                }
                Ok(_) => None,
            }
        }
    };
    if let (ForceInput::Require, Some(r)) = (want, reason) {
        return Err(config_err(format!(
            "--force-input-tokens require: token-ID input is unavailable on this server ({r}); nothing was replayed"
        )));
    }
    let effort = match reason {
        None => {
            let (low, high) = (
                rendered(ctx, &conv, &template(Some("low"))).await,
                rendered(ctx, &conv, &template(Some("high"))).await,
            );
            Some(matches!((low, high), (Ok(a), Ok(b)) if a != b))
        }
        Some(_) => None,
    };
    Ok(Input {
        requested: want,
        evidence: if reason.is_none() { Evidence::TokenIds } else { Evidence::Text },
        template_sha256: ids.as_deref().map_or_else(|| "unknown".into(), ids_sha256),
        text_reason: reason,
        reasoning_effort_rendered: effort,
    })
}

/// One probe per run, on the arm's input path. An unforced control must stop by half of `PROBE_CAP`; then the first
/// declared mechanism that drives the same request, differing only in its forcing key, to the cap is the run's. None
/// refuses frozen mode. The control also shows whether the server reports cached tokens, without which no turn's
/// cache preparation can be checked: that refuses too, before any turn.
async fn probe_forcing(ctx: &Ctx, token: bool, declared: &[Forcing]) -> anyhow::Result<Forcing> {
    let messages = json!([{"role": "user", "content": PROBE_PROMPT}]);
    let fields = opts(&[("stream", json!(true)), ("max_tokens", json!(PROBE_CAP)), ("temperature", json!(0))]);
    let none = Map::new();
    let control = match generate(ctx, token, &messages, &none, &fields).await.2 {
        Err(e) => anyhow::bail!("the forcing probe's control request failed ({})", category(&e)),
        Ok(c) => c,
    };
    if !control.gen_tokens().is_some_and(|n| n <= PROBE_CAP / 2) {
        return Err(config_err(format!(
            "the forcing probe's prompt did not stop early with usage on this server, so no forcing can be proven: \
             {NO_FORCING}"
        )));
    }
    if control.cached_tokens().is_none() {
        return Err(config_err(
            "the server reports no cached tokens (usage.prompt_tokens_details.cached_tokens), so no turn's cache \
             preparation can be checked: enable that report on the server before a frozen replay",
        ));
    }
    for f in declared {
        let mut extra = fields.clone();
        f.apply(&mut extra, PROBE_CAP);
        if let Ok(c) = generate(ctx, token, &messages, &none, &extra).await.2
            && c.gen_tokens().is_some_and(|g| g >= PROBE_CAP)
        {
            return Ok(f.clone());
        }
    }
    Err(config_err(NO_FORCING))
}

/// The tag that leads a turn's prompt and the seed it is sent with, from (seed, block, turn), as `measure` derives its
/// prompts: two arms with one seed and block send the same, and other blocks share no prefix with them.
fn derive(seed: &str, block: u32, t: &Turn) -> (String, u64) {
    let d = Sha256::digest(format!("{seed}\u{1f}{block}\u{1f}{}\u{1f}{}", t.session_id, t.turn_index).as_bytes());
    let n = u64::from_be_bytes(d[8..16].try_into().expect("a 32-byte digest"));
    (hex::encode(&d[..8]), n & 0x7fff_ffff)
}

/// A corpus request split by where each field goes; anything off the closed lists is recorded only, and so is `stop`
/// in frozen mode (a stop would end a forced stream). Live mode sends it.
#[derive(Default)]
struct Split {
    template: Map<String, Value>,
    fields: Map<String, Value>,
    sampler: Map<String, Value>,
    deviations: Vec<&'static str>,
    not_forwarded: Vec<String>,
}

fn split_request(req: &Map<String, Value>, token: bool, effort_rendered: bool, live: bool) -> Split {
    let mut s = Split::default();
    for (k, v) in req {
        let key = k.as_str();
        match key {
            "stop" if !live => s.deviations.push("stop_dropped"),
            "stop" => {
                s.fields.insert(k.clone(), v.clone());
            }
            // Chat-only fields `/completions` cannot honour from token IDs.
            "tool_choice" if token => s.deviations.push("tool_choice_dropped"),
            "response_format" if token => s.deviations.push("response_format_dropped"),
            "parallel_tool_calls" if token => s.deviations.push("parallel_tool_calls_dropped"),
            "reasoning_effort" if token && !effort_rendered => {
                s.deviations.push("reasoning_effort_not_rendered");
                s.template.insert(k.clone(), v.clone());
            }
            _ if TEMPLATE.contains(&key) => {
                s.template.insert(k.clone(), v.clone());
            }
            _ if SAMPLER.contains(&key) || THINKING.contains(&key) || TOOLING.contains(&key) => {
                if SAMPLER.contains(&key) {
                    // A string, array or object may be corpus text: it is recorded as its JSON type only.
                    let kept = match v {
                        Value::String(_) => json!("string"),
                        Value::Array(_) => json!("array"),
                        Value::Object(_) => json!("object"),
                        _ => v.clone(),
                    };
                    s.sampler.insert(k.clone(), kept);
                }
                s.fields.insert(k.clone(), v.clone());
            }
            _ if NAMED.split_whitespace().any(|n| n == key) => s.not_forwarded.push(k.clone()),
            _ => s.not_forwarded.push("unlisted_key".into()),
        }
    }
    s.deviations.sort();
    s
}

/// Each listed image's `sha256:` reference, mapped to its private file inline: the file must lie under the private
/// directory and hash to its reference. A missing reference or file, or another hash, leaves the turn uncovered.
fn resolve_images(t: &Turn, dir: &Path) -> Result<BTreeMap<String, String>, Status> {
    let unavailable = |_| Status::ImageUnavailable;
    let root = std::fs::canonicalize(dir).map_err(unavailable)?;
    let mut out = BTreeMap::new();
    for img in &t.images {
        let Some(r) = &img.private_ref else { return Err(Status::ImageUnavailable) };
        let path = std::fs::canonicalize(root.join(r)).map_err(unavailable)?;
        // Containment first: a reference outside the private directory is never opened.
        if !path.starts_with(&root) {
            return Err(Status::ImageUnavailable);
        }
        let bytes = std::fs::read(&path).map_err(unavailable)?;
        if sha256_hex(&bytes) != img.sha256 {
            return Err(Status::ImageUnavailable);
        }
        out.insert(img.sha256.clone(), vision::data_url(&bytes).ok_or(Status::ImageUnavailable)?);
    }
    Ok(out)
}

/// The messages as sent, the tag leading the first message's content and the images placed, and the count of
/// distinct images placed.
fn prepare(messages: &[Value], tag: &str, images: &BTreeMap<String, String>) -> Result<(Value, usize), Status> {
    let mut m = messages.to_vec();
    let lead = format!("[{tag}] ");
    match m.first_mut().and_then(|f| f.get_mut("content")) {
        Some(Value::String(s)) => s.insert_str(0, &lead),
        Some(Value::Array(parts)) => parts.insert(0, json!({"type": "text", "text": lead})),
        _ => return Err(Status::Untaggable),
    }
    let placed = place_images(&mut m, images)?;
    Ok((Value::Array(m), placed))
}

/// Every `image_url` part whose URL is a listed image's `sha256:` reference carries that image inline; any other image
/// part is unavailable. A part neither text nor `image_url` is never forwarded (`unsupported_part`): an engine may
/// fetch a media URL from another host. The distinct images placed.
fn place_images(m: &mut [Value], images: &BTreeMap<String, String>) -> Result<usize, Status> {
    let mut placed = BTreeSet::new();
    for part in m.iter_mut().filter_map(|x| x.get_mut("content")).filter_map(Value::as_array_mut).flatten() {
        match part.get("type").and_then(Value::as_str) {
            Some("text") => continue,
            Some("image_url") => {}
            _ => return Err(Status::UnsupportedPart),
        }
        let key = part.pointer("/image_url/url").and_then(Value::as_str).filter(|u| images.contains_key(*u));
        let key = key.ok_or(Status::ImageUnavailable)?.to_string();
        part["image_url"]["url"] = json!(images[&key]);
        placed.insert(key);
    }
    Ok(placed.len())
}

fn history_label(h: History) -> &'static str {
    match h {
        History::First => "first",
        History::Extends(_) => "extends",
        History::Retry(_) => "retry",
        History::Unrelated => "unrelated",
        History::Rewritten => "history_rewritten",
    }
}

/// One turn, prepared (cold, or for an extending turn under `append`, its previous turn's prompt sent first under
/// this turn's tag), sent, and checked: completed only with its cache preparation held and `budget.frozen` tokens.
async fn replay_turn(ctx: &Ctx, arm: &Arm<'_>, corpus: &Corpus, t: &Turn, lineage_group: usize) -> TurnRecord {
    let (o, token) = (arm.o, arm.token);
    let prev = match (o.cache, t.history) {
        (Cache::Append, History::Extends(i)) => {
            corpus.turns.iter().find(|p| p.session_id == t.session_id && p.turn_index == i)
        }
        _ => None,
    };
    let split = split_request(&t.request, token, arm.effort_rendered, false);
    let mut r = turn_record(o, t, lineage_group, &split, token);
    r.cache_preparation = if prev.is_some() { Cache::Append } else { Cache::Cold };
    let status = send_turn(ctx, arm, t, prev, &split, &mut r).await;
    r.status = status.label();
    r.fixed_work = status == Status::Completed;
    r
}

/// A turn's row before anything is sent: an `error` gap until its outcome is known.
fn turn_record(o: &Options, t: &Turn, lineage_group: usize, split: &Split, token: bool) -> TurnRecord {
    TurnRecord {
        line: t.line,
        turn_index: t.turn_index,
        corpus_request_sha256: t.corpus_request_sha256.clone(),
        lineage_group,
        history: history_label(t.history),
        cache_preparation: Cache::Cold,
        budget: json!({"cap": t.budget.cap, "frozen": t.budget.frozen}),
        tag_position: json!("unknown"),
        sampler: if split.sampler.is_empty() { json!("missing") } else { Value::Object(split.sampler.clone()) },
        request_deviation: split.deviations.clone(),
        not_forwarded: split.not_forwarded.clone(),
        input_evidence: if token { Evidence::TokenIds } else { Evidence::Text },
        input_token_sha256: None,
        sent_request_sha256: None,
        sent_request_sha256_without_forcing: None,
        status: Status::Error.label(),
        fixed_work: false,
        error_category: None,
        concurrency: 1,
        recorded_class_split_describes_replayed_tokens: o
            .serving_key
            .as_deref()
            .is_some_and(|k| k != "unknown" && k == t.serving_key),
        prep_prompt_tokens: None,
        prompt_tokens: None,
        cached_tokens: None,
        completion_tokens: None,
        finish_reason: None,
        ttft_s: None,
        wall_s: None,
        decode_tok_s: None,
        repetition: None,
        stream: None,
        expected_cached_tokens: None,
        window_decode_tok_s: None,
    }
}

/// What every turn of a run shares: the options, the negotiated input path and the probed forcing.
struct Arm<'a> {
    o: &'a Options,
    token: bool,
    /// The server has `/tokenize`: the tag's position in each prompt can be found.
    tokenize: bool,
    effort_rendered: bool,
    forcing: &'a Forcing,
}

/// The tag's position in the rendered prompt: the first ID that differs from the same prompt under another tag (each
/// hex digit moved by 8, so the two differ from their first character).
async fn tag_position(
    ctx: &Ctx,
    t: &Turn,
    tag: &str,
    images: &BTreeMap<String, String>,
    split: &Split,
) -> Option<usize> {
    let other: String =
        tag.chars().filter_map(|c| c.to_digit(16).and_then(|d| char::from_digit((d + 8) % 16, 16))).collect();
    let (ours, theirs) = (prepare(&t.messages, tag, images).ok()?.0, prepare(&t.messages, &other, images).ok()?.0);
    let (a, b) =
        (rendered(ctx, &ours, &split.template).await.ok()?, rendered(ctx, &theirs, &split.template).await.ok()?);
    a.iter().zip(&b).position(|(x, y)| x != y)
}

async fn send_turn(
    ctx: &Ctx,
    arm: &Arm<'_>,
    t: &Turn,
    prev: Option<&Turn>,
    split: &Split,
    r: &mut TurnRecord,
) -> Status {
    let (token, forcing) = (arm.token, arm.forcing);
    let (tag, seed) = derive(&arm.o.seed, arm.o.block, t);
    let tag = tag.as_str();
    let Some(frozen) = t.budget.frozen.filter(|n| *n > 0) else { return Status::NoFrozenBudget };
    let images = match resolve_images(t, &arm.o.private_dir) {
        Ok(_) if token && !t.images.is_empty() => return Status::ImageOnTokenInput,
        Ok(m) => m,
        Err(s) => return s,
    };
    let messages = match prepare(&t.messages, tag, &images) {
        Ok((m, placed)) if placed == images.len() => m,
        Ok(_) => return Status::ImageUnavailable,
        Err(s) => return s,
    };
    // A tag past one page leaves a shared prefix (a tool block rendered first) that no cold turn can avoid reading.
    let tag_at = match arm.tokenize {
        true => tag_position(ctx, t, tag, &images, split).await,
        false => None,
    };
    r.tag_position = tag_at.map_or(json!("unknown"), |p| json!(p));
    if tag_at.is_some_and(|p| p as u64 > CACHE_PAGE_TOKENS) {
        return Status::Untaggable;
    }
    if let Some(p) = prev {
        let prep = match prepare(&p.messages, tag, &images) {
            Ok((m, _)) => m,
            Err(s) => return s,
        };
        let fields = opts(&[("stream", json!(true)), ("max_tokens", json!(1))]);
        match generate(ctx, token, &prep, &split.template, &fields).await.2 {
            Ok(c) => r.prep_prompt_tokens = c.prompt_tokens(),
            Err(e) => {
                r.error_category = Some(category(&e));
                return Status::Error;
            }
        }
    }
    let mut fields = split.fields.clone();
    fields.extend([("stream".into(), json!(true)), ("max_tokens".into(), json!(frozen)), ("seed".into(), json!(seed))]);
    forcing.apply(&mut fields, frozen);
    let (body, ids, out) = generate(ctx, token, &messages, &split.template, &fields).await;
    if let Some(b) = &body {
        r.sent_request_sha256 = Some(sent_sha256(b, None));
        r.sent_request_sha256_without_forcing = Some(sent_sha256(b, Some(forcing.key())));
    }
    r.input_token_sha256 = ids;
    let c = match out {
        Ok(c) => c,
        Err(e) => {
            r.error_category = Some(category(&e));
            return Status::Error;
        }
    };
    r.observe(&c);
    // Cold: nothing past the tag's position (one page when it is unknown). Append: at most the preparation's prompt
    // and its sampled token (more means the cache already held this turn, from an earlier run of this block), and no
    // more missed than `measure` allows.
    let cache_held = match (prev, r.cached_tokens, r.prep_prompt_tokens) {
        (None, Some(cached), _) => cached <= tag_at.map_or(CACHE_PAGE_TOKENS, |p| p as u64),
        (Some(_), Some(cached), Some(prep)) => {
            let missed = prep.saturating_sub(cached);
            cached <= prep + 1 && (missed as f64 <= APPEND_MISS * prep as f64 || missed <= CACHE_PAGE_TOKENS)
        }
        _ => false,
    };
    match c.gen_tokens() {
        None => Status::NoUsage,
        Some(_) if !cache_held => Status::CachePrepViolated,
        Some(n) if n < frozen => Status::EarlyStop,
        Some(_) => Status::Completed,
    }
}

/// The run: input negotiation, the forcing probe, then every turn in corpus order, one request at a time.
pub async fn run(ctx: &Ctx, corpus: &Corpus, o: &Options) -> anyhow::Result<Run> {
    let mechanisms = declared(&ctx.profile);
    if mechanisms.is_empty() {
        return Err(config_err(NO_FORCING));
    }
    let input = negotiate(ctx, o.force_input).await?;
    let token = input.evidence == Evidence::TokenIds;
    let forcing = probe_forcing(ctx, token, &mechanisms).await?;
    let tokenize = input.template_sha256 != "unknown";
    let arm =
        Arm { o, token, tokenize, effort_rendered: input.reasoning_effort_rendered != Some(false), forcing: &forcing };
    let mut turns = Vec::with_capacity(corpus.turns.len());
    for (t, g) in corpus.turns.iter().zip(session::turn_groups(corpus)) {
        turns.push(replay_turn(ctx, &arm, corpus, t, g).await);
    }
    Ok(record(ctx, corpus, o, input, &forcing, turns))
}

/// The run record of these turns, at concurrency 1 and without a cohort.
fn record(ctx: &Ctx, corpus: &Corpus, o: &Options, input: Input, forcing: &Forcing, turns: Vec<TurnRecord>) -> Run {
    let (mut counts, mut not_forwarded, mut request_deviations) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    for t in &turns {
        *counts.entry(t.status).or_insert(0) += 1;
        t.not_forwarded.iter().for_each(|k| *not_forwarded.entry(k.clone()).or_insert(0) += 1);
        t.request_deviation.iter().for_each(|k| *request_deviations.entry(*k).or_insert(0) += 1);
    }
    Run {
        schema: RUN_SCHEMA,
        tool: TOOL_BUILD,
        created_utc: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        mode: "frozen",
        text_tier: corpus.tier,
        corpus_sha256: o.corpus_sha256.clone(),
        arm: o.arm.clone(),
        seed: o.seed.clone(),
        block: o.block,
        model: ctx.client.model.clone(),
        concurrency: 1,
        cache: o.cache,
        forcing: forcing.label(),
        input,
        serving_key: o.serving_key.clone(),
        recorded_class_split_describes_replayed_tokens: turns
            .iter()
            .all(|t| t.recorded_class_split_describes_replayed_tokens),
        counts,
        not_forwarded,
        request_deviations,
        turns,
        cohort: None,
    }
}
