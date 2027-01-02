//! Capability and contract checklist (N01–N13), in two modes:
//!
//! * **auto** (no profile): discovers the model and its window from `/v1/models` and reports what the
//!   server does. A capability the server does not offer is SKIP or WARN; broken behaviour is FAIL.
//! * **profile**: enforces every requirement the target profile declares.
//!
//! Every probe runs in its own task. A panic, a timeout or a malformed response becomes a FAIL (or an
//! incomplete-coverage WARN for timeouts) row with that probe's ID: a probe can never vanish from the report.
//! `--behaviour` adds the concurrent behaviour layer ([`behaviour`], N20 onwards).

pub mod behaviour;
pub mod cache_usage;
pub mod context_replay;
pub mod messages;
pub mod pyjudge;
pub mod quality;
pub mod reasoning;
pub mod reasoning_history;
pub mod row_replay;
pub mod tier;
pub mod tools;
pub mod vision;

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value, json};

use crate::http::{ApiError, Client, Deadline};
use crate::schema::{Finding, Findings, Status, TargetProfile};

/// Shared state of one check run.
#[derive(Clone)]
pub struct Ctx {
    pub client: Client,
    pub profile: Arc<TargetProfile>,
    /// Zero-config discovery mode: absent capabilities are SKIP/WARN, not FAIL.
    pub auto: bool,
    /// Some response carried a separate reasoning field.
    pub reasoning_seen: Arc<AtomicBool>,
    /// image-read passed (auto mode treats vision as served from then on).
    pub vision_seen: Arc<AtomicBool>,
    /// `/v1/models` max_model_len, when reported.
    pub max_model_len: Option<u64>,
    /// Binary to re-execute as the Python judge worker (normally this sonde-llm binary); None = in process.
    pub judge_exe: Option<std::path::PathBuf>,
}

impl Ctx {
    pub fn new(client: Client, profile: TargetProfile, auto: bool, max_model_len: Option<u64>) -> Self {
        Ctx {
            client,
            profile: Arc::new(profile),
            auto,
            reasoning_seen: Arc::new(AtomicBool::new(false)),
            vision_seen: Arc::new(AtomicBool::new(false)),
            max_model_len,
            judge_exe: None,
        }
    }
    /// Clone sharing the connection pool and capability observations, with an isolated failure-excerpt buffer so
    /// concurrent probes cannot wipe each other's excerpts.
    pub fn isolated(&self) -> Self {
        Ctx { client: self.client.scoped(self.client.deadline), ..self.clone() }
    }
    pub fn saw_reasoning(&self) -> bool {
        self.reasoning_seen.load(Ordering::Relaxed)
    }
    pub fn note_reasoning(&self, r: &crate::http::Completion) {
        if !r.message.reasoning.trim().is_empty() {
            self.reasoning_seen.store(true, Ordering::Relaxed);
        }
    }
    /// Reasoning is declared by the profile, or (auto mode) observed.
    pub fn reasoning_expected(&self) -> bool {
        self.profile.declares_reasoning() || (self.auto && self.saw_reasoning())
    }
    /// Vision is declared by the profile, or (auto mode) proven by a passing image-read.
    pub fn vision_expected(&self) -> bool {
        self.profile.vision == Some(true) || (self.auto && self.vision_seen.load(Ordering::Relaxed))
    }
    /// A capability is absent: SKIP in auto mode, FAIL against a profile.
    pub fn absent(&self) -> Status {
        if self.auto { Status::Skip } else { Status::Fail }
    }
    /// Suspicious but possibly intended: WARN in auto mode, FAIL against a profile.
    pub fn soft(&self) -> Status {
        if self.auto { Status::Warn } else { Status::Fail }
    }
}

/// What one probe concluded.
#[derive(Debug, Clone)]
pub struct Probe {
    pub status: Status,
    pub detail: String,
    pub metrics: Value,
    /// Additional rows (e.g. a fallback WARN) emitted next to the probe's own row.
    pub extra: Vec<Finding>,
}

impl Probe {
    pub fn new(status: Status, detail: impl Into<String>, metrics: Value) -> Self {
        Probe { status, detail: detail.into(), metrics, extra: Vec::new() }
    }
    pub fn ok(ok: bool, detail: impl Into<String>, metrics: Value) -> Self {
        Probe::new(Status::from_ok(ok), detail, metrics)
    }
    pub fn with(mut self, f: Finding) -> Self {
        self.extra.push(f);
        self
    }
}

pub type ProbeFuture = Pin<Box<dyn Future<Output = Result<Probe, ApiError>> + Send + 'static>>;

/// A finding row built outside a `Findings` collector.
pub fn row(layer: &str, id: &str, need: &str, status: Status, detail: impl Into<String>, fix: &str) -> Finding {
    Finding {
        layer: layer.into(),
        id: id.into(),
        need: need.into(),
        status,
        location: "runtime".into(),
        detail: detail.into(),
        fix: fix.into(),
        metrics: None,
    }
}

/// Run one probe in its own task: exactly one row with this ID always results.
pub async fn run_probe(f: &mut Findings, client: &Client, id: &str, need: &str, fix: &str, fut: ProbeFuture) {
    client.clear_recent();
    if let Err(e) = client.deadline.left() {
        f.add(id, need, Status::Warn, format!("not run: {e}")).fix(fix);
        return;
    }
    let outcome = tokio::spawn(fut).await;
    let excerpts = || Value::Array(client.recent());
    match outcome {
        Ok(Ok(p)) => {
            let mut metrics = p.metrics;
            if p.status != Status::Pass && p.status != Status::Skip {
                attach(&mut metrics, "excerpts", excerpts());
            }
            f.add(id, need, p.status, p.detail).fix(fix).metrics(metrics);
            for mut x in p.extra {
                if x.status == Status::Warn || x.status == Status::Fail {
                    let mut m = x.metrics.take().unwrap_or(Value::Null);
                    attach(&mut m, "excerpts", excerpts());
                    x.metrics = Some(m);
                }
                f.items.push(x);
            }
        }
        Ok(Err(e)) => {
            let status = if e.is_timeout() { Status::Warn } else { Status::Fail };
            let detail = if e.is_timeout() { format!("incomplete coverage: {e}") } else { e.to_string() };
            f.add(id, need, status, detail).fix(fix).metrics(json!({"excerpts": excerpts()}));
        }
        Err(join) => {
            let why = if join.is_panic() { "probe task panicked" } else { "probe task was cancelled" };
            f.add(id, need, Status::Fail, format!("{why}; coverage incomplete")).fix(fix);
        }
    }
}

fn attach(metrics: &mut Value, key: &str, v: Value) {
    if !metrics.is_object() {
        let old = metrics.take();
        *metrics = if old.is_null() { json!({}) } else { json!({"value": old}) };
    }
    if let Value::Object(o) = metrics {
        o.insert(key.into(), v);
    }
}

/// Discovered server facts.
#[derive(Debug, Clone)]
pub struct Discovery {
    pub model: String,
    pub models: Vec<String>,
    pub max_model_len: Option<u64>,
}

/// Resolve the model from `/v1/models`: the requested one must be listed; without a request, the first.
pub async fn discover(client: &Client, wanted: Option<&str>) -> Result<Discovery, ApiError> {
    let cards = client.models().await?;
    let models: Vec<String> = cards.iter().map(|c| c.id.clone()).collect();
    let card = match wanted {
        Some(w) => cards.iter().find(|c| c.id == w).ok_or_else(|| {
            ApiError::Config(format!("model {w} is not listed by /v1/models ({} listed)", models.len()))
        })?,
        None => cards.first().ok_or_else(|| ApiError::Protocol("/v1/models lists no model".into()))?,
    };
    Ok(Discovery { model: card.id.clone(), models, max_model_len: card.max_model_len })
}

/// The live layer: every N01–N13 probe the profile (or discovery) calls for.
///
/// Independent functional probes run concurrently (with isolated excerpt buffers and canonical output order), while
/// latency-sensitive TTFT probes (`image-ingest`, `prefix-cache`, `prefix-append`) run isolated so concurrent load
/// never distorts their ratios.
pub async fn run_live(ctx: &Ctx) -> Vec<Finding> {
    // Wave 1: independent functional probes (also populates `reasoning_seen` / `vision_seen` for auto mode).
    let (f_quality, f_stop, f_sampling, (f_vision_rh, want_ingest), f_tools) = tokio::join!(
        async {
            let mut f = Findings::new("live");
            quality::run(&ctx.isolated(), &mut f).await;
            f.items
        },
        async {
            let mut f = Findings::new("live");
            quality::run_stop(&ctx.isolated(), &mut f).await;
            f.items
        },
        async {
            let mut f = Findings::new("live");
            quality::run_sampling(&ctx.isolated(), &mut f).await;
            f.items
        },
        async {
            let mut f = Findings::new("live");
            let want_ingest = vision::run_read_and_history(&ctx.isolated(), &mut f).await;
            (f.items, want_ingest)
        },
        async {
            let mut f = Findings::new("live");
            tools::run(&ctx.isolated(), &mut f).await;
            f.items
        },
    );

    // Wave 2: TTFT/cache-timing probes run isolated (uncontended).
    let mut f_vision_ingest = Findings::new("live");
    if want_ingest {
        vision::run_ingest(&ctx.isolated(), &mut f_vision_ingest).await;
    }
    let mut f_prefix_cache = Findings::new("live");
    cache_usage::run_prefix_cache(&ctx.isolated(), &mut f_prefix_cache).await;
    let mut f_prefix_append = Findings::new("live");
    cache_usage::run_prefix_append(&ctx.isolated(), &mut f_prefix_append).await;

    // Wave 3: reasoning, SSE usage schema, and Anthropic Messages probes (after quality sets auto `reasoning_seen`).
    let (f_efforts, f_reasoning_history, f_stream_usage, f_long_answers, f_messages) = tokio::join!(
        async {
            let mut f = Findings::new("live");
            reasoning::run_efforts(&ctx.isolated(), &mut f).await;
            f.items
        },
        async {
            let mut f = Findings::new("live");
            reasoning_history::run(&ctx.isolated(), &mut f).await;
            f.items
        },
        async {
            let mut f = Findings::new("live");
            cache_usage::run_stream_usage(&ctx.isolated(), &mut f).await;
            f.items
        },
        async {
            let mut f = Findings::new("live");
            reasoning::run_long_answers(&ctx.isolated(), &mut f).await;
            f.items
        },
        async {
            let mut f = Findings::new("live");
            messages::run(&ctx.isolated(), &mut f).await;
            f.items
        },
    );

    // Preserve exact canonical row order.
    let mut items = Vec::new();
    items.extend(f_quality);
    items.extend(f_stop);
    items.extend(f_sampling);
    items.extend(f_vision_rh);
    items.extend(f_vision_ingest.items);
    items.extend(f_prefix_cache.items);
    items.extend(f_prefix_append.items);
    items.extend(f_efforts);
    items.extend(f_tools);
    items.extend(f_reasoning_history);
    items.extend(f_stream_usage);
    items.extend(f_long_answers);
    items.extend(f_messages);
    items
}

/// `gate --smoke`'s live set: a few rows that each fail within seconds on a broken boot. The full gate runs the
/// rest of N01–N13 and the replay.
/// * `raw-paris` (N12): the raw completions route decodes a known fact (garbage from a broken kernel or graph).
/// * `chat-mult` (N12): the chat template renders and greedy decode gives the exact answer.
/// * `stop-sequence` (N12): a stop sequence ends the answer where it starts (a drafter can accept it mid-batch).
/// * `image-read` (N01, when vision is declared): the vision tower loaded and reads a screenshot.
/// * `prefix-cache` (N03, N04): prefix caching is on, reused and reported (a fallback launch serves without it).
/// * `effort-and-reasoning` (N05, N07): the reasoning parser and effort forwarding came up with this boot.
/// * `tools-json` (N08): the tool parser and automatic tool choice came up.
/// * `reasoning-history` (N13): prior reasoning still reaches the rendered prompt (one-token requests).
pub async fn run_smoke_live(ctx: &Ctx, deadline: Deadline) -> Vec<Finding> {
    let live = ctx.client.deadline.min(deadline).capped(ctx.profile.live_budget_s);
    let ctx = Ctx { client: ctx.client.scoped(live), ..ctx.clone() };
    // Every known answer: a few seconds that catch decode corrupted by a kernel, a quantization or the KV cache.
    let (f_quality, f_stop, f_vision, f_tools) = tokio::join!(
        async {
            let mut f = Findings::new("live");
            quality::run(&ctx.isolated(), &mut f).await;
            f.items
        },
        async {
            let mut f = Findings::new("live");
            quality::run_stop(&ctx.isolated(), &mut f).await;
            f.items
        },
        async {
            let mut f = Findings::new("live");
            vision::run_read(&ctx.isolated(), &mut f).await;
            f.items
        },
        async {
            let mut f = Findings::new("live");
            tools::run_modes(&ctx.isolated(), &mut f, &[false]).await;
            f.items
        },
    );
    let mut f_cache = Findings::new("live");
    cache_usage::run_prefix_cache(&ctx.isolated(), &mut f_cache).await;
    let (f_efforts, f_history) = tokio::join!(
        async {
            let mut f = Findings::new("live");
            reasoning::run_efforts(&ctx.isolated(), &mut f).await;
            f.items
        },
        async {
            let mut f = Findings::new("live");
            reasoning_history::run(&ctx.isolated(), &mut f).await;
            f.items
        },
    );
    let mut items = Vec::new();
    items.extend(f_quality);
    items.extend(f_stop);
    items.extend(f_vision);
    items.extend(f_cache.items);
    items.extend(f_efforts);
    items.extend(f_tools);
    items.extend(f_history);
    items
}

/// `--behaviour`: the concurrent behaviour probes, under their own cap within the deadline.
pub async fn run_behaviour(ctx: &Ctx, deadline: Deadline) -> Vec<Finding> {
    let d = ctx.client.deadline.min(deadline).capped(ctx.profile.behaviour.budget_s);
    behaviour::run(&Ctx { client: ctx.client.scoped(d), ..ctx.clone() }).await
}

/// Live, then (optionally) replay, each under its own cap within one deadline.
pub async fn run_check(
    ctx: &Ctx,
    replay: bool,
    recorded: Option<&std::path::Path>,
    deadline: Deadline,
) -> Vec<Finding> {
    let mut out = Vec::new();
    let live = ctx.client.deadline.min(deadline).capped(ctx.profile.live_budget_s);
    let live_ctx = Ctx { client: ctx.client.scoped(live), ..ctx.clone() };
    out.extend(run_live(&live_ctx).await);
    if replay {
        if deadline.left().is_err() {
            out.push(row(
                "replay",
                "budget",
                "N11",
                Status::Fail,
                "Total budget exhausted; replay not run",
                "Increase --budget.",
            ));
        } else {
            let d = deadline.capped(ctx.profile.replay_budget_s);
            let replay_ctx = Ctx { client: ctx.client.scoped(d), ..ctx.clone() };
            out.extend(context_replay::run(&replay_ctx, recorded).await);
            let mut lc = Findings::new("live");
            tools::run_longctx_write(&replay_ctx, &mut lc).await;
            out.extend(lc.items);
        }
    }
    out
}
