//! OpenAI JSON/SSE transport with hard deadlines.
//!
//! Safety rules: no proxy, redirects refused, credentials only from an environment variable named on the
//! command line and never printed, error bodies reduced to a safe category. Every request runs under the
//! layer [`Deadline`] and a per-read idle timeout, so a stuck or dripping stream is dropped, never waited on.
//! Responses are validated shape by shape: a malformed field is a protocol error (a FAIL), never a panic and
//! never a silent default.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

use eventsource_stream::{EventStreamError, Eventsource};
use futures_util::StreamExt;
use serde_json::{Map, Value, json};

use crate::text::redact;

static EPOCH: OnceLock<Instant> = OnceLock::new();

/// Monotonic seconds since the process first asked.
pub fn now_s() -> f64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// A wall-clock deadline shared by everything in one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Deadline {
    end: Instant,
}

impl Deadline {
    pub fn after(secs: f64) -> Self {
        let secs = if secs.is_finite() && secs > 0.0 { secs.min(1e7) } else { 0.0 };
        Deadline { end: Instant::now() + Duration::from_secs_f64(secs) }
    }
    pub fn left(&self) -> Result<Duration, ApiError> {
        let now = Instant::now();
        if now >= self.end {
            Err(ApiError::Timeout("time budget exhausted; coverage incomplete".into()))
        } else {
            Ok(self.end - now)
        }
    }
    pub fn remaining_s(&self) -> f64 {
        self.end.saturating_duration_since(Instant::now()).as_secs_f64()
    }
    pub fn min(self, other: Deadline) -> Deadline {
        if other.end < self.end { other } else { self }
    }
    /// This deadline, or `secs` from now if sooner.
    pub fn capped(self, secs: f64) -> Deadline {
        self.min(Deadline::after(secs))
    }
}

#[derive(Clone, thiserror::Error)]
pub enum ApiError {
    #[error("{path}: HTTP {status} ({category})")]
    Http { path: String, status: u16, category: String, body: String },
    #[error("{0}")]
    Timeout(String),
    #[error("{0}")]
    Transport(String),
    #[error("{0}")]
    Protocol(String),
    #[error("{0}")]
    Config(String),
}

impl std::fmt::Debug for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ApiError::Http { path, status, category, .. } => f
                .debug_struct("Http")
                .field("path", path)
                .field("status", status)
                .field("category", category)
                .field("body", &"<redacted>")
                .finish(),
            ApiError::Timeout(s) => f.debug_tuple("Timeout").field(s).finish(),
            ApiError::Transport(s) => f.debug_tuple("Transport").field(s).finish(),
            ApiError::Protocol(s) => f.debug_tuple("Protocol").field(s).finish(),
            ApiError::Config(s) => f.debug_tuple("Config").field(s).finish(),
        }
    }
}

impl ApiError {
    pub fn status(&self) -> Option<u16> {
        match self {
            ApiError::Http { status, .. } => Some(*status),
            _ => None,
        }
    }
    pub fn is_timeout(&self) -> bool {
        matches!(self, ApiError::Timeout(_))
    }
    /// The variant, as an enum label.
    pub fn kind(&self) -> &'static str {
        match self {
            ApiError::Http { .. } => "http",
            ApiError::Timeout(_) => "timeout",
            ApiError::Transport(_) => "transport",
            ApiError::Protocol(_) => "protocol",
            ApiError::Config(_) => "config",
        }
    }
    /// The first 400 bytes of an error body: only for synthetic-request parsing, never printed.
    pub fn body(&self) -> &str {
        match self {
            ApiError::Http { body, .. } => body,
            _ => "",
        }
    }
}

pub type ApiResult<T> = Result<T, ApiError>;

fn protocol(msg: &str) -> ApiError {
    ApiError::Protocol(msg.to_string())
}

/// A safe label for an HTTP error body: bodies may echo private paths or credentials.
pub fn error_category(body: &str) -> String {
    static IMG: OnceLock<regex::Regex> = OnceLock::new();
    let img = IMG.get_or_init(|| regex::Regex::new(r"At most (\d+) image").unwrap());
    if let Some(m) = img.captures(body) {
        return format!("image limit {}", &m[1]);
    }
    let lower = body.to_lowercase();
    if body.contains("reasoning_effort") {
        return "reasoning_effort rejected".into();
    }
    if lower.contains("maximum context length") || lower.contains("max_model_len") || lower.contains("too long") {
        return "context length exceeded".into();
    }
    if lower.contains("not found") || lower.contains("does not exist") {
        return "not found".into();
    }
    if lower.contains("validation") || lower.contains("literal_error") || lower.contains("invalid") {
        return "request validation error".into();
    }
    "error (body not kept)".into()
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub kind: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Message {
    pub content: String,
    pub reasoning: String,
    /// Which response field carried the reasoning (`reasoning_content` or `reasoning`).
    pub reasoning_key: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

impl Message {
    /// The assistant message as a client resends it (reasoning under the field it arrived in).
    pub fn to_history(&self) -> Value {
        let mut m = Map::new();
        m.insert("role".into(), json!("assistant"));
        m.insert("content".into(), json!(self.content));
        if !self.reasoning.is_empty() {
            m.insert(self.reasoning_key.clone().unwrap_or_else(|| "reasoning_content".into()), json!(self.reasoning));
        }
        if !self.tool_calls.is_empty() {
            let calls: Vec<Value> = self
                .tool_calls
                .iter()
                .map(|c| json!({"id": c.id, "type": c.kind, "function": {"name": c.name, "arguments": c.arguments}}))
                .collect();
            m.insert("tool_calls".into(), Value::Array(calls));
        }
        Value::Object(m)
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Usage {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub reasoning_tokens: Option<u64>,
}

/// One sampled token of a choice's `logprobs`, with the alternatives the server listed at its position.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TokenLogprob {
    pub token: String,
    pub logprob: Option<f64>,
    /// `top_logprobs` at this position as (token, logprob), in the server's order.
    pub top: Vec<(String, f64)>,
}

/// One completed (or deliberately cancelled) request.
#[derive(Debug, Clone, Default)]
pub struct Completion {
    pub message: Message,
    pub finish: Option<String>,
    pub done: bool,
    pub cancelled: bool,
    pub frames: u32,
    pub usage: Option<Usage>,
    pub prompt_token_ids: Option<Vec<u64>>,
    pub token_ids: Option<Vec<u64>>,
    /// The sampled tokens as text, from `logprobs` (chat `content[].token`, legacy `tokens`) when requested: token
    /// boundaries without token IDs.
    pub logprob_tokens: Option<Vec<String>>,
    /// The same entries with their logprob and the alternatives the server listed (`top_logprobs`).
    pub logprobs: Option<Vec<TokenLogprob>>,
    /// Process-relative seconds at submission.
    pub t_submit: f64,
    pub wall_s: f64,
    pub ttft_s: Option<f64>,
    /// Time from submission to the first non-empty answer token after a thinking phase (structured
    /// `reasoning_content`/`reasoning` switching to `content`/`tool_calls`, or inline `</think>` followed by answer
    /// text). `None` for non-thinking replies and for thinking replies truncated before answering.
    pub ttfa_s: Option<f64>,
    /// Process-relative seconds of the last output step inside the thinking phase before answering began.
    pub last_thinking_time: Option<f64>,
    /// Cumulative `usage.completion_tokens` at [`Completion::last_thinking_time`], when continuous usage arrived.
    pub thinking_step_tokens: Option<u64>,
    /// Process-relative seconds of every frame that carried generated content.
    pub frame_times: Vec<f64>,
    /// Process-relative seconds of every frame with an output delta, empty text included (a special token, a
    /// partial UTF-8 byte, a swallowed reasoning opener): one per engine step. A role announcement in the first
    /// frame is not one.
    pub step_times: Vec<f64>,
    /// `usage.completion_tokens` carried by each step frame, when the server sends usage on every frame (vLLM's
    /// continuous usage stats): cumulative, one per entry of `step_times` exactly when every step frame carried it.
    pub step_tokens: Vec<u64>,
    /// Process-relative seconds of the frame (or body) that carried the finish reason.
    pub finish_time: Option<f64>,
}

impl Completion {
    pub fn prompt_tokens(&self) -> Option<u64> {
        self.usage.as_ref().and_then(|u| u.prompt_tokens)
    }
    pub fn gen_tokens(&self) -> Option<u64> {
        self.usage.as_ref().and_then(|u| u.completion_tokens)
    }
    pub fn cached_tokens(&self) -> Option<u64> {
        self.usage.as_ref().and_then(|u| u.cached_tokens)
    }
    /// completion_tokens minus the first token, over the window from the first token to the end.
    pub fn decode_tok_s(&self) -> Option<f64> {
        let first = self.ttft_s?;
        let window = self.wall_s - first;
        let n = self.gen_tokens()?;
        (window > 0.0 && n > 1).then(|| (n.saturating_sub(1)) as f64 / window)
    }
    /// Gaps between generated-content frames, in milliseconds.
    pub fn frame_gaps_ms(&self) -> Vec<f64> {
        self.frame_times.windows(2).map(|w| (w[1] - w[0]) * 1000.0).collect()
    }
    /// The sampled tokens' logprobs, one per entry of [`Completion::logprobs`]; None when the server sent none or an
    /// entry has no number.
    pub fn logprob_values(&self) -> Option<Vec<f64>> {
        self.logprobs.as_ref()?.iter().map(|t| t.logprob).collect()
    }
    /// A successful terminal choice: stop, length or tool_calls, with [DONE]/a complete body.
    pub fn terminal_ok(&self) -> bool {
        self.done && !self.cancelled && matches!(self.finish.as_deref(), Some("stop" | "length" | "tool_calls" | "eos"))
    }
    /// True when a thinking reply hit `finish_reason == "length"` before emitting any answer token.
    pub fn thinking_truncated(&self) -> bool {
        if self.finish.as_deref() != Some("length") || self.ttfa_s.is_some() {
            return false;
        }
        let structured_thinking = !self.message.reasoning.is_empty()
            && self.message.content.trim().is_empty()
            && self.message.tool_calls.is_empty();
        let inline_unclosed = self.message.content.contains("<think>") && !self.message.content.contains("</think>");
        structured_thinking || inline_unclosed
    }
    /// Decode rate (tok/s) during the thinking phase only, when exact thinking-token evidence is available:
    /// - Pure-thinking replies (no answer emitted): `(completion_tokens - 1) / (t_last - t_first)`.
    /// - Mixed thinking + answer replies: `(reasoning_tokens - 1) / (t_last_thinking - t_first)` using
    ///   `usage.completion_tokens_details.reasoning_tokens` or per-frame continuous usage.
    ///
    /// Returns `None` for non-thinking replies or mixed replies without an exact reasoning token count.
    pub fn thinking_decode_tok_s(&self) -> Option<f64> {
        let &t0 = self.step_times.first()?;
        let has_thinking = !self.message.reasoning.is_empty() || self.message.content.contains("<think>");
        if !has_thinking {
            return None;
        }
        let generated = self.gen_tokens()?;
        if self.ttfa_s.is_none() {
            let pure_thinking = (!self.message.reasoning.is_empty()
                && self.message.content.trim().is_empty()
                && self.message.tool_calls.is_empty())
                || (self.message.content.contains("<think>") && !self.message.content.contains("</think>"));
            if !pure_thinking {
                return None;
            }
            let &t1 = self.step_times.last()?;
            return (generated > 1 && t1 > t0).then(|| (generated - 1) as f64 / (t1 - t0));
        }
        let t1 = self.last_thinking_time?;
        let n = self
            .usage
            .as_ref()
            .and_then(|u| u.reasoning_tokens)
            .or(self.thinking_step_tokens)
            .filter(|&n| n > 1 && n <= generated)?;
        (t1 > t0).then(|| (n - 1) as f64 / (t1 - t0))
    }
    pub fn metrics(&self) -> Value {
        json!({
            "t_submit": round3(self.t_submit), "wall_s": round3(self.wall_s), "ttft_s": self.ttft_s.map(round3),
            "prompt_tokens": self.prompt_tokens(), "gen_tokens": self.gen_tokens(), "cached_tokens": self.cached_tokens(),
            "decode_tok_s": self.decode_tok_s().map(round3), "frames": self.frames, "finish": self.finish,
            "cancelled": self.cancelled,
        })
    }
    /// Short, redacted model-output evidence for a FAIL/WARN finding.
    pub fn excerpt(&self) -> Value {
        let cut = |s: &str| s.chars().take(300).collect::<String>();
        let mut row = json!({"content": cut(&self.message.content), "reasoning": cut(&self.message.reasoning), "finish": self.finish});
        if !self.message.tool_calls.is_empty() {
            row["tool_args"] = Value::Array(self.message.tool_calls.iter().map(|c| json!(cut(&c.arguments))).collect());
        }
        redact_value(row)
    }
}

pub fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

fn redact_value(v: Value) -> Value {
    match v {
        Value::String(s) => Value::String(redact(&s)),
        Value::Array(a) => Value::Array(a.into_iter().map(redact_value).collect()),
        Value::Object(o) => Value::Object(o.into_iter().map(|(k, v)| (k, redact_value(v))).collect()),
        other => other,
    }
}

#[derive(Debug, Clone, Default)]
pub struct SendOpts {
    /// Close the stream after the first generated delta.
    pub cancel_after_first: bool,
    /// Per-read idle timeout; default the client's read timeout.
    pub idle: Option<Duration>,
    /// Close the request when this fires, still waiting for its response headers or streaming; the partial
    /// completion comes back marked cancelled.
    pub stop: Option<CancellationToken>,
    /// Receives the process-relative time of the first generated delta, as it arrives.
    pub first: Option<tokio::sync::mpsc::UnboundedSender<f64>>,
    /// Receives the time of every output step ([`Completion::step_times`]) as it arrives, so a caller can measure a
    /// request that is still streaming.
    pub steps: Option<tokio::sync::mpsc::UnboundedSender<f64>>,
    /// Receives the time of every non-empty content/reasoning/tool frame ([`Completion::frame_times`]) as it arrives.
    pub frames: Option<tokio::sync::mpsc::UnboundedSender<f64>>,
    /// Sent as this request's own `X-Request-Id`, never as a client default.
    pub request_id: Option<String>,
}

/// `gate --only`'s hook on one repeat's client: every completion request the probe sends goes out with its
/// `max_tokens` replaced when `max_tokens` is set and top logprobs asked for when `top_logprobs` is set, and each
/// request is kept with its budgets and its parsed response (terminal or not) or its error. The probe itself runs
/// unchanged and sees exactly what the server answered.
#[derive(Debug, Default)]
pub struct Tap {
    pub max_tokens: Option<u64>,
    pub top_logprobs: Option<u32>,
    sent: Mutex<Vec<Tapped>>,
}

/// One completion request a [`Tap`] saw.
#[derive(Debug, Clone)]
pub struct Tapped {
    /// `/chat/completions` or `/completions`.
    pub path: String,
    /// The probe's own `max_tokens`.
    pub asked_max_tokens: Option<u64>,
    /// The `max_tokens` sent.
    pub max_tokens: Option<u64>,
    /// The response, or why there was none (an HTTP error, a broken stream, the time budget).
    pub outcome: Result<Completion, String>,
    /// The HTTP status of an error response.
    pub status: Option<u16>,
}

impl Tap {
    pub fn new(max_tokens: Option<u64>, top_logprobs: Option<u32>) -> Self {
        Tap { max_tokens, top_logprobs, ..Default::default() }
    }

    /// Every request seen so far, in completion order.
    pub fn sent(&self) -> Vec<Tapped> {
        self.sent.lock().map(|s| s.clone()).unwrap_or_default()
    }

    async fn send(
        &self,
        c: &Client,
        path: &str,
        mut body: Value,
        opts: SendOpts,
        left: Duration,
    ) -> ApiResult<Completion> {
        let asked_max_tokens = body.get("max_tokens").and_then(Value::as_u64);
        if let Some(o) = body.as_object_mut() {
            if let Some(m) = self.max_tokens {
                o.insert("max_tokens".into(), json!(m));
            }
            match (self.top_logprobs, path == "/chat/completions") {
                (Some(k), true) => {
                    o.insert("logprobs".into(), json!(true));
                    o.insert("top_logprobs".into(), json!(k));
                }
                (Some(k), false) => {
                    o.insert("logprobs".into(), json!(k));
                }
                (None, _) => {}
            }
        }
        let max_tokens = body.get("max_tokens").and_then(Value::as_u64);
        let out = c.fetch_timed(path, body, opts, left).await;
        let status = out.as_ref().err().and_then(ApiError::status);
        let outcome = out.clone().map_err(|e| e.to_string());
        if let Ok(mut s) = self.sent.lock() {
            s.push(Tapped { path: path.into(), asked_max_tokens, max_tokens, outcome, status });
        }
        out
    }
}

fn origin(url: &str) -> Option<String> {
    reqwest::Url::parse(url).ok().map(|u| u.origin().ascii_serialization())
}

async fn stopped(t: &Option<CancellationToken>) {
    match t {
        Some(t) => t.cancelled().await,
        None => std::future::pending().await,
    }
}

#[derive(Debug, Clone, Default)]
pub struct Tokenized {
    pub tokens: Option<Vec<u64>>,
    pub prompt: Option<String>,
    pub count: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelCard {
    pub id: String,
    pub max_model_len: Option<u64>,
}

#[derive(Clone)]
pub struct Client {
    http: reqwest::Client,
    pub base: String,
    pub root: String,
    pub model: String,
    auth: Option<String>,
    pub read_timeout: Duration,
    pub deadline: Deadline,
    recent: Arc<Mutex<VecDeque<Value>>>,
    /// `gate --only`'s hook on every completion request ([`Tap`]); None everywhere else.
    tap: Option<Arc<Tap>>,
}

impl std::fmt::Debug for Client {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Client").field("base", &self.base).field("model", &self.model).finish_non_exhaustive()
    }
}

/// Validate a base URL: http(s), a host, no credentials, query or fragment.
pub fn check_base_url(url: &str) -> ApiResult<reqwest::Url> {
    let u =
        reqwest::Url::parse(url).map_err(|_| ApiError::Config("base URL must be an absolute http(s) URL".into()))?;
    if !matches!(u.scheme(), "http" | "https") || u.host_str().is_none() {
        return Err(ApiError::Config("base URL must be http(s) with a host".into()));
    }
    if !u.username().is_empty() || u.password().is_some() || u.query().is_some() || u.fragment().is_some() {
        return Err(ApiError::Config("base URL must not contain credentials, query or fragment".into()));
    }
    Ok(u)
}

pub fn http_client() -> ApiResult<reqwest::Client> {
    let _ = rustls::crypto::ring::default_provider().install_default();
    reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(10))
        .pool_max_idle_per_host(256)
        // Below uvicorn's 5 s default --timeout-keep-alive so pooled sockets are not reused after the server closes them.
        .pool_idle_timeout(Duration::from_secs(3))
        .build()
        .map_err(|e| ApiError::Config(format!("HTTP client: {e}")))
}

/// Convert a positive finite seconds value into a `Duration` without panicking on `NaN`, `inf`, or negative inputs.
pub fn checked_duration(secs: f64, name: &str) -> Result<Duration, ApiError> {
    if !secs.is_finite() || secs <= 0.0 || secs > 1e7 {
        return Err(ApiError::Config(format!("{name} must be a finite number in (0, 1e7], got {secs}")));
    }
    Ok(Duration::from_secs_f64(secs))
}

impl Client {
    /// `api_key_env` names an environment variable; the key value never appears in argv or output.
    pub fn new(
        base_url: &str,
        model: &str,
        api_key_env: Option<&str>,
        read_timeout_s: f64,
        deadline: Deadline,
    ) -> ApiResult<Self> {
        check_base_url(base_url)?;
        let base = base_url.trim_end_matches('/').to_string();
        let root = base.strip_suffix("/v1").unwrap_or(&base).to_string();
        let auth = match api_key_env {
            Some(name) => match std::env::var(name) {
                Ok(v) if !v.is_empty() => Some(format!("Bearer {v}")),
                _ => {
                    return Err(ApiError::Config(format!("API key environment variable {name} is missing/empty")));
                }
            },
            None => None,
        };
        Ok(Client {
            http: http_client()?,
            base,
            root,
            model: model.to_string(),
            auth,
            read_timeout: checked_duration(read_timeout_s, "read_timeout_s")?,
            deadline,
            recent: Arc::new(Mutex::new(VecDeque::new())),
            tap: None,
        })
    }

    /// Same connection pool and credentials, another deadline, its own evidence buffer.
    pub fn scoped(&self, deadline: Deadline) -> Client {
        let mut c = self.clone();
        c.deadline = deadline;
        c.recent = Arc::new(Mutex::new(VecDeque::new()));
        c
    }

    pub fn with_model(&self, model: &str) -> Client {
        let mut c = self.clone();
        c.model = model.to_string();
        c
    }

    /// The same client with every completion request passing through `tap`.
    pub fn tapped(&self, tap: Arc<Tap>) -> Client {
        let mut c = self.clone();
        c.tap = Some(tap);
        c
    }

    pub fn clear_recent(&self) {
        if let Ok(mut r) = self.recent.lock() {
            r.clear();
        }
    }

    pub fn recent(&self) -> Vec<Value> {
        self.recent.lock().map(|r| r.iter().cloned().collect()).unwrap_or_default()
    }

    fn remember(&self, v: Value) {
        if let Ok(mut r) = self.recent.lock() {
            if r.len() >= 6 {
                r.pop_front();
            }
            r.push_back(v);
        }
    }

    fn url(&self, path: &str, root: bool) -> String {
        format!("{}{}", if root { &self.root } else { &self.base }, path)
    }

    /// The key goes only to the listener's own origin: a separately configured URL (metrics, a gateway's
    /// neighbour) never receives it.
    fn request(&self, method: reqwest::Method, url: &str) -> reqwest::RequestBuilder {
        let mut b = self.http.request(method, url);
        if let Some(a) = &self.auth
            && origin(url).is_some_and(|o| Some(o) == origin(&self.base))
        {
            b = b.header(reqwest::header::AUTHORIZATION, a);
        }
        b
    }

    fn idle(&self, idle: Option<Duration>) -> ApiResult<Duration> {
        Ok(idle.unwrap_or(self.read_timeout).min(self.deadline.left()?))
    }

    async fn open(&self, path: &str, body: &Value, root: bool, idle: Option<Duration>) -> ApiResult<reqwest::Response> {
        self.open_with(path, body, root, idle, &[]).await
    }

    /// POST `body` to `path` under the server root with extra headers (e.g. `anthropic-version`), returning the
    /// whole body as text, capped. An HTTP error status is an [`ApiError::Http`], as for chat.
    pub async fn post_root_text(
        &self,
        path: &str,
        body: &Value,
        headers: &[(&'static str, &str)],
        idle: Option<Duration>,
    ) -> ApiResult<String> {
        let left = self.deadline.left()?;
        let fut = async {
            let resp = self.open_with(path, body, true, idle, headers).await?;
            read_capped(resp, 16 << 20, self.idle(idle)?).await
        };
        match tokio::time::timeout(left, fut).await {
            Ok(r) => r,
            Err(_) => Err(ApiError::Timeout(format!("{path}: time budget exhausted"))),
        }
    }

    /// POST to an Anthropic-compatible root route (`/v1/messages`), forwarding the configured API key via both
    /// `Authorization` and `x-api-key` strictly on the listener's own origin.
    pub async fn post_anthropic_text(
        &self,
        path: &str,
        body: &Value,
        version: &str,
        idle: Option<Duration>,
    ) -> ApiResult<String> {
        let mut headers: Vec<(&'static str, &str)> = vec![("anthropic-version", version)];
        let url = self.url(path, true);
        if let Some(key) = self.auth.as_deref().and_then(|a| a.strip_prefix("Bearer "))
            && origin(&url).is_some_and(|o| Some(o) == origin(&self.base))
        {
            headers.push(("x-api-key", key));
        }
        self.post_root_text(path, body, &headers, idle).await
    }

    async fn open_with(
        &self,
        path: &str,
        body: &Value,
        root: bool,
        idle: Option<Duration>,
        headers: &[(&'static str, &str)],
    ) -> ApiResult<reqwest::Response> {
        let wait = self.idle(idle)?;
        let url = self.url(path, root);
        // Never allow a relative route path (e.g. `@evil.com` or `//evil.com`) to escape the listener's own origin.
        if !path.starts_with('/')
            || path.starts_with("//")
            || origin(&url).is_none_or(|o| Some(o) != origin(&self.base))
        {
            return Err(ApiError::Transport(format!("{path}: refused non-relative or cross-origin path")));
        }
        let mut builder = self.request(reqwest::Method::POST, &url).json(body);
        for (k, v) in headers {
            builder = builder.header(*k, *v);
        }
        let fut = builder.send();
        let resp = match tokio::time::timeout(wait, fut).await {
            Err(_) => return Err(ApiError::Timeout(format!("{path}: transport timeout"))),
            Ok(Err(e)) if e.is_timeout() => {
                return Err(ApiError::Timeout(format!("{path}: transport timeout")));
            }
            Ok(Err(e)) => {
                return Err(ApiError::Transport(format!("{path}: transport {}", transport_kind(&e))));
            }
            Ok(Ok(r)) => r,
        };
        let status = resp.status();
        if status.is_redirection() {
            return Err(ApiError::Transport(format!("{path}: redirect refused")));
        }
        if !status.is_success() {
            let body = read_capped_prefix(resp, 400, self.idle(idle)?).await.unwrap_or_default();
            let category = error_category(&body);
            self.remember(json!({"error": format!("HTTP {} ({category})", status.as_u16())}));
            return Err(ApiError::Http { path: path.into(), status: status.as_u16(), category, body });
        }
        Ok(resp)
    }

    /// The model's default request: greedy, 256 tokens, non-streaming. `extra` overrides any field.
    pub fn chat_body(&self, messages: Value, extra: &Map<String, Value>) -> Value {
        let mut b = Map::new();
        b.insert("model".into(), json!(self.model));
        b.insert("messages".into(), messages);
        b.insert("max_tokens".into(), json!(256));
        b.insert("temperature".into(), json!(0));
        b.insert("stream".into(), json!(false));
        for (k, v) in extra {
            b.insert(k.clone(), v.clone());
        }
        stream_usage(&mut b);
        Value::Object(b)
    }

    /// A streamed generation from prompt token IDs on `/completions`, the prompt taken as given (no template, no
    /// special tokens added): `extra` sets every other field. Sent with [`Client::send`], it is parsed by the frame
    /// and usage parser chat streams use; `/completions` has no `tool_choice` or `response_format`.
    pub fn ids_body(&self, ids: &[u64], extra: &Map<String, Value>) -> Value {
        let mut b = Map::new();
        b.insert("model".into(), json!(self.model));
        b.insert("prompt".into(), json!(ids));
        for (k, v) in extra {
            b.insert(k.clone(), v.clone());
        }
        b.insert("stream".into(), json!(true));
        stream_usage(&mut b);
        Value::Object(b)
    }

    pub async fn chat(&self, messages: Value, extra: Map<String, Value>) -> ApiResult<Completion> {
        let body = self.chat_body(messages, &extra);
        self.send("/chat/completions", body, SendOpts::default()).await
    }

    pub async fn chat_opts(&self, messages: Value, extra: Map<String, Value>, opts: SendOpts) -> ApiResult<Completion> {
        let body = self.chat_body(messages, &extra);
        self.send("/chat/completions", body, opts).await
    }

    /// vLLM's `return_token_ids` for the rendered prompt IDs; retried without it on 400/422.
    pub async fn chat_ids(&self, messages: Value, mut extra: Map<String, Value>) -> ApiResult<Completion> {
        extra.insert("return_token_ids".into(), json!(true));
        match self.chat(messages.clone(), extra.clone()).await {
            Err(e) if matches!(e.status(), Some(400 | 422)) => {
                extra.remove("return_token_ids");
                self.chat(messages, extra).await
            }
            other => other,
        }
    }

    pub async fn completions(&self, prompt: &str, extra: Map<String, Value>) -> ApiResult<Completion> {
        let mut b = Map::new();
        b.insert("model".into(), json!(self.model));
        b.insert("prompt".into(), json!(prompt));
        b.insert("max_tokens".into(), json!(64));
        b.insert("temperature".into(), json!(0));
        for (k, v) in extra {
            b.insert(k, v);
        }
        if b.get("stream") == Some(&Value::Bool(true)) {
            stream_usage(&mut b);
        }
        self.send("/completions", Value::Object(b), SendOpts::default()).await
    }

    /// POST `body` to `path` under the base URL and parse the whole (capped) response as JSON, under the layer
    /// deadline: for responses the completion parser does not keep, such as prompt logprobs.
    pub async fn post_json(&self, path: &str, body: &Value) -> ApiResult<Value> {
        let left = self.deadline.left()?;
        let fut = async {
            let resp = self.open(path, body, false, None).await?;
            let raw = read_capped(resp, 256 << 20, self.idle(None)?).await?;
            serde_json::from_str(&raw).map_err(|_| protocol(&format!("{path}: response is not JSON")))
        };
        match tokio::time::timeout(left, fut).await {
            Ok(r) => r,
            Err(_) => Err(ApiError::Timeout(format!("{path}: time budget exhausted"))),
        }
    }

    /// POST a completion request under the layer deadline.
    pub async fn send(&self, path: &str, body: Value, opts: SendOpts) -> ApiResult<Completion> {
        let left = self.deadline.left()?;
        let closes = opts.cancel_after_first;
        let out = match &self.tap {
            Some(tap) => tap.send(self, path, body, opts, left).await?,
            None => self.fetch_timed(path, body, opts, left).await?,
        };
        // One place decides what counts as a finished answer: an abort, an error or a missing finish_reason is
        // never handed to a probe as a result, unless the caller closed the stream itself.
        if !closes && !out.cancelled && !out.terminal_ok() {
            return Err(protocol(&format!("non-terminal completion (finish_reason {:?})", out.finish)));
        }
        Ok(out)
    }

    /// [`Client::fetch`] within `left`.
    async fn fetch_timed(&self, path: &str, body: Value, opts: SendOpts, left: Duration) -> ApiResult<Completion> {
        match tokio::time::timeout(left, self.fetch(path, body, opts)).await {
            Ok(r) => r,
            Err(_) => Err(ApiError::Timeout("time budget exhausted; coverage incomplete".into())),
        }
    }

    /// Send and parse one completion request, terminal or not.
    async fn fetch(&self, path: &str, body: Value, opts: SendOpts) -> ApiResult<Completion> {
        let chat = path == "/chat/completions";
        let stream = body.get("stream") == Some(&Value::Bool(true));
        let start = now_s();
        let mut out = Completion { t_submit: start, ..Default::default() };
        let id: Vec<(&'static str, &str)> = opts.request_id.iter().map(|v| ("x-request-id", v.as_str())).collect();
        // A stop also ends the wait for the response headers (a request the server still queues): the request is
        // dropped and comes back cancelled, as a stream closed between frames does.
        let resp = tokio::select! {
            biased;
            _ = stopped(&opts.stop) => {
                out.cancelled = true;
                out.wall_s = now_s() - start;
                return Ok(out);
            }
            resp = self.open_with(path, &body, false, opts.idle, &id) => resp?,
        };
        if !stream {
            let idle = self.idle(opts.idle)?;
            let raw = tokio::select! {
                biased;
                _ = stopped(&opts.stop) => {
                    out.cancelled = true;
                    out.wall_s = now_s() - start;
                    return Ok(out);
                }
                raw = read_capped(resp, 64 << 20, idle) => raw?,
            };
            let data: Value = serde_json::from_str(&raw).map_err(|_| protocol("invalid JSON response"))?;
            parse_full(&data, chat, &mut out)?;
            out.done = true;
            let end = now_s();
            out.wall_s = end - start;
            out.finish_time = out.finish.as_ref().map(|_| end);
            if out.message.content.is_empty() && out.message.reasoning.is_empty() && out.message.tool_calls.is_empty() {
                out.ttft_s = None;
            } else {
                out.ttft_s = Some(out.wall_s);
                if (!out.message.reasoning.is_empty()
                    && (!out.message.content.trim().is_empty() || !out.message.tool_calls.is_empty()))
                    || out
                        .message
                        .content
                        .find("</think>")
                        .is_some_and(|p| !out.message.content[p + "</think>".len()..].trim().is_empty())
                {
                    out.ttfa_s = Some(out.wall_s);
                }
                out.frame_times.push(end);
                out.step_times.push(end);
                if let Some(tx) = &opts.steps {
                    let _ = tx.send(end);
                }
                if let Some(tx) = &opts.frames {
                    let _ = tx.send(end);
                }
            }
        } else {
            let mut calls: BTreeMap<u64, ToolCall> = BTreeMap::new();
            let mut first: Option<f64> = None;
            let mut answer = AnswerTrack::default();
            let mut sse_bytes: usize = 0;
            const SSE_MAX_BYTES: usize = 64 << 20;
            let mut events = resp.bytes_stream().eventsource();
            loop {
                // The idle timeout bounds the wait for each complete event: a stuck or dripping stream ends here.
                let wait = self.idle(opts.idle)?;
                let next = tokio::select! {
                    biased;
                    _ = stopped(&opts.stop) => {
                        out.cancelled = !out.done;
                        break;
                    }
                    next = tokio::time::timeout(wait, events.next()) => next,
                };
                let ev = match next {
                    Err(_) => {
                        return Err(ApiError::Timeout("stream read timeout (stuck or dripping stream)".into()));
                    }
                    Ok(None) => break,
                    Ok(Some(Err(EventStreamError::Utf8(_)))) => {
                        return Err(protocol("stream transport UnicodeError"));
                    }
                    Ok(Some(Err(EventStreamError::Parser(_)))) => {
                        return Err(protocol("invalid SSE framing"));
                    }
                    Ok(Some(Err(EventStreamError::Transport(e)))) => {
                        return Err(ApiError::Transport(format!("stream transport {}", transport_kind(&e))));
                    }
                    Ok(Some(Ok(ev))) => ev,
                };
                if ev.data.is_empty() {
                    continue;
                }
                sse_bytes = sse_bytes.saturating_add(ev.data.len());
                if sse_bytes > SSE_MAX_BYTES {
                    return Err(protocol("SSE stream exceeded 64 MiB limit"));
                }
                let had_first = first.is_some();
                let had_steps = out.step_times.len();
                let had_frames = out.frame_times.len();
                consume(&ev.data, chat, &mut out, &mut calls, &mut first, &mut answer)?;
                if !had_first && let (Some(t), Some(tx)) = (first, &opts.first) {
                    let _ = tx.send(t);
                }
                if let Some(tx) = &opts.steps {
                    for t in &out.step_times[had_steps..] {
                        let _ = tx.send(*t);
                    }
                }
                if let Some(tx) = &opts.frames {
                    for t in &out.frame_times[had_frames..] {
                        let _ = tx.send(*t);
                    }
                }
                if opts.cancel_after_first && first.is_some() {
                    out.cancelled = out.finish.is_none() && !out.done;
                    break;
                }
                if out.done {
                    break;
                }
            }
            out.message.tool_calls = calls.into_values().collect();
            if !opts.cancel_after_first && !out.cancelled && (!out.done || out.finish.is_none()) {
                return Err(protocol("truncated stream: missing [DONE] or finish_reason"));
            }
            let end = now_s();
            out.wall_s = end - start;
            out.ttft_s = first.map(|f| f - start);
            out.ttfa_s = answer.first_answer.map(|f| f - start);
            out.last_thinking_time = answer.last_thinking_time;
            out.thinking_step_tokens = answer.thinking_step_tokens;
        }
        self.remember(out.excerpt());
        Ok(out)
    }

    /// `/tokenize` at the server root (chat messages, generation prompt added).
    pub async fn tokenize_messages(
        &self,
        messages: &Value,
        extra: &Map<String, Value>,
        cap: Option<Deadline>,
    ) -> ApiResult<Tokenized> {
        let mut b = Map::new();
        b.insert("model".into(), json!(self.model));
        b.insert("messages".into(), messages.clone());
        b.insert("add_generation_prompt".into(), json!(true));
        for (k, v) in extra {
            b.insert(k.clone(), v.clone());
        }
        self.tokenize(Value::Object(b), cap).await
    }

    /// `/tokenize` of a raw completions prompt as that route encodes it: special tokens added.
    pub async fn tokenize_prompt(&self, prompt: &str) -> ApiResult<Tokenized> {
        self.tokenize(json!({"model": self.model, "prompt": prompt, "add_special_tokens": true}), None).await
    }

    pub async fn tokenize_text(&self, prompt: &str, cap: Option<Deadline>) -> ApiResult<Tokenized> {
        self.tokenize(json!({"model": self.model, "prompt": prompt, "add_special_tokens": false}), cap).await
    }

    async fn tokenize(&self, body: Value, cap: Option<Deadline>) -> ApiResult<Tokenized> {
        let scoped = match cap {
            Some(d) => self.scoped(self.deadline.min(d)),
            None => self.clone(),
        };
        let left = scoped.deadline.left()?;
        let fut = async {
            let resp = scoped.open("/tokenize", &body, true, None).await?;
            let raw = read_capped(resp, 64 << 20, scoped.idle(None)?).await?;
            let data: Value = serde_json::from_str(&raw).map_err(|_| protocol("invalid /tokenize response"))?;
            let o = data.as_object().ok_or_else(|| protocol("invalid /tokenize response"))?;
            if o.get("error").is_some_and(|e| !e.is_null()) {
                return Err(protocol("invalid /tokenize response"));
            }
            let tokens = match o.get("tokens") {
                Some(Value::Array(a)) => Some(id_list(a).ok_or_else(|| protocol("invalid /tokenize tokens"))?),
                _ => None,
            };
            let prompt = o.get("prompt").and_then(Value::as_str).map(str::to_string);
            let count = o.get("count").and_then(Value::as_u64).or(tokens.as_ref().map(|t| t.len() as u64));
            Ok(Tokenized { tokens, prompt, count })
        };
        match tokio::time::timeout(left, fut).await {
            Ok(r) => r,
            Err(_) => Err(ApiError::Timeout("/tokenize: time budget exhausted".into())),
        }
    }

    /// GET returning (status, JSON or text); an HTTP error status is returned, not raised.
    pub async fn get(&self, path: &str, root: bool) -> ApiResult<(u16, Value)> {
        self.get_url(&self.url(path, root)).await
    }

    pub async fn get_url(&self, url: &str) -> ApiResult<(u16, Value)> {
        check_base_url(url)?;
        let wait = self.idle(None)?;
        let fut = async {
            let resp = self.request(reqwest::Method::GET, url).send().await.map_err(|e| {
                if e.is_timeout() {
                    ApiError::Timeout("GET: timeout".into())
                } else {
                    ApiError::Transport(format!("GET: transport {}", transport_kind(&e)))
                }
            })?;
            let status = resp.status().as_u16();
            let text = read_capped(resp, 32 << 20, wait).await?;
            Ok((status, serde_json::from_str(&text).unwrap_or(Value::String(text))))
        };
        match tokio::time::timeout(wait, fut).await {
            Ok(r) => r,
            Err(_) => Err(ApiError::Timeout("GET: transport timeout".into())),
        }
    }

    /// `/v1/models`: ids and (vLLM) max_model_len.
    pub async fn models(&self) -> ApiResult<Vec<ModelCard>> {
        let (status, v) = self.get("/models", false).await?;
        if status != 200 {
            return Err(ApiError::Http {
                path: "/models".into(),
                status,
                category: "models listing failed".into(),
                body: String::new(),
            });
        }
        let data = v.get("data").and_then(Value::as_array).ok_or_else(|| protocol("invalid /models response"))?;
        let mut out = Vec::new();
        for m in data {
            let id = m.get("id").and_then(Value::as_str).ok_or_else(|| protocol("invalid /models entry"))?;
            let len = m
                .get("max_model_len")
                .or_else(|| m.get("context_length"))
                .or_else(|| m.pointer("/meta/n_ctx_train"))
                .and_then(Value::as_u64);
            out.push(ModelCard { id: id.to_string(), max_model_len: len });
        }
        Ok(out)
    }
}

/// Usage is always asked for on a stream; a caller's own stream options (continuous usage) are kept beside it.
pub fn stream_usage(b: &mut Map<String, Value>) {
    if b.get("stream") == Some(&Value::Bool(true)) {
        let mut so = match b.remove("stream_options") {
            Some(Value::Object(o)) => o,
            _ => Map::new(),
        };
        so.insert("include_usage".into(), json!(true));
        b.insert("stream_options".into(), Value::Object(so));
    }
}

fn transport_kind(e: &reqwest::Error) -> &'static str {
    if e.is_connect() {
        "connect error"
    } else if e.is_request() {
        "request error"
    } else if e.is_body() || e.is_decode() {
        "body error"
    } else {
        "error"
    }
}

async fn read_capped_inner(
    resp: reqwest::Response,
    cap: usize,
    idle: Duration,
    allow_truncate: bool,
) -> ApiResult<String> {
    let mut stream = resp.bytes_stream();
    let mut buf: Vec<u8> = Vec::new();
    loop {
        match tokio::time::timeout(idle, stream.next()).await {
            Err(_) => return Err(ApiError::Timeout("response read timeout".into())),
            Ok(None) => break,
            Ok(Some(Err(e))) => {
                return Err(ApiError::Transport(format!("response read {}", transport_kind(&e))));
            }
            Ok(Some(Ok(chunk))) => {
                if !allow_truncate && buf.len().saturating_add(chunk.len()) > cap {
                    return Err(protocol("response body exceeded size limit"));
                }
                let room = cap.saturating_sub(buf.len());
                buf.extend_from_slice(&chunk[..chunk.len().min(room)]);
                if buf.len() >= cap {
                    break;
                }
            }
        }
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

async fn read_capped(resp: reqwest::Response, cap: usize, idle: Duration) -> ApiResult<String> {
    read_capped_inner(resp, cap, idle, false).await
}

async fn read_capped_prefix(resp: reqwest::Response, cap: usize, idle: Duration) -> ApiResult<String> {
    read_capped_inner(resp, cap, idle, true).await
}

fn id_list(a: &[Value]) -> Option<Vec<u64>> {
    a.iter().map(Value::as_u64).collect()
}

fn opt_str<'a>(o: &'a Map<String, Value>, key: &str, what: &str) -> ApiResult<Option<&'a str>> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(_) => Err(ApiError::Protocol(format!("invalid {what}.{key} in response"))),
    }
}

fn opt_u64(o: &Map<String, Value>, key: &str) -> ApiResult<Option<u64>> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_u64().map(Some).ok_or_else(|| ApiError::Protocol(format!("invalid usage.{key} in response"))),
    }
}

fn parse_usage(v: Option<&Value>) -> ApiResult<Option<Usage>> {
    let o = match v {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(o)) => o,
        Some(_) => return Err(protocol("invalid usage in response")),
    };
    let details = |key: &str| -> ApiResult<Option<&Map<String, Value>>> {
        match o.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Object(d)) => Ok(Some(d)),
            Some(_) => Err(ApiError::Protocol(format!("invalid usage.{key} in response"))),
        }
    };
    let cached = match details("prompt_tokens_details")? {
        Some(d) => opt_u64(d, "cached_tokens")?,
        None => None,
    };
    let reasoning = match details("completion_tokens_details")? {
        Some(d) => opt_u64(d, "reasoning_tokens")?,
        None => None,
    };
    Ok(Some(Usage {
        prompt_tokens: opt_u64(o, "prompt_tokens")?,
        completion_tokens: opt_u64(o, "completion_tokens")?,
        total_tokens: opt_u64(o, "total_tokens")?,
        cached_tokens: cached,
        reasoning_tokens: reasoning,
    }))
}

fn parse_ids(v: Option<&Value>, what: &str) -> ApiResult<Option<Vec<u64>>> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(a)) => {
            id_list(a).map(Some).ok_or_else(|| ApiError::Protocol(format!("invalid {what} in response")))
        }
        Some(_) => Err(ApiError::Protocol(format!("invalid {what} in response"))),
    }
}

/// The sampled tokens of a choice's `logprobs`: chat's `content[].token` or the legacy completions `tokens`. None
/// when the choice carries no such list.
fn logprob_tokens(choice: &Map<String, Value>) -> Option<Vec<String>> {
    let lp = choice.get("logprobs")?;
    if let Some(content) = lp.get("content").and_then(Value::as_array) {
        return content.iter().map(|t| t.get("token").and_then(Value::as_str).map(String::from)).collect();
    }
    lp.get("tokens")?.as_array()?.iter().map(|t| t.as_str().map(String::from)).collect()
}

/// [`logprob_tokens`] with each token's logprob and alternatives: chat's `content[]` (`top_logprobs` a list of
/// `{token, logprob}`) or the legacy `tokens` / `token_logprobs` / `top_logprobs` (a `{token: logprob}` map per
/// position). A position whose alternatives do not all parse keeps none, so no alternative is silently dropped.
fn logprob_entries(choice: &Map<String, Value>) -> Option<Vec<TokenLogprob>> {
    let lp = choice.get("logprobs")?;
    if let Some(content) = lp.get("content").and_then(Value::as_array) {
        return content
            .iter()
            .map(|t| {
                let top = t.get("top_logprobs").and_then(Value::as_array).and_then(|a| {
                    a.iter()
                        .map(|x| Some((x.get("token")?.as_str()?.to_string(), x.get("logprob")?.as_f64()?)))
                        .collect::<Option<Vec<_>>>()
                });
                Some(TokenLogprob {
                    token: t.get("token")?.as_str()?.to_string(),
                    logprob: t.get("logprob").and_then(Value::as_f64),
                    top: top.unwrap_or_default(),
                })
            })
            .collect();
    }
    let tokens = lp.get("tokens")?.as_array()?;
    let at = |key: &str, i: usize| lp.get(key).and_then(Value::as_array).and_then(|a| a.get(i));
    tokens
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let top = at("top_logprobs", i)
                .and_then(Value::as_object)
                .and_then(|m| m.iter().map(|(k, v)| Some((k.clone(), v.as_f64()?))).collect::<Option<Vec<_>>>());
            Some(TokenLogprob {
                token: t.as_str()?.to_string(),
                logprob: at("token_logprobs", i).and_then(Value::as_f64),
                top: top.unwrap_or_default(),
            })
        })
        .collect()
}

fn parse_tool_calls(v: Option<&Value>) -> ApiResult<Vec<ToolCall>> {
    let a = match v {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(a)) => a,
        Some(_) => return Err(protocol("invalid message.tool_calls in response")),
    };
    let mut out = Vec::new();
    for c in a {
        let o = c.as_object().ok_or_else(|| protocol("invalid tool call in response"))?;
        let f = match o.get("function") {
            Some(Value::Object(f)) => f,
            _ => return Err(protocol("invalid tool call function in response")),
        };
        out.push(ToolCall {
            id: opt_str(o, "id", "tool_call")?.unwrap_or("").to_string(),
            kind: opt_str(o, "type", "tool_call")?.unwrap_or("").to_string(),
            name: opt_str(f, "name", "tool_call.function")?.unwrap_or("").to_string(),
            arguments: opt_str(f, "arguments", "tool_call.function")?.unwrap_or("").to_string(),
        });
    }
    Ok(out)
}

fn first_choice(data: &Map<String, Value>) -> ApiResult<&Map<String, Value>> {
    if data.get("error").is_some_and(|e| !e.is_null()) {
        return Err(protocol("completion error response"));
    }
    let choices =
        data.get("choices").and_then(Value::as_array).ok_or_else(|| protocol("no valid choices in response"))?;
    let choice = choices.first().and_then(Value::as_object).ok_or_else(|| protocol("no valid choices in response"))?;
    if choice.get("error").is_some_and(|e| !e.is_null()) {
        return Err(protocol("completion error response"));
    }
    Ok(choice)
}

fn parse_full(data: &Value, chat: bool, out: &mut Completion) -> ApiResult<()> {
    let data = data.as_object().ok_or_else(|| protocol("invalid JSON response"))?;
    let choice = first_choice(data)?;
    if chat {
        let m = match choice.get("message") {
            Some(Value::Object(m)) => m,
            _ => return Err(protocol("no chat message in response")),
        };
        out.message.content = opt_str(m, "content", "message")?.unwrap_or("").to_string();
        for key in ["reasoning_content", "reasoning"] {
            if let Some(r) = opt_str(m, key, "message")?
                && !r.is_empty()
                && out.message.reasoning.is_empty()
            {
                out.message.reasoning = r.to_string();
                out.message.reasoning_key = Some(key.to_string());
            }
        }
        out.message.tool_calls = parse_tool_calls(m.get("tool_calls"))?;
    } else {
        out.message.content = opt_str(choice, "text", "choice")?.unwrap_or("").to_string();
    }
    out.finish = opt_str(choice, "finish_reason", "choice")?.map(str::to_string);
    out.usage = parse_usage(data.get("usage"))?;
    out.prompt_token_ids = parse_ids(data.get("prompt_token_ids"), "prompt_token_ids")?;
    out.token_ids = parse_ids(choice.get("token_ids"), "token_ids")?;
    out.logprob_tokens = logprob_tokens(choice);
    out.logprobs = logprob_entries(choice);
    Ok(())
}

/// Tracks the thinking -> answer transition across SSE frames so `Completion::ttfa_s` reflects the first real answer
/// token without misclassifying non-thinking responses.
#[derive(Default)]
struct AnswerTrack {
    saw_structured_reasoning: bool,
    inline_answer_start: Option<usize>,
    first_answer: Option<f64>,
    last_thinking_time: Option<f64>,
    thinking_step_tokens: Option<u64>,
}

fn consume(
    payload: &str,
    chat: bool,
    out: &mut Completion,
    calls: &mut BTreeMap<u64, ToolCall>,
    first: &mut Option<f64>,
    answer: &mut AnswerTrack,
) -> ApiResult<()> {
    if payload == "[DONE]" {
        out.done = true;
        return Ok(());
    }
    let v: Value = serde_json::from_str(payload).map_err(|_| protocol("invalid SSE JSON"))?;
    let data = v.as_object().ok_or_else(|| protocol("invalid SSE event shape"))?;
    if data.get("error").is_some_and(|e| !e.is_null()) {
        return Err(protocol("SSE error event"));
    }
    out.frames += 1;
    let frame_usage = parse_usage(data.get("usage"))?;
    let frame_tokens = frame_usage.as_ref().and_then(|u| u.completion_tokens);
    if let Some(u) = frame_usage {
        out.usage = Some(u);
    }
    if out.prompt_token_ids.is_none() {
        out.prompt_token_ids = parse_ids(data.get("prompt_token_ids"), "prompt_token_ids")?;
    }
    let choices = match data.get("choices") {
        None | Some(Value::Null) => return Ok(()),
        Some(Value::Array(a)) => a,
        Some(_) => return Err(protocol("invalid SSE choices")),
    };
    let (mut generated, mut step) = (false, false);
    let (mut has_content, mut has_tool_call) = (false, false);
    let prev_content_len = out.message.content.len();
    for ch in choices {
        let ch = ch.as_object().ok_or_else(|| protocol("invalid SSE choice"))?;
        if ch.get("error").is_some_and(|e| !e.is_null()) {
            return Err(protocol("SSE error event"));
        }
        let delta_owned;
        let delta = if chat {
            match ch.get("delta") {
                None | Some(Value::Null) => {
                    delta_owned = Map::new();
                    &delta_owned
                }
                Some(Value::Object(d)) => d,
                Some(_) => return Err(protocol("invalid SSE delta")),
            }
        } else {
            ch
        };
        let text_key = if chat { "content" } else { "text" };
        if let Some(t) = opt_str(delta, text_key, "delta")?
            && !t.is_empty()
        {
            out.message.content.push_str(t);
            generated = true;
            has_content = true;
        }
        for key in ["reasoning_content", "reasoning"] {
            if let Some(t) = opt_str(delta, key, "delta")?
                && !t.is_empty()
            {
                out.message.reasoning.push_str(t);
                out.message.reasoning_key.get_or_insert_with(|| key.to_string());
                answer.saw_structured_reasoning = true;
                generated = true;
                break;
            }
        }
        match delta.get("tool_calls") {
            None | Some(Value::Null) => {}
            Some(Value::Array(a)) => {
                for c in a {
                    let c = c.as_object().ok_or_else(|| protocol("invalid SSE tool call"))?;
                    let idx = match c.get("index") {
                        None | Some(Value::Null) => 0,
                        Some(v) => v.as_u64().ok_or_else(|| protocol("invalid SSE tool call index"))?,
                    };
                    let dest =
                        calls.entry(idx).or_insert_with(|| ToolCall { kind: "function".into(), ..Default::default() });
                    if let Some(id) = opt_str(c, "id", "tool_call")? {
                        dest.id.push_str(id);
                    }
                    if let Some(t) = opt_str(c, "type", "tool_call")? {
                        dest.kind = t.to_string();
                    }
                    match c.get("function") {
                        None | Some(Value::Null) => {}
                        Some(Value::Object(f)) => {
                            if let Some(n) = opt_str(f, "name", "tool_call.function")? {
                                dest.name.push_str(n);
                            }
                            if let Some(a) = opt_str(f, "arguments", "tool_call.function")? {
                                dest.arguments.push_str(a);
                            }
                        }
                        Some(_) => return Err(protocol("invalid SSE tool call function")),
                    }
                    generated = true;
                    has_tool_call = true;
                }
            }
            Some(_) => return Err(protocol("invalid SSE tool_calls")),
        }
        let output = [text_key, "reasoning_content", "reasoning", "tool_calls"]
            .iter()
            .any(|k| delta.get(*k).is_some_and(|v| !v.is_null()));
        // Only a stream's first frame can be a bare role announcement: servers that repeat the role in every
        // delta still send one frame per step.
        step |= output && (generated || !(delta.contains_key("role") && out.frames == 1));
        if let Some(ids) = parse_ids(ch.get("token_ids"), "token_ids")? {
            out.token_ids.get_or_insert_with(Vec::new).extend(ids);
        }
        if let Some(t) = logprob_tokens(ch) {
            out.logprob_tokens.get_or_insert_with(Vec::new).extend(t);
        }
        if let Some(t) = logprob_entries(ch) {
            out.logprobs.get_or_insert_with(Vec::new).extend(t);
        }
        if let Some(f) = opt_str(ch, "finish_reason", "choice")? {
            out.finish = Some(f.to_string());
            out.finish_time.get_or_insert_with(now_s);
        }
    }
    if step {
        let t = now_s();
        out.step_times.push(t);
        out.step_tokens.extend(frame_tokens);
        if generated {
            if first.is_none() {
                *first = Some(t);
            }
            if answer.first_answer.is_none() {
                if answer.saw_structured_reasoning {
                    if has_tool_call || (has_content && !out.message.content.trim().is_empty()) {
                        answer.first_answer = Some(t);
                    }
                } else if has_content {
                    if answer.inline_answer_start.is_none() {
                        const CLOSE: &str = "</think>";
                        let mut from = prev_content_len.saturating_sub(CLOSE.len());
                        while from > 0 && !out.message.content.is_char_boundary(from) {
                            from -= 1;
                        }
                        if let Some(rel) = out.message.content[from..].find(CLOSE) {
                            answer.inline_answer_start = Some(from + rel + CLOSE.len());
                        }
                    }
                    if let Some(start_idx) = answer.inline_answer_start
                        && !out.message.content[start_idx..].trim().is_empty()
                    {
                        answer.first_answer = Some(t);
                    }
                }
                if answer.first_answer.is_none()
                    && (answer.saw_structured_reasoning || out.message.content.contains("<think>"))
                {
                    answer.last_thinking_time = Some(t);
                    if let Some(n) = frame_tokens {
                        answer.thinking_step_tokens = Some(n);
                    }
                }
            }
            out.frame_times.push(t);
        }
    }
    Ok(())
}

/// The fixed tool every tool probe declares.
pub fn tools() -> Value {
    json!([{"type": "function", "function": {"name": "read_file", "description": "Read a local file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                       "required": ["path"], "additionalProperties": false}}}])
}

/// Named/required choices can activate constrained decoding and bypass the parser: exercise `auto`.
pub const TOOL_CHOICE: &str = "auto";

/// Structured `read_file({"path": "README.md"})` calls with ids and a tool_calls finish.
pub fn valid_tools(r: &Completion) -> bool {
    if r.finish.as_deref() != Some("tool_calls") || r.message.tool_calls.is_empty() {
        return false;
    }
    r.message.tool_calls.iter().all(|c| {
        !c.id.is_empty()
            && c.kind == "function"
            && c.name == "read_file"
            && serde_json::from_str::<Value>(&c.arguments).ok() == Some(json!({"path": "README.md"}))
    })
}

/// Convenience: build a request-option map from pairs.
pub fn opts(pairs: &[(&str, Value)]) -> Map<String, Value> {
    pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_rules() {
        assert!(check_base_url("http://127.0.0.1:8000/v1").is_ok());
        assert!(check_base_url("http://u:p@127.0.0.1/v1").is_err());
        assert!(check_base_url("http://127.0.0.1/v1?x=1").is_err());
        assert!(check_base_url("ftp://127.0.0.1/v1").is_err());
    }

    #[test]
    fn categories_never_echo_bodies() {
        assert_eq!(error_category("At most 4 image(s) may be provided"), "image limit 4");
        assert_eq!(error_category("secret /path/x"), "error (body not kept)");
    }

    #[test]
    fn malformed_shapes_are_protocol_errors() {
        let mut out = Completion::default();
        let bad = json!({"choices": [{"message": {"content": "x", "tool_calls": [{"function": 3}]}, "finish_reason": "stop"}]});
        assert!(matches!(parse_full(&bad, true, &mut out), Err(ApiError::Protocol(_))));
        let bad = json!({"choices": [{"message": "x"}]});
        assert!(parse_full(&bad, true, &mut out).is_err());
        let mut calls = BTreeMap::new();
        let mut first = None;
        let mut answer = AnswerTrack::default();
        assert!(consume("[1,2]", true, &mut out, &mut calls, &mut first, &mut answer).is_err());
        assert!(
            consume(
                r#"{"choices":[{"delta":{"tool_calls":"x"}}]}"#,
                true,
                &mut out,
                &mut calls,
                &mut first,
                &mut answer
            )
            .is_err()
        );
    }

    #[test]
    fn ttfa_and_thinking_truncation_structured_and_inline() {
        // Structured reasoning -> answer transition
        let mut out = Completion::default();
        let mut calls = BTreeMap::new();
        let mut first = None;
        let mut answer = AnswerTrack::default();
        consume(
            r#"{"choices":[{"delta":{"reasoning_content":"hmm"}}]}"#,
            true,
            &mut out,
            &mut calls,
            &mut first,
            &mut answer,
        )
        .unwrap();
        assert!(first.is_some());
        assert!(answer.first_answer.is_none());
        consume(
            r#"{"choices":[{"delta":{"content":"42"},"finish_reason":"stop"}]}"#,
            true,
            &mut out,
            &mut calls,
            &mut first,
            &mut answer,
        )
        .unwrap();
        assert!(answer.first_answer.is_some());
        assert!(answer.first_answer.unwrap() >= first.unwrap());
        out.ttfa_s = Some(0.5);
        assert!(!out.thinking_truncated());

        // Structured reasoning truncated mid-thought at length
        let mut trunc = Completion::default();
        let mut calls = BTreeMap::new();
        let mut first = None;
        let mut answer = AnswerTrack::default();
        consume(
            r#"{"choices":[{"delta":{"reasoning_content":"still thinking"},"finish_reason":"length"}]}"#,
            true,
            &mut trunc,
            &mut calls,
            &mut first,
            &mut answer,
        )
        .unwrap();
        assert!(answer.first_answer.is_none());
        assert!(trunc.thinking_truncated());

        // Inline </think> straddling two chunks
        let mut inline = Completion::default();
        let mut calls = BTreeMap::new();
        let mut first = None;
        let mut answer = AnswerTrack::default();
        consume(
            r#"{"choices":[{"delta":{"content":"<think>step 1</thi"}}]}"#,
            true,
            &mut inline,
            &mut calls,
            &mut first,
            &mut answer,
        )
        .unwrap();
        assert!(answer.first_answer.is_none());
        consume(
            r#"{"choices":[{"delta":{"content":"nk>\n"}}]}"#,
            true,
            &mut inline,
            &mut calls,
            &mut first,
            &mut answer,
        )
        .unwrap();
        assert!(answer.first_answer.is_none(), "whitespace-only after </think> is not an answer yet");
        consume(
            r#"{"choices":[{"delta":{"content":"final answer"},"finish_reason":"stop"}]}"#,
            true,
            &mut inline,
            &mut calls,
            &mut first,
            &mut answer,
        )
        .unwrap();
        assert!(answer.first_answer.is_some());

        // Non-thinking reply hitting length is NOT thinking_truncated
        let plain = Completion {
            message: Message { content: "plain text".into(), ..Default::default() },
            finish: Some("length".into()),
            ..Default::default()
        };
        assert!(!plain.thinking_truncated());
    }

    #[test]
    fn a_token_id_body_streams_with_usage_and_keeps_the_ids() {
        let c = Client::new("http://127.0.0.1:1/v1", "m", None, 1.0, Deadline::after(1.0)).unwrap();
        let extra = opts(&[("max_tokens", json!(4)), ("stream_options", json!({"continuous_usage_stats": true}))]);
        let b = c.ids_body(&[7, 8], &extra);
        assert_eq!(
            (&b["model"], &b["prompt"], &b["stream"], &b["max_tokens"]),
            (&json!("m"), &json!([7, 8]), &json!(true), &json!(4))
        );
        assert_eq!(b["stream_options"], json!({"continuous_usage_stats": true, "include_usage": true}));
    }

    #[test]
    fn thinking_decode_tok_s_uses_exact_evidence_only() {
        // Pure thinking (no answer emitted): all completion tokens count.
        let pure = Completion {
            message: Message { reasoning: "step one step two".into(), ..Default::default() },
            finish: Some("length".into()),
            usage: Some(Usage { completion_tokens: Some(101), ..Default::default() }),
            step_times: vec![1.0, 2.0],
            ..Default::default()
        };
        assert_eq!(pure.thinking_decode_tok_s(), Some(100.0));

        // Mixed thinking + answer with usage.reasoning_tokens: uses reasoning_tokens over thinking window.
        let mixed_usage = Completion {
            message: Message { reasoning: "think".into(), content: "ans".into(), ..Default::default() },
            finish: Some("stop".into()),
            usage: Some(Usage { completion_tokens: Some(120), reasoning_tokens: Some(81), ..Default::default() }),
            ttfa_s: Some(0.8),
            last_thinking_time: Some(1.5),
            step_times: vec![1.0, 1.5, 2.0],
            ..Default::default()
        };
        assert_eq!(mixed_usage.thinking_decode_tok_s(), Some(160.0));

        // Mixed thinking + answer with continuous per-frame step tokens fallback.
        let mixed_step = Completion {
            message: Message { reasoning: "think".into(), content: "ans".into(), ..Default::default() },
            finish: Some("stop".into()),
            usage: Some(Usage { completion_tokens: Some(100), ..Default::default() }),
            ttfa_s: Some(0.6),
            last_thinking_time: Some(1.5),
            thinking_step_tokens: Some(51),
            step_times: vec![1.0, 1.5, 2.0],
            ..Default::default()
        };
        assert_eq!(mixed_step.thinking_decode_tok_s(), Some(100.0));

        // Mixed thinking + answer with neither reasoning_tokens nor step_tokens: refuses to guess.
        let mixed_unproven = Completion {
            message: Message { reasoning: "think".into(), content: "ans".into(), ..Default::default() },
            finish: Some("stop".into()),
            usage: Some(Usage { completion_tokens: Some(100), ..Default::default() }),
            ttfa_s: Some(0.6),
            last_thinking_time: Some(1.4),
            step_times: vec![1.0, 1.4, 2.0],
            ..Default::default()
        };
        assert_eq!(mixed_unproven.thinking_decode_tok_s(), None);

        // Non-thinking reply returns None.
        let plain = Completion {
            message: Message { content: "plain answer".into(), ..Default::default() },
            finish: Some("stop".into()),
            usage: Some(Usage { completion_tokens: Some(50), ..Default::default() }),
            step_times: vec![1.0, 2.0],
            ..Default::default()
        };
        assert_eq!(plain.thinking_decode_tok_s(), None);
    }

    #[test]
    fn terminal_requires_known_finish() {
        let mut c = Completion { done: true, finish: Some("cancelled".into()), ..Default::default() };
        assert!(!c.terminal_ok());
        c.finish = Some("length".into());
        assert!(c.terminal_ok());
        c.finish = None;
        assert!(!c.terminal_ok());
    }
}
