//! Deterministic in-process mock of an OpenAI-compatible server (axum, loopback), with switchable faults.
//!
//! The "tokenizer" is word-level (one token per whitespace-separated word, id = hash), the "template" renders
//! every message with its role and keeps assistant reasoning according to a retention rule, the prefix cache
//! works on 16-token blocks, and decode speed reacts to concurrency faults (cliffs, prefill stalls). [`Load`] adds
//! a batch-engine saturation model for streamed chat: every decoding stream steps on one shared engine clock,
//! per-stream speed falls as streams are added and requests past the slot count queue; it also models step jitter, a
//! per-instance speed, acceptance by prompt and position, stalls, staggered starts, steps on which a stream sends no
//! frame, and frames that do not match steps. `/metrics` exports vLLM-named engine counters, a KV-cache usage gauge that
//! rises with the streams in flight, and a process start time.
//! The completions route also scores a prompt teacher-forced (`prompt_logprobs`, or `echo` with `logprobs`). A counting
//! prompt ("Count from 1 to M, one number per line, digits only") answers 1..M, one number per line. Replay faults:
//! no_forcing ignores `ignore_eos` and `min_tokens`, min_tokens_cap honours `min_tokens` up to 1024, length_follows_cap
//! ignores both and runs every reply capped under 1024 tokens to its cap, refuse_token_prompt refuses a token-ID prompt,
//! two_models also serves `mock-model-b`, and sentinel marks every answer, reasoning and tool argument and fails a
//! "fail-me" prompt (or its tokenization) with a body that echoes it, timed_no_cached reports no cached tokens on a
//! seeded request for more than one token (a cohort's timed rows, never its warm-ups), and no_continuous_usage ignores
//! `continuous_usage_stats`. Every served reply's hash is kept with its seed.
#![allow(dead_code)]

use std::collections::HashSet;
use std::convert::Infallible;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::serve::ListenerExt as _;
use serde_json::{Value, json};

pub const MODEL: &str = "mock-model";
/// The second name `two_models` serves the same checkpoint under.
pub const MODEL_B: &str = "mock-model-b";
/// What the mock names itself: `owned_by` on /v1/models and `version` on /version, as vLLM reports them.
pub const ENGINE: &str = "mock-engine";
pub const ENGINE_VERSION: &str = "0.0.1-mock";

/// The logprob of every generated token: what teacher-forced scoring gives a token at that position (1/2).
const GEN_LOGPROB: f64 = -std::f64::consts::LN_2;

#[derive(Clone, Debug)]
pub struct Mode {
    pub faults: Vec<&'static str>,
    /// Template retention rule for assistant reasoning: all, after_last_user, tool_turns, none.
    pub rule: &'static str,
    pub token_delay_ms: u64,
    pub prefill_us_per_token: u64,
    pub max_model_len: u64,
    /// Saturation model for streamed chat requests; replaces `token_delay_ms` for them.
    pub load: Option<Load>,
}

impl Default for Mode {
    fn default() -> Self {
        Mode {
            faults: vec![],
            rule: "after_last_user",
            token_delay_ms: 0,
            prefill_us_per_token: 1,
            max_model_len: 300_000,
            load: None,
        }
    }
}

/// A batch engine in miniature. All decoding streams share one step clock ([`Clock`]), each step lasting
/// `token_ms * (1 + slowdown * (decoding - 1))`, so per-stream speed falls and the aggregate flattens as streams are
/// added; past `slots` streams, requests queue for a slot (their TTFT grows). Counts are of streamed chat requests in
/// flight, queued ones included. Steps are paced against a fixed schedule, so timer overshoot never accumulates and
/// the rate is exactly `tokens_per_frame / step`.
#[derive(Clone, Debug)]
pub struct Load {
    pub token_ms: f64,
    pub slowdown: f64,
    /// Tokens each step's frame carries (a speculative decoder accepting several at once).
    pub tokens_per_frame: usize,
    /// Streams decoding at once; 0 for no limit.
    pub slots: usize,
    /// Above this many in flight, every step takes four times as long: the aggregate collapses.
    pub collapse_above: Option<usize>,
    /// Above this many in flight, a new request fails with HTTP 500.
    pub errors_above: Option<usize>,
    /// Above this many in flight, admitting a request counts one preemption.
    pub preempt_above: Option<usize>,
    /// Each engine step takes `step × (1 + jitter × u)`, u uniform in [−1, 1] (seeded per instance): the mean is
    /// unchanged.
    pub jitter: f64,
    /// This instance's speed: every step takes this many times as long (another boot, a slower build).
    pub speed: f64,
    /// Tokens per step cycle through this pattern from an offset set by the prompt, so acceptance depends on the
    /// prompt and the position; empty uses `tokens_per_frame`.
    pub accept: Vec<usize>,
    /// Every this-many-th engine step takes `stall_ms` longer, for every stream.
    pub stall_every: Option<usize>,
    pub stall_ms: f64,
    /// Stall only while the shared engine clock is under this many steps: a transient stall a later attempt escapes
    /// (the retry tests). None: every step the schedule reaches.
    pub stall_until_tick: Option<usize>,
    /// A stream sends no frame on every this-many-th of its steps after its first, at an offset set by the prompt
    /// (text a detokenizer held back); the next frame carries those tokens. The engine still counts the step.
    pub skip_every: Option<usize>,
    /// A stream's first frame comes up to this many steps after it joins, by its prompt: staggered starts.
    pub stagger: usize,
    /// This many steps travel in one frame, each still counted by the engine (an output queue the client drained
    /// late).
    pub merge: usize,
    /// Frames are held and sent back to back in groups of this many (a buffering proxy).
    pub bunch: usize,
    /// Apply `bunch` only to the first this many served requests, then send frames one by one: a proxy that stops
    /// buffering, so a `measure` retry sees clean frames (the retry's `void` tests).
    pub bunch_first_requests: Option<usize>,
    /// The first this many streamed chat requests fail with HTTP 500: a worker that crashed and came back (the
    /// experiment runner's unmeasured-block retry).
    pub fail_first: usize,
    /// Chat requests asking for more than one token (warm-ups and timed passes, never a 1-token prefill) are counted
    /// from 0; the listed ones read nothing from the cache: prompts evicted after their prefill (`measure`'s `prefix`).
    pub miss_requests: Vec<usize>,
    /// (request, tokens a step), requests counted as `miss_requests`: those accept that many tokens on every step.
    pub accept_requests: Vec<(usize, usize)>,
    /// These sights of one chat prompt (1 is its first) read 160 fewer cached tokens: a probe that re-prefilled an
    /// evicted tail.
    pub short_sights: Vec<usize>,
    /// These requests, counted as `miss_requests`, are refused with HTTP 400 and no reason ([`refusal`]).
    pub refuse_requests: Vec<usize>,
}

/// The body of a `refuse_requests` refusal: no reason, and a credential-shaped token a private copy must redact.
pub fn refusal() -> Value {
    json!({"object": "error", "message": "", "code": 400, "trace": format!("sk-{}", "a1".repeat(20))})
}

impl Default for Load {
    fn default() -> Self {
        Load {
            token_ms: 4.0,
            slowdown: 0.1,
            tokens_per_frame: 1,
            slots: 0,
            collapse_above: None,
            errors_above: None,
            preempt_above: None,
            jitter: 0.0,
            speed: 1.0,
            accept: Vec::new(),
            stall_every: None,
            stall_ms: 0.0,
            stall_until_tick: None,
            skip_every: None,
            stagger: 0,
            merge: 1,
            bunch: 1,
            bunch_first_requests: None,
            fail_first: 0,
            miss_requests: Vec::new(),
            accept_requests: Vec::new(),
            short_sights: Vec::new(),
            refuse_requests: Vec::new(),
        }
    }
}

impl Load {
    fn step_ms(&self, decoding: usize, in_flight: usize) -> f64 {
        let collapse = if self.collapse_above.is_some_and(|n| in_flight > n) { 4.0 } else { 1.0 };
        self.token_ms * (1.0 + self.slowdown * decoding.saturating_sub(1) as f64) * collapse * self.speed
    }

    /// Tokens of each successive step for a prompt with this key.
    fn step_sizes(&self, key: u64) -> Vec<usize> {
        if self.accept.is_empty() {
            return vec![self.tokens_per_frame.max(1)];
        }
        let n = self.accept.len();
        (0..n).map(|k| self.accept[(k + key as usize % n) % n].max(1)).collect()
    }
}

/// A small seeded generator for step jitter (xorshift64*), uniform in [0, 1).
struct Jitter(u64);

impl Jitter {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The engine's step clock: the k-th step ends at one instant for every stream decoding then, so the frames of one
/// step leave together. The first stream to need a step schedules it from the batch size, jitter and stalls of that
/// moment; the schedule is fixed, so a late timer never shifts the steps after it.
struct Clock {
    ticks: Vec<tokio::time::Instant>,
    /// When each step was scheduled.
    opened: Vec<tokio::time::Instant>,
    jitter: Jitter,
}

impl Clock {
    fn length(&mut self, load: &Load, decoding: usize, in_flight: usize) -> Duration {
        let mut ms = load.step_ms(decoding, in_flight) * (1.0 + load.jitter * (2.0 * self.jitter.unit() - 1.0));
        if load.stall_every.is_some_and(|n| (self.ticks.len() + 1).is_multiple_of(n))
            && load.stall_until_tick.is_none_or(|t| self.ticks.len() < t)
        {
            ms += load.stall_ms;
        }
        Duration::from_micros((ms * 1000.0) as u64)
    }

    fn push(&mut self, at: tokio::time::Instant) -> usize {
        self.ticks.push(at);
        self.opened.push(tokio::time::Instant::now());
        self.ticks.len() - 1
    }

    /// A stream that starts decoding now emits first on a new step when the engine is idle, on the step in progress
    /// when that began a moment ago (requests sent together start together), else on the next one.
    fn join(&mut self, load: &Load, decoding: usize, in_flight: usize) -> usize {
        let now = tokio::time::Instant::now();
        match self.ticks.len().checked_sub(1) {
            Some(k) if self.ticks[k] > now => {
                let moment = (self.ticks[k] - self.opened[k]) / 4;
                if now - self.opened[k] < moment { k } else { self.next(k, load, decoding, in_flight) }
            }
            _ => {
                let step = self.length(load, decoding, in_flight);
                self.push(now + step)
            }
        }
    }

    /// The step after step `k`.
    fn next(&mut self, k: usize, load: &Load, decoding: usize, in_flight: usize) -> usize {
        if k + 1 == self.ticks.len() {
            let step = self.length(load, decoding, in_flight);
            self.push(self.ticks[k] + step);
        }
        k + 1
    }
}

/// One count held while a request is in some state (in flight, decoding); dropping it releases the count.
struct Gauge(Arc<AtomicUsize>, usize);

impl Gauge {
    fn up(c: &Arc<AtomicUsize>) -> Gauge {
        Gauge(c.clone(), c.fetch_add(1, Ordering::SeqCst) + 1)
    }
}

impl Drop for Gauge {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Mode {
    pub fn with(faults: &[&'static str]) -> Self {
        Mode { faults: faults.to_vec(), ..Default::default() }
    }
    fn has(&self, f: &str) -> bool {
        self.faults.contains(&f)
    }
}

#[derive(Default)]
struct Live {
    streams: usize,
    long: usize,
    prefill_until: Option<Instant>,
    /// one_frozen: a cold prefill arrived; the first decode stream to see it stops for good.
    freeze_one: bool,
    frozen_claimed: bool,
    /// cache_jit: the one-time compile of the first prefix hit was paid.
    jit_paid: bool,
}

pub struct St {
    pub mode: Mode,
    cache: Mutex<HashSet<u64>>,
    counters: Mutex<(u64, u64, u64)>, // preemptions, prefix queries, prefix hits
    live: Mutex<Live>,
    /// Completion requests received, for faults that hit every Nth request.
    served: std::sync::atomic::AtomicU64,
    /// "Again:" follow-up requests received, for turn_miss's every-other zero read.
    followups: std::sync::atomic::AtomicU64,
    /// Authorization header of every request received (None when absent), to prove where a key went.
    pub auth_seen: Mutex<Vec<Option<String>>>,
    /// Every request answered: its path, its `X-Request-Id` (None when absent) and the status it got.
    pub request_ids: Mutex<Vec<(String, Option<String>, u16)>>,
    /// /metrics requests answered.
    pub scrapes: std::sync::atomic::AtomicU64,
    /// Load model: streamed chat requests in flight, those decoding, and the decode slots.
    in_flight: Arc<AtomicUsize>,
    decoding: Arc<AtomicUsize>,
    slots: Arc<tokio::sync::Semaphore>,
    /// Load model: the engine's step clock.
    clock: Mutex<Clock>,
    /// Engine counters: tokens generated, and outputs after each request's first (one per engine step).
    generated: std::sync::atomic::AtomicU64,
    outputs: std::sync::atomic::AtomicU64,
    /// Seconds since the Unix epoch when this instance started: its boot identity.
    pub started_unix_s: f64,
    /// Every completion request body received, in arrival order.
    pub requests: Mutex<Vec<Value>>,
    /// (the request's `seed`, a hash of the reply generated) for every request served past its checks.
    pub replies: Mutex<Vec<(Option<u64>, u64)>>,
    /// serial_prefill: the one short prompt being prefilled.
    prefill_queue: tokio::sync::Mutex<()>,
    /// batch_variant: chat requests received, and those inside their overlap window.
    arrivals: std::sync::atomic::AtomicU64,
    overlapping: Arc<AtomicUsize>,
    /// Counting requests in flight (count_slip_concurrent).
    counting: Arc<AtomicUsize>,
    /// Load model: streamed chat requests received.
    streamed: AtomicUsize,
    /// Load model: chat requests asking for more than one token (`miss_requests`).
    asked: AtomicUsize,
    /// Load model: chat requests received per prompt (`short_sights`).
    sights: Mutex<std::collections::HashMap<u64, usize>>,
    /// Counter for unseeded/drifting sampling-sanity draws.
    sampling_draws: std::sync::atomic::AtomicU64,
}

pub struct Mock {
    pub base: String,
    pub root: String,
    pub state: Arc<St>,
}

pub async fn start(mode: Mode) -> Mock {
    let slots = match mode.load.as_ref().map(|l| l.slots) {
        Some(n) if n > 0 => n,
        _ => tokio::sync::Semaphore::MAX_PERMITS,
    };
    let state = Arc::new(St {
        mode,
        cache: Mutex::new(HashSet::new()),
        counters: Mutex::new((0, 0, 0)),
        live: Mutex::new(Live::default()),
        served: std::sync::atomic::AtomicU64::new(0),
        followups: std::sync::atomic::AtomicU64::new(0),
        auth_seen: Mutex::new(Vec::new()),
        request_ids: Mutex::new(Vec::new()),
        scrapes: std::sync::atomic::AtomicU64::new(0),
        in_flight: Arc::new(AtomicUsize::new(0)),
        decoding: Arc::new(AtomicUsize::new(0)),
        slots: Arc::new(tokio::sync::Semaphore::new(slots)),
        clock: Mutex::new(Clock { ticks: Vec::new(), opened: Vec::new(), jitter: Jitter(0x9e37_79b9_7f4a_7c15) }),
        generated: std::sync::atomic::AtomicU64::new(0),
        outputs: std::sync::atomic::AtomicU64::new(0),
        started_unix_s: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_micros() as f64 / 1e6)
            .unwrap_or(0.0),
        requests: Mutex::new(Vec::new()),
        replies: Mutex::new(Vec::new()),
        prefill_queue: tokio::sync::Mutex::new(()),
        arrivals: std::sync::atomic::AtomicU64::new(0),
        overlapping: Arc::new(AtomicUsize::new(0)),
        counting: Arc::new(AtomicUsize::new(0)),
        streamed: AtomicUsize::new(0),
        asked: AtomicUsize::new(0),
        sights: Mutex::new(Default::default()),
        sampling_draws: std::sync::atomic::AtomicU64::new(0),
    });
    let routes = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(completions))
        .route("/tokenize", post(tokenize))
        .route("/v1/messages", post(messages))
        .route("/metrics", get(metrics))
        .route("/version", get(|| async { axum::Json(json!({"version": ENGINE_VERSION})) }))
        .route("/v1/moved/models", get(|| async { axum::response::Redirect::temporary("/v1/models") }));
    // The same routes under any first path segment too, as behind a path-prefixed gateway: a base URL can carry a
    // sentinel a privacy test looks for.
    let app = routes
        .clone()
        .nest("/{prefix}", routes)
        .layer(axum::middleware::from_fn_with_state(state.clone(), record_auth))
        .with_state(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind loopback");
    let addr = listener.local_addr().unwrap();
    // Disable Nagle so small SSE chunks flush immediately on Linux loopback instead of stalling 40 ms on delayed ACK.
    let listener = listener.tap_io(|stream| {
        let _ = stream.set_nodelay(true);
    });
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Mock { base: format!("http://{addr}/v1"), root: format!("http://{addr}"), state }
}

/// Anthropic's Messages API, streamed only: a thinking block when asked (unless messages_no_thinking), a
/// tool_use block for "Call read_file" with tools (as text under messages_tool_text), and
/// cache_read_input_tokens for a system prompt seen before (absent under messages_no_cache_read).
async fn messages(
    State(st): State<Arc<St>>,
    headers: axum::http::HeaderMap,
    axum::Json(req): axum::Json<Value>,
) -> Response {
    let mode = &st.mode;
    if headers.get("anthropic-version").is_none() {
        return bad(StatusCode::BAD_REQUEST, "anthropic-version header required");
    }
    let prompt =
        req["messages"].as_array().and_then(|m| m.last()).and_then(|m| m["content"].as_str()).unwrap_or("").to_string();
    let system = req["system"].to_string();
    let input = (prompt.split_whitespace().count() + system.split_whitespace().count()) as u64;
    let seen = {
        let key = tok(&system, 7);
        let mut cache = st.cache.lock().unwrap();
        !cache.insert(key)
    };
    let mut usage = json!({"input_tokens": input, "output_tokens": 1});
    if !mode.has("messages_no_cache_read") {
        usage["cache_read_input_tokens"] = json!(if seen && req.get("system").is_some() { input - 4 } else { 0 });
    }
    let mut events = vec![
        json!({"type": "message_start", "message": {"id": "msg_mock", "type": "message", "role": "assistant", "usage": usage}}),
    ];
    let mut index = 0;
    let mut block = |events: &mut Vec<Value>, start: Value, deltas: Vec<Value>| {
        events.push(json!({"type": "content_block_start", "index": index, "content_block": start}));
        for d in deltas {
            events.push(json!({"type": "content_block_delta", "index": index, "delta": d}));
        }
        events.push(json!({"type": "content_block_stop", "index": index}));
        index += 1;
    };
    if req.get("thinking").is_some() && !mode.has("messages_no_thinking") {
        block(
            &mut events,
            json!({"type": "thinking", "thinking": ""}),
            vec![
                json!({"type": "thinking_delta", "thinking": "Let me work it out."}),
                json!({"type": "signature_delta", "signature": "sig"}),
            ],
        );
    }
    let stop = if req.get("tools").is_some() && prompt.contains("Call read_file") && !mode.has("messages_tool_text") {
        block(
            &mut events,
            json!({"type": "tool_use", "id": "toolu_mock", "name": "read_file", "input": {}}),
            vec![
                json!({"type": "input_json_delta", "partial_json": "{\"path\": "}),
                json!({"type": "input_json_delta", "partial_json": "\"README.md\"}"}),
            ],
        );
        "tool_use"
    } else {
        let text = if prompt.contains("17*23") {
            "391"
        } else if prompt.contains("Call read_file") {
            "<tool_call>read_file README.md</tool_call>"
        } else {
            "READY"
        };
        block(&mut events, json!({"type": "text", "text": ""}), vec![json!({"type": "text_delta", "text": text})]);
        "end_turn"
    };
    events.push(json!({"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 12}}));
    events.push(json!({"type": "message_stop"}));
    let body: String =
        events.iter().map(|e| format!("event: {}\ndata: {e}\n\n", e["type"].as_str().unwrap())).collect();
    ([(axum::http::header::CONTENT_TYPE, "text/event-stream")], body).into_response()
}

fn header(req: &axum::extract::Request, name: &str) -> Option<String> {
    req.headers().get(name).and_then(|v| v.to_str().ok()).map(str::to_string)
}

async fn record_auth(State(st): State<Arc<St>>, req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let (auth, id, path) = (header(&req, "authorization"), header(&req, "x-request-id"), req.uri().path().to_string());
    st.auth_seen.lock().unwrap().push(auth);
    let resp = next.run(req).await;
    st.request_ids.lock().unwrap().push((path, id, resp.status().as_u16()));
    resp
}

fn fnv64(text: &str, salt: u64) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ salt;
    for b in text.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn tok(word: &str, salt: u64) -> u64 {
    100 + fnv64(word, salt) % 30_000 + salt
}

fn tokens(text: &str, salt: u64) -> Vec<u64> {
    text.split_whitespace().map(|w| tok(w, salt)).collect()
}

fn text_of(content: &Value) -> (String, usize) {
    match content {
        Value::String(s) => (s.clone(), 0),
        Value::Array(parts) => {
            let mut out = String::new();
            let mut images = 0;
            for p in parts {
                match p["type"].as_str() {
                    Some("text") => {
                        out.push_str(p["text"].as_str().unwrap_or(""));
                        out.push(' ');
                    }
                    Some("image_url") => {
                        images += 1;
                        out.push_str("<image> ");
                    }
                    _ => {}
                }
            }
            (out, images)
        }
        _ => (String::new(), 0),
    }
}

struct Rendered {
    text: String,
    /// The same request rendered with every reasoning field kept (what a gateway counted before stripping).
    raw_text: String,
    images: usize,
    has_reasoning_field: bool,
    has_alt_field: bool,
    has_tool_role: bool,
}

fn effort_of(req: &Value) -> Option<String> {
    req.get("reasoning_effort")
        .or_else(|| req.pointer("/chat_template_kwargs/reasoning_effort"))
        .and_then(Value::as_str)
        .map(str::to_string)
}

fn render(st: &St, req: &Value) -> Rendered {
    let mode = &st.mode;
    let msgs = req["messages"].as_array().cloned().unwrap_or_default();
    let stream = req["stream"] == json!(true);
    let last_user = msgs.iter().rposition(|m| m["role"] == "user").unwrap_or(0);
    let keep = |i: usize, m: &Value| -> bool {
        if mode.has("strip_reasoning") || mode.has("gateway_count_only") || (mode.has("sse_drops_reasoning") && stream)
        {
            return false;
        }
        match mode.rule {
            "all" => true,
            "after_last_user" => i > last_user,
            "tool_turns" => i > last_user || m.get("tool_calls").is_some(),
            _ => false,
        }
    };
    let fields: &[&str] =
        if mode.has("only_reasoning_content") { &["reasoning_content"] } else { &["reasoning_content", "reasoning"] };
    let track_raw = mode.has("gateway_count_only");
    let (mut text, mut raw) = (String::new(), String::new());
    let mut images = 0;
    let (mut has_reasoning_field, mut has_alt_field, mut has_tool_role) = (false, false, false);
    if req.get("tools").is_some() {
        text.push_str("<tools> read_file </tools> ");
        if track_raw {
            raw.push_str("<tools> read_file </tools> ");
        }
    }
    if let Some(e) = effort_of(req)
        && !mode.has("ignored_effort")
    {
        text.push_str(&format!("Reasoning Effort: {e} "));
        if track_raw {
            raw.push_str(&format!("Reasoning Effort: {e} "));
        }
    }
    for (i, m) in msgs.iter().enumerate() {
        let role = m["role"].as_str().unwrap_or("user");
        has_tool_role |= role == "tool";
        let (t, n) = text_of(&m["content"]);
        images += n;
        let line = format!("<|{role}|> {t} ");
        text.push_str(&line);
        if track_raw {
            raw.push_str(&line);
        }
        if role == "assistant" {
            for f in ["reasoning_content", "reasoning"] {
                if let Some(r) = m.get(f).and_then(Value::as_str).filter(|r| !r.is_empty()) {
                    has_reasoning_field = true;
                    has_alt_field |= f == "reasoning";
                    if track_raw {
                        raw.push_str(&format!("<think> {r} </think> "));
                    }
                    if keep(i, m) && fields.contains(&f) {
                        text.push_str(&format!("<think> {r} </think> "));
                    }
                    break;
                }
            }
            if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
                for c in calls {
                    let s = format!(
                        "<tool_call> {} {} </tool_call> ",
                        c["function"]["name"].as_str().unwrap_or(""),
                        c["function"]["arguments"].as_str().unwrap_or("")
                    );
                    text.push_str(&s);
                    if track_raw {
                        raw.push_str(&s);
                    }
                }
            }
        }
    }
    text.push_str("<|assistant|>");
    if track_raw {
        raw.push_str("<|assistant|>");
    }
    Rendered { text, raw_text: raw, images, has_reasoning_field, has_alt_field, has_tool_role }
}

const TUTORIAL: &str = "Multiplication is a compact way to write repeated addition. When we compute 17 x 23 we can split the second \
factor into tens and ones, so 17 x 20 = 340 and 17 x 3 = 51. Adding the partial products gives 340 + 51 = 391, which is the answer. \
The same idea powers the long multiplication algorithm taught in school: every digit of one number multiplies every digit of the \
other, each partial product is shifted by its place value, and the shifted rows are added together. Carrying works exactly as it \
does in addition, because each column can only hold one digit. Checking the result is easy with estimation: 17 is close to 20 and \
23 is close to 20, so the product should be near 400, and 391 is close to that estimate. You can also reverse the step with \
division to confirm that 391 divided by 17 is 23. Practising with small numbers first builds the intuition needed for larger ones, \
and the distributive property explains why splitting factors never changes the result.";

struct Gen {
    reasoning: Vec<String>,
    content: Vec<String>,
    tool: bool,
    /// The called function (`name`, `arguments`) when `tool`.
    call: Value,
}

/// The text a request asks about: the last user message, or the raw prompt.
fn prompt_text(req: &Value, chat: bool) -> String {
    if chat {
        let msgs = req["messages"].as_array().cloned().unwrap_or_default();
        let last = msgs.iter().rev().find(|m| m["role"] == "user").cloned().unwrap_or(json!({}));
        text_of(&last["content"]).0
    } else {
        req["prompt"].as_str().unwrap_or("").to_string()
    }
}

/// M from a counting prompt: "Count from 1 to M, one number per line, digits only".
fn count_to(prompt: &str) -> Option<u64> {
    if !prompt.contains("one number per line, digits only") {
        return None;
    }
    let rest = prompt.split("Count from 1 to ").nth(1)?;
    rest.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
}

fn generate(st: &St, req: &Value, chat: bool) -> Gen {
    let mode = &st.mode;
    let prompt = prompt_text(req, chat);
    let tools = req.get("tools").is_some();
    let mut tool = false;
    let mut call = json!({"name": "read_file", "arguments": "{\"path\": \"README.md\"}"});
    let content: String = if !chat {
        if prompt.contains("capital of France") {
            " Paris, which is also its largest city.".into()
        } else if prompt.contains("Apollo 11") {
            " astronauts landed on the Moon.".into()
        } else if prompt.contains("STOP_HERE") {
            // The stop sequence ends the text before it; stop_leak also sends what a drafter accepted past it in the
            // same step, stop_partial the start of the stop sequence itself, stop_ignored everything; with stop_skipped
            // the model never writes the stop sequence.
            let full = " brown fox STOP_HERE jumps over the lazy dog.\nLine 8: the quick brown fox";
            let at = full.find("STOP_HERE").unwrap();
            let stops = req["stop"].as_array().is_some_and(|a| a.iter().any(|s| s == "STOP_HERE"));
            if mode.has("stop_skipped") {
                full.replace("STOP_HERE ", "")
            } else if !stops || mode.has("stop_ignored") {
                full.into()
            } else if mode.has("stop_leak") {
                full[..at + "STOP_HERE jumps".len()].into()
            } else if mode.has("stop_partial") {
                full[..at + 3].into()
            } else {
                full[..at].into()
            }
        } else if prompt.starts_with("def fibonacci") {
            if mode.has("bad_fib") {
                "    return 42\n".into()
            } else {
                "    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n\nprint(fibonacci(10))\n".into()
            }
        } else {
            " ok".into()
        }
    } else if let Some(m) = count_to(&prompt) {
        // One number per token, each ending its line.
        (1..=m).map(|i| format!("{i}\n ")).collect()
    } else if tools && prompt.contains("17*23") {
        // The replay's deep-context turn keeps the agent's tools so its prompt extends the previous turn's; the math
        // question is answered numerically even with tools available.
        "391".into()
    } else if tools && prompt.contains("Call write_file") && prompt.contains("styles.css") {
        if mode.has("repetitive_write_aborts") {
            // Simulates a server-side repetition hard-abort severing the tool call mid-JSON.
            "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":\"styles.css\",\"content\":\".u01{display:flex;".into()
        } else {
            let content = if mode.has("repetitive_write_loops") {
                let mut s: String = (1..=24)
                    .map(|i| format!(".u{i:02}{{display:flex;gap:6px;border-radius:0;border-top:1px solid #333;padding:0 8px;margin-top:4px;font-size:11px;font-weight:500;}}\n"))
                    .collect();
                for _ in 0..10 {
                    s.push_str(".u24{display:flex;gap:6px;border-radius:0;border-top:1px solid #333;}\n");
                }
                s.push_str("/* END */");
                s
            } else {
                let mut s: String = (1..=24)
                    .map(|i| format!(".u{i:02}{{display:flex;gap:6px;border-radius:0;border-top:1px solid #333;padding:0 8px;margin-top:4px;font-size:11px;font-weight:500;}}\n"))
                    .collect();
                s.push_str("/* END */");
                s
            };
            call = json!({"name": "write_file",
                          "arguments": json!({"path": "styles.css", "content": content}).to_string()});
            tool = true;
            String::new()
        }
    } else if tools && prompt.contains("Call write_file") {
        // The literal after "character for character: ", up to the end of its line.
        let literal = prompt.split("character for character: ").nth(1).unwrap_or("").lines().next().unwrap_or("");
        if mode.has("tag_literal_breaks_call") {
            format!("<tool_call>{{\"name\": \"write_file\", \"arguments\": {{\"content\": \"{literal}")
        } else {
            let kept =
                if mode.has("strip_tag_literal") { literal.replace("</think>", "") } else { literal.to_string() };
            call = json!({"name": "write_file",
                          "arguments": json!({"path": "notes.txt", "content": kept}).to_string()});
            tool = true;
            String::new()
        }
    } else if tools
        && (prompt.contains("Call read_file") || prompt.contains("Read README.md"))
        && !mode.has("tools_as_text")
    {
        tool = true;
        String::new()
    } else if tools && prompt.contains("Call read_file") {
        "<tool_call>{\"name\": \"read_file\", \"arguments\": {\"path\": \"README.md\"}}</tool_call>".into()
    } else if prompt.contains("states a vault code once") {
        // The code from "The vault code is NNNN." earlier in the prompt; lost_needle forgets it.
        let code = prompt.split("The vault code is ").nth(1).and_then(|t| t.get(..4)).unwrap_or("none");
        if mode.has("lost_needle") { "0000".into() } else { code.to_string() }
    } else if prompt.contains("What color") {
        if mode.has("wrong_image") { "Blue".into() } else { "Red".into() }
    } else if prompt.contains("Copy record 10") {
        prompt.lines().find(|l| l.starts_with("Record 10,")).unwrap_or("none").to_string()
    } else if prompt.contains("2000-word tutorial") {
        format!("{TUTORIAL} {TUTORIAL} {TUTORIAL}")
    } else if prompt.contains("tutorial") {
        if mode.has("degenerate") { "I will check the result again now. ".repeat(40) } else { TUTORIAL.into() }
    } else if prompt.contains("17*23") {
        if mode.has("degenerate") {
            "391 391 391 391 391 391 391 391 391 391 391 391 391 391 391 391 391 391 391 391 391 391".into()
        } else {
            "391".into()
        }
    } else if prompt.contains("Australia") {
        "Canberra".into()
    } else if prompt.contains("ELEPHANT") {
        "TNAHPELE".into()
    } else if prompt.contains("fictional planet name") {
        let temp = req.get("temperature").and_then(Value::as_f64).unwrap_or(0.0);
        let seed = req.get("seed").and_then(Value::as_u64);
        if temp > 0.0 && mode.has("sampling_degenerate") {
            "!!!! ".repeat(40)
        } else if temp == 0.0 {
            if mode.has("sampling_greedy_drift") {
                let n = st.sampling_draws.fetch_add(1, Ordering::Relaxed);
                if n.is_multiple_of(2) { "Aethelgard".into() } else { "Borealis".into() }
            } else {
                "Aethelgard".into()
            }
        } else if mode.has("sampling_stuck_greedy") {
            "Aethelgard".into()
        } else if let Some(s) = seed {
            if mode.has("sampling_seed_ignored") {
                const POOL: [&str; 4] = ["Vespera", "Thalassa", "Korvax", "Solara"];
                let n = st.sampling_draws.fetch_add(1, Ordering::Relaxed) as usize;
                POOL[n % POOL.len()].into()
            } else {
                const SEEDED: [&str; 4] = ["Vespera", "Caldris", "Ophion", "Zephyria"];
                SEEDED[(s as usize) % SEEDED.len()].into()
            }
        } else {
            const POOL: [&str; 4] = ["Thalassa", "Korvax", "Solara", "Nereid"];
            let n = st.sampling_draws.fetch_add(1, Ordering::Relaxed) as usize;
            POOL[n % POOL.len()].into()
        }
    } else if prompt.contains("screenshots") {
        "Red".into()
    } else if prompt.contains("word") {
        "Guide".into()
    } else {
        "OK".into()
    };
    let mut reasoning = Vec::new();
    if chat && !mode.has("no_reasoning") {
        let mut r = "Let me think step by step about the request before answering.".to_string();
        if let Some(e) = effort_of(req) {
            r.push_str(&format!(" Effort {e}."));
        }
        reasoning = r.split_whitespace().map(|w| format!("{w} ")).collect();
    }
    if mode.has("sentinel") {
        reasoning.push("SENTINEL-reasoning ".into());
        call = json!({"name": "read_file", "arguments": "{\"path\": \"SENTINEL-args\"}"});
    }
    let mut content_tokens: Vec<String> = content.split_inclusive(' ').map(str::to_string).collect();
    if content.is_empty() {
        content_tokens.clear();
    }
    if mode.has("sentinel") && !tool {
        content_tokens.insert(0, "SENTINEL-content ".into());
    }
    if mode.has("reasoning_leak") && chat {
        content_tokens.insert(0, "<think>hidden</think> ".into());
    }
    Gen { reasoning, content: content_tokens, tool, call }
}

fn bad(status: StatusCode, msg: &str) -> Response {
    (status, axum::Json(json!({"error": {"message": msg}}))).into_response()
}

async fn models(State(st): State<Arc<St>>) -> Response {
    let card =
        |id: &str| json!({"id": id, "object": "model", "owned_by": ENGINE, "max_model_len": st.mode.max_model_len});
    let mut data = vec![card(MODEL)];
    if st.mode.has("two_models") {
        data.push(card(MODEL_B));
    }
    axum::Json(json!({"object": "list", "data": data})).into_response()
}

async fn metrics(State(st): State<Arc<St>>) -> Response {
    // no_metrics: a server (or a gateway in front of it) without a Prometheus endpoint.
    if st.mode.has("no_metrics") {
        return bad(StatusCode::NOT_FOUND, "Not Found");
    }
    let nth = st.scrapes.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let (mut pre, q, h) = *st.counters.lock().unwrap();
    // Each stream in flight holds a fifth of the cache: idle 5 %, one stream 25 %, four 85 %.
    let kv = (0.05 + 0.2 * st.live.lock().unwrap().streams as f64).min(1.0);
    // A server restarted between scrapes: its counters start over below their earlier values.
    if st.mode.has("counter_reset") {
        pre = 100_000u64.saturating_sub(5 * nth);
    }
    // two_replicas: one metrics URL in front of two serving processes, answering in turn; the second booted later
    // and has preempted more.
    let mut start = st.started_unix_s;
    if st.mode.has("two_replicas") && nth % 2 == 1 {
        (pre, start) = (pre + 30, start + 1000.0);
    }
    // tier_same_boot: every instance reports one fixed start time, so two boots look alike.
    if st.mode.has("tier_same_boot") {
        start = 1_700_000_000.0;
    }
    // tier_lost: the restart lost the tier; its start time is fixed and distinct.
    if st.mode.has("tier_lost") {
        start = 1_700_000_001.0;
    }
    // tier_restart: the process restarted after the first scrape while its KV tier kept the cache.
    if st.mode.has("tier_restart") && nth > 0 {
        start += 1000.0;
    }
    // A gateway that answers /metrics with another backend's exposition.
    let model = if st.mode.has("foreign_metrics") { "another-model" } else { MODEL };
    // stale_metrics: an exposition that never moves (a replica that saw none of the traffic).
    let served = if st.mode.has("stale_metrics") { 0 } else { st.served.load(std::sync::atomic::Ordering::Relaxed) };
    // counter_late: the preemption counter is created lazily, after the first scrape.
    let preemptions = if st.mode.has("counter_late") && nth == 0 {
        String::new()
    } else {
        format!(
            "# HELP vllm:num_preemptions_total preemptions\n# TYPE vllm:num_preemptions_total counter\n\
             vllm:num_preemptions_total{{model_name=\"{model}\"}} {pre}\n"
        )
    };
    let body = format!(
        "{preemptions}\
         # TYPE vllm:prefix_cache_queries_total counter\nvllm:prefix_cache_queries_total{{model_name=\"{model}\"}} {q}\n\
         # TYPE vllm:prefix_cache_hits_total counter\nvllm:prefix_cache_hits_total{{model_name=\"{model}\"}} {h}\n\
         # TYPE vllm:kv_cache_usage_perc gauge\nvllm:kv_cache_usage_perc{{model_name=\"{model}\"}} {kv}\n\
         # TYPE vllm:request_success_total counter\nvllm:request_success_total{{model_name=\"{model}\"}} {served}\n\
         # TYPE vllm:generation_tokens_total counter\nvllm:generation_tokens_total{{model_name=\"{model}\"}} {gen}\n\
         # TYPE vllm:inter_token_latency_seconds histogram\n\
         vllm:inter_token_latency_seconds_bucket{{model_name=\"{model}\",le=\"+Inf\"}} {outputs}\n\
         vllm:inter_token_latency_seconds_sum{{model_name=\"{model}\"}} 0\n\
         vllm:inter_token_latency_seconds_count{{model_name=\"{model}\"}} {outputs}\n\
         # TYPE process_start_time_seconds gauge\nprocess_start_time_seconds {start}\n",
        gen = st.generated.load(Ordering::SeqCst),
        outputs = st.outputs.load(Ordering::SeqCst),
    );
    (StatusCode::OK, body).into_response()
}

async fn tokenize(State(st): State<Arc<St>>, axum::Json(req): axum::Json<Value>) -> Response {
    if st.mode.has("slow_tokenize") {
        tokio::time::sleep(Duration::from_secs(12)).await;
    }
    if st.mode.has("no_tokenize") {
        return bad(StatusCode::NOT_FOUND, "Not Found");
    }
    if st.mode.has("sentinel") && req.to_string().contains("fail-me") {
        return bad(StatusCode::BAD_REQUEST, "SENTINEL: cannot tokenize SENTINEL /SENTINEL/path");
    }
    let ids = if req.get("messages").is_some() {
        tokens(&render(&st, &req).text, 0)
    } else {
        let salt = if st.mode.has("raw_tokenize_vocab_mismatch") { 40_000 } else { 0 };
        tokens(req["prompt"].as_str().unwrap_or(""), salt)
    };
    axum::Json(json!({"count": ids.len(), "max_model_len": st.mode.max_model_len, "tokens": ids})).into_response()
}

/// The chained hash of every whole 16-token block. A `cache_salt` seeds the chain with a full 64-bit hash so
/// distinct salts never collide on a 30k-bucket vocabulary modulo (vLLM's per-request cache isolation).
fn block_hashes(ids: &[u64], salt: Option<&str>) -> Vec<u64> {
    let mut h: u64 = 1469598103934665603 ^ salt.map_or(0, |s| fnv64(s, 3));
    let mut out = Vec::new();
    for block in ids.chunks(16) {
        for x in block {
            h = (h ^ x).wrapping_mul(1099511628211);
        }
        if block.len() == 16 {
            out.push(h);
        }
    }
    out
}

/// Blocks of 16 tokens already seen: the cached prefix length; then remember every block.
fn cached_prefix(st: &St, ids: &[u64], salt: Option<&str>) -> u64 {
    if st.mode.has("no_prefix_cache") || st.mode.has("tier_lost") {
        st.counters.lock().unwrap().1 += ids.len() as u64;
        return 0;
    }
    let mut cache = st.cache.lock().unwrap();
    let mut cached = 0u64;
    let mut still = true;
    for (k, h) in block_hashes(ids, salt).into_iter().enumerate() {
        if still && cache.contains(&h) {
            cached = ((k + 1) * 16) as u64;
        } else {
            still = false;
        }
        cache.insert(h);
    }
    // A cache that keeps whole pages, as ExLlamaV3's 256-token pages.
    if st.mode.has("cache_pages_256") {
        cached -= cached % 256;
    }
    // cache_partial: half of what was reused is reported (below the 0.9 x prompt a proven hit needs).
    if st.mode.has("cache_partial") {
        cached /= 2;
    }
    let mut c = st.counters.lock().unwrap();
    c.1 += ids.len() as u64;
    c.2 += cached;
    cached
}

async fn chat(State(st): State<Arc<St>>, axum::Json(req): axum::Json<Value>) -> Response {
    // hold_headers: no response at all for a long while (a server that queues a request before answering).
    if st.mode.has("hold_headers") {
        tokio::time::sleep(Duration::from_secs(30)).await;
    }
    serve(st, req, true).await
}

async fn completions(State(st): State<Arc<St>>, axum::Json(req): axum::Json<Value>) -> Response {
    if st.mode.has("no_completions") {
        return bad(StatusCode::NOT_FOUND, "Not Found");
    }
    if st.mode.has("refuse_token_prompt") && req["prompt"].is_array() {
        return bad(StatusCode::BAD_REQUEST, "prompt token IDs are not supported");
    }
    // A scored request never reaches `serve`, so it is logged here; a served one is logged there. Pushing before the
    // decision and popping it back on the served path raced under concurrency (a pop could remove another request),
    // so each request is logged exactly once, in the branch that answers it.
    if let Some(r) = scored(&st, &req) {
        st.requests.lock().unwrap().push(req);
        return r;
    }
    serve(st, req, false).await
}

/// The probability the scorer gives token `id` at prompt position `pos` of a token-ID prompt, and decode gives it when
/// it generates `id` there: in [0.5, 0.9), so it always ranks first.
fn own_prob(pos: usize, id: u64) -> f64 {
    0.5 + 0.4 * (tok(&format!("{pos}:{id}"), 0) % 1000) as f64 / 1000.0
}

/// The chat logprob of `w` generated at prompt position `pos`: what scoring the same token there gives. decode_drift:
/// half a nat lower; decode_lp_shift: the next position's (an off-by-one between decode and its logprobs).
fn gen_logprob(mode: &Mode, pos: usize, w: &str) -> f64 {
    let pos = pos + usize::from(mode.has("decode_lp_shift"));
    own_prob(pos, tok(w.trim(), 0)).ln() - if mode.has("decode_drift") { 0.5 } else { 0.0 }
}

/// Teacher-forced prompt logprobs on the completions route: vLLM's `prompt_logprobs` (top-k by rank per prompt token,
/// plus the token itself when it ranks below them), or `echo` with `logprobs` (the legacy format). Every prompt token
/// gets a synthetic distribution: the token itself at 1/2 (in a token-ID prompt, at `own_prob` of its position), then
/// alternatives at halving shares of the rest. Faults: no_prompt_logprobs ignores both fields, echo_only refuses
/// `prompt_logprobs`, kl_shift swaps the first two probabilities at every fourth token.
fn scored(st: &St, req: &Value) -> Option<Response> {
    let mode = &st.mode;
    let k = req["prompt_logprobs"]
        .as_u64()
        .or_else(|| (req["echo"] == json!(true)).then(|| req["logprobs"].as_u64()).flatten())?;
    if mode.has("no_prompt_logprobs") {
        return None;
    }
    let vllm = req["prompt_logprobs"].as_u64().is_some();
    if vllm && mode.has("echo_only") {
        return Some(bad(StatusCode::BAD_REQUEST, "unknown field prompt_logprobs"));
    }
    // A text prompt is tokenized word by word; a token-ID prompt (a sampled corpus) is taken as given.
    let words: Vec<(u64, String)> = match &req["prompt"] {
        Value::Array(ids) => ids.iter().filter_map(Value::as_u64).map(|id| (id, format!("<{id}>"))).collect(),
        p => p.as_str().unwrap_or("").split_whitespace().map(|w| (tok(w, 0), w.to_string())).collect(),
    };
    let k = k.max(1) as usize;
    let by_ids = req["prompt"].is_array();
    // (id, text, logprob) most likely first; `own` is the prompt token's index in it.
    let at = |i: usize| -> (Vec<(u64, String, f64)>, usize) {
        let own = words[i].clone();
        let mut list: Vec<(u64, String)> = vec![own.clone()];
        // Keep synthetic alternative IDs in disjoint bands above token IDs so `alt{j}` never collides with `own` or
        // another alternative in the prompt_logprobs map.
        list.extend(
            (0..k + 1)
                .map(|j| (1_000_000 + (j as u64) * 40_000 + tok(&format!("alt{j}-{}", own.1), 0), format!("alt{j}"))),
        );
        let mut probs: Vec<f64> = (0..list.len()).map(|r| 0.5f64.powi(r as i32 + 1)).collect();
        // A token-ID prompt (the behaviour probes'): the token's own probability depends on its position, as a real
        // model's does, so a logprob compared at the wrong position differs; it still ranks first.
        if by_ids {
            let q = own_prob(i, own.0);
            probs = (0..list.len()).map(|r| if r == 0 { q } else { (1.0 - q) * 0.5f64.powi(r as i32) }).collect();
        }
        if mode.has("kl_shift") && i.is_multiple_of(4) {
            probs.swap(0, 1);
        }
        let out = list.into_iter().zip(probs).map(|((id, t), p)| (id, t, p.ln())).collect::<Vec<_>>();
        let mut sorted = out.clone();
        sorted.sort_by(|a, b| b.2.total_cmp(&a.2));
        let own_id = out[0].0;
        let own_rank = sorted.iter().position(|x| x.0 == own_id).unwrap();
        (sorted, own_rank)
    };
    let usage = json!({"prompt_tokens": words.len(), "completion_tokens": 1, "total_tokens": words.len() + 1});
    if vllm {
        let mut list = vec![Value::Null];
        for i in 1..words.len() {
            let (sorted, own) = at(i);
            let mut m = serde_json::Map::new();
            for (r, (id, t, lp)) in sorted.iter().enumerate() {
                if r < k || r == own {
                    m.insert(id.to_string(), json!({"logprob": lp, "rank": r + 1, "decoded_token": t}));
                }
            }
            list.push(Value::Object(m));
        }
        let choice = json!({"index": 0, "text": " ok", "finish_reason": "length", "prompt_logprobs": list});
        return Some(axum::Json(json!({"id": "cmpl-mock", "object": "text_completion", "model": MODEL, "choices": [choice], "usage": usage})).into_response());
    }
    let (mut tokens, mut values, mut tops) = (Vec::new(), Vec::new(), Vec::new());
    for (i, (_, w)) in words.iter().enumerate() {
        tokens.push(json!(w));
        if i == 0 {
            values.push(Value::Null);
            tops.push(Value::Null);
            continue;
        }
        let (sorted, own) = at(i);
        values.push(json!(sorted[own].2));
        tops.push(Value::Object(sorted.iter().take(k).map(|(_, t, lp)| (t.clone(), json!(lp))).collect()));
    }
    tokens.push(json!("ok"));
    values.push(json!(-0.1));
    tops.push(json!({"ok": -0.1}));
    let logprobs = json!({"tokens": tokens, "token_logprobs": values, "top_logprobs": tops});
    let choice = json!({"index": 0, "text": " ok", "finish_reason": "length", "logprobs": logprobs});
    Some(axum::Json(json!({"id": "cmpl-mock", "object": "text_completion", "model": MODEL, "choices": [choice], "usage": usage})).into_response())
}

async fn serve(st: Arc<St>, mut req: Value, chat: bool) -> Response {
    let mode = st.mode.clone();
    if req["model"] != json!(MODEL) && !(mode.has("two_models") && req["model"] == json!(MODEL_B)) {
        return bad(StatusCode::NOT_FOUND, "The model does not exist.");
    }
    st.requests.lock().unwrap().push(req.clone());
    // append_dropped: the appended turn's second user message never reaches the model (a template that merges it
    // away or truncates it), so the prompt is the cold document's and nothing new is appended.
    if mode.has("append_dropped")
        && chat
        && prompt_text(&req, chat).contains("In one word, name the sensor on record 3")
        && let Some(messages) = req["messages"].as_array_mut()
    {
        messages.truncate(1);
    }
    let stream = req["stream"] == json!(true);
    let nth = st.served.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if mode.has("sentinel") && prompt_text(&req, chat).contains("fail-me") {
        return bad(StatusCode::BAD_REQUEST, "SENTINEL: invalid request near SENTINEL /SENTINEL/path");
    }
    // flaky400: every third chat request gets a 400 whatever its fields (a transient rejection, not a refused field).
    if mode.has("flaky400") && chat && nth % 3 == 2 {
        return bad(StatusCode::BAD_REQUEST, "transient rejection");
    }
    // stall_late: from the 14th chat or completion request on, the server stops answering (a budget runs out mid-run).
    if mode.has("stall_late") && nth >= 13 {
        tokio::time::sleep(Duration::from_secs(600)).await;
    }
    // flaky: every fifth streamed request fails outright (an overloaded or crashing worker).
    if mode.has("flaky") && stream && nth % 5 == 4 {
        return bad(StatusCode::INTERNAL_SERVER_ERROR, "worker crashed");
    }
    // batch_variant: greedy output depends on the batch (a batch-variant kernel): a chat request that overlaps another
    // within its first 40 ms (one in flight when it arrives, or one arriving meanwhile) answers differently.
    let batched = mode.has("batch_variant") && chat && {
        let seen = st.arrivals.fetch_add(1, Ordering::SeqCst);
        let window = Gauge::up(&st.overlapping);
        tokio::time::sleep(Duration::from_millis(40)).await;
        window.1 > 1 || st.arrivals.load(Ordering::SeqCst) > seen + 1
    };
    let want_ids =
        req["return_token_ids"] == json!(true) && !mode.has("no_token_ids") && !mode.has("gateway_count_only");
    // refuse_stream_logprobs: a server that takes the logprob fields on whole responses but refuses them on streams.
    let asks_logprobs = req.get("top_logprobs").is_some() || req.get("logprobs").is_some_and(|v| *v != json!(false));
    if mode.has("refuse_stream_logprobs") && stream && asks_logprobs {
        return bad(StatusCode::BAD_REQUEST, "logprobs are not supported when streaming");
    }
    // reject_top_logprobs: a server that refuses the top_logprobs field outright.
    if mode.has("reject_top_logprobs") && req.get("top_logprobs").is_some() {
        return bad(StatusCode::BAD_REQUEST, "top_logprobs is not supported");
    }
    let want_logprobs = chat && req["logprobs"] == json!(true) && mode.has("gen_logprobs");
    // With top_logprobs k, each entry lists itself first and k - 1 alternatives 3 nats apart: a margin of 3.
    let top_k = req["top_logprobs"].as_u64().unwrap_or(0) as usize;
    let lp_entry = move |w: &str, lp: f64| {
        let mut e = json!({"token": w, "logprob": lp});
        if top_k > 0 {
            let alts = (1..top_k).map(|j| json!({"token": format!("alt{j}"), "logprob": lp - 3.0 * j as f64}));
            e["top_logprobs"] = Value::Array(std::iter::once(json!({"token": w, "logprob": lp})).chain(alts).collect());
        }
        e
    };
    // The legacy completions logprobs (`logprobs: n`): the sampled tokens with theirs.
    let want_legacy_logprobs = !chat && req["logprobs"].as_u64().is_some() && mode.has("gen_logprobs");
    let (prompt_ids, raw_len, rendered) = if chat {
        let r = render(&st, &req);
        let ids = tokens(&r.text, 0);
        let raw_len = if mode.has("gateway_count_only") { tokens(&r.raw_text, 0).len() } else { ids.len() };
        (ids, raw_len, Some(r))
    } else {
        // A token-ID prompt is taken as given.
        let ids = match req["prompt"].as_array() {
            Some(a) => a.iter().filter_map(Value::as_u64).collect(),
            None => tokens(req["prompt"].as_str().unwrap_or(""), 0),
        };
        let n = ids.len();
        (ids, n, None)
    };
    // ignore_cache_salt: a server that takes cache_salt and does not isolate a salted request's cache.
    let salt = req["cache_salt"].as_str().filter(|_| !mode.has("ignore_cache_salt"));
    if let Some(r) = &rendered {
        if mode.has("image_cap_4") && r.images > 4 {
            return bad(StatusCode::BAD_REQUEST, "At most 4 image(s) may be provided in one request.");
        }
        if mode.has("no_tools") && req.get("tools").is_some() {
            return bad(StatusCode::BAD_REQUEST, "\"auto\" tool choice requires --enable-auto-tool-choice");
        }
        // reject_token_ids_field: a server that refuses vLLM's return_token_ids extension outright.
        if mode.has("reject_token_ids_field") && req.get("return_token_ids").is_some() {
            return bad(StatusCode::BAD_REQUEST, "extra fields not permitted");
        }
        if mode.has("reject_without_ids") && r.has_tool_role && req["return_token_ids"] != json!(true) {
            return bad(StatusCode::UNPROCESSABLE_ENTITY, "validation error");
        }
        if mode.has("alt_field_403") && r.has_alt_field {
            return bad(StatusCode::FORBIDDEN, "forbidden field");
        }
    }
    // reject_cache_salt: a server that refuses vLLM's cache_salt extension outright.
    if mode.has("reject_cache_salt") && req.get("cache_salt").is_some() {
        return bad(StatusCode::BAD_REQUEST, "extra fields not permitted");
    }
    if prompt_ids.len() as u64 > mode.max_model_len {
        // error_echoes_request: the error names every field of the request, as a validator that reports its input does.
        let input = match req.as_object().filter(|_| mode.has("error_echoes_request")) {
            Some(o) => format!(" (input: {})", o.keys().cloned().collect::<Vec<_>>().join(", ")),
            None => String::new(),
        };
        return bad(StatusCode::BAD_REQUEST, &format!("This model's maximum context length is exceeded{input}"));
    }
    let echo = rendered.as_ref().is_some_and(|r| r.has_reasoning_field);
    let usage_prompt = raw_len as u64;
    // The appended turn of prefix-append carries this text as its last user message.
    let appended = chat && prompt_text(&req, chat).contains("In one word, name the sensor on record 3");
    let cached = cached_prefix(&st, &prompt_ids, salt);
    // append_cold: the appended request reads nothing from the cache, as a server that rebuilt the prompt.
    let mut cached = if appended && mode.has("append_cold") { 0 } else { cached };
    // turn_miss: every other "Again:" follow-up reports 0 cached tokens while the rest read it.
    if mode.has("turn_miss") && chat && prompt_text(&req, chat).contains("Again:") {
        let nth = st.followups.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if nth % 2 == 1 {
            cached = 0;
        }
    }
    let asked = (mode.load.as_ref().filter(|_| chat && req["max_tokens"].as_u64().is_some_and(|n| n > 1)))
        .map(|_| st.asked.fetch_add(1, Ordering::SeqCst));
    if let Some(load) = &mode.load
        && asked.is_some_and(|k| load.miss_requests.contains(&k))
    {
        cached = 0;
    }
    if let (Some(load), Some(k)) = (&mode.load, asked)
        && load.refuse_requests.contains(&k)
    {
        return (StatusCode::BAD_REQUEST, axum::Json(refusal())).into_response();
    }
    if let Some(load) = mode.load.as_ref().filter(|l| chat && !l.short_sights.is_empty()) {
        let mut sights = st.sights.lock().unwrap();
        let seen = sights.entry(fnv64(&req["messages"].to_string(), 0)).or_insert(0);
        *seen += 1;
        if load.short_sights.contains(seen) {
            cached = cached.saturating_sub(160);
        }
    }
    // deep_cold: a server that reads the small follow-ups back but recomputes a deep prompt instead of its long
    // prefix (the replay's deep-context turn is the only replay request past 50k tokens).
    if mode.has("deep_cold") && chat && prompt_ids.len() as u64 > 50_000 {
        cached = 0;
    }
    let mut plan_src = generate(&st, &req, chat);
    // count_slip_concurrent: a count that starts while another is decoding writes one wrong line halfway.
    let counting = (chat && count_to(&prompt_text(&req, chat)).is_some()).then(|| Gauge::up(&st.counting));
    // count_slip_prompt: a count whose prompt text hashes to 0 mod 3 writes that wrong line at any concurrency (a near
    // tie that belongs to the prompt).
    let beside = mode.has("count_slip_concurrent") && counting.as_ref().is_some_and(|g| g.1 > 1);
    let alone =
        mode.has("count_slip_prompt") && counting.is_some() && tok(&prompt_text(&req, chat), 0).is_multiple_of(3);
    // count_slip_kv: a count prefilled beside another count stores a wrong state with its prompt's blocks; a later
    // request that reads most of that prompt from the cache inherits it.
    let taint = tok(&prompt_text(&req, chat), 99) ^ 0x5eed;
    let kv_slip = mode.has("count_slip_kv") && counting.is_some() && {
        let mut cache = st.cache.lock().unwrap();
        if counting.as_ref().is_some_and(|g| g.1 > 1) {
            cache.insert(taint);
            true
        } else {
            cached * 2 > prompt_ids.len() as u64 && cache.contains(&taint)
        }
    };
    if beside || alone || kv_slip {
        let half = plan_src.content.len() / 2;
        if let Some(w) = plan_src.content.get_mut(half) {
            *w = "oops\n ".into();
        }
    }
    // A cache hit (most of the prompt reused) that restores the wrong state: cache_fork_content changes the answer,
    // cache_fork_reasoning one reasoning word, cache_shift moves the last reasoning word into the answer.
    if cached * 2 > prompt_ids.len() as u64 {
        if let Some(w) = plan_src.content.last_mut().filter(|_| mode.has("cache_fork_content")) {
            w.push('!');
        }
        if let Some(w) = plan_src.reasoning.get_mut(2).filter(|_| mode.has("cache_fork_reasoning")) {
            *w = "rethink ".into();
        }
        if let Some(w) = mode.has("cache_shift").then(|| plan_src.reasoning.pop()).flatten() {
            plan_src.content.insert(0, w);
        }
    }
    // bold_every_other: every other completion request wraps its answer in markdown bold. The known-answer
    // check strips that emphasis, so a bold Canberra still passes.
    if mode.has("bold_every_other") && nth % 2 == 1 {
        if let Some(w) = plan_src.content.first_mut() {
            w.insert_str(0, "**");
        }
        if let Some(w) = plan_src.content.last_mut() {
            let end = w.trim_end().len();
            w.insert_str(end, "**");
        }
    }
    // wrong_every_other: every other completion request names the wrong city.
    if mode.has("wrong_every_other") && nth % 2 == 1 {
        plan_src.content = vec!["Sydney".into()];
    }
    if batched {
        plan_src.content.insert(0, format!("b{nth} "));
    }
    // nondeterministic: greedy output depends on the request (as with batch-variant kernels).
    if mode.has("nondeterministic") {
        plan_src.content.insert(0, format!("v{nth} "));
    }
    let max_tokens = req["max_tokens"].as_u64().unwrap_or(256) as usize;

    // Assemble the token plan: reasoning, then a tool call or content.
    let mut plan: Vec<(&'static str, String)> = Vec::new();
    for w in &plan_src.reasoning {
        plan.push(("reasoning", w.clone()));
    }
    if plan_src.tool {
        plan.push(("tool", String::new()));
    } else {
        for w in &plan_src.content {
            plan.push(("content", w.clone()));
        }
    }
    // vLLM's ignore_eos: decode exactly max_tokens and finish on length.
    let unforced = mode.has("no_forcing") || mode.has("length_follows_cap");
    let ignore_eos = req["ignore_eos"] == json!(true) && !unforced;
    if ignore_eos {
        while plan.len() < max_tokens {
            plan.push(("content", format!("{} ", plan.len())));
        }
    }
    // TabbyAPI-style min_tokens: decode at least that many, and refuse a minimum above max_tokens with HTTP 500.
    let min_tokens = req["min_tokens"].as_u64().filter(|_| !unforced);
    let min_tokens = min_tokens.map(|n| if mode.has("min_tokens_cap") { n.min(1024) } else { n });
    // length_follows_cap: a reply whose length varies with its cap, not with any forcing key.
    if mode.has("length_follows_cap") && max_tokens < 1024 {
        while plan.len() < max_tokens {
            plan.push(("content", format!("{} ", plan.len())));
        }
    }
    if let Some(min) = min_tokens.map(|n| n as usize) {
        if min > max_tokens {
            return bad(StatusCode::INTERNAL_SERVER_ERROR, "min_tokens must not exceed max_tokens");
        }
        while plan.len() < min {
            plan.push(("content", format!("{} ", plan.len())));
        }
    }
    let truncated = plan.len() > max_tokens || ignore_eos;
    plan.truncate(max_tokens);
    let reply: String = plan.iter().map(|(k, w)| format!("{k}:{w}")).collect();
    let digest = format!("{reply}{}", plan_src.call)
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
    st.replies.lock().unwrap().push((req["seed"].as_u64(), digest));
    // decode_cache: the blocks decode writes are cached too, up to the last token (sampled, never computed), so a later
    // prompt that resends the output reads them.
    if mode.has("decode_cache") {
        let generated = plan.iter().map(|(_, w)| tok(w.trim(), 0));
        let seq: Vec<u64> = prompt_ids.iter().copied().chain(generated).collect();
        st.cache.lock().unwrap().extend(block_hashes(&seq[..seq.len().saturating_sub(1)], salt));
    }
    let finish = if truncated {
        "length"
    } else if plan_src.tool {
        "tool_calls"
    } else {
        "stop"
    };
    let finish = if echo && mode.has("cancelled_echo") { "cancelled" } else { finish };
    // A server-side abort reported as a finish reason, and a JSON body with no finish at all.
    let finish = if mode.has("finish_abort") { "abort" } else { finish };
    let finish = if mode.has("finish_null") && !stream { "" } else { finish };
    let completion_tokens = plan.iter().map(|(k, _)| if *k == "tool" { 5 } else { 1 }).sum::<usize>() as u64;
    let reasoning_tokens = plan.iter().filter(|(k, _)| *k == "reasoning").count() as u64;
    let mut usage = json!({"prompt_tokens": usage_prompt, "completion_tokens": completion_tokens, "total_tokens": usage_prompt + completion_tokens,
                           "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}});
    let timed = req.get("seed").is_some() && max_tokens > 1;
    if !mode.has("no_cached_tokens") && !(timed && mode.has("timed_no_cached")) {
        usage["prompt_tokens_details"] = json!({"cached_tokens": cached});
    }
    let tool_call = json!({"index": 0, "id": "call_mock_1", "type": "function", "function": plan_src.call});
    let long = prompt_ids.len() as u64 > mode.max_model_len / 2;
    let uncached = prompt_ids.len() as u64 - cached.min(prompt_ids.len() as u64);
    // A stalling scheduler runs a long prefill as one step: the prefill itself takes the stall, and every
    // active decode stream freezes for exactly that long.
    let stalls = (mode.has("prefill_stall") || mode.has("late_stall")) && uncached > 2000;
    let stalls_decode = mode.has("prefill_stall") || mode.has("late_stall");
    // cache_jit: the first prefix hit compiles the cached-prefill path once (a Triton JIT); cache_hit_slow: every hit
    // is that slow; cache_again_fails: the first hit is slow and every later one an engine error.
    let hit = cached * 2 > prompt_ids.len() as u64;
    let first_hit = hit && !std::mem::replace(&mut st.live.lock().unwrap().jit_paid, true);
    if hit && !first_hit && mode.has("cache_again_fails") {
        return bad(StatusCode::INTERNAL_SERVER_ERROR, "engine error on a repeated prefix hit");
    }
    let compile =
        hit && (mode.has("cache_hit_slow") || (first_hit && (mode.has("cache_jit") || mode.has("cache_again_fails"))));
    let prefill = Duration::from_micros(uncached * mode.prefill_us_per_token)
        .max(if stalls && !mode.has("late_stall") { Duration::from_millis(1200) } else { Duration::ZERO })
        + if compile { Duration::from_millis(400) } else { Duration::ZERO };
    // append_slow: the appended turn reports its cache read but still pays a slow prefill, as a server that restored
    // the pages and then recomputed them.
    let prefill = if appended && mode.has("append_slow") { Duration::from_millis(400) } else { prefill };
    // late_stall: the prefill itself returns at once but decode stays frozen after it.
    let freeze = if mode.has("late_stall") { Duration::from_millis(1500) } else { prefill };
    // one_frozen: a cold prefill (not the long-context one) freezes exactly one decode stream, forever.
    let cold_prefill = uncached > 2000 && !long;
    if mode.has("one_frozen") && cold_prefill {
        st.live.lock().unwrap().freeze_one = true;
    }

    if !stream {
        if stalls {
            st.live.lock().unwrap().prefill_until = Some(Instant::now() + freeze);
        }
        if !prefill.is_zero() {
            tokio::time::sleep(prefill).await;
        }
        let mut message = json!({"role": "assistant", "content": null});
        let reasoning: String = plan.iter().filter(|(k, _)| *k == "reasoning").map(|(_, w)| w.as_str()).collect();
        let content: String = plan.iter().filter(|(k, _)| *k == "content").map(|(_, w)| w.as_str()).collect();
        if chat {
            message["content"] = json!(content);
            if !reasoning.is_empty() {
                message["reasoning_content"] = json!(reasoning.trim_end());
            }
            if plan.iter().any(|(k, _)| *k == "tool") {
                message["tool_calls"] = json!([tool_call]);
            }
            if echo && mode.has("malformed_echo") {
                message["tool_calls"] = json!("oops");
            }
            if echo && mode.has("cancelled_echo") {
                message = json!({});
            }
        }
        let mut choice = if chat {
            json!({"index": 0, "message": message, "finish_reason": (!finish.is_empty()).then_some(finish)})
        } else {
            json!({"index": 0, "text": content, "finish_reason": (!finish.is_empty()).then_some(finish)})
        };
        if !chat {
            choice["text"] = json!(plan.iter().map(|(_, w)| w.as_str()).collect::<String>());
        }
        // gen_token_ids: vLLM's return_token_ids also returns the generated IDs on the choice.
        if want_ids && mode.has("gen_token_ids") {
            let mut ids: Vec<u64> = plan.iter().map(|(_, w)| tok(w.trim(), 0)).collect();
            // short_token_ids: the list misses the first generated ID while usage counts every token.
            if mode.has("short_token_ids") && !ids.is_empty() {
                ids.remove(0);
            }
            choice["token_ids"] = json!(ids);
        }
        // The legacy completions logprobs; cache_drift: a cache hit moves them by 0.3 nats, the tokens unchanged.
        if want_legacy_logprobs {
            let lp = GEN_LOGPROB - if hit && mode.has("cache_drift") { 0.3 } else { 0.0 };
            let words: Vec<&str> = plan.iter().map(|(_, w)| w.as_str()).collect();
            let tops: Vec<Value> = words.iter().map(|w| json!({*w: lp})).collect();
            choice["logprobs"] =
                json!({"tokens": words, "token_logprobs": vec![lp; words.len()], "top_logprobs": tops});
        }
        // gen_logprobs: OpenAI chat logprobs, one entry per generated piece (logprobs_content_only: answer pieces only,
        // none for the reasoning, as one server does). cache_lp_gap: a cache hit keeps the tokens but shifts every
        // logprob by 0.3 nats (a restored state that is close but not exact).
        if want_logprobs {
            let shift = if hit && mode.has("cache_lp_gap") { 0.3 } else { 0.0 };
            let content: Vec<Value> = plan
                .iter()
                .enumerate()
                .filter(|(_, (k, _))| *k == "content" || !mode.has("logprobs_content_only"))
                .map(|(j, (_, w))| lp_entry(w, gen_logprob(&mode, prompt_ids.len() + j, w) - shift))
                .collect();
            choice["logprobs"] = json!({"content": content});
        }
        let mut body = json!({"id": "cmpl-mock", "object": "chat.completion", "model": MODEL, "choices": [choice], "usage": usage});
        if want_ids {
            body["prompt_token_ids"] = json!(prompt_ids);
        }
        return axum::Json(body).into_response();
    }

    let include_usage =
        req.pointer("/stream_options/include_usage") == Some(&json!(true)) && !mode.has("no_stream_usage");
    // vLLM's continuous usage stats: cumulative usage on every frame.
    let continuous = include_usage
        && req.pointer("/stream_options/continuous_usage_stats") == Some(&json!(true))
        && !mode.has("no_continuous_usage");
    // Load model: a request is in flight from its arrival, queued or decoding, until its last token.
    let flight = mode.load.as_ref().filter(|_| chat).map(|_| Gauge::up(&st.in_flight));
    if let (Some(load), Some(f)) = (&mode.load, &flight) {
        if st.streamed.fetch_add(1, Ordering::SeqCst) < load.fail_first {
            return bad(StatusCode::INTERNAL_SERVER_ERROR, "worker restarting");
        }
        if load.errors_above.is_some_and(|n| f.1 > n) {
            return bad(StatusCode::INTERNAL_SERVER_ERROR, "overloaded");
        }
        if load.preempt_above.is_some_and(|n| f.1 > n) {
            st.counters.lock().unwrap().0 += 1;
        }
    }
    // Frames as (kind, text, tokens, engine steps). Load model: each step streams the plan entries the step sizes
    // give (a speculative decoder accepting several at once), a skipped step's entries ride with the next one, and
    // `merge` steps travel in one frame.
    let mut frames: Vec<(&'static str, String, usize, usize)> =
        plan.iter().map(|(k, w)| (*k, w.clone(), 1, 1)).collect();
    let key = tok(&req["messages"].to_string(), 0) as usize;
    if let Some(load) = &mode.load {
        let join = |c: &[(&'static str, String, usize, usize)], steps: usize| {
            (c[0].0, c.iter().map(|f| f.1.as_str()).collect::<String>(), c.iter().map(|f| f.2).sum::<usize>(), steps)
        };
        let sizes = match load.accept_requests.iter().find(|r| Some(r.0) == asked) {
            Some(r) => vec![r.1],
            None => load.step_sizes(key as u64),
        };
        let (mut stepped, mut rest, mut k) = (Vec::new(), frames.as_slice(), 0);
        while !rest.is_empty() {
            let n = sizes[k % sizes.len()].min(rest.len());
            stepped.push(join(&rest[..n], 1));
            (rest, k) = (&rest[n..], k + 1);
        }
        if let Some(n) = load.skip_every.filter(|n| *n > 1) {
            let last = stepped.len().saturating_sub(1);
            let mut held: Vec<(&'static str, String, usize, usize)> = Vec::new();
            let mut kept = Vec::new();
            for (j, step) in stepped.into_iter().enumerate() {
                held.push(step);
                if !(j > 0 && j < last && (j + key).is_multiple_of(n)) {
                    kept.push(join(&held, held.iter().map(|f| f.3).sum()));
                    held.clear();
                }
            }
            stepped = kept;
        }
        frames = stepped.chunks(load.merge.max(1)).map(|c| join(c, c.iter().map(|f| f.3).sum())).collect();
    }
    let stagger = mode.load.as_ref().map_or(0, |l| key % (l.stagger + 1));
    let prompt_len = usage_prompt;
    let (tx, rx) = tokio::sync::mpsc::channel::<String>(16);
    let st2 = st.clone();
    tokio::spawn(async move {
        // Queued until a slot frees; both counts are released before the final frames, so a client that resubmits
        // at once never finds its own finished request still counted.
        let slot = match flight {
            Some(_) => Some(st2.slots.clone().acquire_owned().await.unwrap()),
            None => None,
        };
        let decoding = slot.as_ref().map(|_| Gauge::up(&st2.decoding));
        {
            let mut live = st2.live.lock().unwrap();
            live.streams += 1;
            if stalls {
                live.prefill_until = Some(Instant::now() + freeze);
            }
            if mode.has("preempt") && live.streams > 2 {
                st2.counters.lock().unwrap().0 += 1;
            }
        }
        let send = |v: Value| format!("data: {v}\n\n");
        // serial_prefill: short prompts are prefilled one at a time, 80 ms each, so a burst's streams start in turn
        // and a fast decoder can finish a short answer before the last stream has started.
        if mode.has("serial_prefill") && chat && !long {
            let _turn = st2.prefill_queue.lock().await;
            tokio::time::sleep(Duration::from_millis(80)).await;
        }
        if !prefill.is_zero() {
            tokio::time::sleep(prefill).await;
        }
        // The long-context cliff starts when the long sequence decodes, not while it is queued or prefilled.
        if long {
            st2.live.lock().unwrap().long += 1;
        }
        let mut first = json!({"id": "chunk", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]});
        if !chat {
            first = json!({"id": "chunk", "choices": [{"index": 0, "text": ""}]});
        }
        if want_ids {
            first["prompt_token_ids"] = json!(prompt_ids);
        }
        let mut ok = tx.send(send(first)).await.is_ok();
        let mut next_step = tokio::time::Instant::now();
        let (mut tick, mut sent_tokens, mut held) = (None, 0usize, Vec::new());
        let last = frames.len().saturating_sub(1);
        for (i, (kind, w, tokens, steps)) in frames.iter().enumerate() {
            if !ok {
                break;
            }
            // Decode pacing: a prefill stall freezes decode; a long-context cliff slows it 4.5x.
            loop {
                let until = st2.live.lock().unwrap().prefill_until;
                match until {
                    Some(t) if Instant::now() < t && stalls_decode && !(uncached > 2000) => {
                        tokio::time::sleep(Duration::from_millis(10)).await
                    }
                    _ => break,
                }
            }
            if mode.has("one_frozen") && uncached <= 2000 {
                let claim = {
                    let mut l = st2.live.lock().unwrap();
                    let claim = l.freeze_one && !l.frozen_claimed;
                    l.frozen_claimed |= claim;
                    claim
                };
                if claim {
                    while !tx.is_closed() {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                    break;
                }
            }
            let slow = mode.has("cliff_long") && st2.live.lock().unwrap().long > 0;
            // drip: every frame arrives well inside a read timeout, so only the overall deadline can end it;
            // stuck: nothing more after the first frame.
            if mode.has("stuck") {
                std::future::pending::<()>().await;
            }
            let delay = match (&mode.load, &decoding) {
                (Some(load), Some(_)) => {
                    let (busy, flying) = (st2.decoding.load(Ordering::SeqCst), st2.in_flight.load(Ordering::SeqCst));
                    let mut clock = st2.clock.lock().unwrap();
                    // A frame leaves at the end of the last step it carries; the first one after a staggered start.
                    let (from, more) = match tick {
                        None => (clock.join(load, busy, flying), stagger + steps - 1),
                        Some(k) => (k, *steps),
                    };
                    let k = (0..more).fold(from, |k, _| clock.next(k, load, busy, flying));
                    (tick, next_step) = (Some(k), clock.ticks[k]);
                    None
                }
                _ if mode.has("drip") => Some(50.0),
                _ if mode.has("serial_prefill") => Some(if i % 8 == 0 { 1.0 } else { 0.0 }),
                _ => Some(mode.token_delay_ms as f64 * if slow { 4.5 } else { 1.0 }),
            };
            match delay {
                Some(ms) if ms > 0.0 => tokio::time::sleep(Duration::from_micros((ms * 1000.0) as u64)).await,
                Some(_) => {}
                None => tokio::time::sleep_until(next_step).await,
            }
            // The engine counts every step it ran and every token, whatever reaches the client.
            st2.generated.fetch_add(*tokens as u64, Ordering::SeqCst);
            st2.outputs.fetch_add((*steps - usize::from(i == 0)) as u64, Ordering::SeqCst);
            sent_tokens += tokens;
            // swallow_first: the first token produces no frame at all (a parser that returns nothing for an opener).
            if mode.has("swallow_first") && i == 0 {
                continue;
            }
            let mut delta = match (*kind, chat) {
                // empty_frames: every other token, the first included, streams as a frame with no text (a special
                // token, a partial UTF-8 byte, a reasoning opener the parser swallows).
                (k, true) if mode.has("empty_frames") && k != "tool" && i % 2 == 0 => json!({"content": ""}),
                ("reasoning", _) => json!({"reasoning_content": w}),
                ("tool", _) if echo && mode.has("malformed_echo") => json!({"tool_calls": "oops"}),
                ("tool", _) => json!({"tool_calls": [tool_call.clone()]}),
                (_, true) => json!({"content": w}),
                (_, false) => Value::Null,
            };
            // role_every_delta: the role repeated in every delta, not only in the first frame.
            if chat && mode.has("role_every_delta") && delta.is_object() {
                delta["role"] = json!("assistant");
            }
            let mut chunk = if chat {
                json!({"choices": [{"index": 0, "delta": delta}]})
            } else {
                json!({"choices": [{"index": 0, "text": w}]})
            };
            // The streamed forms of gen_token_ids and gen_logprobs: each frame carries its own pieces.
            if want_ids && mode.has("gen_token_ids") {
                chunk["choices"][0]["token_ids"] = json!(w.split_whitespace().map(|x| tok(x, 0)).collect::<Vec<_>>());
            }
            if want_logprobs && (*kind == "content" || !mode.has("logprobs_content_only")) {
                let shift = if hit && mode.has("cache_lp_gap") { 0.3 } else { 0.0 };
                let lp = gen_logprob(&mode, prompt_len as usize + i, w) - shift;
                chunk["choices"][0]["logprobs"] = json!({"content": [lp_entry(w, lp)]});
            }
            if continuous {
                chunk["usage"] = json!({"prompt_tokens": prompt_len, "completion_tokens": sent_tokens,
                                        "total_tokens": prompt_len as usize + sent_tokens});
            }
            held.push(send(chunk));
            let group = mode
                .load
                .as_ref()
                .map_or(1, |l| if l.bunch_first_requests.is_none_or(|n| nth < n as u64) { l.bunch.max(1) } else { 1 });
            if held.len() >= group || i == last {
                for h in held.drain(..) {
                    ok = ok && tx.send(h).await.is_ok();
                }
            }
        }
        drop((decoding, slot, flight, counting));
        if ok && echo && mode.has("malformed_echo") && !plan.iter().any(|(k, _)| *k == "tool") {
            ok = tx.send(send(json!({"choices": [{"index": 0, "delta": {"tool_calls": "oops"}}]}))).await.is_ok();
        }
        if ok && !mode.has("truncated_sse") {
            let fin = if chat {
                json!({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
            } else {
                json!({"choices": [{"index": 0, "text": "", "finish_reason": finish}]})
            };
            ok = tx.send(send(fin)).await.is_ok();
            if ok && include_usage {
                ok = tx.send(send(json!({"choices": [], "usage": usage}))).await.is_ok();
            }
            if ok {
                let _ = tx.send("data: [DONE]\n\n".to_string()).await;
            }
        }
        let mut live = st2.live.lock().unwrap();
        live.streams -= 1;
        if long {
            live.long -= 1;
        }
    });
    let body =
        futures_util::stream::unfold(rx, |mut rx| async move { rx.recv().await.map(|s| (Ok::<_, Infallible>(s), rx)) });
    Response::builder().header("content-type", "text/event-stream").body(Body::from_stream(body)).unwrap()
}

/// A healthy-server profile (JSON) for the mock: vision, two efforts, the after_last_user rule.
pub fn healthy_profile() -> Value {
    json!({
        "model": MODEL,
        "vision": true,
        "efforts": ["low", "high"],
        "template_efforts": ["low", "high"],
        "reasoning_parser": "mock",
        "tool_parser": "mock",
        "reasoning_history": "after_last_user",
        "concurrency": 4,
        "max_tokens": 4096,
        "cache_records": 300,
        "replay_context_tokens": 100_500,
        "live_budget_s": 60,
        "replay_budget_s": 60
    })
}

pub fn client(m: &Mock, budget_s: f64) -> sonde_llm::http::Client {
    sonde_llm::http::Client::new(&m.base, MODEL, None, 30.0, sonde_llm::http::Deadline::after(budget_s)).unwrap()
}

pub fn profile(v: Value) -> sonde_llm::schema::TargetProfile {
    let p: sonde_llm::schema::TargetProfile = serde_json::from_value(v).unwrap();
    p.validate().unwrap();
    p
}

pub fn status_of<'a>(findings: &'a [sonde_llm::schema::Finding], id: &str) -> Option<&'a sonde_llm::schema::Finding> {
    findings.iter().find(|f| f.id == id)
}
