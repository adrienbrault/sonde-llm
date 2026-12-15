//! N09, N11 (and N02/N08 under load): a client-shaped, growing agent session.
//!
//! The main agent keeps full assistant/tool history, accumulates screenshots, links parsed tool-call IDs to
//! tool results and grows one conversation past the target depth (calibrated with `/tokenize` when present).
//! The other agents start together and send their second turn beside the large prefill. Then a stream is
//! closed after its first generated delta and a new turn must still complete. Decode rates come from
//! completion_tokens, never from SSE frame counts. Synthetic replay does not prove a production SLO.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Map, Value, json};
use tokio::sync::Barrier;
use tokio_util::sync::CancellationToken;

use super::vision::image_part;
use super::{Ctx, row};
use crate::http::{ApiError, Completion, SendOpts, TOOL_CHOICE, tools, valid_tools};
use crate::schema::{Finding, Findings, Status};
use crate::stats::{median, percentile};
use crate::text::{repeated, separated};
use crate::workload::{filler, nonce};

const FIX: &str = "Inspect the failed chat turn, history cap, parser, or context budget before serving.";

#[derive(Debug, Clone)]
struct Rec {
    /// The session that recorded the turn, which the row id need not name (`deep-context` belongs to agent0).
    agent: String,
    turn: String,
    t_submit: f64,
    wall_s: f64,
    ttft_s: Option<f64>,
    gen_tokens: Option<u64>,
    prompt_tokens: Option<u64>,
    cached_tokens: Option<u64>,
    decode_tok_s: Option<f64>,
    cancelled: bool,
}

impl Rec {
    fn of(agent: &str, turn: &str, r: &Completion) -> Self {
        Rec {
            agent: agent.into(),
            turn: turn.into(),
            t_submit: r.t_submit,
            wall_s: r.wall_s,
            ttft_s: r.ttft_s,
            gen_tokens: r.gen_tokens(),
            prompt_tokens: r.prompt_tokens(),
            cached_tokens: r.cached_tokens(),
            decode_tok_s: r.decode_tok_s(),
            cancelled: r.cancelled,
        }
    }
    fn agent(&self) -> &str {
        &self.agent
    }
}

#[derive(Clone)]
struct Shared {
    ctx: Ctx,
    findings: Arc<Mutex<Findings>>,
    records: Arc<Mutex<Vec<Rec>>>,
    start: Arc<Barrier>,
    deep: Arc<Barrier>,
    deep_cancel: CancellationToken,
    nonce: String,
}

impl Shared {
    /// Record a turn under the agent its id names (`agent0.tool3` belongs to `agent0`).
    fn record(&self, id: &str, need: &str, ok: bool, detail: &str, r: Option<&Completion>) {
        self.record_as(id.split('.').next().unwrap_or(""), id, need, ok, detail, r);
    }

    /// Record a turn under an explicit agent: `deep-context` is agent0's follow-up although its id has no prefix.
    fn record_as(&self, agent: &str, id: &str, need: &str, ok: bool, detail: &str, r: Option<&Completion>) {
        let mut metrics = Value::Null;
        if let Some(r) = r {
            let rec = Rec::of(agent, id, r);
            let mut m = r.metrics();
            m["turn"] = json!(id);
            m["cache"] = json!(match rec.cached_tokens {
                None => "unknown",
                Some(0) => "cold",
                Some(_) => "cached",
            });
            metrics = m;
            if let Ok(mut rs) = self.records.lock() {
                rs.push(rec);
            }
        }
        if let Ok(mut f) = self.findings.lock() {
            f.check(id, need, ok, detail).fix(FIX).metrics(metrics);
        }
    }

    fn push(&self, x: Finding) {
        if let Ok(mut f) = self.findings.lock() {
            f.items.push(x);
        }
    }

    async fn ask(
        &self,
        messages: &[Value],
        with_tools: bool,
        extra: Map<String, Value>,
        opts: SendOpts,
    ) -> Result<Completion, ApiError> {
        let p = &self.ctx.profile;
        let mut args = Map::new();
        args.insert("stream".into(), json!(true));
        args.insert("max_tokens".into(), json!(p.max_tokens().min(p.replay_max_tokens)));
        if with_tools {
            args.insert("tools".into(), tools());
            args.insert("tool_choice".into(), json!(TOOL_CHOICE));
        }
        for (k, v) in &p.replay_request {
            args.insert(k.clone(), v.clone());
        }
        for (k, v) in extra {
            args.insert(k, v);
        }
        self.ctx.client.chat_opts(Value::Array(messages.to_vec()), args, opts).await
    }

    /// Wait for every agent, unless the rendezvous is cancelled or times out.
    async fn rendezvous(&self, b: &Barrier, cancel: &CancellationToken, timeout: Duration) -> Result<(), ApiError> {
        tokio::select! {
            biased;
            _ = b.wait() => Ok(()),
            _ = cancel.cancelled() => Err(ApiError::Protocol("another agent failed before the deep-context turn".into())),
            _ = tokio::time::sleep(timeout) => {
                cancel.cancel();
                Err(ApiError::Timeout("agents did not reach the rendezvous in time".into()))
            }
        }
    }
}

fn answer_is_391(r: &Completion) -> bool {
    r.message.content.trim().trim_end_matches(['.', '!', ' ']) == "391"
}

async fn main_agent(s: Shared) -> Result<(), ApiError> {
    let p = s.ctx.profile.clone();
    let n = &s.nonce;
    let mut messages = vec![
        json!({"role": "system", "content": format!("Agent main {n}. Work on this synthetic repository. {}", filler(1500, n))}),
        json!({"role": "user", "content": "Call read_file with path README.md."}),
    ];
    let never = CancellationToken::new();
    s.rendezvous(&s.start, &never, Duration::from_secs_f64(s.ctx.client.deadline.remaining_s().min(5.0))).await?;
    let images = if s.ctx.vision_expected() { p.replay_images } else { 0 };
    for turn in 0..=images {
        if s.deep_cancel.is_cancelled() {
            return Err(ApiError::Protocol("another agent failed before the deep-context turn".into()));
        }
        let r = s.ask(&messages, true, Map::new(), SendOpts::default()).await?;
        let ok = valid_tools(&r) && separated(&r, false, true);
        let (need, history) = if images > 0 {
            ("N02,N08,N11", format!("Whole history includes {turn} screenshots"))
        } else {
            ("N08,N11", "Text-only history (vision not declared or observed)".to_string())
        };
        s.record(&format!("agent0.tool{turn}"), need, ok, &format!("{history}; structured tool call"), Some(&r));
        if !ok {
            return Ok(());
        }
        messages.push(r.message.to_history());
        for call in &r.message.tool_calls {
            messages.push(json!({"role": "tool", "tool_call_id": call.id, "content": format!("README.md: synthetic project. {}", filler(128, &format!("{n}-{turn}")))}));
        }
        if turn < images {
            messages.push(json!({"role": "user", "content": [image_part(), {"type": "text", "text": "This is another screenshot. Call read_file with path README.md."}]}));
        }
    }

    // Grow the newest tool result, leaving earlier turns byte-for-byte intact.
    let tail = messages.len() - 1;
    let original = messages[tail]["content"].as_str().unwrap_or("").to_string();
    let target = p.replay_context_tokens;
    let mut words = target as usize;
    messages.push(json!({"role": "user", "content": "What is 17*23? Answer with the number only."}));
    let mut token_count: Option<u64> = None;
    for _ in 0..4 {
        messages[tail]["content"] = json!(format!("{original}\n{}", filler(words, &format!("{n}deep"))));
        let count = match s.ctx.client.tokenize_messages(&Value::Array(messages.clone()), &Map::new(), None).await {
            Ok(t) => t.count,
            Err(e) if e.is_timeout() => return Err(e),
            Err(_) => None,
        };
        let Some(count) = count.filter(|c| *c > 0) else {
            break;
        };
        token_count = Some(count);
        if (target..=target + 2048).contains(&count) {
            break;
        }
        words = ((words as f64) * (target as f64 + 512.0) / count as f64).max(1.0) as usize;
    }
    let gen_tokens = p.max_tokens().min(p.replay_max_tokens);
    let window = p.client_window().or(s.ctx.max_model_len).unwrap_or(262_144);
    if let Some(count) = token_count
        && count + gen_tokens > window
    {
        s.record(
            "deep-context",
            "N09",
            false,
            "Measured replay prompt plus generation exceeds the client window; adjust the recipe",
            None,
        );
        return Ok(());
    }
    // Release the other agents beside the large prefill.
    s.rendezvous(&s.deep, &s.deep_cancel, Duration::from_secs_f64(s.ctx.client.deadline.remaining_s())).await?;
    let opts = SendOpts { idle: Some(Duration::from_secs_f64(p.deep_context_timeout_s)), ..Default::default() };
    // The same tools as the agent's other turns: the deep prompt must extend the previous one, so the row can classify
    // its cache read like every other follow-up. `tool_choice: none` keeps a real model from calling one instead of
    // answering 391, which would fail the row for the wrong reason.
    let mut extra = Map::new();
    extra.insert("tool_choice".into(), json!("none"));
    let r = s.ask(&messages, true, extra, opts).await?;
    let actual = r.prompt_tokens();
    let text = &r.message.content;
    s.record_as(
        "agent0",
        "deep-context",
        "N09,N11,N12",
        actual.is_some_and(|a| a >= target) && text.contains("391") && !repeated(text) && separated(&r, false, true),
        &format!(
            "Prompt must reach {target} actual tokens; tokenizer count={token_count:?}; visible known answer required"
        ),
        Some(&r),
    );
    if token_count.is_none() {
        s.push(row(
            "replay",
            "context-calibration",
            "N09",
            Status::Warn,
            "No usable /tokenize; actual usage.prompt_tokens is the depth evidence",
            "Expose /tokenize to calibrate before sending large prompts.",
        ));
    }
    Ok(())
}

async fn other_agent(s: Shared, sid: u32) -> Result<(), ApiError> {
    let n = &s.nonce;
    let mut messages = vec![
        json!({"role": "system", "content": format!("Independent agent {sid}, run {n}. {}", filler(500, &format!("{n}{sid}")))}),
        json!({"role": "user", "content": "What is 17*23? Answer with the number only."}),
    ];
    let never = CancellationToken::new();
    s.rendezvous(&s.start, &never, Duration::from_secs_f64(s.ctx.client.deadline.remaining_s().min(5.0))).await?;
    for turn in 0..2 {
        if turn == 1 {
            s.rendezvous(&s.deep, &s.deep_cancel, Duration::from_secs_f64(s.ctx.client.deadline.remaining_s())).await?;
        }
        let r = s.ask(&messages, false, Map::new(), SendOpts::default()).await?;
        let ok = answer_is_391(&r) && separated(&r, false, true);
        s.record(
            &format!("agent{sid}.turn{turn}"),
            "N11,N12",
            ok,
            "Concurrent growing second-agent conversation",
            Some(&r),
        );
        if !ok {
            s.deep_cancel.cancel();
            return Ok(());
        }
        messages.push(r.message.to_history());
        messages.push(json!({"role": "user", "content": "Again: what is 17*23? Answer with the number only."}));
    }
    Ok(())
}

/// Every follow-up turn of every agent, in completion order: each completed record after that agent's first,
/// classified by its cache read against the previous turn's prompt size.
fn follow_up_classes(rows: &[&Rec]) -> Vec<Value> {
    let mut last: BTreeMap<String, &Rec> = BTreeMap::new();
    let mut turns = Vec::new();
    for r in rows {
        let agent = r.agent();
        if let Some(prev) = last.get(agent).copied() {
            let class = match (r.cached_tokens, prev.prompt_tokens) {
                (None, _) | (_, None) => "unreported",
                (Some(0), _) => "miss",
                (Some(cached), Some(prompt)) if cached as f64 >= 0.9 * prompt as f64 => "full",
                (Some(_), Some(_)) => "partial",
            };
            turns.push(json!({
                "turn": r.turn, "class": class, "cached_tokens": r.cached_tokens,
                "prompt_tokens": r.prompt_tokens, "previous_prompt_tokens": prev.prompt_tokens,
            }));
        }
        last.insert(agent.to_string(), *r);
    }
    turns
}

fn score(records: &[Rec]) -> Value {
    let rows: Vec<&Rec> =
        records.iter().filter(|r| r.ttft_s.is_some() && r.gen_tokens.is_some() && !r.cancelled).collect();
    if rows.is_empty() {
        return json!({});
    }
    let start = rows.iter().map(|r| r.t_submit).fold(f64::INFINITY, f64::min);
    let end = rows.iter().map(|r| r.t_submit + r.wall_s).fold(f64::NEG_INFINITY, f64::max);
    let (mut clean, mut mixed) = (Vec::new(), Vec::new());
    for r in &rows {
        let (a, b) = (r.t_submit + r.ttft_s.unwrap_or(0.0), r.t_submit + r.wall_s);
        let overlap =
            rows.iter().any(|o| !std::ptr::eq(*o, *r) && o.t_submit < b && o.t_submit + o.ttft_s.unwrap_or(0.0) > a);
        if let Some(d) = r.decode_tok_s {
            if overlap { mixed.push(d) } else { clean.push(d) }
        }
    }
    let ttft: Vec<f64> = rows.iter().filter_map(|r| r.ttft_s).collect();
    let generated: u64 = rows.iter().filter_map(|r| r.gen_tokens).sum();
    let turns = follow_up_classes(&rows);
    let class_count = |class: &str| turns.iter().filter(|t| t["class"] == class).count();
    let (full, partial, miss, unreported) =
        (class_count("full"), class_count("partial"), class_count("miss"), class_count("unreported"));
    json!({
        "requests": rows.len(),
        "aggregate_tok_s": generated as f64 / (end - start).max(1e-9),
        "ttft_median_s": median(&ttft), "ttft_p90_s": percentile(&ttft, 0.9),
        "decode_clean_median": median(&clean), "decode_mixed_median": median(&mixed),
        "cached_turns": rows.iter().filter(|r| r.cached_tokens.is_some_and(|c| c > 0)).count(),
        "uncached_turns": rows.iter().filter(|r| r.cached_tokens == Some(0)).count(),
        "unknown_cache_turns": rows.iter().filter(|r| r.cached_tokens.is_none()).count(),
        "followup_turns": turns.len(), "full_turns": full, "partial_turns": partial,
        "miss_turns": miss, "unreported_turns": unreported, "turns": turns,
    })
}

pub async fn run(ctx: &Ctx, recorded: Option<&Path>) -> Vec<Finding> {
    let agents = ctx.profile.concurrency as usize;
    let s = Shared {
        ctx: ctx.clone(),
        findings: Arc::new(Mutex::new(Findings::new("replay"))),
        records: Arc::new(Mutex::new(Vec::new())),
        start: Arc::new(Barrier::new(agents)),
        deep: Arc::new(Barrier::new(agents)),
        deep_cancel: CancellationToken::new(),
        nonce: nonce(),
    };
    let mut handles = Vec::new();
    {
        let s2 = s.clone();
        handles.push((
            "agent0".to_string(),
            tokio::spawn(async move {
                let r = main_agent(s2.clone()).await;
                s2.deep_cancel.cancel();
                r
            }),
        ));
    }
    for sid in 1..agents as u32 {
        let s2 = s.clone();
        handles.push((
            format!("agent{sid}"),
            tokio::spawn(async move {
                let r = other_agent(s2.clone(), sid).await;
                if r.is_err() {
                    s2.deep_cancel.cancel();
                }
                r
            }),
        ));
    }
    for (id, h) in handles {
        let outcome = h.await;
        let err = match outcome {
            Ok(Ok(())) => None,
            Ok(Err(e)) => Some(e.to_string()),
            Err(j) => Some(if j.is_panic() { "agent task panicked".into() } else { "agent task cancelled".into() }),
        };
        if let Some(e) = err {
            s.deep_cancel.cancel();
            s.record(&id, "N11", false, &e, None);
        }
    }
    let recs = s.records.lock().map(|r| r.clone()).unwrap_or_default();
    let overlap = recs.iter().any(|a| {
        recs.iter()
            .any(|b| a.agent() != b.agent() && a.t_submit < b.t_submit + b.wall_s && b.t_submit < a.t_submit + a.wall_s)
    });
    s.record("agent-overlap", "N11", overlap, "Requests from distinct agents must overlap in wall time", None);

    let cancel_opts = SendOpts { cancel_after_first: true, ..Default::default() };
    let tutorial = [
        json!({"role": "user", "content": "Write a detailed 2000-word tutorial on reliable software. Keep writing until complete."}),
    ];
    let mt = ctx.profile.max_tokens().min(2048);
    match s.ask(&tutorial, false, crate::http::opts(&[("max_tokens", json!(mt))]), cancel_opts).await {
        Ok(r) => {
            s.record(
                "midstream-cancel",
                "N11",
                r.cancelled,
                "Close the response after its first generated delta, before finish",
                Some(&r),
            );
            let q = [json!({"role": "user", "content": "What is 17*23? Answer with the number only."})];
            match s.ask(&q, false, Map::new(), SendOpts::default()).await {
                Ok(after) => s.record(
                    "after-cancel",
                    "N11",
                    answer_is_391(&after),
                    "Server must complete a new turn after disconnect",
                    Some(&after),
                ),
                Err(e) => s.record("after-cancel", "N11", false, &e.to_string(), None),
            }
        }
        Err(e) => s.record("midstream-cancel", "N11", false, &e.to_string(), None),
    }
    if let Some(path) = recorded {
        replay_file(&s, path).await;
    }
    let recs = s.records.lock().map(|r| r.clone()).unwrap_or_default();
    s.push({
        let metrics = score(&recs);
        let count = |k: &str| metrics.get(k).and_then(Value::as_u64).unwrap_or(0);
        let (cached, uncached) = (count("cached_turns"), count("uncached_turns"));
        let followups = count("followup_turns");
        let (full, partial, miss, unreported) =
            (count("full_turns"), count("partial_turns"), count("miss_turns"), count("unreported_turns"));
        // Agents resend a growing history: across a whole session, some turns must reuse the prefix cache. A declared
        // floor holds the follow-up turns to whole-prefix reads; without one, a few misses are reported, not failed.
        let (status, verdict) = if count("requests") == 0 {
            (Status::Warn, "no completed turns to measure".to_string())
        } else if let Some(floor) = s.ctx.profile.replay_cache_full_floor {
            if followups == 0 {
                (Status::Fail, format!("no follow-up turn to hold to replay_cache_full_floor {floor}"))
            } else if full as f64 >= floor * followups as f64 {
                (Status::Pass, format!("{full}/{followups} follow-up turns read the whole prefix (floor {floor})"))
            } else {
                (
                    Status::Fail,
                    format!(
                        "only {full}/{followups} follow-up turns read the whole prefix, below \
                         replay_cache_full_floor {floor}; {unreported} unreported count as not full"
                    ),
                )
            }
        } else if cached == 0 && uncached > 0 {
            (s.ctx.soft(), format!("no turn reused the prefix cache ({uncached} reported uncached)"))
        } else if cached == 0 {
            (Status::Warn, "cache reuse unknown: no turn reported cached_tokens".to_string())
        } else {
            (Status::Pass, format!("{cached} turn(s) reused the prefix cache"))
        };
        let mut x = row(
            "replay",
            "session-metrics",
            "N04,N11",
            status,
            format!(
                "{verdict}; follow-up cache classes: {full} full, {partial} partial, {miss} miss, {unreported} \
                 unreported of {followups}; client-side rates: decode excludes time to first token, aggregate is \
                 generated tokens over the session's wall time"
            ),
            "Keep prefix caching on for growing agent histories.",
        );
        x.metrics = Some(metrics);
        x
    });
    s.findings.lock().map(|f| f.items.clone()).unwrap_or_default()
}

/// One recorded request: messages, request options, expectations.
type Recorded = (Value, Map<String, Value>, Map<String, Value>);

/// The request keys a `--recorded` line may carry; a line with any other key is refused as an invalid schema.
pub const RECORDED_REQUEST_KEYS: &[&str] = &[
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "reasoning_effort",
    "chat_template_kwargs",
    "thinking_token_budget",
    "reasoning_budget_tokens",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
];

/// Private local JSONL: `{messages, request?: {...}, expect?: {...}}` per line. Prompts, responses and the
/// path's contents never appear in results.
async fn replay_file(s: &Shared, path: &Path) {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            s.push(row(
                "replay",
                "recorded-file",
                "N11",
                Status::Fail,
                format!("cannot read the recorded file ({})", e.kind()),
                "Provide a readable local JSONL.",
            ));
            return;
        }
    };
    let mut count = 0;
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        count += 1;
        let id = format!("recorded-{}", n + 1);
        let parsed: Option<Recorded> = serde_json::from_str::<Value>(line).ok().and_then(|v| {
            let messages = v.get("messages").filter(|m| m.is_array())?.clone();
            let request = v.get("request").cloned().unwrap_or(json!({})).as_object()?.clone();
            let expect = v.get("expect").cloned().unwrap_or(json!({})).as_object()?.clone();
            request.keys().all(|k| RECORDED_REQUEST_KEYS.contains(&k.as_str())).then_some((messages, request, expect))
        });
        let Some((messages, mut request, expect)) = parsed else {
            s.push(row(
                "replay",
                &id,
                "N11",
                Status::Fail,
                "Recorded request failed (invalid schema; payload omitted)",
                "Inspect the private local recording.",
            ));
            continue;
        };
        request.insert("stream".into(), json!(true));
        match s.ctx.client.chat(messages, request).await {
            Ok(r) => {
                let text = &r.message.content;
                let mut ok =
                    (!text.trim().is_empty() || !r.message.tool_calls.is_empty()) && separated(&r, false, true);
                if expect.get("tool_calls") == Some(&json!(true)) {
                    ok &= !r.message.tool_calls.is_empty();
                }
                if let Some(Value::String(needle)) = expect.get("content_contains") {
                    ok &= text.contains(needle.as_str());
                }
                if let Ok(mut f) = s.findings.lock() {
                    f.check(&id, "N11", ok, "Local recorded request completed").metrics(r.metrics());
                }
                if let Ok(mut rs) = s.records.lock() {
                    rs.push(Rec::of(id.split('.').next().unwrap_or(""), &id, &r));
                }
            }
            Err(_) => s.push(row(
                "replay",
                &id,
                "N11",
                Status::Fail,
                "Recorded request failed (payload omitted)",
                "Inspect the private local recording and server locally.",
            )),
        }
    }
    if count == 0 {
        s.push(row(
            "replay",
            "recorded-empty",
            "N11",
            Status::Fail,
            "Recorded file contains no requests",
            "Provide nonempty local JSONL.",
        ));
    }
}
