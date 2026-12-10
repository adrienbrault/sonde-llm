//! `replay run --mode live`: each session of a corpus run against one arm as a chain that follows the arm's own
//! replies (docs/replay.md). A session's first turn is sent from the corpus; each later turn on the chain appends the
//! corpus's next user and tool messages to the arm's previous request and reply. Later inputs therefore hold fresh
//! output: every turn is `not_fixed_work`, the record has its own schema, and `replay pair` refuses it. A reply whose
//! tool calls are not the recorded ones ends its chain as `diverged`: a recorded tool result is never attached to
//! another call. Replies stay in memory to build the next request; the record holds counts, timings, finish reasons
//! and closed labels only.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;
use serde_json::{Value, json};

use super::{
    ForceInput, Input, Options, Split, Status, category, derive, finish_label, generate, history_label, negotiate,
    place_images, prepare, resolve_images, split_request,
};
use crate::check::Ctx;
use crate::http::{Message, ToolCall, round3};
use crate::schema::{TOOL_BUILD, config_err};
use crate::session::{self, Corpus, History, Tier, Turn};

/// A live record's own schema: a reader of fixed-work records refuses it on the schema alone.
pub const LIVE_SCHEMA: &str = "sonde-llm/session-replay-live/v1";

/// Statuses of a turn that wanted a request and sent none, or sent one that failed: what exit 1 reports.
const GAPS: [&str; 7] =
    ["error", "no_usage", "no_cap", "untaggable", "image_unavailable", "unsupported_part", "unfit_history"];

/// One turn of a live run. Never fixed work; no hash of a sent body, since later bodies hold the arm's output.
#[derive(Debug, Clone, Default, Serialize)]
pub struct LiveTurn {
    pub line: usize,
    pub turn_index: u64,
    pub corpus_request_sha256: String,
    pub lineage_group: usize,
    /// The session's ordinal in corpus order, never its ID.
    pub session: usize,
    pub history: &'static str,
    pub budget: Value,
    pub sampler: Value,
    pub not_forwarded: Vec<String>,
    pub status: &'static str,
    pub fixed_work: bool,
    /// On a completed turn: `continued` (its reply fed the next on-chain request), `diverged` (it did not fit the next
    /// on-chain turn's recorded continuation) or `end` (no request was built on it: no on-chain turn followed, or the
    /// next one was not sent for want of what it needed, such as `no_cap` or `unfit_history`).
    pub chain: Option<&'static str>,
    /// How a `diverged` reply differed: `no_tool_call`, `unexpected_tool_call`, `tool_count`, `tool_name`,
    /// `tool_arguments` or `ambiguous_call_ids`.
    pub divergence: Option<&'static str>,
    pub error_category: Option<String>,
    /// One label per tool call of a completed reply, in order ([`tool_validity`]).
    pub tool_validity: Vec<&'static str>,
    pub prompt_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub finish_reason: Option<&'static str>,
    pub ttft_s: Option<f64>,
    pub wall_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LiveSession {
    pub session: usize,
    pub lineage_group: usize,
    pub turns: u64,
    /// Its completed turns, the one whose reply diverged included (a chain sends nothing past it); every completed
    /// turn of a session that never diverged.
    pub turns_completed_before_divergence: u64,
    /// Why the chain stopped: `end`, `diverged`, or the status of the turn that stopped it.
    pub ended: &'static str,
    pub tool_calls: u64,
    pub tool_calls_valid: u64,
    pub tool_validity_rate: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LiveRun {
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
    pub forcing: &'static str,
    pub input: Input,
    pub serving_key: Option<String>,
    pub counts: BTreeMap<&'static str, u64>,
    pub not_forwarded: BTreeMap<String, u64>,
    pub divergences: BTreeMap<&'static str, u64>,
    pub tool_calls: u64,
    pub tool_calls_valid: u64,
    pub tool_validity_rate: Option<f64>,
    pub sessions: Vec<LiveSession>,
    pub turns: Vec<LiveTurn>,
}

impl LiveRun {
    pub fn gaps(&self) -> u64 {
        self.turns.iter().filter(|t| GAPS.contains(&t.status)).count() as u64
    }

    /// Counts and closed labels only.
    pub fn terminal(&self) -> String {
        let join = |m: Vec<String>| if m.is_empty() { "none".to_string() } else { m.join(", ") };
        let others = self.counts.iter().filter(|(k, _)| **k != "completed").map(|(k, n)| format!("{k} {n}")).collect();
        let why = self.divergences.iter().map(|(k, n)| format!("{k} {n}")).collect();
        let diverged = self.sessions.iter().filter(|s| s.ended == "diverged").count();
        format!(
            "replay live: arm {}, block {}, input text; every turn is not_fixed_work\n\
             turns {}: {} completed; other: {}\n\
             sessions {}: {diverged} diverged ({}); tool calls {}: {} valid\n",
            self.arm,
            self.block,
            self.turns.len(),
            self.counts.get("completed").copied().unwrap_or(0),
            join(others),
            self.sessions.len(),
            join(why),
            self.tool_calls,
            self.tool_calls_valid,
        )
    }
}

/// A call against the turn's declared tools, the first check that fails: `undeclared_name` (no tool of that name),
/// `arguments_not_json_object`, `missing_required_key` (of its `parameters.required`), else `valid`.
pub fn tool_validity(tools: Option<&Value>, call: &ToolCall) -> &'static str {
    let name = |t: &&Value| t.pointer("/function/name").and_then(Value::as_str) == Some(call.name.as_str());
    let Some(tool) = tools.and_then(Value::as_array).into_iter().flatten().find(name) else { return "undeclared_name" };
    let Ok(Value::Object(args)) = serde_json::from_str::<Value>(&call.arguments) else {
        return "arguments_not_json_object";
    };
    let mut required = tool.pointer("/function/parameters/required").and_then(Value::as_array).into_iter().flatten();
    match required.all(|k| k.as_str().is_some_and(|k| args.contains_key(k))) {
        true => "valid",
        false => "missing_required_key",
    }
}

/// A session's chain: the messages last sent, the arm's reply to them (memory only), the corpus turn they answer and
/// that turn's record.
struct Chain<'a> {
    sent: Vec<Value>,
    reply: Message,
    last: &'a Turn,
    record: usize,
}

enum State<'a> {
    Live(Chain<'a>),
    /// The chain stopped: `diverged`, or the status of the turn that stopped it.
    Ended(&'static str),
}

enum Next {
    Send(Vec<Value>),
    /// Not sent, the chain unchanged: `off_chain` (a helper, retried, rewritten or unrelated turn, one extending such
    /// a turn, or a side request of user messages alone: the chain goes on), or `not_sent` (the chain had ended).
    Skip(&'static str),
    Diverged(&'static str),
    /// Not sent, and the chain ends: the turn's status.
    Stop(&'static str),
}

/// Why the arm's calls do not answer to the recorded reply's, or `None`: the same count and, position by position,
/// the same name and the same arguments (the same string, or the same parsed JSON), since a recorded result answers
/// its own call's arguments.
fn divergence(recorded: &[Value], arm: &[ToolCall]) -> Option<&'static str> {
    match (recorded.len(), arm.len()) {
        (r, a) if r == a => {}
        (_, 0) => return Some("no_tool_call"),
        (0, _) => return Some("unexpected_tool_call"),
        _ => return Some("tool_count"),
    }
    let parsed = |v: Option<&Value>| match v {
        Some(Value::String(s)) => serde_json::from_str::<Value>(s).ok(),
        other => other.filter(|v| v.is_object()).cloned(),
    };
    recorded.iter().zip(arm).find_map(|(r, a)| {
        if r.pointer("/function/name").and_then(Value::as_str) != Some(a.name.as_str()) {
            Some("tool_name")
        } else if r.pointer("/function/arguments").and_then(Value::as_str) == Some(a.arguments.as_str()) {
            None
        } else {
            let ours = parsed(r.pointer("/function/arguments"));
            (ours.is_none() || ours != serde_json::from_str::<Value>(&a.arguments).ok()).then_some("tool_arguments")
        }
    })
}

/// The arm's reply as the recording client resent its own: content and calls, and the reasoning under the field the
/// recorded reply carries non-empty (none when it carries none, or a null or empty one).
fn resend(reply: &Message, recorded: &Value) -> Value {
    let mut m = reply.to_history();
    let o = m.as_object_mut().expect("an assistant message is an object");
    let keys = ["reasoning_content", "reasoning"];
    for k in keys {
        o.remove(k);
    }
    let carried = |k: &&str| recorded.get(*k).and_then(Value::as_str).is_some_and(|r| !r.is_empty());
    if let Some(k) = keys.into_iter().find(carried).filter(|_| !reply.reasoning.is_empty()) {
        o.insert(k.into(), json!(reply.reasoning));
    }
    m
}

/// Every id is non-empty and none repeats: a tool result's id then names one call.
fn unambiguous<'s>(ids: impl IntoIterator<Item = &'s str>) -> bool {
    let mut seen = BTreeSet::new();
    ids.into_iter().all(|id| !id.is_empty() && seen.insert(id))
}

/// The corpus's continuation past the chain's last turn, fitted to the arm's reply. User messages alone are a side
/// request, `off_chain`. Otherwise it is the recorded reply, then user and tool messages: the arm's reply replaces the
/// recorded one, and each tool result goes with the recorded call it answers and is sent with the arm's call at that
/// call's position. The recorded calls' ids must be non-empty and distinct, else a result maps to no single call
/// (`unfit_history`, as is any other shape); so must the arm's, else the link sent is ambiguous (`ambiguous_call_ids`).
fn fit(ext: &[Value], reply: &Message) -> Result<Vec<Value>, Next> {
    if !ext.is_empty() && ext.iter().all(|m| m["role"] == "user") {
        return Err(Next::Skip("off_chain"));
    }
    let Some((recorded, rest)) = ext.split_first() else { return Err(Next::Stop("unfit_history")) };
    let calls = recorded["tool_calls"].as_array().map_or(&[][..], Vec::as_slice);
    let ids: Vec<&str> = calls.iter().map(|c| c["id"].as_str().unwrap_or_default()).collect();
    let position = |m: &Value| m["tool_call_id"].as_str().and_then(|id| ids.iter().position(|c| *c == id));
    let answers: Option<Vec<Option<usize>>> = rest
        .iter()
        .map(|m| match m["role"].as_str() {
            Some("user") => Some(None),
            Some("tool") => position(m).map(Some),
            _ => None,
        })
        .collect();
    let shaped = recorded["role"] == "assistant" && !rest.is_empty() && unambiguous(ids.iter().copied());
    let Some(answers) = answers.filter(|_| shaped) else { return Err(Next::Stop("unfit_history")) };
    if let Some(why) = divergence(calls, &reply.tool_calls) {
        return Err(Next::Diverged(why));
    }
    if !unambiguous(reply.tool_calls.iter().map(|c| c.id.as_str())) {
        return Err(Next::Diverged("ambiguous_call_ids"));
    }
    let mut out = vec![resend(reply, recorded)];
    for (m, k) in rest.iter().zip(answers) {
        let mut m = m.clone();
        if let Some(k) = k {
            m["tool_call_id"] = json!(reply.tool_calls[k].id);
        }
        out.push(m);
    }
    Ok(out)
}

/// The messages a turn sends: the session's first turn from the corpus under the session's tag, a later one as its
/// chain plus the fitted continuation. A chained turn extends, by its history class, a turn with the chain's last
/// messages (that turn, or a retry of it).
fn next_messages(corpus: &Corpus, o: &Options, t: &Turn, chain: Option<&Chain>) -> Next {
    let tail = match chain {
        None => None,
        Some(c) => {
            let base = match t.history {
                History::Extends(i) => corpus.turns.iter().find(|p| p.session_id == t.session_id && p.turn_index == i),
                _ => None,
            };
            if base.is_none_or(|b| b.messages != c.last.messages) {
                return Next::Skip("off_chain");
            }
            match fit(&t.messages[c.last.messages.len()..], &c.reply) {
                Ok(m) => Some(m),
                Err(n) => return n,
            }
        }
    };
    if t.budget.cap.is_none() {
        return Next::Stop("no_cap");
    }
    let images = match resolve_images(t, &o.private_dir) {
        Ok(m) => m,
        Err(s) => return Next::Stop(s.label()),
    };
    let sent = match (chain, tail) {
        (Some(c), Some(mut tail)) => {
            place_images(&mut tail, &images).map(|_| c.sent.iter().cloned().chain(tail).collect())
        }
        _ => match prepare(&t.messages, &derive(&o.seed, o.block, t).0, &images) {
            Ok((Value::Array(m), placed)) if placed == images.len() => Ok(m),
            Ok(_) => Err(Status::ImageUnavailable),
            Err(s) => Err(s),
        },
    };
    sent.map_or_else(|s| Next::Stop(s.label()), Next::Send)
}

/// One chat request at `budget.cap` with the recorded `stop` and no forcing; the reply, kept only to build the next
/// request, when it is terminal with usage.
async fn send(
    ctx: &Ctx,
    o: &Options,
    t: &Turn,
    split: &Split,
    messages: Vec<Value>,
    r: &mut LiveTurn,
) -> Option<Message> {
    let mut fields = split.fields.clone();
    let seed = derive(&o.seed, o.block, t).1;
    fields.extend([
        ("stream".into(), json!(true)),
        ("max_tokens".into(), json!(t.budget.cap)),
        ("seed".into(), json!(seed)),
    ]);
    let c = match generate(ctx, false, &Value::Array(messages), &split.template, &fields).await.2 {
        Ok(c) => c,
        Err(e) => {
            (r.status, r.error_category) = ("error", Some(category(&e)));
            return None;
        }
    };
    (r.prompt_tokens, r.cached_tokens, r.completion_tokens) = (c.prompt_tokens(), c.cached_tokens(), c.gen_tokens());
    r.finish_reason = finish_label(c.finish.as_deref());
    (r.ttft_s, r.wall_s, r.decode_tok_s) = (c.ttft_s.map(round3), Some(round3(c.wall_s)), c.decode_tok_s().map(round3));
    if c.gen_tokens().is_none() {
        r.status = "no_usage";
        return None;
    }
    // Only a completed reply's calls are labelled, so a `no_usage` reply's never count.
    r.tool_validity = c.message.tool_calls.iter().map(|k| tool_validity(t.request.get("tools"), k)).collect();
    r.status = "completed";
    Some(c.message)
}

fn rate(valid: u64, calls: u64) -> Option<f64> {
    (calls > 0).then(|| round3(valid as f64 / calls as f64))
}

/// The run: the template identity, then every turn in corpus order, one request at a time, each session on its chain.
pub async fn run(ctx: &Ctx, corpus: &Corpus, o: &Options) -> anyhow::Result<LiveRun> {
    if o.force_input == ForceInput::Require {
        return Err(config_err(
            "live mode sends chat requests, where a reply's tool calls and reasoning are parsed to build the next \
             turn: --force-input-tokens require does not apply",
        ));
    }
    let mut input = negotiate(ctx, ForceInput::Never).await?;
    (input.requested, input.text_reason) = (o.force_input, Some("live_mode"));
    let (mut states, mut ordinals) = (BTreeMap::<&str, State>::new(), BTreeMap::<&str, usize>::new());
    let mut turns: Vec<LiveTurn> = Vec::with_capacity(corpus.turns.len());
    for (t, g) in corpus.turns.iter().zip(session::turn_groups(corpus)) {
        let (id, n) = (t.session_id.as_str(), ordinals.len());
        let split = split_request(&t.request, false, true, true);
        let mut r = LiveTurn {
            line: t.line,
            turn_index: t.turn_index,
            corpus_request_sha256: t.corpus_request_sha256.clone(),
            lineage_group: g,
            session: *ordinals.entry(id).or_insert(n),
            history: history_label(t.history),
            budget: json!({"cap": t.budget.cap, "frozen": t.budget.frozen}),
            sampler: if split.sampler.is_empty() { json!("missing") } else { Value::Object(split.sampler.clone()) },
            not_forwarded: split.not_forwarded.clone(),
            status: "not_sent",
            ..LiveTurn::default()
        };
        let (prev, next) = match states.get(id) {
            Some(State::Ended(_)) => (None, Next::Skip("not_sent")),
            Some(State::Live(c)) => (Some(c.record), next_messages(corpus, o, t, Some(c))),
            None => (None, next_messages(corpus, o, t, None)),
        };
        // The previous reply's fate: it fed this request, did not fit it, or nothing follows it.
        let fate = match &next {
            Next::Skip(_) => None,
            Next::Send(_) => Some("continued"),
            Next::Diverged(_) => Some("diverged"),
            Next::Stop(_) => Some("end"),
        };
        if let (Some(p), Some(f)) = (prev, fate) {
            (turns[p].chain, turns[p].divergence) =
                (Some(f), if let Next::Diverged(why) = next { Some(why) } else { None });
        }
        match next {
            Next::Skip(status) => r.status = status,
            Next::Diverged(_) => _ = states.insert(id, State::Ended("diverged")),
            Next::Stop(status) => {
                r.status = status;
                states.insert(id, State::Ended(status));
            }
            Next::Send(messages) => {
                let state = match send(ctx, o, t, &split, messages.clone(), &mut r).await {
                    Some(reply) => State::Live(Chain { sent: messages, reply, last: t, record: turns.len() }),
                    None => State::Ended(r.status),
                };
                states.insert(id, state);
            }
        }
        turns.push(r);
    }
    for s in states.values() {
        if let State::Live(c) = s {
            turns[c.record].chain = Some("end");
        }
    }
    let mut sessions: Vec<LiveSession> = ordinals
        .iter()
        .map(|(id, &n)| {
            let own: Vec<&LiveTurn> = turns.iter().filter(|r| r.session == n).collect();
            let calls = own.iter().flat_map(|r| &r.tool_validity);
            let (count, valid) = (calls.clone().count() as u64, calls.filter(|v| **v == "valid").count() as u64);
            LiveSession {
                session: n,
                lineage_group: own[0].lineage_group,
                turns: own.len() as u64,
                turns_completed_before_divergence: own.iter().filter(|r| r.status == "completed").count() as u64,
                ended: match states.get(id) {
                    Some(&State::Ended(s)) => s,
                    _ => "end",
                },
                tool_calls: count,
                tool_calls_valid: valid,
                tool_validity_rate: rate(valid, count),
            }
        })
        .collect();
    sessions.sort_by_key(|s| s.session);
    let (mut counts, mut not_forwarded, mut divergences) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    for t in &turns {
        *counts.entry(t.status).or_insert(0) += 1;
        t.not_forwarded.iter().for_each(|k| *not_forwarded.entry(k.clone()).or_insert(0) += 1);
        t.divergence.iter().for_each(|k| *divergences.entry(*k).or_insert(0) += 1);
    }
    let (calls, valid) =
        (sessions.iter().map(|s| s.tool_calls).sum(), sessions.iter().map(|s| s.tool_calls_valid).sum());
    Ok(LiveRun {
        schema: LIVE_SCHEMA,
        tool: TOOL_BUILD,
        created_utc: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        mode: "live",
        text_tier: corpus.tier,
        corpus_sha256: o.corpus_sha256.clone(),
        arm: o.arm.clone(),
        seed: o.seed.clone(),
        block: o.block,
        model: ctx.client.model.clone(),
        concurrency: 1,
        forcing: "none",
        input,
        serving_key: o.serving_key.clone(),
        counts,
        not_forwarded,
        divergences,
        tool_calls: calls,
        tool_calls_valid: valid,
        tool_validity_rate: rate(valid, calls),
        sessions,
        turns,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::{Next, fit, resend};
    use crate::http::{Message, ToolCall};

    /// The arm's reply: `read_file` of each path, under the given ids.
    fn arm(calls: &[(&str, &str)]) -> Message {
        let call = |&(id, path): &(&str, &str)| ToolCall {
            id: id.into(),
            kind: "function".into(),
            name: "read_file".into(),
            arguments: json!({"path": path}).to_string(),
        };
        Message {
            reasoning: "ARM-REASONING".into(),
            reasoning_key: Some("reasoning_content".into()),
            tool_calls: calls.iter().map(call).collect(),
            ..Default::default()
        }
    }

    /// A recorded reply calling `read_file` of each path under its id, then each (role, tool_call_id, content).
    fn continuation(calls: &[(&str, &str)], then: &[(&str, &str, &str)]) -> Vec<Value> {
        let call = |&(id, path): &(&str, &str)| {
            let function = json!({"name": "read_file", "arguments": json!({"path": path}).to_string()});
            json!({"id": id, "type": "function", "function": function})
        };
        let reply =
            json!({"role": "assistant", "content": "", "tool_calls": calls.iter().map(call).collect::<Vec<_>>()});
        let then = then.iter().map(|(role, id, content)| json!({"role": role, "tool_call_id": id, "content": content}));
        std::iter::once(reply).chain(then).collect()
    }

    /// What `fit` decided: each sent result as `<arm call id>=<content>`, or the label of the turn's fate.
    fn outcome(ext: &[Value], reply: &Message) -> String {
        match fit(ext, reply) {
            Ok(m) => {
                m[1..].iter().map(|t| format!("{}={}", t["tool_call_id"], t["content"])).collect::<Vec<_>>().join(" ")
            }
            Err(Next::Skip(s) | Next::Diverged(s) | Next::Stop(s)) => s.into(),
            Err(Next::Send(_)) => unreachable!("fit never sends"),
        }
    }

    #[test]
    fn a_result_is_sent_with_the_arm_s_call_at_its_recorded_call_s_position() {
        let (a, b) = (("c1", "a"), ("c2", "b"));
        let answered = [("tool", "c2", "B"), ("tool", "c1", "A")];
        assert_eq!(
            outcome(&continuation(&[a, b], &answered), &arm(&[("x1", "a"), ("x2", "b")])),
            r#""x2"="B" "x1"="A""#
        );
        for (recorded, then, reply, want) in [
            // Recorded ids that repeat, or one that is empty, map a result to no single call: nothing is sent.
            (
                [("c", "a"), ("c", "b")],
                [("tool", "c", "A"), ("tool", "c", "B")],
                [("x1", "a"), ("x2", "b")],
                "unfit_history",
            ),
            (
                [("c1", "a"), ("", "b")],
                [("tool", "c1", "A"), ("tool", "", "B")],
                [("x1", "a"), ("x2", "b")],
                "unfit_history",
            ),
            // So do the arm's: the link sent would be ambiguous.
            ([a, b], answered, [("x", "a"), ("x", "b")], "ambiguous_call_ids"),
            ([a, b], answered, [("", "a"), ("x2", "b")], "ambiguous_call_ids"),
            // A result answering an unknown id, and a system message in the continuation.
            ([a, b], [("tool", "c1", "A"), ("tool", "c9", "B")], [("x1", "a"), ("x2", "b")], "unfit_history"),
            ([a, b], [("tool", "c1", "A"), ("system", "", "S")], [("x1", "a"), ("x2", "b")], "unfit_history"),
        ] {
            assert_eq!(outcome(&continuation(&recorded, &then), &arm(&reply)), want, "{recorded:?} {then:?} {reply:?}");
        }
        assert_eq!(outcome(&continuation(&[a, b], &answered), &arm(&[("x1", "a")])), "tool_count");
        // User messages alone: a side request, off the chain.
        let side = [json!({"role": "user", "content": "title this"})];
        assert_eq!(outcome(&side, &arm(&[])), "off_chain");
        // Identical arguments that are not JSON fit as they are.
        let mut ext = continuation(&[a], &[("tool", "c1", "A")]);
        ext[0]["tool_calls"][0]["function"]["arguments"] = json!("");
        let mut reply = arm(&[("x1", "a")]);
        reply.tool_calls[0].arguments.clear();
        assert_eq!(outcome(&ext, &reply), r#""x1"="A""#);
    }

    #[test]
    fn the_arm_s_reasoning_is_resent_only_under_a_non_empty_recorded_field() {
        let reply = arm(&[]);
        for (recorded, want) in [
            (json!({"reasoning_content": "r"}), Some("reasoning_content")),
            (json!({"reasoning": "r"}), Some("reasoning")),
            (json!({"reasoning_content": null}), None),
            (json!({"reasoning_content": ""}), None),
            (json!({"content": "done"}), None),
        ] {
            let sent = resend(&reply, &recorded);
            let field = ["reasoning_content", "reasoning"].into_iter().find(|k| sent.get(k).is_some());
            assert_eq!(field, want, "{recorded}");
            assert!(want.is_none_or(|k| sent[k] == "ARM-REASONING"), "{sent}");
        }
    }
}
