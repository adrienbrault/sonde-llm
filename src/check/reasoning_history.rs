//! N13: prior assistant reasoning sent back in history reaches the rendered prompt where the template keeps it,
//! through the actual listener, in the client's own request shape.
//!
//! Evidence rules (they close every false-PASS path of the Python r2 review):
//! 1. Every request is the client's request: its stream mode and extra fields; `return_token_ids` is added
//!    only to separate corroboration requests, unless the client itself sends it. Each client-shaped request
//!    must be accepted and end in a valid terminal choice.
//! 2. PASS needs rendered-prompt proof: the chat route's own prompt token IDs grow, two equal-length canary
//!    thoughts render differently (so the *content* reached the prompt, not a placeholder or a count), and,
//!    when a tokenizer with proven parity is available, the canary's tokens appear verbatim. Count growth
//!    alone (usage.prompt_tokens, checked against a same-length control) is at best WARN.
//! 3. A non-terminal finish (null, cancelled, abort, error, a stream without [DONE]) is FAIL, never evidence.
//! 4. A malformed response is a protocol error and a panic is a FAIL row (see `run_probe`); timeouts are
//!    incomplete coverage (WARN), never PASS.
//!
//! Optional `/tokenize` evidence gets at most 5 s or a quarter of the remaining N13 budget per call.

use serde_json::{Map, Value, json};

use super::{Ctx, Probe, run_probe};
use crate::http::{ApiError, Client, Completion, Deadline, tools};
use crate::schema::{Findings, HistoryRule, Status};
use crate::workload::nonce;

const ID: &str = "reasoning-history";
const NEED: &str = "N13";

const THOUGHT: &str = "The user asked for the first word in a local document. I have the filename, but its contents could \
change between versions. The read_file tool can retrieve the current text. I will pass the exact filename to the tool, \
wait for its result, and inspect the beginning of that result. A heading marker or leading whitespace is formatting. The \
first word after that formatting is what the user requested. Once I have it, I can answer concisely without guessing from \
the name of the project or making a second tool call for information I already have.";

/// What one (case, field) pair showed.
#[derive(Debug, Clone, PartialEq)]
enum Ev {
    /// Rendered; `verified` = rendered-prompt proof (IDs), otherwise count growth only.
    Renders {
        verified: bool,
        detail: String,
        warn: Option<String>,
    },
    Absent(String),
    Rejected(u16),
    Failed(String),
    Incomplete(String),
}

impl Ev {
    fn describe(&self) -> String {
        match self {
            Ev::Renders { detail, warn, .. } => match warn {
                Some(w) => format!("{detail} (WARN: {w})"),
                None => detail.clone(),
            },
            Ev::Absent(d) => format!("absent: {d}"),
            Ev::Rejected(code) => format!("rejected (HTTP {code})"),
            Ev::Failed(d) => format!("failed: {d}"),
            Ev::Incomplete(d) => format!("incomplete: {d}"),
        }
    }
}

struct Case {
    label: &'static str,
    messages: Vec<Value>,
    tools: bool,
    required: bool,
}

fn cases(rule: HistoryRule) -> Vec<Case> {
    let call = json!({"id": "call_history", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"README.md\"}"}});
    let tool_loop = vec![
        json!({"role": "user", "content": "Read README.md and tell me its first word."}),
        json!({"role": "assistant", "content": "", "tool_calls": [call]}),
        json!({"role": "tool", "tool_call_id": "call_history", "content": "Guide to the project."}),
    ];
    let plain = vec![
        json!({"role": "user", "content": "What should you check first in a new project?"}),
        json!({"role": "assistant", "content": "I would check the README first."}),
        json!({"role": "user", "content": "Why start there?"}),
    ];
    let mut earlier_tool = tool_loop.clone();
    earlier_tool.push(json!({"role": "assistant", "content": "The first word is Guide."}));
    earlier_tool.push(json!({"role": "user", "content": "Now tell me the second word."}));
    vec![
        Case { label: "tool loop", messages: tool_loop, tools: true, required: true },
        Case { label: "plain earlier turn", messages: plain, tools: false, required: rule == HistoryRule::All },
        Case {
            label: "tool loop before new user",
            messages: earlier_tool,
            tools: true,
            required: matches!(rule, HistoryRule::All | HistoryRule::ToolTurns),
        },
    ]
}

fn with_reasoning(messages: &[Value], field: &str, text: &str) -> Value {
    let mut m = messages.to_vec();
    if let Some(Value::Object(o)) = m.get_mut(1) {
        o.insert(field.to_string(), json!(text));
    }
    Value::Array(m)
}

fn contains(hay: &[u64], needle: &[u64]) -> bool {
    !needle.is_empty() && hay.windows(needle.len()).any(|w| w == needle)
}

fn ids_ok(v: &Option<Vec<u64>>) -> Option<&Vec<u64>> {
    v.as_ref().filter(|x| !x.is_empty())
}

pub async fn run(ctx: &Ctx, f: &mut Findings) {
    let p = &ctx.profile;
    let rule = p.reasoning_history.unwrap_or_default();
    if rule == HistoryRule::None {
        f.add(
            ID,
            NEED,
            Status::Skip,
            format!("n/a (reasoning_history=none): {}", p.reasoning_history_reason.clone().unwrap_or_default()),
        );
        return;
    }
    let parser_none = p.reasoning_parser.as_deref() == Some("none");
    let declared = ctx.reasoning_expected() || p.reasoning_parser.is_some();
    if parser_none || !declared {
        f.add(ID, NEED, Status::Skip, "n/a: no reasoning parser or reasoning capability declared or observed");
        return;
    }
    let c = ctx.clone();
    run_probe(
        f,
        &ctx.client,
        ID,
        NEED,
        &format!(
            "Send prior reasoning back as {} on assistant turns and make sure the server/frontend/proxy keeps that field where the template requires it.",
            p.reasoning_history_field
        ),
        Box::pin(async move { evaluate(&c).await }),
    )
    .await;
}

struct Sender<'a> {
    api: Client,
    ctx: &'a Ctx,
    deadline: Deadline,
}

impl Sender<'_> {
    fn request(&self, tools_on: bool, ids: bool) -> Map<String, Value> {
        let cr = &self.ctx.profile.client_request;
        let mut m = cr.extra.clone();
        m.insert("stream".into(), json!(cr.stream));
        m.insert("max_tokens".into(), json!(1));
        if tools_on {
            m.insert("tools".into(), tools());
        }
        if ids || cr.return_token_ids {
            m.insert("return_token_ids".into(), json!(true));
        }
        m
    }

    /// One request; a non-terminal finish is an error, never evidence.
    async fn send(&self, messages: Value, tools_on: bool, ids: bool) -> Result<Completion, ApiError> {
        let r = self.api.chat(messages, self.request(tools_on, ids)).await?;
        self.deadline.left()?;
        if !r.terminal_ok() {
            return Err(ApiError::Protocol(format!("missing or invalid terminal finish reason ({:?})", r.finish)));
        }
        Ok(r)
    }

    /// Cap for optional evidence: 5 s or a quarter of what is left.
    fn optional_cap(&self) -> Deadline {
        Deadline::after((self.deadline.remaining_s() / 4.0).min(5.0))
    }
}

fn classify(e: ApiError) -> Ev {
    match e {
        ApiError::Timeout(_) => Ev::Incomplete("chat timed out or budget exhausted".into()),
        ApiError::Http { status, .. } if (400..500).contains(&status) => Ev::Rejected(status),
        other => Ev::Failed(other.to_string()),
    }
}

async fn evaluate(c: &Ctx) -> Result<Probe, ApiError> {
    let p = &c.profile;
    let rule = p.reasoning_history.unwrap_or_default();
    let field = p.reasoning_history_field.clone();
    let alt = if field == "reasoning_content" { "reasoning" } else { "reasoning_content" };
    let deadline = c.client.deadline.capped(p.reasoning_history_budget_s);
    let s = Sender { api: c.client.scoped(deadline), ctx: c, deadline };
    let n = nonce();
    let thought_a = format!("{THOUGHT} Reference {n}a.");
    let thought_b = format!("{THOUGHT} Reference {}b.", nonce());
    // Control: the canary's own words in another order, so its token count matches the canary's while its
    // content differs; matched growth ties count evidence to the injected text (never proof of rendering).
    let dummy = {
        let mut words: Vec<&str> = thought_a.split_whitespace().collect();
        let mut rng = crate::workload::Rng::new(&format!("dummy-{n}"));
        for i in (1..words.len()).rev() {
            words.swap(i, rng.below(i + 1));
        }
        words.join(" ")
    };
    let min_growth = (thought_a.len() as i64 + 7) / 8;

    // Optional: canary token IDs from the server's raw /tokenize, else a local tokenizer.json. The same
    // tokenizer must later find a known substring of the baseline prompt inside the chat route's IDs (parity);
    // without parity a missing canary is inconclusive, never a loss.
    let mut notes: Vec<String> = Vec::new();
    let mut local = false;
    let mut marker: Option<Vec<u64>> = match s.api.tokenize_text(&thought_a, Some(s.optional_cap())).await {
        Ok(t) => t.tokens.filter(|v| v.len() > 4).map(|v| v[2..v.len() - 2].to_vec()),
        Err(e) => {
            if e.is_timeout() && deadline.left().is_ok() {
                notes.push("optional /tokenize timed out (capped)".into());
            }
            None
        }
    };
    if marker.is_none()
        && let Some(path) = &p.tokenizer
    {
        marker = crate::tokenize::encode(&p.resolve(path), &thought_a)
            .filter(|v| v.len() > 4)
            .map(|v| v[2..v.len() - 2].to_vec());
        local = marker.is_some();
    }
    let mut parity: Option<bool> = None;

    let mut ids_supported: Option<bool> = if p.client_request.return_token_ids { Some(true) } else { None };
    let mut failed = false;
    let mut warned = false;
    let mut lines = vec![format!(
        "reasoning_history={}, client field={field}, request={}",
        if c.auto { "undeclared (no profile; the current tool loop must render)" } else { rule.as_str() },
        if p.client_request.stream { "stream" } else { "json" }
    )];
    let mut evidence_kind = "none";
    let mut rendered: Vec<&str> = Vec::new();
    let mut stop = false;
    let mut metrics = Map::new();

    for case in cases(rule) {
        if stop {
            lines.push(format!("{}: not tested (budget exhausted)", case.label));
            warned = true;
            continue;
        }
        let base_msgs = Value::Array(case.messages.clone());
        let base_c = match s.send(base_msgs.clone(), case.tools, false).await {
            Ok(r) => r,
            Err(e) => {
                let timed_out = e.is_timeout();
                let hint = if e.status() == Some(404) { ". Check --model against the listener's /models" } else { "" };
                lines.push(format!("{} baseline: {}{hint}", case.label, classify(e).describe()));
                if timed_out {
                    warned = true;
                    stop = true;
                } else {
                    failed = true;
                }
                continue;
            }
        };
        // Corroboration: the same request with return_token_ids (decided once).
        let base_ids: Option<Vec<u64>> = if p.client_request.return_token_ids {
            ids_ok(&base_c.prompt_token_ids).cloned()
        } else if ids_supported != Some(false) {
            match s.send(base_msgs.clone(), case.tools, true).await {
                Ok(r) => ids_ok(&r.prompt_token_ids).cloned(),
                Err(e) if e.is_timeout() => {
                    stop = true;
                    None
                }
                Err(_) => None,
            }
        } else {
            None
        };
        if ids_supported.is_none() {
            ids_supported = Some(base_ids.is_some());
        }
        if parity.is_none()
            && marker.is_some()
            && let Some(ids) = &base_ids
        {
            let probe_text = case.messages[0]["content"].as_str().unwrap_or("").to_string();
            let known = if local {
                p.tokenizer.as_ref().and_then(|path| crate::tokenize::encode(&p.resolve(path), &probe_text))
            } else {
                s.api.tokenize_text(&probe_text, Some(s.optional_cap())).await.ok().and_then(|t| t.tokens)
            };
            parity = Some(known.filter(|k| k.len() > 2).is_some_and(|k| contains(ids, &k[1..k.len() - 1])));
        }

        // The client's field with canary A, in the client's shape.
        let a_msgs = with_reasoning(&case.messages, &field, &thought_a);
        let a_c = s.send(a_msgs.clone(), case.tools, false).await;
        let ev = match a_c {
            Err(e) => {
                if e.is_timeout() {
                    stop = true;
                }
                classify(e)
            }
            Ok(a_c) => {
                if let Some(bi) = base_ids.clone() {
                    evidence_kind = "prompt_token_ids";
                    let a_i = if p.client_request.return_token_ids {
                        Ok(a_c.clone())
                    } else {
                        s.send(a_msgs.clone(), case.tools, true).await
                    };
                    let b_i = s.send(with_reasoning(&case.messages, &field, &thought_b), case.tools, true).await;
                    match (a_i, b_i) {
                        (Ok(a_i), Ok(b_i)) => match (ids_ok(&a_i.prompt_token_ids), ids_ok(&b_i.prompt_token_ids)) {
                            (Some(ai), Some(bbi)) => {
                                ids_evidence(&bi, ai, bbi, &base_c, &a_c, min_growth, marker.as_deref(), parity)
                            }
                            _ => Ev::Incomplete("prompt_token_ids missing on a corroboration request".into()),
                        },
                        (Err(e), _) | (_, Err(e)) => {
                            if e.is_timeout() {
                                stop = true;
                            }
                            match classify(e) {
                                Ev::Rejected(code) => {
                                    Ev::Incomplete(format!("corroboration request rejected (HTTP {code})"))
                                }
                                other => other,
                            }
                        }
                    }
                } else {
                    evidence_kind = "usage.prompt_tokens";
                    match s.send(with_reasoning(&case.messages, &field, &dummy), case.tools, false).await {
                        Ok(d_c) => count_evidence(&base_c, &a_c, &d_c, min_growth),
                        Err(e) => {
                            if e.is_timeout() {
                                stop = true;
                            }
                            Ev::Incomplete(format!("control request: {}", classify(e).describe()))
                        }
                    }
                }
            }
        };

        // The client's field decides; the alternate spelling is informational (a rejection is a WARN).
        let alt_note = if stop {
            "not tested".to_string()
        } else {
            match s.send(with_reasoning(&case.messages, alt, &thought_a), case.tools, false).await {
                Ok(r) => match (base_c.prompt_tokens(), r.prompt_tokens()) {
                    (Some(b), Some(a)) if a as i64 - b as i64 >= min_growth => {
                        format!("count growth +{}", a as i64 - b as i64)
                    }
                    (Some(b), Some(a)) if a == b => "unchanged".to_string(),
                    _ => "inconclusive".to_string(),
                },
                Err(e) => {
                    if e.is_timeout() {
                        stop = true;
                    }
                    let d = classify(e).describe();
                    warned = true;
                    format!("{d} (WARN)")
                }
            }
        };

        let expectation = match (case.required, c.auto) {
            (true, _) => "expected to render",
            (false, true) => "observed",
            (false, false) => "expected to be dropped",
        };
        match &ev {
            Ev::Renders { verified, warn, .. } => {
                rendered.push(case.label);
                if case.required {
                    warned |= !verified || warn.is_some();
                } else {
                    // Without a profile no rule is declared: retention beyond the current tool loop is observed,
                    // not a defect.
                    warned |= !c.auto;
                }
            }
            Ev::Absent(_) => failed |= case.required,
            Ev::Rejected(_) | Ev::Failed(_) => failed = true,
            Ev::Incomplete(_) => warned = true,
        }
        let retention = if !case.required && !c.auto && matches!(ev, Ev::Renders { .. }) {
            " (WARN: retained outside the declared rule)"
        } else {
            ""
        };
        lines.push(format!("{} ({expectation}): {field}={}{retention}; {alt}={alt_note}", case.label, ev.describe()));
        metrics.insert(case.label.to_string(), json!(ev.describe()));
    }
    if c.auto {
        let observed = if rendered.contains(&"plain earlier turn") {
            "all"
        } else if rendered.contains(&"tool loop before new user") {
            "tool_turns"
        } else if rendered.contains(&"tool loop") {
            "after_last_user"
        } else {
            "none rendered"
        };
        lines.push(format!(
            "observed history rule: {observed} (declare reasoning_history in a profile to gate retention)"
        ));
        metrics.insert("observed_rule".into(), json!(observed));
    }
    if marker.is_some() {
        lines.push(format!(
            "canary token check: {}",
            match parity {
                Some(true) => "tokenizer parity proven",
                Some(false) => "tokenizer parity NOT proven (a missing canary is inconclusive)",
                None => "parity not evaluated",
            }
        ));
    }
    lines.extend(notes);
    metrics.insert("evidence".into(), json!(evidence_kind));
    let status = if failed {
        Status::Fail
    } else if warned {
        Status::Warn
    } else {
        Status::Pass
    };
    Ok(Probe::new(status, lines.join("\n"), Value::Object(metrics)))
}

#[allow(clippy::too_many_arguments)]
fn ids_evidence(
    base: &[u64],
    a: &[u64],
    b: &[u64],
    base_c: &Completion,
    a_c: &Completion,
    min_growth: i64,
    marker: Option<&[u64]>,
    parity: Option<bool>,
) -> Ev {
    let growth = a.len() as i64 - base.len() as i64;
    if a == base {
        return Ev::Absent("prompt_token_ids unchanged".into());
    }
    if growth <= 0 {
        return Ev::Absent(format!("no prompt growth ({growth:+} tokens)"));
    }
    if growth < min_growth {
        return Ev::Incomplete(format!("inconclusive ({growth:+} tokens, need +{min_growth})"));
    }
    if a == b {
        return Ev::Absent(format!(
            "two different canary thoughts render identically ({growth:+} tokens): the content does not reach the prompt"
        ));
    }
    let mut detail = format!("renders ({growth:+} tokens, canary-dependent prompt IDs");
    let mut warn = None;
    match marker {
        Some(m) if contains(a, m) && !contains(base, m) => detail.push_str(", canary tokens matched"),
        Some(_) if parity == Some(true) => {
            return Ev::Absent(format!(
                "canary tokens missing from the added text ({growth:+} tokens) with tokenizer parity proven"
            ));
        }
        Some(_) => detail.push_str(", canary tokens not found; tokenizer parity unproven"),
        None => {}
    }
    // The client-shaped request (no IDs flag) must show the same growth in its own usage.
    match (base_c.prompt_tokens(), a_c.prompt_tokens()) {
        (Some(pb), Some(pa)) => {
            let dc = pa as i64 - pb as i64;
            if dc == 0 {
                return Ev::Absent(format!(
                    "the client-shaped request shows no prompt growth while the corroboration request grows {growth:+}"
                ));
            }
            if (dc - growth).abs() > 2 {
                warn = Some(format!("client-shaped usage growth {dc:+} disagrees with prompt IDs growth {growth:+}"));
            }
        }
        // The client's own request carried the IDs: nothing left to corroborate.
        _ if a_c.prompt_token_ids.is_some() => {}
        _ => {
            warn = Some(
                "the client-shaped request reports no usage: rendering is proven on the corroboration request only"
                    .into(),
            )
        }
    }
    detail.push(')');
    Ev::Renders { verified: true, detail, warn }
}

fn count_evidence(base: &Completion, a: &Completion, d: &Completion, min_growth: i64) -> Ev {
    let (Some(pb), Some(pa), Some(pd)) = (base.prompt_tokens(), a.prompt_tokens(), d.prompt_tokens()) else {
        return Ev::Incomplete("no comparable prompt evidence (no prompt_token_ids, no usage)".into());
    };
    let (da, dd) = (pa as i64 - pb as i64, pd as i64 - pb as i64);
    if da == 0 {
        return Ev::Absent("usage.prompt_tokens unchanged".into());
    }
    if da < 0 {
        return Ev::Absent(format!("no prompt growth ({da:+} tokens)"));
    }
    if da < min_growth {
        return Ev::Incomplete(format!("inconclusive ({da:+} tokens, need +{min_growth})"));
    }
    if (da - dd).abs() > 2.max(da / 10) {
        return Ev::Incomplete(format!("count growth {da:+} does not match the same-length control {dd:+}"));
    }
    Ev::Renders {
        verified: false,
        detail: format!(
            "count growth only ({da:+} tokens, same-length control {dd:+}); content unverified without prompt token IDs"
        ),
        warn: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::Usage;

    fn with_prompt(n: u64) -> Completion {
        Completion { usage: Some(Usage { prompt_tokens: Some(n), ..Default::default() }), ..Default::default() }
    }

    #[test]
    fn ids_rules() {
        let base: Vec<u64> = (0..10).collect();
        let mut a = base.clone();
        a.splice(5..5, 100..200);
        let mut b = base.clone();
        b.splice(5..5, 300..400);
        let (bc, ac) = (with_prompt(10), with_prompt(110));
        assert!(matches!(
            ids_evidence(&base, &a, &b, &bc, &ac, 50, None, None),
            Ev::Renders { verified: true, warn: None, .. }
        ));
        // same content for two canaries: a placeholder, not the reasoning
        assert!(matches!(ids_evidence(&base, &a, &a, &bc, &ac, 50, None, None), Ev::Absent(_)));
        // the client-shaped request does not grow
        assert!(matches!(ids_evidence(&base, &a, &b, &bc, &with_prompt(10), 50, None, None), Ev::Absent(_)));
        // missing canary with parity proven is loss; without parity it is not
        let marker: Vec<u64> = vec![900, 901, 902];
        assert!(matches!(ids_evidence(&base, &a, &b, &bc, &ac, 50, Some(&marker), Some(true)), Ev::Absent(_)));
        assert!(matches!(
            ids_evidence(&base, &a, &b, &bc, &ac, 50, Some(&marker), Some(false)),
            Ev::Renders { verified: true, .. }
        ));
    }

    #[test]
    fn counts_never_verify() {
        let ev = count_evidence(&with_prompt(10), &with_prompt(110), &with_prompt(109), 50);
        assert!(matches!(ev, Ev::Renders { verified: false, .. }));
        assert!(matches!(count_evidence(&with_prompt(10), &with_prompt(10), &with_prompt(10), 50), Ev::Absent(_)));
        assert!(matches!(count_evidence(&with_prompt(10), &with_prompt(110), &with_prompt(30), 50), Ev::Incomplete(_)));
    }
}
