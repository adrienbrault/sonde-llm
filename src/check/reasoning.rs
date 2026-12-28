//! N05–N07: every client effort reaches the template, budgets leave useful visible output, and reasoning stays
//! in its own field.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};

use super::quality::user;
use super::{Ctx, Probe, row, run_probe};
use crate::http::Completion;
use crate::schema::{EffortTransport, Findings, Status};
use crate::text::{chained_repeat, separated};

/// Efforts that render identically by design (aliases) form one class.
pub fn alias_classes(levels: &[String], aliases: &[Vec<String>]) -> Vec<BTreeSet<String>> {
    let mut classes: Vec<BTreeSet<String>> = levels.iter().map(|l| BTreeSet::from([l.clone()])).collect();
    for pair in aliases {
        let (joined, rest): (Vec<_>, Vec<_>) = classes.into_iter().partition(|c| pair.iter().any(|p| c.contains(p)));
        classes = rest;
        if !joined.is_empty() {
            classes.push(joined.into_iter().flatten().collect());
        }
    }
    classes
}

/// No two efforts of different classes render alike (an alias pair may or may not).
pub fn distinct_by_class(values: &BTreeMap<String, String>, classes: &[BTreeSet<String>]) -> bool {
    let mut rendered: Vec<BTreeSet<&String>> = Vec::new();
    for c in classes {
        let mut set = BTreeSet::new();
        for x in c {
            match values.get(x) {
                Some(v) => {
                    set.insert(v);
                }
                None => return false,
            }
        }
        rendered.push(set);
    }
    for i in 0..rendered.len() {
        for j in i + 1..rendered.len() {
            if !rendered[i].is_disjoint(&rendered[j]) {
                return false;
            }
        }
    }
    true
}

/// What breaks [`distinct_by_class`]: the efforts with no value, and each group of efforts from different classes
/// that share one value (in class order).
pub fn collisions(values: &BTreeMap<String, String>, classes: &[BTreeSet<String>]) -> (Vec<String>, Vec<Vec<String>>) {
    let mut missing = Vec::new();
    let mut by_value: BTreeMap<&String, Vec<(usize, &String)>> = BTreeMap::new();
    for (i, c) in classes.iter().enumerate() {
        for x in c {
            match values.get(x) {
                Some(v) => by_value.entry(v).or_default().push((i, x)),
                None => missing.push(x.clone()),
            }
        }
    }
    let mut alike: Vec<Vec<String>> = by_value
        .into_values()
        .filter(|g| g.iter().any(|(i, _)| *i != g[0].0))
        .map(|g| g.into_iter().map(|(_, x)| x.clone()).collect())
        .collect();
    alike.sort_by_key(|g| classes.iter().position(|c| c.contains(&g[0])));
    (missing, alike)
}

pub async fn run_efforts(ctx: &Ctx, f: &mut Findings) {
    let levels = ctx.profile.efforts.clone();
    if levels.is_empty() {
        let status = if ctx.auto { Status::Skip } else { Status::Fail };
        f.add(
            "effort-and-reasoning",
            "N05,N07",
            status,
            "no effort levels declared: supply a profile (efforts) or a client config",
        )
        .fix("Declare the client's reasoning efforts to qualify effort forwarding.");
        return;
    }
    let c = ctx.clone();
    let fut = Box::pin(async move {
        let p = &c.profile;
        // A plain task: an odd instruction makes reasoning models quote it while deliberating, which the
        // repetition rule then reads as a loop.
        let messages = user("What is 17*23? Work it out, then give the answer.");
        let kwargs_transport = p.effort_transport == EffortTransport::ChatTemplateKwargs;
        let classes = alias_classes(&levels, &p.effort_aliases);
        let (mut signatures, mut signals, mut prompt_ids) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
        let mut rows = Map::new();
        let mut tokenize_errors = Vec::new();
        // Send independent effort-level probes concurrently while preserving `levels` order for evaluation/errors.
        let level_futs = levels.iter().map(|effort| {
            let c = c.clone();
            let effort = effort.clone();
            let messages = messages.clone();
            async move {
                let p = &c.profile;
                let mut args = p.effort_request.clone();
                args.insert("reasoning_effort".into(), json!(effort));
                let mut sig: Option<String> = None;
                let mut tok_err: Option<String> = None;
                if kwargs_transport {
                    args.remove("reasoning_effort");
                    let mut kw =
                        args.get("chat_template_kwargs").and_then(Value::as_object).cloned().unwrap_or_default();
                    kw.insert("reasoning_effort".into(), json!(effort));
                    args.insert("chat_template_kwargs".into(), Value::Object(kw));
                    // /tokenize only for template kwargs: it ignores a top-level reasoning_effort.
                    match c.client.tokenize_messages(&messages, &args, None).await {
                        Ok(t) => {
                            sig = t.tokens.filter(|v| !v.is_empty()).map(|v| format!("{v:?}")).or(t.prompt);
                        }
                        Err(e) => tok_err = Some(e.to_string()),
                    }
                }
                args.insert("stream".into(), json!(true));
                args.insert("max_tokens".into(), json!(p.max_tokens().min(p.effort_max_tokens)));
                let resp = if kwargs_transport {
                    c.client.chat(messages, args).await
                } else {
                    c.client.chat_ids(messages, args).await
                };
                (effort, sig, tok_err, resp)
            }
        });
        for (effort, sig, tok_err, resp) in futures_util::future::join_all(level_futs).await {
            if let Some(sig) = sig {
                signatures.insert(effort.clone(), sig);
            }
            if let Some(err) = tok_err {
                tokenize_errors.push(err);
            }
            let r = resp?;
            c.note_reasoning(&r);
            rows.insert(effort.clone(), r.metrics());
            if let Some(n) = r.prompt_tokens() {
                signals.insert(effort.clone(), n.to_string());
            }
            if let Some(ids) = r.prompt_token_ids.as_ref().filter(|v| !v.is_empty()) {
                prompt_ids.insert(effort.clone(), format!("{ids:?}"));
            }
            if !separated(&r, true, true) || r.message.content.trim().is_empty() {
                return Ok(Probe::new(
                    Status::Fail,
                    format!("effort {effort}: separated reasoning and visible answer required"),
                    json!({"efforts": rows}),
                ));
            }
        }
        if classes.len() < 2 {
            return Ok(Probe::new(
                Status::Fail,
                "at least two non-aliased levels needed to demonstrate effort propagation",
                json!({"efforts": rows}),
            ));
        }
        let mut extra = None;
        let (evidence, values) = if kwargs_transport && signatures.len() == levels.len() {
            ("rendered token/prompt signatures".to_string(), signatures)
        } else if !kwargs_transport && prompt_ids.len() == levels.len() {
            ("chat prompt_token_ids (return_token_ids)".to_string(), prompt_ids)
        } else {
            let mut ev = "chat usage.prompt_tokens".to_string();
            if kwargs_transport {
                extra = Some(row(
                    "live",
                    "effort-fallback",
                    "N05",
                    Status::Warn,
                    "Using prompt-token counts; equal-length effort changes require /tokenize token IDs.",
                    "Expose /tokenize with token IDs or rendered prompt for stronger evidence.",
                ));
            } else {
                ev.push_str(" (fallback: no prompt_token_ids returned; equal-length renderings look alike)");
            }
            (ev, signals)
        };
        let ok = distinct_by_class(&values, &classes);
        let aliases: Vec<Vec<String>> =
            classes.iter().filter(|c| c.len() > 1).map(|c| c.iter().cloned().collect()).collect();
        let detail = if ok {
            format!(
                "Every declared effort changes {evidence} (aliases rendering alike: {})",
                if aliases.is_empty() { "none".into() } else { format!("{aliases:?}") }
            )
        } else {
            // Name what collided, so the fix (an alias or a dropped level) needs no second run.
            let (missing, alike) = collisions(&values, &classes);
            let mut parts = Vec::new();
            if !alike.is_empty() {
                parts.push(format!("efforts rendering alike: {alike:?} (declare them in effort_aliases if intended)"));
            }
            if !missing.is_empty() {
                parts.push(format!("no evidence for {missing:?}"));
            }
            format!("Not every declared effort changes {evidence}: {}", parts.join("; "))
        };
        let mut probe = Probe::ok(ok, detail, json!({"efforts": rows, "tokenize_errors": tokenize_errors}));
        if let Some(x) = extra {
            probe = probe.with(x);
        }
        Ok(probe)
    });
    run_probe(
        f,
        &ctx.client,
        "effort-and-reasoning",
        "N05,N07",
        "Forward every client effort into the template and enable the matching reasoning parser.",
        fut,
    )
    .await;
}

async fn long_answer(c: &Ctx, budget: Option<u64>) -> Result<Probe, crate::http::ApiError> {
    let p = &c.profile;
    let mut args = p.long_request.clone();
    if let Some(top) = p.efforts.last() {
        if p.effort_transport == EffortTransport::ChatTemplateKwargs {
            args.remove("reasoning_effort");
            let mut kw = args.get("chat_template_kwargs").and_then(Value::as_object).cloned().unwrap_or_default();
            kw.insert("reasoning_effort".into(), json!(top));
            args.insert("chat_template_kwargs".into(), Value::Object(kw));
        } else {
            args.insert("reasoning_effort".into(), json!(top));
        }
    }
    if let Some(b) = budget {
        args.insert(p.thinking_budget_field.clone(), json!(b));
    }
    let prompt = if budget.is_some() {
        "In private reasoning, derive multiplication from repeated addition, verify a general algorithm with several examples \
         and carry cases, and reason about its complexity. Then give a clear tutorial of at least 200 words using 17*23=391 as an example."
    } else {
        "Compute 17*23 carefully in private. Then give a clear tutorial on multiplication with at least 200 words, including the result 391."
    };
    let limit = p.long_max_tokens.max(budget.map(|b| b + 512).unwrap_or(0));
    args.insert("stream".into(), json!(true));
    args.insert("temperature".into(), json!(0.6));
    args.insert("max_tokens".into(), json!(p.max_tokens().min(limit)));
    let r: Completion = c.client.chat(user(prompt), args).await?;
    c.note_reasoning(&r);
    let text = r.message.content.clone();
    let reasoning = r.message.reasoning.clone();
    // A loop is a span chained back to back (chained_repeat), not the 4-gram-anywhere rule of short answers:
    // a tutorial that must restate "17 x 23 = 391" repeats 4-grams without looping.
    let (loops, words) = tokio::task::spawn_blocking(move || {
        let loops: Vec<String> = [("content", &text), ("reasoning", &reasoning)]
            .iter()
            .filter_map(|(label, v)| {
                chained_repeat(v)
                    .map(|(span, n)| format!("loop in {label}: {:?} x{n}", span.chars().take(80).collect::<String>()))
            })
            .collect();
        (loops, text.split_whitespace().count())
    })
    .await
    .unwrap_or_else(|_| (vec!["loop search failed".into()], 0));
    let required = c.reasoning_expected();
    let mut failed = Vec::new();
    if words < 100 {
        failed.push(format!("words {words} < 100"));
    }
    if !r.message.content.contains("391") {
        failed.push("no 391 in content".into());
    }
    if !separated(&r, required, false) {
        failed.push("separation (reasoning missing or tag in content)".into());
    }
    if !r.terminal_ok() {
        failed.push(format!("non-terminal finish {:?}", r.finish));
    }
    failed.extend(loops);
    let mut probe = Probe::ok(
        failed.is_empty(),
        format!(
            "Visible substantive answer after reasoning; no chained repetition at temperature 0.6{}",
            if failed.is_empty() { String::new() } else { format!("; failed: {}", failed.join("; ")) }
        ),
        r.metrics(),
    );
    if let Some(b) = budget {
        let consumed = r.usage.as_ref().and_then(|u| u.reasoning_tokens);
        if consumed.is_none_or(|n| n < b) {
            probe = probe.with(row(
                "live",
                "budget-boundary",
                "N06",
                Status::Warn,
                "Budget request exercised; forced end-of-thinking boundary not proven by reasoning_tokens",
                "Use a locally recorded budget-crossing request and reasoning-token details; do not infer a forced-token fix from a short thought.",
            ));
        }
    }
    Ok(probe)
}

pub async fn run_long_answers(ctx: &Ctx, f: &mut Findings) {
    run_long_visible(ctx, f).await;
    if let Some(b) = ctx.profile.thinking_budget {
        let c = ctx.clone();
        run_probe(
            f,
            &ctx.client,
            "thinking-budget",
            "N06",
            "Repair thinking budget forced-token behavior at nonzero temperature; keep room for visible output.",
            Box::pin(async move { long_answer(&c, Some(b)).await }),
        )
        .await;
    } else if ctx.profile.client.as_ref().is_some_and(|c| c.compat_true("supportsThinkingTokenBudget")) {
        f.add(
            "budget-value",
            "N06",
            Status::Warn,
            "Client supports budgets but no actual value supplied; budget path unqualified",
        )
        .fix("Set profile.thinking_budget to the value used by the client when one is configured.");
    }
}

/// `long-visible-answer` alone (`gate --only` replays it).
pub async fn run_long_visible(ctx: &Ctx, f: &mut Findings) {
    let c = ctx.clone();
    run_probe(
        f,
        &ctx.client,
        "long-visible-answer",
        "N06,N07",
        "Allocate output beyond reasoning; correct budget/parser handling; inspect length-only stops.",
        Box::pin(async move { long_answer(&c, None).await }),
    )
    .await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes() {
        let levels: Vec<String> = ["low", "high", "xhigh"].iter().map(|s| s.to_string()).collect();
        let c = alias_classes(&levels, &[vec!["high".into(), "xhigh".into()]]);
        assert_eq!(c.len(), 2);
        let mut v = BTreeMap::new();
        v.insert("low".to_string(), "a".to_string());
        v.insert("high".to_string(), "b".to_string());
        v.insert("xhigh".to_string(), "b".to_string());
        assert!(distinct_by_class(&v, &c));
        v.insert("low".to_string(), "b".to_string());
        assert!(!distinct_by_class(&v, &c));
        // The failure names what collided: one group across classes, aliases within a class not counted alone.
        let s = |x: &[&str]| x.iter().map(|y| y.to_string()).collect::<Vec<_>>();
        assert_eq!(collisions(&v, &c), (vec![], vec![s(&["low", "high", "xhigh"])]));
        v.insert("low".to_string(), "a".to_string());
        assert_eq!(collisions(&v, &c), (vec![], vec![]));
        v.remove("xhigh");
        assert_eq!(collisions(&v, &c), (s(&["xhigh"]), vec![]));
    }
}
