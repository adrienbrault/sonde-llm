//! N03–N04: streamed usage reaches the client, cached prompt tokens are reported, and a repeated prefix is
//! actually reused with a materially lower TTFT (a first hit that is not faster is timed once more: an engine may
//! compile its cached-prefill kernels on the first hit after boot). A short turn appended over a cached prefix is
//! timed the same way. N19 (profile opt-in): the cache hit gives the cold output and, when logprobs are returned,
//! the same token positions' logprobs.

use serde_json::{Value, json};

use super::quality::user;
use super::{Ctx, Probe, row, run_probe};
use crate::bench::measure::CACHE_PAGE_TOKENS;
use crate::http::Completion;
use crate::identity::{Entry, PromptResult, compare_entry};
use crate::schema::{Finding, Findings, Status};
use crate::workload::nonce;

const ID: &str = "prefix-cache";
const IDENTITY_ID: &str = "prefix-cache-identity";
const IDENTITY_FIX: &str = "Find why a cache hit restores a state other than the one the cold prefill computes; ask \
                            for token IDs in cache_request so the comparison covers every generated token.";
const APPEND_ID: &str = "prefix-append";
const APPEND_FIX: &str = "Keep prefix caching on for a growing agent history: a short new turn over a cached prefix \
                           must read it back and reach its first token faster than the cold prefill.";
/// The short new user turn `prefix-append` adds to the cached document. The mock recognises it to inject its faults.
const APPEND_TURN: &str = "In one word, name the sensor on record 3.";

pub async fn run_prefix_cache(ctx: &Ctx, f: &mut Findings) {
    let c = ctx.clone();
    let fut = Box::pin(async move {
        let p = &c.profile;
        // Unique per run, identical on the second request: never measure an earlier run's cache.
        let n = nonce();
        let doc: Vec<String> = (0..p.cache_records)
            .map(|i| format!("Record {i}, batch {n}: sensor {} read {}.", i % 17, (i as u64 * 7919) % 1000))
            .collect();
        // A short copy, not one word: the warm answer is decoded over the restored prefix, so a wrong state shows.
        let messages = user(&format!("{}\nCopy record 10 exactly as written, and nothing else.", doc.join("\n")));
        let mut kw = p.cache_request.clone();
        kw.insert("stream".into(), json!(true));
        // Room for a thinking model's thought; the copied record itself is one short line.
        kw.insert("max_tokens".into(), json!(p.max_tokens().min(1024)));
        let cold = c.client.chat(messages.clone(), kw.clone()).await?;
        let warm = c.client.chat(messages.clone(), kw.clone()).await?;
        let ratio = p.cache_ttft_ratio;
        let hit = |r: &Completion| match (r.cached_tokens(), r.prompt_tokens()) {
            (Some(cached), Some(prompt)) => cached as f64 >= 0.9 * prompt as f64,
            _ => false,
        };
        let quicker = |r: &Completion| match (cold.ttft_s, r.ttft_s) {
            (Some(a), Some(b)) => b < ratio * a,
            _ => false,
        };
        // Output, not wording, is what this probe needs: a thought cut at the cap still proves the request ran.
        let produced = |r: &Completion| {
            !r.message.content.trim().is_empty()
                || (r.finish.as_deref() == Some("length") && !r.message.reasoning.trim().is_empty())
        };
        let answered = produced(&cold) && produced(&warm);
        let reported = hit(&warm);
        // An engine's first prefix hit after boot can pay a one-time kernel compile (a Triton JIT of its cached-prefill
        // path): a proven hit that was not faster is timed once more, on a second hit, and the first one is reported.
        // Its failure stays here: the cold and warm pair already measured the cache, and N19 still reads them.
        let again =
            if reported && answered && !quicker(&warm) { Some(c.client.chat(messages, kw).await) } else { None };
        let faster = match &again {
            None => quicker(&warm),
            Some(Ok(r)) => hit(r) && produced(r) && quicker(r),
            Some(Err(_)) => false,
        };
        // Cold against warm on the strongest evidence both carry, as `identity compare` ranks and compares it.
        let same = compare_entry(&Entry::of(ID, &cold), &Entry::of(ID, &warm));
        // The logprob gap over the positions the two sends share: a restored state that is close but not exact
        // shows here while the sampled tokens still match.
        let gap = logprob_gap(&cold, &warm);
        let pages = warm.prompt_tokens().map(|t| t.div_ceil(CACHE_PAGE_TOKENS));
        let show = |v: Option<u64>| v.map_or_else(|| "?".to_string(), |v| v.to_string());
        let secs = |v: Option<f64>| v.map_or_else(|| "?".to_string(), |v| format!("{v:.3} s"));
        let mut output =
            format!("{}; prompt {} tokens ({} cache pages)", outcome(&same), show(warm.prompt_tokens()), show(pages));
        if let Some((max, at)) = gap {
            output.push_str(&format!("; max |Δ logprob| {max:.4} over {at} shared positions"));
        }
        if let Some(again) = &again {
            let second = match again {
                Ok(r) => format!(
                    "TTFT {}, cached {} of {} tokens{}",
                    secs(r.ttft_s),
                    show(r.cached_tokens()),
                    show(r.prompt_tokens()),
                    if produced(r) { "" } else { ", no output" }
                ),
                Err(e) => format!("failed ({e})"),
            };
            output.push_str(&format!(
                "; first hit TTFT {} against cold {} (a one-time compile on the engine's first prefix hit?), so the \
                 timing is a second hit's: {second}",
                secs(warm.ttft_s),
                secs(cold.ttft_s),
            ));
        }
        let detail = format!("Warm TTFT < {ratio} x cold; cached_tokens >= 0.9 x prompt_tokens; both produced output");
        let mut comparison = json!(same);
        if let Some((max, at)) = gap {
            comparison["max_abs_delta_logprob"] = json!(max);
            comparison["drift_positions"] = json!(at);
        }
        let mut metrics =
            json!({"cold": cold.metrics(), "warm": warm.metrics(), "warm_vs_cold": comparison, "prompt_pages": pages});
        if let Some(Ok(r)) = &again {
            metrics["warm_again"] = r.metrics();
        }
        // A declared drift threshold needs the row that enforces it, so it opts N19 in on its own.
        let gate = (p.cache_identity_gate || p.cache_max_drift.is_some())
            .then(|| identity_row(reported, (&cold, &warm), &same, gap, p.cache_max_drift, &output, &metrics));
        let probe = if c.auto && warm.cached_tokens().is_none() {
            Probe::new(
                Status::Warn,
                format!(
                    "{detail}: the server does not report usage.prompt_tokens_details.cached_tokens (cache unverifiable); warm faster={faster}; {output}"
                ),
                metrics,
            )
        } else {
            let mut failed = Vec::new();
            if !reported {
                failed.push("cached_tokens not reported or below 0.9 x prompt_tokens");
            }
            if !faster {
                failed.push("warm TTFT not faster");
            }
            if !answered {
                failed.push("no output");
            }
            let detail = if failed.is_empty() { detail } else { format!("{detail}; failed: {}", failed.join("; ")) };
            Probe::ok(failed.is_empty(), format!("{detail}; {output}"), metrics)
        };
        Ok(gate.into_iter().fold(probe, Probe::with))
    });
    let before = f.items.len();
    run_probe(
        f,
        &ctx.client,
        ID,
        "N03,N04",
        "Enable prefix reuse and prompt-token details; investigate warm/cold drift or rerun a noisy timing gate.",
        fut,
    )
    .await;
    // The pair never completed (timeout, HTTP error, panic): an opted-in N19 still gets its row, never an absence.
    if (ctx.profile.cache_identity_gate || ctx.profile.cache_max_drift.is_some())
        && !f.items[before..].iter().any(|r| r.id == IDENTITY_ID)
    {
        let why = f.items.get(before).map_or_else(String::new, |r| r.detail.clone());
        f.add(IDENTITY_ID, "N19", Status::Fail, format!("not proven: the cold and warm pair did not complete ({why})"))
            .fix(IDENTITY_FIX);
    }
}

/// N04: a short new turn over a cached prefix. The document is sent cold for the prefill baseline, then the same
/// document plus one short user turn; the appended turn must read the prefix back and reach its first token faster.
pub async fn run_prefix_append(ctx: &Ctx, f: &mut Findings) {
    let c = ctx.clone();
    let fut = Box::pin(async move {
        let p = &c.profile;
        let ratio = p.cache_append_ttft_ratio.unwrap_or(p.cache_ttft_ratio);
        let n = nonce();
        let doc: Vec<String> = (0..p.cache_records)
            .map(|i| format!("Record {i}, batch {n}append: sensor {} read {}.", i % 17, (i as u64 * 7919) % 1000))
            .collect();
        let mut messages = user(&format!("{}\nCopy record 10 exactly as written, and nothing else.", doc.join("\n")));
        let mut kw = p.cache_request.clone();
        kw.insert("stream".into(), json!(true));
        // Eight tokens rather than 1: reasoning parsers (e.g. Mistral `[THINK]`, Qwen `<think>`) can swallow the opener
        // token into an empty delta, leaving `ttft_s` None under `max_tokens: 1` even when the prefix hit cache.
        kw.insert("max_tokens".into(), json!(8));
        let cold = c.client.chat(messages.clone(), kw.clone()).await?;
        let reply = cold.message.content.trim();
        let assistant_turn = if reply.is_empty() { "OK." } else { reply };
        if let Some(a) = messages.as_array_mut() {
            // Alternate user -> assistant -> user so strict chat templates (Mistral/Gemma/Llama) accept the turn.
            a.push(json!({"role": "assistant", "content": assistant_turn}));
            a.push(json!({"role": "user", "content": APPEND_TURN}));
        }
        let append = c.client.chat(messages.clone(), kw.clone()).await?;
        let prefix = cold.prompt_tokens();
        let cached = append.cached_tokens();
        let appended = match (append.prompt_tokens(), prefix) {
            (Some(a), Some(p)) => Some(a.saturating_sub(p)),
            _ => None,
        };
        let hit = |r: &Completion| match (r.cached_tokens(), prefix) {
            (Some(cached), Some(prompt)) => cached as f64 >= 0.9 * prompt as f64,
            _ => false,
        };
        let quicker = |r: &Completion| match (cold.ttft_s, r.ttft_s) {
            (Some(a), Some(b)) => b < ratio * a,
            _ => false,
        };
        let proven = hit(&append);
        let timed = append.ttft_s.is_some();
        // The engine's first prefix hit after boot can pay a one-time compile, as in the pair: a proven but slower
        // append is timed once more on a second hit, and the first hit is reported.
        let again = if proven && timed && !quicker(&append) { Some(c.client.chat(messages, kw).await) } else { None };
        let faster = match &again {
            None => quicker(&append),
            Some(Ok(r)) => hit(r) && r.ttft_s.is_some() && quicker(r),
            Some(Err(_)) => false,
        };
        let show = |v: Option<u64>| v.map_or_else(|| "?".to_string(), |v| v.to_string());
        let secs = |v: Option<f64>| v.map_or_else(|| "?".to_string(), |v| format!("{v:.3} s"));
        // An unproven hit is never a TTFT ratio: the row reports the evidence it had instead.
        let ttft_ratio = if proven {
            match (cold.ttft_s, append.ttft_s) {
                (Some(a), Some(b)) if a > 0.0 => Some(b / a),
                _ => None,
            }
        } else {
            None
        };
        let mut output = format!(
            "appended turn TTFT {} against cold {} ({}); cached {} of {} prefix tokens; {} appended tokens",
            secs(append.ttft_s),
            secs(cold.ttft_s),
            ttft_ratio.map_or_else(|| "?".to_string(), |r| format!("{r:.3} x")),
            show(cached),
            show(prefix),
            show(appended)
        );
        if let Some(again) = &again {
            output.push_str(&match again {
                Ok(r) => format!(
                    "; first hit TTFT {} (a one-time compile?), so the timing is a second hit's: TTFT {}, cached {}",
                    secs(append.ttft_s),
                    secs(r.ttft_s),
                    show(r.cached_tokens())
                ),
                Err(e) => format!("; second hit failed ({e})"),
            });
        }
        let mut metrics = json!({
            "cold": cold.metrics(), "append": append.metrics(), "prefix_tokens": prefix,
            "appended_tokens": appended, "cache_append_ttft_ratio": ratio, "ttft_ratio": ttft_ratio,
        });
        if let Some(Ok(r)) = &again {
            metrics["append_again"] = r.metrics();
        }
        let probe = if cached.is_none() || prefix.is_none() {
            Probe::new(
                c.absent(),
                format!(
                    "cache hit not proven: the appended turn's cached_tokens or the prefix size is unreported (cache \
                     unverifiable); {output}"
                ),
                metrics,
            )
        } else if !proven {
            Probe::new(
                c.absent(),
                format!(
                    "cache hit not proven: the appended turn read {} of {} prefix tokens (< 0.9 x prefix); {output}",
                    show(cached),
                    show(prefix)
                ),
                metrics,
            )
        } else if !appended.is_some_and(|a| a > 0) {
            Probe::new(
                c.absent(),
                format!(
                    "the appended turn was not appended: the request grew by {} prompt tokens; {output}",
                    show(appended)
                ),
                metrics,
            )
        } else if !timed {
            Probe::new(Status::Fail, format!("no first token on the appended turn; {output}"), metrics)
        } else if faster {
            Probe::ok(
                true,
                format!("appended TTFT < {ratio} x cold; cached_tokens >= 0.9 x the prefix; {output}"),
                metrics,
            )
        } else {
            Probe::new(c.soft(), format!("appended TTFT not under {ratio} x cold on a proven hit; {output}"), metrics)
        };
        Ok(probe)
    });
    run_probe(f, &ctx.client, APPEND_ID, "N04", APPEND_FIX, fut).await;
}

/// Where the warm output first differs from the cold one, or the evidence it is identical on.
fn outcome(r: &PromptResult) -> String {
    let unit = if r.evidence == "text" { "chars" } else { "tokens" };
    match &r.divergence {
        None => format!("warm output identical to cold on {} ({} {unit})", r.evidence, r.units),
        Some(d) => {
            let mut s =
                format!("warm output differs from cold on {}: {}", r.evidence, d.describe(&r.evidence, "cold", "warm"));
            if let Some(t) = &d.text {
                s.push_str(&format!(", text from char {}: cold {:?} vs warm {:?}", t.char_index, t.base, t.cand));
            }
            s
        }
    }
}

/// The largest |Δ logprob| over the token positions two sends share, and how many they share: the token-equal
/// prefix when both carry token IDs (as N21's drift reads it), else the shorter list by position. None without
/// logprobs on both, or when the sends part at their first token.
fn logprob_gap(a: &Completion, b: &Completion) -> Option<(f64, usize)> {
    let (x, y) = (a.logprob_values()?, b.logprob_values()?);
    let shared = match (&a.token_ids, &b.token_ids) {
        (Some(i), Some(j)) => i.iter().zip(j).take_while(|(p, q)| p == q).count(),
        _ => x.len().min(y.len()),
    };
    let common = shared.min(x.len()).min(y.len());
    (common > 0).then(|| (x[..common].iter().zip(&y[..common]).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max), common))
}

/// N19: PASS only on a proven hit, two terminal completions and identical token IDs covering every generated token.
fn identity_row(
    hit: bool,
    (cold, warm): (&Completion, &Completion),
    same: &PromptResult,
    gap: Option<(f64, usize)>,
    max_drift: Option<f64>,
    output: &str,
    metrics: &Value,
) -> Finding {
    let mut failed = Vec::new();
    if !hit {
        failed.push("cache hit not proven (cached_tokens absent or below 0.9 x prompt_tokens)".to_string());
    }
    if !(cold.terminal_ok() && warm.terminal_ok()) {
        failed.push(format!("non-terminal completion (finish {:?} cold, {:?} warm)", cold.finish, warm.finish));
    }
    if same.result != "identical" {
        failed.push("the outputs differ".into());
    }
    if same.evidence != "token_ids" {
        failed.push(format!("{} evidence does not cover every generated token by ID", same.evidence));
    }
    // A declared drift threshold is enforced only on measured positions: missing logprobs is a gap of evidence.
    if let Some(max_drift) = max_drift {
        match gap {
            None => failed.push(format!(
                "no logprob values on both sends to hold to cache_max_drift {max_drift} (ask for logprobs)"
            )),
            Some((max, at)) if max > max_drift => {
                failed.push(format!("max |Δ logprob| {max:.4} over {at} positions exceeds cache_max_drift {max_drift}"))
            }
            Some(_) => {}
        }
    }
    let head = "Proven cache hit; both completions terminal; identical token IDs over every generated token";
    let why = if failed.is_empty() { String::new() } else { format!("; failed: {}", failed.join("; ")) };
    let status = Status::from_ok(failed.is_empty());
    let mut r = row("live", IDENTITY_ID, "N19", status, format!("{head}{why}; {output}"), IDENTITY_FIX);
    r.metrics = Some(metrics.clone());
    r
}

pub async fn run_stream_usage(ctx: &Ctx, f: &mut Findings) {
    let c = ctx.clone();
    let fut = Box::pin(async move {
        let mt = c.profile.max_tokens().min(1024);
        let r = c
            .client
            .chat(
                user("What is 17*23? Answer with the number only."),
                crate::http::opts(&[("stream", json!(true)), ("max_tokens", json!(mt))]),
            )
            .await?;
        let u = r.usage.clone().unwrap_or_default();
        let ok = u.prompt_tokens.is_some() && u.completion_tokens.is_some() && u.total_tokens.is_some();
        let metrics: Value = r.metrics();
        Ok(Probe::ok(
            ok && r.ttft_s.is_some() && !r.message.content.is_empty(),
            "SSE usage block and first token required",
            metrics,
        ))
    });
    run_probe(
        f,
        &ctx.client,
        "stream-usage",
        "N03",
        "Accept stream_options.include_usage and return usage before [DONE].",
        fut,
    )
    .await;
}
