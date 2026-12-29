//! Closed-loop load and the statistics of one cell. A fixed list of requests is drained by a fixed number of slots,
//! each sending its next request as soon as the previous one ends, so the server sees exactly that concurrency.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::receipt::{Cell, CellKind};
use super::{EARLY_STOP_FIX, patient, qualify_request};
use crate::check::Ctx;
use crate::http::{ApiResult, Completion, SendOpts, now_s, round3};
use crate::stats::{median, percentile};

/// Adaptive request-level early stop for closed-loop floor cells: once at least `min_samples` clean terminal requests
/// have finished with zero errors and `RSE(decode_tok_s) <= target_rse`, stop dispatching remaining queued jobs while
/// letting in-flight requests drain naturally.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AdaptiveStop {
    pub target_rse: f64,
    pub min_samples: usize,
}

/// Summary recorded on [`Run`] when [`AdaptiveStop`] trimmed the remaining queue.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AdaptiveStopInfo {
    pub configured: usize,
    pub completed_at_stop: usize,
    pub achieved_rse: f64,
    pub target_rse: f64,
}

pub(crate) struct Run {
    /// Requests the cell meant to complete, including every background request that was sent.
    pub planned: usize,
    /// `max_tokens` of every request in the cell.
    pub max_tokens: u64,
    pub done: Vec<Completion>,
    /// Where the background stream's completions start in `done`.
    pub background_from: usize,
    /// Why requests failed, ended early or were never sent.
    pub failures: Vec<String>,
    pub wall_s: f64,
    /// Populated when adaptive `--target-rse` stopped dispatching remaining jobs early.
    pub adaptive_stop: Option<AdaptiveStopInfo>,
}

impl Run {
    /// A cell whose requests could not be sent at all: every one of them is an error.
    pub fn unsent(planned: usize, max_tokens: u64, why: String) -> Run {
        Run {
            planned,
            max_tokens,
            done: Vec::new(),
            background_from: 0,
            failures: vec![why; planned],
            wall_s: 0.0,
            adaptive_stop: None,
        }
    }
}

/// Sends `jobs` from `slots` closed-loop workers. With `background`, one more slot resends that request until the
/// jobs are done; its request in flight at that moment is closed and left out (a deliberate stop, not an error),
/// unless the stream finished none: then the cell holds no request of it, and that one counts as an error.
/// Wall time runs from the first submission to the last job's end.
pub(crate) async fn closed_loop(
    ctx: &Ctx,
    slots: usize,
    jobs: Vec<Value>,
    max_tokens: u64,
    background: Option<Value>,
) -> Run {
    closed_loop_with_extra(ctx, slots, jobs, max_tokens, None, background, None).await
}

struct LoopState {
    queue: VecDeque<Value>,
    dispatched: usize,
    rates: Vec<f64>,
    had_error: bool,
    stopped: Option<AdaptiveStopInfo>,
}

pub(crate) async fn closed_loop_with_extra(
    ctx: &Ctx,
    slots: usize,
    jobs: Vec<Value>,
    max_tokens: u64,
    extra_override: Option<&Map<String, Value>>,
    background: Option<Value>,
    adaptive: Option<AdaptiveStop>,
) -> Run {
    let configured = jobs.len();
    let state = Arc::new(Mutex::new(LoopState {
        queue: VecDeque::from(jobs),
        dispatched: 0,
        rates: Vec::new(),
        had_error: false,
        stopped: None,
    }));
    let mut extra = qualify_request(ctx, max_tokens);
    if let Some(ov) = extra_override {
        for (k, v) in ov {
            extra.insert(k.clone(), v.clone());
        }
    }
    let stop = CancellationToken::new();
    let has_background = background.is_some();
    let bg_finished_one = Arc::new(AtomicBool::new(false));
    let start = now_s();
    let bg =
        background.map(|m| tokio::spawn(resend(ctx.clone(), m, extra.clone(), stop.clone(), bg_finished_one.clone())));
    let workers: Vec<_> = (0..slots)
        .map(|_| {
            let (ctx, state, extra, bg_finished_one) =
                (ctx.clone(), state.clone(), extra.clone(), bg_finished_one.clone());
            tokio::spawn(async move {
                let mut out = Vec::new();
                while ctx.client.deadline.left().is_ok() {
                    let next = state.lock().ok().and_then(|mut s| {
                        if s.stopped.is_some() {
                            return None;
                        }
                        let m = s.queue.pop_front()?;
                        s.dispatched += 1;
                        Some(m)
                    });
                    let Some(m) = next else { break };
                    let res = ctx.client.chat_opts(m, extra.clone(), patient(&ctx)).await;
                    if let Some(cfg) = adaptive
                        && let Ok(mut s) = state.lock()
                    {
                        match &res {
                            Ok(c) if c.terminal_ok() && unmeasured(c, false).is_none() => {
                                if let Some(st) = stream(c) {
                                    s.rates.push(st.rate);
                                } else {
                                    s.had_error = true;
                                }
                            }
                            _ => {
                                s.had_error = true;
                            }
                        }
                        let bg_ready = !has_background || bg_finished_one.load(Ordering::Relaxed);
                        if !s.had_error
                            && bg_ready
                            && s.stopped.is_none()
                            && !s.queue.is_empty()
                            && let Some(got) = crate::stats::rse_met(&s.rates, cfg.target_rse, cfg.min_samples)
                        {
                            s.stopped = Some(AdaptiveStopInfo {
                                configured,
                                completed_at_stop: s.rates.len(),
                                achieved_rse: got,
                                target_rse: cfg.target_rse,
                            });
                            s.queue.clear();
                        }
                    }
                    out.push(res);
                }
                out
            })
        })
        .collect();
    let mut done = Vec::new();
    let mut failures = Vec::new();
    for w in workers {
        match w.await {
            Ok(rs) => keep(rs, &mut done, &mut failures),
            Err(e) => failures.push(format!("worker task failed ({e})")),
        }
    }
    let wall_s = now_s() - start;
    stop.cancel();
    let (dispatched, unsent, adaptive_stop) =
        state.lock().map(|s| (s.dispatched, s.queue.len(), s.stopped)).unwrap_or((configured, 0, None));
    let mut planned = if adaptive_stop.is_some() { dispatched } else { configured };
    let background_from = done.len();
    if let Some(bg) = bg {
        match bg.await {
            Ok((rs, closed)) => {
                planned += rs.len();
                let finished = rs.iter().any(|r| r.as_ref().is_ok_and(Completion::terminal_ok));
                if !finished && (closed || rs.is_empty()) {
                    planned += 1;
                    failures.push("the background (long) stream finished no request inside the cell".into());
                }
                keep(rs, &mut done, &mut failures);
            }
            Err(e) => {
                planned += 1;
                failures.push(format!("background stream task failed ({e})"));
            }
        }
    }
    if unsent > 0 {
        failures.push(format!("{unsent} not sent: time budget exhausted"));
    }
    Run { planned, max_tokens, done, background_from, failures, wall_s, adaptive_stop }
}

pub(crate) fn keep(rs: Vec<ApiResult<Completion>>, done: &mut Vec<Completion>, failures: &mut Vec<String>) {
    for r in rs {
        match r {
            Ok(c) => {
                if !c.terminal_ok() {
                    failures.push(format!("ended without a terminal finish ({:?})", c.finish));
                }
                done.push(c);
            }
            Err(e) => failures.push(e.to_string()),
        }
    }
}

/// The resent request's results, and whether one was closed in flight when `stop` fired.
async fn resend(
    ctx: Ctx,
    messages: Value,
    extra: Map<String, Value>,
    stop: CancellationToken,
    finished_one: Arc<AtomicBool>,
) -> (Vec<ApiResult<Completion>>, bool) {
    let opts = SendOpts { stop: Some(stop.clone()), ..patient(&ctx) };
    let mut out = Vec::new();
    while !stop.is_cancelled() && ctx.client.deadline.left().is_ok() {
        match ctx.client.chat_opts(messages.clone(), extra.clone(), opts.clone()).await {
            Ok(c) if c.cancelled => return (out, true),
            Ok(c) => {
                let ok = c.terminal_ok();
                if ok {
                    finished_one.store(true, Ordering::Relaxed);
                }
                out.push(Ok(c));
                if !ok {
                    break;
                }
            }
            // One failure is enough to mark the cell; resending a request that fails at once would only spin.
            Err(e) => {
                out.push(Err(e));
                break;
            }
        }
    }
    (out, false)
}

/// Why a terminal completion is not measured: every number of a cell needs usage and an output frame, so a request
/// without them is an error of its cell rather than a silent gap in its statistics.
pub(crate) fn unmeasured(c: &Completion, prefill: bool) -> Option<&'static str> {
    if c.gen_tokens().is_none() {
        Some("no usage.completion_tokens (stream usage dropped?)")
    } else if c.step_times.is_empty() && !(prefill && c.finish_time.is_some()) {
        Some("no output frame")
    } else if prefill && c.prompt_tokens().is_none() {
        Some("no usage.prompt_tokens")
    } else {
        None
    }
}

/// Time to the first output frame of any kind, empty text included.
fn first_frame_s(c: &Completion) -> Option<f64> {
    c.step_times.first().map(|t| t - c.t_submit)
}

/// A one-token prefill request whose token produced no frame (a parser that swallows an opener) is timed to the
/// frame that carried its finish reason: the prompt was prefilled by then.
pub(crate) fn prefill_s(c: &Completion) -> Option<f64> {
    first_frame_s(c).or(c.finish_time.map(|t| t - c.t_submit))
}

/// One measured request's decode: (n − 1) / (t_last − t_first) over its first and last output frames.
pub(crate) struct Stream {
    pub rate: f64,
    pub t0: f64,
    pub t1: f64,
}

pub(crate) fn stream(c: &Completion) -> Option<Stream> {
    let (&t0, &t1) = (c.step_times.first()?, c.step_times.last()?);
    let n = c.gen_tokens()?;
    (n > 1 && t1 > t0).then(|| Stream { rate: (n - 1) as f64 / (t1 - t0), t0, t1 })
}

/// Decode aggregate: the sum of the per-stream decode rates of the streams decoding at each instant, averaged over
/// the instants when at least `concurrency` streams decoded together (each stream decodes from its first to its last
/// output frame). Prefill, queueing and the ramps with fewer streams are left out; None when that never happened.
pub(crate) fn decode_aggregate(streams: &[Stream], concurrency: u32) -> Option<f64> {
    let mut edges: Vec<(f64, i64, f64)> =
        streams.iter().flat_map(|s| [(s.t0, 1, s.rate), (s.t1, -1, -s.rate)]).collect();
    edges.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut decoding, mut sum, mut prev) = (0i64, 0.0, 0.0);
    let (mut area, mut span) = (0.0, 0.0);
    for (t, dn, dr) in edges {
        if decoding >= i64::from(concurrency) {
            area += sum * (t - prev);
            span += t - prev;
        }
        (decoding, sum, prev) = (decoding + dn, sum + dr, t);
    }
    (span > 0.0).then_some(area / span)
}

/// The cell's statistics over its measured requests; everything else planned is an error, noted with its causes.
pub(crate) fn finish(id: &str, kind: CellKind, concurrency: u32, run: &Run, notes: &mut Vec<String>) -> Cell {
    let prefill = kind == CellKind::Prefill;
    let mut failures = run.failures.clone();
    let mut ok: Vec<&Completion> = Vec::new();
    for c in run.done.iter().filter(|c| c.terminal_ok()) {
        match unmeasured(c, prefill) {
            Some(why) => failures.push(why.into()),
            None => ok.push(c),
        }
    }
    let errors = run.planned.saturating_sub(ok.len());
    if errors > 0 {
        notes.push(format!(
            "{id}: {errors} of {} request(s) failed or could not be measured: {}",
            run.planned,
            causes(&failures)
        ));
    }
    let generated: Vec<f64> = ok.iter().filter_map(|c| c.gen_tokens()).map(|n| n as f64).collect();
    let early = generated.iter().filter(|n| **n < run.max_tokens as f64).count();
    if early > 0 {
        notes.push(format!(
            "{id}: {early} of {} measured request(s) stopped before max_tokens {} (generated p50 {}), so their rates \
             cover less work than asked. {EARLY_STOP_FIX}",
            ok.len(),
            run.max_tokens,
            median(&generated).unwrap_or(0.0)
        ));
    }
    let ttft: Vec<f64> = ok.iter().filter_map(|c| if prefill { prefill_s(c) } else { first_frame_s(c) }).collect();
    let ttfa: Vec<f64> = ok.iter().filter_map(|c| c.ttfa_s).collect();
    let thinking_truncated = ok.iter().filter(|c| c.thinking_truncated()).count() as u32;
    let prompt: Vec<f64> = ok.iter().filter_map(|c| c.prompt_tokens()).map(|p| p as f64).collect();
    let mut cell = Cell {
        id: id.into(),
        kind,
        concurrency,
        requests: ok.len() as u32,
        errors: errors as u32,
        wall_s: round3(run.wall_s),
        max_tokens: Some(run.max_tokens),
        gen_tokens_p50: median(&generated),
        early_stops: early as u32,
        prompt_tokens_p50: median(&prompt),
        target_tokens: None,
        long_prompt_tokens: None,
        long_decode_tok_s_p50: None,
        cached_tokens_p50: None,
        decode_tok_s_p50: None,
        decode_tok_s_p10: None,
        thinking_decode_tok_s_p50: None,
        thinking_decode_tok_s_p10: None,
        decode_aggregate_tok_s: None,
        burst_tok_s: None,
        ttft_s_p50: median(&ttft).map(round3),
        ttft_s_p99: percentile(&ttft, 0.99).map(round3),
        ttfa_s_p50: median(&ttfa).map(round3),
        ttfa_samples: ttfa.len() as u32,
        thinking_truncated,
        decode_tok_s_samples: Vec::new(),
        step_ms_p50: None,
        tokens_per_step: None,
        prefill_tok_s: None,
        pressure: None,
    };
    if prefill {
        // A one-token answer has no decode phase: only the input side of this cell means anything.
        let rates: Vec<f64> =
            ok.iter().filter_map(|c| Some(c.prompt_tokens()? as f64 / prefill_s(c).filter(|t| *t > 0.0)?)).collect();
        cell.prefill_tok_s = median(&rates).map(round3);
        return cell;
    }
    let streams: Vec<Stream> = ok.iter().filter_map(|c| stream(c)).collect();
    let rates: Vec<f64> = streams.iter().map(|s| s.rate).collect();
    let thinking_rates: Vec<f64> = ok.iter().filter_map(|c| c.thinking_decode_tok_s()).collect();
    let gaps: Vec<f64> = ok.iter().flat_map(|c| c.step_times.windows(2).map(|w| (w[1] - w[0]) * 1000.0)).collect();
    let total: f64 = generated.iter().sum();
    let frames: usize = ok.iter().map(|c| c.step_times.len()).sum();
    let aggregate = decode_aggregate(&streams, concurrency);
    if aggregate.is_none() && !ok.is_empty() {
        notes.push(format!("{id}: {concurrency} streams never decoded at the same time, so no decode aggregate"));
    }
    cell.decode_tok_s_p50 = median(&rates).map(round3);
    cell.decode_tok_s_p10 = percentile(&rates, 0.10).map(round3);
    cell.thinking_decode_tok_s_p50 = median(&thinking_rates).map(round3);
    cell.thinking_decode_tok_s_p10 = percentile(&thinking_rates, 0.10).map(round3);
    cell.decode_tok_s_samples = rates.iter().map(|r| (r * 10.0).round() / 10.0).collect();
    cell.decode_aggregate_tok_s = aggregate.map(round3);
    cell.burst_tok_s = (!ok.is_empty() && run.wall_s > 0.0).then(|| round3(total / run.wall_s));
    cell.step_ms_p50 = median(&gaps).map(round3);
    cell.tokens_per_step = (frames > 0).then(|| round3(total / frames as f64));
    cell
}

/// Notes requests whose own usage says the prefix cache did not serve them (`cached_tokens` under 90 % of the
/// prompt): they paid a cold prefill inside the cell. A server that reports no cached tokens leaves the cell's cache
/// service unverified, which is noted too.
pub(crate) fn note_cache_misses(id: &str, what: &str, rs: &[Completion], notes: &mut Vec<String>) {
    let finished: Vec<&Completion> = rs.iter().filter(|c| c.terminal_ok()).collect();
    let reported = finished.iter().filter(|c| c.cached_tokens().is_some() && c.prompt_tokens().is_some()).count();
    if reported == 0 && !finished.is_empty() {
        notes.push(format!("{id}: no cached_tokens reported; cache service unverified"));
    }
    let missed = finished.iter().filter(|c| cache_missed(c)).count();
    if missed > 0 {
        notes.push(format!(
            "{id}: {missed} of {} {what} reported under 90 % of the prompt as cached tokens: the prefix cache did not \
             serve them, so they prefilled it again inside the cell",
            reported
        ));
    }
}

/// The request's own usage says the prefix cache served under 90 % of its prompt. A server that reports no cached
/// tokens gives no evidence either way.
pub(crate) fn cache_missed(c: &Completion) -> bool {
    c.cached_tokens().zip(c.prompt_tokens()).is_some_and(|(cached, prompt)| (cached as f64) < 0.9 * prompt as f64)
}

/// [`cache_missed`] by more than `page` tokens: a prefix cache that keeps whole pages leaves up to one page of a warmed
/// prompt uncached.
pub(crate) fn cache_missed_past(c: &Completion, page: u64) -> bool {
    cache_missed(c)
        && c.cached_tokens().zip(c.prompt_tokens()).is_some_and(|(cached, prompt)| prompt.saturating_sub(cached) > page)
}

/// A failed cache warm-up is one of the cell's errors: its timed requests then paid the cold prefill themselves.
pub(crate) fn count_warmup(cell: &mut Cell, warm: ApiResult<Completion>, notes: &mut Vec<String>) {
    let why = match warm {
        Ok(c) if c.terminal_ok() => return,
        Ok(c) => format!("ended without a terminal finish ({:?})", c.finish),
        Err(e) => e.to_string(),
    };
    cell.errors += 1;
    notes.push(format!("{}: cache warm-up failed ({why}); timed requests, if any, started cold", cell.id));
}

/// Distinct causes with their counts, in first-seen order, at most three.
pub(crate) fn causes(failures: &[String]) -> String {
    let mut seen: Vec<(&str, usize)> = Vec::new();
    for f in failures {
        match seen.iter_mut().find(|(s, _)| *s == f.as_str()) {
            Some((_, n)) => *n += 1,
            None => seen.push((f, 1)),
        }
    }
    if seen.is_empty() {
        return "no cause recorded".into();
    }
    let more = seen.len().saturating_sub(3);
    let mut out: Vec<String> = seen.iter().take(3).map(|(s, n)| format!("{s} (x{n})")).collect();
    if more > 0 {
        out.push(format!("{more} more cause(s)"));
    }
    out.join("; ")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A terminal request submitted at `submit` whose output frames arrived at `steps` (seconds).
    fn done(submit: f64, tokens: u64, steps: &[f64]) -> Completion {
        Completion {
            finish: Some("length".into()),
            done: true,
            usage: Some(crate::http::Usage {
                prompt_tokens: Some(100),
                completion_tokens: Some(tokens),
                ..Default::default()
            }),
            t_submit: submit,
            frame_times: steps.to_vec(),
            step_times: steps.to_vec(),
            ..Default::default()
        }
    }

    fn run(max_tokens: u64, done: Vec<Completion>, failures: &[&str], wall_s: f64) -> Run {
        let planned = done.len() + failures.len();
        let failures = failures.iter().map(|f| f.to_string()).collect();
        Run { planned, max_tokens, done, background_from: 0, failures, wall_s, adaptive_stop: None }
    }

    #[test]
    fn decode_aggregate_sums_concurrent_rates_and_burst_is_tokens_over_wall() {
        // Per-stream rates 10, 20 and 30 tok/s; A and B decode together over [0, 1], A and C over [1, 2].
        let (a, b, c) = (done(-0.5, 21, &[0.0, 2.0]), done(-0.5, 21, &[0.0, 1.0]), done(0.5, 31, &[1.0, 2.0]));
        let mut notes = Vec::new();
        let cell = finish("floor@c2", CellKind::Floor, 2, &run(64, vec![a, b, c], &["HTTP 500"], 2.5), &mut notes);
        assert_eq!((cell.requests, cell.errors), (3, 1));
        assert_eq!(cell.decode_tok_s_p50, Some(20.0));
        // (10 + 20) over the first second, (10 + 30) over the next: 35, not 73 tokens over 2.5 s (29.2) and not
        // the median rate times two streams (40).
        assert_eq!(cell.decode_aggregate_tok_s, Some(35.0));
        assert_eq!(cell.burst_tok_s, Some(29.2));
        assert_eq!((cell.tokens_per_step, cell.step_ms_p50, cell.ttft_s_p50), (Some(12.167), Some(1000.0), Some(0.5)));
        assert!(notes[0].contains("1 of 4") && notes[0].contains("HTTP 500 (x1)"), "{notes:?}");
        // One stream alone never reaches two at once: no decode aggregate, and a note says why.
        let mut notes = Vec::new();
        let alone =
            finish("floor@c2", CellKind::Floor, 2, &run(21, vec![done(0.0, 21, &[0.5, 1.5])], &[], 2.0), &mut notes);
        assert_eq!((alone.decode_tok_s_p50, alone.decode_aggregate_tok_s), (Some(20.0), None));
        assert!(notes.iter().any(|n| n.contains("never decoded at the same time")), "{notes:?}");
    }

    #[test]
    fn a_request_without_usage_or_output_is_an_error_not_a_measurement() {
        let mut no_usage = done(0.0, 5, &[0.1, 0.5]);
        no_usage.usage = None;
        let no_frame = done(0.0, 5, &[]);
        let mut notes = Vec::new();
        let c = finish(
            "x",
            CellKind::Floor,
            1,
            &run(5, vec![done(0.0, 5, &[0.1, 0.5]), no_usage, no_frame], &[], 1.0),
            &mut notes,
        );
        assert_eq!((c.requests, c.errors, c.burst_tok_s, c.tokens_per_step), (1, 2, Some(5.0), Some(2.5)));
        assert!(notes[0].contains("no usage.completion_tokens") && notes[0].contains("no output frame"), "{notes:?}");
        // A prefill request is timed only with its prompt size.
        let mut no_prompt = done(0.0, 1, &[0.5]);
        no_prompt.usage.as_mut().unwrap().prompt_tokens = None;
        let c = finish("prefill", CellKind::Prefill, 1, &run(1, vec![no_prompt], &[], 1.0), &mut Vec::new());
        assert_eq!((c.requests, c.errors, c.prefill_tok_s), (0, 1, None));
    }

    #[test]
    fn answers_shorter_than_asked_are_early_stops() {
        let mut notes = Vec::new();
        let r = run(24, vec![done(0.0, 24, &[0.1, 0.4]), done(0.0, 12, &[0.1, 0.2])], &[], 1.0);
        let c = finish("ceiling@c1", CellKind::Ceiling, 1, &r, &mut notes);
        assert_eq!((c.requests, c.errors, c.early_stops), (2, 0, 1));
        assert_eq!((c.max_tokens, c.gen_tokens_p50), (Some(24), Some(18.0)));
        assert!(
            notes.iter().any(|n| n.contains("1 of 2 measured request(s) stopped before max_tokens 24")),
            "{notes:?}"
        );
    }

    #[test]
    fn prefill_is_timed_to_the_first_frame_of_any_kind() {
        // A first token with no text: no text frame and no ttft_s, but an output frame 0.5 s after submission.
        let mut c = done(1.0, 1, &[1.5]);
        c.frame_times.clear();
        let cell = finish("prefill", CellKind::Prefill, 1, &run(1, vec![c], &[], 0.6), &mut Vec::new());
        assert_eq!((cell.requests, cell.prefill_tok_s, cell.ttft_s_p50), (1, Some(200.0), Some(0.5)));
        assert_eq!((cell.decode_aggregate_tok_s, cell.burst_tok_s, cell.tokens_per_step), (None, None, None));
    }

    #[test]
    fn causes_are_counted_and_capped() {
        let f: Vec<String> = ["a", "b", "a", "c", "d"].iter().map(|s| s.to_string()).collect();
        assert_eq!(causes(&f), "a (x2); b (x1); c (x1); 1 more cause(s)");
    }
}
