//! `bench --mode sweep`: one closed loop that steps concurrency up without draining, measures each level over a
//! window until its throughput settles, and stops by itself once a level no longer pays or breaks.
//!
//! Every worker streams short floor-style requests (`sweep.max_tokens`, a fresh filler prefix each, so the prefix
//! cache cannot fake throughput) and resubmits the moment one ends. A level's window opens once each of its streams
//! produced output since the level began, plus `settle_s`. Tokens are frame timestamps × tokens per frame from usage.
//! Throughput is every token inside the window over its length: prefill, queueing and resubmission included, so it
//! is what saturates, and the stop rules and the knee read it. A stream's decode rate is its tokens after each
//! request's first frame over its decode-active time (each request's first to last output frame), both inside the
//! window; the decode aggregate is, as in the cells, the sum of the rates of the streams decoding at each instant
//! over the instants when all of the level's streams decoded together (none above a server's concurrency limit),
//! never a per-stream rate times the count. The controller
//! decides on live estimates; every number is recomputed once all requests have ended, and the stop rule is checked
//! again on the final numbers.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use super::receipt::{StopReason, Sweep, SweepLevel};
use super::runner::{Stream, causes, decode_aggregate};
use super::specbench::{self, BenchPrompt, Strata, floor_message};
use super::{
    BenchOptions, BenchRun, EARLY_STOP_FIX, hardware, now_utc, patient, prompt_set_id, prompts, qualify_request,
    receipt,
};
use crate::check::Ctx;
use crate::cliff::{self, telemetry};
use crate::http::{ApiResult, Completion, SendOpts, now_s, round3};
use crate::schema::SweepConfig;
use crate::stats::{median, percentile, rse};
use crate::workload::nonce;

/// How often the controller looks at its streams while it waits for them.
const POLL_S: f64 = 0.02;
/// Batches a window needs before its throughput can count as settled.
const MIN_BATCHES: usize = 3;

/// How a request ended.
#[derive(Debug, Clone, PartialEq)]
enum Outcome {
    /// A terminal finish with usage and output; `early` when it stopped before `max_tokens`.
    Done {
        early: bool,
    },
    /// Closed by the sweep itself (the end, or a retiring stream that overstayed): a deliberate stop.
    Cancelled,
    Failed(String),
}

/// One request as the sweep saw it.
#[derive(Debug, Clone)]
struct Req {
    worker: usize,
    t_submit: f64,
    /// Output steps as they arrived (the completion's own list once it ended).
    steps: Vec<f64>,
    /// `usage.completion_tokens` of a request that finished with usage.
    tokens: Option<u64>,
    end: Option<(f64, Outcome)>,
}

impl Req {
    /// Exact tokens per frame, from usage.
    fn tokens_per_frame(&self) -> Option<f64> {
        self.tokens.filter(|_| !self.steps.is_empty()).map(|n| n as f64 / self.steps.len() as f64)
    }

    fn frames_in(&self, s0: f64, s1: f64) -> usize {
        self.steps.partition_point(|t| *t < s1) - self.steps.partition_point(|t| *t < s0)
    }

    /// Frames inside [s0, s1) that decoded: every one after the request's first, which ends its prefill.
    fn decode_frames_in(&self, s0: f64, s1: f64) -> usize {
        let first_inside = self.steps.first().is_some_and(|t| *t >= s0 && *t < s1);
        self.frames_in(s0, s1) - usize::from(first_inside)
    }

    /// The request's decode inside [s0, s1) as a stream: its decoded tokens over its active time there.
    fn stream_in(&self, s0: f64, s1: f64, mean: f64) -> Option<Stream> {
        let (a, b) = (self.steps.first()?.max(s0), self.steps.last()?.min(s1));
        let tokens = self.decode_frames_in(s0, s1) as f64 * self.tokens_per_frame().unwrap_or(mean);
        (b > a && tokens > 0.0).then_some(Stream { rate: tokens / (b - a), t0: a, t1: b })
    }

    /// Time inside [s0, s1) between the request's first and last output frames.
    fn active_in(&self, s0: f64, s1: f64) -> f64 {
        match (self.steps.first(), self.steps.last()) {
            (Some(a), Some(b)) => (b.min(s1) - a.max(s0)).max(0.0),
            _ => 0.0,
        }
    }

    fn failed(&self) -> Option<&str> {
        match &self.end {
            Some((_, Outcome::Failed(why))) => Some(why),
            _ => None,
        }
    }

    fn done(&self) -> bool {
        matches!(self.end, Some((_, Outcome::Done { .. })))
    }

    fn ended_in(&self, t0: f64, t1: f64) -> bool {
        self.end.as_ref().is_some_and(|(t, _)| *t >= t0 && *t < t1)
    }
}

/// Every request of the sweep, shared by the workers (who write) and the controller (who measures).
#[derive(Default)]
struct Book {
    reqs: Vec<Req>,
    /// Latest output step of each worker, by worker id.
    last_step: Vec<f64>,
}

impl Book {
    fn open(&mut self, worker: usize, t: f64) -> usize {
        if self.last_step.len() <= worker {
            self.last_step.resize(worker + 1, f64::NEG_INFINITY);
        }
        self.reqs.push(Req { worker, t_submit: t, steps: Vec::new(), tokens: None, end: None });
        self.reqs.len() - 1
    }

    fn step(&mut self, r: usize, t: f64) {
        let req = &mut self.reqs[r];
        req.steps.push(t);
        self.last_step[req.worker] = self.last_step[req.worker].max(t);
    }

    /// Records how request `r` ended; true when it failed (a usable request needs a terminal finish, usage and an
    /// output frame, as in the fixed cells).
    fn close(&mut self, r: usize, result: ApiResult<Completion>, t: f64, max_tokens: u64) -> bool {
        let req = &mut self.reqs[r];
        let outcome = match result {
            Ok(c) => {
                req.t_submit = c.t_submit;
                req.steps = c.step_times.clone();
                if c.cancelled {
                    Outcome::Cancelled
                } else if !c.terminal_ok() {
                    Outcome::Failed(format!("ended without a terminal finish ({:?})", c.finish))
                } else if c.step_times.is_empty() {
                    Outcome::Failed("no output frame".into())
                } else if let Some(n) = c.gen_tokens() {
                    req.tokens = Some(n);
                    Outcome::Done { early: n < max_tokens }
                } else {
                    Outcome::Failed("no usage.completion_tokens (stream usage dropped?)".into())
                }
            }
            Err(e) => Outcome::Failed(e.to_string()),
        };
        if let Some(&last) = req.steps.last() {
            self.last_step[req.worker] = self.last_step[req.worker].max(last);
        }
        let failed = matches!(outcome, Outcome::Failed(_));
        req.end = Some((t, outcome));
        failed
    }

    /// Tokens per frame over every request that reported usage.
    fn mean_tokens_per_frame(&self) -> Option<f64> {
        self.mean_over(|_| true)
    }

    /// Tokens per frame of the requests that reported usage and streamed inside [s0, s1): speculative decoding can
    /// accept a different share of tokens at another concurrency, so a window's own requests estimate it best.
    fn window_tokens_per_frame(&self, s0: f64, s1: f64) -> Option<f64> {
        self.mean_over(|r| r.frames_in(s0, s1) > 0)
    }

    fn mean_over(&self, keep: impl Fn(&Req) -> bool) -> Option<f64> {
        let (tokens, frames) = self
            .reqs
            .iter()
            .filter(|r| r.tokens_per_frame().is_some() && keep(r))
            .fold((0u64, 0usize), |(t, f), r| (t + r.tokens.unwrap_or(0), f + r.steps.len()));
        (frames > 0).then_some(tokens as f64 / frames as f64)
    }

    /// Every token emitted inside [s0, s1); frames of requests without usage count `mean` tokens.
    fn tokens(&self, s0: f64, s1: f64, mean: f64) -> f64 {
        self.reqs.iter().map(|r| r.frames_in(s0, s1) as f64 * r.tokens_per_frame().unwrap_or(mean)).sum()
    }

    /// `worker`'s decode rate inside [w0, w1): its decoded tokens over its decode-active time there.
    fn decode_rate(&self, worker: usize, w0: f64, w1: f64, mean: f64) -> Option<f64> {
        let (mut tokens, mut active) = (0.0, 0.0);
        for r in self.reqs.iter().filter(|r| r.worker == worker) {
            tokens += r.decode_frames_in(w0, w1) as f64 * r.tokens_per_frame().unwrap_or(mean);
            active += r.active_in(w0, w1);
        }
        (active > 0.0).then_some(tokens / active)
    }

    /// Throughput of each of `n` equal batches of [w0, w1).
    fn batches(&self, w0: f64, w1: f64, n: usize, mean: f64) -> Vec<f64> {
        let len = (w1 - w0) / n as f64;
        (0..n).map(|i| self.tokens(w0 + i as f64 * len, w0 + (i + 1) as f64 * len, mean) / len).collect()
    }

    /// Median wall time of the requests submitted since `l0` that finished.
    fn median_wall(&self, l0: f64) -> Option<f64> {
        let walls: Vec<f64> = self
            .reqs
            .iter()
            .filter(|r| r.t_submit >= l0 && r.done())
            .filter_map(|r| Some(r.end.as_ref()?.0 - r.t_submit))
            .collect();
        median(&walls)
    }

    fn failures_since(&self, t0: f64) -> usize {
        self.reqs.iter().filter(|r| r.failed().is_some() && r.ended_in(t0, f64::INFINITY)).count()
    }

    /// Requests whose stream task was dropped before it could record an end were closed by the sweep.
    fn close_open(&mut self, t: f64) {
        self.reqs.iter_mut().filter(|r| r.end.is_none()).for_each(|r| r.end = Some((t, Outcome::Cancelled)));
    }
}

fn lock(book: &Mutex<Book>) -> MutexGuard<'_, Book> {
    book.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Where a level's tokens per frame came from, for the frames of requests that reported no usage.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Tpf {
    /// The finished requests that streamed inside the window.
    Window(f64),
    /// None of those reported usage: every finished request of the sweep.
    Sweep(f64),
    /// No request of the sweep reported usage: the level's rates stay unset rather than assume a value.
    Unknown,
}

impl Tpf {
    fn of(book: &Book, w0: f64, w1: f64) -> Tpf {
        match (book.window_tokens_per_frame(w0, w1), book.mean_tokens_per_frame()) {
            (Some(m), _) => Tpf::Window(m),
            (None, Some(m)) => Tpf::Sweep(m),
            (None, None) => Tpf::Unknown,
        }
    }

    fn value(self) -> Option<f64> {
        match self {
            Tpf::Window(m) | Tpf::Sweep(m) => Some(m),
            Tpf::Unknown => None,
        }
    }
}

/// One level as the controller ran it.
#[derive(Debug, Clone)]
struct Span {
    c: u32,
    refinement: bool,
    /// The streams of the level.
    workers: Vec<usize>,
    /// From the level's start to the next level's start (or the end of the sweep): a failure between two levels
    /// belongs to the next one, whose interruption check sees it.
    l0: f64,
    l1: f64,
    /// [w0, w1), once the window reached `window_min_s`.
    window: Option<(f64, f64)>,
    /// Equal batches the window was cut into for its RSE.
    batches: usize,
    rse: Option<f64>,
    preemptions: Option<f64>,
    /// The gain stayed within the noise band of `min_gain` up to `window_max_s`.
    inconclusive: bool,
    /// Why the level ended before its window closed normally: errors, queueing or the budget.
    cut: Option<(StopReason, String)>,
    /// The climbed level this one was judged against.
    vs: Option<usize>,
}

/// The level's numbers from the book as it stands, and where its tokens per frame came from; `now` bounds the
/// wait of requests still without output.
fn numbers(book: &Book, s: &Span, now: f64) -> (SweepLevel, Tpf) {
    let mut l = SweepLevel {
        concurrency: s.c,
        refinement: s.refinement,
        window_s: 0.0,
        rse: s.rse.map(round3),
        throughput_tok_s: None,
        decode_aggregate_tok_s: None,
        decode_tok_s_p50: None,
        decode_tok_s_p10: None,
        ttft_s_p50: None,
        ttft_s_p90: None,
        requests: 0,
        errors: 0,
        preemptions: s.preemptions,
        inconclusive: s.inconclusive,
        cut: s.cut.is_some(),
    };
    let mut tpf = Tpf::Unknown;
    if let Some((w0, w1)) = s.window {
        let len = w1 - w0;
        l.window_s = round3(len);
        tpf = Tpf::of(book, w0, w1);
        if let Some(mean) = tpf.value() {
            l.throughput_tok_s = Some(round3(book.tokens(w0, w1, mean) / len));
            if s.batches >= MIN_BATCHES {
                l.rse = rse(&book.batches(w0, w1, s.batches, mean)).map(round3);
            }
            let rates: Vec<f64> = s.workers.iter().filter_map(|w| book.decode_rate(*w, w0, w1, mean)).collect();
            // As in the cells: the sum of the rates of the streams decoding at each instant, over the instants
            // when all c decoded together. None above a server's concurrency limit, where that never happens.
            let streams: Vec<Stream> = book.reqs.iter().filter_map(|r| r.stream_in(w0, w1, mean)).collect();
            l.decode_aggregate_tok_s = decode_aggregate(&streams, s.c).map(round3);
            l.decode_tok_s_p50 = median(&rates).map(round3);
            l.decode_tok_s_p10 = percentile(&rates, 0.10).map(round3);
        }
    }
    // TTFT ends at the first output frame of any kind, as in the cells. A request still waiting for one counts its
    // wait so far: queueing never hides behind the cutoff. Every request submitted during the level counts, the
    // ramp's burst of new streams included.
    let ttft: Vec<f64> = book
        .reqs
        .iter()
        .filter(|r| r.t_submit >= s.l0 && r.t_submit < s.l1 && r.failed().is_none())
        .map(|r| r.steps.first().copied().unwrap_or_else(|| r.end.as_ref().map_or(now, |(t, _)| *t)) - r.t_submit)
        .collect();
    l.ttft_s_p50 = median(&ttft).map(round3);
    l.ttft_s_p90 = percentile(&ttft, 0.90).map(round3);
    let ended = || book.reqs.iter().filter(|r| r.ended_in(s.l0, s.l1));
    l.requests = ended().filter(|r| r.done()).count() as u32;
    l.errors = ended().filter(|r| r.failed().is_some()).count() as u32;
    (l, tpf)
}

fn pct(x: f64) -> String {
    format!("{:.1} %", x * 100.0)
}

/// A level's throughput against the previous climbed level's, with the noise band of the two estimates: twice their
/// combined relative standard error, unknown when either has fewer than three batches.
struct Gain {
    gain: f64,
    band: Option<f64>,
    detail: String,
}

impl Gain {
    fn of(cur: &SweepLevel, prev: Option<&SweepLevel>) -> Option<Gain> {
        let p = prev?;
        let (a, pa) = (cur.throughput_tok_s?, p.throughput_tok_s.filter(|a| *a > 0.0)?);
        let gain = a / pa - 1.0;
        let band = cur.rse.zip(p.rse).map(|(r, pr)| 2.0 * r.hypot(pr));
        let (c, pc) = (cur.concurrency, p.concurrency);
        let detail = format!("c{c}: throughput {a:.1} tok/s, {:+.1} % against c{pc}'s {pa:.1}", gain * 100.0);
        Some(Gain { gain, band, detail })
    }

    /// Too close to `min_gain` to call from these two estimates, or without a band to tell.
    fn inconclusive(&self, min_gain: f64) -> bool {
        self.band.is_none_or(|b| (self.gain - min_gain).abs() < b)
    }
}

/// One stop rule as it stands for a level: the reason it names, whether it holds, and the numbers behind it.
struct Rule {
    reason: StopReason,
    holds: bool,
    detail: String,
}

/// Every stop rule that applies to level `cur` after `prev` (the previous climbed level), in order: errors,
/// preemptions, a cut level (queueing, budget), the gain, the stream floor, the TTFT ceiling, the last level. The
/// gain rule is one rule, `gain < min_gain`, labelled `collapse` when the throughput fell past the noise band.
fn rules(
    cur: &SweepLevel,
    cut: Option<&(StopReason, String)>,
    prev: Option<&SweepLevel>,
    cfg: &SweepConfig,
    last: bool,
) -> Vec<Rule> {
    let c = cur.concurrency;
    let rule = |reason, holds, detail| Rule { reason, holds, detail };
    let mut out = vec![rule(
        StopReason::Errors,
        cur.errors > 0,
        if cur.errors > 0 { format!("c{c}: {} request(s) failed", cur.errors) } else { format!("c{c}: no failure") },
    )];
    if let Some(p) = cur.preemptions {
        out.push(rule(StopReason::Preemptions, p > 0.0, format!("c{c}: the server's preemption counter grew by {p}")));
    }
    if let Some((reason, detail)) = cut {
        out.push(rule(*reason, true, detail.clone()));
    }
    if let Some(g) = Gain::of(cur, prev) {
        let holds = g.gain < cfg.min_gain;
        let reason = if g.gain < -g.band.unwrap_or(0.0) { StopReason::Collapse } else { StopReason::Saturated };
        let fall = if reason == StopReason::Collapse { ", a fall past it" } else { "" };
        let detail = format!(
            "{}: {} the +{} min_gain (noise band {}{fall})",
            g.detail,
            if holds { "under" } else { "not under" },
            pct(cfg.min_gain),
            g.band.map_or_else(|| "unknown".into(), pct)
        );
        out.push(rule(reason, holds, detail));
    }
    if let (Some(min), Some(p50)) = (cfg.min_stream_tok_s, cur.decode_tok_s_p50) {
        let holds = p50 < min;
        let detail = format!("c{c}: per-stream decode p50 {p50:.1} tok/s {} {min}", if holds { "<" } else { ">=" });
        out.push(rule(StopReason::StreamFloor, holds, detail));
    }
    if let (Some(max), Some(p90)) = (cfg.ttft_p90_max_s, cur.ttft_s_p90) {
        let holds = p90 > max;
        out.push(rule(
            StopReason::TtftCeiling,
            holds,
            format!("c{c}: TTFT p90 {p90:.3} s {} {max} s", if holds { ">" } else { "<=" }),
        ));
    }
    if last {
        out.push(rule(StopReason::LevelsExhausted, true, format!("c{c} is the last of the levels")));
    }
    out
}

/// The first stop rule that holds.
fn verdict(
    cur: &SweepLevel,
    cut: Option<&(StopReason, String)>,
    prev: Option<&SweepLevel>,
    cfg: &SweepConfig,
    last: bool,
) -> Option<(StopReason, String)> {
    rules(cur, cut, prev, cfg, last).into_iter().find(|r| r.holds).map(|r| (r.reason, r.detail))
}

/// The rule named `reason` on the final numbers: its (possibly relabelled) reason, its detail, and whether it still
/// holds. Saturated and collapse are one rule.
fn confirm(reason: StopReason, rules: Vec<Rule>, c: u32) -> (StopReason, String, bool) {
    let family = |r: StopReason| if r == StopReason::Collapse { StopReason::Saturated } else { r };
    match rules.into_iter().find(|r| family(r.reason) == family(reason)) {
        Some(r) if r.holds => (r.reason, r.detail, true),
        Some(r) => (reason, r.detail, false),
        None => (reason, format!("c{c}: the final numbers cannot judge the {reason} rule"), false),
    }
}

/// A level that broke none of the knee's conditions besides its gain.
fn usable(l: &SweepLevel, cfg: &SweepConfig) -> bool {
    clean(l)
        && cfg.min_stream_tok_s.is_none_or(|m| l.decode_tok_s_p50.is_some_and(|v| v >= m))
        && cfg.ttft_p90_max_s.is_none_or(|m| l.ttft_s_p90.is_none_or(|v| v <= m))
}

/// Measured without errors or preemptions.
fn clean(l: &SweepLevel) -> bool {
    l.errors == 0 && l.preemptions.is_none_or(|p| p <= 0.0)
}

/// Knee, only when the curve bent (a confirmed saturated, collapse, stream floor or TTFT ceiling stop): the highest level whose
/// throughput gained at least `min_gain` over the best lower level (the lowest level counts as gained) and that is
/// [`usable`]; against the best rather than the adjacent level, so a noisy dip in between cannot make a flat level
/// look like a gain. Otherwise the knee lies above the highest level measured cleanly (`not_reached_above`). Peak:
/// the highest throughput among levels without errors, the lower concurrency on a tie.
fn knee_and_peak(levels: &[SweepLevel], cfg: &SweepConfig, bent: bool) -> (Option<u32>, Option<u32>, Option<u32>) {
    let mut measured: Vec<(&SweepLevel, f64)> = levels.iter().filter_map(|l| Some((l, l.throughput_tok_s?))).collect();
    measured.sort_by_key(|(l, _)| l.concurrency);
    let (mut best, mut knee, mut peak) = (None::<f64>, None, None::<(u32, f64)>);
    for &(l, thr) in &measured {
        if best.is_none_or(|b| thr >= b * (1.0 + cfg.min_gain)) && usable(l, cfg) {
            knee = Some(l.concurrency);
        }
        best = Some(best.map_or(thr, |b| b.max(thr)));
        if l.errors == 0 && peak.is_none_or(|(_, p)| thr > p) {
            peak = Some((l.concurrency, thr));
        }
    }
    let peak = peak.map(|(c, _)| c);
    if bent {
        return (knee, None, peak);
    }
    let above = measured.iter().filter(|(l, _)| clean(l)).map(|(l, _)| l.concurrency).max();
    (None, above, peak)
}

/// What every request of the sweep is built from.
struct Job {
    prompts: Vec<BenchPrompt>,
    words: usize,
    seed: String,
    max_tokens: u64,
    /// Request counter: each request's prefix salt and its place in the stratified prompt order.
    next: AtomicUsize,
}

struct Worker {
    id: usize,
    retire: Arc<AtomicBool>,
    stop: CancellationToken,
    task: JoinHandle<()>,
}

/// Stops a stream and waits for it: its request in flight comes back cancelled, even one still waiting for its
/// response headers.
async fn join(w: Worker) {
    w.stop.cancel();
    let _ = w.task.await;
}

/// One closed-loop stream: send, record every output step as it arrives, resend at once. Stops when cancelled, when
/// retired (after its current request), or after a failure (one is enough to stop the level; resending a request
/// that fails at once would only spin).
async fn stream(
    ctx: Ctx,
    id: usize,
    job: Arc<Job>,
    book: Arc<Mutex<Book>>,
    stop: CancellationToken,
    retire: Arc<AtomicBool>,
) {
    let strata = Strata::new(&job.prompts);
    let extra = qualify_request(&ctx, job.max_tokens);
    while !stop.is_cancelled() && !retire.load(Ordering::Relaxed) {
        let k = job.next.fetch_add(1, Ordering::Relaxed);
        let prompt = strata.nth(k).map_or("", |p| p.text.as_str());
        let messages = floor_message(job.words, &format!("{}-sweep-{k}", job.seed), prompt);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let opts = SendOpts { stop: Some(stop.clone()), steps: Some(tx), ..patient(&ctx) };
        let r = lock(&book).open(id, now_s());
        let send = ctx.client.chat_opts(messages, extra.clone(), opts);
        tokio::pin!(send);
        let result = loop {
            tokio::select! {
                res = &mut send => break res,
                Some(t) = rx.recv() => lock(&book).step(r, t),
            }
        };
        let mut b = lock(&book);
        while let Ok(t) = rx.try_recv() {
            b.step(r, t);
        }
        if b.close(r, result, now_s(), job.max_tokens) {
            break;
        }
    }
}

/// The preemption counter between levels; unread or unexported counters leave the rule unused, said once.
struct Preemptions {
    last: Option<f64>,
    off: bool,
}

impl Preemptions {
    async fn read(&mut self, ctx: &Ctx, notes: &mut Vec<String>) -> Option<f64> {
        if self.off {
            return None;
        }
        match telemetry::preemptions(ctx).await {
            Ok(Some(v)) => Some(v),
            Ok(None) => {
                notes.push("sweep: no preemption counter exported; the preemptions stop rule was not used".into());
                self.off = true;
                None
            }
            Err(e) => {
                notes.push(format!("sweep: metrics unreadable ({e}); the preemptions stop rule was not used"));
                self.off = true;
                None
            }
        }
    }

    /// Growth since the last read; a counter that went backwards (a restart) gives none.
    async fn delta(&mut self, ctx: &Ctx, notes: &mut Vec<String>) -> Option<f64> {
        let now = self.read(ctx, notes).await;
        let d = now.zip(self.last).map(|(a, b)| a - b);
        self.last = now;
        if d.is_some_and(|d| d < 0.0) {
            notes.push("sweep: the preemption counter went backwards (a restart?); that level is unjudged".into());
            return None;
        }
        d
    }
}

struct Sweeper<'a> {
    ctx: &'a Ctx,
    cfg: &'a SweepConfig,
    job: Arc<Job>,
    book: Arc<Mutex<Book>>,
    stop: CancellationToken,
    workers: Vec<Worker>,
    /// Streams spawned so far: the next stream's id.
    spawned: usize,
    /// The sweep stops this early (process seconds), before the client's deadline, so no request dies of the budget.
    end_at: f64,
}

impl Sweeper<'_> {
    fn left(&self) -> f64 {
        self.end_at - now_s()
    }

    /// Spawns or retires streams until `c` are active; returns the ones retiring now. A stream that stopped after a
    /// failure is gone and is replaced, never counted.
    fn resize(&mut self, c: usize) -> Vec<Worker> {
        self.workers.retain(|w| !w.task.is_finished());
        while self.workers.len() < c {
            let id = self.spawned;
            self.spawned += 1;
            let retire = Arc::new(AtomicBool::new(false));
            let stop = self.stop.child_token();
            let task = tokio::spawn(stream(
                self.ctx.clone(),
                id,
                self.job.clone(),
                self.book.clone(),
                stop.clone(),
                retire.clone(),
            ));
            self.workers.push(Worker { id, retire, stop, task });
        }
        let leaving = self.workers.split_off(c);
        leaving.iter().for_each(|w| w.retire.store(true, Ordering::Relaxed));
        leaving
    }

    /// Errors since `l0`, or the end of the budget.
    fn interrupted(&self, c: u32, l0: f64) -> Option<(StopReason, String)> {
        let failed = lock(&self.book).failures_since(l0);
        if failed > 0 {
            return Some((StopReason::Errors, format!("c{c}: {failed} request(s) failed")));
        }
        (self.left() <= 0.0).then(|| (StopReason::Budget, format!("c{c}: the time budget ran out during the level")))
    }

    async fn pause(&self, until: f64) {
        let wait = (until - now_s()).min(self.left()).max(0.0);
        tokio::time::sleep(Duration::from_secs_f64(wait)).await;
    }

    /// Runs level `c`, which starts at `l0`, until its window closes or something cuts it short; `prev` (the
    /// previous climbed level's live numbers) decides whether a settled window is extended because its gain is too
    /// close to `min_gain` to call.
    async fn level(&mut self, c: u32, refinement: bool, l0: f64, prev: Option<&SweepLevel>) -> Span {
        let cfg = self.cfg;
        let leaving = self.resize(c as usize);
        let workers: Vec<usize> = self.workers.iter().map(|w| w.id).collect();
        let mut span = Span {
            c,
            refinement,
            workers: workers.clone(),
            l0,
            l1: l0,
            window: None,
            batches: 0,
            rse: None,
            preemptions: None,
            inconclusive: false,
            cut: None,
            vs: None,
        };
        // Retiring streams finish their request first: the window must see exactly c streams.
        let overstay = l0 + cfg.window_max_s;
        while leaving.iter().any(|w| !w.task.is_finished()) && now_s() < overstay && self.left() > 0.0 {
            self.pause(now_s() + POLL_S).await;
        }
        for w in leaving {
            join(w).await;
        }

        let ready_by = now_s() + cfg.window_max_s;
        let ready = loop {
            if let Some(cut) = self.interrupted(c, l0) {
                span.cut = Some(cut);
                return span;
            }
            let silent = {
                let b = lock(&self.book);
                workers.iter().filter(|w| b.last_step.get(**w).is_none_or(|t| *t < l0)).count()
            };
            if silent == 0 {
                break now_s();
            }
            if now_s() >= ready_by {
                let why = format!(
                    "c{c}: {silent} of {c} streams produced no output within window_max_s {} s: the server queues them",
                    cfg.window_max_s
                );
                span.cut = Some((StopReason::Queued, why));
                return span;
            }
            self.pause(now_s() + POLL_S).await;
        };
        self.measure(&mut span, ready + cfg.settle_s, prev).await;
        span
    }

    /// Grows the window from `w0` until it settles (at least `window_min_s`, three batches or more whose throughputs
    /// have an RSE of at most `rse`) with a gain over `prev` that is clear of `min_gain`'s noise band, or until
    /// `window_max_s`, where a gain still inside the band is decided by its point estimate and flagged.
    async fn measure(&self, span: &mut Span, w0: f64, prev: Option<&SweepLevel>) {
        let cfg = self.cfg;
        // Frames are timestamped as they arrive and recorded a moment later: a window ends this much in the past.
        let lag = (cfg.sub_window_s / 4.0).min(0.05);
        let every = (cfg.sub_window_s / 4.0).clamp(POLL_S, 0.5);
        loop {
            let w1 = (now_s() - lag).min(w0 + cfg.window_max_s);
            let long_enough = w1 - w0 >= cfg.window_min_s;
            let full = w1 - w0 >= cfg.window_max_s - 1e-9;
            if let Some(cut) = self.interrupted(span.c, span.l0) {
                if long_enough {
                    self.settled(span, w0, w1);
                    span.window = Some((w0, w1));
                }
                span.cut = Some(cut);
                return;
            }
            if long_enough && (self.settled(span, w0, w1) || full) {
                span.window = Some((w0, w1));
                let (cur, _) = numbers(&lock(&self.book), span, now_s());
                let unclear = Gain::of(&cur, prev).is_some_and(|g| g.inconclusive(cfg.min_gain));
                if !unclear || full {
                    span.inconclusive = unclear;
                    return;
                }
            }
            self.pause(now_s() + every).await;
        }
    }

    /// Cuts [w0, w1) into equal batches at least as long as `sub_window_s` and as the level's median request (so a
    /// batch spans a request cycle), records how many and the RSE of their throughputs, and says whether it settled.
    /// Frames without usage count the window's tokens per frame as in [`numbers`], so the live RSE and the final one
    /// differ only by the requests that finish later.
    fn settled(&self, span: &mut Span, w0: f64, w1: f64) -> bool {
        let b = lock(&self.book);
        let sub = b.median_wall(span.l0).map_or(self.cfg.sub_window_s, |m| m.max(self.cfg.sub_window_s));
        span.batches = ((w1 - w0) / sub + 1e-9).floor() as usize;
        span.rse = None;
        if span.batches >= MIN_BATCHES {
            span.rse = rse(&b.batches(w0, w1, span.batches, Tpf::of(&b, w0, w1).value().unwrap_or(1.0)));
        }
        span.rse.is_some_and(|r| r <= self.cfg.rse)
    }
}

/// The sweep: climb the levels until a stop rule holds, refine the bracket once, then stop every stream, recompute
/// every level from the complete record and check the stop rule again on those numbers.
pub(crate) async fn run(ctx: &Ctx, opts: &BenchOptions) -> anyhow::Result<BenchRun> {
    let bench = &ctx.profile.bench;
    let cfg = &bench.sweep;
    let created_utc = now_utc();
    let mut notes = Vec::new();
    let hardware = hardware(ctx, opts.mode, &opts.hardware_notes, &mut notes).await;
    let seed = nonce();
    let (tokens_per_word, _) = cliff::tokens_per_word(ctx, &seed).await?;
    let job = Arc::new(Job {
        prompts: prompts(ctx)?,
        words: cliff::words_for(bench.floor_prefix_tokens, tokens_per_word),
        seed,
        max_tokens: cfg.max_tokens,
        next: AtomicUsize::new(0),
    });
    let budget = ctx.client.deadline.remaining_s();
    let mut sw = Sweeper {
        ctx,
        cfg,
        job,
        book: Arc::new(Mutex::new(Book::default())),
        stop: CancellationToken::new(),
        workers: Vec::new(),
        spawned: 0,
        end_at: now_s() + budget - (budget * 0.1).min(2.0),
    };
    let need = cfg.settle_s + cfg.window_min_s;
    let progress = crate::bench::status::Progress::new(opts.status_file.clone(), "bench");
    let mut counter = Preemptions { last: None, off: opts.no_telemetry };
    if opts.no_telemetry {
        notes.push("sweep: metrics not read (--no-telemetry); the preemptions stop rule was not used".into());
    }
    counter.last = counter.read(ctx, &mut notes).await;
    let t_start = now_s();
    let mut spans: Vec<Span> = Vec::new();
    let mut stop = (StopReason::LevelsExhausted, "no level measured".to_string());
    // The level whose verdict stopped the climb, if one did (a budget stop between levels has none).
    let mut stop_at: Option<usize> = None;
    let mut prev: Option<usize> = None;
    let mut l0 = t_start;
    for (i, &c) in cfg.levels.iter().enumerate() {
        if sw.left() < need {
            stop = (StopReason::Budget, format!("{:.1} s left before c{c}, under settle_s + window_min_s", sw.left()));
            break;
        }
        let book = sw.book.clone();
        let live = |s: &Span| numbers(&lock(&book), s, now_s()).0;
        let before = prev.map(|p| live(&spans[p]));
        let mut span = sw.level(c, false, l0, before.as_ref()).await;
        span.vs = prev;
        span.l1 = now_s();
        l0 = span.l1;
        span.preemptions = counter.delta(ctx, &mut notes).await;
        let (cur, before) = (live(&span), prev.map(|p| live(&spans[p])));
        let done = verdict(&cur, span.cut.as_ref(), before.as_ref(), cfg, i + 1 == cfg.levels.len());
        spans.push(span);
        progress.tick(spans.len(), cfg.levels.len().max(spans.len()), &format!("c{c}"), cur.decode_tok_s_p50);
        if let Some(v) = done {
            (stop, stop_at) = (v, Some(spans.len() - 1));
            break;
        }
        prev = Some(spans.len() - 1);
    }
    // Saturated or collapsed with room between the last good level and this one: measure the middle once.
    let bracket = prev.map(|p| spans[p].c).zip(stop_at.map(|s| spans[s].c));
    if matches!(stop.0, StopReason::Saturated | StopReason::Collapse)
        && let Some((a, b)) = bracket.filter(|(a, b)| b - a > 2)
    {
        let mid = (f64::from(a + b) / 2.0).round() as u32;
        if sw.left() < need {
            notes.push(format!("sweep: refinement c{mid} skipped, {:.1} s of budget left", sw.left()));
        } else {
            let mut span = sw.level(mid, true, l0, None).await;
            span.l1 = now_s();
            span.preemptions = counter.delta(ctx, &mut notes).await;
            if let Some((reason, why)) = &span.cut {
                notes.push(format!(
                    "c{mid} (refinement): cut short ({reason}: {why}); {}",
                    if span.window.is_some() {
                        "its numbers cover the window measured before the cut"
                    } else {
                        "it measured no window"
                    }
                ));
            }
            spans.push(span);
            progress.tick(spans.len(), cfg.levels.len().max(spans.len()), &format!("c{mid}"), None);
        }
    }

    sw.stop.cancel();
    for w in sw.workers.drain(..) {
        join(w).await;
    }
    let t_end = now_s();
    if let Some(last) = spans.last_mut() {
        last.l1 = t_end;
    }
    let mut book = lock(&sw.book);
    book.close_open(t_end);
    let (levels, tpfs): (Vec<SweepLevel>, Vec<Tpf>) = spans.iter().map(|s| numbers(&book, s, t_end)).unzip();
    if let Some(last) = levels.last() {
        progress.tick(levels.len(), levels.len(), &format!("c{}", last.concurrency), last.decode_tok_s_p50);
    }
    note_level_quality(&spans, &levels, cfg, &mut notes);
    note_tokens_per_frame(&book, &spans, &tpfs, &mut notes);
    note_requests(&book, cfg.max_tokens, &mut notes);
    drop(book);

    // The climb stopped on live estimates; the receipt states the rule on the final numbers.
    let mut stop_confirmed = true;
    if let Some(i) = stop_at {
        let prev = spans[i].vs.map(|p| &levels[p]);
        let last = cfg.levels.last() == Some(&spans[i].c);
        let (reason, detail, holds) =
            confirm(stop.0, rules(&levels[i], spans[i].cut.as_ref(), prev, cfg, last), spans[i].c);
        if !holds {
            notes.push(format!(
                "sweep: the {} stop no longer holds on the final numbers ({detail}); the climb stopped on live \
                 estimates",
                stop.0
            ));
        }
        (stop, stop_confirmed) = ((reason, detail), holds);
    }
    let (knee, knee_not_reached_above, peak) = knee_and_peak(&levels, cfg, stop.0.bent() && stop_confirmed);
    let prompt_set = Some(specbench::prompt_set(&prompt_set_id(&ctx.profile), &sw.job.prompts));
    let mut r = receipt(ctx, opts, created_utc, hardware, notes.clone(), prompt_set);
    r.workload = Some(super::fingerprint::sweep(ctx, &sw.job.prompts));
    r.sweep = Some(Sweep {
        levels,
        knee,
        knee_not_reached_above,
        peak,
        stop_reason: stop.0,
        stop_detail: stop.1,
        stop_confirmed,
        max_tokens: cfg.max_tokens,
        prefix_tokens: bench.floor_prefix_tokens,
        wall_s: round3(t_end - t_start),
        settings: cfg.clone(),
    });
    Ok(BenchRun { receipt: r, findings: Vec::new(), notes, fail_fast_abort: None, ceiling_warmup_s: None })
}

/// Levels whose throughput is unsettled on the final numbers (the window closed first, or it settled live on requests
/// still in flight), and levels whose gain stayed inside the noise band.
fn note_level_quality(spans: &[Span], levels: &[SweepLevel], cfg: &SweepConfig, notes: &mut Vec<String>) {
    let settled = |r: Option<f64>| r.is_some_and(|r| r <= cfg.rse);
    for (s, l) in spans.iter().zip(levels) {
        if s.window.is_some() && !settled(l.rse) {
            let rse = l.rse.map_or_else(|| format!("fewer than {MIN_BATCHES} batches"), |r| format!("RSE {}", pct(r)));
            let when = if settled(s.rse) {
                format!("settled live at {} s, but the final numbers give", l.window_s)
            } else {
                format!("the window closed at {} s before its throughput settled", l.window_s)
            };
            notes.push(format!("c{}: {when} ({rse}, settled at {})", s.c, pct(cfg.rse)));
        }
        if s.inconclusive {
            let vs = s.vs.and_then(|p| Gain::of(l, Some(&levels[p]))).map(|g| format!(" ({})", g.detail));
            notes.push(format!(
                "c{}: the gain stayed within the noise band of the +{} min_gain up to window_max_s {} s{}; the stop \
                 rule used the point estimate",
                s.c,
                pct(cfg.min_gain),
                cfg.window_max_s,
                vs.unwrap_or_default()
            ));
        }
    }
}

/// Which tokens per frame each level's frames without usage counted, or why its rates are unset.
fn note_tokens_per_frame(book: &Book, spans: &[Span], tpfs: &[Tpf], notes: &mut Vec<String>) {
    for (s, tpf) in spans.iter().zip(tpfs) {
        let Some((w0, w1)) = s.window else { continue };
        let (mut estimated, mut total) = (0usize, 0usize);
        for r in &book.reqs {
            let n = r.frames_in(w0, w1);
            total += n;
            if r.tokens_per_frame().is_none() {
                estimated += n;
            }
        }
        let c = s.c;
        match tpf {
            Tpf::Window(m) if estimated > 0 => notes.push(format!(
                "c{c}: {estimated} of {total} windowed frame(s) belong to requests closed before reporting usage; \
                 they count the window's mean of {m:.2} tokens per frame"
            )),
            Tpf::Window(_) => {}
            Tpf::Sweep(m) => notes.push(format!(
                "c{c}: no request that streamed in the window reported usage; its {total} windowed frame(s) count \
                 the whole sweep's mean of {m:.2} tokens per frame"
            )),
            Tpf::Unknown => notes.push(format!(
                "c{c}: WARN no request of the sweep reported usage, so tokens per frame are unknown; the level's \
                 throughput and decode rates are left unset"
            )),
        }
    }
}

/// Failed requests by cause, early stops, and requests closed at the end.
fn note_requests(book: &Book, max_tokens: u64, notes: &mut Vec<String>) {
    let failures: Vec<String> = book.reqs.iter().filter_map(|r| r.failed().map(str::to_string)).collect();
    if !failures.is_empty() {
        notes.push(format!("sweep: {} request(s) failed: {}", failures.len(), causes(&failures)));
    }
    let done: Vec<bool> = book
        .reqs
        .iter()
        .filter_map(|r| match r.end {
            Some((_, Outcome::Done { early })) => Some(early),
            _ => None,
        })
        .collect();
    let early = done.iter().filter(|e| **e).count();
    if early > 0 {
        notes.push(format!(
            "sweep: {early} of {} finished request(s) stopped before max_tokens {max_tokens}. {EARLY_STOP_FIX}",
            done.len()
        ));
    }
    let cancelled = book.reqs.iter().filter(|r| matches!(r.end, Some((_, Outcome::Cancelled)))).count();
    if cancelled > 0 {
        notes.push(format!("sweep: {cancelled} request(s) still streaming at the stop were closed (deliberately)"));
    }
}

fn num(x: Option<f64>, decimals: usize) -> String {
    x.map_or_else(|| "-".into(), |v| format!("{v:.decimals$}"))
}

/// The knee as the views state it: `c12`, `not reached at c16`, or `none`.
pub fn knee_text(s: &Sweep) -> String {
    match (s.knee, s.knee_not_reached_above) {
        (Some(c), _) => format!("c{c}"),
        (None, Some(c)) => format!("not reached at c{c}"),
        (None, None) => "none".into(),
    }
}

/// The terminal view: one row per level by concurrency, what the rate columns mean, then the knee, the peak and the
/// stop.
pub fn terminal(s: &Sweep) -> String {
    let mut out = format!(
        "{:>5} {:>8} {:>10} {:>10} {:>10} {:>10} {:>9} {:>9} {:>8} {:>6} {:>7}  flags\n",
        "conc",
        "window s",
        "throughput",
        "decode agg",
        "stream p50",
        "stream p10",
        "ttft p50",
        "ttft p90",
        "requests",
        "errors",
        "preempt"
    );
    for l in s.sorted() {
        let row = format!(
            "{:>5} {:>8.1} {:>10} {:>10} {:>10} {:>10} {:>9} {:>9} {:>8} {:>6} {:>7}  {}",
            l.concurrency,
            l.window_s,
            num(l.throughput_tok_s, 1),
            num(l.decode_aggregate_tok_s, 1),
            num(l.decode_tok_s_p50, 1),
            num(l.decode_tok_s_p10, 1),
            num(l.ttft_s_p50, 3),
            num(l.ttft_s_p90, 3),
            l.requests,
            l.errors,
            num(l.preemptions, 0),
            s.flags(l).join(", ")
        );
        let _ = writeln!(out, "{}", row.trim_end());
    }
    out.push_str(
        "tok/s: throughput = every token in the window over its length (prefill and queueing included); decode agg = \
         the sum of the rates of streams decoding together, over the instants all of them did (- when that never \
         happened); stream p50/p10 = a stream's tokens over its decode-active time\n",
    );
    let at = |c: Option<u32>| c.map_or_else(|| "none".into(), |c| format!("c{c}"));
    let peak = s.peak.and_then(|c| s.level(c)?.throughput_tok_s).map(|v| format!(" ({v:.1} tok/s throughput)"));
    let unconfirmed = if s.stop_confirmed { "" } else { ", not confirmed on the final numbers" };
    let _ = writeln!(
        out,
        "knee {} · peak {}{} · stop: {}{unconfirmed} ({}) · {:.0} s",
        knee_text(s),
        at(s.peak),
        peak.unwrap_or_default(),
        s.stop_reason,
        s.stop_detail,
        s.wall_s
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn level(c: u32, thr: f64, p50: f64) -> SweepLevel {
        SweepLevel {
            concurrency: c,
            refinement: false,
            window_s: 15.0,
            rse: Some(0.01),
            throughput_tok_s: Some(thr),
            decode_aggregate_tok_s: Some(p50 * f64::from(c)),
            decode_tok_s_p50: Some(p50),
            decode_tok_s_p10: Some(p50 * 0.9),
            ttft_s_p50: Some(0.2),
            ttft_s_p90: Some(0.4),
            requests: 10,
            errors: 0,
            preemptions: Some(0.0),
            inconclusive: false,
            cut: false,
        }
    }

    fn cfg() -> SweepConfig {
        SweepConfig { min_stream_tok_s: Some(20.0), ttft_p90_max_s: Some(1.0), ..Default::default() }
    }

    #[test]
    fn stop_rules_in_order() {
        let c = cfg();
        let prev = level(4, 400.0, 100.0);
        let v = |cur: &SweepLevel| verdict(cur, None, Some(&prev), &c, false).map(|(r, _)| r);
        assert_eq!(v(&level(8, 600.0, 75.0)), None);
        assert_eq!(v(&level(8, 410.0, 51.0)), Some(StopReason::Saturated));
        // One rule: a gain under min_gain is a collapse only when it fell past the noise band (2 x 1.4 % here).
        assert_eq!(v(&level(8, 380.0, 47.0)), Some(StopReason::Collapse));
        assert_eq!(v(&level(8, 392.0, 48.0)), Some(StopReason::Saturated));
        // Noisier levels widen the band: 3 % RSE each makes it 2 x 4.2 %, so a 5 % fall is still noise.
        let (mut noisy_prev, mut noisy) = (level(4, 400.0, 100.0), level(8, 380.0, 47.0));
        (noisy_prev.rse, noisy.rse) = (Some(0.03), Some(0.03));
        let (r, detail) = verdict(&noisy, None, Some(&noisy_prev), &c, false).unwrap();
        assert_eq!(r, StopReason::Saturated, "{detail}");
        noisy.throughput_tok_s = Some(360.0);
        let (r, detail) = verdict(&noisy, None, Some(&noisy_prev), &c, false).unwrap();
        assert!(r == StopReason::Collapse && detail.contains("noise band 8.5 %, a fall past it"), "{detail}");
        assert_eq!(v(&level(8, 600.0, 19.0)), Some(StopReason::StreamFloor));
        let mut slow = level(8, 600.0, 75.0);
        slow.ttft_s_p90 = Some(1.5);
        assert_eq!(v(&slow), Some(StopReason::TtftCeiling));
        // Errors and preemptions win over everything else, then a cut level.
        let mut broken = level(8, 380.0, 47.0);
        broken.preemptions = Some(3.0);
        assert_eq!(v(&broken), Some(StopReason::Preemptions));
        broken.errors = 1;
        assert_eq!(v(&broken), Some(StopReason::Errors));
        let cut = (StopReason::Queued, "c8: queued".to_string());
        let mut queued = level(8, 0.0, 0.0);
        queued.throughput_tok_s = None;
        assert_eq!(verdict(&queued, Some(&cut), Some(&prev), &c, false).map(|(r, _)| r), Some(StopReason::Queued));
        // The first level has nothing to gain over; the last level ends the climb.
        assert_eq!(verdict(&level(1, 100.0, 100.0), None, None, &c, false), None);
        let (r, detail) = verdict(&level(8, 600.0, 75.0), None, Some(&prev), &c, true).unwrap();
        assert_eq!((r, detail.as_str()), (StopReason::LevelsExhausted, "c8 is the last of the levels"));
        let (_, detail) = verdict(&level(8, 410.0, 51.0), None, Some(&prev), &c, false).unwrap();
        assert!(
            detail.contains("+2.5 % against c4's 400.0") && detail.contains("under the +5.0 % min_gain"),
            "{detail}"
        );
    }

    #[test]
    fn the_gain_is_inconclusive_only_inside_the_noise_band_of_min_gain() {
        let prev = level(4, 400.0, 100.0);
        // 1 % RSE each: a band of 2.8 % around the +5 % min_gain.
        let g = |thr: f64| Gain::of(&level(8, thr, 50.0), Some(&prev)).unwrap();
        assert!(g(412.0).inconclusive(0.05) && g(428.0).inconclusive(0.05));
        assert!(!g(408.0).inconclusive(0.05) && !g(432.0).inconclusive(0.05));
        // Without an RSE (a window under three batches) there is no band to tell: inconclusive.
        let mut bare = level(8, 420.0, 50.0);
        bare.rse = None;
        let mut bare_prev = prev.clone();
        bare_prev.rse = None;
        assert!(Gain::of(&bare, Some(&bare_prev)).unwrap().inconclusive(0.05));
    }

    #[test]
    fn the_stop_is_confirmed_or_not_on_the_final_numbers() {
        let c = cfg();
        let prev = level(4, 400.0, 100.0);
        // Live: saturated. Final: still under min_gain, but now past the noise band: relabelled collapse, confirmed.
        let rules_for = |thr: f64| rules(&level(8, thr, 50.0), None, Some(&prev), &c, false);
        let (reason, detail, holds) = confirm(StopReason::Saturated, rules_for(370.0), 8);
        assert!(holds && reason == StopReason::Collapse && detail.starts_with("c8: throughput 370.0"), "{detail}");
        // Final: the gain cleared min_gain after all; the stop keeps its live reason and says so.
        let (reason, detail, holds) = confirm(StopReason::Saturated, rules_for(440.0), 8);
        assert!(!holds && reason == StopReason::Saturated && detail.contains("not under the +5.0 %"), "{detail}");
        // Final numbers without a throughput cannot judge the gain.
        let mut gone = level(8, 0.0, 50.0);
        gone.throughput_tok_s = None;
        let (_, detail, holds) = confirm(StopReason::Saturated, rules(&gone, None, Some(&prev), &c, false), 8);
        assert!(!holds && detail.contains("cannot judge the saturated rule"), "{detail}");
        // A floor that no longer holds, and errors that do.
        let (_, detail, holds) = confirm(StopReason::StreamFloor, rules_for(600.0), 8);
        assert!(!holds && detail == "c8: per-stream decode p50 50.0 tok/s >= 20", "{detail}");
        let mut failed = level(8, 600.0, 50.0);
        failed.errors = 2;
        let (_, detail, holds) = confirm(StopReason::Errors, rules(&failed, None, Some(&prev), &c, false), 8);
        assert!(holds && detail == "c8: 2 request(s) failed", "{detail}");
    }

    #[test]
    fn the_knee_needs_a_bent_curve_and_the_peak_the_best_throughput() {
        let c = cfg();
        let mut levels = vec![level(1, 100.0, 100.0), level(2, 190.0, 95.0), level(4, 350.0, 88.0)];
        levels.push(level(8, 360.0, 45.0));
        assert_eq!(knee_and_peak(&levels, &c, StopReason::Saturated.bent()), (Some(4), None, Some(8)));
        // A refinement level that dipped does not turn the flat level above it into a gain.
        let mut refined = level(6, 330.0, 55.0);
        refined.refinement = true;
        levels.push(refined);
        assert_eq!(knee_and_peak(&levels, &c, StopReason::Saturated.bent()), (Some(4), None, Some(8)));
        // A curve that never bent has no knee: it lies above the highest clean level.
        assert_eq!(knee_and_peak(&levels, &c, StopReason::LevelsExhausted.bent()), (None, Some(8), Some(8)));
        assert_eq!(knee_and_peak(&levels, &c, StopReason::Budget.bent()), (None, Some(8), Some(8)));
        // A level with errors is neither knee nor peak; one under the stream floor is not the knee.
        let mut levels = vec![level(1, 100.0, 100.0), level(2, 190.0, 95.0), level(4, 400.0, 19.0)];
        assert_eq!(knee_and_peak(&levels, &c, StopReason::StreamFloor.bent()), (Some(2), None, Some(4)));
        levels[2].errors = 2;
        assert_eq!(knee_and_peak(&levels, &c, StopReason::StreamFloor.bent()), (Some(2), None, Some(2)));
        assert_eq!(knee_and_peak(&levels, &c, StopReason::Errors.bent()), (None, Some(2), Some(2)));
        assert_eq!(knee_and_peak(&[], &c, StopReason::Saturated.bent()), (None, None, None));
    }

    fn req(worker: usize, submit: f64, steps: &[f64], tokens: Option<u64>, end: Outcome) -> Req {
        let t = steps.last().copied().unwrap_or(submit);
        Req { worker, t_submit: submit, steps: steps.to_vec(), tokens, end: Some((t, end)) }
    }

    fn span(c: u32, workers: Vec<usize>, l1: f64, window: Option<(f64, f64)>) -> Span {
        Span {
            c,
            refinement: false,
            workers,
            l0: 0.0,
            l1,
            window,
            batches: 0,
            rse: None,
            preemptions: None,
            inconclusive: false,
            cut: None,
            vs: None,
        }
    }

    #[test]
    fn rates_count_decode_time_only_and_throughput_counts_everything() {
        let mut book = Book { reqs: Vec::new(), last_step: vec![0.0; 2] };
        // Worker 0: 2 tokens per frame, frames every second from 0 to 4 s.
        book.reqs.push(req(0, -0.5, &[0.0, 1.0, 2.0, 3.0, 4.0], Some(10), Outcome::Done { early: false }));
        // Worker 1: a request decoding over [0.5, 1.5], then a 2.5 s wait for the next one's first frame at 4 s
        // (queueing and prefill): closed without usage at the stop.
        book.reqs.push(req(1, -0.5, &[0.5, 1.0, 1.5], Some(6), Outcome::Done { early: false }));
        book.reqs.push(req(1, 1.5, &[4.0, 4.5], None, Outcome::Cancelled));
        assert_eq!(book.mean_tokens_per_frame(), Some(2.0));
        assert_eq!((book.window_tokens_per_frame(4.2, 5.0), book.window_tokens_per_frame(5.0, 6.0)), (None, None));
        let (l, tpf) = numbers(&book, &span(2, vec![0, 1], 5.0, Some((0.0, 5.0))), 5.0);
        assert_eq!(tpf, Tpf::Window(2.0));
        // Throughput: 5 + 3 + 2 frames at 2 tokens over 5 s.
        assert_eq!(l.throughput_tok_s, Some(4.0));
        // Worker 0 decodes 4 frames (after its first) over 4 s: 2 tok/s. Worker 1 decodes 2 + 1 frames over
        // 1 + 0.5 s: 4 tok/s, its 2.5 s gap left out. The aggregate is their sum, neither throughput nor p50 x 2.
        assert_eq!(
            (l.decode_tok_s_p50, l.decode_tok_s_p10, l.decode_aggregate_tok_s),
            (Some(3.0), Some(2.0), Some(6.0))
        );
        // TTFT counts the first generated frame of the request submitted inside the level: 4 - 1.5 s.
        assert_eq!((l.ttft_s_p50, l.requests, l.errors), (Some(2.5), 2, 0));
        // Without any usage in the sweep the rates stay unset rather than assume one token per frame.
        book.reqs.iter_mut().for_each(|r| r.tokens = None);
        let (l, tpf) = numbers(&book, &span(2, vec![0, 1], 5.0, Some((0.0, 5.0))), 5.0);
        assert_eq!((tpf, l.throughput_tok_s, l.decode_tok_s_p50, l.window_s), (Tpf::Unknown, None, None, 5.0));
    }

    #[test]
    fn a_window_without_usage_counts_the_sweep_mean() {
        let mut book = Book { reqs: Vec::new(), last_step: vec![0.0; 1] };
        book.reqs.push(req(0, 0.0, &[0.0, 1.0, 2.0], Some(9), Outcome::Done { early: false }));
        book.reqs.push(req(0, 2.0, &[3.0, 4.0, 5.0], None, Outcome::Cancelled));
        let (l, tpf) = numbers(&book, &span(1, vec![0], 6.0, Some((2.5, 5.5))), 6.0);
        assert_eq!((tpf, l.throughput_tok_s), (Tpf::Sweep(3.0), Some(3.0)));
    }

    #[test]
    fn failures_and_waits_are_attributed_to_their_level() {
        let mut book = Book { reqs: Vec::new(), last_step: vec![0.0; 3] };
        book.reqs.push(req(0, 0.0, &[0.5, 1.0], Some(2), Outcome::Done { early: true }));
        book.reqs.push(req(1, 0.2, &[], None, Outcome::Failed("HTTP 500".into())));
        // Still waiting for a first frame at the stop (5 s): it counts its 4 s wait.
        book.reqs.push(Req { worker: 2, t_submit: 1.0, steps: Vec::new(), tokens: None, end: None });
        assert_eq!(book.failures_since(0.0), 1);
        assert_eq!(book.failures_since(0.3), 0);
        let (l, _) = numbers(&book, &span(3, vec![0, 1, 2], 5.0, None), 5.0);
        assert_eq!((l.requests, l.errors, l.throughput_tok_s), (1, 1, None));
        assert_eq!((l.ttft_s_p50, l.ttft_s_p90), (Some(2.25), Some(4.0)));
        // A frame with no text (a special token) ends TTFT too, as in the cells.
        let book = Book {
            reqs: vec![req(0, 0.0, &[0.1, 0.6], Some(2), Outcome::Done { early: false })],
            last_step: vec![0.6],
        };
        assert_eq!(numbers(&book, &span(1, vec![0], 1.0, None), 1.0).0.ttft_s_p50, Some(0.1));
    }
}
