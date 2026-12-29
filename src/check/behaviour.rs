//! The opt-in behaviour layer (`check --behaviour`, `gate --behaviour`): what a server does to answers under
//! concurrency, which one-request probes never see. Every probe runs twice, at its concurrency and again one request
//! at a time (the control), and reports both, so a server that disagrees with itself without concurrency is not
//! blamed on it. Both runs send the same fixed prompts, so the control replays the concurrent run's own requests and
//! two builds see the same prompts; each run carries its own `cache_salt`, so neither reads the other's cache. Where
//! that isolation is not proven, the control may read what the concurrent run cached, and no disagreement is placed.
//!
//! * `count-churn` (N20): streams count 1..M exactly while short requests start and end around them.
//! * `two-turn-replay` (N21): a follow-up that resends turn 1's prompt and generated token IDs gives the same tokens
//!   from the prefix cache as cold; cache hits, token equality and logprob drift are reported apart.
//! * `decode-prefill` (N22): greedy generations scored teacher-forced by the same server; argmax agreement and the
//!   logprob drift between decode and prefill are reported apart.
//! * `greedy-repeat` (N23): bench's determinism prompt repeated in sequence, then repeated beside other greedy streams;
//!   the digest is the one a receipt records, and a fork alone is not blamed on load.
//!
//! Missing evidence is SKIP in auto mode, FAIL against a profile that declares a threshold for the probe and WARN
//! against one that declares none; a declared threshold missed in either run fails; disagreement without one warns.
//! `greedy-repeat` can still compare text when token IDs are refused: identical text is WARN at best (token-level
//! identity is unproven), while a missed `min_identical` fails.

use futures_util::stream::{self, StreamExt};
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

use super::{Ctx, Probe, run_probe};
use crate::bench::{determinism, patient};
use crate::http::{ApiError, Completion, SendOpts};
use crate::identity::{Entry, PROMPTS, PromptResult, compare_entry};
use crate::kl::parse_prompt_logprobs;
use crate::schema::{DecodePrefillConfig, Finding, Findings, Status, TwoTurnConfig};
use crate::workload::{filler, nonce};

const COUNT_ID: &str = "count-churn";
const COUNT_FIX: &str = "Find which streams break their count only beside other requests (batch-variant kernels, a \
                         near tie at the first answer token, state mixed between slots); a reference that misses \
                         some counts itself sets behaviour.count.min_exact from its own result.";

/// Every behaviour probe.
pub async fn run(ctx: &Ctx) -> Vec<Finding> {
    let mut f = Findings::new("behaviour");
    run_count(ctx, &mut f).await;
    run_two_turn(ctx, &mut f).await;
    run_decode_prefill(ctx, &mut f).await;
    run_repeat(ctx, &mut f).await;
    f.items
}

const CHAT: &str = "/chat/completions";

/// A greedy chat request with the profile's behaviour fields.
fn chat_request(ctx: &Ctx, max_tokens: u64, stream: bool) -> Map<String, Value> {
    let mut r = ctx.profile.behaviour.request.clone();
    r.insert("stream".into(), json!(stream));
    r.insert("temperature".into(), json!(0));
    r.insert("max_tokens".into(), json!(max_tokens));
    r
}

/// The request fields that carry a run's cache salt, when the server takes one.
fn salted(salt: Option<&str>) -> Map<String, Value> {
    salt.map(|s| ("cache_salt".to_string(), json!(s))).into_iter().collect()
}

/// Why the server refused a request, when it refused something the probe asked for (`asked`: evidence fields and, on
/// the completions route, a token-ID `prompt`) rather than the request itself: the route is absent (404, 405, 501), or
/// a one-token request with `asked` is refused while the same request without it is answered. The error's body is not
/// read: one that echoes the request names every field. None when the request itself failed (a prompt over the
/// window, say): that is the run's failure.
async fn lacks(c: &Ctx, path: &str, e: &ApiError, asked: &Map<String, Value>) -> Option<String> {
    match e.status() {
        Some(404 | 405 | 501) => return Some(format!("no {path} route ({e})")),
        Some(400 | 422) => {}
        _ => return None,
    }
    let short = |with: bool| async move {
        let mut extra: Map<String, Value> = match path {
            CHAT => chat_request(c, 1, false),
            _ => [("max_tokens", json!(1)), ("stream", json!(false))]
                .map(|(k, v)| (k.to_string(), v))
                .into_iter()
                .collect(),
        };
        if with {
            extra.extend(asked.clone());
        }
        match path {
            CHAT => c.client.chat(json!([{"role": "user", "content": "Say ok."}]), extra).await,
            _ => c.client.completions("Say ok.", extra).await,
        }
    };
    match short(true).await {
        Err(p) if matches!(p.status(), Some(400 | 422)) && short(false).await.is_ok() => {
            let names: Vec<&str> =
                asked.keys().map(|k| if k == "prompt" { "a token-ID prompt" } else { k.as_str() }).collect();
            Some(format!("{path} refuses {} ({e})", names.join(" or ")))
        }
        _ => None,
    }
}

/// What a run's `cache_salt` does to the prefix cache.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Salt {
    /// A fresh salt read none of another salt's blocks, and the same salt read its own.
    Isolates,
    /// Taken, but a resend under the same salt reported no cached tokens: the server reports none, or the prompt is
    /// shorter than one of its cache blocks.
    Unverified,
    /// A fresh salt read this many tokens cached under another.
    Ignored(u64),
    Refused,
}

impl Salt {
    /// A run's own salt: none when the server refuses or ignores it; an unverified one may still isolate.
    fn fresh(self) -> Option<String> {
        matches!(self, Salt::Isolates | Salt::Unverified).then(nonce)
    }
    fn isolates(self) -> bool {
        self == Salt::Isolates
    }
    fn label(self) -> &'static str {
        match self {
            Salt::Isolates => "isolates",
            Salt::Unverified => "unverified",
            Salt::Ignored(_) => "ignored",
            Salt::Refused => "refused",
        }
    }
    /// The detail's caveat when isolation is not proven.
    fn caveat(self) -> String {
        let why = match self {
            Salt::Isolates => return String::new(),
            Salt::Unverified => {
                "cache_salt isolation unverified (a resend under the same salt reported no cached tokens)".to_string()
            }
            Salt::Ignored(n) => format!("cache_salt ignored (a fresh salt read {n} tokens cached under another)"),
            Salt::Refused => "cache_salt refused".to_string(),
        };
        format!("; {why}, so the c1 control may have read what the concurrent run cached")
    }
}

/// Whether a run's `cache_salt` keeps it out of every other run's cache, from one prompt of a few cache blocks sent
/// under a fresh salt A, a fresh salt B, then A again: B must read none of it and A's resend must read it. The resend
/// shows the server reports cache hits at all: vLLM omits a zero `cached_tokens`, so B's silence alone proves nothing.
async fn salt_isolates(c: &Ctx) -> Result<Salt, ApiError> {
    // Its own prompt, the nonce first, so no earlier request shares a block of it past the chat template.
    let prompt = json!([{"role": "user", "content": format!("{} {}\n\nSay ok.", nonce(), filler(1024, &nonce()))}]);
    let (a, b) = (nonce(), nonce());
    let send = |salt: &str| {
        let mut req = chat_request(c, 1, false);
        req.extend(salted(Some(salt)));
        c.client.chat(prompt.clone(), req)
    };
    if let Err(e) = send(&a).await {
        return match lacks(c, CHAT, &e, &salted(Some(&a))).await {
            Some(_) => Ok(Salt::Refused),
            None => Err(e),
        };
    }
    let read = send(&b).await?.cached_tokens().unwrap_or(0);
    if read > 0 {
        return Ok(Salt::Ignored(read));
    }
    Ok(if send(&a).await?.cached_tokens().unwrap_or(0) > 0 { Salt::Isolates } else { Salt::Unverified })
}

/// A user turn of filler, a different length per stream so their decodes cross cache-block boundaries at different
/// steps, then the counting instruction. Fixed for a given `tag`, stream and count, so every run, and every build,
/// sends the same prompts.
fn count_prompt(tag: &str, stream: usize, to: u64) -> Value {
    let text = filler(64 + 96 * stream, &format!("{tag}-{stream}"));
    json!([{"role": "user", "content": format!(
        "{text}\n\nIgnore the text above. Count from 1 to {to}, one number per line, digits only, nothing else."
    )}])
}

/// The count matcher: the non-empty lines, and the first (0-based) that is not its own number.
pub fn match_count(text: &str) -> (usize, Option<usize>) {
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let bad = lines.iter().enumerate().position(|(k, l)| *l != (k + 1).to_string());
    (lines.len(), bad)
}

/// What one run found, sorted by what it does to the row.
#[derive(Default)]
struct Judged {
    /// Evidence the verdict needs that the server did not give.
    missing: Vec<String>,
    /// Declared thresholds missed.
    breached: Vec<String>,
    /// Disagreement where no threshold is declared.
    disagree: Vec<String>,
}

impl Judged {
    fn bad(&self) -> bool {
        !self.breached.is_empty() || !self.disagree.is_empty()
    }
    fn status(&self, ctx: &Ctx, declared: bool) -> Status {
        if !self.breached.is_empty() || (!self.missing.is_empty() && !ctx.auto && declared) {
            Status::Fail
        } else if !self.disagree.is_empty() {
            Status::Warn
        } else if !self.missing.is_empty() {
            if ctx.auto { Status::Skip } else { Status::Warn }
        } else {
            Status::Pass
        }
    }
}

/// Whose disagreement it is. Only two runs that both measured everything, each out of the other's cache (`isolated`),
/// can place it: a run with missing evidence says nothing about the other, a control that may have read the
/// concurrent run's cached state can inherit its fault, and a control that did not run says nothing at all.
fn blame(concurrent: &Judged, control: Option<&Judged>, isolated: bool) -> &'static str {
    match control {
        _ if !concurrent.bad() && !control.is_some_and(Judged::bad) => "",
        None => "; the c1 control did not run, so nothing is blamed on concurrency",
        Some(c) if !c.missing.is_empty() => "; the c1 control did not measure, so nothing is blamed on concurrency",
        Some(_) if !concurrent.missing.is_empty() => {
            "; the concurrent run did not measure, so nothing is blamed on concurrency"
        }
        Some(_) if !isolated => {
            "; the runs are not proven isolated from each other's cache, so nothing is blamed on concurrency or on c1"
        }
        Some(c) => match (concurrent.bad(), c.bad()) {
            (true, false) => "; only under concurrency: the c1 control agrees",
            (true, true) => "; at c1 too: the server disagrees with itself without concurrency",
            _ => "; at c1 only",
        },
    }
}

/// One row from a concurrent run and its control (None when it did not run): the verdict, then whose disagreement it
/// is.
fn verdict(
    ctx: &Ctx,
    declared: bool,
    concurrent: Judged,
    control: Option<Judged>,
    isolated: bool,
    measured: String,
) -> (Status, String) {
    let blame = blame(&concurrent, control.as_ref(), isolated);
    let control = control.unwrap_or_default();
    let status = Judged {
        missing: [concurrent.missing.clone(), control.missing.clone()].concat(),
        breached: [concurrent.breached.clone(), control.breached.clone()].concat(),
        disagree: [concurrent.disagree.clone(), control.disagree.clone()].concat(),
    }
    .status(ctx, declared);
    let mut why: Vec<String> = Vec::new();
    for j in [&concurrent, &control] {
        why.extend(j.breached.iter().chain(&j.disagree).cloned());
        why.extend(j.missing.iter().map(|m| format!("missing evidence: {m}")));
    }
    let why = if why.is_empty() { String::new() } else { format!("; {}", why.join("; ")) };
    (status, format!("{measured}{blame}{why}"))
}

/// One counting stream's result.
struct Counted {
    lines: usize,
    first_bad: Option<usize>,
    bad_text: Option<String>,
    exact: bool,
    completion_tokens: Option<u64>,
    finish: Option<String>,
}

/// Short requests sent around the counts.
#[derive(Default)]
struct Churn {
    workers: u32,
    done: u32,
    failed: u32,
}

struct CountRun {
    concurrency: usize,
    /// Each stream counts from 1 to this.
    to: u64,
    streams: Vec<Counted>,
    churn: Churn,
}

impl CountRun {
    fn exact(&self) -> usize {
        self.streams.iter().filter(|s| s.exact).count()
    }
    fn label(&self) -> String {
        format!("c{}", self.concurrency)
    }
    fn failing(&self) -> String {
        let shown: Vec<String> = (self.streams.iter().enumerate())
            .filter(|(_, s)| !s.exact)
            .map(|(i, s)| match (&s.first_bad, &s.bad_text) {
                (Some(at), Some(t)) => format!("stream {i} line {} reads {t:?}", at + 1),
                _ if s.lines as u64 > self.to => format!("stream {i} ran past {} to {} lines", self.to, s.lines),
                _ => format!(
                    "stream {i} stopped after {} lines (finish {})",
                    s.lines,
                    s.finish.as_deref().unwrap_or("none")
                ),
            })
            .collect();
        if shown.is_empty() { String::new() } else { format!(" ({})", shown.join(", ")) }
    }
    fn metrics(&self) -> Value {
        let streams: Vec<Value> = (self.streams.iter())
            .map(|s| {
                json!({"exact": s.exact, "lines": s.lines, "first_bad_line": s.first_bad.map(|b| b + 1),
                       "bad_text": s.bad_text, "completion_tokens": s.completion_tokens, "finish": s.finish})
            })
            .collect();
        json!({"concurrency": self.concurrency, "exact": self.exact(), "streams": streams,
               "churn": {"workers": self.churn.workers, "done": self.churn.done, "failed": self.churn.failed}})
    }
}

/// Keeps sending short requests of varying length, with the run's salt, until `stop`; returns (completed, failed).
async fn churn(c: Ctx, stop: CancellationToken, worker: usize, salt: Option<String>) -> (u32, u32) {
    let (mut done, mut failed) = (0, 0);
    let mut n = 0usize;
    while !stop.is_cancelled() && c.client.deadline.left().is_ok() {
        let text = filler(16 + (worker * 13 + n * 7) % 48, &format!("churn-{worker}-{n}"));
        let msgs = json!([{"role": "user", "content": format!("{text}\n\nSummarise the text above in one sentence.")}]);
        let max_tokens = 8 + ((worker * 7 + n * 13) % 48) as u64;
        let mut req = chat_request(&c, max_tokens, true);
        req.extend(salted(salt.as_deref()));
        let opts = SendOpts { stop: Some(stop.clone()), ..Default::default() };
        match c.client.chat_opts(msgs, req, opts).await {
            Ok(r) if r.cancelled => {}
            Ok(_) => done += 1,
            Err(_) => failed += 1,
        }
        n += 1;
    }
    (done, failed)
}

/// The counting `prompts` at `concurrency`, with `workers` churning beside them, every request carrying `salt`.
async fn count_run(
    c: &Ctx,
    prompts: &[Value],
    concurrency: usize,
    workers: u32,
    salt: Option<String>,
) -> Result<CountRun, ApiError> {
    let to = c.profile.behaviour.count.numbers as u64;
    let stop = CancellationToken::new();
    let churners: Vec<_> =
        (0..workers as usize).map(|w| tokio::spawn(churn(c.clone(), stop.clone(), w, salt.clone()))).collect();
    // Room for a few tokens per number and line break, and a short preamble.
    let mut req = chat_request(c, to * 6 + 256, true);
    req.extend(salted(salt.as_deref()));
    let results: Vec<Result<Completion, ApiError>> =
        stream::iter(prompts.to_vec()).map(|p| c.client.chat(p, req.clone())).buffered(concurrency).collect().await;
    stop.cancel();
    let mut churn = Churn { workers, ..Default::default() };
    for w in churners {
        if let Ok((done, failed)) = w.await {
            churn.done += done;
            churn.failed += failed;
        }
    }
    let mut streams = Vec::new();
    for r in results {
        let r = r?;
        let (lines, first_bad) = match_count(&r.message.content);
        let bad_text = first_bad
            .and_then(|b| r.message.content.lines().map(str::trim).filter(|l| !l.is_empty()).nth(b))
            .map(|l| crate::text::redact(&l.chars().take(40).collect::<String>()));
        streams.push(Counted {
            lines,
            first_bad,
            bad_text,
            exact: first_bad.is_none() && lines as u64 == to,
            completion_tokens: r.gen_tokens(),
            finish: r.finish.clone(),
        });
    }
    Ok(CountRun { concurrency, to, streams, churn })
}

fn judge_count(run: &CountRun, min_exact: Option<u32>) -> Judged {
    let mut j = Judged::default();
    let (exact, k) = (run.exact(), run.streams.len());
    match min_exact {
        Some(min) if exact < min as usize => {
            j.breached.push(format!("{}: {exact}/{k} exact, under min_exact {min}", run.label()))
        }
        None if exact < k => j.disagree.push(format!("{}: {exact}/{k} exact", run.label())),
        _ => {}
    }
    if run.churn.workers > 0 && run.churn.done == 0 {
        j.missing.push(format!(
            "{}: no churn request completed beside the counts ({} failed)",
            run.label(),
            run.churn.failed
        ));
    }
    j
}

pub async fn run_count(ctx: &Ctx, f: &mut Findings) {
    let c = ctx.clone();
    let fut = Box::pin(async move {
        let cfg = &c.profile.behaviour.count;
        let k = cfg.streams;
        let prompts: Vec<Value> = (0..k as usize).map(|i| count_prompt("count", i, cfg.numbers as u64)).collect();
        // Each run its own salt; without one proven to isolate, the control may read the prompts the concurrent run
        // cached, so neither run is blamed.
        let salt = salt_isolates(&c).await?;
        let concurrent = count_run(&c, &prompts, k as usize, cfg.churn, salt.fresh()).await?;
        let control = count_run(&c, &prompts, 1, 0, salt.fresh()).await?;
        let measured = format!(
            "{k} streams counting to {}: {} with {} churn workers ({} short requests done, {} failed): {}/{k} \
             exact{}; control c1: {}/{k} exact{}{}{}",
            cfg.numbers,
            concurrent.label(),
            concurrent.churn.workers,
            concurrent.churn.done,
            concurrent.churn.failed,
            concurrent.exact(),
            concurrent.failing(),
            control.exact(),
            control.failing(),
            salt.caveat(),
            cfg.min_exact.map_or_else(String::new, |m| format!("; min_exact {m}")),
        );
        let metrics = json!({"numbers": cfg.numbers, "min_exact": cfg.min_exact, "cache_salt": salt.label(),
                             "concurrent": concurrent.metrics(), "control": control.metrics()});
        let (status, detail) = verdict(
            &c,
            cfg.min_exact.is_some(),
            judge_count(&concurrent, cfg.min_exact),
            Some(judge_count(&control, cfg.min_exact)),
            salt.isolates(),
            measured,
        );
        Ok(Probe::new(status, detail, metrics))
    });
    run_probe(f, &ctx.client, COUNT_ID, "N20", COUNT_FIX, fut).await;
}

const TWO_TURN_ID: &str = "two-turn-replay";
const TWO_TURN_FIX: &str = "Find why a request that resends generated token IDs gets another output from the prefix \
                            cache than from a cold prefill: blocks written during decode (a recurrent-state \
                            checkpoint, a drafter's pages) restored wrong. A logprob drift with equal tokens is the \
                            same fault, smaller.";

/// Diverging streams named in a detail; the metrics keep every one.
const SHOWN: usize = 4;

/// One stream's follow-up, sent from the cache and cold.
struct Replayed {
    turn1_prompt: usize,
    turn1_output: usize,
    hot_cached: Option<u64>,
    cold_cached: Option<u64>,
    /// Cold (baseline) against cached (candidate), ranked and compared as `identity compare` does.
    same: PromptResult,
    drift: Drift,
}

/// One stream's logprob drift, cached against cold.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Drift {
    /// A send without logprobs or token IDs: missing evidence.
    Unread,
    /// The sends part at their first token: no position to compare, and token equality already reports the stream.
    Parted,
    /// The largest |logprob| difference over the token positions both sends share, and how many they share.
    Over(f64, usize),
}

impl Drift {
    /// (max |Δ|, positions) for the metrics: no positions when the sends part at once, neither when unread.
    fn shown(self) -> (Option<f64>, Option<usize>) {
        match self {
            Drift::Unread => (None, None),
            Drift::Parted => (None, Some(0)),
            Drift::Over(d, n) => (Some(d), Some(n)),
        }
    }
}

struct TwoTurnRun {
    concurrency: usize,
    streams: Vec<Replayed>,
    /// Why the run measured nothing: a refused field or route, or token IDs missing or short of the output.
    refused: Option<String>,
}

impl TwoTurnRun {
    fn label(&self) -> String {
        format!("c{}", self.concurrency)
    }
    fn equal(&self) -> usize {
        self.streams.iter().filter(|s| s.same.divergence.is_none()).count()
    }
    /// Streams whose cached send read past turn 1's prompt, into the blocks decode wrote.
    fn hits(&self) -> usize {
        self.streams.iter().filter(|s| s.hot_cached.is_some_and(|c| c > s.turn1_prompt as u64)).count()
    }
    /// Follow-up sends without `cached_tokens` (read as 0, which is what vLLM omits it for).
    fn unreported(&self) -> usize {
        self.streams.iter().map(|s| usize::from(s.hot_cached.is_none()) + usize::from(s.cold_cached.is_none())).sum()
    }
    fn counted(&self, d: Drift) -> usize {
        self.streams.iter().filter(|s| s.drift == d).count()
    }
    /// The largest drift over the streams whose sends share a position: (max, streams, positions); None when none do.
    fn drift(&self) -> Option<(f64, usize, usize)> {
        let over: Vec<(f64, usize)> = (self.streams.iter())
            .filter_map(|s| if let Drift::Over(d, n) = s.drift { Some((d, n)) } else { None })
            .collect();
        (!over.is_empty()).then(|| over.iter().fold((0.0, 0, 0), |(m, k, p), (d, n)| (f64::max(m, *d), k + 1, p + n)))
    }
    /// Why some streams have no drift, for the detail: empty when every stream has one.
    fn undrifted(&self) -> String {
        let why: Vec<String> =
            [(Drift::Unread, "without logprobs or token IDs"), (Drift::Parted, "parted at the first token")]
                .into_iter()
                .filter_map(|(d, what)| Some(self.counted(d)).filter(|k| *k > 0).map(|k| format!("{k} {what}")))
                .collect();
        if why.is_empty() { String::new() } else { format!(" ({})", why.join(", ")) }
    }
    fn summary(&self) -> String {
        if let Some(why) = &self.refused {
            return format!("{}: not measured ({why})", self.label());
        }
        let n = self.streams.len();
        let sum = |f: fn(&Replayed) -> u64| self.streams.iter().map(f).sum::<u64>();
        let hits = match self.unreported() {
            u if u == 2 * n => "not reported (no usage.prompt_tokens_details.cached_tokens)".to_string(),
            u => format!(
                "the cached sends read {} of {} turn-1 tokens, {}/{n} past turn 1's prompt, the cold sends {}{}",
                sum(|s| s.hot_cached.unwrap_or(0)),
                sum(|s| (s.turn1_prompt + s.turn1_output) as u64),
                self.hits(),
                sum(|s| s.cold_cached.unwrap_or(0)),
                if u > 0 { format!(" ({u} of {} sends not reported, read as 0)", 2 * n) } else { String::new() },
            ),
        };
        let mut diverged: Vec<String> = (self.streams.iter().enumerate())
            .filter_map(|(i, s)| {
                let d = s.same.divergence.as_ref()?;
                Some(format!("stream {i} {}", d.describe(&s.same.evidence, "cold", "cached")))
            })
            .collect();
        if diverged.len() > SHOWN {
            let more = diverged.len() - SHOWN;
            diverged.truncate(SHOWN);
            diverged.push(format!("{more} more in metrics"));
        }
        let drift = match self.drift() {
            Some((d, k, at)) => format!("max |Δ| {d:.4} over {k}/{n} streams and {at} positions{}", self.undrifted()),
            None => format!("not measured{}", self.undrifted()),
        };
        format!(
            "{}: cache hits: {hits}; tokens: cached = cold on {}/{n} streams{}; logprob drift cached vs cold: {drift}",
            self.label(),
            self.equal(),
            if diverged.is_empty() { String::new() } else { format!(" ({})", diverged.join("; ")) },
        )
    }
    fn metrics(&self) -> Value {
        let streams: Vec<Value> = (self.streams.iter())
            .map(|s| {
                let (max, at) = s.drift.shown();
                json!({"turn1_prompt": s.turn1_prompt, "turn1_output": s.turn1_output, "cached_tokens_hot": s.hot_cached,
                       "cached_tokens_cold": s.cold_cached, "hot_vs_cold": s.same, "max_abs_dlogprob": max,
                       "drift_positions": at})
            })
            .collect();
        let drift = self.drift();
        json!({"concurrency": self.concurrency, "refused": self.refused, "hits_past_prompt": self.hits(),
               "equal": self.equal(), "max_abs_dlogprob": drift.map(|d| d.0), "drift_streams": drift.map(|d| d.1),
               "drift_positions": drift.map(|d| d.2), "streams": streams})
    }
}

/// The follow-up's evidence fields: token IDs, logprobs and the cache salt.
fn follow_up_fields(salt: &str) -> Map<String, Value> {
    let mut m = salted(Some(salt));
    m.extend([("return_token_ids".to_string(), json!(true)), ("logprobs".to_string(), json!(1))]);
    m
}

/// The follow-up: turn 1's prompt and generated IDs on the completions route, greedy, with token IDs and logprobs;
/// under turn 1's salt it reads turn 1's cache, under a fresh one it is cold.
fn follow_up(c: &Ctx, ids: &[u64], salt: &str) -> Value {
    let mut b = follow_up_fields(salt);
    let tokens = c.profile.behaviour.two_turn.turn2_tokens;
    for (k, v) in [("model", json!(c.client.model)), ("prompt", json!(ids)), ("max_tokens", json!(tokens))] {
        b.insert(k.into(), v);
    }
    b.extend([("temperature".to_string(), json!(0)), ("stream".to_string(), json!(false))]);
    Value::Object(b)
}

/// The logprob drift between two sends over the token positions they share before they part.
fn drift(a: &Completion, b: &Completion) -> Drift {
    let (Some(x), Some(y), Some(ia), Some(ib)) = (a.logprob_values(), b.logprob_values(), &a.token_ids, &b.token_ids)
    else {
        return Drift::Unread;
    };
    let shared = ia.iter().zip(ib).take_while(|(p, q)| p == q).count();
    match shared.min(x.len()).min(y.len()) {
        _ if shared == 0 => Drift::Parted,
        0 => Drift::Unread,
        common => {
            Drift::Over(x[..common].iter().zip(&y[..common]).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max), common)
        }
    }
}

/// Whether a generation's token IDs cover every generated token, as `identity compare` requires: Err names the gap.
fn covered(r: &Completion, ids: &[u64]) -> Result<(), String> {
    match r.gen_tokens() {
        Some(m) if m == ids.len() as u64 => Ok(()),
        Some(m) => Err(format!("token IDs cover {} of {m} generated tokens", ids.len())),
        None => Err(format!("{} token IDs but no usage.completion_tokens to hold them to", ids.len())),
    }
}

/// Turn 1 of every prompt at `concurrency` under a salt of the run's own, then each follow-up from the cache (the same
/// salt) and cold (a fresh one).
async fn two_turn_run(c: &Ctx, prompts: &[Value], concurrency: usize) -> Result<TwoTurnRun, ApiError> {
    let cfg = &c.profile.behaviour.two_turn;
    let salt = nonce();
    let mut run = TwoTurnRun { concurrency, streams: Vec::new(), refused: None };
    // Asked to count further than its cap allows, turn 1 ends inside its count, so the follow-up continues it over
    // every token turn 1 generated: a chat re-render need not reproduce those IDs, and a prompt that leaves them
    // early never reads the blocks decode wrote. Not streamed, so no frame a parser swallows drops an ID.
    let mut asked = salted(Some(&salt));
    asked.insert("return_token_ids".into(), json!(true));
    let mut ask = chat_request(c, cfg.turn1_tokens, false);
    ask.extend(asked.clone());
    let turn1: Vec<Result<Completion, ApiError>> = stream::iter(prompts.to_vec())
        .map(|p| c.client.chat_opts(p, ask.clone(), patient(c)))
        .buffered(concurrency)
        .collect()
        .await;
    let mut turns = Vec::new();
    for r in turn1 {
        let r = match r {
            Ok(r) => r,
            Err(e) => match lacks(c, CHAT, &e, &asked).await {
                Some(why) => {
                    run.refused = Some(format!("turn 1: {why}"));
                    return Ok(run);
                }
                None => return Err(e),
            },
        };
        let ids = |v: &Option<Vec<u64>>| v.clone().filter(|v| !v.is_empty());
        let (Some(p), Some(g)) = (ids(&r.prompt_token_ids), ids(&r.token_ids)) else {
            run.refused = Some("turn 1 returned no prompt or generated token IDs (return_token_ids)".into());
            return Ok(run);
        };
        if let Err(gap) = covered(&r, &g) {
            run.refused = Some(format!("turn 1: {gap}"));
            return Ok(run);
        }
        turns.push((p.len(), g.len(), [p, g].concat()));
    }
    // Cached first, so the cached sends read turn 1's own blocks, not a cold send's prefill.
    let send = |bodies: Vec<Value>| {
        stream::iter(bodies)
            .map(|b| c.client.send("/completions", b, patient(c)))
            .buffered(concurrency)
            .collect::<Vec<Result<Completion, ApiError>>>()
    };
    let hot: Vec<Result<Completion, ApiError>> =
        send(turns.iter().map(|(_, _, ids)| follow_up(c, ids, &salt)).collect()).await;
    let cold: Vec<Result<Completion, ApiError>> =
        send(turns.iter().map(|(_, _, ids)| follow_up(c, ids, &nonce())).collect()).await;
    for ((prompt, output, ids), (hot, cold)) in turns.into_iter().zip(hot.into_iter().zip(cold)) {
        let (hot, cold) = match (hot, cold) {
            (Ok(h), Ok(k)) => (h, k),
            (Err(e), _) | (_, Err(e)) => {
                // The same evidence fields, and a token-ID prompt, on a one-token follow-up.
                let mut asked = follow_up_fields(&salt);
                asked.insert("prompt".into(), json!(ids[..ids.len().min(8)]));
                match lacks(c, "/completions", &e, &asked).await {
                    Some(why) => {
                        run.refused = Some(format!("the follow-up: {why}"));
                        return Ok(run);
                    }
                    None => return Err(e),
                }
            }
        };
        run.streams.push(Replayed {
            turn1_prompt: prompt,
            turn1_output: output,
            hot_cached: hot.cached_tokens(),
            cold_cached: cold.cached_tokens(),
            same: compare_entry(&Entry::of(TWO_TURN_ID, &cold), &Entry::of(TWO_TURN_ID, &hot)),
            drift: drift(&hot, &cold),
        });
    }
    Ok(run)
}

fn judge_two_turn(run: &TwoTurnRun, cfg: &TwoTurnConfig) -> Judged {
    let mut j = Judged::default();
    let label = run.label();
    if let Some(why) = &run.refused {
        j.missing.push(format!("{label}: {why}"));
        return j;
    }
    let n = run.streams.len();
    match run.unreported() {
        u if u == 2 * n => {
            j.missing.push(format!("{label}: no follow-up reports usage.prompt_tokens_details.cached_tokens"))
        }
        u if run.hits() < n => j.missing.push(format!(
            "{label}: {}/{n} cached sends read past turn 1's prompt into the blocks decode wrote{} (prefix caching \
             off, or blocks longer than turn 1's output: raise behaviour.two_turn.turn1_tokens)",
            run.hits(),
            if u > 0 {
                format!(", {u} of {} sends not reporting cached_tokens, read as 0", 2 * n)
            } else {
                String::new()
            },
        )),
        _ => {}
    }
    let cold: u64 = run.streams.iter().map(|s| s.cold_cached.unwrap_or(0)).sum();
    if cold > 0 {
        j.missing
            .push(format!("{label}: the cold sends read {cold} cached tokens (cache_salt ignored?): no cold baseline"));
    }
    if let Some(s) = run.streams.iter().find(|s| s.same.evidence != "token_ids") {
        j.missing.push(format!("{label}: the follow-ups compare on {}, not on token IDs", s.same.evidence));
    }
    let equal = run.equal();
    match cfg.min_equal {
        Some(m) if equal < m as usize => j.breached.push(format!("{label}: {equal}/{n} equal, under min_equal {m}")),
        None if equal < n => j.disagree.push(format!("{label}: {equal}/{n} equal")),
        _ => {}
    }
    // Held to the streams that measured one; a stream that parted at its first token has none, and equality reports it.
    if let Some(max) = cfg.max_drift {
        let unread = run.counted(Drift::Unread);
        if unread > 0 {
            j.missing.push(format!(
                "{label}: no logprob drift to hold to max_drift on {unread}/{n} streams (no follow-up logprobs or token IDs)"
            ));
        }
        if let Some((d, ..)) = run.drift().filter(|d| d.0 > max) {
            j.breached.push(format!("{label}: max |Δ logprob| {d:.4} over max_drift {max}"));
        }
    }
    j
}

pub async fn run_two_turn(ctx: &Ctx, f: &mut Findings) {
    let c = ctx.clone();
    let fut = Box::pin(async move {
        let cfg = &c.profile.behaviour.two_turn;
        let prompts: Vec<Value> =
            (0..cfg.streams as usize).map(|i| count_prompt("two-turn", i, cfg.turn1_tokens)).collect();
        let concurrent = two_turn_run(&c, &prompts, cfg.streams as usize).await?;
        // A server that refuses the evidence refuses it at concurrency 1 too.
        let control = match concurrent.refused {
            None => Some(two_turn_run(&c, &prompts, 1).await?),
            Some(_) => None,
        };
        let measured = format!(
            "{} streams, turn 1 up to {} tokens, follow-ups of {}: {}; control {}{}{}",
            cfg.streams,
            cfg.turn1_tokens,
            cfg.turn2_tokens,
            concurrent.summary(),
            control.as_ref().map_or_else(|| "c1: not run".to_string(), TwoTurnRun::summary),
            cfg.min_equal.map_or_else(String::new, |m| format!("; min_equal {m}")),
            cfg.max_drift.map_or_else(String::new, |m| format!("; max_drift {m}")),
        );
        let metrics = json!({"turn1_tokens": cfg.turn1_tokens, "turn2_tokens": cfg.turn2_tokens,
                             "min_equal": cfg.min_equal, "max_drift": cfg.max_drift,
                             "concurrent": concurrent.metrics(), "control": control.as_ref().map(TwoTurnRun::metrics)});
        let declared = cfg.min_equal.is_some() || cfg.max_drift.is_some();
        let control = control.as_ref().map(|r| judge_two_turn(r, cfg));
        // Each run's own salt needs no proof here: a cold send that read cached tokens is already missing evidence.
        let (status, detail) = verdict(&c, declared, judge_two_turn(&concurrent, cfg), control, true, measured);
        Ok(Probe::new(status, detail, metrics))
    });
    run_probe(f, &ctx.client, TWO_TURN_ID, "N21", TWO_TURN_FIX, fut).await;
}

const DECODE_ID: &str = "decode-prefill";
const DECODE_FIX: &str = "Find why decode emits tokens, or logprobs, that the same server's prefill does not compute \
                          for them: a finite wrong state on the decode path (a missed state replay under speculative \
                          decoding, a stale KV page). A correct engine is close, never exact: set the thresholds from \
                          a reference build's own run.";
/// Advisory limits when the profile declares none, as prefill-contention's floor: another reduction order or a
/// quantized KV cache stays well inside them, a wrong decode state does not.
const ADVISORY_MIN_AGREEMENT: f64 = 0.9;
const ADVISORY_MAX_MEAN_DRIFT: f64 = 0.1;

/// One generation scored teacher-forced.
struct Scored {
    tokens: usize,
    /// Generated tokens that are the prefill's argmax at their position.
    agree: usize,
    first_disagree: Option<usize>,
    /// |decode logprob - prefill logprob| per generated token; None without one decode logprob per token.
    drifts: Option<Vec<f64>>,
}

struct DecodeRun {
    concurrency: usize,
    requests: Vec<Scored>,
    /// Why the run measured nothing: a refused field or route, no token IDs, no prompt logprobs.
    refused: Option<String>,
}

impl DecodeRun {
    fn label(&self) -> String {
        format!("c{}", self.concurrency)
    }
    fn totals(&self) -> (usize, usize) {
        (self.requests.iter().map(|r| r.agree).sum(), self.requests.iter().map(|r| r.tokens).sum())
    }
    fn agreement(&self) -> Option<f64> {
        let (agree, tokens) = self.totals();
        (tokens > 0).then_some(agree as f64 / tokens as f64)
    }
    /// (mean, max) |Δ logprob| over every generated token; None when a request lacked decode logprobs.
    fn drift(&self) -> Option<(f64, f64)> {
        let all = self.requests.iter().map(|r| r.drifts.clone()).collect::<Option<Vec<_>>>()?.concat();
        let mean = all.iter().sum::<f64>() / all.len().max(1) as f64;
        (!all.is_empty()).then(|| (mean, all.iter().copied().fold(0.0, f64::max)))
    }
    fn summary(&self) -> String {
        if let Some(why) = &self.refused {
            return format!("{}: not measured ({why})", self.label());
        }
        let (agree, tokens) = self.totals();
        let forks = self.requests.iter().filter(|r| r.first_disagree.is_some()).count();
        let drift = self.drift().map_or_else(
            || "not returned (no decode logprobs)".to_string(),
            |(mean, max)| format!("mean {mean:.4}, max {max:.4} nats"),
        );
        format!(
            "{}: argmax agreement {agree}/{tokens} tokens ({:.1} %, {forks}/{} requests with a disagreement); logprob \
             drift decode vs prefill: {drift}",
            self.label(),
            100.0 * self.agreement().unwrap_or(0.0),
            self.requests.len(),
        )
    }
    fn metrics(&self) -> Value {
        let requests: Vec<Value> = (self.requests.iter())
            .map(|r| {
                let drift = r.drifts.as_ref().map(|d| {
                    json!({"mean": d.iter().sum::<f64>() / d.len().max(1) as f64,
                           "max": d.iter().copied().fold(0.0, f64::max)})
                });
                json!({"tokens": r.tokens, "agree": r.agree, "first_disagree": r.first_disagree, "drift": drift})
            })
            .collect();
        let (mean, max) = self.drift().unzip();
        json!({"concurrency": self.concurrency, "refused": self.refused, "agreement": self.agreement(),
               "mean_abs_dlogprob": mean, "max_abs_dlogprob": max, "requests": requests})
    }
}

/// The fixed prompts' generations at `concurrency`, under the run's `salt` when the server takes one, then each scored
/// teacher-forced, one at a time, under a fresh salt so prefill computes every position.
async fn decode_run(
    c: &Ctx,
    prompts: &[Value],
    concurrency: usize,
    salt: Option<String>,
) -> Result<DecodeRun, ApiError> {
    let cfg = &c.profile.behaviour.decode_prefill;
    let mut run = DecodeRun { concurrency, requests: Vec::new(), refused: None };
    let mut asked = salted(salt.as_deref());
    for (k, v) in [("return_token_ids", json!(true)), ("logprobs", json!(true)), ("top_logprobs", json!(1))] {
        asked.insert(k.into(), v);
    }
    // Not streamed, so no frame a parser swallows drops a token from the IDs or the logprobs.
    let mut ask = chat_request(c, cfg.max_tokens, false);
    ask.extend(asked.clone());
    let generated: Vec<Result<Completion, ApiError>> = stream::iter(prompts.to_vec())
        .map(|p| c.client.chat_opts(p, ask.clone(), patient(c)))
        .buffered(concurrency)
        .collect()
        .await;
    let mut outputs = Vec::new();
    for r in generated {
        let r = match r {
            Ok(r) => r,
            Err(e) => match lacks(c, CHAT, &e, &asked).await {
                Some(why) => {
                    run.refused = Some(format!("the generation: {why}"));
                    return Ok(run);
                }
                None => return Err(e),
            },
        };
        let ids = |v: &Option<Vec<u64>>| v.clone().filter(|v| !v.is_empty());
        let (Some(p), Some(g)) = (ids(&r.prompt_token_ids), ids(&r.token_ids)) else {
            run.refused = Some("no prompt or generated token IDs (return_token_ids)".into());
            return Ok(run);
        };
        if let Err(gap) = covered(&r, &g) {
            run.refused = Some(format!("the generation: {gap}"));
            return Ok(run);
        }
        outputs.push((p, g, r.logprob_values()));
    }
    for (prompt, output, decode) in outputs {
        // The prompt and the generated tokens as one prompt: prefill computes every position, as kl does.
        let ids = [prompt.as_slice(), output.as_slice()].concat();
        let mut asked = salted(salt.is_some().then(nonce).as_deref());
        asked.insert("prompt_logprobs".into(), json!(1));
        let mut body = asked.clone();
        for (k, v) in [("model", json!(c.client.model)), ("prompt", json!(ids)), ("max_tokens", json!(1))] {
            body.insert(k.into(), v);
        }
        body.extend([("temperature".to_string(), json!(0)), ("stream".to_string(), json!(false))]);
        let scored = match c.client.post_json("/completions", &Value::Object(body)).await {
            Ok(v) => v,
            Err(e) => {
                asked.insert("prompt".into(), json!(ids[..ids.len().min(8)]));
                match lacks(c, "/completions", &e, &asked).await {
                    Some(why) => {
                        run.refused = Some(format!("the teacher-forced scoring: {why}"));
                        return Ok(run);
                    }
                    None => return Err(e),
                }
            }
        };
        let positions = parse_prompt_logprobs(&scored, 1, Some(&ids)).filter(|p| p.len() == ids.len());
        let Some(at) = positions.map(|p| p[prompt.len()..].to_vec()) else {
            run.refused = Some("no prompt_logprobs over the prompt and the generated tokens".into());
            return Ok(run);
        };
        let Some(prefill) = at.iter().map(|p| p.logprob).collect::<Option<Vec<f64>>>() else {
            run.refused = Some("prompt_logprobs left a generated token without its own logprob".into());
            return Ok(run);
        };
        let agrees: Vec<bool> =
            at.iter().zip(&output).map(|(p, t)| p.top.first().and_then(|a| a.id) == Some(*t)).collect();
        let drifts = decode
            .filter(|d| d.len() == output.len())
            .map(|d| d.iter().zip(&prefill).map(|(a, b)| (a - b).abs()).collect());
        run.requests.push(Scored {
            tokens: output.len(),
            agree: agrees.iter().filter(|a| **a).count(),
            first_disagree: agrees.iter().position(|a| !a),
            drifts,
        });
    }
    Ok(run)
}

fn judge_decode(run: &DecodeRun, cfg: &DecodePrefillConfig) -> Judged {
    let mut j = Judged::default();
    let label = run.label();
    if let Some(why) = &run.refused {
        j.missing.push(format!("{label}: {why}"));
        return j;
    }
    let n = run.requests.len();
    let unscored = run.requests.iter().filter(|r| r.drifts.is_none()).count();
    if unscored > 0 {
        j.missing.push(format!(
            "{label}: decode logprobs absent, or not one per generated token, on {unscored}/{n} requests"
        ));
    }
    if let Some(a) = run.agreement() {
        match cfg.min_agreement {
            Some(m) if a < m => j.breached.push(format!("{label}: agreement {a:.3} under min_agreement {m}")),
            None if a < ADVISORY_MIN_AGREEMENT => {
                j.disagree.push(format!("{label}: agreement {a:.3} under the advisory {ADVISORY_MIN_AGREEMENT}"))
            }
            _ => {}
        }
    }
    if let Some((mean, max)) = run.drift() {
        match cfg.max_mean_drift {
            Some(m) if mean > m => j.breached.push(format!("{label}: mean drift {mean:.4} over max_mean_drift {m}")),
            None if mean > ADVISORY_MAX_MEAN_DRIFT => {
                j.disagree.push(format!("{label}: mean drift {mean:.4} over the advisory {ADVISORY_MAX_MEAN_DRIFT}"))
            }
            _ => {}
        }
        if let Some(m) = cfg.max_drift.filter(|m| max > *m) {
            j.breached.push(format!("{label}: max drift {max:.4} over max_drift {m}"));
        }
    }
    j
}

pub async fn run_decode_prefill(ctx: &Ctx, f: &mut Findings) {
    let c = ctx.clone();
    let fut = Box::pin(async move {
        let cfg = &c.profile.behaviour.decode_prefill;
        let prompts: Vec<Value> = (0..cfg.requests as usize)
            .map(|i| json!([{"role": "user", "content": format!("{} (variant {i})", PROMPTS[i % PROMPTS.len()].1)}]))
            .collect();
        let salt = salt_isolates(&c).await?;
        let concurrent = decode_run(&c, &prompts, cfg.requests as usize, salt.fresh()).await?;
        let control = match concurrent.refused {
            None => Some(decode_run(&c, &prompts, 1, salt.fresh()).await?),
            Some(_) => None,
        };
        let declared = [cfg.min_agreement, cfg.max_mean_drift, cfg.max_drift].iter().any(Option::is_some);
        let limits: Vec<String> = [
            ("min_agreement", cfg.min_agreement),
            ("max_mean_drift", cfg.max_mean_drift),
            ("max_drift", cfg.max_drift),
        ]
        .iter()
        .filter_map(|(k, v)| v.map(|v| format!("; {k} {v}")))
        .collect();
        let measured = format!(
            "{} requests of up to {} tokens: {}; control {}{}{}",
            cfg.requests,
            cfg.max_tokens,
            concurrent.summary(),
            control.as_ref().map_or_else(|| "c1: not run".to_string(), DecodeRun::summary),
            salt.caveat(),
            limits.concat(),
        );
        let metrics = json!({"max_tokens": cfg.max_tokens, "min_agreement": cfg.min_agreement, "cache_salt": salt.label(),
                             "max_mean_drift": cfg.max_mean_drift, "max_drift": cfg.max_drift,
                             "concurrent": concurrent.metrics(), "control": control.as_ref().map(DecodeRun::metrics)});
        let control = control.as_ref().map(|r| judge_decode(r, cfg));
        let (status, detail) =
            verdict(&c, declared, judge_decode(&concurrent, cfg), control, salt.isolates(), measured);
        Ok(Probe::new(status, detail, metrics))
    });
    run_probe(f, &ctx.client, DECODE_ID, "N22", DECODE_FIX, fut).await;
}

const REPEAT_ID: &str = "greedy-repeat";
const REPEAT_FIX: &str = "Find why greedy output repeats one request at a time but changes beside other streams: a \
                          batch-variant kernel, a sampler that ignores temperature 0, or state mixed between slots. \
                          Compare the alone run with the loaded one; a build that forks alone is not blamed on load, \
                          and no bench.reference_digest is recorded until a build keeps it.";

/// One send of the determinism prompt: both digests, the entry `identity compare` would diff, and its finish.
struct Sent {
    /// `token_ids:sha256:…` when the completion carried output token IDs.
    digest_ids: Option<String>,
    /// `text:sha256:…` over reasoning and answer.
    digest_text: String,
    entry: Entry,
    terminal: bool,
}

impl Sent {
    fn of(c: &Completion) -> Self {
        Sent {
            digest_ids: c.token_ids.as_deref().filter(|t| !t.is_empty()).map(determinism::digest_ids),
            digest_text: determinism::digest_text(c),
            entry: Entry::of(REPEAT_ID, c),
            terminal: c.terminal_ok(),
        }
    }
    fn digest(&self, evidence: &str) -> &str {
        match evidence {
            "token_ids" => self.digest_ids.as_deref().unwrap_or(""),
            _ => &self.digest_text,
        }
    }
}

/// One run of the determinism prompt: its target sends.
struct RepeatRun {
    sends: Vec<Sent>,
}

fn digests(run: &RepeatRun, evidence: &str) -> Vec<String> {
    run.sends.iter().map(|s| s.digest(evidence).to_string()).collect()
}

/// How many rounds carry the run's first digest.
fn identical(digests: &[String]) -> usize {
    digests.iter().filter(|d| **d == digests[0]).count()
}

fn distinct(digests: &[String]) -> usize {
    let mut seen: Vec<&str> = digests.iter().map(String::as_str).collect();
    seen.sort_unstable();
    seen.dedup();
    seen.len()
}

/// The determinism prompt (`i == 0`), or a mixed-length / mixed-entropy distractor (`i > 0`) fixed for the run.
/// Varying prompt length and compressibility across slots intentionally triggers ragged per-step acceptance lengths
/// under batched speculative decoding / MTP (arXiv:2510.22876), catching position-ID / KV-slot desync while keeping
/// every prompt compact enough for small test windows.
fn repeat_prompt(i: u32) -> Value {
    let content = if i == 0 {
        determinism::PROMPT.to_string()
    } else {
        match i % 3 {
            // Short, highly predictable counting prompt -> high draft acceptance length.
            1 => format!("Count from 1 to 30 separated by spaces, digits only. (slot {i})"),
            // Medium varied-vocabulary filler -> lower draft acceptance length & distinct prefill depth.
            2 => format!(
                "{}\n\nSummarize the three main terms above in one short sentence. (slot {i})",
                filler(32 + (i as usize % 4) * 6, &format!("ragged-{i}"))
            ),
            // Compact structured JSON prompt -> mid-length prefix distinct from slots 0, 1, 2.
            _ => format!(
                "Return JSON with keys slot={i}, items=[1,2,3], status=\"ok\", and a 5-word note about TCP congestion."
            ),
        }
    };
    json!([{"role": "user", "content": content}])
}

async fn repeat_send(c: &Ctx, messages: Value, request: &Map<String, Value>) -> Result<Sent, ApiError> {
    let r = c.client.chat_opts(messages, request.clone(), patient(c)).await?;
    Ok(Sent::of(&r))
}

/// The greedy request and its first completion, decided once: `return_token_ids` when the server answers it, else the
/// plain request, so every round and distractor sends the same body and the evidence kind cannot drift.
async fn repeat_request(c: &Ctx) -> Result<(Map<String, Value>, Sent), ApiError> {
    let mut with_ids = determinism::greedy_request(c);
    with_ids.insert("return_token_ids".into(), json!(true));
    match c.client.chat_opts(repeat_prompt(0), with_ids.clone(), patient(c)).await {
        Ok(r) => Ok((with_ids, Sent::of(&r))),
        Err(e) if matches!(e.status(), Some(400 | 422)) => {
            let request = determinism::greedy_request(c);
            let r = c.client.chat_opts(repeat_prompt(0), request.clone(), patient(c)).await?;
            Ok((request, Sent::of(&r)))
        }
        Err(e) => Err(e),
    }
}

/// `rounds` sends in sequence; the first is the negotiation's own completion.
async fn repeat_alone(c: &Ctx, request: &Map<String, Value>, first: Sent, rounds: u32) -> Result<RepeatRun, ApiError> {
    let mut sends = vec![first];
    for _ in 1..rounds {
        sends.push(repeat_send(c, repeat_prompt(0), request).await?);
    }
    Ok(RepeatRun { sends })
}

/// `rounds` batches of `streams` requests each, the determinism prompt first, decoded together.
async fn repeat_loaded(
    c: &Ctx,
    request: &Map<String, Value>,
    rounds: u32,
    streams: u32,
) -> Result<RepeatRun, ApiError> {
    let mut sends = Vec::new();
    for _ in 0..rounds {
        let bodies: Vec<Value> = (0..streams).map(repeat_prompt).collect();
        let sent: Vec<Result<Sent, ApiError>> =
            stream::iter(bodies).map(|m| repeat_send(c, m, request)).buffered(streams as usize).collect().await;
        let mut it = sent.into_iter();
        // The target is first; a distractor's refused request is the run's failure too.
        let target = it.next().expect("streams is at least 2")?;
        for other in it {
            other?;
        }
        sends.push(target);
    }
    Ok(RepeatRun { sends })
}

fn first_divergence(a: &Sent, b: &Sent, a_label: &str, b_label: &str) -> String {
    let p = compare_entry(&a.entry, &b.entry);
    match &p.divergence {
        Some(d) => format!("{a_label} vs {b_label}: {}", d.describe(&p.evidence, a_label, b_label)),
        None => format!("{a_label} vs {b_label}: identical on {}", p.evidence),
    }
}

pub async fn run_repeat(ctx: &Ctx, f: &mut Findings) {
    let c = ctx.clone();
    let fut = Box::pin(async move {
        let cfg = &c.profile.behaviour.repeat;
        let (request, first) = repeat_request(&c).await?;
        // Both runs always measure: one run's fork never hides the other's numbers.
        let alone = repeat_alone(&c, &request, first, cfg.rounds).await?;
        let loaded = repeat_loaded(&c, &request, cfg.rounds, cfg.streams).await?;
        let all = || alone.sends.iter().chain(loaded.sends.iter());
        let evidence = if all().all(|s| s.digest_ids.is_some()) { "token_ids" } else { "text" };
        let alone_digests = digests(&alone, evidence);
        let loaded_digests = digests(&loaded, evidence);
        let (alone_distinct, loaded_distinct) = (distinct(&alone_digests), distinct(&loaded_digests));
        let (alone_identical, loaded_identical) = (identical(&alone_digests), identical(&loaded_digests));
        let alone_ok = alone_distinct == 1;
        let loaded_ok = loaded_distinct == 1;
        let same = alone_ok && loaded_ok && alone_digests[0] == loaded_digests[0];

        let mut breached = Vec::new();
        if let Some(m) = cfg.min_identical {
            if alone_identical < m as usize {
                breached.push(format!("alone c1: {alone_identical}/{} identical, under min_identical {m}", cfg.rounds));
            }
            if loaded_identical < m as usize {
                breached.push(format!(
                    "loaded c{}: {loaded_identical}/{} identical, under min_identical {m}",
                    cfg.streams, cfg.rounds
                ));
            }
        }
        let mut disagree = Vec::new();
        if !alone_ok {
            disagree.push(format!(
                "alone c1: {alone_distinct} distinct digest(s) over {} rounds (not repeatable at concurrency 1)",
                cfg.rounds
            ));
        }
        if !loaded_ok {
            disagree.push(format!(
                "loaded c{}: {loaded_distinct} distinct digest(s) over {} rounds",
                cfg.streams, cfg.rounds
            ));
        }
        if alone_ok && loaded_ok && !same {
            disagree.push("the loaded digest differs from the alone one".into());
        }
        let mut weak = Vec::new();
        if evidence == "text" {
            weak.push("no output token IDs were returned, so token-level identity is unproven".into());
        }
        let non_terminal = all().filter(|s| !s.terminal).count();
        if non_terminal > 0 {
            weak.push(format!("{non_terminal} greedy completion(s) ended without a terminal finish"));
        }

        let reference = c.profile.bench.reference_digest.clone();
        let matches_reference = reference
            .as_ref()
            .filter(|r| determinism::evidence_of(r) == Some(evidence))
            .map(|r| *r == alone_digests[0]);
        let reference_note = match (&reference, matches_reference) {
            (None, _) => String::new(),
            (Some(_), Some(true)) => "; matching bench.reference_digest".to_string(),
            (Some(_), Some(false)) => "; differs from bench.reference_digest".to_string(),
            (Some(r), None) => format!(
                "; bench.reference_digest names {} evidence, not {evidence}, so it is not comparable",
                determinism::evidence_of(r).unwrap_or("unnamed")
            ),
        };
        let blame = if !alone_ok {
            "; the alone run is not repeatable at concurrency 1, so nothing is blamed on load"
        } else if !loaded_ok {
            "; the loaded run is not repeatable beside other streams"
        } else if !same {
            "; the loaded digest differs from the alone one, so load changed it"
        } else {
            ""
        };
        let comparison = if !alone_ok {
            "not comparable (the alone run does not repeat)"
        } else if !loaded_ok {
            "differs (the loaded run does not repeat)"
        } else if same {
            "matches the alone digest"
        } else {
            "differs from the alone digest"
        };

        // The first pair that differs, named as `identity compare` names it.
        let mut divergences = Vec::new();
        if let Some(k) = (0..alone_digests.len()).find(|k| alone_digests[*k] != alone_digests[0]) {
            divergences.push(first_divergence(
                &alone.sends[k],
                &alone.sends[0],
                &format!("alone round {k}"),
                "alone round 0",
            ));
        }
        if let Some(k) = (0..loaded_digests.len()).find(|k| loaded_digests[*k] != loaded_digests[0]) {
            divergences.push(first_divergence(
                &loaded.sends[k],
                &loaded.sends[0],
                &format!("loaded round {k}"),
                "loaded round 0",
            ));
        }
        if alone_ok && loaded_ok && !same {
            divergences.push(first_divergence(&loaded.sends[0], &alone.sends[0], "loaded", "alone"));
        }

        let advisory = c.profile.bench.determinism_advisory.clone();
        let mut why: Vec<String> = breached.iter().chain(&disagree).chain(&weak).cloned().collect();
        let status = if !breached.is_empty() {
            match &advisory {
                Some(r) => {
                    why.push(format!("advisory by the profile (bench.determinism_advisory: {r})"));
                    Status::Warn
                }
                None => Status::Fail,
            }
        } else if !disagree.is_empty() || !weak.is_empty() {
            if let Some(r) = &advisory
                && !disagree.is_empty()
            {
                why.push(format!("advisory by the profile (bench.determinism_advisory: {r})"));
            }
            Status::Warn
        } else {
            Status::Pass
        };

        let mut detail = format!(
            "{} greedy rounds of the determinism prompt: alone c1 {} distinct digest(s), {alone_identical}/{} identical; \
             loaded c{} {} distinct, {loaded_identical}/{} identical; evidence {evidence}; loaded digest {comparison}\
             {reference_note}{blame}",
            cfg.rounds, alone_distinct, cfg.rounds, cfg.streams, loaded_distinct, cfg.rounds,
        );
        if !why.is_empty() {
            detail += &format!("; {}", why.join("; "));
        }
        if !divergences.is_empty() {
            detail += &format!("; {}", divergences.join("; "));
        }
        let metrics = json!({
            "rounds": cfg.rounds, "streams": cfg.streams, "min_identical": cfg.min_identical,
            "evidence": evidence,
            "ragged_batch": true,
            "alone": {"concurrency": 1, "digests": alone_digests, "distinct": alone_distinct,
                      "identical": alone_identical},
            "loaded": {"concurrency": cfg.streams, "digests": loaded_digests, "distinct": loaded_distinct,
                       "identical": loaded_identical},
            "loaded_equals_alone": same,
            "divergences": divergences,
            "reference_digest": reference, "matches_reference": matches_reference,
        });
        Ok(Probe::new(status, detail, metrics))
    });
    run_probe(f, &ctx.client, REPEAT_ID, "N23", REPEAT_FIX, fut).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_count_matcher_names_the_first_wrong_line() {
        assert_eq!(match_count("1\n2\n3\n"), (3, None));
        assert_eq!(match_count(" 1\n\n2 \n3"), (3, None));
        assert_eq!(match_count("1\n2\n4\n5"), (4, Some(2)));
        assert_eq!(match_count("I will not count that far."), (1, Some(0)));
        assert_eq!(match_count(""), (0, None));
    }

    #[test]
    fn a_count_that_runs_past_its_end_says_so() {
        let counted = |lines, finish: &str| Counted {
            lines,
            first_bad: None,
            bad_text: None,
            exact: false,
            completion_tokens: None,
            finish: Some(finish.into()),
        };
        let streams = vec![counted(61, "stop"), counted(30, "length")];
        let run = CountRun { concurrency: 4, to: 60, streams, churn: Churn::default() };
        assert_eq!(
            run.failing(),
            " (stream 0 ran past 60 to 61 lines, stream 1 stopped after 30 lines (finish length))"
        );
    }

    #[test]
    fn drift_is_taken_only_over_shared_positions() {
        let sent = |ids: Option<Vec<u64>>, lp: &[f64]| Completion {
            token_ids: ids,
            logprobs: Some(
                lp.iter()
                    .map(|&l| crate::http::TokenLogprob { token: String::new(), logprob: Some(l), top: Vec::new() })
                    .collect(),
            ),
            ..Default::default()
        };
        let a = sent(Some(vec![1, 2, 3]), &[-0.1, -0.2, -0.3]);
        let Drift::Over(d, 2) = drift(&a, &sent(Some(vec![1, 2, 9]), &[-0.1, -0.5, -0.9])) else { panic!() };
        assert!((d - 0.3).abs() < 1e-9, "{d}");
        // Sends that part at their first token have no drift, not a drift of 0; one without token IDs is unread.
        assert_eq!(drift(&a, &sent(Some(vec![9, 2, 3]), &[-0.1, -0.2, -0.3])), Drift::Parted);
        assert_eq!(drift(&a, &sent(None, &[-0.1, -0.2, -0.3])), Drift::Unread);
        assert_eq!(drift(&a, &Completion { token_ids: Some(vec![1, 2, 3]), ..Default::default() }), Drift::Unread);
    }

    #[test]
    fn a_declared_max_drift_holds_the_streams_that_measured() {
        let stream = |drift| Replayed {
            turn1_prompt: 10,
            turn1_output: 20,
            hot_cached: Some(16),
            cold_cached: Some(0),
            same: PromptResult {
                name: TWO_TURN_ID.into(),
                result: "identical".into(),
                evidence: "token_ids".into(),
                units: 8,
                divergence: None,
            },
            drift,
        };
        let run = |drifts: &[Drift]| TwoTurnRun {
            concurrency: 4,
            streams: drifts.iter().copied().map(stream).collect(),
            refused: None,
        };
        let held = |max| TwoTurnConfig { max_drift: Some(max), ..Default::default() };
        // One stream parted at its first token: the others' drift is still the run's, and nothing is missing.
        let parted = run(&[Drift::Over(0.62, 5), Drift::Parted, Drift::Over(0.26, 7), Drift::Over(0.1, 3)]);
        assert_eq!(parted.drift(), Some((0.62, 3, 15)));
        assert!(
            parted.summary().contains("max |Δ| 0.6200 over 3/4 streams and 15 positions (1 parted at the first token)"),
            "{}",
            parted.summary()
        );
        let j = judge_two_turn(&parted, &held(0.5));
        assert_eq!(
            (j.breached, j.missing.len()),
            (vec!["c4: max |Δ logprob| 0.6200 over max_drift 0.5".to_string()], 0)
        );
        assert!(judge_two_turn(&parted, &held(0.7)).breached.is_empty());
        // A stream without logprobs is missing evidence, and the streams that measured are still held to the limit.
        let unread = run(&[Drift::Over(0.62, 5), Drift::Unread, Drift::Parted, Drift::Over(0.1, 3)]);
        let j = judge_two_turn(&unread, &held(0.5));
        assert_eq!(j.breached.len(), 1);
        assert_eq!(
            j.missing,
            ["c4: no logprob drift to hold to max_drift on 1/4 streams (no follow-up logprobs or token IDs)"]
        );
        // No stream measured: no drift, and the reasons.
        let none = run(&[Drift::Unread, Drift::Parted]);
        assert_eq!(none.drift(), None);
        assert!(none.summary().ends_with(
            "drift cached vs cold: not measured (1 without logprobs or token IDs, 1 parted at the first token)"
        ));
    }

    #[test]
    fn blame_needs_both_runs_measured_and_isolated() {
        let judged = |missing: &[&str], disagree: &[&str]| Judged {
            missing: missing.iter().map(|m| m.to_string()).collect(),
            disagree: disagree.iter().map(|d| d.to_string()).collect(),
            ..Default::default()
        };
        let (bad, ok, unmeasured) = (judged(&[], &["c4: 3/4"]), judged(&[], &[]), judged(&["c1: no hit"], &[]));
        assert_eq!(blame(&ok, Some(&ok), true), "");
        assert_eq!(blame(&ok, Some(&unmeasured), true), "");
        assert!(blame(&bad, Some(&ok), true).contains("only under concurrency"));
        assert!(blame(&bad, Some(&bad), true).contains("at c1 too"));
        assert!(blame(&ok, Some(&bad), true).contains("at c1 only"));
        // A disagreement beside a control that measured nothing, or that did not run, is not placed.
        assert!(blame(&bad, Some(&unmeasured), true).contains("the c1 control did not measure"));
        assert!(blame(&bad, None, true).contains("the c1 control did not run"));
        let both = judged(&["c4: no churn"], &["c4: 3/4"]);
        assert!(blame(&both, Some(&bad), true).contains("the concurrent run did not measure"));
        // Runs not proven isolated: the control may have inherited the concurrent run's cached state, so no
        // disagreement is placed, whichever run shows it.
        assert_eq!(blame(&ok, Some(&ok), false), "");
        for (concurrent, control) in [(&bad, &ok), (&bad, &bad), (&ok, &bad)] {
            assert!(blame(concurrent, Some(control), false).contains("not proven isolated"));
        }
    }

    #[test]
    fn only_a_proven_salt_isolates() {
        assert_eq!((Salt::Isolates.caveat(), Salt::Isolates.label()), (String::new(), "isolates"));
        assert!(Salt::Isolates.fresh().is_some() && Salt::Unverified.fresh().is_some());
        assert!(Salt::Ignored(48).fresh().is_none() && Salt::Refused.fresh().is_none());
        assert!(Salt::Ignored(48).caveat().contains("cache_salt ignored (a fresh salt read 48 tokens cached"));
        for s in [Salt::Unverified, Salt::Ignored(48), Salt::Refused] {
            assert!(
                !s.isolates() && s.caveat().ends_with("the c1 control may have read what the concurrent run cached")
            );
        }
    }

    #[test]
    fn ragged_repeat_distractors_keep_slot0_and_vary_lengths() {
        let text = |i| repeat_prompt(i)[0]["content"].as_str().unwrap().to_string();
        assert_eq!(text(0), determinism::PROMPT);
        let lens: Vec<usize> = (0..4).map(|i| text(i).len()).collect();
        let unique: std::collections::BTreeSet<usize> = lens.iter().copied().collect();
        assert_eq!(unique.len(), 4, "expected 4 distinct ragged prompt lengths: {lens:?}");
        // Keep every distractor compact so 200-token window tests still fit comfortably.
        assert!(lens.iter().all(|&l| l < 500), "distractor unexpectedly long: {lens:?}");
    }
}
