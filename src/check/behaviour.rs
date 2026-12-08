//! The opt-in behaviour layer (`check --behaviour`, `gate --behaviour`): what a server does to answers under
//! concurrency, which one-request probes never see. Every probe runs twice, at its concurrency and again one request
//! at a time (the control), and reports both, so a server that disagrees with itself without concurrency is not
//! blamed on it. Both runs send the same fixed prompts, so the control replays the concurrent run's own requests and
//! two builds see the same prompts; each run carries its own `cache_salt`, so neither reads the other's cache. Where
//! that isolation is not proven, the control may read what the concurrent run cached, and no disagreement is placed.
//!
//! * `count-churn` (N20): streams count 1..M exactly while short requests start and end around them.
//!
//! Missing evidence is SKIP in auto mode, FAIL against a profile that declares a threshold for the probe and WARN
//! against one that declares none; a declared threshold missed in either run fails; disagreement without one warns.

use futures_util::stream::{self, StreamExt};
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

use super::{Ctx, Probe, run_probe};
use crate::http::{ApiError, Completion, SendOpts};
use crate::schema::{Finding, Findings, Status};
use crate::workload::{filler, nonce};

const COUNT_ID: &str = "count-churn";
const COUNT_FIX: &str = "Find which streams break their count only beside other requests (batch-variant kernels, a \
                         near tie at the first answer token, state mixed between slots); a reference that misses \
                         some counts itself sets behaviour.count.min_exact from its own result.";

/// Every behaviour probe.
pub async fn run(ctx: &Ctx) -> Vec<Finding> {
    let mut f = Findings::new("behaviour");
    run_count(ctx, &mut f).await;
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
}
