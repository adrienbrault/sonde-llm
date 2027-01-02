//! `gate --only <id>`: one gate row replayed `repeats` times with up to `concurrency` in flight, so a failed row is
//! diagnosed by repeating it, not by rerunning whole gates. Each repeat runs the gate's own probe through
//! [`super::run_probe`] (its prompt, matcher and request); a [`Tap`] on that repeat's client sets a replay token
//! budget and asks for top logprobs on the probe's own requests, and keeps what every request asked for and got.
//! Whether the server takes the logprob fields is decided once, before the repeats, so a 400 inside a row stays that
//! row's failure, as in the gate. A replay is never gate evidence: its report has its own schema and
//! `bench --gate-report` refuses it.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Instant;

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};

use super::{Ctx, quality, reasoning, tools, vision};
use crate::http::{Completion, Tap, Tapped, round3};
use crate::schema::{Findings, Status, TargetProfile, ToolInfo};
use crate::stats::percentile;

pub const SCHEMA: &str = "sonde-llm/gate-row-replay/v1";
/// The report's `command`: a replay of one row, never the gate.
pub const COMMAND: &str = "gate --only";
const EVIDENCE: &str = "row replay: never gate evidence";
pub const DEFAULT_REPEATS: u32 = 10;
/// Alternatives asked for at each position with `--margin`: two decide it, the rest show what competed.
pub const TOP_LOGPROBS: u32 = 5;

/// How one replayable row runs alone.
#[derive(Debug, Clone, Copy)]
enum Row {
    Known,
    Stop,
    ImageRead,
    ImageHistory,
    Tools(bool),
    LiteralTags,
    RepetitiveWrite,
    LongCtxWrite,
    LongAnswer,
}

/// The rows besides the known answers. Each is one row from requests that depend on nothing an earlier row or repeat
/// left behind. Left out: rows that need a cold cache (`prefix-cache`; `prefix-append`, whose document a repeat would
/// find cached; `image-ingest`, whose cold request a repeat would find cached), the stateful two-run `tier-persist`,
/// the multi-request comparisons (`effort-and-reasoning`, `reasoning-history`), `thinking-budget` (can add a row), the
/// Messages API, replay and cliff rows.
const ROWS: [(&str, Row); 9] = [
    ("stop-sequence", Row::Stop),
    ("image-read", Row::ImageRead),
    ("image-history", Row::ImageHistory),
    ("tools-json", Row::Tools(false)),
    ("tools-stream", Row::Tools(true)),
    ("tools-literal-tags", Row::LiteralTags),
    ("tools-repetitive-write", Row::RepetitiveWrite),
    ("tools-longctx-write", Row::LongCtxWrite),
    ("long-visible-answer", Row::LongAnswer),
];

fn row(id: &str) -> Option<Row> {
    if quality::case_names().contains(&id) {
        return Some(Row::Known);
    }
    ROWS.iter().find(|(r, _)| *r == id).map(|(_, row)| *row)
}

impl Row {
    fn image(self) -> bool {
        matches!(self, Row::ImageRead | Row::ImageHistory)
    }
}

/// Every row ID `gate --only` replays, known answers first.
pub fn replayable() -> Vec<&'static str> {
    quality::case_names().into_iter().chain(ROWS.iter().map(|(id, _)| *id)).collect()
}

/// Why `id` cannot be replayed against this profile; None when it can. The list it gives is this profile's.
pub fn refusal(profile: &TargetProfile, id: &str) -> Option<String> {
    let vision = profile.vision == Some(true);
    let listed = || {
        let ids = replayable().into_iter().filter(|id| vision || !row(id).is_some_and(Row::image));
        ids.collect::<Vec<_>>().join(", ")
    };
    match row(id) {
        None => Some(format!(
            "`{id}` is not a row `gate --only` replays alone (multi-row and stateful probes run only inside the full \
             gate); replayable: {}",
            listed()
        )),
        Some(r) if r.image() && !vision => Some(format!(
            "`{id}` runs only for a profile that declares vision: true (the gate skips it otherwise); replayable: {}",
            listed()
        )),
        Some(_) => None,
    }
}

async fn run_row(ctx: &Ctx, id: &str, r: Row, f: &mut Findings) {
    match r {
        Row::Known => quality::run_cases(ctx, f, &[id]).await,
        Row::Stop => quality::run_stop(ctx, f).await,
        Row::ImageRead => {
            vision::run_read(ctx, f).await;
        }
        Row::ImageHistory => vision::run_history(ctx, f).await,
        Row::Tools(streaming) => tools::run_modes(ctx, f, &[streaming]).await,
        Row::LiteralTags => tools::run_literal_tags(ctx, f).await,
        Row::RepetitiveWrite => tools::run_repetitive_write(ctx, f).await,
        Row::LongCtxWrite => tools::run_longctx_write(ctx, f).await,
        Row::LongAnswer => reasoning::run_long_visible(ctx, f).await,
    }
}

#[derive(Debug, Clone)]
pub struct Options {
    pub id: String,
    pub repeats: u32,
    pub concurrency: u32,
    /// Replay every request at this `max_tokens` instead of the probe's own.
    pub max_tokens: Option<u64>,
    /// Ask for top logprobs and report the first answer token's margin.
    pub margin: bool,
}

/// The first answer token's top-1 minus top-2 logprob, or why it is unavailable (never an estimate).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Margin {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// The first answer token as sampled (not the top-1 when the row samples).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
    /// The alternatives listed at that token, most likely first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top: Vec<(String, f64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<String>,
}

/// The margin at the first answer token: the token holding the first character of the last occurrence of the
/// trimmed answer in the joined logprob tokens (reasoning comes before it, end-of-turn tokens after it).
pub fn first_answer_margin(c: &Completion) -> Margin {
    let unavailable = |why: &str| Margin { unavailable: Some(why.into()), ..Default::default() };
    let Some(lps) = c.logprobs.as_deref().filter(|l| !l.is_empty()) else {
        return unavailable("the server returned no logprobs");
    };
    let answer = c.message.content.trim();
    if answer.is_empty() {
        return unavailable("no answer text to locate (a tool call or an empty answer)");
    }
    let (mut joined, mut starts) = (String::new(), Vec::with_capacity(lps.len()));
    for t in lps {
        starts.push(joined.len());
        joined.push_str(&t.token);
    }
    let Some(at) = joined.rfind(answer) else {
        return unavailable("the logprob tokens do not spell the answer");
    };
    let t = &lps[starts.partition_point(|s| *s <= at) - 1];
    let mut top = t.top.clone();
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    let value = (top.len() >= 2).then(|| ((top[0].1 - top[1].1) * 1e4).round() / 1e4);
    let unavailable = value.is_none().then(|| "fewer than two alternatives listed at the first answer token".into());
    Margin { value, token: Some(t.token.clone()), top, unavailable }
}

/// One request a repeat sent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Request {
    pub endpoint: String,
    /// The probe's own `max_tokens`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_max_tokens: Option<u64>,
    /// The `max_tokens` sent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    #[serde(default)]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub completion_tokens: Option<u64>,
    /// Finished on `length`, or used its whole budget.
    pub hit_cap: bool,
    /// The visible answer, redacted and cut.
    pub answer: String,
    /// Why no response came back (an HTTP error, a broken stream, the time budget).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin: Option<Margin>,
}

impl Request {
    /// `refused`: why the run went without the logprob fields `--margin` asks for.
    fn of(t: &Tapped, margin: bool, refused: Option<&str>) -> Self {
        let unavailable = |why: &str| Margin { unavailable: Some(why.into()), ..Default::default() };
        let mut r = Request {
            endpoint: t.path.clone(),
            gate_max_tokens: t.asked_max_tokens,
            max_tokens: t.max_tokens,
            finish_reason: None,
            completion_tokens: None,
            hit_cap: false,
            answer: String::new(),
            error: None,
            margin: None,
        };
        match &t.outcome {
            Err(e) => {
                r.error = Some(e.clone());
                r.margin = margin.then(|| unavailable("no response"));
            }
            Ok(c) => {
                let tokens = c.gen_tokens();
                r.finish_reason = c.finish.clone();
                r.completion_tokens = tokens;
                r.hit_cap =
                    c.finish.as_deref() == Some("length") || tokens.zip(t.max_tokens).is_some_and(|(n, m)| n >= m);
                r.answer = c.excerpt()["content"].as_str().unwrap_or_default().chars().take(120).collect();
                r.margin = margin.then(|| refused.map_or_else(|| first_answer_margin(c), unavailable));
            }
        }
        r
    }
}

/// One repeat: the row's status and detail, and every request it sent, answered or not.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Run {
    pub repeat: u32,
    pub status: Status,
    pub detail: String,
    pub requests: Vec<Request>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spread {
    pub p50: f64,
    pub p90: f64,
    pub max: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarginSummary {
    pub located: usize,
    pub unavailable: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p50: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
}

/// Over every request the repeats sent (nearest-rank percentiles).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Summary {
    pub passed: u32,
    pub requests: usize,
    /// Requests that got no response at all (HTTP error, broken stream, time budget).
    #[serde(default)]
    pub errors: usize,
    /// Finish reason (`none` when absent) to its count, over the requests that got a response.
    pub finish_reasons: BTreeMap<String, u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<Spread>,
    /// Requests that finished on `length` or used their whole budget.
    pub hit_cap: usize,
    /// The probe's own `max_tokens` values, distinct.
    pub gate_max_tokens: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margins: Option<MarginSummary>,
}

impl Summary {
    fn of(runs: &[Run], margin: bool) -> Self {
        let requests: Vec<&Request> = runs.iter().flat_map(|r| &r.requests).collect();
        let mut finish_reasons = BTreeMap::new();
        for r in requests.iter().filter(|r| r.error.is_none()) {
            *finish_reasons.entry(r.finish_reason.clone().unwrap_or_else(|| "none".into())).or_insert(0) += 1;
        }
        let tokens: Vec<f64> = requests.iter().filter_map(|r| r.completion_tokens).map(|n| n as f64).collect();
        let completion_tokens = (!tokens.is_empty()).then(|| Spread {
            p50: percentile(&tokens, 0.5).unwrap_or_default(),
            p90: percentile(&tokens, 0.9).unwrap_or_default(),
            max: tokens.iter().copied().fold(f64::MIN, f64::max),
        });
        let margins = margin.then(|| {
            let values: Vec<f64> = requests.iter().filter_map(|r| r.margin.as_ref()?.value).collect();
            MarginSummary {
                located: values.len(),
                unavailable: requests.len() - values.len(),
                min: values.iter().copied().reduce(f64::min),
                p50: percentile(&values, 0.5),
                max: values.iter().copied().reduce(f64::max),
            }
        });
        Summary {
            passed: runs.iter().filter(|r| r.status == Status::Pass).count() as u32,
            requests: requests.len(),
            errors: requests.iter().filter(|r| r.error.is_some()).count(),
            finish_reasons,
            completion_tokens,
            hit_cap: requests.iter().filter(|r| r.hit_cap).count(),
            gate_max_tokens: requests
                .iter()
                .filter_map(|r| r.gate_max_tokens)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect(),
            margins,
        }
    }
}

/// `gate --only --json-out`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub schema: String,
    pub tool: ToolInfo,
    pub command: String,
    pub evidence: String,
    pub check: String,
    pub need: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub repeats: u32,
    pub concurrency: u32,
    /// The replay budget, when it replaced the probe's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    pub margin: bool,
    /// Why the run could not replay at all (the listener failed discovery); no repeat ran then.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// PASS only when every repeat passed.
    pub status: Status,
    pub elapsed_s: f64,
    pub summary: Summary,
    pub runs: Vec<Run>,
}

/// One run of the row's own probe on a tapped client: its findings and every request it sent.
async fn tapped(ctx: &Ctx, o: &Options, r: Row, asks: Option<u32>) -> (Findings, Vec<Tapped>) {
    let tap = Arc::new(Tap::new(o.max_tokens, asks));
    let c = Ctx { client: ctx.client.scoped(ctx.client.deadline).tapped(tap.clone()), ..ctx.clone() };
    let mut f = Findings::new("live");
    run_row(&c, &o.id, r, &mut f).await;
    (f, tap.sent())
}

/// With `--margin`, once per run: one uncounted repeat of the row itself (its own requests, streaming, tools and
/// images included) with the logprob fields, and only when one of them gets an HTTP 400/422, once more without them.
/// Why the server refuses the fields (the 400/422 goes away without them), else None. A transient 400 here can only
/// leave the run's margin unavailable; the counted repeats are judged on their own requests.
async fn logprobs_refused(ctx: &Ctx, o: &Options, r: Row) -> Option<String> {
    let rejected = |sent: &[Tapped]| sent.iter().find_map(|t| t.status.filter(|s| matches!(s, 400 | 422)));
    let status = rejected(&tapped(ctx, o, r, Some(TOP_LOGPROBS)).await.1)?;
    match rejected(&tapped(ctx, o, r, None).await.1) {
        None => Some(format!("the server refused the logprob fields (HTTP {status})")),
        Some(_) => None,
    }
}

async fn repeat(ctx: &Ctx, o: &Options, r: Row, k: u32, refused: Option<&str>) -> (Run, String) {
    let asks = (o.margin && refused.is_none()).then_some(TOP_LOGPROBS);
    let (f, sent) = tapped(ctx, o, r, asks).await;
    let requests = sent.iter().map(|t| Request::of(t, o.margin, refused)).collect();
    let run = |status, detail: String| Run { repeat: k, status, detail, requests };
    match f.items.into_iter().find(|x| x.id == o.id) {
        Some(x) => (run(x.status, x.detail), x.need),
        None => (run(Status::Fail, "the probe emitted no row; coverage incomplete".into()), String::new()),
    }
}

/// Replays `o.id` (checked with [`refusal`] first) on `ctx`; the report says how every repeat went.
pub async fn run(ctx: &Ctx, o: &Options) -> Result<Report, String> {
    let r = row(&o.id).ok_or_else(|| refusal(&ctx.profile, &o.id).unwrap_or_default())?;
    let started = Instant::now();
    let refused = match o.margin {
        true => logprobs_refused(ctx, o, r).await,
        false => None,
    };
    let mut done: Vec<(Run, String)> = futures_util::stream::iter(1..=o.repeats)
        .map(|k| repeat(ctx, o, r, k, refused.as_deref()))
        .buffer_unordered(o.concurrency.max(1) as usize)
        .collect()
        .await;
    done.sort_by_key(|(run, _)| run.repeat);
    let need = done.iter().map(|(_, n)| n.clone()).find(|n| !n.is_empty()).unwrap_or_default();
    let runs: Vec<Run> = done.into_iter().map(|(run, _)| run).collect();
    let summary = Summary::of(&runs, o.margin);
    Ok(Report {
        schema: SCHEMA.into(),
        tool: ToolInfo::default(),
        command: COMMAND.into(),
        evidence: EVIDENCE.into(),
        check: o.id.clone(),
        need,
        model: Some(ctx.client.model.clone()),
        repeats: o.repeats,
        concurrency: o.concurrency,
        max_tokens: o.max_tokens,
        margin: o.margin,
        error: None,
        status: if summary.passed == o.repeats { Status::Pass } else { Status::Fail },
        elapsed_s: round3(started.elapsed().as_secs_f64()),
        summary,
        runs,
    })
}

fn tokens(r: &Request) -> String {
    let n = r.completion_tokens.map_or("?".into(), |n| n.to_string());
    match r.max_tokens {
        Some(m) => format!("{n} of {m} tokens"),
        None => format!("{n} tokens"),
    }
}

/// `margin V ("top-1" over "top-2")`, and the sampled token when it was not the top-1.
fn margin_text(m: &Margin) -> String {
    match (m.value, m.top.first(), m.top.get(1)) {
        (Some(v), Some((first, _)), Some((second, _))) => {
            let sampled = m.token.as_deref().filter(|t| t != first).map(|t| format!("; sampled {t:?}"));
            format!("margin {v:.3} ({first:?} over {second:?}{})", sampled.unwrap_or_default())
        }
        _ => format!("margin unavailable: {}", m.unavailable.as_deref().unwrap_or("unknown")),
    }
}

impl Report {
    /// The report of a replay that could not start (discovery failed): FAIL, no repeat, and why.
    pub fn unreached(o: &Options, model: Option<String>, why: String) -> Report {
        Report {
            schema: SCHEMA.into(),
            tool: ToolInfo::default(),
            command: COMMAND.into(),
            evidence: EVIDENCE.into(),
            check: o.id.clone(),
            need: String::new(),
            model,
            repeats: o.repeats,
            concurrency: o.concurrency,
            max_tokens: o.max_tokens,
            margin: o.margin,
            error: Some(why),
            status: Status::Fail,
            elapsed_s: 0.0,
            summary: Summary::of(&[], o.margin),
            runs: Vec::new(),
        }
    }

    /// 0 when every repeat passed, 1 otherwise.
    pub fn exit_code(&self) -> i32 {
        if self.status == Status::Pass { 0 } else { 1 }
    }

    pub fn terminal(&self) -> String {
        let s = &self.summary;
        let gate_cap = s.gate_max_tokens.iter().map(u64::to_string).collect::<Vec<_>>().join("/");
        let budget = match self.max_tokens {
            Some(m) => format!("max_tokens {m} (--max-tokens; the gate's own {gate_cap})"),
            None => format!("max_tokens as the gate ({gate_cap})"),
        };
        let mut out = format!(
            "{} {} ({}): {} repeats, up to {} in flight, {budget}\n",
            self.command, self.check, self.need, self.repeats, self.concurrency
        );
        for r in &self.runs {
            out.push_str(&format!("#{:<3} {:4} {}\n", r.repeat, r.status, r.detail.replace('\n', " ")));
            for q in &r.requests {
                if let Some(e) = &q.error {
                    out.push_str(&format!("     {}: no response: {e}\n", q.endpoint));
                    continue;
                }
                let finish = q.finish_reason.as_deref().unwrap_or("none");
                let cap = if q.hit_cap { ", hit the cap" } else { "" };
                let margin = q.margin.as_ref().map(|m| format!(", {}", margin_text(m))).unwrap_or_default();
                out.push_str(&format!(
                    "     {}: finish {finish}, {}{cap}{margin}, answer {:?}\n",
                    q.endpoint,
                    tokens(q),
                    q.answer
                ));
            }
        }
        let finishes: Vec<String> = s.finish_reasons.iter().map(|(k, n)| format!("{k} {n}")).collect();
        let spread = s
            .completion_tokens
            .as_ref()
            .map(|t| format!("completion tokens p50 {}, p90 {}, max {}", t.p50, t.p90, t.max))
            .unwrap_or_else(|| "no completion tokens reported".into());
        let margins = match &s.margins {
            Some(m) if m.located > 0 => format!(
                "; margin p50 {:.3}, min {:.3}, max {:.3} ({} located, {} unavailable)",
                m.p50.unwrap_or_default(),
                m.min.unwrap_or_default(),
                m.max.unwrap_or_default(),
                m.located,
                m.unavailable
            ),
            Some(m) => format!("; margin unavailable on all {} requests", m.unavailable),
            None => String::new(),
        };
        let errors = if s.errors > 0 { format!("; {} got no response", s.errors) } else { String::new() };
        out.push_str(&format!(
            "{}: {} of {} repeats passed; finish {}; {spread}; {} of {} requests hit the cap{errors}{margins} ({}s, {})\n",
            self.status,
            s.passed,
            self.repeats,
            if finishes.is_empty() { "none".into() } else { finishes.join(", ") },
            s.hit_cap,
            s.requests,
            self.elapsed_s,
            self.evidence
        ));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::TokenLogprob;

    fn lp(token: &str, top: &[(&str, f64)]) -> TokenLogprob {
        TokenLogprob {
            token: token.into(),
            logprob: top.first().map(|t| t.1),
            top: top.iter().map(|(t, l)| (t.to_string(), *l)).collect(),
        }
    }

    fn answer(content: &str, lps: Vec<TokenLogprob>) -> Completion {
        let mut c = Completion { logprobs: Some(lps), ..Default::default() };
        c.message.content = content.into();
        c
    }

    #[test]
    fn the_margin_is_read_at_the_first_answer_token_after_the_reasoning() {
        // Reasoning that names the answer too, then the answer in bold, then an end-of-turn token.
        let c = answer(
            "**Canberra**",
            vec![
                lp("Canberra", &[("Canberra", -0.1)]),
                lp(".", &[(".", -0.1)]),
                lp("**", &[("**", -0.7), ("Canberra", -0.9), ("The", -3.0)]),
                lp("Canberra", &[("Canberra", -0.01)]),
                lp("**", &[("**", -0.01)]),
                lp("<|end|>", &[]),
            ],
        );
        let m = first_answer_margin(&c);
        assert_eq!((m.value, m.token.as_deref(), m.unavailable), (Some(0.2), Some("**"), None));
        assert_eq!(m.top[1].0, "Canberra");
        // A leading space inside the token still places it.
        let c = answer(" Paris", vec![lp(" Paris", &[(" Paris", -0.2), (" the", -2.2)])]);
        assert_eq!(first_answer_margin(&c).value, Some(2.0));
    }

    #[test]
    fn the_margin_text_names_top_1_over_top_2_and_a_sampled_token_apart() {
        let top = |t: &[(&str, f64)]| t.iter().map(|(s, l)| (s.to_string(), *l)).collect::<Vec<_>>();
        let greedy = Margin {
            value: Some(0.2),
            token: Some("**".into()),
            top: top(&[("**", -0.7), ("Can", -0.9)]),
            ..Default::default()
        };
        assert_eq!(margin_text(&greedy), "margin 0.200 (\"**\" over \"Can\")");
        // A sampled row can pick the runner-up: the margin is still top-1 over top-2, the pick is named apart.
        let sampled = Margin { token: Some("Can".into()), ..greedy };
        assert_eq!(margin_text(&sampled), "margin 0.200 (\"**\" over \"Can\"; sampled \"Can\")");
    }

    #[test]
    fn a_margin_that_cannot_be_read_is_unavailable_never_estimated() {
        let none = Completion {
            message: crate::http::Message { content: "x".into(), ..Default::default() },
            ..Default::default()
        };
        assert!(first_answer_margin(&none).unavailable.unwrap().contains("no logprobs"));
        let one = answer("Canberra", vec![lp("Canberra", &[("Canberra", -0.1)])]);
        let m = first_answer_margin(&one);
        assert_eq!((m.value, m.token.as_deref()), (None, Some("Canberra")));
        assert!(m.unavailable.unwrap().contains("fewer than two"));
        let other = answer("Canberra", vec![lp("Sydney", &[("Sydney", -0.1), ("Canberra", -0.2)])]);
        assert!(first_answer_margin(&other).unavailable.unwrap().contains("do not spell"));
        let tool = answer("", vec![lp("x", &[("x", -0.1), ("y", -0.2)])]);
        assert!(first_answer_margin(&tool).unavailable.unwrap().contains("no answer text"));
    }

    #[test]
    fn every_replayable_row_dispatches_and_others_are_refused_with_the_list() {
        let p = TargetProfile { vision: Some(true), ..Default::default() };
        for id in replayable() {
            assert!(row(id).is_some() && refusal(&p, id).is_none(), "{id}");
        }
        // Stateful when repeated: a repeat's cold request finds the earlier repeat's prefix cached.
        for id in ["prefix-cache", "image-ingest"] {
            let why = refusal(&p, id).unwrap();
            assert!(why.contains("chat-canberra") && why.contains("image-history"), "{why}");
        }
        // A text-only profile: image rows are refused and never listed as replayable.
        let text_only = TargetProfile { vision: Some(false), ..Default::default() };
        let why = refusal(&text_only, "image-read").unwrap();
        assert!(why.contains("vision: true") && !why.contains("image-history"), "{why}");
        assert!(!refusal(&text_only, "prefix-cache").unwrap().contains("image-"));
        assert!(refusal(&text_only, "chat-canberra").is_none());
    }
}
