//! `identity repeat`: before a long A/A, whether output repeats at each level the comparison will run. A level is one
//! `bench.shapes` entry (or a concurrency no shape uses), sent what `measure` sends for it: the bench request, then the
//! shape's own fields, sampling included. c streams (one frozen prompt each, warmed first with the level's own request
//! as `measure` prefills with its own) run the same requests for R rounds together; each stream's later rounds are
//! compared with its first, token by token ([`compare_entry`]). A level that repeats supports `--class identical`; at
//! one that forks, or that samples without a fixed seed, tokens per step follows the text, so the comparison is
//! `--class numerics` or read with `--guard`. Advice only.

use std::collections::BTreeSet;

use futures_util::future::join_all;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::{ASKS, Divergence, Entry, NEED, PROMPTS, base_request, compare_entry, negotiate, send};
use crate::bench::bench_request;
use crate::check::Ctx;
use crate::http::ApiError;
use crate::schema::{ContentKind, ShapeConfig, ToolInfo};

pub const SCHEMA: &str = "sonde-llm/identity-repeat/v1";
pub const DEFAULT_ROUNDS: u32 = 4;
/// Long enough for the near-tie forks met in practice (a few dozen to a few hundred tokens in), short enough to stay
/// a precheck; a fork past it is not seen.
pub const DEFAULT_MAX_TOKENS: u64 = 256;

#[derive(Debug, Clone)]
pub struct Options {
    /// Concurrencies to check, ascending: each runs one level per `bench.shapes` entry at it, else one bare level.
    pub concurrency: Vec<u32>,
    /// Rounds per level, at least 2: round 1 is the reference.
    pub rounds: u32,
    pub max_tokens: u64,
}

/// Where a stream's later round first parted from its round 1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fork {
    pub round: u32,
    pub stream: u32,
    pub prompt: String,
    pub evidence: String,
    pub divergence: Divergence,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Level {
    pub concurrency: u32,
    /// The `bench.shapes` entry whose request fields the level used; none for a concurrency no shape uses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<String>,
    /// The shape's context, which the level's short frozen prompts stand in for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stands_in_for: Option<String>,
    /// The level's request samples without a fixed seed: its output differs by design, so no round was sent.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sampled: bool,
    /// Each stream's later rounds against its round 1.
    pub compared: usize,
    pub diverged: usize,
    /// The evidence those comparisons used (`identity compare`'s terms).
    pub evidence: Vec<String>,
    /// None when a request failed before the level could show either.
    pub identical: Option<bool>,
    /// The earliest divergence (lowest index) over every stream and round.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_divergence: Option<Fork>,
    /// The request that failed, ending the level early; a fork seen in the rounds before it stands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// The verdict reading it supports: `identical`, or `numerics` and `--guard`; empty when not measured.
    pub recommend: Vec<String>,
    pub why: String,
}

/// `identity repeat --json-out`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub schema: String,
    pub tool: ToolInfo,
    pub created_utc: String,
    pub model: String,
    pub need: String,
    pub max_tokens: u64,
    pub rounds: u32,
    /// The request every level starts from (measure's bench request, sent whole, with the evidence field the first
    /// prompt negotiated); each level adds its shape's fields.
    pub request: Map<String, Value>,
    pub levels: Vec<Level>,
    /// `bench.shapes` entries at no concurrency asked for: not checked.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unchecked: Vec<String>,
    /// Why no level ran (discovery failed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// For the whole comparison: a block's class covers every shape, so one forking level decides, and `identical`
    /// needs every shape's level measured and repeating.
    pub recommend: Vec<String>,
    pub why: String,
}

fn identical_class() -> Vec<String> {
    vec!["identical".into()]
}

fn fork_classes() -> Vec<String> {
    vec!["numerics".into(), "--guard".into()]
}

/// What class identical does with tokens per step that follows the text, and the two readings that do not need it.
const FORK_ADVICE: &str = "tokens per step then follows the text, so under `--class identical` without `--guard` \
                           verdict says MORE until tokens per step settles and FAIL if it is still undecided at \
                           max_pairs (it settles flat only when the fork noise is small); measure `--class numerics` \
                           (decode rate decides, fresh prompts per pass), `--class kernel` (step time decides, tokens \
                           per step reported apart, a judged `verdict --kl-report` needed), or read the blocks with \
                           `verdict --guard` (4 % margin; tokens per step refuses a PASS only on a credible \
                           regression)";

fn unit(evidence: &str) -> &'static str {
    if evidence == "text" || evidence.ends_with("+text") { "char" } else { "token" }
}

fn level_of(concurrency: u32, shape: Option<String>) -> Level {
    Level {
        concurrency,
        shape,
        stands_in_for: None,
        sampled: false,
        compared: 0,
        diverged: 0,
        evidence: Vec::new(),
        identical: None,
        first_divergence: None,
        error: None,
        recommend: Vec::new(),
        why: String::new(),
    }
}

/// Compares every stream's later rounds with its round 1 and says what the level supports.
fn judge(concurrency: u32, shape: Option<String>, rounds: &[Vec<Entry>]) -> Level {
    let (mut compared, mut evidence, mut forks) = (0, BTreeSet::new(), Vec::new());
    for (r, round) in rounds.iter().enumerate().skip(1) {
        for (s, e) in round.iter().enumerate() {
            let p = compare_entry(&rounds[0][s], e);
            compared += 1;
            evidence.insert(p.evidence.clone());
            if let Some(divergence) = p.divergence {
                let (round, stream) = (r as u32 + 1, s as u32);
                forks.push(Fork { round, stream, prompt: e.name.clone(), evidence: p.evidence, divergence });
            }
        }
    }
    let diverged = forks.len();
    let first = forks.into_iter().min_by_key(|f| (f.divergence.index, f.round, f.stream));
    let shown = evidence.iter().cloned().collect::<Vec<_>>().join(", ");
    let (recommend, why) = match &first {
        None => {
            let weak = evidence.iter().any(|e| unit(e) == "char");
            let caveat = if weak { "; on text, so a token-level fork that reads alike is not seen" } else { "" };
            let why = format!(
                "output repeated over {} rounds at c{concurrency} ({shown}): tokens per step is the build's own, so \
                 `--class identical` can decide on step time and settle tokens per step flat{caveat}",
                rounds.len()
            );
            (identical_class(), why)
        }
        Some(f) => {
            let why = format!(
                "output forked at c{concurrency} ({} {}, round {}, stream {}): {FORK_ADVICE}",
                unit(&f.evidence),
                f.divergence.index,
                f.round,
                f.stream
            );
            (fork_classes(), why)
        }
    };
    Level {
        compared,
        diverged,
        evidence: evidence.into_iter().collect(),
        identical: Some(first.is_none()),
        first_divergence: first,
        recommend,
        why,
        ..level_of(concurrency, shape)
    }
}

/// A level whose request failed after `rounds` complete rounds: a fork they already show stands, with the error;
/// otherwise the level is not measured (rounds that repeated so far do not make it identical).
fn cut_short(concurrency: u32, shape: Option<String>, rounds: &[Vec<Entry>], error: String) -> Level {
    let seen = (rounds.len() >= 2).then(|| judge(concurrency, shape.clone(), rounds));
    match seen {
        Some(l) if l.identical == Some(false) => Level {
            why: format!("{} (seen in the {} rounds before a request failed)", l.why, rounds.len()),
            error: Some(error),
            ..l
        },
        seen => Level {
            compared: seen.as_ref().map_or(0, |l| l.compared),
            evidence: seen.map(|l| l.evidence).unwrap_or_default(),
            error: Some(error),
            why: format!(
                "not measured: a request failed after {} complete round(s); `identical` needs every round: run again",
                rounds.len()
            ),
            ..level_of(concurrency, shape)
        },
    }
}

/// What `measure` sends for the level (the bench request, then the shape's fields, its sampling included), with the
/// run's evidence field, sent whole (the evidence comes back on whole responses) at `max_tokens`.
fn level_request(
    ctx: &Ctx,
    evidence: &Map<String, Value>,
    shape: Option<&ShapeConfig>,
    max_tokens: u64,
) -> Map<String, Value> {
    let mut r = bench_request(ctx, max_tokens);
    if let Some(s) = shape {
        r.extend(s.request.clone());
    }
    r.extend(evidence.clone());
    r.insert("max_tokens".into(), json!(max_tokens));
    if let Some(field) = &ctx.profile.bench.length_field {
        r.insert(field.clone(), json!(max_tokens));
    }
    r.insert("stream".into(), json!(false));
    r
}

/// How the request samples when it cannot repeat by design: a temperature other than 0 (or none, the server's
/// default) without a fixed `seed`.
fn unseeded_sampling(req: &Map<String, Value>) -> Option<String> {
    let t = req.get("temperature").and_then(Value::as_f64);
    if t == Some(0.0) || req.get("seed").is_some_and(|s| !s.is_null()) {
        return None;
    }
    Some(t.map_or_else(|| "the server's default temperature".into(), |t| format!("temperature {t}")))
}

fn stand_in(s: &ShapeConfig) -> String {
    let content = match s.content {
        ContentKind::Prose => "prose",
        ContentKind::Code => "code",
    };
    format!("the shape's {}-token {content} context", s.context_tokens)
}

/// One level to run: a concurrency, and the shape whose request it sends (none: the bench request alone).
struct Plan<'a> {
    c: u32,
    shape: Option<&'a ShapeConfig>,
}

/// One level per shape at each concurrency asked for (profile order), else one bare level; and the shapes at no
/// concurrency asked for.
fn plans<'a>(ctx: &'a Ctx, o: &Options) -> (Vec<Plan<'a>>, Vec<String>) {
    let shapes = &ctx.profile.bench.shapes;
    let mut plans = Vec::new();
    for &c in &o.concurrency {
        let at: Vec<&ShapeConfig> = shapes.iter().filter(|s| s.concurrency == c).collect();
        if at.is_empty() {
            plans.push(Plan { c, shape: None });
        }
        plans.extend(at.into_iter().map(|s| Plan { c, shape: Some(s) }));
    }
    let unchecked = shapes.iter().filter(|s| !o.concurrency.contains(&s.concurrency)).map(|s| s.id.clone()).collect();
    (plans, unchecked)
}

async fn level(
    ctx: &Ctx,
    o: &Options,
    evidence: &Map<String, Value>,
    prompts: &[(String, String)],
    p: &Plan<'_>,
) -> Level {
    let (c, shape) = (p.c, p.shape.map(|s| s.id.clone()));
    let req = level_request(ctx, evidence, p.shape, o.max_tokens);
    let mut l = match unseeded_sampling(&req) {
        Some(how) => Level {
            sampled: true,
            identical: Some(false),
            recommend: fork_classes(),
            why: format!(
                "measure samples this level at {how} without a fixed seed, so its output differs by design and \
                 `identical` is unreachable: {FORK_ADVICE}"
            ),
            ..level_of(c, shape)
        },
        None => rounds(ctx, o, evidence, prompts, p, &req).await,
    };
    l.stands_in_for = p.shape.map(stand_in);
    l
}

async fn rounds(
    ctx: &Ctx,
    o: &Options,
    evidence: &Map<String, Value>,
    prompts: &[(String, String)],
    p: &Plan<'_>,
    req: &Map<String, Value>,
) -> Level {
    let (c, shape) = (p.c, p.shape.map(|s| s.id.clone()));
    // Every prompt prefilled once with the level's own request, as measure prefills with its own: a cold prefill
    // against a cached one is not a batch fork.
    let warm = level_request(ctx, evidence, p.shape, 1);
    for (i, (_, text)) in prompts.iter().enumerate() {
        if let Err(e) = send(ctx, text, &warm).await {
            return cut_short(c, shape, &[], format!("warm-up, stream {i}: {e}"));
        }
    }
    let mut rounds = Vec::new();
    for r in 0..o.rounds {
        let outs = join_all(prompts.iter().map(|(_, text)| send(ctx, text, req))).await;
        let mut entries = Vec::new();
        for (i, out) in outs.into_iter().enumerate() {
            match out {
                Ok(done) => entries.push(Entry::of(&prompts[i].0, &done)),
                Err(e) => return cut_short(c, shape, &rounds, format!("round {}, stream {i}: {e}", r + 1)),
            }
        }
        rounds.push(entries);
    }
    judge(c, shape, &rounds)
}

fn label(l: &Level) -> String {
    match &l.shape {
        Some(s) => format!("{s} (c{})", l.concurrency),
        None => format!("c{}", l.concurrency),
    }
}

/// The levels' advice for one comparison: one level that forks or samples means the block's class cannot be
/// `identical`; `identical` needs every shape's level measured and repeating.
fn overall(levels: &[Level], unchecked: &[String]) -> (Vec<String>, String) {
    let at = |keep: &dyn Fn(&Level) -> bool| -> Vec<String> { levels.iter().filter(|l| keep(l)).map(label).collect() };
    let forked = at(&|l| l.identical == Some(false) && !l.sampled);
    let sampled = at(&|l| l.sampled);
    let missing = at(&|l| l.identical.is_none());
    let unmeasured = if missing.is_empty() { String::new() } else { format!("; {} not measured", missing.join(", ")) };
    if !forked.is_empty() || !sampled.is_empty() {
        let mut found = Vec::new();
        if !forked.is_empty() {
            found.push(format!("output forks at {}", forked.join(", ")));
        }
        if !sampled.is_empty() {
            found.push(format!("{} sample without a fixed seed", sampled.join(", ")));
        }
        let why = format!(
            "{}: a block's class covers every shape, so measure `--class numerics` or `--class kernel`, or read the \
             comparison with `verdict --guard`{unmeasured}",
            found.join("; ")
        );
        (fork_classes(), why)
    } else if !missing.is_empty() {
        (
            Vec::new(),
            format!("{} not measured: run again (`identical` needs every level to repeat)", missing.join(", ")),
        )
    } else if !unchecked.is_empty() {
        let why = format!(
            "output repeated at every level checked, but bench.shapes {} were not (their concurrency was not asked): \
             run again without --concurrency",
            unchecked.join(", ")
        );
        (Vec::new(), why)
    } else if levels.is_empty() {
        (Vec::new(), "no level was measured".into())
    } else {
        (identical_class(), "output repeated at every level".into())
    }
}

/// Every level `o` asks for, after one evidence negotiation; each level warms its own prompts.
pub async fn run(ctx: &Ctx, o: &Options) -> Result<Report, ApiError> {
    let (plans, unchecked) = plans(ctx, o);
    let widest = o.concurrency.iter().copied().max().unwrap_or(1).max(1) as usize;
    // One distinct prompt per stream, as a measure pass sends; the lead keeps prompts past the sixth distinct.
    let prompts: Vec<(String, String)> = (0..widest)
        .map(|i| {
            let (name, text) = PROMPTS[i % PROMPTS.len()];
            (format!("{name}#{i}"), format!("Request {i}. {text}"))
        })
        .collect();
    let (negotiated, _) = negotiate(ctx, &base_request(ctx, o.max_tokens), &prompts[0].1).await?;
    let evidence: Map<String, Value> =
        ASKS.iter().filter_map(|(k, _)| negotiated.get(*k).map(|v| ((*k).to_string(), v.clone()))).collect();
    let mut levels = Vec::new();
    for p in &plans {
        levels.push(level(ctx, o, &evidence, &prompts[..p.c as usize], p).await);
    }
    let (recommend, why) = overall(&levels, &unchecked);
    Ok(Report {
        request: level_request(ctx, &evidence, None, o.max_tokens),
        levels,
        unchecked,
        recommend,
        why,
        ..Report::empty(ctx.client.model.clone(), o)
    })
}

fn classes(r: &[String]) -> String {
    if r.is_empty() { "nothing".into() } else { r.join(" or ") }
}

impl Report {
    fn empty(model: String, o: &Options) -> Report {
        Report {
            schema: SCHEMA.into(),
            tool: ToolInfo::default(),
            created_utc: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
            model,
            need: NEED.into(),
            max_tokens: o.max_tokens,
            rounds: o.rounds,
            request: Map::new(),
            levels: Vec::new(),
            unchecked: Vec::new(),
            error: None,
            recommend: Vec::new(),
            why: String::new(),
        }
    }

    /// The report of a run that could not start (discovery failed): no level, no advice, and why.
    pub fn unreached(model: Option<String>, o: &Options, why: String) -> Report {
        Report { why: format!("not measured: {why}"), error: Some(why), ..Report::empty(model.unwrap_or_default(), o) }
    }

    /// 0 when every level ran to the end (forks are advice), 1 when a request failed or nothing ran.
    pub fn exit_code(&self) -> i32 {
        let complete =
            !self.levels.is_empty() && self.levels.iter().all(|l| l.identical.is_some() && l.error.is_none());
        if complete && self.error.is_none() { 0 } else { 1 }
    }

    pub fn terminal(&self) -> String {
        let asked: Vec<&str> =
            ["return_token_ids", "logprobs"].into_iter().filter(|k| self.request.contains_key(*k)).collect();
        let field = if asked.is_empty() { "none (text)".to_string() } else { asked.join(", ") };
        let mut out = format!(
            "identity repeat: {} rounds per level, {} tokens, evidence field {field}\n",
            self.rounds, self.max_tokens
        );
        for l in &self.levels {
            let head = match &l.shape {
                Some(s) => format!("c{:<3} {s}", l.concurrency),
                None => format!("c{:<3}", l.concurrency),
            };
            let ev = l.evidence.join(", ");
            match (&l.identical, &l.first_divergence) {
                (None, _) => out
                    .push_str(&format!("{head} NOT MEASURED  {}\n", l.error.as_deref().unwrap_or("a request failed"))),
                (Some(true), _) => out.push_str(&format!(
                    "{head} IDENTICAL     {} of {} pairs identical on {ev}\n",
                    l.compared, l.compared
                )),
                (Some(false), Some(f)) => {
                    let (a, b) = (String::from("round 1"), format!("round {}", f.round));
                    out.push_str(&format!(
                        "{head} FORKED        {} of {} pairs diverged on {ev}; {} (stream {}, {})\n",
                        l.diverged,
                        l.compared,
                        f.divergence.describe(&f.evidence, &a, &b),
                        f.stream,
                        f.prompt
                    ));
                }
                (Some(false), None) if l.sampled => {
                    out.push_str(&format!("{head} SAMPLED       not sent: its request samples without a fixed seed\n"))
                }
                (Some(false), None) => out.push_str(&format!("{head} FORKED\n")),
            }
            if let Some(e) = l.error.as_ref().filter(|_| l.identical.is_some()) {
                out.push_str(&format!("     then a request failed: {e}\n"));
            }
            if let Some(s) = &l.stands_in_for {
                out.push_str(&format!("     short frozen prompts stand in for {s}\n"));
            }
            if !l.recommend.is_empty() {
                out.push_str(&format!("     recommend {}: {}\n", classes(&l.recommend), l.why));
            }
        }
        if !self.unchecked.is_empty() {
            out.push_str(&format!("not checked (concurrency not asked): {}\n", self.unchecked.join(", ")));
        }
        out.push_str(&format!("recommend {} (need {}): {}\n", classes(&self.recommend), self.need, self.why));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::Completion;

    fn out(name: &str, ids: &[u64]) -> Entry {
        let mut c = Completion {
            token_ids: Some(ids.to_vec()),
            usage: Some(crate::http::Usage { completion_tokens: Some(ids.len() as u64), ..Default::default() }),
            ..Default::default()
        };
        c.message.content = ids.iter().map(u64::to_string).collect::<Vec<_>>().join(" ");
        Entry::of(name, &c)
    }

    #[test]
    fn a_level_that_repeats_supports_identical_and_one_that_forks_names_its_first_divergence() {
        let same = vec![vec![out("a", &[1, 2, 3])]; 3];
        let l = judge(1, None, &same);
        assert_eq!((l.identical, l.compared, l.diverged, l.recommend.clone()), (Some(true), 2, 0, identical_class()));
        assert!(l.why.contains("token_ids") && !l.why.contains("on text"), "{}", l.why);

        // Two streams; stream 1 forks at token 2 in round 2, stream 0 at token 1 in round 3: the lower index wins.
        let rounds = vec![
            vec![out("a", &[1, 2, 3]), out("b", &[4, 5, 6])],
            vec![out("a", &[1, 2, 3]), out("b", &[4, 5, 9])],
            vec![out("a", &[1, 8, 3]), out("b", &[4, 5, 6])],
        ];
        let l = judge(2, Some("decode@c2".into()), &rounds);
        assert_eq!((l.identical, l.compared, l.diverged), (Some(false), 4, 2));
        let f = l.first_divergence.as_ref().unwrap();
        assert_eq!((f.round, f.stream, f.divergence.index, f.prompt.as_str()), (3, 0, 1, "a"));
        assert_eq!(l.recommend, fork_classes());
        assert!(l.why.contains("forked at c2 (token 1, round 3, stream 0)"), "{}", l.why);
        // What verdict does: MORE until tokens per step settles, FAIL undecided at the cap, flat on small noise.
        assert!(l.why.contains("MORE until") && l.why.contains("FAIL if it is still undecided at max_pairs"));
        assert!(l.why.contains("settles flat only when the fork noise is small"), "{}", l.why);

        // Text alone repeats too, and says what it cannot see.
        let mut t = Completion::default();
        t.message.content = "same".into();
        let text = vec![vec![Entry::of("a", &t)]; 2];
        assert!(judge(1, None, &text).why.contains("on text"));
    }

    #[test]
    fn a_level_cut_short_keeps_a_fork_it_saw_and_is_otherwise_not_measured() {
        let forked = [vec![out("a", &[1])], vec![out("a", &[2])]];
        let l = cut_short(4, None, &forked, "round 3, stream 0: timeout".into());
        assert_eq!((l.identical, l.recommend.clone()), (Some(false), fork_classes()));
        assert!(l.error.is_some() && l.why.contains("seen in the 2 rounds before a request failed"), "{}", l.why);
        let same = [vec![out("a", &[1])], vec![out("a", &[1])]];
        let l = cut_short(4, None, &same, "round 3, stream 0: timeout".into());
        assert_eq!((l.identical, l.compared, l.recommend.is_empty()), (None, 1, true));
        assert!(l.why.contains("not measured: a request failed after 2 complete round(s)"), "{}", l.why);
    }

    #[test]
    fn identical_needs_every_level_measured_and_one_forking_or_sampled_level_decides() {
        let same = judge(1, None, &[vec![out("a", &[1])], vec![out("a", &[1])]]);
        let forked = judge(4, None, &[vec![out("a", &[1])], vec![out("a", &[2])]]);
        let (r, why) = overall(&[same.clone(), forked.clone()], &[]);
        assert_eq!(r, fork_classes());
        assert!(why.contains("forks at c4"), "{why}");
        // A level not measured: never identical, whatever the others did.
        let missing = Level { error: Some("round 3: timeout".into()), ..level_of(8, Some("decode@c8".into())) };
        let (r, why) = overall(&[same.clone(), missing.clone()], &[]);
        assert!(r.is_empty(), "{r:?}");
        assert!(why.contains("decode@c8 (c8) not measured: run again"), "{why}");
        // A fork stays decisive beside it.
        let (r, why) = overall(&[forked, missing.clone()], &[]);
        assert_eq!(r, fork_classes());
        assert!(why.contains("forks at c4") && why.contains("decode@c8 (c8) not measured"), "{why}");
        assert!(overall(&[missing], &[]).0.is_empty());
        // A level that samples without a seed cannot be identical.
        let sampled = Level { sampled: true, identical: Some(false), ..level_of(2, Some("chat@c2".into())) };
        let (r, why) = overall(&[same.clone(), sampled], &[]);
        assert_eq!(r, fork_classes());
        assert!(why.contains("chat@c2 (c2) sample without a fixed seed"), "{why}");
        // Shapes left out by --concurrency are named, and identical is not claimed for them.
        let (r, why) = overall(std::slice::from_ref(&same), &["code@c8".into()]);
        assert!(r.is_empty() && why.contains("bench.shapes code@c8 were not"), "{why}");
        assert_eq!(overall(&[same], &[]).0, identical_class());
    }

    #[test]
    fn a_request_that_samples_without_a_seed_cannot_repeat() {
        let req = |v: Value| v.as_object().unwrap().clone();
        assert_eq!(unseeded_sampling(&req(json!({"temperature": 0}))), None);
        assert_eq!(unseeded_sampling(&req(json!({"temperature": 0.0, "top_k": 1}))), None);
        assert_eq!(unseeded_sampling(&req(json!({"temperature": 0.7, "seed": 3}))), None);
        assert_eq!(unseeded_sampling(&req(json!({"temperature": 0.7}))).as_deref(), Some("temperature 0.7"));
        let default = unseeded_sampling(&req(json!({"top_p": 0.9}))).unwrap();
        assert!(default.contains("default temperature"), "{default}");
        assert!(unseeded_sampling(&req(json!({"temperature": 1, "seed": null}))).is_some());
    }
}
