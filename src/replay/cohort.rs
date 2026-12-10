//! `replay run --mode frozen --cache warm`: a steady cohort (`sonde-llm/session-replay-run/v2`, docs/replay.md). N
//! recorded turns of one class, one per lineage group and the same N in every block, run together at one declared
//! length. Each stream's timed body is sent first for one token (its warm-up), then twice more (its probes) before the
//! next stream's warm-up: the probes' equal cached tokens are the hit every timed request of that stream must read. A
//! repetition starts once every stream of the previous one ended, and records each stream's decode rate inside the
//! all-stream window (usage on every frame) and the server's preemptions. The record holds counts, timings and closed
//! labels, never corpus text.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    Cache, Evidence, NO_FORCING, Options, Run, Status, build, category, declared, derive, negotiate, prepare,
    probe_forcing, record, sent_sha256, split_request, turn_record,
};
use crate::bench::{pass, patient, pressure::Watch, runner};
use crate::check::Ctx;
use crate::cliff::telemetry;
use crate::http::{self, ApiError, Completion, round3};
use crate::kl::sampled::{canonical_json, sha256_hex};
use crate::schema::config_err;
use crate::session::{self, Corpus, Finish, Turn};

pub const RUN_SCHEMA_V2: &str = "sonde-llm/session-replay-run/v2";
pub const REGIME: &str = "steady_cohort";
/// The fewest tokens every stream must decode inside a repetition's all-stream window, else `short_window`.
pub const MIN_WINDOW_TOKENS: u64 = 32;
/// The fewest declared blocks a pair can call `ok`: fewer give no usable interval (`too_few_blocks`).
pub const MIN_BLOCKS: u32 = 3;
const NO_FRAME_USAGE: &str = "the server sends no usage on every streamed frame (stream_options.continuous_usage_stats), \
                              so no stream's decode inside the all-stream window can be counted: enable it on the \
                              server before a steady cohort";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Class {
    /// Recorded thinking tokens at least half of the recorded output.
    Thinking,
    /// A recorded tool call.
    Tool,
}

/// The counts every block record of both arms must carry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Declared {
    pub blocks: u32,
    pub repetitions: u32,
    pub cohort_tokens: u64,
}

/// The cohort `replay run --cache warm` was asked for.
pub struct Plan {
    pub concurrency: u32,
    pub declared: Declared,
    pub class: Class,
    pub min_input_tokens: u64,
}

/// The cohort's turns (corpus positions, in stream order) and how they were drawn.
#[derive(Debug, Clone, Serialize)]
pub struct Selection {
    pub class: Class,
    pub min_input_tokens: u64,
    pub eligible: usize,
    pub selection_sha256: String,
    #[serde(skip)]
    turns: Vec<usize>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Warmup {
    pub stream: u32,
    /// `ok`, `warmup_unproven` (the probes read apart, under 0.9 of the prompt, or no cached tokens) or `error` (no
    /// row is written for it).
    pub status: &'static str,
    pub prompt_tokens: Option<u64>,
    /// The warm-up's own read, recorded and not gated: a prefix already cached is harmless when every timed request
    /// must still hit.
    pub cached_tokens: Option<u64>,
    /// The two probes' reads: equal, they are the stream's expected hit.
    pub probe_cached_tokens: [Option<u64>; 2],
}

#[derive(Debug, Clone, Serialize)]
pub struct Repetition {
    pub index: u32,
    /// The all-stream window's span, and the fewest tokens a stream decoded inside it; null without a window or usage
    /// on every frame.
    pub window_s: Option<f64>,
    pub window_tokens_min: Option<u64>,
    /// Information only: per stream, the share of its decode steps past `skip_steps` inside the window; the lowest.
    pub overlap: Option<f64>,
    pub decode_aggregate_tok_s: Option<f64>,
    /// The preemption counter's growth over the repetition; null when it could not be read.
    pub preemptions: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Steady {
    pub regime: &'static str,
    pub declared: Declared,
    /// The profile's `bench.skip_steps`, which opens every repetition's window: arms that differ never join.
    pub skip_steps: usize,
    pub cohort: Selection,
    /// Why the block ended early: `warmup_unproven` (no timed request sent) or `error`.
    pub stopped: Option<&'static str>,
    /// Evidence absent, by label: `no_cached_tokens`, `no_usage`, `no_timing` and `expected_hit_unstable` (a read
    /// above the probes') per row, `no_preemption_counter` and `no_frame_usage` per repetition. Never a pass.
    pub missing_evidence: BTreeMap<&'static str, u64>,
    pub warmups: Vec<Warmup>,
    pub repetitions: Vec<Repetition>,
}

impl Steady {
    /// Nothing that keeps a pair of this block from `ok`, on this side.
    pub fn clean(&self) -> bool {
        self.stopped.is_none()
            && self.missing_evidence.is_empty()
            && self.repetitions.len() == self.declared.repetitions as usize
            && self
                .repetitions
                .iter()
                .all(|r| r.window_tokens_min.is_some_and(|t| t >= MIN_WINDOW_TOKENS) && r.preemptions == Some(0.0))
    }

    pub fn terminal(&self) -> String {
        let fewest = self.repetitions.iter().map(|r| r.window_tokens_min.unwrap_or(0)).min().unwrap_or(0);
        let low = self.repetitions.iter().map(|r| r.overlap.unwrap_or(0.0)).reduce(f64::min).unwrap_or(0.0);
        let preempted: f64 = self.repetitions.iter().filter_map(|r| r.preemptions).sum();
        format!(
            "cohort: {} of {} repetitions, stopped {:?}; fewest window tokens {fewest} (floor {MIN_WINDOW_TOKENS}); \
             lowest overlap {low:.3}; preemptions {preempted}; missing evidence {:?}\n",
            self.repetitions.len(),
            self.declared.repetitions,
            self.stopped,
            self.missing_evidence,
        )
    }
}

/// Eligible: the class, sampled (a recorded temperature of 0 is not), at least `min_input_tokens` recorded, no image,
/// and a first message the tag can lead.
fn eligible(t: &Turn, p: &Plan) -> bool {
    let r = &t.recorded;
    let out = r.output_tokens.unwrap_or(0);
    let class = r.class_tokens.as_ref().is_some_and(|c| match p.class {
        Class::Thinking => out > 0 && 2 * c.thinking >= out,
        Class::Tool => r.finish_reason == Some(Finish::ToolCalls) && c.tool > 0,
    });
    let sampled = t.request.get("temperature").and_then(Value::as_f64) != Some(0.0);
    class
        && sampled
        && t.images.is_empty()
        && r.input_tokens.unwrap_or(0) >= p.min_input_tokens
        && prepare(&t.messages, "0", &BTreeMap::new()).is_ok()
}

/// The first N eligible turns of distinct lineage groups, ordered by sha256(seed, request hash): the block is not in
/// the key, so every block and both arms draw the same N. Fewer is refused, never a smaller cohort.
pub fn select(corpus: &Corpus, p: &Plan, seed: &str) -> Result<Selection, String> {
    let groups = session::turn_groups(corpus);
    let mut order: Vec<(String, usize)> = (corpus.turns.iter().enumerate())
        .filter(|(_, t)| eligible(t, p))
        .map(|(i, t)| (sha256_hex(format!("{seed}\u{1f}{}", t.corpus_request_sha256).as_bytes()), i))
        .collect();
    order.sort();
    let mut seen = BTreeSet::new();
    let turns: Vec<usize> =
        order.iter().map(|o| o.1).filter(|i| seen.insert(groups[*i])).take(p.concurrency as usize).collect();
    if turns.len() < p.concurrency as usize {
        return Err(format!(
            "the corpus has {} eligible turn(s) of distinct lineage groups for this class, under --concurrency {}: a \
             cohort is never shrunk",
            turns.len(),
            p.concurrency
        ));
    }
    let hashes: Vec<&str> = turns.iter().map(|i| corpus.turns[*i].corpus_request_sha256.as_str()).collect();
    let selection_sha256 = sha256_hex(&canonical_json(&json!(hashes)));
    Ok(Selection {
        class: p.class,
        min_input_tokens: p.min_input_tokens,
        eligible: order.len(),
        selection_sha256,
        turns,
    })
}

/// The pressure scrape stays on the profile's own endpoint host: a metrics URL elsewhere is never read.
fn metrics_on_endpoint(ctx: &Ctx) -> bool {
    let host = |u: &str| http::check_base_url(u).ok().and_then(|u| u.host_str().map(str::to_ascii_lowercase));
    host(&telemetry::metrics_url(ctx)).is_some_and(|h| Some(h) == host(&ctx.client.root))
}

/// A timed request against its expected hit: H ≤ cached ≤ prompt, then the declared length.
fn row_status(c: &Completion, hit: u64, tokens: u64) -> Status {
    match (c.gen_tokens(), c.cached_tokens()) {
        (None, _) => Status::NoUsage,
        (_, None) => Status::NoCachedTokens,
        (_, Some(read)) if read < hit || c.prompt_tokens().is_some_and(|p| read > p) => Status::PrefixMiss,
        (Some(g), _) if g < tokens => Status::EarlyStop,
        _ => Status::Completed,
    }
}

/// The block: negotiation and the forcing probe as at c1, every body built, each stream warmed and probed in turn,
/// then the repetitions behind their barrier. A failed warm-up or request ends the block (`stopped`).
pub async fn run(ctx: &Ctx, corpus: &Corpus, o: &Options, plan: &Plan, cohort: Selection) -> anyhow::Result<Run> {
    let mechanisms = declared(&ctx.profile);
    if mechanisms.is_empty() {
        return Err(config_err(NO_FORCING));
    }
    let input = negotiate(ctx, o.force_input).await?;
    let token = input.evidence == Evidence::TokenIds;
    let forcing = probe_forcing(ctx, token, &mechanisms).await?;
    let (effort_rendered, groups) = (input.reasoning_effort_rendered != Some(false), session::turn_groups(corpus));
    let n = plan.declared.cohort_tokens;
    let (mut rows, mut bodies, mut warmups, mut stopped) = (Vec::new(), Vec::new(), Vec::new(), None);
    for (k, &i) in cohort.turns.iter().enumerate() {
        let t = &corpus.turns[i];
        let split = split_request(&t.request, token, effort_rendered, false);
        let mut r = turn_record(o, t, groups[i], &split, token);
        (r.cache_preparation, r.concurrency, r.stream) = (Cache::Warm, plan.concurrency, Some(k as u32));
        r.recorded_class_split_describes_replayed_tokens = false;
        r.budget = json!({"cap": t.budget.cap, "frozen": t.budget.frozen, "cohort": n});
        r.request_deviation.push("budget_cohort");
        r.request_deviation.sort();
        let (tag, seed) = derive(&o.seed, o.block, t);
        let mut fields = split.fields.clone();
        fields.extend([("stream".into(), json!(true)), ("max_tokens".into(), json!(n)), ("seed".into(), json!(seed))]);
        fields.insert("stream_options".into(), json!({"continuous_usage_stats": true}));
        forcing.apply(&mut fields, n);
        let messages = prepare(&t.messages, &tag, &BTreeMap::new()).map_or(Value::Null, |m| m.0);
        let mut w = Warmup { stream: k as u32, status: "ok", ..Default::default() };
        // The warm-up is the timed body at one token without the forcing key; the probes resend it at once, before
        // the next stream's warm-up can evict it. A probe that re-prefilled an evicted tail re-caches it: the next
        // one reads more.
        let outcome = async {
            let b = build(ctx, token, &messages, &split.template, &fields).await?;
            let mut warm = b.body.clone();
            if let Some(m) = warm.as_object_mut() {
                m.remove(forcing.key());
                m.insert("max_tokens".into(), json!(1));
            }
            let first = ctx.client.send(b.path, warm.clone(), patient(ctx)).await?;
            let probe = ctx.client.send(b.path, warm.clone(), patient(ctx)).await?;
            let again = ctx.client.send(b.path, warm, patient(ctx)).await?;
            Ok::<_, ApiError>((b, first, [probe, again]))
        };
        match outcome.await {
            Err(e) => (w.status, r.error_category) = ("error", Some(category(&e))),
            Ok((_, first, _)) if first.step_times.is_empty() || first.step_tokens.len() != first.step_times.len() => {
                return Err(config_err(NO_FRAME_USAGE));
            }
            Ok((b, first, probes)) => {
                (w.prompt_tokens, w.cached_tokens) = (first.prompt_tokens(), first.cached_tokens());
                w.probe_cached_tokens = probes.each_ref().map(Completion::cached_tokens);
                let [one, two] = w.probe_cached_tokens;
                let read = |p: &Completion| p.prompt_tokens().is_none() || runner::cache_missed(p);
                if one.is_none() || one != two || probes.iter().any(read) {
                    w.status = "warmup_unproven";
                }
                r.sent_request_sha256 = Some(sent_sha256(&b.body, None));
                r.sent_request_sha256_without_forcing = Some(sent_sha256(&b.body, Some(forcing.key())));
                (r.input_token_sha256, r.prep_prompt_tokens) = (b.ids.clone(), w.prompt_tokens);
                r.expected_cached_tokens = one;
                bodies.push(b);
            }
        }
        let status = w.status;
        warmups.push(w);
        rows.push(r);
        if status != "ok" {
            stopped = Some(status);
            break;
        }
    }
    let watch = if metrics_on_endpoint(ctx) { Watch::default() } else { Watch::off() };
    let skip = ctx.profile.bench.skip_steps;
    let (mut turns, mut repetitions, mut missing) = (Vec::new(), Vec::new(), BTreeMap::new());
    for index in 0..plan.declared.repetitions {
        if stopped.is_some() {
            break;
        }
        // Pressure notes name the metrics URL: they are dropped, and only the numbers are kept.
        let mut notes = Vec::new();
        let watching = watch.start(ctx, &mut notes).await;
        let tasks: Vec<_> = (bodies.iter())
            .map(|b| {
                let (ctx, path, body) = (ctx.clone(), b.path, b.body.clone());
                tokio::spawn(async move { ctx.client.send(path, body, patient(&ctx)).await })
            })
            .collect();
        let mut done = Vec::with_capacity(tasks.len());
        for t in tasks {
            done.push(t.await.unwrap_or_else(|_| Err(ApiError::Transport("stream task failed".into()))));
        }
        let pressure = watching.stop(ctx, "cohort", &mut notes).await;
        let (stats, inside) =
            pass::analyze_streams(&done, n, skip, plan.concurrency).map_or((None, vec![]), |a| (Some(a.0), a.1));
        let preemptions = pressure.and_then(|p| p.preemptions);
        let had = !inside.is_empty();
        repetitions.push(Repetition {
            index,
            window_s: stats.as_ref().filter(|_| had).map(|s| s.window_s),
            window_tokens_min: inside.iter().map(|w| w.tokens).min(),
            overlap: inside.iter().map(|w| w.share).reduce(f64::min).map(round3),
            decode_aggregate_tok_s: stats.as_ref().and_then(|s| s.decode_aggregate_tok_s),
            preemptions,
        });
        let mut absent = |label| *missing.entry(label).or_insert(0) += 1;
        if preemptions.is_none() {
            absent("no_preemption_counter");
        }
        if stats.is_some() && !had {
            absent("no_frame_usage");
        }
        for (k, (out, row)) in done.iter().zip(&rows).enumerate() {
            let mut r = row.clone();
            r.repetition = Some(index);
            r.window_decode_tok_s = inside.get(k).map(|w| round3(w.tokens as f64 / w.seconds));
            let status = match out {
                Err(e) => {
                    (r.error_category, stopped) = (Some(category(e)), Some("error"));
                    Status::Error
                }
                Ok(c) => {
                    r.observe(c);
                    row_status(c, r.expected_cached_tokens.unwrap_or(u64::MAX), n)
                }
            };
            match status {
                Status::NoCachedTokens => absent("no_cached_tokens"),
                Status::NoUsage => absent("no_usage"),
                Status::Completed if r.ttft_s.is_none() || r.decode_tok_s.is_none() => absent("no_timing"),
                _ => {}
            }
            if status == Status::Completed && r.cached_tokens.zip(r.expected_cached_tokens).is_some_and(|(c, h)| c > h)
            {
                absent("expected_hit_unstable");
            }
            (r.status, r.fixed_work) = (status.label(), status == Status::Completed);
            turns.push(r);
        }
    }
    let mut run = record(ctx, corpus, o, input, &forcing, turns);
    (run.schema, run.concurrency, run.recorded_class_split_describes_replayed_tokens) =
        (RUN_SCHEMA_V2, plan.concurrency, false);
    let declared = plan.declared.clone();
    run.cohort = Some(Steady {
        regime: REGIME,
        declared,
        skip_steps: skip,
        cohort,
        stopped,
        missing_evidence: missing,
        warmups,
        repetitions,
    });
    Ok(run)
}
