//! Floor cells: Spec-Bench-style prompts, one category after another, each behind a fresh filler prefix so every
//! request pays its own prefill while other streams decode. floor-long adds one cached high-context stream to the
//! busiest mix, the load an agent with a long session puts beside everyone else.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;
use serde_json::{Value, json};

use super::receipt::{Cell, CellKind, PromptSet};
use super::{Plan, patient, qualify_request, runner};
use crate::check::Ctx;
use crate::cliff::{self, long_concurrency::long_tokens};
use crate::http::round3;
use crate::schema::config_err;
use crate::stats::median;
use crate::workload::filler;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BenchPrompt {
    pub category: String,
    pub text: String,
}

impl BenchPrompt {
    #[cfg(test)]
    fn new(category: &str, text: &str) -> Self {
        BenchPrompt { category: category.into(), text: text.into() }
    }
}

/// One dataset line: Spec-Bench / MT-Bench (`turns`, first turn used) or a single `prompt`. Other fields are ignored.
#[derive(Deserialize)]
struct Line {
    category: String,
    #[serde(default)]
    turns: Option<Vec<String>>,
    #[serde(default)]
    prompt: Option<String>,
}

/// JSONL prompts; blank lines are skipped and any other unusable line is refused with its 1-based number.
pub fn parse_dataset(text: &str) -> Result<Vec<BenchPrompt>, String> {
    let mut out = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        if raw.trim().is_empty() {
            continue;
        }
        let n = i + 1;
        let line: Line = serde_json::from_str(raw).map_err(|e| format!("line {n}: {e}"))?;
        let text = match (line.turns, line.prompt) {
            (Some(turns), _) => turns.into_iter().next(),
            (None, prompt) => prompt,
        };
        let text = text
            .filter(|t| !t.trim().is_empty())
            .ok_or_else(|| format!("line {n}: needs a non-empty \"turns\" list or \"prompt\""))?;
        if line.category.trim().is_empty() {
            return Err(format!("line {n}: empty \"category\""));
        }
        out.push(BenchPrompt { category: line.category, text });
    }
    if out.is_empty() {
        return Err("dataset holds no prompts".into());
    }
    Ok(out)
}

pub fn load_dataset(path: &Path) -> anyhow::Result<Vec<BenchPrompt>> {
    let text = std::fs::read_to_string(path).map_err(|e| config_err(format!("{}: {e}", path.display())))?;
    parse_dataset(&text).map_err(|e| config_err(format!("{}: {e}", path.display())))
}

/// The data asset the built-in prompts live in, byte for byte: its id names the set in every receipt.
pub const BUILTIN_PROMPT_SET_ID: &str = "builtin/v1";
const BUILTIN_PROMPTS: &str = include_str!("../../assets/prompts/builtin-v1.jsonl");

/// The built-in set: eight categories in the spirit of Spec-Bench, written for sonde-llm.
pub fn builtin() -> Vec<BenchPrompt> {
    parse_dataset(BUILTIN_PROMPTS).expect("the built-in prompt asset is valid JSONL")
}

/// Long-horizon reasoning prompts for `floor-deep@c1`: multi-step systems/algorithms/debugging tasks that sustain
/// genuine high-entropy thinking past `floor_max_tokens` without post-EOS padding.
pub const THINKING_PROMPT_SET_ID: &str = "thinking/v1";
const THINKING_PROMPTS: &str = include_str!("../../assets/prompts/thinking-v1.jsonl");

pub fn thinking_builtin() -> Vec<BenchPrompt> {
    parse_dataset(THINKING_PROMPTS).expect("the built-in thinking prompt asset is valid JSONL")
}

/// The kept prompts' digest as every mode consumes them (grouped by category, dataset order within one): a reorder
/// across categories that sends the same requests keeps it. [`super::fingerprint`] and [`prompt_set`] share it.
pub fn consumed_sha256(prompts: &[BenchPrompt]) -> String {
    let mut by_category: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for p in prompts {
        by_category.entry(&p.category).or_default().push(&p.text);
    }
    super::measure::sha256_json(&by_category)
}

/// A named, digested, counted prompt set for a receipt.
pub fn prompt_set(id: &str, prompts: &[BenchPrompt]) -> PromptSet {
    PromptSet { id: id.into(), sha256: consumed_sha256(prompts), count: prompts.len() }
}

/// Default floor categories: open-ended prose and reasoning (lowest draft acceptance, honest worst-case floor).
pub const DEFAULT_FLOOR_CATEGORIES: &[&str] = &["writing", "reasoning"];

/// Filters a prompt set by `bench.floor_categories`.
/// - `None`: keeps [`DEFAULT_FLOOR_CATEGORIES`] when the dataset has any of them, else keeps all prompts.
/// - `Some([])`: keeps all prompts (disables category filtering).
/// - `Some(cats)`: keeps only prompts whose category matches (case-insensitive); errors if none match.
pub fn filter_floor(prompts: Vec<BenchPrompt>, configured: Option<&[String]>) -> Result<Vec<BenchPrompt>, String> {
    match configured {
        Some([]) => Ok(prompts),
        Some(cats) => {
            let kept: Vec<BenchPrompt> =
                prompts.into_iter().filter(|p| cats.iter().any(|c| c.eq_ignore_ascii_case(&p.category))).collect();
            if kept.is_empty() {
                Err(format!("bench.floor_categories {cats:?} matched no prompt in the dataset"))
            } else {
                Ok(kept)
            }
        }
        None => {
            let kept: Vec<BenchPrompt> = prompts
                .iter()
                .filter(|p| DEFAULT_FLOOR_CATEGORIES.iter().any(|c| c.eq_ignore_ascii_case(&p.category)))
                .cloned()
                .collect();
            if kept.is_empty() { Ok(prompts) } else { Ok(kept) }
        }
    }
}

/// `n` prompts taking the categories in turn (sorted by name) and cycling within each, so every category gets an
/// equal share whatever the dataset's order or balance.
pub fn stratified(prompts: &[BenchPrompt], n: usize) -> Vec<&BenchPrompt> {
    let strata = Strata::new(prompts);
    (0..n).filter_map(|i| strata.nth(i)).collect()
}

/// Prompts grouped by category (sorted by name), indexed in [`stratified`] order without an end.
pub(crate) struct Strata<'a>(Vec<Vec<&'a BenchPrompt>>);

impl<'a> Strata<'a> {
    pub fn new(prompts: &'a [BenchPrompt]) -> Self {
        let mut by_cat: BTreeMap<&str, Vec<&BenchPrompt>> = BTreeMap::new();
        for p in prompts {
            by_cat.entry(&p.category).or_default().push(p);
        }
        Strata(by_cat.into_values().collect())
    }

    /// The `i`-th prompt of the stratified sequence; None only without prompts.
    pub fn nth(&self, i: usize) -> Option<&'a BenchPrompt> {
        let cat = self.0.get(i % self.0.len().max(1))?;
        Some(cat[(i / self.0.len()) % cat.len()])
    }
}

pub(crate) const PREFIX_LEAD: &str =
    "Background notes for this session (the request after them does not depend on them):";

/// A floor request: `words` filler words seeded by `seed` (so no other request shares the prefix), then the prompt.
pub(crate) fn floor_message(words: usize, seed: &str, prompt: &str) -> Value {
    let notes = filler(words, seed);
    json!([{"role": "user", "content": format!("{PREFIX_LEAD}\n{notes}\n\n{prompt}")}])
}

fn floor_jobs(ctx: &Ctx, plan: &Plan, n: usize, cell: &str) -> Vec<Value> {
    let words = cliff::words_for(ctx.profile.bench.floor_prefix_tokens, plan.tokens_per_word);
    stratified(&plan.prompts, n)
        .into_iter()
        .enumerate()
        .map(|(i, p)| floor_message(words, &format!("{}-{cell}-{i}", plan.seed), &p.text))
        .collect()
}

fn strata_count(prompts: &[BenchPrompt]) -> usize {
    prompts.iter().map(|p| p.category.as_str()).collect::<std::collections::BTreeSet<_>>().len().max(1)
}

/// Minimum clean samples before `--target-rse` can stop a closed-loop floor cell: covers every category at least
/// twice and every concurrent slot at least once, so high-variance (spec-decode) cells naturally run to completion
/// while low-variance cells finish early without losing coverage.
fn floor_adaptive(target_rse: Option<f64>, slots: usize, categories: usize) -> Option<runner::AdaptiveStop> {
    let target_rse = target_rse?;
    let cat_floor = categories.max(1) * 2;
    let min_samples = if slots <= 1 { cat_floor.max(4) } else { slots.max(cat_floor).max(8) };
    Some(runner::AdaptiveStop { target_rse, min_samples })
}

fn note_adaptive_stop(id: &str, run: &runner::Run, notes: &mut Vec<String>) {
    if let Some(info) = run.adaptive_stop {
        notes.push(format!(
            "{id}: adaptive stop after {}/{} requests (RSE {:.2}% <= {:.2}% at {} completed)",
            run.background_from,
            info.configured,
            info.achieved_rse * 100.0,
            info.target_rse * 100.0,
            info.completed_at_stop,
        ));
    }
}

pub(crate) async fn floor_cell(
    ctx: &Ctx,
    plan: &Plan,
    c: u32,
    target_rse: Option<f64>,
    notes: &mut Vec<String>,
) -> Cell {
    let cfg = &ctx.profile.bench;
    let configured = if c == 1 { cfg.floor_requests_c1 } else { cfg.floor_requests };
    let id = format!("floor@c{c}");
    // At least one request per slot, so the cell reaches its level.
    let jobs = floor_jobs(ctx, plan, configured.max(c as usize), &id);
    let adaptive = floor_adaptive(target_rse, c as usize, strata_count(&plan.prompts));
    let watch = plan.pressure.start(ctx, notes).await;
    let run = runner::closed_loop_with_extra(ctx, c as usize, jobs, cfg.floor_max_tokens, None, None, adaptive).await;
    let pressure = watch.stop(ctx, &id, notes).await;
    note_adaptive_stop(&id, &run, notes);
    Cell { pressure, ..runner::finish(&id, CellKind::Floor, c, &run, notes) }
}

/// Sampled floor cell (`sampled@c{c}`): measures non-greedy decode (default `temperature=1.0, top_p=0.95` unless
/// `bench.sampled_request` overrides them) so sampled-path sampler optimizations appear in `qualify.json`.
pub(crate) async fn sampled_floor_cell(
    ctx: &Ctx,
    plan: &Plan,
    c: u32,
    target_rse: Option<f64>,
    notes: &mut Vec<String>,
) -> Cell {
    let cfg = &ctx.profile.bench;
    let configured = if c == 1 { cfg.floor_requests_c1 } else { cfg.floor_requests };
    let id = format!("sampled@c{c}");
    let jobs = floor_jobs(ctx, plan, configured.max(c as usize), &id);
    let mut extra = serde_json::Map::new();
    if cfg.sampled_request.is_empty() {
        extra.insert("temperature".into(), json!(1.0));
        extra.insert("top_p".into(), json!(0.95));
    } else {
        extra.extend(cfg.sampled_request.clone());
    }
    let adaptive = floor_adaptive(target_rse, c as usize, strata_count(&plan.prompts));
    let watch = plan.pressure.start(ctx, notes).await;
    let run =
        runner::closed_loop_with_extra(ctx, c as usize, jobs, cfg.floor_max_tokens, Some(&extra), None, adaptive).await;
    let pressure = watch.stop(ctx, &id, notes).await;
    note_adaptive_stop(&id, &run, notes);
    Cell { pressure, ..runner::finish(&id, CellKind::Floor, c, &run, notes) }
}

/// The floor-deep stream's cached context tokens (default 128K, capped inside the served window), or why the cell
/// is skipped.
pub(crate) fn deep_context(ctx: &Ctx) -> Result<u64, String> {
    let cfg = &ctx.profile.bench;
    if cfg.floor_deep_tokens == 0 {
        return Err("floor-deep: disabled (bench.floor_deep_tokens = 0)".into());
    }
    let target = match cliff::window(ctx) {
        Some(win) => cfg.floor_deep_tokens.min(win.saturating_sub(cfg.floor_max_tokens + 1024 + win / 50)),
        None => cfg.floor_deep_tokens,
    };
    if target <= cfg.floor_prefix_tokens * 4 {
        return Err(format!(
            "floor-deep: skipped, target {target} leaves no deep context distinct from the {}-token floor prefix",
            cfg.floor_prefix_tokens
        ));
    }
    Ok(target)
}

/// Concurrency levels for `floor-deep@c*`: empty when disabled (`floor_deep_tokens == 0`), `[1]` by default
/// (preserving legacy single-stream receipts), or sorted/deduplicated `bench.floor_deep_concurrency`.
pub(crate) fn deep_levels(cfg: &crate::schema::BenchConfig) -> Vec<u32> {
    if cfg.floor_deep_tokens == 0 {
        return Vec::new();
    }
    if cfg.floor_deep_concurrency.is_empty() {
        return vec![1];
    }
    let mut levels: Vec<u32> = cfg.floor_deep_concurrency.iter().copied().filter(|&c| c > 0).collect();
    levels.sort_unstable();
    levels.dedup();
    levels
}

/// Deep-context thinking floor (`floor-deep@c{c}`): caches a deep prefix once (or reuses the prefill ramp's
/// already-warmed prefix for zero extra prefill cost) and runs distinct long-horizon reasoning prompts at concurrency
/// `c`, measuring realistic coding-agent decode at depth. Returns the cell plus any newly warmed prefix so subsequent
/// `floor-deep@c*` levels reuse it without re-prefilling.
pub(crate) async fn floor_deep_cell(
    ctx: &Ctx,
    plan: &Plan,
    c: u32,
    cached_prefix: Option<&super::prefill::CachedRampPrefix>,
    target_rse: Option<f64>,
    notes: &mut Vec<String>,
) -> Option<(Cell, Option<super::prefill::CachedRampPrefix>)> {
    let cfg = &ctx.profile.bench;
    if cfg.floor_deep_tokens == 0 {
        return None;
    }
    let target = match deep_context(ctx) {
        Ok(target) => target,
        Err(skipped) => {
            notes.push(skipped);
            return None;
        }
    };
    let id = format!("floor-deep@c{c}");
    let deep_words = cliff::words_for(target, plan.tokens_per_word);
    let reused = cached_prefix.filter(|cp| cp.max_tokens >= target && cp.max_words >= deep_words);
    let (prefix_seed, warm, newly_warmed) = if let Some(cp) = reused {
        (cp.seed.clone(), None, None)
    } else {
        let seed = format!("{}-floor-deep-prefix", plan.seed);
        // Cold prefill once, outside the timed window, so every timed prompt decodes from the cached deep prefix.
        let warm_prompt = super::prefill::ramp_prompt(deep_words, &seed);
        let warm = ctx.client.chat_opts(warm_prompt, qualify_request(ctx, 1), patient(ctx)).await;
        let ok = warm.as_ref().is_ok_and(crate::http::Completion::terminal_ok);
        let cached = ok.then(|| super::prefill::CachedRampPrefix {
            seed: seed.clone(),
            max_tokens: target,
            max_words: deep_words,
        });
        (seed, Some(warm), cached)
    };
    let thinking_owned;
    let deep_prompts: &[BenchPrompt] = if ctx.profile.bench.dataset.is_some() {
        &plan.prompts
    } else {
        thinking_owned = thinking_builtin();
        &thinking_owned
    };
    let slots = c.max(1) as usize;
    let n = if slots == 1 { cfg.floor_deep_requests.max(1) } else { cfg.floor_deep_requests.max(slots * 2) };
    let jobs: Vec<Value> = stratified(deep_prompts, n)
        .into_iter()
        .enumerate()
        .map(|(i, p)| {
            // Keep c1 (<=12 prompts) identical to legacy prompts; distinguish wrapped cycles at high concurrency so
            // simultaneous streams follow distinct reasoning trajectories.
            if i < deep_prompts.len() {
                super::prefill::ramp_task_prompt(deep_words, &prefix_seed, &p.text)
            } else {
                let cycle = i / deep_prompts.len() + 1;
                let text = format!("{}\n\nProvide an alternative approach (pass {cycle}).", p.text);
                super::prefill::ramp_task_prompt(deep_words, &prefix_seed, &text)
            }
        })
        .collect();
    let adaptive = floor_adaptive(target_rse, slots, strata_count(deep_prompts));
    let watch = plan.pressure.start(ctx, notes).await;
    let run = runner::closed_loop_with_extra(ctx, slots, jobs, cfg.floor_max_tokens, None, None, adaptive).await;
    let pressure = watch.stop(ctx, &id, notes).await;
    note_adaptive_stop(&id, &run, notes);
    let mut cell = Cell { pressure, ..runner::finish(&id, CellKind::FloorDeep, c.max(1), &run, notes) };
    cell.target_tokens = Some(target);
    let cached: Vec<f64> = run
        .done
        .iter()
        .filter(|c| c.terminal_ok())
        .filter_map(|c| c.cached_tokens().filter(|&ct| ct > 0))
        .map(|ct| ct as f64)
        .collect();
    cell.cached_tokens_p50 = median(&cached);
    runner::note_cache_misses(&id, "deep request(s)", &run.done, notes);
    if let Some(warm) = warm {
        runner::count_warmup(&mut cell, warm, notes);
    }
    Some((cell, newly_warmed))
}

/// The floor-long stream's prompt tokens at top level `c`, or why the cell is skipped.
pub(crate) fn long_context(ctx: &Ctx, c: u32) -> Result<u64, String> {
    let cfg = &ctx.profile.bench;
    if c < 2 {
        return Err("floor-long: skipped, the top concurrency level leaves no slot beside the long stream".into());
    }
    let Some(win) = cliff::window(ctx) else {
        return Err("floor-long: skipped, served window unknown (no max_model_len from /v1/models); set \
                    context_window or bench.long_ctx_tokens"
            .into());
    };
    let long = long_tokens(cfg.long_ctx_tokens, ctx.profile.cliff.long_fraction, win, cfg.floor_max_tokens);
    if long <= cfg.floor_prefix_tokens * 4 {
        return Err(format!(
            "floor-long: skipped, window {win} leaves no high-context request distinct from the {}-token floor prefix",
            cfg.floor_prefix_tokens
        ));
    }
    Ok(long)
}

/// The top level with one slot always decoding a cached high-context request. Needs the served window to size it.
/// A cell whose long stream finished no request holds no high-context request: that request is one of its errors.
/// When `cached_prefix` already warmed a prefix at least as deep as `long`, reuses that prefix directly and skips
/// the redundant cold prefill warm-up.
pub(crate) async fn floor_long_cell(
    ctx: &Ctx,
    plan: &Plan,
    cached_prefix: Option<&super::prefill::CachedRampPrefix>,
    target_rse: Option<f64>,
    notes: &mut Vec<String>,
) -> Option<Cell> {
    let cfg = &ctx.profile.bench;
    let c = plan.top;
    let long = match long_context(ctx, c) {
        Ok(long) => long,
        Err(skipped) => {
            notes.push(skipped);
            return None;
        }
    };
    let id = format!("floor-long@c{c}");
    let long_words = cliff::words_for(long, plan.tokens_per_word);
    let reused = cached_prefix.filter(|cp| cp.max_tokens >= long && cp.max_words >= long_words);
    let (long_prompt, warm) = if let Some(cp) = reused {
        (super::prefill::ramp_prompt(long_words, &cp.seed), None)
    } else {
        let prompt = cliff::prompt(long_words, &format!("{}-{id}-long", plan.seed));
        // Cold prefill once, outside the timed window, so the long stream decodes from cache like a resumed session.
        let warm = ctx.client.chat_opts(prompt.clone(), qualify_request(ctx, 1), patient(ctx)).await;
        (prompt, Some(warm))
    };
    let jobs = floor_jobs(ctx, plan, cfg.floor_requests.max(c as usize), &id);
    let slots = c as usize - 1;
    let adaptive = floor_adaptive(target_rse, slots, strata_count(&plan.prompts));
    let watch = plan.pressure.start(ctx, notes).await;
    let run =
        runner::closed_loop_with_extra(ctx, slots, jobs, cfg.floor_max_tokens, None, Some(long_prompt), adaptive).await;
    let pressure = watch.stop(ctx, &id, notes).await;
    note_adaptive_stop(&id, &run, notes);
    let mut cell = Cell { pressure, ..runner::finish(&id, CellKind::FloorLong, c, &run, notes) };
    // The long stream's own usage and decode rate stay visible apart from the shorter concurrent streams.
    let long_prompts: Vec<f64> = run.done[run.background_from..]
        .iter()
        .filter(|c| c.terminal_ok())
        .filter_map(|c| c.prompt_tokens())
        .map(|n| n as f64)
        .collect();
    cell.long_prompt_tokens = median(&long_prompts);
    let long_rates: Vec<f64> = run.done[run.background_from..]
        .iter()
        .filter(|c| c.terminal_ok())
        .filter_map(|c| runner::stream(c).map(|s| s.rate))
        .collect();
    cell.long_decode_tok_s_p50 = median(&long_rates).map(round3);
    runner::note_cache_misses(&id, "long request(s)", &run.done[run.background_from..], notes);
    if let Some(warm) = warm {
        runner::count_warmup(&mut cell, warm, notes);
    }
    Some(cell)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_line_shapes_load() {
        let text = "{\"question_id\": 1, \"category\": \"math\", \"turns\": [\"first\", \"second\"]}\n\n\
                    {\"category\": \"qa\", \"prompt\": \"why\"}\n";
        let p = parse_dataset(text).unwrap();
        assert_eq!(p, vec![BenchPrompt::new("math", "first"), BenchPrompt::new("qa", "why")]);
    }

    #[test]
    fn bad_lines_name_their_line_number() {
        for (text, needle) in [
            ("{\"category\": \"a\", \"prompt\": \"x\"}\nnot json\n", "line 2:"),
            ("\n{\"prompt\": \"x\"}\n", "line 2:"),
            ("{\"category\": \"a\", \"turns\": []}\n", "line 1: needs"),
            ("{\"category\": \"a\"}\n", "line 1: needs"),
            ("{\"category\": \"a\", \"turns\": [3]}\n", "line 1:"),
            ("{\"category\": \" \", \"prompt\": \"x\"}\n", "line 1: empty"),
        ] {
            let e = parse_dataset(text).unwrap_err();
            assert!(e.starts_with(needle), "{text:?}: {e}");
        }
        assert!(parse_dataset("\n\n").is_err());
    }

    #[test]
    fn stratification_alternates_categories() {
        let p = vec![
            BenchPrompt::new("b", "b1"),
            BenchPrompt::new("a", "a1"),
            BenchPrompt::new("a", "a2"),
            BenchPrompt::new("b", "b2"),
            BenchPrompt::new("a", "a3"),
        ];
        let got: Vec<&str> = stratified(&p, 7).iter().map(|p| p.text.as_str()).collect();
        assert_eq!(got, ["a1", "b1", "a2", "b2", "a3", "b1", "a1"]);
    }

    #[test]
    fn builtin_set_covers_eight_categories() {
        let cats: std::collections::BTreeSet<String> = builtin().into_iter().map(|p| p.category).collect();
        assert_eq!(cats.len(), 8);
        assert_eq!(builtin().len(), 34);
    }

    /// The default floor's digest is pinned: an edit to any built-in prompt or to the digest rule moves it.
    #[test]
    fn the_builtin_digest_is_pinned() {
        let kept = filter_floor(builtin(), None).unwrap();
        assert_eq!(kept.len(), 16);
        assert_eq!(consumed_sha256(&kept), "sha256:4b13b568788487428ae952b2da137dd6f69a9b3b6b0e9ba9335e20b6f9fa990b");
    }

    #[test]
    fn thinking_builtin_loads_twelve_distinct_prompts() {
        let prompts = thinking_builtin();
        assert_eq!(prompts.len(), 12);
        assert!(prompts.iter().all(|p| p.category == "thinking" && p.text.len() > 150));
    }

    #[test]
    fn deep_context_targets_128k_and_caps_cleanly_to_window() {
        use crate::http::{Client, Deadline};
        use crate::schema::TargetProfile;
        let mk = |window: Option<u64>, deep_tokens: u64| {
            let mut profile = TargetProfile::default();
            profile.bench.floor_deep_tokens = deep_tokens;
            let client = Client::new("http://127.0.0.1:9/v1", "m", None, 1.0, Deadline::after(1.0)).unwrap();
            Ctx::new(client, profile, false, window)
        };
        // 256K+ window hits exact 128K (131,072).
        assert_eq!(deep_context(&mk(Some(262_144), 131_072)), Ok(131_072));
        // Unknown window keeps configured 128K.
        assert_eq!(deep_context(&mk(None, 131_072)), Ok(131_072));
        // 128K window leaves room for answer + margin without overflowing max_model_len.
        let capped = deep_context(&mk(Some(131_072), 131_072)).unwrap();
        assert!(capped > 120_000 && capped < 130_000, "{capped}");
        // Disabled with 0, or skipped when window is too small to distinguish from the 2K floor prefix.
        assert!(deep_context(&mk(Some(262_144), 0)).is_err());
        assert!(deep_context(&mk(Some(8192), 131_072)).is_err());
    }
}
