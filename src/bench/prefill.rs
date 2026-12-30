//! Prefill curve across context depths.
//!
//! By default, `prefill_cells` runs a chained 2× geometric ramp from 4K up to ~95 % of the served window, growing a
//! single prompt with a fixed leading instruction so each rung is a byte-identical prefix of the next. On a
//! prefix-caching server, each rung prefills only the newly appended tokens (`prompt_tokens - cached_tokens`), so the
//! entire multi-point curve costs the same GPU time as one full-context prefill while measuring incremental append
//! prefill speed at every depth. If the server does not report `usage.prompt_tokens_details.cached_tokens`, the ramp
//! switches to fresh cold nonces so no rate is guessed.
//!
//! Setting `bench.prefill_ramp` to `[]` falls back to the legacy single-length cold prefill cell (`bench.prefill_tokens`).

use std::collections::BTreeSet;

use serde_json::{Value, json};

use super::receipt::{Cell, CellKind, fmt_depth};
use super::runner::{self, prefill_s, stream, unmeasured};
use super::{PREFILL_REPS, Plan, patient, qualify_request};
use crate::check::Ctx;
use crate::cliff;
use crate::http::{Completion, now_s, round3};
use crate::stats::median;
use crate::workload::filler;

/// Smallest rung of the default geometric ramp (tokens).
const RAMP_START: u64 = 4096;

/// Fixed leading instruction placed *before* the growing filler so rung `i` is a byte-for-byte prefix of rung `i + 1`.
/// Neutral framing lets `floor-deep@c1` reuse the exact cached prefix by appending `Task:\n...`, while prefill rungs
/// with no trailing task elicit open-ended prose/reasoning decode at depth.
const RAMP_HEAD: &str = "Background session notes follow. If a specific task appears at the end after \"Task:\", ignore \
                         the notes and solve only that task; otherwise write a thoughtful, original analysis of the \
                         themes and tradeoffs they raise.";

/// Target token counts for the prefill ramp, ascending and capped inside the served window.
/// An empty result means the profile explicitly disabled the ramp (`prefill_ramp: []`).
pub(crate) fn ramp_targets(window: Option<u64>, prefill_tokens: u64, configured: Option<&[u64]>) -> Vec<u64> {
    let cap = match window {
        Some(win) => win.saturating_sub(1024 + win / 50).max(1),
        None => prefill_tokens.max(1),
    };
    if let Some(list) = configured {
        if list.is_empty() {
            return Vec::new();
        }
        let mut rungs: Vec<u64> = list.iter().filter(|&&n| n > 0).map(|&n| n.min(cap)).collect();
        rungs.sort_unstable();
        rungs.dedup();
        return rungs;
    }
    if cap < RAMP_START {
        return vec![cap];
    }
    let mut rungs = Vec::new();
    let mut t = RAMP_START;
    while t <= cap {
        rungs.push(t);
        match t.checked_mul(2) {
            Some(next) => t = next,
            None => break,
        }
    }
    if let Some(&last) = rungs.last()
        && cap > last.saturating_add(last / 4)
    {
        rungs.push(cap);
    }
    rungs
}

/// Stable cell ID for a prefill rung (`prefill@4k`, `prefill@64k`, ...), avoiding collisions if two rungs round to
/// the same kilotoken count. The ID is the depth label in lower case, so `diff`/`history` join on what readers see.
pub(crate) fn rung_id(target: u64, seen: &mut BTreeSet<String>) -> String {
    let candidate = format!("prefill@{}", fmt_depth(target).to_ascii_lowercase());
    if seen.insert(candidate.clone()) {
        candidate
    } else {
        let exact = format!("prefill@{target}");
        seen.insert(exact.clone());
        exact
    }
}

/// Prompt whose growing filler comes *after* the fixed instruction, preserving prefix-cache identity across rungs.
pub(crate) fn ramp_prompt(words: usize, seed: &str) -> Value {
    json!([{"role": "user", "content": format!("{RAMP_HEAD}\n\n{}", filler(words, seed))}])
}

/// Extends [`ramp_prompt`] with a trailing task so `floor-deep@c1` shares the cached 128K prefix byte for byte while
/// varying the reasoning question across requests.
pub(crate) fn ramp_task_prompt(words: usize, seed: &str, task: &str) -> Value {
    json!([{"role": "user", "content": format!("{RAMP_HEAD}\n\n{}\n\nTask:\n{task}", filler(words, seed))}])
}

/// Prefix left warm in the server's KV cache by a successful chained prefill ramp, reusable by `floor-long`.
pub(crate) struct CachedRampPrefix {
    pub seed: String,
    pub max_words: usize,
}

/// Output of [`prefill_cells`]: the measured prefill cells plus any verified warm prefix left in KV cache.
pub(crate) struct PrefillRun {
    pub cells: Vec<Cell>,
    pub cached_prefix: Option<CachedRampPrefix>,
}

/// Runs the prefill ramp (or the legacy single-length cold cell when `bench.prefill_ramp` is `[]`), invoking
/// `on_cell` after each rung completes. Returning `false` from `on_cell` stops the ramp early (e.g. `--fail-fast-delta`).
pub(crate) async fn prefill_cells_with<F>(ctx: &Ctx, plan: &Plan, notes: &mut Vec<String>, mut on_cell: F) -> PrefillRun
where
    F: FnMut(&Cell) -> bool,
{
    let cfg = &ctx.profile.bench;
    let rungs = ramp_targets(cliff::window(ctx), cfg.prefill_tokens, cfg.prefill_ramp.as_deref());
    if rungs.is_empty() {
        let cell = legacy_cold_prefill(ctx, plan, notes).await;
        let _ = on_cell(&cell);
        return PrefillRun { cells: vec![cell], cached_prefix: None };
    }
    run_ramp(ctx, plan, &rungs, notes, on_cell).await
}

/// The legacy cold prefill's prompt tokens: `bench.prefill_tokens`, capped inside the served window.
pub(crate) fn cold_tokens(ctx: &Ctx) -> u64 {
    let tokens = ctx.profile.bench.prefill_tokens;
    cliff::window(ctx).map_or(tokens, |win| tokens.min(win.saturating_sub(1024 + win / 50)))
}

/// Legacy single-length cold prefill cell (`bench.prefill_tokens`, `PREFILL_REPS` fresh prompts).
async fn legacy_cold_prefill(ctx: &Ctx, plan: &Plan, notes: &mut Vec<String>) -> Cell {
    let target = cold_tokens(ctx);
    let words = cliff::words_for(target, plan.tokens_per_word);
    let jobs = (0..PREFILL_REPS).map(|i| cliff::prompt(words, &format!("{}-prefill-{i}", plan.seed))).collect();
    let watch = plan.pressure.start(ctx, notes).await;
    let run = runner::closed_loop(ctx, 1, jobs, 1, None).await;
    let pressure = watch.stop(ctx, "prefill", notes).await;
    let mut cell = Cell { pressure, ..runner::finish("prefill", CellKind::Prefill, 1, &run, notes) };
    cell.target_tokens = Some(target);
    cell
}

/// Effective `prefill_decode_min_depth`, clamped to the deepest rung so at least the max depth always decodes
/// `prefill_decode_tokens` even when `max_model_len` minus safety margin lands slightly below a nominal threshold.
pub(crate) fn effective_decode_min_depth(rungs: &[u64], configured: Option<u64>) -> Option<u64> {
    let min_depth = configured.filter(|&d| d > 0)?;
    rungs.last().map(|&last| min_depth.min(last))
}

/// Generation cap for one prefill rung: `1` below `eff_min_depth` (pure prefill while still chaining KV cache), else
/// `decode_tokens.max(1)`.
pub(crate) fn rung_max_tokens(target: u64, decode_tokens: u64, eff_min_depth: Option<u64>) -> u64 {
    if eff_min_depth.is_some_and(|d| target < d) { 1 } else { decode_tokens.max(1) }
}

async fn run_ramp<F>(ctx: &Ctx, plan: &Plan, rungs: &[u64], notes: &mut Vec<String>, mut on_cell: F) -> PrefillRun
where
    F: FnMut(&Cell) -> bool,
{
    let ramp_seed = format!("{}-prefill-ramp", plan.seed);
    let decode_tokens = ctx.profile.bench.prefill_decode_tokens;
    let eff_min_depth = effective_decode_min_depth(rungs, ctx.profile.bench.prefill_decode_min_depth);
    let opts = patient(ctx);
    let mut cells = Vec::with_capacity(rungs.len());
    let mut seen_ids = BTreeSet::new();
    let mut cold_fallback = false;
    let mut prev_prompt: Option<u64> = None;
    let mut prev_words: usize = 0;
    let mut saw_cache_hit = false;
    let mut cache_healthy = true;

    for (idx, &target) in rungs.iter().enumerate() {
        let id = rung_id(target, &mut seen_ids);
        let max_tokens = rung_max_tokens(target, decode_tokens, eff_min_depth);
        let extra = qualify_request(ctx, max_tokens);
        if ctx.client.deadline.left().is_err() {
            notes.push(format!("{id}: 1 of 1 request(s) failed or could not be measured: time budget exhausted (x1)"));
            let cell = failed_cell(&id, target, max_tokens, 0.0);
            let _ = on_cell(&cell);
            cells.push(cell);
            break;
        }
        let words = cliff::words_for(target, plan.tokens_per_word).max(prev_words.saturating_add(1));
        let seed = if cold_fallback { format!("{ramp_seed}-cold-{idx}") } else { ramp_seed.clone() };

        let watch = plan.pressure.start(ctx, notes).await;
        let t0 = now_s();
        let mut resp = ctx.client.chat_opts(ramp_prompt(words, &seed), extra.clone(), opts.clone()).await;
        let mut wall_s = now_s() - t0;

        // On rung 1+, if the server returned no `cached_tokens`, we cannot distinguish a prefix-cache hit from a cold
        // re-prefill. Re-run this rung once with a fresh nonce and measure remaining rungs cold so every rate is exact.
        if idx > 0
            && !cold_fallback
            && let Ok(ref c) = resp
            && c.terminal_ok()
            && c.cached_tokens().is_none()
        {
            cold_fallback = true;
            notes.push(
                "prefill ramp: server did not report usage.prompt_tokens_details.cached_tokens; \
                 measuring remaining rungs cold with fresh nonces"
                    .into(),
            );
            if ctx.client.deadline.left().is_ok() {
                let cold_seed = format!("{ramp_seed}-cold-{idx}");
                let t1 = now_s();
                resp = ctx.client.chat_opts(ramp_prompt(words, &cold_seed), extra.clone(), opts.clone()).await;
                wall_s = now_s() - t1;
            }
        }

        let pressure = watch.stop(ctx, &id, notes).await;
        match resp {
            Ok(c) => {
                let (cell, measured_prompt) =
                    finish_rung(&id, target, &c, max_tokens, wall_s, prev_prompt, cold_fallback, idx, notes);
                if idx > 0 && !cold_fallback {
                    match (cell.cached_tokens_p50, prev_prompt) {
                        (Some(ct), Some(pp)) if ct >= (pp as f64) * 0.5 => saw_cache_hit = true,
                        _ => cache_healthy = false,
                    }
                }
                let cell = Cell { pressure, ..cell };
                let had_error = cell.errors > 0;
                let keep_going = on_cell(&cell);
                cells.push(cell);
                if !keep_going {
                    break;
                }
                if let Some(p) = measured_prompt {
                    prev_prompt = Some(p);
                    prev_words = words;
                } else if had_error {
                    break;
                }
            }
            Err(e) => {
                notes.push(format!("{id}: 1 of 1 request(s) failed or could not be measured: {e} (x1)"));
                let cell = Cell { pressure, ..failed_cell(&id, target, max_tokens, wall_s) };
                let _ = on_cell(&cell);
                cells.push(cell);
                break;
            }
        }
    }
    let cached_prefix = if !cold_fallback && cache_healthy && saw_cache_hit {
        prev_prompt
            .filter(|&p| p > 0 && prev_words > 0)
            .map(|_| CachedRampPrefix { seed: ramp_seed, max_words: prev_words })
    } else {
        None
    };
    PrefillRun { cells, cached_prefix }
}

/// Measures a single cold prefill rung for `--screen-first` (`--screen-cells prefill@64k,...`), using a fresh nonce
/// so it never collides with the full chained prefill ramp later in the same boot.
pub(crate) async fn single_cold_rung(ctx: &Ctx, plan: &Plan, id: &str, target: u64, notes: &mut Vec<String>) -> Cell {
    let cfg = &ctx.profile.bench;
    let rungs = ramp_targets(cliff::window(ctx), cfg.prefill_tokens, cfg.prefill_ramp.as_deref());
    let eff_min_depth = effective_decode_min_depth(&rungs, cfg.prefill_decode_min_depth);
    let max_tokens = rung_max_tokens(target, cfg.prefill_decode_tokens, eff_min_depth);
    if ctx.client.deadline.left().is_err() {
        notes.push(format!("{id}: 1 of 1 request(s) failed or could not be measured: time budget exhausted (x1)"));
        return failed_cell(id, target, max_tokens, 0.0);
    }
    let words = cliff::words_for(target, plan.tokens_per_word).max(1);
    let seed = format!("{}-screen-prefill-{id}", plan.seed);
    let extra = qualify_request(ctx, max_tokens);
    let watch = plan.pressure.start(ctx, notes).await;
    let t0 = now_s();
    let resp = ctx.client.chat_opts(ramp_prompt(words, &seed), extra, patient(ctx)).await;
    let wall_s = now_s() - t0;
    let pressure = watch.stop(ctx, id, notes).await;
    match resp {
        Ok(c) => {
            let (cell, _) = finish_rung(id, target, &c, max_tokens, wall_s, None, true, 0, notes);
            notes.push(format!(
                "{id}: measured as a single cold prefill (not chained onto prior rungs; quadratic attention work is \
                 ~1.5x lower than a chained N/2-append rung at the same depth)"
            ));
            Cell { pressure, ..cell }
        }
        Err(e) => {
            notes.push(format!("{id}: 1 of 1 request(s) failed or could not be measured: {e} (x1)"));
            Cell { pressure, ..failed_cell(id, target, max_tokens, wall_s) }
        }
    }
}

fn failed_cell(id: &str, target: u64, max_tokens: u64, wall_s: f64) -> Cell {
    Cell {
        id: id.into(),
        kind: CellKind::Prefill,
        concurrency: 1,
        requests: 0,
        errors: 1,
        wall_s: round3(wall_s),
        max_tokens: Some(max_tokens),
        gen_tokens_p50: None,
        early_stops: 0,
        prompt_tokens_p50: None,
        target_tokens: Some(target),
        long_prompt_tokens: None,
        long_decode_tok_s_p50: None,
        cached_tokens_p50: None,
        decode_tok_s_p50: None,
        decode_tok_s_p10: None,
        thinking_decode_tok_s_p50: None,
        thinking_decode_tok_s_p10: None,
        decode_aggregate_tok_s: None,
        burst_tok_s: None,
        ttft_s_p50: None,
        ttft_s_p99: None,
        ttfa_s_p50: None,
        ttfa_samples: 0,
        thinking_truncated: 0,
        decode_tok_s_samples: Vec::new(),
        step_ms_p50: None,
        tokens_per_step: None,
        prefill_tok_s: None,
        pressure: None,
    }
}

/// Converts one ramp completion into a `CellKind::Prefill` cell, returning the measured total prompt tokens on success.
/// When `max_tokens > 1`, also records single-stream decode speed (`decode_tok_s_p50`, `step_ms_p50`,
/// `tokens_per_step`) at this context depth.
#[allow(clippy::too_many_arguments)]
fn finish_rung(
    id: &str,
    target: u64,
    c: &Completion,
    max_tokens: u64,
    wall_s: f64,
    prev_prompt: Option<u64>,
    cold_fallback: bool,
    idx: usize,
    notes: &mut Vec<String>,
) -> (Cell, Option<u64>) {
    if !c.terminal_ok() {
        notes.push(format!(
            "{id}: 1 of 1 request(s) failed or could not be measured: ended without a terminal finish ({:?}) (x1)",
            c.finish
        ));
        return (failed_cell(id, target, max_tokens, wall_s), None);
    }
    if let Some(why) = unmeasured(c, true) {
        notes.push(format!("{id}: 1 of 1 request(s) failed or could not be measured: {why} (x1)"));
        return (failed_cell(id, target, max_tokens, wall_s), None);
    }
    let Some(t_prefill) = prefill_s(c).filter(|t| *t > 0.0) else {
        notes.push(format!("{id}: 1 of 1 request(s) failed or could not be measured: non-positive TTFT (x1)"));
        return (failed_cell(id, target, max_tokens, wall_s), None);
    };
    let prompt_toks = c.prompt_tokens().unwrap();
    let gen_toks = c.gen_tokens().unwrap();
    let cached = c.cached_tokens().map(|ct| ct.min(prompt_toks));

    let cached_for_rate = if cold_fallback { 0 } else { cached.unwrap_or(0) };
    if idx > 0
        && !cold_fallback
        && let (Some(ct), Some(pp)) = (cached, prev_prompt)
        && ct < pp / 2
    {
        notes.push(format!("{id}: prefix cache missed ({ct} of {pp} prior tokens cached); measured as cold prefill"));
    }
    let new_tokens = prompt_toks.saturating_sub(cached_for_rate);
    if new_tokens == 0 {
        notes.push(format!("{id}: 1 of 1 request(s) failed or could not be measured: zero new prompt tokens (x1)"));
        return (failed_cell(id, target, max_tokens, wall_s), None);
    }
    let rate = round3(new_tokens as f64 / t_prefill);
    let ttft = round3(t_prefill);
    let early = u32::from(gen_toks < max_tokens);
    let (decode_rate, step_ms, tok_per_step) = if max_tokens > 1 {
        let dec = stream(c).map(|s| round3(s.rate));
        let gaps: Vec<f64> = c.step_times.windows(2).map(|w| (w[1] - w[0]) * 1000.0).collect();
        let step = median(&gaps).map(round3);
        let tps = (!c.step_times.is_empty()).then(|| round3(gen_toks as f64 / c.step_times.len() as f64));
        (dec, step, tps)
    } else {
        (None, None, None)
    };
    let thinking_rate = if max_tokens > 1 { c.thinking_decode_tok_s().map(round3) } else { None };
    let cell = Cell {
        id: id.into(),
        kind: CellKind::Prefill,
        concurrency: 1,
        requests: 1,
        errors: 0,
        wall_s: round3(wall_s),
        max_tokens: Some(max_tokens),
        gen_tokens_p50: Some(gen_toks as f64),
        early_stops: early,
        prompt_tokens_p50: Some(prompt_toks as f64),
        target_tokens: Some(target),
        long_prompt_tokens: None,
        long_decode_tok_s_p50: None,
        cached_tokens_p50: cached.filter(|&ct| ct > 0).map(|ct| ct as f64),
        decode_tok_s_p50: decode_rate,
        decode_tok_s_p10: None,
        thinking_decode_tok_s_p50: thinking_rate,
        thinking_decode_tok_s_p10: None,
        decode_aggregate_tok_s: None,
        burst_tok_s: None,
        ttft_s_p50: Some(ttft),
        ttft_s_p99: Some(ttft),
        ttfa_s_p50: c.ttfa_s.map(round3),
        ttfa_samples: u32::from(c.ttfa_s.is_some()),
        thinking_truncated: u32::from(c.thinking_truncated()),
        decode_tok_s_samples: decode_rate.map(|r| vec![(r * 10.0).round() / 10.0]).unwrap_or_default(),
        step_ms_p50: step_ms,
        tokens_per_step: tok_per_step,
        prefill_tok_s: Some(rate),
        pressure: None,
    };
    (cell, Some(prompt_toks))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::Usage;

    #[test]
    fn default_ramp_doubles_from_4k_up_to_window() {
        // 256K window -> cap 255,878: 4K..128K + 255,878
        let r = ramp_targets(Some(262_144), 65_536, None);
        assert_eq!(r, vec![4096, 8192, 16384, 32768, 65536, 131072, 255_878]);

        // 507,904 window -> cap 496,722: 4K..256K + 496,722
        let r = ramp_targets(Some(507_904), 65_536, None);
        assert_eq!(r, vec![4096, 8192, 16384, 32768, 65536, 131072, 262144, 496_722]);

        // Unknown window falls back to prefill_tokens cap
        let r = ramp_targets(None, 65_536, None);
        assert_eq!(r, vec![4096, 8192, 16384, 32768, 65536]);

        // Window smaller than 4K uses a single capped rung
        let r = ramp_targets(Some(4096), 65_536, None);
        assert_eq!(r, vec![2991]);
    }

    #[test]
    fn explicit_ramp_sorts_clamps_and_allows_empty_opt_out() {
        assert!(ramp_targets(Some(262_144), 65_536, Some(&[])).is_empty());
        let r = ramp_targets(Some(32_768), 65_536, Some(&[65_536, 4096, 16_384, 4096]));
        assert_eq!(r, vec![4096, 16_384, 31_089]);
    }

    #[test]
    fn ramp_prompt_is_a_strict_prefix_as_words_grow() {
        let p1 = ramp_prompt(50, "seed-1")[0]["content"].as_str().unwrap().to_string();
        let p2 = ramp_prompt(120, "seed-1")[0]["content"].as_str().unwrap().to_string();
        assert!(p2.starts_with(&p1), "shorter ramp prompt must be a byte-identical prefix of longer prompt");
        assert!(p2.len() > p1.len());
    }

    #[test]
    fn rung_ids_format_cleanly_and_never_collide() {
        let mut seen = BTreeSet::new();
        assert_eq!(rung_id(4096, &mut seen), "prefill@4k");
        assert_eq!(rung_id(65_536, &mut seen), "prefill@64k");
        assert_eq!(rung_id(255_878, &mut seen), "prefill@250k");
        // Another target rounding to 250k falls back to exact token count
        assert_eq!(rung_id(256_000, &mut seen), "prefill@256000");
        assert_eq!(rung_id(512, &mut seen), "prefill@512");
        // At and above 1,048,576 the ID stays in historical kilo-token spelling, never `1.0m`.
        assert_eq!(rung_id(1_048_576, &mut seen), "prefill@1024k");
        assert_eq!(rung_id(2_054_185, &mut seen), "prefill@2006k");
    }

    #[test]
    fn finish_rung_subtracts_cached_tokens_and_notes_cache_miss() {
        let mk = |prompt: u64, cached: Option<u64>, dt: f64| Completion {
            finish: Some("length".into()),
            done: true,
            usage: Some(Usage {
                prompt_tokens: Some(prompt),
                completion_tokens: Some(1),
                cached_tokens: cached,
                ..Default::default()
            }),
            t_submit: 10.0,
            step_times: vec![10.0 + dt],
            frame_times: vec![10.0 + dt],
            ..Default::default()
        };

        // Rung 0: cold 4096 tokens in 0.2s -> 20480 tok/s, no cached_tokens_p50
        let mut notes = Vec::new();
        let (c0, p0) = finish_rung("prefill@4k", 4096, &mk(4096, Some(0), 0.2), 1, 0.21, None, false, 0, &mut notes);
        assert_eq!(p0, Some(4096));
        assert_eq!(c0.prefill_tok_s, Some(20480.0));
        assert_eq!(c0.cached_tokens_p50, None);
        assert_eq!(c0.decode_tok_s_p50, None);
        assert!(notes.is_empty());

        // Rung 1: 8192 total with 4096 cached -> 4096 new in 0.25s -> 16384 tok/s
        let (c1, p1) = finish_rung("prefill@8k", 8192, &mk(8192, Some(4096), 0.25), 1, 0.26, p0, false, 1, &mut notes);
        assert_eq!(p1, Some(8192));
        assert_eq!(c1.prefill_tok_s, Some(16384.0));
        assert_eq!(c1.cached_tokens_p50, Some(4096.0));
        assert!(notes.is_empty());

        // Rung 2: cache miss (0 cached) -> 16384 new in 1.0s -> 16384 tok/s + note
        let (c2, _) = finish_rung("prefill@16k", 16384, &mk(16384, Some(0), 1.0), 1, 1.01, p1, false, 2, &mut notes);
        assert_eq!(c2.prefill_tok_s, Some(16384.0));
        assert_eq!(c2.cached_tokens_p50, None);
        assert_eq!(notes.len(), 1);
        assert!(notes[0].contains("prefix cache missed"));

        // Decode-at-depth rung (max_tokens = 4, 4 frames spaced 0.01s -> 300 tok/s decode)
        let dec_comp = Completion {
            finish: Some("length".into()),
            done: true,
            usage: Some(Usage {
                prompt_tokens: Some(32768),
                completion_tokens: Some(4),
                cached_tokens: Some(16384),
                ..Default::default()
            }),
            t_submit: 10.0,
            step_times: vec![10.50, 10.51, 10.52, 10.53],
            frame_times: vec![10.50, 10.51, 10.52, 10.53],
            ..Default::default()
        };
        let mut notes2 = Vec::new();
        let (cd, _) = finish_rung("prefill@32k", 32768, &dec_comp, 4, 0.54, Some(16384), false, 3, &mut notes2);
        assert_eq!(cd.prefill_tok_s, Some(32768.0));
        assert_eq!(cd.decode_tok_s_p50, Some(100.0));
        assert_eq!(cd.step_ms_p50, Some(10.0));
        assert_eq!(cd.tokens_per_step, Some(1.0));
        assert!(notes2.is_empty());
    }

    #[test]
    fn effective_decode_min_depth_clamps_to_deepest_rung_and_gates_shallow_rungs() {
        let rungs = [4096, 8192, 32_768, 131_072, 262_144];
        assert_eq!(effective_decode_min_depth(&rungs, None), None);
        assert_eq!(effective_decode_min_depth(&rungs, Some(0)), None);
        assert_eq!(rung_max_tokens(4096, 64, None), 64);

        let eff = effective_decode_min_depth(&rungs, Some(131_072));
        assert_eq!(eff, Some(131_072));
        assert_eq!(rung_max_tokens(4096, 64, eff), 1);
        assert_eq!(rung_max_tokens(32_768, 64, eff), 1);
        assert_eq!(rung_max_tokens(131_072, 64, eff), 64);
        assert_eq!(rung_max_tokens(262_144, 64, eff), 64);

        // When max_model_len minus margin lands below the configured threshold (e.g. 64K window -> 63202),
        // clamp to the deepest rung so at least the max depth still measures decode-at-depth.
        let tight = [4096, 16_384, 32_768, 63_202];
        let clamped = effective_decode_min_depth(&tight, Some(65_536));
        assert_eq!(clamped, Some(63_202));
        assert_eq!(rung_max_tokens(32_768, 64, clamped), 1);
        assert_eq!(rung_max_tokens(63_202, 64, clamped), 64);
    }
}
