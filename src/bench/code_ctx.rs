//! Ceiling cells: decode in steady passes on cached code prompts, one per stream, with nothing else prefilling, at one
//! stream (the peak per-stream rate) and at the top level (the peak aggregate). A greedy continuation of repetitive
//! code is also where speculative decoding accepts the most tokens, so no realistic load runs faster. One prompt per
//! stream: one prompt copied to every stream would sample a single acceptance trajectory. A timed request the prefix
//! cache did not serve is an error of its cell, not a note: it prefilled inside the steady pass, so the cell no longer
//! measures a ceiling.

use serde_json::{Value, json};

use super::receipt::{Cell, CellKind};
use super::{Plan, bench_request, pass, runner};
use crate::check::Ctx;
use crate::cliff;
use crate::http::ApiError;
use crate::workload::code_text;

/// Sample size for measuring how many tokens a line of the synthetic code costs.
const CALIBRATION_LINES: usize = 400;

pub(crate) const TASK: &str = "Continue this file with the next functions in the same style. Reply with code only.";

pub(crate) fn code_prompt(lines: usize, seed: &str) -> Value {
    json!([{"role": "user", "content": format!("```rust\n{}```\n\n{TASK}", code_text(lines, seed))}])
}

/// Tokens per line of synthetic code: the server's /tokenize, else a local tokenizer.json, else one request's
/// usage.prompt_tokens (which also counts the chat template, so prompts land slightly short).
pub(crate) async fn tokens_per_line(ctx: &Ctx, seed: &str) -> Result<f64, ApiError> {
    let sample = code_text(CALIBRATION_LINES, &format!("{seed}-calibrate-code"));
    let lines = sample.lines().count().max(1) as f64;
    if let Ok(t) = ctx.client.tokenize_text(&sample, None).await
        && let Some(n) = t.count.filter(|n| *n > 0)
    {
        return Ok(n as f64 / lines);
    }
    if let Some(path) = &ctx.profile.tokenizer
        && let Some(ids) = crate::tokenize::encode(&ctx.profile.resolve(path), &sample)
    {
        return Ok(ids.len() as f64 / lines);
    }
    let r = ctx.client.chat(json!([{"role": "user", "content": sample}]), bench_request(ctx, 1)).await?;
    let n = r.prompt_tokens().ok_or_else(|| ApiError::Protocol("no usage.prompt_tokens to size prompts".into()))?;
    Ok(n as f64 / lines)
}

/// The cached code prompt's tokens: `bench.code_ctx_tokens`, capped so prompt and answer fit the served window.
pub(crate) fn context_tokens(ctx: &Ctx) -> u64 {
    let cfg = &ctx.profile.bench;
    match cliff::window(ctx) {
        Some(win) => cfg.code_ctx_tokens.min(win.saturating_sub(cfg.code_gen_tokens + 512 + win / 50)),
        None => cfg.code_ctx_tokens,
    }
}

/// What a ceiling request that missed the prefix cache says: the usual cause is a KV cache too small for every
/// stream's prompt and answer at once.
const CACHE_MISS: &str = "the prefix cache did not serve its prompt (cached tokens under 90 % of it): lower \
                          bench.code_ctx_tokens until every stream's prompt and answer fit the KV cache together";

/// `ceiling@c1` and, when the top level is higher, `ceiling@c{top}`: `ceiling_rounds` steady passes each, stream i
/// always on prompt i. Every prompt is prefilled once first; a failed prefill counts as an error of the first cell,
/// and a prompt that cannot be sized leaves every request unsent (errors), so the cells still appear.
pub(crate) async fn ceiling_cells(ctx: &Ctx, plan: &Plan, notes: &mut Vec<String>) -> Vec<Cell> {
    let cfg = &ctx.profile.bench;
    let gen_tokens = cfg.code_gen_tokens;
    let target = context_tokens(ctx);
    let prompts: Result<Vec<Value>, ApiError> = tokens_per_line(ctx, &plan.seed).await.map(|per_line| {
        let lines = ((target as f64 / per_line.max(0.1)).floor() as usize).max(1);
        (0..plan.top).map(|i| code_prompt(lines, &format!("{}-ceiling-{i}", plan.seed))).collect()
    });
    // Cold prefill once, outside every timed pass, so the measured requests decode from their cached prefixes.
    let warm = match &prompts {
        Ok(p) => Some(pass::send(ctx, p.clone(), &bench_request(ctx, 1), None).await),
        Err(_) => None,
    };
    let mut levels = vec![1];
    if plan.top > 1 {
        levels.push(plan.top);
    }
    let mut cells = Vec::new();
    for c in levels {
        let n = cfg.ceiling_rounds * c as usize;
        let id = format!("ceiling@c{c}");
        let mut pressure = None;
        let run = match &prompts {
            Ok(p) => {
                let watch = plan.pressure.start(ctx, notes).await;
                let mut run = runner::Run {
                    planned: n,
                    max_tokens: gen_tokens,
                    done: Vec::new(),
                    background_from: 0,
                    failures: Vec::new(),
                    wall_s: 0.0,
                };
                for _ in 0..cfg.ceiling_rounds {
                    let sent = pass::send(ctx, p[..c as usize].to_vec(), &bench_request(ctx, gen_tokens), None).await;
                    run.wall_s += sent.ended_unix_s - sent.started_unix_s;
                    runner::keep(sent.done, &mut run.done, &mut run.failures);
                }
                pressure = watch.stop(ctx, &id, notes).await;
                let missed = run.done.iter().filter(|c| runner::cache_missed(c)).count();
                run.done.retain(|c| !runner::cache_missed(c));
                run.failures.extend(std::iter::repeat_n(CACHE_MISS.to_string(), missed));
                run
            }
            Err(e) => runner::Run::unsent(n, gen_tokens, format!("not sent: code prompt sizing failed ({e})")),
        };
        cells.push(Cell { pressure, ..runner::finish(&id, CellKind::Ceiling, c, &run, notes) });
        runner::note_cache_misses(&id, "request(s)", &run.done, notes);
    }
    if let Some(warm) = warm {
        let failed: Vec<String> = warm
            .done
            .into_iter()
            .filter_map(|r| match r {
                Ok(c) if c.terminal_ok() => None,
                Ok(c) => Some(format!("ended without a terminal finish ({:?})", c.finish)),
                Err(e) => Some(e.to_string()),
            })
            .collect();
        if !failed.is_empty() {
            cells[0].errors += failed.len() as u32;
            notes.push(format!(
                "{}: cache warm-up failed for {} prompt(s) ({}); timed requests, if any, started cold",
                cells[0].id,
                failed.len(),
                runner::causes(&failed)
            ));
        }
    }
    cells
}
