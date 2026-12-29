//! Ceiling cells: decode in steady passes on cached code prompts, one per stream, with nothing else prefilling, at one
//! stream (the peak per-stream rate) and at the top level (the peak aggregate). A greedy continuation of repetitive
//! code is also where speculative decoding accepts the most tokens, so no realistic load runs faster. One prompt per
//! stream: one prompt copied to every stream would sample a single acceptance trajectory. A timed request the prefix
//! cache did not serve is an error of its cell, not a note: it prefilled inside the steady pass, so the cell no longer
//! measures a ceiling.

use serde_json::{Value, json};

use super::receipt::{Cell, CellKind};
use super::{Plan, pass, patient, qualify_request, runner};
use crate::check::Ctx;
use crate::cliff;
use crate::http::{ApiError, ApiResult, Completion};
use crate::workload::code_text;

/// Sample size for measuring how many tokens a line of the synthetic code costs.
const CALIBRATION_LINES: usize = 400;

/// Fraction of `code_ctx_tokens` shared across streams when `bench.ceiling_shared_prefix` is enabled:
/// prompt 0 warms the full context (shared 75 % base + tail 0), and prompts `1..c` hit the cached base while
/// cold-prefilling only their distinct 25 % tail.
const SHARED_PREFIX_NUM: usize = 3;
const SHARED_PREFIX_DEN: usize = 4;

pub(crate) const TASK: &str = "Continue this file with the next functions in the same style. Reply with code only.";

pub(crate) fn code_prompt(lines: usize, seed: &str) -> Value {
    json!([{"role": "user", "content": format!("```rust\n{}```\n\n{TASK}", code_text(lines, seed))}])
}

pub(crate) fn code_prompt_shared(shared_lines: usize, shared_seed: &str, tail_lines: usize, tail_seed: &str) -> Value {
    let mut body = code_text(shared_lines, shared_seed);
    body.push_str(&code_text(tail_lines, tail_seed));
    json!([{"role": "user", "content": format!("```rust\n{body}```\n\n{TASK}")}])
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
    let r = ctx.client.chat(json!([{"role": "user", "content": sample}]), qualify_request(ctx, 1)).await?;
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
/// When `capture_determinism` is true and `ceiling@c1` completes at least two identical greedy rounds without cache
/// misses, also returns those two completions so `bench` can reuse them for N12 determinism.
/// Invokes `on_cell` after each cell finishes; returning `false` aborts remaining ceiling cells early.
/// Also returns the cold cache warm-up duration in seconds so `qualify` can surface it.
pub(crate) async fn ceiling_cells_with<F>(
    ctx: &Ctx,
    plan: &Plan,
    capture_determinism: bool,
    target_rse: Option<f64>,
    notes: &mut Vec<String>,
    mut on_cell: F,
) -> (Vec<Cell>, Option<(Completion, Completion)>, f64)
where
    F: FnMut(&Cell) -> bool,
{
    let cfg = &ctx.profile.bench;
    let gen_tokens = cfg.code_gen_tokens;
    let target = context_tokens(ctx);
    let shared_prefix = cfg.ceiling_shared_prefix && plan.top > 1;
    let size_t0 = std::time::Instant::now();
    let prompts: Result<Vec<Value>, ApiError> = tokens_per_line(ctx, &plan.seed).await.map(|per_line| {
        let lines = ((target as f64 / per_line.max(0.1)).floor() as usize).max(1);
        if shared_prefix && lines >= SHARED_PREFIX_DEN {
            let shared_lines = (lines * SHARED_PREFIX_NUM) / SHARED_PREFIX_DEN;
            let tail_lines = lines.saturating_sub(shared_lines).max(1);
            let shared_seed = format!("{}-ceiling-shared", plan.seed);
            (0..plan.top)
                .map(|i| {
                    code_prompt_shared(
                        shared_lines,
                        &shared_seed,
                        tail_lines,
                        &format!("{}-ceiling-tail-{i}", plan.seed),
                    )
                })
                .collect()
        } else {
            (0..plan.top).map(|i| code_prompt(lines, &format!("{}-ceiling-{i}", plan.seed))).collect()
        }
    });
    let mut total_warmup_s = size_t0.elapsed().as_secs_f64();
    let probe_ids = capture_determinism && cfg.ceiling_rounds >= 2;
    let mut ask_token_ids = false;
    let mut warmed = 0usize;
    let mut levels = vec![1];
    if plan.top > 1 {
        levels.push(plan.top);
    }
    if shared_prefix {
        notes.push(
            "ceiling warmup: shared 75 % code prefix + distinct 25 % per-stream tails (--ceiling-shared-prefix)".into(),
        );
    }
    let mut cells = Vec::new();
    let mut det_pair: Option<(Completion, Completion)> = None;
    for c in levels {
        let need = c as usize;
        // Lazy per-level warm-up: warm prompt 0 before `ceiling@c1` (so `--fail-fast-delta` aborts without warming
        // prompts `1..top`, and so `--ceiling-shared-prefix` caches the shared base before `1..top` prefill), then
        // warm `1..top` immediately before `ceiling@c{top}`.
        let mut warm_failed: Vec<String> = Vec::new();
        if let Ok(p) = &prompts
            && warmed < need
        {
            let slice = &p[warmed..need];
            let wt0 = std::time::Instant::now();
            let done: Vec<ApiResult<Completion>> = if warmed == 0 && probe_ids && !slice.is_empty() {
                let base = qualify_request(ctx, 1);
                let mut with_ids = base.clone();
                with_ids.insert("return_token_ids".into(), json!(true));
                let res = ctx.client.chat_opts(slice[0].clone(), with_ids, patient(ctx)).await;
                let first = if matches!(&res, Err(e) if matches!(e.status(), Some(400 | 422))) {
                    ctx.client.chat_opts(slice[0].clone(), base, patient(ctx)).await
                } else {
                    res
                };
                ask_token_ids =
                    first.as_ref().is_ok_and(|comp| comp.token_ids.as_deref().is_some_and(|t| !t.is_empty()));
                let mut out = vec![first];
                if slice.len() > 1 {
                    out.extend(pass::send(ctx, slice[1..].to_vec(), &qualify_request(ctx, 1), None).await.done);
                }
                out
            } else {
                pass::send(ctx, slice.to_vec(), &qualify_request(ctx, 1), None).await.done
            };
            total_warmup_s += wt0.elapsed().as_secs_f64();
            warmed = need;
            warm_failed = done
                .into_iter()
                .filter_map(|r| match r {
                    Ok(c) if c.terminal_ok() => None,
                    Ok(c) => Some(format!("ended without a terminal finish ({:?})", c.finish)),
                    Err(e) => Some(e.to_string()),
                })
                .collect();
        }
        let n = cfg.ceiling_rounds * need;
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
                    adaptive_stop: None,
                };
                let mut round_rates: Vec<f64> = Vec::with_capacity(cfg.ceiling_rounds);
                for round in 0..cfg.ceiling_rounds {
                    let mut req = qualify_request(ctx, gen_tokens);
                    if c == 1 && ask_token_ids && round < 2 {
                        req.insert("return_token_ids".into(), json!(true));
                    }
                    let sent = pass::send(ctx, p[..need].to_vec(), &req, None).await;
                    run.wall_s += sent.ended_unix_s - sent.started_unix_s;
                    let round_clean = sent.done.len() == need
                        && sent
                            .done
                            .iter()
                            .all(|r| r.as_ref().is_ok_and(|comp| comp.terminal_ok() && !runner::cache_missed(comp)));
                    if round_clean {
                        let streams: Vec<runner::Stream> =
                            sent.done.iter().filter_map(|r| r.as_ref().ok().and_then(runner::stream)).collect();
                        if streams.len() == need
                            && let Some(agg) = runner::decode_aggregate(&streams, c)
                        {
                            round_rates.push(agg);
                        }
                    }
                    runner::keep(sent.done, &mut run.done, &mut run.failures);
                    if let Some(t_rse) = target_rse
                        && round + 1 < cfg.ceiling_rounds
                        && round_rates.len() == round + 1
                        && let Some(got) = crate::stats::rse_met(&round_rates, t_rse, 3)
                    {
                        run.planned = (round + 1) * need;
                        notes.push(format!(
                            "{id}: adaptive stop after {}/{} rounds (RSE {:.2}% <= {:.2}%)",
                            round + 1,
                            cfg.ceiling_rounds,
                            got * 100.0,
                            t_rse * 100.0
                        ));
                        break;
                    }
                }
                pressure = watch.stop(ctx, &id, notes).await;
                let missed = run.done.iter().filter(|c| runner::cache_missed(c)).count();
                run.done.retain(|c| !runner::cache_missed(c));
                run.failures.extend(std::iter::repeat_n(CACHE_MISS.to_string(), missed));
                if c == 1 && probe_ids {
                    let ok: Vec<&Completion> = run.done.iter().filter(|c| c.terminal_ok()).collect();
                    if ok.len() >= 2 {
                        det_pair = Some((ok[0].clone(), ok[1].clone()));
                    }
                }
                run
            }
            Err(e) => runner::Run::unsent(n, gen_tokens, format!("not sent: code prompt sizing failed ({e})")),
        };
        let mut cell = Cell { pressure, ..runner::finish(&id, CellKind::Ceiling, c, &run, notes) };
        if !warm_failed.is_empty() {
            cell.errors += warm_failed.len() as u32;
            notes.push(format!(
                "{}: cache warm-up failed for {} prompt(s) ({}); timed requests, if any, started cold",
                cell.id,
                warm_failed.len(),
                runner::causes(&warm_failed)
            ));
        }
        runner::note_cache_misses(&id, "request(s)", &run.done, notes);
        let keep_going = on_cell(&cell);
        cells.push(cell);
        if !keep_going {
            break;
        }
    }
    (cells, det_pair, total_warmup_s)
}
