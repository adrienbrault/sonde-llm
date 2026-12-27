//! N15 at depth: how much one active decode stream slows while another request's cold deep prefill (60K tokens by
//! default) runs, the case fair prefill scheduling exists for. The stream's own steady pace before the prefill is
//! the baseline, so ambient load and context length cancel; the ratio is its pace inside the prefill window over
//! that baseline, in engine steps (and in tokens when every frame carries usage).

use std::time::Duration;

use serde_json::json;
use tokio_util::sync::CancellationToken;

use super::{decode_request, prompt, request, round1, tokens_per_word, window, words_for};
use crate::check::{Ctx, Probe, run_probe};
use crate::http::{ApiError, Completion, SendOpts};
use crate::schema::{Findings, Status};

const ID: &str = "prefill-contention";
const NEED: &str = "N15";
const FIX: &str = "Schedule a long prefill fairly beside running decodes (a smaller chunked-prefill budget per step, or \
                   the engine's fair or interleaved prefill), or declare the recipe's accepted floor in \
                   cliff.prefill_contention_min.";

/// The advisory floor when the profile declares none: below it the row warns instead of failing.
pub const ADVISORY_FLOOR: f64 = 0.5;
/// Steady decoding before the prefill is injected, so the baseline has enough steps.
const BASELINE_S: f64 = 2.0;
/// Frames inside the first half second are left out of the baseline (first-step and warm-up effects).
const WARMUP_S: f64 = 0.5;
/// The decode stream may run this many times cliff.decode_tokens; it is closed once the prefill is done.
const DECODE_HEADROOM: u64 = 64;

/// Steps per second (and tokens per second, when each step carries a cumulative token count) inside [a, b].
pub fn pace(steps: &[f64], tokens: &[u64], a: f64, b: f64) -> (Option<f64>, Option<f64>) {
    if b <= a {
        return (None, None);
    }
    let inside: Vec<usize> = (0..steps.len()).filter(|&i| steps[i] > a && steps[i] <= b).collect();
    let step_rate = (!inside.is_empty()).then_some(inside.len() as f64 / (b - a));
    let token_rate = match (inside.first(), inside.last()) {
        (Some(&first), Some(&last)) if tokens.len() == steps.len() => {
            // Tokens produced by the steps inside the window: the count at the last one minus the count just before.
            let before = if first == 0 { 0 } else { tokens[first - 1] };
            Some(tokens[last].saturating_sub(before) as f64 / (b - a))
        }
        _ => None,
    };
    (step_rate, token_rate)
}

pub async fn run(ctx: &Ctx, f: &mut Findings) {
    let c = ctx.clone();
    run_probe(f, &ctx.client, ID, NEED, FIX, Box::pin(async move { measure(&c).await })).await;
}

async fn measure(c: &Ctx) -> Result<Probe, ApiError> {
    let cfg = &c.profile.cliff;
    let seed = crate::workload::nonce();
    let (tpw, sizing) = tokens_per_word(c, &seed).await?;
    let mut target = cfg.contention_prefill_tokens;
    if let Some(win) = window(c) {
        target = target.min(win.saturating_sub(1024 + win / 50));
    }
    let stop = CancellationToken::new();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let opts = SendOpts { stop: Some(stop.clone()), first: Some(tx), ..Default::default() };
    let decode = {
        let (c, p) = (c.clone(), prompt(words_for(cfg.short_tokens, tpw), &format!("{seed}-decode")));
        let req = decode_request(&c, cfg.decode_tokens * DECODE_HEADROOM);
        tokio::spawn(async move { c.client.chat_opts(p, req, opts).await })
    };
    let scale = super::time_scale();
    let started =
        tokio::time::timeout(Duration::from_secs_f64(cfg.long_timeout_s), rx.recv()).await.ok().flatten().is_some();
    if started {
        tokio::time::sleep(Duration::from_secs_f64(BASELINE_S * scale)).await;
    }
    let injected = if started {
        let slow = SendOpts { idle: Some(Duration::from_secs_f64(cfg.long_timeout_s)), ..Default::default() };
        Some(c.client.chat_opts(prompt(words_for(target, tpw), &format!("{seed}-prefill")), request(c, 1), slow).await)
    } else {
        None
    };
    stop.cancel();
    let d: Completion = match decode.await {
        Ok(r) => r?,
        Err(e) => return Err(ApiError::Protocol(format!("decode stream task failed: {e}"))),
    };
    let Some(injected) = injected else {
        return Ok(Probe::new(
            Status::Warn,
            format!("the decode stream did not start within {}s; prefill not injected", cfg.long_timeout_s),
            d.metrics(),
        ));
    };
    let pre = injected?;
    let (w0, w1) = (pre.t_submit, pre.t_submit + pre.wall_s);
    let first = d.step_times.first().copied().unwrap_or(w0);
    let (base_steps, base_tokens) = pace(&d.step_times, &d.step_tokens, first + WARMUP_S * scale, w0);
    let (mixed_steps, mixed_tokens) = pace(&d.step_times, &d.step_tokens, w0, w1);
    // Tokens when every step carried a count, else steps: the same unit on both sides.
    let (unit, base, mixed) = match (base_tokens, mixed_tokens) {
        (Some(b), Some(m)) => ("tok/s", Some(b), Some(m)),
        _ => ("steps/s", base_steps, mixed_steps.or(Some(0.0))),
    };
    let ratio = match (base, mixed) {
        (Some(b), Some(m)) if b > 0.0 => Some(m / b),
        _ => None,
    };
    let floor = cfg.prefill_contention_min;
    let metrics = json!({
        "prefill_target_tokens": target,
        "prefill_prompt_tokens": pre.prompt_tokens(),
        "prefill_s": round1(pre.wall_s),
        "prefill_tok_s": pre.prompt_tokens().map(|p| round1(p as f64 / pre.wall_s.max(1e-6))),
        "unit": unit,
        "decode_before": base.map(round1),
        "decode_during": mixed.map(round1),
        "ratio": ratio.map(|r| (r * 1000.0).round() / 1000.0),
        "floor": floor,
        "advisory_floor": floor.is_none().then_some(ADVISORY_FLOOR),
        "decode_stream": d.metrics(),
        "prompt_sizing": sizing,
    });
    let (Some(base), Some(ratio)) = (base, ratio) else {
        return Ok(Probe::new(Status::Warn, "no steady decode before the prefill: no baseline".to_string(), metrics));
    };
    let mixed = mixed.unwrap_or(0.0);
    let detail = format!(
        "one decode stream beside a {}-token cold prefill ({:.1}s): {mixed:.1} {unit} during it vs {base:.1} before \
         ({ratio:.2}x; {})",
        pre.prompt_tokens().unwrap_or(target),
        pre.wall_s,
        match floor {
            Some(f) => format!("floor {f}"),
            None => format!("no floor declared, advisory {ADVISORY_FLOOR}"),
        }
    );
    // The stream must still be running when the prefill ends, or the window is not covered.
    let last = d.step_times.last().copied().unwrap_or(0.0);
    if !d.cancelled && last < w1 {
        return Ok(Probe::new(Status::Warn, format!("{detail}; the decode ended before the prefill did"), metrics));
    }
    if pre.prompt_tokens().is_some_and(|p| (p as f64) < 0.9 * target as f64) || pre.prompt_tokens().is_none() {
        let why = match pre.prompt_tokens() {
            None => "no usage: the prefill's size is unverified".to_string(),
            Some(p) => format!("the prefill reached only {p} of {target} tokens"),
        };
        return Ok(Probe::new(Status::Warn, format!("{detail}; incomplete: {why}"), metrics));
    }
    let status = match floor {
        Some(f) => Status::from_ok(ratio >= f),
        None if ratio >= ADVISORY_FLOOR => Status::Pass,
        None => Status::Warn,
    };
    Ok(Probe::new(status, detail, metrics))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pace_counts_steps_and_tokens_inside_the_window() {
        let steps = [1.0, 1.1, 1.2, 1.3, 2.0, 3.0, 3.1];
        let tokens = [1, 3, 5, 7, 9, 11, 13];
        let (s, t) = pace(&steps, &tokens, 1.05, 1.35);
        assert_eq!((s.map(|v| (v * 10.0).round()), t.map(|v| (v * 10.0).round())), (Some(100.0), Some(200.0)));
        // Without a count on every step, only steps.
        assert_eq!(pace(&steps, &tokens[..3], 1.05, 1.35).1, None);
        assert_eq!(pace(&steps, &tokens, 1.4, 1.9), (None, None));
        assert_eq!(pace(&steps, &tokens, 2.0, 1.0), (None, None));
    }
}
