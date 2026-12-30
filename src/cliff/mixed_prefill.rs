//! N15: a cold prefill lands while (c - 1) streams decode. Schedulers that run a long prefill as one step freeze
//! every active stream for its duration; chunked prefill bounds the gap. Measured from the decode streams' own
//! frame times inside the prefill window.

use std::time::Duration;

use serde_json::json;
use tokio_util::sync::CancellationToken;

use super::{decode_request, prompt, request, round1, tokens_per_word, window, words_for};
use crate::check::{Ctx, Probe, run_probe};
use crate::http::{ApiError, Completion, SendOpts};
use crate::schema::{Findings, Status};
use crate::stats::{median, percentile};
use crate::workload::nonce;

const ID: &str = "mixed-prefill";
const NEED: &str = "N15";
const FIX: &str = "Enable chunked prefill (or lower its chunk size / token budget per step) so a long prompt cannot \
                   freeze active decode streams.";

/// Decode streams run this many times cliff.decode_tokens at most; they are closed once the prefill is done.
const DECODE_HEADROOM: u64 = 16;

/// Gaps (ms) between consecutive frames of one stream that overlap the window [w0, w1].
pub fn gaps_in(frames: &[f64], w0: f64, w1: f64) -> Vec<f64> {
    frames.windows(2).filter(|p| p[1] > w0 && p[0] < w1).map(|p| (p[1] - p[0]) * 1000.0).collect()
}

/// Gaps (ms) entirely before `w0`: the same stream's steady pace.
pub fn gaps_before(frames: &[f64], w0: f64) -> Vec<f64> {
    frames.windows(2).filter(|p| p[1] <= w0).map(|p| (p[1] - p[0]) * 1000.0).collect()
}

pub async fn run(ctx: &Ctx, f: &mut Findings) {
    let c = ctx.clone();
    run_probe(f, &ctx.client, ID, NEED, FIX, Box::pin(async move { measure(&c).await })).await;
}

async fn measure(c: &Ctx) -> Result<Probe, ApiError> {
    let cfg = &c.profile.cliff;
    let n = (c.profile.concurrency.max(2) - 1) as usize;
    let seed = nonce();
    let (tpw, sizing) = tokens_per_word(c, &seed).await?;
    let mut prefill = cfg.prefill_tokens;
    if let Some(win) = window(c) {
        prefill = prefill.min(win.saturating_sub(1024 + win / 50));
    }
    let decode_max = cfg.decode_tokens * DECODE_HEADROOM;

    // Steady decode first: every stream must be producing tokens before the prefill arrives.
    let stop = CancellationToken::new();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let mut frame_rxs = Vec::with_capacity(n);
    let mut streams = Vec::with_capacity(n);
    for i in 0..n {
        let (frame_tx, frame_rx) = tokio::sync::mpsc::unbounded_channel();
        frame_rxs.push(frame_rx);
        let opts = SendOpts {
            stop: Some(stop.clone()),
            first: Some(tx.clone()),
            frames: Some(frame_tx),
            ..Default::default()
        };
        let c = c.clone();
        let p = prompt(words_for(cfg.short_tokens, tpw), &format!("{seed}-decode-{i}"));
        streams.push(tokio::spawn(async move { c.client.chat_opts(p, decode_request(&c, decode_max), opts).await }));
    }
    drop(tx);
    let started = async {
        for _ in 0..n {
            if rx.recv().await.is_none() {
                return false;
            }
        }
        true
    };
    let scale = super::time_scale();
    let ready = matches!(tokio::time::timeout(Duration::from_secs_f64(cfg.long_timeout_s), started).await, Ok(true));
    // A short settle so each stream has a steady pace to compare against.
    tokio::time::sleep(Duration::from_secs_f64(if ready { 1.0 * scale } else { 0.0 })).await;

    let injected = if ready {
        let slow = SendOpts { idle: Some(Duration::from_secs_f64(cfg.long_timeout_s)), ..Default::default() };
        Some(c.client.chat_opts(prompt(words_for(prefill, tpw), &format!("{seed}-prefill")), request(c, 1), slow).await)
    } else {
        None
    };
    // Give active streams up to twice the allowed p99 gap to show recovery, ending early as soon as every decode
    // stream has either emitted a post-prefill frame (`t >= w1`) or already terminated: once all streams emit past
    // `w1`, no later frame pair can straddle `[w0, w1]` and frozen streams still wait out the full timeout.
    if let Some(Ok(ref pre)) = injected {
        let w1 = pre.t_submit + pre.wall_s;
        let recovery_s = (2.0 * cfg.itl_p99_max_ms / 1000.0).max(0.5) * scale;
        let wait_all = futures_util::future::join_all(frame_rxs.into_iter().map(|mut frx| async move {
            while let Some(t) = frx.recv().await {
                if t >= w1 {
                    break;
                }
            }
        }));
        let _ = tokio::time::timeout(Duration::from_secs_f64(recovery_s), wait_all).await;
    }
    let closed_at = crate::http::now_s();
    stop.cancel();
    let mut decoded: Vec<Completion> = Vec::new();
    for s in streams {
        match s.await {
            Ok(r) => decoded.push(r?),
            Err(e) => return Err(ApiError::Protocol(format!("decode stream task failed: {e}"))),
        }
    }
    let Some(injected) = injected else {
        return Ok(Probe::new(
            Status::Warn,
            format!("decode streams did not all start within {}s; prefill not injected", cfg.long_timeout_s),
            json!({"streams": decoded.iter().map(Completion::metrics).collect::<Vec<_>>()}),
        ));
    };
    let pre = injected?;
    let (w0, w1) = (pre.t_submit, pre.t_submit + pre.wall_s);

    let mut during = Vec::new();
    let mut before = Vec::new();
    let mut uncovered = 0;
    let mut frozen = 0;
    for r in &decoded {
        let last = r.frame_times.last().copied();
        during.extend(gaps_in(&r.frame_times, w0, w1));
        before.extend(gaps_before(&r.frame_times, w0));
        match last {
            // Closed by us with no token since the prefill ended, through the whole recovery wait: frozen. One
            // such stream among healthy ones moves neither the p99 nor (with a short prefill) the stall bound.
            Some(t) if t < w1 && r.cancelled => {
                frozen += 1;
                during.push((closed_at - t) * 1000.0);
            }
            // Finished on its own before the prefill did: this stream does not cover the window.
            Some(t) if t < w1 => uncovered += 1,
            None => uncovered += 1,
            _ => {}
        }
    }
    let max_gap = during.iter().copied().fold(0.0, f64::max);
    let p99 = percentile(&during, 0.99).unwrap_or(0.0);
    let metrics = json!({
        "decode_streams": n,
        "prefill_target_tokens": prefill,
        "prefill_prompt_tokens": pre.prompt_tokens(),
        "prefill_s": round1(pre.wall_s),
        "prefill_tok_s": pre.prompt_tokens().map(|p| round1(p as f64 / pre.wall_s.max(1e-6))),
        "gap_p50_before_ms": median(&before).map(round1),
        "gap_p99_during_ms": round1(p99),
        "gap_max_during_ms": round1(max_gap),
        "streams_frozen_at_close": frozen,
        "itl_p99_max_ms": cfg.itl_p99_max_ms,
        "stall_s": cfg.stall_s,
        "prompt_sizing": sizing,
    });
    let detail = format!(
        "{n} decode stream(s) during a {}-token cold prefill ({:.1}s): gap p99 {p99:.0} ms (max {}), longest {:.0} ms \
         (stall at {}s)",
        pre.prompt_tokens().unwrap_or(prefill),
        pre.wall_s,
        cfg.itl_p99_max_ms,
        max_gap,
        cfg.stall_s
    );
    if frozen > 0 {
        return Ok(Probe::new(
            Status::Fail,
            format!("{detail}; {frozen} stream(s) produced no token after the prefill ended"),
            metrics,
        ));
    }
    if max_gap >= cfg.stall_s * 1000.0 || p99 > cfg.itl_p99_max_ms {
        return Ok(Probe::new(Status::Fail, detail, metrics));
    }
    let size_gap = match pre.prompt_tokens() {
        None => Some("no usage: the prefill's size is unverified".to_string()),
        Some(p) if (p as f64) < 0.9 * prefill as f64 => {
            Some(format!("the prefill reached only {p} of {prefill} tokens"))
        }
        _ => None,
    };
    if let Some(g) = size_gap {
        return Ok(Probe::new(Status::Warn, format!("{detail}; incomplete: {g}"), metrics));
    }
    if uncovered > 0 || during.is_empty() {
        return Ok(Probe::new(
            Status::Warn,
            format!("{detail}; {uncovered} stream(s) ended before the prefill did: window not covered"),
            metrics,
        ));
    }
    Ok(Probe::new(Status::Pass, detail, metrics))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_gaps() {
        let frames = [0.0, 0.1, 0.2, 1.7, 1.8];
        assert_eq!(gaps_in(&frames, 0.15, 1.0).iter().map(|g| g.round()).collect::<Vec<_>>(), vec![100.0, 1500.0]);
        assert_eq!(gaps_before(&frames, 0.15).len(), 1);
    }
}
