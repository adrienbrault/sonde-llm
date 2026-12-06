//! N14: one long-context stream decodes while (c - 1) short streams join it. Engines that capture decode
//! graphs only up to some context length can fall back to slow execution for the whole batch once one sequence
//! passes it, so the aggregate collapses although every request still succeeds. Both phases are measured over
//! the window in which all their streams decode together, so a stream that never overlaps cannot hide the cliff. On a
//! fast engine a short answer can end before the last of c streams has finished its prefill: a baseline whose streams
//! overlap for less than half their decode time is run again with answers [`LONG_HEADROOM`] times longer, and the
//! short streams that join the long one get that length too.
//!
//! Then N04 at depth (`deep-prefix-reuse`): once the long stream has ended, its prompt is sent again, and reusing
//! the cached prefix must answer far sooner than N14's cold prefill did.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::telemetry::Sampler;
use super::{
    COUNT, EARLY_STOP_FIX, burst, decode_request, prompt, request, round1, short_streams, tokens_per_word, window,
    words_for,
};
use crate::check::{Ctx, Probe, run_probe};
use crate::http::{ApiError, Completion, SendOpts};
use crate::schema::{Findings, Status};
use crate::workload::{filler, nonce};

const ID: &str = "long-concurrency";
const NEED: &str = "N14";
const FIX: &str = "Capture decode graphs (or the engine's equivalent) past the long-context length the recipe serves, \
                   or cap the window below the cliff; compare against the short-only baseline.";

/// The long stream may generate this many times the short answers; it is closed once the short streams end. A
/// baseline that overlapped too little is run again with answers this many times cliff.decode_tokens.
const LONG_HEADROOM: u64 = 8;

/// The least share of the streams' decode time in which all of them must decode together.
const OVERLAP_MIN_SHARE: f64 = 0.5;

/// 256K + 4K: a common graph bucket edge the default long stream passes.
const BUCKET_EDGE: u64 = 262_144 + 4_096;

/// Past [`BUCKET_EDGE`] by default, or `long_fraction` of the window, whichever is larger; never closer to the window
/// than room for the generation plus a sizing margin.
pub fn long_tokens(explicit: Option<u64>, fraction: f64, window: u64, decode: u64) -> u64 {
    let target = explicit.unwrap_or_else(|| BUCKET_EDGE.max((window as f64 * fraction) as u64));
    let margin = decode + 512 + window / 50;
    target.min(window.saturating_sub(margin))
}

/// [latest first frame, earliest last frame] over the streams: when all of them were decoding.
pub fn common_window(rs: &[&Completion]) -> Option<(f64, f64)> {
    let start = rs.iter().map(|r| r.frame_times.first().copied()).collect::<Option<Vec<f64>>>()?;
    let end = rs.iter().map(|r| r.frame_times.last().copied()).collect::<Option<Vec<f64>>>()?;
    let (w0, w1) = (start.into_iter().fold(f64::MIN, f64::max), end.into_iter().fold(f64::MAX, f64::min));
    (w1 > w0).then_some((w0, w1))
}

/// How much of the streams' mean decode span (first to last output frame) all of them spent decoding together: 0
/// when they never did.
pub fn overlap_share(rs: &[&Completion]) -> f64 {
    let Some((w0, w1)) = common_window(rs) else {
        return 0.0;
    };
    let spans: Vec<f64> = rs.iter().filter_map(|r| Some(r.frame_times.last()? - r.frame_times.first()?)).collect();
    match crate::stats::mean(&spans) {
        Some(m) if m > 0.0 => ((w1 - w0) / m).min(1.0),
        _ => 0.0,
    }
}

/// Generated tokens per streamed frame (several when speculative tokens are accepted); None without usage.
fn tokens_per_frame(r: &Completion) -> Option<f64> {
    let frames = r.frame_times.len();
    r.gen_tokens().filter(|_| frames > 0).map(|n| n as f64 / frames as f64)
}

/// Each stream's tokens inside [w0, w1], per second. A stream without usage (e.g. one closed early) counts the
/// others' mean tokens per frame.
pub fn windowed_rates(rs: &[&Completion], (w0, w1): (f64, f64)) -> Vec<f64> {
    let known: Vec<f64> = rs.iter().filter_map(|r| tokens_per_frame(r)).collect();
    let fallback = if known.is_empty() { 1.0 } else { known.iter().sum::<f64>() / known.len() as f64 };
    rs.iter()
        .map(|r| {
            let frames = r.frame_times.iter().filter(|t| **t >= w0 && **t <= w1).count() as f64;
            frames * tokens_per_frame(r).unwrap_or(fallback) / (w1 - w0)
        })
        .collect()
}

/// Tokens all streams generated inside [w0, w1], per second.
pub fn windowed_rate(rs: &[&Completion], w: (f64, f64)) -> f64 {
    windowed_rates(rs, w).iter().sum()
}

/// N14's cold long prefill, kept for the deep-reuse probe that resends its prompt.
#[derive(Clone, Default)]
pub struct Handoff(Arc<Mutex<Option<ColdLong>>>);

#[derive(Clone)]
struct ColdLong {
    prompt: Value,
    /// The long prompt's text before its final instruction: the prefix `deep-needle` asks its question after.
    context: String,
    /// The code stated once, deep inside `context`.
    needle: String,
    target: u64,
    cold: Completion,
}

impl Handoff {
    fn put(&self, cold: ColdLong) {
        if let Ok(mut slot) = self.0.lock() {
            *slot = Some(cold);
        }
    }
    fn get(&self) -> Option<ColdLong> {
        self.0.lock().ok().and_then(|slot| slot.clone())
    }
}

/// Where the needle sits in the long prompt: a tenth of the way in, deep for every window size.
const NEEDLE_DEPTH: f64 = 0.1;

/// `words` filler words with one sentence stating `code` at [`NEEDLE_DEPTH`], as text and as N14's counting prompt.
fn needle_prompt(words: usize, seed: &str, code: &str) -> (String, Value) {
    let filler = filler(words, seed);
    let at =
        filler.char_indices().filter(|(_, ch)| *ch == ' ').map(|(i, _)| i).nth((words as f64 * NEEDLE_DEPTH) as usize);
    let sentence = format!(" The vault code is {code}.");
    let context = match at {
        Some(i) => format!("{}{sentence}{}", &filler[..i], &filler[i..]),
        None => format!("{filler}{sentence}"),
    };
    let counting = json!([{"role": "user", "content": format!("{context}\n\n{COUNT}")}]);
    (context, counting)
}

/// N14; with telemetry.nvidia_smi, VRAM sampling starts as the cold long prefill is sent (the caller stops it).
pub async fn run(ctx: &Ctx, f: &mut Findings, cold: &Handoff, vram: &Sampler) {
    let (c, cold, vram) = (ctx.clone(), cold.clone(), vram.clone());
    run_probe(f, &ctx.client, ID, NEED, FIX, Box::pin(async move { measure(&c, &cold, &vram).await })).await;
}

fn all_ok(rs: Vec<Result<Completion, ApiError>>) -> Result<Vec<Completion>, ApiError> {
    rs.into_iter().collect()
}

async fn measure(c: &Ctx, handoff: &Handoff, vram: &Sampler) -> Result<Probe, ApiError> {
    let cfg = &c.profile.cliff;
    let n = c.profile.concurrency.max(2) as usize;
    let decode = cfg.decode_tokens;
    let Some(win) = window(c) else {
        return Ok(Probe::new(
            c.absent(),
            "served window unknown (no max_model_len from /v1/models): set cliff.long_tokens or context_window",
            Value::Null,
        ));
    };
    let mut long = long_tokens(cfg.long_tokens, cfg.long_fraction, win, decode);
    if long < cfg.short_tokens * 4 {
        return Ok(Probe::new(
            c.absent(),
            format!("window {win} leaves no long-context load distinct from {}-token short requests", cfg.short_tokens),
            Value::Null,
        ));
    }
    let seed = nonce();
    let (tpw, sizing) = tokens_per_word(c, &seed).await?;
    let shorts = |k: usize, tag: &str| -> Vec<Value> {
        (0..k).map(|i| prompt(words_for(cfg.short_tokens, tpw), &format!("{seed}-{tag}-{i}"))).collect()
    };
    let slow = Duration::from_secs_f64(cfg.long_timeout_s);

    // Baseline: n short streams decoding together; once more with longer answers when they barely overlapped.
    let mut answer = decode;
    let mut base = all_ok(burst(c, shorts(n, "base"), answer, SendOpts::default()).await)?;
    let first_share = overlap_share(&base.iter().collect::<Vec<_>>());
    let lengthened = first_share < OVERLAP_MIN_SHARE;
    if lengthened {
        answer = decode * LONG_HEADROOM;
        base = all_ok(burst(c, shorts(n, "base-long"), answer, SendOpts::default()).await)?;
        // The long stream must outlast the longer short answers: room for twice their length after its prompt, unless
        // that would pull it back under the bucket edge it passed (the window then keeps its smaller margin).
        let roomy = long_tokens(cfg.long_tokens, cfg.long_fraction, win, 2 * answer);
        if (roomy >= BUCKET_EDGE || long < BUCKET_EDGE) && roomy >= cfg.short_tokens * 4 {
            long = roomy;
        }
    }
    let base_refs: Vec<&Completion> = base.iter().collect();

    // Cold prefill once, so the measured long stream starts from cache where there is one. Without a cache it
    // prefills again, but the short streams join only after its first token, so the window stays pure decode.
    let needle = format!("{}", 1000 + nonce().bytes().fold(0u32, |a, b| (a * 31 + u32::from(b)) % 9000));
    let (context, long_prompt) = needle_prompt(words_for(long, tpw), &format!("{seed}-long"), &needle);
    let cold_opts = SendOpts { idle: Some(slow), ..Default::default() };
    vram.start(c);
    let cold = c.client.chat_opts(long_prompt.clone(), request(c, 1), cold_opts).await?;
    handoff.put(ColdLong { prompt: long_prompt.clone(), context, needle, target: long, cold: cold.clone() });
    // Never past the window: a server refuses a prompt plus max_tokens beyond it.
    let room = win.saturating_sub(cold.prompt_tokens().unwrap_or(long) + 16).max(1);
    let long_budget = (answer * LONG_HEADROOM).min(room);

    // Loaded: the long stream decodes first; the short streams join it; it is closed once they finish.
    let stop = CancellationToken::new();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let long_opts = SendOpts { idle: Some(slow), stop: Some(stop.clone()), first: Some(tx), ..Default::default() };
    let lc = c.clone();
    let long_task =
        tokio::spawn(
            async move { lc.client.chat_opts(long_prompt, decode_request(&lc, long_budget), long_opts).await },
        );
    let started = tokio::time::timeout(slow, rx.recv()).await.ok().flatten().is_some();
    let mix =
        if started { Some(all_ok(burst(c, shorts(n - 1, "mix"), answer, SendOpts::default()).await)) } else { None };
    stop.cancel();
    let long_r = long_task.await.map_err(|e| ApiError::Protocol(format!("long stream task failed: {e}")))??;
    let Some(mix) = mix else {
        return Ok(Probe::new(
            Status::Warn,
            "the long stream never started decoding; no loaded window",
            long_r.metrics(),
        ));
    };
    let mix = mix?;

    let mut loaded_refs: Vec<&Completion> = mix.iter().collect();
    let short_window = common_window(&loaded_refs);
    loaded_refs.push(&long_r);
    let loaded_window = common_window(&loaded_refs);
    let base_w = common_window(&base_refs);
    let mut gaps: Vec<String> = Vec::new();
    let (base_share, mix_share) = (overlap_share(&base_refs), overlap_share(&loaded_refs[..loaded_refs.len() - 1]));
    if base_w.is_none() {
        gaps.push("baseline streams never decoded together".into());
    } else if base_share < OVERLAP_MIN_SHARE {
        gaps.push(format!("baseline streams decoded together for only {:.0} % of their time", base_share * 100.0));
    }
    if short_window.is_some() && mix_share < OVERLAP_MIN_SHARE {
        gaps.push(format!(
            "the short streams joining the long one decoded together for only {:.0} % of their time",
            mix_share * 100.0
        ));
    }
    // The long stream must decode beside the short ones for most of their window (a few ms of start skew is fine).
    let span = |w: Option<(f64, f64)>| w.map_or(0.0, |(a, b)| b - a);
    if span(short_window) <= 0.0 || span(loaded_window) < 0.8 * span(short_window) {
        gaps.push("the long stream did not decode through the short streams' window".into());
    }
    let long_actual = long_r.prompt_tokens().or(cold.prompt_tokens());
    match long_actual {
        None => gaps.push("no usage: the long prompt's size is unverified".into()),
        Some(p) if (p as f64) < 0.9 * long as f64 => {
            gaps.push(format!("long prompt reached only {p} of {long} tokens"))
        }
        _ => {}
    }
    let base_agg = base_w.map(|w| windowed_rate(&base_refs, w)).unwrap_or(0.0);
    let loaded_rates = loaded_window.map(|w| windowed_rates(&loaded_refs, w)).unwrap_or_default();
    let loaded_agg: f64 = loaded_rates.iter().sum();
    // What a user at depth feels: the long stream's own rate in the shared window (reported, no threshold).
    let long_rate = loaded_rates.last().copied().unwrap_or(0.0);
    let ratio = if base_agg > 0.0 { loaded_agg / base_agg } else { 0.0 };
    let early = short_streams(&base, answer) + short_streams(&mix, answer);
    let rates = |rs: &[Completion]| rs.iter().map(|r| r.decode_tok_s().map(round1)).collect::<Vec<_>>();
    let metrics = json!({
        "concurrency": n,
        "long_target_tokens": long,
        "long_prompt_tokens": long_actual,
        "cold_prefill_s": cold.ttft_s.map(round1),
        "cold_prefill_tok_s": cold.prompt_tokens().zip(cold.ttft_s).map(|(p, t)| round1(p as f64 / t)),
        "short_prompt_tokens": base[0].prompt_tokens(),
        "short_answer_tokens": answer,
        "baseline_overlap_share": crate::http::round3(base_share),
        "first_baseline_overlap_share": lengthened.then(|| crate::http::round3(first_share)),
        "mix_overlap_share": crate::http::round3(mix_share),
        "baseline_window_tok_s": round1(base_agg),
        "loaded_window_tok_s": round1(loaded_agg),
        "long_stream_window_tok_s": round1(long_rate),
        "ratio": (ratio * 1000.0).round() / 1000.0,
        "min_ratio": cfg.min_ratio,
        "baseline_stream_tok_s": rates(&base),
        "loaded_short_stream_tok_s": rates(&mix),
        "prompt_sizing": sizing,
        "window": win,
    });
    let mut detail = format!(
        "tokens/s while all streams decode, one {}-token stream among {n}: {loaded_agg:.1} vs {base_agg:.1} \
         short-only (ratio {ratio:.2}, floor {}); the long stream itself {long_rate:.1}",
        long_actual.map_or_else(|| format!("~{long} (unverified)"), |p| p.to_string()),
        cfg.min_ratio
    );
    if lengthened {
        detail.push_str(&format!(
            "; short answers of {answer} tokens (at {decode} the baseline's streams decoded together for {:.0} % of \
             their time)",
            first_share * 100.0
        ));
    }
    if !gaps.is_empty() {
        return Ok(Probe::new(Status::Warn, format!("{detail}; incomplete: {}", gaps.join("; ")), metrics));
    }
    if ratio < cfg.min_ratio {
        return Ok(Probe::new(Status::Fail, detail, metrics));
    }
    if early > 0 {
        return Ok(Probe::new(
            Status::Warn,
            format!("{detail}; {early} stream(s) stopped early. {EARLY_STOP_FIX}"),
            metrics,
        ));
    }
    Ok(Probe::new(Status::Pass, detail, metrics))
}

const DEEP_ID: &str = "deep-prefix-reuse";
const DEEP_NEED: &str = "N04";
const DEEP_FIX: &str = "Keep a long agent prefix reusable at depth: prefix caching on, enough KV (or a cache tier) to hold \
                        it beside the concurrent streams, and a fast restore on a hit.";

/// N04 at depth, after N14: resend N14's long prompt (streamed, one token) and compare with its cold prefill.
pub async fn run_deep_reuse(ctx: &Ctx, f: &mut Findings, cold: &Handoff) {
    let (c, cold) = (ctx.clone(), cold.get());
    run_probe(f, &ctx.client, DEEP_ID, DEEP_NEED, DEEP_FIX, Box::pin(async move { deep_reuse(&c, cold).await })).await;
}

async fn deep_reuse(c: &Ctx, cold: Option<ColdLong>) -> Result<Probe, ApiError> {
    let cfg = &c.profile.cliff;
    let Some(ColdLong { prompt: long_prompt, target, cold, .. }) = cold else {
        return Ok(Probe::new(
            if c.auto { Status::Skip } else { Status::Warn },
            "not measured: N14 sent no cold long prefill to resend (see long-concurrency)",
            Value::Null,
        ));
    };
    let opts = SendOpts { idle: Some(Duration::from_secs_f64(cfg.long_timeout_s)), ..Default::default() };
    let warm = c.client.chat_opts(long_prompt, request(c, 1), opts).await?;
    // Both are one-token requests: TTFT when both showed their token, else their whole time (a reasoning parser
    // can swallow a lone opener token, leaving no generated delta).
    let (evidence, cold_s, warm_s) = match (cold.ttft_s, warm.ttft_s) {
        (Some(a), Some(b)) => ("TTFT", a, b),
        _ => ("one-token request time", cold.wall_s, warm.wall_s),
    };
    let ratio = if cold_s > 0.0 { warm_s / cold_s } else { f64::INFINITY };
    let tokens = warm.prompt_tokens().or(cold.prompt_tokens());
    let cache = match (warm.cached_tokens(), tokens) {
        (Some(k), Some(p)) => format!("usage: {k} of {p} prompt tokens cached"),
        (Some(k), None) => format!("usage: {k} prompt tokens cached"),
        (None, _) => "cached tokens not reported".into(),
    };
    let max_s = cfg.deep_warm_ttft_max_s.map_or(String::new(), |m| format!(" and {m} s"));
    let detail = format!(
        "N14's {}-token prompt resent after its stream ended: warm {evidence} {warm_s:.2} s vs {cold_s:.2} s cold \
         (ratio {ratio:.3}, limit {} x cold{max_s}); {cache}",
        tokens.map_or_else(|| format!("~{target} (unverified)"), |p| p.to_string()),
        cfg.deep_warm_ttft_ratio
    );
    let metrics = json!({
        "evidence": evidence,
        "cold_s": crate::http::round3(cold_s),
        "warm_s": crate::http::round3(warm_s),
        "ratio": ratio.is_finite().then(|| crate::http::round3(ratio)),
        "max_ratio": cfg.deep_warm_ttft_ratio,
        "max_s": cfg.deep_warm_ttft_max_s,
        "prompt_tokens": tokens,
        "cached_tokens": warm.cached_tokens(),
    });
    let mut missed = Vec::new();
    if ratio > cfg.deep_warm_ttft_ratio {
        missed.push("no reuse at depth: the resend was not materially faster than the cold prefill");
    }
    if cfg.deep_warm_ttft_max_s.is_some_and(|m| warm_s > m) {
        missed.push("the resend exceeded deep_warm_ttft_max_s");
    }
    if missed.is_empty() {
        return Ok(Probe::new(Status::Pass, detail, metrics));
    }
    Ok(Probe::new(c.soft(), format!("{detail}; {}", missed.join("; ")), metrics))
}

const NEEDLE_ID: &str = "deep-needle";
const NEEDLE_NEED: &str = "N12";
const NEEDLE_FIX: &str = "Check the KV cache type and the attention kernels at long context: a server that cannot recall one \
                          stated fact at depth is corrupting its cache or its long-context attention.";

/// N12 at depth: after the deep reuse, ask for the code stated once a tenth of the way into N14's long prompt. The
/// prefix is the cached one, so this costs a short prefill and a short answer. Greedy, without the cliff's request
/// extras (an `ignore_eos` would decode to max_tokens).
pub async fn run_deep_needle(ctx: &Ctx, f: &mut Findings, cold: &Handoff) {
    let (c, cold) = (ctx.clone(), cold.get());
    let fut = Box::pin(async move {
        let Some(ColdLong { context, needle, .. }) = cold else {
            return Ok(Probe::new(
                if c.auto { Status::Skip } else { Status::Warn },
                "not measured: N14 sent no long prompt (see long-concurrency)",
                Value::Null,
            ));
        };
        let ask = "Ignore the counting instruction. The text above states a vault code once. What is it? Answer with \
                   the four digits only.";
        let messages = json!([{"role": "user", "content": format!("{context}\n\n{ask}")}]);
        let mut req = serde_json::Map::new();
        req.insert("stream".into(), json!(true));
        req.insert("temperature".into(), json!(0));
        req.insert("max_tokens".into(), json!(c.profile.max_tokens().min(2048)));
        let opts =
            SendOpts { idle: Some(Duration::from_secs_f64(c.profile.cliff.long_timeout_s)), ..Default::default() };
        let r = c.client.chat_opts(messages, req, opts).await?;
        let text = r.message.content.trim().to_string();
        let found = text.split(|ch: char| !ch.is_ascii_digit()).any(|w| w == needle);
        let loops = crate::text::repeated(&text) || crate::text::repeated(&r.message.reasoning);
        let mut m = r.metrics();
        m["answer"] = json!(text.chars().take(80).collect::<String>());
        let detail = format!(
            "code stated at {:.0} % depth of {} prompt tokens: answer {:?}{}",
            NEEDLE_DEPTH * 100.0,
            r.prompt_tokens().map_or_else(|| "unreported".into(), |p| p.to_string()),
            text.chars().take(40).collect::<String>(),
            if loops { "; degenerate repetition" } else { "" }
        );
        let ok = found && !loops && r.terminal_ok();
        if !ok && c.auto {
            return Ok(Probe::new(c.soft(), detail, m));
        }
        Ok(Probe::ok(ok, detail, m))
    });
    run_probe(f, &ctx.client, NEEDLE_ID, NEEDLE_NEED, NEEDLE_FIX, fut).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_target_respects_bucket_edge_and_window() {
        // A 1M window: the larger of the bucket edge and half the window.
        assert_eq!(long_tokens(None, 0.5, 1_048_576, 256), 524_288);
        // A 400K window: past the 256K edge.
        assert_eq!(long_tokens(None, 0.5, 400_000, 256), 266_240);
        // A 128K window: as long as the window allows.
        assert_eq!(long_tokens(None, 0.5, 131_072, 256), 131_072 - 256 - 512 - 2621);
        assert_eq!(long_tokens(Some(50_000), 0.5, 131_072, 256), 50_000);
    }

    #[test]
    fn the_default_long_stream_passes_the_bucket_edge_whenever_the_window_allows() {
        let d = crate::schema::CliffConfig::default();
        let edge = BUCKET_EDGE;
        // The smallest window with room for the edge plus the generation and sizing margin, and larger ones.
        for window in [272_500, 300_000, 400_000, 1_048_576] {
            assert!(long_tokens(d.long_tokens, d.long_fraction, window, d.decode_tokens) >= edge, "{window}");
        }
        // A 256K window cannot hold it: as long as the window allows.
        assert!(long_tokens(d.long_tokens, d.long_fraction, 262_144, d.decode_tokens) < edge);
    }

    fn stream(frames: &[f64], generated: Option<u64>) -> Completion {
        Completion {
            frame_times: frames.to_vec(),
            usage: generated.map(|n| crate::http::Usage { completion_tokens: Some(n), ..Default::default() }),
            ..Default::default()
        }
    }

    #[test]
    fn rates_count_only_the_shared_window() {
        let a = stream(&[0.0, 1.0, 2.0, 3.0, 4.0], Some(10)); // 2 tokens per frame
        let b = stream(&[1.0, 2.0, 3.0], None); // no usage: the mean of the others
        let w = common_window(&[&a, &b]).unwrap();
        assert_eq!(w, (1.0, 3.0));
        // a: 3 frames x 2 + b: 3 frames x 2, over 2 s.
        assert!((windowed_rate(&[&a, &b], w) - 6.0).abs() < 1e-9);
        let late = stream(&[5.0, 6.0], Some(2));
        assert_eq!(common_window(&[&a, &late]), None, "streams that never overlap have no window");
    }
}
