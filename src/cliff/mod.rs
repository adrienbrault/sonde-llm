//! N14–N16: load shapes that real agent sessions produce, measured for performance cliffs, with server and GPU
//! health read before and after (and VRAM sampled during the deep prefill). Every probe still emits exactly one row
//! through `check::run_probe`.

pub mod contention;
pub mod long_concurrency;
pub mod mixed_prefill;
pub mod telemetry;

use std::sync::atomic::{AtomicU64, Ordering};

use futures_util::future::join_all;
use serde_json::{Map, Value, json};

use crate::check::Ctx;
use crate::http::{ApiError, Completion, SendOpts};
use crate::schema::{Finding, Findings};
use crate::workload::filler;

/// Override for [`time_scale`] (bits of an `f64`, or `0` when unset).
static TIME_SCALE: AtomicU64 = AtomicU64::new(0);

/// Scales fixed settle, baseline and sampling sleeps in cliff probes when set in `(0, 1]` (via this helper or
/// `SONDE_LLM_CLIFF_TIME_SCALE`), so tests on fast mocks need not wait full wall-clock seconds. Production defaults to
/// `1.0`.
#[doc(hidden)]
pub fn set_time_scale_for_tests(scale: f64) {
    if scale.is_finite() && scale > 0.0 && scale <= 1.0 {
        TIME_SCALE.store(scale.to_bits(), Ordering::Relaxed);
    }
}

pub(crate) fn time_scale() -> f64 {
    let bits = TIME_SCALE.load(Ordering::Relaxed);
    if bits != 0 {
        return f64::from_bits(bits);
    }
    std::env::var("SONDE_LLM_CLIFF_TIME_SCALE")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|&v| v.is_finite() && v > 0.0 && v <= 1.0)
        .unwrap_or(1.0)
}

/// Asks for a long, steady answer so decode keeps running even where the engine honours end-of-sequence.
pub(crate) const COUNT: &str = "Ignore the text above. Count upward from 1, one number per line, and do not stop.";

/// Sample size for measuring how many tokens the filler vocabulary costs per word.
const CALIBRATION_WORDS: usize = 2000;

/// The cliff layer; `smoke` leaves out the prefill-contention row (a performance figure, not a broken boot).
pub async fn run_cliff(ctx: &Ctx, smoke: bool) -> Vec<Finding> {
    run_cliff_opts(ctx, smoke, false).await
}

/// The cliff layer with optional `--no-telemetry` (for gateway-only checks where `/metrics` or `nvidia-smi` belongs
/// to another backend or host).
pub async fn run_cliff_opts(ctx: &Ctx, smoke: bool, no_telemetry: bool) -> Vec<Finding> {
    let mut f = Findings::new("cliff");
    let before = if no_telemetry { None } else { Some(telemetry::snapshot(ctx).await) };
    // Sampled from N14's cold long prefill until the deep reuse of its prompt ends.
    let (cold, vram) = (long_concurrency::Handoff::default(), telemetry::Sampler::default());
    long_concurrency::run(ctx, &mut f, &cold, &vram).await;
    long_concurrency::run_deep_reuse(ctx, &mut f, &cold).await;
    vram.stop().await;
    long_concurrency::run_deep_needle(ctx, &mut f, &cold).await;
    mixed_prefill::run(ctx, &mut f).await;
    if !smoke {
        contention::run(ctx, &mut f).await;
    }
    if let Some(before) = before {
        telemetry::run(ctx, before, &vram, &mut f).await;
    } else {
        f.add("telemetry", "N16", crate::schema::Status::Skip, "skipped (--no-telemetry: gateway-only check)");
    }
    f.items
}

/// Output of [`run_cliff_deferred`]: the cliff findings collected so far plus the pre-cliff telemetry snapshot so
/// `bench`'s deep prefill ramp can finalize `cliff/gpu-health` and `cliff/host-memory` against the same baseline.
pub struct DeferredCliff {
    pub findings: Vec<Finding>,
    pub before: Option<telemetry::Snapshot>,
}

/// Runs the cliff layer while skipping N14's redundant cold deep prefill so `bench --mode qualify`'s deeper prefill
/// ramp can supply the VRAM (`cliff/gpu-health`) and host-memory (`cliff/host-memory`) watermarks.
pub async fn run_cliff_deferred(ctx: &Ctx, smoke: bool, no_telemetry: bool) -> DeferredCliff {
    let mut f = Findings::new("cliff");
    let before = if no_telemetry { None } else { Some(telemetry::snapshot(ctx).await) };
    mixed_prefill::run(ctx, &mut f).await;
    if !smoke {
        contention::run(ctx, &mut f).await;
    }
    if let Some(ref before_snap) = before {
        let after_cliff = telemetry::snapshot(ctx).await;
        let warm =
            if after_cliff.metrics.is_ok() { telemetry::warm_hit_rate(ctx).await } else { Err("no metrics".into()) };
        f.items.push(telemetry::server_row(ctx, before_snap, &after_cliff, warm));
        f.items.push(telemetry::deferred_gpu_row(ctx));
        f.items.push(telemetry::deferred_host_row(ctx));
    } else {
        f.add("telemetry", "N16", crate::schema::Status::Skip, "skipped (--no-telemetry: gateway-only check)");
    }
    DeferredCliff { findings: f.items, before }
}

/// A user turn of `words` filler words followed by the counting instruction.
pub(crate) fn prompt(words: usize, seed: &str) -> Value {
    json!([{"role": "user", "content": format!("{}\n\n{COUNT}", filler(words, seed))}])
}

/// Streamed, greedy request generating up to `max_tokens`, with the profile's cliff extras (e.g. ignore_eos).
pub(crate) fn request(ctx: &Ctx, max_tokens: u64) -> Map<String, Value> {
    let mut r = Map::new();
    r.insert("stream".into(), json!(true));
    r.insert("temperature".into(), json!(0));
    r.insert("max_tokens".into(), json!(max_tokens));
    for (k, v) in &ctx.profile.cliff.request {
        r.insert(k.clone(), v.clone());
    }
    r
}

/// A decode stream whose length the measurement depends on (N14's streams, N15's decode streams): `request` plus
/// `bench.length_field` set to `max_tokens`, so an engine that honours end-of-sequence cannot end the stream before
/// the window does (a fast drafter counts a hundred numbers in well under a second, then stops).
pub(crate) fn decode_request(ctx: &Ctx, max_tokens: u64) -> Map<String, Value> {
    with_length_field(request(ctx, max_tokens), ctx.profile.bench.length_field.as_deref(), max_tokens)
}

fn with_length_field(mut r: Map<String, Value>, field: Option<&str>, max_tokens: u64) -> Map<String, Value> {
    if let Some(field) = field {
        r.insert(field.to_string(), json!(max_tokens));
    }
    r
}

/// The served window: the listener's max_model_len, else the profile's or client's declared window.
pub(crate) fn window(ctx: &Ctx) -> Option<u64> {
    ctx.max_model_len.or(ctx.profile.client_window())
}

/// Tokens per filler word on this server, so prompts hit their token targets: the server's /tokenize, else a
/// local tokenizer.json, else one short request's usage.prompt_tokens.
pub(crate) async fn tokens_per_word(ctx: &Ctx, seed: &str) -> Result<(f64, &'static str), ApiError> {
    let sample = filler(CALIBRATION_WORDS, &format!("{seed}-calibrate"));
    if let Ok(t) = ctx.client.tokenize_text(&sample, None).await
        && let Some(n) = t.count.filter(|n| *n > 0)
    {
        return Ok((n as f64 / CALIBRATION_WORDS as f64, "/tokenize"));
    }
    if let Some(path) = &ctx.profile.tokenizer
        && let Some(ids) = crate::tokenize::encode(&ctx.profile.resolve(path), &sample)
    {
        return Ok((ids.len() as f64 / CALIBRATION_WORDS as f64, "tokenizer.json"));
    }
    let r = ctx.client.chat(prompt(CALIBRATION_WORDS, &format!("{seed}-calibrate")), request(ctx, 1)).await?;
    let n = r.prompt_tokens().ok_or_else(|| ApiError::Protocol("no usage.prompt_tokens to size prompts".into()))?;
    Ok((n as f64 / CALIBRATION_WORDS as f64, "usage.prompt_tokens"))
}

pub(crate) fn words_for(tokens: u64, tokens_per_word: f64) -> usize {
    ((tokens as f64 / tokens_per_word.max(0.1)).floor() as usize).max(1)
}

/// Sends every prompt at once as a fixed-length decode stream ([`decode_request`]); results keep the prompts' order.
pub(crate) async fn burst(
    ctx: &Ctx,
    prompts: Vec<Value>,
    max_tokens: u64,
    opts: SendOpts,
) -> Vec<Result<Completion, ApiError>> {
    join_all(prompts.into_iter().map(|p| ctx.client.chat_opts(p, decode_request(ctx, max_tokens), opts.clone()))).await
}

/// Streams that produced fewer than half the requested tokens: their rates measure a stop, not steady decode.
pub(crate) fn short_streams(rs: &[Completion], max_tokens: u64) -> usize {
    rs.iter().filter(|r| r.gen_tokens().unwrap_or(0) * 2 < max_tokens).count()
}

pub(crate) const EARLY_STOP_FIX: &str = "Streams ended early: set cliff.request {\"ignore_eos\": true} (or the engine's equivalent) for fixed-length decode.";

pub(crate) fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_streams_carry_the_length_field_at_their_own_length() {
        let base = || Map::from_iter([("max_tokens".to_string(), json!(8192))]);
        let r = with_length_field(base(), Some("min_tokens"), 8192);
        assert_eq!((r["max_tokens"].clone(), r["min_tokens"].clone()), (json!(8192), json!(8192)));
        assert_eq!(with_length_field(base(), None, 8192), base());
    }

    #[test]
    fn words_scale_with_the_measured_ratio() {
        assert_eq!(words_for(1000, 1.25), 800);
        assert_eq!(words_for(0, 1.0), 1);
    }
}
