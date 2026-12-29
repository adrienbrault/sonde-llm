//! The adaptive concurrency sweep against the mock's load model: where it stops and why, where the knee lands, what
//! its rates measure, and that its receipt validates and is never publishable. Windows are scaled down so a whole
//! sweep takes seconds.

use super::common;

use std::time::{Duration, Instant};

use common::{Load, MODEL, Mode as Mock, profile, start};
use serde_json::{Value, json};
use sonde_llm::bench::receipt::{Receipt, StopReason, Sweep};
use sonde_llm::bench::{BenchOptions, Mode, run_bench, sweep::terminal};
use sonde_llm::check::Ctx;

/// Short requests on a short prefix, and windows in tenths of a second; `sweep` overrides any of them.
fn sweep_profile(sweep: Value) -> Value {
    let mut s = json!({"max_tokens": 40, "settle_s": 0.05, "sub_window_s": 0.1, "window_min_s": 0.6,
                       "window_max_s": 1.5});
    for (k, v) in sweep.as_object().unwrap() {
        s[k] = v.clone();
    }
    json!({"model": MODEL, "bench": {"floor_prefix_tokens": 50, "request": {"ignore_eos": true}, "sweep": s}})
}

async fn sweep_with(load: Load, profile_json: Value, budget_s: f64) -> (Receipt, Sweep) {
    let server = start(Mock { load: Some(load), ..Default::default() }).await;
    let ctx = Ctx::new(common::client(&server, budget_s), profile(profile_json), false, None);
    let run = run_bench(&ctx, &BenchOptions { mode: Mode::Sweep, ..Default::default() }).await.unwrap();
    let r = run.receipt;
    let s = r.sweep.clone().expect("a sweep section");
    if std::env::var_os("SONDE_LLM_TEST_VERBOSE").is_some() {
        eprintln!("{}notes: {:#?}", terminal(&s), r.notes);
    }
    r.validate().unwrap();
    (r, s)
}

async fn sweep(load: Load, settings: Value, budget_s: f64) -> (Receipt, Sweep) {
    sweep_with(load, sweep_profile(settings), budget_s).await
}

fn climbed(s: &Sweep) -> Vec<u32> {
    s.levels.iter().filter(|l| !l.refinement).map(|l| l.concurrency).collect()
}

fn refined(s: &Sweep) -> Vec<u32> {
    s.levels.iter().filter(|l| l.refinement).map(|l| l.concurrency).collect()
}

fn thr(s: &Sweep, c: u32) -> f64 {
    s.level(c).and_then(|l| l.throughput_tok_s).unwrap_or_else(|| panic!("no throughput at c{c}"))
}

fn p50(s: &Sweep, c: u32) -> f64 {
    s.level(c).and_then(|l| l.decode_tok_s_p50).unwrap_or_else(|| panic!("no per-stream p50 at c{c}"))
}

#[tokio::test(flavor = "multi_thread")]
async fn a_sweep_stops_at_saturation_with_the_knee_at_the_slot_limit() {
    let t = Instant::now();
    // Past the slot limit the mock's throughput is flat but wobbles a few percent under parallel tests: a wider
    // min_gain keeps that flat curve from reading as a gain.
    let (r, s) = sweep(Load { slots: 8, ..Default::default() }, json!({"min_gain": 0.1}), 120.0).await;
    let table = terminal(&s);
    assert_eq!(s.stop_reason, StopReason::Saturated, "{table}");
    assert!(s.stop_confirmed, "{table}");
    assert_eq!(climbed(&s), [1, 2, 4, 8, 12], "{table}");
    // Between the last level that paid (8) and the flat one (12): one refinement level, ramped down to.
    assert_eq!(refined(&s), [10], "{table}");
    assert_eq!((s.knee, s.knee_not_reached_above), (Some(8), None), "{table}");
    assert!(matches!(s.peak, Some(8 | 10 | 12)), "{table}");
    // Throughput grows to the slot limit while each stream slows down.
    assert!(thr(&s, 1) < thr(&s, 2) && thr(&s, 2) < thr(&s, 4) && thr(&s, 4) < thr(&s, 8), "{table}");
    assert!(p50(&s, 8) < p50(&s, 1), "{table}");
    // Past the slot limit requests queue: TTFT grows.
    let ttft90 = |c: u32| s.level(c).unwrap().ttft_s_p90.unwrap();
    assert!(ttft90(12) > 4.0 * ttft90(4).max(0.005), "{table}");
    for l in &s.levels {
        assert!(l.errors == 0 && l.requests > 0 && l.window_s >= 0.6, "{l:?}");
        // The mock exports a preemption counter that never moves here.
        assert_eq!(l.preemptions, Some(0.0), "{l:?}");
    }
    assert!(table.contains("refined") && table.contains("knee c8"), "{table}");
    // A sweep receipt: no cells, never publishable, and stable through JSON.
    assert_eq!((r.mode.as_str(), r.cells.len(), s.max_tokens), ("sweep", 0, 40));
    assert!(r.unpublishable().iter().any(|w| w.starts_with("mode sweep")), "{:?}", r.unpublishable());
    let back: Receipt = serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
    assert_eq!(back, r);
    // A whole curve with its refinement in seconds, not minutes.
    assert!(t.elapsed() < Duration::from_secs(30), "took {:?}", t.elapsed());
    assert!(s.wall_s < 30.0, "{}", s.wall_s);
}

#[tokio::test(flavor = "multi_thread")]
async fn above_the_slot_limit_per_stream_decode_holds_while_throughput_is_flat() {
    // Eight slots, sixteen streams: half of them queue at any time, so throughput stays at the slot limit and each
    // stream decodes as fast as at eight while it holds a slot. Its queueing shows in TTFT, not in its decode rate
    // (a stream's tokens over the whole window would halve it).
    let settings = json!({"levels": [8, 16], "min_gain": 0.0, "window_max_s": 3.0});
    let (_, s) = sweep(Load { slots: 8, ..Default::default() }, settings, 120.0).await;
    let table = terminal(&s);
    let ratio = |a: f64, b: f64| a / b;
    assert!((0.85..1.15).contains(&ratio(thr(&s, 16), thr(&s, 8))), "flat throughput: {table}");
    assert!((0.9..1.1).contains(&ratio(p50(&s, 16), p50(&s, 8))), "per-stream decode holds: {table}");
    // The decode aggregate sums the rates of streams decoding together, as in the cells: at eight it is close to
    // the throughput; sixteen never decode at once on eight slots, so it has none rather than a double count.
    let agg8 = s.level(8).unwrap().decode_aggregate_tok_s.unwrap();
    assert!((0.9..1.2).contains(&ratio(agg8, thr(&s, 8))), "{table}");
    assert_eq!(s.level(16).unwrap().decode_aggregate_tok_s, None, "{table}");
    assert!(s.level(16).unwrap().ttft_s_p50.unwrap() > 5.0 * s.level(8).unwrap().ttft_s_p50.unwrap(), "{table}");
    assert!(table.contains("throughput") && table.contains("decode agg") && table.contains("stream p50"), "{table}");
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_rates_match_the_mock_pace_with_several_tokens_per_frame() {
    // Three tokens per 10 ms step and no slowdown: every stream decodes exactly 300 tok/s. Two constant factors would
    // show here and are removed: the mock paces its steps on a fixed schedule (relative sleeps overshoot by up to a
    // timer tick, up to 20 % slower), and a request's first frame ends its prefill, so it is not decode (six frames
    // over five gaps would read 20 % fast).
    let load = Load { token_ms: 10.0, slowdown: 0.0, tokens_per_frame: 3, ..Default::default() };
    // Realistic prefill latency (200 us/tok on a 50-tok prefix ≈ 10 ms) so each request's first step genuinely
    // pays prefill overhead even when the mock and HTTP client are optimized, rather than joining the shared
    // 10 ms step clock mid-tick in <10 ms.
    let server = start(Mock { load: Some(load), prefill_us_per_token: 200, ..Default::default() }).await;
    let ctx = Ctx::new(
        common::client(&server, 120.0),
        profile(sweep_profile(json!({"levels": [1, 2], "max_tokens": 18}))),
        false,
        None,
    );
    let run = run_bench(&ctx, &BenchOptions { mode: Mode::Sweep, ..Default::default() }).await.unwrap();
    let r = run.receipt;
    let s = r.sweep.clone().expect("a sweep section");
    r.validate().unwrap();
    let table = terminal(&s);
    assert_eq!(s.stop_reason, StopReason::LevelsExhausted, "{table}");
    for c in [1u32, 2] {
        let l = s.level(c).unwrap();
        let near = |v: f64, want: f64| (v / want - 1.0).abs() < 0.05;
        assert!(near(p50(&s, c), 300.0), "c{c} per-stream decode: {table}");
        assert!(near(l.decode_aggregate_tok_s.unwrap(), 300.0 * f64::from(c)), "c{c} decode aggregate: {table}");
        // Throughput also pays each request's first step and resubmission: below the decode aggregate.
        assert!(thr(&s, c) < l.decode_aggregate_tok_s.unwrap(), "c{c}: {table}");
    }
    // Every window had finished requests with usage: only frames of requests closed at the stop count its mean.
    assert!(!r.notes.iter().any(|n| n.contains("whole sweep's mean") || n.contains("WARN")), "{:?}", r.notes);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_collapse_stops_the_sweep_and_the_bracket_is_refined() {
    let (_, s) = sweep(Load { collapse_above: Some(4), ..Default::default() }, json!({}), 120.0).await;
    let table = terminal(&s);
    assert_eq!(s.stop_reason, StopReason::Collapse, "{table}");
    assert_eq!((climbed(&s), refined(&s)), (vec![1, 2, 4, 8], vec![6]), "{table}");
    assert!(thr(&s, 8) < 0.8 * thr(&s, 4) && thr(&s, 6) < thr(&s, 4), "{table}");
    assert_eq!((s.knee, s.peak), (Some(4), Some(4)), "{table}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failed_request_stops_the_sweep_at_its_level() {
    let (r, s) = sweep(Load { errors_above: Some(4), ..Default::default() }, json!({}), 120.0).await;
    let table = terminal(&s);
    assert_eq!(s.stop_reason, StopReason::Errors, "{table}");
    // No refinement after errors: the level that failed is the bound.
    assert_eq!((climbed(&s), refined(&s)), (vec![1, 2, 4, 8], vec![]), "{table}");
    assert!(s.level(8).unwrap().errors > 0 && s.stop_confirmed, "{table}");
    assert!(s.levels.iter().filter(|l| l.concurrency < 8).all(|l| l.errors == 0), "{table}");
    // The curve never bent: no knee, only a bound below it.
    assert_eq!((s.knee, s.knee_not_reached_above), (None, Some(4)), "{table}");
    assert!(table.contains("knee not reached at c4") && table.contains("errors"), "{table}");
    assert!(r.notes.iter().any(|n| n.contains("HTTP 500")), "{:?}", r.notes);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_growing_preemption_counter_stops_the_sweep() {
    let (_, s) = sweep(Load { preempt_above: Some(4), ..Default::default() }, json!({}), 120.0).await;
    let table = terminal(&s);
    assert_eq!(s.stop_reason, StopReason::Preemptions, "{table}");
    assert_eq!(climbed(&s), [1, 2, 4, 8], "{table}");
    assert!(s.level(8).unwrap().preemptions.is_some_and(|p| p > 0.0), "{table}");
    assert!(s.levels.iter().filter(|l| l.concurrency < 8).all(|l| l.preemptions == Some(0.0)), "{table}");
    // The level that preempted measured fine, but the knee lies above the last clean level, unreached.
    assert!(s.level(8).unwrap().throughput_tok_s.is_some(), "{table}");
    assert_eq!((s.knee, s.knee_not_reached_above), (None, Some(4)), "{table}");
}

#[tokio::test(flavor = "multi_thread")]
async fn no_telemetry_reads_no_metrics_and_leaves_the_preemptions_rule_unused() {
    let server =
        start(Mock { load: Some(Load { preempt_above: Some(4), ..Default::default() }), ..Default::default() }).await;
    let p = sweep_profile(json!({"levels": [1, 2, 4, 8]}));
    let ctx = Ctx::new(common::client(&server, 120.0), profile(p), false, None);
    let opts = BenchOptions { mode: Mode::Sweep, no_telemetry: true, ..Default::default() };
    let r = run_bench(&ctx, &opts).await.unwrap().receipt;
    r.validate().unwrap();
    let s = r.sweep.as_ref().unwrap();
    let table = terminal(s);
    assert_ne!(s.stop_reason, StopReason::Preemptions, "{table}");
    assert!(s.levels.iter().all(|l| l.preemptions.is_none()), "{table}");
    assert_eq!(server.state.scrapes.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert!(
        r.notes.iter().any(|n| n.contains("(--no-telemetry); the preemptions stop rule was not used")),
        "{:?}",
        r.notes
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn the_last_level_ends_the_climb_without_a_knee() {
    let (_, s) = sweep(Load::default(), json!({"levels": [1, 2, 4]}), 120.0).await;
    let table = terminal(&s);
    assert_eq!(s.stop_reason, StopReason::LevelsExhausted, "{table}");
    assert_eq!((climbed(&s), refined(&s)), (vec![1, 2, 4], vec![]), "{table}");
    assert_eq!((s.knee, s.knee_not_reached_above, s.peak), (None, Some(4), Some(4)), "{table}");
    assert!(table.contains("knee not reached at c4 · peak c4"), "{table}");
}

#[tokio::test(flavor = "multi_thread")]
async fn the_budget_ends_the_sweep_without_failing_requests() {
    let t = Instant::now();
    let (r, s) = sweep(Load::default(), json!({}), 2.0).await;
    let table = terminal(&s);
    assert!(t.elapsed() < Duration::from_secs(8), "took {:?}", t.elapsed());
    assert_eq!(s.stop_reason, StopReason::Budget, "{table}");
    // At least the first level fits, and the cut never shows up as failed requests.
    assert!(s.level(1).is_some_and(|l| l.throughput_tok_s.is_some()), "{table}");
    assert!(s.levels.iter().all(|l| l.errors == 0), "{table}\n{:?}", r.notes);
    assert!(!r.notes.iter().any(|n| n.contains("failed")), "{:?}", r.notes);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_per_stream_floor_stops_the_sweep() {
    // Each added stream slows every stream by three quarters of a step: 4, 7 and 13 ms per token at 1, 2 and 4
    // streams, so 250, 143 and 77 tok/s per stream. No min_gain, so only the floor can stop the climb.
    let load = Load { slowdown: 0.75, ..Default::default() };
    let (_, s) = sweep(load, json!({"min_stream_tok_s": 95, "min_gain": 0.0}), 120.0).await;
    let table = terminal(&s);
    assert_eq!(s.stop_reason, StopReason::StreamFloor, "{table}");
    assert_eq!(climbed(&s), [1, 2, 4], "{table}");
    assert_eq!(s.knee, Some(2), "{table}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_length_field_keeps_answers_full_length_without_ignore_eos() {
    // Without ignore_eos the mock answers in a few words; min_tokens set to each request's max_tokens asks for the
    // full length (and the mock refuses a min_tokens above max_tokens with HTTP 500, as TabbyAPI does).
    let profile = |length_field: Option<&str>| {
        let mut p = sweep_profile(json!({"levels": [1, 2]}));
        p["bench"]["request"] = json!({});
        if let Some(f) = length_field {
            p["bench"]["length_field"] = json!(f);
        }
        p
    };
    let (r, s) = sweep_with(Load::default(), profile(Some("min_tokens")), 120.0).await;
    assert!(s.levels.iter().all(|l| l.errors == 0 && l.requests > 0), "{}", terminal(&s));
    assert!(!r.notes.iter().any(|n| n.contains("stopped before max_tokens")), "{:?}", r.notes);
    let (r, _) = sweep_with(Load::default(), profile(None), 120.0).await;
    let early = r.notes.iter().find(|n| n.contains("stopped before max_tokens 40")).expect("early stops noted");
    assert!(early.contains("bench.length_field"), "{early}");
}
