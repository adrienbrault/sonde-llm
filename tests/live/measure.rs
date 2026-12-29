//! `measure` against the mock's load model, whose streams step on one shared engine clock: a block recovers the step
//! time and acceptance the mock was given, with skipped frames and staggered starts; sends the same requests for the
//! same seed and block on any server, every prompt set prefilled before the warm-up, and nothing shared across blocks;
//! leaves a shape it could not measure without numbers; counts and excludes stalls; and flags frames that are not
//! steps. The estimator's precision on exact frame times is `pass`'s unit tests' job; here real timers on a possibly
//! busy host carry it end to end.

use super::common;

use std::path::Path;
use std::process::Command;

use common::{Load, MODEL, Mock, Mode, profile, start};
use serde_json::{Value, json};
use sonde_llm::bench::measure::{MeasureOptions, MeasureRun, block_path, precheck, run};
use sonde_llm::bench::receipt::{
    ChangeClass, FLAG_BUNCHED, FLAG_MERGED, FLAG_SKIPPED, MeasuredShape, PassStats, VoidKind,
};
use sonde_llm::check::Ctx;

fn shape(id: &str, c: u32, content: &str, answer_tokens: u64, passes: usize) -> Value {
    json!({"id": id, "concurrency": c, "context_tokens": 300, "content": content, "answer_tokens": answer_tokens,
           "passes": passes})
}

/// Forced length and usage on every frame unless `bench` overrides them.
fn measure_profile(shapes: Value, bench: Value) -> Value {
    let mut b = json!({"request": {"ignore_eos": true}, "continuous_usage": true, "shapes": shapes});
    for (k, v) in bench.as_object().unwrap() {
        b[k] = v.clone();
    }
    json!({"model": MODEL, "bench": b})
}

async fn load_mock(load: Load) -> Mock {
    start(Mode { load: Some(load), ..Default::default() }).await
}

async fn measure(server: &Mock, p: Value, seed: &str, block: u32, class: ChangeClass) -> MeasureRun {
    let ctx = Ctx::new(common::client(server, 120.0), profile(p), false, Some(server.state.mode.max_model_len));
    let opts = MeasureOptions { seed: seed.into(), block, arm: "base".into(), class, ..Default::default() };
    let run = run(&ctx, &opts).await.unwrap();
    if std::env::var_os("SONDE_LLM_TEST_VERBOSE").is_some() {
        eprintln!("{}\n{:#?}", sonde_llm::bench::measure::terminal(run.block()), run.receipt.notes);
    }
    run.receipt.validate().unwrap();
    run
}

fn only(run: &MeasureRun) -> &MeasuredShape {
    assert_eq!(run.block().shapes.len(), 1);
    &run.block().shapes[0]
}

fn stats(m: &MeasuredShape) -> Vec<&PassStats> {
    m.passes.iter().map(|p| p.stats.as_ref().unwrap_or_else(|| panic!("{m:#?}"))).collect()
}

/// The mock engine's step in the timing tests: long enough that a busy host's late timer wakes, a few milliseconds,
/// rarely move a frame by half a step.
const STEP_MS: f64 = 10.0;

/// The step of the test whose 1 % bounds hold only while the clock reads every step of a 160-step window: a loaded host
/// holds every stream's frame back together up to about 13 ms, and frames half a step late are read as the next step's
/// (a step lost, the window's step time a step's share off). At 10 ms two such wakes in one window, 5 ms each, fail
/// it; at 20 ms each takes 10 ms.
const WIDE_STEP_MS: f64 = 20.0;

fn near(got: f64, want: f64, tolerance: f64) -> bool {
    (got / want - 1.0).abs() <= tolerance
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn known_step_time_and_acceptance_are_recovered_with_skipped_frames_and_staggered_starts() {
    // 20 ms steps whatever the batch, ±5 % jitter, 1, 2 then 3 tokens per step from an offset set by the prompt; every
    // stream holds back one frame in nine (at its own phase) and starts up to three steps late. Pooled frame gaps
    // would read 20 × 9 / 8 = 22.5 ms.
    let load = Load {
        token_ms: WIDE_STEP_MS,
        slowdown: 0.0,
        jitter: 0.05,
        accept: vec![1, 2, 3],
        skip_every: Some(9),
        stagger: 3,
        ..Default::default()
    };
    let (server, server2) = tokio::join!(load_mock(load.clone()), load_mock(load));
    let p = measure_profile(json!([shape("decode@c4", 4, "prose", 360, 2)]), json!({}));
    let p2 = measure_profile(json!([shape("decode@c4", 4, "prose", 360, 2)]), json!({"continuous_usage": false}));
    let (run, run2) = tokio::join!(
        measure(&server, p, "seed-1", 1, ChangeClass::Identical),
        measure(&server2, p2, "seed-1", 2, ChangeClass::Identical),
    );
    let m = only(&run);
    assert!(m.unmeasured.is_none() && m.flags.is_empty(), "{m:#?}");
    // Two tokens per step inside the window, per stream and summed over four.
    let decode = 2.0 * 1000.0 / WIDE_STEP_MS;
    for s in stats(m) {
        assert!(near(s.step_ms, WIDE_STEP_MS, 0.01) && near(s.tokens_per_step, 2.0, 0.01), "{s:?}");
        assert!((s.missing_frames - 1.0 / 9.0).abs() < 0.02, "{s:?}");
        assert!(s.tokens_per_step_exact && s.decode_in_window, "{s:?}");
        assert!(near(s.decode_tok_s_p50, decode, 0.02), "{s:?}");
        assert!(near(s.decode_aggregate_tok_s.unwrap(), 4.0 * decode, 0.02), "{s:?}");
        assert_eq!(s.gen_tokens, 4 * 360, "{s:?}");
    }
    let sum = m.summary.as_ref().unwrap();
    assert!(near(sum.step_ms, WIDE_STEP_MS, 0.01) && near(sum.tokens_per_step, 2.0, 0.01), "{sum:?}");
    assert_eq!((sum.passes, sum.tokens_per_step_exact, sum.decode_in_window), (2, true, true));
    // The engine counted every token the usage reported, and an output for every step, skipped frames included: the
    // step clock holds them, so no frames flag.
    let k = m.counters.as_ref().unwrap();
    assert_eq!(k.generated_tokens, Some(k.usage_tokens as f64), "{k:?}");
    assert!(k.outputs.unwrap() > 1.05 * k.frame_gaps as f64, "{k:?}");
    assert!(m.prompt_tokens_p50.unwrap() >= 300.0, "{m:?}");
    // The boot is the server's own process start time, since none was given.
    let boot = run.block().boot.as_ref().unwrap();
    assert_eq!(
        (boot.id.clone(), boot.source.as_str()),
        (server.state.started_unix_s.to_string(), "process_start_time_seconds")
    );
    assert_eq!(
        run.receipt.unpublishable()[0],
        "mode measure (one block of a comparison; publishable numbers come from qualify)"
    );
    // No nvidia-smi in this profile: the block says its power limits went unchecked.
    let unchecked = run.receipt.notes.iter().any(|n| n.starts_with("GPU power limits not checked (telemetry"));
    assert!(unchecked, "{:?}", run.receipt.notes);
    // Starts at most three steps apart in 180-step streams: the window holds most of each stream, no warning.
    assert!(!run.receipt.notes.iter().any(|n| n.contains("short steady window")), "{:?}", run.receipt.notes);

    // Without usage on every frame: tokens over each stream's steps, and decode over each stream's whole life, which
    // says how much of it lay outside the window.
    for s in stats(only(&run2)) {
        assert!(near(s.tokens_per_step, 2.0, 0.01) && !s.tokens_per_step_exact, "{s:?}");
        assert!(!s.decode_in_window && s.tail_share > 0.05 && near(s.decode_tok_s_p50, decode, 0.03), "{s:?}");
    }
}

/// Every request body a server received, as text, in a stable order.
fn bodies(server: &Mock) -> Vec<String> {
    let mut b: Vec<String> = server.state.requests.lock().unwrap().iter().map(Value::to_string).collect();
    b.sort();
    b
}

/// The first word of every user message the server received.
fn first_words(server: &Mock) -> Vec<String> {
    let requests = server.state.requests.lock().unwrap();
    requests
        .iter()
        .map(|r| r["messages"][0]["content"].as_str().unwrap().split_whitespace().next().unwrap().to_string())
        .collect()
}

/// `max_tokens` of every request the server received from index `from` on, in arrival order.
fn lengths(server: &Mock, from: usize) -> Vec<u64> {
    server.state.requests.lock().unwrap()[from..].iter().map(|r| r["max_tokens"].as_u64().unwrap()).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn one_seed_and_block_send_the_same_requests_and_other_blocks_share_no_prefix() {
    let fast = load_mock(Load { token_ms: STEP_MS, slowdown: 0.0, tokens_per_frame: 2, ..Default::default() }).await;
    // Another instance, 5 % slower: the same requests, and the step time shows the offset.
    let slow =
        load_mock(Load { token_ms: STEP_MS, slowdown: 0.0, speed: 1.05, tokens_per_frame: 2, ..Default::default() })
            .await;
    let shapes = json!([shape("decode@c2", 2, "prose", 96, 2), shape("code@c2", 2, "code", 96, 2)]);
    let p = measure_profile(shapes, json!({}));
    let (a, b) = tokio::join!(
        measure(&fast, p.clone(), "s", 1, ChangeClass::Numerics),
        measure(&slow, p.clone(), "s", 1, ChangeClass::Numerics)
    );
    assert!(!bodies(&fast).is_empty());
    assert_eq!(bodies(&fast), bodies(&slow));
    for (x, y) in a.block().shapes.iter().zip(&b.block().shapes) {
        assert_eq!(x.prompts_sha256, y.prompts_sha256);
        let ratio = y.summary.as_ref().unwrap().step_ms / x.summary.as_ref().unwrap().step_ms;
        assert!(near(ratio, 1.05, 0.02), "{}: {ratio}", x.shape.id);
    }
    assert_eq!(
        (a.block().key.shapes_sha256.clone(), a.block().key.verdict_sha256.clone()),
        (b.block().key.shapes_sha256.clone(), b.block().key.verdict_sha256.clone())
    );
    // Per shape: both passes' prompt sets prefilled (one token each), then the warm-up, then the timed passes, so
    // nothing prefills between the warm-up and a timed pass.
    let shape_requests = [vec![1; 4], vec![96; 2], vec![96; 4]].concat();
    assert_eq!(lengths(&fast, 0), [shape_requests.clone(), shape_requests].concat());

    // Numerics draws a prompt set per pass (two streams, two passes: four prompts per shape); identical reuses one.
    let distinct = |server: &Mock, from: usize| {
        let firsts = first_words(server);
        firsts[from..].iter().collect::<std::collections::BTreeSet<_>>().len()
    };
    assert_eq!(distinct(&slow, 0), 2 * 4);

    // Block 2 on the same server: no prompt starts like any of block 1's, so no cached prefix serves it. Block 3 on
    // the other, class identical: one prompt set per shape (two streams: two prompts), prefilled once.
    let (block1, before) = (first_words(&fast), first_words(&slow).len());
    let (c, _) = tokio::join!(
        measure(&fast, p.clone(), "s", 2, ChangeClass::Numerics),
        measure(&slow, p, "s", 3, ChangeClass::Identical)
    );
    let block2 = &first_words(&fast)[block1.len()..];
    assert!(!block2.is_empty() && block2.iter().all(|w| !block1.contains(w)), "{block1:?} {block2:?}");
    for (x, y) in a.block().shapes.iter().zip(&c.block().shapes) {
        assert_ne!(x.prompts_sha256, y.prompts_sha256);
    }
    assert_eq!(distinct(&slow, before), 2 * 2);
    let identical = [vec![1; 2], vec![96; 2], vec![96; 4]].concat();
    assert_eq!(lengths(&slow, before), [identical.clone(), identical].concat());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_early_stop_or_a_failed_request_leaves_the_shape_unmeasured() {
    let server = load_mock(Load { token_ms: 2.0, ..Default::default() }).await;
    // No forced length: the mock answers in a few words.
    let p = measure_profile(json!([shape("decode@c2", 2, "prose", 160, 2)]), json!({"request": {}}));
    let run = measure(&server, p, "s", 1, ChangeClass::Identical).await;
    let m = only(&run);
    assert!(m.summary.is_none(), "{m:#?}");
    let why = m.unmeasured.as_deref().unwrap();
    assert!(why.starts_with("warm-up pass: 2 of 2 stream(s) stopped before max_tokens 128"), "{why}");
    assert!(run.receipt.notes.iter().any(|n| n.starts_with("decode@c2: not measured")), "{:?}", run.receipt.notes);

    // Every fifth request fails (after the prefill and the warm-up, the first timed pass's first): that pass stops
    // the shape, and names why.
    let server =
        start(Mode { load: Some(Load { token_ms: 2.0, ..Default::default() }), ..Mode::with(&["flaky"]) }).await;
    let p = measure_profile(json!([shape("decode@c2", 2, "prose", 160, 4)]), json!({}));
    let run = measure(&server, p, "s", 1, ChangeClass::Identical).await;
    let m = only(&run);
    assert!(m.summary.is_none() && m.unmeasured.as_deref().unwrap().contains("HTTP 500"), "{m:#?}");
    let last = m.passes.last().unwrap();
    assert!(last.stats.is_none() && last.unmeasured.as_deref().unwrap().contains("1 of 2 stream(s) failed"), "{m:#?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_shape_that_completes_7_of_8_passes_is_a_partial_void_with_its_numbers() {
    // One stream: request 0 is the warm-up, 1 to 8 the timed passes; the eighth is refused with HTTP 400.
    let server = load_mock(Load { token_ms: 2.0, refuse_requests: vec![8], ..Default::default() }).await;
    let p = measure_profile(json!([shape("decode@c1", 1, "prose", 64, 8)]), json!({}));
    let run = measure(&server, p, "s", 1, ChangeClass::Identical).await;
    let m = only(&run);
    assert_eq!((m.void_kind, m.unmeasured.as_deref(), m.retried), (Some(VoidKind::Partial), None, false), "{m:#?}");
    let why = m.void.as_deref().unwrap();
    assert!(why.starts_with("partial: 7 of 8 timed passes (pass 7: 1 of 1 stream(s) failed:") && why.contains("400"));
    // The summary covers the seven passes that completed; the eighth names why it stopped.
    assert_eq!((m.summary.as_ref().unwrap().passes, m.shape.passes, m.passes.len()), (7, 8, 8));
    assert!(m.passes[7].stats.is_none() && m.passes[..7].iter().all(|p| p.stats.is_some()), "{m:#?}");
    assert!(sonde_llm::bench::measure::terminal(run.block()).contains("decode@c1: VOID: partial: 7 of 8"));
    // A refusal before any timed pass completed leaves the shape unmeasured, as before.
    let server = load_mock(Load { token_ms: 2.0, refuse_requests: vec![1], ..Default::default() }).await;
    let p = measure_profile(json!([shape("decode@c1", 1, "prose", 64, 8)]), json!({}));
    let m = only(&measure(&server, p, "s", 1, ChangeClass::Identical).await).clone();
    assert!(m.summary.is_none() && m.void.is_none() && m.void_kind.is_none(), "{m:#?}");
    assert!(m.unmeasured.as_deref().unwrap().starts_with("pass 0: 1 of 1 stream(s) failed"), "{m:#?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_engine_stall_is_one_stall_and_is_excluded() {
    // 40 ms steps, every 20th of them 160 ms longer for both streams: a 200 ms gap, five steps against the stall
    // threshold of three. A stall frame late by half a step would share its cluster with the next step's and split the
    // gap into two under the threshold (or two stalls); at 40 ms that takes a 20 ms late wake. Two or three stalls fall
    // inside each window of about 50 steps (54, the first 4 skipped), each counted once and left out of the steady mean.
    // 2 %: a frame beside a stall that a loaded host holds back moves its lateness between the stall's gap and a steady
    // one, and about 1.9 s of steady steps keep up to 38 ms of it inside the bound.
    let step = 20.0;
    let load = Load { token_ms: step, slowdown: 0.0, stall_every: Some(20), stall_ms: 80.0, ..Default::default() };
    let server = load_mock(load).await;
    let p = measure_profile(json!([shape("decode@c2", 2, "prose", 54, 2)]), json!({"skip_steps": 4}));
    let run = measure(&server, p, "s", 1, ChangeClass::Identical).await;
    let m = only(&run);
    for s in stats(m) {
        assert!((2..=3).contains(&s.stalls), "{s:?}");
        assert!(near(s.step_ms_ex_stalls, step, 0.02), "{s:?}");
        assert!(s.step_ms > 1.1 * s.step_ms_ex_stalls, "{s:?}");
    }
    let sum = m.summary.as_ref().unwrap();
    assert!(sum.stalls >= 4 && near(sum.step_ms_ex_stalls, step, 0.02), "{sum:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_time_budget_that_runs_out_leaves_its_shapes_unmeasured_and_no_failed_request() {
    // Eight passes of at least 64 x 20 ms each against a 5 s budget: it runs out inside the first shape's timed passes
    // (a slower host only sooner), and the second shape gets none.
    let server = load_mock(Load { token_ms: 8.0, ..Default::default() }).await;
    let shapes = json!([shape("a@c1", 1, "prose", 64, 8), shape("b@c1", 1, "prose", 64, 8)]);
    let p = profile(measure_profile(shapes, json!({})));
    let ctx = Ctx::new(common::client(&server, 1.5), p, false, Some(server.state.mode.max_model_len));
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let opts =
        MeasureOptions { seed: "s".into(), block: 1, arm: "base".into(), failures: Some(tx), ..Default::default() };
    let run = run(&ctx, &opts).await.unwrap();
    // Unmeasured, never partial, even with a timed pass done: a time budget says nothing of the host.
    for m in &run.block().shapes {
        assert!(m.summary.is_none() && m.void.is_none() && m.unmeasured.is_some(), "{m:#?}");
        assert_eq!(m.void_kind, None);
    }
    drop(opts);
    assert!(rx.recv().await.is_none(), "a budget's timeout is no failed request");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn frames_that_are_not_steps_raise_a_flag() {
    let p = measure_profile(json!([shape("decode@c2", 2, "prose", 160, 2)]), json!({}));
    // Two engine steps per frame for every stream: the engine counts twice the outputs the step clock holds.
    let merged = load_mock(Load { token_ms: STEP_MS, slowdown: 0.0, merge: 2, ..Default::default() }).await;
    // Frames sent in pairs, a pair every two steps: the clock cannot tell a pair from one step's text split over two
    // frames, so half the frames have no step of their own.
    let bunched = load_mock(Load { token_ms: STEP_MS, slowdown: 0.0, bunch: 2, ..Default::default() }).await;
    // One stream holding back every tenth frame: nothing marks those steps, so its gaps of two steps are counted.
    let skipping =
        load_mock(Load { token_ms: STEP_MS, slowdown: 0.0, skip_every: Some(10), ..Default::default() }).await;
    let one = measure_profile(json!([shape("decode@c1", 1, "prose", 160, 2)]), json!({}));
    let (merged, bunched, skipping) = tokio::join!(
        measure(&merged, p.clone(), "s", 1, ChangeClass::Identical),
        measure(&bunched, p, "s", 1, ChangeClass::Identical),
        measure(&skipping, one, "s", 1, ChangeClass::Identical)
    );
    let m = only(&merged);
    assert_eq!(m.flags, [FLAG_MERGED], "{m:#?}");
    let k = m.counters.as_ref().unwrap();
    assert!(k.outputs.unwrap() > 1.9 * k.stream_steps as f64, "{k:?}");
    // Every pair reads as one step, so the engine also counts twice the steps the clock holds.
    let m = only(&bunched);
    assert_eq!(m.flags, [FLAG_BUNCHED, FLAG_MERGED], "{m:#?}");
    assert!(stats(m).iter().all(|s| s.bunched > 0.4), "{m:#?}");
    // The engine also counted the held-back steps the one stream's clock cannot see.
    let m = only(&skipping);
    assert_eq!(m.flags, [FLAG_MERGED, FLAG_SKIPPED], "{m:#?}");
    assert!(stats(m).iter().all(|s| s.double_gaps > 0.05 && s.missing_frames == 0.0), "{m:#?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn class_kernel_reuses_one_prompt_set_like_identical() {
    let server = load_mock(Load { token_ms: STEP_MS, slowdown: 0.0, ..Default::default() }).await;
    let p = measure_profile(json!([shape("decode@c2", 2, "prose", 64, 2)]), json!({}));
    let kernel = measure(&server, p.clone(), "s", 5, ChangeClass::Kernel).await;
    let identical = measure(&server, p, "s", 5, ChangeClass::Identical).await;
    // The same prompts in both classes (one set per block); the class is part of the workload hash.
    assert_eq!(only(&kernel).prompts_sha256, only(&identical).prompts_sha256);
    assert_ne!(kernel.receipt.workload, identical.receipt.workload);
    assert_eq!(kernel.block().class, ChangeClass::Kernel);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_transient_disturbance_is_retried_and_the_clean_attempt_is_kept() {
    // The first attempt's requests are buffered in pairs (frames bunch); the retry's frames arrive singly.
    // A stall every tenth engine step for the first 260 steps (attempt 1) is gone by the retry.
    let (bunched, stalled) = tokio::join!(
        load_mock(Load {
            token_ms: STEP_MS,
            slowdown: 0.0,
            bunch: 2,
            bunch_first_requests: Some(6),
            ..Default::default()
        }),
        load_mock(Load {
            token_ms: STEP_MS,
            slowdown: 0.0,
            stall_every: Some(10),
            stall_ms: 40.0,
            stall_until_tick: Some(260),
            ..Default::default()
        }),
    );
    let p = measure_profile(json!([shape("decode@c2", 2, "prose", 96, 2)]), json!({}));
    let (run_b, run_s) = tokio::join!(
        measure(&bunched, p.clone(), "s", 1, ChangeClass::Identical),
        measure(&stalled, p, "s", 2, ChangeClass::Identical),
    );
    let m = only(&run_b);
    assert!(m.retried && m.void.is_none(), "{m:#?}");
    assert!(!m.flags.iter().any(|f| f == FLAG_BUNCHED), "{m:#?}");
    // Only the kept attempt's frames reach the raw file: two passes of two streams.
    assert_eq!(run_b.raw.len(), 4);
    let t = sonde_llm::bench::measure::terminal(run_b.block());
    assert!(t.contains("retried once, the better attempt kept") && !t.contains("VOID"), "{t}");

    let m = only(&run_s);
    assert!(m.retried && m.void.is_none(), "{m:#?}");
    assert_eq!(m.summary.as_ref().unwrap().stalls, 0, "{m:#?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_disturbance_the_retry_does_not_fix_is_void_with_its_numbers_kept() {
    // Bunched frames persist across both attempts; a stall every tenth step forever stays past the margin on retry.
    let (bunched, stalled) = tokio::join!(
        load_mock(Load { token_ms: STEP_MS, slowdown: 0.0, bunch: 2, ..Default::default() }),
        load_mock(Load {
            token_ms: STEP_MS,
            slowdown: 0.0,
            stall_every: Some(10),
            stall_ms: 40.0,
            ..Default::default()
        }),
    );
    let p = measure_profile(json!([shape("decode@c2", 2, "prose", 96, 2)]), json!({}));
    let (run_b, run_s) = tokio::join!(
        measure(&bunched, p.clone(), "s", 1, ChangeClass::Identical),
        measure(&stalled, p, "s", 2, ChangeClass::Identical),
    );
    let m = only(&run_b);
    assert!(m.retried && m.summary.is_some(), "{m:#?}");
    assert!(m.void.as_deref().is_some_and(|w| w.contains("bunched_frames")), "{m:#?}");
    assert_eq!(m.void_kind, Some(VoidKind::BunchedFrames));
    let t = sonde_llm::bench::measure::terminal(run_b.block());
    assert!(t.contains("VOID:") && t.contains("bunched_frames"), "{t}");

    let m = only(&run_s);
    assert!(m.retried && m.void.as_deref().is_some_and(|w| w.contains("stall cost")), "{m:#?}");
    assert_eq!(m.void_kind, Some(VoidKind::StallCost));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stall_cost_the_guard_would_accept_is_not_retried_or_voided() {
    // 35 ms every 100th 10 ms step is ln(1035 / 1000) ≈ 3.4 % of decode time and a 45 ms gap (over 3× the median, so
    // a stall): past the profile's 1 % flatness margin, under the 4 % regression guard a verdict may later read the
    // block with. `measure` cannot see that flag, so it must not void the cell for a guard reader that would accept it.
    let server = load_mock(Load {
        token_ms: STEP_MS,
        slowdown: 0.0,
        stall_every: Some(100),
        stall_ms: 35.0,
        ..Default::default()
    })
    .await;
    let p = measure_profile(json!([shape("decode@c2", 2, "prose", 64, 2)]), json!({}));
    let run = measure(&server, p, "s", 5, ChangeClass::Identical).await;
    let m = only(&run);
    assert!(!m.retried && m.void.is_none(), "{m:#?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cache_that_keeps_whole_pages_is_not_an_eviction() {
    // A warmed prompt of about 300 tokens reports only its first 256-token page cached (under 90 %), as ExLlamaV3 does;
    // without a prefix cache every prompt is uncached, a real eviction.
    let load = Load { token_ms: STEP_MS, slowdown: 0.0, ..Default::default() };
    let paged = start(Mode { faults: vec!["cache_pages_256"], load: Some(load.clone()), ..Default::default() }).await;
    let cold = start(Mode { faults: vec!["no_prefix_cache"], load: Some(load), ..Default::default() }).await;
    let one = measure_profile(json!([shape("decode@c1", 1, "prose", 32, 2)]), json!({}));
    let (paged, cold) = tokio::join!(
        measure(&paged, one.clone(), "s", 1, ChangeClass::Identical),
        measure(&cold, one, "s", 1, ChangeClass::Identical)
    );
    let prompt = only(&paged).prompt_tokens_p50.unwrap();
    assert!((285.0..512.0).contains(&prompt), "{prompt}: one page cached must read under 90 %");
    let evicted =
        |r: &MeasureRun| r.receipt.notes.iter().filter(|n| n.contains("evicted")).cloned().collect::<Vec<_>>();
    assert!(evicted(&paged).is_empty(), "{:?}", paged.receipt.notes);
    // Every request missed: prefix caching off, a regime rather than an eviction, so neither retried nor void.
    let m = only(&cold);
    assert!(!m.retried && m.void.is_none() && m.summary.is_some(), "{m:#?}");
    let all = json!({"timed": 2, "missed": 2, "unreported": 0, "cache_off": true});
    assert_eq!(serde_json::to_value(m.prefix).unwrap(), all);
    let cold = evicted(&cold);
    assert_eq!(cold.len(), 1, "{cold:?}");
    assert!(cold[0].starts_with("decode@c1: 2 of 2 timed request(s) left over 10 % of the prompt and more than 256"));
    assert!(cold[0].contains("prefix cache off or every prompt evicted"), "{cold:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_prefix_miss_is_retried_and_voids_only_when_the_kept_attempt_still_misses() {
    // Requests past one token count from the warm-up's two: 2 and 3 are the first timed pass, 6 the retry's.
    let missing = |miss: Vec<usize>| {
        load_mock(Load { token_ms: STEP_MS, slowdown: 0.0, miss_requests: miss, ..Default::default() })
    };
    let p = measure_profile(json!([shape("decode@c2", 2, "prose", 64, 2)]), json!({}));
    let evicted = |r: &MeasureRun| r.receipt.notes.iter().filter(|n| n.contains("evicted")).count();
    let load = Load { token_ms: STEP_MS, slowdown: 0.0, ..Default::default() };
    let (s1, s2, s3, blind) = tokio::join!(
        missing(vec![2]),
        missing(vec![4, 8]),
        missing(vec![2, 6, 7, 8, 9]),
        start(Mode { faults: vec!["no_cached_tokens"], load: Some(load), ..Default::default() }),
    );
    let (r1, r2, r3, r4) = tokio::join!(
        measure(&s1, p.clone(), "s", 1, ChangeClass::Identical),
        measure(&s2, p.clone(), "s", 1, ChangeClass::Identical),
        measure(&s3, p.clone(), "s", 1, ChangeClass::Identical),
        measure(&blind, p, "s", 1, ChangeClass::Identical),
    );
    // The first timed pass misses once; the retry reads every prompt from the cache and is kept.
    let m = only(&r1);
    assert!(m.retried && m.void.is_none() && evicted(&r1) == 0, "{m:#?}");
    assert_eq!(serde_json::to_value(m.prefix).unwrap(), json!({"timed": 4, "missed": 0, "unreported": 0}));
    // A later pass misses in both attempts: void, with the kept attempt's count and its note.
    let m = only(&r2);
    assert!(m.retried && m.void.as_deref().is_some_and(|w| w.contains("prefix_miss (1 of 4")), "{m:#?}");
    assert_eq!(m.void_kind, Some(VoidKind::PrefixMiss));
    assert_eq!(m.prefix.map(|x| x.missed), Some(1));
    assert_eq!(evicted(&r2), 1, "{:?}", r2.receipt.notes);
    // The first attempt misses once and the retry reads no cached prefix at all: the two attempts disagree on the
    // regime, so neither is kept as the shape's.
    let m = only(&r3);
    let why = "prefix_miss (one attempt read no cached prefix and the other did";
    assert!(m.retried && m.void.as_deref().is_some_and(|w| w.starts_with(why)), "{m:#?}");
    assert_eq!(m.void_kind, Some(VoidKind::PrefixRegimeMismatch));
    // A server that reports no cached tokens still measures: nothing missed, every request unreported.
    let m = only(&r4);
    assert!(!m.retried && m.void.is_none() && m.summary.is_some(), "{m:#?}");
    assert_eq!(serde_json::to_value(m.prefix).unwrap(), json!({"timed": 4, "missed": 0, "unreported": 4}));
}

fn write_block(dir: &Path, receipt: &Value) {
    let path = block_path(dir, "base", 0);
    std::fs::write(path, serde_json::to_string_pretty(receipt).unwrap()).unwrap();
}

/// A block whose run id is its directory's name, so the next block there is comparable.
fn seed_block(dir: &Path, receipt: &Value) {
    let mut v = receipt.clone();
    v["measure"]["run"] = json!(dir.file_name().unwrap().to_str().unwrap());
    write_block(dir, &v);
}

/// `measure::build_unproven` for the build this test binary carries (the crate predicate is not public).
fn tool_build_unproven() -> bool {
    let build = sonde_llm::schema::TOOL_BUILD;
    build.ends_with("-dirty") || build.eq_ignore_ascii_case("unknown") || build.trim().is_empty()
}

fn run_opts(dir: &Path, seed: &str, class: ChangeClass) -> MeasureOptions {
    MeasureOptions {
        seed: seed.into(),
        block: 1,
        arm: "base".into(),
        class,
        run_dir: Some(dir.to_path_buf()),
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_directory_refuses_a_block_it_could_not_compare_and_notes_an_older_one() {
    let server = load_mock(Load { token_ms: STEP_MS, ..Default::default() }).await;
    let p = measure_profile(json!([shape("decode@c1", 1, "prose", 32, 2)]), json!({}));
    let ctx =
        Ctx::new(common::client(&server, 120.0), profile(p.clone()), false, Some(server.state.mode.max_model_len));
    let first_dir = tempfile::tempdir().unwrap();
    let opts0 = MeasureOptions {
        seed: "s".into(),
        block: 0,
        arm: "base".into(),
        class: ChangeClass::Identical,
        run_dir: Some(first_dir.path().to_path_buf()),
        ..Default::default()
    };
    let measured = run(&ctx, &opts0).await.unwrap();
    let run_id = first_dir.path().file_name().unwrap().to_str().unwrap();
    assert_eq!(measured.block().run.as_deref(), Some(run_id), "the directory names the run");
    let set = measured.receipt.prompt_set.as_ref().expect("a measure receipt carries its prompt set");
    assert_eq!((set.id.as_str(), set.count), ("builtin/v1", 16), "{set:?}");
    let good = serde_json::to_value(&measured.receipt).unwrap();

    // The next block of the same run is comparable; each mismatch is refused naming its field.
    let each = || {
        let dir = tempfile::tempdir().unwrap();
        seed_block(dir.path(), &good);
        (dir, profile(p.clone()))
    };
    let (d, prof) = each();
    let ok = precheck(&prof, &run_opts(d.path(), "s", ChangeClass::Identical)).unwrap();
    // Only an uncommitted test build adds the equality note; nothing else warns.
    let dirty = usize::from(tool_build_unproven());
    assert_eq!(ok.notes.iter().filter(|n| n.contains("not a committed revision")).count(), dirty, "{:?}", ok.notes);
    assert_eq!(ok.notes.len(), dirty, "{:?}", ok.notes);
    assert_eq!(ok.run.as_deref(), d.path().file_name().and_then(|n| n.to_str()));

    let cases: Vec<(&str, Value, MeasureOptions)> = vec![
        ("seed differs", p.clone(), run_opts(Path::new("unused"), "t", ChangeClass::Identical)),
        ("class differs", p.clone(), run_opts(Path::new("unused"), "s", ChangeClass::Numerics)),
        (
            "shapes_sha256 differs",
            {
                let mut q = p.clone();
                q["bench"]["shapes"][0]["context_tokens"] = json!(301);
                q
            },
            run_opts(Path::new("unused"), "s", ChangeClass::Identical),
        ),
        (
            "skip_steps differs",
            {
                let mut q = p.clone();
                q["bench"]["skip_steps"] = json!(8);
                q
            },
            run_opts(Path::new("unused"), "s", ChangeClass::Identical),
        ),
        (
            "verdict_sha256 differs",
            {
                let mut q = p.clone();
                q["bench"]["verdict"] = json!({"margin": 0.03});
                q
            },
            run_opts(Path::new("unused"), "s", ChangeClass::Identical),
        ),
        (
            "prompt-set digest differs",
            {
                let mut q = p.clone();
                q["bench"]["floor_categories"] = json!(["qa"]);
                q
            },
            run_opts(Path::new("unused"), "s", ChangeClass::Identical),
        ),
        (
            "request_sha256 differs",
            {
                let mut q = p.clone();
                q["bench"]["request"]["top_p"] = json!(0.9);
                q
            },
            run_opts(Path::new("unused"), "s", ChangeClass::Identical),
        ),
    ];
    for (field, q, mut opts) in cases {
        let dir = tempfile::tempdir().unwrap();
        seed_block(dir.path(), &good);
        opts.run_dir = Some(dir.path().to_path_buf());
        let e = precheck(&profile(q), &opts).unwrap_err().to_string();
        assert!(e.contains(field) && e.contains("base-b0.json"), "{field}: {e}");
    }

    // A --run that differs from the block's recorded run is refused before load; a block without one still passes.
    let (d, prof) = each();
    let mut other = run_opts(d.path(), "s", ChangeClass::Identical);
    other.run = Some("another-run".into());
    let e = precheck(&prof, &other).unwrap_err().to_string();
    assert!(e.contains("run differs") && e.contains("another-run"), "{e}");

    // A block of another tool build or prompt set, and a corrupt file, are refused.
    let mut bad = good.clone();
    bad["tool_build"] = json!("another-build");
    let dir = tempfile::tempdir().unwrap();
    seed_block(dir.path(), &bad);
    let e = precheck(&profile(p.clone()), &run_opts(dir.path(), "s", ChangeClass::Identical)).unwrap_err().to_string();
    assert!(e.contains("tool_build differs"), "{e}");
    let mut bad = good.clone();
    bad["prompt_set"]["sha256"] = json!("sha256:other");
    let dir = tempfile::tempdir().unwrap();
    seed_block(dir.path(), &bad);
    let e = precheck(&profile(p.clone()), &run_opts(dir.path(), "s", ChangeClass::Identical)).unwrap_err().to_string();
    assert!(e.contains("prompt-set digest differs"), "{e}");
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(block_path(dir.path(), "base", 0), "{ not json").unwrap();
    assert!(precheck(&profile(p.clone()), &run_opts(dir.path(), "s", ChangeClass::Identical)).is_err());

    // An older block's prompt digest is its workload component: a different one is refused before load.
    let mut old = good.clone();
    old.as_object_mut().unwrap().remove("prompt_set");
    old["measure"].as_object_mut().unwrap().remove("run");
    let mut components: serde_json::Map<String, Value> =
        serde_json::from_value(old["workload"]["components"].clone()).unwrap();
    components["prompts"]["sha256"] = json!("sha256:other");
    old["workload"] = serde_json::to_value(sonde_llm::bench::receipt::Workload::new(components)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    write_block(dir.path(), &old);
    let e = precheck(&profile(p.clone()), &run_opts(dir.path(), "s", ChangeClass::Identical)).unwrap_err().to_string();
    assert!(e.contains("prompt-set digest differs") && e.contains("sha256:other"), "{e}");

    // An older block that still carries the workload digest matches, and does not claim the prompt set unknown; the
    // missing build is noted, and an uncommitted test build adds its own equality note.
    let mut old = good.clone();
    old.as_object_mut().unwrap().remove("tool_build");
    old.as_object_mut().unwrap().remove("prompt_set");
    old["measure"].as_object_mut().unwrap().remove("run");
    let dir = tempfile::tempdir().unwrap();
    write_block(dir.path(), &old);
    let ok = precheck(&profile(p.clone()), &run_opts(dir.path(), "s", ChangeClass::Identical)).unwrap();
    assert!(ok.notes.iter().any(|n| n.contains("tool build is unknown")), "{:?}", ok.notes);
    assert!(!ok.notes.iter().any(|n| n.contains("prompt set is unknown")), "{:?}", ok.notes);
    assert_eq!(
        ok.notes.iter().filter(|n| n.contains("not a committed revision")).count(),
        usize::from(tool_build_unproven()),
        "{:?}",
        ok.notes
    );

    // Neither a prompt_set nor a workload prompt digest: the prompt set is unknown, with the tool build.
    let mut bare = good.clone();
    bare.as_object_mut().unwrap().remove("prompt_set");
    bare.as_object_mut().unwrap().remove("tool_build");
    bare.as_object_mut().unwrap().remove("workload");
    bare["measure"].as_object_mut().unwrap().remove("run");
    let dir = tempfile::tempdir().unwrap();
    write_block(dir.path(), &bare);
    let ok = precheck(&profile(p.clone()), &run_opts(dir.path(), "s", ChangeClass::Identical)).unwrap();
    assert!(ok.notes.iter().any(|n| n.contains("tool build is unknown")), "{:?}", ok.notes);
    assert!(ok.notes.iter().any(|n| n.contains("prompt set is unknown")), "{:?}", ok.notes);

    // Every *.json in the directory must carry the block name verdict reads, so a stray copy is refused before load.
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("base-b0 copy.json"), serde_json::to_string_pretty(&good).unwrap()).unwrap();
    let e = precheck(&profile(p.clone()), &run_opts(dir.path(), "s", ChangeClass::Identical)).unwrap_err().to_string();
    assert!(e.contains("not a run block named <arm>-b<N>.json"), "{e}");

    // The block being written is refused when it exists, unless --force replaces it.
    let dir = tempfile::tempdir().unwrap();
    seed_block(dir.path(), &good);
    let mut same = MeasureOptions {
        seed: "s".into(),
        block: 0,
        arm: "base".into(),
        class: ChangeClass::Identical,
        run_dir: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let e = precheck(&profile(p.clone()), &same).unwrap_err().to_string();
    assert!(e.contains("exists; pass --force"), "{e}");
    same.force = true;
    assert!(precheck(&profile(p.clone()), &same).is_ok());
}

async fn cli(args: Vec<String>) -> (i32, String, String) {
    tokio::task::spawn_blocking(move || {
        let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(&args).output().unwrap();
        (
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    })
    .await
    .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_cli_writes_a_run_block_and_refuses_an_incomparable_one_before_discovery() {
    let server = load_mock(Load { token_ms: STEP_MS, ..Default::default() }).await;
    let dir = tempfile::tempdir().unwrap();
    let profile_dir = tempfile::tempdir().unwrap();
    let profile_path = profile_dir.path().join("profile.json");
    let p = measure_profile(json!([shape("decode@c1", 1, "prose", 32, 2)]), json!({}));
    std::fs::write(&profile_path, serde_json::to_string(&p).unwrap()).unwrap();
    let args = |arm: &str, extra: &[&str]| {
        let mut a: Vec<String> = [
            "measure",
            "--base-url",
            server.base.as_str(),
            "--profile",
            profile_path.to_str().unwrap(),
            "--seed",
            "s",
            "--block",
            "0",
            "--arm",
            arm,
            "--class",
            "identical",
            "--run-dir",
            dir.path().to_str().unwrap(),
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        a.extend(extra.iter().map(|s| s.to_string()));
        a
    };
    let (code, out, err) = cli(args("base", &[])).await;
    assert_eq!(code, 0, "exit {code}\n{out}\n{err}");
    assert!(block_path(dir.path(), "base", 0).exists(), "{}", block_path(dir.path(), "base", 0).display());
    let saved: Value =
        serde_json::from_str(&std::fs::read_to_string(block_path(dir.path(), "base", 0)).unwrap()).unwrap();
    assert_eq!(saved["measure"]["run"], json!(dir.path().file_name().unwrap().to_str().unwrap()));

    // The same block again is refused before discovery, as is a block of another tool build.
    let requests = server.state.requests.lock().unwrap().len();
    assert!(requests > 0);
    let (code, _, err) = cli(args("base", &[])).await;
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("exists; pass --force"), "{err}");
    assert_eq!(server.state.requests.lock().unwrap().len(), requests, "no request for an overwrite refusal");

    let mut other = saved.clone();
    other["tool_build"] = json!("another-build");
    std::fs::write(block_path(dir.path(), "base", 0), serde_json::to_string_pretty(&other).unwrap()).unwrap();
    let (code, _, err) = cli(args("candidate", &[])).await;
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("tool_build differs") && err.contains("base-b0.json"), "{err}");
    assert_eq!(server.state.requests.lock().unwrap().len(), requests, "no request for a comparability refusal");

    // An arm label outside the variant alphabet never names a file.
    let (code, _, err) = cli(args("no good", &[])).await;
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("--arm"), "{err}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn inboot_pairs_interleaves_toggles_stamps_shared_boot_and_scrapes_telemetry() {
    use axum::{Router, routing::get};
    use std::sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    };

    let server = load_mock(Load { token_ms: STEP_MS, ..Default::default() }).await;
    // Start a tiny Prometheus /metrics server that advances step duration, spec decode, kv, and preemptions on each scrape.
    let scrapes = Arc::new(AtomicU64::new(0));
    let scrapes_clone = scrapes.clone();
    let metrics_app = Router::new().route(
        "/metrics",
        get(move || {
            let n = scrapes_clone.fetch_add(1, Ordering::SeqCst);
            async move {
                let steps = (n + 1) * 20;
                let dur_sum = (steps as f64) * 0.012; // 12.0 ms/step
                let acc = steps * 2;
                format!(
                    "# TYPE vllm:engine_step_duration_seconds histogram\n\
                     vllm:engine_step_duration_seconds_sum{{model_name=\"mock-model\"}} {dur_sum:.6}\n\
                     vllm:engine_step_duration_seconds_count{{model_name=\"mock-model\"}} {steps}\n\
                     vllm:spec_decode_num_accepted_tokens_total{{model_name=\"mock-model\"}} {acc}\n\
                     vllm:spec_decode_num_drafts_total{{model_name=\"mock-model\"}} {steps}\n\
                     vllm:kv_cache_usage_perc{{model_name=\"mock-model\"}} 0.35\n\
                     vllm:num_preemptions_total{{model_name=\"mock-model\"}} {n}\n\
                     process_start_time_seconds 1700000000\n"
                )
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let metrics_url = format!("http://{}/metrics", listener.local_addr().unwrap());
    tokio::spawn(async move {
        axum::serve(listener, metrics_app).await.unwrap();
    });

    let dir = tempfile::tempdir().unwrap();
    let profile_dir = tempfile::tempdir().unwrap();
    let profile_path = profile_dir.path().join("profile.json");
    let p = measure_profile(json!([shape("decode@c1", 1, "prose", 32, 2)]), json!({}));
    std::fs::write(&profile_path, serde_json::to_string(&p).unwrap()).unwrap();
    let toggle_log = profile_dir.path().join("toggle.log");
    let toggle_cmd =
        format!("printf '%s=%s@%s\\n' \"$SONDE_ARM\" \"$SONDE_VAL\" \"$SONDE_BLOCK\" >> {}", toggle_log.display());

    let args: Vec<String> = [
        "measure",
        "--base-url",
        server.base.as_str(),
        "--profile",
        profile_path.to_str().unwrap(),
        "--seed",
        "inboot-s1",
        "--class",
        "identical",
        "--inboot-pairs",
        "2",
        "--toggle-cmd",
        toggle_cmd.as_str(),
        "--off-val",
        "off",
        "--on-val",
        "on",
        "--metrics-url",
        metrics_url.as_str(),
        "--run-dir",
        dir.path().to_str().unwrap(),
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let (code, out, err) = cli(args).await;
    assert_eq!(code, 0, "exit {code}\n{out}\n{err}");
    assert!(out.contains("telemetry: step_ms=12.000"), "{out}");

    // 4 blocks written (2 pairs) with one shared boot_id, inboot: true, and delta telemetry.
    let mut boot_ids = std::collections::BTreeSet::new();
    for k in 0..2u32 {
        for arm in ["base", "candidate"] {
            let path = block_path(dir.path(), arm, k);
            assert!(path.exists(), "missing {}", path.display());
            let v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            let m = &v["measure"];
            assert_eq!(m["inboot"], json!(true));
            boot_ids.insert(m["boot"]["id"].as_str().unwrap().to_string());
            let t = &m["telemetry"];
            assert!((t["step_ms"].as_f64().unwrap() - 12.0).abs() < 1e-3, "{t}");
            assert!((t["accepted_per_step"].as_f64().unwrap() - 2.0).abs() < 1e-3, "{t}");
            assert_eq!(t["kv_cache_usage"], json!(0.35));
            assert!(t["preemptions"].as_f64().unwrap() >= 1.0, "{t}");
        }
    }
    assert_eq!(boot_ids.len(), 1, "all in-boot blocks must share one boot_id: {boot_ids:?}");
    let log = std::fs::read_to_string(&toggle_log).unwrap();
    let lines: Vec<&str> = log.lines().collect();
    assert_eq!(lines.len(), 4, "expected 4 toggle invocations: {log}");
    assert!(lines.iter().any(|l| l.starts_with("base=off@0")));
    assert!(lines.iter().any(|l| l.starts_with("candidate=on@0")));
    assert!(lines.iter().any(|l| l.starts_with("base=off@1")));
    assert!(lines.iter().any(|l| l.starts_with("candidate=on@1")));
}

fn prompt_hash(dir: &Path, arm: &str, block: u32) -> String {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(block_path(dir, arm, block)).unwrap()).unwrap();
    v["measure"]["shapes"][0]["prompts_sha256"].as_str().unwrap().to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn inboot_reuses_one_prefix_unless_opted_out_and_writes_status() {
    let server = load_mock(Load { token_ms: STEP_MS, ..Default::default() }).await;
    let root = tempfile::tempdir().unwrap();
    let profile_path = root.path().join("profile.json");
    let p = measure_profile(json!([shape("decode@c1", 1, "prose", 32, 2)]), json!({}));
    std::fs::write(&profile_path, serde_json::to_string(&p).unwrap()).unwrap();
    let run = |dir: &Path, status: &Path, extra: &[&str]| {
        let mut args: Vec<String> = [
            "measure",
            "--base-url",
            server.base.as_str(),
            "--profile",
            profile_path.to_str().unwrap(),
            "--seed",
            "reuse-s",
            "--class",
            "identical",
            "--inboot-pairs",
            "2",
            "--run-dir",
            dir.to_str().unwrap(),
            "--status-file",
            status.to_str().unwrap(),
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        args.extend(extra.iter().map(|s| s.to_string()));
        args
    };
    let reused = root.path().join("reused");
    let status = root.path().join("status.json");
    let (code, out, err) = cli(run(&reused, &status, &[])).await;
    assert_eq!(code, 0, "exit {code}\n{out}\n{err}");
    for arm in ["base", "candidate"] {
        assert!(block_path(&reused, arm, 0).exists() && block_path(&reused, arm, 1).exists());
        assert_eq!(prompt_hash(&reused, arm, 0), prompt_hash(&reused, arm, 1), "{arm}");
        let v: Value = serde_json::from_str(&std::fs::read_to_string(block_path(&reused, arm, 1)).unwrap()).unwrap();
        let notes = v["notes"].as_array().unwrap();
        assert!(notes.iter().any(|n| n.as_str().unwrap().contains("prompt prefix reused")), "{notes:?}");
    }
    let snap: Value = serde_json::from_str(&std::fs::read_to_string(&status).unwrap()).unwrap();
    assert_eq!(snap["phase"], json!("inboot"));
    assert_eq!(snap["completed"], json!(2));
    assert_eq!(snap["total"], json!(2));
    assert!(snap["elapsed_s"].as_f64().unwrap() >= 0.0);
    assert!(snap["current_shape"].as_str().unwrap().contains("decode@c1"));
    let names: Vec<_> = std::fs::read_dir(root.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains(".tmp"))
        .collect();
    assert!(names.is_empty(), "status temp files left behind: {names:?}");

    let fresh = root.path().join("fresh");
    let (code, out, err) = cli(run(&fresh, &root.path().join("status-fresh.json"), &["--no-reuse-prefix"])).await;
    assert_eq!(code, 0, "exit {code}\n{out}\n{err}");
    assert_ne!(prompt_hash(&fresh, "base", 0), prompt_hash(&fresh, "base", 1));
    assert_ne!(prompt_hash(&fresh, "candidate", 0), prompt_hash(&fresh, "candidate", 1));
    let v: Value = serde_json::from_str(&std::fs::read_to_string(block_path(&fresh, "base", 1)).unwrap()).unwrap();
    assert!(v["notes"].as_array().unwrap().iter().all(|n| !n.as_str().unwrap().contains("prompt prefix reused")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn toggle_matrix_interleaves_each_lever_with_one_base_measurement() {
    let server = load_mock(Load { token_ms: STEP_MS, ..Default::default() }).await;
    let dir = tempfile::tempdir().unwrap();
    let profile_path = dir.path().join("profile.json");
    let p = measure_profile(json!([shape("decode@c1", 1, "prose", 32, 2)]), json!({}));
    std::fs::write(&profile_path, serde_json::to_string(&p).unwrap()).unwrap();
    let toggle_log = dir.path().join("toggle.log");
    let toggle_cmd =
        format!("printf '%s=%s@%s\\n' \"$SONDE_ARM\" \"$SONDE_VAL\" \"$SONDE_BLOCK\" >> {}", toggle_log.display());
    let run_dir = dir.path().join("blocks");
    let args: Vec<String> = [
        "measure",
        "--base-url",
        server.base.as_str(),
        "--profile",
        profile_path.to_str().unwrap(),
        "--seed",
        "matrix-s",
        "--class",
        "identical",
        "--inboot-pairs",
        "1",
        "--toggle-cmd",
        toggle_cmd.as_str(),
        "--toggle-base",
        "0",
        "--toggle-matrix",
        "a=1,b=2",
        "--run-dir",
        run_dir.to_str().unwrap(),
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    let (code, out, err) = cli(args).await;
    assert_eq!(code, 0, "exit {code}\n{out}\n{err}");
    let mut boots = std::collections::BTreeSet::new();
    let mut hashes = Vec::new();
    for arm in ["base", "a", "b"] {
        let path = block_path(&run_dir, arm, 0);
        assert!(path.exists(), "missing {}", path.display());
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(v["measure"]["inboot"], json!(true));
        boots.insert(v["measure"]["boot"]["id"].as_str().unwrap().to_string());
        hashes.push(v["measure"]["shapes"][0]["prompts_sha256"].as_str().unwrap().to_string());
    }
    assert_eq!(boots.len(), 1);
    assert!(hashes.iter().all(|h| h == &hashes[0]), "{hashes:?}");
    assert!(!block_path(&run_dir, "candidate", 0).exists());
    let steps = sonde_llm::bench::measure::inboot_steps("matrix-s", 0, "base", &["a".into(), "b".into()]);
    let expect: Vec<String> = steps
        .iter()
        .map(|s| {
            let val = match s.arm.as_str() {
                "base" => "0",
                "a" => "1",
                "b" => "2",
                other => other,
            };
            format!("{}={val}@0", s.arm)
        })
        .collect();
    let got: Vec<String> = std::fs::read_to_string(&toggle_log).unwrap().lines().map(str::to_string).collect();
    assert_eq!(got, expect, "{got:?}");

    let bad: Vec<String> = [
        "measure",
        "--base-url",
        server.base.as_str(),
        "--profile",
        profile_path.to_str().unwrap(),
        "--seed",
        "matrix-s",
        "--class",
        "identical",
        "--inboot-pairs",
        "1",
        "--toggle-arm",
        "a=1",
        "--toggle-arm",
        "a=2",
        "--run-dir",
        dir.path().join("nope").to_str().unwrap(),
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    let (code, _, err) = cli(bad).await;
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("twice"), "{err}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_short_concurrent_overlap_warns_unless_the_floor_is_disabled() {
    let server = load_mock(Load { token_ms: STEP_MS, ..Default::default() }).await;
    let dir = tempfile::tempdir().unwrap();
    let profile_path = dir.path().join("profile.json");
    let p = measure_profile(json!([shape("decode@c2", 2, "prose", 64, 2)]), json!({}));
    std::fs::write(&profile_path, serde_json::to_string(&p).unwrap()).unwrap();
    let once = |out: &Path, extra: &[&str]| {
        let mut args: Vec<String> = [
            "measure",
            "--base-url",
            server.base.as_str(),
            "--profile",
            profile_path.to_str().unwrap(),
            "--seed",
            "overlap-s",
            "--block",
            "0",
            "--arm",
            "base",
            "--class",
            "identical",
            "--receipt-out",
            out.to_str().unwrap(),
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        args.extend(extra.iter().map(|s| s.to_string()));
        args
    };
    let warned = dir.path().join("warned.json");
    let (code, out, err) = cli(once(&warned, &[])).await;
    assert_eq!(code, 0, "exit {code}\n{out}\n{err}");
    assert!(err.contains("increase answer_tokens"), "{err}");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&warned).unwrap()).unwrap();
    let flags = &v["measure"]["shapes"][0]["flags"];
    assert!(flags.as_array().unwrap().iter().any(|f| f == "short_overlap"), "{flags}");
    assert!(v["notes"].as_array().unwrap().iter().any(|n| n.as_str().unwrap().contains("increase answer_tokens")));

    let quiet = dir.path().join("quiet.json");
    let (code, out, err) = cli(once(&quiet, &["--min-overlap-s", "0"])).await;
    assert_eq!(code, 0, "exit {code}\n{out}\n{err}");
    assert!(!err.contains("increase answer_tokens"), "{err}");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&quiet).unwrap()).unwrap();
    let flags = &v["measure"]["shapes"][0]["flags"];
    assert!(flags.as_array().unwrap().iter().all(|f| f != "short_overlap"), "{flags}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn warm_append_contention_measures_all_reps_and_gates_on_logprob_kl() {
    use axum::{
        Json, Router,
        response::IntoResponse,
        routing::{get, post},
    };
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };

    let corrupt = Arc::new(AtomicBool::new(false));
    let non_stream_calls = Arc::new(AtomicUsize::new(0));
    let timed_prompts: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_before_timed = Arc::new(AtomicBool::new(false));
    let corrupt_c = corrupt.clone();
    let calls_c = non_stream_calls.clone();
    let prompts_c = timed_prompts.clone();
    let seen_c = seen_before_timed.clone();

    let app = Router::new()
        .route(
            "/v1/models",
            get(|| async { Json(json!({"data": [{"id": "mock-model", "max_model_len": 8192}]})) }),
        )
        .route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let corrupt = corrupt_c.clone();
                let calls = calls_c.clone();
                let timed_prompts = prompts_c.clone();
                let seen_before = seen_c.clone();
                async move {
                    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
                    if !stream {
                        let want_lp = body.get("logprobs").and_then(Value::as_bool).unwrap_or(false);
                        let n = if want_lp { calls.fetch_add(1, Ordering::SeqCst) } else { 0 };
                        // First 4 logprob calls are timed contention passes (2 passes x 2 reps); last 4 are idle refs.
                        let is_ref = want_lp && n >= 4;
                        if want_lp && !is_ref {
                            let content = body["messages"][0]["content"].as_str().unwrap_or_default().to_string();
                            let mut seen = timed_prompts.lock().unwrap();
                            if seen.contains(&content) {
                                seen_before.store(true, Ordering::SeqCst);
                            }
                            seen.push(content);
                        }
                        let (tok, top) = if !want_lp {
                            ("ok", json!([]))
                        } else if is_ref {
                            ("a", json!([{"token": "a", "logprob": -0.70}, {"token": "b", "logprob": -0.7001}]))
                        } else if corrupt.load(Ordering::SeqCst) {
                            ("z", json!([{"token": "z", "logprob": -0.01}, {"token": "y", "logprob": -6.0}]))
                        } else {
                            // Exact tie flip: argmax changed "a" -> "b", but KL is ~0.0000 nats!
                            ("b", json!([{"token": "b", "logprob": -0.70}, {"token": "a", "logprob": -0.7001}]))
                        };
                        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
                        return Json(json!({
                            "choices": [{
                                "message": {"role": "assistant", "content": tok},
                                "finish_reason": "length",
                                "logprobs": {"content": [{"token": tok, "logprob": -0.70, "top_logprobs": top}]}
                            }],
                            "usage": {"prompt_tokens": 64, "completion_tokens": 1}
                        }))
                        .into_response();
                    }
                    // Streaming background decode or prefill: emit frames every 10ms.
                    let max_toks = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(32).min(200);
                    let mut frames = Vec::new();
                    for i in 1..=max_toks {
                        frames.push(format!(
                            "data: {}\n\n",
                            json!({
                                "choices": [{"delta": {"content": "w "}, "finish_reason": if i == max_toks { json!("length") } else { Value::Null }}],
                                "usage": {"prompt_tokens": 32, "completion_tokens": i}
                            })
                        ));
                    }
                    frames.push("data: [DONE]\n\n".to_string());
                    let stream = futures_util::stream::unfold(frames.into_iter(), |mut iter| async move {
                        let next = iter.next()?;
                        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                        Some((Ok::<_, std::convert::Infallible>(next), iter))
                    });
                    (
                        [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                        axum::body::Body::from_stream(stream),
                    )
                        .into_response()
                }
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let listener = axum::serve::ListenerExt::tap_io(listener, |s| {
        let _ = s.set_nodelay(true);
    });
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let profile_dir = tempfile::tempdir().unwrap();
    let profile_path = profile_dir.path().join("profile.json");
    let shape_cfg = json!({
        "id": "warm-append@c2",
        "kind": "warm_append_contention",
        "concurrency": 2,
        "context_tokens": 32,
        "content": "prose",
        "answer_tokens": 32,
        "passes": 2,
        "append_tokens": 16,
        "append_reps": 2,
        "max_kl": 0.05,
        "top_logprobs": 2
    });
    let p = measure_profile(json!([shape_cfg]), json!({}));
    std::fs::write(&profile_path, serde_json::to_string(&p).unwrap()).unwrap();

    // 1. Tie-flip case: passes KL tolerance across all 4 reps (2 passes x 2 reps).
    let out1 = profile_dir.path().join("ok.json");
    let args1: Vec<String> = [
        "measure",
        "--base-url",
        base.as_str(),
        "--profile",
        profile_path.to_str().unwrap(),
        "--seed",
        "ct1",
        "--block",
        "0",
        "--arm",
        "base",
        "--class",
        "identical",
        "--receipt-out",
        out1.to_str().unwrap(),
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let (code, stdout, stderr) = cli(args1).await;
    assert_eq!(code, 0, "tie flip should pass KL gate: {stdout}\n{stderr}");
    assert!(stdout.contains("contention (4 reps)"), "{stdout}");
    let r1: Value = serde_json::from_str(&std::fs::read_to_string(&out1).unwrap()).unwrap();
    let ct = &r1["measure"]["shapes"][0]["contention"];
    assert_eq!(ct["reps"], json!(4));
    assert_eq!(ct["kl_checked"], json!(4));
    assert_eq!(ct["kl_ok"], json!(true));
    assert!(ct["max_kl"].as_f64().unwrap() < 0.001, "{ct}");
    assert!(ct["append_ttft_s_p50"].as_f64().unwrap() > 0.0, "{ct}");
    assert!(ct["bg_decode_pace_p50"].as_f64().unwrap() > 0.0, "{ct}");
    assert!(!seen_before_timed.load(Ordering::SeqCst), "every timed warm-append suffix must be unique and uncached");
    assert_eq!(timed_prompts.lock().unwrap().len(), 4);

    // 2. Corrupted logprobs case: fails KL gate and marks shape void (kl_breach).
    non_stream_calls.store(0, Ordering::SeqCst);
    timed_prompts.lock().unwrap().clear();
    corrupt.store(true, Ordering::SeqCst);
    let out2 = profile_dir.path().join("bad.json");
    let args2: Vec<String> = [
        "measure",
        "--base-url",
        base.as_str(),
        "--profile",
        profile_path.to_str().unwrap(),
        "--seed",
        "ct1",
        "--block",
        "0",
        "--arm",
        "candidate",
        "--class",
        "identical",
        "--receipt-out",
        out2.to_str().unwrap(),
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let (code, stdout, stderr) = cli(args2).await;
    assert_eq!(code, 1, "corrupted logprobs must fail measure: {stdout}\n{stderr}");
    let r2: Value = serde_json::from_str(&std::fs::read_to_string(&out2).unwrap()).unwrap();
    let sh2 = &r2["measure"]["shapes"][0];
    assert_eq!(sh2["contention"]["kl_ok"], json!(false));
    assert!(sh2["void"].as_str().unwrap_or("").starts_with("kl_breach"), "{sh2}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn screen_selects_top_cells_runs_inboot_and_scores_with_kl_canary() {
    let server = load_mock(Load { token_ms: STEP_MS, ..Default::default() }).await;
    let dir = tempfile::tempdir().unwrap();
    let profile_path = dir.path().join("profile.json");
    let p = measure_profile(
        json!([
            shape("small@c1", 1, "prose", 32, 2),
            shape("mid@c1", 1, "prose", 32, 2),
            shape("big@c1", 1, "prose", 32, 2)
        ]),
        json!({}),
    );
    std::fs::write(&profile_path, serde_json::to_string(&p).unwrap()).unwrap();
    let workload_path = dir.path().join("workload.json");
    let wl = json!({
        "schema": "sonde-llm/workload/v1",
        "name": "screen-test",
        "objective": "improvement",
        "min_coverage": 0.5,
        "weights": {"small@c1": 50.0, "mid@c1": 200.0, "big@c1": 800.0}
    });
    std::fs::write(&workload_path, serde_json::to_string(&wl).unwrap()).unwrap();
    let toggle_file = dir.path().join("flag");
    let run_dir = dir.path().join("blocks");
    let json_out = dir.path().join("screen.json");

    let args: Vec<String> = [
        "screen",
        "--base-url",
        server.base.as_str(),
        "--profile",
        profile_path.to_str().unwrap(),
        "--workload-profile",
        workload_path.to_str().unwrap(),
        "--top-cells",
        "2",
        "--inboot-pairs",
        "2",
        "--toggle-file",
        toggle_file.to_str().unwrap(),
        "--metric",
        "step-ms",
        "--run-dir",
        run_dir.to_str().unwrap(),
        "--json-out",
        json_out.to_str().unwrap(),
        "--status-file",
        dir.path().join("screen-status.json").to_str().unwrap(),
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let (code, stdout, stderr) = cli(args).await;
    // On an identical mock server, screen decides ESCALATE (3) or KEEP/KILL (0/1), never config error (2).
    assert!(matches!(code, 0 | 1 | 3), "unexpected exit {code}\n{stdout}\n{stderr}");
    assert!(stdout.contains("workload time"), "{stdout}");
    assert!(stdout.contains("KL canary: skipped"), "{stdout}");
    let rep: Value = serde_json::from_str(&std::fs::read_to_string(&json_out).unwrap()).unwrap();
    assert_eq!(rep["schema"], json!("sonde-llm/screen/v1"));
    assert_eq!(rep["pairs"], json!(2));
    // Only the top 2 highest-weight cells (big@c1 and mid@c1) were run, never small@c1.
    let cell_ids: Vec<&str> = rep["cells"].as_array().unwrap().iter().map(|c| c["id"].as_str().unwrap()).collect();
    assert_eq!(cell_ids, vec!["big@c1", "mid@c1"]);
    assert!(toggle_file.exists());
    let status: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.path().join("screen-status.json")).unwrap()).unwrap();
    assert_eq!(status["phase"], json!("screen"));
    assert_eq!(status["completed"], json!(2));
    assert_eq!(status["total"], json!(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn profile_reduce_cli_and_measure_profile_hook_compose_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let trace_path = dir.path().join("trace.json");
    let trace = json!({
        "traceEvents": [
            {"name": "ProfilerStep#1", "cat": "user_annotation", "ph": "X", "ts": 0, "dur": 10000},
            {"name": "fused_moe_kernel_fp8", "cat": "kernel", "ph": "X", "ts": 100, "dur": 6000},
            {"name": "ncclDevKernel_AllReduce_Sum_bf16", "cat": "kernel", "ph": "X", "ts": 6200, "dur": 2500},
            {"name": "flash_fwd_splitkv_kernel", "cat": "kernel", "ph": "X", "ts": 8800, "dur": 1500}
        ]
    });
    std::fs::write(&trace_path, serde_json::to_vec(&trace).unwrap()).unwrap();

    // 1. Offline CLI: `sonde-llm profile reduce trace.json --json-out out.json`
    let json_out = dir.path().join("reduced.json");
    let (code, stdout, stderr) = cli(vec![
        "profile".into(),
        "reduce".into(),
        trace_path.to_str().unwrap().into(),
        "--json-out".into(),
        json_out.to_str().unwrap().into(),
    ])
    .await;
    assert_eq!(code, 0, "{stdout}\n{stderr}");
    assert!(stdout.contains("| MoE |") && stdout.contains("fused_moe_kernel_fp8"), "{stdout}");
    let reduced: Value = serde_json::from_str(&std::fs::read_to_string(&json_out).unwrap()).unwrap();
    assert_eq!(reduced["schema"], json!("sonde-llm/profile-reduce/v1"));
    assert_eq!(reduced["step_ms"], json!(10.0));
    assert_eq!(reduced["buckets"]["MoE"], json!(6.0));

    // 2. End-to-end `measure --profile-hook` invoking `sonde-llm profile reduce` on SONDE_PHASE=after.
    let server = load_mock(Load { token_ms: STEP_MS, ..Default::default() }).await;
    let profile_path = dir.path().join("profile.json");
    let p = measure_profile(json!([shape("decode@c1", 1, "prose", 32, 2)]), json!({}));
    std::fs::write(&profile_path, serde_json::to_string(&p).unwrap()).unwrap();
    let hook_log = dir.path().join("hook.log");
    let receipt_out = dir.path().join("block.json");
    let bin = env!("CARGO_BIN_EXE_sonde-llm");
    let hook_cmd = format!(
        "printf '%s:%s:%s:%s\\n' \"$SONDE_PHASE\" \"$SONDE_SHAPE\" \"$SONDE_ARM\" \"$SONDE_BLOCK\" >> {}; \
         if [ \"$SONDE_PHASE\" = after ]; then {} profile reduce {} --json-out \"$SONDE_OUT_DIR/profile-summary.json\" >/dev/null; fi",
        hook_log.display(),
        bin,
        trace_path.display()
    );
    let (code, stdout, stderr) = cli(vec![
        "measure".into(),
        "--base-url".into(),
        server.base.clone(),
        "--profile".into(),
        profile_path.to_str().unwrap().into(),
        "--seed".into(),
        "ph1".into(),
        "--block".into(),
        "0".into(),
        "--arm".into(),
        "base".into(),
        "--class".into(),
        "identical".into(),
        "--profile-hook".into(),
        hook_cmd,
        "--receipt-out".into(),
        receipt_out.to_str().unwrap().into(),
    ])
    .await;
    assert_eq!(code, 0, "{stdout}\n{stderr}");
    assert!(stdout.contains("decode@c1: profile: step_ms=10.000"), "{stdout}");
    let log = std::fs::read_to_string(&hook_log).unwrap();
    let lines: Vec<&str> = log.lines().collect();
    assert_eq!(lines, vec!["before:decode@c1:base:0", "after:decode@c1:base:0"]);
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&receipt_out).unwrap()).unwrap();
    let prof = &saved["measure"]["shapes"][0]["profile"];
    assert_eq!(prof["step_ms"], json!(10.0));
    assert_eq!(prof["buckets"]["MoE"], json!(6.0));
    assert_eq!(prof["top_kernels"][0]["name"], json!("fused_moe_kernel_fp8"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn screen_kl_canary_fails_fast_before_running_speed_pairs() {
    let ref_srv = start(Mode::default()).await;
    let cand_srv = start(Mode { faults: vec!["kl_shift"], ..Default::default() }).await;
    let dir = tempfile::tempdir().unwrap();
    let kl_ref = dir.path().join("ref.json");
    let (code, stdout, stderr) = cli(vec![
        "kl".into(),
        "record".into(),
        "--base-url".into(),
        ref_srv.base.clone(),
        "--top-logprobs".into(),
        "8".into(),
        "--out".into(),
        kl_ref.to_str().unwrap().into(),
    ])
    .await;
    assert_eq!(code, 0, "{stdout}\n{stderr}");

    let profile_path = dir.path().join("profile.json");
    let p = json!({
        "model": MODEL,
        "bench": {
            "dataset": concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/bench/prompts.jsonl"),
            "continuous_usage": true,
            "skip_steps": 1,
            "request": {"ignore_eos": true},
            "shapes": [
                {"id": "big@c1", "concurrency": 1, "context_tokens": 32, "content": "prose", "answer_tokens": 8, "passes": 2}
            ]
        }
    });
    std::fs::write(&profile_path, serde_json::to_string(&p).unwrap()).unwrap();
    let workload_path = dir.path().join("workload.json");
    let wl = json!({
        "schema": "sonde-llm/workload/v1",
        "name": "kl-failfast",
        "objective": "improvement",
        "min_coverage": 0.5,
        "weights": {"big@c1": 800.0}
    });
    std::fs::write(&workload_path, serde_json::to_string(&wl).unwrap()).unwrap();
    let toggle_file = dir.path().join("flag");
    let run_dir = dir.path().join("blocks");
    let json_out = dir.path().join("screen.json");

    let (code, stdout, stderr) = cli(vec![
        "screen".into(),
        "--base-url".into(),
        cand_srv.base.clone(),
        "--profile".into(),
        profile_path.to_str().unwrap().into(),
        "--workload-profile".into(),
        workload_path.to_str().unwrap().into(),
        "--top-cells".into(),
        "1".into(),
        "--inboot-pairs".into(),
        "4".into(),
        "--toggle-file".into(),
        toggle_file.to_str().unwrap().into(),
        "--kl-canary".into(),
        "8".into(),
        "--kl-ref".into(),
        kl_ref.to_str().unwrap().into(),
        "--max-kl".into(),
        "0.001".into(),
        "--run-dir".into(),
        run_dir.to_str().unwrap().into(),
        "--json-out".into(),
        json_out.to_str().unwrap().into(),
    ])
    .await;
    assert_eq!(code, 1, "expected KILL (1), got {code}\n{stdout}\n{stderr}");
    assert!(stdout.contains("KL_FAIL:"), "{stdout}");
    assert!(stdout.contains("0 of 4 pair(s) (4 unrun, stopped early)"), "{stdout}");
    let rep: Value = serde_json::from_str(&std::fs::read_to_string(&json_out).unwrap()).unwrap();
    assert_eq!(rep["decision"], json!("KILL"));
    assert_eq!(rep["pairs"], json!(0));
    assert_eq!(rep["planned_pairs"], json!(4));
    assert_eq!(rep["canary"]["passed"], json!(false));
    assert!(!run_dir.exists(), "speed pairs must not run when KL canary fails");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn screen_stops_early_on_decisive_regression() {
    use axum::{Router, body::Body, extract::Request, routing::any};
    let fast = start(Mode { faults: vec!["no_metrics"], token_delay_ms: 20, ..Default::default() }).await;
    let slow = start(Mode { faults: vec!["no_metrics"], token_delay_ms: 60, ..Default::default() }).await;
    let dir = tempfile::tempdir().unwrap();
    let toggle_file = dir.path().join("flag");
    std::fs::write(&toggle_file, "0").unwrap();

    let (fast_url, slow_url, toggle_for_srv) = (fast.base.clone(), slow.base.clone(), toggle_file.clone());
    let client = sonde_llm::http::http_client().unwrap();
    let app = Router::new().route(
        "/{*path}",
        any(move |req: Request| {
            let (fast_url, slow_url, toggle, client) =
                (fast_url.clone(), slow_url.clone(), toggle_for_srv.clone(), client.clone());
            async move {
                let on = std::fs::read_to_string(&toggle).is_ok_and(|s| s.trim() == "1");
                let upstream_base = if on { &slow_url } else { &fast_url };
                let pq = req.uri().path_and_query().map(|x| x.as_str()).unwrap_or("/");
                let url = format!("{}{}", upstream_base.trim_end_matches("/v1"), pq);
                let method = req.method().clone();
                let headers = req.headers().clone();
                let bytes = axum::body::to_bytes(req.into_body(), 4 * 1024 * 1024).await.unwrap();
                let mut builder = client.request(method, &url);
                for (k, v) in &headers {
                    if k != axum::http::header::HOST && k != axum::http::header::CONTENT_LENGTH {
                        builder = builder.header(k, v);
                    }
                }
                let resp = builder.body(bytes).send().await.unwrap();
                let status = resp.status();
                let resp_headers = resp.headers().clone();
                let stream = resp.bytes_stream();
                let mut out = axum::http::Response::builder().status(status);
                for (k, v) in &resp_headers {
                    if k != axum::http::header::TRANSFER_ENCODING && k != axum::http::header::CONTENT_LENGTH {
                        out = out.header(k, v);
                    }
                }
                out.body(Body::from_stream(stream)).unwrap()
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let listener = axum::serve::ListenerExt::tap_io(listener, |s| {
        let _ = s.set_nodelay(true);
    });
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let proxy_base = format!("http://{addr}/v1");

    let profile_path = dir.path().join("profile.json");
    let p = json!({
        "model": MODEL,
        "bench": {
            "dataset": concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/bench/prompts.jsonl"),
            "continuous_usage": true,
            "skip_steps": 1,
            "request": {"ignore_eos": true},
            "shapes": [
                {"id": "big@c1", "concurrency": 1, "context_tokens": 32, "content": "prose", "answer_tokens": 24, "passes": 2}
            ]
        }
    });
    std::fs::write(&profile_path, serde_json::to_string(&p).unwrap()).unwrap();
    let workload_path = dir.path().join("workload.json");
    let wl = json!({
        "schema": "sonde-llm/workload/v1",
        "name": "early-stop",
        "objective": "improvement",
        "min_coverage": 0.5,
        "weights": {"big@c1": 800.0}
    });
    std::fs::write(&workload_path, serde_json::to_string(&wl).unwrap()).unwrap();
    let run_dir = dir.path().join("blocks");
    let json_out = dir.path().join("screen.json");

    let (code, stdout, stderr) = cli(vec![
        "screen".into(),
        "--base-url".into(),
        proxy_base,
        "--profile".into(),
        profile_path.to_str().unwrap().into(),
        "--workload-profile".into(),
        workload_path.to_str().unwrap().into(),
        "--top-cells".into(),
        "1".into(),
        "--inboot-pairs".into(),
        "4".into(),
        "--toggle-file".into(),
        toggle_file.to_str().unwrap().into(),
        "--metric".into(),
        "step-ms".into(),
        "--run-dir".into(),
        run_dir.to_str().unwrap().into(),
        "--json-out".into(),
        json_out.to_str().unwrap().into(),
    ])
    .await;
    assert_eq!(code, 1, "expected KILL (1) on decisive regression, got {code}\n{stdout}\n{stderr}");
    assert!(stdout.contains("2 of 4 pair(s) (2 unrun, stopped early)"), "stdout:\n{stdout}\nstderr:\n{stderr}");
    let rep: Value = serde_json::from_str(&std::fs::read_to_string(&json_out).unwrap()).unwrap();
    assert_eq!(rep["decision"], json!("KILL"));
    assert_eq!(rep["pairs"], json!(2));
    assert_eq!(rep["planned_pairs"], json!(4));
    let files: Vec<String> =
        std::fs::read_dir(&run_dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    assert!(!run_dir.join("base-b2.json").exists(), "pair 2 must not run after early stop; files={files:?}\n{stdout}");
    assert!(!run_dir.join("candidate-b2.json").exists(), "pair 2 must not run after early stop; files={files:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pre_and_post_shape_hooks_receive_env_vars_and_fail_cleanly_on_pre_error() {
    let server = load_mock(Load { token_ms: 4.0, ..Default::default() }).await;
    let dir = tempfile::tempdir().unwrap();
    let profile_path = dir.path().join("profile.json");
    let p =
        measure_profile(json!([shape("alpha@c1", 1, "prose", 32, 2), shape("beta@c2", 2, "code", 32, 2)]), json!({}));
    std::fs::write(&profile_path, serde_json::to_string(&p).unwrap()).unwrap();
    let run_dir = dir.path().join("blocks");
    let hook_log = dir.path().join("hooks.log");
    let hook_cmd = format!(
        "printf '%s|%s|%s|%s|%s|%s\\n' \"$SONDE_PHASE\" \"$SONDE_SHAPE_ID\" \"$SONDE_CONCURRENCY\" \"$SONDE_CONTEXT_TOKENS\" \"$SONDE_ARM\" \"$SONDE_BLOCK\" >> '{}'",
        hook_log.display()
    );

    let (code, stdout, stderr) = cli(vec![
        "measure".into(),
        "--base-url".into(),
        server.base.clone(),
        "--profile".into(),
        profile_path.to_str().unwrap().into(),
        "--seed".into(),
        "s".into(),
        "--block".into(),
        "0".into(),
        "--arm".into(),
        "base".into(),
        "--class".into(),
        "identical".into(),
        "--run-dir".into(),
        run_dir.to_str().unwrap().into(),
        "--pre-shape-cmd".into(),
        hook_cmd.clone(),
        "--post-shape-cmd".into(),
        hook_cmd,
    ])
    .await;
    assert_eq!(code, 0, "exit {code}\n{stdout}\n{stderr}");
    let logged = std::fs::read_to_string(&hook_log).unwrap();
    let lines: Vec<&str> = logged.lines().collect();
    assert_eq!(
        lines,
        vec![
            "pre|alpha@c1|1|300|base|0",
            "post|alpha@c1|1|300|base|0",
            "pre|beta@c2|2|300|base|0",
            "post|beta@c2|2|300|base|0",
        ]
    );

    // Non-zero --pre-shape-cmd fails cleanly and names the shape and stderr tail.
    let (code, _, err) = cli(vec![
        "measure".into(),
        "--base-url".into(),
        server.base.clone(),
        "--profile".into(),
        profile_path.to_str().unwrap().into(),
        "--seed".into(),
        "s".into(),
        "--block".into(),
        "1".into(),
        "--arm".into(),
        "base".into(),
        "--class".into(),
        "identical".into(),
        "--run-dir".into(),
        run_dir.to_str().unwrap().into(),
        "--pre-shape-cmd".into(),
        "echo 'switch rejected' >&2; exit 7".into(),
    ])
    .await;
    assert_ne!(code, 0);
    assert!(err.contains("alpha@c1") && err.contains("switch rejected"), "err={err}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn post_shape_cmd_still_runs_when_shape_fails() {
    let server =
        start(Mode { load: Some(Load { token_ms: 2.0, ..Default::default() }), ..Mode::with(&["flaky"]) }).await;
    let dir = tempfile::tempdir().unwrap();
    let profile_path = dir.path().join("profile.json");
    let p = measure_profile(json!([shape("decode@c2", 2, "prose", 160, 4)]), json!({}));
    std::fs::write(&profile_path, serde_json::to_string(&p).unwrap()).unwrap();
    let run_dir = dir.path().join("blocks");
    let hook_log = dir.path().join("post.log");
    let post_cmd = format!("printf '%s|%s\\n' \"$SONDE_PHASE\" \"$SONDE_SHAPE_ID\" >> '{}'", hook_log.display());

    let (code, stdout, stderr) = cli(vec![
        "measure".into(),
        "--base-url".into(),
        server.base.clone(),
        "--profile".into(),
        profile_path.to_str().unwrap().into(),
        "--seed".into(),
        "s".into(),
        "--block".into(),
        "0".into(),
        "--arm".into(),
        "base".into(),
        "--class".into(),
        "identical".into(),
        "--run-dir".into(),
        run_dir.to_str().unwrap().into(),
        "--post-shape-cmd".into(),
        post_cmd,
    ])
    .await;
    // Shape failed so measure exits 1, but post-shape-cmd must still have run.
    assert_eq!(code, 1, "expected incomplete block exit 1\n{stdout}\n{stderr}");
    let logged = std::fs::read_to_string(&hook_log).unwrap();
    assert_eq!(logged.trim(), "post|decode@c2");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn profile_trace_dir_auto_reduces_synthetic_traces_with_preset() {
    let server = load_mock(Load { token_ms: 6.0, ..Default::default() }).await;
    let dir = tempfile::tempdir().unwrap();
    let profile_path = dir.path().join("profile.json");
    let p = measure_profile(json!([shape("decode@c1", 1, "prose", 32, 2)]), json!({}));
    std::fs::write(&profile_path, serde_json::to_string(&p).unwrap()).unwrap();
    let run_dir = dir.path().join("blocks");
    let trace_dir = dir.path().join("traces");
    std::fs::create_dir_all(&trace_dir).unwrap();
    let trace = json!({
        "traceEvents": [
            {"name": "ProfilerStep#1", "cat": "user_annotation", "ph": "X", "ts": 0, "dur": 10000},
            {"name": "marlin_gemm_bf16", "cat": "kernel", "ph": "X", "ts": 100, "dur": 4000},
            {"name": "ncclDevKernel_AllReduce_Sum_bf16", "cat": "kernel", "ph": "X", "ts": 4200, "dur": 2000},
            {"name": "flash_fwd_splitkv_kernel", "cat": "kernel", "ph": "X", "ts": 6300, "dur": 1500}
        ]
    });
    std::fs::write(trace_dir.join("step1.json"), serde_json::to_vec(&trace).unwrap()).unwrap();
    let reduce_out = dir.path().join("profile-reduce.json");

    let (code, stdout, stderr) = cli(vec![
        "measure".into(),
        "--base-url".into(),
        server.base.clone(),
        "--profile".into(),
        profile_path.to_str().unwrap().into(),
        "--seed".into(),
        "s".into(),
        "--block".into(),
        "0".into(),
        "--arm".into(),
        "base".into(),
        "--class".into(),
        "identical".into(),
        "--run-dir".into(),
        run_dir.to_str().unwrap().into(),
        "--profile-hook".into(),
        "true".into(),
        "--profile-trace-dir".into(),
        trace_dir.to_str().unwrap().into(),
        "--profile-reduce-preset".into(),
        "moe-sm80".into(),
        "--profile-reduce-out".into(),
        reduce_out.to_str().unwrap().into(),
    ])
    .await;
    assert_eq!(code, 0, "exit {code}\n{stdout}\n{stderr}");
    assert!(stdout.contains("### GPU Profile") && stdout.contains("moe_gemm"), "stdout:\n{stdout}");
    let rep: Value = serde_json::from_str(&std::fs::read_to_string(&reduce_out).unwrap()).unwrap();
    assert_eq!(rep["schema"], json!("sonde-llm/profile-reduce/v1"));
    assert_eq!(rep["traces"], json!(1));
    assert_eq!(rep["buckets"]["moe_gemm"], json!(4.0));
    assert_eq!(rep["buckets"]["allreduce_comm"], json!(2.0));
    assert_eq!(rep["buckets"]["attention"], json!(1.5));
}
