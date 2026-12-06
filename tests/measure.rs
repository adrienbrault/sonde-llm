//! `measure` against the mock's load model, whose streams step on one shared engine clock: a block recovers the step
//! time and acceptance the mock was given, with skipped frames and staggered starts; sends the same requests for the
//! same seed and block on any server, every prompt set prefilled before the warm-up, and nothing shared across blocks;
//! leaves a shape it could not measure without numbers; counts and excludes stalls; and flags frames that are not
//! steps. The estimator's precision on exact frame times is `pass`'s unit tests' job; here real timers on a possibly
//! busy host carry it end to end.

mod common;

use common::{Load, MODEL, Mock, Mode, profile, start};
use serde_json::{Value, json};
use sonde_llm::bench::measure::{MeasureOptions, MeasureRun, run};
use sonde_llm::bench::receipt::{ChangeClass, FLAG_BUNCHED, FLAG_MERGED, FLAG_SKIPPED, MeasuredShape, PassStats};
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

fn near(got: f64, want: f64, tolerance: f64) -> bool {
    (got / want - 1.0).abs() <= tolerance
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn known_step_time_and_acceptance_are_recovered_with_skipped_frames_and_staggered_starts() {
    // 10 ms steps whatever the batch, ±5 % jitter, 1, 2 then 3 tokens per step from an offset set by the prompt; every
    // stream holds back one frame in nine (at its own phase) and starts up to three steps late. Pooled frame gaps
    // would read 10 × 9 / 8 = 11.25 ms.
    let load = Load {
        token_ms: STEP_MS,
        slowdown: 0.0,
        jitter: 0.05,
        accept: vec![1, 2, 3],
        skip_every: Some(9),
        stagger: 3,
        ..Default::default()
    };
    let server = load_mock(load).await;
    let p = measure_profile(json!([shape("decode@c4", 4, "prose", 360, 2)]), json!({}));
    let run = measure(&server, p, "seed-1", 1, ChangeClass::Identical).await;
    let m = only(&run);
    assert!(m.unmeasured.is_none() && m.flags.is_empty(), "{m:#?}");
    for s in stats(m) {
        assert!(near(s.step_ms, STEP_MS, 0.01) && near(s.tokens_per_step, 2.0, 0.01), "{s:?}");
        assert!((s.missing_frames - 1.0 / 9.0).abs() < 0.02, "{s:?}");
        assert!(s.tokens_per_step_exact && s.decode_in_window, "{s:?}");
        // Two tokens per 10 ms step inside the window, per stream and summed over four.
        assert!(near(s.decode_tok_s_p50, 200.0, 0.02), "{s:?}");
        assert!(near(s.decode_aggregate_tok_s.unwrap(), 800.0, 0.02), "{s:?}");
        assert_eq!(s.gen_tokens, 4 * 360, "{s:?}");
    }
    let sum = m.summary.as_ref().unwrap();
    assert!(near(sum.step_ms, STEP_MS, 0.01) && near(sum.tokens_per_step, 2.0, 0.01), "{sum:?}");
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
    let p = measure_profile(json!([shape("decode@c4", 4, "prose", 360, 2)]), json!({"continuous_usage": false}));
    let run = measure(&server, p, "seed-1", 2, ChangeClass::Identical).await;
    for s in stats(only(&run)) {
        assert!(near(s.tokens_per_step, 2.0, 0.01) && !s.tokens_per_step_exact, "{s:?}");
        assert!(!s.decode_in_window && s.tail_share > 0.05 && near(s.decode_tok_s_p50, 200.0, 0.03), "{s:?}");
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
    let fast = load_mock(Load { token_ms: STEP_MS, slowdown: 0.0, ..Default::default() }).await;
    // Another instance, 5 % slower: the same requests, and the step time shows the offset.
    let slow = load_mock(Load { token_ms: STEP_MS, slowdown: 0.0, speed: 1.05, ..Default::default() }).await;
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
async fn an_engine_stall_is_one_stall_and_is_excluded() {
    // Every 40th engine step takes 40 ms longer for both streams: two or three of them fall inside each window of
    // about 100 steps, each counted once and left out of the steady mean. 2 %: on a host so busy that the process
    // misses most of a step again and again, the clock can lose one step of a window's hundred.
    let load = Load { token_ms: STEP_MS, slowdown: 0.0, stall_every: Some(40), stall_ms: 40.0, ..Default::default() };
    let server = load_mock(load).await;
    let p = measure_profile(json!([shape("decode@c2", 2, "prose", 120, 2)]), json!({}));
    let run = measure(&server, p, "s", 1, ChangeClass::Identical).await;
    let m = only(&run);
    for s in stats(m) {
        assert!((2..=3).contains(&s.stalls), "{s:?}");
        assert!(near(s.step_ms_ex_stalls, STEP_MS, 0.02), "{s:?}");
        assert!(s.step_ms > 1.1 * s.step_ms_ex_stalls, "{s:?}");
    }
    let sum = m.summary.as_ref().unwrap();
    assert!(sum.stalls >= 4 && near(sum.step_ms_ex_stalls, STEP_MS, 0.02), "{sum:?}");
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
    let cold = evicted(&cold);
    assert_eq!(cold.len(), 1, "{cold:?}");
    assert!(cold[0].starts_with("decode@c1: 2 of 2 timed request(s) left over 10 % of the prompt and more than 256"));
}
