//! Bench against the mock: a qualify run measures every cell, failed requests stay visible as errors, and greedy
//! determinism is judged by the strongest evidence the server returns.

use super::common;

use common::{MODEL, Mode as Mock, profile, start};
use serde_json::{Value, json};
use sonde_llm::bench::receipt::{Determinism, Receipt};
use sonde_llm::bench::{BenchOptions, BenchRun, Mode, determinism, run_bench};
use sonde_llm::check::Ctx;
use sonde_llm::schema::{Finding, Status};

fn bench_profile() -> Value {
    json!({
        "model": MODEL,
        "bench": {
            "dataset": concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/bench/prompts.jsonl"),
            "floor_requests_c1": 4, "floor_requests": 8, "floor_max_tokens": 24, "floor_prefix_tokens": 200,
            "floor_deep_tokens": 4000, "floor_deep_requests": 3,
            "code_ctx_tokens": 2000, "code_gen_tokens": 48, "prefill_tokens": 3000,
            "prefill_ramp": [1024, 2048, 4096], "prefill_decode_tokens": 16, "long_ctx_tokens": 20000,
            "concurrency": [4, 1], "request": {"ignore_eos": true}
        }
    })
}

async fn bench(faults: &[&'static str], mode: Mode, window: bool) -> BenchRun {
    bench_with(faults, mode, window, bench_profile(), 120.0).await
}

async fn bench_with(faults: &[&'static str], mode: Mode, window: bool, p: Value, budget_s: f64) -> BenchRun {
    let server = start(Mock { faults: faults.to_vec(), token_delay_ms: 1, ..Default::default() }).await;
    let max_len = window.then_some(server.state.mode.max_model_len);
    let ctx = Ctx::new(common::client(&server, budget_s), profile(p), false, max_len);
    let run = run_bench(&ctx, &BenchOptions { mode, ..Default::default() }).await.unwrap();
    if std::env::var_os("SONDE_LLM_TEST_VERBOSE").is_some() {
        eprintln!(
            "--- {faults:?} {mode:?}\n{}\nnotes: {:#?}",
            serde_json::to_string_pretty(&run.receipt).unwrap(),
            run.notes
        );
    }
    run
}

fn ids(r: &Receipt) -> Vec<&str> {
    r.cells.iter().map(|c| c.id.as_str()).collect()
}

fn requests(r: &Receipt, cells: &[&str]) -> Vec<u32> {
    cells.iter().map(|id| r.cell(id).unwrap().requests).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_qualify_run_measures_every_cell() {
    let run = bench(&[], Mode::Qualify, true).await;
    let r = &run.receipt;
    r.validate().unwrap();
    assert_eq!(
        ids(r),
        [
            "floor@c1",
            "floor@c4",
            "floor-deep@c1",
            "floor-long@c4",
            "ceiling@c1",
            "ceiling@c4",
            "prefill@1k",
            "prefill@2k",
            "prefill@4k"
        ]
    );
    assert!(r.cells.iter().all(|c| c.errors == 0), "{:?}\n{:?}", r.cells, run.notes);
    assert!(run.notes.is_empty(), "{:?}", run.notes);
    assert_eq!(
        requests(
            r,
            &[
                "floor@c1",
                "floor@c4",
                "floor-deep@c1",
                "ceiling@c1",
                "ceiling@c4",
                "prefill@1k",
                "prefill@2k",
                "prefill@4k"
            ]
        ),
        [4, 8, 3, 2, 8, 1, 1, 1]
    );
    // Deep floor reuses the prefill ramp's cached prefix and records its target depth and cached tokens.
    let deep = r.cell("floor-deep@c1").unwrap();
    assert_eq!(deep.target_tokens, Some(4000));
    assert!(deep.prompt_tokens_p50.unwrap() >= 3800.0, "{deep:?}");
    assert!(deep.cached_tokens_p50.unwrap_or(0.0) >= 3600.0, "{deep:?}");
    // The long slot completes requests of its own beside the eight floor requests, and records its own depth and rate.
    let long = r.cell("floor-long@c4").unwrap();
    assert!(long.requests > 8, "{long:?}");
    assert!(
        long.long_prompt_tokens
            .is_some_and(|t| t > 2000.0 && t > r.cell("floor@c4").unwrap().prompt_tokens_p50.unwrap()),
        "{long:?}"
    );
    assert!(long.long_decode_tok_s_p50.is_some_and(|v| v > 0.0), "{long:?}");
    assert!(r.cells.iter().filter(|c| !c.id.starts_with("floor-long")).all(|c| c.long_prompt_tokens.is_none()));
    for c in r.cells.iter().filter(|c| !c.id.starts_with("prefill")) {
        let measured = [
            c.decode_tok_s_p50,
            c.decode_tok_s_p10,
            c.decode_aggregate_tok_s,
            c.burst_tok_s,
            c.ttft_s_p50,
            c.ttft_s_p99,
            c.step_ms_p50,
        ];
        assert!(measured.iter().all(Option::is_some), "{c:?}");
        // The mock streams one token per frame.
        assert_eq!(c.tokens_per_step, Some(1.0), "{c:?}");
        assert!(c.decode_aggregate_tok_s.unwrap() > 0.0 && c.prefill_tok_s.is_none(), "{c:?}");
        // ignore_eos: every answer is exactly as long as asked.
        assert_eq!((c.early_stops, c.gen_tokens_p50), (0, c.max_tokens.map(|n| n as f64)), "{c:?}");
    }
    assert_eq!(r.cell("floor@c4").unwrap().max_tokens, Some(24));
    assert_eq!(r.cell("ceiling@c4").unwrap().max_tokens, Some(48));
    let floor = r.cell("floor@c4").unwrap();
    assert!(floor.prompt_tokens_p50.unwrap() >= 190.0, "fresh 200-token prefix: {floor:?}");
    let ceiling = r.cell("ceiling@c4").unwrap();
    assert!(ceiling.prompt_tokens_p50.unwrap() >= 1800.0, "cached code prompt: {ceiling:?}");
    let p1 = r.cell("prefill@1k").unwrap();
    let p2 = r.cell("prefill@2k").unwrap();
    let p4 = r.cell("prefill@4k").unwrap();
    assert!(p1.cached_tokens_p50.is_none(), "first rung must be cold: {p1:?}");
    assert!(p2.cached_tokens_p50.unwrap_or(0.0) >= 900.0, "second rung must reuse prefix cache: {p2:?}");
    assert!(p4.cached_tokens_p50.unwrap_or(0.0) >= 1800.0, "third rung must reuse prefix cache: {p4:?}");
    for prefill in [p1, p2, p4] {
        assert!(prefill.prefill_tok_s.unwrap() > 0.0, "{prefill:?}");
        assert!(prefill.decode_aggregate_tok_s.is_none() && prefill.burst_tok_s.is_none(), "{prefill:?}");
        assert!(prefill.decode_tok_s_p50.unwrap() > 0.0 && prefill.max_tokens == Some(16), "{prefill:?}");
    }
    assert_eq!((r.mode.as_str(), r.recipe.model.as_str(), r.recipe.max_model_len), ("qualify", MODEL, Some(300_000)));
    // No output token IDs from the default mock: text evidence only.
    assert_eq!(r.determinism.as_ref().unwrap().evidence, "text");
    assert_eq!(run.findings.len(), 1);
    assert_eq!(run.findings[0].status, Status::Warn, "{}", run.findings[0].detail);
    let back: Receipt = serde_json::from_str(&serde_json::to_string(r).unwrap()).unwrap();
    assert_eq!(&back, r);
}

#[tokio::test(flavor = "multi_thread")]
async fn floor_long_needs_a_window() {
    let run = bench(&[], Mode::Qualify, false).await;
    let r = &run.receipt;
    r.validate().unwrap();
    assert_eq!(
        ids(r),
        ["floor@c1", "floor@c4", "floor-deep@c1", "ceiling@c1", "ceiling@c4", "prefill@1k", "prefill@2k", "prefill@3k"]
    );
    assert_eq!(
        requests(
            r,
            &[
                "floor@c1",
                "floor@c4",
                "floor-deep@c1",
                "ceiling@c1",
                "ceiling@c4",
                "prefill@1k",
                "prefill@2k",
                "prefill@3k"
            ]
        ),
        [4, 8, 3, 2, 8, 1, 1, 1]
    );
    assert!(r.cells.iter().all(|c| c.errors == 0), "{:?}", r.cells);
    assert!(run.notes.iter().any(|n| n.starts_with("floor-long: skipped, served window unknown")), "{:?}", run.notes);
}

#[tokio::test(flavor = "multi_thread")]
async fn failed_requests_stay_in_the_cell_as_errors() {
    let run = bench(&["flaky"], Mode::Qualify, true).await;
    let r = &run.receipt;
    r.validate().unwrap();
    assert!(ids(r).starts_with(&[
        "floor@c1",
        "floor@c4",
        "floor-deep@c1",
        "floor-long@c4",
        "ceiling@c1",
        "ceiling@c4"
    ]));
    assert!(r.cells.iter().map(|c| c.errors).sum::<u32>() > 0, "{:?}", r.cells);
    for (id, planned) in [("floor@c1", 4), ("floor@c4", 8)] {
        let c = r.cell(id).unwrap();
        assert_eq!(c.requests + c.errors, planned, "{c:?}");
    }
    assert!(run.notes.iter().any(|n| n.contains("HTTP 500")), "{:?}", run.notes);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_spent_budget_leaves_every_cell_with_errors_not_a_failed_run() {
    let mut p = bench_profile();
    // Each floor request decodes far longer than the whole budget.
    p["bench"]["floor_max_tokens"] = json!(5000);
    let t = std::time::Instant::now();
    let run = bench_with(&[], Mode::Qualify, true, p, 1.0).await;
    assert!(t.elapsed().as_secs_f64() < 10.0, "took {:?}", t.elapsed());
    let r = &run.receipt;
    r.validate().unwrap();
    assert_eq!(
        ids(r),
        ["floor@c1", "floor@c4", "floor-deep@c1", "floor-long@c4", "ceiling@c1", "ceiling@c4", "prefill@1k"]
    );
    for c in &r.cells {
        assert!(c.errors > 0, "{c:?}");
    }
    let c1 = r.cell("floor@c1").unwrap();
    assert_eq!((c1.requests, c1.errors), (0, 4), "{c1:?}");
    assert!(run.notes.iter().any(|n| n.contains("time budget")), "{:?}", run.notes);
}

async fn determinism(faults: &[&'static str], reference: Option<&str>) -> (Determinism, Finding) {
    determinism_with(faults, json!({"reference_digest": reference})).await
}

async fn determinism_with(faults: &[&'static str], bench: Value) -> (Determinism, Finding) {
    let server = start(Mock::with(faults)).await;
    let p = profile(json!({"model": MODEL, "bench": bench}));
    let ctx = Ctx::new(common::client(&server, 60.0), p, false, None);
    let (det, mut rows) = determinism::run(&ctx).await;
    assert_eq!(rows.len(), 1, "exactly one determinism row");
    let row = rows.remove(0);
    (det.unwrap_or_else(|| panic!("no determinism block: {}", row.detail)), row)
}

#[tokio::test(flavor = "multi_thread")]
async fn determinism_uses_the_strongest_evidence() {
    // Identical text without output token IDs: WARN, never PASS.
    let (d, row) = determinism(&[], None).await;
    assert_eq!((row.status, d.evidence.as_str(), d.repeat_identical), (Status::Warn, "text", true), "{}", row.detail);
    assert_eq!((row.layer.as_str(), row.id.as_str(), row.need.as_str()), ("bench", "determinism", "N12"));
    let needs: Value = serde_json::from_str(include_str!("../../needs.json")).unwrap();
    let n12 = needs["needs"].as_array().unwrap().iter().find(|n| n["id"] == "N12").unwrap();
    assert!(n12["checks"]["bench"].as_array().unwrap().contains(&json!("determinism")));

    // Identical output token IDs: PASS; the same digest as a reference still PASSes, another one FAILs.
    let (d, row) = determinism(&["gen_token_ids"], None).await;
    assert_eq!((row.status, d.evidence.as_str()), (Status::Pass, "token_ids"), "{}", row.detail);
    let (again, row) = determinism(&["gen_token_ids"], Some(&d.digest)).await;
    assert_eq!((row.status, again.matches_reference), (Status::Pass, Some(true)), "{}", row.detail);
    let zeros = format!("token_ids:sha256:{}", "0".repeat(64));
    let (other, row) = determinism(&["gen_token_ids"], Some(&zeros)).await;
    assert_eq!((row.status, other.matches_reference), (Status::Fail, Some(false)), "{}", row.detail);

    // Greedy output that changes between identical requests: FAIL, by IDs or by text.
    for faults in [&["gen_token_ids", "nondeterministic"][..], &["nondeterministic"]] {
        let (d, row) = determinism(faults, None).await;
        assert_eq!((row.status, d.repeat_identical), (Status::Fail, false), "{faults:?}: {}", row.detail);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_profile_that_declares_determinism_advisory_gets_warn_and_a_publishable_receipt() {
    let why = "the engine's attention kernels are not batch-invariant";
    let sample: Receipt =
        serde_json::from_str(include_str!("../fixtures/sample_receipt.json")).expect("sample receipt");
    let withheld = |d: &Determinism| {
        let mut r = sample.clone();
        r.determinism = Some(d.clone());
        r.unpublishable().iter().any(|w| w.contains("not deterministic"))
    };
    // A fork, by IDs or by text, and a reference that differs: WARN naming the reason, recorded in the receipt.
    let zeros = format!("token_ids:sha256:{}", "0".repeat(64));
    for (faults, reference) in [
        (&["gen_token_ids", "nondeterministic"][..], None),
        (&["nondeterministic"], None),
        (&["gen_token_ids"], Some(zeros.as_str())),
    ] {
        let bench = json!({"determinism_advisory": why, "reference_digest": reference});
        let (d, row) = determinism_with(faults, bench).await;
        assert_eq!(row.status, Status::Warn, "{faults:?}: {}", row.detail);
        assert!(row.detail.contains(why) && row.detail.contains("advisory"), "{}", row.detail);
        assert_eq!(d.advisory.as_deref(), Some(why));
        assert!(!withheld(&d), "{faults:?}: {:?}", d);
        // The same fork without the declaration: FAIL, and the receipt is withheld.
        let (d, row) = determinism_with(faults, json!({"reference_digest": reference})).await;
        assert_eq!((row.status, d.advisory.as_deref()), (Status::Fail, None), "{faults:?}: {}", row.detail);
        assert!(withheld(&d), "{d:?}");
    }
    // Identical token IDs under the declaration still PASS: the advisory excuses a difference, it proves nothing.
    let (d, row) = determinism_with(&["gen_token_ids"], json!({"determinism_advisory": why})).await;
    assert_eq!((row.status, d.repeat_identical), (Status::Pass, true), "{}", row.detail);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_reference_of_other_evidence_is_not_comparable() {
    let (by_ids, _) = determinism(&["gen_token_ids"], None).await;
    let (by_text, _) = determinism(&[], None).await;
    assert!(by_ids.digest.starts_with("token_ids:sha256:") && by_text.digest.starts_with("text:sha256:"));
    // A token-ID reference on a server that returns only text, a text reference on one that returns IDs, and a
    // reference that names no evidence: WARN and not compared, never FAIL and never PASS, and never publishable.
    let bare = format!("sha256:{}", "0".repeat(64));
    for (faults, reference) in
        [(&[][..], &by_ids.digest), (&["gen_token_ids"][..], &by_text.digest), (&["gen_token_ids"][..], &bare)]
    {
        let (d, row) = determinism(faults, Some(reference)).await;
        assert_eq!((row.status, d.matches_reference), (Status::Warn, None), "{faults:?}: {}", row.detail);
        assert!(row.detail.contains("not comparable"), "{}", row.detail);
        let mut receipt: Receipt =
            serde_json::from_str(include_str!("../fixtures/sample_receipt.json")).expect("sample receipt");
        receipt.determinism = Some(d);
        // Declared but not compared: the identity is unproven, so the receipt is withheld.
        assert!(receipt.unpublishable().iter().any(|w| w.contains("not compared")), "{:?}", receipt.unpublishable());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_that_drops_usage_leaves_errors_not_empty_measurements() {
    let run = bench(&["no_stream_usage"], Mode::Qualify, true).await;
    let r = &run.receipt;
    r.validate().unwrap();
    for c in &r.cells {
        assert_eq!(c.requests, 0, "{c:?}");
        assert!(c.errors > 0 && c.burst_tok_s.is_none() && c.decode_aggregate_tok_s.is_none(), "{c:?}");
    }
    assert!(run.notes.iter().any(|n| n.contains("no usage.completion_tokens")), "{:?}", run.notes);
    assert!(r.unpublishable().iter().any(|w| w.contains("failed request")), "{:?}", r.unpublishable());
}

#[tokio::test(flavor = "multi_thread")]
async fn floor_long_needs_a_long_request_and_cached_cells_need_the_cache() {
    // No prefix cache and a slow prefill: every long request is still prefilling when the short requests end.
    let server = start(Mock { faults: vec!["no_prefix_cache"], prefill_us_per_token: 60, ..Default::default() }).await;
    let ctx = Ctx::new(common::client(&server, 120.0), profile(bench_profile()), false, Some(300_000));
    let run = run_bench(&ctx, &BenchOptions { mode: Mode::Qualify, ..Default::default() }).await.unwrap();
    let long = run.receipt.cell("floor-long@c4").unwrap();
    assert_eq!((long.requests, long.errors, long.decode_aggregate_tok_s), (8, 1, None), "{long:?}");
    assert!(run.notes.iter().any(|n| n.contains("finished no request inside the cell")), "{:?}", run.notes);
    // A ceiling request the cache did not serve prefilled inside its steady pass: an error of the cell, so the
    // receipt cannot be published, and the note says to fit the prompts in the KV cache.
    for id in ["ceiling@c1", "ceiling@c4"] {
        let cell = run.receipt.cell(id).unwrap();
        assert!(cell.errors > 0 && cell.requests == 0, "{cell:?}");
        let noted = run.notes.iter().any(|n| n.starts_with(id) && n.contains("lower bench.code_ctx_tokens"));
        assert!(noted, "{id}: {:?}", run.notes);
    }
    assert!(run.receipt.unpublishable().iter().any(|w| w.starts_with("cell ceiling@c4 has")));
}

#[tokio::test(flavor = "multi_thread")]
async fn answers_shorter_than_asked_are_early_stops() {
    let mut p = bench_profile();
    p["bench"]["request"] = json!({});
    let run = bench_with(&[], Mode::Qualify, true, p, 120.0).await;
    for id in ["ceiling@c1", "ceiling@c4"] {
        let c = run.receipt.cell(id).unwrap();
        assert_eq!((c.errors, c.early_stops, c.max_tokens), (0, c.requests, Some(48)), "{c:?}");
        assert!(c.gen_tokens_p50.unwrap() < 48.0, "{c:?}");
        let noted = run.notes.iter().any(|n| n.starts_with(id) && n.contains("stopped before max_tokens 48"));
        assert!(noted, "{id}: {:?}", run.notes);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn frames_without_text_still_count_as_steps() {
    // One token per frame, every other one with no text: one token per step, not two.
    let run = bench(&["empty_frames"], Mode::Qualify, true).await;
    for c in run.receipt.cells.iter().filter(|c| !c.id.starts_with("prefill")) {
        assert_eq!(c.tokens_per_step, Some(1.0), "{c:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_first_token_without_text_still_times_the_prefill() {
    let run = bench(&["empty_frames"], Mode::Qualify, true).await;
    for id in ["prefill@1k", "prefill@2k", "prefill@4k"] {
        let prefill = run.receipt.cell(id).unwrap();
        assert_eq!((prefill.requests, prefill.errors), (1, 0), "{prefill:?}");
        assert!(prefill.prefill_tok_s.is_some_and(|v| v > 0.0) && prefill.ttft_s_p50.is_some(), "{prefill:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_first_token_with_no_frame_is_timed_to_its_finish() {
    // The one-token prefill request streams no output frame at all: the finish frame still times the prefill.
    let mut p = bench_profile();
    p["bench"]["prefill_decode_tokens"] = json!(1);
    let run = bench_with(&["swallow_first"], Mode::Qualify, true, p, 120.0).await;
    for id in ["prefill@1k", "prefill@2k", "prefill@4k"] {
        let prefill = run.receipt.cell(id).unwrap();
        assert_eq!((prefill.requests, prefill.errors), (1, 0), "{prefill:?}");
        assert!(prefill.prefill_tok_s.is_some_and(|v| v > 0.0) && prefill.ttft_s_p50.is_some(), "{prefill:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_role_in_every_delta_does_not_hide_steps() {
    // The role repeated in every delta, every other frame empty: still one token per step, and a measured prefill.
    let run = bench(&["role_every_delta", "empty_frames"], Mode::Qualify, true).await;
    for c in &run.receipt.cells {
        assert_eq!(c.errors, 0, "{c:?}");
        if !c.id.starts_with("prefill") {
            assert_eq!(c.tokens_per_step, Some(1.0), "{c:?}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn cached_cells_say_when_the_server_reports_no_cached_tokens() {
    let run = bench(&["no_cached_tokens"], Mode::Qualify, true).await;
    let cached: Vec<&str> =
        run.receipt.cells.iter().filter(|c| c.id.starts_with("ceiling")).map(|c| c.id.as_str()).collect();
    assert!(!cached.is_empty(), "{:?}", run.receipt.cells);
    for id in cached {
        let noted = run.notes.iter().any(|n| n.starts_with(id) && n.contains("no cached_tokens reported"));
        assert!(noted, "{id}: {:?}", run.notes);
    }
    assert!(
        run.notes.iter().any(|n| n.starts_with("floor-deep@c1:") && n.contains("no cached_tokens reported")),
        "{:?}",
        run.notes
    );
    // Prefill ramp switches to fresh cold nonces when cached_tokens is absent.
    assert!(run.notes.iter().any(|n| n.contains("prefill ramp: server did not report")), "{:?}", run.notes);
    for id in ["prefill@1k", "prefill@2k", "prefill@4k"] {
        let p = run.receipt.cell(id).unwrap();
        assert_eq!((p.requests, p.errors, p.cached_tokens_p50), (1, 0, None), "{p:?}");
        assert!(p.prefill_tok_s.is_some_and(|v| v > 0.0), "{p:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn empty_prefill_ramp_uses_legacy_cold_prefill_cell() {
    let mut p = bench_profile();
    p["bench"]["prefill_ramp"] = json!([]);
    let run = bench_with(&[], Mode::Qualify, true, p, 120.0).await;
    let r = &run.receipt;
    r.validate().unwrap();
    assert_eq!(
        ids(r),
        ["floor@c1", "floor@c4", "floor-deep@c1", "floor-long@c4", "ceiling@c1", "ceiling@c4", "prefill"]
    );
    let prefill = r.cell("prefill").unwrap();
    assert_eq!((prefill.requests, prefill.errors, prefill.cached_tokens_p50), (3, 0, None), "{prefill:?}");
    assert!(prefill.prompt_tokens_p50.unwrap() >= 2900.0 && prefill.prefill_tok_s.unwrap() > 0.0, "{prefill:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_length_field_asks_each_request_for_its_own_length() {
    // No ignore_eos: the mock answers in a few words unless min_tokens asks for more, and it refuses a min_tokens
    // above max_tokens with HTTP 500 (as TabbyAPI does), so a fixed value could not serve cells of other lengths.
    let mut p = bench_profile();
    p["bench"]["request"] = json!({});
    p["bench"]["length_field"] = json!("min_tokens");
    let run = bench_with(&[], Mode::Qualify, true, p, 120.0).await;
    let r = &run.receipt;
    r.validate().unwrap();
    assert!(r.cells.iter().all(|c| c.errors == 0), "{:?}\n{:?}", r.cells, run.notes);
    for c in r.cells.iter().filter(|c| !c.id.starts_with("prefill")) {
        assert_eq!((c.early_stops, c.gen_tokens_p50), (0, c.max_tokens.map(|n| n as f64)), "{c:?}");
    }
    assert!(!run.notes.iter().any(|n| n.contains("stopped before max_tokens")), "{:?}", run.notes);
}

/// A receipt as `history` reads it: written under `rel` in `dir`, measured at `at`.
#[cfg(feature = "render")]
fn put(dir: &std::path::Path, rel: &str, r: &Receipt, at: &str) {
    let mut r = r.clone();
    r.created_utc = at.into();
    std::fs::write(dir.join(rel), serde_json::to_vec_pretty(&r).unwrap()).unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn one_profile_runs_one_workload_and_a_floor_change_is_named_by_history_and_diff() {
    use sonde_llm::bench::diff::{WorkloadChange, diff};
    // Two runs of one profile: fresh nonces and calibrations, one workload.
    let a = bench(&[], Mode::Qualify, true).await.receipt;
    let b = bench(&[], Mode::Qualify, true).await.receipt;
    let (wa, wb) = (a.workload.clone().unwrap(), b.workload.clone().unwrap());
    assert_eq!(wa, wb);
    assert_eq!(a.tool_build.as_deref(), Some(sonde_llm::schema::TOOL_BUILD));
    // The same profile with every dataset category on the floor, as before the writing/reasoning default.
    let mut every = bench_profile();
    every["bench"]["floor_categories"] = json!([]);
    let c = bench_with(&[], Mode::Qualify, true, every, 120.0).await.receipt;
    let changed = ["prompts.categories", "prompts.count", "prompts.sha256"];
    assert_eq!(wa.differences(c.workload.as_ref().unwrap()), changed);

    // diff: no note for one workload, the changed components when they differ, and a legacy receipt says so.
    let terminal = |base: &Receipt, new: &Receipt| diff(base, new, 3.0).terminal();
    assert_eq!(diff(&a, &b, 3.0).workload, WorkloadChange::Same);
    assert!(!terminal(&a, &b).contains("WORKLOAD"), "{}", terminal(&a, &b));
    let text = terminal(&a, &c);
    assert!(text.lines().nth(1).is_some_and(|l| l.contains("WORKLOAD CHANGED")), "{text}");
    assert!(changed.iter().all(|p| text.contains(p)) && text.contains(r#"["writing"]"#), "{text}");
    let md = sonde_llm::bench::diff::to_markdown(&diff(&a, &c, 3.0));
    assert!(md.contains("> **Workload changed:**") && md.contains("`prompts.categories`"), "{md}");
    let mut legacy = c.clone();
    (legacy.workload, legacy.tool_build) = (None, None);
    let text = terminal(&legacy, &c);
    assert!(text.contains("WORKLOAD UNKNOWN: the base receipt records none"), "{text}");
    assert!(text.contains("builds: unrecorded ->"), "{text}");

    #[cfg(feature = "render")]
    {
        use sonde_llm::render::history;
        // A newer build of one workload is no boundary; the floor change is, against the receipt just before it.
        let dir = tempfile::tempdir().unwrap();
        let mut rebuilt = b.clone();
        rebuilt.tool_build = Some("0000000".into());
        put(dir.path(), "a.json", &a, "2026-12-01T10:00:00Z");
        put(dir.path(), "b.json", &rebuilt, "2026-12-02T10:00:00Z");
        put(dir.path(), "c.json", &c, "2026-12-03T10:00:00Z");
        let h = history::scan(dir.path()).unwrap();
        let by = |path: &str| h.receipts.iter().find(|e| e.path == path).unwrap();
        assert_eq!((by("a.json").workload_changed.len(), by("b.json").workload_changed.len()), (0, 0));
        assert_eq!(by("c.json").workload_changed, changed);
        let md = history::to_markdown(&h);
        assert!(md.contains("| Build | Workload |") && md.contains("| 0000000 (changed) |"), "{md}");
        // The build marker never becomes a workload boundary: each newer build of one workload is marked, not split.
        assert_eq!(
            (by("a.json").build_changed, by("b.json").build_changed, by("c.json").build_changed),
            (false, true, true)
        );
        assert!(
            md.contains(&format!(
                "{} changed: prompts.categories, prompts.count, prompts.sha256",
                c.workload.as_ref().unwrap().short()
            )),
            "{md}"
        );
        let (readme, rows) = history::readme_table(&h, &c.recipe.model, "base", true).unwrap();
        assert_eq!(rows, 3);
        let lines: Vec<&str> = readme.lines().collect();
        // Newest first: the marker sits between the floor change and the receipt before it.
        assert!(lines[2].contains("`26-12-03`") && lines[4].contains("`26-12-02`"), "{readme}");
        assert!(
            lines[3].starts_with("| *Workload changed between the rows above and below (prompts.categories"),
            "{readme}"
        );
        assert_eq!(readme.matches("Workload changed").count(), 1, "{readme}");
        assert!(readme.ends_with("numbers above it do not compare with numbers below."), "{readme}");

        // A receipt that records no workload claims no boundary on either side of it.
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a.json", &a, "2026-12-01T10:00:00Z");
        put(dir.path(), "legacy.json", &legacy, "2026-12-02T10:00:00Z");
        put(dir.path(), "c.json", &c, "2026-12-03T10:00:00Z");
        let h = history::scan(dir.path()).unwrap();
        assert!(h.receipts.iter().all(|e| e.workload_changed.is_empty()), "{:?}", h.receipts);
        assert!(history::to_markdown(&h).contains("| — | unknown |"), "{}", history::to_markdown(&h));
        let (readme, _) = history::readme_table(&h, &c.recipe.model, "base", true).unwrap();
        assert!(!readme.contains("Workload changed"), "{readme}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn each_cell_carries_its_kv_peak_and_the_preemptions_it_took() {
    sonde_llm::cliff::set_time_scale_for_tests(0.1);
    // Answers long enough for the scrapes to land while streams decode; the mock counts a preemption
    // whenever a stream starts beside two others, and its KV gauge rises with the streams in flight.
    let mut p = bench_profile();
    p["bench"]["floor_max_tokens"] = json!(80);
    let run = bench_with(&["preempt"], Mode::Qualify, true, p, 120.0).await;
    let r = &run.receipt;
    r.validate().unwrap();
    let pressure = |id: &str| r.cell(id).and_then(|c| c.pressure.clone()).unwrap_or_else(|| panic!("{id}: {r:?}"));
    let (c1, c4) = (pressure("floor@c1"), pressure("floor@c4"));
    // One stream never starts beside two others; four do.
    assert_eq!(c1.preemptions, Some(0.0), "{c1:?}");
    assert!(c4.preemptions.is_some_and(|n| n > 0.0), "{c4:?}");
    // Before, at least one while the cell ran, after.
    assert!(c1.samples >= 3 && c4.samples >= 3, "{c1:?} {c4:?}");
    assert!(c4.kv_peak_pct.unwrap() > c1.kv_peak_pct.unwrap() && c1.kv_peak_pct.unwrap() >= 25.0, "{c1:?} {c4:?}");
    // Every cell is watched, prefill rungs and ceiling passes included.
    assert!(r.cells.iter().all(|c| c.pressure.as_ref().is_some_and(|p| p.samples >= 2)), "{:?}", r.cells);
    let noted = |id: &str| {
        run.notes.iter().any(|n| n.starts_with(&format!("{id}: ")) && n.contains("its throughput includes recompute"))
    };
    assert!(noted("floor@c4") && !noted("floor@c1"), "{:?}", run.notes);
    let back: Receipt = serde_json::from_str(&serde_json::to_string(r).unwrap()).unwrap();
    assert_eq!(&back, r);

    assert!(r.cell("floor@c4").unwrap().capacity_bound() && !r.cell("floor@c1").unwrap().capacity_bound());

    #[cfg(feature = "render")]
    {
        let md = sonde_llm::render::markdown::render(r, &[]);
        assert!(md.contains("| Peak KV (%) | Preemptions |"), "{md}");
        let n = c4.preemptions.unwrap();
        assert!(md.contains(&format!("{n} preemptions: throughput includes recompute")), "{md}");
        assert!(md.contains("Floor · 4 streams · capacity-bound"), "{md}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn without_metrics_cells_carry_no_pressure_and_the_receipt_says_so_once() {
    let run = bench(&["no_metrics"], Mode::Qualify, true).await;
    let r = &run.receipt;
    r.validate().unwrap();
    assert!(r.cells.iter().all(|c| c.pressure.is_none() && c.errors == 0), "{:?}", r.cells);
    let said: Vec<&String> = run.notes.iter().filter(|n| n.starts_with("cell pressure:")).collect();
    assert_eq!(said.len(), 1, "{:?}", run.notes);
    assert!(said[0].contains("no Prometheus metrics at") && said[0].contains("HTTP 404"), "{said:?}");
    assert_eq!(run.notes.len(), 1, "nothing else: {:?}", run.notes);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_reset_counter_or_another_process_gives_no_preemptions_and_says_why() {
    // A counter that only falls, and one URL answering from two processes in turn (the later one's counter is
    // higher): neither is preemption growth, whatever the two ends read.
    for (fault, why) in [("counter_reset", "went backwards"), ("two_replicas", "restarted during the cell")] {
        let run = bench(&[fault], Mode::Qualify, true).await;
        let r = &run.receipt;
        r.validate().unwrap();
        for c in &r.cells {
            let p = c.pressure.as_ref().unwrap_or_else(|| panic!("{fault}: {c:?}"));
            assert_eq!(p.preemptions, None, "{fault}: {c:?}");
            let noted = run.notes.iter().any(|n| n.starts_with(&format!("{}: ", c.id)) && n.contains(why));
            assert!(noted, "{fault} {}: {:?}", c.id, run.notes);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_counter_missing_before_a_cell_is_no_zero() {
    // The counter appears only after the run's first scrape: the first cell has it at one end only.
    let run = bench(&["counter_late"], Mode::Qualify, true).await;
    let r = &run.receipt;
    r.validate().unwrap();
    let first = &r.cells[0];
    assert_eq!(first.pressure.as_ref().unwrap().preemptions, None, "{first:?}");
    let noted = |id: &str| run.notes.iter().any(|n| n.starts_with(&format!("{id}: ")) && n.contains("exported only"));
    assert!(noted(&first.id), "{:?}", run.notes);
    // Every later cell reads it at both ends.
    for c in &r.cells[1..] {
        assert_eq!(c.pressure.as_ref().unwrap().preemptions, Some(0.0), "{c:?}");
        assert!(!noted(&c.id), "{:?}", run.notes);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn no_telemetry_reads_no_metrics_and_the_receipt_says_so() {
    let server = start(Mock { faults: vec!["preempt"], token_delay_ms: 1, ..Default::default() }).await;
    let max_len = Some(server.state.mode.max_model_len);
    let ctx = Ctx::new(common::client(&server, 120.0), profile(bench_profile()), false, max_len);
    let opts = BenchOptions { mode: Mode::Qualify, no_telemetry: true, ..Default::default() };
    let run = run_bench(&ctx, &opts).await.unwrap();
    let r = &run.receipt;
    r.validate().unwrap();
    assert!(r.cells.iter().all(|c| c.pressure.is_none() && c.errors == 0), "{:?}", r.cells);
    assert_eq!(server.state.scrapes.load(std::sync::atomic::Ordering::SeqCst), 0);
    let said: Vec<&String> = run.notes.iter().filter(|n| n.starts_with("cell pressure:")).collect();
    assert_eq!(said, ["cell pressure: not sampled (--no-telemetry): cells carry no KV-cache peak or preemption count"]);
    assert_eq!(r.notes, run.notes);
}
