//! Cliff layer against the mock: a healthy server passes N14–N16, and each injected cliff fails its own check.

use super::common;

use std::path::Path;

use common::{Mode, healthy_profile, profile, start, status_of};
use serde_json::json;
use sonde_llm::check::Ctx;
use sonde_llm::schema::{Counts, Finding, Status};

fn show(fs: &[Finding]) -> String {
    fs.iter().map(|f| format!("{} {} {}", f.status, f.id, f.detail)).collect::<Vec<_>>().join("\n")
}

fn cliff_profile() -> serde_json::Value {
    let mut p = healthy_profile();
    p["cliff"] = json!({
        "long_tokens": 160_000, "short_tokens": 200, "decode_tokens": 256, "prefill_tokens": 8000,
        "stall_s": 1.0, "itl_p99_max_ms": 500.0, "request": {"ignore_eos": true}
    });
    p["telemetry"] = json!({"cache_hit_floor": 0.0});
    p
}

/// Smaller token budgets for cliff tests that do not assert the 150K prompt or 256-token answer sizes.
fn fast_cliff_profile() -> serde_json::Value {
    let mut p = healthy_profile();
    p["cliff"] = json!({
        "long_tokens": 16_000, "short_tokens": 200, "decode_tokens": 64, "prefill_tokens": 4000,
        "contention_prefill_tokens": 8000, "stall_s": 1.0, "itl_p99_max_ms": 500.0, "request": {"ignore_eos": true}
    });
    p["telemetry"] = json!({"cache_hit_floor": 0.0});
    p
}

async fn cliff(faults: &[&'static str], p: serde_json::Value, auto: bool) -> Vec<Finding> {
    cliff_on(faults, profile(p), auto, !auto).await
}

/// A prefill slow enough (6 µs a token) that resending a cached long prompt is measurably faster than its cold
/// prefill even on busy debug runners, as in the check tests.
async fn cliff_on(
    faults: &[&'static str],
    p: sonde_llm::schema::TargetProfile,
    auto: bool,
    window: bool,
) -> Vec<Finding> {
    sonde_llm::cliff::set_time_scale_for_tests(0.1);
    let server =
        start(Mode { faults: faults.to_vec(), token_delay_ms: 3, prefill_us_per_token: 6, ..Default::default() }).await;
    let max_len = window.then_some(server.state.mode.max_model_len);
    let ctx = Ctx::new(common::client(&server, 300.0), p, auto, max_len);
    let fs = sonde_llm::cliff::run_cliff(&ctx, false).await;
    if std::env::var_os("SONDE_LLM_TEST_VERBOSE").is_some() {
        eprintln!("--- {faults:?}\n{}", show(&fs));
    }
    fs
}

/// Every row names registered needs, and each need lists the row's check for its layer.
fn assert_registered(fs: &[Finding]) {
    let r: serde_json::Value = serde_json::from_str(include_str!("../../needs.json")).unwrap();
    for f in fs {
        for need in f.need.split(',') {
            let entry = r["needs"].as_array().unwrap().iter().find(|n| n["id"] == need).unwrap();
            let checks = entry["checks"][&f.layer].as_array().map(Vec::as_slice).unwrap_or_default();
            assert!(checks.iter().any(|c| c == f.id.as_str()), "needs.json {need} does not list {} {}", f.layer, f.id);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn healthy_server_passes_the_cliff_gates() {
    let fs = cliff(&[], cliff_profile(), false).await;
    for id in
        ["long-concurrency", "deep-prefix-reuse", "deep-needle", "mixed-prefill", "prefill-contention", "telemetry"]
    {
        assert_eq!(status_of(&fs, id).unwrap().status, Status::Pass, "{}", show(&fs));
    }
    assert_eq!(status_of(&fs, "gpu-health").unwrap().status, Status::Skip, "{}", show(&fs));
    assert_registered(&fs);
    let m = status_of(&fs, "long-concurrency").unwrap().metrics.clone().unwrap();
    assert!(m["long_prompt_tokens"].as_u64().unwrap() >= 150_000, "{m}");
    // Streams that overlap keep the profile's answer length.
    assert_eq!(
        (m["short_answer_tokens"].clone(), m["first_baseline_overlap_share"].clone()),
        (json!(256), json!(null))
    );
    // The long stream's own rate inside the shared window: what a user at depth feels.
    assert!(m["long_stream_window_tok_s"].as_f64().unwrap() > 0.0, "{m}");
    let deep = status_of(&fs, "deep-prefix-reuse").unwrap();
    let d = deep.metrics.clone().unwrap();
    assert_eq!(d["evidence"], "TTFT", "{d}");
    assert!(d["cached_tokens"].as_u64().unwrap() >= 150_000, "{d}");
}

#[tokio::test(flavor = "multi_thread")]
async fn deep_prefix_reuse_is_judged_by_mode() {
    // No reuse: the resend prefills again. Profile mode enforces, auto mode reports.
    let mut p_ceil = fast_cliff_profile();
    p_ceil["cliff"]["deep_warm_ttft_max_s"] = json!(0.001);
    let (fs_fail, fs_warn, fs_ceil) = tokio::join!(
        cliff(&["no_prefix_cache"], fast_cliff_profile(), false),
        cliff_on(&["no_prefix_cache"], profile(fast_cliff_profile()), true, true),
        cliff(&[], p_ceil, false),
    );
    let f = status_of(&fs_fail, "deep-prefix-reuse").unwrap();
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
    assert!(f.detail.contains("no reuse at depth") && f.detail.contains("0 of "), "{}", f.detail);
    let f = status_of(&fs_warn, "deep-prefix-reuse").unwrap();
    assert_eq!(f.status, Status::Warn, "{}", f.detail);
    // A reused prefix that still misses the absolute ceiling.
    let f = status_of(&fs_ceil, "deep-prefix-reuse").unwrap();
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
    assert!(f.detail.contains("exceeded deep_warm_ttft_max_s"), "{}", f.detail);
}

/// A profile whose nvidia-smi is the fake script, reading its calls' CSV from `dir`.
fn sampled_profile(dir: &Path) -> serde_json::Value {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/telemetry/fake-nvidia-smi.sh");
    let gpus = |free1: u64| {
        format!("0, Mock GPU, 32768, 20000, 0, 600.00, 0x0\n1, Mock GPU, 32768, {free1}, 0, 600.00, 0x0\n")
    };
    std::fs::write(dir.join("default.csv"), gpus(20_000)).unwrap();
    // Call 1 is the reading before the cliff, call 2 the sampler's first, taken as N14's cold prefill is sent.
    std::fs::write(dir.join("2.csv"), gpus(500)).unwrap();
    let mut p = fast_cliff_profile();
    p["telemetry"]["nvidia_smi"] = json!(true);
    p["telemetry"]["command_prefix"] = json!(["sh", script, dir]);
    p
}

#[tokio::test(flavor = "multi_thread")]
async fn a_vram_dip_during_the_deep_prefill_fails_n16() {
    let dir = tempfile::tempdir().unwrap();
    let fs = cliff(&[], sampled_profile(dir.path()), false).await;
    let f = status_of(&fs, "gpu-health").unwrap();
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
    assert!(f.detail.contains("GPU 1 free fell to 500 MiB < 1024 during the deep prefill"), "{}", f.detail);
    assert!(f.detail.contains("GPU 0 20000 MiB, GPU 1 500 MiB"), "{}", f.detail);
    let m = f.metrics.as_ref().unwrap();
    // The reading after the run is healthy: only the samples saw the dip.
    assert_eq!(m["gpus"][1]["free_mib"], 20_000, "{m}");
    assert!(m["vram_sampled"]["samples"].as_u64().unwrap() >= 1, "{m}");

    // The same server without the dip passes, the sample count in its detail.
    let dir = tempfile::tempdir().unwrap();
    let p = sampled_profile(dir.path());
    std::fs::remove_file(dir.path().join("2.csv")).unwrap();
    let fs = cliff(&[], p, false).await;
    let f = status_of(&fs, "gpu-health").unwrap();
    assert_eq!(f.status, Status::Pass, "{}", f.detail);
    assert!(f.detail.contains("sample(s) during the deep prefill: GPU 0 20000 MiB, GPU 1 20000 MiB"), "{}", f.detail);
}

#[tokio::test(flavor = "multi_thread")]
async fn no_vram_sample_is_a_warn_and_a_hung_read_delays_nothing() {
    // The sampler's first read hangs for a minute: it is dropped when sampling ends, the cliff goes on, and the
    // reading after the run alone does not pass the row.
    let dir = tempfile::tempdir().unwrap();
    let p = sampled_profile(dir.path());
    std::fs::remove_file(dir.path().join("2.csv")).unwrap();
    std::fs::write(dir.path().join("2.hang"), "").unwrap();
    let t = std::time::Instant::now();
    let fs = cliff(&[], p, false).await;
    assert!(t.elapsed().as_secs_f64() < 45.0, "the cliff waited for the hung read: {:?}", t.elapsed());
    let f = status_of(&fs, "gpu-health").unwrap();
    assert_eq!(f.status, Status::Warn, "{}", f.detail);
    assert!(f.detail.contains("VRAM not sampled during the deep prefill"), "{}", f.detail);
    assert_eq!(status_of(&fs, "long-concurrency").unwrap().status, Status::Pass, "{}", show(&fs));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_panicking_cliff_probe_is_a_row_never_a_pass() {
    // An infinite long_timeout_s (validation refuses it; set on the loaded profile) makes N14 and N15 panic at
    // their first use of it, inside the probe task. Every row is still there, and the run is not a PASS.
    sonde_llm::cliff::set_time_scale_for_tests(0.1);
    let server = start(Mode { token_delay_ms: 1, prefill_us_per_token: 30, ..Default::default() }).await;
    let mut p = profile(cliff_profile());
    p.cliff.long_timeout_s = f64::INFINITY;
    let ctx = Ctx::new(common::client(&server, 300.0), p, false, Some(server.state.mode.max_model_len));
    let mut fs = sonde_llm::check::run_smoke_live(&ctx, ctx.client.deadline).await;
    fs.extend(sonde_llm::cliff::run_cliff(&ctx, false).await);
    for id in ["long-concurrency", "mixed-prefill"] {
        let f = status_of(&fs, id).unwrap_or_else(|| panic!("no {id} row\n{}", show(&fs)));
        assert_eq!(f.status, Status::Fail, "{}", show(&fs));
        assert!(f.detail.contains("panicked"), "{}", f.detail);
    }
    let deep = status_of(&fs, "deep-prefix-reuse").unwrap();
    assert_eq!(deep.status, Status::Warn, "{}", deep.detail);
    let live =
        ["raw-paris", "chat-mult", "stop-sequence", "image-read", "prefix-cache", "effort-and-reasoning", "tools-json"];
    for id in live.into_iter().chain(["reasoning-history"]) {
        assert_eq!(status_of(&fs, id).unwrap().status, Status::Pass, "{}", show(&fs));
    }
    assert_eq!(Counts::of(&fs).overall(), Status::Fail);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_long_context_decode_cliff_fails_n14() {
    let fs = cliff(&["cliff_long"], cliff_profile(), false).await;
    let f = status_of(&fs, "long-concurrency").unwrap();
    assert_eq!(f.status, Status::Fail, "{}", show(&fs));
    assert!(f.metrics.as_ref().unwrap()["ratio"].as_f64().unwrap() < 0.5, "{}", f.detail);
}

#[tokio::test(flavor = "multi_thread")]
async fn short_answers_that_end_before_the_last_stream_starts_are_measured_again_longer() {
    // Prompts prefilled one at a time: the first 256-token answer ends before the fourth stream starts.
    let mut p = fast_cliff_profile();
    p["cliff"]["decode_tokens"] = json!(256);
    let fs = cliff(&["serial_prefill"], p, false).await;
    let f = status_of(&fs, "long-concurrency").unwrap();
    assert_eq!(f.status, Status::Pass, "{}", show(&fs));
    let m = f.metrics.as_ref().unwrap();
    assert_eq!(m["short_answer_tokens"], 2048, "{m}");
    assert!(m["first_baseline_overlap_share"].as_f64().unwrap() < 0.5, "{m}");
    assert!(m["baseline_overlap_share"].as_f64().unwrap() >= 0.5, "{m}");
    assert!(m["mix_overlap_share"].as_f64().unwrap() >= 0.5, "{m}");
    assert!(f.detail.contains("short answers of 2048 tokens"), "{}", f.detail);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prefill_that_freezes_decode_fails_n15() {
    let fs = cliff(&["prefill_stall"], fast_cliff_profile(), false).await;
    let f = status_of(&fs, "mixed-prefill").unwrap();
    assert_eq!(f.status, Status::Fail, "{}", show(&fs));
    assert!(f.metrics.as_ref().unwrap()["gap_max_during_ms"].as_f64().unwrap() >= 1000.0, "{}", f.detail);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_decode_slowed_by_a_cold_prefill_warns_without_a_floor_and_fails_below_a_declared_one() {
    let mut p_floor = fast_cliff_profile();
    p_floor["cliff"]["prefill_contention_min"] = json!(0.8);
    let (fs_warn, fs_fail) = tokio::join!(
        cliff(&["prefill_stall"], fast_cliff_profile(), false),
        cliff(&["prefill_stall"], p_floor.clone(), false),
    );
    // Run the healthy pass alone so concurrent cliff runs on small CI runners do not starve its contention ratio.
    let fs_pass = cliff(&[], p_floor, false).await;
    let f = status_of(&fs_warn, "prefill-contention").unwrap();
    assert_eq!(f.status, Status::Warn, "{}", show(&fs_warn));
    assert!(f.metrics.as_ref().unwrap()["ratio"].as_f64().unwrap() < 0.5, "{}", f.detail);
    assert!(f.detail.contains("no floor declared, advisory 0.5"), "{}", f.detail);
    let f = status_of(&fs_fail, "prefill-contention").unwrap();
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
    assert!(f.detail.contains("floor 0.8"), "{}", f.detail);
    // A healthy server passes a declared floor.
    assert_eq!(status_of(&fs_pass, "prefill-contention").unwrap().status, Status::Pass, "{}", show(&fs_pass));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_smoke_leaves_out_the_prefill_contention_row() {
    sonde_llm::cliff::set_time_scale_for_tests(0.1);
    let server = start(Mode { token_delay_ms: 1, prefill_us_per_token: 6, ..Default::default() }).await;
    let ctx = Ctx::new(
        common::client(&server, 300.0),
        profile(fast_cliff_profile()),
        false,
        Some(server.state.mode.max_model_len),
    );
    let fs = sonde_llm::cliff::run_cliff(&ctx, true).await;
    assert!(status_of(&fs, "mixed-prefill").is_some(), "{}", show(&fs));
    assert!(status_of(&fs, "prefill-contention").is_none(), "{}", show(&fs));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_that_loses_the_needle_at_depth_fails_n12() {
    let fs = cliff(&["lost_needle"], cliff_profile(), false).await;
    let f = status_of(&fs, "deep-needle").unwrap();
    assert_eq!(f.status, Status::Fail, "{}", show(&fs));
    assert!(f.detail.contains("answer \"0000\""), "{}", f.detail);
    // N14 and the deep reuse are untouched by the needle.
    assert_eq!(status_of(&fs, "deep-prefix-reuse").unwrap().status, Status::Pass, "{}", show(&fs));
}

#[tokio::test(flavor = "multi_thread")]
async fn host_memory_is_reported_and_fails_below_its_floor() {
    // A stand-in for `cat /proc/meminfo` behind command_prefix: 8 GiB available; the second read (after the cliff)
    // shows 512 MiB of swap taken.
    let dir = tempfile::tempdir().unwrap();
    let script = format!(
        "n=$(( $(cat {d}/n 2>/dev/null || echo 0) + 1 )); echo $n > {d}/n; if [ $n -eq 1 ]; then s=4194304; \
         else s=3670016; fi; printf 'MemTotal: 65536000 kB\\nMemAvailable: 8388608 kB\\nSwapTotal: 4194304 kB\\nSwapFree: %s kB\\n' $s",
        d = dir.path().display()
    );
    let mut p = fast_cliff_profile();
    p["telemetry"]["host_memory"] = json!(true);
    p["telemetry"]["command_prefix"] = json!(["sh", "-c", script.clone()]);
    let fs = cliff(&[], p.clone(), false).await;
    let f = status_of(&fs, "host-memory").unwrap();
    assert_eq!(f.status, Status::Warn, "{}", f.detail);
    assert!(f.detail.contains("available 8192 MiB before") && f.detail.contains("swapped 512 MiB"), "{}", f.detail);
    std::fs::remove_file(dir.path().join("n")).unwrap();
    p["telemetry"]["min_host_available_mib"] = json!(16384);
    let (fs_fail, fs_skip) = tokio::join!(cliff(&[], p, false), cliff(&[], fast_cliff_profile(), false));
    assert_eq!(status_of(&fs_fail, "host-memory").unwrap().status, Status::Fail, "{}", show(&fs_fail));
    // Not requested: a SKIP row.
    assert_eq!(status_of(&fs_skip, "host-memory").unwrap().status, Status::Skip, "{}", show(&fs_skip));
}

#[tokio::test(flavor = "multi_thread")]
async fn preemptions_fail_n16() {
    let fs = cliff(&["preempt"], fast_cliff_profile(), false).await;
    let f = status_of(&fs, "telemetry").unwrap();
    assert_eq!(f.status, Status::Fail, "{}", show(&fs));
    assert!(f.detail.contains("preemption"), "{}", f.detail);
}

#[tokio::test(flavor = "multi_thread")]
async fn without_a_window_or_fixed_decode_the_cliff_is_not_passed() {
    // Auto mode, no max_model_len, no ignore_eos: N14 cannot size its long request, and N15's streams stop
    // before the prefill ends. Neither may PASS.
    let fs = cliff(&[], json!({}), true).await;
    assert_eq!(status_of(&fs, "long-concurrency").unwrap().status, Status::Skip, "{}", show(&fs));
    assert_ne!(status_of(&fs, "mixed-prefill").unwrap().status, Status::Pass, "{}", show(&fs));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cacheless_server_still_shows_its_cliff() {
    // Without prefix reuse the long stream prefills again, but before the short streams join: the cliff is
    // measured over pure decode and fails, not hidden behind "incomplete".
    let fs = cliff(&["no_prefix_cache", "cliff_long"], cliff_profile(), false).await;
    let f = status_of(&fs, "long-concurrency").unwrap();
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
}

#[tokio::test(flavor = "multi_thread")]
async fn decode_frozen_past_the_prefill_fails_n15() {
    // The prefill returns at once but decode stays frozen for 3 s: the open gap counts.
    let fs = cliff(&["late_stall"], fast_cliff_profile(), false).await;
    let f = status_of(&fs, "mixed-prefill").unwrap();
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_counter_reset_is_reported_not_passed() {
    let fs = cliff(&["counter_reset"], fast_cliff_profile(), false).await;
    let f = status_of(&fs, "telemetry").unwrap();
    assert_eq!(f.status, Status::Warn, "{}", f.detail);
    assert!(f.detail.contains("went backwards"), "{}", f.detail);
}

#[tokio::test(flavor = "multi_thread")]
async fn no_gpus_seen_is_not_a_healthy_gpu() {
    // A command prefix that runs nothing: nvidia-smi output is empty.
    let mut p = fast_cliff_profile();
    p["telemetry"]["nvidia_smi"] = json!(true);
    p["telemetry"]["command_prefix"] = json!(["true"]);
    let fs = cliff(&[], p, false).await;
    let f = status_of(&fs, "gpu-health").unwrap();
    assert_eq!(f.status, Status::Warn, "{}", f.detail);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_hit_rate_floor_reads_a_warm_turn() {
    let mut p = fast_cliff_profile();
    p["telemetry"]["cache_hit_floor"] = json!(0.8);
    let (fs_pass, fs_fail) = tokio::join!(cliff(&[], p.clone(), false), cliff(&["no_prefix_cache"], p, false));
    let f = status_of(&fs_pass, "telemetry").unwrap();
    assert_eq!(f.status, Status::Pass, "{}", f.detail);
    let f = status_of(&fs_fail, "telemetry").unwrap();
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
}

#[tokio::test(flavor = "multi_thread")]
async fn another_backends_metrics_are_not_this_servers_health() {
    // Found live: a gateway's /metrics belonged to a different server; its zero preemptions read as a PASS.
    let fs = cliff(&["foreign_metrics"], fast_cliff_profile(), false).await;
    let f = status_of(&fs, "telemetry").unwrap();
    assert_eq!(f.status, Status::Warn, "{}", f.detail);
    assert!(f.detail.contains("other models (another-model)"), "{}", f.detail);
}

#[tokio::test(flavor = "multi_thread")]
async fn one_stream_frozen_through_the_prefill_fails_n15() {
    // The others keep their pace, so the p99 stays low and the gap stays under stall_s: still a FAIL.
    let mut p = cliff_profile();
    p["cliff"]["stall_s"] = json!(30.0);
    let fs = cliff(&["one_frozen"], p, false).await;
    let f = status_of(&fs, "mixed-prefill").unwrap();
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
    assert!(f.detail.contains("1 stream(s) produced no token after the prefill ended"), "{}", f.detail);
}

#[tokio::test(flavor = "multi_thread")]
async fn metrics_that_never_saw_the_run_are_not_a_pass() {
    let fs = cliff(&["stale_metrics"], fast_cliff_profile(), false).await;
    let f = status_of(&fs, "telemetry").unwrap();
    assert_eq!(f.status, Status::Warn, "{}", f.detail);
    assert!(f.detail.contains("saw none of the run"), "{}", f.detail);
}

#[tokio::test(flavor = "multi_thread")]
async fn an_alias_reads_the_label_the_profile_names() {
    let mut p = fast_cliff_profile();
    p["telemetry"]["metrics_model"] = json!("another-model");
    let fs = cliff(&["foreign_metrics"], p, false).await;
    assert_eq!(status_of(&fs, "telemetry").unwrap().status, Status::Pass, "{}", show(&fs));
}

#[tokio::test(flavor = "multi_thread")]
async fn mixed_prefill_exits_recovery_promptly_when_streams_resume() {
    // With itl_p99_max_ms = 20_000 ms and test time_scale = 0.1, recovery_s = 2.0 * 20.0 * 0.1 = 4.0 s.
    // Event-driven post-prefill recovery must exit as soon as all decode streams emit a post-prefill frame,
    // without sleeping out the full 4.0 s window.
    sonde_llm::cliff::set_time_scale_for_tests(0.1);
    let server = start(Mode { token_delay_ms: 2, prefill_us_per_token: 6, ..Default::default() }).await;
    let mut p = fast_cliff_profile();
    p["cliff"]["itl_p99_max_ms"] = json!(20_000.0);
    p["cliff"]["long_tokens"] = json!(4000);
    p["cliff"]["prefill_tokens"] = json!(1000);
    p["cliff"]["contention_prefill_tokens"] = json!(1000);
    let ctx = Ctx::new(common::client(&server, 300.0), profile(p), false, Some(server.state.mode.max_model_len));
    let t0 = std::time::Instant::now();
    let fs = sonde_llm::cliff::run_cliff(&ctx, true).await;
    let elapsed = t0.elapsed().as_secs_f64();
    assert_eq!(status_of(&fs, "mixed-prefill").unwrap().status, Status::Pass, "{}", show(&fs));
    assert!(elapsed < 3.0, "mixed-prefill should not sleep the full 4.0s recovery window: {elapsed:.2}s");
}
