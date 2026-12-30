//! Fast qualification optimizations and the combined `sonde-llm qualify` command:
//! - Determinism reuse from `ceiling@c1` (with `token_ids` when supported, fallback on `--no-reuse-determinism` or
//!   `reference_digest`).
//! - `floor-long` prefix reuse from `prefill_cells` (skipping a redundant cold prefill warm-up).
//! - Explicit `--prefill-ramp` skipping small rungs (`4k`/`8k`/`16k`).
//! - Combined `sonde-llm qualify` running `boot-audit` + `gate` (with deferred deep prefill) + `bench --mode qualify`
//!   (with `nvidia-smi` VRAM sampler + `host-memory` around `bench`'s deep prefill ramp), producing 100% publishable
//!   receipts and catching VRAM dips during `bench`'s deep prefill.
//! - Two-command CLI flow `gate --defer-deep-prefill` + `bench --mode qualify --sample-vram --gate-report`.

use super::common;

use std::path::Path;
use std::process::Command;

use common::{MODEL, Mode as Mock, healthy_profile, profile, start};
use serde_json::{Value, json};
use sonde_llm::bench::receipt::Receipt;
use sonde_llm::bench::{BenchOptions, Mode, run_bench};
use sonde_llm::check::Ctx;
use sonde_llm::schema::{GateReport, Status};

struct CliOut {
    code: i32,
    out: String,
}

async fn run_cli(args: &[&str]) -> CliOut {
    let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
    tokio::task::spawn_blocking(move || {
        let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(&args).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        CliOut { code: out.status.code().unwrap_or(-1), out: format!("{}{err}", String::from_utf8_lossy(&out.stdout)) }
    })
    .await
    .unwrap()
}

/// Writes a fake telemetry wrapper script inside `dir` that answers both `nvidia-smi` queries (3-field hardware query
/// and 7-field health query, with an optional VRAM dip on the `dip_on_sample`-th health sample) and `cat /proc/meminfo`.
fn write_fake_telemetry(dir: &Path, dip_on_sample: Option<u32>) -> std::path::PathBuf {
    let script = dir.join("fake-telemetry.sh");
    let dip = dip_on_sample.unwrap_or(0);
    let body = format!(
        r#"#!/bin/sh
dir="{dir}"
cmd="$1"
shift
if [ "$cmd" = "cat" ]; then
    printf "MemTotal:       65536000 kB\nMemAvailable:   32768000 kB\nSwapTotal:       8388608 kB\nSwapFree:        8388608 kB\n"
    exit 0
fi
if [ "$cmd" = "nvidia-smi" ]; then
    case "$1" in
        *memory.free*)
            n=$(( $(cat "$dir/health_calls" 2>/dev/null || echo 0) + 1 ))
            echo "$n" > "$dir/health_calls"
            free1=20000
            if [ "{dip}" -gt 0 ] && [ "$n" -eq "{dip}" ]; then
                free1=500
            fi
            printf "0, Mock GPU, 32768, 20000, 0, 600.00, 0x0\n1, Mock GPU, 32768, %s, 0, 600.00, 0x0\n" "$free1"
            exit 0
            ;;
        *)
            printf "Mock GPU, 32768, 600.00\nMock GPU, 32768, 600.00\n"
            exit 0
            ;;
    esac
fi
exit 1
"#,
        dir = dir.display()
    );
    std::fs::write(&script, body).unwrap();
    script
}

/// Writes a matching JSON argv launcher inside `dir` so gate preflight passes cleanly under `--strict`.
fn write_launcher(dir: &Path) -> std::path::PathBuf {
    let path = dir.join("launcher.json");
    let argv = json!([
        "run",
        "-d",
        "--name",
        "mock",
        "--gpus",
        "all",
        "-v",
        "/tmp/cache/vllm-v1.0.0:/root/.cache",
        "-e",
        "TRITON_CACHE_DIR=/root/.cache/triton",
        "example/vllm:v1.0.0",
        "/model",
        "--served-model-name",
        MODEL,
        "--port",
        "8000",
        "--max-model-len",
        "300000",
        "--max-num-seqs",
        "8",
        "--kv-cache-dtype",
        "fp8",
        "--async-scheduling",
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--limit-mm-per-prompt",
        "{\"image\":33}",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "mock",
        "--reasoning-parser",
        "mock"
    ]);
    std::fs::write(&path, argv.to_string()).unwrap();
    path
}

fn qualify_profile(telemetry_dir: &Path, telemetry_script: &Path) -> Value {
    let mut p = healthy_profile();
    p["cliff"] = json!({
        "long_tokens": 16_000,
        "short_tokens": 200,
        "decode_tokens": 64,
        "prefill_tokens": 2000,
        "contention_prefill_tokens": 2000,
        "stall_s": 1.0,
        "itl_p99_max_ms": 500.0,
        "request": {"ignore_eos": true}
    });
    p["telemetry"] = json!({
        "cache_hit_floor": 0.0,
        "nvidia_smi": true,
        "host_memory": true,
        "min_free_mib": 1024,
        "command_prefix": ["sh", telemetry_script]
    });
    p["bench"] = json!({
        "dataset": concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/bench/prompts.jsonl"),
        "floor_requests_c1": 2,
        "floor_requests": 4,
        "floor_max_tokens": 16,
        "floor_prefix_tokens": 200,
        "floor_deep_tokens": 4000,
        "floor_deep_requests": 2,
        "code_ctx_tokens": 1000,
        "code_gen_tokens": 24,
        "ceiling_rounds": 2,
        "prefill_tokens": 4096,
        "prefill_ramp": [2048, 4096, 8192],
        "prefill_decode_tokens": 8,
        "long_ctx_tokens": 4000,
        "concurrency": [1, 2],
        "request": {"ignore_eos": true}
    });
    let _ = telemetry_dir;
    p
}

fn sent_determinism_prompts(reqs: &[Value]) -> usize {
    reqs.iter()
        .filter(|r| {
            r["messages"]
                .as_array()
                .and_then(|m| m.first())
                .and_then(|m| m["content"].as_str())
                .is_some_and(|s| s.contains("sieve of Eratosthenes"))
        })
        .count()
}

#[tokio::test(flavor = "multi_thread")]
async fn determinism_reuses_ceiling_c1_and_preserves_token_ids_evidence() {
    let p = json!({
        "model": MODEL,
        "bench": {
            "dataset": concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/bench/prompts.jsonl"),
            "floor_requests_c1": 2, "floor_requests": 4, "floor_max_tokens": 16, "floor_prefix_tokens": 200,
            "floor_deep_tokens": 4000, "floor_deep_requests": 2,
            "code_ctx_tokens": 1000, "code_gen_tokens": 24, "ceiling_rounds": 2,
            "prefill_tokens": 4096, "prefill_ramp": [2048, 4096, 8192], "prefill_decode_tokens": 8,
            "long_ctx_tokens": 4000, "concurrency": [1, 2], "request": {"ignore_eos": true}
        }
    });

    // Default sampled qualify (temperature=1.0, top_p=0.95): floor/ceiling/prefill send sampled defaults, while
    // N12 determinism runs its own two greedy (temperature=0) requests so determinism stays genuinely greedy.
    let sampled_server = start(Mock { faults: vec!["gen_token_ids"], token_delay_ms: 10, ..Default::default() }).await;
    let sampled_ctx = Ctx::new(
        common::client(&sampled_server, 120.0),
        profile(p.clone()),
        false,
        Some(sampled_server.state.mode.max_model_len),
    );
    let sampled_run =
        run_bench(&sampled_ctx, &BenchOptions { mode: Mode::Qualify, ..Default::default() }).await.unwrap();
    sampled_run.receipt.validate().unwrap();
    assert_eq!(sampled_run.findings[0].status, Status::Pass, "{}", sampled_run.findings[0].detail);
    let sampled_reqs = sampled_server.state.requests.lock().unwrap().clone();
    assert_eq!(
        sent_determinism_prompts(&sampled_reqs),
        2,
        "sampled qualify must run standalone greedy determinism instead of reusing sampled ceiling@c1"
    );
    assert!(
        sampled_reqs
            .iter()
            .filter(|r| r["max_tokens"].as_u64() == Some(16))
            .all(|r| r["temperature"] == json!(1.0) && r["top_p"] == json!(0.95)),
        "default qualify floor cells must send temperature=1.0 and top_p=0.95"
    );
    assert!(
        sampled_reqs
            .iter()
            .filter(|r| r["messages"]
                .as_array()
                .and_then(|m| m.first())
                .and_then(|m| m["content"].as_str())
                .is_some_and(|s| s.contains("sieve of Eratosthenes")))
            .all(|r| r["temperature"] == json!(0) && r.get("top_p").is_none()),
        "N12 determinism must send greedy temperature=0 without top_p"
    );
    // floor-deep@c1 reused the 8192-token prefill ramp prefix: zero errors, zero cache-miss notes, deep cached prompt!
    let deep = sampled_run.receipt.cell("floor-deep@c1").unwrap();
    assert_eq!((deep.errors, deep.target_tokens), (0, Some(4000)), "{deep:?}");
    assert!(deep.cached_tokens_p50.unwrap_or(0.0) >= 3600.0, "{deep:?}");

    // Explicit greedy profile (temperature=0) with reuse_determinism=true: reuses ceiling@c1 with zero standalone N12 requests.
    let mut p_greedy = p.clone();
    p_greedy["bench"]["request"] = json!({"ignore_eos": true, "temperature": 0});
    let server = start(Mock { faults: vec!["gen_token_ids"], token_delay_ms: 10, ..Default::default() }).await;
    let ctx = Ctx::new(
        common::client(&server, 120.0),
        profile(p_greedy.clone()),
        false,
        Some(server.state.mode.max_model_len),
    );
    let run = run_bench(&ctx, &BenchOptions { mode: Mode::Qualify, ..Default::default() }).await.unwrap();
    run.receipt.validate().unwrap();
    let det = run.receipt.determinism.as_ref().unwrap();
    assert_eq!((det.evidence.as_str(), det.repeat_identical), ("token_ids", true));
    assert_eq!(run.findings.len(), 1);
    assert_eq!(run.findings[0].status, Status::Pass, "{}", run.findings[0].detail);
    let reqs = server.state.requests.lock().unwrap().clone();
    assert_eq!(
        sent_determinism_prompts(&reqs),
        0,
        "greedy profile should reuse ceiling@c1 without extra determinism requests"
    );

    // floor-long@c2 reused the 8192-token prefill ramp prefix: zero errors, zero cache-miss notes, deep prompt!
    let long = run.receipt.cell("floor-long@c2").unwrap();
    assert_eq!(long.errors, 0, "{long:?}");
    assert!(long.long_prompt_tokens.unwrap_or(0.0) >= 3500.0, "{long:?}");
    assert!(long.long_decode_tok_s_p50.is_some_and(|v| v > 0.0), "{long:?}");
    assert!(run.notes.is_empty(), "{:?}", run.notes);

    // Explicit opt-out (reuse_determinism = false): sends the two dedicated determinism requests.
    let server2 = start(Mock::with(&["gen_token_ids"])).await;
    let ctx2 = Ctx::new(
        common::client(&server2, 120.0),
        profile(p_greedy.clone()),
        false,
        Some(server2.state.mode.max_model_len),
    );
    let opts = BenchOptions { mode: Mode::Qualify, reuse_determinism: false, ..Default::default() };
    let run2 = run_bench(&ctx2, &opts).await.unwrap();
    assert_eq!(run2.findings[0].status, Status::Pass);
    let reqs2 = server2.state.requests.lock().unwrap().clone();
    assert_eq!(sent_determinism_prompts(&reqs2), 2, "opt-out must send 2 dedicated determinism requests");

    // Reference digest set: always runs dedicated determinism prompt against the reference.
    let mut p_ref = p_greedy;
    p_ref["bench"]["reference_digest"] = json!(run2.receipt.determinism.as_ref().unwrap().digest);
    let server3 = start(Mock::with(&["gen_token_ids"])).await;
    let ctx3 = Ctx::new(common::client(&server3, 120.0), profile(p_ref), false, Some(server3.state.mode.max_model_len));
    let run3 = run_bench(&ctx3, &BenchOptions { mode: Mode::Qualify, ..Default::default() }).await.unwrap();
    assert_eq!(run3.receipt.determinism.as_ref().unwrap().matches_reference, Some(true));
    assert_eq!(run3.findings[0].status, Status::Pass);
    let reqs3 = server3.state.requests.lock().unwrap().clone();
    assert_eq!(sent_determinism_prompts(&reqs3), 2, "reference_digest must send dedicated determinism requests");
}

#[tokio::test(flavor = "multi_thread")]
async fn qualify_command_produces_publishable_receipt_with_deferred_vram_sampling() {
    // prefill_us_per_token=30 makes the 8192-token prefill ramp take ~250ms so Sampler reliably captures >= 1 sample.
    let server = start(Mock {
        faults: vec!["gen_token_ids"],
        prefill_us_per_token: 40,
        token_delay_ms: 2,
        ..Default::default()
    })
    .await;
    let dir = tempfile::tempdir().unwrap();
    let script = write_fake_telemetry(dir.path(), None);
    let launcher = write_launcher(dir.path());
    let prof_path = dir.path().join("profile.json");
    std::fs::write(&prof_path, qualify_profile(dir.path(), &script).to_string()).unwrap();
    let out_dir = dir.path().join("out");
    let boot_log = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/boot/vllm-cold.log");
    let digest = format!("sha256:{}", "a".repeat(64));

    let res = run_cli(&[
        "qualify",
        "--base-url",
        &server.base,
        "--profile",
        prof_path.to_str().unwrap(),
        "--launcher",
        launcher.to_str().unwrap(),
        "--out-dir",
        out_dir.to_str().unwrap(),
        "--boot-log",
        boot_log.to_str().unwrap(),
        "--image-digest",
        &digest,
        "--prefill-ramp",
        "4k,8k",
        "--no-replay",
    ])
    .await;
    assert_eq!(res.code, 0, "qualify failed:\n{}", res.out);

    // All three artifacts exist in --out-dir.
    assert!(out_dir.join("boot-audit.json").is_file());
    let gate: GateReport = serde_json::from_str(&std::fs::read_to_string(out_dir.join("gate.json")).unwrap()).unwrap();
    let receipt: Receipt =
        serde_json::from_str(&std::fs::read_to_string(out_dir.join("qualify.json")).unwrap()).unwrap();

    // Gate report is PASS, skipped cliff's redundant long-concurrency, and has real measured gpu-health & host-memory.
    assert_eq!(gate.command, "gate");
    assert_eq!(gate.status, Status::Pass, "{:?}", gate.findings);
    assert!(!gate.findings.iter().any(|f| f.id == "long-concurrency"), "cliff should defer long-concurrency");
    let gpu = gate.findings.iter().find(|f| f.layer == "cliff" && f.id == "gpu-health").unwrap();
    assert_eq!(gpu.status, Status::Pass, "{}", gpu.detail);
    let samples = gpu.metrics.as_ref().unwrap()["vram_sampled"]["samples"].as_u64().unwrap();
    assert!(samples >= 1, "gpu-health must have real nvidia-smi samples: {:?}", gpu.metrics);
    let host = gate.findings.iter().find(|f| f.layer == "cliff" && f.id == "host-memory").unwrap();
    assert_eq!(host.status, Status::Pass, "{}", host.detail);

    // Receipt validates, is 100% publishable, carries kv_pool_tokens from --boot-log, and respected --prefill-ramp.
    receipt.validate().unwrap();
    assert!(receipt.unpublishable().is_empty(), "not publishable: {:?}", receipt.unpublishable());
    assert!(receipt.kv_pool_tokens.is_some(), "kv_pool_tokens should come from --boot-log");
    let prefill_ids: Vec<&str> =
        receipt.cells.iter().filter(|c| c.id.starts_with("prefill@")).map(|c| c.id.as_str()).collect();
    assert_eq!(prefill_ids, vec!["prefill@4k", "prefill@8k"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn qualify_catches_vram_dip_during_bench_deep_prefill() {
    let server = start(Mock {
        faults: vec!["gen_token_ids"],
        prefill_us_per_token: 40,
        token_delay_ms: 2,
        ..Default::default()
    })
    .await;
    let dir = tempfile::tempdir().unwrap();
    // Health call 1 = pre-cliff snapshot, call 2 = post-cliff snapshot, call 3 = first sample during bench's prefill!
    let script = write_fake_telemetry(dir.path(), Some(3));
    let launcher = write_launcher(dir.path());
    let prof_path = dir.path().join("profile.json");
    std::fs::write(&prof_path, qualify_profile(dir.path(), &script).to_string()).unwrap();
    let out_dir = dir.path().join("out");
    let digest = format!("sha256:{}", "b".repeat(64));

    let res = run_cli(&[
        "qualify",
        "--base-url",
        &server.base,
        "--profile",
        prof_path.to_str().unwrap(),
        "--launcher",
        launcher.to_str().unwrap(),
        "--out-dir",
        out_dir.to_str().unwrap(),
        "--image-digest",
        &digest,
        "--no-replay",
    ])
    .await;
    assert_eq!(res.code, 1, "VRAM dip during bench deep prefill must fail qualify:\n{}", res.out);

    let gate: GateReport = serde_json::from_str(&std::fs::read_to_string(out_dir.join("gate.json")).unwrap()).unwrap();
    let gpu = gate.findings.iter().find(|f| f.layer == "cliff" && f.id == "gpu-health").unwrap();
    assert_eq!(gpu.status, Status::Fail, "{}", gpu.detail);
    assert!(gpu.detail.contains("GPU 1 free fell to 500 MiB < 1024 during the deep prefill"), "{}", gpu.detail);

    let receipt: Receipt =
        serde_json::from_str(&std::fs::read_to_string(out_dir.join("qualify.json")).unwrap()).unwrap();
    receipt.validate().unwrap();
    assert!(!receipt.unpublishable().is_empty(), "receipt with failed gpu-health must not be publishable");
}

#[tokio::test(flavor = "multi_thread")]
async fn two_command_defer_deep_prefill_and_sample_vram_completes_gate_report() {
    let server = start(Mock {
        faults: vec!["gen_token_ids"],
        prefill_us_per_token: 40,
        token_delay_ms: 2,
        ..Default::default()
    })
    .await;
    let dir = tempfile::tempdir().unwrap();
    let script = write_fake_telemetry(dir.path(), None);
    let launcher = write_launcher(dir.path());
    let prof_path = dir.path().join("profile.json");
    std::fs::write(&prof_path, qualify_profile(dir.path(), &script).to_string()).unwrap();
    let gate_path = dir.path().join("gate.json");
    let receipt_path = dir.path().join("qualify.json");
    let digest = format!("sha256:{}", "c".repeat(64));

    // Step 1: gate --defer-deep-prefill writes deferred WARN placeholders (not prematurely PASS).
    let g = run_cli(&[
        "gate",
        "--base-url",
        &server.base,
        "--profile",
        prof_path.to_str().unwrap(),
        "--launcher",
        launcher.to_str().unwrap(),
        "--defer-deep-prefill",
        "--json-out",
        gate_path.to_str().unwrap(),
    ])
    .await;
    assert_eq!(g.code, 0, "{}", g.out);
    let gate_before: GateReport = serde_json::from_str(&std::fs::read_to_string(&gate_path).unwrap()).unwrap();
    assert_eq!(gate_before.status, Status::Warn);
    let gpu_before = gate_before.findings.iter().find(|f| f.id == "gpu-health").unwrap();
    assert_eq!(gpu_before.status, Status::Warn);
    assert!(gpu_before.detail.contains("--defer-deep-prefill"), "{}", gpu_before.detail);

    // Step 2: bench --mode qualify --sample-vram completes gate.json in place and produces a publishable receipt.
    let b = run_cli(&[
        "bench",
        "--mode",
        "qualify",
        "--base-url",
        &server.base,
        "--profile",
        prof_path.to_str().unwrap(),
        "--sample-vram",
        "--gate-report",
        gate_path.to_str().unwrap(),
        "--image-digest",
        &digest,
        "--receipt-out",
        receipt_path.to_str().unwrap(),
    ])
    .await;
    assert_eq!(b.code, 0, "{}", b.out);

    let gate_after: GateReport = serde_json::from_str(&std::fs::read_to_string(&gate_path).unwrap()).unwrap();
    assert_eq!(gate_after.status, Status::Pass, "{:?}", gate_after.findings);
    let gpu_after = gate_after.findings.iter().find(|f| f.id == "gpu-health").unwrap();
    assert_eq!(gpu_after.status, Status::Pass, "{}", gpu_after.detail);
    assert!(gpu_after.metrics.as_ref().unwrap()["vram_sampled"]["samples"].as_u64().unwrap() >= 1);

    let receipt: Receipt = serde_json::from_str(&std::fs::read_to_string(&receipt_path).unwrap()).unwrap();
    receipt.validate().unwrap();
    assert!(receipt.unpublishable().is_empty(), "not publishable: {:?}", receipt.unpublishable());
}

#[tokio::test(flavor = "multi_thread")]
async fn qualify_aborts_after_live_check_failure_without_running_cliff_or_bench() {
    let server = start(Mock::with(&["gen_token_ids", "tools_as_text"])).await;
    let dir = tempfile::tempdir().unwrap();
    let script = write_fake_telemetry(dir.path(), None);
    let launcher = write_launcher(dir.path());
    let prof_path = dir.path().join("profile.json");
    std::fs::write(&prof_path, qualify_profile(dir.path(), &script).to_string()).unwrap();
    let out_dir = dir.path().join("out");
    let digest = format!("sha256:{}", "d".repeat(64));

    let res = run_cli(&[
        "qualify",
        "--base-url",
        &server.base,
        "--profile",
        prof_path.to_str().unwrap(),
        "--launcher",
        launcher.to_str().unwrap(),
        "--out-dir",
        out_dir.to_str().unwrap(),
        "--image-digest",
        &digest,
        "--no-replay",
    ])
    .await;
    assert_eq!(res.code, 1, "qualify must fail fast when live checks fail:\n{}", res.out);
    assert!(res.out.contains("qualify stopped after live checks"), "{}", res.out);

    let gate: GateReport = serde_json::from_str(&std::fs::read_to_string(out_dir.join("gate.json")).unwrap()).unwrap();
    assert_eq!(gate.status, Status::Fail);
    assert!(
        !gate.findings.iter().any(|f| f.layer == "cliff"),
        "cliff must be skipped after live check failure: {:?}",
        gate.findings
    );
    assert!(!out_dir.join("qualify.json").exists(), "bench receipt must not be written when live checks fail");
    let reqs = server.state.requests.lock().unwrap().clone();
    assert_eq!(sent_determinism_prompts(&reqs), 0, "bench determinism must not run");
}

#[tokio::test(flavor = "multi_thread")]
async fn qualify_continue_on_gate_fail_writes_truthful_gate_and_unpublishable_receipt() {
    let server = start(Mock::with(&["gen_token_ids", "tools_as_text"])).await;
    let dir = tempfile::tempdir().unwrap();
    let script = write_fake_telemetry(dir.path(), None);
    let launcher = write_launcher(dir.path());
    let prof_path = dir.path().join("profile.json");
    std::fs::write(&prof_path, qualify_profile(dir.path(), &script).to_string()).unwrap();
    let out_dir = dir.path().join("out");
    let digest = format!("sha256:{}", "e".repeat(64));

    let res = run_cli(&[
        "qualify",
        "--base-url",
        &server.base,
        "--profile",
        prof_path.to_str().unwrap(),
        "--launcher",
        launcher.to_str().unwrap(),
        "--out-dir",
        out_dir.to_str().unwrap(),
        "--image-digest",
        &digest,
        "--no-replay",
        "--continue-on-gate-fail",
    ])
    .await;
    assert_eq!(res.code, 1, "qualify must still exit 1 when gate failed:\n{}", res.out);
    assert!(res.out.contains("--continue-on-gate-fail"), "{}", res.out);

    let gate: GateReport = serde_json::from_str(&std::fs::read_to_string(out_dir.join("gate.json")).unwrap()).unwrap();
    assert_eq!(gate.status, Status::Fail);
    assert!(gate.findings.iter().any(|f| f.layer == "cliff"), "cliff must run when --continue-on-gate-fail is set");

    let receipt: Receipt =
        serde_json::from_str(&std::fs::read_to_string(out_dir.join("qualify.json")).unwrap()).unwrap();
    assert!(!receipt.cells.is_empty(), "bench cells must be measured");
    assert_eq!(receipt.gates.len(), 1);
    assert_eq!(receipt.gates[0].status, Status::Fail);
    assert!(!receipt.unpublishable().is_empty(), "receipt with failed gate must remain unpublishable until waived");
}

#[tokio::test(flavor = "multi_thread")]
async fn qualify_screen_first_aborts_early_on_regression_without_running_cliff_or_full_bench() {
    let fast_server = start(Mock {
        faults: vec!["gen_token_ids"],
        prefill_us_per_token: 40,
        token_delay_ms: 2,
        ..Default::default()
    })
    .await;
    let dir = tempfile::tempdir().unwrap();
    let script = write_fake_telemetry(dir.path(), None);
    let launcher = write_launcher(dir.path());
    let prof_path = dir.path().join("profile.json");
    std::fs::write(&prof_path, qualify_profile(dir.path(), &script).to_string()).unwrap();
    let base_out = dir.path().join("baseline");
    let digest = format!("sha256:{}", "e".repeat(64));

    let base_res = run_cli(&[
        "qualify",
        "--base-url",
        &fast_server.base,
        "--profile",
        prof_path.to_str().unwrap(),
        "--launcher",
        launcher.to_str().unwrap(),
        "--out-dir",
        base_out.to_str().unwrap(),
        "--image-digest",
        &digest,
        "--no-replay",
    ])
    .await;
    assert_eq!(base_res.code, 0, "baseline qualify failed:\n{}", base_res.out);
    let baseline_json = base_out.join("qualify.json");

    // Candidate is ~6x slower per decode token, so floor@c2 regresses well below -2.0%.
    let slow_server = start(Mock {
        faults: vec!["gen_token_ids"],
        prefill_us_per_token: 40,
        token_delay_ms: 15,
        ..Default::default()
    })
    .await;
    let abort_out = dir.path().join("abort");
    let abort_res = run_cli(&[
        "qualify",
        "--base-url",
        &slow_server.base,
        "--profile",
        prof_path.to_str().unwrap(),
        "--launcher",
        launcher.to_str().unwrap(),
        "--out-dir",
        abort_out.to_str().unwrap(),
        "--image-digest",
        &digest,
        "--no-replay",
        "--screen-first",
        "--baseline",
        baseline_json.to_str().unwrap(),
    ])
    .await;
    assert_eq!(abort_res.code, 3, "screen-first regression must exit 3:\n{}", abort_res.out);
    assert!(abort_res.out.contains("SCREEN_ABORT"), "{}", abort_res.out);

    let abort_report: Value =
        serde_json::from_str(&std::fs::read_to_string(abort_out.join("screen-abort.json")).unwrap()).unwrap();
    assert_eq!(abort_report["status"], "SCREEN_ABORT");
    let screened = abort_report["cells"].as_array().unwrap();
    assert_eq!(screened.len(), 1);
    assert_eq!(screened[0]["id"], "floor@c2");
    assert_eq!(screened[0]["passed"], false);
    assert!(screened[0]["decode_agg_delta_pct"].as_f64().unwrap() < -2.0, "{abort_report}");

    assert!(!abort_out.join("qualify.json").exists(), "qualify.json must not be written on SCREEN_ABORT");
    let gate: GateReport =
        serde_json::from_str(&std::fs::read_to_string(abort_out.join("gate.json")).unwrap()).unwrap();
    assert!(!gate.findings.iter().any(|f| f.layer == "cliff"), "cliff must be skipped on SCREEN_ABORT");

    let reqs = slow_server.state.requests.lock().unwrap().clone();
    assert_eq!(sent_determinism_prompts(&reqs), 0, "determinism must not run on SCREEN_ABORT");
    // Only the screened floor@c2 cell (4 requests with max_tokens=16) ran; floor@c1 and floor-long@c2 were skipped.
    assert_eq!(
        reqs.iter().filter(|r| r["max_tokens"].as_u64() == Some(16)).count(),
        4,
        "only the screened floor@c2 cell should run before SCREEN_ABORT"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn qualify_screen_first_passes_reuses_cells_and_writes_publishable_receipt() {
    let base_server = start(Mock {
        faults: vec!["gen_token_ids"],
        prefill_us_per_token: 40,
        token_delay_ms: 2,
        ..Default::default()
    })
    .await;
    let dir = tempfile::tempdir().unwrap();
    let script = write_fake_telemetry(dir.path(), None);
    let launcher = write_launcher(dir.path());
    let prof_path = dir.path().join("profile.json");
    std::fs::write(&prof_path, qualify_profile(dir.path(), &script).to_string()).unwrap();
    let base_out = dir.path().join("baseline");
    let digest = format!("sha256:{}", "f".repeat(64));

    let base_res = run_cli(&[
        "qualify",
        "--base-url",
        &base_server.base,
        "--profile",
        prof_path.to_str().unwrap(),
        "--launcher",
        launcher.to_str().unwrap(),
        "--out-dir",
        base_out.to_str().unwrap(),
        "--image-digest",
        &digest,
        "--prefill-ramp",
        "4k,8k",
        "--no-replay",
    ])
    .await;
    assert_eq!(base_res.code, 0, "baseline qualify failed:\n{}", base_res.out);
    let baseline_json = base_out.join("qualify.json");

    // Candidate is faster (1ms vs 2ms per token) so it passes the default -2.0% screen guard reliably.
    let cand_server = start(Mock {
        faults: vec!["gen_token_ids"],
        prefill_us_per_token: 40,
        token_delay_ms: 1,
        ..Default::default()
    })
    .await;
    let pass_out = dir.path().join("pass");
    let pass_res = run_cli(&[
        "qualify",
        "--base-url",
        &cand_server.base,
        "--profile",
        prof_path.to_str().unwrap(),
        "--launcher",
        launcher.to_str().unwrap(),
        "--out-dir",
        pass_out.to_str().unwrap(),
        "--image-digest",
        &digest,
        "--prefill-ramp",
        "4k,8k",
        "--no-replay",
        "--screen-first",
        "--baseline",
        baseline_json.to_str().unwrap(),
    ])
    .await;
    assert_eq!(pass_res.code, 0, "screen-first qualify failed:\n{}", pass_res.out);
    assert!(pass_res.out.contains("SCREEN_PASS"), "{}", pass_res.out);
    assert!(!pass_out.join("screen-abort.json").exists());

    let receipt: Receipt =
        serde_json::from_str(&std::fs::read_to_string(pass_out.join("qualify.json")).unwrap()).unwrap();
    receipt.validate().unwrap();
    assert!(receipt.unpublishable().is_empty(), "not publishable: {:?}", receipt.unpublishable());

    let cell_ids: Vec<&str> = receipt.cells.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(
        cell_ids,
        vec![
            "floor@c1",
            "floor@c2",
            "floor-deep@c1",
            "floor-long@c2",
            "ceiling@c1",
            "ceiling@c2",
            "prefill@4k",
            "prefill@8k"
        ]
    );

    // Screened floor@c2 must not be re-measured: short floor-sized requests (max_tokens=16, excluding floor-long's
    // background loop whose resend count varies with wall-clock timing) must match baseline count.
    let count_floor = |reqs: &[Value]| {
        reqs.iter()
            .filter(|r| {
                r["max_tokens"].as_u64() == Some(16)
                    && r["messages"]
                        .as_array()
                        .and_then(|m| m.first())
                        .and_then(|m| m["content"].as_str())
                        .is_some_and(|s| s.len() < 4000)
            })
            .count()
    };
    let cand_reqs = cand_server.state.requests.lock().unwrap().clone();
    let base_reqs = base_server.state.requests.lock().unwrap().clone();
    assert_eq!(
        count_floor(&cand_reqs),
        count_floor(&base_reqs),
        "screened floor@c2 must be reused without duplicate requests"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn qualify_baseline_live_deltas_phase_timings_and_fail_fast_delta_abort() {
    let fast_server = start(Mock {
        faults: vec!["gen_token_ids"],
        prefill_us_per_token: 40,
        token_delay_ms: 2,
        ..Default::default()
    })
    .await;
    let dir = tempfile::tempdir().unwrap();
    let script = write_fake_telemetry(dir.path(), None);
    let launcher = write_launcher(dir.path());
    let prof_path = dir.path().join("profile.json");
    std::fs::write(&prof_path, qualify_profile(dir.path(), &script).to_string()).unwrap();
    let base_out = dir.path().join("baseline");
    let digest = format!("sha256:{}", "a".repeat(64));

    let base_res = run_cli(&[
        "qualify",
        "--base-url",
        &fast_server.base,
        "--profile",
        prof_path.to_str().unwrap(),
        "--launcher",
        launcher.to_str().unwrap(),
        "--out-dir",
        base_out.to_str().unwrap(),
        "--image-digest",
        &digest,
        "--prefill-ramp",
        "4k,8k",
        "--no-replay",
    ])
    .await;
    assert_eq!(base_res.code, 0, "baseline qualify failed:\n{}", base_res.out);
    let baseline_json = base_out.join("qualify.json");

    // 1. Standalone `--baseline` (without `--screen-first`) writes baseline_metric + delta_pct into status.json
    //    and records phase_timings_s in gate.json.
    let cand_out = dir.path().join("with-baseline");
    let status_path = cand_out.join("status.json");
    let with_base_res = run_cli(&[
        "qualify",
        "--base-url",
        &fast_server.base,
        "--profile",
        prof_path.to_str().unwrap(),
        "--launcher",
        launcher.to_str().unwrap(),
        "--out-dir",
        cand_out.to_str().unwrap(),
        "--status-file",
        status_path.to_str().unwrap(),
        "--image-digest",
        &digest,
        "--prefill-ramp",
        "4k,8k",
        "--no-replay",
        "--baseline",
        baseline_json.to_str().unwrap(),
    ])
    .await;
    assert_eq!(with_base_res.code, 0, "baseline-only qualify failed:\n{}", with_base_res.out);
    assert!(with_base_res.out.contains("vs base"), "live progress should include vs base:\n{}", with_base_res.out);
    let snap: Value = serde_json::from_str(&std::fs::read_to_string(&status_path).unwrap()).unwrap();
    assert!(snap["baseline_metric"].as_f64().is_some(), "status.json missing baseline_metric: {snap}");
    assert!(snap["delta_pct"].as_f64().is_some(), "status.json missing delta_pct: {snap}");
    let gate: GateReport = serde_json::from_str(&std::fs::read_to_string(cand_out.join("gate.json")).unwrap()).unwrap();
    for phase in ["preflight", "discovery", "live", "cliff", "bench"] {
        assert!(gate.phase_timings_s.contains_key(phase), "missing phase {phase}: {:?}", gate.phase_timings_s);
    }

    // 2. `--fail-fast-delta -2.0` aborts immediately on the very first regressed cell (`floor@c1`) with exit 3,
    //    writing `fail-fast-abort.json` and skipping remaining bench cells.
    let slow_server = start(Mock {
        faults: vec!["gen_token_ids"],
        prefill_us_per_token: 40,
        token_delay_ms: 15,
        ..Default::default()
    })
    .await;
    let ff_out = dir.path().join("fail-fast");
    let ff_res = run_cli(&[
        "qualify",
        "--base-url",
        &slow_server.base,
        "--profile",
        prof_path.to_str().unwrap(),
        "--launcher",
        launcher.to_str().unwrap(),
        "--out-dir",
        ff_out.to_str().unwrap(),
        "--image-digest",
        &digest,
        "--prefill-ramp",
        "4k,8k",
        "--no-replay",
        "--baseline",
        baseline_json.to_str().unwrap(),
        "--fail-fast-delta",
        "-2.0",
    ])
    .await;
    assert_eq!(ff_res.code, 3, "fail-fast regression must exit 3:\n{}", ff_res.out);
    assert!(ff_res.out.contains("FAIL_FAST_ABORT"), "{}", ff_res.out);
    assert!(!ff_out.join("qualify.json").exists(), "qualify.json must not be written on FAIL_FAST_ABORT");
    let ff_report: Value =
        serde_json::from_str(&std::fs::read_to_string(ff_out.join("fail-fast-abort.json")).unwrap()).unwrap();
    assert_eq!(ff_report["status"], "FAIL_FAST_ABORT");
    let cells = ff_report["cells"].as_array().unwrap();
    assert_eq!(cells.len(), 1, "must abort on the very first regressed cell: {ff_report}");
    assert_eq!(cells[0]["id"], "floor@c1");
    assert_eq!(cells[0]["passed"], false);
}

#[tokio::test(flavor = "multi_thread")]
async fn qualify_screen_first_default_includes_32k_prefill_rung_and_catches_prefill_regression() {
    let fast_pf =
        start(Mock { faults: vec!["gen_token_ids"], prefill_us_per_token: 5, token_delay_ms: 2, ..Default::default() })
            .await;
    let dir = tempfile::tempdir().unwrap();
    let script = write_fake_telemetry(dir.path(), None);
    let launcher = write_launcher(dir.path());
    let prof_path = dir.path().join("profile.json");
    std::fs::write(&prof_path, qualify_profile(dir.path(), &script).to_string()).unwrap();
    let base_out = dir.path().join("base-32k");
    let digest = format!("sha256:{}", "b".repeat(64));

    let base_res = run_cli(&[
        "qualify",
        "--base-url",
        &fast_pf.base,
        "--profile",
        prof_path.to_str().unwrap(),
        "--launcher",
        launcher.to_str().unwrap(),
        "--out-dir",
        base_out.to_str().unwrap(),
        "--image-digest",
        &digest,
        "--prefill-ramp",
        "32k",
        "--no-replay",
    ])
    .await;
    assert_eq!(base_res.code, 0, "baseline 32k qualify failed:\n{}", base_res.out);
    let baseline_json = base_out.join("qualify.json");

    // Same fast decode (so floor@c2 passes!), but 6x slower prefill -> default screen-first catches prefill@32k!
    let slow_pf = start(Mock {
        faults: vec!["gen_token_ids"],
        prefill_us_per_token: 35,
        token_delay_ms: 1,
        ..Default::default()
    })
    .await;
    let abort_out = dir.path().join("abort-pf");
    let abort_res = run_cli(&[
        "qualify",
        "--base-url",
        &slow_pf.base,
        "--profile",
        prof_path.to_str().unwrap(),
        "--launcher",
        launcher.to_str().unwrap(),
        "--out-dir",
        abort_out.to_str().unwrap(),
        "--image-digest",
        &digest,
        "--prefill-ramp",
        "32k",
        "--no-replay",
        "--screen-first",
        "--baseline",
        baseline_json.to_str().unwrap(),
    ])
    .await;
    assert_eq!(abort_res.code, 3, "default screen-first must catch prefill@32k regression:\n{}", abort_res.out);
    let abort_report: Value =
        serde_json::from_str(&std::fs::read_to_string(abort_out.join("screen-abort.json")).unwrap()).unwrap();
    let screened = abort_report["cells"].as_array().unwrap();
    assert_eq!(screened.len(), 2, "expected floor@c2 (PASS) then prefill@32k (FAIL): {abort_report}");
    assert_eq!(screened[0]["id"], "floor@c2");
    assert_eq!(screened[0]["passed"], true);
    assert_eq!(screened[1]["id"], "prefill@32k");
    assert_eq!(screened[1]["passed"], false);
    assert!(screened[1]["prefill_delta_pct"].as_f64().unwrap() < -2.0, "{abort_report}");
}

#[tokio::test(flavor = "multi_thread")]
async fn bench_floor_target_rse_and_ceiling_shared_prefix_lazy_warmup() {
    let server = start(Mock {
        faults: vec!["gen_token_ids"],
        prefill_us_per_token: 40,
        token_delay_ms: 5,
        ..Default::default()
    })
    .await;
    let dir = tempfile::tempdir().unwrap();
    let mut prof = healthy_profile();
    prof["telemetry"] = json!({"nvidia_smi": false, "host_memory": false});
    prof["bench"] = json!({
        "dataset": concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/bench/prompts.jsonl"),
        "floor_requests_c1": 12,
        "floor_requests": 20,
        "floor_max_tokens": 16,
        "floor_prefix_tokens": 100,
        "floor_deep_tokens": 0,
        "code_ctx_tokens": 1000,
        "code_gen_tokens": 24,
        "ceiling_rounds": 1,
        "prefill_ramp": [2048],
        "prefill_decode_tokens": 4,
        "long_ctx_tokens": 2000,
        "concurrency": [1, 2],
        "request": {"ignore_eos": true}
    });
    let prof_path = dir.path().join("profile.json");
    std::fs::write(&prof_path, prof.to_string()).unwrap();
    let out = dir.path().join("receipt.json");

    let res = run_cli(&[
        "bench",
        "--mode",
        "qualify",
        "--base-url",
        &server.base,
        "--profile",
        prof_path.to_str().unwrap(),
        "--no-telemetry",
        "--target-rse",
        "0.15",
        "--ceiling-shared-prefix",
        "--out",
        out.to_str().unwrap(),
    ])
    .await;
    assert_eq!(res.code, 0, "bench failed:\n{}", res.out);

    let receipt: Receipt = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    let fc1 = receipt.cell("floor@c1").expect("floor@c1");
    let fc2 = receipt.cell("floor@c2").expect("floor@c2");
    assert_eq!((fc1.errors, fc2.errors), (0, 0), "notes={:?}", receipt.notes);
    assert!(fc1.requests < 12 && fc1.requests >= 4, "floor@c1 should adaptively stop early: {fc1:?}");
    assert!(fc2.requests < 20 && fc2.requests >= 8, "floor@c2 should adaptively stop early: {fc2:?}");
    assert!(receipt.notes.iter().any(|n| n.contains("floor@c1: adaptive stop after")), "{:?}", receipt.notes);
    assert!(receipt.notes.iter().any(|n| n.contains("floor@c2: adaptive stop after")), "{:?}", receipt.notes);
    assert!(receipt.notes.iter().any(|n| n.contains("--ceiling-shared-prefix")), "{:?}", receipt.notes);

    let cc1 = receipt.cell("ceiling@c1").expect("ceiling@c1");
    let cc2 = receipt.cell("ceiling@c2").expect("ceiling@c2");
    assert_eq!((cc1.errors, cc2.errors), (0, 0), "notes={:?}", receipt.notes);
    assert_eq!(
        receipt.workload.as_ref().and_then(|w| w.get("ceiling.shared_prefix")),
        Some(&json!(true)),
        "workload fingerprint must record shared_prefix"
    );

    // Verify lazy per-level warm-up order (ceiling@c1 decode runs BEFORE prompt 1's warm-up) and shared 75 % base.
    let reqs = server.state.requests.lock().unwrap().clone();
    let ceiling_reqs: Vec<(u64, String)> = reqs
        .iter()
        .filter_map(|r| {
            let content = r["messages"].as_array()?.first()?["content"].as_str()?;
            content
                .contains("Continue this file with the next functions")
                .then(|| (r["max_tokens"].as_u64().unwrap_or(0), content.to_string()))
        })
        .collect();
    let warmups: Vec<(usize, &str)> = ceiling_reqs
        .iter()
        .enumerate()
        .filter_map(|(idx, (mt, txt))| (*mt == 1).then_some((idx, txt.as_str())))
        .collect();
    let c1_decode_idx = ceiling_reqs.iter().position(|(mt, _)| *mt == 24).expect("ceiling@c1 decode request");
    assert_eq!(warmups.len(), 2, "expected 2 ceiling prompt warm-ups (p0 then p1), got {}", warmups.len());
    assert!(
        warmups[0].0 < c1_decode_idx && c1_decode_idx < warmups[1].0,
        "prompt 1 warm-up must run lazily AFTER ceiling@c1 decode: warm0={}, c1_dec={}, warm1={}",
        warmups[0].0,
        c1_decode_idx,
        warmups[1].0
    );
    let (p0, p1) = (warmups[0].1, warmups[1].1);
    let common = p0.bytes().zip(p1.bytes()).take_while(|(x, y)| x == y).count();
    assert!(common * 100 / p0.len().max(1) >= 65, "ceiling prompts should share >=65% prefix: {common}/{}", p0.len());
    assert_ne!(p0, p1, "ceiling prompts must keep distinct per-stream tails");
}

#[tokio::test(flavor = "multi_thread")]
async fn bench_multistream_floor_deep_reuses_ramp_prefix_and_renders_headlines() {
    let server = start(Mock {
        faults: vec!["gen_token_ids"],
        prefill_us_per_token: 20,
        token_delay_ms: 4,
        ..Default::default()
    })
    .await;
    let dir = tempfile::tempdir().unwrap();
    let mut prof = healthy_profile();
    prof["telemetry"] = json!({"nvidia_smi": false, "host_memory": false});
    prof["bench"] = json!({
        "dataset": concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/bench/prompts.jsonl"),
        "floor_requests_c1": 2,
        "floor_requests": 4,
        "floor_max_tokens": 16,
        "floor_prefix_tokens": 100,
        "floor_deep_tokens": 4000,
        "floor_deep_requests": 2,
        "code_ctx_tokens": 800,
        "code_gen_tokens": 16,
        "ceiling_rounds": 1,
        "prefill_ramp": [4096, 8192],
        "prefill_decode_tokens": 4,
        "long_ctx_tokens": 4000,
        "concurrency": [1, 2],
        "request": {"ignore_eos": true}
    });
    let prof_path = dir.path().join("profile.json");
    std::fs::write(&prof_path, prof.to_string()).unwrap();
    let out = dir.path().join("receipt.json");

    let res = run_cli(&[
        "bench",
        "--mode",
        "qualify",
        "--base-url",
        &server.base,
        "--profile",
        prof_path.to_str().unwrap(),
        "--no-telemetry",
        "--floor-deep-concurrency",
        "1,2",
        "--out",
        out.to_str().unwrap(),
    ])
    .await;
    assert_eq!(res.code, 0, "multistream floor-deep bench failed:\n{}", res.out);

    let receipt: Receipt = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    let d1 = receipt.cell("floor-deep@c1").expect("floor-deep@c1");
    let d2 = receipt.cell("floor-deep@c2").expect("floor-deep@c2");
    assert_eq!((d1.errors, d2.errors), (0, 0), "notes={:?}", receipt.notes);
    assert_eq!((d1.concurrency, d2.concurrency), (1, 2));
    assert!(d1.cached_tokens_p50.unwrap_or(0.0) >= 3500.0, "d1 cached={:?}", d1.cached_tokens_p50);
    assert!(d2.cached_tokens_p50.unwrap_or(0.0) >= 3500.0, "d2 cached={:?}", d2.cached_tokens_p50);
    assert!(d2.decode_aggregate_tok_s.is_some(), "floor-deep@c2 must report decode_aggregate_tok_s: {d2:?}");
    assert_eq!(
        receipt.workload.as_ref().and_then(|w| w.get("floor_deep.concurrency")),
        Some(&json!([1, 2])),
        "workload must record floor_deep.concurrency"
    );
    assert!(
        !receipt.notes.iter().any(|n| n.starts_with("floor-deep@") && n.contains("prefix cache did not serve")),
        "floor-deep@c1 and @c2 should both reuse the ramp prefix cleanly: {:?}",
        receipt.notes
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn qualify_reuses_gate_vision_ingest_and_applies_tier2_knobs() {
    let server = start(Mock {
        faults: vec!["gen_token_ids"],
        prefill_us_per_token: 20,
        token_delay_ms: 2,
        ..Default::default()
    })
    .await;
    let dir = tempfile::tempdir().unwrap();
    let script = write_fake_telemetry(dir.path(), None);
    let launcher = write_launcher(dir.path());
    let prof_path = dir.path().join("profile.json");
    let mut prof = qualify_profile(dir.path(), &script);
    // Keep min_images small enough for fast test while still exercising vision ingest reuse.
    prof["min_images"] = json!(4);
    prof["bench"]["floor_requests_c1"] = json!(6);
    prof["bench"]["floor_requests"] = json!(12);
    prof["bench"]["prefill_ramp"] = json!([4096, 8192]);
    prof["bench"]["prefill_decode_tokens"] = json!(6);
    std::fs::write(&prof_path, prof.to_string()).unwrap();

    let out_dir = dir.path().join("tier2-out");
    let digest = format!("sha256:{}", "e".repeat(64));
    let res = run_cli(&[
        "qualify",
        "--base-url",
        &server.base,
        "--profile",
        prof_path.to_str().unwrap(),
        "--launcher",
        launcher.to_str().unwrap(),
        "--out-dir",
        out_dir.to_str().unwrap(),
        "--image-digest",
        &digest,
        "--no-replay",
        "--no-html",
        "--floor-max-tokens",
        "20",
        "--floor-deep-max-tokens",
        "12",
        "--floor-cycles",
        "2",
        "--prefill-decode-min-depth",
        "8k",
        "--target-rse",
        "0.10",
    ])
    .await;
    assert_eq!(res.code, 0, "tier2 qualify failed:\n{}", res.out);

    let receipt: Receipt =
        serde_json::from_str(&std::fs::read_to_string(out_dir.join("qualify.json")).unwrap()).unwrap();
    receipt.validate().unwrap();
    assert!(receipt.unpublishable().is_empty(), "not publishable: {:?}", receipt.unpublishable());

    // T1.1: Vision ingest must be reused from live/image-ingest (2 requests total: 1 cold + 1 warm, never 4).
    let vis = receipt.vision.as_ref().expect("receipt.vision populated from gate live/image-ingest");
    assert_eq!(vis.images, 4);
    let reqs = server.state.requests.lock().unwrap().clone();
    // `image-history` sends min_images + 1 = 5 images (11 messages), while `measure_ingest` sends 4 images (9 messages).
    let ingest_reqs = reqs
        .iter()
        .filter(|r| {
            r["messages"]
                .as_array()
                .filter(|m| m.len() == 9)
                .and_then(|m| m.first())
                .and_then(|m| m["content"].as_array())
                .and_then(|parts| parts.get(1))
                .and_then(|p| p["text"].as_str())
                .is_some_and(|s| s == "Screenshot 1 of the app.")
        })
        .count();
    assert_eq!(ingest_reqs, 2, "bench must reuse gate live/image-ingest instead of sending a second pair");

    // T1.4 + T2.1 + T2.2: Separate floor_max_tokens vs floor_deep_max_tokens, balanced cycles, zero spurious errors.
    let f1 = receipt.cell("floor@c1").expect("floor@c1");
    let f2 = receipt.cell("floor@c2").expect("floor@c2");
    let fd = receipt.cell("floor-deep@c1").expect("floor-deep@c1");
    assert_eq!(f1.max_tokens, Some(20));
    assert_eq!(f2.max_tokens, Some(20));
    assert_eq!(fd.max_tokens, Some(12), "floor-deep@c1 must honor --floor-deep-max-tokens independently");
    assert_eq!((f1.errors, f2.errors, fd.errors), (0, 0, 0), "notes={:?}", receipt.notes);
    assert!(
        !receipt.notes.iter().any(|n| n.contains("time budget exhausted")),
        "adaptive cycle truncation must not report unsent budget errors: {:?}",
        receipt.notes
    );
    // Fixture dataset has 2 categories (writing + reasoning, 2 prompts each -> cycle_len = 4).
    assert_eq!(f2.requests % 4, 0, "floor@c2 must stop on a balanced cycle boundary: {}", f2.requests);

    // T2.4: Shallow rung (<8k) runs max_tokens=1 (pure TTFT), deepest rung (>=8k) runs decode-at-depth (6 tokens).
    let p4 = receipt.cell("prefill@4k").expect("prefill@4k");
    let p8 = receipt.cell("prefill@8k").expect("prefill@8k");
    assert_eq!((p4.max_tokens, p4.decode_tok_s_p50), (Some(1), None), "prefill@4k should skip decode: {p4:?}");
    assert_eq!(p8.max_tokens, Some(6));
    assert!(p8.decode_tok_s_p50.is_some(), "prefill@8k must still measure decode-at-depth: {p8:?}");

    // Workload fingerprint must record the active Tier 2 overrides.
    let wl = receipt.workload.as_ref().expect("workload");
    assert_eq!(wl.get("floor_deep.max_tokens"), Some(&json!(12)));
    assert_eq!(wl.get("prefill.decode_min_depth"), Some(&json!(8192)));
}
