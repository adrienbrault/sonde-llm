//! The binary end to end: each command's exit code and artefacts, against the mock where it needs a server.

use super::common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::{ENGINE, ENGINE_VERSION, MODEL, Mode, healthy_profile, start};
use serde_json::{Value, json};

struct Run {
    code: i32,
    out: String,
    err: String,
}

impl std::fmt::Display for Run {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "exit {}\n--- stdout\n{}--- stderr\n{}", self.code, self.out, self.err)
    }
}

fn run(args: Vec<String>) -> Run {
    let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm"))
        .env("SONDE_LLM_CLIFF_TIME_SCALE", "0.1")
        .args(&args)
        .output()
        .unwrap();
    Run {
        code: out.status.code().unwrap_or(-1),
        out: String::from_utf8_lossy(&out.stdout).into_owned(),
        err: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// A prefill slow enough that a warm turn is measurably faster than a cold one, as in the check tests.
fn checked_mock() -> Mode {
    Mode { token_delay_ms: 1, prefill_us_per_token: 30, ..Default::default() }
}

/// The binary blocks; the mock needs the runtime meanwhile.
async fn run_async(args: &[&str]) -> Run {
    let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
    tokio::task::spawn_blocking(move || run(args)).await.unwrap()
}

fn fixture(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(rel)
}

fn write_json(dir: &Path, name: &str, v: &Value) -> String {
    let p = dir.join(name);
    std::fs::write(&p, serde_json::to_string_pretty(v).unwrap()).unwrap();
    p.to_str().unwrap().to_string()
}

fn sample_receipt() -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture("sample_receipt.json")).unwrap()).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn gate_stops_before_the_server_when_preflight_fails() {
    let server = start(Mode::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let mut p: Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("preflight/profile.json")).unwrap()).unwrap();
    p["concurrency"] = json!(9); // more agents than the launcher's slots
    let profile = write_json(dir.path(), "profile.json", &p);
    let launcher = fixture("preflight/vllm-docker.sh");
    // The smoke runs preflight too when it is given a launcher.
    for smoke in [&[][..], &["--smoke"][..]] {
        let mut args = vec!["gate", "--base-url", &server.base, "--profile", &profile, "--launcher"];
        args.push(launcher.to_str().unwrap());
        args.extend(smoke);
        let r = run_async(&args).await;
        assert_eq!(r.code, 1, "{r}");
        assert!(r.out.contains("gate stopped after preflight"), "{r}");
        assert!(server.state.auth_seen.lock().unwrap().is_empty(), "the server was contacted:\n{r}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn gate_without_a_profile_is_invalid_input() {
    let server = start(Mode::default()).await;
    let r = run_async(&["gate", "--base-url", &server.base]).await;
    assert_eq!(r.code, 2, "{r}");
    assert!(server.state.auth_seen.lock().unwrap().is_empty(), "{r}");
}

#[tokio::test(flavor = "multi_thread")]
async fn gate_runs_check_and_cliff_under_one_report() {
    let server = start(checked_mock()).await;
    let dir = tempfile::tempdir().unwrap();
    let mut p = healthy_profile();
    p["cliff"] = json!({
        "long_tokens": 160_000, "short_tokens": 200, "decode_tokens": 256, "prefill_tokens": 8000,
        "stall_s": 1.0, "itl_p99_max_ms": 500.0, "request": {"ignore_eos": true}
    });
    p["telemetry"] = json!({"cache_hit_floor": 0.0});
    let profile = write_json(dir.path(), "profile.json", &p);
    let report = dir.path().join("gate.json");
    let r =
        run_async(&["gate", "--base-url", &server.base, "--profile", &profile, "--json-out", report.to_str().unwrap()])
            .await;
    assert_eq!(r.code, 0, "{r}");
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!(saved["command"], "gate", "{saved}");
    let ids: Vec<&str> = saved["findings"].as_array().unwrap().iter().filter_map(|f| f["id"].as_str()).collect();
    for id in ["models", "long-concurrency", "mixed-prefill", "telemetry"] {
        assert!(ids.contains(&id), "{id} missing from {ids:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn gate_smoke_runs_its_rows_only_and_is_never_gate_evidence() {
    let server = start(checked_mock()).await;
    let dir = tempfile::tempdir().unwrap();
    let mut p = healthy_profile();
    p["cliff"] = json!({
        "long_tokens": 160_000, "short_tokens": 200, "decode_tokens": 256, "prefill_tokens": 8000,
        "stall_s": 1.0, "itl_p99_max_ms": 500.0, "request": {"ignore_eos": true}
    });
    p["telemetry"] = json!({"cache_hit_floor": 0.0});
    let profile = write_json(dir.path(), "profile.json", &p);
    let report = dir.path().join("smoke.json");
    let r = run_async(&[
        "gate",
        "--smoke",
        "--base-url",
        &server.base,
        "--profile",
        &profile,
        "--json-out",
        report.to_str().unwrap(),
    ])
    .await;
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.lines().last().unwrap().contains("smoke: not the full gate"), "{r}");
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!(saved["command"], "gate --smoke", "{saved}");
    let rows: Vec<&str> = saved["findings"].as_array().unwrap().iter().filter_map(|f| f["id"].as_str()).collect();
    if std::env::var_os("SONDE_LLM_TEST_VERBOSE").is_some() {
        eprintln!("smoke rows {rows:?} in {}s", saved["elapsed_s"]);
    }
    // No launcher: no preflight; no replay; the reduced live set; the cliff layer without prefill-contention.
    let expected = [
        "models",
        "raw-paris",
        "raw-apollo",
        "raw-fib",
        "chat-mult",
        "chat-canberra",
        "chat-reverse",
        "stop-sequence",
        "image-read",
        "prefix-cache",
        "effort-and-reasoning",
        "tools-json",
        "reasoning-history",
        "long-concurrency",
        "deep-prefix-reuse",
        "deep-needle",
        "mixed-prefill",
        "telemetry",
        "gpu-health",
        "host-memory",
    ];
    assert_eq!(rows, expected, "{r}");

    // Attached to a receipt as gate evidence, the smoke report is refused.
    let smoke: sonde_llm::schema::GateReport = serde_json::from_value(saved).unwrap();
    let mut receipt: sonde_llm::bench::receipt::Receipt = serde_json::from_value(sample_receipt()).unwrap();
    receipt.gates = vec![sonde_llm::bench::receipt::GateSummary::from(&smoke)];
    let why = receipt.unpublishable();
    assert_eq!(why.len(), 1, "{why:?}");
    assert!(why[0].contains("no `sonde-llm gate` report") && why[0].contains("--smoke"), "{why:?}");

    // The smoke never replays and always loads the server.
    for flag in ["--replay", "--no-cliff"] {
        let r = run_async(&["gate", "--smoke", flag, "--base-url", &server.base, "--profile", &profile]).await;
        assert_eq!(r.code, 2, "{r}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn bench_writes_a_receipt_that_diff_and_render_read() {
    let server = start(checked_mock()).await;
    let dir = tempfile::tempdir().unwrap();
    let profile = json!({
        "model": MODEL,
        "bench": {
            "dataset": fixture("bench/prompts.jsonl"),
            "floor_requests_c1": 2, "floor_requests": 4, "floor_max_tokens": 16, "floor_prefix_tokens": 200,
            "code_ctx_tokens": 500, "code_gen_tokens": 24, "prefill_tokens": 1000, "long_ctx_tokens": 4000,
            "concurrency": [4, 1], "request": {"ignore_eos": true}
        }
    });
    let profile = write_json(dir.path(), "profile.json", &profile);
    let check_profile = write_json(dir.path(), "check-profile.json", &healthy_profile());
    let gate = dir.path().join("gate.json");
    let gate = gate.to_str().unwrap();
    let checked =
        run_async(&["check", "--base-url", &server.base, "--profile", &check_profile, "--json-out", gate]).await;
    assert_eq!(checked.code, 0, "{checked}");
    let receipt = dir.path().join("receipt.json");
    let digest = format!("sha256:{}", "ab".repeat(32));
    let r = run_async(&[
        "bench",
        "--base-url",
        &server.base,
        "--profile",
        &profile,
        "--mode",
        "qualify",
        "--image-digest",
        &digest,
        "--gate-report",
        gate,
        "--release",
        "r7",
        "--description",
        "New attention kernel ([Verdict][v7])",
        "--receipt-out",
        receipt.to_str().unwrap(),
    ])
    .await;
    assert!(receipt.exists(), "{r}");
    // A check report is attached, but only a full gate qualifies.
    assert!(r.out.contains("not publishable: no `sonde-llm gate` report"), "{r}");
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&receipt).unwrap()).unwrap();
    assert_eq!((saved["mode"].as_str(), saved["recipe"]["image_digest"].as_str()), (Some("qualify"), Some(&*digest)));
    assert_eq!(
        (&saved["recipe"]["release"], &saved["recipe"]["description"]),
        (&json!("r7"), &json!("New attention kernel ([Verdict][v7])"))
    );
    // A label or description a README row cannot hold is refused before the server is asked anything.
    let unwritten = dir.path().join("unwritten.json");
    for (flag, value, why) in [
        ("--release", "r 7", "--release \"r 7\" must be letters"),
        ("--description", "a | b", "--description \"a | b\" must be one non-blank line"),
        ("--description", "two\nlines", "without `|`"),
    ] {
        let args = ["bench", "--base-url", "http://127.0.0.1:9/v1", flag, value, "--receipt-out"];
        let mut args: Vec<String> = args.map(String::from).into();
        args.push(unwritten.to_str().unwrap().into());
        let refused = run(args);
        assert_eq!(refused.code, 2, "{refused}");
        assert!(refused.err.contains(why) && !unwritten.exists(), "{refused}");
    }
    assert_eq!(saved["gates"][0]["status"], "PASS", "{saved}");
    // The receipt names the build `--version` prints and the workload it ran.
    assert_eq!(saved["tool_build"], json!(sonde_llm::schema::TOOL_BUILD), "{saved}");
    assert!(saved["workload"]["sha256"].as_str().is_some_and(|h| h.starts_with("sha256:")), "{saved}");
    let version = run(vec!["--version".into()]);
    assert_eq!(
        version.out.trim(),
        format!("sonde-llm {} ({})", env!("CARGO_PKG_VERSION"), sonde_llm::schema::TOOL_BUILD)
    );

    // The same receipt against itself: no regression, and one workload, so no workload note.
    let path = receipt.to_str().unwrap();
    let same = run(vec!["diff".into(), path.into(), path.into()]);
    assert_eq!(same.code, 0, "{same}");
    assert!(!same.out.contains("WORKLOAD"), "{same}");
    // Every rate halved: a regression in every cell that has one.
    let mut worse = saved.clone();
    for c in worse["cells"].as_array_mut().unwrap() {
        for k in ["decode_tok_s_p50", "decode_aggregate_tok_s", "prefill_tok_s"] {
            if let Some(v) = c[k].as_f64() {
                c[k] = json!(v / 2.0);
            }
        }
    }
    let worse = write_json(dir.path(), "worse.json", &worse);
    let md = dir.path().join("diff.md");
    let regressed = run(vec!["diff".into(), path.into(), worse, "--markdown-out".into(), md.to_str().unwrap().into()]);
    assert_eq!(regressed.code, 1, "{regressed}");
    assert!(md.exists(), "{regressed}");

    #[cfg(feature = "render")]
    {
        let out = dir.path().join("render");
        let rendered =
            run(vec!["render".into(), "--receipt".into(), path.into(), "--out".into(), out.to_str().unwrap().into()]);
        assert_eq!(rendered.code, 0, "{rendered}");
        assert!(rendered.out.lines().count() >= 3, "{rendered}");
        assert!(rendered.out.lines().all(|l| Path::new(l).exists()), "{rendered}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn bench_sweep_prints_its_curve_and_diff_and_render_read_it() {
    let server = start(Mode { load: Some(common::Load::default()), ..Default::default() }).await;
    let dir = tempfile::tempdir().unwrap();
    let profile = json!({
        "model": MODEL,
        "bench": {
            "floor_prefix_tokens": 50, "request": {"ignore_eos": true},
            "sweep": {"levels": [1, 2, 4], "max_tokens": 40, "settle_s": 0.05, "sub_window_s": 0.1, "window_min_s": 0.6,
                      "window_max_s": 1.5}
        }
    });
    let profile = write_json(dir.path(), "profile.json", &profile);
    let receipt = dir.path().join("sweep.json");
    let path = receipt.to_str().unwrap();
    let digest = format!("sha256:{}", "ab".repeat(32));
    let boot = fixture("boot/vllm-cold.log");
    let r = run_async(&[
        "bench",
        "--base-url",
        &server.base,
        "--profile",
        &profile,
        "--mode",
        "sweep",
        "--image-digest",
        &digest,
        "--checkpoint-revision",
        "rev-1",
        "--boot-audit",
        boot.to_str().unwrap(),
        "--receipt-out",
        path,
    ])
    .await;
    // The last level ran out without a bend: a complete curve, exit 0, with the knee above it.
    assert_eq!(r.code, 0, "{r}");
    // The checkpoint made bench record a release manifest, its flags from the boot log's engine-args line.
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&receipt).unwrap()).unwrap();
    let m = &saved["recipe"]["manifest"];
    assert_eq!(
        (m["image_digest"].as_str(), m["checkpoint"]["revision"].as_str()),
        (Some(digest.as_str()), Some("rev-1"))
    );
    assert_eq!(
        m["flags"],
        json!({"source": "boot-audit", "args": {"model_tag": "/model", "tensor_parallel_size": "2"}})
    );
    assert!(r.out.starts_with(" conc window s throughput decode agg stream p50"), "{r}");
    assert!(r.out.contains("tok/s: throughput = every token in the window"), "{r}");
    assert!(r.out.contains("knee not reached at c4 · peak c4") && r.out.contains("stop: levels_exhausted"), "{r}");
    assert!(r.out.trim_end().ends_with(&format!("receipt: {path}")), "{r}");

    let same = run(vec!["diff".into(), path.into(), path.into()]);
    assert_eq!(same.code, 0, "{same}");
    // A halved peak and a sweep that broke off: regressions, exit 1.
    let mut worse: Value = serde_json::from_str(&std::fs::read_to_string(&receipt).unwrap()).unwrap();
    worse["sweep"]["stop_reason"] = json!("budget");
    for l in worse["sweep"]["levels"].as_array_mut().unwrap().iter_mut().filter(|l| l["concurrency"] == 4) {
        l["throughput_tok_s"] = json!(l["throughput_tok_s"].as_f64().unwrap() / 2.0);
    }
    let worse = write_json(dir.path(), "worse.json", &worse);
    let regressed = run(vec!["diff".into(), path.into(), worse]);
    assert_eq!(regressed.code, 1, "{regressed}");
    assert!(regressed.out.contains("sweep peak throughput") && regressed.out.contains("REGRESSION"), "{regressed}");
    assert!(regressed.out.contains("levels_exhausted -> budget"), "{regressed}");
    // Sweeps under other settings measure other things: refused as invalid input, the difference named.
    let mut other: Value = serde_json::from_str(&std::fs::read_to_string(&receipt).unwrap()).unwrap();
    other["sweep"]["settings"]["min_gain"] = json!(0.2);
    let other = write_json(dir.path(), "other.json", &other);
    let refused = run(vec!["diff".into(), path.into(), other]);
    assert_eq!(refused.code, 2, "{refused}");
    assert!(
        refused.err.contains("not comparable") && refused.err.contains("settings.min_gain (0.05 vs 0.2)"),
        "{refused}"
    );

    #[cfg(feature = "render")]
    {
        let out = dir.path().join("render");
        let rendered =
            run(vec!["render".into(), "--receipt".into(), path.into(), "--out".into(), out.to_str().unwrap().into()]);
        assert_eq!(rendered.code, 0, "{rendered}");
        let files: Vec<String> =
            rendered.out.lines().map(|l| Path::new(l).file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(files, ["sweep.svg", "sweep-light.svg", "recipe.md"], "{rendered}");
        // --theme light swaps the canonical file: the light set is `sweep.svg`, the dark one keeps its suffix.
        let light_out = dir.path().join("render-light");
        let light = run(vec![
            "render".into(),
            "--receipt".into(),
            path.into(),
            "--out".into(),
            light_out.to_str().unwrap().into(),
            "--theme".into(),
            "light".into(),
        ]);
        assert_eq!(light.code, 0, "{light}");
        let files: Vec<String> =
            light.out.lines().map(|l| Path::new(l).file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(files, ["sweep.svg", "sweep-dark.svg", "recipe.md"], "{light}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_sweep_that_breaks_off_exits_nonzero() {
    // Errors above two streams: the receipt is written, but an incomplete curve is never a pass.
    let load = common::Load { errors_above: Some(2), ..Default::default() };
    let server = start(Mode { load: Some(load), ..Default::default() }).await;
    let dir = tempfile::tempdir().unwrap();
    let profile = json!({
        "model": MODEL,
        "bench": {
            "floor_prefix_tokens": 50, "request": {"ignore_eos": true},
            "sweep": {"levels": [1, 2, 4], "max_tokens": 40, "settle_s": 0.05, "sub_window_s": 0.1, "window_min_s": 0.6,
                      "window_max_s": 1.5}
        }
    });
    let profile = write_json(dir.path(), "profile.json", &profile);
    let receipt = dir.path().join("sweep.json");
    let path = receipt.to_str().unwrap();
    let args = ["bench", "--base-url", &server.base, "--profile", &profile, "--mode", "sweep", "--receipt-out", path];
    let r = run_async(&args).await;
    assert_eq!(r.code, 1, "{r}");
    assert!(r.out.contains("stop: errors") && receipt.exists(), "{r}");
}

#[test]
fn diff_rejects_a_broken_receipt_as_invalid_input() {
    let dir = tempfile::tempdir().unwrap();
    let mut bad = sample_receipt();
    bad["schema"] = json!("something/else");
    let bad = write_json(dir.path(), "bad.json", &bad);
    let good = fixture("sample_receipt.json");
    let r = run(vec!["diff".into(), good.to_str().unwrap().into(), bad]);
    assert_eq!(r.code, 2, "{r}");
}

#[test]
fn diff_names_a_workload_change_and_still_exits_by_the_numbers() {
    use sonde_llm::bench::receipt::Workload;
    let dir = tempfile::tempdir().unwrap();
    let with = |floor: u64| {
        let mut r = sample_receipt();
        let components = json!({"mode": "qualify", "floor": {"max_tokens": floor}});
        r["workload"] = serde_json::to_value(Workload::new(serde_json::from_value(components).unwrap())).unwrap();
        r
    };
    let base = write_json(dir.path(), "base.json", &with(256));
    let new = write_json(dir.path(), "new.json", &with(512));
    // Equal numbers, another workload: a note, exit 0.
    let changed = run(vec!["diff".into(), base.clone(), new.clone()]);
    assert_eq!(changed.code, 0, "{changed}");
    assert!(changed.out.contains("WORKLOAD CHANGED") && changed.out.contains("floor.max_tokens"), "{changed}");
    // A base that records no workload: a note, exit 0.
    let legacy = write_json(dir.path(), "legacy.json", &sample_receipt());
    let unknown = run(vec!["diff".into(), legacy, new]);
    assert_eq!(unknown.code, 0, "{unknown}");
    assert!(unknown.out.contains("WORKLOAD UNKNOWN"), "{unknown}");
}

#[test]
fn diff_flags_a_gate_row_that_only_the_new_receipt_fails() {
    let dir = tempfile::tempdir().unwrap();
    let base = write_json(dir.path(), "base.json", &sample_receipt());
    let mut new = sample_receipt();
    new["gates"][0]["rows"]
        .as_array_mut()
        .unwrap()
        .push(json!({"layer": "live", "id": "new-check", "need": "N10", "status": "FAIL"}));
    let new = write_json(dir.path(), "new.json", &new);
    let r = run(vec!["diff".into(), base, new]);
    assert_eq!(r.code, 1, "{r}");
    assert!(r.out.contains("new-check") && r.out.contains("REGRESSION"), "{r}");
}

#[test]
fn diff_flags_an_added_cell_whose_requests_failed() {
    let dir = tempfile::tempdir().unwrap();
    let base = write_json(dir.path(), "base.json", &sample_receipt());
    let mut new = sample_receipt();
    let mut added = new["cells"][0].clone();
    added["id"] = json!("ceiling@c16");
    added["kind"] = json!("ceiling");
    added["concurrency"] = json!(16);
    added["errors"] = json!(3);
    new["cells"].as_array_mut().unwrap().push(added);
    let new = write_json(dir.path(), "new.json", &new);
    let r = run(vec!["diff".into(), base, new]);
    assert_eq!(r.code, 1, "{r}");
    assert!(r.out.contains("added cell ceiling@c16") && r.out.contains("failed request(s)"), "{r}");
}

#[test]
fn diff_rejects_a_non_finite_threshold() {
    let dir = tempfile::tempdir().unwrap();
    let base = write_json(dir.path(), "base.json", &sample_receipt());
    let new = write_json(dir.path(), "new.json", &sample_receipt());
    for threshold in ["NaN", "inf", "-inf"] {
        let r = run(vec!["diff".into(), base.clone(), new.clone(), format!("--threshold-pct={threshold}")]);
        assert_eq!(r.code, 2, "{threshold}: {r}");
        assert!(r.err.contains("finite"), "{threshold}: {r}");
    }
}

#[test]
fn publish_and_promote_refuse_an_unqualified_image() {
    let dir = tempfile::tempdir().unwrap();
    let receipt = fixture("sample_receipt.json");
    let receipt = receipt.to_str().unwrap();
    let other = format!("sha256:{}", "ef".repeat(32));
    let record = dir.path().join("publish.json");
    let record = record.to_str().unwrap();
    // No receipt at all.
    let r = run(vec![
        "release".into(),
        "publish".into(),
        "--image-id".into(),
        other.clone(),
        "--repo".into(),
        "example.invalid/x".into(),
        "--record-out".into(),
        record.into(),
    ]);
    assert_eq!(r.code, 2, "{r}");
    // A receipt for another image: refused before docker runs.
    let r = run(vec![
        "release".into(),
        "publish".into(),
        "--image-id".into(),
        other.clone(),
        "--repo".into(),
        "example.invalid/x".into(),
        "--receipt".into(),
        receipt.into(),
        "--record-out".into(),
        record.into(),
        "--docker-host".into(),
        "tcp://127.0.0.1:9".into(),
    ]);
    assert_eq!(r.code, 1, "{r}");
    assert!(r.err.contains("refusing an unqualified image") && r.err.contains("not this image"), "{r}");
    assert!(!Path::new(record).exists());

    // A screen receipt of the right image is still refused for promotion.
    let mut screen = sample_receipt();
    screen["mode"] = json!("screen");
    let screen = write_json(dir.path(), "screen.json", &screen);
    let image = format!("example.invalid/x@{}", screen_digest());
    let r = run(vec![
        "release".into(),
        "promote".into(),
        "--pin-file".into(),
        dir.path().join("pin").to_str().unwrap().into(),
        "--image".into(),
        image,
        "--base-url".into(),
        "http://127.0.0.1:9/v1".into(),
        "--receipt".into(),
        screen,
        "--docker-host".into(),
        "tcp://127.0.0.1:9".into(),
        "--".into(),
        "true".into(),
    ]);
    assert_eq!(r.code, 1, "{r}");
    assert!(r.err.contains("mode screen"), "{r}");
    assert!(!dir.path().join("pin").exists(), "the pin was written:\n{r}");
}

fn manifest(revision: &str) -> sonde_llm::release::manifest::Manifest {
    use sonde_llm::release::manifest::{Checkpoint, FROM_LAUNCHER, Flags, Manifest};
    let flags = Flags::new(FROM_LAUNCHER, [("--max-model-len".to_string(), "4096".to_string())]);
    Manifest::new(&screen_digest(), Checkpoint::new(Some(revision.into()), None).unwrap(), flags).unwrap()
}

/// `release publish --dry-run` of the sample receipt's image against an engine that is not there: qualification is
/// decided before docker is ever reached.
fn publish_with(dir: &Path, receipt: &str, extra: &[&str]) -> Run {
    let record = dir.join("publish.json");
    let mut args: Vec<String> =
        ["release", "publish", "--image-id", &screen_digest(), "--repo", "example.invalid/x"].map(String::from).into();
    args.extend(["--receipt", receipt, "--dry-run", "--docker-host", "tcp://127.0.0.1:9"].map(String::from));
    args.extend(["--record-out".into(), record.to_str().unwrap().into()]);
    args.extend(extra.iter().map(|s| s.to_string()));
    run(args)
}

#[test]
fn a_receipt_qualifies_only_the_manifest_it_measured() {
    let dir = tempfile::tempdir().unwrap();
    let mut with = sample_receipt();
    with["recipe"]["manifest"] = serde_json::to_value(manifest("checkpoint-x")).unwrap();
    let with = write_json(dir.path(), "with.json", &with);
    let x = write_json(dir.path(), "x.json", &serde_json::to_value(manifest("checkpoint-x")).unwrap());
    let y = write_json(dir.path(), "y.json", &serde_json::to_value(manifest("checkpoint-y")).unwrap());

    // Same image, another checkpoint: refused, naming the checkpoint, before docker.
    let r = publish_with(dir.path(), &with, &["--manifest", &y]);
    assert_eq!(r.code, 1, "{r}");
    assert!(r.err.contains("refusing an unqualified image: checkpoint revision"), "{r}");
    assert!(r.err.contains("checkpoint-x") && r.err.contains("checkpoint-y"), "{r}");
    assert!(!dir.path().join("publish.json").exists());
    // The manifest it measured qualifies: past qualification, the absent engine is what fails.
    let r = publish_with(dir.path(), &with, &["--manifest", &x]);
    assert!(!r.err.contains("refusing") && !r.err.contains("WARNING"), "{r}");
    // The receipt binds its manifest: naming none is refused, not judged on the image alone, unless allowed.
    let r = publish_with(dir.path(), &with, &[]);
    assert_eq!(r.code, 1, "{r}");
    assert!(r.err.contains("refusing an unqualified image: the receipt binds a manifest: pass --manifest"), "{r}");
    let r = publish_with(dir.path(), &with, &["--allow-unqualified"]);
    assert!(r.err.contains("WARNING: proceeding unqualified: the receipt binds a manifest"), "{r}");

    // A receipt from before manifests cannot show its checkpoint: refused unless allowed, and the warning names it.
    let legacy = fixture("sample_receipt.json");
    let legacy = legacy.to_str().unwrap();
    let r = publish_with(dir.path(), legacy, &["--manifest", &x]);
    assert_eq!(r.code, 1, "{r}");
    assert!(r.err.contains("records no release manifest"), "{r}");
    let r = publish_with(dir.path(), legacy, &["--manifest", &x, "--allow-unqualified"]);
    assert!(r.err.contains("WARNING: proceeding unqualified: the receipt records no release manifest"), "{r}");

    // A manifest of another image, or an edited one, is an input error that nothing overrides.
    let mut other = manifest("checkpoint-x");
    other.image_digest = format!("sha256:{}", "ef".repeat(32));
    other.sha256 = other.body_sha256();
    let other = write_json(dir.path(), "other.json", &serde_json::to_value(other).unwrap());
    let r = publish_with(dir.path(), &with, &["--manifest", &other, "--allow-unqualified"]);
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("the manifest is for image"), "{r}");
    let mut edited = serde_json::to_value(manifest("checkpoint-x")).unwrap();
    edited["checkpoint"]["revision"] = json!("checkpoint-y");
    let edited = write_json(dir.path(), "edited.json", &edited);
    let r = publish_with(dir.path(), &with, &["--manifest", &edited]);
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("edited"), "{r}");
}

/// The sample receipt with its full gate failing on `live/chat-canberra` and, with `second`, on `cliff/telemetry`;
/// returns its path and the sha256 of its file.
fn failing_receipt(dir: &Path, name: &str, second: bool) -> (String, String) {
    use sha2::Digest;
    let mut r = sample_receipt();
    let g = &mut r["gates"][0];
    (g["status"], g["counts"]["fail"]) = (json!("FAIL"), json!(1 + u32::from(second)));
    let row = json!({"layer": "live", "id": "chat-canberra", "need": "N12", "status": "FAIL"});
    g["rows"].as_array_mut().unwrap().push(row);
    if second {
        g["rows"][3]["status"] = json!("FAIL");
    }
    let path = write_json(dir, name, &r);
    (path.clone(), hex::encode(sha2::Sha256::digest(std::fs::read(&path).unwrap())))
}

/// `release publish --dry-run` of the sample receipt's image with a stand-in `docker` on PATH that resolves every
/// reference to that image, so a qualified publication completes and writes its record.
fn publish_dry(dir: &Path, receipt: &str, extra: &[&str]) -> Run {
    let bin = dir.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let docker = bin.join("docker");
    std::fs::write(
        &docker,
        format!("#!/bin/sh\ncase \"$*\" in *\"image inspect\"*) echo {} ;; esac\n", screen_digest()),
    )
    .unwrap();
    std::fs::set_permissions(&docker, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    let record = dir.join("publish.json");
    let mut args: Vec<String> =
        ["release", "publish", "--image-id", &screen_digest(), "--repo", "example.invalid/x"].map(String::from).into();
    args.extend(["--receipt", receipt, "--dry-run", "--record-out", record.to_str().unwrap()].map(String::from));
    args.extend(extra.iter().map(|s| s.to_string()));
    let path = format!("{}:{}", bin.display(), std::env::var("PATH").unwrap_or_default());
    let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm"))
        .env("SONDE_LLM_CLIFF_TIME_SCALE", "0.1")
        .args(&args)
        .env("PATH", path)
        .output()
        .unwrap();
    Run {
        code: out.status.code().unwrap_or(-1),
        out: String::from_utf8_lossy(&out.stdout).into_owned(),
        err: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

#[cfg(unix)]
#[test]
fn a_waiver_clears_exactly_its_row_and_is_recorded_beside_the_receipt() {
    let dir = tempfile::tempdir().unwrap();
    let (receipt, sha) = failing_receipt(dir.path(), "qualify.json", false);
    let sidecar = dir.path().join("qualify.waivers.json");
    let record = dir.path().join("publish.json");
    let spec = format!("{sha}:chat-canberra");
    let reason = "a bold near-tie on one known answer, accepted";

    let r = publish_dry(dir.path(), &receipt, &[]);
    assert_eq!(r.code, 1, "{r}");
    assert!(r.err.contains("refusing an unqualified image: the gate report is FAIL"), "{r}");
    // Each mismatch is invalid input, named, and nothing is recorded.
    let (wrong, passing, absent) =
        (format!("{}:chat-canberra", "0".repeat(64)), format!("{sha}:reasoning-history"), format!("{sha}:no-such"));
    let refused = [
        (vec!["--waive", spec.as_str()], "has no --reason"),
        (vec!["--waive", &wrong, "--reason", reason], "no given receipt has that sha256"),
        (vec!["--waive", &passing, "--reason", reason], "records live/reasoning-history as PASS, not FAIL"),
        (vec!["--waive", &absent, "--reason", reason], "records no gate row"),
    ];
    for (extra, want) in refused {
        let r = publish_dry(dir.path(), &receipt, &extra);
        assert_eq!(r.code, 2, "{extra:?}: {r}");
        assert!(r.err.contains(want), "{extra:?}: {r}");
        assert!(!sidecar.exists() && !record.exists(), "{extra:?}: {r}");
    }

    // The exact row: published, the waiver in the record and beside the receipt, the receipt untouched.
    let before = std::fs::read(&receipt).unwrap();
    let r = publish_dry(dir.path(), &receipt, &["--waive", &spec, "--reason", reason]);
    assert_eq!(r.code, 0, "{r}");
    assert!(r.err.contains(&format!("waived live/chat-canberra (the receipt keeps its FAIL): {reason}")), "{r}");
    let rec: Value = serde_json::from_slice(&std::fs::read(&record).unwrap()).unwrap();
    let w = &rec["waivers"][0];
    assert_eq!((w["receipt_sha256"].as_str(), w["check"].as_str()), (Some(sha.as_str()), Some("live/chat-canberra")));
    assert_eq!((w["reason"].as_str(), w["command"].as_str()), (Some(reason), Some("release publish")));
    let side: Value = serde_json::from_slice(&std::fs::read(&sidecar).unwrap()).unwrap();
    assert_eq!((side["schema"].as_str(), &side["waivers"][0]), (Some("sonde-llm/waivers/v1"), w));
    assert_eq!(std::fs::read(&receipt).unwrap(), before, "the FAIL stays in the receipt");

    // A second FAIL row that is not waived still refuses, and nothing is recorded for it.
    let (two, sha2) = failing_receipt(dir.path(), "two.json", true);
    let r = publish_dry(dir.path(), &two, &["--waive", &format!("{sha2}:chat-canberra"), "--reason", reason]);
    assert_eq!(r.code, 1, "{r}");
    assert!(r.err.contains("the gate report is FAIL beyond the waived live/chat-canberra"), "{r}");
    assert!(!dir.path().join("two.waivers.json").exists());
}

#[test]
fn release_manifest_takes_flags_from_evidence_first() {
    let dir = tempfile::tempdir().unwrap();
    let ckpt = dir.path().join("ckpt");
    std::fs::create_dir(&ckpt).unwrap();
    std::fs::write(ckpt.join("config.json"), "{}").unwrap();
    let argv = write_json(dir.path(), "argv.json", &json!(["vllm", "serve", "/model", "--port", "8000", "-tp", "2"]));
    let out = dir.path().join("manifest.json");
    let digest = screen_digest();
    let base = |extra: &[&str]| {
        let mut a: Vec<String> = ["release", "manifest", "--image-digest", &digest].map(String::from).into();
        a.extend(["--checkpoint-dir", ckpt.to_str().unwrap(), "--out", out.to_str().unwrap()].map(String::from));
        a.extend(extra.iter().map(|s| s.to_string()));
        run(a)
    };
    let boot = fixture("boot/vllm-cold.log");
    let r = base(&["--boot-audit", boot.to_str().unwrap(), "--launcher", &argv]);
    assert_eq!(r.code, 0, "{r}");
    let m = sonde_llm::release::manifest::Manifest::read(&out).unwrap();
    assert_eq!(m.flags.source, "boot-audit");
    assert_eq!(m.checkpoint.files[0].path, "config.json");
    assert_eq!(m.checkpoint.revision, None);
    // A boot log without the engine's args line: the launcher's flags, the listener's port left out.
    let r = base(&["--boot-audit", fixture("boot/tabbyapi.log").to_str().unwrap(), "--launcher", &argv]);
    assert_eq!(r.code, 0, "{r}");
    let m = sonde_llm::release::manifest::Manifest::read(&out).unwrap();
    assert_eq!(m.flags.source, "launcher");
    assert_eq!(m.flags.args.keys().collect::<Vec<_>>(), ["tensor_parallel_size"]);
    // No flags at all, or no checkpoint: nothing written, exit 2.
    std::fs::remove_file(&out).unwrap();
    let r = base(&[]);
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("needs the serving flags") && !out.exists(), "{r}");
    let r = run(["release", "manifest", "--image-digest", &digest, "--launcher", &argv].map(String::from).into());
    assert_eq!(r.code, 2, "{r}");
    // A log spanning two boots: which boot's flags the image ran is not one, and the launcher does not stand in.
    let two = dir.path().join("two-boots.log");
    let line = |len: u32| format!("INFO 01-15 10:00:00 [utils.py:1] non-default args: {{'max_model_len': {len}}}\n");
    std::fs::write(&two, line(1) + &line(2)).unwrap();
    let r = base(&["--boot-audit", two.to_str().unwrap(), "--launcher", &argv]);
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("boots in one log") && r.err.contains("pass the log of one boot"), "{r}");
    assert!(!out.exists(), "{r}");
    // A possible credential in the boot log: its name is bound, its value never written.
    let keyed = dir.path().join("keyed.log");
    let line = "INFO 01-15 10:00:00 [utils.py:1] non-default args: {'max_model_len': 1, 'api_key': 'sekrit-1', \
                'admin_token': 'sekrit-2'}\n";
    std::fs::write(&keyed, line).unwrap();
    let r = base(&["--boot-audit", keyed.to_str().unwrap()]);
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("withheld as possible credentials, by name only: admin_token"), "{r}");
    let text = std::fs::read_to_string(&out).unwrap();
    assert!(!text.contains("sekrit"), "{text}");
    let m = sonde_llm::release::manifest::Manifest::read(&out).unwrap();
    assert_eq!(m.flags.withheld, ["admin_token"], "the server's own api_key is placement, not recorded");
}

fn screen_digest() -> String {
    sample_receipt()["recipe"]["image_digest"].as_str().unwrap().to_string()
}

#[test]
fn hygiene_exit_codes() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "nothing here\n").unwrap();
    let deny = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(deny.path(), "example-internal\n").unwrap();
    let args = |root: &Path| -> Vec<String> {
        vec![
            "hygiene".into(),
            root.to_str().unwrap().into(),
            "--deny-file".into(),
            deny.path().to_str().unwrap().into(),
        ]
    };
    let empty = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(empty.path(), "# nothing yet\n\n").unwrap();
    let no_patterns = run(vec![
        "hygiene".into(),
        dir.path().to_str().unwrap().into(),
        "--deny-file".into(),
        empty.path().to_str().unwrap().into(),
    ]);
    assert_eq!(no_patterns.code, 2, "{no_patterns}");
    let clean = run(args(dir.path()));
    assert_eq!(clean.code, 0, "{clean}");
    assert!(clean.out.starts_with("HYGIENE_OK"), "{clean}");
    std::fs::write(dir.path().join("b.txt"), "one\nhost example-internal\n").unwrap();
    let dirty = run(args(dir.path()));
    assert_eq!(dirty.code, 1, "{dirty}");
    assert_eq!(dirty.out.trim(), "b.txt:2: deny-file pattern 1", "{dirty}");
}

#[tokio::test(flavor = "multi_thread")]
async fn measure_writes_a_block_and_its_frames_that_only_verdict_reads() {
    // Slow enough steps that a host's timer noise does not bunch the frames into a void cell (the retry's threshold).
    let load = common::Load { token_ms: 10.0, slowdown: 0.0, ..Default::default() };
    let server = start(Mode { load: Some(load), ..Default::default() }).await;
    let dir = tempfile::tempdir().unwrap();
    // nvidia-smi answered by a stand-in through the command prefix: one GPU at a 575 W limit.
    let gpu = "echo '0, Example GPU, 32607, 575.00, 120.50, 45, 2100, 14001, 0x0000000000000000'";
    let mut profile = json!({
        "model": MODEL,
        "telemetry": {"nvidia_smi": true, "command_prefix": ["sh", "-c", gpu]},
        "bench": {
            "request": {"ignore_eos": true}, "continuous_usage": true,
            "shapes": [{"id": "decode@c2", "concurrency": 2, "context_tokens": 100, "content": "code",
                        "answer_tokens": 64, "passes": 2}]
        }
    });
    let path = write_json(dir.path(), "profile.json", &profile);
    let receipt = dir.path().join("b1-base.json");
    let raw = dir.path().join("b1-base.jsonl");
    let (receipt_s, raw_s) = (receipt.to_str().unwrap(), raw.to_str().unwrap());
    let args = |profile: &str| {
        [
            "measure",
            "--base-url",
            &server.base,
            "--profile",
            profile,
            "--seed",
            "7",
            "--block",
            "1",
            "--arm",
            "base",
            "--class",
            "identical",
            "--boot-id",
            "boot-a",
            "--receipt-out",
            receipt_s,
            "--raw-out",
            raw_s,
        ]
        .map(str::to_string)
        .to_vec()
    };
    let r = tokio::task::spawn_blocking({
        let a = args(&path);
        move || run(a)
    })
    .await
    .unwrap();
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.starts_with("shape ") && r.out.contains("decode@c2"), "{r}");
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&receipt).unwrap()).unwrap();
    assert_eq!((saved["mode"].as_str(), saved["cells"].as_array().map(Vec::len)), (Some("measure"), Some(0)));
    let block = &saved["measure"];
    assert_eq!(
        (block["seed"].as_str(), block["block"].as_u64(), block["class"].as_str()),
        (Some("7"), Some(1), Some("identical"))
    );
    assert_eq!(block["boot"], json!({"id": "boot-a", "source": "argument"}));
    assert_eq!(block["key"]["power_limits_w"], json!([575.0]));
    assert_eq!(
        (block["gpu_before"][0]["sm_clock_mhz"].as_f64(), block["gpu_after"].as_array().map(Vec::len)),
        (Some(2100.0), Some(1))
    );
    assert_eq!(saved["hardware"]["gpus"][0]["name"], "Example GPU");
    let shape = &block["shapes"][0];
    assert_eq!(shape["passes"].as_array().unwrap().len(), 2, "{shape}");
    assert!(shape["summary"]["step_ms"].as_f64().is_some_and(|v| v > 0.0), "{shape}");
    // One JSON line per timed request: two passes of two streams, every output frame.
    let lines: Vec<Value> =
        std::fs::read_to_string(&raw).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), 4);
    for l in &lines {
        assert_eq!((l["shape"].as_str(), l["frames_s"].as_array().map(Vec::len)), (Some("decode@c2"), Some(64)), "{l}");
        assert_eq!(l["step_tokens"].as_array().map(Vec::len), Some(64), "{l}");
    }

    // A block pairs only with a block, through verdict: diff and render refuse it as input.
    let diffed = run(vec!["diff".into(), receipt_s.into(), receipt_s.into()]);
    assert_eq!(diffed.code, 2, "{diffed}");
    assert!(diffed.err.contains("sonde-llm verdict"), "{diffed}");
    #[cfg(feature = "render")]
    {
        let out = dir.path().join("render");
        let rendered = run(vec![
            "render".into(),
            "--receipt".into(),
            receipt_s.into(),
            "--out".into(),
            out.to_str().unwrap().into(),
        ]);
        assert_eq!(rendered.code, 2, "{rendered}");
        assert!(rendered.err.contains("sonde-llm verdict"), "{rendered}");
    }

    // No forced length: the shape is unmeasured, the receipt still written, and the run exits 1.
    profile["bench"]["request"] = json!({});
    let path = write_json(dir.path(), "short.json", &profile);
    let r = tokio::task::spawn_blocking({
        let a = args(&path);
        move || run(a)
    })
    .await
    .unwrap();
    assert_eq!(r.code, 1, "{r}");
    assert!(r.out.contains("unmeasured: warm-up pass") && receipt.exists(), "{r}");
    // A profile without shapes is invalid input.
    let none = write_json(dir.path(), "none.json", &json!({"model": MODEL}));
    let r = tokio::task::spawn_blocking({
        let a = args(&none);
        move || run(a)
    })
    .await
    .unwrap();
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("bench.shapes lists no shape"), "{r}");
}

#[tokio::test(flavor = "multi_thread")]
async fn kl_records_compares_scores_and_travels_with_a_receipt() {
    let (reference, shifted) =
        (start(Mode::default()).await, start(Mode { faults: vec!["kl_shift"], ..Default::default() }).await);
    let dir = tempfile::tempdir().unwrap();
    let path = |n: &str| dir.path().join(n).to_str().unwrap().to_string();
    let (ref_rec, same_rec, cand_rec) = (path("ref.json"), path("same.json"), path("cand.json"));
    for (server, out) in [(&reference, &ref_rec), (&reference, &same_rec), (&shifted, &cand_rec)] {
        let r = run_async(&["kl", "record", "--base-url", &server.base, "--top-logprobs", "8", "--out", out]).await;
        assert_eq!(r.code, 0, "{r}");
        assert!(r.out.contains("method prompt_logprobs, top-8"), "{r}");
    }
    let rec: Value = serde_json::from_str(&std::fs::read_to_string(&ref_rec).unwrap()).unwrap();
    assert_eq!((rec["schema"].as_str(), rec["items"].as_array().unwrap().len()), (Some("sonde-llm/kl/v1"), 16));
    assert_eq!(
        rec["corpus_sha256"].as_str(),
        Some(sonde_llm::kl::preset_sha256(sonde_llm::kl::CorpusPreset::Extended).as_str())
    );
    // Every scored position names its token (IDs from /tokenize), its logprob and eight alternatives.
    let p = &rec["items"][0]["positions"][1];
    assert!(p["id"].is_u64() && p["logprob"].is_f64() && p["top"].as_array().unwrap().len() == 8, "{p}");

    // The same server against itself: zero divergence, within the thresholds.
    let r = run_async(&["kl", "compare", &ref_rec, &same_rec, "--max-kl", "0.001", "--min-top1", "0.99"]).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("mean KL 0.0000 nats") && r.out.contains("top-1 agreement 100.00 %"), "{r}");
    assert!(r.out.trim_end().ends_with("PASS: within the thresholds (need N12)"), "{r}");

    // A candidate whose top two swap at every fourth token: diverges, and fails a top-1 floor.
    let report = path("kl.json");
    let r = run_async(&["kl", "compare", &ref_rec, &cand_rec, "--min-top1", "0.9", "--json-out", &report]).await;
    if std::env::var_os("SONDE_LLM_TEST_VERBOSE").is_some() {
        eprintln!("{r}");
    }
    assert_eq!(r.code, 1, "{r}");
    assert!(r.out.contains("breach: top-1 agreement") && r.out.contains("KL 0."), "{r}");
    let cmp: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    let top1 = cmp["top1_agreement"].as_f64().unwrap();
    assert!((0.7..0.8).contains(&top1) && cmp["mean_kl"].as_f64().unwrap() > 0.0, "{cmp}");
    assert_eq!(cmp["worst"].as_array().unwrap().len(), 5, "{cmp}");
    // `score` records and compares in one step, the way the reference was recorded.
    let r = run_async(&["kl", "score", "--ref", &ref_rec, "--base-url", &shifted.base, "--max-kl", "10"]).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("top-8 by token_id"), "{r}");

    // Another tokenization, or another corpus: not comparable (exit 2).
    let mut other = rec.clone();
    other["items"][0]["positions"][3]["id"] = json!(1);
    let other_rec = write_json(dir.path(), "other.json", &other);
    let r = run_async(&["kl", "compare", &ref_rec, &other_rec]).await;
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("tokenized differently"), "{r}");
    other["corpus_sha256"] = json!("sha256:00");
    let other_rec = write_json(dir.path(), "other.json", &other);
    assert_eq!(run_async(&["kl", "compare", &ref_rec, &other_rec]).await.code, 2);

    // The report travels with a receipt.
    let profile = json!({
        "model": MODEL,
        "bench": {"floor_prefix_tokens": 50, "request": {"ignore_eos": true},
                  "sweep": {"levels": [1], "max_tokens": 20, "settle_s": 0.05, "sub_window_s": 0.1, "window_min_s": 0.3,
                            "window_max_s": 0.6}}
    });
    let profile = write_json(dir.path(), "profile.json", &profile);
    let receipt = path("receipt.json");
    let r = run_async(&[
        "bench",
        "--base-url",
        &shifted.base,
        "--profile",
        &profile,
        "--mode",
        "sweep",
        "--kl-report",
        &report,
        "--receipt-out",
        &receipt,
    ])
    .await;
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&receipt).unwrap()).unwrap();
    // A bare path is the report named `kl`; the legacy single field is no longer written.
    let first = &saved["kl_reports"][0];
    assert_eq!((first["name"].as_str(), first["top1_agreement"].as_f64()), (Some("kl"), Some(top1)), "{r}");
    assert_eq!((&first["status"], saved.get("kl")), (&json!("FAIL"), None), "{saved}");
    assert!(saved["notes"].to_string().contains("the KL report kl names no image digest"), "{saved}");
    // Several named reports attach in order; a name given twice is refused before anything is measured.
    let named = |args: &[&str]| {
        let mut a = vec!["bench", "--base-url", &shifted.base, "--profile", &profile, "--mode", "sweep"];
        a.extend_from_slice(args);
        a.extend(["--receipt-out", &receipt]);
        a.into_iter().map(String::from).collect::<Vec<_>>()
    };
    let (bf16, kv) = (format!("bf16={report}"), format!("bf16-kv={report}"));
    let r =
        run_async(&named(&["--kl-report", &bf16, "--kl-report", &kv]).iter().map(String::as_str).collect::<Vec<_>>())
            .await;
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&receipt).unwrap()).unwrap();
    let names: Vec<&str> =
        saved["kl_reports"].as_array().unwrap().iter().map(|k| k["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["bf16", "bf16-kv"], "{r}");
    let dup = named(&["--kl-report", &bf16, "--kl-report", &format!("bf16={report}")]);
    let r = run_async(&dup.iter().map(String::as_str).collect::<Vec<_>>()).await;
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("--kl-report bf16 is given twice"), "{r}");
    // An invalid name is reported as such, not as a missing file.
    let bad = format!("bad name={report}");
    let r = run_async(&named(&["--kl-report", &bad]).iter().map(String::as_str).collect::<Vec<_>>()).await;
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("\"bad name\" is not a report name"), "{r}");
    // A report of another image is refused; one of this image attaches without that note.
    let (scored, served) = (format!("sha256:{}", "aa".repeat(32)), format!("sha256:{}", "bb".repeat(32)));
    let tied = path("tied.json");
    let r = run_async(&[
        "kl",
        "score",
        "--ref",
        &ref_rec,
        "--base-url",
        &shifted.base,
        "--image-digest",
        &scored,
        "--json-out",
        &tied,
    ])
    .await;
    assert_eq!(r.code, 0, "{r}");
    let bench = |digest: String| {
        let (base, profile, tied, receipt) = (shifted.base.clone(), profile.clone(), tied.clone(), receipt.clone());
        async move {
            run_async(&[
                "bench",
                "--base-url",
                &base,
                "--profile",
                &profile,
                "--mode",
                "sweep",
                "--image-digest",
                &digest,
                "--kl-report",
                &tied,
                "--receipt-out",
                &receipt,
            ])
            .await
        }
    };
    let r = bench(served).await;
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("scored image"), "{r}");
    bench(scored).await;
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&receipt).unwrap()).unwrap();
    assert!(
        saved["kl_reports"][0]["candidate_image_digest"].is_string()
            && !saved["notes"].to_string().contains("names no image"),
        "{saved}"
    );
    // A reference of another corpus is refused before anything is recorded.
    let mut old = rec.clone();
    old["corpus_sha256"] = json!("sha256:00");
    let old_rec = write_json(dir.path(), "old.json", &old);
    let r = run_async(&["kl", "score", "--ref", &old_rec, "--base-url", &shifted.base]).await;
    assert_eq!(r.code, 2, "{r}");
    // A gate report is no KL report.
    let not_kl = write_json(dir.path(), "gate.json", &json!({"schema": "x"}));
    let r = run_async(&["bench", "--base-url", &shifted.base, "--kl-report", &not_kl, "--receipt-out", &receipt]).await;
    assert_eq!(r.code, 2, "{r}");
}

fn gzip(bytes: &[u8]) -> Vec<u8> {
    use std::io::Write;
    let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    e.write_all(bytes).unwrap();
    e.finish().unwrap()
}

fn gunzip(bytes: &[u8]) -> Vec<u8> {
    use std::io::Read;
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(bytes).read_to_end(&mut out).unwrap();
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn kl_score_and_compare_read_the_same_legacy_and_gzip_references() {
    let (reference, untouched) = (start(Mode::default()).await, start(Mode::default()).await);
    let dir = tempfile::tempdir().unwrap();
    let path = |n: &str| dir.path().join(n).to_str().unwrap().to_string();
    // A `.gz` out path writes gzip, which both readers take as it is.
    let zipped = path("ref.json.gz");
    let r = run_async(&["kl", "record", "--base-url", &reference.base, "--top-logprobs", "8", "--out", &zipped]).await;
    assert_eq!(r.code, 0, "{r}");
    let bytes = std::fs::read(&zipped).unwrap();
    assert!(bytes.starts_with(&[0x1f, 0x8b]), "not gzip");
    let r = run_async(&["kl", "compare", &zipped, &zipped]).await;
    assert_eq!(r.code, 0, "{r}");
    // A pre-rename record, gzipped under a plain name: recognised by content, accepted by score and compare alike.
    let mut rec: Value = serde_json::from_slice(&gunzip(&bytes)).unwrap();
    rec["schema"] = json!("serve-kit/kl/v1");
    let legacy = path("legacy.json");
    std::fs::write(&legacy, gzip(&serde_json::to_vec(&rec).unwrap())).unwrap();
    let report = path("kl.json.gz");
    let r = run_async(&["kl", "score", "--ref", &legacy, "--base-url", &reference.base, "--json-out", &report]).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("mean KL 0.0000 nats"), "{r}");
    assert!(std::fs::read(&report).unwrap().starts_with(&[0x1f, 0x8b]), "report not gzip");
    let r = run_async(&["kl", "compare", &legacy, &zipped]).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("mean KL 0.0000 nats"), "{r}");

    // Refusals are config errors (exit 2) naming the file, and come before the server is contacted.
    let cut = path("cut.json.gz");
    std::fs::write(&cut, &bytes[..bytes.len() / 2]).unwrap();
    let mut other = rec.clone();
    other["schema"] = json!("other/kl/v9");
    let unknown = write_json(dir.path(), "unknown.json", &other);
    let mut moved = rec.clone();
    moved["corpus_sha256"] = json!("sha256:00");
    let moved_path = path("moved.json.gz");
    std::fs::write(&moved_path, gzip(&serde_json::to_vec(&moved).unwrap())).unwrap();
    for (file, says) in [(&cut, "corrupt gzip"), (&unknown, "\"other/kl/v9\""), (&moved_path, "does not match")] {
        let r = run_async(&["kl", "score", "--ref", file, "--base-url", &untouched.base]).await;
        assert_eq!(r.code, 2, "{r}");
        assert!(r.err.contains(file.as_str()) && r.err.contains(says), "{r}");
        let r = run_async(&["kl", "compare", file, &zipped]).await;
        assert_eq!(r.code, 2, "{r}");
    }
    assert!(untouched.state.auth_seen.lock().unwrap().is_empty(), "the server was contacted");
}

#[tokio::test(flavor = "multi_thread")]
async fn kl_records_carry_their_producer_into_the_comparison() {
    let reference = start(Mode::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let path = |n: &str| dir.path().join(n).to_str().unwrap().to_string();
    let ref_rec = path("ref.json");
    let args = ["kl", "record", "--base-url", &reference.base, "--checkpoint-id", "org/base@1", "--out", &ref_rec];
    let r = run_async(&args).await;
    assert_eq!(r.code, 0, "{r}");
    let rec: Value = serde_json::from_str(&std::fs::read_to_string(&ref_rec).unwrap()).unwrap();
    let want = json!({"engine": ENGINE, "engine_version": ENGINE_VERSION, "execution": "prompt_logprobs",
                      "checkpoint": "org/base@1"});
    assert_eq!(rec["producer"], want, "{rec}");
    // Score fills the candidate's the same way; one engine and path on both sides is no provenance note.
    let report = path("kl.json");
    let args = ["kl", "score", "--ref", &ref_rec, "--base-url", &reference.base, "--checkpoint-id", "org/q@2"];
    let r = run_async(&[&args[..], &["--json-out", &report]].concat()).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(!r.out.contains("engine or execution path differs"), "{r}");
    let cmp: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!(
        (&cmp["reference_producer"]["checkpoint"], &cmp["candidate_producer"]["checkpoint"]),
        (&json!("org/base@1"), &json!("org/q@2"))
    );
    // An external producer's record: its provenance reaches the report, the terminal says once that engines differ,
    // and a field it wrote outside the schema is named rather than dropped.
    let mut ext = rec.clone();
    ext["method"] = json!("reference-forward");
    ext["producer"] = json!({"engine": "torch", "execution": "reference-forward", "checkpoint": "org/q@2",
                             "harness": "one card, batch 4", "caveats": ["not the serving engine"], "batch_size": 4});
    ext["quant_note"] = json!("free text");
    let ext_rec = write_json(dir.path(), "ext.json", &ext);
    let r = run_async(&["kl", "compare", &ref_rec, &ext_rec, "--json-out", &report]).await;
    assert_eq!(r.code, 0, "{r}");
    assert_eq!(r.out.matches("engine or execution path differs").count(), 1, "{r}");
    let both =
        format!("reference {ENGINE} {ENGINE_VERSION} via prompt_logprobs, candidate torch via reference-forward");
    assert!(r.out.contains(&both) && r.out.contains("(quant_note): not read"), "{r}");
    let cmp: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!(cmp["candidate_producer"], ext["producer"], "{cmp}");
}

/// A `kl compare` report as the table reads it, with two categories.
fn kl_report(reference: &str, candidate: &str, corpus: &str, mean: f64) -> Value {
    json!({
        "schema": "sonde-llm/kl-compare/v1", "need": "N12", "status": "PASS",
        "reference_model": MODEL, "reference_label": reference, "candidate_model": MODEL, "candidate_label": candidate,
        "corpus_sha256": corpus, "methods": ["prompt_logprobs", "prompt_logprobs"], "top_logprobs": 20,
        "matched_by": "token_id", "positions": 100, "uncovered": 0, "mean_kl": mean, "p95_kl": mean * 4.0,
        "max_kl": mean * 10.0, "top1_agreement": 1.0 - mean, "top5_agreement": 0.9, "delta_positions": 100,
        "categories": [{"category": "code", "positions": 50, "mean_kl": mean * 0.5, "top1_agreement": 0.99},
                       {"category": "prose", "positions": 50, "mean_kl": mean * 1.5, "top1_agreement": 0.97}],
        "worst": [], "thresholds": {}
    })
}

#[test]
fn kl_table_reads_reports_offline_and_keeps_every_run() {
    let dir = tempfile::tempdir().unwrap();
    let runs = dir.path().join("runs");
    let (frozen, other) = ("sha256:".to_string() + &"1".repeat(64), "sha256:".to_string() + &"2".repeat(64));
    // Three arms over two boots each, one single boot, one rerun of the reference; the archive mixes plain and gzip.
    let boots = [("a1", 0.010), ("a2", 0.011), ("b1", 0.020), ("b2", 0.021), ("c1", 0.023), ("c2", 0.019)];
    for (i, (label, mean)) in boots.into_iter().chain([("d1", 0.050), ("ref-r", 0.004)]).enumerate() {
        let sub = runs.join(label);
        std::fs::create_dir_all(&sub).unwrap();
        let text = serde_json::to_vec(&kl_report("ref", label, &frozen, mean)).unwrap();
        if i % 2 == 0 {
            std::fs::write(sub.join("kl-vs-ref.json"), &text).unwrap();
        } else {
            std::fs::write(sub.join("kl-vs-ref.json.gz"), gzip(&text)).unwrap();
        }
        if label != "d1" && label != "ref-r" {
            write_json(&sub, "kl-other-vs-ref.json", &kl_report("ref", label, &other, mean * 2.0));
        }
    }
    // A record is skipped; a file that is not JSON is listed, not fatal.
    write_json(&runs, "record.json", &json!({"schema": "sonde-llm/kl/v1", "items": []}));
    std::fs::write(runs.join("broken.json"), "not json").unwrap();
    let (md, js) = (dir.path().join("t.md"), dir.path().join("t.json"));
    let table = |json_out: &Path| {
        let mut args: Vec<String> = ["kl", "table", runs.to_str().unwrap()].map(String::from).to_vec();
        for arm in ["a=a1,a2", "b=b1,b2", "c=c1,c2", "ref=ref-r"] {
            args.extend(["--arm".to_string(), arm.to_string()]);
        }
        args.extend(
            ["--markdown-out", md.to_str().unwrap(), "--json-out", json_out.to_str().unwrap()].map(String::from),
        );
        run(args)
    };
    let r = table(&js);
    assert_eq!(r.code, 0, "{r}");
    assert_eq!(r.out, std::fs::read_to_string(&md).unwrap());
    let t: Value = serde_json::from_str(&std::fs::read_to_string(&js).unwrap()).unwrap();
    assert_eq!(
        (t["schema"].as_str(), t["reports"].as_u64(), t["skipped"].as_u64()),
        (Some("sonde-llm/kl-table/v1"), Some(14), Some(1))
    );
    assert!(t["unreadable"][0]["path"].as_str().unwrap().ends_with("broken.json"), "{t}");
    let g = t["groups"].as_array().unwrap().iter().find(|g| g["corpus_sha256"] == frozen.as_str()).unwrap();
    assert_eq!(g["controls"][0]["label"], "ref-r");
    let arms: Vec<(&str, u64, bool)> = g["arms"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| (a["arm"].as_str().unwrap(), a["count"].as_u64().unwrap(), a["single_run"].as_bool().unwrap()))
        .collect();
    assert_eq!(arms, [("a", 2, false), ("b", 2, false), ("c", 2, false), ("d1", 1, true)]);
    let order: Vec<bool> = g["order"].as_array().unwrap().iter().map(|o| o["resolved"].as_bool().unwrap()).collect();
    assert_eq!(order, [true, false, true], "{g}");
    assert!(r.out.contains("the order reverses between runs") && r.out.contains("- d1 has no run against ref"), "{r}");
    // Offline and deterministic: the same inputs give the same bytes.
    let again = dir.path().join("again.json");
    assert_eq!(table(&again).code, 0);
    assert_eq!(std::fs::read(&js).unwrap(), std::fs::read(&again).unwrap());
    // A file named that is not a report, or a bad --arm: exit 2.
    let (record, one) = (runs.join("record.json"), runs.join("a1"));
    for bad in [vec!["kl", "table", record.to_str().unwrap()], vec!["kl", "table", one.to_str().unwrap(), "--arm", "x"]]
    {
        let r = run(bad.into_iter().map(String::from).collect());
        assert_eq!(r.code, 2, "{r}");
    }
    let empty = dir.path().join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    let r = run(vec!["kl".into(), "table".into(), empty.to_str().unwrap().into()]);
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("no kl compare report"), "{r}");
}

#[tokio::test(flavor = "multi_thread")]
async fn kl_samples_a_prompt_manifest_and_exports_the_reference() {
    let server = start(Mode::with(&["gen_token_ids"])).await;
    let dir = tempfile::tempdir().unwrap();
    let path = |n: &str| dir.path().join(n).to_str().unwrap().to_string();
    let tools = json!([{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]);
    let manifest = |thinking: bool| {
        json!({"schema": "sonde-llm/kl-prompts/v1", "prompts": [
            {"id": "chat-0", "category": "chat", "messages": [{"role": "user", "content": "Plan a short trip."}],
             "extra_body": {"chat_template_kwargs": {"enable_thinking": thinking}}, "max_tokens": 8},
            {"id": "tool-0", "category": "tool", "messages": [{"role": "user", "content": "Read the config file."}],
             "tools": tools, "extra_body": {"chat_template_kwargs": {"enable_thinking": thinking}}}
        ]})
    };
    let (on, off) =
        (write_json(dir.path(), "on.json", &manifest(true)), write_json(dir.path(), "off.json", &manifest(false)));
    let (c_on, c_off) = (path("c-on.json"), path("c-off.json"));
    for (m, out) in [(&on, &c_on), (&off, &c_off)] {
        let r = run_async(&[
            "kl",
            "sample",
            "--base-url",
            &server.base,
            "--prompts",
            m,
            "--max-tokens",
            "16",
            "--out",
            out,
        ])
        .await;
        assert_eq!(r.code, 0, "{r}");
    }
    let read = |p: &str| -> Value { serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap() };
    let (a, b) = (read(&c_on), read(&c_off));
    assert_eq!(a["schema"], "sonde-llm/kl-corpus/v2");
    let tool = &a["items"][1];
    assert_eq!((tool["category"].as_str(), &tool["tools"]), (Some("tool"), &tools), "{a}");
    assert_eq!(a["items"][0]["extra_body"]["chat_template_kwargs"]["enable_thinking"], true);
    assert!(a["items"][0]["prompt_sha256"].as_str().unwrap().starts_with("sha256:"));
    // The mock's template ignores the thinking switch: the same token IDs, yet two corpora that never compare.
    assert_eq!(a["items"][0]["prompt_token_ids"], b["items"][0]["prompt_token_ids"]);
    assert_ne!(a["corpus_sha256"], b["corpus_sha256"]);
    // The tool schema reached the rendered prompt; the entry's own budget beat --max-tokens.
    assert!(
        tool["prompt_token_ids"].as_array().unwrap().len()
            > a["items"][0]["prompt_token_ids"].as_array().unwrap().len()
    );
    let sent = server.state.requests.lock().unwrap().clone();
    // Default concurrent sampling (`--concurrency 4`) may deliver items to the server in any arrival order.
    let chat_on: Vec<&Value> = sent
        .iter()
        .filter(|r| {
            r.get("messages").is_some()
                && r["chat_template_kwargs"]["enable_thinking"] == true
                && r.get("seed").is_some()
        })
        .collect();
    let first = chat_on.iter().find(|r| r["seed"].as_u64() == Some(2000)).expect("seed 2000 request");
    let second = chat_on.iter().find(|r| r["seed"].as_u64() == Some(2001)).expect("seed 2001 request");
    assert_eq!((first["max_tokens"].as_u64(), second["max_tokens"].as_u64()), (Some(8), Some(16)), "{chat_on:?}");
    assert_eq!(second["chat_template_kwargs"]["enable_thinking"], true);

    // Record the corpus teacher-forced, then export it with the reference for an outside scorer.
    let rec = path("rec.json");
    let r = run_async(&[
        "kl",
        "record",
        "--base-url",
        &server.base,
        "--corpus",
        &c_on,
        "--top-logprobs",
        "5",
        "--out",
        &rec,
    ])
    .await;
    assert_eq!(r.code, 0, "{r}");
    let bundle = path("bundle.json");
    let r = run_async(&["kl", "export", "--ref", &rec, "--corpus", &c_on, "--out", &bundle]).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("(sampled/v2), sonde-llm/kl-export/v1"), "{r}");
    let (x, record) = (read(&bundle), read(&rec));
    assert_eq!((x["schema"].as_str(), &x["corpus_sha256"]), (Some("sonde-llm/kl-export/v1"), &a["corpus_sha256"]));
    for i in 0..2 {
        let (item, src) = (&x["items"][i], &a["items"][i]);
        assert_eq!(item["positions"], record["items"][i]["positions"]);
        assert_eq!(item["prompt_sha256"], src["prompt_sha256"]);
        assert_eq!(item["scored_from"].as_u64(), Some(src["prompt_token_ids"].as_array().unwrap().len() as u64));
        assert_eq!(item["prompt"]["messages"], src["messages"]);
    }
    let parsed: sonde_llm::kl::export::Bundle = serde_json::from_value(x).unwrap();
    parsed.verify().unwrap();
    // Without its corpus the reference cannot be exported; a manifest is no corpus to record.
    let r = run_async(&["kl", "export", "--ref", &rec, "--out", &bundle]).await;
    assert_eq!(r.code, 2, "{r}");
    let r = run_async(&["kl", "record", "--base-url", &server.base, "--corpus", &on, "--out", &rec]).await;
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("kl sample --prompts"), "{r}");
    // A malformed manifest is a config error naming the entry; --prompts replaces the depth plan.
    let mut bad = manifest(true);
    bad["prompts"][1]["thinking"] = json!(true);
    let bad = write_json(dir.path(), "bad.json", &bad);
    let r = run_async(&["kl", "sample", "--base-url", &server.base, "--prompts", &bad, "--out", &c_on]).await;
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("entry 1 (id \"tool-0\")") && r.err.contains("thinking"), "{r}");
    let r = run_async(&["kl", "sample", "--base-url", &server.base, "--prompts", &on, "--depths", "0", "--out", &c_on])
        .await;
    assert_eq!(r.code, 2, "{r}");
}

#[tokio::test(flavor = "multi_thread")]
async fn kl_record_falls_back_to_echo_and_refuses_a_server_without_prompt_logprobs() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("r.json");
    let out = out.to_str().unwrap();
    // A server that refuses prompt_logprobs but echoes the prompt with logprobs: scored by echo, matched by text.
    let echo = start(Mode { faults: vec!["echo_only"], ..Default::default() }).await;
    let r = run_async(&["kl", "record", "--base-url", &echo.base, "--out", out]).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("method echo, top-20"), "{r}");
    let reference = start(Mode::default()).await;
    let vllm = dir.path().join("v.json");
    let r = run_async(&["kl", "record", "--base-url", &reference.base, "--out", vllm.to_str().unwrap()]).await;
    assert_eq!(r.code, 0, "{r}");
    let r = run_async(&["kl", "compare", vllm.to_str().unwrap(), out]).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("by token_text") && r.out.contains("scored by prompt_logprobs vs echo"), "{r}");
    // Prompt logprobs whose tokens cannot be placed (no IDs in the response, no /tokenize): echo instead.
    let untokenized = start(Mode { faults: vec!["no_tokenize"], ..Default::default() }).await;
    let r = run_async(&["kl", "record", "--base-url", &untokenized.base, "--out", out]).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("method echo"), "{r}");
    // No prompt logprobs at all, or no completions route: exit 1, no record, and the reason.
    for fault in ["no_prompt_logprobs", "no_completions"] {
        let server = start(Mode { faults: vec![fault], ..Default::default() }).await;
        let none = dir.path().join(format!("{fault}.json"));
        let r = run_async(&["kl", "record", "--base-url", &server.base, "--out", none.to_str().unwrap()]).await;
        assert_eq!(r.code, 1, "{fault}: {r}");
        assert!(r.err.contains("FAIL: kl record:") && r.err.contains("identity"), "{fault}: {r}");
        assert!(!none.exists(), "{fault}");
    }
    let r = run_async(&["kl", "record", "--base-url", &reference.base, "--top-logprobs", "4", "--out", out]).await;
    assert_eq!(r.code, 2, "{r}");
}

#[tokio::test(flavor = "multi_thread")]
async fn gate_no_telemetry_skips_n16_for_gateway_checks() {
    let server = start(checked_mock()).await;
    let dir = tempfile::tempdir().unwrap();
    let mut p = healthy_profile();
    p["cliff"] = json!({
        "long_tokens": 160_000, "short_tokens": 200, "decode_tokens": 256, "prefill_tokens": 8000,
        "stall_s": 1.0, "itl_p99_max_ms": 500.0, "request": {"ignore_eos": true}
    });
    // Point metrics_url at a dead port to prove --no-telemetry skips it instead of failing/warning.
    p["telemetry"] = json!({"metrics_url": "http://127.0.0.1:1/metrics", "cache_hit_floor": 0.5});
    let profile = write_json(dir.path(), "profile.json", &p);
    let report = dir.path().join("gate.json");
    let r = run_async(&[
        "gate",
        "--base-url",
        &server.base,
        "--profile",
        &profile,
        "--smoke",
        "--no-telemetry",
        "--json-out",
        report.to_str().unwrap(),
    ])
    .await;
    assert_eq!(r.code, 0, "{r}");
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    let tel = saved["findings"].as_array().unwrap().iter().find(|f| f["id"] == "telemetry").unwrap();
    assert_eq!(tel["status"], "SKIP", "{tel}");
    assert!(tel["detail"].as_str().unwrap().contains("--no-telemetry"), "{tel}");
}

#[tokio::test(flavor = "multi_thread")]
async fn check_behaviour_adds_the_behaviour_layer_and_the_smoke_refuses_it() {
    let server = start(checked_mock()).await;
    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("check.json");
    let r =
        run_async(&["check", "--base-url", &server.base, "--behaviour", "--json-out", report.to_str().unwrap()]).await;
    assert!(r.code == 0 || r.code == 1, "{r}");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    let rows: Vec<(&str, &str)> = (v["findings"].as_array().unwrap().iter())
        .filter(|f| f["layer"] == "behaviour")
        .map(|f| (f["id"].as_str().unwrap(), f["status"].as_str().unwrap()))
        .collect();
    // This mock returns no token IDs: the replay and the scoring are missing evidence, SKIP in auto mode, and the
    // repeat runs on text, WARN at best.
    assert_eq!(
        rows,
        [("count-churn", "PASS"), ("two-turn-replay", "SKIP"), ("decode-prefill", "SKIP"), ("greedy-repeat", "WARN")],
        "{r}"
    );
    let profile = write_json(dir.path(), "profile.json", &healthy_profile());
    let r = run_async(&["gate", "--smoke", "--behaviour", "--base-url", &server.base, "--profile", &profile]).await;
    assert_eq!(r.code, 2, "{r}");
}

#[tokio::test(flavor = "multi_thread")]
async fn kl_extended_preset_scores_eight_domains_and_renders_dark_card() {
    let reference = start(Mode::default()).await;
    let candidate = start(Mode::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let ref_rec = dir.path().join("ref-ext.json");
    let report = dir.path().join("cmp-ext.json");
    let r = run_async(&[
        "kl",
        "record",
        "--corpus-preset",
        "extended",
        "--base-url",
        &reference.base,
        "--label",
        "BF16",
        "--out",
        ref_rec.to_str().unwrap(),
    ])
    .await;
    assert_eq!(r.code, 0, "{r}");

    #[cfg(feature = "render")]
    let card = dir.path().join("kl.png");
    #[allow(unused_mut)]
    let mut args = vec![
        "kl".to_string(),
        "score".into(),
        "--ref".into(),
        ref_rec.display().to_string(),
        "--base-url".into(),
        candidate.base.clone(),
        "--label".into(),
        "Q4".into(),
        "--json-out".into(),
        report.display().to_string(),
        "--credit".into(),
        "@alice (https://example.invalid/quant): calibration trick".into(),
    ];
    #[cfg(feature = "render")]
    {
        args.push("--card-out".into());
        args.push(card.display().to_string());
    }
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let r = run_async(&refs).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("perplexity:") && r.out.contains("agentic") && r.out.contains("multilingual"), "{r}");
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!(saved["categories"].as_array().unwrap().len(), 8);
    assert!(saved["reference_ppl"].as_f64().is_some());
    assert!(saved["candidate_ppl"].as_f64().is_some());
    #[cfg(feature = "render")]
    assert!(std::fs::read(&card).unwrap().starts_with(b"\x89PNG\r\n\x1a\n"));
}

#[tokio::test(flavor = "multi_thread")]
async fn bench_quick_with_recipe_credit_runs_zero_profile_and_writes_dark_card() {
    let server = start(Mode::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let r = run_async(&[
        "recipe",
        "credit",
        dir.path().to_str().unwrap(),
        "--author",
        "@bob",
        "--repo",
        "https://example.invalid/bob/kernel",
        "--kind",
        "adapted",
        "--what",
        "warp shuffle dequant",
    ])
    .await;
    assert_eq!(r.code, 0, "{r}");
    assert!(dir.path().join("SOURCE-INVENTORY.json").is_file());

    let receipt = dir.path().join("quick.json");
    #[cfg(feature = "render")]
    let card = dir.path().join("quick.png");
    #[allow(unused_mut)]
    let mut args = vec![
        "bench".to_string(),
        "--quick".into(),
        "--base-url".into(),
        server.base.clone(),
        "--no-telemetry".into(),
        "--prefill-ramp".into(),
        "512".into(),
        "--credits-from".into(),
        dir.path().display().to_string(),
        "--credit".into(),
        "@carol: calibration set".into(),
        "--out".into(),
        receipt.display().to_string(),
    ];
    #[cfg(feature = "render")]
    {
        args.push("--card-out".into());
        args.push(card.display().to_string());
    }
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let r = run_async(&refs).await;
    assert_eq!(r.code, 0, "{r}");
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&receipt).unwrap()).unwrap();
    assert_eq!(saved["mode"], "quick");
    let credits = saved["recipe"]["credits"].as_array().unwrap();
    assert_eq!(credits.len(), 2, "{credits:?}");
    assert_eq!(credits[0]["author"], "@bob");
    assert_eq!(credits[1]["author"], "@carol");
    #[cfg(feature = "render")]
    assert!(std::fs::read(&card).unwrap().starts_with(b"\x89PNG\r\n\x1a\n"));
}

#[tokio::test(flavor = "multi_thread")]
async fn cli_aliases_workloads_exact_kl_server_log_and_roofline_end_to_end() {
    let server = start(Mode::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let check_out = dir.path().join("check.json");
    let r = run_async(&["check", "--url", &server.base, "--no-profile", "--out", check_out.to_str().unwrap()]).await;
    assert!(r.code == 0 || r.code == 1, "{r}");
    assert!(check_out.is_file());

    let kl_path = dir.path().join("exact_kl.json");
    std::fs::write(
        &kl_path,
        r#"{"mean_kl_nats": 0.0085, "p95_kl_nats": 0.025, "hiconf_flips": 0, "hiconf_total": 350, "top1_agree_pct": 98.9, "delta_nll": 0.001}"#,
    )
    .unwrap();
    let srv_log = dir.path().join("omlx.log");
    std::fs::write(
        &srv_log,
        "2026-12-27 10:00:00 INFO oMLX v0.4.1 starting\n\
         2026-12-27 10:00:05 INFO MTP[req=1] tokens=330 cycles=100 tok/cycle=3.30 accept=76.7% (230/300) backbone=4.2ms/cyc mtp=1.1ms/cyc\n",
    )
    .unwrap();

    let receipt = dir.path().join("quick.json");
    #[cfg(feature = "render")]
    let card = dir.path().join("quick.png");
    let kl_arg = format!("exact={}", kl_path.display());
    #[allow(unused_mut)]
    let mut args = vec![
        "bench".to_string(),
        "--quick".into(),
        "--url".into(),
        server.base.clone(),
        "--no-profile".into(),
        "--no-telemetry".into(),
        "--prefill-ramp".into(),
        "512".into(),
        "--workloads".into(),
        "--dram-bw-gbs".into(),
        "600".into(),
        "--active-bytes-gb".into(),
        "3.6".into(),
        "--kl-report".into(),
        kl_arg,
        "--server-log".into(),
        srv_log.display().to_string(),
        "--out".into(),
        receipt.display().to_string(),
    ];
    #[cfg(feature = "render")]
    {
        args.push("--card".into());
        args.push(card.display().to_string());
    }
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let r = run_async(&refs).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(
        r.out.contains("python_code_greedy") && r.out.contains("roofline:") && r.out.contains("speculative:"),
        "{r}"
    );
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&receipt).unwrap()).unwrap();
    assert_eq!(saved["workloads"].as_array().unwrap().len(), 4);
    assert_eq!(saved["hardware"]["dram_bandwidth_gbs"], 600.0);
    assert_eq!(saved["hardware"]["active_bytes_gb"], 3.6);
    assert_eq!(saved["speculative"]["mean_tok_per_cycle"], 3.3);
    assert_eq!(saved["kl_reports"][0]["high_conf_flips"], 0);
    #[cfg(feature = "render")]
    {
        assert!(std::fs::read(&card).unwrap().starts_with(b"\x89PNG\r\n\x1a\n"));
        let cmp_card = dir.path().join("compare.png");
        let cmp_json = dir.path().join("compare.json");
        let cmp_md = dir.path().join("compare.md");
        let base_arg = format!("base={}", receipt.display());
        let cand_arg = format!("cand={}", receipt.display());
        let rc = run_async(&[
            "compare",
            "--arm",
            &base_arg,
            "--arm",
            &cand_arg,
            "--card",
            cmp_card.to_str().unwrap(),
            "--markdown",
            cmp_md.to_str().unwrap(),
            "--json-out",
            cmp_json.to_str().unwrap(),
        ])
        .await;
        assert_eq!(rc.code, 0, "{rc}");
        assert!(std::fs::read(&cmp_card).unwrap().starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(std::fs::read_to_string(&cmp_md).unwrap().contains("|"));
        let cj: Value = serde_json::from_str(&std::fs::read_to_string(&cmp_json).unwrap()).unwrap();
        assert!(!cj["fidelity"].as_array().unwrap().is_empty());
        let row_ids: Vec<&str> = cj["rows"].as_array().unwrap().iter().filter_map(|r| r["id"].as_str()).collect();
        assert!(row_ids.contains(&"workload.python_code_greedy"), "{row_ids:?}");
        assert!(row_ids.contains(&"kl.mean") && row_ids.contains(&"kl.hiconf_flips"), "{row_ids:?}");
        assert!(row_ids.contains(&"spec.tok_per_cycle") && row_ids.contains(&"hardware.roofline_pct"), "{row_ids:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn kl_builtin_suite_dump_corpus_export_and_cli_ergonomics() {
    let server = start(Mode::with(&["gen_token_ids"])).await;
    let dir = tempfile::tempdir().unwrap();
    let path = |n: &str| dir.path().join(n).to_str().unwrap().to_string();

    // 1. Offline --dump-prompts works without --base-url or --out and produces a valid kl-prompts/v1 manifest.
    let dumped = path("suite.json");
    let r = run_async(&["kl", "sample", "--dump-prompts", &dumped, "--no-thinking"]).await;
    assert_eq!(r.code, 0, "{r}");
    let manifest: Value = serde_json::from_str(&std::fs::read_to_string(&dumped).unwrap()).unwrap();
    assert_eq!(manifest["schema"], "sonde-llm/kl-prompts/v1");
    assert_eq!(manifest["prompts"].as_array().unwrap().len(), 14);
    assert!(
        manifest["prompts"]
            .as_array()
            .unwrap()
            .iter()
            .all(|p| p["extra_body"]["chat_template_kwargs"]["enable_thinking"] == false)
    );

    // 2. Default `kl sample` (no --prompts, no --depths) samples the 14-item built-in chat-templated suite.
    let corpus = path("builtin.json.gz");
    let r = run_async(&["kl", "sample", "--base-url", &server.base, "--max-tokens", "8", "--out", &corpus]).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("sampled 14 items"), "{r}");
    let loaded = sonde_llm::kl::sampled::load_corpus(Path::new(&corpus)).unwrap();
    assert_eq!(loaded.schema, sonde_llm::kl::sampled::SAMPLED_CORPUS_SCHEMA);
    assert_eq!(loaded.items.len(), 14);

    // 3. Corpus-only `kl export --corpus <sampled> --out <bundle>` works without --ref.
    let cexp = path("corpus-export.json");
    let r = run_async(&["kl", "export", "--corpus", &corpus, "--out", &cexp]).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("sonde-llm/kl-corpus-export/v1 -> sonde-llm/kl/v1"), "{r}");
    let parsed: sonde_llm::kl::export::CorpusExport =
        serde_json::from_str(&std::fs::read_to_string(&cexp).unwrap()).unwrap();
    parsed.verify().unwrap();
    assert_eq!((parsed.items.len(), parsed.corpus_sha256), (14, loaded.corpus_sha256));

    // 4. `kl record --corpus-preset standard` keeps the legacy 8-item corpus and `kl score` auto-detects it.
    let std_ref = path("std-ref.json");
    let r = run_async(&[
        "kl",
        "record",
        "--base-url",
        &server.base,
        "--corpus-preset",
        "standard",
        "--top-logprobs",
        "5",
        "--out",
        &std_ref,
    ])
    .await;
    assert_eq!(r.code, 0, "{r}");
    let std_val: Value = serde_json::from_str(&std::fs::read_to_string(&std_ref).unwrap()).unwrap();
    assert_eq!(std_val["items"].as_array().unwrap().len(), 8);
    let r = run_async(&["kl", "score", "--ref", &std_ref, "--base-url", &server.base]).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("pos 1..5"), "{r}");

    // 5. CLI ergonomics: multi-path hygiene and positional preflight launcher.
    let f1 = dir.path().join("clean1.txt");
    let f2 = dir.path().join("clean2.txt");
    std::fs::write(&f1, "hello world\n").unwrap();
    std::fs::write(&f2, "all clean\n").unwrap();
    let r = run_async(&["hygiene", f1.to_str().unwrap(), f2.to_str().unwrap()]).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("HYGIENE_OK"), "{r}");

    let launcher = dir.path().join("serve.sh");
    std::fs::write(
        &launcher,
        "#!/usr/bin/env bash\nexec vllm serve demo --port 8000 --enable-prefix-caching --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser deepseek_r1 --max-num-seqs 8\n",
    )
    .unwrap();
    let r = run_async(&["preflight", launcher.to_str().unwrap(), "--no-profile"]).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("PREFLIGHT_OK"), "{r}");
}

#[test]
fn profile_what_if_cli_reports_overlap_starvation_and_perturbation_impact() {
    let dir = tempfile::tempdir().unwrap();
    let trace = dir.path().join("trace.json");
    let out_json = dir.path().join("whatif.json");
    let out_targets = dir.path().join("targets.json");
    let out_md = dir.path().join("whatif.md");
    std::fs::write(
        &trace,
        serde_json::to_vec(&json!({
            "traceEvents": [
                {"name": "ProfilerStep#1", "cat": "user_annotation", "ph": "X", "ts": 0, "dur": 3000},
                {"name": "cudaLaunchKernel", "cat": "cuda_runtime", "ph": "X", "ts": 100, "dur": 5, "args": {"correlation": 11}},
                {"name": "fused_moe_kernel", "cat": "kernel", "ph": "X", "ts": 0, "dur": 2000, "args": {"device": 0, "stream": 7}},
                {"name": "ncclDevKernel_AllReduce_Sum", "cat": "kernel", "ph": "X", "ts": 500, "dur": 600, "args": {"device": 0, "stream": 14, "correlation": 11}},
                {"name": "rms_norm_kernel", "cat": "kernel", "ph": "X", "ts": 2002, "dur": 500, "args": {"device": 0, "stream": 7}}
            ]
        }))
        .unwrap(),
    )
    .unwrap();

    let r = run(vec![
        "profile".into(),
        "what-if".into(),
        trace.to_str().unwrap().into(),
        "--preset".into(),
        "moe-sm80".into(),
        "--scale".into(),
        "nccl|allreduce=0.5".into(),
        "--delta".into(),
        "rms_norm=-100us".into(),
        "--out".into(),
        out_json.to_str().unwrap().into(),
        "--targets-out".into(),
        out_targets.to_str().unwrap().into(),
        "--markdown".into(),
        out_md.to_str().unwrap().into(),
    ]);
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("GPU Critical-Path & What-If"), "{r}");
    assert!(r.out.contains("Amdahl Optimization Priority Queue"), "{r}");
    assert!(r.out.contains("fused_moe_kernel"), "{r}");

    let parsed: Value = serde_json::from_str(&std::fs::read_to_string(&out_json).unwrap()).unwrap();
    assert_eq!(parsed["schema"], sonde_llm::profile::what_if::PROFILE_WHAT_IF_SCHEMA);
    // AllReduce [500, 1100] is 100% hidden under MoE [0, 2000] (saves 0 ms); rms_norm [2002, 2502] is 100% exposed
    // (saves -0.1 ms), while naive sum predicts -0.3 + -0.1 = -0.4 ms (25% realization).
    assert_eq!(parsed["model"]["naive_delta_ms"], json!(-0.4));
    assert_eq!(parsed["model"]["modeled_delta_ms"], json!(-0.1));
    assert_eq!(parsed["model"]["realization_pct"], json!(25.0));
    assert_eq!(parsed["starvation"]["starved_events"], json!(1));
    assert_eq!(parsed["starvation"]["rows"][0]["top_interferer"], "fused_moe_kernel");
    assert!(std::fs::read_to_string(&out_md).unwrap().contains("What-If Perturbation Estimate"));
    let targets: Value = serde_json::from_str(&std::fs::read_to_string(&out_targets).unwrap()).unwrap();
    assert_eq!(targets["schema"], sonde_llm::profile::what_if::PROFILE_TARGETS_SCHEMA);
    assert_eq!(targets["targets"][0]["name"], "fused_moe_kernel");
    assert_eq!(targets["targets"][0]["action"], "primary_target");

    let bad = run(vec![
        "profile".into(),
        "what-if".into(),
        trace.to_str().unwrap().into(),
        "--scale".into(),
        "bad_spec".into(),
    ]);
    assert_eq!(bad.code, 2, "{bad}");
}

#[test]
fn kl_select_cli_ranks_items_and_prunes_sampled_corpus() {
    use sonde_llm::kl::sampled::{SAMPLED_CORPUS_SCHEMA, SampledCorpus, SampledItem, load_corpus, prompt_sha256};
    use sonde_llm::kl::{Alt, Item, PROMPT_LOGPROBS, Position, Record, SCHEMA};
    use sonde_llm::schema::ToolInfo;

    let dir = tempfile::tempdir().unwrap();
    let specs = [("s0", "code"), ("s1", "math"), ("n0", "prose"), ("n1", "prose"), ("n2", "tools"), ("n3", "code")];
    let mut corpus = SampledCorpus {
        schema: SAMPLED_CORPUS_SCHEMA.into(),
        created_utc: "2026-01-01T00:00:00Z".into(),
        model: "demo".into(),
        max_tokens: Some(8),
        corpus_sha256: String::new(),
        items: specs
            .iter()
            .enumerate()
            .map(|(i, (id, cat))| {
                let mut item = SampledItem {
                    id: (*id).into(),
                    category: (*cat).into(),
                    thinking: false,
                    seed: Some(2000 + i as u64),
                    depth_target: None,
                    messages: Some(json!([{"role": "user", "content": format!("item {id}")}])),
                    tools: None,
                    extra_body: None,
                    prompt_sha256: None,
                    prompt_token_ids: vec![1, 2, 3],
                    completion_token_ids: vec![10 + i as u64, 20, 30, 40],
                    finish_reason: Some("stop".into()),
                };
                item.prompt_sha256 = Some(prompt_sha256(&item.prompt()));
                item
            })
            .collect(),
        text_tier: None,
    };
    corpus.corpus_sha256 = corpus.expected_sha256();
    let corpus_path = dir.path().join("corpus.json.gz");
    sonde_llm::kl::io::write(&corpus_path, &corpus).unwrap();

    let pos = |p0: f64| {
        let p0 = p0.clamp(1e-6, 1.0 - 1e-6);
        Position {
            id: Some(1),
            text: Some("a".into()),
            logprob: Some(p0.ln()),
            top: vec![
                Alt { id: Some(1), text: Some("a".into()), logprob: p0.ln() },
                Alt { id: Some(2), text: Some("b".into()), logprob: (1.0 - p0).ln() },
                Alt { id: Some(3), text: Some("c".into()), logprob: -20.0 },
                Alt { id: Some(4), text: Some("d".into()), logprob: -21.0 },
                Alt { id: Some(5), text: Some("e".into()), logprob: -22.0 },
            ],
        }
    };
    let make_rec = |label: &str, probs: [f64; 6]| Record {
        schema: SCHEMA.into(),
        tool: ToolInfo::default(),
        created_utc: "2026-01-01T00:00:00Z".into(),
        model: "demo".into(),
        label: Some(label.into()),
        image_digest: None,
        method: PROMPT_LOGPROBS.into(),
        corpus_sha256: corpus.corpus_sha256.clone(),
        top_logprobs: 5,
        items: specs
            .iter()
            .zip(probs)
            .map(|((id, cat), p)| Item { id: (*id).into(), category: (*cat).into(), positions: vec![pos(p); 4] })
            .collect(),
        producer: None,
        text_tier: None,
        unknown_fields: Vec::new(),
    };

    let ref_path = dir.path().join("ref.json");
    let c0_path = dir.path().join("fp8.json");
    let c1_path = dir.path().join("fitq.json");
    let c2_path = dir.path().join("int4.json");
    sonde_llm::kl::io::write(&ref_path, &make_rec("ref", [0.90; 6])).unwrap();
    sonde_llm::kl::io::write(&c0_path, &make_rec("fp8", [0.88, 0.87, 0.55, 0.88, 0.60, 0.87])).unwrap();
    sonde_llm::kl::io::write(&c1_path, &make_rec("fitq", [0.75, 0.74, 0.87, 0.58, 0.85, 0.60])).unwrap();
    sonde_llm::kl::io::write(&c2_path, &make_rec("int4", [0.48, 0.45, 0.74, 0.76, 0.72, 0.78])).unwrap();

    let out_json = dir.path().join("select.json");
    let out_md = dir.path().join("select.md");
    let out_corpus = dir.path().join("pruned.json.gz");

    let r = run(vec![
        "kl".into(),
        "select".into(),
        "--ref".into(),
        ref_path.to_str().unwrap().into(),
        c0_path.to_str().unwrap().into(),
        c1_path.to_str().unwrap().into(),
        c2_path.to_str().unwrap().into(),
        "--top".into(),
        "2".into(),
        "--corpus".into(),
        corpus_path.to_str().unwrap().into(),
        "--corpus-out".into(),
        out_corpus.to_str().unwrap().into(),
        "--out".into(),
        out_json.to_str().unwrap().into(),
        "--markdown".into(),
        out_md.to_str().unwrap().into(),
    ]);
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("KL Signal-Informed Selection (2/6 items"), "{r}");

    let doc: Value = serde_json::from_str(&std::fs::read_to_string(&out_json).unwrap()).unwrap();
    assert_eq!(doc["schema"], "sonde-llm/kl-select/v1");
    assert_eq!(doc["selected_items"], json!(2));
    assert!(doc["selected"]["g_relative"].as_f64().unwrap() > doc["random_g_at_k"].as_f64().unwrap());
    let mut ids: Vec<&str> = doc["selected_ids"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
    ids.sort_unstable();
    assert_eq!(ids, vec!["s0", "s1"]);
    assert!(std::fs::read_to_string(&out_md).unwrap().contains("Arm-mean correlation"));

    let pruned = load_corpus(&out_corpus).unwrap();
    assert_eq!(pruned.items.len(), 2);
    assert_eq!(pruned.corpus_sha256, pruned.expected_sha256());

    let bad = run(vec![
        "kl".into(),
        "select".into(),
        "--ref".into(),
        ref_path.to_str().unwrap().into(),
        c0_path.to_str().unwrap().into(),
        c1_path.to_str().unwrap().into(),
        "--fraction".into(),
        "0".into(),
    ]);
    assert_eq!(bad.code, 2, "{bad}");
}

#[tokio::test(flavor = "multi_thread")]
async fn kl_score_early_stop_aborts_broken_candidate_and_completes_healthy_one() {
    let (reference, shifted) =
        (start(Mode::default()).await, start(Mode { faults: vec!["kl_shift"], ..Default::default() }).await);
    let dir = tempfile::tempdir().unwrap();
    let path = |n: &str| dir.path().join(n).to_str().unwrap().to_string();
    let ref_rec = path("ref.json");
    let r = run_async(&["kl", "record", "--base-url", &reference.base, "--top-logprobs", "8", "--out", &ref_rec]).await;
    assert_eq!(r.code, 0, "{r}");

    // Missing threshold with --early-stop is invalid input (exit 2).
    let bad = run_async(&["kl", "score", "--ref", &ref_rec, "--base-url", &shifted.base, "--early-stop"]).await;
    assert_eq!(bad.code, 2, "{bad}");

    // Shifted candidate (~75% top-1) against --min-top1 0.95 aborts early as FAIL before all 16 items finish,
    // and refuses to write a partial candidate record to --out.
    let partial_out = dir.path().join("partial.json");
    let fail_json = path("fail.json");
    let r = run_async(&[
        "kl",
        "score",
        "--ref",
        &ref_rec,
        "--base-url",
        &shifted.base,
        "--min-top1",
        "0.95",
        "--early-stop",
        "--out",
        partial_out.to_str().unwrap(),
        "--json-out",
        &fail_json,
    ])
    .await;
    assert_eq!(r.code, 1, "{r}");
    assert!(r.out.contains("early-stopped FAIL after"), "{r}");
    assert!(!partial_out.exists(), "partial --out record must not be written on early-stop");
    let fj: Value = serde_json::from_str(&std::fs::read_to_string(&fail_json).unwrap()).unwrap();
    assert_eq!(fj["status"], "FAIL");

    // Healthy candidate scores the full corpus (all 16 items), writes --out, and passes.
    let ok_out = dir.path().join("healthy.json");
    let r = run_async(&[
        "kl",
        "score",
        "--ref",
        &ref_rec,
        "--base-url",
        &reference.base,
        "--max-kl",
        "0.01",
        "--min-top1",
        "0.99",
        "--early-stop",
        "--out",
        ok_out.to_str().unwrap(),
    ])
    .await;
    assert_eq!(r.code, 0, "{r}");
    assert!(ok_out.exists(), "full healthy record should be written");
    let ok_rec: Value = serde_json::from_str(&std::fs::read_to_string(&ok_out).unwrap()).unwrap();
    assert_eq!(ok_rec["items"].as_array().unwrap().len(), 16);
}

#[tokio::test(flavor = "multi_thread")]
async fn kl_concurrent_sampling_recording_and_fused_qualify_kl_ref() {
    let reference = start(Mode::with(&["gen_token_ids"])).await;
    let shifted =
        start(Mode { faults: vec!["kl_shift"], prefill_us_per_token: 40, ..Mode::with(&["gen_token_ids"]) }).await;
    let dir = tempfile::tempdir().unwrap();
    let path = |n: &str| dir.path().join(n).to_str().unwrap().to_string();

    // 1. `kl sample --concurrency 4` produces the exact same corpus_sha256 and item order as `--concurrency 1`.
    let c1 = path("c1.json.gz");
    let c4 = path("c4.json.gz");
    let r1 = run_async(&[
        "kl",
        "sample",
        "--base-url",
        &reference.base,
        "--max-tokens",
        "8",
        "--concurrency",
        "1",
        "--out",
        &c1,
    ])
    .await;
    let r4 = run_async(&[
        "kl",
        "sample",
        "--base-url",
        &reference.base,
        "--max-tokens",
        "8",
        "--concurrency",
        "4",
        "--out",
        &c4,
    ])
    .await;
    assert_eq!((r1.code, r4.code), (0, 0), "{r1}\n{r4}");
    let l1 = sonde_llm::kl::sampled::load_corpus(Path::new(&c1)).unwrap();
    let l4 = sonde_llm::kl::sampled::load_corpus(Path::new(&c4)).unwrap();
    assert_eq!(l1.corpus_sha256, l4.corpus_sha256);
    assert_eq!(l1.items.len(), 14);

    // 2. `kl record --concurrency 4` matches `--concurrency 1` item order and positions.
    let rec1 = path("rec1.json");
    let rec4 = path("rec4.json");
    let rr1 = run_async(&[
        "kl",
        "record",
        "--base-url",
        &reference.base,
        "--corpus-preset",
        "standard",
        "--top-logprobs",
        "5",
        "--concurrency",
        "1",
        "--out",
        &rec1,
    ])
    .await;
    let rr4 = run_async(&[
        "kl",
        "record",
        "--base-url",
        &reference.base,
        "--corpus-preset",
        "standard",
        "--top-logprobs",
        "5",
        "--concurrency",
        "4",
        "--out",
        &rec4,
    ])
    .await;
    assert_eq!((rr1.code, rr4.code), (0, 0), "{rr1}\n{rr4}");
    let v1: Value = serde_json::from_str(&std::fs::read_to_string(&rec1).unwrap()).unwrap();
    let v4: Value = serde_json::from_str(&std::fs::read_to_string(&rec4).unwrap()).unwrap();
    assert_eq!(v1["items"], v4["items"]);

    // 3. Fused `qualify --kl-ref` aborts BEFORE cliff/bench when KL fails on the shifted server.
    let profile = write_json(
        dir.path(),
        "profile.json",
        &json!({
            "model": common::MODEL,
            "min_images": 0,
            "vision": false,
            "text_only_reason": "test fixture",
            "efforts": ["low", "high"],
            "telemetry": {"nvidia_smi": false},
            "bench": {"concurrency": [1], "ceiling_rounds": 4, "prefill_ramp": [128]}
        }),
    );
    let fail_dir = dir.path().join("qfail");
    let r = run_async(&[
        "qualify",
        "--base-url",
        &shifted.base,
        "--profile",
        &profile,
        "--no-replay",
        "--no-telemetry",
        "--no-strict",
        "--no-html",
        "--kl-ref",
        &rec1,
        "--kl-min-top1",
        "0.95",
        "--out-dir",
        fail_dir.to_str().unwrap(),
    ])
    .await;
    assert_eq!(r.code, 1, "{r}");
    assert!(r.out.contains("qualify stopped at --kl-ref"), "{r}");
    assert!(fail_dir.join("kl.json").is_file(), "kl.json should be written on fused KL fail");
    assert!(!fail_dir.join("qualify.json").exists(), "bench must not run after fused KL fail");

    // 4. Invalid --target-rse exits 2 on bench and measure.
    let bad_rse = run_async(&["bench", "--base-url", &reference.base, "--target-rse", "0"]).await;
    assert_eq!(bad_rse.code, 2, "{bad_rse}");
}

#[tokio::test(flavor = "multi_thread")]
async fn fused_qualify_numerics_ref_pass_and_shift() {
    let reference = start(Mode::with(&["gen_token_ids", "gen_logprobs"])).await;
    let shifted = start(Mode::with(&["gen_token_ids", "gen_logprobs", "decode_drift"])).await;
    let dir = tempfile::tempdir().unwrap();
    let num_ref = dir.path().join("num-ref.json");

    // 1. Capture a small baseline numerics reference from the reference mock.
    let cap = run_async(&[
        "numerics",
        "--base-url",
        &reference.base,
        "--label",
        "ref1",
        "--streams",
        "2",
        "--batch-size",
        "2",
        "--depth-tokens",
        "64",
        "--gen-tokens",
        "8",
        "--top-logprobs",
        "3",
        "--save-ref",
        num_ref.to_str().unwrap(),
    ])
    .await;
    assert_eq!(cap.code, 0, "{cap}");
    assert!(num_ref.is_file());

    let profile = write_json(
        dir.path(),
        "profile.json",
        &json!({
            "model": common::MODEL,
            "min_images": 0,
            "vision": false,
            "text_only_reason": "test fixture",
            "efforts": ["low", "high"],
            "telemetry": {"nvidia_smi": false},
            "bench": {"concurrency": [1], "ceiling_rounds": 1, "floor_requests_c1": 2, "prefill_ramp": [128]}
        }),
    );

    // 2. Fused `qualify --numerics-ref` on the shifted mock aborts BEFORE cliff/bench with exit 1.
    let fail_dir = dir.path().join("num-fail");
    let rf = run_async(&[
        "qualify",
        "--base-url",
        &shifted.base,
        "--profile",
        &profile,
        "--no-replay",
        "--no-telemetry",
        "--no-strict",
        "--no-html",
        "--numerics-ref",
        num_ref.to_str().unwrap(),
        "--out-dir",
        fail_dir.to_str().unwrap(),
    ])
    .await;
    assert_eq!(rf.code, 1, "{rf}");
    assert!(rf.out.contains("qualify stopped at --numerics-ref"), "{rf}");
    assert!(fail_dir.join("numerics.json").is_file(), "numerics.json must be written on SHIFT");
    let nfail: Value = serde_json::from_str(&std::fs::read_to_string(fail_dir.join("numerics.json")).unwrap()).unwrap();
    assert_eq!(nfail["verdict"], "SHIFT");
    assert!(!fail_dir.join("qualify.json").exists(), "bench must not run after fused numerics SHIFT");

    // 3. Fused `qualify --numerics-ref` on the matching mock passes, saves numerics-capture.json, and finishes bench.
    let ok_dir = dir.path().join("num-ok");
    let ro = run_async(&[
        "qualify",
        "--base-url",
        &reference.base,
        "--profile",
        &profile,
        "--no-replay",
        "--no-telemetry",
        "--no-strict",
        "--no-html",
        "--numerics-ref",
        num_ref.to_str().unwrap(),
        "--out-dir",
        ok_dir.to_str().unwrap(),
    ])
    .await;
    assert_eq!(ro.code, 0, "{ro}");
    assert!(ok_dir.join("numerics.json").is_file());
    assert!(ok_dir.join("numerics-capture.json").is_file());
    assert!(ok_dir.join("qualify.json").is_file());
    let gate: Value = serde_json::from_str(&std::fs::read_to_string(ok_dir.join("gate.json")).unwrap()).unwrap();
    assert!(gate["phase_timings_s"]["numerics"].is_number(), "gate.json should record numerics timing: {gate}");
    let rec: Value = serde_json::from_str(&std::fs::read_to_string(ok_dir.join("qualify.json")).unwrap()).unwrap();
    assert!(
        rec["notes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n.as_str().unwrap_or("").contains("fused numerics WITHIN_FLOOR")),
        "qualify.json should note fused numerics verdict: {:?}",
        rec["notes"]
    );

    // 4. Saved numerics-capture.json works offline with `--cand` (zero second boot needed).
    let off = run_async(&[
        "numerics",
        "--cand",
        ok_dir.join("numerics-capture.json").to_str().unwrap(),
        "--ref",
        num_ref.to_str().unwrap(),
    ])
    .await;
    assert_eq!(off.code, 0, "{off}");
    assert!(off.out.contains("NUMERICS_VERDICT WITHIN_FLOOR"), "{off}");

    // 5. `--continue-on-gate-fail` must NEVER exit 0 or produce a publishable receipt after fused numerics SHIFT.
    let cont_num = dir.path().join("num-continue");
    let digest = format!("sha256:{}", "a".repeat(64));
    let rc_num = run_async(&[
        "qualify",
        "--base-url",
        &shifted.base,
        "--profile",
        &profile,
        "--image-digest",
        &digest,
        "--no-replay",
        "--no-telemetry",
        "--no-strict",
        "--no-html",
        "--continue-on-gate-fail",
        "--numerics-ref",
        num_ref.to_str().unwrap(),
        "--out-dir",
        cont_num.to_str().unwrap(),
    ])
    .await;
    assert_eq!(rc_num.code, 1, "qualify --continue-on-gate-fail must exit 1 on numerics SHIFT: {rc_num}");
    assert!(
        cont_num.join("qualify.json").is_file(),
        "bench should still write qualify.json under --continue-on-gate-fail"
    );
    let cont_receipt: sonde_llm::bench::receipt::Receipt =
        serde_json::from_str(&std::fs::read_to_string(cont_num.join("qualify.json")).unwrap()).unwrap();
    assert!(
        !cont_receipt.unpublishable().is_empty(),
        "receipt after numerics SHIFT must not be publishable: {:?}",
        cont_receipt.unpublishable()
    );
    let cont_gate: Value = serde_json::from_str(&std::fs::read_to_string(cont_num.join("gate.json")).unwrap()).unwrap();
    assert!(
        cont_gate["findings"].as_array().unwrap().iter().any(|f| f["layer"] == "numerics" && f["status"] == "FAIL"),
        "gate.json must carry numerics FAIL row: {cont_gate}"
    );

    // 6. `--continue-on-gate-fail` must NEVER exit 0 or produce a publishable receipt after fused KL FAIL.
    let kl_ref_srv = start(Mode::with(&["prompt_logprobs"])).await;
    let kl_shift_srv = start(Mode::with(&["prompt_logprobs", "kl_shift"])).await;
    let kl_ref_path = dir.path().join("kl-ref.json");
    let krec = run_async(&[
        "kl",
        "record",
        "--base-url",
        &kl_ref_srv.base,
        "--corpus-preset",
        "standard",
        "--out",
        kl_ref_path.to_str().unwrap(),
    ])
    .await;
    assert_eq!(krec.code, 0, "{krec}");
    let cont_kl = dir.path().join("kl-continue");
    let rc_kl = run_async(&[
        "qualify",
        "--base-url",
        &kl_shift_srv.base,
        "--profile",
        &profile,
        "--image-digest",
        &digest,
        "--no-replay",
        "--no-telemetry",
        "--no-strict",
        "--no-html",
        "--continue-on-gate-fail",
        "--kl-ref",
        kl_ref_path.to_str().unwrap(),
        "--kl-min-top1",
        "0.95",
        "--out-dir",
        cont_kl.to_str().unwrap(),
    ])
    .await;
    assert_eq!(rc_kl.code, 1, "qualify --continue-on-gate-fail must exit 1 on fused KL FAIL: {rc_kl}");
    assert!(
        cont_kl.join("qualify.json").is_file(),
        "bench should still write qualify.json under --continue-on-gate-fail"
    );
    let kl_receipt: sonde_llm::bench::receipt::Receipt =
        serde_json::from_str(&std::fs::read_to_string(cont_kl.join("qualify.json")).unwrap()).unwrap();
    assert!(
        kl_receipt.unpublishable().iter().any(|w| w.contains("KL report kl is FAIL")),
        "receipt after fused KL FAIL must be unpublishable: {:?}",
        kl_receipt.unpublishable()
    );
    let kl_gate: Value = serde_json::from_str(&std::fs::read_to_string(cont_kl.join("gate.json")).unwrap()).unwrap();
    assert!(
        kl_gate["findings"].as_array().unwrap().iter().any(|f| f["layer"] == "kl" && f["status"] == "FAIL"),
        "gate.json must carry kl FAIL row: {kl_gate}"
    );

    // 7. `kl score --early-stop --max-tv` and `--max-cvar1-tv` fail fast on shifted server and emit TV/CVaR metrics.
    let tv_out = dir.path().join("kl-tv.json");
    let r_tv = run_async(&[
        "kl",
        "score",
        "--ref",
        kl_ref_path.to_str().unwrap(),
        "--base-url",
        &kl_shift_srv.base,
        "--early-stop",
        "--max-tv",
        "0.05",
        "--max-cvar1-tv",
        "0.10",
        "--json-out",
        tv_out.to_str().unwrap(),
    ])
    .await;
    assert_eq!(r_tv.code, 1, "shifted server must fail --max-tv / --max-cvar1-tv: {r_tv}");
    assert!(
        r_tv.out.contains("TV: mean")
            && r_tv.out.contains("CVaR 10%")
            && r_tv.out.contains("CVaR 1%")
            && r_tv.out.contains("answer nats")
            && r_tv.out.contains("retained")
            && r_tv.out.contains("tail <="),
        "{r_tv}"
    );
    assert!(r_tv.out.contains("early-stopped FAIL"), "{r_tv}");
    let tv_json: Value = serde_json::from_str(&std::fs::read_to_string(&tv_out).unwrap()).unwrap();
    assert!(tv_json["mean_tv"].as_f64().unwrap() > 0.05, "{tv_json}");
    assert!(tv_json["mean_tv_upper"].as_f64().unwrap() >= tv_json["mean_tv"].as_f64().unwrap(), "{tv_json}");
    assert!(tv_json["cvar1_tv"].as_f64().unwrap() >= tv_json["cvar10_tv"].as_f64().unwrap(), "{tv_json}");
    assert!(tv_json["cvar1_tv_upper"].as_f64().unwrap() >= tv_json["cvar1_tv"].as_f64().unwrap(), "{tv_json}");
    assert!(tv_json["mean_retained_mass"].is_number() && tv_json["mean_tv_tail_bound"].is_number(), "{tv_json}");
    assert!(tv_json["reference_record_sha256"].as_str().is_some_and(|s| s.starts_with("sha256:")), "{tv_json}");
    assert!(
        tv_json["scored_items"].as_u64().unwrap() >= 1
            && tv_json["greedy_preserved_items"].is_number()
            && tv_json["confidence_assessed_items"].is_number(),
        "{tv_json}"
    );
}
