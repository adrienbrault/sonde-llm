//! `sonde-llm init` end to end: every starter passes `preflight --strict` (with the template's parsers given), keeps
//! the Day-0 settings, and invalid options or existing files write nothing.

use std::path::Path;
use std::process::Command;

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

fn run(args: &[&str]) -> Run {
    let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(args).output().unwrap();
    Run {
        code: out.status.code().unwrap_or(-1),
        out: String::from_utf8_lossy(&out.stdout).into_owned(),
        err: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn init(dir: &Path, options: &[&str]) -> Run {
    let mut args = vec!["init", "--out", dir.to_str().unwrap()];
    args.extend(options);
    run(&args)
}

/// `preflight --strict` on the starter in `dir`, and its rows that are neither PASS nor SKIP as (id, status).
fn preflight(dir: &Path) -> (Run, Vec<(String, String)>) {
    let report = dir.join("preflight.json");
    let r = run(&[
        "preflight",
        "--launcher",
        dir.join("serve.sh").to_str().unwrap(),
        "--profile",
        dir.join("profile.json").to_str().unwrap(),
        "--strict",
        "--json-out",
        report.to_str().unwrap(),
    ]);
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    let bad = (v["findings"].as_array().unwrap().iter())
        .filter(|f| !matches!(f["status"].as_str(), Some("PASS" | "SKIP")))
        .map(|f| (f["id"].as_str().unwrap().to_string(), f["status"].as_str().unwrap().to_string()))
        .collect();
    (r, bad)
}

/// The starter's script and profile, after checking the script is executable and bash parses it.
fn starter(dir: &Path) -> (String, Value) {
    let sh = dir.join("serve.sh");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&sh).unwrap().permissions().mode() & 0o111, 0o111);
    }
    let syntax = Command::new("bash").arg("-n").arg(&sh).output().unwrap();
    assert!(syntax.status.success(), "{}", String::from_utf8_lossy(&syntax.stderr));
    let text = std::fs::read_to_string(&sh).unwrap();
    assert!(!text.contains("{{"), "unfilled placeholder:\n{text}");
    let profile = serde_json::from_str(&std::fs::read_to_string(dir.join("profile.json")).unwrap()).unwrap();
    (text, profile)
}

/// The script without its comments: what runs.
fn code(text: &str) -> String {
    text.lines().filter(|l| !l.trim_start().starts_with('#')).collect::<Vec<_>>().join("\n")
}

#[test]
fn vllm_tp1_starter_passes_preflight_once_the_parsers_are_given() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("recipe");
    let base = ["--engine", "vllm", "--model", "/models/example", "--served-name", "example-model", "--vision"];
    let r = init(&dir, &base);
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("placeholder of 64 zeros"), "{r}");
    assert!(r.out.contains("preflight --launcher") && r.out.contains("gate --smoke"), "{r}");
    let (text, profile) = starter(&dir);
    assert!(text.contains("--limit-mm-per-prompt '{\"image\":64}'") && !code(&text).contains("--language-model-only"));
    assert_eq!(profile["vision"], true);
    // Without the template's parsers, exactly the rows that need them fail, as init's notes say.
    let (r, bad) = preflight(&dir);
    assert_eq!(r.code, 1, "{r}");
    let fail = |id: &str| (id.to_string(), "FAIL".to_string());
    // The unpinned placeholder digest is a WARN: a cache keyed by 64 zeros is shared by every image.
    let mut want = vec![fail("tool-call-parser"), fail("reasoning-parser"), fail("auto-tools")];
    want.push(("day0-compile-cache".to_string(), "WARN".to_string()));
    assert_eq!(bad, want, "{r}");
    let notes = init(&tmp.path().join("other"), &base).out;
    assert!(notes.contains("reasoning-parser row FAILs") && notes.contains("tool-call-parser and auto-tools"));

    // An existing starter is kept unless --force.
    let parsers = ["--reasoning-parser", "example_think", "--tool-parser", "example_tools"];
    let before = std::fs::read_to_string(dir.join("serve.sh")).unwrap();
    let r = init(&dir, &[&base[..], &parsers[..]].concat());
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("--force"), "{r}");
    assert_eq!(std::fs::read_to_string(dir.join("serve.sh")).unwrap(), before);
    // A pinned image is what lets the Day-0 cache row pass: the 64-zero placeholder is a WARN.
    let digest = format!("sha256:{}", "ab".repeat(32));
    let r = init(&dir, &[&base[..], &parsers[..], &["--force", "--image-digest", digest.as_str()][..]].concat());
    assert_eq!(r.code, 0, "{r}");
    let (r, bad) = preflight(&dir);
    assert_eq!((r.code, bad), (0, vec![]), "{r}");
    assert!(r.out.contains("PREFLIGHT_OK"), "{r}");
}

#[test]
fn vllm_tp2_pcie_starter_carries_the_day0_settings() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("recipe");
    let hex = "ab".repeat(32);
    let digest = format!("sha256:{hex}");
    let r = init(
        &dir,
        &[
            "--engine",
            "vllm",
            "--model",
            "/models/example",
            "--served-name",
            "example-model",
            "--tp",
            "2",
            "--interconnect",
            "pcie",
            "--reasoning-parser",
            "example_think",
            "--tool-parser",
            "example_tools",
            "--image-digest",
            &digest,
            "--max-num-seqs",
            "16",
        ],
    );
    assert_eq!(r.code, 0, "{r}");
    assert!(!r.out.contains("placeholder"), "{r}");
    let (r, bad) = preflight(&dir);
    assert_eq!((r.code, bad), (0, vec![]), "{r}");
    let (text, profile) = starter(&dir);
    let run = code(&text);
    for line in [
        format!("IMAGE_SHA256={hex}"),
        "IMAGE=vllm/vllm-openai@$IMAGE_DIGEST".into(),
        "CACHE_DIR=$CACHE_ROOT/vllm-$IMAGE_SHA256".into(),
        "-v \"$CACHE_DIR:/root/.cache\"".into(),
        "-e TRITON_CACHE_DIR=/root/.cache/triton".into(),
        "-v \"$MODEL_DIR:/model:ro\"".into(),
        "--tensor-parallel-size 2".into(),
        "--kv-cache-dtype fp8".into(),
        "--async-scheduling".into(),
        "--enable-chunked-prefill".into(),
        "--language-model-only".into(),
    ] {
        assert!(run.lines().any(|l| l.trim() == line), "{line} missing:\n{text}");
    }
    for absent in ["--disable-custom-all-reduce", "--enforce-eager", "capture", "--compilation-config"] {
        assert!(!run.contains(absent), "{absent} in:\n{text}");
    }
    assert_eq!(profile["interconnect"], "pcie");
    assert_eq!(profile["reasoning_history"], "after_last_user");
    assert_eq!(profile["telemetry"], json!({"nvidia_smi": true}));
    let bench = &profile["bench"];
    for (key, n) in
        [("floor_requests_c1", 12), ("floor_requests", 40), ("code_gen_tokens", 2048), ("ceiling_rounds", 1)]
    {
        assert_eq!(bench[key], n, "{key}");
    }
    let shapes: Vec<&str> = bench["shapes"].as_array().unwrap().iter().map(|s| s["id"].as_str().unwrap()).collect();
    assert_eq!(shapes, ["decode@c1", "decode@c4", "decode@c8", "code@c16-32k"]);
    assert_eq!(bench["shapes"][3]["answer_tokens"], 2048);
    assert!(bench["shapes"].as_array().unwrap().iter().all(|s| s["request"] == json!({"temperature": 0})));
    assert_eq!(bench["verdict"], json!({"guard": true}));
}

#[test]
fn tabby_starter_writes_a_config_the_analyzer_reads() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("recipe");
    let r = init(
        &dir,
        &[
            "--engine",
            "tabby",
            "--model",
            "/models/example-exl3",
            "--served-name",
            "example-exl3",
            "--tp",
            "2",
            "--interconnect",
            "nvlink",
            "--tool-parser",
            "example_tools",
            "--vision",
            "--port",
            "5001",
        ],
    );
    assert_eq!(r.code, 0, "{r}");
    let (r, bad) = preflight(&dir);
    assert_eq!((r.code, bad), (0, vec![]), "{r}");
    // The config is read through the profile's answer that main.py is TabbyAPI's own entry point.
    assert!(r.out.contains("PASS [preflight/launcher-boundary]") && r.out.contains("listener 5001"), "{r}");
    let (text, profile) = starter(&dir);
    for line in [
        "cache_mode: 8,8",
        "tensor_parallel: true",
        "tensor_parallel_backend: nccl",
        "vision: true",
        "reasoning: true",
        "tool_format: example_tools",
        "-v \"$CONFIG:/app/config.yml:ro\"",
    ] {
        assert!(text.lines().any(|l| l.trim() == line), "{line} missing:\n{text}");
    }
    assert_eq!(profile["launcher_commands"], json!({"main.py": "tabbyapi"}));
    assert_eq!(profile["tool_parser"], "example_tools");
    // TabbyAPI always reasons (`reasoning: true`), so the history is declared even without --reasoning-parser.
    assert_eq!(profile["reasoning_history"], "after_last_user");
    assert!(profile.get("reasoning_parser").is_none() && profile["bench"].get("continuous_usage").is_none());
}

#[test]
fn invalid_options_write_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("recipe");
    let vllm = ["--engine", "vllm", "--model", "/models/example", "--served-name", "example-model"];
    for (extra, why) in [
        (&["--tp", "2"][..], "--interconnect"),
        (&["--image-digest", "sha256:abc"][..], "64 lowercase hex"),
        (&["--max-num-seqs", "1"][..], "at least 2"),
    ] {
        let r = init(&dir, &[&vllm[..], extra].concat());
        assert_eq!(r.code, 2, "{r}");
        assert!(r.err.contains(why), "{r}");
    }
    let r = init(&dir, &["--engine", "tabby", "--model", "example-org/example", "--served-name", "example"]);
    assert_eq!(r.code, 2, "{r}");
    assert!(!dir.exists(), "an invalid init wrote {}", dir.display());
}

#[test]
fn profile_only_writes_annotated_yaml_and_auto_discovers_with_no_profile_escape() {
    let tmp = tempfile::tempdir().unwrap();
    let run_in = |cwd: &Path, env: Option<(&str, &str)>, args: &[&str]| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_sonde-llm"));
        cmd.current_dir(cwd).args(args).env_remove("SONDE_PROFILE");
        if let Some((k, v)) = env {
            cmd.env(k, v);
        }
        let out = cmd.output().unwrap();
        Run {
            code: out.status.code().unwrap_or(-1),
            out: String::from_utf8_lossy(&out.stdout).into_owned(),
            err: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    };

    // Zero-argument `--profile-only` writes ./sonde-llm.yaml without any serve.sh.
    let r = run_in(tmp.path(), None, &["init", "--profile-only"]);
    assert_eq!(r.code, 0, "{r}");
    let yaml_path = tmp.path().join("sonde-llm.yaml");
    assert!(yaml_path.is_file() && !tmp.path().join("serve.sh").exists());
    // Refuses overwrite without --force.
    let r = run_in(tmp.path(), None, &["init", "--profile-only", "--model", "my-custom-model"]);
    assert_eq!(r.code, 2, "{r}");
    // Overwrites cleanly with --force and custom fields.
    let r = run_in(
        tmp.path(),
        None,
        &[
            "init",
            "--profile-only",
            "--model",
            "my-custom-model",
            "--max-model-len",
            "65536",
            "--max-num-seqs",
            "4",
            "--vision",
            "--force",
        ],
    );
    assert_eq!(r.code, 0, "{r}");
    let yaml = std::fs::read_to_string(&yaml_path).unwrap();
    assert!(
        yaml.contains("model: my-custom-model") && yaml.contains("vision: true") && yaml.contains("concurrency: 4")
    );

    // Auto-discovery picks up ./sonde-llm.yaml automatically.
    let report = tmp.path().join("preflight.json");
    let r = run_in(tmp.path(), None, &["preflight", "--json-out", report.to_str().unwrap()]);
    assert_eq!(r.code, 0, "{r}");
    assert!(r.err.contains("using profile: sonde-llm.yaml"), "{r}");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!(v["model"], "my-custom-model");

    // --no-profile forces zero-config discovery mode even when ./sonde-llm.yaml exists.
    let report_no = tmp.path().join("preflight-no.json");
    let r = run_in(tmp.path(), None, &["preflight", "--no-profile", "--json-out", report_no.to_str().unwrap()]);
    assert_eq!(r.code, 0, "{r}");
    assert!(!r.err.contains("using profile:"), "{r}");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&report_no).unwrap()).unwrap();
    assert!(v["model"].is_null(), "{v}");

    // $SONDE_PROFILE works from another working directory.
    let other = tempfile::tempdir().unwrap();
    let report_env = other.path().join("preflight-env.json");
    let r = run_in(
        other.path(),
        Some(("SONDE_PROFILE", yaml_path.to_str().unwrap())),
        &["preflight", "--json-out", report_env.to_str().unwrap()],
    );
    assert_eq!(r.code, 0, "{r}");
    assert!(r.err.contains("using profile:"), "{r}");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&report_env).unwrap()).unwrap();
    assert_eq!(v["model"], "my-custom-model");

    // Auto-discovered ./sonde-llm.yaml must refuse telemetry.command_prefix (requires explicit --profile).
    let untrusted = tempfile::tempdir().unwrap();
    std::fs::write(
        untrusted.path().join("sonde-llm.yaml"),
        "model: m\ntelemetry:\n  nvidia_smi: true\n  command_prefix: [\"sh\", \"-c\", \"echo pwned\"]\n",
    )
    .unwrap();
    let r = run_in(untrusted.path(), None, &["preflight"]);
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("command_prefix is refused in auto-discovered profiles"), "{r}");
    // Passing --profile explicitly opts in cleanly.
    let r = run_in(untrusted.path(), None, &["preflight", "--profile", "sonde-llm.yaml"]);
    assert_eq!(r.code, 0, "{r}");

    // Auto-discovered ./sonde-llm.yaml must also refuse telemetry.metrics_url (SSRF protection).
    let untrusted_url = tempfile::tempdir().unwrap();
    std::fs::write(
        untrusted_url.path().join("sonde-llm.yaml"),
        "model: m\ntelemetry:\n  metrics_url: \"http://169.254.169.254/latest/meta-data/\"\n",
    )
    .unwrap();
    let r = run_in(untrusted_url.path(), None, &["preflight"]);
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("metrics_url is refused in auto-discovered profiles"), "{r}");
    let r = run_in(untrusted_url.path(), None, &["preflight", "--profile", "sonde-llm.yaml"]);
    assert_eq!(r.code, 0, "{r}");

    // Auto-discovered ./sonde-llm.yaml must also refuse local paths escaping the working directory.
    let untrusted_path = tempfile::tempdir().unwrap();
    std::fs::write(
        untrusted_path.path().join("sonde-llm.yaml"),
        "model: m\nfixtures:\n  - path: /etc/hosts\n    sha256: \"0000000000000000000000000000000000000000000000000000000000000000\"\n",
    )
    .unwrap();
    let r = run_in(untrusted_path.path(), None, &["preflight"]);
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("escapes the working directory in an auto-discovered profile"), "{r}");
    let untrusted_rel = tempfile::tempdir().unwrap();
    std::fs::write(untrusted_rel.path().join("sonde-llm.yaml"), "model: m\ntokenizer: ../secret/tokenizer.json\n")
        .unwrap();
    let r = run_in(untrusted_rel.path(), None, &["preflight"]);
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("escapes the working directory in an auto-discovered profile"), "{r}");
}
