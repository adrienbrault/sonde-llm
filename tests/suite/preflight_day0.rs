//! Day-0 rows (N17) over synthetic launchers (tests/fixtures/preflight/day0): a vLLM container with every
//! always-win setting passes a strict preflight, each setting taken away is flagged as the contract says, and a
//! profile's day0_accept turns a deliberate deviation into a PASS that names its reason.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Value, json};
use sonde_llm::preflight::{DAY0_ROWS, run_preflight};
use sonde_llm::schema::{Finding, Status, TargetProfile};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/preflight").join(name)
}

fn healthy() -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture("day0/profile.json")).unwrap()).unwrap()
}

/// The healthy profile with `patch`'s top-level keys replaced (null removes one).
fn with(patch: Value) -> Value {
    let mut p = healthy();
    for (k, v) in patch.as_object().unwrap() {
        match v {
            Value::Null => p.as_object_mut().unwrap().remove(k),
            v => p.as_object_mut().unwrap().insert(k.clone(), v.clone()),
        };
    }
    p
}

fn profile(v: Value) -> Result<TargetProfile, String> {
    let mut p: TargetProfile = serde_json::from_value(v).map_err(|e| e.to_string())?;
    p.source = "profile.json".into();
    p.validate().map_err(|e| e.to_string())?;
    Ok(p)
}

fn run(launcher: &Path, p: Value) -> Vec<Finding> {
    run_preflight(Some(launcher), &profile(p).unwrap(), None)
}

fn show(rows: &[Finding]) -> String {
    rows.iter()
        .map(|r| format!("{} {} {} {}: {}", r.status, r.id, r.need, r.location, r.detail))
        .collect::<Vec<_>>()
        .join("\n")
}

fn row<'a>(rows: &'a [Finding], id: &str) -> &'a Finding {
    rows.iter().find(|r| r.id == id).unwrap_or_else(|| panic!("no {id} row\n{}", show(rows)))
}

/// The ids of the rows that do not PASS.
fn not_passing(rows: &[Finding]) -> Vec<&str> {
    rows.iter().filter(|r| r.status != Status::Pass).map(|r| r.id.as_str()).collect()
}

/// A copy of a fixture launcher with one edit, in a temporary directory.
fn edited(name: &str, from: &str, to: &str) -> (tempfile::TempDir, PathBuf) {
    let text = std::fs::read_to_string(fixture(name)).unwrap();
    assert!(text.contains(from), "{name} lacks {from:?}");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("launcher.sh");
    std::fs::write(&path, text.replace(from, to)).unwrap();
    (dir, path)
}

/// Every row names a registered need whose preflight checks list the row.
fn assert_registered(rows: &[Finding]) {
    let r: Value = serde_json::from_str(include_str!("../../needs.json")).unwrap();
    for f in rows {
        let id = f.id.rsplit_once(".branch").map_or(f.id.as_str(), |(base, _)| base);
        for need in f.need.split(',') {
            let entry = r["needs"].as_array().unwrap().iter().find(|n| n["id"] == need);
            let entry = entry.unwrap_or_else(|| panic!("{} names unregistered need {need}", f.id));
            let checks = entry["checks"]["preflight"].as_array().map(Vec::as_slice).unwrap_or_default();
            let listed = checks.iter().any(|c| glob::Pattern::new(c.as_str().unwrap()).unwrap().matches(id));
            assert!(listed, "needs.json {need} does not list preflight check {id}");
        }
    }
}

fn cli(args: &[&str]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).arg("preflight").args(args).output().unwrap();
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).into_owned())
}

const VLLM_DAY0: &[&str] = &[
    "day0-kv-dtype",
    "day0-async-scheduling",
    "day0-chunked-prefill",
    "day0-allreduce",
    "day0-cuda-graphs",
    "day0-compile-cache",
    "day0-triton-cache",
    "day0-reasoning-history",
];

#[test]
fn a_launcher_with_every_day0_setting_passes_strict() {
    let launcher = fixture("day0/vllm.sh");
    let rows = run(&launcher, healthy());
    assert!(not_passing(&rows).is_empty(), "{}", show(&rows));
    for id in VLLM_DAY0 {
        assert_eq!(row(&rows, id).need, "N17");
    }
    // ${IMAGE_DIGEST#sha256:} resolves, so the cache mount is keyed by the digest; the mount line is the location.
    let cache = row(&rows, "day0-compile-cache");
    assert!(cache.detail.contains("keyed by the image digest 0123456789ab"), "{}", cache.detail);
    assert_eq!(cache.location, format!("{}:15", launcher.display()));
    assert!(row(&rows, "day0-allreduce").detail.contains("tensor parallel 2 over PCIe"), "{}", show(&rows));
    assert_registered(&rows);

    let (code, out) = cli(&[
        "--launcher",
        launcher.to_str().unwrap(),
        "--profile",
        fixture("day0/profile.json").to_str().unwrap(),
        "--strict",
    ]);
    assert_eq!((code, out.lines().last()), (0, Some("PREFLIGHT_OK")), "{out}");
}

#[test]
fn each_missing_setting_is_flagged() {
    let eager = "--kv-cache-dtype fp8 --enforce-eager";
    for (from, to, flagged, status, says) in [
        ("--kv-cache-dtype fp8 ", "", &["day0-kv-dtype"][..], Status::Warn, "no --kv-cache-dtype"),
        ("--kv-cache-dtype fp8", "--kv-cache-dtype auto", &["day0-kv-dtype"], Status::Warn, "=auto"),
        ("--kv-cache-dtype fp8", "--kv-cache-dtype bfloat16", &["day0-kv-dtype"], Status::Warn, "bfloat16"),
        ("--async-scheduling ", "", &["day0-async-scheduling"], Status::Warn, "no --async-scheduling"),
        ("--async-scheduling", "--no-async-scheduling", &["day0-async-scheduling"], Status::Warn, "--no-async"),
        ("--enable-chunked-prefill", "--no-enable-chunked-prefill", &["day0-chunked-prefill"], Status::Warn, "stalls"),
        (
            "--enable-chunked-prefill",
            "--enable-chunked-prefill false",
            &["day0-chunked-prefill"],
            Status::Warn,
            "=false",
        ),
        (
            "--kv-cache-dtype fp8",
            "--kv-cache-dtype fp8 --disable-custom-all-reduce",
            &["day0-allreduce"],
            Status::Warn,
            "PCIe",
        ),
        ("--kv-cache-dtype fp8", eager, &["day0-cuda-graphs"], Status::Fail, "--enforce-eager"),
        (
            "--kv-cache-dtype fp8",
            "--kv-cache-dtype fp8 --compilation-config '{\"cudagraph_mode\":\"NONE\"}'",
            &["day0-cuda-graphs"],
            Status::Fail,
            "cudagraph_mode=\"NONE\"",
        ),
        // vLLM's short options and dotted keys read like the long ones.
        (
            "--kv-cache-dtype fp8",
            "--kv-cache-dtype fp8 -cc.cudagraph_mode=none",
            &["day0-cuda-graphs"],
            Status::Fail,
            "none",
        ),
        (
            "--kv-cache-dtype fp8",
            "--kv-cache-dtype fp8 -O0",
            &["day0-cuda-graphs"],
            Status::Fail,
            "optimization-level 0",
        ),
        (
            "-v \"$CACHE_DIR\":/root/.cache ",
            "",
            &["day0-compile-cache", "day0-triton-cache"],
            Status::Warn,
            "every boot recompiles",
        ),
        (
            "CACHE_DIR=$CACHE_ROOT/vllm-${IMAGE_DIGEST#sha256:}",
            "CACHE_DIR=$CACHE_ROOT/vllm",
            &["day0-compile-cache"],
            Status::Warn,
            "a cache shared across images can load a stale ahead-of-time artifact",
        ),
        ("-e TRITON_CACHE_DIR=/root/.cache/triton ", "", &["day0-triton-cache"], Status::Warn, "~/.triton"),
        (
            "TRITON_CACHE_DIR=/root/.cache/triton",
            "TRITON_CACHE_DIR=/tmp/triton",
            &["day0-triton-cache"],
            Status::Warn,
            "outside every mount",
        ),
    ] {
        let (_d, launcher) = edited("day0/vllm.sh", from, to);
        let rows = run(&launcher, healthy());
        assert_eq!(not_passing(&rows), flagged, "{to:?}\n{}", show(&rows));
        let r = row(&rows, flagged[0]);
        assert_eq!(r.status, status, "{to:?}\n{}", show(&rows));
        assert!(r.detail.contains(says), "{to:?}: {}", r.detail);
        assert_registered(&rows);
    }
    // Chunked prefill is the engine default: leaving the flag out passes.
    let (_d, default) = edited("day0/vllm.sh", "--enable-chunked-prefill ", "");
    let rows = run(&default, healthy());
    assert!(not_passing(&rows).is_empty(), "{}", show(&rows));
    assert!(row(&rows, "day0-chunked-prefill").detail.contains("engine default"), "{}", show(&rows));
    // Mounting /root/.triton directly satisfies day0-triton-cache even when TRITON_CACHE_DIR is unset.
    let (_d, mounted) =
        edited("day0/vllm.sh", "-e TRITON_CACHE_DIR=/root/.cache/triton ", "-v \"$CACHE_DIR/triton\":/root/.triton ");
    let rows = run(&mounted, healthy());
    assert!(not_passing(&rows).is_empty(), "{}", show(&rows));
    assert!(row(&rows, "day0-triton-cache").detail.contains("/root/.triton is inside mount"), "{}", show(&rows));
    // Without a reasoning history rule the profile cannot have N13 enforce the template's retention.
    let rows = run(&fixture("day0/vllm.sh"), with(json!({"reasoning_history": null})));
    assert_eq!(not_passing(&rows), ["day0-reasoning-history"], "{}", show(&rows));
}

#[test]
fn the_capture_cap_must_cover_every_sequence_and_its_speculative_tokens() {
    let launcher = fixture("day0/vllm.sh");
    let at = |env: Value| {
        let rows = run(&launcher, with(json!({ "env": env })));
        row(&rows, "day0-cuda-graphs").clone()
    };
    // 8 sequences verifying 3 speculative tokens each: steps of up to 32 tokens.
    let r = at(json!({"SEQS": "8", "SPEC": "3", "CAP": "16"}));
    assert_eq!(r.status, Status::Fail, "{}", r.detail);
    assert!(
        r.detail.contains("capture cap 16") && r.detail.contains("8 x (1 + 3 speculative tokens) = 32"),
        "{}",
        r.detail
    );
    assert!(r.location.ends_with(":23"), "{}", r.location);
    assert_eq!(at(json!({"SEQS": "8", "SPEC": "3", "CAP": "31"})).status, Status::Fail);
    let r = at(json!({"SEQS": "8", "SPEC": "3", "CAP": "32"}));
    assert_eq!(r.status, Status::Pass, "{}", r.detail);
    // Without speculative decoding the need is the sequences alone.
    assert_eq!(at(json!({"SEQS": "8", "CAP": "8"})).status, Status::Pass);
    assert_eq!(at(json!({"SEQS": "16", "CAP": "8"})).status, Status::Fail);
    // An unresolved batch leaves the arithmetic undecided: WARN, never PASS.
    let (_d, unknown) = edited("day0/vllm.sh", "SEQS=${SEQS:-8}", "SEQS=$(nproc)");
    let rows = run(&unknown, with(json!({"env": {"CAP": "512"}})));
    let r = row(&rows, "day0-cuda-graphs");
    assert_eq!(r.status, Status::Warn, "{}", r.detail);
    assert!(r.detail.starts_with("Unresolved"), "{}", r.detail);

    // The other ways to write a cap: a capture list (the CLI's, or the compilation config's) caps at its largest.
    let p = with(json!({"env": {"SPEC": "3"}}));
    for (cap, status) in [
        ("--cudagraph-capture-sizes 1 2 4 8 16", Status::Fail),
        ("--cudagraph-capture-sizes 1 2 4 8 16 32", Status::Pass),
        ("--compilation-config '{\"cudagraph_capture_sizes\":[1,2,4,8,16]}'", Status::Fail),
        ("--compilation-config '{\"max_cudagraph_capture_size\":64}'", Status::Pass),
        ("-cc.max_cudagraph_capture_size=16", Status::Fail),
    ] {
        let (_d, launcher) = edited("day0/vllm.sh", "--kv-cache-dtype fp8", &format!("--kv-cache-dtype fp8 {cap}"));
        let rows = run(&launcher, p.clone());
        let r = row(&rows, "day0-cuda-graphs");
        assert_eq!(r.status, status, "{cap}: {}", r.detail);
        assert!(r.detail.contains("= 32"), "{cap}: {}", r.detail);
    }
}

#[test]
fn the_allreduce_row_follows_tensor_parallelism_and_names_the_interconnect() {
    let launcher = fixture("day0/vllm.sh");
    let rows = run(&launcher, with(json!({"env": {"TP": "1"}})));
    assert!(!rows.iter().any(|r| r.id == "day0-allreduce"), "{}", show(&rows));
    let (_d, short) = edited("day0/vllm.sh", "--tensor-parallel-size \"$TP\"", "-tp 2 --disable-custom-all-reduce");
    let rows = run(&short, with(json!({"interconnect": null})));
    let r = row(&rows, "day0-allreduce");
    assert_eq!(r.status, Status::Warn, "{}", show(&rows));
    assert!(r.detail.contains("undeclared interconnect"), "{}", r.detail);
    let rows = run(&short, with(json!({"interconnect": "nvlink"})));
    assert!(row(&rows, "day0-allreduce").detail.contains("over NVLink"), "{}", show(&rows));
    // Only pcie and nvlink are interconnects.
    let e = profile(with(json!({"interconnect": "infiniband"}))).unwrap_err();
    assert!(e.contains("unknown variant"), "{e}");
}

#[test]
fn the_cache_is_keyed_by_the_image_digest_or_tag() {
    let key = |image: &str, dir: &str| {
        let (_d, a) = edited("day0/vllm.sh", "IMAGE=example/vllm@$IMAGE_DIGEST", &format!("IMAGE={image}"));
        let text = std::fs::read_to_string(&a).unwrap();
        let text = text.replace("CACHE_DIR=$CACHE_ROOT/vllm-${IMAGE_DIGEST#sha256:}", &format!("CACHE_DIR={dir}"));
        std::fs::write(&a, text).unwrap();
        let r = row(&run(&a, healthy()), "day0-compile-cache").clone();
        (r.status, r.detail)
    };
    let digest = "sha256:abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";
    let tagged_and_pinned = format!("example/vllm:v1@{digest}");
    for (image, dir, status, says) in [
        ("example/vllm:v1.2.3", "/var/cache/serve/vllm-v1.2.3", Status::Pass, "keyed by the image tag v1.2.3"),
        ("example/vllm:v1.2.3", "/var/cache/serve/vllm-v1.2.4", Status::Warn, "not keyed by the image tag v1.2.3"),
        ("example/vllm:latest", "/var/cache/serve/vllm-latest", Status::Warn, "no digest or version tag"),
        ("registry.example:5000/vllm", "/var/cache/serve/vllm-5000", Status::Warn, "no digest or version tag"),
        // A bare image ID is pinned by its digest too; 12 hex characters key the cache, 11 do not.
        (digest, "/var/cache/serve/vllm-abcdef012345", Status::Pass, "keyed by the image digest abcdef012345"),
        (digest, "/var/cache/serve/vllm-abcdef01234", Status::Warn, "not keyed by the image digest"),
        (&tagged_and_pinned, "/var/cache/serve/vllm-v1", Status::Warn, "not keyed by the image digest"),
        // `init` without --image-digest writes 64 zeros; a placeholder pins no image.
        (
            "sha256:0000000000000000000000000000000000000000000000000000000000000000",
            "/var/cache/serve/vllm-000000000000",
            Status::Warn,
            "no digest or version tag",
        ),
    ] {
        let (s, detail) = key(image, dir);
        assert_eq!(s, status, "{image} {dir}: {detail}");
        assert!(detail.contains(says), "{image} {dir}: {detail}");
    }
    // A cache root moved by VLLM_CACHE_ROOT must be inside the keyed mount.
    let (_d, moved) = edited("day0/vllm.sh", "-e TRITON", "-e VLLM_CACHE_ROOT=/vllm-cache -e TRITON");
    let r = row(&run(&moved, healthy()), "day0-compile-cache").clone();
    assert_eq!(r.status, Status::Warn, "{}", r.detail);
    assert!(r.detail.contains("cache root /vllm-cache is not mounted"), "{}", r.detail);
    // What cannot be read is never a PASS: an unresolved mount, or an env file that may move the root.
    let (_d, unknown) =
        edited("day0/vllm.sh", "CACHE_ROOT=${CACHE_ROOT:-/var/cache/serve}", "CACHE_ROOT=$(cache-root)");
    let r = row(&run(&unknown, healthy()), "day0-compile-cache").clone();
    assert_eq!(r.status, Status::Warn, "{}", r.detail);
    assert!(r.detail.starts_with("Unresolved"), "{}", r.detail);
    let (_d, env_file) = edited("day0/vllm.sh", "-e TRITON", "--env-file serve.env -e TRITON");
    let rows = run(&env_file, healthy());
    assert_eq!(not_passing(&rows), ["day0-compile-cache"], "{}", show(&rows));
    assert!(row(&rows, "day0-compile-cache").detail.contains("--env-file"), "{}", show(&rows));
}

#[test]
fn a_bare_or_json_launch_reads_what_it_has() {
    // A bare engine argv has no image: the compile cache row SKIPs and there is no Triton row.
    let dir = tempfile::tempdir().unwrap();
    let bare = dir.path().join("argv.json");
    std::fs::write(&bare, r#"["/model", "--served-model-name", "example-model", "--kv-cache-dtype", "fp8"]"#).unwrap();
    let rows = run(&bare, healthy());
    let r = row(&rows, "day0-compile-cache");
    assert_eq!(r.status, Status::Skip, "{}", show(&rows));
    assert!(r.detail.contains("key the cache by the installed engine version"), "{}", r.detail);
    assert!(!rows.iter().any(|r| r.id == "day0-triton-cache"), "{}", show(&rows));
    assert_eq!(row(&rows, "day0-kv-dtype").status, Status::Pass);
    // A planned docker argv carries its container: nothing is mounted there.
    let rows = run(&fixture("argv.json"), healthy());
    assert!(row(&rows, "day0-compile-cache").detail.contains("not mounted"), "{}", show(&rows));
    assert_eq!(row(&rows, "day0-triton-cache").status, Status::Warn, "{}", show(&rows));
    assert_registered(&rows);
    // A delegated launcher's serving flags are not visible: no Day-0 rows.
    let mapping = json!({"LISTEN_PORT": "port", "CONTEXT": "max_seq_len", "SLOTS": "max_batch_size"});
    let rows = run(&fixture("delegating.sh"), with(json!({ "delegated_env": mapping })));
    assert!(!rows.iter().any(|r| r.id.starts_with("day0-")), "{}", show(&rows));
}

#[test]
fn tabby_cache_mode_and_tensor_parallel() {
    let launcher = fixture("day0/tabby.sh");
    let tabby = |env: Value| {
        let rows = run(&launcher, with(json!({"server_port": 5000, "reasoning_parser": null, "env": env})));
        assert!(!rows.iter().any(|r| VLLM_DAY0[1..7].contains(&r.id.as_str())), "{}", show(&rows));
        rows
    };
    let rows = tabby(json!({}));
    for id in ["day0-kv-dtype", "day0-tensor-parallel", "day0-reasoning-history"] {
        assert_eq!(row(&rows, id).status, Status::Pass, "{id}\n{}", show(&rows));
    }
    assert_registered(&rows);
    for (mode, status) in [
        ("FP16", Status::Warn),
        ("8,8", Status::Pass),
        ("Q4", Status::Pass),
        ("6,4", Status::Pass),
        ("8,16", Status::Warn),
    ] {
        let r = row(&tabby(json!({ "CACHE_MODE": mode })), "day0-kv-dtype").clone();
        assert_eq!(r.status, status, "{mode}: {}", r.detail);
        assert!(r.detail.contains(&format!("cache_mode={mode}")), "{}", r.detail);
    }
    let r = row(&tabby(json!({"TP": "false"})), "day0-tensor-parallel").clone();
    assert_eq!(r.status, Status::Warn, "{}", r.detail);
    assert!(r.detail.contains("spans 2 GPUs"), "{}", r.detail);
    // One GPU holds every layer (a zero share holds none): there is nothing to split.
    for split in ["24", "0, 24"] {
        let rows = tabby(json!({"TP": "false", "GPU_SPLIT": split}));
        assert!(!rows.iter().any(|r| r.id == "day0-tensor-parallel"), "{split}\n{}", show(&rows));
    }
}

#[test]
fn day0_accept_passes_a_deliberate_deviation_and_names_its_reason() {
    let (_d, eager) = edited("day0/vllm.sh", "--kv-cache-dtype fp8 --async-scheduling", "--enforce-eager");
    let accept = json!({
        "day0-kv-dtype": "this checkpoint's attention has no fp8 KV kernel",
        "day0-cuda-graphs": "eager while bisecting a capture crash"
    });
    let rows = run(&eager, with(json!({ "day0_accept": accept })));
    assert_eq!(not_passing(&rows), ["day0-async-scheduling"], "{}", show(&rows));
    let r = row(&rows, "day0-kv-dtype");
    assert!(r.detail.starts_with("accepted by the profile: this checkpoint's attention has no fp8 KV kernel"));
    assert!(r.detail.contains("(without it WARN: no --kv-cache-dtype"), "{}", r.detail);
    assert!(row(&rows, "day0-cuda-graphs").detail.contains("(without it FAIL: --enforce-eager"), "{}", show(&rows));
    assert_registered(&rows);

    // A launcher that no longer deviates passes anyway, and says so, so the stale acceptance is dropped.
    let rows = run(&fixture("day0/vllm.sh"), with(json!({ "day0_accept": accept })));
    let r = row(&rows, "day0-kv-dtype");
    assert_eq!(r.status, Status::Pass);
    assert!(r.detail.starts_with("accepted, and it passes without the acceptance"), "{}", r.detail);
    assert!(r.fix.contains("Drop day0_accept.day0-kv-dtype"), "{}", r.fix);

    // Only Day-0 rows can be accepted, each for a stated reason.
    let e = profile(with(json!({"day0_accept": {"prefix-caching": "x"}}))).unwrap_err();
    assert!(e.contains("day0_accept.prefix-caching names no Day-0 row"), "{e}");
    let e = profile(with(json!({"day0_accept": {"day0-kv-dtype": " "}}))).unwrap_err();
    assert!(e.contains("needs a non-empty reason"), "{e}");
    for id in DAY0_ROWS {
        let accept: serde_json::Map<String, Value> = [(id.to_string(), json!("a reason"))].into_iter().collect();
        assert!(profile(with(json!({ "day0_accept": accept }))).is_ok(), "{id}");
    }
    let dir = tempfile::tempdir().unwrap();
    let typo = dir.path().join("profile.json");
    std::fs::write(&typo, with(json!({"day0_accept": {"day0-kv-cache": "x"}})).to_string()).unwrap();
    let (code, out) = cli(&["--launcher", eager.to_str().unwrap(), "--profile", typo.to_str().unwrap()]);
    assert_eq!(code, 2, "{out}");
}

#[test]
fn every_day0_row_is_registered_under_n17() {
    let r: Value = serde_json::from_str(include_str!("../../needs.json")).unwrap();
    let n17 = r["needs"].as_array().unwrap().iter().find(|n| n["id"] == "N17").unwrap();
    let checks: Vec<&str> = n17["checks"]["preflight"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
    assert_eq!(checks, DAY0_ROWS);
}

#[test]
fn attached_environment_and_mounts_read_like_the_split_forms() {
    // -eVLLM_CACHE_ROOT is read as --env: a root outside every mount warns, never PASSes.
    let (_d, launcher) = edited(
        "day0/vllm.sh",
        "-e TRITON_CACHE_DIR=/root/.cache/triton",
        "-eVLLM_CACHE_ROOT=/tmp/vllm -e TRITON_CACHE_DIR=/root/.cache/triton",
    );
    let rows = run(&launcher, healthy());
    let r = row(&rows, "day0-compile-cache");
    assert_eq!(r.status, Status::Warn, "{}", show(&rows));
    assert!(r.detail.contains("cache root /tmp/vllm is not mounted"), "{}", r.detail);

    // -vSRC:DST is read as -v SRC:DST: the same launcher still passes.
    let (_d, launcher) = edited("day0/vllm.sh", "-v \"$CACHE_DIR\":/root/.cache", "-v\"$CACHE_DIR\":/root/.cache");
    let rows = run(&launcher, healthy());
    assert!(not_passing(&rows).is_empty(), "{}", show(&rows));
    assert!(row(&rows, "day0-compile-cache").detail.contains("keyed by the image digest"));
}

#[test]
fn a_mount_below_the_cache_root_covers_the_subcache() {
    // The real daily mounts the subdirectory vLLM writes to, not the root itself.
    let (_d, launcher) = edited(
        "day0/vllm.sh",
        "-v \"$CACHE_DIR\":/root/.cache",
        "-v \"$CACHE_DIR/torch_compile_cache\":/root/.cache/vllm/torch_compile_cache",
    );
    let rows = run(&launcher, healthy());
    // Triton's directory is now outside every mount; the compile cache under the root is covered.
    assert_eq!(not_passing(&rows), ["day0-triton-cache"], "{}", show(&rows));
    let r = row(&rows, "day0-compile-cache");
    assert_eq!(r.status, Status::Pass, "{}", show(&rows));
    assert!(r.detail.contains("in mount"), "{}", r.detail);
}
