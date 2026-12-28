//! The boundary between the private session corpus and what may be shared: the hygiene marker rule, the
//! private-directory writer and the summary's projection.

use super::common;

use std::path::Path;

use serde_json::{Value, json};
use sonde_llm::hygiene;

#[test]
fn the_marker_rule_flags_a_marked_tree_and_a_raw_tier_line_but_not_schema_strings() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    // Schema strings, the marker's name in prose and a synthetic line: sonde-llm's own sources and fixtures.
    let synthetic = r#"{"schema":"sonde-llm/session-replay-corpus/v1","text_tier":"synthetic"}"#;
    std::fs::write(root.join("corpus.jsonl"), format!("{synthetic}\n")).unwrap();
    let doc = "Schemas: sonde-llm/session-replay-corpus/v1, sonde-llm/kl-prompts/v1. A `.sonde-private` marker.\n";
    std::fs::write(root.join("notes.md"), doc).unwrap();
    let rules = hygiene::rules(None).unwrap();
    assert_eq!(hygiene::scan(root, &rules).unwrap(), vec![]);

    std::fs::create_dir(root.join("private")).unwrap();
    std::fs::write(root.join("private").join(hygiene::PRIVATE_MARKER), "").unwrap();
    // Assembled at run time so this source file does not trip its own scan.
    let raw = format!("{{\"schema\": \"x\", \"text_tier\" : \"{}\"}}\n", "raw");
    std::fs::write(root.join("leak.jsonl"), format!("{synthetic}\n{raw}")).unwrap();
    let got: Vec<(String, usize, String)> = hygiene::scan(root, &rules)
        .unwrap()
        .into_iter()
        .map(|h| (h.path.display().to_string().replace('\\', "/"), h.line, h.label))
        .collect();
    assert_eq!(
        got,
        vec![
            ("leak.jsonl".into(), 2, "raw-tier line".into()),
            ("private/.sonde-private".into(), 0, "private-tier marker".into()),
        ]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_private_file_outside_a_marked_directory_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (private, plain) = (dir.path().join("SENTINEL-private"), dir.path().join("SENTINEL-plain"));
    std::fs::create_dir_all(private.join("sub")).unwrap();
    std::fs::create_dir_all(&plain).unwrap();
    std::fs::write(private.join(hygiene::PRIVATE_MARKER), "").unwrap();
    for outside in [plain.join("split.json"), private.join("sub").join("split.json")] {
        let e = hygiene::write_private(&outside, b"{}").unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::PermissionDenied);
        assert!(!e.to_string().contains("SENTINEL") && !outside.exists(), "{e}");
    }
    hygiene::write_private(&private.join("split.json"), b"{}").unwrap();
    assert_eq!(std::fs::read(private.join("split.json")).unwrap(), b"{}");

    // A raw-tier manifest, sampled and recorded into the marked directory; each kl command refuses a raw-tier output
    // outside one, naming the flag and not the path, before it sends anything.
    let server = common::start(common::Mode::with(&["gen_token_ids"])).await;
    let (inside, outside) = (|n: &str| s(&private.join(n)), |n: &str| s(&plain.join(n)));
    let manifest = json!({"schema": "sonde-llm/kl-prompts/v1", "text_tier": RAW,
        "prompts": [{"id": "e-0", "category": "prose", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4,
            "text_tier": RAW}]});
    std::fs::write(private.join("prompts.json"), manifest.to_string()).unwrap();
    let base = server.base.clone();
    let (prompts, corpus, r) = (inside("prompts.json"), inside("c.json"), inside("r.json"));
    assert_eq!(run(&["kl", "sample", "--base-url", &base, "--prompts", &prompts, "--out", &corpus]).await.0, 0);
    assert_eq!(run(&["kl", "record", "--base-url", &base, "--corpus", &corpus, "--out", &r]).await.0, 0);
    let sent = server.state.auth_seen.lock().unwrap().len();
    let refused: [Vec<String>; 6] = [
        vec!["kl", "sample", "--base-url", &base, "--prompts", &prompts, "--out", &outside("c.json")],
        vec!["kl", "record", "--base-url", &base, "--corpus", &corpus, "--out", &outside("r.json")],
        vec!["kl", "export", "--ref", &r, "--corpus", &corpus, "--out", &outside("b.json")],
        vec!["kl", "compare", &r, &r, "--json-out", &outside("cmp.json")],
        vec!["kl", "score", "--ref", &r, "--corpus", &corpus, "--base-url", &base, "--out", &outside("x.json")],
        vec!["kl", "score", "--ref", &r, "--corpus", &corpus, "--base-url", &base, "--json-out", &outside("y.json")],
    ]
    .map(|v| v.into_iter().map(String::from).collect());
    for args in &refused {
        let (code, all) = run(&args.iter().map(String::as_str).collect::<Vec<_>>()).await;
        assert_eq!(code, 2, "{args:?}: {all}");
        assert!(all.contains("a raw-tier kl file is private") && !all.contains("SENTINEL"), "{all}");
    }
    assert_eq!(server.state.auth_seen.lock().unwrap().len(), sent, "a refused command sent a request");
    assert_eq!(std::fs::read_dir(&plain).unwrap().count(), 0);
}

/// The raw tier's label, kept out of a literal key-value pair so this file passes its own hygiene scan.
const RAW: &str = "raw";

fn s(p: &Path) -> String {
    p.to_str().unwrap().to_string()
}

/// The binary on `args`, off the runtime the mock needs: (exit code, stdout + stderr).
async fn run(args: &[&str]) -> (i32, String) {
    let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
    let o = tokio::task::spawn_blocking(move || {
        std::process::Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(&args).output().unwrap()
    })
    .await
    .unwrap();
    let all = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    (o.status.code().unwrap_or(-1), all)
}

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/session/corpus.jsonl");

/// `session check` on `text`, saved under a sentinel path: (exit code, stdout + stderr + any summary written).
fn check(text: &str, deny: Option<&str>) -> (i32, String) {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("SENTINEL-dir");
    std::fs::create_dir(&base).unwrap();
    let (corpus, summary, deny_path) =
        (base.join("SENTINEL.jsonl"), base.join("SENTINEL-summary.json"), base.join("SENTINEL-deny.txt"));
    std::fs::write(&corpus, text).unwrap();
    let mut args = vec!["session".into(), "check".into(), corpus.into_os_string(), "--json-out".into()];
    args.push(summary.clone().into_os_string());
    if let Some(d) = deny {
        std::fs::write(&deny_path, d).unwrap();
        args.extend(["--deny-file".into(), deny_path.into_os_string()]);
    }
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(&args).output().unwrap();
    let written = std::fs::read_to_string(&summary).unwrap_or_default();
    let all = format!("{}{}{written}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (out.status.code().unwrap_or(-1), all)
}

/// Every string under `v` prefixed with the sentinel, keys kept.
fn mark(v: &mut Value) {
    match v {
        Value::String(s) => *s = format!("SENTINEL {s}"),
        Value::Array(a) => a.iter_mut().for_each(mark),
        Value::Object(m) => m.values_mut().for_each(mark),
        _ => {}
    }
}

fn marked_lines() -> Vec<Value> {
    let text = std::fs::read_to_string(FIXTURE).unwrap();
    let mut lines: Vec<Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    for l in &mut lines {
        for key in ["messages", "request", "session_id", "lineage"] {
            mark(&mut l[key]);
        }
        l["lineage"].as_array_mut().unwrap().iter_mut().for_each(|x| x["kind"] = json!("parent"));
        l["serving_key"] = json!(format!("sentinel-{}", l["serving_key"].as_str().unwrap()));
        l["expect"] = json!({"content_contains": "SENTINEL"});
        l["images"] = json!([{"sha256": format!("sha256:{}", "a".repeat(64)), "private_ref": "SENTINEL/img.png"}]);
        l["corpus_request_sha256"] = json!(sonde_llm::session::request_sha256(l));
    }
    lines
}

fn join(lines: &[Value]) -> String {
    lines.iter().map(|l| serde_json::to_string(l).unwrap() + "\n").collect()
}

#[test]
fn no_sentinel_reaches_the_summary_stdout_or_stderr() {
    let clean = |(code, all): (i32, String), want: i32, case: &str| {
        assert_eq!(code, want, "{case}: {all}");
        assert!(!all.to_lowercase().contains("sentinel"), "{case}: {all}");
    };
    let lines = marked_lines();
    clean(check(&join(&lines), None), 0, "every text, ID, name and path marked");
    // A raw-tier corpus holds deny-file words; a summary label that matches one refuses the summary, unwritten.
    let mut raw = lines.clone();
    raw.iter_mut().for_each(|l| {
        l["text_tier"] = json!("raw");
        l["source_kind"] = json!("sentinelkind");
    });
    clean(check(&join(&raw), Some("sentinel\n")), 1, "summary label");
    clean(check(&join(&lines), Some("sentinel\n")), 2, "deny file on the synthetic tier");
    clean(check(&join(&lines), Some("(SENTINEL\n")), 2, "invalid deny pattern");
    let first = &lines[0];
    type Edit = (&'static str, fn(&mut Value));
    let edits: Vec<Edit> = vec![
        ("turn index", |l| l["turn_index"] = json!("SENTINEL")),
        ("unknown field", |l| l["SENTINEL"] = json!(1)),
        ("unknown recorded field", |l| l["recorded"]["SENTINEL"] = json!(1)),
        ("provenance key", |l| l["recorded"]["provenance"]["SENTINEL"] = json!("missing")),
        ("provenance value", |l| l["recorded"]["provenance"]["input_tokens"] = json!("SENTINEL")),
        ("tier", |l| l["text_tier"] = json!("SENTINEL")),
        ("schema", |l| l["schema"] = json!("SENTINEL")),
        ("serving key", |l| l["serving_key"] = json!("SENTINEL key")),
        ("finish reason", |l| l["recorded"]["finish_reason"] = json!("SENTINEL")),
        ("lineage kind", |l| l["lineage"] = json!([{"kind": "SENTINEL", "session_id": "x"}])),
        ("lineage target", |l| l["lineage"] = json!([{"kind": "fork", "session_id": "SENTINEL-9"}])),
        ("budget", |l| l["budget"]["cap"] = json!("SENTINEL")),
        ("image hash", |l| l["images"][0]["sha256"] = json!("SENTINEL")),
        ("request hash", |l| l["corpus_request_sha256"] = json!("SENTINEL")),
        ("credential", |l| l["session_id"] = json!(format!("SENTINEL ghp_{}", "x".repeat(36)))),
    ];
    for (case, edit) in edits {
        let mut l = first.clone();
        edit(&mut l);
        clean(check(&join(&[l]), None), 2, case);
    }
    // A summary that cannot be written names its role, not its path.
    let dir = tempfile::tempdir().unwrap();
    let (corpus, blocker) = (dir.path().join("SENTINEL.jsonl"), dir.path().join("SENTINEL-file"));
    std::fs::write(&corpus, join(&lines)).unwrap();
    std::fs::write(&blocker, "").unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_sonde-llm"))
        .args(["session".as_ref(), "check".as_ref(), corpus.as_os_str(), "--json-out".as_ref()])
        .arg(blocker.join("summary.json"))
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(err.contains("cannot write the summary JSON"), "{err}");
    clean((out.status.code().unwrap_or(-1), err + &String::from_utf8_lossy(&out.stdout)), 1, "unwritable summary");
    clean(check("{\"SENTINEL\n", None), 2, "not JSON");
    clean(check("\u{0}SENTINEL\n", None), 2, "binary");
}

/// `session weights` on `lines` under sentinel paths, with a sentinel workload name and baseline key in the map:
/// (exit code, stdout + stderr + session-weights.json). workload.json is private and may carry them.
fn weights(lines: &[Value], serving: &str, blend: &str, deny: Option<&str>, marked: bool) -> (i32, String) {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("SENTINEL-dir");
    let (private, out) = (base.join("SENTINEL-private"), base.join("SENTINEL-out"));
    std::fs::create_dir_all(&private).unwrap();
    if marked {
        std::fs::write(private.join(hygiene::PRIVATE_MARKER), "").unwrap();
    }
    let digest = format!("sha256:{}", "b".repeat(64));
    let map = json!({"schema": "sonde-llm/session-weights-map/v1", "name": "SENTINEL workload",
        "objective": "improvement", "min_coverage": 0.8,
        "baseline": {"serving_key": "sentinel-eng-a", "model": "mock-model", "image_digest": digest},
        "depth_edges": [0, 4096], "concurrency_edges": [1.0, 1.5, 2.5], "concurrency_levels": [1, 2]});
    let summary = json!({"passes": 1, "step_ms": 10.0, "step_ms_ex_stalls": 10.0, "stalls": 0,
        "tokens_per_step": 1.0, "tokens_per_step_exact": true, "decode_tok_s": 100.0, "ttft_s_p50": 0.1});
    let shape = json!({"shape": {"id": "decode@c1", "concurrency": 1, "context_tokens": 100, "content": "prose"},
        "context_units": 1, "prompts_sha256": "sha256:p", "passes": [], "flags": [], "summary": summary});
    let key = json!({"model": "mock-model", "image_digest": digest, "shapes_sha256": "sha256:s",
        "request_sha256": "sha256:r", "verdict_sha256": "sha256:v"});
    let block = json!({"seed": "s", "block": 0, "arm": "base", "class": "identical", "key": key,
        "started_unix_s": 1.0, "ended_unix_s": 2.0, "skip_steps": 4, "shapes": [shape]});
    let ramp = json!([{"id": "prefill@4k", "kind": "prefill", "concurrency": 1, "requests": 1, "errors": 0,
        "wall_s": 1.0, "target_tokens": 4096, "prefill_tok_s": 1000.0}]);
    let receipt = |mode: &str, cells: Value, block: Value| {
        json!({"schema": "sonde-llm/receipt/v1", "tool": "sonde-llm synthetic", "created_utc": "2026-01-01T00:00:00Z",
            "recipe": {"name": "synthetic", "model": "mock-model", "image_digest": digest},
            "hardware": {"gpus": [], "notes": []}, "mode": mode, "gates": [], "cells": cells, "measure": block})
    };
    let files = [
        ("SENTINEL.jsonl", join(lines)),
        ("SENTINEL-map.json", map.to_string()),
        ("SENTINEL-1.json", receipt("measure", json!([]), block).to_string()),
        ("SENTINEL-2.json", receipt("qualify", ramp, Value::Null).to_string()),
        ("SENTINEL-deny.txt", deny.unwrap_or_default().to_string()),
    ];
    for (name, text) in &files {
        std::fs::write(base.join(name), text).unwrap();
    }
    let mut args: Vec<std::ffi::OsString> = vec!["session".into(), "weights".into(), base.join(files[0].0).into()];
    args.extend(["--map".into(), base.join(files[1].0).into(), "--baseline-receipt".into()]);
    args.extend([base.join(files[2].0).into(), base.join(files[3].0).into()]);
    args.extend(["--baseline-serving".into(), serving.into(), "--blend".into(), blend.into()]);
    args.extend(["--private-dir".into(), private.into(), "--out".into(), out.clone().into()]);
    if deny.is_some() {
        args.extend(["--deny-file".into(), base.join(files[4].0).into()]);
    }
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(&args).output().unwrap();
    let written = std::fs::read_to_string(out.join("session-weights.json")).unwrap_or_default();
    let all = format!("{}{}{written}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    (o.status.code().unwrap_or(-1), all)
}

#[test]
fn session_weights_has_no_id_key_or_free_text() {
    let clean = |(code, all): (i32, String), want: i32, case: &str| {
        assert_eq!(code, want, "{case}: {all}");
        assert!(!all.to_lowercase().contains("sentinel"), "{case}: {all}");
    };
    let lines = marked_lines();
    let (code, all) = weights(&lines, "sentinel-eng-a", "pooled", None, true);
    assert!(all.contains("\"cells\": {") && all.contains("serving_"), "{all}");
    clean((code, all), 0, "every text, ID, key, name and path marked");
    // A raw-tier corpus holds deny-file words: a kind that matches one refuses the shareable file, unwritten.
    let mut raw = lines.clone();
    raw.iter_mut().for_each(|l| {
        l["text_tier"] = json!("raw");
        l["source_kind"] = json!("sentinelkind");
    });
    clean(weights(&raw, "sentinel-eng-a", "pooled", Some("sentinel\n"), true), 1, "kind label");
    clean(weights(&lines, "SENTINEL-other", "pooled", None, true), 2, "another serving key");
    clean(weights(&lines, "sentinel-eng-a", "SENTINEL=1", None, true), 2, "a blend kind");
    clean(weights(&lines, "sentinel-eng-a", "pooled", None, false), 2, "an unmarked private directory");
    clean(weights(&lines[..1], "sentinel-eng-a", "trial=1", None, true), 2, "a missing kind");
}

#[tokio::test(flavor = "multi_thread")]
async fn no_sentinel_reaches_split_export_or_the_kl_chain() {
    let clean = |(code, all): (i32, String), want: i32, case: &str| {
        assert_eq!(code, want, "{case}: {all}");
        assert!(!all.to_lowercase().contains("sentinel"), "{case}: {all}");
    };
    // A raw-tier corpus with every text, ID and name marked; no images, so its turns export.
    let mut lines = marked_lines();
    for l in &mut lines {
        (l["text_tier"], l["images"]) = (json!(RAW), json!([]));
        l["corpus_request_sha256"] = json!(sonde_llm::session::request_sha256(l));
    }
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("SENTINEL-dir");
    let (private, lab) = (base.join("SENTINEL-private"), dir.path().join("lab"));
    for d in [&private, &lab] {
        std::fs::create_dir_all(d).unwrap();
        std::fs::write(d.join(hygiene::PRIVATE_MARKER), "").unwrap();
    }
    let (corpus, summary) = (s(&base.join("SENTINEL.jsonl")), s(&base.join("SENTINEL-summary.json")));
    std::fs::write(&corpus, join(&lines)).unwrap();
    let p = s(&private);
    let split = ["session", "split", &corpus, "--seed", "SENTINEL", "--holdout", "0.4", "--private-dir", &p];
    let (code, all) = run(&[&split[..], &["--json-out", &summary]].concat()).await;
    let written = std::fs::read_to_string(&summary).unwrap_or_default();
    clean((code, all + &written), 0, "split");
    let split_json = s(&private.join("split.json"));
    let export = ["session", "export", &corpus, "--split", &split_json, "--per-class", "3", "--seed", "SENTINEL"];
    clean(run(&[&export[..], &["--private-dir", &p]].concat()).await, 0, "export");
    // A refused split or export says nothing of the corpus either.
    let refused = ["session", "split", &corpus, "--seed", "SENTINEL", "--holdout", "0.4", "--private-dir"];
    clean(run(&[&refused[..], &[&s(&base)]].concat()).await, 2, "split into an unmarked directory");
    clean(run(&[&export[..], &["--private-dir", &s(&base)]].concat()).await, 2, "export into an unmarked directory");

    // The exported prompts through the kl chain, into a marked lab directory.
    let (reference, shifted) = (
        common::start(common::Mode::with(&["gen_token_ids"])).await,
        common::start(common::Mode::with(&["gen_token_ids", "kl_shift"])).await,
    );
    let at = |n: &str| s(&lab.join(n));
    let (prompts, c, r, cand) = (s(&private.join("kl-prompts.json")), at("c.json"), at("r.json"), at("cand.json"));
    assert!(std::fs::read_to_string(&prompts).unwrap().contains("SENTINEL"), "the chain carries the marked text");
    clean(run(&["kl", "sample", "--base-url", &reference.base, "--prompts", &prompts, "--out", &c]).await, 0, "sample");
    for (server, out) in [(&reference, &r), (&shifted, &cand)] {
        clean(run(&["kl", "record", "--base-url", &server.base, "--corpus", &c, "--out", out]).await, 0, "record");
    }
    clean(run(&["kl", "export", "--ref", &r, "--corpus", &c, "--out", &at("b.json")]).await, 0, "export");
    let (code, all) = run(&["kl", "compare", &r, &cand, "--json-out", &at("cmp.json")]).await;
    assert!(all.contains("KL "), "{all}");
    clean((code, all), 0, "compare");
    let score = ["kl", "score", "--ref", &r, "--corpus", &c, "--base-url", &shifted.base, "--out", &at("x.json")];
    clean(run(&score).await, 0, "score");
    // The bench attachment keeps the tier and keys the hash; it, too, says nothing of the corpus.
    let receipt = at("receipt.json");
    let profile = lab.join("profile.json");
    let bench_profile = json!({"model": common::MODEL, "bench": {"floor_prefix_tokens": 50,
        "request": {"ignore_eos": true}, "sweep": {"levels": [1], "max_tokens": 20, "settle_s": 0.05,
        "sub_window_s": 0.1, "window_min_s": 0.3, "window_max_s": 0.6}}});
    std::fs::write(&profile, bench_profile.to_string()).unwrap();
    let bench = ["bench", "--base-url", &reference.base, "--profile", &s(&profile), "--mode", "sweep"];
    let (code, all) = run(&[&bench[..], &["--kl-report", &at("cmp.json"), "--receipt-out", &receipt]].concat()).await;
    let saved = std::fs::read_to_string(&receipt).unwrap();
    assert!(saved.contains("hmac-sha256:"), "{saved}");
    clean((code, all + &saved), 0, "bench attachment");
}

/// `replay run` of `lines` from a sentinel-named directory against `server`: (exit code, stdout + stderr + every file
/// written into the private directory). A marked private directory unless `marked` is false.
async fn replay(base_url: &str, lines: &[Value], profile: Value, args: &[&str], marked: bool) -> (i32, String) {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("SENTINEL-dir");
    let private = base.join("SENTINEL-private");
    std::fs::create_dir_all(&private).unwrap();
    if marked {
        std::fs::write(private.join(hygiene::PRIVATE_MARKER), "").unwrap();
    }
    let (corpus, profile_path) = (base.join("SENTINEL.jsonl"), base.join("profile.json"));
    std::fs::write(&corpus, join(lines)).unwrap();
    std::fs::write(&profile_path, profile.to_string()).unwrap();
    let mut all_args = vec!["replay", "run", corpus.to_str().unwrap(), "--mode", "frozen", "--arm", "a", "--seed", "s"];
    all_args.extend(["--block", "0", "--base-url", base_url, "--profile", profile_path.to_str().unwrap()]);
    all_args.extend(["--private-dir", private.to_str().unwrap()]);
    let (code, mut all) = run(&[&all_args[..], args].concat()).await;
    for e in std::fs::read_dir(&private).unwrap() {
        all.push_str(&std::fs::read_to_string(e.unwrap().path()).unwrap());
    }
    (code, all)
}

/// A raw-tier corpus with every text, ID and name marked: one turn asks for a tool call, one draws an error whose body
/// echoes the sentinel, one keeps an image whose private reference does not resolve.
fn sentinel_raw_lines() -> Vec<Value> {
    let mut lines = marked_lines();
    for (k, l) in lines.iter_mut().enumerate() {
        (l["text_tier"], l["images"]) = (json!(RAW), json!([]));
        // Roles are structure, not text: a server reads them as sent.
        for m in l["messages"].as_array_mut().unwrap() {
            m["role"] = json!(m["role"].as_str().unwrap().trim_start_matches("SENTINEL "));
        }
        let last = l["messages"].as_array_mut().unwrap().last_mut().unwrap();
        let suffix = match k {
            1 => " Call read_file",
            4 => " fail-me",
            _ => "",
        };
        last["content"] = json!(format!("{}{suffix}", last["content"].as_str().unwrap()));
        if k == 6 {
            l["images"] = json!([{"sha256": format!("sha256:{}", "a".repeat(64)), "private_ref": "SENTINEL/img.png"}]);
        }
        l["corpus_request_sha256"] = json!(sonde_llm::session::request_sha256(l));
    }
    lines
}

fn clean((code, all): (i32, String), want: i32, case: &str) {
    assert_eq!(code, want, "{case}: {all}");
    assert!(!all.to_lowercase().contains("sentinel"), "{case}: {all}");
}

#[tokio::test(flavor = "multi_thread")]
async fn no_sentinel_reaches_any_replay_output() {
    let lines = sentinel_raw_lines();
    let server = common::start(common::Mode::with(&["sentinel"])).await;
    let port: u16 = server.base.rsplit(':').next().unwrap().trim_end_matches("/v1").parse().unwrap();
    let profile = json!({"model": common::MODEL, "server_port": port, "bench": {"length_field": "min_tokens"}});
    for args in [&["--cache", "cold", "--force-input-tokens", "never"][..], &["--cache", "append"]] {
        let (code, all) = replay(&server.base, &lines, profile.clone(), args, true).await;
        assert!(all.contains("error 1") && all.contains("image_unavailable 1"), "{args:?}: {all}");
        // On the text arm the mock answered the tool turn with a call: its arguments reached the client.
        assert!(args.len() == 2 || all.contains("\"finish_reason\": \"tool_calls\""), "{all}");
        clean((code, all), 1, &format!("{args:?}"));
    }
    // The tool call, its arguments and the reasoning came back on the text arm: the mock wrote them.
    let answered = server.state.requests.lock().unwrap().iter().any(|r| r.get("tools").is_some());
    assert!(answered, "no tool turn was sent");
    // Refusals say nothing of the corpus or the server either.
    let cold = ["--cache", "cold"];
    clean(replay(&server.base, &lines, profile.clone(), &cold, false).await, 2, "an unmarked private directory");
    let unbound = json!({"model": common::MODEL, "bench": {"length_field": "min_tokens"}});
    clean(replay(&server.base, &lines, unbound, &cold, true).await, 2, "a raw-tier corpus off the profile's port");
    let unforced = json!({"model": common::MODEL, "server_port": port});
    clean(replay(&server.base, &lines, unforced, &cold, true).await, 2, "no forcing mechanism");
    let foreign = format!("http://foreign-lab-host.invalid:{port}/v1");
    clean(replay(&foreign, &lines, profile.clone(), &cold, true).await, 2, "a raw-tier corpus to a foreign host");
    let refusing = common::start(common::Mode::with(&["sentinel", "refuse_token_prompt"])).await;
    let port: u16 = refusing.base.rsplit(':').next().unwrap().trim_end_matches("/v1").parse().unwrap();
    let profile = json!({"model": common::MODEL, "server_port": port, "bench": {"length_field": "min_tokens"}});
    let require = ["--cache", "cold", "--force-input-tokens", "require"];
    clean(replay(&refusing.base, &lines, profile, &require, true).await, 2, "a text fallback under require");
}

/// Two raw-tier records of the sentinel corpus, from sentinel-named arms, seed and directories, joined: neither the
/// console nor the private report, nor any refusal, names a path, an arm, a seed or anything from the records.
#[tokio::test(flavor = "multi_thread")]
async fn no_sentinel_reaches_the_replay_pair_report() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("SENTINEL-dir");
    let private = base.join("SENTINEL-private");
    std::fs::create_dir_all(&private).unwrap();
    std::fs::write(private.join(hygiene::PRIVATE_MARKER), "").unwrap();
    std::fs::write(base.join("SENTINEL.jsonl"), join(&sentinel_raw_lines())).unwrap();
    for arm in ["SENTINEL-a", "SENTINEL-b"] {
        let server = common::start(common::Mode::with(&["sentinel"])).await;
        let port: u16 = server.base.rsplit(':').next().unwrap().trim_end_matches("/v1").parse().unwrap();
        let profile = json!({"model": common::MODEL, "server_port": port, "bench": {"length_field": "min_tokens"}});
        let profile_path = base.join(format!("{arm}.json"));
        std::fs::write(&profile_path, profile.to_string()).unwrap();
        let corpus = s(&base.join("SENTINEL.jsonl"));
        let args = ["replay", "run", &corpus, "--mode", "frozen", "--arm", arm, "--seed", "SENTINEL"];
        let more = ["--block", "0", "--cache", "cold", "--base-url", &server.base, "--profile", &s(&profile_path)];
        assert_eq!(run(&[&args[..], &more, &["--private-dir", &s(&private)]].concat()).await.0, 1);
    }
    let (a, b) = (s(&private.join("replay-SENTINEL-a-b0.json")), s(&private.join("replay-SENTINEL-b-b0.json")));
    let report = private.join("SENTINEL-pair.json");
    let (code, all) = run(&["replay", "pair", "--base", &a, "--candidate", &b, "--json-out", &s(&report)]).await;
    clean((code, all + &std::fs::read_to_string(&report).unwrap()), 0, "a raw-tier pair");
    let outside = s(&base.join("SENTINEL-pair.json"));
    clean(run(&["replay", "pair", "--base", &a, "--candidate", &b, "--json-out", &outside]).await, 2, "outside");
    // Records that cannot pair: another seed, an unknown status, and not a record at all.
    let record: Value = serde_json::from_str(&std::fs::read_to_string(&b).unwrap()).unwrap();
    let edits: [fn(&mut Value); 3] = [
        |r| r["seed"] = json!("SENTINEL-other"),
        |r| r["turns"][0]["status"] = json!("SENTINEL"),
        |r| *r = json!("SENTINEL"),
    ];
    for (k, edit) in edits.into_iter().enumerate() {
        let mut r = record.clone();
        edit(&mut r);
        let path = private.join(format!("SENTINEL-{k}.json"));
        std::fs::write(&path, r.to_string()).unwrap();
        clean(run(&["replay", "pair", "--base", &a, "--candidate", &s(&path)]).await, 2, &format!("edit {k}"));
    }
}
