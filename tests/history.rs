//! `sonde-llm history`: a results tree of synthetic receipts scanned into one progression table and a JSON index.
#![cfg(feature = "render")]

use std::path::Path;
use std::process::Command;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sonde_llm::render::history;

fn fixture(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn put(root: &Path, rel: &str, bytes: &[u8]) {
    let path = root.join(rel);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn put_json(root: &Path, rel: &str, v: &Value) {
    put(root, rel, &serde_json::to_vec_pretty(v).unwrap());
}

/// The sample receipt as a measure block: no cells, one (empty) block.
fn measure_block() -> Value {
    let mut v = fixture("sample_receipt.json");
    (v["mode"], v["cells"], v["gates"], v["determinism"]) = (json!("measure"), json!([]), json!([]), Value::Null);
    v["measure"] = json!({
        "seed": "7", "block": 0, "arm": "base", "class": "identical",
        "key": {"model": "m", "shapes_sha256": "sha256:a", "request_sha256": "sha256:b", "verdict_sha256": "sha256:c"},
        "started_unix_s": 1.0, "ended_unix_s": 2.0, "skip_steps": 16, "shapes": []
    });
    v
}

/// Four receipts (one a tie in time whose only gate is a smoke, one newer in another time zone with no c4 floor cell,
/// no gate and an untagged image), two JSON files that are not receipts, a text file, a measure block and three broken
/// receipts.
fn tree() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let sample = fixture("sample_receipt.json");
    put_json(root, "2026-12-03/qualify.json", &sample);
    let mut tie = sample.clone();
    tie["recipe"]["model"] = json!("example/Tie");
    tie["gates"][0]["command"] = json!("gate --smoke");
    put_json(root, "2026-12-03/a-tie.json", &tie);
    put_json(root, "2026-12-03/sweep/receipt.json", &fixture("sweep_receipt.json"));
    let mut newer = sample.clone();
    newer["created_utc"] = json!("2026-12-05T08:00:30+02:00");
    newer["recipe"]["image"] = json!("localhost:5000/recipe");
    newer["gates"] = json!([]);
    newer["cells"].as_array_mut().unwrap().retain(|c| c["id"] != "floor@c4");
    put_json(root, "2026-12-05/receipt.json", &newer);

    put_json(root, "notes/other.json", &json!({"schema": "another/tool/v1", "cells": []}));
    put_json(root, "notes/list.json", &json!([1, 2]));
    put(root, "notes/readme.txt", b"not scanned");
    put_json(root, "blocks/base-0.json", &measure_block());

    let mut bad_mode = sample.clone();
    bad_mode["mode"] = json!("bogus");
    put_json(root, "broken/bad-mode.json", &bad_mode);
    let mut bad_time = sample.clone();
    bad_time["created_utc"] = json!("yesterday");
    put_json(root, "broken/bad-time.json", &bad_time);
    let bytes = serde_json::to_vec_pretty(&sample).unwrap();
    put(root, "broken/truncated.json", &bytes[..bytes.len() / 2]);
    dir
}

fn sonde_llm(args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(args).output().unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    (out.status.code(), text(&out.stdout), text(&out.stderr))
}

#[test]
fn rows_run_newest_first_with_absent_markers_and_the_sweep_at_its_levels() {
    let dir = tree();
    let h = history::scan(dir.path()).unwrap();
    assert_eq!(h.floor_concurrency, [1, 4, 8], "sweep levels add no columns");
    let md = history::to_markdown(&h);
    let rows: Vec<&str> = md.lines().take_while(|l| l.starts_with('|')).collect();
    assert_eq!(
        rows,
        [
            "| Measured (UTC) | Mode | Model | Image | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | \
             TTFT p50 c1 (s) | TTFT p50 c8 (s) | Gate | Publishable | File |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
            // 08:00:30 at +02:00 is 06:00 UTC; the port's colon is no tag, so the digest names the image.
            "| 2026-12-05 06:00 | qualify | example/Model-27B | abababababab | 84.9 (88.4) | — | 331.7 (44.9) | 0.41 | \
             1.42 | none | no gate report attached | 2026-12-05/receipt.json |",
            "| 2026-12-03 10:00 | sweep | example/Model-27B | 2026-12-03 | 92.1 | 330.2 | 571.8 | 0.41 | 0.66 | none | \
             mode sweep (an exploration curve; publishable numbers come from qualify) | 2026-12-03/sweep/receipt.json |",
            // Two receipts of one minute: by path. A smoke is no full gate.
            "| 2026-12-03 09:00 | qualify | example/Tie | 2026-12-03 | 84.9 (88.4) | 228.6 (61.7) | 331.7 (44.9) | 0.41 | \
             1.42 | none | no \\`sonde-llm gate\\` report with live and cliff rows (a check, preflight, --smoke or \
             --no-cliff run) | 2026-12-03/a-tie.json |",
            "| 2026-12-03 09:00 | qualify | example/Model-27B | 2026-12-03 | 84.9 (88.4) | 228.6 (61.7) | 331.7 (44.9) | \
             0.41 | 1.42 | PASS | yes | 2026-12-03/qualify.json |",
        ]
    );
    assert!(md.contains("4 receipt(s) listed; skipped 2 other JSON file(s) and 1 measure block(s)"), "{md}");
}

#[test]
fn measure_blocks_and_other_json_are_counted_and_broken_receipts_listed() {
    let dir = tree();
    let h = history::scan(dir.path()).unwrap();
    assert_eq!((h.skipped, h.measure_blocks), (2, 1));
    let unreadable: Vec<(&str, &str)> = h.unreadable.iter().map(|u| (u.path.as_str(), u.error.as_str())).collect();
    let expected = [
        ("broken/bad-mode.json", "is none of qualify"),
        ("broken/bad-time.json", "is not RFC 3339"),
        ("broken/truncated.json", "not JSON"),
    ];
    assert_eq!(unreadable.len(), expected.len(), "{unreadable:?}");
    for ((path, error), (want_path, want_error)) in unreadable.iter().zip(expected) {
        assert_eq!(*path, want_path);
        assert!(error.contains(want_error), "{path}: {error}");
    }
    assert!(!h.receipts.iter().any(|e| e.path.starts_with("blocks/")));
    let md = history::to_markdown(&h);
    assert!(md.contains("Unreadable (3):\n\n- broken/bad-mode.json: "), "{md}");
}

#[test]
fn the_json_index_names_each_file_by_its_bytes_and_keeps_the_numbers_whole() {
    let dir = tree();
    let out = tempfile::tempdir().unwrap();
    let json_out = out.path().join("index/history.json");
    let (code, _, stderr) =
        sonde_llm(&["history", dir.path().to_str().unwrap(), "--json-out", json_out.to_str().unwrap()]);
    assert_eq!(code, Some(0), "{stderr}");
    let index: Value = serde_json::from_slice(&std::fs::read(&json_out).unwrap()).unwrap();
    assert_eq!(index["floor_concurrency"], json!([1, 4, 8]));
    assert_eq!((index["skipped"].clone(), index["measure_blocks"].clone()), (json!(2), json!(1)));
    let receipts = index["receipts"].as_array().unwrap();
    let paths: Vec<&str> = receipts.iter().map(|e| e["path"].as_str().unwrap()).collect();
    assert_eq!(
        paths,
        [
            "2026-12-05/receipt.json",
            "2026-12-03/sweep/receipt.json",
            "2026-12-03/a-tie.json",
            "2026-12-03/qualify.json"
        ]
    );
    for e in receipts {
        let bytes = std::fs::read(dir.path().join(e["path"].as_str().unwrap())).unwrap();
        assert_eq!(e["sha256"], json!(hex::encode(Sha256::digest(&bytes))));
    }
    let newest = &receipts[0];
    assert_eq!(newest["created_utc"], json!("2026-12-05T08:00:30+02:00"));
    assert_eq!(newest["image"], json!("localhost:5000/recipe"));
    assert_eq!(newest["image_digest"], json!(format!("sha256:{}", "ab".repeat(32))));
    assert_eq!((newest["gate"].clone(), newest["publishable"].clone()), (Value::Null, json!(false)));
    assert_eq!(newest["unpublishable"], json!("no gate report attached"));
    assert_eq!(
        newest["floor"][0],
        json!({"concurrency": 1, "decode_aggregate_tok_s": 84.9, "decode_tok_s_p50": 88.4, "throughput_tok_s": null,
               "ttft_s_p50": 0.41})
    );
    assert_eq!(newest["floor"][1]["decode_aggregate_tok_s"], Value::Null);
    assert_eq!(receipts[1]["floor"][2]["throughput_tok_s"], json!(571.8));
    assert_eq!(receipts[3]["gate"], json!("PASS"));
    assert_eq!((receipts[3]["publishable"].clone(), receipts[3]["unpublishable"].clone()), (json!(true), Value::Null));
    assert_eq!(index["unreadable"].as_array().unwrap().len(), 3);
}

#[test]
fn two_scans_print_and_write_the_same_bytes() {
    let dir = tree();
    let out = tempfile::tempdir().unwrap();
    let run = |n: u32| {
        let (md, js) = (out.path().join(format!("h{n}.md")), out.path().join(format!("h{n}.json")));
        let args = [
            "history",
            dir.path().to_str().unwrap(),
            "--markdown-out",
            md.to_str().unwrap(),
            "--json-out",
            js.to_str().unwrap(),
        ];
        let (code, stdout, stderr) = sonde_llm(&args);
        assert_eq!(code, Some(0), "{stderr}");
        assert_eq!(stdout.as_bytes(), std::fs::read(&md).unwrap(), "stdout is the Markdown file");
        (stdout, std::fs::read(&js).unwrap())
    };
    assert_eq!(run(1), run(2));
}

#[test]
fn a_missing_directory_is_invalid_input() {
    let dir = tempfile::tempdir().unwrap();
    let (code, _, stderr) = sonde_llm(&["history", dir.path().join("absent").to_str().unwrap()]);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("is not a directory"), "{stderr}");
}

#[test]
fn kv_pool_column_appears_when_recorded_and_formats_with_commas() {
    let dir = tempfile::tempdir().unwrap();
    let mut r = fixture("sample_receipt.json");
    r["kv_pool_tokens"] = json!(1_749_215);
    std::fs::write(dir.path().join("r1.json"), serde_json::to_string_pretty(&r).unwrap()).unwrap();
    let h = history::scan(dir.path()).unwrap();
    assert_eq!(h.receipts[0].kv_pool_tokens, Some(1_749_215));
    let md = history::to_markdown(&h);
    assert!(md.contains("| KV pool |"), "{md}");
    assert!(md.contains("| 1,749,215 |"), "{md}");
    let (rmd, _) = history::readme_table(&h, &h.receipts[0].model, "base", false).unwrap();
    assert!(rmd.contains("| KV pool |") && rmd.contains("| 1,749,215 |"), "{rmd}");
}

#[test]
fn a_waived_fail_stays_a_fail_with_its_reason_while_the_receipt_is_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let mut r = fixture("sample_receipt.json");
    let g = &mut r["gates"][0];
    (g["status"], g["counts"]["fail"]) = (json!("FAIL"), json!(1));
    g["rows"]
        .as_array_mut()
        .unwrap()
        .push(json!({"layer": "live", "id": "chat-canberra", "need": "N12", "status": "FAIL"}));
    put_json(dir.path(), "2026-12-08/qualify.json", &r);
    let receipt = dir.path().join("2026-12-08/qualify.json");
    let sha = hex::encode(Sha256::digest(std::fs::read(&receipt).unwrap()));
    let waiver = |sha: &str, reason: &str| {
        json!({"receipt_sha256": sha, "check": "live/chat-canberra", "reason": reason,
               "waived_utc": "2026-12-08T16:00:00Z", "command": "release promote"})
    };
    let sidecar = json!({"schema": "sonde-llm/waivers/v1",
                         "waivers": [waiver(&"cd".repeat(32), "for other bytes"), waiver(&sha, "near-tie accepted")]});
    put_json(dir.path(), "2026-12-08/qualify.waivers.json", &sidecar);

    let h = history::scan(dir.path()).unwrap();
    let e = &h.receipts[0];
    assert_eq!((e.publishable, e.publishable_with_waivers), (false, Some(true)));
    assert_eq!(e.waivers.len(), 1, "only the waiver for these bytes applies");
    let md = history::to_markdown(&h);
    assert!(md.contains("| FAIL; live/chat-canberra FAIL, waived: near-tie accepted | with waiver |"), "{md}");
    assert_eq!(h.skipped, 1, "the sidecar is no receipt");
    let index = serde_json::to_value(&h).unwrap();
    assert_eq!(index["receipts"][0]["gate"], json!("FAIL"));
    assert_eq!(index["receipts"][0]["waivers"][0]["reason"], json!("near-tie accepted"));

    // The card and recipe.md of `render` find it beside the receipt too.
    let out = dir.path().join("out");
    let (code, _, stderr) =
        sonde_llm(&["render", "--receipt", receipt.to_str().unwrap(), "--out", out.to_str().unwrap()]);
    assert_eq!(code, Some(0), "{stderr}");
    assert!(stderr.contains("live/chat-canberra FAIL, waived: near-tie accepted"), "{stderr}");
    let md = std::fs::read_to_string(out.join("recipe.md")).unwrap();
    assert!(md.contains("FAIL, waived: near-tie accepted |"), "{md}");

    // Other bytes (an edited receipt) no longer match: plain FAIL, and the reason the receipt is withheld.
    r["notes"] = json!(["edited after the waiver"]);
    put_json(dir.path(), "2026-12-08/qualify.json", &r);
    let h = history::scan(dir.path()).unwrap();
    assert!(h.receipts[0].waivers.is_empty() && h.receipts[0].publishable_with_waivers.is_none());
    assert!(history::to_markdown(&h).contains("| FAIL | the gate report is FAIL |"));

    // A sidecar that cannot be read is listed, never silently dropped.
    put(dir.path(), "2026-12-08/qualify.waivers.json", b"{");
    let h = history::scan(dir.path()).unwrap();
    assert_eq!(h.unreadable[0].path, "2026-12-08/qualify.waivers.json");
}

#[test]
fn a_waived_fail_of_another_attached_report_never_reads_as_pass() {
    // The full gate report passes; a second attached check report fails the waived row.
    let dir = tempfile::tempdir().unwrap();
    let mut r = fixture("sample_receipt.json");
    let check = json!({"command": "check", "status": "FAIL", "counts": {"pass": 1, "fail": 1, "warn": 0, "skip": 0},
                       "rows": [{"layer": "live", "id": "telemetry", "need": "N10", "status": "PASS"},
                                {"layer": "live", "id": "chat-canberra", "need": "N12", "status": "FAIL"}]});
    r["gates"].as_array_mut().unwrap().push(check);
    put_json(dir.path(), "2026-12-08/qualify.json", &r);
    let sha = hex::encode(Sha256::digest(std::fs::read(dir.path().join("2026-12-08/qualify.json")).unwrap()));
    let sidecar = json!({"schema": "sonde-llm/waivers/v1", "waivers": [{"receipt_sha256": sha,
        "check": "live/chat-canberra", "reason": "accepted", "waived_utc": "2026-12-08T16:00:00Z",
        "command": "release promote"}]});
    put_json(dir.path(), "2026-12-08/qualify.waivers.json", &sidecar);

    let h = history::scan(dir.path()).unwrap();
    assert_eq!(h.receipts[0].unpublishable.as_deref(), Some("the check report is FAIL"));
    let md = history::to_markdown(&h);
    assert!(md.contains("| PASS; live/chat-canberra FAIL, waived: accepted | with waiver |"), "{md}");
}
