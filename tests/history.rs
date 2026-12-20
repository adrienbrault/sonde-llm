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
fn kv_pool_column_appears_when_recorded_in_full_in_history_and_compact_in_the_readme() {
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
    assert!(rmd.contains("| KV pool |") && rmd.contains("| 1.75M |"), "{rmd}");
}

fn sha8(path: &Path) -> String {
    hex::encode(Sha256::digest(std::fs::read(path).unwrap()))[..8].to_string()
}

/// A workload whose one component differs by `count`.
fn workload(count: u32) -> Value {
    let components = json!({"floor_long": {"count": count}}).as_object().unwrap().clone();
    serde_json::to_value(sonde_llm::bench::receipt::Workload::new(components)).unwrap()
}

/// Seven releases of one recipe, one a day from 2026-12-01: `rN/receipt.json` with a c1 decode aggregate of 80 + N.
/// Releases three to seven are labelled in the receipt; the first two predate labels.
fn seven(root: &Path, edit: impl Fn(u32, &mut Value)) -> Vec<String> {
    (1..=7)
        .map(|n| {
            let mut r = fixture("sample_receipt.json");
            r["created_utc"] = json!(format!("2026-12-{n:02}T10:00:00Z"));
            r["cells"][0]["decode_aggregate_tok_s"] = json!(80.0 + f64::from(n));
            if n >= 3 {
                r["recipe"]["release"] = json!(format!("r{n}"));
            }
            edit(n, &mut r);
            put_json(root, &format!("r{n}/receipt.json"), &r);
            sha8(&root.join(format!("r{n}/receipt.json")))
        })
        .collect()
}

#[test]
fn the_readme_progression_shows_the_five_newest_releases_and_folds_the_rest_with_the_same_header() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let sha = seven(root, |n, r| {
        if n == 6 {
            r["recipe"]["description"] = json!("New attention kernel (`+4.1 %` c1) ([Verdict][v6])");
        }
    });
    // A release note relabels r5 and describes it; one that sets only a description keeps r4's own label.
    let note = |v: Value| {
        let mut v = v;
        v["schema"] = json!("sonde-llm/release-note/v1");
        v
    };
    put_json(root, "r5/receipt.release.json", &note(json!({"release": "r5b", "description": "Relabelled later"})));
    put_json(root, "r4/receipt.release.json", &note(json!({"description": "Described later"})));
    let h = history::scan(dir.path()).unwrap();
    assert!(h.unreadable.is_empty(), "{:?}", h.unreadable);
    assert_eq!(h.skipped, 2, "release notes are no receipts");
    let (table, rows) = history::readme_table(&h, "example/Model-27B", "base", false).unwrap();
    assert_eq!(rows, 7);
    let header = "| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | TTFT (s)<br>c1<br>c8 | Prefill | \
                  Receipt | Description |";
    let align = "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |";
    let row = |n: u32, label: &str, description: &str| {
        format!(
            "| {label}<br>`26-12-{n:02}` | {}.0 (88.4) | 228.6 (61.7) | 331.7 (44.9) | 0.41<br>1.42 | 9.09k cold | `{}` | \
             {description} |",
            80 + n,
            sha[n as usize - 1]
        )
    };
    let lines: Vec<String> = table.lines().map(String::from).collect();
    let expected = [
        header.to_string(),
        align.into(),
        row(7, "**r7**", "—"),
        row(6, "**r6**", "New attention kernel (`+4.1 %` c1) ([Verdict][v6])"),
        row(5, "**r5b**", "Relabelled later"),
        row(4, "**r4**", "Described later"),
        row(3, "**r3**", "—"),
        "".into(),
        "<details>".into(),
        "<summary>Earlier releases (2)</summary>".into(),
        "".into(),
        header.into(),
        align.into(),
        // Older receipts, without a label: the image tag.
        row(2, "**2026-12-03**", "—"),
        row(1, "**2026-12-03**", "—"),
        "".into(),
        "</details>".into(),
        "".into(),
    ];
    assert_eq!(lines[..expected.len()], expected, "{table}");
    assert_eq!(lines.len(), expected.len() + 1, "only the legend follows, no boundary: {table}");
    let legend = &lines[expected.len()];
    // No number of its own: every number on the page is a receipt's.
    let numbers = legend.replace("p50", "");
    assert!(legend.starts_with("Release is the release label") && !numbers.contains(char::is_numeric), "{legend}");

    // Five receipts or fewer: no collapsible table.
    std::fs::remove_dir_all(root.join("r1")).unwrap();
    std::fs::remove_dir_all(root.join("r2")).unwrap();
    let h5 = history::scan(dir.path()).unwrap();
    let (table5, _) = history::readme_table(&h5, "example/Model-27B", "base", false).unwrap();
    assert!(!table5.contains("<details>") && !table5.contains("<summary>"), "{table5}");

    // The history table and its index carry the label and description; old receipts carry neither.
    let md = history::to_markdown(&h);
    let first = md.lines().next().unwrap();
    assert!(first.starts_with("| Measured (UTC) | Mode | Model | Image | Release | Floor c1"), "{first}");
    assert!(first.ends_with("| Gate | Publishable | Description | File |"), "{first}");
    assert!(md.contains("| 2026-12-03 | r5b | 85.0 (88.4) |"), "{md}");
    assert!(md.contains("| yes | Relabelled later | r5/receipt.json |"), "{md}");
    assert!(md.contains("| 2026-12-03 | — | 81.0 (88.4) |") && md.contains("| yes | — | r1/receipt.json |"), "{md}");
    let index = serde_json::to_value(&h).unwrap();
    let by = |path: &str| index["receipts"].as_array().unwrap().iter().find(|e| e["path"] == path).unwrap().clone();
    assert_eq!(
        (by("r5/receipt.json")["release"].clone(), by("r4/receipt.json")["release"].clone()),
        (json!("r5b"), json!("r4"))
    );
    assert_eq!(by("r4/receipt.json")["description"], json!("Described later"));
    let old = by("r1/receipt.json");
    assert!(old.get("release").is_none() && old.get("description").is_none(), "{old}");
    assert_eq!((old["prefill_tok_s"].clone(), old["prefill_cold"].clone()), (json!(9090.2), json!(true)));
}

#[test]
fn a_workload_boundary_at_the_fold_is_named_by_the_summary_and_others_keep_their_marker_row() {
    // r1 and r2 measured another workload than r3 to r7: the boundary falls between the last row shown and the first
    // folded one.
    let dir = tempfile::tempdir().unwrap();
    seven(dir.path(), |n, r| r["workload"] = workload(if n <= 2 { 8 } else { 16 }));
    let h = history::scan(dir.path()).unwrap();
    let (table, _) = history::readme_table(&h, "example/Model-27B", "base", false).unwrap();
    // Raw HTML: the summary does not carry the Markdown escape the marker rows do.
    assert!(
        table.contains("\n<summary>Earlier releases (2; workload changed: floor_long.count)</summary>\n"),
        "{table}"
    );
    assert!(!table.contains("*Workload changed"), "no marker row at either side of the fold: {table}");
    assert!(table.ends_with("numbers above it do not compare with numbers below."), "{table}");

    // Between two rows shown: a marker row there, and a plain summary.
    let dir = tempfile::tempdir().unwrap();
    seven(dir.path(), |n, r| r["workload"] = workload(if n <= 3 { 8 } else { 16 }));
    let h = history::scan(dir.path()).unwrap();
    let (table, _) = history::readme_table(&h, "example/Model-27B", "base", false).unwrap();
    let lines: Vec<&str> = table.lines().collect();
    assert!(lines[5].starts_with("| **r4**") && lines[7].starts_with("| **r3**"), "{table}");
    assert!(
        lines[6].starts_with("| *Workload changed between the rows above and below (floor\\_long.count)"),
        "{table}"
    );
    assert!(table.contains("<summary>Earlier releases (2)</summary>"), "{table}");
}

#[test]
fn the_ttft_column_lists_only_the_kept_concurrencies() {
    for (keep, header, cell) in
        [(&["floor@c1"][..], "TTFT (s)<br>c1", "| 0.41 |"), (&["floor@c8"][..], "TTFT (s)<br>c8", "| 1.42 |")]
    {
        let dir = tempfile::tempdir().unwrap();
        let mut r = fixture("sample_receipt.json");
        r["cells"]
            .as_array_mut()
            .unwrap()
            .retain(|c| c["kind"] != "floor" || keep.contains(&c["id"].as_str().unwrap()));
        put_json(dir.path(), "receipt.json", &r);
        let h = history::scan(dir.path()).unwrap();
        let (table, _) = history::readme_table(&h, "example/Model-27B", "base", false).unwrap();
        assert!(table.lines().next().unwrap().contains(&format!("| {header} |")), "{table}");
        assert!(table.lines().nth(2).unwrap().contains(cell), "{table}");
    }
}

#[test]
fn prefill_is_the_appended_mean_else_the_cold_mean_marked_cold_else_absent() {
    let dir = tempfile::tempdir().unwrap();
    let cell = |id: &str, cached: f64, rate: f64| {
        json!({"id": id, "kind": "prefill", "concurrency": 1, "requests": 1, "errors": 0, "wall_s": 1.0,
               "max_tokens": 1, "early_stops": 0, "prompt_tokens_p50": 2.0 * cached, "cached_tokens_p50": cached,
               "prefill_tok_s": rate})
    };
    // Appended steps beside the cold cell: their mean alone.
    let mut append = fixture("sample_receipt.json");
    append["created_utc"] = json!("2026-12-05T10:00:00Z");
    let cells = append["cells"].as_array_mut().unwrap();
    cells.extend([cell("prefill@8192", 4096.0, 30_000.0), cell("prefill@16384", 8192.0, 32_600.0)]);
    put_json(dir.path(), "append.json", &append);
    put_json(dir.path(), "cold.json", &fixture("sample_receipt.json"));
    // No prefill cell, and no label, tag or digest to name it.
    let mut none = fixture("sample_receipt.json");
    none["created_utc"] = json!("2026-12-01T10:00:00Z");
    none["cells"].as_array_mut().unwrap().retain(|c| c["kind"] != "prefill");
    (none["recipe"]["image"], none["recipe"]["image_digest"]) = (Value::Null, Value::Null);
    put_json(dir.path(), "none.json", &none);
    let h = history::scan(dir.path()).unwrap();
    let (table, _) = history::readme_table(&h, "example/Model-27B", "base", true).unwrap();
    let rows: Vec<&str> = table.lines().skip(2).take(3).collect();
    assert!(rows[0].contains("| 31.3k |") && rows[0].starts_with("| **2026-12-03**<br>`26-12-05`"), "{table}");
    assert!(rows[1].contains("| 9.09k cold |"), "{table}");
    assert!(rows[2].contains("| 0.41<br>1.42 | — |") && rows[2].starts_with("| —<br>`26-12-01` |"), "{table}");
    let e = &h.receipts[0];
    assert_eq!((e.prefill_tok_s, e.prefill_cold), (Some(31_300.0), false));
}

#[test]
fn an_unreadable_release_note_is_listed_and_its_receipt_keeps_its_own_label() {
    let dir = tempfile::tempdir().unwrap();
    let mut r = fixture("sample_receipt.json");
    r["recipe"]["release"] = json!("r1");
    put_json(dir.path(), "a/receipt.json", &r);
    put_json(
        dir.path(),
        "a/receipt.release.json",
        &json!({"schema": "sonde-llm/release-note/v1", "description": "a | b"}),
    );
    // A receipt whose own description could split a row is refused like any invalid receipt.
    r["recipe"]["description"] = json!("two\nlines");
    put_json(dir.path(), "b/receipt.json", &r);
    let h = history::scan(dir.path()).unwrap();
    let unreadable: Vec<(&str, &str)> = h.unreadable.iter().map(|u| (u.path.as_str(), u.error.as_str())).collect();
    assert_eq!(unreadable.len(), 2, "{unreadable:?}");
    assert_eq!(unreadable[0].0, "a/receipt.release.json");
    assert!(unreadable[0].1.contains("without `|`"), "{unreadable:?}");
    assert!(unreadable[1].0 == "b/receipt.json" && unreadable[1].1.contains("recipe description"), "{unreadable:?}");
    assert_eq!(
        (h.receipts.len(), h.receipts[0].release.as_deref(), h.receipts[0].description.as_deref()),
        (1, Some("r1"), None)
    );
    let (table, _) = history::readme_table(&h, "example/Model-27B", "base", false).unwrap();
    assert!(table.contains("| **r1**<br>`26-12-03` |"), "{table}");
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

/// A valid hand-written summary of a pre-qualification measurement.
fn legacy(model: &str, measured: &str) -> Value {
    json!({
        "schema": "sonde-llm/legacy-summary/v1", "model": model, "measured_utc": measured,
        "release": "r0", "description": "Old copy", "source": "old/table.md",
        "floor": [{"concurrency": 1, "decode_aggregate_tok_s": 70.0, "decode_tok_s_p50": 75.0,
                   "ttft_s_p50": 0.5}],
        "prefill_tok_s": 8000.0, "kv_pool_tokens": 100000
    })
}

#[test]
fn legacy_summaries_are_a_second_table_never_a_receipt_or_a_progression_row() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    put_json(root, "r.json", &fixture("sample_receipt.json"));
    put_json(root, "old.json", &legacy("example/Model-27B", "2026-11-01T10:00:00Z"));
    put_json(root, "other.json", &legacy("example/Other", "2026-10-01T10:00:00Z"));

    let h = history::scan(root).unwrap();
    assert_eq!((h.receipts.len(), h.legacy_summaries.len(), h.skipped), (1, 2, 0));
    assert_eq!(h.legacy_summaries[1].model, "example/Other", "newest first, ties by path");
    let md = history::to_markdown(&h);
    assert!(md.contains("Earlier measurements, before qualification receipts:"), "{md}");
    let header = "| Measured (UTC) | Model | Release | Floor c1 (tok/s) | TTFT p50 c1 (s) | Prefill | KV pool | \
                  Description | Source | File |";
    assert!(md.contains(header), "{md}");
    assert!(
        md.contains(
            "| 2026-11-01 10:00 | example/Model-27B | r0 | 70.0 (75.0) | 0.50 | 8.00k | 100k | Old copy | \
                     old/table.md | old.json |"
        ),
        "{md}"
    );
    assert!(md.contains("2 legacy summaries listed separately: hand-written, not receipts."), "{md}");

    let index = serde_json::to_value(&h).unwrap();
    assert_eq!(index["legacy_summaries"].as_array().unwrap().len(), 2);
    let oldest = &index["legacy_summaries"][1];
    assert_eq!(
        (oldest["path"].clone(), oldest["model"].clone(), oldest["release"].clone()),
        (json!("other.json"), json!("example/Other"), json!("r0"))
    );
    assert_eq!(oldest["floor"][0]["decode_aggregate_tok_s"], json!(70.0));
    // No sweep marker leaks into a legacy floor.
    assert!(oldest["floor"][0].get("throughput_tok_s").is_none(), "{oldest}");

    // The README progression gets the same columns and a dash for Receipt; another model is left out.
    let (readme, rows) = history::readme_table(&h, "example/Model-27B", "base", false).unwrap();
    assert_eq!(rows, 1);
    assert!(readme.contains("<summary>Earlier measurements, before qualification receipts (1)</summary>"), "{readme}");
    assert!(
        readme.contains("| **r0**<br>`26-11-01` | 70.0 (75.0) | — | — | 0.50<br>— | 8.00k | — | Old copy |"),
        "{readme}"
    );
    assert!(!readme.contains("example/Other") && !readme.contains("other.json"), "{readme}");

    // Summaries alone make no progression.
    let only = tempfile::tempdir().unwrap();
    put_json(only.path(), "old.json", &legacy("example/Model-27B", "2026-11-01T10:00:00Z"));
    let h = history::scan(only.path()).unwrap();
    assert!(h.receipts.is_empty() && h.legacy_summaries.len() == 1);
    assert!(history::readme_table(&h, "example/Model-27B", "base", false).is_none());
}

#[test]
fn a_legacy_floor_omits_fields_it_does_not_carry() {
    let dir = tempfile::tempdir().unwrap();
    put_json(
        dir.path(),
        "bare.json",
        &json!({"schema": "sonde-llm/legacy-summary/v1", "model": "example/Model-27B",
                "measured_utc": "2026-11-01T10:00:00Z", "floor": [{"concurrency": 1, "decode_aggregate_tok_s": 60.0}]}),
    );
    let h = history::scan(dir.path()).unwrap();
    let index = serde_json::to_value(&h).unwrap();
    let floor = &index["legacy_summaries"][0]["floor"][0];
    assert_eq!(floor["concurrency"], json!(1));
    assert_eq!(floor["decode_aggregate_tok_s"], json!(60.0));
    for absent in ["decode_tok_s_p50", "ttft_s_p50", "throughput_tok_s"] {
        assert!(floor.get(absent).is_none(), "{absent} was serialized: {floor}");
    }
}

#[test]
fn a_legacy_summary_that_is_not_the_declared_schema_is_unreadable() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let mut unknown = legacy("example/Model-27B", "2026-11-01T10:00:00Z");
    unknown["extra"] = json!(1);
    put_json(root, "unknown.json", &unknown);
    let mut wrong = legacy("example/Model-27B", "2026-11-01T10:00:00Z");
    wrong["schema"] = json!("sonde-llm/legacy-summary/v2");
    put_json(root, "wrong.json", &wrong);
    let time = legacy("example/Model-27B", "yesterday");
    put_json(root, "time.json", &time);
    let mut table = legacy("example/Model-27B", "2026-11-01T10:00:00Z");
    table["source"] = json!("a | b");
    put_json(root, "source.json", &table);
    let h = history::scan(root).unwrap();
    assert!(h.legacy_summaries.is_empty(), "{:?}", h.legacy_summaries);
    let errors: Vec<&str> = h.unreadable.iter().map(|u| u.error.as_str()).collect();
    assert_eq!(errors.len(), 4, "{errors:?}");
    assert!(errors.iter().any(|e| e.contains("unknown field `extra`")), "{errors:?}");
    assert!(errors.iter().any(|e| e.contains("legacy-summary/v2")), "{errors:?}");
    assert!(errors.iter().any(|e| e.contains("is not RFC 3339")), "{errors:?}");
    assert!(errors.iter().any(|e| e.contains("source")), "{errors:?}");
}

#[test]
fn a_build_change_inside_a_progression_marks_the_newer_row_and_its_json() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let receipt = |day: u32, build: Option<&str>, model: &str| {
        let mut r = fixture("sample_receipt.json");
        r["created_utc"] = json!(format!("2026-12-{day:02}T10:00:00Z"));
        r["recipe"]["model"] = json!(model);
        if let Some(b) = build {
            r["tool_build"] = json!(b);
        }
        r
    };
    // One progression changes build at r3; another model starts at r2's build, which is no change for it.
    put_json(root, "r1/receipt.json", &receipt(1, Some("0.1.0-aaa"), "example/Model-27B"));
    put_json(root, "r2/receipt.json", &receipt(2, Some("0.1.0-aaa"), "example/Model-27B"));
    put_json(root, "r3/receipt.json", &receipt(3, Some("0.1.0-bbb"), "example/Model-27B"));
    put_json(root, "other/receipt.json", &receipt(2, Some("0.1.0-bbb"), "example/Other"));

    let h = history::scan(root).unwrap();
    let md = history::to_markdown(&h);
    assert!(md.lines().next().unwrap().contains("| Build |"), "{md}");
    assert!(md.contains("| 0.1.0-bbb (changed) |"), "{md}");
    let marked = md.lines().filter(|l| l.starts_with('|')).filter(|l| l.contains("(changed)")).count();
    assert_eq!(marked, 1, "only the newer receipt of that progression: {md}");
    assert!(md.contains("| 0.1.0-aaa |") && md.contains("| 0.1.0-bbb |"), "{md}");

    let index = serde_json::to_value(&h).unwrap();
    let by = |path: &str| index["receipts"].as_array().unwrap().iter().find(|e| e["path"] == path).unwrap().clone();
    assert_eq!(by("r3/receipt.json")["build_changed"], json!(true));
    assert!(by("r2/receipt.json").get("build_changed").is_none(), "false is not serialized");
    assert!(by("other/receipt.json").get("build_changed").is_none());

    // A missing build on either side claims no change.
    let dir = tempfile::tempdir().unwrap();
    put_json(dir.path(), "a/receipt.json", &receipt(1, None, "example/Model-27B"));
    put_json(dir.path(), "b/receipt.json", &receipt(2, Some("0.1.0-bbb"), "example/Model-27B"));
    let h = history::scan(dir.path()).unwrap();
    assert!(!h.receipts.iter().any(|e| e.build_changed), "{:?}", h.receipts);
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

#[test]
fn chart_keeps_missing_tails_and_excluded_cells_out_of_both_layouts() {
    let dir = tempfile::tempdir().unwrap();
    let out = tempfile::tempdir().unwrap();
    let mut r = fixture("sample_receipt.json");
    r["recipe"]["description"] = json!("private-description-sentinel");
    let cells = r["cells"].as_array_mut().unwrap();
    for c in cells.iter_mut().filter(|c| c["kind"] == "floor") {
        c.as_object_mut().unwrap().remove("ttft_s_p99");
        if c["concurrency"] == 4 {
            c["errors"] = 1.into();
            c["decode_tok_s_p50"] = 98765.0.into();
        }
    }
    put_json(dir.path(), "internal-location.json", &r);
    put_json(dir.path(), "previous.json", &fixture("render/previous_receipt.json"));
    let spec = json!({"title":"History <example>","ttft_concurrency":8,"releases":[
        {"source":"previous.json","label":"First","floor_method":"Short"},
        {"source":"internal-location.json","label":"Last","floor_method":"Longer prompts"}
    ]});
    let config = dir.path().join("spec.json");
    put_json(dir.path(), "spec.json", &spec);
    let args = [
        "history",
        dir.path().to_str().unwrap(),
        "--chart-spec",
        config.to_str().unwrap(),
        "--chart-out",
        out.path().to_str().unwrap(),
    ];
    assert_eq!(sonde_llm(&args).0, Some(0));
    for name in ["release-history.svg", "release-history-wide.svg"] {
        let s = std::fs::read_to_string(out.path().join(name)).unwrap();
        assert!(s.contains("History &lt;example&gt;") && s.contains("Longer prompts") && s.contains("excluded"));
        for mark in [
            "First · 2026-11-20 UTC · Time to first token p50: 1510",
            "First · 2026-11-20 UTC · Time to first token p99: 5370",
            "Last · 2026-12-03 UTC · Aggregate decode : 331.7",
            "Last · 2026-12-03 UTC · Time to first token p50: 1420",
        ] {
            assert!(s.contains(mark), "{mark}");
        }
        for absent in [
            "internal-location",
            "private-description-sentinel",
            "98765",
            "Last · 2026-12-03 UTC · Time to first token p99",
        ] {
            assert!(!s.contains(absent), "{absent}");
        }
    }
    let png = std::fs::read(out.path().join("release-history-wide.png")).unwrap();
    assert_eq!(&png[16..24], &[0, 0, 6, 64, 0, 0, 3, 132]);
    let mut stale = spec;
    stale["releases"][0]["sha256"] = json!("sha256:stale");
    put_json(dir.path(), "spec.json", &stale);
    assert_ne!(sonde_llm(&args).0, Some(0));
    assert_eq!(png, std::fs::read(out.path().join("release-history-wide.png")).unwrap());
}

#[test]
fn chart_score_refuses_other_measure_blocks_with_the_same_arm_names() {
    let dir = tempfile::tempdir().unwrap();
    let out = tempfile::tempdir().unwrap();
    let root = dir.path();
    put_json(root, "a.json", &fixture("render/previous_receipt.json"));
    put_json(root, "b.json", &fixture("sample_receipt.json"));
    let hash = |path: &str| format!("sha256:{}", hex::encode(Sha256::digest(std::fs::read(root.join(path)).unwrap())));
    let block = |c: char| format!("sha256:{}", c.to_string().repeat(64));
    let score = json!({"schema":"sonde-llm/workload-score/v1","decision":"covered","insufficient":false,
        "profile":{"sha256":block('f')},"inputs":{"base":"control","candidate":"change","pairs":1,"pairs_used":1,
        "blocks":[{"sha256":block('a')},{"sha256":block('b')}]}, "coverage":{"share":0.25},"modeled":{"share":1.0},
        "score":{"covered_saved_s_per_request_hour":7.5,"lower_bound":null,"upper_bound":null,"speed_only":true}});
    put_json(root, "score.json", &score);
    let mut spec = json!({"releases":[{"source":"a.json","sha256":hash("a.json"),"arms":["control"]},
        {"source":"b.json","sha256":hash("b.json"),"arms":["change"],"score":{"path":"score.json",
        "sha256":hash("score.json"),"base":1,"pairs":[[block('a'),block('c')]]}}]});
    let config = root.join("spec.json");
    let args = [
        "history",
        root.to_str().unwrap(),
        "--chart-spec",
        config.to_str().unwrap(),
        "--chart-out",
        out.path().to_str().unwrap(),
    ];
    put_json(root, "spec.json", &spec);
    let (status, _, err) = sonde_llm(&args);
    assert_ne!(status, Some(0));
    assert!(err.contains("measure-block hashes"));
    spec["releases"][1]["score"]["pairs"][0][1] = json!(block('b'));
    put_json(root, "spec.json", &spec);
    assert_eq!(sonde_llm(&args).0, Some(0));
    for name in ["release-history.svg", "release-history-wide.svg"] {
        let s = std::fs::read_to_string(out.path().join(name)).unwrap();
        assert!(s.contains("Workload score : 7.5") && s.contains("25.00% coverage"));
    }
}

#[test]
fn legacy_means_connect_within_their_method_and_projections_bind_to_the_measured_change() {
    let dir = tempfile::tempdir().unwrap();
    let out = tempfile::tempdir().unwrap();
    let root = dir.path();
    let hash = |path: &str| format!("sha256:{}", hex::encode(Sha256::digest(std::fs::read(root.join(path)).unwrap())));
    let receipt = fixture("sample_receipt.json");
    for (name, day) in [("a.legacy.json", 1), ("b.legacy.json", 2)] {
        put_json(
            root,
            name,
            &json!({
                "schema": "sonde-llm/legacy-summary/v1", "model": receipt["recipe"]["model"],
                "measured_utc": format!("2026-01-{day:02}T00:00:00Z"),
                "floor": [{"concurrency":1,"decode_tok_s_mean":42.0}]
            }),
        );
    }
    put_json(root, "c.json", &receipt);
    let mut projection = json!({"schema":"sonde-llm/workload-projection/v1","profile":"Example workload",
        "baseline_sha256":hash("b.legacy.json"),"candidate_sha256":hash("c.json"),"saved_s_per_request_hour":9.0,
        "sensitivity_low":8.0,"sensitivity_high":12.0});
    put_json(root, "projection.json", &projection);
    let mut spec = json!({"releases":[
        {"source":"a.legacy.json","label":"A","legacy":true,"sha256":hash("a.legacy.json"),"floor_method":"Cached mean"},
        {"source":"b.legacy.json","label":"B","legacy":true,"sha256":hash("b.legacy.json")},
        {"source":"c.json","label":"C","floor_method":"Fresh median","sha256":hash("c.json"),"projection":{"path":"projection.json","sha256":hash("projection.json")}}
    ]});
    let config = root.join("spec.json");
    let args = [
        "history",
        root.to_str().unwrap(),
        "--chart-spec",
        config.to_str().unwrap(),
        "--chart-out",
        out.path().to_str().unwrap(),
    ];
    put_json(root, "spec.json", &spec);
    let result = sonde_llm(&args);
    assert_eq!(result.0, Some(0), "{}", result.2);
    for name in ["release-history.svg", "release-history-wide.svg"] {
        let chart = std::fs::read_to_string(out.path().join(name)).unwrap();
        assert_eq!(chart.matches("stroke-dasharray=\"5 3\"").count(), 1);
        assert!(chart.contains("Modeled workload score : 9") && chart.contains("Example workload vs B"));
    }
    projection["baseline_sha256"] = json!(hash("a.legacy.json"));
    put_json(root, "projection.json", &projection);
    spec["releases"][2]["projection"]["sha256"] = json!(hash("projection.json"));
    put_json(root, "spec.json", &spec);
    assert!(sonde_llm(&args).2.contains("adjacent pinned releases"));
}

#[test]
fn history_chart_renders_noise_bands_and_breaks_at_regime_changes() {
    let dir = tempfile::tempdir().unwrap();
    let out = tempfile::tempdir().unwrap();
    let root = dir.path();
    let hash = |path: &str| format!("sha256:{}", hex::encode(Sha256::digest(std::fs::read(root.join(path)).unwrap())));
    for (name, day, kl_val) in [("r1.json", 1, 0.032), ("r2.json", 2, 0.0239), ("r3.json", 3, 0.0226)] {
        let mut receipt = fixture("sample_receipt.json");
        receipt["created_utc"] = json!(format!("2026-02-{day:02}T00:00:00Z"));
        receipt["recipe"]["release"] = json!(format!("rel-{day}"));
        put_json(root, name, &receipt);
        let _ = kl_val;
    }
    let spec = json!({
        "floor_noise_pct": 2.5,
        "prefill_noise_pct": 3.0,
        "releases": [
            {"source": "r1.json", "label": "R1", "sha256": hash("r1.json"), "kl_nats": 0.032, "kl_band": 0.002},
            {"source": "r2.json", "label": "R2", "sha256": hash("r2.json"), "kl_method": "Live KL", "kl_nats": 0.0239, "kl_band": 0.0015},
            {"source": "r3.json", "label": "R3", "sha256": hash("r3.json"), "kl_nats": 0.0226}
        ]
    });
    put_json(root, "spec.json", &spec);
    let spec_path = root.join("spec.json");
    let args = [
        "history",
        root.to_str().unwrap(),
        "--chart-spec",
        spec_path.to_str().unwrap(),
        "--chart-out",
        out.path().to_str().unwrap(),
    ];
    let result = sonde_llm(&args);
    assert_eq!(result.0, Some(0), "{}", result.2);
    for name in ["release-history.svg", "release-history-wide.svg"] {
        let svg = std::fs::read_to_string(out.path().join(name)).unwrap();
        assert!(svg.contains("<polygon"), "{name} missing noise ribbon polygon");
        assert!(svg.contains("band ±2.5%"), "{name} missing floor band label");
        assert!(svg.contains("band ±0.0015"), "{name} missing KL band label");
        assert!(svg.contains("(band 0.0211–0.0241)"), "{name} missing KL tooltip band");
    }
}
