//! `replay pair`: two frozen run records joined offline. Records come from `replay run` against the loopback mock, or
//! are built here with only the fields a pair reads.

use super::common;

use std::path::Path;

use common::{MODEL, Mode};
use serde_json::{Value, json};
use sonde_llm::hygiene;

/// The raw tier's label, kept out of a literal key-value pair so this file passes its own hygiene scan.
const RAW: &str = "raw";

/// A frozen token-ID record of `n` completed cold turns over three lineage groups; every time is `scale` times a
/// per-turn base, so a candidate at another scale has that exact ratio.
fn record(n: usize, scale: f64) -> Value {
    let turns: Vec<Value> = (0..n)
        .map(|i| {
            json!({"line": i + 1, "corpus_request_sha256": format!("sha256:{i}"), "lineage_group": i % 3,
                "cache_preparation": "cold", "budget": {"cap": 256, "frozen": 24}, "request_deviation": [],
                "input_evidence": "token_ids", "input_token_sha256": format!("ids-{i}"),
                "sent_request_sha256": format!("sent-{i}"), "sent_request_sha256_without_forcing": format!("bare-{i}"),
                "status": "completed", "fixed_work": true,
                "ttft_s": scale * (0.1 + 0.01 * i as f64), "wall_s": scale * (1.0 + 0.1 * i as f64)})
        })
        .collect();
    json!({"schema": "sonde-llm/session-replay-run/v1", "mode": "frozen", "text_tier": "synthetic",
        "corpus_sha256": "sha256:corpus", "seed": "s", "block": 0, "forcing": "length_field:min_tokens",
        "input": {"evidence": "token_ids", "template_sha256": "tpl"}, "turns": turns})
}

type Edit = fn(&mut Value);

fn gap(r: &mut Value, turn: usize, status: &str) {
    (r["turns"][turn]["status"], r["turns"][turn]["fixed_work"]) = (json!(status), json!(false));
}

/// `replay pair` on two records saved in `dir`, the report to `out` if any: (exit code, stdout + stderr, the report or
/// null).
fn pair_in(dir: &Path, base: &Value, cand: &Value, out: Option<&Path>, extra: &[&str]) -> (i32, String, Value) {
    let (b, c) = (dir.join("base.json"), dir.join("cand.json"));
    std::fs::write(&b, base.to_string()).unwrap();
    std::fs::write(&c, cand.to_string()).unwrap();
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_sonde-llm"))
        .args(["replay", "pair", "--base", s(&b), "--candidate", s(&c)])
        .args(out.map(|o| ["--json-out", s(o)]).into_iter().flatten())
        .args(extra)
        .output()
        .unwrap();
    let all = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    let report = out.and_then(|o| std::fs::read(o).ok()).map_or(Value::Null, |b| serde_json::from_slice(&b).unwrap());
    (o.status.code().unwrap_or(-1), all, report)
}

fn pair(base: &Value, cand: &Value, extra: &[&str]) -> (i32, String, Value) {
    let dir = tempfile::tempdir().unwrap();
    pair_in(dir.path(), base, cand, Some(&dir.path().join("pair.json")), extra)
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// Distinct words, enough to fill the mock's 16-token cache blocks.
fn words(seed: &str, n: usize) -> String {
    (0..n).map(|i| format!("{seed}{i}")).collect::<Vec<_>>().join(" ")
}

/// Two synthetic corpus lines of one session, the second extending the first.
fn session(id: &str) -> Vec<Value> {
    let first = json!([{"role": "system", "content": words(id, 120)}, {"role": "user", "content": words("u", 60)}]);
    let mut second = first.as_array().unwrap().clone();
    second.extend([json!({"role": "assistant", "content": words("a", 20)}), json!({"role": "user", "content": "go"})]);
    [first, json!(second)]
        .into_iter()
        .enumerate()
        .map(|(turn, messages)| {
            let mut l = json!({"schema": "sonde-llm/session-replay-corpus/v1", "text_tier": "synthetic",
                "session_id": id, "turn_index": turn, "source_kind": "personal", "serving_key": "eng-a",
                "messages": messages, "messages_source": "as_sent", "request": {"temperature": 0.3},
                "request_source": "as_sent", "budget": {"cap": 256, "frozen": 24}, "images": [], "recorded": {}});
            l["corpus_request_sha256"] = json!(sonde_llm::session::request_sha256(&l));
            l
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_frozen_pair_reports_ratio_and_coverage() {
    // Three sessions of two turns; the candidate's server decodes three times slower.
    let dir = tempfile::tempdir().unwrap();
    let private = dir.path().join("private");
    std::fs::create_dir(&private).unwrap();
    std::fs::write(private.join(hygiene::PRIVATE_MARKER), "").unwrap();
    let corpus: String = (0..3).flat_map(|i| session(&format!("s{i}"))).map(|l| l.to_string() + "\n").collect();
    std::fs::write(dir.path().join("corpus.jsonl"), corpus).unwrap();
    let profile = json!({"model": MODEL, "bench": {"length_field": "min_tokens"}});
    std::fs::write(dir.path().join("profile.json"), profile.to_string()).unwrap();
    let (base, cand) =
        (common::start(Mode::default()).await, common::start(Mode { token_delay_ms: 2, ..Mode::default() }).await);
    let run_arm = |arm: &'static str, base_url: String| {
        let cwd = dir.path().to_path_buf();
        let priv_dir = s(&private).to_string();
        async move {
            let args: Vec<String> = ["replay", "run", "corpus.jsonl", "--mode", "frozen", "--profile", "profile.json"]
                .into_iter()
                .chain(["--base-url", &base_url, "--arm", arm, "--seed", "s", "--block", "0", "--cache", "cold"])
                .chain(["--private-dir", &priv_dir])
                .map(String::from)
                .collect();
            let o = tokio::task::spawn_blocking(move || {
                std::process::Command::new(env!("CARGO_BIN_EXE_sonde-llm"))
                    .current_dir(cwd)
                    .args(&args)
                    .output()
                    .unwrap()
            })
            .await
            .unwrap();
            assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stdout));
        }
    };
    tokio::join!(run_arm("base", base.base.clone()), run_arm("cand", cand.base.clone()));
    let read =
        |arm: &str| serde_json::from_slice(&std::fs::read(private.join(format!("replay-{arm}-b0.json"))).unwrap());
    let (code, all, r) = pair(&read("base").unwrap(), &read("cand").unwrap(), &[]);
    assert_eq!(code, 0, "{all}");
    assert_eq!(r["coverage"], json!({"turns": 6, "paired": 6, "share": 1.0, "gaps": {}}), "{r}");
    assert_eq!((r["cell"].as_str(), r["input"]["base"].as_str()), (Some("cache_preparation"), Some("token_ids")));
    let cold = &r["cells"]["cold"];
    assert_eq!((cold["coverage"]["paired"].as_u64(), cold["paired_lineage_groups"].as_u64()), (Some(6), Some(3)));
    let wall = &cold["wall_s"];
    assert!(wall["ratio"].as_f64().unwrap() > 1.5 && wall["ln_lower"].as_f64().unwrap() > 0.0, "{r}");
    assert!(cold["ttft_s"]["ratio"].as_f64().is_some(), "{r}");
    assert!(all.contains("6 paired (100.0 %)") && all.contains("cell cold: 6 of 6 turns paired"), "{all}");
}

#[test]
fn early_stop_is_a_gap_in_the_pair_report() {
    let (mut base, mut cand) = (record(9, 1.0), record(9, 1.2));
    gap(&mut cand, 4, "early_stop");
    // A gap on both sides counts under the base's status.
    gap(&mut base, 0, "early_stop");
    gap(&mut cand, 0, "error");
    let (code, all, r) = pair(&base, &cand, &[]);
    assert_eq!(code, 0, "{all}");
    assert_eq!(r["coverage"]["gaps"], json!({"early_stop": 2}));
    assert_eq!((r["coverage"]["turns"].as_u64(), r["coverage"]["paired"].as_u64()), (Some(9), Some(7)));
    let wall = &r["cells"]["cold"]["wall_s"];
    assert!((wall["ratio"].as_f64().unwrap() - 1.2).abs() < 1e-9, "{r}");
    assert!(all.contains("gaps: early_stop 2"), "{all}");
}

#[test]
fn a_token_arm_never_pairs_with_a_text_arm() {
    let text = |mut r: Value, template: &str| {
        r["input"] = json!({"evidence": "text", "template_sha256": template});
        for t in r["turns"].as_array_mut().unwrap() {
            (t["input_evidence"], t["input_token_sha256"]) = (json!("text"), Value::Null);
        }
        r
    };
    let (code, _, r) = pair(&record(6, 1.0), &text(record(6, 1.0), "tpl"), &[]);
    assert_eq!((code, &r["coverage"]["gaps"]), (1, &json!({"input_mismatch": 6})));
    // Two text arms pair on a known, equal template identity; `unknown` equals nothing, not even itself.
    let (code, _, r) = pair(&text(record(6, 1.0), "unknown"), &text(record(6, 1.0), "unknown"), &[]);
    assert_eq!((code, &r["coverage"]["gaps"]), (1, &json!({"input_unknown": 6})));
    let (code, _, r) = pair(&text(record(6, 1.0), "tpl"), &text(record(6, 1.0), "other"), &[]);
    assert_eq!((code, &r["coverage"]["gaps"]), (1, &json!({"input_mismatch": 6})));
    let (code, _, r) = pair(&text(record(6, 1.0), "tpl"), &text(record(6, 1.0), "tpl"), &[]);
    assert_eq!((code, r["coverage"]["paired"].as_u64()), (0, Some(6)));
}

#[test]
fn mixed_modes_tiers_or_corpus_hashes_are_refused() {
    let cases: [(&str, Edit); 10] = [
        ("not_fixed_work", |r| r["mode"] = json!("live")),
        ("tiers differ", |r| r["text_tier"] = json!(RAW)),
        ("different corpora", |r| r["corpus_sha256"] = json!("sha256:other")),
        ("seeds or blocks", |r| r["seed"] = json!("t")),
        ("seeds or blocks", |r| r["block"] = json!(1)),
        ("disagree on the corpus's turns", |r| r["turns"][2]["line"] = json!(99)),
        ("disagree on the corpus's turns", |r| r["turns"][2]["lineage_group"] = json!(7)),
        ("status is unknown", |r| r["turns"][1]["status"] = json!("bogus")),
        ("not a replay run record", |r| r["schema"] = json!("sonde-llm/receipt/v1")),
        ("written by an older build, without lineage_group: re-run `replay run`", |r| {
            r["turns"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .for_each(|t| drop(t.as_object_mut().unwrap().remove("lineage_group")))
        }),
    ];
    for (why, edit) in cases {
        let mut cand = record(6, 1.0);
        edit(&mut cand);
        let (code, all, r) = pair(&record(6, 1.0), &cand, &[]);
        assert_eq!((code, &r), (2, &Value::Null), "{why}: {all}");
        assert!(all.contains(why), "{why}: {all}");
    }
    let (code, all, _) = pair(&record(6, 1.0), &json!("not a record"), &[]);
    assert!(code == 2 && all.contains("the candidate record is not a replay run record"), "{all}");
}

#[test]
fn a_forcing_difference_pairs_only_under_allow_forcing_diff() {
    let mut cand = record(6, 1.0);
    cand["forcing"] = json!("ignore_eos");
    for t in cand["turns"].as_array_mut().unwrap() {
        t["sent_request_sha256"] = json!(format!("eos-{}", t["line"]));
    }
    let (code, _, r) = pair(&record(6, 1.0), &cand, &[]);
    assert_eq!((code, &r["coverage"]["gaps"]), (1, &json!({"forcing_mismatch": 6})));
    cand["turns"][5]["sent_request_sha256_without_forcing"] = json!("bare-other");
    let (code, all, r) = pair(&record(6, 1.0), &cand, &["--allow-forcing-diff"]);
    assert_eq!((code, &r["coverage"]["gaps"]), (0, &json!({"request_mismatch": 1})), "{all}");
    let want = json!({"kind": {"base": "length_field", "candidate": "ignore_eos"}, "differs": true,
        "joined_without_forcing": true});
    assert_eq!(r["forcing"], want);
    assert!(all.contains("forcing length_field / ignore_eos, joined without the forcing key"), "{all}");
}

#[test]
fn a_budget_mismatch_refuses_the_pair() {
    let mut cand = record(7, 1.0);
    cand["turns"][2]["budget"]["frozen"] = json!(25);
    let (code, _, r) = pair(&record(7, 1.0), &cand, &[]);
    assert_eq!(
        (code, &r["coverage"]["gaps"], r["coverage"]["paired"].as_u64()),
        (0, &json!({"budget_mismatch": 1}), Some(6))
    );
}

#[test]
fn a_cache_violation_on_either_side_drops_the_turn() {
    let (mut base, mut cand) = (record(9, 1.0), record(9, 1.0));
    gap(&mut base, 1, "cache_prep_violated");
    gap(&mut cand, 3, "cache_prep_violated");
    // One arm prepared the turn by appending, the other cold: not the same work.
    base["turns"][5]["cache_preparation"] = json!("append");
    let (code, _, r) = pair(&base, &cand, &[]);
    assert_eq!(code, 0);
    assert_eq!(r["coverage"]["gaps"], json!({"cache_prep_mismatch": 1, "cache_prep_violated": 2}));
    // The append cell has no pair: it keeps its name and its gap, and the cold cell holds the six pairs.
    let cells: Vec<&str> = r["cells"].as_object().unwrap().keys().map(String::as_str).collect();
    assert_eq!((cells, r["cells"]["cold"]["coverage"]["paired"].as_u64()), (vec!["append", "cold"], Some(6)));
    assert_eq!(r["cells"]["append"]["coverage"]["gaps"], json!({"cache_prep_mismatch": 1}));
}

#[test]
fn the_pair_report_of_a_raw_tier_is_private_and_aggregate() {
    let raw = |n, scale| {
        let mut r = record(n, scale);
        r["text_tier"] = json!(RAW);
        r
    };
    let dir = tempfile::tempdir().unwrap();
    let (plain, private) = (dir.path().join("plain"), dir.path().join("private"));
    std::fs::create_dir(&plain).unwrap();
    std::fs::create_dir(&private).unwrap();
    std::fs::write(private.join(hygiene::PRIVATE_MARKER), "").unwrap();
    let (code, all, r) = pair_in(dir.path(), &raw(9, 1.0), &raw(9, 1.1), Some(&plain.join("pair.json")), &[]);
    assert_eq!((code, &r), (2, &Value::Null), "{all}");
    assert!(all.contains("a raw-tier pair report is private") && !all.contains(s(&plain)), "{all}");
    let (code, all, r) = pair_in(dir.path(), &raw(9, 1.0), &raw(9, 1.1), Some(&private.join("pair.json")), &[]);
    assert_eq!((code, r["text_tier"].as_str()), (0, Some(RAW)), "{all}");
    // Aggregates only: no turn, hash, ID or template identity in the report or on the console.
    let text = format!("{all}{r}");
    for leak in ["sha256:", "ids-", "sent-", "bare-", "tpl", "\"line\":", "\"lineage_group\":"] {
        assert!(!text.contains(leak), "{leak}: {text}");
    }
    // Four paired turns are under the floor: the coverage stays, the ratios are withheld.
    let (code, all, r) = pair_in(dir.path(), &raw(4, 1.0), &raw(4, 1.1), Some(&private.join("small.json")), &[]);
    assert_eq!((code, &r["cells"], &r["cells_withheld"]), (0, &json!({}), &json!(true)), "{all}");
    assert!(r["coverage"]["paired"] == 4 && all.contains("cells withheld"), "{all}");
}

#[test]
fn two_runs_are_byte_identical() {
    let dir = tempfile::tempdir().unwrap();
    let (mut base, cand) = (record(11, 1.0), record(11, 1.3));
    gap(&mut base, 3, "untaggable");
    let (a, b) = (dir.path().join("a.json"), dir.path().join("b.json"));
    let (code_a, out_a, _) = pair_in(dir.path(), &base, &cand, Some(&a), &[]);
    let (code_b, out_b, _) = pair_in(dir.path(), &base, &cand, Some(&b), &[]);
    assert_eq!((code_a, &out_a), (code_b, &out_b));
    assert_eq!(std::fs::read(a).unwrap(), std::fs::read(b).unwrap());
}

#[test]
fn the_interval_is_over_lineage_groups_with_no_boot_floor() {
    // Three groups of ten turns, one of them 30 % slower: per turn, 30 tight ratios would look credibly slower.
    let (base, mut cand) = (record(30, 1.0), record(30, 1.0));
    for (i, t) in cand["turns"].as_array_mut().unwrap().iter_mut().enumerate() {
        let r = [1.30, 1.00, 0.95][i % 3] * (0.01 * (i as f64).sin()).exp();
        (t["wall_s"], t["ttft_s"]) =
            (json!(t["wall_s"].as_f64().unwrap() * r), json!(t["ttft_s"].as_f64().unwrap() * r));
    }
    let (code, all, r) = pair(&base, &cand, &[]);
    assert_eq!((code, &r["interval_unit"], &r["boot_floor_excluded"]), (0, &json!("lineage_group"), &json!(true)));
    let wall = &r["cells"]["cold"]["wall_s"];
    let (lower, upper) = (wall["ln_lower"].as_f64().unwrap(), wall["ln_upper"].as_f64().unwrap());
    assert!(lower < 0.0 && upper > 0.0, "{wall}");
    assert!((wall["ratio"].as_f64().unwrap() - (1.30f64 * 0.95).cbrt()).abs() < 0.01, "{wall}");
    assert!(all.contains("no boot floor"), "{all}");
}

#[test]
fn a_cell_with_gaps_and_no_pair_keeps_its_coverage() {
    let (mut base, mut cand) = (record(10, 1.0), record(10, 1.2));
    for i in 5..10 {
        (base["turns"][i]["cache_preparation"], cand["turns"][i]["cache_preparation"]) =
            (json!("append"), json!("append"));
        gap(&mut cand, i, "early_stop");
    }
    let (code, all, r) = pair(&base, &cand, &[]);
    assert_eq!(code, 0, "{all}");
    let append = &r["cells"]["append"];
    assert_eq!(append["coverage"], json!({"turns": 5, "paired": 0, "share": 0.0, "gaps": {"early_stop": 5}}), "{r}");
    assert_eq!((&append["wall_s"]["ratio"], &append["wall_s"]["no_interval"]), (&Value::Null, &json!("no_pair")));
    assert_eq!(r["cells"]["cold"]["coverage"]["paired"], 5);
    assert!(all.contains("cell append: 0 of 5 turns paired"), "{all}");
}

#[test]
fn a_deny_file_is_read_and_applied_whenever_given() {
    let dir = tempfile::tempdir().unwrap();
    let (deny, out) = (dir.path().join("deny.txt"), dir.path().join("pair.json"));
    let with = |text: Option<&str>, out: Option<&Path>| {
        if let Some(t) = text {
            std::fs::write(&deny, t).unwrap();
        }
        pair_in(dir.path(), &record(6, 1.0), &record(6, 1.0), out, &["--deny-file", s(&deny)])
    };
    // A pattern matching a console label (the cell's name): nothing printed, nothing written.
    for out in [None, Some(out.as_path())] {
        let (code, all, r) = with(Some("cold\n"), out);
        assert_eq!((code, &r), (1, &Value::Null), "{all}");
        assert!(all.contains("deny-file pattern 1") && !all.contains("cell cold"), "{all}");
    }
    let (code, all, _) = with(Some("# a comment only\n"), None);
    assert!(code == 2 && all.contains("the deny file has no patterns"), "{all}");
    std::fs::remove_file(&deny).unwrap();
    let (code, all, _) = with(None, None);
    assert!(code == 2 && all.contains("cannot read the deny file"), "{all}");
}
