//! The standard-library KL scorer against the mock: its numbers equal `kl::compare`'s on the same records to 1e-9,
//! its output names the top-k tail estimator, and it refuses a bundle it cannot verify, another corpus or another
//! tokenization with exit 2. A server without prompt logprobs makes `record` exit 1.

use super::common;

use std::path::Path;
use std::process::{Command, Output};

use serde_json::{Value, json};
use sonde_llm::kl::export::export;
use sonde_llm::kl::io;
use sonde_llm::kl::{Alt, Item, PROMPT_LOGPROBS, Position, Record, SCHEMA, Thresholds, compare, corpus_sha256};
use sonde_llm::schema::ToolInfo;

const SCRIPT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/scripts/kl_score.py");

fn mode(faults: &[&'static str]) -> common::Mode {
    common::Mode { faults: faults.to_vec(), ..Default::default() }
}

/// A reference over the frozen corpus with fabricated distributions: the token at 0.6, two alternatives, a 0.1 tail.
fn reference() -> Record {
    let items = sonde_llm::kl::CORPUS
        .iter()
        .enumerate()
        .map(|(k, (id, category, _text))| {
            let base = 1000 + 10 * k as u64;
            let token_ids: Vec<u64> = (0..8).map(|j| base + j).collect();
            let positions = token_ids
                .iter()
                .enumerate()
                .map(|(j, &token)| match j {
                    0 => Position { id: Some(token), ..Default::default() },
                    _ => Position {
                        id: Some(token),
                        text: None,
                        logprob: Some(0.6f64.ln()),
                        top: vec![
                            Alt { id: Some(token), text: None, logprob: 0.6f64.ln() },
                            Alt { id: Some(token + 100), text: None, logprob: 0.2f64.ln() },
                            Alt { id: Some(token + 200), text: None, logprob: 0.1f64.ln() },
                        ],
                    },
                })
                .collect();
            Item { id: id.to_string(), category: category.to_string(), positions }
        })
        .collect();
    Record {
        schema: SCHEMA.into(),
        tool: ToolInfo::default(),
        created_utc: "2026-01-01T00:00:00Z".into(),
        model: common::MODEL.into(),
        label: None,
        image_digest: None,
        method: PROMPT_LOGPROBS.into(),
        corpus_sha256: corpus_sha256(),
        top_logprobs: 5,
        items,
        producer: None,
        text_tier: None,
        unknown_fields: Vec::new(),
    }
}

fn run(args: &[&str]) -> Output {
    Command::new("python3")
        .arg("-B")
        .arg(SCRIPT)
        .args(args)
        .output()
        .expect("python3 must run: this test fails, not skips, without it")
}

fn path(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn close(got: f64, want: f64, what: &str) {
    assert!((got - want).abs() <= 1e-9, "{what}: scorer {got} vs kl compare {want}");
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).to_string()
}

#[tokio::test(flavor = "multi_thread")]
async fn the_scorer_matches_kl_compare_and_names_its_estimator() {
    let dir = tempfile::tempdir().unwrap();
    let server = common::start(mode(&["kl_shift"])).await;
    let record = reference();
    let bundle_path = dir.path().join("bundle.json");
    io::write(&bundle_path, &export(&record, None).expect("the frozen corpus exports")).unwrap();
    let candidate_path = dir.path().join("candidate.json");
    let out = run(&[
        "record",
        "--bundle",
        path(&bundle_path),
        "--base-url",
        &server.base,
        "--model",
        common::MODEL,
        "--out",
        path(&candidate_path),
    ]);
    assert!(out.status.success(), "record failed: {}", stderr(&out));
    let candidate = io::read_record(&candidate_path).expect("the scorer writes a sonde-llm/kl/v1 record");
    let ours = compare(&record, &candidate, Thresholds::default()).expect("the records compare");

    let score_path = dir.path().join("score.json");
    let out = run(&["compare", "--bundle", path(&bundle_path), path(&candidate_path), "--json-out", path(&score_path)]);
    assert!(out.status.success(), "compare failed: {}", stderr(&out));
    let py: Value = serde_json::from_str(&std::fs::read_to_string(&score_path).unwrap()).unwrap();
    assert_eq!(py["schema"], json!("sonde-llm/kl-score/v1"));

    // The numbers are `kl::compare`'s, to 1e-9, on the same serialized positions.
    for (key, want) in [
        ("mean_kl", ours.mean_kl),
        ("p95_kl", ours.p95_kl),
        ("max_kl", ours.max_kl),
        ("top1_agreement", ours.top1_agreement),
        ("top5_agreement", ours.top5_agreement),
    ] {
        close(py[key].as_f64().unwrap_or_else(|| panic!("{key}: {py}")), want, key);
    }
    close(
        py["mean_abs_delta_logprob"].as_f64().expect("every item has logprobs"),
        ours.mean_abs_delta_logprob.expect("every item has logprobs"),
        "mean_abs_delta_logprob",
    );
    assert_eq!(
        (py["positions"].as_u64(), py["uncovered"].as_u64(), py["delta_positions"].as_u64()),
        (Some(ours.positions as u64), Some(ours.uncovered as u64), Some(ours.delta_positions as u64))
    );
    assert_eq!(
        (py["matched_by"].as_str(), py["top_logprobs"].as_u64()),
        (Some(ours.matched_by.as_str()), Some(u64::from(ours.top_logprobs)))
    );
    // The estimator says what the number is.
    let estimator = &py["estimator"];
    assert_eq!(
        (estimator["name"].as_str(), estimator["k"].as_u64(), estimator["floor"].as_f64()),
        (Some("topk-tail-bucket"), Some(u64::from(ours.top_logprobs)), Some(1e-10))
    );
    assert_eq!(estimator["uncovered_positions"].as_u64(), Some(ours.uncovered as u64));
    assert!(estimator["reference_tail_mass_mean"].as_f64().unwrap() >= 0.0, "{estimator}");
    assert!(estimator["candidate_tail_mass_mean"].as_f64().unwrap() >= 0.0, "{estimator}");
    for category in &ours.categories {
        let row = py["categories"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["category"] == category.category)
            .unwrap_or_else(|| panic!("no category {} in {py}", category.category));
        assert_eq!(row["positions"].as_u64(), Some(category.positions as u64));
        close(row["mean_kl"].as_f64().unwrap(), category.mean_kl, &category.category);
        close(row["top1_agreement"].as_f64().unwrap(), category.top1_agreement, &category.category);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_scorer_refuses_invalid_input_and_servers_without_prompt_logprobs() {
    let dir = tempfile::tempdir().unwrap();
    let server = common::start(mode(&["kl_shift"])).await;
    let record = reference();
    let bundle_path = dir.path().join("bundle.json");
    io::write(&bundle_path, &export(&record, None).unwrap()).unwrap();
    let candidate_path = dir.path().join("candidate.json");
    let out = run(&[
        "record",
        "--bundle",
        path(&bundle_path),
        "--base-url",
        &server.base,
        "--model",
        common::MODEL,
        "--out",
        path(&candidate_path),
    ]);
    assert!(out.status.success(), "record failed: {}", stderr(&out));

    let score_path = dir.path().join("score.json");
    // A bundle whose bundle_sha256 does not verify.
    let mut tampered: Value = serde_json::from_str(&std::fs::read_to_string(&bundle_path).unwrap()).unwrap();
    tampered["bundle_sha256"] = json!(format!("sha256:{}", "0".repeat(64)));
    let tampered_path = dir.path().join("tampered.json");
    std::fs::write(&tampered_path, tampered.to_string()).unwrap();
    let out =
        run(&["compare", "--bundle", path(&tampered_path), path(&candidate_path), "--json-out", path(&score_path)]);
    assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
    assert!(stderr(&out).contains("bundle_sha256"), "{}", stderr(&out));

    // A candidate of another corpus.
    let mut other: Value = serde_json::from_str(&std::fs::read_to_string(&candidate_path).unwrap()).unwrap();
    other["corpus_sha256"] = json!("sha256:00");
    let other_path = dir.path().join("other.json");
    std::fs::write(&other_path, other.to_string()).unwrap();
    let out = run(&["compare", "--bundle", path(&bundle_path), path(&other_path), "--json-out", path(&score_path)]);
    assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
    assert!(stderr(&out).contains("corpus"), "{}", stderr(&out));

    // A position count that differs.
    let mut short: Value = serde_json::from_str(&std::fs::read_to_string(&candidate_path).unwrap()).unwrap();
    short["items"][0]["positions"].as_array_mut().unwrap().pop();
    let short_path = dir.path().join("short.json");
    std::fs::write(&short_path, short.to_string()).unwrap();
    let out = run(&["compare", "--bundle", path(&bundle_path), path(&short_path), "--json-out", path(&score_path)]);
    assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
    assert!(stderr(&out).contains("tokenized differently"), "{}", stderr(&out));

    // A server without prompt logprobs: `record` fails, and it is not a refusal.
    for fault in ["no_prompt_logprobs", "echo_only"] {
        let server = common::start(mode(&[fault])).await;
        let out = run(&[
            "record",
            "--bundle",
            path(&bundle_path),
            "--base-url",
            &server.base,
            "--model",
            common::MODEL,
            "--out",
            path(&dir.path().join("candidate.json")),
        ]);
        assert_eq!(out.status.code(), Some(1), "{fault}: {}", stderr(&out));
        assert!(stderr(&out).contains("failed:"), "{fault}: {}", stderr(&out));
    }
}
