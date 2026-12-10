//! `score` over synthetic measure receipts: exact shape weights, paired log request times, coverage, modeled decode
//! and the decision precedence. No hosts, models, timings or paths are real; every receipt is generated here.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sonde_llm::bench::receipt::Receipt;
use sonde_llm::bench::score::{self, BlockFile, Decision, Meta, Objective, Profile};
use sonde_llm::bench::verdict::{Input, Options};
use sonde_llm::stats::rule::{ArmOrder, pair_order};

const SEED: &str = "score-seed";
const BUILD: &str = "synthetic-build";
const CLOCK: &str = "2026-01-01T00:00:00Z";

#[derive(Clone)]
struct Shape {
    id: &'static str,
    answer_tokens: u64,
    concurrency: u32,
    ttft_s: f64,
    decode_tok_s: f64,
    step_ms: f64,
    in_window: bool,
    /// Void this shape's cell on this pair index (both arms' block of that pair carry the summary).
    void_at: Option<usize>,
}

fn shape(id: &'static str, ttft_s: f64, decode_tok_s: f64, step_ms: f64, in_window: bool) -> Shape {
    Shape { id, answer_tokens: 1024, concurrency: 1, ttft_s, decode_tok_s, step_ms, in_window, void_at: None }
}

fn canonical(v: Value) -> Value {
    match v {
        Value::Object(o) => {
            let mut entries: Vec<(String, Value)> = o.into_iter().collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            Value::Object(entries.into_iter().map(|(k, v)| (k, canonical(v))).collect())
        }
        Value::Array(a) => Value::Array(a.into_iter().map(canonical).collect()),
        other => other,
    }
}

fn sha_json(v: &Value) -> String {
    format!("sha256:{}", hex::encode(Sha256::digest(canonical(v.clone()).to_string().as_bytes())))
}

/// A flatness rule, with a boot floor per shape when the arms ran on different boots.
fn verdict_cfg(floors: bool, shape_ids: &[&str]) -> Value {
    let mut boot_floors = serde_json::Map::new();
    if floors {
        for id in shape_ids {
            boot_floors.insert((*id).into(), json!({"sd": 0.005, "boots": 8}));
        }
    }
    json!({
        "margin": 0.01, "alpha": 0.05, "min_pairs": 3, "max_pairs": 12,
        "shape_margins": {}, "boot_floors": boot_floors, "gain_shapes": []
    })
}

fn shape_json(s: &Shape, k: usize, start: f64, frames: u32) -> Value {
    let tail = if s.in_window { 0.1 } else { 0.0 };
    let void = (s.void_at == Some(k)).then_some("synthetic disturbance");
    json!({
        "shape": {"id": s.id, "concurrency": s.concurrency, "context_tokens": 100, "content": "prose",
                  "answer_tokens": s.answer_tokens, "passes": 1},
        "context_units": 10,
        "prompt_tokens_p50": 100.0,
        "prompts_sha256": format!("sha256:prompt-{}", s.id),
        "passes": [{
            "index": 0, "started_unix_s": start + 1.0, "ended_unix_s": start + 2.0,
            "stats": {
                "window_s": 1.0, "gaps": frames - 1, "step_ms": s.step_ms, "step_ms_p50": s.step_ms,
                "stalls": 0, "step_ms_ex_stalls": s.step_ms, "clocks": 1, "missing_frames": 0.0,
                "double_gaps": 0.0, "lone_gaps": frames - 1, "bunched": 0.0, "tokens_per_step": 1.0,
                "tokens_per_step_exact": true, "decode_tok_s_p50": s.decode_tok_s,
                "decode_in_window": s.in_window, "decode_aggregate_tok_s": null, "tail_share": tail,
                "ttft_s_p50": s.ttft_s, "gen_tokens": s.answer_tokens * s.concurrency as u64,
                "frames": frames,
                "stream_steps": frames - 1
            }
        }],
        "summary": {
            "passes": 1, "step_ms": s.step_ms, "step_ms_cv": null, "step_ms_ex_stalls": s.step_ms,
            "stalls": 0, "missing_frames": 0.0, "double_gaps": 0.0, "tokens_per_step": 1.0,
            "tokens_per_step_exact": true, "decode_tok_s": s.decode_tok_s, "decode_tok_s_cv": null,
            "decode_in_window": s.in_window, "decode_aggregate_tok_s": null, "tail_share": tail,
            "ttft_s_p50": s.ttft_s
        },
        "flags": [],
        "void": void
    })
}

fn block_json(
    k: usize,
    arm: &str,
    boot: Option<&str>,
    start: f64,
    shapes: &[Shape],
    cfg: &Value,
    frames: u32,
) -> Value {
    json!({
        "seed": SEED, "block": k, "arm": arm, "run": "synthetic-run", "class": "identical",
        "key": {"model": "mock-model", "shapes_sha256": "sha256:shapes", "request_sha256": "sha256:request",
                "verdict_sha256": sha_json(cfg), "power_limits_w": [600.0]},
        "verdict": cfg,
        "boot": boot.map(|id| json!({"id": id, "source": "argument"})),
        "started_unix_s": start, "ended_unix_s": start + 5.0, "skip_steps": 4,
        "gpu_before": [{"index": 0, "power_limit_w": 600.0, "throttle_reasons": "0x1"}],
        "gpu_after": [{"index": 0, "power_limit_w": 600.0, "throttle_reasons": "0x1"}],
        "shapes": shapes.iter().map(|s| shape_json(s, k, start, frames)).collect::<Vec<_>>()
    })
}

fn receipt_json(block: Value) -> Value {
    json!({
        "schema": "sonde-llm/receipt/v1", "tool": "sonde-llm synthetic", "tool_build": BUILD,
        "created_utc": CLOCK, "recipe": {"name": "synthetic", "model": "mock-model"},
        "hardware": {"gpus": [], "notes": []}, "mode": "measure", "gates": [], "cells": [],
        "measure": block
    })
}

fn input(name: String, receipt: Value) -> Input {
    let r: Receipt = serde_json::from_value(receipt).unwrap_or_else(|e| panic!("{name}: {e}"));
    r.validate().unwrap_or_else(|e| panic!("{name}: {e}"));
    let block = r.measure.clone().unwrap_or_else(|| panic!("{name}: no measure block"));
    Input { name, block, gpus: r.hardware.gpus, notes: r.notes, tool_build: r.tool_build }
}

/// The receipt JSON of every paired block, named `<arm>-b<N>.json`; `verdict` sorts the arms by block index.
fn paired_receipts(
    pairs: usize,
    base_shapes: &[Shape],
    cand_shapes: &[Shape],
    floors: bool,
    boots: (Option<&str>, Option<&str>),
) -> Vec<(String, Value)> {
    let ids: Vec<&str> = base_shapes.iter().map(|s| s.id).collect();
    let cfg = verdict_cfg(floors, &ids);
    let mut out = Vec::new();
    for k in 0..pairs {
        let t = 1000.0 + 20.0 * k as f64;
        let (base_start, cand_start) = match pair_order(SEED, k) {
            ArmOrder::BaseFirst => (t, t + 10.0),
            ArmOrder::CandidateFirst => (t + 10.0, t),
        };
        let base = block_json(k, "base", boots.0, base_start, base_shapes, &cfg, 30 + k as u32);
        out.push((format!("base-b{k}.json"), receipt_json(base)));
        let cand = block_json(k, "candidate", boots.1, cand_start, cand_shapes, &cfg, 40 + k as u32);
        out.push((format!("candidate-b{k}.json"), receipt_json(cand)));
    }
    out
}

fn inputs(
    pairs: usize,
    base_shapes: &[Shape],
    cand_shapes: &[Shape],
    floors: bool,
    boots: (Option<&str>, Option<&str>),
) -> Vec<Input> {
    paired_receipts(pairs, base_shapes, cand_shapes, floors, boots)
        .into_iter()
        .map(|(name, receipt)| input(name, receipt))
        .collect()
}

fn meta(inputs: &[Input]) -> Meta {
    Meta {
        mode: "blocks".into(),
        files: inputs
            .iter()
            .map(|i| BlockFile {
                path: i.name.clone(),
                sha256: score::sha256_bytes(i.name.as_bytes()),
                workload_sha256: None,
                prompt_set_sha256: None,
            })
            .collect(),
        profile_source: "workload.json".into(),
        profile_sha256: "sha256:synthetic-profile".into(),
    }
}

fn profile(objective: Objective, weights: &[(&str, f64)]) -> Profile {
    Profile {
        schema: score::WORKLOAD_SCHEMA.into(),
        name: "synthetic workload".into(),
        objective,
        margin_s_per_request_hour: None,
        min_coverage: 0.8,
        weights: weights.iter().map(|(id, w)| ((*id).to_string(), *w)).collect::<BTreeMap<_, _>>(),
    }
}

fn run(inputs: &[Input], p: &Profile) -> score::ScoreOutput {
    score::score(inputs, &Options::default(), p, &meta(inputs), CLOCK).unwrap()
}

/// Two shapes with a candidate 10 % faster on step time, TTFT and decode.
fn gain_case() -> (Vec<Shape>, Vec<Shape>) {
    let base = vec![shape("code@c1", 0.5, 100.0, 10.0, false), shape("code@c2", 0.6, 80.0, 12.0, false)];
    let cand = vec![shape("code@c1", 0.5, 112.0, 9.0, false), shape("code@c2", 0.6, 89.6, 10.8, false)];
    (base, cand)
}

#[test]
fn decided_same_boot_full_coverage_gain() {
    let (base, cand) = gain_case();
    let inputs = inputs(3, &base, &cand, false, (Some("boot-1"), Some("boot-1")));
    let out = run(&inputs, &profile(Objective::Improvement, &[("code@c1", 120.0), ("code@c2", 900.0)]));

    assert_eq!(out.decision, Decision::Decided);
    assert_eq!(out.decision.exit_code(), 0);
    assert!(!out.insufficient);
    assert_eq!(out.inputs.pairs, 3);
    assert_eq!(out.inputs.pairs_used, 3);
    assert!(out.inputs.pairs_dropped.is_empty());
    assert_eq!(out.inputs.verdict.as_ref().unwrap().outcome, "PASS");
    assert_eq!(out.coverage.as_ref().unwrap().status, "complete");
    assert_eq!(out.modeled.as_ref().unwrap().share, 0.0);
    assert!(out.score.as_ref().unwrap().credible_positive.unwrap());
    assert!(!out.score.as_ref().unwrap().speed_only);
    assert!(out.score.as_ref().unwrap().lower_bound.unwrap() > 0.0);
    assert_eq!(out.score.as_ref().unwrap().objective_met, Some(true));
    assert!(out.scope.contains("not a promotion gate"));
    assert!(out.gates_not_read.iter().any(|g| g == "tail latency"));

    // The table reconciles to the headline exactly: same per-shape values, same order.
    let headline = out.score.as_ref().unwrap().covered_saved_s_per_request_hour.unwrap();
    let rows: f64 = out.buckets.iter().filter_map(|b| b.saved_s_per_request_hour).sum();
    assert_eq!(headline, rows);
    assert_eq!(out.buckets.len(), 2);
    assert_eq!(out.buckets[0].shape, "code@c1");
    assert_eq!(out.buckets[0].status, "covered");
    assert_eq!(out.buckets[0].n, 3);
    assert_eq!(out.buckets[0].answer_tokens, Some(1024));
    assert!(out.buckets[0].d_b.iter().all(|d| *d > 0.0));
    assert_eq!(out.score.as_ref().unwrap().biggest_contributor.as_ref().unwrap().shape, "code@c2");
}

#[test]
fn concurrent_shape_fixed_work_counts_every_stream() {
    let base = vec![Shape {
        id: "code@c4",
        answer_tokens: 1024,
        concurrency: 4,
        ttft_s: 0.5,
        decode_tok_s: 100.0,
        step_ms: 10.0,
        in_window: false,
        void_at: None,
    }];
    let cand = vec![Shape {
        id: "code@c4",
        answer_tokens: 1024,
        concurrency: 4,
        ttft_s: 0.5,
        decode_tok_s: 112.0,
        step_ms: 9.0,
        in_window: false,
        void_at: None,
    }];
    let inputs = inputs(3, &base, &cand, false, (Some("boot-1"), Some("boot-1")));
    let out = run(&inputs, &profile(Objective::Improvement, &[("code@c4", 100.0)]));

    assert_eq!(out.decision, Decision::Decided);
    assert_eq!(out.inputs.pairs_used, 3);
    assert_eq!(out.buckets.len(), 1);
    assert_eq!(out.buckets[0].status, "covered");
    assert_eq!(out.buckets[0].n, 3);
    assert_eq!(out.buckets[0].answer_tokens, Some(1024));
}

#[test]
fn partial_coverage_is_covered_never_decided() {
    let (base, cand) = gain_case();
    let inputs = inputs(3, &base[..1], &cand[..1], false, (Some("boot-1"), Some("boot-1")));
    let out = run(&inputs, &profile(Objective::Improvement, &[("code@c1", 120.0), ("code@c2", 900.0)]));

    assert_eq!(out.decision, Decision::Covered);
    assert_eq!(out.decision.exit_code(), 1);
    let coverage = out.coverage.as_ref().unwrap();
    assert_eq!(coverage.status, "partial");
    assert_eq!(coverage.uncovered_shapes, ["code@c2"]);
    assert!((coverage.share - 120.0 / 1020.0).abs() < 1e-6);
    assert!(out.next.contains("code@c2"));
    assert!(out.next.contains("900.000"));
    assert!(!out.decision_reasons.is_empty());
}

#[test]
fn modeled_decode_is_covered_never_decided() {
    let base = vec![shape("code@c1", 0.5, 100.0, 10.0, true)];
    let cand = vec![shape("code@c1", 0.5, 112.0, 9.0, true)];
    let inputs = inputs(3, &base, &cand, false, (Some("boot-1"), Some("boot-1")));
    let out = run(&inputs, &profile(Objective::Improvement, &[("code@c1", 120.0)]));

    assert_eq!(out.decision, Decision::Covered);
    assert_eq!(out.decision.exit_code(), 1);
    assert_eq!(out.modeled.as_ref().unwrap().share, 1.0);
    assert_eq!(out.modeled.as_ref().unwrap().decode_in_window_shapes, ["code@c1"]);
    assert_eq!(out.buckets[0].status, "modeled");
    assert!(out.next.contains("decode_in_window=false"));
    // The T still uses the window rate on the full answer length, so the shape carries a score.
    assert!(out.score.as_ref().unwrap().covered_saved_s_per_request_hour.unwrap() > 0.0);
}

#[test]
fn one_pair_is_blocked_and_insufficient_with_no_interval() {
    let (base, cand) = gain_case();
    let inputs = inputs(1, &base[..1], &cand[..1], false, (Some("boot-1"), Some("boot-1")));
    let out = run(&inputs, &profile(Objective::Improvement, &[("code@c1", 120.0)]));

    assert_eq!(out.decision, Decision::Blocked);
    assert_eq!(out.decision.exit_code(), 1);
    assert!(out.insufficient);
    assert_eq!(out.inputs.pairs_used, 1);
    assert_eq!(out.inputs.verdict.as_ref().unwrap().exit, 3, "MORE, quoted for reference only");
    let score = out.score.as_ref().unwrap();
    assert_eq!(score.lower_bound, None);
    assert_eq!(score.upper_bound, None);
    assert_eq!(score.credible_positive, None);
    assert_eq!(score.objective_met, Some(false), "one usable pair: no interval, so not met");
    assert!(score.speed_only, "a blocked point estimate is speed only");
    assert!(score.covered_saved_s_per_request_hour.unwrap() > 0.0);
}

#[test]
fn a_void_pair_is_dropped_whole() {
    let mut base = vec![shape("code@c1", 0.5, 100.0, 10.0, false)];
    base[0].void_at = Some(1);
    let cand = vec![shape("code@c1", 0.5, 112.0, 9.0, false)];
    let inputs = inputs(4, &base, &cand, false, (Some("boot-1"), Some("boot-1")));
    let out = run(&inputs, &profile(Objective::Improvement, &[("code@c1", 120.0)]));

    // Three live pairs decide the shape; the weight vector never changes between them.
    assert_eq!(out.decision, Decision::Decided);
    assert_eq!(out.inputs.pairs_used, 3);
    assert_eq!(
        out.inputs.pairs_dropped,
        [score::DroppedPair { index: 1, shape: "code@c1".into(), arm: "base".into() }]
    );
    assert_eq!(out.buckets[0].n, 3);
}

#[test]
fn a_covered_regression_blocks_decided() {
    // Step time is flat on code@c2, so the verdict PASSes, while its request time regresses through TTFT.
    let base = vec![shape("code@c1", 0.5, 100.0, 10.0, false), shape("code@c2", 0.5, 100.0, 10.0, false)];
    let cand = vec![shape("code@c1", 0.5, 112.0, 9.0, false), shape("code@c2", 0.9, 100.0, 10.0, false)];
    let inputs = inputs(3, &base, &cand, false, (Some("boot-1"), Some("boot-1")));
    let out = run(&inputs, &profile(Objective::Improvement, &[("code@c1", 500.0), ("code@c2", 500.0)]));

    assert_eq!(out.inputs.verdict.as_ref().unwrap().outcome, "PASS");
    assert_eq!(out.decision, Decision::NotMet);
    assert_eq!(out.decision.exit_code(), 1);
    assert_eq!(out.score.as_ref().unwrap().regressions, ["code@c2"]);
    assert!(out.decision_reasons.iter().any(|r| r.contains("regression in code@c2")));
    assert_eq!(out.next, "stop: regression in code@c2");
    // The net is still positive on the covered weight.
    assert!(out.score.as_ref().unwrap().covered_saved_s_per_request_hour.unwrap() > 0.0);
}

#[test]
fn one_boot_per_arm_is_paired_only_and_never_decided() {
    let (base, cand) = gain_case();
    let inputs = inputs(3, &base, &cand, true, (Some("boot-base"), Some("boot-cand")));
    let out = run(&inputs, &profile(Objective::Improvement, &[("code@c1", 120.0), ("code@c2", 900.0)]));

    assert_eq!(out.inputs.verdict.as_ref().unwrap().outcome, "PASS");
    assert_eq!(out.inputs.verdict.as_ref().unwrap().design, "one_boot_per_arm");
    assert_eq!(out.decision, Decision::Covered, "one boot per arm cannot decide");
    let score = out.score.as_ref().unwrap();
    assert!(score.paired_only);
    assert!(score.boot_floor_excluded);
    assert_eq!(out.next, "re-measure both arms on one boot");
}

#[test]
fn output_is_deterministic_with_a_frozen_clock() {
    let (base, cand) = gain_case();
    let inputs = inputs(3, &base, &cand, false, (Some("boot-1"), Some("boot-1")));
    let p = profile(Objective::Improvement, &[("code@c1", 120.0), ("code@c2", 900.0)]);
    let first = serde_json::to_string_pretty(&run(&inputs, &p)).unwrap();
    let second = serde_json::to_string_pretty(&run(&inputs, &p)).unwrap();
    assert_eq!(first, second);
    assert_eq!(first.matches("created_utc").count(), 1);
    assert!(first.contains(CLOCK));
    assert!(!first.contains("started_unix_s"), "block clocks never enter the score receipt");
}

struct Cli {
    code: i32,
    out: String,
    err: String,
}

fn cli(args: &[String]) -> Cli {
    let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(args).output().unwrap();
    Cli {
        code: out.status.code().unwrap_or(-1),
        out: String::from_utf8_lossy(&out.stdout).into_owned(),
        err: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn arg(path: &Path) -> String {
    path.display().to_string()
}

fn write_pairs(
    dir: &Path,
    pairs: usize,
    base_shapes: &[Shape],
    cand_shapes: &[Shape],
    floors: bool,
    boots: (Option<&str>, Option<&str>),
) {
    for (name, value) in paired_receipts(pairs, base_shapes, cand_shapes, floors, boots) {
        std::fs::write(dir.join(name), serde_json::to_string_pretty(&value).unwrap()).unwrap();
    }
}

fn write_profile(path: &Path, objective: Objective, weights: &[(&str, f64)], margin: Option<f64>) -> Vec<u8> {
    let weights: serde_json::Map<String, Value> = weights.iter().map(|(id, w)| ((*id).to_string(), json!(w))).collect();
    let value = json!({
        "schema": score::WORKLOAD_SCHEMA, "name": "synthetic workload", "objective": objective.as_str(),
        "margin_s_per_request_hour": margin, "min_coverage": 0.8, "weights": weights
    });
    let bytes = serde_json::to_vec_pretty(&value).unwrap();
    std::fs::write(path, &bytes).unwrap();
    bytes
}

fn qualify_receipt(cells: &[(&str, &str, u32, f64, f64)]) -> Value {
    json!({
        "schema": "sonde-llm/receipt/v1", "tool": "sonde-llm synthetic", "tool_build": BUILD,
        "created_utc": CLOCK, "recipe": {"name": "synthetic", "model": "mock-model"},
        "hardware": {"gpus": [], "notes": []}, "mode": "qualify", "gates": [],
        "cells": cells.iter().map(|(id, kind, concurrency, decode, ttft)| json!({
            "id": id, "kind": kind, "concurrency": concurrency, "requests": 1, "errors": 0, "wall_s": 1.0,
            "decode_tok_s_p50": decode, "ttft_s_p50": ttft
        })).collect::<Vec<_>>()
    })
}

#[test]
fn invalid_profile_exits_2() {
    let dir = tempfile::tempdir().unwrap();
    let (base, cand) = gain_case();
    write_pairs(dir.path(), 1, &base[..1], &cand[..1], false, (Some("boot-1"), Some("boot-1")));
    let profile = dir.path().join("workload.json");
    std::fs::write(
        &profile,
        r#"{"schema":"sonde-llm/workload/v1","name":"bad","objective":"improvement","margin_s_per_request_hour":null,"min_coverage":0.8,"weights":{}}"#,
    )
    .unwrap();
    let base = dir.path().join("base-b0.json");
    let cand = dir.path().join("candidate-b0.json");
    let r = cli(&["score".into(), arg(&base), arg(&cand), "--workload".into(), arg(&profile)]);
    assert_eq!(r.code, 2, "{}", r.err);
    assert!(r.err.contains("weights must not be empty"), "{}", r.err);
}

#[test]
fn qualify_pair_is_not_decidable_exit_2() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.json");
    let cand = dir.path().join("candidate.json");
    std::fs::write(
        &base,
        serde_json::to_string_pretty(&qualify_receipt(&[
            ("floor@c1", "floor", 1, 10.0, 0.5),
            ("ceiling@c1", "ceiling", 1, 20.0, 0.4),
        ]))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        &cand,
        serde_json::to_string_pretty(&qualify_receipt(&[
            ("floor@c2", "floor", 2, 9.0, 0.6),
            ("prefill@c1", "prefill", 1, 5.0, 1.0),
        ]))
        .unwrap(),
    )
    .unwrap();
    let profile = dir.path().join("workload.json");
    write_profile(&profile, Objective::Improvement, &[("code@c1", 120.0)], None);
    let out = dir.path().join("score.json");
    let r = cli(&[
        "score".into(),
        "--qualify-base".into(),
        arg(&base),
        "--qualify-candidate".into(),
        arg(&cand),
        "--workload".into(),
        arg(&profile),
        "--json-out".into(),
        arg(&out),
    ]);
    assert_eq!(r.code, 2, "{}", r.err);
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(v["schema"], "sonde-llm/workload-score/v1");
    assert_eq!(v["decision"], "not_decidable");
    assert_eq!(v["next"], "produce paired measure blocks for these shapes");
    assert!(v["score"].is_null());
    assert!(v["coverage"].is_null());
    assert!(v["inputs"]["verdict"].is_null());
    assert_eq!(v["not_decidable"]["readable_cells"].as_array().unwrap().len(), 4);
    let kinds: Vec<&str> =
        v["not_decidable"]["readable_cells"].as_array().unwrap().iter().filter_map(|c| c["kind"].as_str()).collect();
    assert_eq!(kinds, ["ceiling", "floor", "floor", "prefill"]);
    assert!(v["not_decidable"]["unreadable"].as_array().unwrap().iter().any(|u| u == "measure block"), "{v}");
}

#[test]
fn blocked_one_pair_exits_1_not_3() {
    let dir = tempfile::tempdir().unwrap();
    let run = dir.path().join("run");
    std::fs::create_dir(&run).unwrap();
    let (base, cand) = gain_case();
    write_pairs(&run, 1, &base[..1], &cand[..1], false, (Some("boot-1"), Some("boot-1")));
    let profile = dir.path().join("workload.json");
    write_profile(&profile, Objective::Improvement, &[("code@c1", 120.0)], None);
    let out = dir.path().join("score.json");
    let r = cli(&[
        "score".into(),
        "--run-dir".into(),
        arg(&run),
        "--base".into(),
        "base".into(),
        "--candidate".into(),
        "candidate".into(),
        "--workload".into(),
        arg(&profile),
        "--json-out".into(),
        arg(&out),
    ]);
    assert_eq!(r.code, 1, "the score's map, never verdict's 3:\n{}", r.out);
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(v["decision"], "blocked");
    assert_eq!(v["insufficient"], true);
    assert_eq!(v["inputs"]["verdict"]["exit"], 3, "the verdict's own exit is quoted for reference");
    assert!(v["score"]["lower_bound"].is_null());
}

#[test]
fn out_refuses_a_reweight_without_force() {
    let dir = tempfile::tempdir().unwrap();
    let run = dir.path().join("run");
    std::fs::create_dir(&run).unwrap();
    let (base, cand) = gain_case();
    write_pairs(&run, 3, &base, &cand, false, (Some("boot-1"), Some("boot-1")));
    let first = dir.path().join("workload-a.json");
    let first_bytes = write_profile(&first, Objective::Improvement, &[("code@c1", 120.0), ("code@c2", 900.0)], None);
    let out_dir = dir.path().join("out");
    let r = cli(&[
        "score".into(),
        "--run-dir".into(),
        arg(&run),
        "--workload".into(),
        arg(&first),
        "--out".into(),
        arg(&out_dir),
    ]);
    assert_eq!(r.code, 0, "{}", r.err);
    let score_json = out_dir.join("workload-score.json");
    let copied = out_dir.join("workload-profile.json");
    assert_eq!(std::fs::read(&copied).unwrap(), first_bytes);
    let before: Value = serde_json::from_str(&std::fs::read_to_string(&score_json).unwrap()).unwrap();
    let first_sha = score::sha256_bytes(&first_bytes);
    assert_eq!(before["profile"]["sha256"], first_sha);
    assert!(before["reweighted_from"].is_null());

    let second = dir.path().join("workload-b.json");
    let second_bytes = write_profile(&second, Objective::Improvement, &[("code@c1", 100.0), ("code@c2", 800.0)], None);
    let r = cli(&[
        "score".into(),
        "--run-dir".into(),
        arg(&run),
        "--workload".into(),
        arg(&second),
        "--out".into(),
        arg(&out_dir),
    ]);
    assert_eq!(r.code, 2, "{}", r.err);
    assert!(r.err.contains("profile"), "{}", r.err);

    let r = cli(&[
        "score".into(),
        "--run-dir".into(),
        arg(&run),
        "--workload".into(),
        arg(&second),
        "--out".into(),
        arg(&out_dir),
        "--force".into(),
    ]);
    assert_eq!(r.code, 0, "{}", r.err);
    let after: Value = serde_json::from_str(&std::fs::read_to_string(&score_json).unwrap()).unwrap();
    assert_eq!(after["profile"]["sha256"], score::sha256_bytes(&second_bytes));
    assert_eq!(after["reweighted_from"], first_sha);
    assert_eq!(std::fs::read(&copied).unwrap(), second_bytes);
}
