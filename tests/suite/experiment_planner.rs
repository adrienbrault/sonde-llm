//! `sonde-llm plan` over synthetic fixtures that mirror two cases' structure only: a drafter screen measured as
//! class identical on one boot per arm without floors, and a depth replay kept as two hand-written legacy pairs. No
//! host, model, timing or path is real; the measure blocks are generated here.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sonde_llm::bench::plan::{Cache, CellStatistic, Prompts, RowState, row};
use sonde_llm::stats::rule::{ArmOrder, pair_order};

const CLOCK: &str = "2026-01-01T00:00:00Z";
const SEED: &str = "plan-seed";
/// Planted in every private field an input carries (model, workload name, boot ids, notes, paths).
const SENTINEL: &str = "SENTINEL-PRIVATE-7f3a";
const DIGEST: &str = "sha256:1111111111111111111111111111111111111111111111111111111111111111";
const COSTS: [&str; 6] = ["--cost", "boot.base=60", "--cost", "switch=5", "--cost", "restore=30"];

fn fixture(p: &str) -> String {
    format!("{}/tests/fixtures/plan/{p}", env!("CARGO_MANIFEST_DIR"))
}

/// Runs `plan` with a frozen clock; the plan's JSON and Markdown, or the error text on exit 2.
fn plan(args: &[String], out: &Path) -> (i32, Value, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_sonde-llm"))
        .args(["plan", "--created-utc", CLOCK, "--out", out.to_str().unwrap()])
        .args(args)
        .output()
        .unwrap();
    let code = o.status.code().unwrap();
    if code == 2 {
        return (code, Value::Null, String::from_utf8_lossy(&o.stderr).into());
    }
    let json = serde_json::from_slice(&std::fs::read(out.join("plan.json")).unwrap()).unwrap();
    (code, json, std::fs::read_to_string(out.join("plan.md")).unwrap())
}

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

/// A run of `profile` (the drafter's by default) and the shared workload: arms, objective, budget and seed, then
/// `extra`.
fn run_of(profile: &str, layout: &str, extra: &[&str]) -> Vec<String> {
    let mut a = args(&["--base", "base", "--candidate", "candidate", "--objective", "improvement"]);
    a.extend(args(&["--boot-layout", layout, "--budget-minutes", "120", "--seed", SEED]));
    a.extend(["--profile".into(), profile.into(), "--workload".into(), fixture("drafter/workload.json")]);
    a.extend(args(extra));
    a
}

fn run(layout: &str, extra: &[&str]) -> Vec<String> {
    run_of(&fixture("drafter/profile.yaml"), layout, extra)
}

/// Every fault as `code` or `code shape`, in plan order.
fn faults(p: &Value) -> Vec<String> {
    let f = p["faults"].as_array().unwrap();
    f.iter()
        .map(|f| {
            f["shape"]
                .as_str()
                .map_or(f["code"].as_str().unwrap().into(), |s| format!("{} {s}", f["code"].as_str().unwrap()))
        })
        .collect()
}

fn count(p: &Value, code: &str) -> usize {
    faults(p).iter().filter(|f| f.split(' ').next() == Some(code)).count()
}

fn fault<'a>(p: &'a Value, code: &str) -> &'a Value {
    p["faults"].as_array().unwrap().iter().find(|f| f["code"] == code).unwrap_or_else(|| panic!("no {code}"))
}

/// plan.md's decision, next and estimate lines.
fn md_lines(md: &str) -> [&str; 3] {
    let at = |p: &str| md.lines().find(|l| l.starts_with(p)).unwrap_or_else(|| panic!("no line {p:?} in {md}"));
    let next = md.split("## Next\n\n").nth(1).and_then(|r| r.lines().next()).unwrap();
    [at("- **"), next, at("- First look, ")]
}

fn sha_json(v: &Value) -> String {
    fn canonical(v: Value) -> Value {
        match v {
            Value::Object(o) => {
                let mut e: Vec<(String, Value)> = o.into_iter().collect();
                e.sort_by(|a, b| a.0.cmp(&b.0));
                Value::Object(e.into_iter().map(|(k, v)| (k, canonical(v))).collect())
            }
            Value::Array(a) => Value::Array(a.into_iter().map(canonical).collect()),
            other => other,
        }
    }
    format!("sha256:{}", hex::encode(Sha256::digest(canonical(v.clone()).to_string().as_bytes())))
}

const DRAFTER_CELLS: [&str; 6] = [
    "--fixed-class",
    "identical",
    "--cell",
    "deep@c4=fixed,warm,decode_tok_s",
    "--cell",
    "deep@c8=fixed,warm,decode_tok_s",
];

fn drafter_args(evidence: &Path) -> Vec<String> {
    let mut a = run("one-boot-per-arm", &DRAFTER_CELLS);
    a.extend(["--boot-audit".into(), format!("base={}", fixture("drafter/boot-base.log"))]);
    a.extend(["--evidence".into(), evidence.display().to_string()]);
    a
}

/// How a set of synthetic blocks differs from the drafter case's: three blocks per arm, class identical, one boot
/// per arm, the profile's guard rule copied without floors, the candidate decoding 25 % slower.
#[derive(Clone, Copy)]
struct Blocks {
    class: &'static str,
    same_boot: bool,
    /// The copied rule: the drafter's guard rule, none (an older block), or shape-only floors at a 1 % margin.
    rule: Rule,
    candidate: bool,
    /// A frames flag on one of the candidate's shapes.
    flag: Option<(&'static str, &'static str)>,
    seed: &'static str,
    /// The candidate's prompt sets are another run's.
    other_prompts: bool,
    candidate_decode: [f64; 3],
}

#[derive(Clone, Copy, PartialEq)]
enum Rule {
    Guard,
    None,
    Floors,
}

const DRAFTER: Blocks = Blocks {
    class: "identical",
    same_boot: false,
    rule: Rule::Guard,
    candidate: true,
    flag: None,
    seed: SEED,
    other_prompts: false,
    candidate_decode: [300.0; 3],
};

/// A flatness rule at the default margin with these boot floors, as `bench.verdict` reads it.
fn rule_with_floors(deep_c4: Value, deep_c8: Value) -> Value {
    json!({"margin": 0.01, "alpha": 0.05, "min_pairs": 3, "max_pairs": 12, "shape_margins": {},
           "boot_floors": {"deep@c4": deep_c4, "deep@c8": deep_c8}, "gain_shapes": []})
}

fn rule_json(rule: Rule) -> Value {
    match rule {
        Rule::Guard => json!({"margin": 0.04, "alpha": 0.05, "min_pairs": 3, "max_pairs": 12, "shape_margins": {},
                              "boot_floors": {}, "gain_shapes": [], "guard": true}),
        Rule::None => Value::Null,
        Rule::Floors => rule_with_floors(json!({"sd": 0.002, "boots": 10}), json!({"sd": 0.002, "boots": 10})),
    }
}

/// Each block spans 150 s: deep@c4 to its last pass at +65 s, deep@c8 to the block end.
fn write_blocks(dir: &Path, hashes: &Value, o: Blocks, rule: &Value) {
    let arms: &[&str] = if o.candidate { &["base", "candidate"] } else { &["base"] };
    for k in 0..3u32 {
        for &arm in arms {
            let (decode, offset) = if arm == "base" { (400.0, 0.0) } else { (o.candidate_decode[k as usize], 200.0) };
            let t = 1000.0 + 400.0 * f64::from(k) + offset;
            let shapes: Vec<Value> = [("deep@c4", 4u64, 0.0), ("deep@c8", 8, 70.0)]
                .iter()
                .map(|&(id, c, off)| {
                    let stats = json!({"window_s": 1.0, "gaps": 99, "step_ms": 8.0, "step_ms_p50": 8.0, "stalls": 0,
                        "step_ms_ex_stalls": 8.0, "clocks": 1, "missing_frames": 0.0, "double_gaps": 0.0, "lone_gaps": 99,
                        "bunched": 0.0, "tokens_per_step": decode * 0.008, "tokens_per_step_exact": true,
                        "decode_tok_s_p50": decode, "decode_in_window": true, "decode_aggregate_tok_s": null,
                        "tail_share": 0.1, "ttft_s_p50": 0.2, "gen_tokens": 512 * c, "frames": 100, "stream_steps": 99});
                    let passes: Vec<Value> = (0..4)
                        .map(|p| {
                            let start = t + off + 10.0 + 15.0 * f64::from(p);
                            json!({"index": p, "started_unix_s": start, "ended_unix_s": start + 10.0, "stats": stats})
                        })
                        .collect();
                    let run = if o.other_prompts && arm == "candidate" { "other" } else { "prompts" };
                    let flags: Vec<&str> =
                        o.flag.filter(|f| arm == "candidate" && id == f.0).map(|f| f.1).into_iter().collect();
                    json!({"shape": {"id": id, "concurrency": c, "context_tokens": 64000, "content": "code",
                                     "answer_tokens": 512, "passes": 4},
                           "context_units": 100, "prompts_sha256": format!("sha256:{run}-{id}-{k}"), "passes": passes,
                           "summary": {"passes": 4, "step_ms": 8.0, "step_ms_ex_stalls": 8.0, "stalls": 0,
                                       "tokens_per_step": decode * 0.008, "tokens_per_step_exact": true,
                                       "decode_tok_s": decode, "decode_in_window": true, "tail_share": 0.1,
                                       "ttft_s_p50": 0.2},
                           "flags": flags})
                })
                .collect();
            let gpu = json!([{"index": 0, "power_limit_w": 600.0, "throttle_reasons": "0x1"}]);
            let boot = if o.same_boot { format!("{SENTINEL}-boot") } else { format!("{SENTINEL}-boot-{arm}") };
            let block = json!({"seed": o.seed, "block": k, "arm": arm, "run": "drafter", "class": o.class,
                "key": {"model": format!("{SENTINEL}-model"), "shapes_sha256": hashes["shapes_sha256"],
                        "request_sha256": hashes["request_sha256"], "verdict_sha256": hashes["verdict_sha256"],
                        "power_limits_w": [600.0]},
                "verdict": rule, "boot": {"id": boot, "source": "argument"},
                "started_unix_s": t, "ended_unix_s": t + 150.0, "skip_steps": 4, "gpu_before": gpu, "gpu_after": gpu,
                "shapes": shapes});
            let receipt = json!({"schema": "sonde-llm/receipt/v1", "tool": "sonde-llm synthetic",
                "tool_build": "synthetic-build", "created_utc": CLOCK, "recipe": {"name": SENTINEL, "model": SENTINEL},
                "hardware": {"gpus": [], "notes": [SENTINEL]}, "mode": "measure", "gates": [], "cells": [],
                "notes": [SENTINEL], "workload": {"sha256": sha_json(&json!({})), "components": {}}, "measure": block});
            std::fs::write(dir.join(format!("{arm}-b{k}.json")), serde_json::to_vec_pretty(&receipt).unwrap()).unwrap();
        }
    }
}

/// An evidence directory (under a path that carries the sentinel) with key hashes read from a plan of `run`, so the
/// blocks match the run the plan prices.
fn evidence(root: &Path, name: &str, run: &[String], o: Blocks) -> PathBuf {
    evidence_under(root, name, run, o, &rule_json(o.rule))
}

/// The same, each block carrying `rule` (the profile's `bench.verdict`) in place of `o.rule`.
fn evidence_under(root: &Path, name: &str, run: &[String], o: Blocks, rule: &Value) -> PathBuf {
    let dir = root.join(SENTINEL).join(name);
    std::fs::create_dir_all(&dir).unwrap();
    let (_, p, _) = plan(run, &root.join(format!("hashes-{name}")));
    write_blocks(&dir, &p["inputs"], o, rule);
    dir
}

fn drafter_evidence(root: &Path) -> PathBuf {
    evidence(root, "drafter", &run("one-boot-per-arm", &DRAFTER_CELLS), DRAFTER)
}

#[test]
fn drafter_case_is_descriptive_and_prices_what_it_knows() {
    let root = tempfile::tempdir().unwrap();
    let dir = drafter_evidence(root.path());
    let (code, p, md) = plan(&drafter_args(&dir), &root.path().join("out"));
    assert_eq!((code, p["decision"]["readiness"].as_str()), (1, Some("descriptive")), "{md}");
    // A fixed-prompt decode cell runs but verdict decides those blocks on step time: not_decidable, not unsupported.
    assert_eq!((count(&p, "not_decidable"), count(&p, "unsupported_combination")), (2, 0), "{md}");
    assert_eq!(count(&p, "floor_missing"), 2);
    for f in ["ttft_warm", "coverage_partial"] {
        assert_eq!(count(&p, f), 1, "{f}: {md}");
    }
    assert!(!faults(&p).iter().any(|f| f.starts_with("evidence_") || f.starts_with("legacy_")), "{md}");
    let floor = &p["boots"]["shapes"][0];
    assert_eq!(
        (floor["floor"].as_str(), floor["required"]["statistic"].as_str()),
        (Some("missing"), Some("decode_tok_s"))
    );
    assert_eq!(floor["required"]["class"], "numerics");
    // Verdict refuses the blocks at the missing floor, across boots; the loss stays descriptive.
    let ev = &p["evidence"];
    assert_eq!(
        (ev["verdict"].as_str(), ev["design"].as_str()),
        (Some("refused_floor_missing"), Some("one_boot_per_arm"))
    );
    let observed = &p["cells"][0]["observed"][0];
    assert_eq!((observed["pairs"].as_u64(), observed["label"].as_str()), (Some(3), Some("descriptive: no interval")));
    assert!((observed["decode_log_ratio"].as_f64().unwrap() - (0.75f64).ln()).abs() < 1e-6);
    // Rows: blocks 0..2, both arms, both shapes, each one file holding that shape with the profile's passes.
    let rows = p["blocks"]["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 12);
    for (k, order) in p["blocks"]["order"].as_array().unwrap().iter().enumerate() {
        let want = match pair_order(SEED, k) {
            ArmOrder::BaseFirst => ["base", "candidate"],
            ArmOrder::CandidateFirst => ["candidate", "base"],
        };
        assert_eq!(order["arms"], json!(want));
    }
    for r in rows {
        let receipt: Value =
            serde_json::from_slice(&std::fs::read(dir.join(r["file"].as_str().unwrap())).unwrap()).unwrap();
        let b = &receipt["measure"];
        assert_eq!((b["block"].as_u64(), b["arm"].as_str()), (r["block"].as_u64(), r["arm"].as_str()));
        let shape = b["shapes"].as_array().unwrap().iter().find(|m| m["shape"]["id"] == r["shape"]).unwrap();
        assert_eq!(shape["passes"].as_array().unwrap().len() as u64, r["passes"].as_u64().unwrap());
        assert_eq!(r["evidence"], true);
    }
    // Measurement from both arms' spans (150 s per block), the base boot a lower bound, the rest unknown.
    let e = &p["estimate"];
    assert_eq!(e["low"]["text"], ">= 1200.0 s, unknown: [boot.candidate, restore]", "{md}");
    assert_eq!(e["components"][2]["label"], "lower_bound");
    assert_eq!(e["low"]["lower_bound"], true);
    assert_eq!((count(&p, "cost_unknown"), e["fits_budget"].as_str()), (2, Some("unknown")));
    assert_eq!(e["calibration"]["total"]["text"], ">= 600.0 s, unknown: [measurement.base]");
    assert_eq!(p["cells"][0]["cost_per_block"]["base"], json!({"seconds": 65.0, "blocks": 3, "retried": 0}));
    // One next action: restate both cells to the row that decides on decode.
    assert_eq!(p["next"]["action"], "restate_cell");
    assert!(
        p["next"]["detail"].as_str().unwrap().contains("deep@c4=fresh,warm,decode_tok_s (measure --class numerics)")
    );
    assert_eq!(p["coverage"]["uncovered"], json!(["short@c1"]));
    assert_eq!(p["coverage"]["share"], 0.6);
    let [decision, next, estimate] = md_lines(&md);
    assert!(decision.starts_with("- **descriptive**") && decision.contains("floor_missing deep@c8"), "{decision}");
    assert!(next.starts_with("`restate_cell`: restate deep@c4=fresh,warm,decode_tok_s"), "{next}");
    assert!(estimate.starts_with("- First look, 3 pairs: >= 1200.0 s, unknown: [boot.candidate, restore];"));
}

#[test]
fn a_void_cell_stays_out_of_the_observed_means() {
    // The candidate's deep@c4 at block 0 is void (a prefix miss) and reads twice as fast: its pair is left out.
    let root = tempfile::tempdir().unwrap();
    let dir = drafter_evidence(root.path());
    let path = dir.join("candidate-b0.json");
    let mut v: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    v["measure"]["shapes"][0]["void"] = json!("prefix_miss (1 of 4 timed request(s) missed their prefilled prefix)");
    v["measure"]["shapes"][0]["summary"]["decode_tok_s"] = json!(600.0);
    std::fs::write(&path, serde_json::to_vec_pretty(&v).unwrap()).unwrap();
    let (_, p, md) = plan(&drafter_args(&dir), &root.path().join("out"));
    let observed = &p["cells"][0]["observed"][0];
    assert_eq!(observed["pairs"].as_u64(), Some(2), "{md}");
    assert!((observed["decode_log_ratio"].as_f64().unwrap() - (0.75f64).ln()).abs() < 1e-6, "{md}");
    // A pair whose cells differ in their prefix regime is no pair either, as `verdict` reads it.
    v["measure"]["shapes"][0]["void"] = Value::Null;
    v["measure"]["shapes"][0]["prefix"] = json!({"timed": 4, "missed": 4, "unreported": 0, "cache_off": true});
    std::fs::write(&path, serde_json::to_vec_pretty(&v).unwrap()).unwrap();
    let (_, p, md) = plan(&drafter_args(&dir), &root.path().join("out2"));
    let observed = &p["cells"][0]["observed"][0];
    assert_eq!(observed["pairs"].as_u64(), Some(2), "{md}");
    assert!((observed["decode_log_ratio"].as_f64().unwrap() - (0.75f64).ln()).abs() < 1e-6, "{md}");
}

#[test]
fn the_same_inputs_give_the_same_bytes_and_no_private_string() {
    let root = tempfile::tempdir().unwrap();
    let dir = drafter_evidence(root.path());
    let (a, b) = (root.path().join("a"), root.path().join("b"));
    plan(&drafter_args(&dir), &a);
    plan(&drafter_args(&dir), &b);
    for f in ["plan.json", "plan.md"] {
        let (x, y) = (std::fs::read(a.join(f)).unwrap(), std::fs::read(b.join(f)).unwrap());
        assert_eq!(x, y, "{f} differs between two runs");
        let text = String::from_utf8(x).unwrap();
        assert!(!text.contains(SENTINEL) && !text.contains(root.path().to_str().unwrap()), "{f} leaks an input");
    }
}

/// A legacy pair of the drafter profile's shapes: deep@c4 fixed work, deep@c8 as `deep_c8` writes it.
fn legacy_pair(sampler_key: &str, deep_c8: Value) -> Value {
    let sampler = json!({"temperature": 0.0, sampler_key: 0.9});
    json!({"schema": "sonde-llm/legacy-pair/v1", "base": "base", "candidate": "candidate", "design": "same-boot",
           "history": "frozen", "sampler": {"base": sampler, "candidate": sampler},
           "shapes": [{"id": "deep@c4", "requests": 10, "prompts_equal": 10,
                       "generated_tokens": {"base": 1000, "candidate": 1000}}, deep_c8]})
}

#[test]
fn a_blocking_fault_on_any_measured_shape_blocks_the_plan() {
    // deep@c4 alone is selected, but measure has no shape filter: deep@c8's history drift is this run's too.
    let dir = tempfile::tempdir().unwrap();
    let c8 = json!({"id": "deep@c8", "requests": 10, "prompts_equal": 5, "generated_tokens": {"base": 1000,
                    "candidate": 1000}});
    let pair = dir.path().join("pair.json");
    std::fs::write(&pair, legacy_pair("top_p", c8).to_string()).unwrap();
    let mut a = run("same-boot", &["--cell", "deep@c4=fresh,warm,decode_tok_s"]);
    a.extend(args(&COSTS).into_iter().chain(["--evidence".into(), pair.display().to_string()]));
    let (code, p, md) = plan(&a, &dir.path().join("out"));
    assert_eq!((code, p["decision"]["readiness"].as_str()), (1, Some("blocked")), "{md}");
    assert_eq!(p["decision"]["reasons"], json!(["history_drift deep@c8"]));
    assert_eq!(
        (p["cells"][0]["readiness"].as_str(), p["next"]["action"].as_str()),
        (Some("blocked"), Some("confirm_pinned"))
    );
    let [decision, next, estimate] = md_lines(&md);
    assert_eq!(decision.split("): ").nth(1), Some("history_drift deep@c8."));
    assert!(next.starts_with("`confirm_pinned`: "), "{next}");
    assert!(estimate.contains("unknown: [measurement.base, measurement.candidate]"), "{estimate}");
}

/// The drafter profile's shapes under a given `bench.verdict`, written beside the plan.
fn profile_with(dir: &Path, verdict: &str) -> String {
    let base = std::fs::read_to_string(fixture("drafter/profile.yaml")).unwrap();
    let text = base.replace("  verdict:\n    guard: true\n", &format!("  verdict:\n{verdict}"));
    let path = dir.join("profile.yaml");
    std::fs::write(&path, text).unwrap();
    path.display().to_string()
}

/// Each shape's `shape_sha256`, read from a plan of the drafter profile.
fn shape_hashes(dir: &Path) -> [String; 2] {
    let a = run_of(
        &profile_with(dir, "    min_pairs: 3\n"),
        "one-boot-per-arm",
        &["--cell", "deep@c4=fresh,warm,decode_tok_s"],
    );
    let (_, p, _) = plan(&a, &dir.join("hashes"));
    [0, 1].map(|k| p["boots"]["shapes"][k]["required"]["shape_sha256"].as_str().unwrap().to_string())
}

/// A floor bound to a statistic, class and base image, for the shape of that `shape_sha256`: JSON, which a profile
/// takes as YAML and a block copies as is.
fn bound(sha: &str, stat: &str, class: &str, digest: &str) -> Value {
    json!({"sd": 0.004, "boots": 4, "calibration": {"statistic": stat, "class": class, "shape_sha256": sha,
           "model": format!("{SENTINEL}-model"), "image_digest": digest, "tool_build": "older-build", "seed": "calib",
           "blocks": 3, "blocks_sha256": "sha256:b"}})
}

fn numerics_args(profile: &str, digest: Option<&str>) -> Vec<String> {
    let cells = ["--cell", "deep@c4=fresh,warm,decode_tok_s", "--cell", "deep@c8=fresh,warm,decode_tok_s"];
    let mut a = run_of(profile, "one-boot-per-arm", &cells);
    a.extend(digest.map(|d| ["--base-image-digest".to_string(), d.into()]).into_iter().flatten());
    a
}

#[test]
fn only_a_floor_bound_to_the_statistic_class_and_base_build_decides_across_boots() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out");
    // No floor: missing, with the binding each shape needs.
    let (code, p, _) = plan(&numerics_args(&profile_with(dir.path(), "    min_pairs: 3\n"), Some(DIGEST)), &out);
    assert_eq!((code, count(&p, "floor_missing")), (1, 2));
    let sha = shape_hashes(dir.path());
    let both = |stat: &str, class: &str, digest: &str| {
        let (c4, c8) = (bound(&sha[0], stat, class, digest), bound(&sha[1], stat, class, digest));
        format!("    boot_floors:\n      deep@c4: {c4}\n      deep@c8: {c8}\n")
    };
    // Bound to decode_tok_s, numerics and the base build: decidable; a tool rebuild and another seed are only named.
    let (code, p, md) =
        plan(&numerics_args(&profile_with(dir.path(), &both("decode_tok_s", "numerics", DIGEST)), Some(DIGEST)), &out);
    assert_eq!((code, p["decision"]["readiness"].as_str()), (0, Some("decidable")), "{md}");
    assert_eq!(p["boots"]["shapes"][0]["provenance_differs"], json!(["tool_build", "seed"]));
    assert!(!md.contains(SENTINEL));
    // plan.md prints the shape_sha256 a calibration binding needs.
    assert!(
        md.contains(&format!("- deep@c8: bound. Binding: decode_tok_s, class numerics, shape_sha256 `{}`", sha[1]))
    );
    // Any differing key, or a base build the plan cannot see, is a mismatch naming the key.
    let other = "sha256:2222222222222222222222222222222222222222222222222222222222222222";
    for (verdict, digest, key) in [
        (both("step_ms_ex_stalls", "numerics", DIGEST), Some(DIGEST), "statistic"),
        (both("decode_tok_s", "identical", DIGEST), Some(DIGEST), "class"),
        (both("decode_tok_s", "numerics", other), Some(DIGEST), "image_digest"),
        (both("decode_tok_s", "numerics", DIGEST), None, "image_digest"),
    ] {
        let (code, p, md) = plan(&numerics_args(&profile_with(dir.path(), &verdict), digest), &out);
        assert_eq!((code, count(&p, "floor_binding_mismatch")), (1, 2), "{key}: {md}");
        assert_eq!(fault(&p, "floor_binding_mismatch")["keys"], json!([key]));
        assert_eq!(p["next"]["action"], "calibrate_floor");
    }
    // A shape-only floor is legacy: reported with its sd and boots, never upgraded.
    let legacy = "    boot_floors:\n      deep@c4: {sd: 0.004, boots: 4}\n      deep@c8: {sd: 0.004, boots: 4}\n";
    let (_, p, _) = plan(&numerics_args(&profile_with(dir.path(), legacy), Some(DIGEST)), &out);
    assert_eq!((count(&p, "floor_binding_missing"), p["boots"]["shapes"][0]["sd"].as_f64()), (2, Some(0.004)));
    assert_eq!(p["decision"]["readiness"], "descriptive");
}

#[test]
fn a_shape_outside_the_selection_is_bound_to_what_verdict_decides_it_on() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out");
    let sha = shape_hashes(dir.path());
    let floors = |c8: (&str, &str)| {
        let (c4, c8) = (bound(&sha[0], "step_ms_ex_stalls", "identical", DIGEST), bound(&sha[1], c8.0, c8.1, DIGEST));
        format!("    guard: true\n    boot_floors:\n      deep@c4: {c4}\n      deep@c8: {c8}\n")
    };
    let costs = ["--cost", "boot.base=60", "--cost", "boot.candidate=60", "--cost", "restore=30"];
    let step =
        ["--fixed-class", "identical", "--base-image-digest", DIGEST, "--cell", "deep@c4=fixed,warm,step_ms_ex_stalls"];
    // deep@c8 asks for decode but is not selected: this class-identical run still measures it, and verdict reads it
    // on step time, so its decode/numerics floor is the wrong one.
    let profile = profile_with(dir.path(), &floors(("decode_tok_s", "numerics")));
    let extra = [&step[..], &costs, &["--cell", "deep@c8=fixed,warm,decode_tok_s", "--assume", "deep@c8=0"]].concat();
    let (code, p, md) = plan(&run_of(&profile, "one-boot-per-arm", &extra), &out);
    assert_eq!((code, p["decision"]["readiness"].as_str()), (1, Some("descriptive")), "{md}");
    assert_eq!(fault(&p, "floor_binding_mismatch")["keys"], json!(["statistic", "class"]));
    let need = &p["boots"]["shapes"][1]["required"];
    assert_eq!((need["statistic"].as_str(), need["class"].as_str()), (Some("step_ms_ex_stalls"), Some("identical")));
    let [decision, next, estimate] = md_lines(&md);
    assert!(decision.contains("floor_binding_mismatch deep@c8"), "{decision}");
    assert!(next.starts_with("`calibrate_floor`: measure the base build on 2 boots, 3 blocks each"), "{next}");
    assert!(estimate.contains("unknown: [measurement.base, measurement.candidate]"), "{estimate}");
    assert!(md.contains("- deep@c8: bound; differs in statistic, class. Binding: step_ms_ex_stalls, class identical"));
    // Bound to step time, a shape without a cell is decided too, on the same condition: no frames flag.
    let profile = profile_with(dir.path(), &floors(("step_ms_ex_stalls", "identical")));
    let (code, p, md) = plan(&run_of(&profile, "one-boot-per-arm", &[&step[..], &costs].concat()), &out);
    assert_eq!((code, p["decision"]["readiness"].as_str()), (0, Some("decidable")), "{md}");
    let flag = |s: &str| format!("{s}: no frames flag switches step time to decode rate");
    assert_eq!(p["decision"]["conditional"], json!([flag("deep@c4"), flag("deep@c8")]));
    assert!(md.contains(&format!("- Conditional on {}, {}.", flag("deep@c4"), flag("deep@c8"))));
}

#[test]
fn refused_evidence_blocks_the_plan_only_when_it_is_this_runs() {
    let root = tempfile::tempdir().unwrap();
    let out = root.path().join("out");
    // The base arm alone prices the run: verdict refuses it as a comparison, which leaves the drafter descriptive.
    let base_only = evidence(
        root.path(),
        "base-only",
        &run("one-boot-per-arm", &DRAFTER_CELLS),
        Blocks { candidate: false, ..DRAFTER },
    );
    let (code, p, md) = plan(&drafter_args(&base_only), &out);
    assert_eq!((code, p["decision"]["readiness"].as_str()), (1, Some("descriptive")), "{md}");
    assert_eq!(fault(&p, "evidence_incomparable")["severity"], "info");
    assert_eq!(md_lines(&md)[1].split(':').next(), Some("`restate_cell`"));
    // Older blocks without a copied rule (legacy) price a same-boot numerics run that stays decidable.
    let cells = ["--cell", "deep@c4=fresh,warm,decode_tok_s", "--cell", "deep@c8=fresh,warm,decode_tok_s"];
    let numerics = [&cells[..], &COSTS].concat();
    let old = Blocks { class: "numerics", same_boot: true, rule: Rule::None, ..DRAFTER };
    let old = evidence(root.path(), "old", &run("same-boot", &numerics), old);
    let mut a = run("same-boot", &numerics);
    a.extend(["--evidence".into(), old.display().to_string()]);
    let (code, p, md) = plan(&a, &out);
    assert_eq!((code, p["decision"]["readiness"].as_str()), (0, Some("decidable")), "{md}");
    // None is this run's own, so verdict never reads them: they price the run and describe it.
    assert_eq!((count(&p, "legacy_evidence"), count(&p, "evidence_incomparable")), (6, 0));
    assert_eq!(p["evidence"]["verdict"], "not_run");
    assert!(fault(&p, "legacy_evidence")["detail"].as_str().unwrap().contains("no copied rule"));
    let [decision, next, estimate] = md_lines(&md);
    assert!(decision.starts_with("- **decidable**") && decision.ends_with(": none."), "{decision}");
    assert!(next.starts_with("`run`: "), "{next}");
    assert!(estimate.starts_with("- First look, 3 pairs: ") && !estimate.contains(">="), "{estimate}");
    // This run's own blocks, both arms, that verdict cannot pair (the candidate's prompts are another run's): remeasure.
    let step = ["--fixed-class", "identical", "--cell", "deep@c4=fixed,warm,step_ms_ex_stalls"];
    let step = [&step[..], &COSTS].concat();
    let ours = Blocks { same_boot: true, other_prompts: true, ..DRAFTER };
    let ours = evidence(root.path(), "ours", &run("same-boot", &step), ours);
    let mut a = run("same-boot", &step);
    a.extend(["--evidence".into(), ours.display().to_string()]);
    let (code, p, md) = plan(&a, &out);
    assert_eq!((code, p["decision"]["readiness"].as_str()), (1, Some("blocked")), "{md}");
    assert_eq!(
        (count(&p, "evidence_mismatch"), fault(&p, "evidence_incomparable")["severity"].as_str()),
        (0, Some("blocking"))
    );
    let [decision, next, _] = md_lines(&md);
    assert!(decision.contains("evidence_incomparable") && next.starts_with("`remeasure`: "), "{md}");
}

#[test]
fn only_evidence_of_the_run_s_class_names_the_deciding_statistic() {
    let root = tempfile::tempdir().unwrap();
    let out = root.path().join("out");
    let step = ["--fixed-class", "identical", "--cell", "deep@c4=fixed,warm,step_ms_ex_stalls"];
    let step = run("same-boot", &[&step[..], &COSTS].concat());
    // Numerics blocks decide on decode; this identical run decides on step time: the evidence only differs.
    let numerics = evidence(root.path(), "numerics", &step, Blocks { class: "numerics", same_boot: true, ..DRAFTER });
    let a = [&step[..], &["--evidence".into(), numerics.display().to_string()]].concat();
    let (code, p, md) = plan(&a, &out);
    assert_eq!((code, p["decision"]["readiness"].as_str()), (0, Some("decidable")), "{md}");
    assert_eq!((fault(&p, "evidence_mismatch")["keys"].clone(), count(&p, "not_decidable")), (json!(["class"]), 0));
    assert_eq!(p["cells"][0]["deciding_statistic"], "step_ms_ex_stalls");
    let [decision, next, estimate] = md_lines(&md);
    // Numerics spans do not price an identical run.
    let supply = "`supply_cost`: measure one block per arm (evidence) for measurement.base, measurement.candidate.";
    assert!(decision.starts_with("- **decidable**") && next.starts_with(supply), "{md}");
    assert!(estimate.contains("unknown: [measurement.base, measurement.candidate]"), "{estimate}");
    // Identical blocks whose frames are flagged: verdict's own reason, never a guess.
    let flagged = Blocks { same_boot: true, flag: Some(("deep@c4", "merged_outputs")), ..DRAFTER };
    let flagged = evidence(root.path(), "flagged", &step, flagged);
    let a = [&step[..], &["--evidence".into(), flagged.display().to_string()]].concat();
    let (code, p, md) = plan(&a, &out);
    assert_eq!((code, p["decision"]["readiness"].as_str()), (1, Some("descriptive")), "{md}");
    let detail = fault(&p, "not_decidable")["detail"].as_str().unwrap();
    assert_eq!(
        detail,
        "verdict decided this shape's evidence on decode_tok_s: frames flagged merged_outputs: frames may not be steps"
    );
    let [decision, next, _] = md_lines(&md);
    assert!(decision.contains("not_decidable deep@c4"), "{decision}");
    assert!(next.starts_with("`restate_cell`: restate deep@c4=fresh,warm,decode_tok_s"), "{next}");
}

#[test]
fn legacy_free_text_never_reaches_a_plan() {
    let dir = tempfile::tempdir().unwrap();
    let c8 = |id: &str| json!({"id": id, "requests": 10, "prompts_equal": 10, "generated_tokens": {"base": 1, "candidate": 1}});
    let shape_id = legacy_pair("top_p", c8(&format!("{SENTINEL}-shape")));
    let sampler_key = legacy_pair(&format!("{SENTINEL}-key"), c8("deep@c8"));
    for (name, pair, why) in [("shape", shape_id, "shapes[1].id is not a shape"), ("key", sampler_key, "sampler.base")]
    {
        let file = dir.path().join(format!("{name}.json"));
        std::fs::write(&file, pair.to_string()).unwrap();
        let out = dir.path().join(format!("out-{name}"));
        let mut a = run("same-boot", &["--cell", "deep@c4=fresh,warm,decode_tok_s"]);
        a.extend(["--evidence".into(), file.display().to_string()]);
        let (code, _, err) = plan(&a, &out);
        assert!(code == 2 && err.contains(why) && !err.contains(SENTINEL), "{name}: {err}");
        assert!(!out.join("plan.json").exists() && !out.join("plan.md").exists(), "{name}: a plan was written");
    }
    // serde's own refusals quote the file (an unknown field, a variant, a value): only the position is passed on.
    let good = legacy_pair("top_p", c8("deep@c8"));
    let mut field = good.clone();
    field[format!("{SENTINEL}-field")] = json!(1);
    let mut tokens = good.clone();
    tokens["shapes"][0]["generated_tokens"][format!("{SENTINEL}-arm")] = json!(1);
    let (mut design, mut requests, mut decode) = (good.clone(), good.clone(), good.clone());
    design["design"] = json!(format!("{SENTINEL}-design"));
    requests["shapes"][0]["requests"] = json!(SENTINEL);
    decode["shapes"][0]["decode_tok_s_p50"] = json!({"base": SENTINEL, "candidate": 1.0});
    for (name, pair) in
        [("field", field), ("tokens", tokens), ("design", design), ("requests", requests), ("decode", decode)]
    {
        let file = dir.path().join(format!("{name}.json"));
        std::fs::write(&file, serde_json::to_string_pretty(&pair).unwrap()).unwrap();
        let out = dir.path().join(format!("out-{name}"));
        let mut a = run("same-boot", &["--cell", "deep@c4=fresh,warm,decode_tok_s"]);
        a.extend(["--evidence".into(), file.display().to_string()]);
        let (code, _, err) = plan(&a, &out);
        let at = "not a sonde-llm/legacy-pair/v1 pair at line ";
        assert!(code == 2 && err.contains(at) && !err.contains(SENTINEL), "{name}: {err}");
        assert!(!out.join("plan.json").exists() && !out.join("plan.md").exists(), "{name}: a plan was written");
    }
}

#[test]
fn invalid_inputs_exit_2_with_a_reason() {
    let dir = tempfile::tempdir().unwrap();
    let (empty, other) = (dir.path().join("empty"), dir.path().join("other"));
    std::fs::create_dir_all(&empty).unwrap();
    std::fs::create_dir_all(&other).unwrap();
    std::fs::write(other.join("b0.json.gz"), "x").unwrap();
    let (garbage, json) = (dir.path().join("garbage.json"), dir.path().join("other.json"));
    let unready = dir.path().join("unready.log");
    std::fs::write(&garbage, "{").unwrap();
    std::fs::write(&json, r#"{"schema": "sonde-llm/receipt/v1"}"#).unwrap();
    std::fs::write(&unready, "(APIServer pid=1) INFO 01-15 10:00:00 [api_server.py:1] starting\n").unwrap();
    let cell = ["--cell", "deep@c4=fresh,warm,decode_tok_s"];
    let path = |p: &Path, arm: &str| format!("{arm}{}", p.display());
    for (extra, why) in [
        (vec!["--evidence".into(), path(&empty, "")], "holds no .json file"),
        (vec!["--evidence".into(), path(&other, "")], "holds no .json file"),
        (vec!["--boot-audit".into(), path(&garbage, "base=")], "neither a boot audit nor a boot log"),
        (vec!["--boot-audit".into(), path(&json, "base=")], "not a sonde-llm/boot-audit/v1 audit"),
        (vec!["--boot-audit".into(), path(&unready, "base=")], "reaches its ready line"),
        (args(&["--cost", "measurement.base=5"]), "once each of boot.ARM, switch or restore"),
        (args(&["--margin-s-per-request-hour", "3"]), "the workload profile's (improvement, no margin)"),
        (args(&["--keep", "deep@c8"]), "--keep or --assume deep@c8: name the shape with --cell too"),
    ] {
        let mut a = run("same-boot", &cell);
        a.extend(extra);
        let (code, _, err) = plan(&a, &dir.path().join("out"));
        assert!(code == 2 && err.contains(why) && !err.contains("None"), "{why}: {err}");
    }
}

#[test]
fn nothing_selected_blocks_the_plan_at_zero_coverage() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out");
    let mut a = run("same-boot", &["--cell", "deep@c4=fresh,warm,decode_tok_s", "--assume", "deep@c4=0"]);
    a.extend(args(&COSTS));
    let (code, p, md) = plan(&a, &out);
    assert_eq!((code, p["decision"]["readiness"].as_str()), (1, Some("blocked")), "{md}");
    assert_eq!(p["decision"]["reasons"], json!(["nothing_selected"]));
    assert_eq!(
        (fault(&p, "nothing_selected")["severity"].as_str(), p["next"]["action"].as_str()),
        (Some("blocking"), Some("select_cell"))
    );
    let text = std::fs::read_to_string(out.join("plan.json")).unwrap();
    assert!(text.contains("\"covered_weight\": 0.0,") && !text.contains("-0.0"), "{text}");
    let [decision, next, _] = md_lines(&md);
    assert_eq!(decision.split("): ").nth(1), Some("nothing_selected."));
    assert!(next.starts_with("`select_cell`: ") && md.contains("Coverage 0.0 % of the workload weight"), "{md}");
}

#[test]
fn over_budget_stops_and_a_switch_cost_offers_one_boot() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out");
    let cell = ["--cell", "deep@c4=fresh,warm,decode_tok_s"];
    let (code, p, md) = plan(&run("same-boot", &[&cell[..], &["--cost", "boot.base=9000"]].concat()), &out);
    assert_eq!(
        (code, p["decision"]["readiness"].as_str(), p["next"]["action"].as_str()),
        (1, Some("blocked"), Some("stop"))
    );
    assert_eq!((count(&p, "over_budget"), p["estimate"]["fits_budget"].as_str()), (1, Some("no")));
    let [decision, next, estimate] = md_lines(&md);
    assert!(decision.contains("over_budget") && next.starts_with("`stop`: "), "{md}");
    assert!(estimate.ends_with("Budget 120 min: fits no."), "{estimate}");
    // Across boots without floors, a declared switch cost offers the same boot; a boot log path may hold `=`.
    let log = dir.path().join("a=b");
    std::fs::create_dir_all(&log).unwrap();
    std::fs::copy(fixture("drafter/boot-base.log"), log.join("boot.log")).unwrap();
    let audit = format!("base={}", log.join("boot.log").display());
    let extra = [&cell[..], &["--cost", "switch=5", "--cost", "boot.candidate=60", "--boot-audit", &audit]].concat();
    let (code, p, md) = plan(&run("one-boot-per-arm", &extra), &out);
    assert_eq!(
        (code, p["next"]["action"].as_str(), count(&p, "floor_missing")),
        (1, Some("same_boot_switch"), 2),
        "{md}"
    );
    assert_eq!(p["estimate"]["components"][2]["label"], "lower_bound");
    let [decision, next, estimate] = md_lines(&md);
    assert!(decision.starts_with("- **descriptive**"), "{decision}");
    assert!(next.starts_with("`same_boot_switch`: plan again with --boot-layout same-boot"), "{next}");
    assert!(estimate.contains("unknown: [measurement.base, measurement.candidate, restore]"), "{estimate}");
}

#[test]
fn calibration_runs_the_first_look_on_each_boot() {
    // Verdict asks the evidence for more pairs than min_pairs; a calibration boot still runs the first look only.
    let root = tempfile::tempdir().unwrap();
    let floors =
        "    margin: 0.01\n    boot_floors: {deep@c4: {sd: 0.002, boots: 10}, deep@c8: {sd: 0.002, boots: 10}}\n";
    let profile = profile_with(root.path(), floors);
    let a = numerics_args(&profile, None);
    let noisy = Blocks { class: "numerics", rule: Rule::Floors, candidate_decode: [404.0, 401.0, 407.0], ..DRAFTER };
    let dir = evidence(root.path(), "noisy", &a, noisy);
    let (code, p, md) =
        plan(&[&a[..], &["--evidence".into(), dir.display().to_string()]].concat(), &root.path().join("out"));
    assert_eq!(
        (code, p["evidence"]["verdict"].as_str(), count(&p, "floor_binding_missing")),
        (1, Some("read"), 2),
        "{md}"
    );
    let e = &p["estimate"];
    assert_eq!((e["pairs_low"].as_u64(), e["calibration"]["blocks_per_boot"].as_u64()), (Some(5), Some(3)), "{md}");
    assert_eq!(p["boots"]["shapes"][0]["required"]["blocks"], 3);
    let [decision, next, estimate] = md_lines(&md);
    assert!(decision.contains("floor_binding_missing deep@c4"), "{decision}");
    assert!(next.starts_with("`calibrate_floor`: measure the base build on 2 boots, 3 blocks each"), "{next}");
    assert!(estimate.starts_with("- First look, 5 pairs: "), "{estimate}");
}

/// Four light shapes the workload weighs in full, with `extra` profile lines under `bench:`.
fn light(dir: &Path, extra: &str) -> (String, String) {
    let shapes: String = (1..=4)
        .map(|k| {
            format!("    - {{id: s{k}@c1, concurrency: 1, context_tokens: 4000, content: prose, answer_tokens: 256}}\n")
        })
        .collect();
    std::fs::write(dir.join("p.yaml"), format!("bench:\n{extra}  shapes:\n{shapes}")).unwrap();
    let workload = json!({"schema": "sonde-llm/workload/v1", "name": "w", "objective": "improvement", "min_coverage": 0.5,
                          "weights": {"s1@c1": 100.0, "s2@c1": 100.0, "s3@c1": 100.0, "s4@c1": 1.0}});
    std::fs::write(dir.join("w.json"), workload.to_string()).unwrap();
    (dir.join("p.yaml").display().to_string(), dir.join("w.json").display().to_string())
}

fn light_args(dir: &Path, layout: &str, extra: &str, keep: &[&str]) -> Vec<String> {
    let (profile, workload) = light(dir, extra);
    let mut a = args(&["--base", "base", "--candidate", "candidate", "--objective", "improvement", "--boot-layout"]);
    a.extend(args(&[layout, "--budget-minutes", "60", "--seed", SEED]));
    a.extend(args(keep));
    a.extend(args(&["--cost", "boot.base=120", "--cost", "switch=5", "--cost", "restore=60"]));
    for k in 1..=4 {
        a.extend([
            "--cell".into(),
            format!("s{k}@c1=fresh,warm,decode_tok_s"),
            "--assume".into(),
            format!("s{k}@c1=0.1"),
        ]);
    }
    a.extend(["--profile".into(), profile, "--workload".into(), workload]);
    a
}

#[test]
fn a_kept_shape_is_selected_and_an_unknown_cost_stays_unknown() {
    let dir = tempfile::tempdir().unwrap();
    let (code, p, md) = plan(&light_args(dir.path(), "same-boot", "", &["--keep", "s4@c1"]), &dir.path().join("out"));
    assert_eq!(code, 0, "{md}");
    let kept = p["cells"].as_array().unwrap().iter().find(|c| c["shape"] == "s4@c1").unwrap();
    assert_eq!((&kept["selected"], &kept["guard"]), (&json!(true), &json!(true)));
    let why = kept["selection"].as_str().unwrap();
    assert!(why.starts_with("kept (--keep)") && why.contains("rank 4 of 4") && why.contains("below the 3"), "{why}");
    assert_eq!(p["coverage"]["status"], "complete");
    // The declared parts add up; measurement has no evidence and stays unknown, never 0, never inside one total.
    let switches = {
        let arms: Vec<bool> = (0..3)
            .flat_map(|k| {
                let b = pair_order(SEED, k) == ArmOrder::BaseFirst;
                [b, !b]
            })
            .collect();
        arms.windows(2).filter(|w| w[0] != w[1]).count()
    };
    let known = 120.0 + 5.0 * switches as f64 + 60.0;
    let text = format!(">= {known:.1} s, unknown: [measurement.base, measurement.candidate]");
    assert_eq!(p["estimate"]["low"]["text"], text);
    assert_eq!(
        (p["estimate"]["fits_budget"].as_str(), p["next"]["action"].as_str()),
        (Some("unknown"), Some("supply_cost"))
    );
    // `--cost` takes no measurement: blocks supply it.
    let detail = "measure one block per arm (evidence) for measurement.base, measurement.candidate";
    assert_eq!(p["next"]["detail"], detail);
    assert!(p["decision"]["conditional"].as_array().unwrap().is_empty());
    let [decision, next, estimate] = md_lines(&md);
    assert!(decision.starts_with("- **decidable**"), "{decision}");
    assert_eq!(next, format!("`supply_cost`: {detail}. Buys: a total and a budget answer."));
    assert!(estimate.starts_with(&format!("- First look, 3 pairs: {text};")), "{estimate}");
    assert!(md.contains("| s4@c1 (kept) | yes |"), "{md}");
}

#[test]
fn score_s_decided_is_reachable_on_one_boot_with_full_coverage_and_no_modeled_decode() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out");
    let (_, p, md) = plan(&light_args(dir.path(), "same-boot", "", &[]), &out);
    assert_eq!(
        (p["decision"]["objective_best"].as_str(), p["decision"]["objective_limits"].clone()),
        (Some("decided"), json!([]))
    );
    assert!(md.contains("- Score objective (improvement) at best `decided`: no limit the plan can see"), "{md}");
    // Usage on every frame lets measure model the decode term; one boot per arm and partial coverage are limits too.
    let (_, p, md) = plan(&light_args(dir.path(), "same-boot", "  continuous_usage: true\n", &[]), &out);
    assert_eq!(p["decision"]["objective_best"], "covered");
    assert!(p["decision"]["objective_limits"][0].as_str().unwrap().starts_with("bench.continuous_usage"), "{md}");
    let (_, p, _) = plan(&light_args(dir.path(), "one-boot-per-arm", "", &[]), &out);
    assert_eq!(
        (p["decision"]["objective_best"].as_str(), p["decision"]["objective_limits"].clone()),
        (Some("covered"), json!(["one boot per arm"]))
    );
    let (_, p, _) = plan(&run("same-boot", &["--cell", "deep@c4=fresh,warm,decode_tok_s"]), &out);
    let limits = json!(["the profile's shapes carry 60.0 % of the workload weight"]);
    assert_eq!(
        (p["decision"]["objective_best"].as_str(), p["decision"]["objective_limits"].clone()),
        (Some("covered"), limits)
    );
}

#[test]
fn depth_replay_case_is_blocked() {
    let out = tempfile::tempdir().unwrap();
    let cells = ["--cell", "deep@c4=frozen,append,decode_tok_s", "--cell", "deep@c8=frozen,append,ttft_s_p50"];
    let mut a = args(&["--base", "base", "--candidate", "candidate", "--objective", "improvement"]);
    a.extend(args(&["--boot-layout", "one-boot-per-arm", "--budget-minutes", "60", "--seed", SEED]));
    a.extend(args(&cells));
    a.extend([
        "--profile".into(),
        fixture("replay/profile.yaml"),
        "--workload".into(),
        fixture("replay/workload.json"),
    ]);
    a.extend(["--evidence".into(), fixture("replay/evidence")]);
    let (code, p, md) = plan(&a, out.path());
    assert_eq!((code, p["decision"]["readiness"].as_str()), (1, Some("blocked")), "{md}");
    let f = faults(&p);
    for want in [
        "sampler_drift",
        "history_drift deep@c4",
        "history_drift deep@c8",
        "floor_binding_missing deep@c4",
        "floor_missing deep@c8",
        "coverage_partial",
    ] {
        assert!(f.contains(&want.to_string()), "{want}: {f:?}");
    }
    // Both cells hit row 1 (frozen) first: unsupported, never run as another row.
    assert_eq!(count(&p, "unsupported_combination"), 2);
    assert!(p["cells"].as_array().unwrap().iter().all(|c| c["runner"]["row"] == 1 && c["runner"]["command"].is_null()));
    assert_eq!(fault(&p, "sampler_drift")["keys"], json!(["temperature"]));
    // Legacy evidence is read (each pair's ratio is shown) but stays descriptive.
    assert_eq!(count(&p, "legacy_evidence"), 2);
    let observed = p["cells"][0]["observed"].as_array().unwrap();
    assert!(observed.len() == 2 && observed.iter().all(|o| o["source"] == "legacy_pair"));
    assert_eq!(p["boots"]["shapes"][0]["floor"], "legacy");
    // Every component unknown, rendered the one way.
    let all = "measurement.base, measurement.candidate, boot.base, boot.candidate, restore";
    assert_eq!(p["estimate"]["low"]["text"], format!(">= 0.0 s, unknown: [{all}]"));
    assert_eq!(count(&p, "cost_unknown"), 5);
    assert_eq!(p["next"]["action"], "confirm_pinned");
    assert!(p["limits"].as_array().unwrap().iter().any(|l| l.as_str().unwrap().contains("cross-boot variance")));
    let [decision, next, estimate] = md_lines(&md);
    assert!(decision.starts_with("- **blocked**") && decision.contains("sampler_drift"), "{decision}");
    assert!(next.starts_with("`confirm_pinned`: rerun both arms on identical frozen inputs"), "{next}");
    assert!(estimate.starts_with(&format!("- First look, 3 pairs: >= 0.0 s, unknown: [{all}];")), "{estimate}");
}

/// One base block of another run (another seed), as a lone evidence file.
fn foreign_block(root: &Path, run: &[String]) -> String {
    let dir = evidence(root, "foreign", run, Blocks { seed: "other-seed", ..DRAFTER });
    dir.join("base-b0.json").display().to_string()
}

#[test]
fn foreign_evidence_never_relaxes_this_run_s_own_blocks() {
    let root = tempfile::tempdir().unwrap();
    let out = root.path().join("out");
    let with = |a: &[String], ev: &[String]| {
        let mut a = a.to_vec();
        a.extend(ev.iter().flat_map(|e| ["--evidence".to_string(), e.clone()]));
        a
    };
    // This run's blocks verdict cannot pair stay `blocked` beside another run's block.
    let step = ["--fixed-class", "identical", "--cell", "deep@c4=fixed,warm,step_ms_ex_stalls"];
    let step = run("same-boot", &[&step[..], &COSTS].concat());
    let ours = evidence(root.path(), "ours", &step, Blocks { same_boot: true, other_prompts: true, ..DRAFTER });
    let other = foreign_block(root.path(), &step);
    let (code, p, md) = plan(&with(&step, &[ours.display().to_string(), other.clone()]), &out);
    assert_eq!((code, p["decision"]["readiness"].as_str()), (1, Some("blocked")), "{md}");
    assert_eq!(fault(&p, "evidence_incomparable")["severity"], "blocking");
    assert_eq!(
        (fault(&p, "evidence_mismatch")["keys"].clone(), p["next"]["action"].clone()),
        (json!(["seed"]), json!("remeasure"))
    );
    let [decision, next, _] = md_lines(&md);
    assert!(decision.contains("evidence_incomparable") && next.starts_with("`remeasure`: "), "{md}");
    // Across boots with floors bound to step time, this run's flagged blocks stay `descriptive` beside it.
    let dir = root.path().join("bound");
    std::fs::create_dir_all(&dir).unwrap();
    let sha = shape_hashes(&dir);
    let floor = |k: usize| bound(&sha[k], "step_ms_ex_stalls", "identical", DIGEST);
    let profile =
        profile_with(&dir, &format!("    boot_floors:\n      deep@c4: {}\n      deep@c8: {}\n", floor(0), floor(1)));
    let extra =
        ["--fixed-class", "identical", "--base-image-digest", DIGEST, "--cell", "deep@c4=fixed,warm,step_ms_ex_stalls"];
    let costs = ["--cost", "boot.base=60", "--cost", "boot.candidate=60", "--cost", "restore=30"];
    let across = run_of(&profile, "one-boot-per-arm", &[&extra[..], &costs].concat());
    let flagged = Blocks { flag: Some(("deep@c4", "merged_outputs")), ..DRAFTER };
    let flagged = evidence_under(root.path(), "flagged", &across, flagged, &rule_with_floors(floor(0), floor(1)));
    let (code, p, md) = plan(&with(&across, &[flagged.display().to_string(), other]), &out);
    assert_eq!((code, p["decision"]["readiness"].as_str()), (1, Some("descriptive")), "{md}");
    assert!(faults(&p).contains(&"not_decidable deep@c4".to_string()), "{md}");
    assert_eq!(fault(&p, "floor_binding_mismatch")["keys"], json!(["statistic", "class"]));
    let [decision, next, _] = md_lines(&md);
    assert!(decision.starts_with("- **descriptive**") && next.starts_with("`restate_cell`: "), "{md}");
}

#[test]
fn a_shape_bound_to_decode_by_flagged_evidence_rests_on_the_flag() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("p");
    std::fs::create_dir_all(&dir).unwrap();
    let sha = shape_hashes(&dir);
    let (c4, c8) =
        (bound(&sha[0], "step_ms_ex_stalls", "identical", DIGEST), bound(&sha[1], "decode_tok_s", "identical", DIGEST));
    let profile = profile_with(&dir, &format!("    boot_floors:\n      deep@c4: {c4}\n      deep@c8: {c8}\n"));
    let extra =
        ["--fixed-class", "identical", "--base-image-digest", DIGEST, "--cell", "deep@c4=fixed,warm,step_ms_ex_stalls"];
    let costs = ["--cost", "boot.base=60", "--cost", "boot.candidate=60", "--cost", "restore=30"];
    let mut a = run_of(&profile, "one-boot-per-arm", &[&extra[..], &costs].concat());
    // Same-class evidence flags deep@c8, so verdict decided it on decode: its decode floor holds only while it stays so.
    let flagged = Blocks { same_boot: true, flag: Some(("deep@c8", "merged_outputs")), ..DRAFTER };
    let ev = evidence_under(root.path(), "flagged", &a, flagged, &rule_with_floors(c4, c8));
    a.extend(["--evidence".into(), ev.display().to_string()]);
    let (code, p, md) = plan(&a, &root.path().join("out"));
    assert_eq!((code, p["decision"]["readiness"].as_str()), (0, Some("decidable")), "{md}");
    let c8 = "deep@c8: frames stay flagged as in the evidence, so verdict keeps deciding on decode rate";
    let c4 = "deep@c4: no frames flag switches step time to decode rate";
    assert_eq!(p["decision"]["conditional"], json!([c4, c8]));
    let [decision, _, estimate] = md_lines(&md);
    assert!(decision.starts_with("- **decidable**") && md.contains(&format!("- Conditional on {c4}, {c8}.")), "{md}");
    assert!(estimate.starts_with("- First look, 3 pairs: "), "{estimate}");
}

#[test]
fn only_known_schema_versions_are_read() {
    let dir = tempfile::tempdir().unwrap();
    let cell = run("same-boot", &["--cell", "deep@c4=fresh,warm,decode_tok_s"]);
    let summary = |schema: &str| json!({"schema": schema, "anything": 1});
    for (name, file, ok) in [
        ("summary", summary("sonde-llm/legacy-summary/v1"), true),
        ("summary-suffix", summary(&format!("sonde-llm/legacy-summary/{SENTINEL}")), false),
        ("receipt-suffix", summary(&format!("sonde-llm/receipt/v1-{SENTINEL}")), false),
    ] {
        let path = dir.path().join(format!("{name}.json"));
        std::fs::write(&path, file.to_string()).unwrap();
        let out = dir.path().join(format!("out-{name}"));
        let (code, p, text) = plan(&[&cell[..], &["--evidence".into(), path.display().to_string()]].concat(), &out);
        if ok {
            assert_eq!((code, p["evidence"]["files"][0]["schema"].as_str()), (0, Some("sonde-llm/legacy-summary/v1")));
            assert_eq!(p["evidence"]["files"][0]["kind"], "legacy_summary");
        } else {
            assert!(
                code == 2 && text.contains("its schema is not one this plan reads") && !text.contains(SENTINEL),
                "{name}: {text}"
            );
            assert!(!out.join("plan.json").exists(), "{name}: a plan was written");
        }
    }
}

#[test]
fn the_cell_table_is_single_valued_and_fails_closed() {
    use CellStatistic::*;
    let runnable = [
        ((Prompts::Fixed, StepMsExStalls), 4, RowState::Decidable),
        ((Prompts::Fresh, DecodeTokS), 5, RowState::Decidable),
        ((Prompts::Fixed, DecodeTokS), 6, RowState::Descriptive),
        ((Prompts::Fixed, TtftSP50), 7, RowState::Descriptive),
        ((Prompts::Fresh, TtftSP50), 7, RowState::Descriptive),
    ];
    for p in [Prompts::Fixed, Prompts::Fresh, Prompts::Frozen] {
        for c in [Cache::Warm, Cache::Cold, Cache::Append] {
            for s in [StepMsExStalls, DecodeTokS, TtftSP50, PrefillTokS] {
                let r = row(p, c, s);
                let want = match runnable.iter().find(|(k, ..)| *k == (p, s)).filter(|_| c == Cache::Warm) {
                    Some((_, n, state)) => (*n, *state),
                    None if p == Prompts::Frozen => (1, RowState::Unsupported),
                    None if c == Cache::Cold => (2, RowState::Unsupported),
                    None if c == Cache::Append => (3, RowState::Unsupported),
                    None if s == StepMsExStalls => (8, RowState::Unsupported),
                    None => (9, RowState::Unsupported),
                };
                assert_eq!((r.number, r.state), want, "{p:?} {c:?} {s:?}");
            }
        }
    }
    // Row 9 has its own reason; the fail-closed default (row 10) is not reached by any of the 36.
    assert_eq!(row(Prompts::Fixed, Cache::Warm, PrefillTokS).reason, "measure records no prefill rate");
    // Through the command: an unsupported cell and a runnable one that verdict cannot decide get different codes.
    let dir = tempfile::tempdir().unwrap();
    let cells = ["--cell", "deep@c4=fresh,warm,step_ms_ex_stalls", "--cell", "deep@c8=fixed,warm,ttft_s_p50"];
    let a = run("same-boot", &[&["--fixed-class", "identical"][..], &cells].concat());
    let (code, p, md) = plan(&a, dir.path());
    assert_eq!(code, 1, "{md}");
    let f = faults(&p);
    assert!(
        f.contains(&"unsupported_combination deep@c4".into()) && f.contains(&"not_decidable deep@c8".into()),
        "{f:?}"
    );
    assert_eq!(
        (p["cells"][0]["runner"]["state"].as_str(), p["cells"][1]["runner"]["state"].as_str()),
        (Some("unsupported"), Some("descriptive"))
    );
    assert_eq!(p["cells"][1]["runner"]["command"], "measure --class identical");
    let [decision, next, estimate] = md_lines(&md);
    assert!(decision.starts_with("- **descriptive**") && next.starts_with("`restate_cell`: "), "{md}");
    assert!(estimate.contains("unknown: ["), "{estimate}");
    // A runnable fresh cell (numerics) beside the fixed one (identical) is two runs: refused.
    let a: Vec<String> = a
        .into_iter()
        .map(|x| if x.contains("step_ms") { "deep@c4=fresh,warm,decode_tok_s".into() } else { x })
        .collect();
    let (code, _, err) = plan(&a, dir.path());
    assert!(code == 2 && err.contains("one class"), "{err}");
}
