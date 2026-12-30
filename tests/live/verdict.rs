//! `verdict` end to end: two arms measured on mock servers through `measure`, in the seed's arm order, then decided by
//! the binary from the receipts alone. A candidate inside the margin is flat, a 10 % slower one regresses and a 10 %
//! faster one gains; too few pairs ask for the next one; incomparable blocks exit 2; drift, stalls and moved
//! acceptance refuse a PASS; the design follows the boot ids; a guard rule reaches the blocks, and `--guard` reads a
//! flatness rule's blocks as one.
//!
//! These test the plumbing, on short blocks with effects far from the margin, so real timers on a busy host cannot
//! move a decision: the rule's error rates are `stats::rule`'s tests, its decisions `verdict`'s unit tests. A candidate
//! "equal" to the base would be called a gain at the rule's α level, so the flat cases run one 1 % slower against a 5 %
//! margin.

use super::common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::{Load, MODEL, Mock, Mode, profile, start};
use serde_json::{Value, json};
use sonde_llm::bench::measure::{MeasureOptions, run};
use sonde_llm::bench::receipt::ChangeClass;
use sonde_llm::check::Ctx;
use sonde_llm::stats::rule::{ArmOrder, pair_order};

const SEED: &str = "verdict-seed";

/// The margin every comparison here decides against, unless a test names its own.
const MARGIN: f64 = 0.05;

/// The mock engine's step: long enough that a busy host's late timer wakes, a few milliseconds, rarely move a frame by
/// half a step, where the clock could lose a step and flag one arm.
const STEP_MS: f64 = 12.0;

/// The card's identity, driver and PCIe link as the second nvidia-smi query reports them.
const LINK: &str = "0, GPU-0a, 00000000:01:00.0, 500.10.01, P1, 5, 8";

/// A stand-in for nvidia-smi: one GPU at a fixed power limit on its software power cap, and `link` for the second
/// query (identity and link); without it, nvidia-smi rejects that query as an unknown field.
fn smi(limit: f64, link: Option<&str>) -> Value {
    let row = format!("0, Example GPU, 32607, {limit:.2}, 500.00, 60, 2500, 14001, 0x0000000000000004");
    let link = link.map_or("echo 'Field is not a valid field to query.' >&2; exit 2".into(), |l| format!("echo '{l}'"));
    // The command prefix's script sees nvidia-smi's own arguments from $1 on.
    json!(["sh", "-c", format!("case \"$1\" in *uuid*) {link} ;; *) echo '{row}' ;; esac")])
}

fn gpu(limit: f64) -> Value {
    smi(limit, Some(LINK))
}

/// One small shape: two streams, two passes of `answer_tokens`, the window opening at the fourth frame.
fn verdict_profile(answer_tokens: u64, mut verdict: Value) -> Value {
    if verdict.get("margin").is_none() {
        verdict["margin"] = json!(MARGIN);
    }
    json!({
        "model": MODEL,
        "telemetry": {"nvidia_smi": true, "command_prefix": gpu(575.0)},
        "bench": {
            "request": {"ignore_eos": true}, "continuous_usage": true, "skip_steps": 4,
            "shapes": [{"id": "decode@c2", "concurrency": 2, "context_tokens": 100, "content": "prose",
                        "answer_tokens": answer_tokens, "passes": 2}],
            "verdict": verdict
        }
    })
}

fn steady(token_ms: f64, speed: f64) -> Load {
    Load { token_ms, slowdown: 0.0, speed, tokens_per_frame: 2, ..Default::default() }
}

async fn mock(load: Load) -> Mock {
    start(Mode { load: Some(load), ..Default::default() }).await
}

/// An arm: its label, the server it measures, and the boot id it reports (None: the server's process start time).
struct Arm<'a> {
    label: &'a str,
    server: &'a Mock,
    boot: Option<&'a str>,
}

/// Measures one block and writes its receipt as `<arm>-<block>.json`.
async fn block(dir: &Path, p: &Value, arm: &Arm<'_>, k: u32) -> String {
    let ctx = Ctx::new(common::client(arm.server, 120.0), profile(p.clone()), false, Some(300_000));
    let opts = MeasureOptions {
        seed: SEED.into(),
        block: k,
        arm: arm.label.into(),
        class: ChangeClass::Identical,
        boot_id: arm.boot.map(str::to_string),
        ..Default::default()
    };
    let measured = run(&ctx, &opts).await.unwrap();
    let b = measured.block();
    assert!(b.shapes.iter().all(|s| s.summary.is_some()), "{:#?}", b.shapes);
    let path = dir.join(format!("{}-{k}.json", arm.label));
    std::fs::write(&path, serde_json::to_string_pretty(&measured.receipt).unwrap()).unwrap();
    path.to_str().unwrap().to_string()
}

/// Measures one kernel-class block of one image (`--class kernel`, `--image-digest`) and writes its receipt.
async fn kernel_block(dir: &Path, p: &Value, arm: &Arm<'_>, k: u32) -> String {
    let ctx = Ctx::new(common::client(arm.server, 120.0), profile(p.clone()), false, Some(300_000));
    let opts = MeasureOptions {
        seed: SEED.into(),
        block: k,
        arm: arm.label.into(),
        class: ChangeClass::Kernel,
        recipe: sonde_llm::bench::receipt::Recipe { image_digest: Some("sha256:b".into()), ..Default::default() },
        boot_id: arm.boot.map(str::to_string),
        ..Default::default()
    };
    let measured = run(&ctx, &opts).await.unwrap();
    let b = measured.block();
    assert!(b.shapes.iter().all(|s| s.summary.is_some() && s.void.is_none()), "{:#?}", b.shapes);
    let path = dir.join(format!("{}-{k}.json", arm.label));
    std::fs::write(&path, serde_json::to_string_pretty(&measured.receipt).unwrap()).unwrap();
    path.to_str().unwrap().to_string()
}

/// Kernel-class pairs `from..to`, in the arm order the seed gives each.
async fn kernel_pairs(dir: &Path, p: &Value, base: &Arm<'_>, cand: &Arm<'_>, from: u32, to: u32) -> Vec<String> {
    let mut out = Vec::new();
    for k in from..to {
        let (first, second) = match pair_order(SEED, k as usize) {
            ArmOrder::BaseFirst => (base, cand),
            ArmOrder::CandidateFirst => (cand, base),
        };
        out.push(kernel_block(dir, p, first, k).await);
        out.push(kernel_block(dir, p, second, k).await);
    }
    out
}

/// Pairs `from..to`, each in the arm order the seed gives it.
async fn pairs(dir: &Path, p: &Value, base: &Arm<'_>, cand: &Arm<'_>, from: u32, to: u32) -> Vec<String> {
    let mut out = Vec::new();
    for k in from..to {
        let (first, second) = match pair_order(SEED, k as usize) {
            ArmOrder::BaseFirst => (base, cand),
            ArmOrder::CandidateFirst => (cand, base),
        };
        out.push(block(dir, p, first, k).await);
        out.push(block(dir, p, second, k).await);
    }
    out
}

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

async fn verdict(paths: &[String], extra: &[&str]) -> Run {
    let mut args = vec!["verdict".to_string()];
    args.extend(paths.iter().cloned());
    args.extend(extra.iter().map(|s| s.to_string()));
    tokio::task::spawn_blocking(move || {
        let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(&args).output().unwrap();
        Run {
            code: out.status.code().unwrap_or(-1),
            out: String::from_utf8_lossy(&out.stdout).into_owned(),
            err: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    })
    .await
    .unwrap()
}

/// The decision column of a shape's row.
fn decision(r: &Run, shape: &str) -> String {
    let row = r.out.lines().find(|l| l.starts_with(shape)).unwrap_or_else(|| panic!("no row for {shape}:\n{r}"));
    row.split_whitespace().nth(1).unwrap().to_string()
}

/// Both arms in one process (a runtime switch): the same boot id on both.
async fn same_boot(candidate_speed: f64) -> (tempfile::TempDir, Vec<String>, Value, Mock, Mock) {
    let (base, cand) = (mock(steady(STEP_MS, 1.0)).await, mock(steady(STEP_MS, candidate_speed)).await);
    let dir = tempfile::tempdir().unwrap();
    let p = verdict_profile(64, json!({}));
    let paths = {
        let (b, c) = (
            Arm { label: "base", server: &base, boot: Some("switch") },
            Arm { label: "candidate", server: &cand, boot: Some("switch") },
        );
        pairs(dir.path(), &p, &b, &c, 0, 2).await
    };
    (dir, paths, p, base, cand)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_candidate_inside_the_margin_is_flat_after_three_pairs_and_two_ask_for_the_third() {
    // Before any block, the first pair's order, as `pairs` measures it.
    let first = verdict(&[], &["--seed", SEED]).await;
    let order = match pair_order(SEED, 0) {
        ArmOrder::BaseFirst => "base, then candidate",
        ArmOrder::CandidateFirst => "candidate, then base",
    };
    assert_eq!(first.code, 3, "{first}");
    assert!(first.out.contains(&format!("next: block 0: measure {order}\n")), "{first}");
    let (dir, mut paths, p, base, cand) = same_boot(1.01).await;
    // Two pairs: no look yet, so MORE with the third pair's arm order, never a PASS.
    let r = verdict(&paths, &[]).await;
    assert_eq!(r.code, 3, "{r}");
    let order = match pair_order(SEED, 2) {
        ArmOrder::BaseFirst => "base, then candidate",
        ArmOrder::CandidateFirst => "candidate, then base",
    };
    assert!(r.out.contains(&format!("next: block 2: measure {order}")), "{r}");
    assert!(r.out.contains("pairs: ≈1 more pair(s) to reach the first look at 3 pairs"), "{r}");
    assert_eq!(decision(&r, "decode@c2"), "pending");
    let (b, c) = (
        Arm { label: "base", server: &base, boot: Some("switch") },
        Arm { label: "candidate", server: &cand, boot: Some("switch") },
    );
    paths.extend(pairs(dir.path(), &p, &b, &c, 2, 3).await);
    let (md, js) = (dir.path().join("verdict.md"), dir.path().join("verdict.json"));
    let r = verdict(&paths, &["--markdown-out", md.to_str().unwrap(), "--json-out", js.to_str().unwrap()]).await;
    assert_eq!(r.code, 0, "{r}");
    assert_eq!(decision(&r, "decode@c2"), "flat", "{r}");
    assert!(r.out.contains("same boot (switch)") && r.out.contains("outcome: PASS"), "{r}");
    // Three blocks per arm leave no same-arm control, which is the only warning.
    // A test build is dirty, so the build-equality note is always there; the control is the only other warning.
    let warnings: Vec<&str> =
        r.out.lines().filter(|l| l.starts_with("warning:") && !l.contains("not a committed revision")).collect();
    assert_eq!(warnings.len(), 1, "{r}");
    assert!(
        warnings[0].starts_with(
            "warning: no same-arm control: base 3 non-void blocks (decode@c2), candidate 3 non-void blocks (decode@c2) \
             against the 6 non-void blocks per arm"
        ),
        "{r}"
    );
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&js).unwrap()).unwrap();
    assert_eq!((saved["outcome"].as_str(), saved["pairs"].as_u64()), (Some("pass"), Some(3)));
    assert_eq!(saved["shapes"][0]["statistic"], "step_ms_ex_stalls");
    assert!(saved["shapes"][0]["step_pct"].is_number() && saved["shapes"][0]["tokens_per_step_pct"].is_number());
    assert!(std::fs::read_to_string(&md).unwrap().starts_with("# Verdict: PASS"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_first_pair_names_the_candidate_label_given() {
    // Arms labelled off and on: the order names them, as the seed chose it.
    let r = verdict(&[], &["--seed", SEED, "--base", "off", "--candidate", "on"]).await;
    let order = match pair_order(SEED, 0) {
        ArmOrder::BaseFirst => "off, then on",
        ArmOrder::CandidateFirst => "on, then off",
    };
    assert_eq!(r.code, 3, "{r}");
    assert!(r.out.contains(&format!("next: block 0: measure {order}\n")), "{r}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_ten_percent_slower_candidate_regresses() {
    let (dir, mut paths, p, base, cand) = same_boot(1.10).await;
    let (b, c) = (
        Arm { label: "base", server: &base, boot: Some("switch") },
        Arm { label: "candidate", server: &cand, boot: Some("switch") },
    );
    paths.extend(pairs(dir.path(), &p, &b, &c, 2, 3).await);
    let r = verdict(&paths, &[]).await;
    assert_eq!(r.code, 1, "{r}");
    assert_eq!(decision(&r, "decode@c2"), "regression", "{r}");
    assert!(r.out.contains("outcome: FAIL\n  - decode@c2: regression (-"), "{r}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_ten_percent_faster_candidate_gains() {
    let (dir, mut paths, p, base, cand) = same_boot(1.0 / 1.10).await;
    let (b, c) = (
        Arm { label: "base", server: &base, boot: Some("switch") },
        Arm { label: "candidate", server: &cand, boot: Some("switch") },
    );
    paths.extend(pairs(dir.path(), &p, &b, &c, 2, 3).await);
    let r = verdict(&paths, &[]).await;
    assert_eq!((r.code, decision(&r, "decode@c2")), (0, "gain".to_string()), "{r}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn acceptance_moved_under_class_identical_is_reported() {
    // Steps inside the margin; the candidate accepts 3.0 tokens per step where the base accepts 4.
    let base = mock(Load { tokens_per_frame: 4, ..steady(STEP_MS, 1.0) }).await;
    let cand = mock(Load { accept: vec![2, 4], ..steady(STEP_MS, 1.01) }).await;
    let dir = tempfile::tempdir().unwrap();
    let p = verdict_profile(96, json!({}));
    let (b, c) = (
        Arm { label: "base", server: &base, boot: Some("one") },
        Arm { label: "candidate", server: &cand, boot: Some("one") },
    );
    let paths = pairs(dir.path(), &p, &b, &c, 0, 3).await;
    let r = verdict(&paths, &[]).await;
    // Step time decides class identical and is flat; the loss of tokens per step is reported and refuses the PASS.
    assert_eq!((r.code, decision(&r, "decode@c2")), (1, "flat".to_string()), "{r}");
    // ln(1.5 / 2) is −28.8 %.
    let moved = |after: &str| -> f64 {
        let at = r.out.find(after).unwrap_or_else(|| panic!("no {after:?}:\n{r}")) + after.len();
        r.out[at..].split_whitespace().next().unwrap().parse().unwrap()
    };
    let warned = moved("warning: decode@c2: tokens per step moved under class identical (");
    let refused = moved("  - decode@c2: tokens per step fell ");
    assert!((-33.0..-25.0).contains(&warned) && warned == refused, "{r}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn incomparable_blocks_exit_2_naming_the_difference() {
    let server = mock(steady(STEP_MS, 1.0)).await;
    let dir = tempfile::tempdir().unwrap();
    let p = verdict_profile(48, json!({}));
    let arm = |label| Arm { label, server: &server, boot: Some("one") };
    let base = block(dir.path(), &p, &arm("base"), 0).await;
    let cand = block(dir.path(), &p, &arm("candidate"), 0).await;
    let ok = verdict(&[base.clone(), cand.clone()], &[]).await;
    assert_eq!(ok.code, 3, "{ok}");
    // Another seed, another rule, another power limit, no GPU state, another driver, card or link width: each a
    // separate candidate block 0.
    let link = |l: &str| {
        let mut q = p.clone();
        q["telemetry"]["command_prefix"] = smi(575.0, Some(l));
        q
    };
    let variants: [(&str, Value, &str); 7] = [
        ("rule", verdict_profile(48, json!({"margin": 0.02})), "the verdict rule (verdict_sha256) differs"),
        (
            "power",
            {
                let mut q = p.clone();
                q["telemetry"]["command_prefix"] = gpu(450.0);
                q
            },
            "the GPU power limits (W) differs: [Some(575.0)]",
        ),
        (
            "nogpu",
            {
                let mut q = p.clone();
                q["telemetry"] = json!({});
                q
            },
            "no GPU state recorded",
        ),
        ("seed", p.clone(), "the seed differs"),
        ("driver", link("0, GPU-0a, 00000000:01:00.0, 500.20.02, P1, 5, 8"), "the GPU driver differs: 500.10.01 in "),
        (
            "card",
            link("0, GPU-0b, 00000000:01:00.0, 500.10.01, P1, 5, 8"),
            "card set (UUIDs by bus ID) differs: GPU-0a in ",
        ),
        (
            "width",
            link("0, GPU-0a, 00000000:01:00.0, 500.10.01, P1, 5, 4"),
            "the after-pass PCIe link width differs: x8 in ",
        ),
    ];
    let results = futures_util::future::join_all(variants.into_iter().map(|(name, q, needle)| {
        let (dir_path, server, base) = (dir.path().to_path_buf(), &server, base.clone());
        async move {
            let sub = dir_path.join(name);
            std::fs::create_dir_all(&sub).unwrap();
            let other = if name == "seed" {
                let ctx = Ctx::new(common::client(server, 120.0), profile(q), false, Some(300_000));
                let opts = MeasureOptions {
                    seed: "another-seed".into(),
                    arm: "candidate".into(),
                    boot_id: Some("one".into()),
                    ..Default::default()
                };
                let r = run(&ctx, &opts).await.unwrap();
                let path = sub.join("candidate-0.json");
                std::fs::write(&path, serde_json::to_string(&r.receipt).unwrap()).unwrap();
                path.to_str().unwrap().to_string()
            } else {
                block(&sub, &q, &Arm { label: "candidate", server, boot: Some("one") }, 0).await
            };
            let r = verdict(&[base, other], &[]).await;
            (name, needle, r)
        }
    }))
    .await;
    for (name, needle, r) in results {
        assert_eq!(r.code, 2, "{name}: {r}");
        assert!(r.err.contains(needle), "{name}: {r}");
    }
    // Unknown GPU state passes comparability only when waived.
    let mut q = p.clone();
    q["telemetry"] = json!({});
    let bare = (block(&dir.path().join("nogpu"), &q, &arm("base"), 0).await, dir.path().join("nogpu/candidate-0.json"));
    let both = [bare.0, bare.1.to_str().unwrap().to_string()];
    assert_eq!(verdict(&both, &[]).await.code, 2);
    let waived = verdict(&both, &["--waive-gpu-state"]).await;
    assert_eq!(waived.code, 3, "{waived}");
    // nvidia-smi rejects the second query: the block keeps its GPU state, its hardware is unknown, and verdict warns
    // naming each field instead of refusing, without --waive-gpu-state.
    let mut q = p.clone();
    q["telemetry"]["command_prefix"] = smi(575.0, None);
    let sub = dir.path().join("nolink");
    std::fs::create_dir_all(&sub).unwrap();
    let rejected = block(&sub, &q, &arm("candidate"), 0).await;
    let receipt = |path: &str| serde_json::from_str::<Value>(&std::fs::read_to_string(path).unwrap()).unwrap();
    let saved = receipt(&rejected);
    assert_eq!(saved["measure"]["key"]["power_limits_w"], json!([575.0]));
    let after = &saved["measure"]["gpu_after"][0];
    assert_eq!((&after["throttle_reasons"], after.get("pcie_width")), (&json!("0x0000000000000004"), None), "{after}");
    assert_eq!(saved["hardware"]["gpus"][0].get("uuid"), None);
    let notes = saved["notes"].as_array().unwrap();
    for when in ["before", "after"] {
        let note = format!("GPU identity, driver and PCIe link {when} the block not recorded (nvidia-smi exited with");
        assert!(notes.iter().any(|n| n.as_str().unwrap().starts_with(&note)), "{notes:?}");
    }
    let r = verdict(&[base.clone(), rejected], &[]).await;
    assert_eq!(r.code, 3, "{r}");
    for field in ["the GPU driver", "the GPU card set (UUIDs by bus ID)", "the after-pass PCIe link width"] {
        let warned = format!("warning: {field} unknown in 0 of 1 base, 1 of 1 candidate blocks");
        assert!(r.out.lines().any(|l| l.starts_with(&warned)), "{field}: {r}");
    }
    // The base block recorded all of it.
    let known = receipt(&base);
    assert_eq!(known["hardware"]["gpus"][0]["pci_bus_id"], "00000000:01:00.0");
    assert_eq!(
        (&known["measure"]["gpu_after"][0]["driver"], &known["measure"]["gpu_after"][0]["pcie_gen"]),
        (&json!("500.10.01"), &json!(5))
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drift_in_one_arm_makes_the_comparison_void() {
    // The base's server slows 20 % after three blocks (a GPU heating up); the candidate's does not. Same boot id
    // throughout: the arms are switched inside one process. The shape freezes flat (or gains) at three pairs, both a
    // PASS that the base's own A/A then contradicts.
    let (early, late, cand) = (
        mock(Load { tokens_per_frame: 3, ..steady(STEP_MS, 1.0) }).await,
        mock(Load { tokens_per_frame: 3, ..steady(STEP_MS, 1.2) }).await,
        mock(Load { tokens_per_frame: 3, ..steady(STEP_MS, 1.01) }).await,
    );
    let dir = tempfile::tempdir().unwrap();
    let p = verdict_profile(64, json!({}));
    let c = Arm { label: "candidate", server: &cand, boot: Some("one") };
    let mut paths = pairs(dir.path(), &p, &Arm { label: "base", server: &early, boot: Some("one") }, &c, 0, 3).await;
    paths.extend(pairs(dir.path(), &p, &Arm { label: "base", server: &late, boot: Some("one") }, &c, 3, 6).await);
    let r = verdict(&paths, &[]).await;
    assert_eq!(r.code, 1, "{r}");
    assert!(r.out.contains("outcome: VOID\n  - base A/A, decode@c2: its later 3 blocks ran -"), "{r}");
    assert!(r.out.contains("  - otherwise PASS\n"), "{r}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn candidate_only_stalls_become_candidate_heavy_voids_that_refuse_a_pass() {
    // A 40 ms hiccup every 10th engine step of the candidate's, on every attempt: `measure` retries the shape, the
    // retry still carries the stall cost, and it is void (`verdict`'s unit tests cover the stall blocker on blocks
    // measured before the retry existed).
    let base = mock(steady(STEP_MS, 1.0)).await;
    let cand = mock(Load { stall_every: Some(8), stall_ms: 50.0, tokens_per_frame: 2, ..steady(STEP_MS, 1.01) }).await;
    let dir = tempfile::tempdir().unwrap();
    let p = verdict_profile(48, json!({}));
    let (b, c) = (
        Arm { label: "base", server: &base, boot: Some("one") },
        Arm { label: "candidate", server: &cand, boot: Some("one") },
    );
    let paths = pairs(dir.path(), &p, &b, &c, 0, 3).await;
    for path in paths.iter().filter(|p| Path::new(p).file_name().unwrap().to_str().unwrap().starts_with("candidate")) {
        let receipt: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let shape = &receipt["measure"]["shapes"][0];
        assert_eq!(shape["retried"], true, "{receipt:#}");
        let why = shape["void"].as_str().unwrap_or_else(|| panic!("no void: {receipt:#}"));
        assert!(why.contains("stall cost"), "{why}");
    }
    let r = verdict(&paths, &[]).await;
    // Every pair is dropped, so the shape is short of its first look: MORE, never PASS; the candidate-heavy void is
    // itself a PASS refusal.
    assert_eq!(r.code, 3, "{r}");
    for k in 0..3 {
        assert!(r.out.contains(&format!("dropped: decode@c2 block {k} (candidate void)")), "{r}");
    }
    assert!(r.out.contains("outcome: MORE") && !r.out.contains("outcome: PASS"), "{r}");
    assert!(r.out.contains("the candidate voided 3 pair(s), the base 0"), "{r}");
    assert!(r.out.contains("warning: refuses a PASS: decode@c2: the candidate voided"), "{r}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn one_boot_per_arm_needs_floors_and_boot_ids() {
    // Two servers, no --boot-id: each block carries its server's process start time, so the arms are two boots.
    let (base, cand) = (mock(steady(STEP_MS, 1.0)).await, mock(steady(STEP_MS, 1.01)).await);
    let dir = tempfile::tempdir().unwrap();
    let (b, c) =
        (Arm { label: "base", server: &base, boot: None }, Arm { label: "candidate", server: &cand, boot: None });
    let bare = verdict_profile(48, json!({}));
    std::fs::create_dir_all(dir.path().join("bare")).unwrap();
    let one = pairs(&dir.path().join("bare"), &bare, &b, &c, 0, 1).await;
    let r = verdict(&one, &[]).await;
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("boot_floors.decode@c2") && r.err.contains("To calibrate"), "{r}");
    // With a floor from thirty boots in the profile, three pairs inside the margin are flat across boots.
    let floored = verdict_profile(64, json!({"boot_floors": {"decode@c2": {"sd": 0.001, "boots": 30}}}));
    let paths = pairs(dir.path(), &floored, &b, &c, 0, 3).await;
    let r = verdict(&paths, &[]).await;
    assert_eq!((r.code, decision(&r, "decode@c2")), (0, "flat".to_string()), "{r}");
    assert!(r.out.contains("one boot per arm (base "), "{r}");
    // A block without a boot id: the design needs an explicit assumption, and that one contradicts the others.
    let mut receipt: Value = serde_json::from_str(&std::fs::read_to_string(&paths[0]).unwrap()).unwrap();
    receipt["measure"].as_object_mut().unwrap().remove("boot");
    std::fs::write(&paths[0], receipt.to_string()).unwrap();
    let r = verdict(&paths, &[]).await;
    assert!(r.code == 2 && r.err.contains("carry no boot id"), "{r}");
    let r = verdict(&paths, &["--assume-same-boot"]).await;
    assert!(r.code == 2 && r.err.contains("--assume-same-boot contradicts"), "{r}");
    assert_eq!(verdict(&paths, &["--assume-different-boots"]).await.code, 0);
}

/// A block receipt's `measure` section.
fn measured(path: &str) -> Value {
    serde_json::from_str::<Value>(&std::fs::read_to_string(path).unwrap()).unwrap()["measure"].clone()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_guard_rule_reaches_the_blocks_and_a_rule_without_it_keeps_its_hash() {
    let server = mock(steady(STEP_MS, 1.0)).await;
    let dir = tempfile::tempdir().unwrap();
    let arm = Arm { label: "base", server: &server, boot: Some("one") };
    let at = |name: &str| {
        let sub = dir.path().join(name);
        std::fs::create_dir_all(&sub).unwrap();
        sub
    };
    // The rule `verdict_profile` writes (a 5 % margin and the defaults), as sonde-llm hashed it before `guard` existed.
    let plain = measured(&block(&at("plain"), &verdict_profile(48, json!({})), &arm, 0).await);
    let before = "sha256:fd00397859dbae19aecb86b2c30a13d25315189c905feb5749c0391ddf7870d4";
    assert_eq!(plain["key"]["verdict_sha256"], before, "{plain:#}");
    assert!(plain["verdict"].get("guard").is_none(), "{plain:#}");
    // `guard` alone: the guard's 4 % margin is copied into the block; a margin written beside it wins.
    let mut p = verdict_profile(48, json!({"guard": true}));
    p["bench"]["verdict"].as_object_mut().unwrap().remove("margin");
    let guard = measured(&block(&at("guard"), &p, &arm, 0).await);
    assert_eq!((&guard["verdict"]["guard"], &guard["verdict"]["margin"]), (&json!(true), &json!(0.04)));
    let explicit =
        measured(&block(&at("explicit"), &verdict_profile(48, json!({"guard": true, "margin": 0.02})), &arm, 0).await);
    assert_eq!(explicit["verdict"]["margin"], json!(0.02));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn verdict_guard_reads_flatness_blocks_as_a_guard_and_says_so() {
    // Both arms on one boot at one speed under a 1 % flatness rule; then tokens per step swing between the arms block
    // by block, as a greedy decode that forks on near-ties makes them.
    let (base, cand) = (
        mock(Load { tokens_per_frame: 2, ..steady(STEP_MS, 1.0) }).await,
        mock(Load { tokens_per_frame: 2, ..steady(STEP_MS, 1.0) }).await,
    );
    let dir = tempfile::tempdir().unwrap();
    let p = verdict_profile(64, json!({"margin": 0.01}));
    let (b, c) = (
        Arm { label: "base", server: &base, boot: Some("switch") },
        Arm { label: "candidate", server: &cand, boot: Some("switch") },
    );
    let paths = pairs(dir.path(), &p, &b, &c, 0, 3).await;
    for (k, f) in [1.10, 0.85, 1.05].iter().enumerate() {
        let path = dir.path().join(format!("candidate-{k}.json"));
        let mut receipt: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let tps = &mut receipt["measure"]["shapes"][0]["summary"]["tokens_per_step"];
        *tps = json!(tps.as_f64().unwrap() * f);
        std::fs::write(&path, receipt.to_string()).unwrap();
    }
    // The flatness rule needs those tokens per step decided: never a PASS.
    let r = verdict(&paths, &[]).await;
    assert!(r.code != 0 && !r.out.contains("rule: regression guard"), "{r}");
    let (md, js) = (dir.path().join("verdict.md"), dir.path().join("verdict.json"));
    let r =
        verdict(&paths, &["--guard", "--markdown-out", md.to_str().unwrap(), "--json-out", js.to_str().unwrap()]).await;
    assert_eq!(r.code, 0, "{r}");
    let rule = "rule: regression guard, margin 4.00 % (read with --guard; the blocks' rule: flat within 1.00 %)";
    assert!(r.out.contains(&format!("\n{rule}\n")), "{r}");
    assert!(r.out.contains("note: decode@c2: tokens per step undecided ("), "{r}");
    assert!(std::fs::read_to_string(&md).unwrap().contains(rule));
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&js).unwrap()).unwrap();
    assert_eq!(saved["guard"], json!({"margin": 0.04, "source": "--guard", "blocks_margin": 0.01}));
    assert_eq!((saved["shapes"][0]["margin"].as_f64(), saved["outcome"].as_str()), (Some(0.04), Some("pass")));
}

/// Rewrite one receipt's `measure` block in place.
fn rewrite_measure(path: &str, f: impl FnOnce(&mut Value)) {
    let mut receipt: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    f(&mut receipt["measure"]);
    std::fs::write(path, receipt.to_string()).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_shape_measured_is_never_a_pass() {
    let (_dir, paths, _, _base, _cand) = same_boot(1.0).await;
    for path in &paths {
        rewrite_measure(path, |m| m["shapes"] = json!([]));
    }
    let r = verdict(&paths, &[]).await;
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("no shapes") || r.err.contains("measured no shapes"), "{r}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_retimed_copy_of_a_block_is_still_the_same_measurement() {
    let (dir, paths, _, _base, _cand) = same_boot(1.0).await;
    let mut base = Vec::new();
    for path in paths {
        let receipt: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        if receipt["measure"]["arm"] == json!("base") {
            base.push(path);
        }
    }
    assert_eq!(base.len(), 2);
    // A copy relabelled as the candidate arm, with both the block and every pass moved later so the intervals no
    // longer overlap: the measured statistics are the base's, bit for bit.
    let mut copies = Vec::new();
    for (k, path) in base.iter().enumerate() {
        let receipt: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let mut v = receipt;
        v["measure"]["arm"] = json!("candidate");
        let shift = 10_000.0 * (k as f64 + 1.0);
        let move_field = |v: &mut Value| {
            let t = v.as_f64().expect("a timestamp");
            *v = json!(t + shift);
        };
        move_field(&mut v["measure"]["started_unix_s"]);
        move_field(&mut v["measure"]["ended_unix_s"]);
        for shape in v["measure"]["shapes"].as_array_mut().unwrap() {
            for pass in shape["passes"].as_array_mut().unwrap() {
                move_field(&mut pass["started_unix_s"]);
                move_field(&mut pass["ended_unix_s"]);
            }
        }
        let out = dir.path().join(format!("copy-{k}.json"));
        std::fs::write(&out, v.to_string()).unwrap();
        copies.push(out.to_str().unwrap().to_string());
    }
    let mut inputs = base;
    inputs.extend(copies);
    let r = verdict(&inputs, &[]).await;
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("same measurement"), "{r}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_void_cell_is_dropped_and_a_candidate_heavy_one_refuses_a_pass() {
    // Four flat pairs; the shape's block 0 is marked void in one arm, then both.
    let (base, cand) = (mock(steady(STEP_MS, 1.0)).await, mock(steady(STEP_MS, 1.01)).await);
    let dir = tempfile::tempdir().unwrap();
    let p = verdict_profile(64, json!({}));
    let (b, c) = (
        Arm { label: "base", server: &base, boot: Some("switch") },
        Arm { label: "candidate", server: &cand, boot: Some("switch") },
    );
    let paths = pairs(dir.path(), &p, &b, &c, 0, 4).await;
    let mark_void = |arm: &str, why: &str| {
        let path = dir.path().join(format!("{arm}-0.json"));
        rewrite_measure(path.to_str().unwrap(), |m| {
            m["shapes"][0]["void"] = json!(why);
        });
    };
    // A candidate-only void is dropped (three live pairs, still flat), and its excess refuses the PASS.
    mark_void("candidate", "after a retry the better attempt still shows bunched_frames");
    let js = dir.path().join("void.json");
    let r = verdict(&paths, &["--json-out", js.to_str().unwrap()]).await;
    assert_eq!(r.code, 1, "{r}");
    assert!(r.out.contains("dropped: decode@c2 block 0 (candidate void)"), "{r}");
    assert!(r.out.contains("the candidate voided 1 pair(s), the base 0"), "{r}");
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&js).unwrap()).unwrap();
    assert_eq!(saved["shapes"][0]["void"]["candidate"], json!([0]));
    assert_eq!(saved["shapes"][0]["void"]["base"], json!([]));
    // The same pair void in both arms: equal counts, no refusal, and the comparison passes on the other three.
    mark_void("base", "after a retry the better attempt still shows bunched_frames");
    let r = verdict(&paths, &[]).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("dropped: decode@c2 block 0 (base, candidate void)"), "{r}");
    assert!(!r.out.contains("the candidate voided"), "{r}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_candidate_partial_is_a_void_and_never_supports_a_pass() {
    // Four flat pairs; the candidate's block 0 stops after one of its two timed passes (its request 4, the second
    // pass's first, refused with HTTP 400): a partial void, its pair dropped, and its excess refuses the PASS.
    let base = mock(steady(STEP_MS, 1.0)).await;
    let cand = mock(Load { refuse_requests: vec![4], ..steady(STEP_MS, 1.01) }).await;
    let dir = tempfile::tempdir().unwrap();
    let p = verdict_profile(64, json!({}));
    let (b, c) = (
        Arm { label: "base", server: &base, boot: Some("switch") },
        Arm { label: "candidate", server: &cand, boot: Some("switch") },
    );
    let paths = pairs(dir.path(), &p, &b, &c, 0, 4).await;
    let partial = &measured(dir.path().join("candidate-0.json").to_str().unwrap())["shapes"][0];
    assert_eq!((&partial["void_kind"], &partial["summary"]["passes"]), (&json!("partial"), &json!(1)), "{partial}");
    let js = dir.path().join("partial.json");
    let r = verdict(&paths, &["--json-out", js.to_str().unwrap()]).await;
    assert_eq!(r.code, 1, "{r}");
    assert!(r.out.contains("dropped: decode@c2 block 0 (candidate void)"), "{r}");
    assert!(r.out.contains("the candidate voided 1 pair(s), the base 0"), "{r}");
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&js).unwrap()).unwrap();
    assert_eq!(saved["shapes"][0]["void"], json!({"base": [], "candidate": [0]}));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_base_only_void_cannot_hide_the_candidates_regression() {
    // Four flat pairs; the candidate's fourth block is 30 % slower, and only the base's fourth cell is void.
    let (base, cand) = (
        mock(Load { tokens_per_frame: 2, ..steady(STEP_MS, 1.0) }).await,
        mock(Load { tokens_per_frame: 2, ..steady(STEP_MS, 1.0) }).await,
    );
    let dir = tempfile::tempdir().unwrap();
    let p = verdict_profile(64, json!({}));
    let (b, c) = (
        Arm { label: "base", server: &base, boot: Some("switch") },
        Arm { label: "candidate", server: &cand, boot: Some("switch") },
    );
    let paths = pairs(dir.path(), &p, &b, &c, 0, 4).await;
    rewrite_measure(dir.path().join("candidate-3.json").to_str().unwrap(), |m| {
        let s = &mut m["shapes"][0]["summary"];
        let slow = s["step_ms_ex_stalls"].as_f64().unwrap() * 1.30;
        s["step_ms"] = json!(slow);
        s["step_ms_ex_stalls"] = json!(slow);
    });
    rewrite_measure(dir.path().join("base-3.json").to_str().unwrap(), |m| {
        m["shapes"][0]["void"] = json!("bunched_frames");
    });
    let r = verdict(&paths, &[]).await;
    // The three live pairs are flat; the dropped pair's slower numbers still refuse a PASS.
    assert_eq!(r.code, 1, "{r}");
    assert!(r.out.contains("dropped: decode@c2 block 3 (base void)"), "{r}");
    assert!(r.out.contains("dropped as void"), "{r}");
    assert!(!r.out.contains("outcome: PASS"), "{r}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_equal_count_both_void_cannot_hide_the_candidates_stalls() {
    // Four flat pairs; the candidate's first cell carries 20 stalls, and both arms' first cells are void.
    let (base, cand) = (
        mock(Load { tokens_per_frame: 2, ..steady(STEP_MS, 1.0) }).await,
        mock(Load { tokens_per_frame: 2, ..steady(STEP_MS, 1.0) }).await,
    );
    let dir = tempfile::tempdir().unwrap();
    let p = verdict_profile(64, json!({}));
    let (b, c) = (
        Arm { label: "base", server: &base, boot: Some("switch") },
        Arm { label: "candidate", server: &cand, boot: Some("switch") },
    );
    let paths = pairs(dir.path(), &p, &b, &c, 0, 4).await;
    rewrite_measure(dir.path().join("candidate-0.json").to_str().unwrap(), |m| {
        m["shapes"][0]["summary"]["stalls"] = json!(20);
    });
    for arm in ["base", "candidate"] {
        rewrite_measure(dir.path().join(format!("{arm}-0.json")).to_str().unwrap(), |m| {
            m["shapes"][0]["void"] = json!("bunched_frames");
        });
    }
    let r = verdict(&paths, &[]).await;
    // The counts tie, but the 20 stalls in the dropped cell still refuse a PASS.
    assert_eq!(r.code, 1, "{r}");
    assert!(r.out.contains("stalled 20") && r.out.contains("dropped as void"), "{r}");
    assert!(!r.out.contains("outcome: PASS"), "{r}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn receipt_notes_are_carried_into_the_verdict() {
    let (_dir, paths, _, _base, _cand) = same_boot(1.0).await;
    for path in &paths {
        let mut receipt: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        receipt["notes"] = json!(["decode@c2: short steady window: the window measured little of the shape's load"]);
        std::fs::write(path, receipt.to_string()).unwrap();
    }
    let r = verdict(&paths, &[]).await;
    assert!(r.out.contains("short steady window") && r.out.contains("measured little"), "{r}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cell_whose_timed_pass_missed_its_prefix_in_either_arm_is_dropped_not_decided() {
    // Block 0's first timed pass reads one prompt cold in both attempts, on one arm: its extra prefill made a slower
    // candidate read as faster. Prompts past a cache page, so a whole miss is one.
    let mut p = verdict_profile(64, json!({}));
    p["bench"]["shapes"][0]["context_tokens"] = json!(400);
    for missing in ["base", "candidate"] {
        let load = |arm: &str| Load {
            miss_requests: if arm == missing { vec![2, 6] } else { vec![] },
            ..steady(STEP_MS, 1.0)
        };
        let (base, cand) = (mock(load("base")).await, mock(load("candidate")).await);
        let dir = tempfile::tempdir().unwrap();
        let (b, c) = (
            Arm { label: "base", server: &base, boot: Some("switch") },
            Arm { label: "candidate", server: &cand, boot: Some("switch") },
        );
        let paths = pairs(dir.path(), &p, &b, &c, 0, 3).await;
        let m = measured(dir.path().join(format!("{missing}-0.json")).to_str().unwrap());
        assert_eq!(m["shapes"][0]["prefix"]["missed"], json!(1), "{m:#}");
        assert!(m["shapes"][0]["void"].as_str().is_some_and(|w| w.contains("prefix_miss")), "{m:#}");
        // Two live pairs, short of the first look: no decision rests on the missed cell.
        let r = verdict(&paths, &[]).await;
        assert_eq!(r.code, 3, "{r}");
        assert!(r.out.contains(&format!("dropped: decode@c2 block 0 ({missing} void)")), "{r}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prefix_caching_off_decides_against_the_same_regime_only() {
    // Every timed request reads no cached prefix: `cache_off`, neither retried nor void, and a warning.
    let mut p = verdict_profile(64, json!({}));
    p["bench"]["shapes"][0]["context_tokens"] = json!(400);
    let off = |speed| {
        start(Mode { faults: vec!["no_prefix_cache"], load: Some(steady(STEP_MS, speed)), ..Default::default() })
    };
    let (base, cand, cached) = (off(1.0).await, off(1.01).await, mock(steady(STEP_MS, 1.0)).await);
    let arm = |label, server| Arm { label, server, boot: Some("switch") };
    let dir = tempfile::tempdir().unwrap();
    let paths = pairs(dir.path(), &p, &arm("base", &base), &arm("candidate", &cand), 0, 3).await;
    let m = measured(&paths[0]);
    assert_eq!(
        (m["shapes"][0]["prefix"]["cache_off"].as_bool(), m["shapes"][0]["retried"].as_bool()),
        (Some(true), None)
    );
    assert!(m["shapes"][0]["void"].is_null(), "{m:#}");
    let r = verdict(&paths, &[]).await;
    assert_eq!((r.code, decision(&r, "decode@c2").as_str()), (0, "flat"), "{r}");
    let warning = "warning: decode@c2: prefix cache off or every prompt evicted: timed passes include prefill (base \
                   block(s) 0, 1, 2 and candidate block(s) 0, 1, 2)";
    assert!(r.out.contains(warning), "{r}");
    // Against a base that read its prefixes: the shape decides neither way.
    let dir = tempfile::tempdir().unwrap();
    let paths = pairs(dir.path(), &p, &arm("base", &cached), &arm("candidate", &cand), 0, 3).await;
    let r = verdict(&paths, &[]).await;
    assert_eq!(r.code, 1, "{r}");
    assert!(
        r.out.contains("outcome: VOID") && r.out.contains("decode@c2: prefix_regime_mismatch in block(s) 0, 1, 2"),
        "{r}"
    );
    // A candidate that reads half of every prefix is missing, not off: never in the base's regime, never a PASS.
    let partial = start(Mode { faults: vec!["cache_partial"], load: Some(steady(STEP_MS, 1.0)), ..Default::default() });
    let partial = partial.await;
    p["bench"]["shapes"][0]["context_tokens"] = json!(800);
    let dir = tempfile::tempdir().unwrap();
    let paths = pairs(dir.path(), &p, &arm("base", &base), &arm("candidate", &partial), 0, 3).await;
    let m = measured(dir.path().join("candidate-0.json").to_str().unwrap());
    assert_eq!(m["shapes"][0]["prefix"]["cache_off"].as_bool(), None, "{m:#}");
    assert!(m["shapes"][0]["void"].as_str().is_some_and(|w| w.contains("prefix_miss")), "{m:#}");
    let r = verdict(&paths, &[]).await;
    assert!(r.code != 0 && !r.out.contains("outcome: PASS"), "{r}");
    // Prompts near one cache page, some over it and some under: every one cold, so the regime, not a void.
    p["bench"]["shapes"][0]["context_tokens"] = json!(214);
    let dir = tempfile::tempdir().unwrap();
    let paths = pairs(dir.path(), &p, &arm("base", &base), &arm("candidate", &cand), 0, 3).await;
    for k in 0..3 {
        for a in ["base", "candidate"] {
            let m = measured(dir.path().join(format!("{a}-{k}.json")).to_str().unwrap());
            assert_eq!(m["shapes"][0]["prefix"]["cache_off"].as_bool(), Some(true), "{m:#}");
        }
    }
    let r = verdict(&paths, &[]).await;
    assert_eq!((r.code, decision(&r, "decode@c2").as_str()), (0, "flat"), "{r}");
}

/// `verdict` inside `dir` on its three pairs of blocks by file name, so the output names no temporary path.
fn verdict_at(dir: &Path, extra: &[&str]) -> Run {
    let files = (0..3).flat_map(|k| ["base", "candidate"].map(|arm| format!("{arm}-b{k}.json")));
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_sonde-llm"));
    let out = cmd.current_dir(dir).arg("verdict").args(files).args(extra).output().unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    Run { code: out.status.code().unwrap_or(-1), out: text(&out.stdout), err: text(&out.stderr) }
}

fn legacy_blocks() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bench/legacy-verdict")
}

#[test]
fn a_legacy_block_without_an_eviction_note_reads_byte_for_byte_as_before() {
    // Blocks measured before `prefix` was recorded, one with another note; `expected.*` is what the build before it
    // printed for them.
    let dir = legacy_blocks();
    let out = tempfile::tempdir().unwrap();
    let js = out.path().join("verdict.json");
    let r = verdict_at(&dir, &["--json-out", js.to_str().unwrap()]);
    assert_eq!(r.code, 0, "{r}");
    assert_eq!(r.out, std::fs::read_to_string(dir.join("expected.txt")).unwrap(), "{r}");
    assert_eq!(std::fs::read(js).unwrap(), std::fs::read(dir.join("expected.json")).unwrap());
}

#[test]
fn a_legacy_eviction_note_voids_its_cell_beside_new_blocks_and_unreported_cache_only_warns() {
    let dir = tempfile::tempdir().unwrap();
    for f in std::fs::read_dir(legacy_blocks()).unwrap().map(|e| e.unwrap().path()) {
        std::fs::copy(&f, dir.path().join(f.file_name().unwrap())).unwrap();
    }
    // New candidate blocks beside legacy base blocks; block 2's server reported no cached tokens: a warning only.
    for k in 0..3 {
        edit_block(dir.path(), &format!("candidate-b{k}.json"), |v| {
            let unreported = if k == 2 { 4 } else { 0 };
            v["measure"]["shapes"][0]["prefix"] = json!({"timed": 4, "missed": 0, "unreported": unreported});
        });
    }
    let r = verdict_at(dir.path(), &[]);
    assert_eq!(r.code, 0, "{r}");
    assert!(
        r.out.contains("warning: decode@c2: cache service unverified: timed requests of candidate block(s) 2"),
        "{r}"
    );
    // The eviction note an older `measure` wrote voids a legacy cell; a block with `prefix` is read from that.
    let note = json!(["decode@c2: 1 of 4 timed request(s) left over 10 % of the prompt and more than 256 tokens (a \
                      cache page) uncached: their prompts were evicted after the prefill, so their TTFT includes one"]);
    edit_block(dir.path(), "base-b0.json", |v| v["notes"] = note.clone());
    edit_block(dir.path(), "candidate-b1.json", |v| v["notes"] = note.clone());
    let before = std::fs::read(dir.path().join("base-b0.json")).unwrap();
    let r = verdict_at(dir.path(), &[]);
    assert_eq!(r.code, 3, "{r}");
    assert!(r.out.contains("dropped: decode@c2 block 0 (base void)") && !r.out.contains("block 1 ("), "{r}");
    assert_eq!(std::fs::read(dir.path().join("base-b0.json")).unwrap(), before, "the block is never rewritten");
}

#[test]
fn a_legacy_note_that_every_request_missed_voids_too() {
    // An old note cannot tell a server that cached nothing from one that served part of every prefix: it voids.
    let dir = tempfile::tempdir().unwrap();
    for f in std::fs::read_dir(legacy_blocks()).unwrap().map(|e| e.unwrap().path()) {
        std::fs::copy(&f, dir.path().join(f.file_name().unwrap())).unwrap();
    }
    let note = json!(["decode@c2: 4 of 4 timed request(s) left over 10 % of the prompt and more than 256 tokens (a \
                      cache page) uncached: their prompts were evicted after the prefill, so their TTFT includes one"]);
    edit_block(dir.path(), "base-b0.json", |v| v["notes"] = note.clone());
    let r = verdict_at(dir.path(), &[]);
    assert!(r.code != 0 && r.out.contains("dropped: decode@c2 block 0 (base void)"), "{r}");
    // Every block: no cell is evidence, so nothing is decided.
    for name in (0..3).flat_map(|k| ["base", "candidate"].map(|arm| format!("{arm}-b{k}.json"))) {
        edit_block(dir.path(), &name, |v| v["notes"] = note.clone());
    }
    let r = verdict_at(dir.path(), &[]);
    assert!(r.code != 0 && !r.out.contains("outcome: PASS"), "{r}");
}

/// Copies `paths` into `<dir>/run-a/<arm>-b<N>.json`, setting every block's run id when given.
fn as_run(dir: &Path, paths: &[String], run: Option<&str>) -> PathBuf {
    let out = dir.join("run-a");
    std::fs::create_dir_all(&out).unwrap();
    for path in paths {
        let stem = Path::new(path).file_stem().unwrap().to_str().unwrap();
        let (arm, k) = stem.rsplit_once('-').unwrap();
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        if let Some(run) = run {
            v["measure"]["run"] = json!(run);
        }
        std::fs::write(out.join(format!("{arm}-b{k}.json")), serde_json::to_string_pretty(&v).unwrap()).unwrap();
    }
    out
}

fn edit_block(dir: &Path, name: &str, edit: impl FnOnce(&mut Value)) {
    let path = dir.join(name);
    let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    edit(&mut v);
    std::fs::write(&path, serde_json::to_string_pretty(&v).unwrap()).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_directory_selects_blocks_by_arm_and_refuses_two_runs_or_two_builds() {
    let (dir, paths, _p, _base, _cand) = same_boot(1.01).await;
    let run = as_run(dir.path(), &paths, Some("r1"));
    let at = run.to_str().unwrap();
    // The run directory gives the file list's outcome, with the same decision.
    let from_files = verdict(&paths, &[]).await;
    let r = verdict(&[], &["--run-dir", at]).await;
    assert_eq!((r.code, decision(&r, "decode@c2")), (3, "pending".to_string()), "{r}");
    assert_eq!(from_files.code, 3, "{from_files}");

    // One block of another run.
    edit_block(&run, "candidate-b1.json", |v| v["measure"]["run"] = json!("r2"));
    let r = verdict(&[], &["--run-dir", at]).await;
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("the run differs") && r.err.contains("r2") && r.err.contains("r1"), "{r}");

    // One block of another tool build.
    as_run(dir.path(), &paths, Some("r1"));
    edit_block(&run, "candidate-b1.json", |v| v["tool_build"] = json!("another-build"));
    let r = verdict(&[], &["--run-dir", at]).await;
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("tool_build differs"), "{r}");

    // Older blocks without a build still read, with the builds warned as unknown.
    as_run(dir.path(), &paths, Some("r1"));
    for name in ["base-b0.json", "base-b1.json", "candidate-b0.json", "candidate-b1.json"] {
        edit_block(&run, name, |v| {
            v.as_object_mut().unwrap().remove("tool_build");
        });
    }
    let r = verdict(&[], &["--run-dir", at]).await;
    assert_eq!(r.code, 3, "{r}");
    assert!(r.out.contains("warning: the tool build is unknown"), "{r}");

    // An arm label that could not name a file.
    let r = verdict(&[], &["--run-dir", at, "--base", "b d"]).await;
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("must be letters"), "{r}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_field_less_first_block_does_not_mask_two_runs_or_two_builds() {
    let (dir, paths, _p, _base, _cand) = same_boot(1.0).await;
    // The 3c45a4 shape: base-b0 records no run; two later blocks do, and disagree.
    let run = as_run(dir.path(), &paths, None);
    edit_block(&run, "base-b1.json", |v| v["measure"]["run"] = json!("r1"));
    edit_block(&run, "candidate-b0.json", |v| v["measure"]["run"] = json!("r2"));
    edit_block(&run, "candidate-b1.json", |v| v["measure"]["run"] = json!("r1"));
    let r = verdict(&[], &["--run-dir", run.to_str().unwrap()]).await;
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("the run differs") && r.err.contains("r1") && r.err.contains("r2"), "{r}");

    // A block older than tool_build came first; two later blocks carry two different builds.
    let run = as_run(dir.path(), &paths, Some("r1"));
    edit_block(&run, "base-b0.json", |v| {
        v.as_object_mut().unwrap().remove("tool_build");
    });
    edit_block(&run, "base-b1.json", |v| v["tool_build"] = json!("build-a"));
    edit_block(&run, "candidate-b0.json", |v| v["tool_build"] = json!("build-b"));
    let r = verdict(&[], &["--run-dir", run.to_str().unwrap()]).await;
    assert_eq!(r.code, 2, "{r}");
    assert!(r.err.contains("tool_build differs") && r.err.contains("build-a") && r.err.contains("build-b"), "{r}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn equal_dirty_builds_note_that_equality_is_not_proven() {
    let (dir, paths, _p, _base, _cand) = same_boot(1.01).await;
    let run = as_run(dir.path(), &paths, Some("r1"));
    let names = ["base-b0.json", "base-b1.json", "candidate-b0.json", "candidate-b1.json"];
    for name in names {
        edit_block(&run, name, |v| v["tool_build"] = json!("abc1234-dirty"));
    }
    let r = verdict(&[], &["--run-dir", run.to_str().unwrap()]).await;
    assert_eq!(r.code, 3, "{r}");
    assert!(r.out.contains("warning: tool build \"abc1234-dirty\" is not a committed revision"), "{r}");
    // The same blocks at one clean build: no such warning.
    for name in names {
        edit_block(&run, name, |v| v["tool_build"] = json!("abc1234"));
    }
    let r = verdict(&[], &["--run-dir", run.to_str().unwrap()]).await;
    assert!(!r.out.contains("not a committed revision"), "{r}");
}

/// A KL record whose positions compare cleanly; the image digest is the image the report says was scored.
fn kl_record(image: Option<&str>) -> sonde_llm::kl::Record {
    use sonde_llm::kl::{Alt, Item, PROMPT_LOGPROBS, Position, SCHEMA};
    let position = |id: u64, text: &str| Position {
        id: Some(id),
        text: Some(text.into()),
        logprob: Some(-0.1),
        top: vec![Alt { id: Some(id), text: Some(text.into()), logprob: 0.0 }],
    };
    sonde_llm::kl::Record {
        schema: SCHEMA.into(),
        image_digest: image.map(str::to_string),
        method: PROMPT_LOGPROBS.into(),
        corpus_sha256: "sha256:00".into(),
        top_logprobs: 5,
        items: vec![Item {
            id: "a".into(),
            category: "code".into(),
            positions: vec![position(1, "x"), position(2, "y")],
        }],
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn verdict_reads_a_kl_report_and_binds_a_kernel_pass_to_it() {
    let (base, cand) = (mock(steady(STEP_MS, 1.0)).await, mock(steady(STEP_MS, 1.0)).await);
    let dir = tempfile::tempdir().unwrap();
    let p = verdict_profile(64, json!({}));
    let (b, c) = (
        Arm { label: "base", server: &base, boot: Some("switch") },
        Arm { label: "candidate", server: &cand, boot: Some("switch") },
    );
    let paths = kernel_pairs(dir.path(), &p, &b, &c, 0, 3).await;
    // Without a report a kernel PASS is withheld, with the speed answer still printed.
    let r = verdict(&paths, &[]).await;
    assert_eq!(r.code, 1, "{r}");
    assert!(r.out.contains("class kernel needs a judged KL report"), "{r}");
    assert!(r.out.contains("speed: PASS"), "{r}");
    // A judged report of the candidate's image: PASS, speed apart, the report's image and thresholds in JSON.
    let thresholds = sonde_llm::kl::Thresholds { max_kl: Some(0.05), min_top1: Some(0.90), ..Default::default() };
    let report = sonde_llm::kl::compare(&kl_record(None), &kl_record(Some("sha256:b")), thresholds).unwrap();
    assert_eq!(report.status, sonde_llm::schema::Status::Pass);
    let kl = dir.path().join("kl.json");
    std::fs::write(&kl, serde_json::to_string(&report).unwrap()).unwrap();
    let js = dir.path().join("verdict.json");
    let r = verdict(&paths, &["--kl-report", kl.to_str().unwrap(), "--json-out", js.to_str().unwrap()]).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("class kernel") && r.out.contains("speed: PASS"), "{r}");
    assert!(r.out.contains(&format!("fidelity: {}: PASS", kl.to_str().unwrap())), "{r}");
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&js).unwrap()).unwrap();
    assert_eq!((saved["speed"].as_str(), saved["fidelity"]["status"].as_str()), (Some("pass"), Some("PASS")));
    assert_eq!(saved["fidelity"]["thresholds"]["max_kl"], json!(0.05));
    assert_eq!(saved["fidelity"]["candidate_image_digest"], json!("sha256:b"));
    // A report of another image withholds the PASS; the speed answer stays.
    let other = dir.path().join("other.json");
    let wrong = sonde_llm::kl::compare(&kl_record(None), &kl_record(Some("sha256:c")), thresholds).unwrap();
    std::fs::write(&other, serde_json::to_string(&wrong).unwrap()).unwrap();
    let r = verdict(&paths, &["--kl-report", other.to_str().unwrap()]).await;
    assert_eq!(r.code, 1, "{r}");
    assert!(r.out.contains("scored image sha256:c, but a paired candidate block ran sha256:b"), "{r}");
    assert!(r.out.contains("speed: PASS"), "{r}");
    // One paired candidate block without a digest cannot bind the report to everything that was measured.
    rewrite_measure(dir.path().join("candidate-1.json").to_str().unwrap(), |m| {
        m["key"]["image_digest"] = Value::Null;
    });
    let r = verdict(&paths, &["--kl-report", kl.to_str().unwrap()]).await;
    assert_eq!(r.code, 1, "{r}");
    assert!(r.out.contains("paired candidate block") && r.out.contains("name no image digest"), "{r}");
    assert!(r.out.contains("speed: PASS"), "{r}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn inboot_verdict_decides_two_pairs_and_metric_step_ms_ignores_acceptance_variance() {
    let (base, cand) = (mock(steady(STEP_MS, 1.0)).await, mock(steady(STEP_MS, 1.0)).await);
    let dir = tempfile::tempdir().unwrap();
    let p = verdict_profile(64, json!({}));
    let (b, c) = (
        Arm { label: "base", server: &base, boot: Some("inboot-shared") },
        Arm { label: "candidate", server: &cand, boot: Some("inboot-shared") },
    );
    let paths = pairs(dir.path(), &p, &b, &c, 0, 2).await;
    // Stamp inboot: true and give candidate a clean ~2% step-time win (and noisy acceptance) + telemetry.step_ms.
    for (k, step_b, step_c, tps_c) in [(0usize, 10.00, 9.80, 1.80), (1, 10.01, 9.81, 2.30)] {
        let bp = &paths[2 * k];
        let cp = &paths[2 * k + 1];
        let (base_file, cand_file) = if bp.contains("base-") { (bp, cp) } else { (cp, bp) };
        rewrite_measure(base_file, |m| {
            m["inboot"] = json!(true);
            m["telemetry"] = json!({"step_ms": step_b, "step_metric": "vllm:engine_step_duration_seconds"});
            m["shapes"][0]["summary"]["step_ms"] = json!(step_b);
            m["shapes"][0]["summary"]["step_ms_ex_stalls"] = json!(step_b);
            m["shapes"][0]["summary"]["tokens_per_step"] = json!(2.0);
            m["shapes"][0]["summary"]["decode_tok_s"] = json!(2000.0 / step_b);
        });
        rewrite_measure(cand_file, |m| {
            m["inboot"] = json!(true);
            m["telemetry"] = json!({"step_ms": step_c, "step_metric": "vllm:engine_step_duration_seconds"});
            m["shapes"][0]["summary"]["step_ms"] = json!(step_c);
            m["shapes"][0]["summary"]["step_ms_ex_stalls"] = json!(step_c);
            m["shapes"][0]["summary"]["tokens_per_step"] = json!(tps_c);
            m["shapes"][0]["summary"]["decode_tok_s"] = json!(tps_c * 1000.0 / step_c);
        });
    }
    // Auto-detected in-boot + --metric step-ms: decides PASS (gain) in 2 pairs despite noisy tokens_per_step.
    let js = dir.path().join("verdict-step.json");
    let r = verdict(&paths, &["--metric", "step-ms", "--json-out", js.to_str().unwrap()]).await;
    assert_eq!(r.code, 0, "{r}");
    assert!(r.out.contains("in-boot mode") && r.out.contains("metric step-ms"), "{r}");
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&js).unwrap()).unwrap();
    assert_eq!(saved["inboot"], json!(true));
    assert_eq!(saved["metric"], json!("step-ms"));
    assert_eq!(saved["shapes"][0]["decision"]["decision"], json!("gain"));
    assert_eq!(saved["shapes"][0]["decision"]["pairs"], json!(2));

    // --metric engine-step-ms reads block.telemetry.step_ms directly.
    let js2 = dir.path().join("verdict-engine.json");
    let r2 = verdict(&paths, &["--inboot", "--metric", "engine-step-ms", "--json-out", js2.to_str().unwrap()]).await;
    assert_eq!(r2.code, 0, "{r2}");
    let saved2: Value = serde_json::from_str(&std::fs::read_to_string(&js2).unwrap()).unwrap();
    assert_eq!(saved2["shapes"][0]["statistic"], json!("engine_step_ms"));
    assert_eq!(saved2["shapes"][0]["decision"]["decision"], json!("gain"));

    // --inboot refuses blocks from different boots.
    let cand_file = if paths[0].contains("candidate-") { &paths[0] } else { &paths[1] };
    rewrite_measure(cand_file, |m| {
        m["boot"]["id"] = json!("other-boot");
    });
    let r3 = verdict(&paths, &["--inboot", "--metric", "step-ms"]).await;
    assert_eq!(r3.code, 2, "{r3}");
}
