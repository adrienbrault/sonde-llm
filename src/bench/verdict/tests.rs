use super::render::*;
use super::*;
use crate::bench::receipt::{BlockTelemetry, Boot, Comparability, FLAG_SHORT_OVERLAP, PassRecord, PassStats};
use crate::schema::{BootFloor, ShapeConfig};

const SEED: &str = "s";
const SHAPES: [(&str, u32); 2] = [("decode@c1", 1), ("decode@c4", 4)];

/// A measured block: every shape at its step time (ms), two tokens per step, no stalls, one GPU on its power cap.
fn block(arm: &str, k: usize, started: f64, cfg: &VerdictConfig, steps: [f64; 2]) -> Block {
    let shapes = SHAPES
        .iter()
        .zip(steps)
        .map(|(&(id, c), step)| {
            let decode = 2000.0 / step;
            let stats = PassStats {
                window_s: 4.0,
                gaps: 400 * c,
                step_ms: step,
                step_ms_p50: step,
                stalls: 0,
                step_ms_ex_stalls: step,
                clocks: 1,
                missing_frames: 0.0,
                double_gaps: 0.0,
                lone_gaps: Some(if c == 1 { 400 } else { 0 }),
                bunched: 0.0,
                tokens_per_step: 2.0,
                tokens_per_step_exact: true,
                decode_tok_s_p50: decode,
                decode_in_window: true,
                decode_aggregate_tok_s: Some(decode * f64::from(c)),
                tail_share: 0.05,
                ttft_s_p50: 0.05,
                gen_tokens: 800 * u64::from(c),
                frames: 400 * c,
                stream_steps: 400 * u64::from(c),
            };
            let summary = ShapeSummary {
                passes: 1,
                step_ms: step,
                step_ms_cv: None,
                step_ms_ex_stalls: step,
                stalls: 0,
                missing_frames: 0.0,
                double_gaps: 0.0,
                tokens_per_step: 2.0,
                tokens_per_step_exact: true,
                decode_tok_s: decode,
                decode_tok_s_cv: None,
                decode_in_window: true,
                decode_aggregate_tok_s: Some(decode * f64::from(c)),
                tail_share: 0.05,
                ttft_s_p50: 0.05,
            };
            let shape: ShapeConfig =
                serde_json::from_value(json!({"id": id, "concurrency": c, "context_tokens": 100, "content": "prose"}))
                    .unwrap();
            let pass = PassRecord {
                index: 0,
                started_unix_s: started + 1.0,
                ended_unix_s: started + 5.0,
                stats: Some(stats),
                unmeasured: None,
            };
            MeasuredShape {
                shape,
                context_units: 50,
                prompt_tokens_p50: None,
                prompts_sha256: format!("sha256:{id}/{k}"),
                passes: vec![pass],
                summary: Some(summary),
                unmeasured: None,
                flags: Vec::new(),
                counters: None,
                retried: false,
                void: None,
                void_kind: None,
                prefix: None,
                contention: None,
                profile: None,
            }
        })
        .collect();
    let gpu = GpuState {
        index: 0,
        power_limit_w: Some(575.0),
        power_draw_w: Some(570.0),
        temperature_c: Some(60.0),
        sm_clock_mhz: Some(2500.0),
        mem_clock_mhz: Some(14000.0),
        throttle_reasons: Some("0x0000000000000004".into()),
        driver: Some(DRIVER.into()),
        pstate: Some("P1".into()),
        pcie_gen: Some(5),
        pcie_width: Some(8),
    };
    Block {
        seed: SEED.into(),
        block: k as u32,
        arm: arm.into(),
        run: None,
        class: ChangeClass::Identical,
        key: Comparability {
            model: "m".into(),
            image_digest: None,
            power_limits_w: vec![Some(575.0)],
            shapes_sha256: "sha256:shapes".into(),
            request_sha256: "sha256:request".into(),
            verdict_sha256: sha256_json(cfg),
        },
        verdict: Some(cfg.clone()),
        boot: Some(Boot { id: "boot-1".into(), source: "argument".into() }),
        inboot: false,
        telemetry: None,
        started_unix_s: started,
        ended_unix_s: started + 6.0,
        skip_steps: 16,
        gpu_before: vec![gpu.clone()],
        gpu_after: vec![gpu],
        shapes,
    }
}

const DRIVER: &str = "500.10.01";

/// The card every fixture block ran on.
fn card(uuid: &str, bus: &str) -> GpuInfo {
    GpuInfo { uuid: Some(uuid.into()), pci_bus_id: Some(bus.into()), ..Default::default() }
}

/// Both arms' blocks, pair by pair in the seed's arm order; `None` leaves an arm's block out.
fn arms(cfg: &VerdictConfig, base: &[Option<[f64; 2]>], cand: &[Option<[f64; 2]>]) -> Vec<Input> {
    let mut out = Vec::new();
    let mut t = 1_000.0;
    for k in 0..base.len().max(cand.len()) {
        let mut pair = [("base", base.get(k).copied().flatten()), ("candidate", cand.get(k).copied().flatten())];
        if pair_order(SEED, k) == ArmOrder::CandidateFirst {
            pair.reverse();
        }
        for (label, steps) in pair {
            // The candidate's own small noise, so the pairs' differences spread.
            let wobble = if label == "candidate" { 1.0 + [-0.0002, 0.0003, -0.0001][k % 3] } else { 1.0 };
            if let Some(steps) = steps.map(|s| s.map(|x| x * wobble)) {
                let (name, gpus) = (format!("{label}-{k}.json"), vec![card("GPU-0a", "00000000:01:00.0")]);
                out.push(Input {
                    name,
                    block: block(label, k, t, cfg, steps),
                    gpus,
                    notes: Vec::new(),
                    tool_build: Some("test-build".into()),
                });
                t += 10.0;
            }
        }
    }
    out
}

/// Step times around 10 ms with a little deterministic noise, scaled by `factor`.
fn steps(n: usize, factor: f64) -> Vec<Option<[f64; 2]>> {
    const NOISE: [f64; 6] = [0.0004, -0.0003, 0.0001, -0.0002, 0.0003, -0.0001];
    (0..n)
        .map(|k| {
            let x = 10.0 * factor * (1.0 + NOISE[k % 6]);
            Some([x, x * (1.0 - NOISE[(k + 3) % 6])])
        })
        .collect()
}

fn run(inputs: &[Input]) -> Result<Verdict, String> {
    verdict(inputs, &Options::default())
}

fn by_name<'a>(inputs: &'a mut [Input], name: &str) -> &'a mut Block {
    &mut inputs.iter_mut().find(|i| i.name == name).unwrap_or_else(|| panic!("no block {name}")).block
}

fn summary_mut<'a>(b: &'a mut Block, id: &str) -> &'a mut ShapeSummary {
    b.shapes.iter_mut().find(|m| m.shape.id == id).unwrap().summary.as_mut().unwrap()
}

fn decisions(v: &Verdict) -> Vec<Option<Decision>> {
    v.shapes.iter().map(|s| s.decision.map(|l| l.decision)).collect()
}

#[test]
fn equal_arms_pass_flat_and_speed_changes_decide() {
    let cfg = VerdictConfig::default();
    let v = run(&arms(&cfg, &steps(3, 1.0), &steps(3, 1.0))).unwrap();
    assert_eq!((v.outcome, v.design), (Outcome::Pass, Design::SameBoot), "{}", terminal(&v));
    assert_eq!(decisions(&v), [Some(Decision::Flat); 2]);
    assert!(v.reasons.is_empty() && v.notes.is_empty() && v.arm_gap_s.is_none(), "{}", terminal(&v));
    // Three blocks per arm are too few for the same-arm control, which a PASS says.
    assert_eq!(v.warnings.len(), 1, "{:?}", v.warnings);
    assert!(v.warnings[0].starts_with(
        "no same-arm control: base 3 non-void blocks (decode@c1, decode@c4), candidate 3 non-void blocks \
         (decode@c1, decode@c4) against the 6 non-void blocks per arm"
    ));
    let six = run(&arms(&cfg, &steps(6, 1.0), &steps(6, 1.0))).unwrap();
    assert_eq!((six.outcome, six.controls.len()), (Outcome::Pass, 4), "{}", terminal(&six));
    assert!(six.warnings.is_empty(), "{:?}", six.warnings);
    let s = &v.shapes[1];
    assert_eq!((s.statistic, s.d.len(), s.stalls.candidate), (Statistic::StepMsExStalls, 3, 0));
    assert!(s.lag1.is_some() && s.tokens_per_step == Some(0.0), "{s:?}");
    // 3 % slower steps: a regression and a FAIL; 3 % faster: a gain and a PASS.
    let slow = run(&arms(&cfg, &steps(3, 1.0), &steps(3, 1.03))).unwrap();
    assert_eq!((slow.outcome, decisions(&slow)[0]), (Outcome::Fail, Some(Decision::Regression)));
    assert!(slow.reasons[0].starts_with("decode@c1: regression (-2.9"), "{:?}", slow.reasons);
    let fast = run(&arms(&cfg, &steps(3, 1.0), &steps(3, 1.0 / 1.03))).unwrap();
    assert_eq!((fast.outcome, decisions(&fast)), (Outcome::Pass, vec![Some(Decision::Gain); 2]));
    assert_eq!(fast.outcome.exit_code(), 0);
    assert_eq!((slow.outcome.exit_code(), Outcome::Void.exit_code(), Outcome::More.exit_code()), (1, 1, 3));
}

#[test]
fn fewer_pairs_than_the_first_look_ask_for_more_never_a_pass() {
    let cfg = VerdictConfig::default();
    let v = run(&arms(&cfg, &steps(2, 1.0), &steps(2, 1.0))).unwrap();
    assert_eq!((v.outcome, decisions(&v)), (Outcome::More, vec![None, None]));
    let want: Vec<String> = match pair_order(SEED, 2) {
        ArmOrder::BaseFirst => vec!["base".into(), "candidate".into()],
        ArmOrder::CandidateFirst => vec!["candidate".into(), "base".into()],
    };
    let next = v.next.clone().unwrap();
    assert_eq!((next.block, next.arms), (2, want));
    assert!(v.reasons[0].contains("the first look comes at 3"), "{:?}", v.reasons);
    assert!(terminal(&v).contains("next: block 2: measure "), "{}", terminal(&v));
    // One arm ahead: only the other arm is asked for.
    let v = run(&arms(&cfg, &steps(3, 1.0), &steps(2, 1.0))).unwrap();
    let next = v.next.clone().unwrap();
    assert_eq!((next.block, next.arms), (2, vec!["candidate".to_string()]));
    assert!(v.warnings.iter().any(|w| w.starts_with("base block 2 awaits a partner")), "{:?}", v.warnings);
}

#[test]
fn more_estimates_the_first_look_or_the_pairs_left_at_the_observed_variance() {
    let cfg = VerdictConfig::default();
    // One live pair: the first look at three is a hard fact, not a variance estimate (and never "not decidable").
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    void_cell(&mut x, "base", 0, "decode@c1", "bunched_frames");
    void_cell(&mut x, "base", 1, "decode@c1", "bunched_frames");
    let v = run(&x).unwrap();
    assert_eq!(v.outcome, Outcome::More, "{}", terminal(&v));
    assert_eq!(v.next.as_ref().unwrap().pairs_estimate, Some(2));
    assert!(terminal(&v).contains("pairs: ≈2 more pair(s) to reach the first look at 3 pairs"), "{}", terminal(&v));
    // No live pair at all: three more to the first look.
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    for k in 0..3 {
        void_cell(&mut x, "base", k, "decode@c1", "bunched_frames");
    }
    let v = run(&x).unwrap();
    assert_eq!(v.outcome, Outcome::More, "{}", terminal(&v));
    assert_eq!(v.next.as_ref().unwrap().pairs_estimate, Some(3));
    assert!(terminal(&v).contains("pairs: ≈3 more pair(s) to reach the first look at 3 pairs"), "{}", terminal(&v));
    // Three live pairs undecided at the observed spread: the variance estimate says how many more would decide.
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    candidate_steps(&mut x, "decode@c1", &[1.008, 0.992, 1.0]);
    candidate_steps(&mut x, "decode@c4", &[1.006, 0.994, 1.0]);
    let v = run(&x).unwrap();
    assert_eq!(v.outcome, Outcome::More, "{}", terminal(&v));
    let want = v.shapes.iter().filter_map(|s| s.pairs_to_decide.map(|n| n - 3)).max().unwrap();
    assert!(want > 0, "{:?}", v.shapes);
    assert_eq!(v.next.as_ref().unwrap().pairs_estimate, Some(want), "{:?}", v.next);
    let t = terminal(&v);
    assert!(t.contains(&format!("pairs: ≈{want} more pair(s) to decide at this variance")), "{t}");
    assert!(to_markdown(&v).contains("Pairs to decide: ≈"), "{}", to_markdown(&v));
    assert!(serde_json::to_value(&v).unwrap()["next"]["pairs_estimate"].is_number());
    // One shape a spread no look within the cap tames, beside one a few more pairs would decide: the undecidable
    // shape is named and no single estimate hides it.
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    candidate_steps(&mut x, "decode@c1", &[1.05, 0.95, 1.0]);
    candidate_steps(&mut x, "decode@c4", &[1.008, 0.992, 1.0]);
    let v = run(&x).unwrap();
    assert_eq!(v.outcome, Outcome::More, "{}", terminal(&v));
    assert_eq!(v.shapes[0].pairs_to_decide, None);
    let need = v.shapes[1].pairs_to_decide.unwrap() - 3;
    assert!(need > 0, "{}", terminal(&v));
    assert_eq!(v.next.as_ref().unwrap().pairs_estimate, None);
    let t = terminal(&v);
    assert!(t.contains("pairs: not decidable within the cap of 12 pairs at this variance for decode@c1"), "{t}");
    assert!(t.contains(&format!("≈{need} more pair(s) for the rest")), "{t}");
}

#[test]
fn percent_fields_beside_the_log_ratios() {
    let cfg = VerdictConfig::default();
    let v = run(&arms(&cfg, &steps(3, 1.0), &steps(3, 1.03))).unwrap();
    let s = &v.shapes[0];
    let pct = |x: Option<f64>| x.map(|v| (v.exp() - 1.0) * 100.0);
    assert_eq!(s.step_pct, pct(s.step), "{s:?}");
    assert_eq!(s.tokens_per_step_pct, pct(s.tokens_per_step), "{s:?}");
    // A decided shape is not estimated.
    assert_eq!(s.pairs_to_decide, None);
    let j = serde_json::to_value(&v).unwrap();
    assert!(j["shapes"][0]["step_pct"].is_number() && j["shapes"][0]["tokens_per_step_pct"].is_number());
    assert!((j["shapes"][0]["step_pct"].as_f64().unwrap() + 2.9).abs() < 0.2, "{j}");
    assert_eq!(s.decode_pct, pct(s.decode), "{s:?}");
}

fn stamp_step_telemetry(inputs: &mut [Input]) {
    for i in inputs {
        i.block.telemetry = Some(BlockTelemetry { step_ms: Some(12.0), ..Default::default() });
    }
}

fn scale_candidate(x: &mut [Input], id: &str, tps: Option<f64>, decode: Option<f64>) {
    for i in x.iter_mut().filter(|i| i.block.arm == "candidate") {
        let s = summary_mut(&mut i.block, id);
        if let Some(f) = tps {
            s.tokens_per_step *= f;
        }
        if let Some(f) = decode {
            s.decode_tok_s *= f;
        }
    }
}

#[test]
fn auto_step_ms_when_telemetry_is_present_and_guards_secondary_columns() {
    let cfg = VerdictConfig::default();
    let plain = run(&arms(&cfg, &steps(3, 1.0), &steps(3, 1.0))).unwrap();
    assert!(!plain.auto_step && plain.metric.is_none(), "{:?}", (plain.auto_step, plain.metric));
    assert_eq!(plain.shapes[0].statistic_reason, "class identical");
    assert!(!terminal(&plain).contains("(auto"));

    let mut numerics = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    for i in &mut numerics {
        i.block.class = ChangeClass::Numerics;
    }
    let n = run(&numerics).unwrap();
    assert_eq!(
        (n.shapes[0].statistic, n.shapes[0].statistic_reason.as_str()),
        (Statistic::DecodeTokS, "class numerics")
    );
    assert!(!n.auto_step);

    stamp_step_telemetry(&mut numerics);
    let auto = run(&numerics).unwrap();
    assert!(auto.auto_step);
    assert_eq!(auto.metric, Some(MetricOverride::StepMs));
    assert_eq!(auto.shapes[0].statistic, Statistic::StepMsExStalls);
    assert!(auto.shapes[0].statistic_reason.contains("telemetry.step_ms"), "{}", auto.shapes[0].statistic_reason);
    assert!(terminal(&auto).contains("metric step-ms (auto, telemetry.step_ms)"), "{}", terminal(&auto));
    // One block without a usable step time keeps the class default.
    numerics[0].block.telemetry.as_mut().unwrap().step_ms = Some(f64::NAN);
    let mixed = run(&numerics).unwrap();
    assert!(!mixed.auto_step && mixed.metric.is_none());
    assert_eq!(mixed.shapes[0].statistic, Statistic::DecodeTokS);

    let mut with = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    stamp_step_telemetry(&mut with);
    let explicit = verdict(&with, &Options { metric: Some(MetricOverride::DecodeTokS), ..Default::default() }).unwrap();
    assert_eq!(explicit.shapes[0].statistic, Statistic::DecodeTokS);
    assert!(!explicit.auto_step);
    assert!(terminal(&explicit).contains("; metric decode-tok-s") && !terminal(&explicit).contains("(auto"));

    // Explicit step-ms does not let a 10 % acceptance or decode drop refuse the PASS.
    let mut dropped = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    candidate_acceptance(&mut dropped, "decode@c1", &[0.9, 0.9, 0.9]);
    candidate_acceptance(&mut dropped, "decode@c4", &[0.9, 0.9, 0.9]);
    let step = verdict(&dropped, &Options { metric: Some(MetricOverride::StepMs), ..Default::default() }).unwrap();
    assert_eq!(step.outcome, Outcome::Pass, "{}", terminal(&step));
    assert!(!step.auto_step);
    assert!(terminal(&step).contains("; metric step-ms") && !terminal(&step).contains("(auto"));

    // Auto step time flags a 10 % tokens-per-step drop, and separately a 10 % decode tok/s drop.
    let mut tps = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    stamp_step_telemetry(&mut tps);
    scale_candidate(&mut tps, "decode@c1", Some(0.9), None);
    scale_candidate(&mut tps, "decode@c4", Some(0.9), None);
    let tps_v = run(&tps).unwrap();
    assert_eq!(tps_v.outcome, Outcome::Fail, "{}", terminal(&tps_v));
    assert!(
        tps_v.reasons.iter().any(|r| r.contains("tokens per step") && r.contains("guard margin")),
        "{:?}",
        tps_v.reasons
    );

    let mut dec = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    stamp_step_telemetry(&mut dec);
    scale_candidate(&mut dec, "decode@c1", None, Some(0.9));
    scale_candidate(&mut dec, "decode@c4", None, Some(0.9));
    let dec_v = run(&dec).unwrap();
    assert_eq!(dec_v.outcome, Outcome::Fail, "{}", terminal(&dec_v));
    assert!(
        dec_v.reasons.iter().any(|r| r.contains("decode tok/s") && r.contains("guard margin")),
        "{:?}",
        dec_v.reasons
    );
}

#[test]
fn a_short_overlap_flag_does_not_switch_the_statistic() {
    let mut x = arms(&VerdictConfig::default(), &steps(3, 1.0), &steps(3, 1.0));
    for i in &mut x {
        for s in &mut i.block.shapes {
            s.flags.push(FLAG_SHORT_OVERLAP.into());
        }
    }
    let v = run(&x).unwrap();
    assert_eq!(v.outcome, Outcome::Pass, "{}", terminal(&v));
    for s in &v.shapes {
        assert_eq!((s.statistic, s.statistic_reason.as_str()), (Statistic::StepMsExStalls, "class identical"));
        assert!(s.switched.is_none() && s.flags.base.is_empty() && s.flags.candidate.is_empty(), "{s:?}");
    }
}

#[test]
fn inboot_reused_prefixes_are_distinct_blocks() {
    let cfg = VerdictConfig::default();
    let mut x = arms(&cfg, &steps(2, 1.0), &steps(2, 1.0));
    for i in &mut x {
        i.block.inboot = true;
    }
    let src = by_name(&mut x, "base-0.json").clone();
    let cand = by_name(&mut x, "candidate-0.json").clone();
    for (from, name) in [(src.clone(), "base-1.json"), (cand, "candidate-1.json")] {
        let dst = by_name(&mut x, name);
        let (block, started, ended) = (dst.block, dst.started_unix_s, dst.ended_unix_s);
        *dst = from;
        dst.block = block;
        dst.started_unix_s = started;
        dst.ended_unix_s = ended;
        dst.inboot = true;
    }
    assert!(run(&x).is_ok(), "{:?}", run(&x).err());
    let mut copy = src;
    copy.arm = "candidate".into();
    copy.inboot = true;
    x.retain(|i| i.name != "candidate-0.json");
    x.push(Input {
        name: "copy.json".into(),
        block: copy,
        gpus: x[0].gpus.clone(),
        notes: Vec::new(),
        tool_build: None,
    });
    assert!(run(&x).unwrap_err().contains("hold the same measurement"), "{:?}", run(&x).err());
}

#[test]
fn the_first_pair_follows_the_seed_too() {
    let first = first_pair(SEED, "base", "candidate");
    let v = run(&arms(&VerdictConfig::default(), &steps(2, 1.0), &steps(2, 1.0))).unwrap();
    // Pair 0 and pair 1 run both orders; pair 2 starts a new group.
    assert_eq!(first.block, 0);
    let second: Vec<String> = first.arms.iter().rev().cloned().collect();
    assert_eq!(pair_order(SEED, 1) == ArmOrder::BaseFirst, second[0] == "base");
    assert!(v.warnings.is_empty(), "{:?}", v.warnings);
}

#[test]
fn pairing_is_by_index_and_each_block_counts_once() {
    let cfg = VerdictConfig::default();
    let three = || arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    let mut x = three();
    by_name(&mut x, "candidate-2.json").arm = "other".into();
    assert!(run(&x).unwrap_err().contains("two arms, a base labelled \"base\""));
    assert!(verdict(&three(), &Options { base: "control".into(), ..Default::default() }).is_err());
    // A candidate named on the command line must be the blocks' other label.
    let named = |c: &str| Options { candidate: Some(c.into()), ..Default::default() };
    assert!(verdict(&three(), &named("candidate")).is_ok());
    let e = verdict(&three(), &named("fast")).unwrap_err();
    assert!(e.contains("a candidate labelled \"fast\" (--candidate); the blocks carry"), "{e}");
    let mut x = three();
    by_name(&mut x, "candidate-2.json").block = 1;
    assert!(run(&x).unwrap_err().contains("candidate block 1 is given twice"), "{:?}", run(&x).err());
    let mut x = three();
    by_name(&mut x, "base-2.json").block = 3;
    assert!(run(&x).unwrap_err().contains("block 2 is missing"), "{:?}", run(&x).err());
    // A base block relabelled as the candidate's would pair a measurement with itself.
    let mut x = three();
    let mut copy = by_name(&mut x, "base-2.json").clone();
    copy.arm = "candidate".into();
    x.retain(|i| i.name != "candidate-2.json");
    x.push(Input {
        name: "copy.json".into(),
        block: copy,
        gpus: x[0].gpus.clone(),
        notes: Vec::new(),
        tool_build: None,
    });
    assert!(run(&x).unwrap_err().contains("hold the same measurement"), "{:?}", run(&x).err());
}

#[test]
fn incomparable_blocks_are_refused_naming_the_difference() {
    let cfg = VerdictConfig::default();
    let three = || arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    type Spoil = fn(&mut Block);
    let cases: [(&str, Spoil); 13] = [
        ("the seed differs", |b| b.seed = "t".into()),
        ("the change class differs", |b| b.class = ChangeClass::Numerics),
        ("shapes_sha256", |b| b.key.shapes_sha256 = "sha256:other".into()),
        ("skip_steps differs", |b| b.skip_steps = 8),
        ("the verdict rule (verdict_sha256) differs", |b| {
            let other = VerdictConfig { margin: 0.02, ..Default::default() };
            b.key.verdict_sha256 = sha256_json(&other);
            b.verdict = Some(other);
        }),
        (
            "request_sha256) differs: \"sha256:request\" in candidate-0.json, \"sha256:fast\" in candidate-1.json within one arm",
            |b| b.key.request_sha256 = "sha256:fast".into(),
        ),
        ("shape decode@c4 was not measured (pass 1: reset)", |b| {
            let m = &mut b.shapes[1];
            (m.summary, m.unmeasured) = (None, Some("pass 1: reset".into()));
        }),
        ("different prompts (context sized to 50 units in base-1.json, 49 in candidate-1.json)", |b| {
            b.shapes[0].prompts_sha256 = "sha256:resized".into();
            b.shapes[0].context_units = 49;
        }),
        ("does not match its verdict_sha256", |b| b.verdict.as_mut().unwrap().margin = 0.02),
        ("shape decode@c4 was measured before the shared step clock", |b| {
            b.shapes[1].passes[0].stats.as_mut().unwrap().stream_steps = 0
        }),
        ("over whole streams in candidate-1.json (usage on every frame missing in one)", |b| {
            b.shapes[0].summary.as_mut().unwrap().decode_in_window = false
        }),
        ("tokens per step was counted exactly over the window in ", |b| {
            b.shapes[1].summary.as_mut().unwrap().tokens_per_step_exact = false
        }),
        // Every block runs 6 s, 10 s after the previous one started.
        ("candidate-1.json started 3.0 s before ", |b| b.started_unix_s -= 7.0),
    ];
    for (needle, spoil) in cases {
        let mut x = three();
        spoil(by_name(&mut x, "candidate-1.json"));
        let e = run(&x).unwrap_err();
        assert!(e.contains(needle), "{needle}: {e}");
    }
    // A request-field switch is legitimate when the operator says so, never within one arm.
    let mut x = three();
    for k in 0..3 {
        by_name(&mut x, &format!("candidate-{k}.json")).key.request_sha256 = "sha256:fast".into();
    }
    assert!(run(&x).unwrap_err().contains("pass --allow-request-diff when the arm switch is a request field"));
    let allow = Options { allow_request_diff: true, ..Default::default() };
    assert_eq!(verdict(&x, &allow).unwrap().outcome, Outcome::Pass);
    by_name(&mut x, "candidate-2.json").key.request_sha256 = "sha256:faster".into();
    assert!(verdict(&x, &allow).unwrap_err().contains("within one arm"));
    // Blocks measured before the rule was copied into them.
    let mut x = three();
    by_name(&mut x, "base-0.json").verdict = None;
    assert!(run(&x).unwrap_err().contains("carries no copy of bench.verdict"));
    // A rule key that matches no measured shape.
    let typo = VerdictConfig { shape_margins: [("decode@c9".to_string(), 0.02)].into(), ..Default::default() };
    let e = run(&arms(&typo, &steps(3, 1.0), &steps(3, 1.0))).unwrap_err();
    assert!(e.contains("shape_margins names \"decode@c9\", which is no shape"), "{e}");
}

#[test]
fn gpu_state_must_be_known_unthrottled_and_at_one_power_limit() {
    let cfg = VerdictConfig::default();
    let three = || arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    type Spoil = fn(&mut Block);
    let cases: [(&str, Spoil); 6] = [
        ("no GPU state recorded", |b| (b.gpu_before, b.gpu_after, b.key.power_limits_w) = Default::default()),
        ("a GPU reported no throttle reasons", |b| b.gpu_after[0].throttle_reasons = None),
        ("hardware thermal slowdown", |b| b.gpu_after[0].throttle_reasons = Some("0x0000000000000044".into())),
        ("unrecognized reason 0x200", |b| b.gpu_before[0].throttle_reasons = Some("0x0000000000000204".into())),
        ("power limit changed during the block", |b| b.gpu_after[0].power_limit_w = Some(450.0)),
        ("the GPU power limits (W) differs", |b| {
            b.key.power_limits_w = vec![Some(450.0)];
            for g in b.gpu_before.iter_mut().chain(&mut b.gpu_after) {
                g.power_limit_w = Some(450.0);
            }
        }),
    ];
    for (needle, spoil) in cases {
        let mut x = three();
        spoil(by_name(&mut x, "candidate-1.json"));
        let e = run(&x).unwrap_err();
        assert!(e.contains(needle), "{needle}: {e}");
    }
    // Unknown state passes only when waived, and then known limits still have to agree.
    let mut x = three();
    let b = by_name(&mut x, "base-0.json");
    (b.gpu_before, b.gpu_after, b.key.power_limits_w) = Default::default();
    assert!(run(&x).unwrap_err().contains("--waive-gpu-state"));
    let waive = Options { waive_gpu_state: true, ..Default::default() };
    let v = verdict(&x, &waive).unwrap();
    assert_eq!(v.outcome, Outcome::Pass);
    // Limits known for one arm only: the waiver says what it left unchecked.
    assert!(
        v.warnings.iter().any(|w| w.starts_with(
            "power limits recorded in 2 of 3 base, 3 of 3 candidate blocks ([Some(575.0)] W): --waive-gpu-state"
        )),
        "{:?}",
        v.warnings
    );
    let mut x = three();
    for i in &mut x {
        (i.block.gpu_before, i.block.gpu_after, i.block.key.power_limits_w) = Default::default();
    }
    assert!(!verdict(&x, &waive).unwrap().warnings.iter().any(|w| w.starts_with("power limits")));
    // Idle, applications clocks and the software power cap are normal.
    let mut x = three();
    by_name(&mut x, "base-1.json").gpu_before[0].throttle_reasons = Some("0x0000000000000007".into());
    assert!(run(&x).is_ok());
}

fn input<'a>(inputs: &'a mut [Input], name: &str) -> &'a mut Input {
    inputs.iter_mut().find(|i| i.name == name).unwrap_or_else(|| panic!("no block {name}"))
}

fn samples(b: &mut Block) -> impl Iterator<Item = &mut GpuState> {
    b.gpu_before.iter_mut().chain(b.gpu_after.iter_mut())
}

/// Two cards in every block, the second on bus 03 at index 1.
fn two_cards(x: &mut [Input]) {
    for i in x {
        i.gpus.push(card("GPU-1a", "00000000:03:00.0"));
        i.block.key.power_limits_w.push(Some(575.0));
        for s in [&mut i.block.gpu_before, &mut i.block.gpu_after] {
            s.push(GpuState { index: 1, ..s[0].clone() });
        }
    }
}

#[test]
fn hardware_is_refused_only_when_both_blocks_know_it_and_it_differs() {
    let cfg = VerdictConfig::default();
    let three = || arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    type Spoil = fn(&mut Input);
    let cases: [(&[&str], Spoil); 4] = [
        (&["the GPU driver differs: 500.10.01 in ", ", 500.20.02 in candidate-1.json"], |i| {
            samples(&mut i.block).for_each(|g| g.driver = Some("500.20.02".into()))
        }),
        (&["the GPU card set (UUIDs by bus ID) differs: GPU-0a in ", ", GPU-0b in candidate-1.json"], |i| {
            i.gpus[0].uuid = Some("GPU-0b".into())
        }),
        (&["the after-pass PCIe link width differs: x8 in ", ", x4 in candidate-1.json"], |i| {
            i.block.gpu_after[0].pcie_width = Some(4)
        }),
        // A card more in the after sample than in the before one.
        (&["candidate-1.json: the GPU count changed during the block (1 before, 2 after)"], |i| {
            let extra = GpuState { index: 1, ..i.block.gpu_after[0].clone() };
            i.block.gpu_after.push(extra)
        }),
    ];
    for (needles, spoil) in cases {
        let mut x = three();
        spoil(input(&mut x, "candidate-1.json"));
        let e = run(&x).unwrap_err();
        assert!(needles.iter().all(|n| e.contains(n)), "{needles:?}: {e}");
    }
    // A card more in one block, its power limit unknown and waived: the card set still refuses.
    let mut x = three();
    let i = input(&mut x, "candidate-1.json");
    i.gpus.push(card("GPU-1a", "00000000:03:00.0"));
    i.block.key.power_limits_w.push(None);
    for s in [&mut i.block.gpu_before, &mut i.block.gpu_after] {
        s.push(GpuState { index: 1, power_limit_w: None, ..s[0].clone() });
    }
    let waive = Options { waive_gpu_state: true, ..Default::default() };
    let e = verdict(&x, &waive).unwrap_err();
    assert!(
        e.contains("card set (UUIDs by bus ID) differs: GPU-0a in ") && e.contains(", GPU-0a, GPU-1a in candidate-1"),
        "{e}"
    );

    let clean = |x: &[Input]| {
        let v = run(x).unwrap();
        let hw: Vec<&String> = v.warnings.iter().filter(|w| w.contains("nvidia-smi gave no value")).collect();
        assert!(hw.is_empty(), "{hw:?}");
        v.outcome
    };
    // The same two cards enumerated in the other order.
    let mut x = three();
    two_cards(&mut x);
    assert_eq!(clean(&x), Outcome::Pass);
    input(&mut x, "candidate-1.json").gpus.reverse();
    assert_eq!(clean(&x), Outcome::Pass);
    // The two cards swapped slots: another card set.
    let swapped = &mut input(&mut x, "candidate-1.json").gpus;
    (swapped[0].pci_bus_id, swapped[1].pci_bus_id) = (swapped[1].pci_bus_id.take(), swapped[0].pci_bus_id.take());
    let e = run(&x).unwrap_err();
    assert!(e.contains("GPU-0a, GPU-1a in ") && e.contains(", GPU-1a, GPU-0a in candidate-1.json"), "{e}");
    // An idle before sample at a lower generation and width, another pstate and generation after: recorded only.
    let mut x = three();
    let b = by_name(&mut x, "candidate-1.json");
    (b.gpu_before[0].pstate, b.gpu_before[0].pcie_gen, b.gpu_before[0].pcie_width) =
        (Some("P8".into()), Some(1), Some(4));
    (b.gpu_after[0].pstate, b.gpu_after[0].pcie_gen) = (Some("P0".into()), Some(3));
    assert_eq!(clean(&x), Outcome::Pass);
}

#[test]
fn unknown_hardware_warns_naming_the_field_and_never_refuses() {
    let cfg = VerdictConfig::default();
    let three = || arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    let hw = |v: &Verdict| -> Vec<String> {
        v.warnings.iter().filter(|w| w.contains("nvidia-smi gave no value")).cloned().collect()
    };
    // A block from an older sonde-llm beside new ones: one warning per field, no refusal, no waiver needed.
    let mut x = three();
    let old = input(&mut x, "base-0.json");
    old.gpus[0] = GpuInfo::default();
    samples(&mut old.block).for_each(|g| (g.driver, g.pstate, g.pcie_gen, g.pcie_width) = (None, None, None, None));
    let v = run(&x).unwrap();
    assert_eq!(v.outcome, Outcome::Pass);
    let tail = " unknown in 1 of 3 base, 0 of 3 candidate blocks (an older sonde-llm, or nvidia-smi gave no value)";
    let want: Vec<String> = ["the GPU driver", "the GPU card set (UUIDs by bus ID)", "the after-pass PCIe link width"]
        .map(|f| f.to_string() + tail)
        .into();
    let got = hw(&v);
    assert!(got.len() == 3 && got.iter().zip(&want).all(|(g, w)| g.starts_with(w.as_str())), "{got:?}");
    // [N/A] for one field in one block names that field only, without --waive-gpu-state.
    let mut x = three();
    input(&mut x, "candidate-2.json").block.gpu_after[0].pcie_width = None;
    let v = run(&x).unwrap();
    assert_eq!(v.outcome, Outcome::Pass);
    let got = hw(&v);
    assert!(
        got.len() == 1 && got[0].starts_with("the after-pass PCIe link width unknown in 0 of 3 base, 1 of 3"),
        "{got:?}"
    );
    // A card without a UUID makes the set unknown, and the power and throttle checks still run as before.
    let mut x = three();
    input(&mut x, "candidate-0.json").gpus[0].uuid = None;
    let got = hw(&run(&x).unwrap());
    assert!(got.len() == 1 && got[0].starts_with("the GPU card set (UUIDs by bus ID) unknown in 0 of 3 base, 1 of 3"));
    by_name(&mut x, "candidate-0.json").gpu_after[0].throttle_reasons = None;
    assert!(run(&x).unwrap_err().contains("a GPU reported no throttle reasons"));
}

fn floors(sd: f64, boots: usize) -> VerdictConfig {
    let f = BootFloor { sd, boots, calibration: None };
    let boot_floors = SHAPES.iter().map(|(id, _)| (id.to_string(), f.clone())).collect();
    VerdictConfig { boot_floors, ..Default::default() }
}

fn boot(x: &mut [Input], arm: &str, id: Option<&str>) {
    for i in x.iter_mut().filter(|i| i.block.arm == arm) {
        i.block.boot = id.map(|id| Boot { id: id.into(), source: "argument".into() });
    }
}

#[test]
fn the_design_comes_from_boot_ids() {
    // One boot per arm without floors: refused, saying how to calibrate.
    let cfg = VerdictConfig::default();
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    boot(&mut x, "candidate", Some("boot-2"));
    let e = run(&x).unwrap_err();
    assert!(e.contains("boot_floors.decode@c1") && e.contains("To calibrate"), "{e}");
    assert!(lacks_floor(&x, &Options::default()));
    // With floors, a refusal past them (a value no ratio can read) is not a missing floor.
    let mut x = arms(&floors(0.0005, 30), &steps(3, 1.0), &steps(3, 0.0));
    boot(&mut x, "candidate", Some("boot-2"));
    assert!(run(&x).unwrap_err().contains("non-positive") && !lacks_floor(&x, &Options::default()));
    // With floors, the bound joins every half-width.
    let cfg = floors(0.0005, 30);
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    boot(&mut x, "candidate", Some("boot-2"));
    let v = run(&x).unwrap();
    assert_eq!((v.design, v.outcome), (Design::OneBootPerArm, Outcome::Pass), "{}", terminal(&v));
    let floor = v.shapes[0].boot_floor.unwrap();
    assert!(floor.bound > 0.0005 && floor.bound < 0.0007, "{floor:?}");
    let same = run(&arms(&cfg, &steps(3, 1.0), &steps(3, 1.0))).unwrap();
    assert_eq!(same.design, Design::SameBoot);
    assert!(v.shapes[0].decision.unwrap().half_width > same.shapes[0].decision.unwrap().half_width + 0.001);
    // More than one boot in an arm: replicated boots are out of scope.
    by_name(&mut x, "base-2.json").boot = Some(Boot { id: "boot-3".into(), source: "argument".into() });
    assert!(run(&x).unwrap_err().contains("the base blocks ran on 2 boots"));
    // A block without a boot id needs an explicit assumption, which may not contradict the ids.
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    boot(&mut x, "candidate", None);
    assert!(run(&x).unwrap_err().contains("carry no boot id"));
    let assume = |a| Options { assume: Some(a), ..Default::default() };
    assert_eq!(verdict(&x, &assume(BootAssumption::SameBoot)).unwrap().design, Design::SameBoot);
    assert_eq!(verdict(&x, &assume(BootAssumption::DifferentBoots)).unwrap().design, Design::OneBootPerArm);
    let both = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    assert!(verdict(&both, &assume(BootAssumption::DifferentBoots)).unwrap_err().contains("contradicts"));
}

#[test]
fn a_floor_that_fills_the_margin_is_named_and_stays_undecided() {
    // 0.3 % from three boots bounds at 1.3 %: across boots no shape can be flat, up to the cap.
    let cfg = floors(0.003, 3);
    let mut x = arms(&cfg, &steps(12, 1.0), &steps(12, 1.0));
    boot(&mut x, "candidate", Some("boot-2"));
    let v = run(&x).unwrap();
    assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
    assert!(v.reasons[0].contains("still undecided at the cap of 12 pairs"), "{:?}", v.reasons);
    assert_eq!(v.warnings.iter().filter(|w| w.contains("can never be called flat")).count(), 2, "{:?}", v.warnings);
}

#[test]
fn a_frozen_flat_that_all_pairs_call_a_regression_is_void() {
    let cfg = VerdictConfig::default();
    // Three tight pairs freeze flat; nine more at 5 % slower make all twelve a regression.
    let mut cand = steps(3, 1.0);
    cand.extend(steps(9, 1.05).into_iter().map(|s| s.map(|[a, _]| [a, a])));
    let base: Vec<_> = steps(12, 1.0).into_iter().map(|s| s.map(|[a, _]| [a, a])).collect();
    let mut cand3 = cand.clone();
    cand3.truncate(3);
    let v = run(&arms(&cfg, &base, &cand)).unwrap();
    assert_eq!(v.outcome, Outcome::Void, "{}", terminal(&v));
    assert!(v.reasons[0].contains("flat frozen at 3 pairs, but all 12 pairs say regression"), "{:?}", v.reasons);
    assert_eq!(v.shapes[0].all_pairs.unwrap().decision, Decision::Regression);
}

#[test]
fn drift_within_an_arm_voids_the_comparison() {
    let cfg = VerdictConfig::default();
    // The base's later three blocks ran 5 % slower: every shape froze flat at three pairs, but its halves differ.
    let mut base = steps(3, 1.0);
    base.extend(steps(3, 1.05));
    let v = run(&arms(&cfg, &base, &steps(6, 1.0))).unwrap();
    assert_eq!(v.outcome, Outcome::Void, "{}", terminal(&v));
    assert!(v.reasons[0].starts_with("base A/A, decode@c1: its later 3 blocks ran -4.8"), "{:?}", v.reasons);
    assert_eq!(v.reasons.last().unwrap(), "otherwise PASS", "{:?}", v.reasons);
    let control = |arm: &str| v.controls.iter().find(|c| c.arm == arm && c.shape == "decode@c1").unwrap();
    assert_eq!(control("base").look.decision, Decision::Regression);
    assert_eq!(control("candidate").look.decision, Decision::Flat);
    // Too few blocks for halves of three pairs: no control.
    assert!(run(&arms(&cfg, &steps(5, 1.0), &steps(5, 1.0))).unwrap().controls.is_empty());
}

#[test]
fn candidate_stalls_and_frames_flags_refuse_a_pass() {
    let cfg = VerdictConfig::default();
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    for k in 0..3 {
        let b = by_name(&mut x, &format!("candidate-{k}.json"));
        summary_mut(b, "decode@c4").stalls = 20;
        let p = b.shapes[1].passes[0].stats.as_mut().unwrap();
        (p.stalls, p.step_ms) = (20, p.step_ms_ex_stalls * 1.05);
    }
    let v = run(&x).unwrap();
    assert_eq!((v.outcome, decisions(&v)), (Outcome::Fail, vec![Some(Decision::Flat); 2]), "{}", terminal(&v));
    assert!(v.reasons[0].contains("the candidate stalled 60 times against the base's 0"), "{:?}", v.reasons);
    assert!(v.reasons[1].contains("stalls cost the candidate 4.88 %"), "{:?}", v.reasons);
    // A frames flag only the candidate shows: decided on decode rate, and no PASS.
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    by_name(&mut x, "candidate-0.json").shapes[0].flags = vec!["merged_outputs".into()];
    let v = run(&x).unwrap();
    assert_eq!(v.shapes[0].statistic, Statistic::DecodeTokS);
    assert!(v.shapes[0].statistic_reason.contains("merged_outputs"));
    assert_eq!(v.outcome, Outcome::Fail);
    assert!(v.reasons[0].contains("the candidate's frames carry merged_outputs, the base's do not"));
    // From block 0 the shape never read step time: nothing switched.
    assert!(v.notes.is_empty() && v.shapes[0].switched.is_none(), "{:?}", v.notes);
}

#[test]
fn a_flag_in_a_later_block_switches_every_look_and_says_so() {
    let cfg = VerdictConfig::default();
    // decode@c1's candidate runs 3 % slower steps but 3 % more tokens per step, so decode is unchanged: step time
    // calls it a regression, decode rate flat. A flag in block 3 moves it to decode rate, the first three pairs
    // included.
    let mut x = arms(&cfg, &steps(4, 1.0), &steps(4, 1.03));
    for k in 0..4 {
        let b = by_name(&mut x, &format!("candidate-{k}.json"));
        let s = summary_mut(b, "decode@c1");
        (s.decode_tok_s, s.tokens_per_step) = (s.decode_tok_s * 1.03, 2.06);
        let s = summary_mut(b, "decode@c4");
        s.step_ms_ex_stalls /= 1.03;
        s.step_ms /= 1.03;
    }
    let before = run(&x[..6]).unwrap();
    assert_eq!(before.shapes[0].decision.unwrap().decision, Decision::Regression, "{}", terminal(&before));
    by_name(&mut x, "candidate-3.json").shapes[0].flags = vec!["bunched_frames".into()];
    by_name(&mut x, "base-3.json").shapes[0].flags = vec!["bunched_frames".into()];
    let v = run(&x).unwrap();
    let s = &v.shapes[0];
    assert_eq!(s.statistic, Statistic::DecodeTokS);
    assert_eq!(s.decision.map(|l| (l.pairs, l.decision)), Some((3, Decision::Flat)), "{}", terminal(&v));
    let sw = s.switched.as_ref().unwrap();
    assert_eq!((sw.block, sw.flags.as_slice()), (3, ["bunched_frames".to_string()].as_slice()));
    assert_eq!(v.notes.len(), 1, "{:?}", v.notes);
    assert!(v.notes[0].starts_with(&format!("decode@c1: decided on decode rate since {} block 3", sw.arm)));
    assert!(terminal(&v).contains("note: decode@c1: decided on decode rate since"), "{}", terminal(&v));
}

#[test]
fn acceptance_moved_under_class_identical_is_reported() {
    let cfg = VerdictConfig::default();
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    for k in 0..3 {
        let s = summary_mut(by_name(&mut x, &format!("candidate-{k}.json")), "decode@c4");
        s.tokens_per_step = 1.8 + 0.001 * k as f64;
    }
    let v = run(&x).unwrap();
    let s = &v.shapes[1];
    // Step time decides, and it is flat; the acceptance split shows the loss.
    assert_eq!((s.statistic, s.decision.unwrap().decision), (Statistic::StepMsExStalls, Decision::Flat));
    assert!((s.tokens_per_step.unwrap() - (1.801f64 / 2.0).ln()).abs() < 0.001, "{s:?}");
    assert_eq!(s.acceptance.unwrap().decision, Decision::Regression);
    assert!(v.warnings.iter().any(|w| w.starts_with("decode@c4: tokens per step moved under class identical")));
    assert_eq!(v.outcome, Outcome::Fail);
    assert!(v.reasons[0].contains("tokens per step fell -10.4"), "{:?}", v.reasons);
}

#[test]
fn gain_shapes_look_past_flat_and_one_gain_suffices() {
    let cfg = VerdictConfig { gain_shapes: vec!["decode@c4".into()], ..Default::default() };
    // decode@c4 is flat for three pairs, then 3 % faster; decode@c1 stays flat.
    let cand = |n: usize| -> Vec<Option<[f64; 2]>> {
        steps(n, 1.0)
            .into_iter()
            .enumerate()
            .map(|(k, s)| s.map(|[a, b]| [a, if k < 3 { b } else { b / 1.03 }]))
            .collect()
    };
    let v = run(&arms(&cfg, &steps(4, 1.0), &cand(4))).unwrap();
    assert_eq!(v.outcome, Outcome::More, "{}", terminal(&v));
    assert!(v.reasons.iter().any(|r| r.starts_with("no gain yet on decode@c4")), "{:?}", v.reasons);
    let v = run(&arms(&cfg, &steps(10, 1.0), &cand(10))).unwrap();
    assert_eq!((v.outcome, decisions(&v)), (Outcome::Pass, vec![Some(Decision::Flat), Some(Decision::Gain)]));
    // Flat to the cap: no gain, no PASS.
    let v = run(&arms(&cfg, &steps(12, 1.0), &steps(12, 1.0))).unwrap();
    assert_eq!(v.outcome, Outcome::Fail);
    assert!(v.reasons[0].starts_with("no gain on any gain shape (decode@c4) by the cap"), "{:?}", v.reasons);
}

/// Sets decode@c1's double gaps in each of an arm's blocks, of 1,108 one-stream gaps (a live A/A's four passes),
/// flagging the blocks the old per-pass rule flagged.
fn doubles(x: &mut [Input], arm: &str, counts: &[u32], flagged: &[usize]) {
    for (k, n) in counts.iter().enumerate() {
        let b = by_name(x, &format!("{arm}-{k}.json"));
        let p = b.shapes[0].passes[0].stats.as_mut().unwrap();
        (p.gaps, p.lone_gaps, p.double_gaps) = (1108, Some(1108), f64::from(*n) / 1108.0);
        if flagged.contains(&k) {
            b.shapes[0].flags = vec![FLAG_SKIPPED.into()];
        }
    }
}

#[test]
fn skipped_frames_count_only_beyond_chance_between_the_arms() {
    let cfg = VerdictConfig::default();
    // The live A/A on a loaded host: shares per block from 0 to 0.9 %, candidate blocks 0 to 2 flagged on one pass
    // each, the base's not. Paired by block the candidate skips no more than chance.
    let mut x = arms(&cfg, &steps(5, 1.0), &steps(5, 1.0));
    doubles(&mut x, "candidate", &[10, 7, 8, 1, 0], &[0, 1, 2]);
    doubles(&mut x, "base", &[1, 8, 4, 0, 1], &[]);
    let v = run(&x).unwrap();
    let s = &v.shapes[0];
    assert_eq!(
        (s.statistic, s.chance_flags.as_slice()),
        (Statistic::StepMsExStalls, [FLAG_SKIPPED.to_string()].as_slice())
    );
    assert_eq!(v.outcome, Outcome::Pass, "{}", terminal(&v));
    assert!(
        v.notes[0].starts_with(
            "decode@c1: skipped_frames within chance: double gaps 0.47 % of the candidate's one-stream steps against \
             0.25 % of the base's, averaged over 5 block pairs"
        ),
        "{:?}",
        v.notes
    );
    // A candidate that skips in every block: real, decided on decode rate, and no PASS.
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    doubles(&mut x, "candidate", &[33, 30, 36], &[0, 1, 2]);
    doubles(&mut x, "base", &[3, 0, 5], &[]);
    let v = run(&x).unwrap();
    let s = &v.shapes[0];
    assert!(s.chance_flags.is_empty() && s.statistic == Statistic::DecodeTokS, "{s:?}");
    assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
    assert!(v.reasons[0].contains("the candidate's frames carry skipped_frames, the base's do not"));
    // Both arms flagged at one share: the skips bias both step times alike, so step time stays.
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    doubles(&mut x, "candidate", &[17, 14, 19], &[0, 1, 2]);
    doubles(&mut x, "base", &[17, 17, 17], &[0, 1, 2]);
    let v = run(&x).unwrap();
    assert_eq!((v.shapes[0].statistic, v.outcome), (Statistic::StepMsExStalls, Outcome::Pass), "{}", terminal(&v));
}

/// Scales one shape's tokens per step in the candidate's blocks, pair by pair.
fn candidate_tps(x: &mut [Input], id: &str, factors: &[f64]) {
    for (k, f) in factors.iter().enumerate() {
        summary_mut(by_name(x, &format!("candidate-{k}.json")), id).tokens_per_step = 2.0 * f;
    }
}

#[test]
fn a_noisy_fall_in_tokens_per_step_never_passes_under_identical() {
    let cfg = VerdictConfig::default();
    // Review P1-1: step flat, tokens per step ×0.99/0.93/0.98 (decode −3.4 %), its look undecided.
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    candidate_tps(&mut x, "decode@c4", &[0.99, 0.93, 0.98]);
    let v = run(&x).unwrap();
    assert_eq!(decisions(&v), [Some(Decision::Flat); 2]);
    assert_eq!(v.shapes[1].acceptance.unwrap().decision, Decision::Undecided);
    assert_eq!(v.outcome, Outcome::More, "{}", terminal(&v));
    assert!(v.reasons[0].starts_with("decode@c4: tokens per step undecided after 3 pairs (-3.4"), "{:?}", v.reasons);
    // Still undecided at the cap: a FAIL, never a PASS.
    let mut x = arms(&cfg, &steps(12, 1.0), &steps(12, 1.0));
    candidate_tps(&mut x, "decode@c4", &[1.04, 0.95, 1.0].repeat(4));
    let v = run(&x).unwrap();
    assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
    assert!(v.reasons[0].starts_with("decode@c4: tokens per step still undecided at the cap of 12 pairs"));
    // Across boots tokens per step is read without the boot floor: acceptance does not depend on the boot. With
    // the floor (z × 0.35 % = 0.78 %) this look would be undecided.
    let cfg = floors(0.0027, 30);
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    boot(&mut x, "candidate", Some("boot-2"));
    candidate_tps(&mut x, "decode@c4", &[1.001, 0.999, 1.0005]);
    let v = run(&x).unwrap();
    let acc = v.shapes[1].acceptance.unwrap();
    assert_eq!((v.design, v.outcome, acc.decision), (Design::OneBootPerArm, Outcome::Pass, Decision::Flat));
    assert!(acc.half_width < 0.005 && v.shapes[1].decision.unwrap().half_width > 0.0078, "{}", terminal(&v));
}

#[test]
fn a_frozen_flat_that_later_slow_blocks_pull_past_the_margin_never_passes() {
    // Review P1-2, on decode rate (class numerics): flat freezes at three pairs; candidate blocks 4 and 9 run 25 %
    // slow, so all twelve pairs average −3.7 % yet stay undecided, and no stall rule sees them.
    let cfg = VerdictConfig::default();
    let cand: Vec<_> = steps(12, 1.0)
        .into_iter()
        .enumerate()
        .map(|(k, s)| s.map(|x| x.map(|v| if k % 5 == 4 { v * 1.25 } else { v })))
        .collect();
    let mut x = arms(&cfg, &steps(12, 1.0), &cand);
    for i in &mut x {
        i.block.class = ChangeClass::Numerics;
    }
    let v = run(&x).unwrap();
    let s = &v.shapes[0];
    assert_eq!(
        (s.statistic, s.decision.unwrap().pairs, s.decision.unwrap().decision),
        (Statistic::DecodeTokS, 3, Decision::Flat)
    );
    assert_eq!(s.all_pairs.unwrap().decision, Decision::Undecided, "{}", terminal(&v));
    assert!(v.controls.iter().all(|c| c.look.decision != Decision::Gain && c.look.decision != Decision::Regression));
    assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
    assert!(
        v.reasons[0].starts_with("decode@c1: flat froze at 3 pairs, but all 12 pairs average -3.7"),
        "{:?}",
        v.reasons
    );
}

#[test]
fn stalls_and_a_stall_free_loss_that_add_past_the_margin_never_pass() {
    // Review P2-3: stall-free steps 0.8 % slower (flat) and stalls costing 0.9 % more (inside the margin, no excess
    // count): together 1.7 % slower.
    let cfg = VerdictConfig::default();
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.008));
    for k in 0..3 {
        let b = by_name(&mut x, &format!("candidate-{k}.json"));
        let s = summary_mut(b, "decode@c4");
        s.step_ms = s.step_ms_ex_stalls * 1.009;
        let p = b.shapes[1].passes[0].stats.as_mut().unwrap();
        p.step_ms = p.step_ms_ex_stalls * 1.009;
    }
    let v = run(&x).unwrap();
    assert_eq!(decisions(&v), [Some(Decision::Flat); 2], "{}", terminal(&v));
    assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
    assert_eq!(v.reasons.len(), 1, "{:?}", v.reasons);
    assert!(v.reasons[0].starts_with("decode@c4: with stalls counted, steps ran -1.69 %"), "{:?}", v.reasons);
}

#[test]
fn same_boot_breaches_refuse_a_pass_or_the_design() {
    let cfg = VerdictConfig::default();
    // Review P2-4: every base block, then every candidate block, on one boot.
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    for i in &mut x {
        let t = if i.block.arm == "base" { 1_000.0 } else { 2_000.0 } + 10.0 * f64::from(i.block.block);
        (i.block.started_unix_s, i.block.ended_unix_s) = (t, t + 6.0);
    }
    let v = run(&x).unwrap();
    assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
    assert!(v.reasons[0].contains("ran in the other order than the seed's"), "{:?}", v.reasons);
    // Different images cannot share one process, whether the boot ids or --assume-same-boot say so.
    let digest = |x: &mut [Input], arm: &str, d: &str| {
        for i in x.iter_mut().filter(|i| i.block.arm == arm) {
            i.block.key.image_digest = Some(d.into());
        }
    };
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    digest(&mut x, "base", "sha256:a");
    digest(&mut x, "candidate", "sha256:b");
    let e = run(&x).unwrap_err();
    assert!(e.starts_with("the arms ran different images (base sha256:a, candidate sha256:b)"), "{e}");
    boot(&mut x, "candidate", None);
    let assume = Options { assume: Some(BootAssumption::SameBoot), ..Default::default() };
    assert!(verdict(&x, &assume).unwrap_err().starts_with("the arms ran different images"));
    // Across boots different images are the point; two in one arm are two boots.
    let mut x = arms(&floors(0.0005, 30), &steps(3, 1.0), &steps(3, 1.0));
    boot(&mut x, "candidate", Some("boot-2"));
    digest(&mut x, "base", "sha256:a");
    digest(&mut x, "candidate", "sha256:b");
    assert_eq!(run(&x).unwrap().outcome, Outcome::Pass);
    by_name(&mut x, "candidate-2.json").key.image_digest = Some("sha256:c".into());
    let e = run(&x).unwrap_err();
    assert!(e.starts_with("the candidate blocks ran 2 image digests (sha256:b, sha256:c)"), "{e}");
}

#[test]
fn an_undecided_control_is_accepted_and_said() {
    let cfg = VerdictConfig::default();
    // Both arms swing ±3 % in their later half, pair for pair: the comparison is flat, each A/A undecided.
    let swing: Vec<_> =
        [1.0, 1.0, 1.0, 1.03, 0.97, 1.0].iter().zip(steps(6, 1.0)).map(|(f, s)| s.map(|x| x.map(|v| v * f))).collect();
    let v = run(&arms(&cfg, &swing, &swing)).unwrap();
    assert_eq!(v.outcome, Outcome::Pass, "{}", terminal(&v));
    assert!(v.controls.iter().all(|c| c.look.decision == Decision::Undecided), "{:?}", v.controls);
    assert_eq!(
        v.notes,
        ["A/A undecided on base decode@c1, base decode@c4, candidate decode@c1, candidate decode@c4: its halves \
          neither show drift nor rule it out at the controls' level; accepted, not confirmed"]
    );
}

/// Review P2-5: each control at α′ alone gave about α′ false VOIDs per shape and arm (about 4.8 % here, 7 % with
/// three shapes). Shared among the controls, an unchanged comparison is VOID about α′ of the time in all.
#[test]
fn controls_falsely_void_an_unchanged_comparison_about_alpha_look_of_the_time() {
    let cfg = VerdictConfig::default();
    let alpha_look = cfg.rule("decode@c1", false).unwrap().alpha_look();
    let runs = 4_000;
    let workers = 8;
    let per = runs / workers;
    let (controlled, void) = std::thread::scope(|s| {
        let handles: Vec<_> = (0..workers)
            .map(|w| {
                let cfg = &cfg;
                s.spawn(move || {
                    let mut g = crate::stats::rule::sim::Gauss::new(&format!("controls/null/{w}"));
                    let (mut c, mut v_cnt) = (0, 0);
                    for _ in 0..per {
                        // Six blocks per arm, 0.1 % noise per block and shape: every shape is flat at three pairs.
                        let mut arm = || -> Vec<Option<[f64; 2]>> {
                            (0..6)
                                .map(|_| Some([10.0 * (0.001 * g.next()).exp(), 10.0 * (0.001 * g.next()).exp()]))
                                .collect()
                        };
                        let (base, cand) = (arm(), arm());
                        let v = run(&arms(cfg, &base, &cand)).unwrap();
                        c += usize::from(v.controls.len() == 4);
                        v_cnt += usize::from(v.outcome == Outcome::Void);
                    }
                    (c, v_cnt)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).fold((0, 0), |(c, v), (dc, dv)| (c + dc, v + dv))
    });
    let rate = void as f64 / runs as f64;
    println!("controls on null data: {void} VOID of {runs} ({:.2} %), α′ {:.2} %", rate * 100.0, alpha_look * 100.0);
    assert_eq!(controlled, runs);
    assert!((0.5 * alpha_look..1.5 * alpha_look).contains(&rate), "false VOID {rate}, α′ {alpha_look}");
}

#[test]
fn one_boot_per_arm_prints_the_arms_time_gap_and_warns_past_a_day() {
    let cfg = floors(0.0005, 30);
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    boot(&mut x, "candidate", Some("boot-2"));
    let v = run(&x).unwrap();
    assert!(v.arm_gap_s.unwrap() <= 10.0 && !v.warnings.iter().any(|w| w.contains("apart")), "{:?}", v.warnings);
    assert!(terminal(&v).contains("paired blocks up to 10 s apart)"), "{}", terminal(&v));
    for i in x.iter_mut().filter(|i| i.block.arm == "candidate") {
        i.block.started_unix_s += 25.0 * 3600.0;
        i.block.ended_unix_s += 25.0 * 3600.0;
    }
    let v = run(&x).unwrap();
    assert!(terminal(&v).contains("paired blocks up to 25.0 h apart)"), "{}", terminal(&v));
    assert!(v.warnings.iter().any(|w| w.starts_with("the arms' paired blocks ran up to 25.0 h apart: calendar drift")));
    // The driver every block reports was compared, so drift no longer lists it; one block without it does.
    let drift = |v: &Verdict| v.warnings.iter().find(|w| w.contains("calendar drift")).cloned().unwrap();
    assert!(drift(&v).contains("drift (firmware, thermals"), "{}", drift(&v));
    samples(by_name(&mut x, "base-1.json")).for_each(|g| g.driver = None);
    assert!(drift(&run(&x).unwrap()).contains("drift (driver, firmware, thermals"));
    // In one boot the arms alternate: no gap to report.
    assert_eq!(run(&arms(&cfg, &steps(3, 1.0), &steps(3, 1.0))).unwrap().arm_gap_s, None);
}

/// A guard rule as a profile writes it: `{"guard": true}` and nothing else.
fn guard_rule() -> VerdictConfig {
    serde_json::from_value(json!({"guard": true})).unwrap()
}

/// Scales one shape's tokens per step and decode rate together in the candidate's blocks, pair by pair: the
/// acceptance a forking or changed decode would move.
fn candidate_acceptance(x: &mut [Input], id: &str, factors: &[f64]) {
    for (k, f) in factors.iter().enumerate() {
        let s = summary_mut(by_name(x, &format!("candidate-{k}.json")), id);
        (s.tokens_per_step, s.decode_tok_s) = (s.tokens_per_step * f, s.decode_tok_s * f);
    }
}

/// Scales one shape's step times (with stalls and stall-free together) in the candidate's blocks, pair by pair.
fn arm_steps(x: &mut [Input], arm: &str, id: &str, factors: &[f64]) {
    for (k, f) in factors.iter().enumerate() {
        let s = summary_mut(by_name(x, &format!("{arm}-{k}.json")), id);
        (s.step_ms, s.step_ms_ex_stalls) = (s.step_ms * f, s.step_ms_ex_stalls * f);
    }
}

fn candidate_steps(x: &mut [Input], id: &str, factors: &[f64]) {
    arm_steps(x, "candidate", id, factors);
}

#[test]
fn a_rule_without_guard_keeps_the_hash_blocks_were_measured_under() {
    // The default rule's verdict_sha256 as blocks measured before `guard` existed carry it.
    const BEFORE: &str = "sha256:2b7409366e85be5467c6ff195de57463825f5d00c976aee0f165ccaed6c6903c";
    let old = r#"{"margin": 0.01, "alpha": 0.05, "min_pairs": 3, "max_pairs": 12, "shape_margins": {},
                  "boot_floors": {}, "gain_shapes": []}"#;
    let old: VerdictConfig = serde_json::from_str(old).unwrap();
    assert_eq!((old.clone(), sha256_json(&old)), (VerdictConfig::default(), BEFORE.to_string()));
    assert!(serde_json::to_value(&old).unwrap().get("guard").is_none());
    let g = guard_rule();
    assert_eq!((g.guard, g.margin), (true, GUARD_MARGIN));
    assert_eq!(serde_json::to_value(&g).unwrap()["guard"], true);
    assert_ne!(sha256_json(&g), BEFORE);
}

#[test]
fn a_floor_without_calibration_keeps_the_hash_blocks_were_measured_under() {
    // The rule as written before floors could carry a binding: the same bytes, hence the same verdict_sha256.
    let old = r#"{"margin": 0.01, "alpha": 0.05, "min_pairs": 3, "max_pairs": 12, "shape_margins": {},
                  "boot_floors": {"decode@c1": {"sd": 0.01, "boots": 3}}, "gain_shapes": []}"#;
    let cfg: VerdictConfig = serde_json::from_str(old).unwrap();
    assert_eq!(sha256_json(&cfg), sha256_json(&serde_json::from_str::<serde_json::Value>(old).unwrap()));
    assert!(serde_json::to_value(&cfg).unwrap()["boot_floors"]["decode@c1"].get("calibration").is_none());
    // A binding reads back whole, changes the hash, and leaves the verdict's rule as it was.
    let bound = r#"{"sd": 0.01, "boots": 3, "calibration": {"statistic": "decode_tok_s", "class": "numerics",
        "shape_sha256": "sha256:s", "model": "m", "image_digest": "sha256:i", "tool_build": "b", "seed": "x",
        "blocks": 3, "blocks_sha256": "sha256:b"}}"#;
    let mut with = cfg.clone();
    with.boot_floors.insert("decode@c1".into(), serde_json::from_str(bound).unwrap());
    let back: VerdictConfig = serde_json::from_value(serde_json::to_value(&with).unwrap()).unwrap();
    assert_eq!(back, with);
    assert_ne!(sha256_json(&with), sha256_json(&cfg));
    assert_eq!(with.rule("decode@c1", true).unwrap(), cfg.rule("decode@c1", true).unwrap());
    with.boot_floors.get_mut("decode@c1").unwrap().calibration.as_mut().unwrap().blocks = 0;
    assert!(with.validate(&["decode@c1"]).unwrap_err().contains("calibration"));
}

#[test]
fn under_the_guard_step_time_decides_and_noisy_acceptance_never_blocks() {
    // Flat steps; tokens per step (and with them decode) swing ±10 % between arms, as forking greedy decode does.
    let noisy = [1.10, 0.85, 1.05];
    let mut x = arms(&VerdictConfig::default(), &steps(3, 1.0), &steps(3, 1.0));
    candidate_acceptance(&mut x, "decode@c4", &noisy);
    let flatness = run(&x).unwrap();
    assert_eq!((flatness.outcome, flatness.guard), (Outcome::More, None), "{}", terminal(&flatness));
    assert!(flatness.reasons[0].starts_with("decode@c4: tokens per step undecided after 3 pairs"));
    let mut x = arms(&guard_rule(), &steps(3, 1.0), &steps(3, 1.0));
    candidate_acceptance(&mut x, "decode@c4", &noisy);
    let v = run(&x).unwrap();
    let s = &v.shapes[1];
    assert_eq!(v.outcome, Outcome::Pass, "{}", terminal(&v));
    assert_eq!(
        (s.statistic, s.margin, s.decision.unwrap().decision),
        (Statistic::StepMsExStalls, 0.04, Decision::Flat)
    );
    assert_eq!(
        (s.acceptance.unwrap().decision, s.decode_rate.unwrap().decision),
        (Decision::Undecided, Decision::Undecided)
    );
    assert_eq!(v.guard, Some(Guard { margin: 0.04, source: GuardSource::Rule, blocks_margin: None }));
    assert_eq!(v.notes.len(), 1, "{:?}", v.notes);
    assert!(v.notes[0].starts_with("decode@c4: tokens per step undecided (-0.6"), "{:?}", v.notes);
    assert!(v.notes[0].contains("acceptance unresolved at this noise"), "{:?}", v.notes);
    assert!(
        terminal(&v).contains("\nrule: regression guard, margin 4.00 % (bench.verdict.guard)\n"),
        "{}",
        terminal(&v)
    );
    // A margin written beside the guard wins.
    let two: VerdictConfig = serde_json::from_value(json!({"guard": true, "margin": 0.02})).unwrap();
    let v = run(&arms(&two, &steps(3, 1.0), &steps(3, 1.0))).unwrap();
    assert_eq!((v.guard.unwrap().margin, v.shapes[0].margin), (0.02, 0.02));
    assert!(terminal(&v).contains("rule: regression guard, margin 2.00 % (bench.verdict.guard)"));
}

#[test]
fn under_the_guard_a_credible_loss_of_acceptance_or_decode_fails() {
    // Tokens per step 10 % down in every pair: steps flat, acceptance and decode rate regress.
    let mut x = arms(&guard_rule(), &steps(3, 1.0), &steps(3, 1.0));
    candidate_acceptance(&mut x, "decode@c4", &[0.90, 0.905, 0.895]);
    let v = run(&x).unwrap();
    assert_eq!((v.outcome, decisions(&v)), (Outcome::Fail, vec![Some(Decision::Flat); 2]), "{}", terminal(&v));
    assert!(v.reasons[0].starts_with("decode@c4: tokens per step fell -10.5"), "{:?}", v.reasons);
    assert!(v.reasons[0].contains("past the 4.00 % margin"), "{:?}", v.reasons);
    assert!(
        v.reasons[1].starts_with("decode@c4: decode rate (tokens per step over step time) fell -10.5"),
        "{:?}",
        v.reasons
    );
    // Steps 2.5 % slower and 2.5 % fewer tokens per step: each flat at 4 %, decode 5 % down is not.
    let mut x = arms(&guard_rule(), &steps(3, 1.0), &steps(3, 1.025));
    candidate_acceptance(&mut x, "decode@c4", &[0.975, 0.9752, 0.9748]);
    let v = run(&x).unwrap();
    let s = &v.shapes[1];
    assert_eq!((s.decision.unwrap().decision, s.acceptance.unwrap().decision), (Decision::Flat, Decision::Flat));
    assert_eq!((v.outcome, v.reasons.len()), (Outcome::Fail, 1), "{}", terminal(&v));
    assert!(
        v.reasons[0].starts_with("decode@c4: decode rate (tokens per step over step time) fell -5.0"),
        "{:?}",
        v.reasons
    );
}

#[test]
fn under_the_guard_a_candidate_only_frames_flag_warns_instead_of_refusing() {
    let flag = |cfg: &VerdictConfig| {
        let mut x = arms(cfg, &steps(3, 1.0), &steps(3, 1.0));
        by_name(&mut x, "candidate-0.json").shapes[0].flags = vec!["merged_outputs".into()];
        run(&x).unwrap()
    };
    let refused = flag(&VerdictConfig::default());
    assert_eq!(refused.outcome, Outcome::Fail);
    let v = flag(&guard_rule());
    assert_eq!((v.outcome, v.shapes[0].statistic), (Outcome::Pass, Statistic::DecodeTokS), "{}", terminal(&v));
    assert!(v.shapes[0].decode_rate.is_none(), "decode rate already decides");
    let said = "decode@c1: the candidate's frames carry merged_outputs, the base's do not";
    assert!(v.warnings.iter().any(|w| w == said), "{:?}", v.warnings);
    assert!(!v.warnings.iter().any(|w| w.starts_with("refuses a PASS")), "{:?}", v.warnings);
}

#[test]
fn the_guard_flag_lifts_a_flatness_rule_and_says_so() {
    let cfg = VerdictConfig {
        shape_margins: [("decode@c1".to_string(), 0.02), ("decode@c4".to_string(), 0.06)].into(),
        ..Default::default()
    };
    let x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    let guard = Options { guard: true, ..Default::default() };
    let v = verdict(&x, &guard).unwrap();
    assert_eq!(v.guard, Some(Guard { margin: 0.04, source: GuardSource::Flag, blocks_margin: Some(0.01) }));
    // Every margin at least the guard's: 2 % lifted, 6 % kept.
    assert_eq!(v.shapes.iter().map(|s| s.margin).collect::<Vec<_>>(), [0.04, 0.06]);
    let t = terminal(&v);
    assert!(
        t.contains(
            "\nrule: regression guard, margin 4.00 %, decode@c4 6.00 % (read with --guard; the blocks' rule: \
                    flat within 1.00 %)\n"
        ),
        "{t}"
    );
    assert!(to_markdown(&v).contains("rule: regression guard, margin 4.00 %"));
    let j = serde_json::to_value(&v).unwrap();
    assert_eq!(j["guard"], json!({"margin": 0.04, "source": "--guard", "blocks_margin": 0.01}));
    // Without the flag nothing says guard; a guard rule reads the same with or without it.
    let plain = run(&x).unwrap();
    assert!(!terminal(&plain).contains("rule:") && serde_json::to_value(&plain).unwrap()["guard"].is_null());
    let g = arms(&guard_rule(), &steps(3, 1.0), &steps(3, 1.0));
    assert_eq!(verdict(&g, &guard).unwrap(), run(&g).unwrap());
}

#[test]
fn class_numerics_under_the_guard_decides_on_decode_rate() {
    // A stronger drafter (e.g. drafting more tokens per step) slows each step (+15 %) while raising tokens per
    // step (+40 %), yielding a clear net decode gain (+21.7 %). Under `class numerics` + guard, decode rate
    // decides so the drafter passes as a gain instead of failing on step time.
    let mut x = arms(&guard_rule(), &steps(3, 1.0), &steps(3, 1.15));
    for i in &mut x {
        i.block.class = ChangeClass::Numerics;
    }
    candidate_acceptance(&mut x, "decode@c1", &[1.40, 1.40, 1.40]);
    candidate_acceptance(&mut x, "decode@c4", &[1.40, 1.40, 1.40]);
    let v = run(&x).unwrap();
    let s = &v.shapes[0];
    assert_eq!((s.statistic, s.statistic_reason.as_str()), (Statistic::DecodeTokS, "class numerics"));
    assert!(s.acceptance.is_none());
    assert!(s.decode_rate.is_none());
    assert_eq!(s.decision.unwrap().decision, Decision::Gain);
    assert_eq!(v.outcome, Outcome::Pass, "{}", terminal(&v));

    // A net decode regression past the 4 % guard margin still fails.
    let mut reg = arms(&guard_rule(), &steps(3, 1.0), &steps(3, 1.15));
    for i in &mut reg {
        i.block.class = ChangeClass::Numerics;
    }
    candidate_acceptance(&mut reg, "decode@c1", &[1.05, 1.05, 1.05]);
    candidate_acceptance(&mut reg, "decode@c4", &[1.05, 1.05, 1.05]);
    let vr = run(&reg).unwrap();
    assert_eq!(vr.outcome, Outcome::Fail, "{}", terminal(&vr));
}

#[test]
fn only_a_legacy_shapes_own_eviction_note_voids_it() {
    let mut b = block("base", 0, 1_000.0, &VerdictConfig::default(), [10.0, 10.0]);
    let note =
        |id: &str, n: u32| format!("{id}: {n} of 2 timed request(s) left over 10 % of the prompt: {EVICTION_NOTE}");
    let evicted = |id: &str| note(id, 1);
    // Another shape's note, a note that only quotes this one, and a shape that records `prefix` void nothing.
    b.shapes[1].prefix = Some(PrefixCheck { timed: 8, ..Default::default() });
    let notes = [evicted("decode@c10"), format!("x: {}", evicted("decode@c1")), evicted("decode@c4")];
    read_legacy_misses(&mut b, &notes);
    assert!(b.shapes.iter().all(|m| m.void.is_none()), "{:?}", b.shapes);
    read_legacy_misses(&mut b, &[evicted("decode@c1")]);
    assert!(b.shapes[0].void.as_deref().is_some_and(|w| w.starts_with("prefix_miss")), "{:?}", b.shapes[0]);
    assert!(b.shapes[1].void.is_none());
    // Shape `agent` never reads shape `agent: deep`'s note, in either order of the block's shapes.
    for order in [["agent", "agent: deep"], ["agent: deep", "agent"]] {
        let mut b = block("base", 0, 1_000.0, &VerdictConfig::default(), [10.0, 10.0]);
        (b.shapes[0].shape.id, b.shapes[1].shape.id) = (order[0].into(), order[1].into());
        read_legacy_misses(&mut b, &[evicted("agent: deep")]);
        for m in &b.shapes {
            assert_eq!(m.void.is_some(), m.shape.id == "agent: deep", "{:?}", b.shapes);
        }
    }
    // Every request missing, and a garbled or empty count, void too: an old note is never read as clean.
    for n in [
        note("decode@c1", 2),
        format!("decode@c1: x of 2 timed request(s): {EVICTION_NOTE}"),
        format!("decode@c1: {EVICTION_NOTE}"),
    ] {
        let mut b = block("base", 0, 1_000.0, &VerdictConfig::default(), [10.0, 10.0]);
        read_legacy_misses(&mut b, &[n]);
        assert!(b.shapes[0].void.is_some() && b.shapes[0].prefix.is_none(), "{:?}", b.shapes[0]);
    }
}

/// Makes one arm's cell void for a shape (its summary and numbers stay, as `measure` writes them).
fn void_cell(x: &mut [Input], arm: &str, k: usize, id: &str, why: &str) {
    let b = by_name(x, &format!("{arm}-{k}.json"));
    b.shapes.iter_mut().find(|m| m.shape.id == id).unwrap().void = Some(why.into());
}

#[test]
fn a_void_cell_drops_its_pair_and_is_visible_everywhere() {
    let cfg = VerdictConfig::default();
    // One base cell void at block 1 of three: two live pairs, short of the first look, so MORE.
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    void_cell(&mut x, "base", 1, "decode@c1", "after a retry the better attempt still shows bunched_frames");
    let v = run(&x).unwrap();
    assert_eq!(v.outcome, Outcome::More, "{}", terminal(&v));
    let s = v.shapes.iter().find(|s| s.id == "decode@c1").unwrap();
    assert_eq!((s.d.len(), s.void.base.clone()), (2, vec![1]), "{s:?}");
    assert!(s.void.candidate.is_empty(), "{s:?}");
    let t = terminal(&v);
    assert!(t.contains("dropped: decode@c1 block 1 (base void)"), "{t}");
    assert!(to_markdown(&v).contains("- decode@c1 block 1 (base void)"), "{}", to_markdown(&v));
    let j = serde_json::to_value(&v).unwrap();
    let s = j["shapes"].as_array().unwrap().iter().find(|s| s["id"] == "decode@c1").unwrap();
    assert_eq!((&s["void"]["base"], &s["void"]["candidate"]), (&json!([1]), &json!([])), "{s}");
    // The look counts the remaining pairs, so the first-look message says two.
    assert!(
        v.reasons.iter().any(|r| r.starts_with("decode@c1: 2 pairs, the first look comes at 3")),
        "{:?}",
        v.reasons
    );
}

#[test]
fn a_candidate_heavy_void_refuses_a_pass_and_equal_counts_do_not() {
    let cfg = VerdictConfig::default();
    let mut x = arms(&cfg, &steps(12, 1.0), &steps(12, 1.0));
    void_cell(&mut x, "candidate", 0, "decode@c1", "stall cost 4.20 % above the 1.00 % margin");
    let v = run(&x).unwrap();
    assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
    let s = v.shapes.iter().find(|s| s.id == "decode@c1").unwrap();
    assert_eq!(s.void.candidate, vec![0], "{s:?}");
    assert!(
        v.reasons.iter().any(|r| r.starts_with("decode@c1: the candidate voided 1 pair(s), the base 0")),
        "{:?}",
        v.reasons
    );
    // The same pair void in both arms: no candidate-heavy refusal; the comparison passes on the other looks.
    void_cell(&mut x, "base", 0, "decode@c1", "stall cost 4.20 % above the 1.00 % margin");
    let v = run(&x).unwrap();
    assert_eq!(v.outcome, Outcome::Pass, "{}", terminal(&v));
    assert!(terminal(&v).contains("dropped: decode@c1 block 0 (base, candidate void)"), "{}", terminal(&v));
}

#[test]
fn dropping_pairs_never_turns_a_fail_into_a_pass() {
    let cfg = VerdictConfig::default();
    // Every candidate pair 3 % slower; a void on one of them leaves five, still a regression.
    let mut x = arms(&cfg, &steps(6, 1.0), &steps(6, 1.03));
    void_cell(&mut x, "candidate", 2, "decode@c1", "bunched_frames");
    let v = run(&x).unwrap();
    assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
    assert!(v.reasons.iter().any(|r| r.starts_with("decode@c1: regression")), "{:?}", v.reasons);
}

#[test]
fn a_base_only_void_cannot_hide_the_candidates_regression() {
    let cfg = VerdictConfig::default();
    // Three flat pairs; the candidate's fourth is 30 % slower, and only the base's fourth cell is void.
    let mut x = arms(&cfg, &steps(4, 1.0), &steps(4, 1.0));
    candidate_steps(&mut x, "decode@c1", &[1.0, 1.0, 1.0, 1.30]);
    void_cell(&mut x, "base", 3, "decode@c1", "bunched_frames");
    let v = run(&x).unwrap();
    // The live three pairs are flat, but the dropped pair's numbers still refuse a PASS.
    assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
    assert!(terminal(&v).contains("dropped: decode@c1 block 3 (base void)"), "{}", terminal(&v));
    assert!(v.reasons.iter().any(|r| r.contains("dropped as void")), "{:?}", v.reasons);
}

#[test]
fn an_equal_count_both_void_cannot_hide_the_candidates_stalls() {
    let cfg = VerdictConfig::default();
    // Four flat pairs; the candidate's first cell carries 20 stalls, and both arms' first cells are void, so the
    // counts tie. The dropped cell's stalls still refuse a PASS.
    let mut x = arms(&cfg, &steps(4, 1.0), &steps(4, 1.0));
    summary_mut(by_name(&mut x, "candidate-0.json"), "decode@c1").stalls = 20;
    void_cell(&mut x, "base", 0, "decode@c1", "bunched_frames");
    void_cell(&mut x, "candidate", 0, "decode@c1", "bunched_frames");
    let v = run(&x).unwrap();
    assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
    assert!(v.reasons.iter().any(|r| r.contains("stalled 20") && r.contains("dropped as void")), "{:?}", v.reasons);
}

#[test]
fn a_void_cannot_hide_drift_its_arms_control_would_show() {
    let cfg = VerdictConfig::default();
    // Both arms run 30 % slower in their last three blocks; the pair ratios stay flat, but each arm's A/A drifts.
    // The live control reads the three flat live blocks and cannot run; the all-blocks shadow control can.
    let mut x = arms(&cfg, &steps(6, 1.0), &steps(6, 1.0));
    for arm in ["base", "candidate"] {
        arm_steps(&mut x, arm, "decode@c1", &[1.0, 1.0, 1.0, 1.30, 1.30, 1.30]);
    }
    for k in 3..6 {
        void_cell(&mut x, "base", k, "decode@c1", "bunched_frames");
        void_cell(&mut x, "candidate", k, "decode@c1", "bunched_frames");
    }
    let v = run(&x).unwrap();
    assert_eq!(v.outcome, Outcome::Void, "{}", terminal(&v));
    assert!(v.reasons.iter().any(|r| r.contains("A/A") && r.contains("drift")), "{:?}", v.reasons);
    assert!(terminal(&v).contains("dropped: decode@c1 block 3 (base, candidate void)"), "{}", terminal(&v));
}

#[test]
fn a_void_frames_flag_does_not_switch_the_shadow_to_decode_rate() {
    // A kernel comparison; the candidate's dropped pair trades 30 % slower steps for 30 % more tokens per step,
    // net decode flat. The base cell that voids is also the one whose frames carry bunched_frames; that void flag
    // is not evidence, so the shadow must stay on step time and refuse the PASS.
    let mut x = arms(&VerdictConfig::default(), &steps(4, 1.0), &steps(4, 1.0));
    kernel_blocks(&mut x);
    set_image(&mut x, "candidate", "sha256:b");
    let s = summary_mut(by_name(&mut x, "candidate-3.json"), "decode@c1");
    (s.step_ms, s.step_ms_ex_stalls) = (s.step_ms * 1.30, s.step_ms_ex_stalls * 1.30);
    s.tokens_per_step *= 1.30;
    by_name(&mut x, "base-3.json").shapes[0].flags = vec!["bunched_frames".into()];
    void_cell(&mut x, "base", 3, "decode@c1", "bunched_frames");
    let opts = Options {
        fidelity: Some(kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"))),
        ..Default::default()
    };
    let v = verdict(&x, &opts).unwrap();
    assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
    assert!(v.reasons.iter().any(|r| r.contains("dropped as void")), "{:?}", v.reasons);
}

#[test]
fn a_void_reduced_control_is_warned_on_a_pass() {
    let cfg = VerdictConfig::default();
    // Six blocks per arm; two of the base's are void for one shape, leaving four and halves of two, below the
    // three a same-arm control needs.
    let mut x = arms(&cfg, &steps(6, 1.0), &steps(6, 1.0));
    void_cell(&mut x, "base", 0, "decode@c1", "bunched_frames");
    void_cell(&mut x, "base", 1, "decode@c1", "bunched_frames");
    let v = run(&x).unwrap();
    assert_eq!(v.outcome, Outcome::Pass, "{}", terminal(&v));
    let w =
        v.warnings.iter().find(|w| w.starts_with("no same-arm control")).unwrap_or_else(|| panic!("{:?}", v.warnings));
    assert!(w.contains("base 4 non-void blocks (decode@c1)"), "{w}");
}

#[test]
fn an_all_void_candidate_fails_at_the_cap_instead_of_asking_forever() {
    let cfg = VerdictConfig::default();
    // Every candidate cell for one shape is void; at the physical cap there is no pair left to ask for.
    let mut x = arms(&cfg, &steps(12, 1.0), &steps(12, 1.0));
    for k in 0..12 {
        void_cell(&mut x, "candidate", k, "decode@c1", "bunched_frames");
    }
    let v = run(&x).unwrap();
    assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
    assert!(
        v.reasons.iter().any(|r| r.contains("measured") && r.contains("dropped") && r.contains("first look")),
        "{:?}",
        v.reasons
    );
    // The cap FAIL carries its own next step; a second `pairs:` note would contradict it (the legend also says
    // "all pairs:", so look at line starts).
    assert!(!terminal(&v).lines().any(|l| l.starts_with("pairs:")), "{}", terminal(&v));
}

/// Sets one arm's image digest on every block (the same-boot `one_image` check only refuses two known, differing
/// digests).
fn set_image(x: &mut [Input], arm: &str, digest: &str) {
    for i in x.iter_mut().filter(|i| i.block.arm == arm) {
        i.block.key.image_digest = Some(digest.into());
    }
}

/// A judged KL comparison of two identical records: one position at KL 0 and top-1 agreement 1, then override the
/// status and the candidate image the report names as the case needs.
fn kl_evidence(
    status: crate::schema::Status,
    thresholds: crate::kl::Thresholds,
    report_image: Option<&str>,
) -> FidelityEvidence {
    use crate::kl::{Alt, Item, PROMPT_LOGPROBS, Position, Record, SCHEMA, compare};
    let rec = |image: Option<&str>| Record {
        schema: SCHEMA.into(),
        image_digest: image.map(str::to_string),
        method: PROMPT_LOGPROBS.into(),
        corpus_sha256: "sha256:00".into(),
        top_logprobs: 5,
        items: vec![Item {
            id: "a".into(),
            category: "code".into(),
            positions: vec![Position {
                id: Some(1),
                text: Some("x".into()),
                logprob: Some(-0.1),
                top: vec![Alt { id: Some(1), text: Some("x".into()), logprob: 0.0 }],
            }],
        }],
        ..Default::default()
    };
    let mut c = compare(&rec(None), &rec(report_image), thresholds).unwrap();
    c.status = status;
    FidelityEvidence { path: "kl.json".into(), comparison: c }
}

fn kernel_blocks(x: &mut [Input]) {
    for i in x {
        i.block.class = ChangeClass::Kernel;
    }
}

fn judged() -> crate::kl::Thresholds {
    crate::kl::Thresholds { max_kl: Some(0.05), min_top1: Some(0.90), ..Default::default() }
}

#[test]
fn class_kernel_decides_on_step_time_and_reports_acceptance_apart() {
    // Flat steps; tokens per step swing ±15 % between the arms, as a forking kernel or a draft change can move it.
    let mut x = arms(&guard_rule(), &steps(3, 1.0), &steps(3, 1.0));
    kernel_blocks(&mut x);
    candidate_acceptance(&mut x, "decode@c4", &[1.10, 0.85, 1.05]);
    set_image(&mut x, "candidate", "sha256:b");
    let opts = Options {
        fidelity: Some(kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"))),
        ..Default::default()
    };
    let v = verdict(&x, &opts).unwrap();
    assert_eq!((v.class, v.outcome, v.speed), (ChangeClass::Kernel, Outcome::Pass, Some(Outcome::Pass)));
    let s = &v.shapes[1];
    assert_eq!(s.statistic, Statistic::StepMsExStalls);
    // Reported, never a blocker: the look is undecided and the outcome is still PASS.
    assert_eq!(s.acceptance.unwrap().decision, Decision::Undecided);
    assert!(s.decode_rate.is_some());
    assert!(v.notes.iter().all(|n| !n.contains("acceptance unresolved")), "{:?}", v.notes);
    let t = terminal(&v);
    assert!(t.contains("speed: PASS") && t.contains("fidelity: kl.json: PASS"), "{t}");
    let j = serde_json::to_value(&v).unwrap();
    assert_eq!((j["speed"].as_str(), j["fidelity"]["path"].as_str()), (Some("pass"), Some("kl.json")));
}

#[test]
fn a_raw_tier_fidelity_line_reads_lab_only() {
    let mut x = arms(&guard_rule(), &steps(3, 1.0), &steps(3, 1.0));
    kernel_blocks(&mut x);
    set_image(&mut x, "candidate", "sha256:b");
    let mut ev = kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"));
    ev.comparison.text_tier = Some(crate::session::Tier::Raw);
    let v = verdict(&x, &Options { fidelity: Some(ev), ..Default::default() }).unwrap();
    for text in [to_markdown(&v), terminal(&v)] {
        assert!(text.contains("candidate image sha256:b; raw tier, lab-only"), "{text}");
    }
}

#[test]
fn class_kernel_decode_rate_still_refuses_a_pass() {
    // Steps 2.5 % slower (flat at the 4 % guard margin), 2.5 % fewer tokens per step: decode rate 5 % down.
    let mut x = arms(&guard_rule(), &steps(3, 1.0), &steps(3, 1.025));
    kernel_blocks(&mut x);
    candidate_acceptance(&mut x, "decode@c4", &[0.975, 0.9752, 0.9748]);
    set_image(&mut x, "candidate", "sha256:b");
    let opts = Options {
        fidelity: Some(kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"))),
        ..Default::default()
    };
    let v = verdict(&x, &opts).unwrap();
    assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
    assert!(v.reasons.iter().any(|r| r.starts_with("decode@c4: decode rate")), "{:?}", v.reasons);
    assert!(v.reasons.iter().all(|r| !r.contains("tokens per step fell")), "{:?}", v.reasons);
}

#[test]
fn a_kernel_pass_needs_a_judged_report_bound_to_the_candidate_image() {
    let cfg = guard_rule();
    let three = || {
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        kernel_blocks(&mut x);
        set_image(&mut x, "candidate", "sha256:b");
        x
    };
    let gate = |x: &[Input], ev: Option<FidelityEvidence>| -> Verdict {
        verdict(x, &Options { fidelity: ev, ..Default::default() }).unwrap()
    };
    // A judged, passing report of the candidate's image: PASS, with speed apart.
    let good = gate(&three(), Some(kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"))));
    assert_eq!((good.outcome, good.speed), (Outcome::Pass, Some(Outcome::Pass)), "{}", terminal(&good));
    // Missing, unjudged, another image, no digest on either side, a failing status, a declaration whose numbers
    // breach its thresholds, and invalid thresholds: FAIL, speed still PASS.
    let cases: [(&str, Option<FidelityEvidence>); 14] = [
        ("needs a judged KL report", None),
        (
            "measured without thresholds",
            Some(kl_evidence(crate::schema::Status::Pass, Default::default(), Some("sha256:b"))),
        ),
        (
            "scored image sha256:c, but a paired candidate block ran sha256:b",
            Some(kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:c"))),
        ),
        ("names no candidate image digest", Some(kl_evidence(crate::schema::Status::Pass, judged(), None))),
        ("is FAIL under its thresholds", {
            let mut ev = kl_evidence(crate::schema::Status::Fail, judged(), Some("sha256:b"));
            ev.comparison.breaches = vec!["mean KL 0.2 nats above --max-kl 0.05".into()];
            Some(ev)
        }),
        ("mean KL 1.0000 nats above --max-kl 0.05", {
            let mut ev = kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"));
            ev.comparison.mean_kl = 1.0;
            ev.comparison.breaches.clear();
            Some(ev)
        }),
        ("at least 0", {
            let mut ev = kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"));
            ev.comparison.thresholds = crate::kl::Thresholds { max_kl: Some(-1.0), ..Default::default() };
            Some(ev)
        }),
        ("outside their ranges", {
            let mut ev = kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"));
            ev.comparison.mean_kl = f64::NAN;
            Some(ev)
        }),
        ("covers 0 positions", {
            let mut ev = kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"));
            ev.comparison.positions = 0;
            Some(ev)
        }),
        ("2 uncovered", {
            let mut ev = kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"));
            ev.comparison.uncovered = 2;
            Some(ev)
        }),
        ("above --max-tv", {
            let mut ev = kl_evidence(
                crate::schema::Status::Pass,
                crate::kl::Thresholds { max_tv: Some(0.05), ..Default::default() },
                Some("sha256:b"),
            );
            ev.comparison.mean_tv = Some(0.08);
            Some(ev)
        }),
        ("mean TV missing", {
            let mut ev = kl_evidence(
                crate::schema::Status::Pass,
                crate::kl::Thresholds { max_tv: Some(0.05), ..Default::default() },
                Some("sha256:b"),
            );
            ev.comparison.mean_tv = None;
            Some(ev)
        }),
        ("above --max-cvar1-tv", {
            let mut ev = kl_evidence(
                crate::schema::Status::Pass,
                crate::kl::Thresholds { max_cvar1_tv: Some(0.20), ..Default::default() },
                Some("sha256:b"),
            );
            ev.comparison.cvar1_tv = Some(0.35);
            ev.comparison.cvar1_tv_upper = Some(0.40);
            Some(ev)
        }),
        ("inconclusive top-k truncation", {
            let mut ev = kl_evidence(
                crate::schema::Status::Pass,
                crate::kl::Thresholds { max_tv: Some(0.01), ..Default::default() },
                Some("sha256:b"),
            );
            ev.comparison.mean_tv = Some(0.0);
            ev.comparison.mean_tv_upper = Some(0.10);
            Some(ev)
        }),
    ];
    for (needle, ev) in cases {
        let v = gate(&three(), ev);
        assert_eq!((v.outcome, v.speed), (Outcome::Fail, Some(Outcome::Pass)), "{needle}: {}", terminal(&v));
        assert!(v.reasons.iter().any(|r| r.contains(needle)), "{needle}: {:?}", v.reasons);
    }
    // A KL report judged cleanly by --max-tv + --max-cvar1-tv alone satisfies class kernel when upper bounds pass.
    let mut tv_ok = kl_evidence(
        crate::schema::Status::Pass,
        crate::kl::Thresholds { max_tv: Some(0.05), max_cvar1_tv: Some(0.25), ..Default::default() },
        Some("sha256:b"),
    );
    tv_ok.comparison.mean_tv = Some(0.02);
    tv_ok.comparison.mean_tv_upper = Some(0.03);
    tv_ok.comparison.cvar1_tv = Some(0.15);
    tv_ok.comparison.cvar1_tv_upper = Some(0.20);
    let v_tv = gate(&three(), Some(tv_ok));
    assert_eq!((v_tv.outcome, v_tv.speed), (Outcome::Pass, Some(Outcome::Pass)), "{}", terminal(&v_tv));
    // A candidate arm with no image digest cannot bind the report either.
    let mut x = three();
    for i in x.iter_mut().filter(|i| i.block.arm == "candidate") {
        i.block.key.image_digest = None;
    }
    let v = gate(&x, Some(kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"))));
    assert_eq!(v.outcome, Outcome::Fail);
    assert!(v.reasons.iter().any(|r| r.contains("name no image digest")), "{:?}", v.reasons);
    // One paired candidate block without a digest cannot bind it either, even though the other blocks name it.
    let mut x = three();
    by_name(&mut x, "candidate-1.json").key.image_digest = None;
    let v = gate(&x, Some(kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"))));
    assert_eq!((v.outcome, v.speed), (Outcome::Fail, Some(Outcome::Pass)), "{}", terminal(&v));
    assert!(
        v.reasons.iter().any(|r| r.contains("paired candidate block") && r.contains("no image digest")),
        "{:?}",
        v.reasons
    );
    // A speed MORE is never rewritten by a missing report: the loop still has a next pair.
    let mut x = arms(&cfg, &steps(2, 1.0), &steps(2, 1.0));
    kernel_blocks(&mut x);
    let v = verdict(&x, &Options::default()).unwrap();
    assert_eq!((v.outcome, v.speed), (Outcome::More, Some(Outcome::More)), "{}", terminal(&v));
    assert!(v.next.is_some());
    // For another class the report is shown and never changes the outcome.
    let x = arms(&VerdictConfig::default(), &steps(3, 1.0), &steps(3, 1.0));
    let opts = Options {
        fidelity: Some(kl_evidence(crate::schema::Status::Fail, Default::default(), None)),
        ..Default::default()
    };
    let v = verdict(&x, &opts).unwrap();
    assert_eq!((v.class, v.outcome, v.speed), (ChangeClass::Identical, Outcome::Pass, None));
    assert!(v.fidelity.is_some() && terminal(&v).contains("fidelity: kl.json: FAIL"), "{}", terminal(&v));
}

#[test]
fn the_verdict_prints_and_serializes() {
    let cfg = VerdictConfig::default();
    let v = run(&arms(&cfg, &steps(3, 1.0), &steps(3, 1.03))).unwrap();
    let t = terminal(&v);
    assert!(t.starts_with("verdict: base (3 blocks) against candidate (3 blocks), seed s, class identical"), "{t}");
    assert!(t.contains("\ndecode@c4 ") && t.contains("regression") && t.contains("outcome: FAIL"), "{t}");
    let md = to_markdown(&v);
    assert!(md.starts_with("# Verdict: FAIL") && md.contains("| decode@c1 | regression |"), "{md}");
    let j = serde_json::to_value(&v).unwrap();
    assert_eq!((j["outcome"].as_str(), j["design"].as_str()), (Some("fail"), Some("same_boot")));
    assert_eq!(j["shapes"][0]["decision"]["decision"], "regression");
}

#[test]
fn bound_boot_floor_calibration_is_enforced_across_boots() {
    let base_digest = "sha256:1111111111111111111111111111111111111111111111111111111111111111";
    let cand_digest = "sha256:2222222222222222222222222222222222222222222222222222222222222222";
    // Build a baseline template to read its shapes and exact shapes_sha256 / shape_sha256.
    let sample = arms(&VerdictConfig::default(), &steps(3, 1.0), &steps(3, 1.0));
    let shapes_cfg: Vec<&crate::schema::ShapeConfig> = sample[0].block.shapes.iter().map(|m| &m.shape).collect();
    let skip_steps = sample[0].block.skip_steps;
    let shapes_sha = sha256_json(&json!({"shapes": shapes_cfg, "skip_steps": skip_steps, "continuous_usage": true}));
    let model = sample[0].block.key.model.clone();
    let make_cal = |shape: &crate::schema::ShapeConfig, stat: Statistic, class: ChangeClass, digest: &str| {
        crate::schema::FloorCalibration {
            statistic: stat,
            class,
            shape_sha256: sha256_json(&json!({"shape": shape, "skip_steps": skip_steps, "continuous_usage": true})),
            model: model.clone(),
            image_digest: digest.into(),
            tool_build: "prev-build".into(),
            seed: "calib".into(),
            blocks: 3,
            blocks_sha256: "sha256:calib".into(),
        }
    };
    let make_blocks = |cfg: &VerdictConfig, base_img: Option<&str>| {
        let mut x = arms(cfg, &steps(3, 1.0), &steps(3, 1.0));
        for i in &mut x {
            i.block.key.shapes_sha256 = shapes_sha.clone();
            if i.block.arm == "base" {
                i.block.key.image_digest = base_img.map(str::to_string);
            } else {
                i.block.boot.as_mut().unwrap().id = "boot-2".into();
                i.block.key.image_digest = Some(cand_digest.into());
            }
        }
        x
    };
    let mut cfg = VerdictConfig::default();
    for s in &shapes_cfg {
        cfg.boot_floors.insert(
            s.id.clone(),
            crate::schema::BootFloor {
                sd: 0.0005,
                boots: 30,
                calibration: Some(make_cal(s, Statistic::StepMsExStalls, ChangeClass::Identical, base_digest)),
            },
        );
    }
    // Matching binding passes across boots.
    let v = run(&make_blocks(&cfg, Some(base_digest))).unwrap();
    assert_eq!((v.design, v.outcome), (Design::OneBootPerArm, Outcome::Pass), "{}", terminal(&v));

    // Each binding key mismatch voids the verdict, naming the mismatched key.
    let assert_void = |v: Verdict, key: &str| {
        assert_eq!(v.outcome, Outcome::Void, "{key}: {}", terminal(&v));
        assert!(v.reasons.iter().any(|r| r.contains(key)), "{key}: {:?}", v.reasons);
    };
    let mut bad_stat = cfg.clone();
    bad_stat.boot_floors.get_mut("decode@c1").unwrap().calibration.as_mut().unwrap().statistic = Statistic::DecodeTokS;
    assert_void(run(&make_blocks(&bad_stat, Some(base_digest))).unwrap(), "statistic");

    let mut bad_class = cfg.clone();
    bad_class.boot_floors.get_mut("decode@c1").unwrap().calibration.as_mut().unwrap().class = ChangeClass::Numerics;
    assert_void(run(&make_blocks(&bad_class, Some(base_digest))).unwrap(), "class");

    let mut bad_shape = cfg.clone();
    bad_shape.boot_floors.get_mut("decode@c1").unwrap().calibration.as_mut().unwrap().shape_sha256 =
        "sha256:wrong".into();
    assert_void(run(&make_blocks(&bad_shape, Some(base_digest))).unwrap(), "shape_sha256");

    let mut bad_model = cfg.clone();
    bad_model.boot_floors.get_mut("decode@c1").unwrap().calibration.as_mut().unwrap().model = "other-model".into();
    assert_void(run(&make_blocks(&bad_model, Some(base_digest))).unwrap(), "model");

    assert_void(run(&make_blocks(&cfg, Some(cand_digest))).unwrap(), "image_digest");
    assert_void(run(&make_blocks(&cfg, None)).unwrap(), "image_digest");

    // Same-boot runs do not use boot floors, so a mismatched cross-boot floor does not block them.
    let mut same_boot = arms(&bad_stat, &steps(3, 1.0), &steps(3, 1.0));
    for i in &mut same_boot {
        i.block.key.shapes_sha256 = shapes_sha.clone();
    }
    assert_eq!(run(&same_boot).unwrap().outcome, Outcome::Pass);
}

#[test]
fn auto_step_falls_back_on_flagged_frames_engine_step_refuses_multishape_and_markdown_aligns() {
    let cfg = VerdictConfig::default();
    let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    stamp_step_telemetry(&mut x);
    // Flagged frames on decode@c1 must fall back to DecodeTokS even under auto_step.
    by_name(&mut x, "candidate-0.json").shapes[0].flags = vec!["merged_outputs".into()];
    let v = run(&x).unwrap();
    assert!(v.auto_step);
    assert_eq!(v.shapes[0].statistic, Statistic::DecodeTokS);
    assert_eq!(v.shapes[1].statistic, Statistic::StepMsExStalls);

    // Multi-shape blocks cannot use block-wide --metric engine-step-ms.
    let err = verdict(&x, &Options { metric: Some(MetricOverride::EngineStepMs), ..Default::default() }).unwrap_err();
    assert!(err.contains("block-wide telemetry.step_ms"), "{err}");

    // Markdown table header and separator row have the same column count (13).
    let md = to_markdown(&v);
    let mut table_lines = md.lines().filter(|l| l.starts_with('|'));
    let header_cols = table_lines.next().unwrap().matches('|').count();
    let sep_cols = table_lines.next().unwrap().matches('|').count();
    assert_eq!(header_cols, sep_cols, "{md}");

    // Symmetric A/A drift catches a -3.5 % thermal slowdown even in 4 % guard mode.
    let guard_cfg = VerdictConfig { guard: true, margin: GUARD_MARGIN, ..VerdictConfig::default() };
    let mut slow_base = steps(3, 1.0);
    slow_base.extend(steps(3, 1.036));
    let v = run(&arms(&guard_cfg, &slow_base, &steps(6, 1.0))).unwrap();
    assert_eq!(v.outcome, Outcome::Void, "{}", terminal(&v));
    assert!(v.reasons.iter().any(|r| r.contains("base A/A")), "{:?}", v.reasons);
}

#[test]
fn auto_step_enforces_shape_acceptance_margin_and_stalls_use_observed_clocks() {
    let cfg = VerdictConfig::default();
    // 2 % tokens-per-step drop is past the 1 % shape margin (though inside 4 % GUARD_MARGIN):
    // under auto_step (NOT explicit --metric step-ms), class identical must still refuse PASS!
    let mut mild_drop = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    stamp_step_telemetry(&mut mild_drop);
    scale_candidate(&mut mild_drop, "decode@c1", Some(0.98), None);
    let v = run(&mild_drop).unwrap();
    assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
    assert!(v.reasons.iter().any(|r| r.contains("tokens per step")), "{:?}", v.reasons);

    // At c=16 on a batched engine (observed clocks=1), 21 excess stalls on candidate vs 0 on base must trip
    // the stall blocker instead of being hidden by dividing by c=16.
    let mut high_c = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
    for i in &mut high_c {
        i.block.shapes[1].shape.concurrency = 16;
        for p in &mut i.block.shapes[1].passes {
            if let Some(s) = p.stats.as_mut() {
                s.clocks = 1;
            }
        }
    }
    for k in 0..3 {
        let b = by_name(&mut high_c, &format!("candidate-{k}.json"));
        summary_mut(b, "decode@c4").stalls = 7;
        b.shapes[1].passes[0].stats.as_mut().unwrap().stalls = 7;
    }
    let stall_v = run(&high_c).unwrap();
    assert_eq!(stall_v.shapes[1].max_clocks, 1);
    assert_eq!(stall_v.outcome, Outcome::Fail, "{}", terminal(&stall_v));
    assert!(stall_v.reasons.iter().any(|r| r.contains("stalled 21 times")), "{:?}", stall_v.reasons);
}
