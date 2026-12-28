#[test]
fn an_expired_budget_drops_only_its_own_timeouts() {
    use crate::http::ApiError;
    let http = ApiError::Http { path: "/v1/x".into(), status: 400, category: "c".into(), body: String::new() };
    let (timeout, protocol) = (ApiError::Timeout("t".into()), ApiError::Protocol("p".into()));
    assert!(reported(false, &timeout) && reported(false, &http));
    assert!(!reported(true, &timeout));
    assert!(reported(true, &http) && reported(true, &protocol));
}

use super::*;

#[test]
fn tags_separate_every_coordinate() {
    let base = tag("s", 1, "decode@c4", 0, 0);
    assert_eq!(base, tag("s", 1, "decode@c4", 0, 0));
    let others = [tag("t", 1, "decode@c4", 0, 0), tag("s", 2, "decode@c4", 0, 0), tag("s", 1, "decode@c8", 0, 0)];
    let others = [others.as_slice(), &[tag("s", 1, "decode@c4", 1, 0), tag("s", 1, "decode@c4", 0, 1)]].concat();
    assert!(others.iter().all(|o| *o != base && o.len() == 16), "{base} {others:?}");
    // The separator keeps ("s", 11) and ("s1", 1) apart.
    assert_ne!(tag("s", 11, "x", 0, 0), tag("s1", 1, "x", 0, 0));
}

/// One pass at one stream: `doubles` of `gaps` step gaps nearest twice the median.
fn lone_pass(doubles: u32, gaps: u32) -> PassStats {
    PassStats {
        window_s: 3.0,
        gaps,
        step_ms: 10.0,
        step_ms_p50: 10.0,
        stalls: 0,
        step_ms_ex_stalls: 10.0,
        clocks: 1,
        missing_frames: 0.0,
        double_gaps: round6(f64::from(doubles) / f64::from(gaps)),
        lone_gaps: Some(gaps),
        bunched: 0.0,
        tokens_per_step: 2.0,
        tokens_per_step_exact: true,
        decode_tok_s_p50: 200.0,
        decode_in_window: true,
        decode_aggregate_tok_s: Some(200.0),
        tail_share: 0.05,
        ttft_s_p50: 0.05,
        gen_tokens: 2 * u64::from(gaps),
        frames: gaps + 1,
        stream_steps: u64::from(gaps),
    }
}

#[test]
fn a_window_under_half_a_streams_steps_is_short() {
    let pass = |gaps: u32, stream_steps: u64, clocks: u32| PassStats {
        gaps,
        stream_steps,
        clocks,
        ..lone_pass(0, gaps.max(1))
    };
    // 16 streams of 1,000 decode steps each: 900 steps together is enough, 300 is not.
    let (long, short) = (pass(900, 16_000, 1), pass(300, 16_000, 1));
    assert!(short_window(&[&long], 16, 0).is_none());
    let (p, share, window, steps) = short_window(&[&long, &short], 16, 0).unwrap();
    assert_eq!((p, window, steps), (1, 300, 1_000));
    assert!((share - 0.3).abs() < 1e-9, "{share}");
    // Two step clocks over one window count their steps per clock: 600 of 1,000.
    assert!(short_window(&[&pass(1_200, 16_000, 2)], 16, 0).is_none());
    // A pass measured before the step clock (no stream steps) is not judged.
    assert!(short_window(&[&pass(10, 0, 1)], 16, 0).is_none());
    // One stream of 40 steps with a window of 18: no window holds its first 16, so 18 of 24 is not short.
    assert!(short_window(&[&pass(18, 40, 1)], 1, 0).is_some());
    assert!(short_window(&[&pass(18, 40, 1)], 1, 16).is_none());
}

#[test]
fn skipped_frames_are_decided_on_the_pooled_share() {
    // A loaded host's one-stream passes (a live A/A, 277 gaps each): one pass at 1.81 %, the shape at 0.90 %.
    let scattered: Vec<PassStats> = [5, 2, 1, 2].map(|d| lone_pass(d, 277)).into();
    let refs: Vec<&PassStats> = scattered.iter().collect();
    assert!(refs.iter().any(|p| p.double_gaps > DOUBLE_SHARE));
    assert!(!frames_skipped(&refs));
    // A stream that skips in every pass.
    let skipping: Vec<PassStats> = [4, 3, 4, 3].map(|d| lone_pass(d, 277)).into();
    assert!(frames_skipped(&skipping.iter().collect::<Vec<_>>()));
    // No one-stream gaps: nothing to count.
    assert!(!frames_skipped(&[&lone_pass(0, 0)]));
    // Blocks measured before lone_gaps was recorded count every step gap.
    let old = PassStats { lone_gaps: None, ..lone_pass(3, 200) };
    assert_eq!(old.double_gap_counts(), (3.0, 200.0));
}

/// The default profile's measure workload is pinned: this slice adds `prompt_set` outside the workload, so the
/// workload hash of an unchanged profile must stay exactly where it was.
#[test]
fn the_default_profiles_measure_workload_sha_is_pinned() {
    use crate::http::{Client, Deadline};
    use crate::schema::TargetProfile;
    let profile: TargetProfile = serde_json::from_value(json!({"model": "m"})).unwrap();
    let client = Client::new("http://127.0.0.1:9/v1", "m", None, 1.0, Deadline::after(1.0)).unwrap();
    let ctx = Ctx::new(client, profile, false, None);
    let kept = crate::bench::prompts_for(&ctx.profile).unwrap();
    let w = crate::bench::fingerprint::measure(&ctx, &kept, ChangeClass::Identical);
    assert_eq!(w.sha256, "sha256:73624569d26d0ab897de9e81ef572f853567c75dfe0ba2c6fd5fc76ec0a9f992");
    let digest = crate::bench::specbench::consumed_sha256(&kept);
    assert_eq!(w.get("prompts.sha256").and_then(|v| v.as_str()), Some(digest.as_str()));
}

#[test]
fn a_dirty_or_unknown_build_proves_nothing() {
    for unproven in ["abc1234-dirty", "unknown", "UNKNOWN", ""] {
        assert!(build_unproven(unproven), "{unproven:?}");
    }
    assert!(!build_unproven("abc1234"));
}

#[test]
fn hashes_ignore_key_order() {
    let a: Value = serde_json::from_str(r#"{"b": 1, "a": {"y": 2, "x": [3, {"q": 1, "p": 0}]}}"#).unwrap();
    let b: Value = serde_json::from_str(r#"{"a": {"x": [3, {"p": 0, "q": 1}], "y": 2}, "b": 1}"#).unwrap();
    assert_eq!(sha256_json(&a), sha256_json(&b));
    assert_ne!(sha256_json(&a), sha256_json(&json!({"b": 1})));
}

/// Re-analyses a `--raw-out` file pass by pass with this build's estimator: `SONDE_LLM_REPLAY_FRAMES=<file>
/// [SONDE_LLM_REPLAY_SKIP=16] cargo test --lib replay_raw_frames -- --ignored --nocapture`.
#[test]
#[ignore = "reads the raw frames file named by SONDE_LLM_REPLAY_FRAMES"]
fn replay_raw_frames() {
    let Some(path) = std::env::var_os("SONDE_LLM_REPLAY_FRAMES") else { return };
    let skip = std::env::var("SONDE_LLM_REPLAY_SKIP").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
    let mut passes: BTreeMap<(String, u64), Vec<Value>> = BTreeMap::new();
    for line in std::fs::read_to_string(path).unwrap().lines() {
        let row: Value = serde_json::from_str(line).unwrap();
        let key = (row["shape"].as_str().unwrap().to_string(), row["pass"].as_u64().unwrap());
        passes.entry(key).or_default().push(row);
    }
    let nums = |v: &Value| -> Vec<f64> { v.as_array().into_iter().flatten().filter_map(Value::as_f64).collect() };
    for ((shape, p), rows) in passes {
        let done: Vec<crate::http::ApiResult<crate::http::Completion>> = rows
            .iter()
            .map(|r| {
                let frames = nums(&r["frames_s"]);
                let usage = crate::http::Usage { completion_tokens: r["gen_tokens"].as_u64(), ..Default::default() };
                Ok(crate::http::Completion {
                    finish: Some("length".into()),
                    done: true,
                    usage: Some(usage),
                    t_submit: r["submit_s"].as_f64().unwrap_or(0.0),
                    step_tokens: nums(&r["step_tokens"]).into_iter().map(|t| t as u64).collect(),
                    frame_times: frames.clone(),
                    step_times: frames,
                    ..Default::default()
                })
            })
            .collect();
        let max = rows.iter().filter_map(|r| r["gen_tokens"].as_u64()).min().unwrap_or(0);
        match pass::analyze(&done, max, skip, rows.len() as u32) {
            Ok(s) => println!(
                "{shape} pass {p}: step_ms {} p50 {} ex_stalls {} stalls {} gaps {} clocks {} missing {} double {} \
                 bunched {} tok/step {} decode {} in_window {} tail {}",
                s.step_ms,
                s.step_ms_p50,
                s.step_ms_ex_stalls,
                s.stalls,
                s.gaps,
                s.clocks,
                s.missing_frames,
                s.double_gaps,
                s.bunched,
                s.tokens_per_step,
                s.decode_tok_s_p50,
                s.decode_in_window,
                s.tail_share
            ),
            Err(e) => println!("{shape} pass {p}: {e}"),
        }
    }
}

#[test]
fn gpu_state_rows() {
    let csv = "0, Example GPU, 32607, 575.00, 312.40, 61, 2805, 14001, 0x0000000000000004\n\
               1, Example GPU, 32607, [N/A], [N/A], 40, 210, 405, [N/A]\n";
    let g = parse_gpu_state(csv).unwrap();
    assert_eq!((g[0].0.vram_mib, g[0].0.power_limit_w), (32607, Some(575.0)));
    let s = &g[0].1;
    assert_eq!((s.index, s.power_draw_w, s.temperature_c, s.sm_clock_mhz), (0, Some(312.4), Some(61.0), Some(2805.0)));
    assert_eq!(s.throttle_reasons.as_deref(), Some("0x0000000000000004"));
    assert_eq!((g[1].1.power_limit_w, g[1].1.throttle_reasons.as_deref()), (None, None));
    assert!(parse_gpu_state("0, x, 1\n").is_err());
}

#[test]
fn gpu_link_rows_fill_only_their_own_fields() {
    let state = "0, Example GPU, 32607, 575.00, 312.40, 61, 2805, 14001, 0x0000000000000004\n\
                 1, Example GPU, 32607, 600.00, 300.10, 60, 2805, 14001, [Not Supported]\n";
    let fresh = || parse_gpu_state(state).unwrap();
    // Any bracketed non-value is unknown, as [N/A] always was.
    assert_eq!(fresh()[1].1.throttle_reasons, None);
    let mut g = fresh();
    // Listed in reverse: rows join by index, not by order.
    let link = "1, GPU-1a, 00000000:03:00.0, [N/A], [Not Supported], [N/A], [Not Supported]\n\
                0, GPU-0a, 00000000:01:00.0, 500.10.01, P1, 5, 8\n";
    add_links(&mut g, link).unwrap();
    assert_eq!(
        (g[0].0.uuid.as_deref(), g[0].0.pci_bus_id.as_deref(), g[1].0.uuid.as_deref()),
        (Some("GPU-0a"), Some("00000000:01:00.0"), Some("GPU-1a"))
    );
    let s = &g[0].1;
    assert_eq!(
        (s.driver.as_deref(), s.pstate.as_deref(), s.pcie_gen, s.pcie_width),
        (Some("500.10.01"), Some("P1"), Some(5), Some(8))
    );
    let s = &g[1].1;
    assert_eq!((s.driver.as_deref(), s.pstate.as_deref(), s.pcie_gen, s.pcie_width), (None, None, None, None));
    // The state query's evidence is untouched.
    let old = fresh();
    assert_eq!(
        (g[0].1.power_limit_w, &g[0].1.throttle_reasons, g[0].0.vram_mib),
        (old[0].1.power_limit_w, &old[0].1.throttle_reasons, old[0].0.vram_mib)
    );
    // Error text instead of rows (a field nvidia-smi rejects), another GPU count, a short row: nothing changes.
    for bad in [
        "Field \"driver_version\" is not a valid field to query.\n",
        "0, GPU-0a, 00000000:01:00.0, 500.10.01, P1, 5, 8\n",
        "0, GPU-0a, 00000000:01:00.0, 500.10.01, P1, 5, 8\n1, GPU-1a, 00000000:03:00.0\n",
        // The right count, but another GPU or the same one twice.
        "0, GPU-0a, 00000000:01:00.0, 500.10.01, P1, 5, 8\n2, GPU-2a, 00000000:04:00.0, 500.10.01, P1, 5, 8\n",
        "0, GPU-0a, 00000000:01:00.0, 500.10.01, P1, 5, 8\n0, GPU-0a, 00000000:01:00.0, 500.10.01, P1, 5, 8\n",
    ] {
        let mut g = fresh();
        assert!(add_links(&mut g, bad).is_err(), "{bad}");
        assert_eq!(g, fresh());
    }
}

#[test]
fn toggle_arm_specs_parse_and_reject() {
    assert_eq!(
        parse_toggle_arms(&["a=1,b=2".into()]).unwrap(),
        vec![("a".into(), "1".into()), ("b".into(), "2".into())]
    );
    assert_eq!(
        parse_toggle_arms(&["a=1".into(), " b = 2 ".into()]).unwrap(),
        vec![("a".into(), "1".into()), ("b".into(), "2".into())]
    );
    assert!(parse_toggle_arms(&["a=1".into(), "a=2".into()]).unwrap_err().contains("twice"));
    assert!(parse_toggle_arms(&["novalue".into()]).unwrap_err().contains("NAME=VAL"));
    assert!(parse_toggle_arms(&["bad name=1".into()]).unwrap_err().contains("letters"));
}

#[test]
fn inboot_steps_alternate_one_candidate_and_share_a_side_for_a_matrix() {
    use crate::stats::rule::{ArmOrder, pair_order};
    let seed = "s";
    for block in 0..4u32 {
        let steps = inboot_steps(seed, block, "base", &["candidate".into()]);
        assert!(steps.iter().all(|s| s.measure), "{steps:?}");
        assert_eq!(steps.len(), 2, "{steps:?}");
        let base_first = pair_order(seed, block as usize) == ArmOrder::BaseFirst;
        if base_first {
            assert_eq!((steps[0].arm.as_str(), steps[1].arm.as_str()), ("base", "candidate"));
        } else {
            assert_eq!((steps[0].arm.as_str(), steps[1].arm.as_str()), ("candidate", "base"));
        }
    }
    let matrix = inboot_steps(seed, 0, "base", &["a".into(), "b".into()]);
    assert_eq!(matrix.iter().filter(|s| s.measure && s.arm == "base").count(), 1);
    assert!(matrix.iter().any(|s| !s.measure && s.arm == "base"));
    let base_at = matrix.iter().position(|s| s.measure && s.arm == "base").unwrap();
    let cand_at: Vec<usize> =
        matrix.iter().enumerate().filter(|(_, s)| s.candidate && s.measure).map(|(i, _)| i).collect();
    assert_eq!(cand_at.len(), 2);
    assert!(cand_at.iter().all(|i| *i < base_at) || cand_at.iter().all(|i| *i > base_at), "{matrix:?}");
}

#[test]
fn short_overlap_note_fires_only_for_a_short_concurrent_window() {
    assert!(short_overlap_note("s", 1, &[1.0], 5.0).is_none());
    assert!(short_overlap_note("s", 2, &[1.0], 0.0).is_none());
    assert!(short_overlap_note("s", 2, &[6.0], 5.0).is_none());
    let n = short_overlap_note("decode@c2", 2, &[6.0, 1.0], 5.0).unwrap();
    assert!(n.contains("increase answer_tokens"), "{n}");
    assert!(n.contains("1.000"), "{n}");
}
