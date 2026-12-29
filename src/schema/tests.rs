use super::*;

#[test]
fn overall_never_pass_without_pass() {
    assert_eq!(Counts::default().overall(), Status::Fail);
    let c = Counts { pass: 1, warn: 1, ..Default::default() };
    assert_eq!(c.overall(), Status::Warn);
    let c = Counts { pass: 3, skip: 2, ..Default::default() };
    assert_eq!(c.overall(), Status::Pass);
}

#[test]
fn a_report_groups_its_counts_by_need_category() {
    let mut f = Findings::new("check");
    f.add("a", "N08", Status::Pass, "");
    f.add("b", "N16,N04", Status::Warn, "");
    f.add("c", "N01", Status::Fail, "");
    f.add("d", "N99", Status::Skip, "");
    let r = GateReport::new("check", f.items, 1.0, false, None);
    let cats: Vec<(&str, Counts)> = r.by_category.iter().map(|g| (g.category.as_str(), g.counts)).collect();
    assert_eq!(
        cats,
        [
            ("agent", Counts { pass: 1, fail: 1, ..Default::default() }),
            ("hardware", Counts { warn: 1, ..Default::default() }),
            ("other", Counts { skip: 1, ..Default::default() }),
        ]
    );
    let lines: Vec<String> = r.terminal().lines().map(String::from).collect();
    assert_eq!(lines[lines.len() - 2], "by category: agent 1 pass 1 fail | hardware 1 warn | other 1 skip");
    assert!(lines[lines.len() - 1].starts_with("FAIL: 1 pass, 1 fail, 1 warn, 1 skip"));
    // The JSON carries the groups flat, and a report without them still parses.
    let v = serde_json::to_value(&r).unwrap();
    assert_eq!(
        v["by_category"][0],
        serde_json::json!({"category": "agent", "pass": 1, "fail": 1, "warn": 0, "skip": 0})
    );
    let mut old = v.clone();
    old.as_object_mut().unwrap().remove("by_category");
    assert!(serde_json::from_value::<GateReport>(old).unwrap().by_category.is_empty());
}

#[test]
fn profile_defaults_and_validation() {
    let p = TargetProfile::default();
    assert_eq!(p.concurrency, 4);
    assert_eq!(p.min_images, 32);
    assert_eq!(p.telemetry.swap_warn_limit(), DEFAULT_SWAP_WARN_MIB);
    assert!(p.validate().is_ok());
    let strict: TargetProfile = serde_json::from_value(serde_json::json!({"telemetry": {"swap_warn_mib": 0}})).unwrap();
    assert_eq!(strict.telemetry.swap_warn_limit(), 0);
    let mut q = p.clone();
    q.vision = Some(false);
    assert!(q.validate().is_err());
    let mut q = p.clone();
    q.cache_request.insert("temperature".into(), Value::from(1));
    assert!(q.validate().is_err());
    // Token IDs may be asked for on N04's pair only: elsewhere the probes own that field.
    let mut q = p.clone();
    q.cache_request.insert("return_token_ids".into(), Value::Bool(true));
    assert!(q.validate().is_ok() && !q.cache_identity_gate);
    q.effort_request.insert("return_token_ids".into(), Value::Bool(true));
    assert!(q.validate().unwrap_err().to_string().contains("effort_request"));
    let mut q = p.clone();
    q.client_request.extra.insert("stream".into(), Value::Bool(false));
    assert!(q.validate().is_err());
    let mut q = p.clone();
    q.bench.determinism_advisory = Some(" ".into());
    assert!(q.validate().unwrap_err().to_string().contains("determinism_advisory"));
    q.bench.determinism_advisory = Some("kernels not batch-invariant".into());
    assert!(q.validate().is_ok());
    let mut q = p.clone();
    q.cliff.deep_warm_ttft_ratio = 0.0;
    assert!(q.validate().is_err());
    let mut q = p.clone();
    q.cliff.deep_warm_ttft_max_s = Some(-1.0);
    assert!(q.validate().is_err());
    let mut q = p.clone();
    q.delegated_env.insert("LISTEN".into(), "port".into());
    assert!(q.validate().is_ok());
    q.delegated_env.insert("SLOTS".into(), "slots".into());
    assert!(q.validate().is_err());
    // The cache probes' thresholds are positive (and the replay floor no more than one).
    let mut q = p.clone();
    q.cache_max_drift = Some(-0.1);
    assert!(q.validate().is_err());
    let mut q = p.clone();
    q.cache_append_ttft_ratio = Some(0.0);
    assert!(q.validate().is_err());
    let mut q = p.clone();
    q.replay_cache_full_floor = Some(1.5);
    assert!(q.validate().is_err());
    q.replay_cache_full_floor = Some(1.0);
    assert!(q.validate().is_ok());
}

#[test]
fn yaml_tags_are_data() {
    let v = parse_data("a: 1\nb: !!js x\nc: [1, 2]\n").unwrap();
    assert_eq!(v["a"], 1);
    assert!(v["b"].is_object() || v["b"].is_string());
    assert!(parse_data("a: 1\na: 2\n").is_err());
}

#[test]
fn sweep_settings_are_validated() {
    let ok = |v: Value| {
        let p: TargetProfile = serde_json::from_value(serde_json::json!({"bench": v})).unwrap();
        p.validate().map_err(|e| e.to_string())
    };
    ok(serde_json::json!({"sweep": {}})).unwrap();
    ok(serde_json::json!({"sweep": {"levels": [2, 4], "min_stream_tok_s": 20}, "length_field": "min_tokens"})).unwrap();
    for (bad, needle) in [
        (serde_json::json!({"sweep": {"levels": [4, 2]}}), "increasing levels"),
        (serde_json::json!({"sweep": {"levels": []}}), "increasing levels"),
        (serde_json::json!({"sweep": {"levels": [0, 2]}}), "increasing levels"),
        (serde_json::json!({"sweep": {"max_tokens": 1}}), "max_tokens"),
        (serde_json::json!({"sweep": {"window_max_s": 10}}), "window_max_s"),
        (serde_json::json!({"sweep": {"sub_window_s": 30}}), "three sub_window_s"),
        (serde_json::json!({"sweep": {"rse": 0}}), "rse"),
        (serde_json::json!({"sweep": {"min_gain": 1.5}}), "min_gain"),
        (serde_json::json!({"sweep": {"ttft_p90_max_s": -1}}), "ttft_p90_max_s"),
        (serde_json::json!({"sweep": {"settle_s": -1}}), "settle_s"),
        (serde_json::json!({"length_field": "max_tokens"}), "bench.length_field"),
        (serde_json::json!({"length_field": ""}), "bench.length_field"),
    ] {
        let e = ok(bad.clone()).unwrap_err();
        assert!(e.contains(needle), "{bad}: {e}");
    }
    for typo in [serde_json::json!({"min_gian": 0.1}), serde_json::json!({"max_concurrency": 8})] {
        let p = serde_json::json!({"bench": {"sweep": typo}});
        assert!(serde_json::from_value::<TargetProfile>(p).is_err());
    }
}

#[test]
fn behaviour_settings_are_validated() {
    let ok = |v: Value| {
        let p: TargetProfile =
            serde_json::from_value(serde_json::json!({"behaviour": v})).map_err(|e| e.to_string())?;
        p.validate().map(|_| p.behaviour).map_err(|e| e.to_string())
    };
    let b = ok(serde_json::json!({})).unwrap();
    assert_eq!((b.count.streams, b.count.numbers, b.count.churn, b.count.min_exact), (4, 200, 2, None));
    assert_eq!((b.two_turn.streams, b.two_turn.turn1_tokens, b.two_turn.turn2_tokens), (4, 1024, 32));
    assert_eq!((b.decode_prefill.requests, b.decode_prefill.max_tokens), (4, 128));
    assert_eq!((b.repeat.rounds, b.repeat.streams, b.repeat.min_identical), (3, 4, None));
    ok(serde_json::json!({"count": {"streams": 12, "min_exact": 11}, "request": {"reasoning_effort": "none"}}))
        .unwrap();
    ok(serde_json::json!({"repeat": {"rounds": 5, "streams": 3, "min_identical": 4}})).unwrap();
    for (bad, needle) in [
        (serde_json::json!({"budget_s": 0}), "behaviour.budget_s"),
        (serde_json::json!({"count": {"streams": 1}}), "behaviour.count"),
        (serde_json::json!({"count": {"numbers": 0}}), "behaviour.count"),
        (serde_json::json!({"count": {"streams": 4, "min_exact": 5}}), "min_exact"),
        (serde_json::json!({"two_turn": {"turn1_tokens": 8}}), "behaviour.two_turn"),
        (serde_json::json!({"two_turn": {"streams": 2, "min_equal": 3}}), "min_equal"),
        (serde_json::json!({"two_turn": {"max_drift": -0.1}}), "max_drift"),
        (serde_json::json!({"decode_prefill": {"requests": 1}}), "behaviour.decode_prefill"),
        (serde_json::json!({"decode_prefill": {"min_agreement": 95}}), "min_agreement"),
        (serde_json::json!({"decode_prefill": {"max_mean_drift": -1}}), "max_mean_drift"),
        (serde_json::json!({"repeat": {"rounds": 1}}), "behaviour.repeat"),
        (serde_json::json!({"repeat": {"streams": 1}}), "behaviour.repeat"),
        (serde_json::json!({"repeat": {"rounds": 3, "min_identical": 4}}), "min_identical"),
        (serde_json::json!({"repeat": {"min_identical": 1}}), "min_identical"),
        (serde_json::json!({"request": {"temperature": 1}}), "temperature"),
        (serde_json::json!({"request": {"n": 2}}), "must not set n"),
        (serde_json::json!({"request": {"stop": ["\n"]}}), "must not set stop"),
        (serde_json::json!({"request": {"repetition_penalty": 1.1}}), "repetition_penalty"),
        (serde_json::json!({"request": {"ignore_eos": true}}), "ignore_eos"),
        (serde_json::json!({"request": {"stream": false}}), "behaviour.request"),
        (serde_json::json!({"request": {"return_token_ids": true}}), "behaviour.request"),
        (serde_json::json!({"count": {"strems": 4}}), "unknown field"),
    ] {
        let e = ok(bad.clone()).unwrap_err();
        assert!(e.contains(needle), "{bad}: {e}");
    }
}

#[test]
fn verdict_settings_are_validated() {
    let shapes = serde_json::json!([
        {"id": "decode@c4", "concurrency": 4, "context_tokens": 2000, "content": "prose"},
        {"id": "decode@c8", "concurrency": 8, "context_tokens": 2000, "content": "prose"}
    ]);
    let ok = |v: Value| {
        let p: TargetProfile =
            serde_json::from_value(serde_json::json!({"bench": {"shapes": shapes.clone(), "verdict": v}}))
                .map_err(|e| e.to_string())?;
        p.validate().map(|_| p.bench.verdict).map_err(|e| e.to_string())
    };
    let v = ok(serde_json::json!({})).unwrap();
    assert_eq!((v.margin, v.alpha, v.min_pairs, v.max_pairs, v.guard), (0.01, 0.05, 3, 12, false));
    assert!(v.gain_shapes.is_empty() && v.boot_floors.is_empty());
    // The guard's margin defaults wider; a margin written in the profile still wins.
    let g = ok(serde_json::json!({"guard": true, "shape_margins": {"decode@c8": 0.06}})).unwrap();
    assert_eq!((g.guard, g.margin, g.rule("decode@c8", false).unwrap().margin()), (true, GUARD_MARGIN, 0.06));
    assert_eq!(ok(serde_json::json!({"guard": true, "margin": 0.02})).unwrap().margin, 0.02);
    assert_eq!(ok(serde_json::json!({"guard": false})).unwrap(), VerdictConfig::default());
    let v = ok(serde_json::json!({
        "max_pairs": 16, "alpha": 0.1, "gain_shapes": ["decode@c4"],
        "shape_margins": {"decode@c8": 0.02}, "boot_floors": {"decode@c4": {"sd": 0.0024, "boots": 3}}
    }))
    .unwrap();
    for (bad, needle) in [
        (serde_json::json!({"margin": 0}), "bench.verdict.margin"),
        (serde_json::json!({"margin": 0.6}), "bench.verdict.margin"),
        (serde_json::json!({"margin": null}), "expected f64"),
        (serde_json::json!({"shape_margins": {"decode@c8": -0.01}}), "shape_margins"),
        (serde_json::json!({"boot_floors": {"decode@c4": {"sd": 0, "boots": 3}}}), "boot_floors"),
        (serde_json::json!({"boot_floors": {"decode@c4": {"sd": 0.002, "boots": 1}}}), "at least 2 boots"),
        (serde_json::json!({"max_pairs": 10}), "max_pairs {8, 12, 16, 24}"),
        (serde_json::json!({"min_pairs": 2}), "min_pairs {3, 4}"),
        (serde_json::json!({"alpha": 0.07}), "alpha {0.025, 0.05, 0.1}"),
        // Keys that match no shape are refused rather than silently falling back.
        (serde_json::json!({"shape_margins": {"decode@c16": 0.02}}), "names \"decode@c16\", which is no shape"),
        (serde_json::json!({"boot_floors": {"decode@C4": {"sd": 0.002, "boots": 3}}}), "boot_floors names"),
        (serde_json::json!({"gain_shapes": ["decode@c2"]}), "gain_shapes names \"decode@c2\""),
        (serde_json::json!({"gain_shapes": ["decode@c4", "decode@c4"]}), "twice"),
        // Phase 1 settings: a bare floor without its boot count, and the boolean gain requirement.
        (serde_json::json!({"boot_floors": {"decode@c4": 0.0024}}), "expected struct BootFloor"),
        (serde_json::json!({"require_gain": true}), "unknown field `require_gain`"),
    ] {
        let e = ok(bad.clone()).unwrap_err();
        assert!(e.contains(needle), "{bad}: {e}");
    }
    assert!(serde_json::from_value::<TargetProfile>(serde_json::json!({"bench": {"verdict": {"marg": 1}}})).is_err());

    // A shape's own margin, and its floor only across boots, inflated to its upper bound.
    let same = v.rule("decode@c8", false).unwrap();
    assert_eq!((same.margin(), same.boot_floor(), same.max_pairs()), (0.02, 0.0, 16));
    let across = v.rule("decode@c4", true).unwrap().boot_floor();
    assert!((across / 0.0024 - 4.415).abs() < 0.01, "{across}");
    assert_eq!(v.rule("decode@c4", false).unwrap().margin(), 0.01);
    assert!(v.rule("decode@c8", true).unwrap_err().contains("no floor for shape \"decode@c8\""));
    // 0.24 % from three boots bounds at 1.06 %, which alone fills a 1 % margin; from thirty boots it does not.
    let notes = v.never_flat();
    assert!(notes.len() == 1 && notes[0].starts_with("decode@c4: its boot floor (0.24 % from 3 boots"), "{notes:?}");
    let mut many = v.clone();
    many.boot_floors.insert("decode@c4".into(), BootFloor { sd: 0.0024, boots: 30, calibration: None });
    assert!(many.never_flat().is_empty(), "{:?}", many.never_flat());
}

#[test]
fn shape_settings_are_validated() {
    let ok = |v: Value| {
        let p: TargetProfile = serde_json::from_value(serde_json::json!({"bench": v})).map_err(|e| e.to_string())?;
        p.validate().map(|_| p.bench).map_err(|e| e.to_string())
    };
    let shape = |extra: Value| {
        let mut s =
            serde_json::json!({"id": "decode@c4", "concurrency": 4, "context_tokens": 2000, "content": "prose"});
        for (k, v) in extra.as_object().unwrap() {
            s[k] = v.clone();
        }
        s
    };
    let b = ok(serde_json::json!({"shapes": [shape(serde_json::json!({}))]})).unwrap();
    let s = &b.shapes[0];
    assert_eq!(
        (s.answer_tokens, s.passes, s.content, b.skip_steps, b.continuous_usage),
        (1024, 4, ContentKind::Prose, 16, false)
    );
    for (bad, needle) in [
        (
            serde_json::json!({"shapes": [shape(serde_json::json!({})), shape(serde_json::json!({}))]}),
            "empty or repeated",
        ),
        (serde_json::json!({"shapes": [shape(serde_json::json!({"id": " "}))]}), "empty or repeated"),
        (serde_json::json!({"shapes": [shape(serde_json::json!({"concurrency": 0}))]}), "concurrency"),
        (serde_json::json!({"shapes": [shape(serde_json::json!({"answer_tokens": 16}))]}), "answer_tokens"),
        (serde_json::json!({"shapes": [shape(serde_json::json!({"passes": 1}))]}), "passes"),
        (
            serde_json::json!({"shapes": [shape(serde_json::json!({"request": {"max_tokens": 8}}))]}),
            "reserved field max_tokens",
        ),
        (serde_json::json!({"skip_steps": 0}), "skip_steps"),
        (serde_json::json!({"shapes": [shape(serde_json::json!({"content": "tables"}))]}), "unknown variant"),
        (serde_json::json!({"shapes": [shape(serde_json::json!({"pases": 8}))]}), "unknown field"),
    ] {
        let e = ok(bad.clone()).unwrap_err();
        assert!(e.contains(needle), "{bad}: {e}");
    }
}

#[test]
fn unknown_profile_field_is_refused() {
    let v = parse_data("{\"concurency\": 4}").unwrap();
    assert!(serde_json::from_value::<TargetProfile>(v).is_err());
}

#[test]
fn script_result_round_trips_and_validates() {
    let raw = serde_json::json!({
        "schema": SCRIPT_RESULT_SCHEMA,
        "candidate": "cand-a",
        "baseline": "base-a",
        "input_digest": "sha256:abcd",
        "metrics": [
            {"name": "decode_tok_s", "value": 92.4, "unit": "tok/s", "direction": "higher", "n": 100, "correctness": true},
            {"name": "ttft_ms", "value": 41.2, "unit": "ms", "direction": "lower"}
        ]
    });
    let parsed = ScriptResult::parse(&serde_json::to_vec(&raw).unwrap()).unwrap();
    assert_eq!(parsed.candidate, "cand-a");
    assert_eq!(parsed.baseline.as_deref(), Some("base-a"));
    assert_eq!(parsed.metrics.len(), 2);
    assert_eq!(parsed.metrics[0].direction, MetricDirection::Higher);
    assert_eq!(parsed.metrics[1].direction, MetricDirection::Lower);
    assert!(!parsed.has_correctness_failure());

    let mut failing = parsed.clone();
    failing.metrics[1].correctness = Some(false);
    assert!(failing.has_correctness_failure());

    for (bad, needle) in [
        (
            serde_json::json!({"schema": "other/v1", "candidate": "a", "metrics": [{"name": "x", "value": 1.0, "unit": "u", "direction": "higher"}]}),
            "expected \"sonde-llm/script-result/v1\"",
        ),
        (
            serde_json::json!({"schema": SCRIPT_RESULT_SCHEMA, "candidate": " ", "metrics": [{"name": "x", "value": 1.0, "unit": "u", "direction": "higher"}]}),
            "candidate must be non-empty",
        ),
        (
            serde_json::json!({"schema": SCRIPT_RESULT_SCHEMA, "candidate": "a", "baseline": "", "metrics": [{"name": "x", "value": 1.0, "unit": "u", "direction": "higher"}]}),
            "baseline must be non-empty",
        ),
        (
            serde_json::json!({"schema": SCRIPT_RESULT_SCHEMA, "candidate": "a", "input_digest": " ", "metrics": [{"name": "x", "value": 1.0, "unit": "u", "direction": "higher"}]}),
            "input_digest must be non-empty",
        ),
        (serde_json::json!({"schema": SCRIPT_RESULT_SCHEMA, "candidate": "a", "metrics": []}), "must not be empty"),
        (
            serde_json::json!({"schema": SCRIPT_RESULT_SCHEMA, "candidate": "a", "metrics": [{"name": "", "value": 1.0, "unit": "u", "direction": "higher"}]}),
            "name must be non-empty",
        ),
        (
            serde_json::json!({"schema": SCRIPT_RESULT_SCHEMA, "candidate": "a", "metrics": [{"name": "x", "value": 1.0, "unit": " ", "direction": "higher"}]}),
            "unit must be non-empty",
        ),
        (
            serde_json::json!({"schema": SCRIPT_RESULT_SCHEMA, "candidate": "a", "metrics": [{"name": "x", "value": 1.0, "unit": "u", "direction": "higher"}, {"name": "x", "value": 2.0, "unit": "u", "direction": "lower"}]}),
            "duplicate metric name",
        ),
        (
            serde_json::json!({"schema": SCRIPT_RESULT_SCHEMA, "candidate": "a", "metrics": [{"name": "x", "value": 1.0, "unit": "u", "direction": "sideways"}]}),
            "unknown variant",
        ),
        (
            serde_json::json!({"schema": SCRIPT_RESULT_SCHEMA, "candidate": "a", "extra": 1, "metrics": [{"name": "x", "value": 1.0, "unit": "u", "direction": "higher"}]}),
            "unknown field",
        ),
    ] {
        let err = ScriptResult::parse(&serde_json::to_vec(&bad).unwrap()).unwrap_err();
        assert!(err.contains(needle), "{bad}: {err}");
    }

    let mut nan_res = parsed.clone();
    nan_res.metrics[0].value = f64::NAN;
    assert!(nan_res.validate().unwrap_err().contains("finite"));
}

#[test]
fn anthropic_path_rejects_authority_or_scheme_injection() {
    for bad in [
        "@evil.example/v1/messages",
        "//evil.example/v1/messages",
        "http://evil.example/m",
        "/v1/../../internal",
        "/v1/m\nx",
    ] {
        let p = TargetProfile {
            anthropic: Some(AnthropicConfig { path: bad.into(), ..Default::default() }),
            ..Default::default()
        };
        let err = p.validate().unwrap_err().to_string();
        assert!(err.contains("anthropic.path"), "{bad:?}: {err}");
    }
    let ok = TargetProfile {
        anthropic: Some(AnthropicConfig { path: "/v1/messages".into(), ..Default::default() }),
        ..Default::default()
    };
    assert!(ok.validate().is_ok());
}
