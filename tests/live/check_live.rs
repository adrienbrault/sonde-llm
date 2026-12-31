//! Live/replay layer against the mock server: a healthy server passes, every injected fault is caught by the
//! check that owns it, and no N13 false-PASS path of the Python r2 review survives.

use super::common;

use common::{Mode, healthy_profile, profile, start, status_of};
use serde_json::json;
use sonde_llm::check::{Ctx, Probe, cache_usage, reasoning_history, run_live, run_probe};
use sonde_llm::schema::{Findings, Status};

fn mode(faults: &[&'static str]) -> Mode {
    Mode { faults: faults.to_vec(), prefill_us_per_token: 30, ..Default::default() }
}

async fn live(m: Mode, auto: bool, p: serde_json::Value) -> Vec<sonde_llm::schema::Finding> {
    let server = start(m).await;
    let ctx = Ctx::new(common::client(&server, 120.0), profile(p), auto, Some(server.state.mode.max_model_len));
    run_live(&ctx).await
}

fn show(fs: &[sonde_llm::schema::Finding]) -> String {
    fs.iter().map(|f| format!("{} {} {}", f.status, f.id, f.detail.replace('\n', " | "))).collect::<Vec<_>>().join("\n")
}

#[tokio::test(flavor = "multi_thread")]
async fn healthy_server_passes_every_live_check() {
    let fs = live(mode(&[]), false, healthy_profile()).await;
    let bad: Vec<_> = fs.iter().filter(|f| f.status != Status::Pass).collect();
    assert!(bad.is_empty(), "{}", show(&fs));
    for id in [
        "raw-paris",
        "raw-apollo",
        "raw-fib",
        "chat-mult",
        "stop-sequence",
        "sampling-sanity",
        "image-read",
        "image-history",
        "image-ingest",
        "prefix-cache",
        "effort-and-reasoning",
        "tools-json",
        "tools-stream",
        "tools-literal-tags",
        "tools-repetitive-write",
        "reasoning-history",
        "stream-usage",
        "long-visible-answer",
    ] {
        assert!(status_of(&fs, id).is_some(), "missing {id}\n{}", show(&fs));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn each_fault_fails_its_check() {
    let cases: &[(&[&'static str], &[&str])] = &[
        (&["bad_fib"], &["raw-fib"]),
        (&["degenerate"], &["chat-mult", "long-visible-answer"]),
        (&["wrong_image"], &["image-read"]),
        (&["image_cap_4"], &["image-history"]),
        (&["no_cached_tokens"], &["prefix-cache"]),
        (&["tools_as_text"], &["tools-json", "tools-stream"]),
        (&["strip_tag_literal"], &["tools-literal-tags"]),
        (&["tag_literal_breaks_call"], &["tools-literal-tags"]),
        (&["repetitive_write_aborts"], &["tools-repetitive-write"]),
        (&["repetitive_write_loops"], &["tools-repetitive-write"]),
        (&["reasoning_leak"], &["effort-and-reasoning", "long-visible-answer"]),
        (&["ignored_effort"], &["effort-and-reasoning"]),
        (&["no_stream_usage"], &["stream-usage"]),
        (&["truncated_sse"], &["stream-usage"]),
        (&["no_reasoning"], &["effort-and-reasoning", "long-visible-answer"]),
        (&["strip_reasoning"], &["reasoning-history"]),
    ];
    let results = futures_util::future::join_all(
        cases
            .iter()
            .map(|&(faults, ids)| async move { (faults, ids, live(mode(faults), false, healthy_profile()).await) }),
    )
    .await;
    for (faults, ids, fs) in results {
        for id in ids {
            let f = status_of(&fs, id).unwrap_or_else(|| panic!("{faults:?}: no {id} row\n{}", show(&fs)));
            assert_eq!(f.status, Status::Fail, "{faults:?}: {id}\n{}", show(&fs));
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_messages_route_is_checked_only_when_declared_and_each_fault_fails_its_row() {
    let ids = ["messages-thinking", "messages-tool-use", "messages-cache-read"];
    let mut p = healthy_profile();
    p["anthropic"] = json!({"cache_tokens": 512});
    let mut p_no_think = p.clone();
    p_no_think["anthropic"]["thinking"] = json!(false);
    let (fs_none, fs_ok, fs_no_think, fs_tool, fs_cache, fs_opt) = tokio::join!(
        live(mode(&[]), false, healthy_profile()),
        live(mode(&[]), false, p.clone()),
        live(mode(&["messages_no_thinking"]), false, p.clone()),
        live(mode(&["messages_tool_text"]), false, p.clone()),
        live(mode(&["messages_no_cache_read"]), false, p),
        live(mode(&["messages_no_thinking"]), false, p_no_think),
    );
    assert!(ids.iter().all(|id| status_of(&fs_none, id).is_none()), "{}", show(&fs_none));
    for id in ids {
        assert_eq!(status_of(&fs_ok, id).map(|f| f.status), Some(Status::Pass), "{id}\n{}", show(&fs_ok));
    }
    assert!(status_of(&fs_ok, "messages-cache-read").unwrap().detail.contains("cache_read_input_tokens"));
    for (fault, id, fs) in [
        ("messages_no_thinking", "messages-thinking", fs_no_think),
        ("messages_tool_text", "messages-tool-use", fs_tool),
        ("messages_no_cache_read", "messages-cache-read", fs_cache),
    ] {
        assert_eq!(status_of(&fs, id).unwrap().status, Status::Fail, "{fault}\n{}", show(&fs));
    }
    // A model without reasoning declares it; no thinking block is then required.
    assert_eq!(status_of(&fs_opt, "messages-thinking").unwrap().status, Status::Pass, "{}", show(&fs_opt));
}

#[tokio::test(flavor = "multi_thread")]
async fn auto_mode_reports_capabilities_without_false_fails() {
    let (fs_default, fs_all, fs_none, fs_chat) = tokio::join!(
        live(mode(&[]), true, json!({})),
        live(Mode { rule: "all", ..mode(&[]) }, true, json!({})),
        live(Mode { rule: "none", ..mode(&[]) }, true, json!({})),
        live(mode(&["no_tools", "no_completions"]), true, json!({})),
    );
    assert!(fs_default.iter().all(|f| f.status != Status::Fail), "{}", show(&fs_default));
    assert_eq!(status_of(&fs_default, "effort-and-reasoning").unwrap().status, Status::Skip);
    assert_eq!(status_of(&fs_default, "reasoning-history").unwrap().status, Status::Pass, "{}", show(&fs_default));
    let rh = status_of(&fs_default, "reasoning-history").unwrap();
    assert!(rh.detail.contains("observed history rule: after_last_user"), "{}", rh.detail);
    // No profile, no declared rule: a template that keeps every turn's reasoning is observed, not flagged.
    let rh = status_of(&fs_all, "reasoning-history").unwrap();
    assert_eq!(rh.status, Status::Pass, "{}", rh.detail);
    assert!(rh.detail.contains("observed history rule: all"), "{}", rh.detail);
    // The current tool loop still has to render.
    assert_eq!(status_of(&fs_none, "reasoning-history").unwrap().status, Status::Fail, "{}", show(&fs_none));
    // A chat-only server without tools: SKIP, not FAIL.
    assert_eq!(status_of(&fs_chat, "tools-json").unwrap().status, Status::Skip, "{}", show(&fs_chat));
    assert_eq!(status_of(&fs_chat, "raw-paris").unwrap().status, Status::Skip, "{}", show(&fs_chat));
    assert_eq!(status_of(&fs_chat, "stop-sequence").unwrap().status, Status::Skip, "{}", show(&fs_chat));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_sequence_ends_the_answer_where_it_starts() {
    let leak_tasks: Vec<_> = ["stop_leak", "stop_partial", "stop_ignored"]
        .into_iter()
        .flat_map(|fault| {
            [false, true].into_iter().map(move |auto| async move {
                let p = if auto { json!({}) } else { healthy_profile() };
                (fault, live(mode(&[fault]), auto, p).await)
            })
        })
        .collect();
    let (fs_ok, leak_results, fs_skip_prof, fs_skip_auto, fs_nocomp) = tokio::join!(
        live(mode(&[]), false, healthy_profile()),
        futures_util::future::join_all(leak_tasks),
        live(mode(&["stop_skipped"]), false, healthy_profile()),
        live(mode(&["stop_skipped"]), true, json!({})),
        live(mode(&["no_completions"]), false, healthy_profile()),
    );
    let f = status_of(&fs_ok, "stop-sequence").unwrap();
    assert_eq!(f.status, Status::Pass, "{}", f.detail);
    assert!(f.detail.contains("brown fox"), "{}", f.detail);
    // A drafter's accepted tokens past the match, the start of the stop sequence itself, or a server ignoring `stop`:
    // anything at or after the stop sequence fails, in either mode.
    for (fault, fs) in leak_results {
        let f = status_of(&fs, "stop-sequence").unwrap();
        assert_eq!(f.status, Status::Fail, "{fault}: {}", f.detail);
        assert!(f.detail.contains("at or after the stop sequence"), "{fault}: {}", f.detail);
    }
    // A model that never writes the stop sequence ran on through no fault of the server: soft, never a leak.
    for (auto, fs) in [(false, fs_skip_prof), (true, fs_skip_auto)] {
        let f = status_of(&fs, "stop-sequence").unwrap();
        assert_eq!(f.status, if auto { Status::Warn } else { Status::Fail }, "{}", f.detail);
        assert!(f.detail.contains("without writing it"), "{}", f.detail);
    }
    // A profile that declares the raw route: missing, it fails.
    let fs = fs_nocomp;
    assert_eq!(status_of(&fs, "stop-sequence").unwrap().status, Status::Fail, "{}", show(&fs));
}

#[tokio::test(flavor = "multi_thread")]
async fn sampling_sanity_checks_greedy_unseeded_and_seeded_regimes() {
    let (fs_ok, fs_stuck_prof, fs_stuck_auto, fs_degen, fs_greedy_drift, fs_seed_ign) = tokio::join!(
        live(mode(&[]), false, healthy_profile()),
        live(mode(&["sampling_stuck_greedy"]), false, healthy_profile()),
        live(mode(&["sampling_stuck_greedy"]), true, json!({})),
        live(mode(&["sampling_degenerate"]), false, healthy_profile()),
        live(mode(&["sampling_greedy_drift"]), false, healthy_profile()),
        live(mode(&["sampling_seed_ignored"]), false, healthy_profile()),
    );
    let ok = status_of(&fs_ok, "sampling-sanity").unwrap();
    assert_eq!(ok.status, Status::Pass, "{}", ok.detail);
    assert!(ok.detail.contains("T=0 matched") && ok.detail.contains("seed=42 matched"), "{}", ok.detail);

    let stuck_p = status_of(&fs_stuck_prof, "sampling-sanity").unwrap();
    assert_eq!(stuck_p.status, Status::Fail, "{}", stuck_p.detail);
    assert!(stuck_p.detail.contains("stuck greedy"), "{}", stuck_p.detail);

    let stuck_a = status_of(&fs_stuck_auto, "sampling-sanity").unwrap();
    assert_eq!(stuck_a.status, Status::Warn, "{}", stuck_a.detail);

    let degen = status_of(&fs_degen, "sampling-sanity").unwrap();
    assert_eq!(degen.status, Status::Fail, "{}", degen.detail);
    assert!(degen.detail.contains("degenerate repetition"), "{}", degen.detail);

    let gdrift = status_of(&fs_greedy_drift, "sampling-sanity").unwrap();
    assert_eq!(gdrift.status, Status::Warn, "{}", gdrift.detail);
    assert!(gdrift.detail.contains("T=0 differed"), "{}", gdrift.detail);

    let sign = status_of(&fs_seed_ign, "sampling-sanity").unwrap();
    assert_eq!(sign.status, Status::Warn, "{}", sign.detail);
    assert!(sign.detail.contains("seed=42 differed"), "{}", sign.detail);
}

async fn n13_with_budget(m: Mode, p: serde_json::Value, budget_s: f64) -> sonde_llm::schema::Finding {
    let server = start(m).await;
    let ctx = Ctx::new(common::client(&server, budget_s), profile(p), false, None);
    let mut f = Findings::new("live");
    reasoning_history::run(&ctx, &mut f).await;
    assert_eq!(f.items.len(), 1, "exactly one N13 row");
    if std::env::var_os("SONDE_LLM_TEST_VERBOSE").is_some() {
        eprintln!("--- {:?}: {}\n{}\n", server.state.mode.faults, f.items[0].status, f.items[0].detail);
    }
    f.items.remove(0)
}

async fn n13(m: Mode, p: serde_json::Value) -> sonde_llm::schema::Finding {
    n13_with_budget(m, p, 60.0).await
}

#[tokio::test(flavor = "multi_thread")]
async fn n13_closes_every_r2_false_pass() {
    let p = healthy_profile();
    let ok = n13(mode(&[]), p.clone()).await;
    assert_eq!(ok.status, Status::Pass, "{}", ok.detail);
    assert!(ok.detail.contains("canary tokens matched"), "{}", ok.detail);

    // P1-1: the listener rejects the client's own request shape (only the IDs flag is accepted).
    let f = n13(mode(&["reject_without_ids"]), p.clone()).await;
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
    // P1-1: retained in JSON, dropped on SSE (the client's mode): the client-shaped evidence decides.
    let f = n13(mode(&["sse_drops_reasoning"]), p.clone()).await;
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
    // P1-2: a gateway strips the field but reports pre-rewrite usage; no IDs: count growth is never PASS.
    let f = n13(mode(&["gateway_count_only"]), p.clone()).await;
    assert_eq!(f.status, Status::Warn, "{}", f.detail);
    // P1-3: HTTP 200, empty message, finish_reason cancelled for every echoed variant.
    let f = n13(mode(&["cancelled_echo"]), p.clone()).await;
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
    // P1-4: malformed tool_calls on an echoed variant: a FAIL row, never a silent pass.
    let f = n13(mode(&["malformed_echo"]), p.clone()).await;
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
    // Plain stripping.
    let f = n13(mode(&["strip_reasoning"]), p.clone()).await;
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
}

#[tokio::test(flavor = "multi_thread")]
async fn n13_review_p2_cases_do_not_false_fail() {
    let p = healthy_profile();
    // P2-1: the raw /tokenize vocabulary differs from chat's: inconclusive canary, not a loss.
    let f = n13(mode(&["raw_tokenize_vocab_mismatch"]), p.clone()).await;
    assert_ne!(f.status, Status::Fail, "{}", f.detail);
    assert!(f.detail.contains("parity"), "{}", f.detail);
    // P2-2: the alternate spelling is refused with 403 while the client's field works: WARN.
    let f = n13(mode(&["alt_field_403"]), p.clone()).await;
    assert_eq!(f.status, Status::Warn, "{}", f.detail);
    // P2-3: a slow /tokenize is capped and does not starve N13 or what follows.
    let t = std::time::Instant::now();
    let f = n13_with_budget(mode(&["slow_tokenize"]), p.clone(), 2.0).await;
    assert!(t.elapsed().as_secs_f64() < 15.0, "took {:?}", t.elapsed());
    assert_eq!(f.status, Status::Pass, "{}", f.detail);
}

#[tokio::test(flavor = "multi_thread")]
async fn n13_retention_rules() {
    // The template keeps reasoning on every turn, the profile says after_last_user: retention outside the rule.
    let f = n13(Mode { rule: "all", ..mode(&[]) }, healthy_profile()).await;
    assert_eq!(f.status, Status::Warn, "{}", f.detail);
    // The profile requires tool turns, the template drops them after a new user message: FAIL.
    let mut p = healthy_profile();
    p["reasoning_history"] = json!("tool_turns");
    let f = n13(mode(&[]), p).await;
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
    // rule none: SKIP with its reason.
    let mut p = healthy_profile();
    p["reasoning_history"] = json!("none");
    p["reasoning_history_reason"] = json!("client never resends reasoning");
    let f = n13(mode(&[]), p).await;
    assert_eq!(f.status, Status::Skip);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_panicking_probe_is_a_fail_row() {
    let server = start(mode(&[])).await;
    let c = common::client(&server, 10.0);
    let mut f = Findings::new("live");
    run_probe(&mut f, &c, "boom", "N12", "fix", Box::pin(async { panic!("probe bug") })).await;
    run_probe(&mut f, &c, "ok", "N12", "fix", Box::pin(async { Ok(Probe::new(Status::Pass, "fine", json!(null))) }))
        .await;
    assert_eq!(f.items.len(), 2);
    assert_eq!(f.items[0].status, Status::Fail);
    assert!(f.items[0].detail.contains("panicked"));
}

#[tokio::test(flavor = "multi_thread")]
async fn replay_survives_a_growing_concurrent_session() {
    let server = start(mode(&[])).await;
    let ctx = Ctx::new(common::client(&server, 120.0), profile(healthy_profile()), false, Some(300_000));
    let fs = sonde_llm::check::context_replay::run(&ctx, None).await;
    let bad: Vec<_> = fs.iter().filter(|f| f.status != Status::Pass).collect();
    assert!(bad.is_empty(), "{}", show(&fs));
    for id in ["agent0.tool5", "deep-context", "agent-overlap", "midstream-cancel", "after-cancel", "session-metrics"] {
        assert!(status_of(&fs, id).is_some(), "missing {id}\n{}", show(&fs));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn auto_mode_replay_carries_screenshots_once_vision_is_observed() {
    let server = start(mode(&[])).await;
    let ctx = Ctx::new(common::client(&server, 180.0), profile(json!({})), true, Some(300_000));
    let fs = sonde_llm::check::run_check(&ctx, true, None, ctx.client.deadline).await;
    assert_eq!(status_of(&fs, "image-read").unwrap().status, Status::Pass, "{}", show(&fs));
    let last = status_of(&fs, "agent0.tool5").unwrap_or_else(|| panic!("no screenshot turns\n{}", show(&fs)));
    assert!(last.need.contains("N02") && last.detail.contains("5 screenshots"), "{}", last.detail);
}

/// Every emitted row names registered needs, and each need lists the row's check for its layer.
fn assert_registered(fs: &[sonde_llm::schema::Finding]) {
    let r: serde_json::Value = serde_json::from_str(include_str!("../../needs.json")).unwrap();
    for f in fs {
        for need in f.need.split(',') {
            let entry = r["needs"].as_array().unwrap().iter().find(|n| n["id"] == need);
            let entry = entry.unwrap_or_else(|| panic!("{} names unregistered need {need}", f.id));
            let checks = entry["checks"][&f.layer].as_array().map(Vec::as_slice).unwrap_or_default();
            let listed = checks.iter().any(|c| glob::Pattern::new(c.as_str().unwrap()).unwrap().matches(&f.id));
            assert!(listed, "needs.json {need} does not list {} check {}", f.layer, f.id);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn every_row_maps_to_the_needs_registry() {
    let server = start(mode(&[])).await;
    let mut p = healthy_profile();
    p["thinking_budget"] = json!(512);
    p["cache_identity_gate"] = json!(true);
    let ctx = Ctx::new(common::client(&server, 180.0), profile(p), false, Some(300_000));
    let fs = sonde_llm::check::run_check(&ctx, true, None, ctx.client.deadline).await;
    assert!(fs.len() > 25, "{}", show(&fs));
    assert_registered(&fs);
    let fs = live(mode(&["no_tools", "no_completions"]), true, json!({})).await;
    assert_registered(&fs);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_session_that_never_reuses_the_cache_is_not_passed() {
    let server = start(mode(&["no_prefix_cache"])).await;
    let ctx = Ctx::new(common::client(&server, 180.0), profile(healthy_profile()), false, Some(300_000));
    let fs = sonde_llm::check::context_replay::run(&ctx, None).await;
    let f = status_of(&fs, "session-metrics").unwrap();
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
}

/// The replay layer alone against a profile with an optional follow-up cache floor.
async fn replay_with(faults: &[&'static str], floor: Option<f64>) -> Vec<sonde_llm::schema::Finding> {
    let mut p = healthy_profile();
    if let Some(floor) = floor {
        p["replay_cache_full_floor"] = json!(floor);
    }
    let server = start(Mode { prefill_us_per_token: 2, ..mode(faults) }).await;
    let ctx = Ctx::new(common::client(&server, 180.0), profile(p), false, Some(300_000));
    sonde_llm::check::context_replay::run(&ctx, None).await
}

#[tokio::test(flavor = "multi_thread")]
async fn session_metrics_classifies_each_follow_up_and_enforces_the_floor() {
    // A healthy server: every follow-up reads the previous turn's prefix in full.
    let fs = replay_with(&[], Some(1.0)).await;
    let f = status_of(&fs, "session-metrics").unwrap();
    assert_eq!(f.status, Status::Pass, "{}", f.detail);
    assert!(f.detail.contains("follow-up cache classes"), "{}", f.detail);
    let m = f.metrics.as_ref().unwrap();
    let followups = m["followup_turns"].as_u64().unwrap();
    // The main agent's high-context turn is its follow-up too, not a new single-turn agent.
    assert!(followups >= 9, "{m}");
    assert!(m["turns"].as_array().unwrap().iter().any(|t| t["turn"] == "deep-context"), "{m}");
    assert_eq!(
        (m["full_turns"].as_u64(), m["turns"].as_array().unwrap().len() as u64),
        (Some(followups), followups),
        "{m}"
    );
    // A server that misses every other follow-up: below the declared floor.
    let fs = replay_with(&["turn_miss"], Some(1.0)).await;
    let f = status_of(&fs, "session-metrics").unwrap();
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
    assert!(f.detail.contains("replay_cache_full_floor 1") && f.detail.contains("miss"), "{}", f.detail);
    assert!(f.metrics.as_ref().unwrap()["miss_turns"].as_u64().unwrap() > 0, "{}", f.detail);
    // Without a floor the same misses are reported, not failed: some turn still reused the cache.
    let fs = replay_with(&["turn_miss"], None).await;
    let f = status_of(&fs, "session-metrics").unwrap();
    assert_eq!(f.status, Status::Pass, "{}", f.detail);
    // A partial read is its own class and does not count as full.
    let fs = replay_with(&["cache_partial"], Some(1.0)).await;
    let f = status_of(&fs, "session-metrics").unwrap();
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
    assert!(f.metrics.as_ref().unwrap()["partial_turns"].as_u64().unwrap() > 0, "{}", f.detail);
    // Unreported cache reads count as not full under a declared floor.
    let fs = replay_with(&["no_cached_tokens"], Some(1.0)).await;
    let f = status_of(&fs, "session-metrics").unwrap();
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
    assert!(f.metrics.as_ref().unwrap()["unreported_turns"].as_u64().unwrap() > 0, "{}", f.detail);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_deep_context_turn_counts_as_a_follow_up_of_the_main_agent() {
    // A server that reads the small follow-ups back but recomputes the deep prompt: the floor must fail on that turn,
    // so the deep-context record has to be classified as the main agent's follow-up, not as a new single-turn agent.
    let fs = replay_with(&["deep_cold"], Some(1.0)).await;
    let f = status_of(&fs, "session-metrics").unwrap();
    assert_eq!(f.status, Status::Fail, "{}", f.detail);
    let m = f.metrics.as_ref().unwrap();
    let deep = m["turns"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["turn"] == "deep-context")
        .unwrap_or_else(|| panic!("the deep-context turn is not classified: {m}"));
    assert_eq!(deep["class"], json!("miss"), "{deep}");
    assert!(deep["previous_prompt_tokens"].as_u64().is_some(), "{deep}");
    assert!(m["followup_turns"].as_u64().unwrap() >= 9, "{m}");
}

const N19: &str = "prefix-cache-identity";

/// N04's cold/warm pair alone: the `prefix-cache` row, then N19's row when the profile opts in.
async fn pair(
    faults: &[&'static str],
    p: serde_json::Value,
    auto: bool,
    budget_s: f64,
) -> Vec<sonde_llm::schema::Finding> {
    let server = start(mode(faults)).await;
    let ctx = Ctx::new(common::client(&server, budget_s), profile(p), auto, None);
    let mut f = Findings::new("live");
    cache_usage::run_prefix_cache(&ctx, &mut f).await;
    if std::env::var_os("SONDE_LLM_TEST_VERBOSE").is_some() {
        eprintln!("--- {faults:?}\n{}\n", show(&f.items));
    }
    let n19 = f.items.iter().filter(|r| r.id == N19).count();
    // A declared cache_max_drift needs the row that enforces it, so it opts N19 in too.
    let opted = ctx.profile.cache_identity_gate || ctx.profile.cache_max_drift.is_some();
    assert_eq!(n19, usize::from(opted), "one N19 row exactly when opted in\n{}", show(&f.items));
    assert_eq!(f.items[0].id, "prefix-cache", "{}", show(&f.items));
    f.items
}

/// The healthy profile, opted into N19 or not, with the pair's request fields.
fn gate(opt_in: bool, request: serde_json::Value) -> serde_json::Value {
    let mut p = healthy_profile();
    p["cache_identity_gate"] = json!(opt_in);
    p["cache_request"] = request;
    p
}

fn ids() -> serde_json::Value {
    json!({"return_token_ids": true})
}

#[tokio::test(flavor = "multi_thread")]
async fn the_prefix_cache_row_reports_cold_against_warm_without_changing_n04() {
    // No opt-in: the comparison is detail and metrics only; N04 passes whatever the warm output was.
    let fs = pair(&[], healthy_profile(), false, 60.0).await;
    let row = &fs[0];
    assert_eq!((row.status, fs.len()), (Status::Pass, 1), "{}", show(&fs));
    assert!(row.detail.contains("warm output identical to cold on text ("), "{}", row.detail);
    assert!(row.detail.contains("cache pages)"), "{}", row.detail);
    let m = row.metrics.as_ref().unwrap();
    assert_eq!((m["warm_vs_cold"]["result"].as_str(), m["prompt_pages"].as_u64().is_some()), (Some("identical"), true));
    let fs = pair(&["cache_fork_content"], healthy_profile(), false, 60.0).await;
    assert_eq!((fs[0].status, fs.len()), (Status::Pass, 1), "{}", show(&fs));
    assert!(fs[0].detail.contains("warm output differs from cold on text: first divergence"), "{}", fs[0].detail);
    // Token IDs asked for by the profile: the comparison names the evidence and the first differing token.
    let fs = pair(&["gen_token_ids", "cache_fork_content"], gate(false, ids()), false, 60.0).await;
    assert_eq!(fs[0].status, Status::Pass, "{}", show(&fs));
    assert!(
        fs[0].detail.contains("warm output differs from cold on token_ids: first divergence at token"),
        "{}",
        fs[0].detail
    );
    // An absent or short cached count without the opt-in: N04's own FAIL (or auto WARN), and no N19 row.
    for (faults, auto, status) in [
        (&["no_cached_tokens"][..], false, Status::Fail),
        (&["cache_partial"], false, Status::Fail),
        (&["no_cached_tokens"], true, Status::Warn),
    ] {
        let fs = pair(faults, healthy_profile(), auto, 60.0).await;
        assert_eq!(fs[0].status, status, "{faults:?}\n{}", show(&fs));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_slow_first_prefix_hit_is_timed_again_on_a_second_hit() {
    // The first hit after boot pays a one-time compile: a second hit decides the timing, the first is reported.
    let fs = pair(&["cache_jit"], healthy_profile(), false, 60.0).await;
    let row = &fs[0];
    assert_eq!(row.status, Status::Pass, "{}", show(&fs));
    assert!(row.detail.contains("first hit TTFT") && row.detail.contains("second hit's"), "{}", row.detail);
    let m = row.metrics.as_ref().unwrap();
    assert!(m["warm"]["ttft_s"].as_f64().unwrap() > m["warm_again"]["ttft_s"].as_f64().unwrap(), "{m}");
    // Every hit slow: the second hit is no faster, so N04 still fails on timing.
    let fs = pair(&["cache_hit_slow"], healthy_profile(), false, 60.0).await;
    assert_eq!(fs[0].status, Status::Fail, "{}", show(&fs));
    assert!(fs[0].detail.contains("warm TTFT not faster") && fs[0].detail.contains("second hit's"), "{}", fs[0].detail);
    // A fast first hit sends no second one.
    let fs = pair(&[], healthy_profile(), false, 60.0).await;
    assert!(fs[0].metrics.as_ref().unwrap().get("warm_again").is_none(), "{}", show(&fs));
    // A second hit that errors: N04 fails on the slow first hit, never an incomplete-coverage WARN, and N19 still
    // judges the completed cold and warm pair.
    let fs = pair(&["gen_token_ids", "cache_again_fails"], gate(true, ids()), false, 60.0).await;
    assert_eq!(fs[0].status, Status::Fail, "{}", show(&fs));
    assert!(fs[0].detail.contains("second hit's: failed"), "{}", fs[0].detail);
    let n19 = fs.iter().find(|r| r.id == N19).unwrap();
    assert_eq!(n19.status, Status::Pass, "{}", show(&fs));
}

#[tokio::test(flavor = "multi_thread")]
async fn n19_passes_only_a_proven_hit_with_identical_token_ids_over_the_whole_output() {
    let lp = || json!({"logprobs": true});
    // A server whose logprob entries cover the answer only, never the reasoning.
    const ANSWER_LP: [&str; 3] = ["reject_token_ids_field", "gen_logprobs", "logprobs_content_only"];
    let with = |extra: &[&'static str]| [&ANSWER_LP[..], extra].concat();
    let (pass, fail) = (Status::Pass, Status::Fail);
    // (faults, cache_request, N04's status, N19's status, N19's detail)
    let cases: Vec<(Vec<&'static str>, serde_json::Value, Status, Status, &str)> = vec![
        (vec!["gen_token_ids"], ids(), pass, pass, "warm output identical to cold on token_ids"),
        // The warm answer differs, by ID.
        (vec!["gen_token_ids", "cache_fork_content"], ids(), pass, fail, "warm output differs from cold on token_ids"),
        // A thinking model whose reasoning forks with an identical answer: by ID, at the third reasoning token.
        (vec!["gen_token_ids", "cache_fork_reasoning"], ids(), pass, fail, "on token_ids: first divergence at token 2"),
        // Logprobs for the answer only: the answer tokens match, the reasoning is compared as text and forks.
        (with(&["cache_fork_reasoning"]), lp(), pass, fail, "differs from cold on logprobs+text"),
        // The same without a fork: identical, but the reasoning is proven on text only.
        (with(&[]), lp(), pass, fail, "logprobs+text evidence does not cover every generated token by ID"),
        (vec![], json!({}), pass, fail, "text evidence does not cover every generated token by ID"),
        // A token moves from the reasoning into the answer: the ID stream is unchanged (the split is the parser's);
        // text and answer-only logprobs see the move.
        (vec!["gen_token_ids", "cache_shift"], ids(), pass, pass, "identical to cold on token_ids"),
        (vec!["cache_shift"], json!({}), pass, fail, "differs from cold on text"),
        (with(&["cache_shift"]), lp(), pass, fail, "differs from cold on logprobs+text"),
        // No proven hit, or a completion that did not end.
        (vec!["gen_token_ids", "no_cached_tokens"], ids(), fail, fail, "cache hit not proven"),
        (vec!["gen_token_ids", "cache_partial"], ids(), fail, fail, "cache hit not proven"),
        // The client refuses a non-terminal finish outright: the error path, where N19 still gets its FAIL row.
        (vec!["gen_token_ids", "finish_abort"], ids(), fail, fail, "non-terminal completion"),
    ];
    for (faults, request, n04, status, want) in cases {
        let fs = pair(&faults, gate(true, request), false, 60.0).await;
        let n19 = status_of(&fs, N19).unwrap();
        assert_eq!((fs[0].status, n19.status), (n04, status), "{faults:?}\n{}", show(&fs));
        assert!(n19.detail.contains(want), "{faults:?}: {want}\n{}", n19.detail);
        assert_eq!((n19.need.as_str(), n19.layer.as_str()), ("N19", "live"));
    }
    // Both requests cut at the cap inside the reasoning: terminal, identical by ID, and N04 still sees output.
    let mut p = gate(true, ids());
    p["max_tokens"] = json!(4);
    let fs = pair(&["gen_token_ids"], p, false, 60.0).await;
    assert_eq!((fs[0].status, status_of(&fs, N19).unwrap().status), (Status::Pass, Status::Pass), "{}", show(&fs));
    assert!(status_of(&fs, N19).unwrap().detail.contains("identical to cold on token_ids (4 tokens)"), "{}", show(&fs));
    // Auto mode without cached_tokens: N04 warns, the opted-in N19 fails.
    let fs = pair(&["gen_token_ids", "no_cached_tokens"], gate(true, ids()), true, 60.0).await;
    assert_eq!((fs[0].status, status_of(&fs, N19).unwrap().status), (Status::Warn, Status::Fail), "{}", show(&fs));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_opted_in_n19_fails_when_the_pair_never_completes() {
    // A server that never answers within the budget: N04's coverage WARN, and N19's own FAIL.
    let fs = pair(&["hold_headers"], gate(true, json!({})), false, 0.3).await;
    assert_eq!((fs[0].status, fs.len()), (Status::Warn, 2), "{}", show(&fs));
    let n19 = status_of(&fs, N19).unwrap();
    assert_eq!(n19.status, Status::Fail, "{}", n19.detail);
    assert!(n19.detail.contains("did not complete") && n19.detail.contains("incomplete coverage"), "{}", n19.detail);
    // The server refuses the pair's request: both rows fail.
    let fs = pair(&["reject_token_ids_field"], gate(true, ids()), false, 60.0).await;
    assert_eq!((fs[0].status, status_of(&fs, N19).unwrap().status), (Status::Fail, Status::Fail), "{}", show(&fs));
    // Without the opt-in the same failures leave N04's row alone.
    let fs = pair(&["hold_headers"], healthy_profile(), false, 0.3).await;
    assert_eq!((fs[0].status, fs.len()), (Status::Warn, 1), "{}", show(&fs));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_pair_reports_its_logprob_gap_and_cache_max_drift_enforces_it() {
    let both = json!({"return_token_ids": true, "logprobs": true});
    // Logprobs on both sends at the same positions: the warm gap is zero.
    let fs = pair(&["gen_token_ids", "gen_logprobs"], gate(false, both.clone()), false, 60.0).await;
    assert_eq!((fs[0].status, fs.len()), (Status::Pass, 1), "{}", show(&fs));
    let m = fs[0].metrics.as_ref().unwrap();
    assert_eq!(m["warm_vs_cold"]["max_abs_delta_logprob"].as_f64(), Some(0.0), "{m}");
    assert!(m["warm_vs_cold"]["drift_positions"].as_u64().is_some(), "{m}");
    assert!(fs[0].detail.contains("max |Δ logprob| 0.0000 over"), "{}", fs[0].detail);
    // A warm hit that shifts every logprob by 0.3 nats while the tokens stay equal: reported, and a smaller declared
    // threshold fails the identity row that the declaration opts in on its own.
    let mut drifting = gate(false, both.clone());
    drifting["cache_max_drift"] = json!(0.1);
    let fs = pair(&["gen_token_ids", "gen_logprobs", "cache_lp_gap"], drifting, false, 60.0).await;
    assert_eq!(fs[0].status, Status::Pass, "{}", show(&fs));
    let n19 = status_of(&fs, N19).unwrap();
    assert_eq!(n19.status, Status::Fail, "{}", n19.detail);
    assert!(
        n19.detail.contains("max |Δ logprob| 0.3000") && n19.detail.contains("cache_max_drift 0.1"),
        "{}",
        n19.detail
    );
    let drift = fs[0].metrics.as_ref().unwrap()["warm_vs_cold"]["max_abs_delta_logprob"].as_f64().unwrap();
    assert!((drift - 0.3).abs() < 1e-9, "{drift}");
    // The same gap under a larger declared threshold passes.
    let mut tolerant = gate(false, both);
    tolerant["cache_max_drift"] = json!(1.0);
    let fs = pair(&["gen_token_ids", "gen_logprobs", "cache_lp_gap"], tolerant, false, 60.0).await;
    assert_eq!(status_of(&fs, N19).unwrap().status, Status::Pass, "{}", show(&fs));
    // A declared threshold without the logprobs is missing evidence, never a PASS.
    let mut no_lp = gate(false, ids());
    no_lp["cache_max_drift"] = json!(0.1);
    let fs = pair(&["gen_token_ids"], no_lp, false, 60.0).await;
    let n19 = status_of(&fs, N19).unwrap();
    assert_eq!(n19.status, Status::Fail, "{}", n19.detail);
    assert!(n19.detail.contains("no logprob values"), "{}", n19.detail);
}

/// The append probe alone on a mock of exactly this mode.
async fn append(faults: &[&'static str], p: serde_json::Value, auto: bool) -> Vec<sonde_llm::schema::Finding> {
    let server = start(mode(faults)).await;
    let ctx = Ctx::new(common::client(&server, 60.0), profile(p), auto, None);
    let mut f = Findings::new("live");
    cache_usage::run_prefix_append(&ctx, &mut f).await;
    f.items
}

#[tokio::test(flavor = "multi_thread")]
async fn a_short_new_turn_over_a_cached_prefix_is_timed_against_the_cold_prefill() {
    let fs = append(&[], healthy_profile(), false).await;
    let row = &fs[0];
    assert_eq!(row.status, Status::Pass, "{}", row.detail);
    assert!(row.detail.contains("appended turn TTFT") && row.detail.contains("prefix tokens"), "{}", row.detail);
    let m = row.metrics.as_ref().unwrap();
    assert!(m["prefix_tokens"].as_u64().unwrap() > 0, "{m}");
    assert!(m["appended_tokens"].as_u64().unwrap() > 0, "{m}");
    assert!(m["ttft_ratio"].as_f64().unwrap() < 0.7, "{m}");
    // append_cold: the appended turn reads nothing; SKIP in discovery mode, FAIL against a profile, no ratio claimed.
    for (auto, p, status) in [(true, json!({}), Status::Skip), (false, healthy_profile(), Status::Fail)] {
        let fs = append(&["append_cold"], p, auto).await;
        assert_eq!(fs[0].status, status, "{}", fs[0].detail);
        assert!(fs[0].detail.contains("cache hit not proven"), "{}", fs[0].detail);
    }
    // A server that drops the new user turn: the cached read looks proven but nothing was appended, so it is
    // unproven, never a PASS on a fast TTFT.
    for (auto, p, status) in [(true, json!({}), Status::Skip), (false, healthy_profile(), Status::Fail)] {
        let fs = append(&["append_dropped"], p, auto).await;
        assert_eq!(fs[0].status, status, "{}", fs[0].detail);
        assert!(fs[0].detail.contains("was not appended"), "{}", fs[0].detail);
        assert_eq!(fs[0].metrics.as_ref().unwrap()["appended_tokens"].as_u64(), Some(0), "{}", fs[0].detail);
    }
    // A proven hit that still pays the whole prefill: soft in discovery mode, FAIL against a profile.
    for (auto, p, status) in [(true, json!({}), Status::Warn), (false, healthy_profile(), Status::Fail)] {
        let fs = append(&["append_slow"], p, auto).await;
        assert_eq!(fs[0].status, status, "{}", fs[0].detail);
        assert!(fs[0].detail.contains("not under"), "{}", fs[0].detail);
        assert!(fs[0].metrics.as_ref().unwrap()["ttft_ratio"].as_f64().unwrap() > 0.7, "{}", fs[0].detail);
    }
    // A reasoning parser that swallows the opener token (`[THINK]` / `<think>`) must still yield TTFT and pass.
    let fs = append(&["swallow_first"], healthy_profile(), false).await;
    assert_eq!(fs[0].status, Status::Pass, "{}", fs[0].detail);
    assert!(fs[0].metrics.as_ref().unwrap()["ttft_ratio"].as_f64().unwrap() < 0.7, "{}", fs[0].detail);

    // The first hit after boot pays a one-time compile: a second hit decides the timing, the first is reported.
    let fs = append(&["cache_jit"], healthy_profile(), false).await;
    let row = &fs[0];
    assert_eq!(row.status, Status::Pass, "{}", row.detail);
    assert!(row.detail.contains("first hit TTFT") && row.detail.contains("second hit's"), "{}", row.detail);
    let m = row.metrics.as_ref().unwrap();
    assert!(m["append_again"]["ttft_s"].as_f64().unwrap() < m["append"]["ttft_s"].as_f64().unwrap(), "{m}");
}

/// Server features every behaviour probe's evidence needs from the mock: token IDs, logprobs, and blocks decode wrote
/// kept in the prefix cache.
const BEHAVIOUR: &[&str] = &["gen_token_ids", "gen_logprobs", "decode_cache"];

/// The behaviour layer alone, sized to stay short. `thresholds` (merged into the profile's `behaviour` section) runs
/// it against a profile; None runs it in auto mode.
async fn behaviour(faults: &[&'static str], thresholds: Option<serde_json::Value>) -> Vec<sonde_llm::schema::Finding> {
    behaviour_on(mode(&[BEHAVIOUR, faults].concat()), thresholds).await.0
}

/// The same on a mock of exactly this mode, returned for the requests it received.
async fn behaviour_on(
    m: Mode,
    thresholds: Option<serde_json::Value>,
) -> (Vec<sonde_llm::schema::Finding>, common::Mock) {
    let (faults, server) = (m.faults.clone(), start(m).await);
    let mut section = json!({"count": {"numbers": 60}, "two_turn": {"turn1_tokens": 96},
                             "decode_prefill": {"max_tokens": 32}, "repeat": {}});
    for (probe, fields) in thresholds.iter().flat_map(|t| t.as_object().unwrap()) {
        for (k, v) in fields.as_object().unwrap() {
            section[probe][k] = v.clone();
        }
    }
    let p = profile(json!({"model": common::MODEL, "behaviour": section}));
    let ctx = Ctx::new(common::client(&server, 120.0), p, thresholds.is_none(), Some(300_000));
    let fs = sonde_llm::check::run_behaviour(&ctx, ctx.client.deadline).await;
    if std::env::var_os("SONDE_LLM_TEST_VERBOSE").is_some() {
        eprintln!("--- {faults:?} {thresholds:?}\n{}\n", show(&fs));
    }
    (fs, server)
}

/// The chat prompts containing `needle` that the mock received, by the cache_salt they carried.
fn chats_by_salt(server: &common::Mock, needle: &str) -> std::collections::BTreeMap<String, Vec<String>> {
    let mut by = std::collections::BTreeMap::<String, Vec<String>>::new();
    for r in server.state.requests.lock().unwrap().iter() {
        let text = r["messages"][0]["content"].as_str().unwrap_or_default();
        if text.contains(needle) {
            by.entry(r["cache_salt"].as_str().unwrap_or("none").to_string()).or_default().push(text.to_string());
        }
    }
    by
}

/// Thresholds that a healthy mock meets exactly.
fn strict_behaviour() -> serde_json::Value {
    json!({"count": {"min_exact": 4}, "two_turn": {"min_equal": 4, "max_drift": 0.0},
           "decode_prefill": {"min_agreement": 1.0, "max_mean_drift": 0.01, "max_drift": 0.01},
           "repeat": {"min_identical": 3}})
}

const BEHAVIOUR_ROWS: [&str; 4] = ["count-churn", "two-turn-replay", "decode-prefill", "greedy-repeat"];

#[tokio::test(flavor = "multi_thread")]
async fn behaviour_probes_pass_a_healthy_server_beside_their_controls() {
    for thresholds in [None, Some(json!({})), Some(strict_behaviour())] {
        let fs = behaviour(&[], thresholds.clone()).await;
        let rows: Vec<&str> = fs.iter().map(|f| f.id.as_str()).collect();
        assert_eq!(rows, BEHAVIOUR_ROWS, "{}", show(&fs));
        assert!(fs.iter().all(|f| f.status == Status::Pass && f.layer == "behaviour"), "{thresholds:?}\n{}", show(&fs));
        assert_registered(&fs);
    }
    let fs = behaviour(&[], None).await;
    let count = status_of(&fs, "count-churn").unwrap();
    assert!(count.detail.contains("c4 with 2 churn workers") && count.detail.contains("4/4 exact"), "{}", count.detail);
    assert!(count.detail.contains("control c1: 4/4 exact"), "{}", count.detail);
    let m = count.metrics.as_ref().unwrap();
    assert!(m["concurrent"]["churn"]["done"].as_u64().unwrap() > 0, "{m}");
    assert_eq!((m["control"]["concurrency"].as_u64(), m["control"]["churn"]["workers"].as_u64()), (Some(1), Some(0)));
    // Cache hits, token equality and logprob drift, each its own number, for the run and its control.
    let two = status_of(&fs, "two-turn-replay").unwrap();
    for want in
        ["c4: cache hits: the cached sends read", "4/4 past turn 1's prompt, the cold sends 0;", "cached = cold on 4/4"]
    {
        assert!(two.detail.contains(want), "{want}\n{}", two.detail);
    }
    assert!(
        two.detail
            .contains("logprob drift cached vs cold: max |Δ| 0.0000 over 4/4 streams and 8 positions; control c1"),
        "{}",
        two.detail
    );
    let m = two.metrics.as_ref().unwrap();
    assert_eq!((m["concurrent"]["hits_past_prompt"].as_u64(), m["control"]["equal"].as_u64()), (Some(4), Some(4)));
    let s0 = &m["concurrent"]["streams"][0];
    let decode = status_of(&fs, "decode-prefill").unwrap();
    for want in ["c4: argmax agreement", "(100.0 %, 0/4 requests with a disagreement)", "mean 0.0000, max 0.0000 nats"]
    {
        assert!(decode.detail.contains(want), "{want}\n{}", decode.detail);
    }
    assert!(decode.detail.contains("; control c1: argmax agreement"), "{}", decode.detail);
    let m = decode.metrics.as_ref().unwrap();
    assert_eq!((m["concurrent"]["agreement"].as_f64(), m["control"]["concurrency"].as_u64()), (Some(1.0), Some(1)));
    assert!(s0["cached_tokens_hot"].as_u64().unwrap() > s0["turn1_prompt"].as_u64().unwrap(), "{s0}");
    assert_eq!(
        (s0["cached_tokens_cold"].as_u64(), s0["hot_vs_cold"]["evidence"].as_str()),
        (Some(0), Some("token_ids"))
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn each_behaviour_fault_warns_in_auto_mode_and_fails_its_row_against_a_profile() {
    // (fault, its row, what its detail says)
    let cases: [(&str, &str, &[&str]); 5] = [
        ("count_slip_concurrent", "count-churn", &["only under concurrency: the c1 control agrees"]),
        // A slip that belongs to the prompt: the control replays the same prompts, so the same stream slips there too.
        (
            "count_slip_prompt",
            "count-churn",
            &[
                "c4 with 2 churn workers",
                "3/4 exact (stream 2 line 31 reads \"oops\"); control c1: 3/4 exact (stream 2 line 31 reads \"oops\")",
                "at c1 too: the server disagrees with itself without concurrency",
            ],
        ),
        // A cache hit that restores another state: every cached follow-up differs from its cold one.
        (
            "cache_fork_content",
            "two-turn-replay",
            &["cached = cold on 0/4 streams (stream 0 first divergence at token 1"],
        ),
        // Decode reports logprobs half a nat below prefill's for the same tokens, which it still ranks first.
        (
            "decode_drift",
            "decode-prefill",
            &["(100.0 %, 0/4 requests with a disagreement); logprob drift decode vs prefill: mean 0.5000"],
        ),
        // Decode logprobs one position off: the scorer gives each position its own, so the shift shows as drift.
        ("decode_lp_shift", "decode-prefill", &["(100.0 %, 0/4 requests with a disagreement); logprob drift"]),
    ];
    let tasks: Vec<_> = cases
        .iter()
        .flat_map(|&(fault, id, wants)| {
            [(None, Status::Warn), (Some(strict_behaviour()), Status::Fail), (Some(json!({})), Status::Warn)]
                .into_iter()
                .map(move |(thresholds, status)| async move {
                    let fs = behaviour(&[fault], thresholds.clone()).await;
                    (fault, id, wants, thresholds, status, fs)
                })
        })
        .collect();
    for (fault, id, wants, thresholds, status, fs) in futures_util::future::join_all(tasks).await {
        let row = status_of(&fs, id).unwrap_or_else(|| panic!("{fault}: no {id} row\n{}", show(&fs)));
        assert_eq!(row.status, status, "{fault} {thresholds:?}\n{}", show(&fs));
        for want in wants {
            assert!(row.detail.contains(want), "{fault}: {want}\n{}", row.detail);
        }
        // greedy-repeat reuses one prompt in sequence, so a cache-hit fault also shows there; it has its own tests.
        let others = fs.iter().filter(|f| f.id != id && f.id != "greedy-repeat");
        assert!(others.clone().all(|f| f.status == Status::Pass), "{fault} {thresholds:?}\n{}", show(&fs));
    }
    // A cache hit that moves the logprobs but not the tokens: reported as a drift, enforced only by max_drift.
    let fs = behaviour(&["cache_drift"], None).await;
    let row = status_of(&fs, "two-turn-replay").unwrap();
    assert_eq!(row.status, Status::Pass, "{}", row.detail);
    assert!(row.detail.contains("cached = cold on 4/4 streams; logprob drift cached vs cold: max |Δ| 0.3000 over"));
    let fs = behaviour(&["cache_drift"], Some(strict_behaviour())).await;
    let row = status_of(&fs, "two-turn-replay").unwrap();
    assert_eq!(row.status, Status::Fail, "{}", row.detail);
    assert!(row.detail.contains("c4: max |Δ logprob| 0.3000 over max_drift 0"), "{}", row.detail);
    // A streamed frame the parser swallows: the ID-bearing generations are not streamed, so their evidence is whole.
    let fs = behaviour(&["swallow_first"], Some(strict_behaviour())).await;
    for id in ["two-turn-replay", "decode-prefill"] {
        assert_eq!(status_of(&fs, id).unwrap().status, Status::Pass, "{}", show(&fs));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn each_control_replays_the_same_prompts_under_its_own_salt() {
    let (fs, server) = behaviour_on(mode(BEHAVIOUR), None).await;
    assert!(fs.iter().all(|f| f.status == Status::Pass), "{}", show(&fs));
    // Two salts per probe, one per run, each carrying the same four fixed prompts.
    let sorted = |v: &Vec<String>| {
        let mut v = v.clone();
        v.sort();
        v
    };
    for needle in ["Count from 1 to 60,", "Count from 1 to 96,", " (variant "] {
        let by = chats_by_salt(&server, needle);
        let runs: Vec<&Vec<String>> = by.values().collect();
        assert_eq!((runs.len(), runs[0].len()), (2, 4), "{needle}: {by:?}");
        assert_eq!(sorted(runs[0]), sorted(runs[1]), "{needle}");
        assert!(!by.contains_key("none"), "{needle}: {by:?}");
    }
    // Two-turn: each cached follow-up carries its run's turn-1 salt, each cold one a salt of its own.
    let turn1: Vec<String> = chats_by_salt(&server, "Count from 1 to 96,").into_keys().collect();
    let salts: Vec<String> = (server.state.requests.lock().unwrap().iter())
        .filter(|r| r["prompt"].is_array() && r.get("prompt_logprobs").is_none())
        .map(|r| r["cache_salt"].as_str().unwrap_or("none").to_string())
        .collect();
    let (hot, cold): (Vec<&String>, Vec<&String>) = salts.iter().partition(|s| turn1.contains(s));
    let unique: std::collections::BTreeSet<&&String> = cold.iter().collect();
    assert_eq!((hot.len(), cold.len(), unique.len()), (8, 8, 8), "{salts:?}");
    // Decode-prefill: every teacher-forced scoring under a salt of its own, none of the generations'.
    let generated: Vec<String> = chats_by_salt(&server, " (variant ").into_keys().collect();
    let scoring: std::collections::BTreeSet<String> = (server.state.requests.lock().unwrap().iter())
        .filter(|r| r.get("prompt_logprobs").is_some())
        .map(|r| r["cache_salt"].as_str().unwrap_or("none").to_string())
        .collect();
    assert_eq!(scoring.len(), 8, "{scoring:?}");
    assert!(scoring.iter().all(|s| s != "none" && !generated.contains(s)), "{scoring:?}");
    assert_eq!(status_of(&fs, "count-churn").unwrap().metrics.as_ref().unwrap()["cache_salt"], json!("isolates"));
    // A server that refuses the salt: the count runs go unsalted and the detail says the control may have read the
    // cached prompts.
    let (fs, server) = behaviour_on(mode(&[BEHAVIOUR, &["reject_cache_salt"]].concat()), None).await;
    let row = status_of(&fs, "count-churn").unwrap();
    assert_eq!(row.status, Status::Pass, "{}", row.detail);
    assert!(row.detail.contains("cache_salt refused, so the c1 control may have read what the concurrent run cached"));
    assert_eq!(chats_by_salt(&server, "Count from 1 to 60,").keys().collect::<Vec<_>>(), ["none"]);
    assert_eq!(row.metrics.as_ref().unwrap()["cache_salt"], json!("refused"));
    let row = status_of(&fs, "decode-prefill").unwrap();
    assert_eq!(row.status, Status::Pass, "{}", row.detail);
    assert!(
        row.detail.contains("; cache_salt refused, so the c1 control may have read what the concurrent run cached")
    );
    assert_eq!(row.metrics.as_ref().unwrap()["cache_salt"], json!("refused"));
    // A server that reports no cached tokens: isolation is unverified, so the salts are still sent, with the caveat.
    let (fs, server) = behaviour_on(mode(&[BEHAVIOUR, &["no_cached_tokens"]].concat()), None).await;
    let row = status_of(&fs, "count-churn").unwrap();
    assert_eq!(row.status, Status::Pass, "{}", row.detail);
    assert!(row.detail.contains("; cache_salt isolation unverified (a resend under the same salt reported no cached"));
    assert_eq!(
        (chats_by_salt(&server, "Count from 1 to 60,").len(), &row.metrics.as_ref().unwrap()["cache_salt"]),
        (2, &json!("unverified"))
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_salt_not_proven_to_isolate_places_no_blame() {
    // count_slip_kv: a count started beside another stores a wrong state that a later read of its prompt's blocks
    // inherits. Under a salt that isolates, the control reads none of it, and the slip is placed on concurrency.
    let fs = behaviour(&["count_slip_kv"], None).await;
    let row = status_of(&fs, "count-churn").unwrap();
    assert_eq!(row.status, Status::Warn, "{}", row.detail);
    assert!(
        row.detail.contains("control c1: 4/4 exact; only under concurrency: the c1 control agrees"),
        "{}",
        row.detail
    );
    assert_eq!(row.metrics.as_ref().unwrap()["cache_salt"], json!("isolates"));
    assert_eq!(status_of(&fs, "decode-prefill").unwrap().metrics.as_ref().unwrap()["cache_salt"], json!("isolates"));
    // A salt the server ignores or refuses: the runs go unsalted, the control reads the slipped state and slips too, and
    // neither run is blamed.
    for (fault, caveat, label) in [
        ("ignore_cache_salt", "; cache_salt ignored (a fresh salt read ", "ignored"),
        ("reject_cache_salt", "; cache_salt refused, so the c1 control may have read", "refused"),
    ] {
        let (fs, server) = behaviour_on(mode(&[BEHAVIOUR, &["count_slip_kv", fault]].concat()), None).await;
        let row = status_of(&fs, "count-churn").unwrap();
        assert_eq!(row.status, Status::Warn, "{fault}: {}", row.detail);
        assert!(!row.detail.contains("control c1: 4/4 exact") && !row.detail.contains("at c1 too"), "{}", row.detail);
        assert!(
            row.detail.contains(caveat)
                && row.detail.contains(
                    "; the runs are not proven isolated from each other's cache, so nothing is blamed on concurrency or \
                     on c1"
                ),
            "{fault}: {}",
            row.detail
        );
        assert_eq!(row.metrics.as_ref().unwrap()["cache_salt"], json!(label), "{fault}");
        assert_eq!(chats_by_salt(&server, "Count from 1 to 60,").keys().collect::<Vec<_>>(), ["none"], "{fault}");
        // Decode-prefill takes the same path: its generations go unsalted, with the caveat.
        let row = status_of(&fs, "decode-prefill").unwrap();
        assert_eq!(row.status, Status::Pass, "{fault}: {}", row.detail);
        assert!(row.detail.contains(caveat), "{fault}: {}", row.detail);
        assert_eq!(row.metrics.as_ref().unwrap()["cache_salt"], json!(label), "{fault}");
        assert_eq!(chats_by_salt(&server, " (variant ").keys().collect::<Vec<_>>(), ["none"], "{fault}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_request_over_the_window_fails_its_row_in_auto_mode_too() {
    // Turn 1's longer prompts exceed the window, and so does the cache_salt isolation check's prompt before
    // decode-prefill's short ones: the server refuses the request, not a field, so the row fails, also when its error
    // quotes the request, and with it every field the probe asked for.
    for faults in [BEHAVIOUR.to_vec(), [BEHAVIOUR, &["error_echoes_request"]].concat()] {
        let (fs, _) = behaviour_on(Mode { max_model_len: 200, ..mode(&faults) }, None).await;
        // The first three send prompts over the window; greedy-repeat's short prompt still fits.
        for id in &BEHAVIOUR_ROWS[..3] {
            let row = status_of(&fs, id).unwrap();
            assert_eq!(row.status, Status::Fail, "{faults:?}\n{}", show(&fs));
            assert!(row.detail.contains("HTTP 400 (context length exceeded)"), "{}", row.detail);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_behaviour_row_without_its_evidence_is_never_passed() {
    let all = |extra: &[&'static str]| [BEHAVIOUR, extra].concat();
    let without = |gone: &str| BEHAVIOUR.iter().copied().filter(|f| *f != gone).collect::<Vec<_>>();
    // (mock features and faults, row, what its detail names)
    let refused = "turn 1: /chat/completions refuses cache_salt or return_token_ids";
    let cases: Vec<(Vec<&'static str>, &str, &str)> = vec![
        (without("gen_token_ids"), "two-turn-replay", "no prompt or generated token IDs"),
        (all(&["short_token_ids"]), "two-turn-replay", "turn 1: token IDs cover 95 of 96 generated tokens"),
        (all(&["reject_token_ids_field"]), "two-turn-replay", refused),
        (all(&["reject_cache_salt"]), "two-turn-replay", refused),
        (without("decode_cache"), "two-turn-replay", "0/4 cached sends read past turn 1's prompt"),
        (
            all(&["no_cached_tokens"]),
            "two-turn-replay",
            "no follow-up reports usage.prompt_tokens_details.cached_tokens",
        ),
        (all(&["ignore_cache_salt"]), "two-turn-replay", "cache_salt ignored?): no cold baseline"),
        (all(&["no_completions"]), "two-turn-replay", "the follow-up: no /completions route"),
        (without("gen_token_ids"), "decode-prefill", "no prompt or generated token IDs"),
        (all(&["short_token_ids"]), "decode-prefill", "the generation: token IDs cover"),
        (all(&["reject_token_ids_field"]), "decode-prefill", "the generation: /chat/completions refuses cache_salt or"),
        (without("gen_logprobs"), "decode-prefill", "decode logprobs absent, or not one per generated token, on 4/4"),
        (all(&["logprobs_content_only"]), "decode-prefill", "not one per generated token"),
        (all(&["no_prompt_logprobs"]), "decode-prefill", "no prompt_logprobs over the prompt and the generated tokens"),
        (
            all(&["echo_only"]),
            "decode-prefill",
            "the teacher-forced scoring: /completions refuses cache_salt or prompt_logprobs",
        ),
        (all(&["no_completions"]), "decode-prefill", "the teacher-forced scoring: no /completions route"),
    ];
    // SKIP in auto mode, FAIL against declared thresholds, WARN against a profile that declares none.
    let modes = [(None, Status::Skip), (Some(strict_behaviour()), Status::Fail), (Some(json!({})), Status::Warn)];
    let runs = cases.iter().flat_map(|case| modes.iter().map(move |m| (case, m)));
    // Each run has its own mock: run them at once.
    let results = futures_util::future::join_all(runs.map(|((faults, id, want), (thresholds, status))| async move {
        let (fs, _) = behaviour_on(mode(faults), thresholds.clone()).await;
        let row = status_of(&fs, id).unwrap_or_else(|| panic!("{faults:?}: no {id} row\n{}", show(&fs)));
        assert_eq!(row.status, *status, "{faults:?} {thresholds:?}\n{}", show(&fs));
        assert!(row.detail.contains(want), "{faults:?}: {want}\n{}", row.detail);
    }));
    results.await;
    // A declared max_drift needs the follow-ups' logprobs: without them the row fails, though the tokens match.
    let (fs, _) = behaviour_on(mode(&without("gen_logprobs")), Some(strict_behaviour())).await;
    let row = status_of(&fs, "two-turn-replay").unwrap();
    assert_eq!(row.status, Status::Fail, "{}", row.detail);
    assert!(
        row.detail.contains("cached = cold on 4/4")
            && row.detail.contains("no logprob drift to hold to max_drift on 4/4"),
        "{}",
        row.detail
    );
    // Undeclared, the drift is reported as not measured and the equal tokens pass.
    let (fs, _) = behaviour_on(mode(&without("gen_logprobs")), None).await;
    let row = status_of(&fs, "two-turn-replay").unwrap();
    assert_eq!(row.status, Status::Pass, "{}", row.detail);
    assert!(
        row.detail.contains("drift cached vs cold: not measured (4 without logprobs or token IDs)"),
        "{}",
        row.detail
    );
}

/// The behaviour section used by the greedy-repeat tests.
fn repeat_section() -> serde_json::Value {
    json!({"count": {"numbers": 60}, "two_turn": {"turn1_tokens": 96},
           "decode_prefill": {"max_tokens": 32}, "repeat": {}})
}

#[tokio::test(flavor = "multi_thread")]
async fn greedy_repeat_reports_bench_determinisms_digest_and_passes_a_healthy_server() {
    let server = start(mode(BEHAVIOUR)).await;
    let p = profile(json!({"model": common::MODEL, "behaviour": repeat_section()}));
    let ctx = Ctx::new(common::client(&server, 120.0), p, false, Some(300_000));
    let (det, _) = sonde_llm::bench::determinism::run(&ctx).await;
    let digest = det.expect("a healthy server measures determinism").digest;
    let fs = sonde_llm::check::run_behaviour(&ctx, ctx.client.deadline).await;
    let row = status_of(&fs, "greedy-repeat").unwrap_or_else(|| panic!("no greedy-repeat row\n{}", show(&fs)));
    assert_eq!((row.status, row.need.as_str()), (Status::Pass, "N23"), "{}", row.detail);
    let m = row.metrics.as_ref().unwrap();
    // The digest is the one bench's determinism row records for the same server and evidence kind.
    assert_eq!(m["alone"]["digests"][0], json!(digest), "{m}");
    assert_eq!((m["evidence"].as_str(), m["loaded_equals_alone"].as_bool()), (Some("token_ids"), Some(true)));
    assert_eq!((m["alone"]["distinct"].as_u64(), m["loaded"]["distinct"].as_u64()), (Some(1), Some(1)));
    assert!(
        row.detail.contains("alone c1 1 distinct digest(s)")
            && row.detail.contains("loaded c4 1 distinct")
            && row.detail.contains("loaded digest matches the alone digest"),
        "{}",
        row.detail
    );
    assert_registered(&fs);

    // A bench.reference_digest of the same evidence is compared, and reported as matching.
    let p = profile(json!({"model": common::MODEL, "behaviour": repeat_section(),
                           "bench": {"reference_digest": digest}}));
    let ctx = Ctx::new(common::client(&server, 120.0), p, false, Some(300_000));
    let fs = sonde_llm::check::run_behaviour(&ctx, ctx.client.deadline).await;
    let row = status_of(&fs, "greedy-repeat").unwrap();
    assert_eq!(row.status, Status::Pass, "{}", row.detail);
    assert_eq!(row.metrics.as_ref().unwrap()["matches_reference"], json!(true));
    assert!(row.detail.contains("matching bench.reference_digest"), "{}", row.detail);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_greedy_fork_alone_is_not_blamed_on_load_and_a_fork_under_load_is() {
    // Nondeterministic: every send differs, so the alone run is not repeatable and load is not blamed.
    let fs = behaviour(&["nondeterministic"], None).await;
    let row = status_of(&fs, "greedy-repeat").unwrap();
    assert_eq!(row.status, Status::Warn, "{}", row.detail);
    assert!(row.detail.contains("not repeatable at concurrency 1, so nothing is blamed on load"), "{}", row.detail);
    assert!(row.detail.contains("first divergence at token "), "{}", row.detail);
    let m = row.metrics.as_ref().unwrap();
    assert!(m["alone"]["distinct"].as_u64().unwrap() > 1 && m["loaded"]["distinct"].as_u64().unwrap() > 1, "{m}");
    assert_eq!(m["loaded_equals_alone"], json!(false));
    // Declared min_identical: either run below it fails.
    let fs = behaviour(&["nondeterministic"], Some(strict_behaviour())).await;
    assert_eq!(status_of(&fs, "greedy-repeat").unwrap().status, Status::Fail);

    // Batch-variant: repeats alone, forks only beside other streams; both runs are still reported.
    let fs = behaviour(&["batch_variant"], None).await;
    let row = status_of(&fs, "greedy-repeat").unwrap();
    assert_eq!(row.status, Status::Warn, "{}", row.detail);
    assert!(row.detail.contains("the loaded run is not repeatable beside other streams"), "{}", row.detail);
    let m = row.metrics.as_ref().unwrap();
    assert_eq!(m["alone"]["distinct"], json!(1), "{m}");
    assert!(m["loaded"]["distinct"].as_u64().unwrap() > 1, "{m}");
    assert_eq!(m["loaded_equals_alone"], json!(false));
    let fs = behaviour(&["batch_variant"], Some(strict_behaviour())).await;
    assert_eq!(status_of(&fs, "greedy-repeat").unwrap().status, Status::Fail);
    // The advisory keeps that failure a WARN, with its reason.
    let server = start(mode(&[BEHAVIOUR, &["batch_variant"]].concat())).await;
    let p = profile(json!({"model": common::MODEL,
        "behaviour": {"count": {"numbers": 60}, "two_turn": {"turn1_tokens": 96},
                      "decode_prefill": {"max_tokens": 32},
                      "repeat": {"min_identical": 3, "streams": 4}},
        "bench": {"determinism_advisory": "batch-variant kernels"}}));
    let ctx = Ctx::new(common::client(&server, 120.0), p, false, Some(300_000));
    let fs = sonde_llm::check::run_behaviour(&ctx, ctx.client.deadline).await;
    let row = status_of(&fs, "greedy-repeat").unwrap();
    assert_eq!(row.status, Status::Warn, "{}", row.detail);
    assert!(
        row.detail.contains("advisory by the profile (bench.determinism_advisory: batch-variant kernels)"),
        "{}",
        row.detail
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_greedy_row_without_token_ids_is_never_passed() {
    // Without output IDs the text decides: identical text is still WARN, and a declared minimum changes nothing.
    for thresholds in [None, Some(strict_behaviour())] {
        let fs = behaviour(&["no_token_ids"], thresholds.clone()).await;
        let row = status_of(&fs, "greedy-repeat").unwrap();
        assert_eq!(row.status, Status::Warn, "{thresholds:?}\n{}", row.detail);
        assert_eq!(row.metrics.as_ref().unwrap()["evidence"], json!("text"), "{thresholds:?}");
        assert!(row.detail.contains("token-level identity is unproven"), "{}", row.detail);
    }
}

/// A seed written by `run_seed` against `faults`, and the same mock kept for a verify run.
async fn seeded(
    dir: &tempfile::TempDir,
    faults: &[&'static str],
) -> (std::path::PathBuf, sonde_llm::check::tier::Seed, common::Mock) {
    let path = dir.path().join("tier.json");
    let server = start(mode(faults)).await;
    let ctx = Ctx::new(common::client(&server, 60.0), profile(healthy_profile()), false, None);
    let fs = sonde_llm::check::tier::run_seed(&ctx, &path).await;
    assert_eq!(fs[0].status, Status::Pass, "{}", fs[0].detail);
    let seed = sonde_llm::check::tier::Seed::read(&path).unwrap();
    (path, seed, server)
}

#[tokio::test(flavor = "multi_thread")]
async fn tier_persist_proves_a_cached_prefix_survives_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let (path, seed, server) = seeded(&dir, &["tier_restart"]).await;
    assert_eq!(
        (seed.schema.as_str(), seed.prefixes.len()),
        (sonde_llm::check::tier::SCHEMA, sonde_llm::check::tier::PREFIXES)
    );
    assert!(seed.server_started_unix_s.is_some(), "{seed:?}");
    assert!(seed.sha256.starts_with("sha256:") && seed.sha256 != seed.prefixes[0].digest, "{seed:?}");
    assert!(
        seed.prefixes
            .iter()
            .all(|p| p.digest.starts_with("sha256:") && p.prompt_tokens.is_some() && p.cold_ttft_s.is_some()),
        "{seed:?}"
    );
    // The same mock after its restart: the tier kept the cache and the reported start time moved.
    let ctx = Ctx::new(common::client(&server, 60.0), profile(healthy_profile()), false, None);
    let fs = sonde_llm::check::tier::run_verify(&ctx, &seed).await;
    let row = &fs[0];
    assert_eq!(row.status, Status::Pass, "{}", row.detail);
    assert!(row.detail.contains("restart shown"), "{}", row.detail);
    let m = row.metrics.as_ref().unwrap();
    assert_eq!(
        (m["restart_shown"].as_bool(), m["hits"].as_u64()),
        (Some(true), Some(sonde_llm::check::tier::PREFIXES as u64)),
        "{m}"
    );
    assert!(
        m["prefixes"].as_array().unwrap().iter().all(|p| p["hit"] == json!(true) && p["ttft_ratio"].as_f64().is_some()),
        "{m}"
    );
    // The seed file authenticates the whole payload: a prompt, a start time, a prompt size or a cold TTFT is
    // refused when edited, rather than verified against other evidence.
    let original = std::fs::read_to_string(&path).unwrap();
    let edited = |apply: &dyn Fn(&mut serde_json::Value)| {
        let mut v: serde_json::Value = serde_json::from_str(&original).unwrap();
        apply(&mut v);
        std::fs::write(&path, serde_json::to_string(&v).unwrap()).unwrap();
        assert!(sonde_llm::check::tier::Seed::read(&path).is_err());
    };
    edited(&|v| v["prefixes"][0]["messages"][0]["content"] = json!("tampered"));
    edited(&|v| v["schema"] = json!("not-the-schema"));
    edited(&|v| v["server_started_unix_s"] = json!(v["server_started_unix_s"].as_f64().unwrap() + 1.0));
    edited(&|v| v["prefixes"][0]["prompt_tokens"] = json!(1));
    edited(&|v| v["prefixes"][0]["cold_ttft_s"] = json!(0.001));
}

#[tokio::test(flavor = "multi_thread")]
async fn tier_verify_reports_an_unshown_restart_and_prefixes_the_tier_did_not_keep() {
    let dir = tempfile::tempdir().unwrap();
    // The seed's own server reports the same start time and still holds the prefixes: every prefix hits, and the
    // row still warns "restart not shown" — a same-boot hit can never become a PASS.
    let (_, seed, server) = seeded(&dir, &["tier_same_boot"]).await;
    let ctx = Ctx::new(common::client(&server, 60.0), profile(healthy_profile()), false, None);
    let fs = sonde_llm::check::tier::run_verify(&ctx, &seed).await;
    assert_eq!(fs[0].status, Status::Warn, "{}", fs[0].detail);
    assert!(fs[0].detail.contains("restart not shown") && fs[0].detail.contains("unchanged"), "{}", fs[0].detail);
    assert_eq!(
        fs[0].metrics.as_ref().unwrap()["hits"].as_u64(),
        Some(sonde_llm::check::tier::PREFIXES as u64),
        "{}",
        fs[0].detail
    );
    // A restart that lost the tier: declared persistence fails, an undeclared one warns.
    let (_, seed, _server) = seeded(&dir, &[]).await;
    let lost = start(mode(&["tier_lost"])).await;
    let mut declared = healthy_profile();
    declared["kv_tier"] = json!({"persist": true});
    let ctx = Ctx::new(common::client(&lost, 60.0), profile(declared.clone()), false, None);
    let fs = sonde_llm::check::tier::run_verify(&ctx, &seed).await;
    assert_eq!(fs[0].status, Status::Fail, "{}", fs[0].detail);
    assert!(fs[0].detail.contains("did not keep every prefix"), "{}", fs[0].detail);
    let ctx = Ctx::new(common::client(&lost, 60.0), profile(healthy_profile()), false, None);
    let fs = sonde_llm::check::tier::run_verify(&ctx, &seed).await;
    assert_eq!(fs[0].status, Status::Warn, "{}", fs[0].detail);
    // No cached_tokens at all: SKIP in discovery mode, FAIL only when persistence is declared.
    let blind = start(mode(&["tier_lost", "no_cached_tokens"])).await;
    let ctx = Ctx::new(common::client(&blind, 60.0), profile(json!({})), true, None);
    let fs = sonde_llm::check::tier::run_verify(&ctx, &seed).await;
    assert_eq!(fs[0].status, Status::Skip, "{}", fs[0].detail);
    assert!(fs[0].detail.contains("persistence unverifiable"), "{}", fs[0].detail);
    let ctx = Ctx::new(common::client(&blind, 60.0), profile(declared), false, None);
    let fs = sonde_llm::check::tier::run_verify(&ctx, &seed).await;
    assert_eq!(fs[0].status, Status::Fail, "{}", fs[0].detail);
    // No start time on either side is an unshown restart too.
    let (_, seed, _server) = seeded(&dir, &["no_metrics"]).await;
    let dark = start(mode(&["no_metrics"])).await;
    let ctx = Ctx::new(common::client(&dark, 60.0), profile(healthy_profile()), false, None);
    let fs = sonde_llm::check::tier::run_verify(&ctx, &seed).await;
    assert_eq!(fs[0].status, Status::Warn, "{}", fs[0].detail);
    assert!(fs[0].detail.contains("neither run reports a server start time"), "{}", fs[0].detail);
}
