//! `gate --only` against the mock: one row's own probe repeated, its per-repeat details, the replay budget and the
//! first-answer-token margin, refusals, and a replay report that bench never takes as gate evidence.

use super::common;

use std::process::Command;

use common::{Mode, healthy_profile, profile, start};
use serde_json::{Value, json};
use sonde_llm::check::Ctx;
use sonde_llm::check::row_replay::{self, Options};
use sonde_llm::schema::Status;

struct Run {
    code: i32,
    out: String,
}

async fn run(args: &[&str]) -> Run {
    let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
    tokio::task::spawn_blocking(move || {
        let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(&args).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        Run { code: out.status.code().unwrap_or(-1), out: format!("{}{err}", String::from_utf8_lossy(&out.stdout)) }
    })
    .await
    .unwrap()
}

/// Replays `chat-canberra` on a mock with `faults`; the report (when written) and the request bodies it sent.
async fn replay(faults: &[&'static str], extra: &[&str]) -> (Run, Value, Vec<Value>) {
    replay_row("chat-canberra", faults, extra).await
}

/// Replays row `id` on a mock with `faults`; the report (when written) and the request bodies it sent.
async fn replay_row(id: &str, faults: &[&'static str], extra: &[&str]) -> (Run, Value, Vec<Value>) {
    let server = start(Mode::with(faults)).await;
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("profile.json");
    std::fs::write(&p, healthy_profile().to_string()).unwrap();
    let report = dir.path().join("replay.json");
    let mut args = vec!["gate", "--only", id, "--base-url", &server.base, "--profile"];
    args.extend([p.to_str().unwrap(), "--json-out", report.to_str().unwrap()]);
    args.extend(extra);
    let r = run(&args).await;
    let v = std::fs::read_to_string(&report).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
    let sent = server.state.requests.lock().unwrap().clone();
    (r, v, sent)
}

fn requests(v: &Value) -> Vec<&Value> {
    v["runs"].as_array().unwrap().iter().flat_map(|r| r["requests"].as_array().unwrap()).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_fault_on_every_other_request_fails_half_the_repeats_with_their_answers() {
    let (r, v, _) = replay(&["wrong_every_other"], &["--repeats", "4", "--concurrency", "2"]).await;
    assert_eq!(r.code, 1, "{}", r.out);
    assert_eq!((v["schema"].as_str(), v["command"].as_str()), (Some(row_replay::SCHEMA), Some("gate --only")));
    assert_eq!(
        (v["check"].as_str(), v["need"].as_str(), v["status"].as_str()),
        (Some("chat-canberra"), Some("N12"), Some("FAIL"))
    );
    assert_eq!(
        (v["summary"]["passed"].as_u64(), v["summary"]["finish_reasons"].clone()),
        (Some(2), json!({"stop": 4}))
    );
    for run in v["runs"].as_array().unwrap() {
        let answer = run["requests"][0]["answer"].as_str().unwrap();
        match run["status"].as_str().unwrap() {
            "FAIL" => assert_eq!(answer, "Sydney", "{run}"),
            _ => assert_eq!(answer, "Canberra", "{run}"),
        }
        assert!(run["detail"].as_str().unwrap().contains("Known answer"), "{run}");
    }
    let t = &v["summary"]["completion_tokens"];
    assert!(t["p50"].as_f64().is_some() && t["p90"].as_f64() <= t["max"].as_f64(), "{t}");
    assert!(r.out.contains("FAIL: 2 of 4 repeats passed; finish stop 4"), "{}", r.out);
    assert!(r.out.lines().last().unwrap().contains("row replay: never gate evidence"), "{}", r.out);
    assert!(r.out.contains("answer \"Sydney\""), "{}", r.out);

    // Markdown emphasis on the right city is still the known answer.
    let (r, v, _) = replay(&["bold_every_other"], &["--repeats", "4", "--concurrency", "2"]).await;
    assert_eq!((r.code, v["summary"]["passed"].as_u64()), (0, Some(4)), "{}", r.out);

    // Every repeat passing exits 0.
    let (r, v, _) = replay(&[], &["--repeats", "3"]).await;
    assert_eq!((r.code, v["summary"]["passed"].as_u64()), (0, Some(3)), "{}", r.out);
}

#[tokio::test(flavor = "multi_thread")]
async fn max_tokens_replays_at_another_budget_and_states_both() {
    // The gate's own budget: min(profile max_tokens, 1024).
    let (r, v, sent) = replay(&[], &["--repeats", "1"]).await;
    assert_eq!(r.code, 0, "{}", r.out);
    let q = requests(&v)[0];
    assert_eq!(
        (q["gate_max_tokens"].as_u64(), q["max_tokens"].as_u64(), q["hit_cap"].as_bool()),
        (Some(1024), Some(1024), Some(false))
    );
    assert_eq!(sent[0]["max_tokens"], 1024);
    assert!(v.get("max_tokens").is_none() && r.out.contains("max_tokens as the gate (1024)"), "{}", r.out);

    // Five tokens end inside the reasoning: the answer is cut, the cap is hit, the row fails.
    let (r, v, sent) = replay(&[], &["--repeats", "2", "--max-tokens", "5"]).await;
    assert_eq!(r.code, 1, "{}", r.out);
    assert_eq!(v["max_tokens"].as_u64(), Some(5));
    for q in requests(&v) {
        assert_eq!((q["gate_max_tokens"].as_u64(), q["max_tokens"].as_u64()), (Some(1024), Some(5)), "{q}");
        assert_eq!((q["finish_reason"].as_str(), q["hit_cap"].as_bool()), (Some("length"), Some(true)), "{q}");
    }
    assert!(sent.iter().all(|b| b["max_tokens"] == 5), "{sent:?}");
    assert_eq!((v["summary"]["hit_cap"].as_u64(), v["summary"]["gate_max_tokens"].clone()), (Some(2), json!([1024])));
    assert!(r.out.contains("max_tokens 5 (--max-tokens; the gate's own 1024)"), "{}", r.out);
    assert!(r.out.contains("2 of 2 requests hit the cap"), "{}", r.out);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_margin_is_read_from_logprobs_and_unavailable_without_them() {
    let (r, v, sent) = replay(&["gen_logprobs"], &["--repeats", "2", "--margin"]).await;
    assert_eq!(r.code, 0, "{}", r.out);
    assert!(sent.iter().all(|b| b["logprobs"] == true && b["top_logprobs"] == row_replay::TOP_LOGPROBS), "{sent:?}");
    for q in requests(&v) {
        let m = &q["margin"];
        assert_eq!((m["value"].as_f64(), m["token"].as_str()), (Some(3.0), Some("Canberra")), "{q}");
        assert_eq!(m["top"][1][0].as_str(), Some("alt1"), "{q}");
    }
    let s = &v["summary"]["margins"];
    assert_eq!((s["located"].as_u64(), s["unavailable"].as_u64(), s["p50"].as_f64()), (Some(2), Some(0), Some(3.0)));
    assert!(r.out.contains("margin 3.000 (\"Canberra\" over \"alt1\")"), "{}", r.out);

    // No logprobs in the response: unavailable, the row itself still passes.
    let (r, v, _) = replay(&[], &["--repeats", "2", "--margin"]).await;
    assert_eq!(r.code, 0, "{}", r.out);
    for q in requests(&v) {
        assert!(q["margin"].get("value").is_none(), "{q}");
        assert!(q["margin"]["unavailable"].as_str().unwrap().contains("no logprobs"), "{q}");
    }
    assert!(r.out.contains("margin unavailable on all 2 requests"), "{}", r.out);

    // A server that refuses the fields: one uncounted repeat of the row with them and one without decide it before
    // the counted repeats, which then go without the fields (never retried), and the margin says why.
    let (r, v, sent) = replay(&["reject_top_logprobs", "gen_logprobs"], &["--repeats", "2", "--margin"]).await;
    assert_eq!(r.code, 0, "{}", r.out);
    for q in requests(&v) {
        assert!(q["margin"]["unavailable"].as_str().unwrap().contains("refused the logprob fields (HTTP 400)"), "{q}");
    }
    assert_eq!(sent.len(), 4, "two uncounted repeats and one request per counted repeat: {sent:?}");
    assert!(sent[0].get("top_logprobs").is_some() && sent[0]["messages"] == sent[2]["messages"], "{sent:?}");
    assert!(sent[1..].iter().all(|b| b.get("top_logprobs").is_none()), "{sent:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_that_refuses_logprobs_only_on_streams_leaves_a_streamed_row_passing_without_its_margin() {
    // stop-sequence streams: a check on a whole response would accept the fields and every counted repeat would get
    // the 400. The check is the row's own streamed request, so the refusal is seen there and only the margin goes.
    let faults = &["refuse_stream_logprobs"];
    let (r, v, sent) = replay_row("stop-sequence", faults, &["--repeats", "3", "--margin"]).await;
    assert_eq!(r.code, 0, "{}", r.out);
    assert_eq!((v["summary"]["passed"].as_u64(), v["summary"]["errors"].as_u64()), (Some(3), Some(0)), "{}", r.out);
    for q in requests(&v) {
        assert!(q["margin"]["unavailable"].as_str().unwrap().contains("refused the logprob fields (HTTP 400)"), "{q}");
    }
    assert_eq!(sent.len(), 2 + 3, "two uncounted repeats, then one request per counted repeat: {sent:?}");
    assert!(sent[0]["stream"] == true && sent[0].get("logprobs").is_some(), "{sent:?}");
    assert_eq!((&sent[0]["prompt"], &sent[0]["stop"]), (&sent[2]["prompt"], &sent[2]["stop"]), "{sent:?}");
    assert!(sent[1..].iter().all(|b| b.get("logprobs").is_none()), "{sent:?}");
    // Without --margin the same server passes the row the same way.
    let (r, v, _) = replay_row("stop-sequence", faults, &["--repeats", "3"]).await;
    assert_eq!((r.code, v["summary"]["passed"].as_u64()), (0, Some(3)), "{}", r.out);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_transient_400_fails_its_repeat_with_or_without_the_margin_and_is_counted() {
    // Every third chat request gets a 400 whatever its fields: --margin must not turn it into a retried pass.
    // With --margin the uncounted check repeat takes the first request, so the repeats meet the same rejections.
    let (r, v, _) = replay(&["flaky400"], &["--repeats", "6"]).await;
    let (rm, vm, sent) = replay(&["flaky400", "gen_logprobs"], &["--repeats", "6", "--margin"]).await;
    assert_eq!((r.code, rm.code), (1, 1), "{}\n{}", r.out, rm.out);
    assert_eq!(v["summary"]["passed"].as_u64(), Some(4), "{}", r.out);
    assert_eq!(vm["summary"]["passed"], v["summary"]["passed"], "{}", rm.out);
    assert_eq!(sent.len(), 7, "one uncounted check repeat, then one request per repeat: {sent:?}");
    for (v, out) in [(&v, &r.out), (&vm, &rm.out)] {
        assert_eq!((v["summary"]["errors"].as_u64(), v["summary"]["requests"].as_u64()), (Some(2), Some(6)));
        assert_eq!(v["summary"]["finish_reasons"], json!({"stop": 4}), "{v}");
        assert!(requests(v).iter().filter(|q| q["error"].as_str().is_some_and(|e| e.contains("400"))).count() == 2);
        assert!(out.contains("2 got no response") && out.contains("no response: "), "{out}");
    }
    for q in requests(&vm).into_iter().filter(|q| q.get("error").is_none()) {
        assert_eq!(q["margin"]["value"].as_f64(), Some(3.0), "{q}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_replay_whose_discovery_fails_still_writes_its_report() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("profile.json");
    std::fs::write(&p, healthy_profile().to_string()).unwrap();
    let report = dir.path().join("replay.json");
    let (p, out) = (p.to_str().unwrap(), report.to_str().unwrap());
    let r = run(&[
        "gate",
        "--only",
        "chat-canberra",
        "--base-url",
        "http://127.0.0.1:9/v1",
        "--profile",
        p,
        "--json-out",
        out,
    ])
    .await;
    assert_eq!(r.code, 1, "{}", r.out);
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!((v["schema"].as_str(), v["status"].as_str()), (Some(row_replay::SCHEMA), Some("FAIL")));
    assert!(v["error"].as_str().unwrap().starts_with("discovery failed"), "{v}");
    assert_eq!((v["runs"].as_array().map(Vec::len), v["summary"]["passed"].as_u64()), (Some(0), Some(0)), "{v}");
}

#[tokio::test(flavor = "multi_thread")]
async fn rows_that_cannot_run_alone_and_bad_options_are_invalid_input() {
    let server = start(Mode::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("profile.json");
    std::fs::write(&p, healthy_profile().to_string()).unwrap();
    let p = p.to_str().unwrap();
    // image-ingest is stateful when repeated: a repeat's cold request finds the earlier repeat's image cached.
    for id in ["no-such-row", "prefix-cache", "long-concurrency", "image-ingest"] {
        let r = run(&["gate", "--only", id, "--base-url", &server.base, "--profile", p]).await;
        assert_eq!(r.code, 2, "{}", r.out);
        assert!(r.out.contains("replayable: raw-paris") && r.out.contains("chat-canberra"), "{}", r.out);
    }
    let bad: [&[&str]; 5] = [
        &["--only", "chat-canberra", "--repeats", "0"],
        // A replay exits 1 on any repeat that did not pass: --strict would change nothing, so it is refused.
        &["--only", "chat-canberra", "--strict"],
        &["--only", "chat-canberra", "--smoke"],
        &["--only", "chat-canberra", "--replay"],
        &["--repeats", "3"],
    ];
    for extra in bad {
        let mut args = vec!["gate", "--base-url", &server.base, "--profile", p];
        args.extend(extra);
        let r = run(&args).await;
        assert_eq!(r.code, 2, "{extra:?}: {}", r.out);
    }
    // Without a profile, as the gate.
    let r = run(&["gate", "--only", "chat-canberra", "--base-url", &server.base]).await;
    assert_eq!(r.code, 2, "{}", r.out);
    assert!(server.state.auth_seen.lock().unwrap().is_empty(), "the server was contacted");
}

#[tokio::test(flavor = "multi_thread")]
async fn bench_refuses_a_row_replay_as_gate_evidence() {
    let (r, v, _) = replay(&[], &["--repeats", "1"]).await;
    assert_eq!(r.code, 0, "{}", r.out);
    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("replay.json");
    std::fs::write(&report, v.to_string()).unwrap();
    let receipt = dir.path().join("receipt.json");
    let r = run(&[
        "bench",
        "--base-url",
        "http://127.0.0.1:9/v1",
        "--gate-report",
        report.to_str().unwrap(),
        "--receipt-out",
        receipt.to_str().unwrap(),
    ])
    .await;
    assert_eq!(r.code, 2, "{}", r.out);
    assert!(r.out.contains("row replay, never gate evidence"), "{}", r.out);
    assert!(!receipt.exists());
}

#[tokio::test(flavor = "multi_thread")]
async fn every_replayable_row_replays_its_own_probe() {
    let server = start(Mode::default()).await;
    let ctx = Ctx::new(common::client(&server, 300.0), profile(healthy_profile()), false, Some(300_000));
    for id in row_replay::replayable() {
        let o = Options { id: id.into(), repeats: 1, concurrency: 1, max_tokens: None, margin: false };
        let r = row_replay::run(&ctx, &o).await.unwrap();
        assert_eq!((r.status, r.runs.len()), (Status::Pass, 1), "{id}: {}", r.terminal());
        assert!(!r.need.is_empty() && !r.runs[0].requests.is_empty(), "{id}: {}", r.terminal());
    }
}
