//! End-to-end integration tests for `sonde-llm numerics` against a mock OpenAI server.

use std::process::Command;
use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use tokio::net::TcpListener;

#[derive(Clone, Default)]
struct MockConfig {
    /// If `Some(pos)`, flip the chosen token and logprobs at position `pos` onward.
    fork_at: Option<usize>,
    /// Probability perturbation applied to the top-1 token.
    shift_p: f64,
    /// Count of `POST /reset_prefix_cache` calls received.
    resets: usize,
}

async fn start_mock(cfg: MockConfig) -> (String, Arc<Mutex<MockConfig>>) {
    let state = Arc::new(Mutex::new(cfg));
    let app = Router::new()
        .route(
            "/v1/models",
            get(|| async { Json(json!({"object": "list", "data": [{"id": "mock-model", "object": "model"}]})) }),
        )
        .route(
            "/reset_prefix_cache",
            post(|State(st): State<Arc<Mutex<MockConfig>>>| async move {
                st.lock().unwrap().resets += 1;
                Json(json!({"ok": true}))
            }),
        )
        .route("/v1/chat/completions", post(handle_chat))
        .with_state(Arc::clone(&state));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}/v1"), state)
}

async fn handle_chat(State(state): State<Arc<Mutex<MockConfig>>>, Json(body): Json<Value>) -> Json<Value> {
    let max_tokens = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(1) as usize;
    let want_lp = body.get("logprobs").and_then(Value::as_bool).unwrap_or(false);
    let cfg = state.lock().unwrap().clone();

    let mut content = Vec::with_capacity(max_tokens);
    if want_lp {
        for pos in 0..max_tokens {
            let flipped = cfg.fork_at.is_some_and(|f| pos >= f);
            let p_main = (0.92 - cfg.shift_p).clamp(0.05, 0.99);
            let p_alt = (1.0 - p_main - 0.02).clamp(0.01, 0.94);
            let (chosen_id, top) = if flipped {
                (
                    102_i64,
                    json!([
                        {"token": "token_id:102", "logprob": p_main.ln()},
                        {"token": "token_id:101", "logprob": p_alt.ln()},
                        {"token": "token_id:103", "logprob": (0.02_f64).ln()},
                    ]),
                )
            } else {
                (
                    101_i64,
                    json!([
                        {"token": "token_id:101", "logprob": p_main.ln()},
                        {"token": "token_id:102", "logprob": p_alt.ln()},
                        {"token": "token_id:103", "logprob": (0.02_f64).ln()},
                    ]),
                )
            };
            content.push(json!({
                "token": format!("token_id:{chosen_id}"),
                "logprob": p_main.ln(),
                "top_logprobs": top,
            }));
        }
    }

    Json(json!({
        "id": "cmpl-mock",
        "object": "chat.completion",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "length",
            "logprobs": if want_lp { json!({"content": content}) } else { Value::Null }
        }],
        "usage": {
            "prompt_tokens": 512,
            "completion_tokens": max_tokens,
            "total_tokens": 512 + max_tokens,
            "prompt_tokens_details": {"cached_tokens": 512}
        }
    }))
}

fn sonde_bin() -> &'static str {
    env!("CARGO_BIN_EXE_sonde-llm")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn numerics_save_ref_and_verdict_end_to_end() {
    let (base_url, state) = start_mock(MockConfig { fork_at: None, shift_p: 0.0, resets: 0 }).await;
    let tmp = tempfile::tempdir().unwrap();
    let a1 = tmp.path().join("A1.json");
    let a2 = tmp.path().join("A2.json");
    let good_json = tmp.path().join("good-verdict.json");
    let shift_json = tmp.path().join("shift-verdict.json");

    // 1. Capture baseline reference A1 (with --reset-prefix-cache).
    let out = Command::new(sonde_bin())
        .args([
            "numerics",
            "--base-url",
            &base_url,
            "--label",
            "A1",
            "--streams",
            "4",
            "--batch-size",
            "2",
            "--depth-tokens",
            "64",
            "--gen-tokens",
            "24",
            "--top-logprobs",
            "3",
            "--reset-prefix-cache",
            "--save-ref",
            a1.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "A1 failed: {}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(state.lock().unwrap().resets, 1, "expected POST /reset_prefix_cache once");
    assert!(a1.is_file());
    let a1_text = std::fs::read_to_string(&a1).unwrap();
    assert!(!a1_text.contains("base_url") && !a1_text.contains("127.0.0.1"), "saved ref leaked endpoint: {a1_text}");

    // 2. Capture second baseline reference A2 (slight perturbation, forks late at pos 20).
    {
        let mut s = state.lock().unwrap();
        s.fork_at = Some(20);
        s.shift_p = 0.004;
    }
    let out = Command::new(sonde_bin())
        .args([
            "numerics",
            "--base-url",
            &base_url,
            "--label",
            "A2",
            "--streams",
            "4",
            "--batch-size",
            "2",
            "--depth-tokens",
            "64",
            "--gen-tokens",
            "24",
            "--top-logprobs",
            "3",
            "--save-ref",
            a2.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "A2 failed: {}", String::from_utf8_lossy(&out.stderr));

    // 3. Compare matching candidate live against --ref A1 --ref A2 -> WITHIN_FLOOR (exit 0).
    {
        let mut s = state.lock().unwrap();
        s.fork_at = Some(20);
        s.shift_p = 0.002;
    }
    let out = Command::new(sonde_bin())
        .args([
            "numerics",
            "--base-url",
            &base_url,
            "--label",
            "S-good",
            "--streams",
            "4",
            "--batch-size",
            "2",
            "--depth-tokens",
            "64",
            "--gen-tokens",
            "24",
            "--top-logprobs",
            "3",
            "--ref",
            a1.to_str().unwrap(),
            "--ref",
            a2.to_str().unwrap(),
            "--json-out",
            good_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "expected WITHIN_FLOOR (exit 0), got {:?}\n{stdout}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(stdout.contains("NUMERICS_VERDICT WITHIN_FLOOR"), "stdout: {stdout}");
    assert!(stdout.contains("pos0 (prefill):") && stdout.contains("pos1+ (decode):"), "stdout: {stdout}");
    let rep: Value = serde_json::from_str(&std::fs::read_to_string(&good_json).unwrap()).unwrap();
    assert_eq!(rep["verdict"], "WITHIN_FLOOR");
    assert_eq!(rep["bounds"]["source"], "empirical_floor");
    assert_eq!(rep["candidate_pairs"][0]["prefill_pos0"]["positions"], 4);
    assert_eq!(rep["candidate_pairs"][0]["prefill_pos0"]["top1_matches"], 4);
    assert!(rep["candidate_pairs"][0]["decode_pos1_plus"]["positions"].as_u64().unwrap() > 0);

    // 4. Compare shifted candidate live -> SHIFT (exit 1).
    {
        let mut s = state.lock().unwrap();
        s.fork_at = Some(1);
        s.shift_p = 0.45;
    }
    let cand_bad = tmp.path().join("S-bad.json");
    let out = Command::new(sonde_bin())
        .args([
            "numerics",
            "--base-url",
            &base_url,
            "--label",
            "S-bad",
            "--streams",
            "4",
            "--batch-size",
            "2",
            "--depth-tokens",
            "64",
            "--gen-tokens",
            "24",
            "--top-logprobs",
            "3",
            "--save-ref",
            cand_bad.to_str().unwrap(),
            "--ref",
            a1.to_str().unwrap(),
            "--ref",
            a2.to_str().unwrap(),
            "--json-out",
            shift_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "expected SHIFT (exit 1)");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("NUMERICS_VERDICT SHIFT"), "stdout: {stdout}");

    // 5. Offline comparison with --cand against --ref reproduces SHIFT without hitting server.
    let out = Command::new(sonde_bin())
        .args([
            "numerics",
            "--cand",
            cand_bad.to_str().unwrap(),
            "--ref",
            a1.to_str().unwrap(),
            "--ref",
            a2.to_str().unwrap(),
            "--out",
            tmp.path().join("offline-verdict.json").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "expected offline SHIFT (exit 1)");
    assert!(String::from_utf8_lossy(&out.stdout).contains("NUMERICS_VERDICT SHIFT"));
    assert!(tmp.path().join("offline-verdict.json").is_file(), "--out alias should write verdict JSON");

    // 6. Auto-inherit shape from `--ref` (omitting --streams/--batch-size/--depth-tokens/--gen-tokens/--top-logprobs).
    {
        let mut s = state.lock().unwrap();
        s.fork_at = Some(20);
        s.shift_p = 0.002;
    }
    let inherited_json = tmp.path().join("inherited-verdict.json");
    let inherited_cap = tmp.path().join("inherited-cap.json");
    let out = Command::new(sonde_bin())
        .args([
            "numerics",
            "--base-url",
            &base_url,
            "--label",
            "S-auto",
            "--ref",
            a1.to_str().unwrap(),
            "--ref",
            a2.to_str().unwrap(),
            "--save-ref",
            inherited_cap.to_str().unwrap(),
            "--out",
            inherited_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "expected inherited-shape WITHIN_FLOOR (exit 0), got {:?}\n{}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let cap: Value = serde_json::from_str(&std::fs::read_to_string(&inherited_cap).unwrap()).unwrap();
    assert_eq!(cap["streams"].as_array().unwrap().len(), 4);
    assert_eq!(cap["batch"], 2);
    assert_eq!(cap["depth_tokens"], 64);
    assert_eq!(cap["max_tokens"], 24);
    assert_eq!(cap["top"], 3);

    // 7. Incompatible multi-`--ref` records fail fast with exit code 2 before touching any server.
    let mut mismatched: Value = serde_json::from_str(&std::fs::read_to_string(&a2).unwrap()).unwrap();
    mismatched["seed"] = json!("other-seed");
    let a2_bad = tmp.path().join("A2-bad-seed.json");
    std::fs::write(&a2_bad, serde_json::to_string(&mismatched).unwrap()).unwrap();
    let out = Command::new(sonde_bin())
        .args([
            "numerics",
            "--cand",
            cand_bad.to_str().unwrap(),
            "--ref",
            a1.to_str().unwrap(),
            "--ref",
            a2_bad.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2), "mismatched --ref seeds should exit 2");
    assert!(String::from_utf8_lossy(&out.stderr).contains("incompatible --ref records"));

    // 8. `measure --json-out` / `--out` and `bench --json-out` aliases parse cleanly (no clap unknown-arg error).
    for sub in ["measure", "bench"] {
        let help = Command::new(sonde_bin()).args([sub, "--help"]).output().unwrap();
        assert!(help.status.success());
        let txt = String::from_utf8_lossy(&help.stdout);
        assert!(txt.contains("--json-out") || txt.contains("json-out"), "{sub} --help should mention json-out");
    }
    let m_alias = Command::new(sonde_bin())
        .args([
            "measure",
            "--base-url",
            "http://127.0.0.1:9/v1",
            "--seed",
            "s",
            "--block",
            "0",
            "--arm",
            "base",
            "--class",
            "identical",
            "--json-out",
            tmp.path().join("m.json").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !String::from_utf8_lossy(&m_alias.stderr).contains("unexpected argument '--json-out'"),
        "measure should accept --json-out alias: {}",
        String::from_utf8_lossy(&m_alias.stderr)
    );
}
