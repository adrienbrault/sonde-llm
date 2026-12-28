//! The client's safety contract against the mock: non-terminal answers never reach a probe as results, the key
//! stays on the listener's origin, redirects are refused, and stuck or dripping streams end on time.

use super::common;

use std::time::{Duration, Instant};

use common::{MODEL, Mode, start};
use serde_json::json;
use sonde_llm::http::{ApiError, Client, Deadline};

fn mode(faults: &[&'static str]) -> Mode {
    Mode { faults: faults.to_vec(), ..Default::default() }
}

fn user() -> serde_json::Value {
    json!([{"role": "user", "content": "What is 17*23?"}])
}

fn stream(on: bool) -> serde_json::Map<String, serde_json::Value> {
    sonde_llm::http::opts(&[("stream", json!(on)), ("max_tokens", json!(64))])
}

#[tokio::test(flavor = "multi_thread")]
async fn a_non_terminal_finish_is_an_error_not_a_result() {
    let s = start(mode(&["finish_abort"])).await;
    let c = common::client(&s, 30.0);
    for on in [false, true] {
        let e = c.chat(user(), stream(on)).await.expect_err("abort must not be a result");
        assert!(matches!(e, ApiError::Protocol(_)) && e.to_string().contains("abort"), "{e}");
    }
    let s = start(mode(&["finish_null"])).await;
    let e = common::client(&s, 30.0).chat(user(), stream(false)).await.expect_err("null finish");
    assert!(e.to_string().contains("non-terminal"), "{e}");
}

#[tokio::test(flavor = "multi_thread")]
async fn the_key_goes_only_to_the_listener_origin() {
    // Run the body in a subprocess with the env var set before process start, avoiding `std::env::set_var` UB.
    const KEY_ENV: &str = "SONDE_LLM_TEST_KEY";
    const KEY_VAL: &str = "sk-test-only-value";
    if std::env::var(KEY_ENV).ok().as_deref() != Some(KEY_VAL) {
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .args(["--exact", "the_key_goes_only_to_the_listener_origin", "--nocapture"])
            .env(KEY_ENV, KEY_VAL)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "subprocess failed: {}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }
    let listener = start(mode(&[])).await;
    let elsewhere = start(mode(&[])).await;
    let c = Client::new(&listener.base, MODEL, Some(KEY_ENV), 30.0, Deadline::after(30.0)).unwrap();
    c.chat(user(), stream(false)).await.unwrap();
    c.get_url(&format!("{}/metrics", elsewhere.root)).await.unwrap();
    let here = listener.state.auth_seen.lock().unwrap().clone();
    assert!(here.iter().all(|a| a.as_deref() == Some("Bearer sk-test-only-value")), "{here:?}");
    let there = elsewhere.state.auth_seen.lock().unwrap().clone();
    assert_eq!(there, vec![None], "the other origin must not see the key");
}

#[tokio::test(flavor = "multi_thread")]
async fn redirects_are_refused() {
    let s = start(mode(&[])).await;
    let c = common::client(&s, 30.0);
    let (status, _) = c.get("/moved/models", false).await.unwrap();
    assert_eq!(status, 307, "the redirect is returned, never followed");
    assert_eq!(s.state.auth_seen.lock().unwrap().len(), 1, "no second request");
}

#[tokio::test(flavor = "multi_thread")]
async fn stuck_and_dripping_streams_end_within_their_bounds() {
    // Stuck: the per-read idle timeout ends it.
    let s = start(mode(&["stuck"])).await;
    let c = Client::new(&s.base, MODEL, None, 0.25, Deadline::after(30.0)).unwrap();
    let t = Instant::now();
    let e = c.chat(user(), stream(true)).await.expect_err("stuck stream");
    assert!(e.is_timeout(), "{e}");
    assert!(t.elapsed() < Duration::from_secs(5), "{:?}", t.elapsed());
    // Dripping: every frame beats the read timeout; the overall deadline still ends it.
    let s = start(mode(&["drip"])).await;
    let c = Client::new(&s.base, MODEL, None, 30.0, Deadline::after(0.4)).unwrap();
    let t = Instant::now();
    let e = c.chat(user(), sonde_llm::http::opts(&[("stream", json!(true)), ("max_tokens", json!(1000))])).await;
    assert!(e.expect_err("dripping stream").is_timeout());
    assert!(t.elapsed() < Duration::from_secs(4), "{:?}", t.elapsed());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_ends_the_wait_for_response_headers() {
    // The server holds the response headers (a request it queues): a stop closes the request at once and it comes
    // back cancelled, never as a timeout or an error.
    let s = start(mode(&["hold_headers"])).await;
    let c = Client::new(&s.base, MODEL, None, 30.0, Deadline::after(30.0)).unwrap();
    let stop = tokio_util::sync::CancellationToken::new();
    let opts = sonde_llm::http::SendOpts { stop: Some(stop.clone()), ..Default::default() };
    let t = Instant::now();
    let send = c.chat_opts(user(), stream(true), opts);
    let cancel = async {
        tokio::time::sleep(Duration::from_millis(80)).await;
        stop.cancel();
    };
    let (r, ()) = tokio::join!(send, cancel);
    let r = r.expect("a stopped request is a cancelled completion");
    assert!(r.cancelled && r.step_times.is_empty() && r.wall_s >= 0.05, "{r:?}");
    assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
    // Without a stop the same server is bounded by the read timeout as before.
    let c = Client::new(&s.base, MODEL, None, 0.2, Deadline::after(30.0)).unwrap();
    assert!(c.chat(user(), stream(true)).await.expect_err("held headers").is_timeout());
}
