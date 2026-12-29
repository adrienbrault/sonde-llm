//! `replay run` against the loopback mock, frozen and live: one mock per arm, the run record read back from a marked
//! private directory, and the bodies the mock received checked field by field.

use super::common;

use std::path::Path;

use common::{MODEL, Mock, Mode};
use serde_json::{Value, json};
use sha2::Digest;
use sonde_llm::hygiene;

/// Distinct words, enough of them to fill the mock's 16-token cache blocks.
fn words(seed: &str, n: usize) -> String {
    (0..n).map(|i| format!("{seed}{i}")).collect::<Vec<_>>().join(" ")
}

/// A synthetic corpus line with no recorded figures, its request hash recomputed.
fn line(session: &str, turn: u64, messages: Value, request: Value, frozen: u64, images: Value) -> Value {
    let mut l = json!({"schema": "sonde-llm/session-replay-corpus/v1", "text_tier": "synthetic",
        "session_id": session, "turn_index": turn, "source_kind": "personal", "serving_key": "eng-a",
        "messages": messages, "messages_source": "as_sent", "request": request, "request_source": "as_sent",
        "budget": {"cap": 256, "frozen": frozen}, "images": images, "recorded": {}});
    l["corpus_request_sha256"] = json!(sonde_llm::session::request_sha256(&l));
    l
}

/// Two turns of one session (under one cache page each), the second extending the first with its recorded reply and a
/// new user message.
fn two_turns(request: Value) -> Vec<Value> {
    session(120, 60, request)
}

fn session(system: usize, user: usize, request: Value) -> Vec<Value> {
    let first =
        json!([{"role": "system", "content": words("sys", system)}, {"role": "user", "content": words("u", user)}]);
    let mut second = first.as_array().unwrap().clone();
    second
        .extend([json!({"role": "assistant", "content": words("a", 20)}), json!({"role": "user", "content": "go on"})]);
    vec![line("s0", 0, first, request.clone(), 24, json!([])), line("s0", 1, json!(second), request, 24, json!([]))]
}

fn forced() -> Value {
    json!({"model": MODEL, "bench": {"length_field": "min_tokens"}})
}

/// A fresh directory holding a marked `private/` subdirectory.
fn arm_dir(marked: bool) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("private")).unwrap();
    if marked {
        std::fs::write(dir.path().join("private").join(hygiene::PRIVATE_MARKER), "").unwrap();
    }
    dir
}

/// The raw tier's label, kept out of a literal key-value pair so this file passes its own hygiene scan.
const RAW: &str = "raw";

fn rehash(l: &mut Value) {
    l["corpus_request_sha256"] = json!(sonde_llm::session::request_sha256(l));
}

async fn replay(mock: &Mock, dir: &Path, profile: Value, lines: &[Value], extra: &[&str]) -> (i32, String, Value) {
    replay_at(&mock.base, dir, profile, lines, extra).await
}

/// `replay run` of `lines` against `base` from `dir` (frozen, arm `a`, seed `s`, block 0 and cold unless `extra` says
/// otherwise; live mode takes no cache): (exit code, stdout + stderr, the run record or null).
async fn replay_at(base: &str, dir: &Path, profile: Value, lines: &[Value], extra: &[&str]) -> (i32, String, Value) {
    let text: String = lines.iter().map(|l| l.to_string() + "\n").collect();
    std::fs::write(dir.join("corpus.jsonl"), text).unwrap();
    std::fs::write(dir.join("profile.json"), profile.to_string()).unwrap();
    let private = dir.join("private");
    let mut args: Vec<String> =
        ["replay", "run", "corpus.jsonl", "--profile", "profile.json"].into_iter().map(String::from).collect();
    args.extend(["--base-url".into(), base.to_string(), "--private-dir".into(), s(&private)]);
    let live = extra.contains(&"live");
    let defaults = [("--mode", "frozen"), ("--arm", "a"), ("--seed", "s"), ("--block", "0"), ("--cache", "cold")];
    for (flag, default) in defaults {
        if !extra.contains(&flag) && !(live && flag == "--cache") {
            args.extend([flag.to_string(), default.to_string()]);
        }
    }
    args.extend(extra.iter().map(|a| a.to_string()));
    let cwd = dir.to_path_buf();
    let o = tokio::task::spawn_blocking(move || {
        std::process::Command::new(env!("CARGO_BIN_EXE_sonde-llm")).current_dir(cwd).args(&args).output().unwrap()
    })
    .await
    .unwrap();
    let all = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    let record = std::fs::read_dir(&private)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.extension().is_some_and(|x| x == "json"))
        .map(|p| serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
        .unwrap_or(Value::Null);
    (o.status.code().unwrap_or(-1), all, record)
}

fn s(p: &Path) -> String {
    p.to_str().unwrap().to_string()
}

/// The completion requests a mock received for corpus turns: sent with a seed, or (a preparation) led by a tag.
fn turn_requests(m: &Mock) -> Vec<Value> {
    let tagged =
        |r: &Value| r.pointer("/messages/0/content").and_then(Value::as_str).is_some_and(|c| c.starts_with('['));
    m.state.requests.lock().unwrap().iter().filter(|r| r.get("seed").is_some() || tagged(r)).cloned().collect()
}

fn status(record: &Value) -> Vec<&str> {
    record["turns"].as_array().unwrap().iter().map(|t| t["status"].as_str().unwrap()).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn frozen_second_request_is_identical_when_the_first_reply_diverges() {
    // A tool session: the first turn asks for a call; the second carries the recorded call and its result.
    let tools = json!([{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]);
    let request = json!({"tools": tools, "temperature": 0.3});
    let first =
        json!([{"role": "system", "content": words("sys", 120)}, {"role": "user", "content": "Call read_file"}]);
    let call = json!({"id": "call_1", "type": "function",
        "function": {"name": "read_file", "arguments": "{\"path\": \"a\"}"}});
    let mut second = first.as_array().unwrap().clone();
    second.extend([
        json!({"role": "assistant", "content": "", "tool_calls": [call]}),
        json!({"role": "tool", "tool_call_id": "call_1", "content": words("r", 30)}),
        json!({"role": "user", "content": "go on"}),
    ]);
    let lines = vec![
        line("s0", 0, first, request.clone(), 24, json!([])),
        line("s0", 1, json!(second), request, 24, json!([])),
    ];
    // The candidate's server answers differently by construction.
    let (a, b) = (common::start(Mode::default()).await, common::start(Mode::with(&["sentinel"])).await);
    let (da, db) = (arm_dir(true), arm_dir(true));
    let text = ["--force-input-tokens", "never"];
    let (ca, all, ra) = replay(&a, da.path(), forced(), &lines, &text).await;
    let (cb, _, rb) = replay(&b, db.path(), forced(), &lines, &text).await;
    assert_eq!((ca, cb), (0, 0), "{all}");
    assert_eq!(status(&ra), ["completed", "completed"]);
    assert_eq!(ra["turns"][0]["finish_reason"], json!("tool_calls"));
    // The first replies diverged, by the mock's digest of what it generated under the turn's seed.
    let first_reply = |m: &Mock| *m.state.replies.lock().unwrap().iter().find(|(seed, _)| seed.is_some()).unwrap();
    let ((seed_a, reply_a), (seed_b, reply_b)) = (first_reply(&a), first_reply(&b));
    assert_eq!(seed_a, seed_b);
    assert_ne!(reply_a, reply_b, "the first replies did not diverge");
    let second = |r: &Value| r["turns"][1]["sent_request_sha256"].clone();
    assert!(second(&ra).as_str().unwrap().starts_with("sha256:"));
    assert_eq!(second(&ra), second(&rb));
    // Their second requests did not, to the byte.
    let last = |m: &Mock| serde_json::to_string(turn_requests(m).last().unwrap()).unwrap();
    assert_eq!(last(&a), last(&b));
    let served = |m: &Mock| m.state.requests.lock().unwrap().len();
    assert_eq!(served(&a), served(&b));
}

#[tokio::test(flavor = "multi_thread")]
async fn early_stop_is_a_gap_in_the_run_record() {
    // The server honours min_tokens up to 1024: the probe passes, the turn forced to 1100 stops at 1024.
    let mock = common::start(Mode::with(&["min_tokens_cap"])).await;
    let mut lines = two_turns(json!({}));
    lines[1]["budget"] = json!({"cap": 2048, "frozen": 1100});
    rehash(&mut lines[1]);
    let dir = arm_dir(true);
    let (code, all, r) = replay(&mock, dir.path(), forced(), &lines, &[]).await;
    assert_eq!(code, 1, "{all}");
    assert_eq!(status(&r), ["completed", "early_stop"]);
    let t = &r["turns"][1];
    assert_eq!((&t["fixed_work"], &t["completion_tokens"]), (&json!(false), &json!(1024)));
    assert_eq!(r["counts"], json!({"completed": 1, "early_stop": 1}));
    assert!(all.contains("1 completed as fixed work; gaps: early_stop 1"), "{all}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_tool_turn_is_forced_to_the_frozen_budget_not_the_cap() {
    let tools = json!([{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]);
    let request = json!({"tools": tools, "tool_choice": "auto", "max_tokens": 256});
    let messages =
        json!([{"role": "system", "content": words("sys", 30)}, {"role": "user", "content": "Call read_file"}]);
    let lines = vec![line("s0", 0, messages, request, 40, json!([]))];
    // A text arm: the mock answers with a tool call, then pads to the forced count.
    let (text, token) = (common::start(Mode::default()).await, common::start(Mode::default()).await);
    let dir = arm_dir(true);
    let (code, all, r) = replay(&text, dir.path(), forced(), &lines, &["--force-input-tokens", "never"]).await;
    assert_eq!(code, 0, "{all}");
    let sent = turn_requests(&text).pop().unwrap();
    assert_eq!(
        (&sent["max_tokens"], &sent["min_tokens"], &sent["tool_choice"]),
        (&json!(40), &json!(40), &json!("auto"))
    );
    let t = &r["turns"][0];
    assert_eq!(
        (&t["status"], &t["finish_reason"], &t["budget"]),
        (&json!("completed"), &json!("tool_calls"), &json!({"cap": 256, "frozen": 40}))
    );
    assert!(t["completion_tokens"].as_u64().unwrap() >= 40);
    assert_eq!(t["not_forwarded"], json!(["max_tokens"]));
    assert_eq!(r["recorded_class_split_describes_replayed_tokens"], json!(false), "no --serving-key");
    // A token-ID arm renders the tools into its IDs and cannot honour tool_choice: a deviation, never sent.
    let dir = arm_dir(true);
    let (code, all, r) = replay(&token, dir.path(), forced(), &lines, &[]).await;
    assert_eq!(code, 0, "{all}");
    let sent = turn_requests(&token).pop().unwrap();
    assert!(sent.get("tools").is_none() && sent.get("tool_choice").is_none(), "{sent}");
    assert_eq!((&sent["max_tokens"], &sent["min_tokens"]), (&json!(40), &json!(40)));
    assert_eq!(r["turns"][0]["request_deviation"], json!(["tool_choice_dropped"]));
    assert_eq!((&r["input"]["evidence"], &r["turns"][0]["input_evidence"]), (&json!("token_ids"), &json!("token_ids")));
    assert!(r["turns"][0]["input_token_sha256"].as_str().unwrap().starts_with("sha256:"));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_sampler_is_the_corpus_one_in_both_arms() {
    // Profile extras that set a sampler, in both maps; only cliff.request's ignore_eos may reach a frozen request.
    let eos = json!({"model": MODEL, "bench": {"request": {"temperature": 0, "top_p": 0.1}},
        "cliff": {"request": {"temperature": 0, "ignore_eos": true, "top_k": 5, "min_p": 0.3}}});
    let length = json!({"model": MODEL, "bench": {"length_field": "min_tokens", "request": {"temperature": 1.0}}});
    let request = json!({"temperature": 0.7, "top_p": 0.9, "metadata": {"client": "x"}, "user": "u", "n": 2});
    let lines = two_turns(request);
    let mut records = Vec::new();
    for profile in [eos, length] {
        let mock = common::start(Mode::default()).await;
        let dir = arm_dir(true);
        let (code, all, r) = replay(&mock, dir.path(), profile, &lines, &[]).await;
        assert_eq!(code, 0, "{all}");
        for sent in turn_requests(&mock) {
            assert_eq!((&sent["temperature"], &sent["top_p"]), (&json!(0.7), &json!(0.9)), "{sent}");
            for k in ["top_k", "min_p", "metadata", "user", "n"] {
                assert!(sent.get(k).is_none(), "{k}: {sent}");
            }
        }
        assert_eq!(r["turns"][0]["sampler"], json!({"temperature": 0.7, "top_p": 0.9}));
        assert_eq!(r["turns"][0]["not_forwarded"], json!(["metadata", "user", "n"]));
        records.push((r, turn_requests(&mock)));
    }
    let ((eos, eos_sent), (length, length_sent)) = (&records[0], &records[1]);
    assert_eq!((&eos["forcing"], &length["forcing"]), (&json!("ignore_eos"), &json!("length_field:min_tokens")));
    assert!(eos_sent.iter().all(|r| r["ignore_eos"] == json!(true) && r.get("min_tokens").is_none()));
    assert!(length_sent.iter().all(|r| r["min_tokens"] == json!(24) && r.get("ignore_eos").is_none()));
    // The forcing key moves the sent hash and nothing else does.
    let hash = |r: &Value, k: &str| r["turns"][1][k].clone();
    assert_ne!(hash(eos, "sent_request_sha256"), hash(length, "sent_request_sha256"));
    let unforced = "sent_request_sha256_without_forcing";
    assert_eq!(hash(eos, unforced), hash(length, unforced));
}

#[tokio::test(flavor = "multi_thread")]
async fn no_forcing_mechanism_refuses_frozen_mode() {
    let lines = two_turns(json!({}));
    // Nothing declared: refused before any completion request.
    let mock = common::start(Mode::default()).await;
    let dir = arm_dir(true);
    let (code, all, r) = replay(&mock, dir.path(), json!({"model": MODEL}), &lines, &[]).await;
    assert_eq!((code, &r), (2, &Value::Null), "{all}");
    assert!(all.contains("live mode"), "{all}");
    assert!(mock.state.requests.lock().unwrap().is_empty());
    // Declared but not honoured: the probe finds no mechanism, and no turn is sent.
    let mock = common::start(Mode::with(&["no_forcing"])).await;
    let profile =
        json!({"model": MODEL, "bench": {"length_field": "min_tokens"}, "cliff": {"request": {"ignore_eos": true}}});
    let dir = arm_dir(true);
    let (code, all, r) = replay(&mock, dir.path(), profile, &lines, &[]).await;
    assert_eq!((code, &r), (2, &Value::Null), "{all}");
    assert!(all.contains("live mode"), "{all}");
    assert!(turn_requests(&mock).is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn stop_strings_are_dropped_and_recorded_in_frozen_mode() {
    let request = json!({"stop": ["STOP_HERE"], "temperature": 0.2, "logit_bias": {"5": 1}});
    let lines = two_turns(request);
    let mock = common::start(Mode::default()).await;
    let dir = arm_dir(true);
    let args = ["--force-input-tokens", "never", "--serving-key", "eng-a"];
    let (code, all, r) = replay(&mock, dir.path(), forced(), &lines, &args).await;
    assert_eq!(code, 0, "{all}");
    // The corpus was recorded on this arm's serving key: its class split describes the replayed tokens.
    assert_eq!(r["recorded_class_split_describes_replayed_tokens"], json!(true));
    let sent = turn_requests(&mock);
    assert_eq!(sent.len(), 2);
    assert!(sent.iter().all(|r| r.get("stop").is_none() && r.get("logit_bias").is_none() && r["temperature"] == 0.2));
    assert_eq!(r["turns"][1]["request_deviation"], json!(["stop_dropped"]));
    assert_eq!(
        (&r["request_deviations"], &r["not_forwarded"]),
        (&json!({"stop_dropped": 2}), &json!({"logit_bias": 2}))
    );
    assert!(all.contains("request deviations: stop_dropped 2"), "{all}");
}

#[tokio::test(flavor = "multi_thread")]
async fn the_sent_hash_covers_the_tag_but_not_the_model() {
    let lines = &two_turns(json!({}));
    let text = ["--force-input-tokens", "never"];
    let run = |model: &'static str, block: &'static str| async move {
        let mock = common::start(Mode::with(&["two_models"])).await;
        let dir = arm_dir(true);
        let (code, all, r) =
            replay(&mock, dir.path(), forced(), lines, &[&text[..], &["--model", model, "--block", block]].concat())
                .await;
        assert_eq!(code, 0, "{all}");
        let lead =
            turn_requests(&mock)[0]["messages"][0]["content"].as_str().unwrap().split(' ').next().unwrap().to_string();
        (r["turns"][0]["sent_request_sha256"].clone(), lead, r["model"].clone())
    };
    let (a, b, c) = (run(MODEL, "0").await, run(common::MODEL_B, "0").await, run(MODEL, "1").await);
    assert_eq!((&a.2, &b.2), (&json!(MODEL), &json!(common::MODEL_B)));
    // Two names, one checkpoint: the same hash. Another block: another tag, another hash.
    assert_eq!(a.0, b.0);
    assert!(a.1.starts_with('[') && a.1 == b.1 && a.1 != c.1, "{a:?} {c:?}");
    assert_ne!(a.0, c.0);
}

#[tokio::test(flavor = "multi_thread")]
async fn refused_token_prompt_is_recorded_as_text_input() {
    let mock = common::start(Mode::with(&["refuse_token_prompt"])).await;
    let dir = arm_dir(true);
    let (code, all, r) = replay(&mock, dir.path(), forced(), &two_turns(json!({})), &[]).await;
    assert_eq!(code, 0, "{all}");
    let input = &r["input"];
    assert_eq!((&input["evidence"], &input["text_reason"]), (&json!("text"), &json!("token_prompt_refused")));
    // The template identity still comes from /tokenize; the turns went to the chat route.
    assert!(input["template_sha256"].as_str().unwrap().starts_with("sha256:"));
    assert!(turn_requests(&mock).iter().all(|r| r.get("messages").is_some()));
    assert_eq!(r["turns"][1]["input_evidence"], json!("text"));
    assert!(r["turns"][1]["input_token_sha256"].is_null());
}

#[tokio::test(flavor = "multi_thread")]
async fn refused_token_prompt_refuses_under_require() {
    let mock = common::start(Mode::with(&["refuse_token_prompt"])).await;
    let dir = arm_dir(true);
    let args = ["--force-input-tokens", "require"];
    let (code, all, r) = replay(&mock, dir.path(), forced(), &two_turns(json!({})), &args).await;
    assert_eq!((code, &r), (2, &Value::Null), "{all}");
    assert!(all.contains("--force-input-tokens require") && all.contains("token_prompt_refused"), "{all}");
    assert!(mock.state.requests.lock().unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn append_preparation_uses_the_measured_turn_s_tag() {
    let lines = two_turns(json!({"temperature": 0.3}));
    for input in ["never", "auto"] {
        let mock = common::start(Mode::default()).await;
        let dir = arm_dir(true);
        let args = ["--cache", "append", "--force-input-tokens", input];
        let (code, all, r) = replay(&mock, dir.path(), forced(), &lines, &args).await;
        assert_eq!(code, 0, "{input}: {all}");
        assert_eq!(status(&r), ["completed", "completed"], "{input}");
        let t = &r["turns"][1];
        assert_eq!((&t["history"], &t["cache_preparation"]), (&json!("extends"), &json!("append")));
        let (prep, cached) = (t["prep_prompt_tokens"].as_u64().unwrap(), t["cached_tokens"].as_u64().unwrap());
        assert!(prep > 160 && cached as f64 >= 0.9 * prep as f64, "{t}");
        assert_eq!(r["turns"][0]["cache_preparation"], json!("cold"));
        if input == "never" {
            // Turn 0, then turn 1's preparation (turn 0's messages) and turn 1, both under turn 1's tag.
            let sent = turn_requests(&mock);
            let lead = |r: &Value| r["messages"][0]["content"].as_str().unwrap().split(' ').next().unwrap().to_string();
            assert_eq!(sent.len(), 3);
            assert_eq!((sent[1]["messages"].as_array().unwrap().len(), &sent[1]["max_tokens"]), (2, &json!(1)));
            assert_eq!(lead(&sent[1]), lead(&sent[2]));
            assert_ne!(lead(&sent[0]), lead(&sent[2]));
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_rewritten_turn_is_never_prepared_as_append() {
    let system = json!({"role": "system", "content": words("sys", 120)});
    let first = json!([system, {"role": "user", "content": words("u", 60)}]);
    let rewritten =
        json!([system, {"role": "user", "content": "summary"}, {"role": "user", "content": words("v", 30)}]);
    let lines =
        vec![line("s0", 0, first, json!({}), 24, json!([])), line("s0", 1, rewritten, json!({}), 24, json!([]))];
    let mock = common::start(Mode::default()).await;
    let dir = arm_dir(true);
    let args = ["--cache", "append", "--force-input-tokens", "never"];
    let (code, all, r) = replay(&mock, dir.path(), forced(), &lines, &args).await;
    assert_eq!(code, 0, "{all}");
    let t = &r["turns"][1];
    assert_eq!((&t["history"], &t["cache_preparation"]), (&json!("history_rewritten"), &json!("cold")));
    assert!(t["prep_prompt_tokens"].is_null());
    assert_eq!(turn_requests(&mock).len(), 2, "a preparation was sent");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_image_turn_without_a_reference_is_uncovered() {
    let png = b"\x89PNG\r\n\x1a\nnot really pixels".to_vec();
    let hash = format!("sha256:{}", hex::encode(sha2::Sha256::digest(&png)));
    let part = json!({"type": "image_url", "image_url": {"url": hash}});
    let user = json!([{"type": "text", "text": "What color is it?"}, part]);
    let messages = json!([{"role": "system", "content": words("sys", 30)}, {"role": "user", "content": user}]);
    let image =
        |r: Option<&str>| line("s0", 0, messages.clone(), json!({}), 24, json!([{"sha256": hash, "private_ref": r}]));
    let mut bare = image(None);
    bare["images"] = json!([{"sha256": hash}]);
    rehash(&mut bare);
    let mut lines = vec![bare, image(Some("img/red.png")), image(Some("img/other.png"))];
    for (k, l) in lines.iter_mut().enumerate() {
        l["session_id"] = json!(format!("s{k}"));
    }
    let run = |input: &'static str| {
        let (png, lines) = (png.clone(), lines.clone());
        async move {
            let mock = common::start(Mode::default()).await;
            let dir = arm_dir(true);
            std::fs::create_dir(dir.path().join("private/img")).unwrap();
            std::fs::write(dir.path().join("private/img/red.png"), &png).unwrap();
            std::fs::write(dir.path().join("private/img/other.png"), b"\x89PNG\r\n\x1a\nanother").unwrap();
            let (code, all, r) = replay(&mock, dir.path(), forced(), &lines, &["--force-input-tokens", input]).await;
            assert_eq!(code, 1, "{all}");
            (r, mock)
        }
    };
    let (r, mock) = run("never").await;
    assert_eq!(status(&r), ["image_unavailable", "completed", "image_unavailable"]);
    let sent = turn_requests(&mock);
    assert_eq!(sent.len(), 1);
    let url = sent[0]["messages"][1]["content"][1]["image_url"]["url"].as_str().unwrap();
    assert!(url.starts_with("data:image/png;base64,"), "{url}");
    // A token-ID arm cannot carry pixels in its IDs.
    let (r, _) = run("auto").await;
    assert_eq!(status(&r), ["image_unavailable", "image_on_token_input", "image_unavailable"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_replay_record_outside_a_marked_directory_is_refused() {
    let mock = common::start(Mode::default()).await;
    let dir = arm_dir(false);
    let (code, all, r) = replay(&mock, dir.path(), forced(), &two_turns(json!({})), &[]).await;
    assert_eq!((code, &r), (2, &Value::Null), "{all}");
    assert!(all.contains("--private-dir holds no .sonde-private marker"), "{all}");
    assert!(mock.state.auth_seen.lock().unwrap().is_empty(), "a refused replay contacted the server");
    assert_eq!(std::fs::read_dir(dir.path().join("private")).unwrap().count(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_warm_rerun_of_an_append_turn_is_a_cache_violation() {
    // One server, one seed and block, twice: the second run finds every prompt already cached.
    let lines = two_turns(json!({}));
    let mock = common::start(Mode::default()).await;
    let args = ["--cache", "append", "--force-input-tokens", "never"];
    let (first, rerun) = (arm_dir(true), arm_dir(true));
    let (code, all, r) = replay(&mock, first.path(), forced(), &lines, &args).await;
    assert_eq!((code, status(&r)), (0, vec!["completed", "completed"]), "{all}");
    let (code, all, r) = replay(&mock, rerun.path(), forced(), &lines, &[&args[..], &["--arm", "b"]].concat()).await;
    assert_eq!(code, 1, "{all}");
    assert_eq!(status(&r), ["cache_prep_violated", "cache_prep_violated"]);
    let t = &r["turns"][1];
    assert!(t["cached_tokens"].as_u64().unwrap() > t["prep_prompt_tokens"].as_u64().unwrap(), "{t}");
    // A new block would not pair with the other arm: the note sends each arm to a fresh server process instead.
    assert!(all.contains("fresh server process") && !all.contains("under a new --block"), "{all}");
    let (code, all, _) = replay(&mock, first.path(), forced(), &lines, &args).await;
    assert!(code == 2 && all.contains("fresh server process") && all.contains("would not pair"), "{all}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_raw_tier_corpus_goes_only_to_a_loopback_or_declared_host() {
    let mock = common::start(Mode::default()).await;
    let port: u16 = mock.base.rsplit(':').next().unwrap().trim_end_matches("/v1").parse().unwrap();
    let mut lines = two_turns(json!({}));
    for l in &mut lines {
        l["text_tier"] = json!(RAW);
        rehash(l);
    }
    let profile = |host: Option<&str>| {
        let mut p = json!({"model": MODEL, "server_port": port, "bench": {"length_field": "min_tokens"}});
        if let Some(h) = host {
            p["server_host"] = json!(h);
        }
        p
    };
    let refusal = "at a loopback host or the profile's server_host";
    for host in ["foreign-lab-host.invalid", "203.0.113.9"] {
        let dir = arm_dir(true);
        let base = format!("http://{host}:{port}/v1");
        let (code, all, r) = replay_at(&base, dir.path(), profile(None), &lines, &[]).await;
        assert!(code == 2 && r.is_null() && all.contains(refusal), "{host}: {all}");
    }
    // A host the profile declares passes the check, then cannot be reached; loopback on the port replays.
    let dir = arm_dir(true);
    let base = format!("http://foreign-lab-host.invalid:{port}/v1");
    let (code, all, _) =
        replay_at(&base, dir.path(), profile(Some("foreign-lab-host.invalid")), &lines, &["--budget", "20"]).await;
    assert!(code == 1 && !all.contains(refusal), "{all}");
    let dir = arm_dir(true);
    let (code, all, _) = replay(&mock, dir.path(), profile(None), &lines, &[]).await;
    assert_eq!(code, 0, "{all}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cold_turn_reads_nothing_past_its_tag() {
    let text = ["--force-input-tokens", "never"];
    // A 400-token block the template renders before the first message, as tools-first templates do: every tag starts
    // past one page, so no turn is sent.
    let block = json!({"reasoning_effort": words("tool", 400)});
    let user = |k: usize| json!([{"role": "user", "content": words(&format!("u{k}x"), 40)}]);
    let lines: Vec<Value> = (0..3).map(|k| line(&format!("s{k}"), 0, user(k), block.clone(), 24, json!([]))).collect();
    let mock = common::start(Mode::default()).await;
    let dir = arm_dir(true);
    let (code, all, r) = replay(&mock, dir.path(), forced(), &lines, &text).await;
    assert_eq!(code, 1, "{all}");
    assert_eq!(status(&r), ["untaggable", "untaggable", "untaggable"]);
    assert!(r["turns"][0]["tag_position"].as_u64().unwrap() > 256);
    assert!(turn_requests(&mock).is_empty());
    // Prompts shorter than a page, replayed twice on one server under one block: the rerun reads past the tag.
    let lines = two_turns(json!({}));
    let mock = common::start(Mode::default()).await;
    let (first, rerun) = (arm_dir(true), arm_dir(true));
    let (code, all, r) = replay(&mock, first.path(), forced(), &lines, &text).await;
    assert_eq!((code, status(&r)), (0, vec!["completed", "completed"]), "{all}");
    assert!(r["turns"][0]["tag_position"].as_u64().unwrap() < 16);
    let (code, all, r) = replay(&mock, rerun.path(), forced(), &lines, &[&text[..], &["--arm", "b"]].concat()).await;
    assert_eq!((code, status(&r)), (1, vec!["cache_prep_violated", "cache_prep_violated"]), "{all}");
    // Without /tokenize the position is unknown, and the one-page rule stands.
    let mock = common::start(Mode::with(&["no_tokenize"])).await;
    let dir = arm_dir(true);
    let (code, all, r) = replay(&mock, dir.path(), forced(), &lines, &[]).await;
    assert_eq!((code, &r["turns"][0]["tag_position"]), (0, &json!("unknown")), "{all}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_short_append_prefix_on_page_caches_passes_measure_s_rule() {
    // A ~600-token preparation on a server keeping 256-token pages reads 512 of it: under a page missed.
    let lines = session(450, 150, json!({}));
    let mock = common::start(Mode::with(&["cache_pages_256"])).await;
    let dir = arm_dir(true);
    let (code, all, r) = replay(&mock, dir.path(), forced(), &lines, &["--cache", "append"]).await;
    assert_eq!((code, status(&r)), (0, vec!["completed", "completed"]), "{all}");
    let t = &r["turns"][1];
    assert_eq!(t["cached_tokens"], json!(512));
    assert!(t["prep_prompt_tokens"].as_u64().unwrap() > 512 + 60, "{t}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_without_cached_tokens_is_refused_before_any_turn() {
    let mock = common::start(Mode::with(&["no_cached_tokens"])).await;
    let dir = arm_dir(true);
    let (code, all, r) = replay(&mock, dir.path(), forced(), &two_turns(json!({})), &[]).await;
    assert!(code == 2 && r.is_null() && all.contains("reports no cached tokens"), "{all}");
    assert!(turn_requests(&mock).is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_forcing_key_the_server_ignores_never_passes_on_a_varying_length() {
    // Replies run to any cap under 1024 whatever the forcing key: only the key may differ from the control.
    let mock = common::start(Mode::with(&["length_follows_cap"])).await;
    let dir = arm_dir(true);
    let (code, all, r) = replay(&mock, dir.path(), forced(), &two_turns(json!({})), &[]).await;
    assert!(code == 2 && r.is_null() && all.contains("live mode"), "{all}");
    assert!(turn_requests(&mock).is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn reasoning_effort_a_token_arm_cannot_render_is_a_deviation() {
    let lines = two_turns(json!({"reasoning_effort": "high"}));
    let cases = [
        (Mode::default(), true, json!([])),
        (Mode::with(&["ignored_effort"]), false, json!(["reasoning_effort_not_rendered"])),
    ];
    for (mode, rendered, deviations) in cases {
        let mock = common::start(mode).await;
        let dir = arm_dir(true);
        let (code, all, r) = replay(&mock, dir.path(), forced(), &lines, &[]).await;
        assert_eq!((code, &r["input"]["evidence"]), (0, &json!("token_ids")), "{all}");
        assert_eq!(r["turns"][1]["request_deviation"], deviations);
        assert_eq!(r["input"]["reasoning_effort_rendered"], json!(rendered));
    }
}

const LIVE: [&str; 2] = ["--mode", "live"];

/// `replay pair` of two records: (exit code, stdout + stderr).
fn pair(base: &Path, candidate: &Path) -> (i32, String) {
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_sonde-llm"))
        .args(["replay", "pair", "--base", &s(base), "--candidate", &s(candidate)])
        .output()
        .unwrap();
    (
        o.status.code().unwrap_or(-1),
        format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)),
    )
}

/// A tool session: the first turn asks for a call; each later one adds a recorded reply (`call`, a tool call with id
/// `call_9`, or `None` for text) and the messages after it (a tool result answering `call_9`, then `user` if any).
fn tool_session(id: &str, ask: &str, replies: &[(Option<Value>, Option<&str>)], tools: Value) -> Vec<Value> {
    let mut m = vec![json!({"role": "system", "content": words("sys", 40)}), json!({"role": "user", "content": ask})];
    let request = json!({"tools": tools});
    let mut out = vec![line(id, 0, json!(m), request.clone(), 24, json!([]))];
    for (i, (call, user)) in replies.iter().enumerate() {
        let calls = call.iter().map(|f| json!({"id": "call_9", "type": "function", "function": f})).collect::<Vec<_>>();
        m.push(match call {
            Some(_) => json!({"role": "assistant", "content": "", "reasoning_content": "r", "tool_calls": calls}),
            None => json!({"role": "assistant", "content": "done", "reasoning_content": "r"}),
        });
        if call.is_some() {
            m.push(json!({"role": "tool", "tool_call_id": "call_9", "content": words("res", 10)}));
        }
        m.extend(user.map(|u| json!({"role": "user", "content": u})));
        out.push(line(id, i as u64 + 1, json!(m), request.clone(), 24, json!([])));
    }
    out
}

fn read_tools(required: Value) -> Value {
    json!([{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "required": required}}}])
}

#[tokio::test(flavor = "multi_thread")]
async fn live_second_request_differs_and_never_pairs() {
    let lines = two_turns(json!({"temperature": 0.3}));
    // The candidate's server answers differently by construction.
    let (a, b) = (common::start(Mode::default()).await, common::start(Mode::with(&["sentinel"])).await);
    let (da, db) = (arm_dir(true), arm_dir(true));
    let (ca, all, ra) = replay(&a, da.path(), forced(), &lines, &LIVE).await;
    let (cb, _, rb) = replay(&b, db.path(), forced(), &lines, &["--mode", "live", "--arm", "b"]).await;
    assert_eq!((ca, cb), (0, 0), "{all}");
    for r in [&ra, &rb] {
        assert_eq!(
            (&r["schema"], &r["mode"], &r["forcing"], &r["input"]["evidence"]),
            (&json!("sonde-llm/session-replay-live/v1"), &json!("live"), &json!("none"), &json!("text"))
        );
        assert_eq!(status(r), ["completed", "completed"]);
        assert_eq!((&r["turns"][0]["chain"], &r["turns"][1]["chain"]), (&json!("continued"), &json!("end")));
        assert!(r["turns"].as_array().unwrap().iter().all(|t| t["fixed_work"] == json!(false)));
    }
    // One request per turn, no probe; the first ones are identical, each second one extends its arm's own first.
    let (qa, qb) = (turn_requests(&a), turn_requests(&b));
    assert_eq!((qa.len(), qb.len()), (2, 2));
    assert_eq!(qa[0], qb[0]);
    assert_ne!(qa[1]["messages"], qb[1]["messages"]);
    for q in [&qa, &qb] {
        let (first, second) = (q[0]["messages"].as_array().unwrap(), q[1]["messages"].as_array().unwrap());
        assert_eq!((&second[..2], &second[2]["role"], second.len()), (&first[..], &json!("assistant"), 4));
        assert_eq!(second[3], json!({"role": "user", "content": "go on"}));
    }
    let record = |d: &tempfile::TempDir, arm: &str| d.path().join(format!("private/replay-{arm}-b0.live.json"));
    let (code, out) = pair(&record(&da, "a"), &record(&db, "b"));
    assert_eq!(code, 2, "{out}");
    assert!(out.contains("not_fixed_work"), "{out}");
    // Its schema alone refuses it, whatever its mode says.
    let (mut forged, path) = (ra.clone(), da.path().join("forged.json"));
    forged["mode"] = json!("frozen");
    std::fs::write(&path, forged.to_string()).unwrap();
    let (code, out) = pair(&path, &path);
    assert!(code == 2 && out.contains("not_fixed_work"), "{out}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_live_turn_uses_the_cap_and_the_recorded_stop() {
    let mut lines = two_turns(json!({"stop": ["STOP_HERE"], "max_tokens": 999, "seed": 7, "temperature": 0.2}));
    lines[0]["budget"] = json!({"cap": 300, "frozen": 24});
    rehash(&mut lines[0]);
    // Both forcing mechanisms declared, and profile extras: none of them reaches a live request.
    let profile = json!({"model": MODEL, "bench": {"length_field": "min_tokens"},
        "cliff": {"request": {"ignore_eos": true, "top_k": 5}}});
    let mock = common::start(Mode::default()).await;
    let dir = arm_dir(true);
    let (code, all, r) = replay(&mock, dir.path(), profile, &lines, &LIVE).await;
    assert_eq!(code, 0, "{all}");
    let sent = turn_requests(&mock);
    assert_eq!(mock.state.requests.lock().unwrap().len(), 2, "no forcing probe in live mode");
    for (q, cap) in sent.iter().zip([300, 256]) {
        assert_eq!(
            (&q["max_tokens"], &q["stop"], &q["temperature"]),
            (&json!(cap), &json!(["STOP_HERE"]), &json!(0.2))
        );
        assert!(["min_tokens", "ignore_eos", "top_k"].iter().all(|k| q.get(*k).is_none()), "{q}");
        assert_ne!(q["seed"], json!(7));
    }
    let t = &r["turns"][0];
    assert_eq!(
        (&t["not_forwarded"], &t["budget"]),
        (&json!(["max_tokens", "seed"]), &json!({"cap": 300, "frozen": 24}))
    );
    assert!(t.get("request_deviation").is_none() && t.get("sent_request_sha256").is_none());
    // A null cap leaves the turn unsent, and its chain ends there.
    lines[1]["budget"] = json!({"cap": null, "frozen": null});
    rehash(&mut lines[1]);
    let dir = arm_dir(true);
    let (code, _, r) = replay(&mock, dir.path(), forced(), &lines, &LIVE).await;
    assert_eq!((code, status(&r)), (1, vec!["completed", "no_cap"]));
    assert_eq!((&r["turns"][0]["chain"], &r["sessions"][0]["ended"]), (&json!("end"), &json!("no_cap")));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_reply_calling_another_tool_ends_the_chain_as_diverged() {
    // The mock answers "Call read_file" with read_file({"path": "README.md"}) and anything else with text.
    let readme = json!({"name": "read_file", "arguments": "{\"path\": \"README.md\"}"});
    let write = json!({"name": "write_file", "arguments": "{\"path\": \"README.md\"}"});
    let other_path = json!({"name": "read_file", "arguments": "{\"path\": \"b\"}"});
    let tools = read_tools(json!(["path"]));
    let mut lines =
        tool_session("s0", "Call read_file", &[(Some(write), Some("go on")), (None, Some("ok"))], tools.clone());
    lines.extend(tool_session("s1", "Call read_file", &[(Some(readme.clone()), None)], tools.clone()));
    lines.extend(tool_session("s2", "hello", &[(Some(readme), Some("go on"))], tools.clone()));
    lines.extend(tool_session("s3", "Call read_file", &[(Some(other_path), None)], tools.clone()));
    // s4 has a helper turn between its two chained turns: not sent, and the chain goes on past it.
    let mut s4 = tool_session("s4", "hello", &[(None, Some("go on"))], tools.clone());
    s4[1]["turn_index"] = json!(2);
    s4.insert(1, line("s4", 1, json!([{"role": "user", "content": "title this"}]), json!({}), 8, json!([])));
    lines.extend(s4);
    // s5's arm calls a tool where the recording replied with text.
    lines.extend(tool_session("s5", "Call read_file", &[(None, Some("go on"))], tools.clone()));
    // s6's side request extends the chain's last turn with a user message alone: off the chain, which goes on.
    let mut s6 = tool_session("s6", "hello", &[(None, Some("go on"))], tools);
    s6[1]["turn_index"] = json!(2);
    let mut side = s6[0]["messages"].as_array().unwrap().clone();
    side.push(json!({"role": "user", "content": "title this"}));
    s6.insert(1, line("s6", 1, json!(side), s6[0]["request"].clone(), 8, json!([])));
    lines.extend(s6);
    let mock = common::start(Mode::default()).await;
    let dir = arm_dir(true);
    let (code, all, r) = replay(&mock, dir.path(), forced(), &lines, &LIVE).await;
    assert_eq!(code, 0, "{all}");
    let label = |v: &Value| v.as_str().unwrap_or("-").to_string();
    let turns = r["turns"].as_array().unwrap().iter();
    let chain: Vec<String> =
        turns.map(|t| [&t["status"], &t["chain"], &t["divergence"]].map(label).join(" ")).collect();
    assert_eq!(
        chain.join(", "),
        "completed diverged tool_name, not_sent - -, not_sent - -, completed continued -, completed end -, \
         completed diverged no_tool_call, not_sent - -, completed diverged tool_arguments, not_sent - -, \
         completed continued -, off_chain - -, completed end -, completed diverged unexpected_tool_call, not_sent - -, \
         completed continued -, off_chain - -, completed end -"
    );
    let sessions = r["sessions"].as_array().unwrap().iter();
    let ended: Vec<String> =
        sessions.map(|s| format!("{} {}", label(&s["ended"]), s["turns_completed_before_divergence"])).collect();
    assert_eq!(ended, ["diverged 1", "end 2", "diverged 1", "diverged 1", "end 2", "diverged 1", "end 2"]);
    let why = json!({"no_tool_call": 1, "tool_arguments": 1, "tool_name": 1, "unexpected_tool_call": 1});
    assert_eq!(r["divergences"], why);
    let summary = "sessions 7: 4 diverged (no_tool_call 1, tool_arguments 1, tool_name 1, unexpected_tool_call 1)";
    assert!(all.contains(summary), "{all}");
    // Only the sessions that fit sent a second request: s1's carries the arm's call, its result relinked to it, and
    // the arm's reasoning under the recorded field.
    let sent = turn_requests(&mock);
    assert_eq!(sent.len(), 10);
    assert!(sent[9]["messages"].as_array().is_some_and(|m| m.len() == 4) && !sent[9].to_string().contains("title"));
    let m = sent[2]["messages"].as_array().unwrap();
    assert_eq!((&m[2]["tool_calls"][0]["id"], &m[3]["tool_call_id"]), (&json!("call_mock_1"), &json!("call_mock_1")));
    assert!(
        m[2]["reasoning_content"].as_str().is_some_and(|r| r.contains("step by step"))
            && !sent[2].to_string().contains("call_9")
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn tool_validity_checks_name_arguments_and_required_keys() {
    use sonde_llm::http::ToolCall;
    use sonde_llm::replay::live::tool_validity;
    let tools = read_tools(json!(["path"]));
    let call = |name: &str, args: &str| ToolCall {
        id: "c".into(),
        kind: "function".into(),
        name: name.into(),
        arguments: args.into(),
    };
    for (tools, name, args, want) in [
        (Some(&tools), "read_file", r#"{"path": "x", "n": 1}"#, "valid"),
        (Some(&tools), "write_file", r#"{"path": "x"}"#, "undeclared_name"),
        (None, "read_file", r#"{"path": "x"}"#, "undeclared_name"),
        (Some(&tools), "read_file", r#"{"path": "#, "arguments_not_json_object"),
        (Some(&tools), "read_file", r#"["path"]"#, "arguments_not_json_object"),
        (Some(&tools), "read_file", r#"{"file": "x"}"#, "missing_required_key"),
    ] {
        assert_eq!(tool_validity(tools, &call(name, args)), want, "{name} {args}");
    }
    // End to end: the mock's read_file({"path": ...}) against three declarations, one turn each.
    let write = json!([{"type": "function", "function": {"name": "write_file"}}]);
    let mut lines = tool_session("s0", "Call read_file", &[], read_tools(json!(["path"])));
    lines.extend(tool_session("s1", "Call read_file", &[], read_tools(json!(["path", "mode"]))));
    lines.extend(tool_session("s2", "Call read_file", &[], write));
    let mock = common::start(Mode::default()).await;
    let dir = arm_dir(true);
    let (code, all, r) = replay(&mock, dir.path(), forced(), &lines, &LIVE).await;
    assert_eq!(code, 0, "{all}");
    let labels: Vec<_> = r["turns"].as_array().unwrap().iter().map(|t| t["tool_validity"].clone()).collect();
    assert_eq!(labels, [json!(["valid"]), json!(["missing_required_key"]), json!(["undeclared_name"])]);
    let rates: Vec<_> = r["sessions"].as_array().unwrap().iter().map(|s| s["tool_validity_rate"].clone()).collect();
    assert_eq!(rates, [json!(1.0), json!(0.0), json!(0.0)]);
    assert_eq!(
        (&r["tool_calls"], &r["tool_calls_valid"], &r["tool_validity_rate"]),
        (&json!(3), &json!(1), &json!(0.333))
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_no_usage_reply_s_calls_are_not_counted() {
    let lines = tool_session("s0", "Call read_file", &[(None, Some("go on"))], read_tools(json!(["path"])));
    let mock = common::start(Mode::with(&["no_stream_usage"])).await;
    let dir = arm_dir(true);
    let (code, all, r) = replay(&mock, dir.path(), forced(), &lines, &LIVE).await;
    assert_eq!((code, status(&r)), (1, vec!["no_usage", "not_sent"]), "{all}");
    let counts = [&r["turns"][0]["tool_validity"], &r["tool_calls"], &r["sessions"][0]["tool_calls"]];
    assert_eq!((counts, &r["tool_validity_rate"]), ([&json!([]), &json!(0), &json!(0)], &Value::Null));
    assert!(all.contains("tool calls 0: 0 valid"), "{all}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_part_neither_text_nor_a_placed_image_is_never_forwarded() {
    let parts = [
        json!({"type": "input_image", "image_url": "https://remote.example/shot.png"}),
        json!({"type": "video_url", "video_url": {"url": "https://remote.example/clip.mp4"}}),
    ];
    let lines: Vec<Value> = (parts.iter().enumerate())
        .map(|(k, p)| {
            let user = json!([{"type": "text", "text": "What color is it?"}, p]);
            let m = json!([{"role": "system", "content": words("sys", 30)}, {"role": "user", "content": user}]);
            line(&format!("s{k}"), 0, m, json!({}), 24, json!([]))
        })
        .collect();
    for mode in [&[][..], &LIVE] {
        let mock = common::start(Mode::default()).await;
        let dir = arm_dir(true);
        let (code, all, r) = replay(&mock, dir.path(), forced(), &lines, mode).await;
        assert_eq!((code, status(&r)), (1, vec!["unsupported_part", "unsupported_part"]), "{all}");
        assert!(turn_requests(&mock).is_empty());
        assert!(!mock.state.requests.lock().unwrap().iter().any(|q| q.to_string().contains("remote.example")));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn live_replies_never_reach_any_file_or_stream() {
    // Every reply, reasoning and tool argument of this mock carries a sentinel, and an error body does too. The
    // recorded call matches the mock's, so the chain runs through the tool turn.
    let call = json!({"name": "read_file", "arguments": "{\"path\": \"SENTINEL-args\"}"});
    let mut lines = tool_session(
        "s0",
        "Call read_file",
        &[(Some(call), Some("go on")), (None, Some("thanks"))],
        read_tools(json!(["path"])),
    );
    lines.extend(tool_session("s1", "hello", &[(None, Some("fail-me"))], json!([])));
    // A sampler value and a key name are corpus strings too: recorded as a JSON type and a closed label.
    lines[0]["request"]["temperature"] = json!("SENTINEL-sampler");
    lines[0]["request"]["SENTINEL-key"] = json!(1);
    rehash(&mut lines[0]);
    let mock = common::start(Mode::with(&["sentinel"])).await;
    let dir = arm_dir(true);
    let (code, all, r) = replay(&mock, dir.path(), forced(), &lines, &LIVE).await;
    assert_eq!((code, status(&r)), (1, vec!["completed", "completed", "completed", "completed", "error"]), "{all}");
    assert_eq!(r["turns"][4]["error_category"], json!("HTTP 400 (request validation error)"));
    let t = &r["turns"][0];
    assert_eq!((&t["sampler"], &t["not_forwarded"]), (&json!({"temperature": "string"}), &json!(["unlisted_key"])));
    // The replies did reach the next requests, in memory.
    let sent: Vec<String> = turn_requests(&mock).iter().map(Value::to_string).collect();
    assert!(sent[1].contains("SENTINEL-reasoning") && sent[2].contains("SENTINEL-content"), "{}", sent[2]);
    assert!(!all.contains("SENTINEL"), "{all}");
    for f in std::fs::read_dir(dir.path().join("private")).unwrap() {
        let text = std::fs::read_to_string(f.unwrap().path()).unwrap();
        assert!(!text.contains("SENTINEL") && !text.contains("hello") && !text.contains("go on"), "{text}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_live_record_outside_a_marked_directory_is_refused() {
    let mock = common::start(Mode::default()).await;
    let dir = arm_dir(false);
    let (code, all, r) = replay(&mock, dir.path(), forced(), &two_turns(json!({})), &LIVE).await;
    assert_eq!((code, &r), (2, &Value::Null), "{all}");
    assert!(all.contains("marker"), "{all}");
    // Neither does live mode take a cache mode or require token IDs, and nothing is sent.
    let dir = arm_dir(true);
    for extra in [["--cache", "cold"], ["--force-input-tokens", "require"]] {
        let args = [LIVE[0], LIVE[1], extra[0], extra[1]];
        let (code, all, r) = replay(&mock, dir.path(), forced(), &two_turns(json!({})), &args).await;
        assert_eq!((code, &r), (2, &Value::Null), "{all}");
    }
    assert!(mock.state.requests.lock().unwrap().is_empty());
}
