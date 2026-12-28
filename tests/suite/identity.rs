//! `identity record` and `identity compare` against the mock: the evidence the server allows (token IDs, logprob
//! tokens, text), the request it is recorded with, and the comparison's first divergence and exit codes; `identity
//! repeat`'s levels, their requests and its advice.

use super::common;

use std::process::Command;

use common::{Mode, start};
use serde_json::{Value, json};

struct Run {
    code: i32,
    out: String,
}

async fn run(args: Vec<String>) -> Run {
    tokio::task::spawn_blocking(move || {
        let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(&args).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        Run { code: out.status.code().unwrap_or(-1), out: format!("{}{err}", String::from_utf8_lossy(&out.stdout)) }
    })
    .await
    .unwrap()
}

async fn record(faults: &[&'static str], path: &std::path::Path) -> (Run, Value) {
    let server = start(Mode::with(faults)).await;
    let args =
        ["identity", "record", "--base-url", &server.base, "--out", path.to_str().unwrap(), "--max-tokens", "16"];
    let r = run(args.iter().map(|s| s.to_string()).collect()).await;
    let v = std::fs::read_to_string(path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
    (r, v)
}

fn evidence(v: &Value) -> Vec<&str> {
    v["entries"].as_array().unwrap().iter().map(|e| e["evidence"].as_str().unwrap()).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn the_record_keeps_the_strongest_evidence_the_server_gives() {
    let dir = tempfile::tempdir().unwrap();
    let (r, ids) = record(&["gen_token_ids"], &dir.path().join("ids.json")).await;
    assert_eq!(r.code, 0, "{}", r.out);
    assert_eq!(evidence(&ids), ["token_ids"; 6]);
    assert_eq!((ids["schema"].as_str(), ids["max_tokens"].as_u64()), (Some("sonde-llm/identity/v1"), Some(16)));
    assert_eq!(
        (ids["request"]["return_token_ids"].clone(), ids["request"]["temperature"].clone()),
        (json!(true), json!(0))
    );
    assert!(ids["entries"][0]["token_ids"].as_array().is_some_and(|a| !a.is_empty()));

    // A server that refuses the IDs field: the logprob tokens, asked for on every prompt.
    let (r, lp) = record(&["reject_token_ids_field", "gen_logprobs"], &dir.path().join("lp.json")).await;
    assert_eq!(r.code, 0, "{}", r.out);
    assert_eq!(evidence(&lp), ["logprobs"; 6]);
    assert_eq!((lp["request"].get("return_token_ids"), lp["request"]["logprobs"].clone()), (None, json!(true)));

    // Neither: the text, with the base request.
    let (r, text) = record(&[], &dir.path().join("text.json")).await;
    assert_eq!(r.code, 0, "{}", r.out);
    assert_eq!(evidence(&text), ["text"; 6]);
    assert!(text["request"].get("logprobs").is_none() && text["request"].get("return_token_ids").is_none());
}

#[tokio::test(flavor = "multi_thread")]
async fn compare_names_the_first_divergence_and_exits_by_status() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.json");
    let (r, mut v) = record(&["gen_token_ids"], &base).await;
    assert_eq!(r.code, 0, "{}", r.out);
    let p = |name: &str| dir.path().join(name).to_str().unwrap().to_string();
    let compare = |a: String, b: String, extra: &[&str]| {
        let mut args = vec!["identity".to_string(), "compare".into(), a, b];
        args.extend(extra.iter().map(|s| s.to_string()));
        run(args)
    };

    // The same server twice: identical.
    let again = dir.path().join("again.json");
    let (r, _) = record(&["gen_token_ids"], &again).await;
    assert_eq!(r.code, 0, "{}", r.out);
    let r = compare(p("base.json"), p("again.json"), &["--json-out", &p("cmp.json")]).await;
    assert_eq!(r.code, 0, "{}", r.out);
    assert!(r.out.contains("PASS: 6 identical, 0 diverged, 0 missing (need N12)"), "{}", r.out);
    let cmp: Value = serde_json::from_str(&std::fs::read_to_string(p("cmp.json")).unwrap()).unwrap();
    assert_eq!((cmp["schema"].as_str(), cmp["identical"].as_u64()), (Some("sonde-llm/identity-compare/v1"), Some(6)));

    // One token changed in the candidate: that prompt diverges at that index, the others stay identical.
    let ids = v["entries"][1]["token_ids"].as_array_mut().unwrap();
    let old = ids[3].as_u64().unwrap();
    ids[3] = json!(old + 1);
    std::fs::write(p("cand.json"), serde_json::to_string(&v).unwrap()).unwrap();
    let r = compare(p("base.json"), p("cand.json"), &[]).await;
    assert_eq!(r.code, 1, "{}", r.out);
    let want = "DIVERGED  primes     token_ids first divergence at token 3";
    assert!(r.out.contains(want) && r.out.contains(&format!("base \"{old}\" vs cand \"{}\"", old + 1)), "{}", r.out);
    assert!(r.out.contains("FAIL: 5 identical, 1 diverged, 0 missing"), "{}", r.out);

    // Another token budget is not comparable.
    v["max_tokens"] = json!(32);
    std::fs::write(p("other.json"), serde_json::to_string(&v).unwrap()).unwrap();
    let r = compare(p("base.json"), p("other.json"), &[]).await;
    assert_eq!(r.code, 2, "{}", r.out);
    assert!(r.out.contains("not comparable"), "{}", r.out);
}

#[tokio::test(flavor = "multi_thread")]
async fn logprobs_for_the_answer_only_never_prove_the_reasoning() {
    let dir = tempfile::tempdir().unwrap();
    let p = |name: &str| dir.path().join(name).to_str().unwrap().to_string();
    let compare = |a: String, b: String| run(vec!["identity".into(), "compare".into(), a, b]);
    // A server whose logprob entries cover the answer, never the reasoning.
    let faults = ["reject_token_ids_field", "gen_logprobs", "logprobs_content_only"];
    let (r, mut v) = record(&faults, &dir.path().join("base.json")).await;
    assert_eq!((r.code, evidence(&v)[0]), (0, "logprobs"), "{}", r.out);
    let e = &v["entries"][0];
    assert!(e["tokens"].as_array().unwrap().len() < e["completion_tokens"].as_u64().unwrap() as usize, "{e}");
    // Against itself: identical, but the reasoning only by text, so not a PASS.
    let r = compare(p("base.json"), p("base.json")).await;
    assert_eq!(r.code, 0, "{}", r.out);
    assert!(r.out.contains("IDENTICAL count      logprobs+text") && r.out.contains("WARN: 6 identical"), "{}", r.out);
    // The reasoning forks while every answer token stays equal: diverged.
    let thought = v["entries"][0]["reasoning"].as_str().unwrap().replacen("think", "rethink", 1);
    v["entries"][0]["reasoning"] = json!(thought);
    std::fs::write(p("cand.json"), serde_json::to_string(&v).unwrap()).unwrap();
    let r = compare(p("base.json"), p("cand.json")).await;
    assert_eq!(r.code, 1, "{}", r.out);
    assert!(r.out.contains("DIVERGED  count      logprobs+text first divergence at char 7"), "{}", r.out);
}

/// `identity repeat` against a mock with `faults`; its exit, output and report, and the request bodies it sent.
async fn repeat(faults: &[&'static str], profile: Option<Value>, extra: &[&str]) -> (Run, Value, Vec<Value>) {
    let server = start(Mode::with(faults)).await;
    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("repeat.json");
    let mut args: Vec<String> = ["identity", "repeat", "--base-url", &server.base, "--max-tokens", "16"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    if let Some(p) = profile {
        let path = dir.path().join("profile.json");
        std::fs::write(&path, p.to_string()).unwrap();
        args.extend(["--profile".to_string(), path.to_str().unwrap().to_string()]);
    }
    args.extend(["--json-out".to_string(), report.to_str().unwrap().to_string()]);
    args.extend(extra.iter().map(|s| s.to_string()));
    let r = run(args).await;
    let v = std::fs::read_to_string(&report).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
    let sent = server.state.requests.lock().unwrap().clone();
    (r, v, sent)
}

fn level(v: &Value, c: u64) -> &Value {
    v["levels"].as_array().unwrap().iter().find(|l| l["concurrency"] == c).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn repeat_says_identical_where_greedy_output_repeats_and_numerics_or_guard_where_batching_forks_it() {
    // A deterministic server: every level repeats on token IDs.
    let (r, v, _) = repeat(&["gen_token_ids"], None, &["--concurrency", "1,4", "--repeats", "3"]).await;
    assert_eq!(r.code, 0, "{}", r.out);
    assert_eq!((v["schema"].as_str(), v["need"].as_str()), (Some("sonde-llm/identity-repeat/v1"), Some("N12")));
    for (c, pairs) in [(1, 2), (4, 8)] {
        let l = level(&v, c);
        assert_eq!((l["identical"].as_bool(), l["compared"].as_u64()), (Some(true), Some(pairs)), "{l}");
        assert_eq!((l["evidence"].clone(), l["recommend"].clone()), (json!(["token_ids"]), json!(["identical"])));
    }
    assert_eq!(v["recommend"], json!(["identical"]));
    assert!(r.out.contains("c4   IDENTICAL") && r.out.contains("recommend identical (need N12)"), "{}", r.out);

    // Output that changes whenever another request is in flight: c1 repeats, c4 forks.
    let (r, v, _) =
        repeat(&["gen_token_ids", "batch_variant"], None, &["--concurrency", "1,4", "--repeats", "3"]).await;
    assert_eq!(r.code, 0, "advice, not a failure: {}", r.out);
    assert_eq!(level(&v, 1)["recommend"], json!(["identical"]));
    let l = level(&v, 4);
    assert_eq!((l["identical"].as_bool(), l["diverged"].as_u64()), (Some(false), Some(8)), "{l}");
    let f = &l["first_divergence"];
    assert_eq!((f["evidence"].as_str(), f["round"].as_u64()), (Some("token_ids"), Some(2)), "{l}");
    assert!(f["divergence"]["index"].as_u64().is_some(), "{l}");
    assert_eq!(
        (l["recommend"].clone(), v["recommend"].clone()),
        (json!(["numerics", "--guard"]), json!(["numerics", "--guard"]))
    );
    assert!(l["why"].as_str().unwrap().contains("forked at c4 (token"), "{l}");
    assert!(r.out.contains("c4   FORKED        8 of 8 pairs diverged on token_ids"), "{}", r.out);
    assert!(r.out.contains("recommend numerics or --guard (need N12): output forks at c4"), "{}", r.out);

    // Without token IDs or logprobs the text decides, and the advice says what text cannot see.
    let (r, v, _) = repeat(&[], None, &["--concurrency", "2", "--repeats", "2"]).await;
    assert_eq!(r.code, 0, "{}", r.out);
    assert_eq!(level(&v, 2)["evidence"], json!(["text"]));
    assert!(level(&v, 2)["why"].as_str().unwrap().contains("on text"), "{v}");
}

#[tokio::test(flavor = "multi_thread")]
async fn repeat_runs_one_level_per_shape_with_what_measure_sends_and_refuses_bad_options() {
    let shapes = json!({"bench": {"shapes": [
        {"id": "decode@c2", "concurrency": 2, "context_tokens": 100, "content": "prose", "request": {"top_k": 1}},
        {"id": "code@c2", "concurrency": 2, "context_tokens": 32000, "content": "code",
         "request": {"chat_template_kwargs": {"enable_thinking": false}}},
        {"id": "chat@c1", "concurrency": 1, "context_tokens": 100, "content": "prose", "request": {"temperature": 0.7}},
        {"id": "seeded@c1", "concurrency": 1, "context_tokens": 100, "content": "prose",
         "request": {"temperature": 0.7, "seed": 7}}
    ]}});
    let (r, v, sent) = repeat(&["gen_token_ids"], Some(shapes.clone()), &[]).await;
    assert_eq!(r.code, 0, "advice, not a failure: {}", r.out);
    let levels: Vec<(u64, &str)> = v["levels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| (l["concurrency"].as_u64().unwrap(), l["shape"].as_str().unwrap()))
        .collect();
    // Every shape gets its own level, two at c2 included: none is dropped.
    assert_eq!(levels, vec![(1, "chat@c1"), (1, "seeded@c1"), (2, "decode@c2"), (2, "code@c2")]);
    let shape = |id: &str| v["levels"].as_array().unwrap().iter().find(|l| l["shape"] == id).unwrap().clone();

    // Measure samples chat@c1 without a seed: identical is unreachable, and nothing is sent for it.
    let l = shape("chat@c1");
    assert_eq!(
        (l["sampled"].as_bool(), l["identical"].as_bool(), l["compared"].as_u64()),
        (Some(true), Some(false), Some(0))
    );
    assert_eq!(l["recommend"], json!(["numerics", "--guard"]));
    assert!(l["why"].as_str().unwrap().contains("temperature 0.7 without a fixed seed"), "{l}");
    assert!(sent.iter().all(|b| b["temperature"] != 0.7 || b["seed"] == 7), "{sent:?}");
    // With a seed it is sent as measure sends it, sampling included, and judged.
    let seeded: Vec<&Value> = sent.iter().filter(|b| b["seed"] == 7).collect();
    assert_eq!(seeded.len(), 1 + 4, "one warm-up, four rounds: {sent:?}");
    assert!(seeded.iter().all(|b| b["temperature"] == 0.7), "{seeded:?}");
    assert_eq!(shape("seeded@c1")["identical"].as_bool(), Some(true));

    // Each c2 shape warms and runs with its own request: two warm-ups at max_tokens 1, then 2 streams x 4 rounds.
    for (field, id) in [("top_k", "decode@c2"), ("chat_template_kwargs", "code@c2")] {
        let own: Vec<&Value> = sent.iter().filter(|b| b.get(field).is_some()).collect();
        assert_eq!(own.len(), 2 + 2 * 4, "{id}: {sent:?}");
        assert_eq!(own.iter().filter(|b| b["max_tokens"] == 1).count(), 2, "{id}: {own:?}");
        assert!(own.iter().all(|b| b["temperature"] == 0 && b["return_token_ids"] == true), "{id}: {own:?}");
        assert!(own.iter().filter(|b| b["max_tokens"] != 1).all(|b| b["max_tokens"] == 16), "{id}: {own:?}");
        assert_eq!(shape(id)["identical"].as_bool(), Some(true), "{id}");
    }
    assert!(shape("code@c2")["stands_in_for"].as_str().unwrap().contains("32000-token code context"));
    assert!(r.out.contains("short frozen prompts stand in for the shape's 32000-token code context"), "{}", r.out);
    assert!(r.out.contains("c1   chat@c1 SAMPLED"), "{}", r.out);
    // One sampled shape decides the comparison.
    assert_eq!(v["recommend"], json!(["numerics", "--guard"]));
    assert!(v["why"].as_str().unwrap().contains("chat@c1 (c1) sample without a fixed seed"), "{v}");

    // Shapes at a concurrency left out are named, and identical is not claimed for the comparison.
    let (r, v, _) = repeat(&["gen_token_ids"], Some(shapes), &["--concurrency", "2"]).await;
    assert_eq!(r.code, 0, "{}", r.out);
    assert_eq!((v["levels"].as_array().unwrap().len(), v["unchecked"].clone()), (2, json!(["chat@c1", "seeded@c1"])));
    assert_eq!(v["recommend"], json!([]));
    assert!(r.out.contains("not checked (concurrency not asked): chat@c1, seeded@c1"), "{}", r.out);

    for extra in [&["--repeats", "1", "--concurrency", "1"][..], &[][..], &["--concurrency", "0"][..]] {
        let (r, _, sent) = repeat(&[], None, extra).await;
        assert_eq!(r.code, 2, "{extra:?}: {}", r.out);
        assert!(sent.is_empty(), "{extra:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_budget_that_runs_out_mid_level_never_leaves_identical_and_keeps_a_fork_already_seen() {
    // One negotiation, four warm-ups, then rounds of four: the server stops answering in round 3.
    let args = ["--concurrency", "4", "--repeats", "3", "--budget", "1"];
    let (r, v, _) = repeat(&["gen_token_ids", "stall_late"], None, &args).await;
    assert_eq!(r.code, 1, "{}", r.out);
    let l = level(&v, 4);
    assert_eq!((l["identical"].clone(), l["compared"].as_u64()), (Value::Null, Some(4)), "{l}");
    assert!(l["error"].as_str().unwrap().starts_with("round 3"), "{l}");
    assert!(l["why"].as_str().unwrap().contains("after 2 complete round(s)"), "{l}");
    assert_eq!(v["recommend"], json!([]), "two rounds that repeated are not a measured level: {v}");
    assert!(v["why"].as_str().unwrap().contains("c4 not measured: run again"), "{v}");
    assert!(r.out.contains("c4   NOT MEASURED  round 3"), "{}", r.out);

    // The rounds before the failure forked: that fork stands, and so does the advice it calls for.
    let (r, v, _) = repeat(&["gen_token_ids", "batch_variant", "stall_late"], None, &args).await;
    assert_eq!(r.code, 1, "{}", r.out);
    let l = level(&v, 4);
    assert_eq!((l["identical"].as_bool(), l["diverged"].as_u64()), (Some(false), Some(4)), "{l}");
    assert!(l["error"].as_str().unwrap().starts_with("round 3"), "{l}");
    assert_eq!(v["recommend"], json!(["numerics", "--guard"]));
    assert!(r.out.contains("then a request failed: round 3"), "{}", r.out);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_repeat_whose_discovery_fails_still_writes_its_report() {
    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("repeat.json");
    let args = ["identity", "repeat", "--base-url", "http://127.0.0.1:9/v1", "--concurrency", "1", "--json-out"];
    let mut args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
    args.push(report.to_str().unwrap().to_string());
    let r = run(args).await;
    assert_eq!(r.code, 1, "{}", r.out);
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!(
        (v["schema"].as_str(), v["levels"].clone(), v["recommend"].clone()),
        (Some("sonde-llm/identity-repeat/v1"), json!([]), json!([]))
    );
    assert!(v["error"].as_str().unwrap().starts_with("discovery failed"), "{v}");
}
