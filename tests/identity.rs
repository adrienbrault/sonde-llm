//! `identity record` and `identity compare` against the mock: the evidence the server allows (token IDs, logprob
//! tokens, text), the request it is recorded with, and the comparison's first divergence and exit codes.

mod common;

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
