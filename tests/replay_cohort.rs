//! `replay run --cache warm` (a steady cohort) against the loopback mock, and `replay pair` over its block records:
//! the review's table of faults, one mock knob each, and the c1 record held to its bytes.

mod common;

use std::path::Path;

use common::{MODEL, Mode};
use serde_json::{Value, json};
use sha2::Digest;
use sonde_llm::hygiene;

fn words(seed: &str, n: usize) -> String {
    (0..n).map(|i| format!("{seed}{i}")).collect::<Vec<_>>().join(" ")
}

fn sha(bytes: &[u8]) -> String {
    hex::encode(sha2::Sha256::digest(bytes))
}

/// A synthetic corpus line, its request hash recomputed.
fn line(session: &str, turn: u64, messages: Value, request: Value, recorded: Value) -> Value {
    let mut l = json!({"schema": "sonde-llm/session-replay-corpus/v1", "text_tier": "synthetic",
        "session_id": session, "turn_index": turn, "source_kind": "personal", "serving_key": "eng-a",
        "messages": messages, "messages_source": "as_sent", "request": request, "request_source": "as_sent",
        "budget": {"cap": 256, "frozen": 24}, "images": [], "recorded": recorded});
    l["corpus_request_sha256"] = json!(sonde_llm::session::request_sha256(&l));
    l
}

fn s(p: &Path) -> String {
    p.to_str().unwrap().to_string()
}

/// `sonde-llm` in `dir` with `args`: (exit code, stdout + stderr).
async fn sonde(dir: &Path, args: Vec<String>) -> (i32, String) {
    let cwd = dir.to_path_buf();
    let o = tokio::task::spawn_blocking(move || {
        std::process::Command::new(env!("CARGO_BIN_EXE_sonde-llm")).current_dir(cwd).args(&args).output().unwrap()
    })
    .await
    .unwrap();
    let all = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    (o.status.code().unwrap_or(-1), all)
}

/// A fresh directory holding a marked `private/`, the corpus and the profile.
fn lab(lines: &[Value], profile: &Value) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("private")).unwrap();
    std::fs::write(dir.path().join("private").join(hygiene::PRIVATE_MARKER), "").unwrap();
    let text: String = lines.iter().map(|l| l.to_string() + "\n").collect();
    std::fs::write(dir.path().join("corpus.jsonl"), text).unwrap();
    std::fs::write(dir.path().join("profile.json"), profile.to_string()).unwrap();
    dir
}

fn replay_args(base: &str, dir: &Path, arm: &str, extra: &[&str]) -> Vec<String> {
    let mut args: Vec<String> = ["replay", "run", "corpus.jsonl", "--mode", "frozen", "--profile", "profile.json"]
        .into_iter()
        .chain(["--arm", arm, "--seed", "s", "--base-url", base])
        .map(String::from)
        .collect();
    args.extend(["--private-dir".into(), s(&dir.join("private"))]);
    args.extend(extra.iter().map(|a| a.to_string()));
    args
}

/// The record with what varies from run to run blanked: the build, the time and every timing.
fn stable(mut r: Value) -> Value {
    (r["created_utc"], r["tool"]) = (json!("t"), json!("b"));
    for t in r["turns"].as_array_mut().unwrap() {
        (t["ttft_s"], t["wall_s"], t["decode_tok_s"]) = (json!(0), json!(0), json!(0));
    }
    r
}

#[tokio::test(flavor = "multi_thread")]
async fn a_c1_record_and_its_requests_keep_their_bytes() {
    let first = json!([{"role": "system", "content": words("sys", 120)}, {"role": "user", "content": words("u", 60)}]);
    let mut second = first.as_array().unwrap().clone();
    second.extend([json!({"role": "assistant", "content": words("a", 20)}), json!({"role": "user", "content": "go"})]);
    let request = json!({"temperature": 0.3, "stop": ["x"], "user": "u"});
    let lines =
        vec![line("s0", 0, first, request.clone(), json!({})), line("s0", 1, json!(second), request, json!({}))];
    let profile = json!({"model": MODEL, "bench": {"length_field": "min_tokens"}});
    let mut got = Vec::new();
    for (cache, input) in [("cold", "auto"), ("append", "never")] {
        let mock = common::start(Mode::default()).await;
        let dir = lab(&lines, &profile);
        let extra = ["--block", "0", "--cache", cache, "--force-input-tokens", input];
        let (code, all) = sonde(dir.path(), replay_args(&mock.base, dir.path(), "a", &extra)).await;
        assert_eq!(code, 0, "{all}");
        let text = std::fs::read_to_string(dir.path().join("private/replay-a-b0.json")).unwrap();
        let record = serde_json::to_string_pretty(&stable(serde_json::from_str(&text).unwrap())).unwrap();
        let sent: Vec<String> = mock.state.requests.lock().unwrap().iter().map(|r| r.to_string()).collect();
        got.push((sha(record.as_bytes()), sha(sent.join("\n").as_bytes())));
    }
    let want = [
        (
            "c1e63e60fb622bde0177af90523dbc5ee8cf3554ea276a12039e1afe3b4433c3",
            "96bf92654a2a1d19213a7bac17e402cb05f084a33f816b23041c655028be81bb",
        ),
        (
            "217d2bde0263f44cc4a9180718a123144926c683593f8e9197caac799300ec90",
            "c23f9cfe5e94616c3ce81b57a8c69ff496a171f64b0940cc40dc8cce4aeef68f",
        ),
    ];
    assert_eq!(got, want.map(|(a, b)| (a.to_string(), b.to_string())));
}

/// A word no output may carry: the corpus's text stays in the requests.
const CANARY: &str = "quokkacanary";

/// Four one-turn thinking sessions (distinct lineage groups, 2,064-token prompts), then a greedy one and a prose one,
/// which are never drawn.
fn cohort_corpus() -> Vec<Value> {
    let recorded = |thinking: u64| {
        json!({"input_tokens": 300, "output_tokens": 40, "finish_reason": "stop",
            "class_tokens": {"thinking": thinking, "prose": 40 - thinking, "code": 0, "tool": 0},
            "provenance": {"input_tokens": "source_usage", "output_tokens": "source_usage", "class_tokens": "estimated"}})
    };
    (0..6)
        .map(|i| {
            let messages = json!([{"role": "system", "content": words(&format!("{CANARY}{i}x"), 2000)},
                {"role": "user", "content": words(&format!("u{i}x"), 60)}]);
            let temperature = if i == 4 { 0.0 } else { 0.6 };
            let request = json!({"temperature": temperature});
            let mut l = line(&format!("s{i}"), 0, messages, request, recorded(if i == 5 { 5 } else { 30 }));
            l["budget"] = json!({"cap": 256, "frozen": 40});
            l["corpus_request_sha256"] = json!(sonde_llm::session::request_sha256(&l));
            l
        })
        .collect()
}

/// A batch engine: 8 tokens a frame, every step `speed` times as long.
fn engine(speed: f64, faults: &[&'static str], load: common::Load) -> Mode {
    let load = common::Load { token_ms: 10.0, tokens_per_frame: 8, speed, ..load };
    Mode { load: Some(load), ..Mode::with(faults) }
}

fn profile() -> Value {
    json!({"model": MODEL, "bench": {"length_field": "min_tokens", "skip_steps": 2}})
}

/// One block of one arm, `blocks` declared at 2 repetitions: (exit code, console, record or null).
async fn block(mock: &str, dir: &Path, arm: &str, b: u32, blocks: u32, extra: &[&str]) -> (i32, String, Value) {
    let (b, blocks) = (b.to_string(), blocks.to_string());
    // Defaults, each unless `extra` sets the flag.
    let defaults = [("--cache", "warm"), ("--concurrency", "4"), ("--class", "thinking"), ("--cohort-tokens", "384")];
    let more = [("--force-input-tokens", "never"), ("--repetitions", "2"), ("--blocks", &blocks), ("--block", &b)];
    let unset = defaults.into_iter().chain(more).filter(|(f, _)| !extra.contains(f));
    let args: Vec<&str> = unset.flat_map(|(f, v)| [f, v]).chain(extra.iter().copied()).collect();
    let (code, all) = sonde(dir, replay_args(mock, dir, arm, &args)).await;
    let path = dir.join(format!("private/replay-{arm}-b{b}.json"));
    let record = std::fs::read(path).map_or(Value::Null, |b| serde_json::from_slice(&b).unwrap());
    (code, all, record)
}

/// `replay pair` over block records in `dir/private`, the report to `pair.json`: (exit code, console, report).
async fn pair(dir: &Path, base: &[impl AsRef<str>], cand: &[impl AsRef<str>]) -> (i32, String, Value) {
    let private = dir.join("private");
    let mut args: Vec<String> = vec!["replay".into(), "pair".into()];
    let base = base.iter().map(|f| ("--base", f.as_ref()));
    for (flag, f) in base.chain(cand.iter().map(|f| ("--candidate", f.as_ref()))) {
        args.extend([flag.into(), s(&private.join(f))]);
    }
    let out = private.join("pair.json");
    let _ = std::fs::remove_file(&out);
    args.extend(["--json-out".into(), s(&out)]);
    let (code, all) = sonde(dir, args).await;
    (code, all, std::fs::read(out).map_or(Value::Null, |b| serde_json::from_slice(&b).unwrap()))
}

fn has(r: &Value, reason: &str, arm: &str) -> bool {
    r["reasons"].as_array().unwrap().iter().any(|x| x["reason"] == reason && x["arm"] == arm)
}

#[tokio::test(flavor = "multi_thread")]
async fn both_arms_warm_read_the_true_ratio_and_no_corpus_text_leaves() {
    let dir = lab(&cohort_corpus(), &profile());
    // Steps slow 30 % per stream added. The candidate is 8 % slower, and one stream of four accepts 6 tokens a step
    // instead of 8 (each block's forcing probe sends two long requests, then four per repetition): it decodes its
    // last quarter alone, at a faster step, which a whole-stream rate would count.
    let base = common::start(engine(1.0, &[], common::Load { slowdown: 0.3, ..Default::default() })).await;
    let accept = (0..3).flat_map(|b| [(2 + 10 * b, 6), (6 + 10 * b, 6)]).collect();
    let odd = common::Load { slowdown: 0.3, accept_requests: accept, ..Default::default() };
    let cand = common::start(engine(1.0 / 0.92, &[], odd)).await;
    let mut console = String::new();
    for b in 0..3 {
        let ((cb, ab, rb), (cc, ac, rc)) = tokio::join!(
            block(&base.base, dir.path(), "base", b, 3, &[]),
            block(&cand.base, dir.path(), "cand", b, 3, &[])
        );
        assert_eq!((cb, cc), (0, 0), "{ab}{ac}");
        console += &format!("{ab}{ac}");
        assert_eq!(
            (&rb["schema"], &rb["regime"]),
            (&json!("sonde-llm/session-replay-run/v2"), &json!("steady_cohort"))
        );
        assert_eq!((&rb["cohort"]["eligible"], &rb["missing_evidence"]), (&json!(4), &json!({})));
        for t in rb["turns"].as_array().unwrap().iter().chain(rc["turns"].as_array().unwrap()) {
            let (hit, read) = (t["expected_cached_tokens"].as_u64().unwrap(), t["cached_tokens"].as_u64().unwrap());
            assert!(t["status"] == "completed" && read == hit && t["request_deviation"] == json!(["budget_cohort"]));
            assert!(t["window_decode_tok_s"].as_f64().unwrap() > 0.0, "{t}");
        }
        for r in rb["repetitions"].as_array().unwrap().iter().chain(rc["repetitions"].as_array().unwrap()) {
            assert!(r["window_s"].as_f64().unwrap() > 0.0 && r["window_tokens_min"].as_u64().unwrap() >= 32, "{r}");
        }
    }
    // Each stream's two probes follow its own warm-up at once: no other request between them. Every timed request
    // asks for usage on every frame.
    let log = base.state.requests.lock().unwrap().clone();
    let ones: Vec<usize> = (0..log.len()).filter(|i| log[*i]["max_tokens"] == 1).collect();
    assert_eq!(ones.len(), 3 * 12);
    assert!(ones.chunks(3).all(|w| w[0] + 2 == w[2] && log[w[0]] == log[w[1]] && log[w[1]] == log[w[2]]), "{ones:?}");
    let timed = log.iter().filter(|r| r.get("seed").is_some());
    assert!(
        timed.clone().count() == 3 * 12 + 3 * 8
            && timed.clone().all(|r| r["stream_options"]["continuous_usage_stats"] == true)
    );
    let files = |arm: &str| (0..3).map(|b| format!("replay-{arm}-b{b}.json")).collect::<Vec<_>>();
    let (fb, fc) = (files("base"), files("cand"));
    let (code, all, r) = pair(dir.path(), &fb, &fc).await;
    assert_eq!(
        (code, &r["status"], &r["cell"], &r["interval_unit"]),
        (0, &json!("ok"), &json!("warm@c4"), &json!("block")),
        "{all}"
    );
    // In the window, three streams run at 0.92 and the odd one at 0.92 × 6 / 8; its faster tail stays out.
    let decode = &r["ratios"]["decode_tok_s"];
    assert!((decode["ratio"].as_f64().unwrap() - 0.92 * 0.75f64.powf(0.25)).abs() < 0.01, "{decode}");
    assert!(decode["better"] == "higher" && r["ratios"]["wall_s"]["better"] == "lower", "{r}");
    // Overlap is information: the odd stream decoded a quarter of its steps alone.
    let overlap = |b: &Value, arm: &str| b["overlap_min"][arm].as_f64().unwrap();
    assert!(
        r["blocks"].as_array().unwrap().iter().all(|b| overlap(b, "base") >= 0.9 && overlap(b, "candidate") < 0.85),
        "{r}"
    );
    assert!(all.starts_with("replay pair: steady cohort warm@c4, ok"), "{all}");
    // No corpus text in a record, the report, stdout or stderr.
    let mut out = console + &all;
    for f in std::fs::read_dir(dir.path().join("private")).unwrap() {
        out += &std::fs::read_to_string(f.unwrap().path()).unwrap_or_default();
    }
    assert!(out.contains("selection_sha256") && !out.contains(CANARY), "corpus text left the requests");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_fault_on_either_arm_breaks_the_pair() {
    let dir = lab(&cohort_corpus(), &profile());
    let clean = common::start(engine(1.0, &[], Default::default())).await;
    let (code, all, _) = block(&clean.base, dir.path(), "clean", 0, 1, &[]).await;
    assert_eq!(code, 0, "{all}");
    // The forcing probe sends two long requests; the next four are repetition 1's: evicted after a full probe.
    let miss = common::Load { miss_requests: vec![2, 3, 4, 5], ..Default::default() };
    let miss = common::start(engine(1.0, &[], miss)).await;
    let (code, all, r) = block(&miss.base, dir.path(), "miss", 0, 1, &[]).await;
    assert_eq!(code, 1, "{all}");
    let rows = r["turns"].as_array().unwrap();
    assert!(rows[..4].iter().all(|t| t["status"] == "prefix_miss" && t["cached_tokens"] == 0), "{r}");
    assert!(r["warmups"].as_array().unwrap().iter().all(|w| w["status"] == "ok"), "{r}");
    for (b, c, arm) in [("clean", "miss", "candidate"), ("miss", "clean", "base")] {
        let (code, all, p) =
            pair(dir.path(), &[&format!("replay-{b}-b0.json")], &[&format!("replay-{c}-b0.json")]).await;
        assert_eq!((code, &p["status"]), (1, &json!("broken")), "{all}");
        assert!(has(&p, "prefix_miss", arm) && p.get("ratios").is_none(), "{p}");
        assert!(p["blocks"][0].get("decode_tok_s_ratio").is_none(), "{p}");
        assert!(all.contains(&format!("broken: prefix_miss ({arm}, block 0) 4")) && all.contains("no ratio"), "{all}");
    }
    let preempt = common::start(engine(1.0, &[], common::Load { preempt_above: Some(2), ..Default::default() })).await;
    let (code, all, r) = block(&preempt.base, dir.path(), "preempt", 0, 1, &[]).await;
    assert!(code == 1 && r["repetitions"][0]["preemptions"].as_f64().unwrap() > 0.0, "{all}");
    let (code, _, p) = pair(dir.path(), &["replay-clean-b0.json"], &["replay-preempt-b0.json"]).await;
    assert!(code == 1 && p["status"] == "broken" && has(&p, "preempted", "candidate"), "{p}");
    // An early stop is a row of its own: the server caps the forced length under the cohort's.
    let short = common::start(engine(1.0, &["min_tokens_cap"], Default::default())).await;
    let (code, all, r) = block(&short.base, dir.path(), "short", 0, 1, &["--cohort-tokens", "1100"]).await;
    assert!(code == 1 && r["counts"] == json!({"early_stop": 8}), "{all}{r}");
}

#[tokio::test(flavor = "multi_thread")]
async fn missing_evidence_an_unstable_hit_or_a_short_window_leaves_the_pair_unproven() {
    let dir = lab(&cohort_corpus(), &profile());
    let clean = common::start(engine(1.0, &[], Default::default())).await;
    let (code, all, _) = block(&clean.base, dir.path(), "clean", 0, 1, &[]).await;
    assert_eq!(code, 0, "{all}");
    let sights = |s: Vec<usize>| common::Load { short_sights: s, ..Default::default() };
    let cases = [
        ("nometrics", engine(1.0, &["no_metrics"], Default::default()), "no_preemption_counter", 2),
        ("nocached", engine(1.0, &["timed_no_cached"], Default::default()), "no_cached_tokens", 8),
        // The review's degraded probe: both probes read 1,904 of the 2,064-token prompt, every timed request all of it.
        ("degraded", engine(1.0, &[], sights(vec![2, 3])), "expected_hit_unstable", 8),
        // Only the first probe re-prefilled its tail: the two read apart.
        ("apart", engine(1.0, &[], sights(vec![2])), "warmup_unproven", 0),
    ];
    for (arm, mode, reason, missing) in cases {
        let mock = common::start(mode).await;
        let (code, all, r) = block(&mock.base, dir.path(), arm, 0, 1, &[]).await;
        assert_eq!(code, 1, "{arm}: {all}");
        if missing > 0 {
            assert_eq!(r["missing_evidence"], json!({reason: missing}), "{arm}");
        }
        let probes = &r["warmups"][0]["probe_cached_tokens"];
        if arm == "degraded" {
            let t = &r["turns"][0];
            assert!(probes == &json!([1904, 1904]) && t["status"] == "completed", "{r}");
            assert_eq!(
                (&t["prompt_tokens"], &t["cached_tokens"], &t["expected_cached_tokens"]),
                (&json!(2064), &json!(2064), &json!(1904))
            );
        }
        if arm == "apart" {
            assert!(
                probes == &json!([1904, 2064]) && r["stopped"] == "warmup_unproven" && r["turns"] == json!([]),
                "{r}"
            );
        }
        let (code, all, p) = pair(dir.path(), &["replay-clean-b0.json"], &[&format!("replay-{arm}-b0.json")]).await;
        assert_eq!((code, &p["status"]), (1, &json!("unproven")), "{arm}: {all}");
        assert!(has(&p, reason, "candidate") && p.get("ratios").is_none(), "{arm}: {p}");
    }
    // 40 tokens at 8 a step: every stream decodes 24 inside the window, on both arms.
    for arm in ["short0", "short1"] {
        let (code, all, r) = block(&clean.base, dir.path(), arm, 0, 1, &["--cohort-tokens", "40"]).await;
        let fewest = r["repetitions"].as_array().unwrap().iter().map(|x| x["window_tokens_min"].as_u64().unwrap_or(0));
        assert!(code == 1 && fewest.max() < Some(32) && all.contains("fewest window tokens"), "{all}");
    }
    let (code, all, p) = pair(dir.path(), &["replay-short0-b0.json"], &["replay-short1-b0.json"]).await;
    assert!(code == 1 && p["status"] == "unproven" && has(&p, "short_window", "base"), "{all}");
    assert!(all.contains("short_window (candidate, block 0) 2") && all.contains("too_few_blocks (pair) 1"), "{all}");
}

/// A block record of 3 declared with the fields a pair reads: 2 repetitions of 4 streams, every time `scale` times a
/// base, the whole-stream rate unchanged.
fn record(arm: &str, block: u32, scale: f64) -> Value {
    let row = |rep: u32, s: u32| {
        json!({"line": s + 1, "corpus_request_sha256": format!("sha256:{s}"), "lineage_group": s,
            "cache_preparation": "warm", "budget": {"cohort": 64}, "request_deviation": ["budget_cohort"],
            "input_evidence": "text", "input_token_sha256": null, "sent_request_sha256": format!("sent-{block}-{s}"),
            "sent_request_sha256_without_forcing": format!("bare-{block}-{s}"), "status": "completed",
            "fixed_work": true, "ttft_s": 0.1 * scale, "wall_s": scale * (1.0 + f64::from(s)),
            "decode_tok_s": 50.0, "window_decode_tok_s": 60.0 / scale, "prompt_tokens": 1100, "cached_tokens": 1000,
            "expected_cached_tokens": 1000, "repetition": rep, "stream": s})
    };
    let turns: Vec<Value> = (0..2).flat_map(|rep| (0..4).map(move |s| row(rep, s))).collect();
    json!({"schema": "sonde-llm/session-replay-run/v2", "mode": "frozen", "text_tier": "synthetic",
        "corpus_sha256": "sha256:c", "seed": "s", "block": block, "forcing": "length_field:min_tokens",
        "input": {"evidence": "text", "template_sha256": "tpl"}, "regime": "steady_cohort", "concurrency": 4,
        "declared": {"blocks": 3, "repetitions": 2, "cohort_tokens": 64}, "skip_steps": 0, "cohort": {"selection_sha256": "sel"},
        "arm": arm, "stopped": null, "missing_evidence": {}, "turns": turns,
        "repetitions": vec![json!({"window_tokens_min": 40, "overlap": 0.7, "preemptions": 0.0}); 2]})
}

/// Records written to a fresh marked directory, then paired.
async fn pair_records(base: &[Value], cand: &[Value]) -> (i32, String, Value) {
    let dir = lab(&[], &json!({}));
    let write = |arm: &str, rs: &[Value]| -> Vec<String> {
        let names: Vec<String> = (0..rs.len()).map(|k| format!("{arm}{k}.json")).collect();
        names
            .iter()
            .zip(rs)
            .for_each(|(n, r)| std::fs::write(dir.path().join("private").join(n), r.to_string()).unwrap());
        names
    };
    let (b, c) = (write("b", base), write("c", cand));
    pair(dir.path(), &b, &c).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_join_gap_or_a_short_count_breaks_and_regimes_never_join() {
    let arm = |a: &str, scale: f64| (0..3).map(|b| record(a, b, scale)).collect::<Vec<_>>();
    let (base, cand) = (arm("base", 1.0), arm("cand", 1.25));
    let (code, all, r) = pair_records(&base, &cand).await;
    assert_eq!((code, &r["status"]), (0, &json!("ok")), "{all}");
    let ratio = |k: &str| r["ratios"][k]["ratio"].as_f64().unwrap();
    assert!((ratio("decode_tok_s") - 0.8).abs() < 1e-9 && (ratio("wall_s") - 1.25).abs() < 1e-9, "{r}");
    // One row whose deviations differ between the arms: a join gap breaks the whole pair.
    let mut gap = cand.clone();
    gap[1]["turns"][7]["request_deviation"] = json!(["budget_cohort", "stop_dropped"]);
    let (code, _, r) = pair_records(&base, &gap).await;
    assert!(code == 1 && r["status"] == "broken" && has(&r, "deviation_mismatch", "pair"), "{r}");
    // A block missing on one arm, a repetition missing on the other.
    let mut short = base.clone();
    short[1]["repetitions"].as_array_mut().unwrap().pop();
    short[1]["turns"].as_array_mut().unwrap().truncate(4);
    let (code, _, r) = pair_records(&short, &cand[..2]).await;
    assert!(code == 1 && has(&r, "blocks_short", "candidate") && has(&r, "repetitions_short", "base"), "{r}");
    assert!(r.get("ratios").is_none(), "{r}");
    // A c1 record and a cohort's never join; nor does another regime.
    let mut c1 = record("cand", 0, 1.0);
    c1["schema"] = json!("sonde-llm/session-replay-run/v1");
    let (code, all, _) = pair_records(&base[..1], &[c1]).await;
    assert!(code == 2 && all.contains("never join"), "{all}");
    let mut mixed = record("cand", 0, 1.0);
    mixed["regime"] = json!("mixed_sessions");
    let (code, all, _) = pair_records(&base[..1], &[mixed]).await;
    assert!(code == 2 && all.contains("regime"), "{all}");
    // Arms measured under different skip_steps read different windows: they never join.
    let mut skipped = cand.clone();
    skipped.iter_mut().for_each(|r| r["skip_steps"] = json!(4));
    let (code, all, _) = pair_records(&base, &skipped).await;
    assert!(code == 2 && all.contains("skip_steps"), "{all}");
}

/// A hand edit of one block record.
type Edit = fn(&mut Value);

#[tokio::test(flavor = "multi_thread")]
async fn each_side_is_one_arm_and_every_row_and_count_is_rechecked() {
    let arm = |a: &str| (0..3).map(|b| record(a, b, 1.0)).collect::<Vec<_>>();
    let (base, cand) = (arm("base"), arm("cand"));
    // Block 1 swapped between the sides, and one arm given on both: exit 2.
    let swapped = |x: &[Value], y: &[Value]| vec![x[0].clone(), y[1].clone(), x[2].clone()];
    for (b, c) in [(swapped(&base, &cand), swapped(&cand, &base)), (base.clone(), base.clone())] {
        let (code, all, _) = pair_records(&b, &c).await;
        assert!(code == 2 && all.contains("swapped"), "{all}");
    }
    let edit = |f: Edit| {
        let mut c = cand.clone();
        f(&mut c[1]);
        c
    };
    // Rows still `completed`: the pair re-reads their hits, keys and the run's own missing-evidence count.
    let cases: [(&str, &str, Edit); 5] = [
        ("broken", "prefix_miss", |r| r["turns"][3]["cached_tokens"] = json!(900)),
        ("unproven", "expected_hit_unstable", |r| r["turns"][3]["cached_tokens"] = json!(1050)),
        ("unproven", "no_cached_tokens", |r| r["missing_evidence"] = json!({"no_cached_tokens": 3})),
        ("broken", "rows_unkeyed", |r| r["turns"][7]["stream"] = json!(0)),
        ("unproven", "short_window", |r| r["repetitions"][1]["window_tokens_min"] = json!(31)),
    ];
    for (status, reason, f) in cases {
        let (code, all, r) = pair_records(&base, &edit(f)).await;
        let count = if reason == "no_cached_tokens" { 3 } else { 1 };
        let named = all.contains(&format!("{status}: {reason} (candidate, block 1) {count}"));
        assert!(code == 1 && r["status"] == status && named && r.get("ratios").is_none(), "{all}");
    }
    // Two declared blocks: no usable interval over block means.
    let two = |rs: &[Value]| -> Vec<Value> {
        rs[..2].iter().cloned().map(|mut r| (r["declared"]["blocks"] = json!(2), r).1).collect()
    };
    let (code, all, r) = pair_records(&two(&base), &two(&cand)).await;
    assert!(code == 1 && r["status"] == "unproven" && has(&r, "too_few_blocks", "pair"), "{all}");
    // A negative preemption count is not a record this build writes.
    let (code, all, _) = pair_records(&base, &edit(|r| r["repetitions"][0]["preemptions"] = json!(-1.0))).await;
    assert!(code == 2 && all.contains("negative preemption"), "{all}");
}

#[tokio::test(flavor = "multi_thread")]
async fn cohort_flags_and_a_short_cohort_are_refused_before_any_request() {
    let mock = common::start(Mode::default()).await;
    let dir = lab(&cohort_corpus(), &profile());
    let args = ["--cache", "cold", "--block", "0", "--concurrency", "4"];
    let (code, all) = sonde(dir.path(), replay_args(&mock.base, dir.path(), "a", &args)).await;
    assert!(code == 2 && all.contains("later slice"), "{all}");
    // Four turns are eligible: the greedy one and the prose one are never drawn, and a cohort is never shrunk.
    let (code, all, r) = block(&mock.base, dir.path(), "a", 0, 1, &["--concurrency", "5"]).await;
    assert!(code == 2 && r.is_null() && all.contains("never shrunk"), "{all}");
    assert!(
        mock.state.requests.lock().unwrap().is_empty()
            && mock.state.scrapes.load(std::sync::atomic::Ordering::SeqCst) == 0
    );
    // A server without usage on every frame is refused at the first warm-up, before any timed request.
    let bare = common::start(engine(1.0, &["no_continuous_usage"], Default::default())).await;
    let (code, all, r) = block(&bare.base, dir.path(), "bare", 0, 1, &[]).await;
    assert!(code == 2 && r.is_null() && all.contains("usage on every streamed frame"), "{all}");
    let log = bare.state.requests.lock().unwrap().clone();
    assert!(log.iter().all(|q| q.get("seed").is_none() || q["max_tokens"] == 1), "a timed request was sent");
}
