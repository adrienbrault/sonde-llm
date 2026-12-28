//! The session corpus v1 and `session check`: the schema's rules, its request hash, the turns it classes and counts
//! rather than refuses, and the floored summary. The fixture is synthetic and comes from [`generate`].

use super::common;

use std::process::Command;

use serde_json::{Map, Value, json};
use sonde_llm::hygiene;
use sonde_llm::schema::Status;
use sonde_llm::session::{self, Corpus, History, Problem, Summary};

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/session/corpus.jsonl");

/// Synthetic words for (session, message position): a hash of the two picks them, never any content.
fn words(session: usize, pos: usize, n: usize) -> String {
    const W: [&str; 16] = [
        "amber", "birch", "cobalt", "dune", "ember", "fjord", "garnet", "heron", "indigo", "juniper", "kestrel",
        "lumen", "maple", "nectar", "onyx", "prism",
    ];
    let mut x = (session as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (pos as u64 + 1) << 17;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        x ^= x >> 29;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        out.push(W[(x >> 60) as usize]);
    }
    out.join(" ")
}

#[derive(Clone, Copy, Default)]
struct T {
    key: &'static str,
    tool: bool,
    think: bool,
    rewrite: bool,
    usage_less: bool,
    copies: u64,
    interrupted: bool,
    reconstructed: bool,
    sampler: bool,
}

/// A session's kind, lineage links (kind, target session) and turns.
type Session = (&'static str, &'static [(&'static str, usize)], Vec<T>);

/// The fixture: eight sessions, with a tool turn, a thinking turn with an image, a sub-agent child, a resumed session
/// whose second turn rewrites its history, a usage-less turn, streamed copies, an interrupted turn, a reconstructed
/// turn and a sampler field. `SONDE_BLESS=1` rewrites the file.
fn generate() -> String {
    let a = T { key: "eng-a", ..T::default() };
    let u = T { key: "unknown", ..T::default() };
    let sessions: [Session; 8] = [
        ("personal", &[], vec![a, T { tool: true, ..a }, T { think: true, ..a }]),
        ("personal", &[("parent", 0)], vec![T { key: "eng-b", ..a }, a]),
        ("personal", &[("resume", 0)], vec![a, T { rewrite: true, ..a }]),
        ("trial", &[], vec![u, T { usage_less: true, ..u }, T { copies: 2, ..u }]),
        ("trial", &[], vec![T { interrupted: true, ..u }, T { reconstructed: true, ..u }, T { sampler: true, ..u }]),
        ("personal", &[], vec![a, a]),
        ("personal", &[], vec![a, a]),
        ("trial", &[], vec![u, u]),
    ];
    let mut out = String::new();
    for (s, (kind, lineage, turns)) in sessions.iter().enumerate() {
        let mut history = vec![json!({"role": "system", "content": words(s, 0, 12)})];
        let mut prev_input = 0;
        for (k, t) in turns.iter().enumerate() {
            if t.rewrite {
                history = vec![history[0].clone(), json!({"role": "user", "content": words(s, history.len(), 6)})];
            }
            history.push(json!({"role": "user", "content": words(s, history.len(), 8 + k)}));
            let mut request = json!({"max_tokens": 256, "temperature": 0.5});
            if t.tool {
                let params = json!({"type": "object", "properties": {"q": {"type": "string"}}});
                request["tools"] =
                    json!([{"type": "function", "function": {"name": format!("tool_{s}"), "parameters": params}}]);
            }
            if t.think {
                request["chat_template_kwargs"] = json!({"enable_thinking": true});
            }
            if t.sampler {
                request["top_p"] = json!(0.875);
            }
            let request_map: Map<String, Value> = request.as_object().unwrap().clone();
            let est = session::rendered_tokens(&history, &request_map);
            let input = if t.reconstructed { est * 3 } else { est };
            let output = 40 + 8 * k as u64;
            let submit = (s * 8 + k * 2) as f64;
            let usage = |v: Value| if t.usage_less { (Value::Null, "missing") } else { (v, "source_usage") };
            let (input, p_in) = usage(json!(input));
            let (cached, p_cached) = usage(json!(prev_input.min(est)));
            let (output_v, p_out) = usage(json!(output));
            let (ttft, p_ttft) = usage(json!(submit + 0.25));
            let (end, p_end) = usage(json!(submit + 1.5));
            let (class, p_class) = usage(
                json!({"thinking": if t.think { 24 } else { 0 }, "prose": if t.think { output - 24 } else if t.tool { 0 } else { output }, "code": 0, "tool": if t.tool { output } else { 0 }}),
            );
            let source = if t.reconstructed { "reconstructed" } else { "as_sent" };
            let finish = if t.interrupted {
                "interrupted"
            } else if t.tool {
                "tool_calls"
            } else {
                "stop"
            };
            let lineage: Vec<Value> =
                lineage.iter().map(|(kind, to)| json!({"kind": kind, "session_id": format!("sid-{to}")})).collect();
            let images: Vec<Value> =
                if t.think { vec![json!({"sha256": format!("sha256:{:064x}", s * 100 + k)})] } else { vec![] };
            let mut line = json!({
                "schema": session::CORPUS_SCHEMA, "text_tier": "synthetic", "session_id": format!("sid-{s}"),
                "turn_index": k, "source_kind": kind, "serving_key": t.key, "lineage": lineage,
                "messages": history, "messages_source": source, "request": request, "request_source": source,
                "budget": {"cap": 256, "frozen": if t.usage_less { Value::Null } else { json!(output) }},
                "images": images,
                "recorded": {
                    "submit_s": submit, "ttft_s": ttft, "end_s": end, "input_tokens": input,
                    "cached_input_tokens": cached, "output_tokens": output_v, "class_tokens": class,
                    "finish_reason": finish, "streamed_copies_dropped": t.copies,
                    "provenance": {"submit_s": "source_usage", "ttft_s": p_ttft, "end_s": p_end, "input_tokens": p_in,
                        "cached_input_tokens": p_cached, "output_tokens": p_out, "class_tokens": if t.usage_less { p_class } else { "estimated" }},
                },
            });
            line["corpus_request_sha256"] = json!(session::request_sha256(&line));
            out += &(serde_json::to_string(&line).unwrap() + "\n");
            prev_input = est;
            let pos = history.len();
            if t.tool {
                let call = json!({"id": format!("call_{s}_{pos}"), "type": "function",
                    "function": {"name": format!("tool_{s}"), "arguments": json!({"q": words(s, pos, 3)}).to_string()}});
                history.push(json!({"role": "assistant", "content": "", "tool_calls": [call]}));
                history.push(
                    json!({"role": "tool", "tool_call_id": format!("call_{s}_{pos}"), "content": words(s, pos + 1, 6)}),
                );
            } else {
                history.push(json!({"role": "assistant", "content": words(s, pos, 10)}));
            }
        }
    }
    out
}

fn fixture() -> String {
    std::fs::read_to_string(FIXTURE).unwrap()
}

fn lines() -> Vec<Value> {
    fixture().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

fn join(lines: &[Value]) -> String {
    lines.iter().map(|l| serde_json::to_string(l).unwrap() + "\n").collect()
}

fn restamp(l: &mut Value) {
    l["corpus_request_sha256"] = json!(session::request_sha256(l));
}

fn read(text: &str) -> Result<Corpus, Vec<Problem>> {
    session::read_corpus(text, &[])
}

fn summary(text: &str) -> Summary {
    session::summarize(&read(text).unwrap())
}

/// The problems with the fixture after `edit`, one per line of text.
fn refusal(edit: impl FnOnce(&mut Vec<Value>)) -> String {
    let mut l = lines();
    edit(&mut l);
    let problems = read(&join(&l)).expect_err("refused");
    problems.iter().map(ToString::to_string).collect::<Vec<_>>().join("\n")
}

fn turn(c: &Corpus, session: usize, index: u64) -> &session::Turn {
    c.turns.iter().find(|t| t.session_id == format!("sid-{session}") && t.turn_index == index).unwrap()
}

#[test]
fn the_fixture_is_its_generator_output() {
    if std::env::var_os("SONDE_BLESS").is_some() {
        std::fs::create_dir_all(std::path::Path::new(FIXTURE).parent().unwrap()).unwrap();
        std::fs::write(FIXTURE, generate()).unwrap();
    }
    assert_eq!(fixture(), generate(), "regenerate with SONDE_BLESS=1");
    assert_eq!(read(&fixture()).unwrap().turns.len(), 19);
}

/// Every object's keys in reverse order, recursively: another serialization of the same JSON.
fn reversed(v: &Value) -> Value {
    match v {
        Value::Object(m) => Value::Object(m.iter().rev().map(|(k, v)| (k.clone(), reversed(v))).collect()),
        Value::Array(a) => Value::Array(a.iter().map(reversed).collect()),
        other => other.clone(),
    }
}

#[test]
fn reserializing_keeps_the_corpus_hash_and_any_field_change_moves_it() {
    let original = lines();
    for l in &original {
        assert_eq!(json!(session::request_sha256(&reversed(l))), l["corpus_request_sha256"]);
    }
    let pretty: String = original.iter().map(|l| serde_json::to_string(&reversed(l)).unwrap() + "\n").collect();
    assert_eq!(serde_json::to_value(summary(&pretty)).unwrap(), serde_json::to_value(summary(&fixture())).unwrap());
    let base = &original[2];
    let edits: [fn(&mut Value); 6] = [
        |l| l["messages"][1]["content"] = json!("amber"),
        |l| l["request"]["temperature"] = json!(0.25),
        |l| l["request"]["chat_template_kwargs"]["enable_thinking"] = json!(false),
        |l| l["budget"]["frozen"] = json!(1),
        |l| l["budget"]["cap"] = json!(255),
        |l| l["images"][0]["sha256"] = json!(format!("sha256:{}", "e".repeat(64))),
    ];
    for edit in edits {
        let mut l = base.clone();
        edit(&mut l);
        assert_ne!(json!(session::request_sha256(&l)), base["corpus_request_sha256"]);
    }
    let mut l = base.clone();
    l["recorded"]["output_tokens"] = json!(7);
    assert_eq!(json!(session::request_sha256(&l)), base["corpus_request_sha256"], "recorded is outside the hash");
    let stale = refusal(|l| l[2]["messages"][1]["content"] = json!("amber"));
    assert_eq!(stale, "line 3: corpus_request_sha256: does not match the messages, request, budget and images");
}

#[test]
fn a_rewritten_history_is_classed_not_refused() {
    let c = read(&fixture()).unwrap();
    let rewritten: Vec<(String, u64)> = c
        .turns
        .iter()
        .filter(|t| t.history == History::Rewritten)
        .map(|t| (t.session_id.clone(), t.turn_index))
        .collect();
    assert_eq!(rewritten, [("sid-2".to_string(), 1)]);
    assert_eq!(session::summarize(&c).reasons.history_rewritten, 1);
    assert_eq!((turn(&c, 0, 0).history, turn(&c, 0, 2).history), (History::First, History::Extends(1)));
    // An edited turn is rewritten; the next turn, which extends the turn before the edit, is not.
    let mut l = lines();
    l[1]["messages"][1]["content"] = json!("onyx prism");
    restamp(&mut l[1]);
    let c = read(&join(&l)).unwrap();
    assert_eq!((turn(&c, 0, 1).history, turn(&c, 0, 2).history), (History::Rewritten, History::Extends(0)));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_allowed_key_line_is_read_by_check_recorded() {
    let c = read(&fixture()).unwrap();
    let (plain, sampler) = (turn(&c, 0, 0), turn(&c, 4, 2));
    assert!(plain.check_recorded_compatible() && !sampler.check_recorded_compatible());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recorded.jsonl");
    let l = lines();
    // Null request or expect: the reader refuses them, so session check does too.
    let (mut null_request, mut null_expect) = (l[0].clone(), l[0].clone());
    null_request["request"] = Value::Null;
    null_expect["expect"] = Value::Null;
    let recorded = [l[plain.line - 1].clone(), l[sampler.line - 1].clone(), null_request, null_expect];
    for line in &recorded[2..] {
        let mut line = line.clone();
        restamp(&mut line);
        assert!(read(&join(&[line])).is_err());
    }
    std::fs::write(&path, join(&recorded)).unwrap();
    let server = common::start(common::Mode::default()).await;
    let p = common::profile(common::healthy_profile());
    let ctx = sonde_llm::check::Ctx::new(common::client(&server, 180.0), p, false, Some(300_000));
    let fs = sonde_llm::check::context_replay::run(&ctx, Some(&path)).await;
    let read = common::status_of(&fs, "recorded-1").expect("the 2a line was read");
    assert_eq!(read.status, Status::Pass, "{}", read.detail);
    for id in ["recorded-2", "recorded-3", "recorded-4"] {
        let refused = common::status_of(&fs, id).expect("a row per line");
        assert!(
            refused.status == Status::Fail && refused.detail.contains("invalid schema"),
            "{id}: {}",
            refused.detail
        );
    }
}

#[test]
fn a_sampler_field_line_is_replay_only() {
    let c = read(&fixture()).unwrap();
    let replay_only: Vec<(&str, u64)> = c
        .turns
        .iter()
        .filter(|t| !t.check_recorded_compatible())
        .map(|t| (t.session_id.as_str(), t.turn_index))
        .collect();
    assert_eq!(replay_only, [("sid-4", 2)]);
    assert_eq!(session::summarize(&c).reasons.replay_only, 1);
}

#[test]
fn cached_above_input_is_refused() {
    let p = refusal(|l| {
        l[1]["recorded"]["cached_input_tokens"] = json!(l[1]["recorded"]["input_tokens"].as_u64().unwrap() + 1)
    });
    assert_eq!(p, "line 2: recorded.cached_input_tokens: above input_tokens, which counts cache reads");
    let p = refusal(|l| {
        let input = l[1]["recorded"]["input_tokens"].as_u64().unwrap();
        l[1]["recorded"]["cache_write_tokens"] = json!(input);
        l[1]["recorded"]["provenance"]["cache_write_tokens"] = json!("source_usage");
    });
    assert_eq!(p, "line 2: recorded.cache_write_tokens: cache reads plus writes above input_tokens");
}

#[test]
fn serving_key_is_per_turn() {
    let c = read(&fixture()).unwrap();
    assert_eq!((turn(&c, 1, 0).serving_key.as_str(), turn(&c, 1, 1).serving_key.as_str()), ("eng-b", "eng-a"));
    let s = session::summarize(&c);
    let keys: Vec<&str> = s.by_serving_key.keys().map(String::as_str).collect();
    assert_eq!(keys, ["other", "serving_1"], "eng-b's one turn and the unknown sessions fall under the floor");
    assert_eq!(s.by_serving_key["serving_1"].turns, 10);
    let p = refusal(|l| l[0]["serving_key"] = json!("eng a/1"));
    assert_eq!(p, "line 1: serving_key: outside its closed pattern");
    let p = refusal(|l| l[0]["source_kind"] = json!("Personal"));
    assert_eq!(p, "line 1: source_kind: outside its closed pattern");
}

#[test]
fn a_reconstructed_message_line_is_labelled_and_counted() {
    let c = read(&fixture()).unwrap();
    let t = turn(&c, 4, 1);
    assert_eq!((t.messages_source, t.request_source), (session::Source::Reconstructed, session::Source::Reconstructed));
    let mismatched: Vec<usize> = c.turns.iter().filter(|t| t.rendered_size_mismatch()).map(|t| t.line).collect();
    assert_eq!(mismatched, [t.line]);
    let r = session::summarize(&c).reasons;
    assert_eq!((r.messages_reconstructed, r.request_reconstructed, r.rendered_size_mismatch), (1, 1, 1));
    assert_eq!(
        refusal(|l| l[0]["messages_source"] = json!("rebuilt")),
        "line 1: messages_source: missing, or of the wrong type or value"
    );
}

#[test]
fn missing_is_null_with_provenance_never_zero() {
    let c = read(&fixture()).unwrap();
    let r = &turn(&c, 3, 1).recorded;
    assert_eq!((r.input_tokens, r.output_tokens, r.ttft_s, r.cache_write_tokens), (None, None, None, None));
    let s = session::summarize(&c);
    assert_eq!(s.reasons.usage_less, 1);
    assert_eq!(s.totals.unwrap().output_tokens, c.turns.iter().filter_map(|t| t.recorded.output_tokens).sum::<u64>());
    let zero = refusal(|l| l[8]["recorded"]["input_tokens"] = json!(0));
    assert_eq!(zero, "line 9: recorded.input_tokens: has a value but its provenance is missing (missing is null)");
    let p = refusal(|l| l[8]["recorded"]["provenance"]["ttft_s"] = json!("source_usage"));
    assert_eq!(p, "line 9: recorded.ttft_s: is null but its provenance is not missing");
    let p = refusal(|l| l[0]["recorded"]["cache_write_tokens"] = json!(0));
    assert_eq!(p, "line 1: recorded.cache_write_tokens: has a value but no provenance");
}

#[test]
fn a_mixed_tier_corpus_is_refused() {
    let p = refusal(|l| l[3]["text_tier"] = json!("raw"));
    assert_eq!(p, "line 4: text_tier: differs from the first line's: a corpus holds one tier");
}

#[test]
fn a_credential_fails_both_tiers() {
    // Assembled at run time so this source file does not trip its own scan.
    let key = format!("AKIA{}", "Q7".repeat(8));
    for tier in ["synthetic", "raw"] {
        let mut l = lines();
        l.iter_mut().for_each(|x| x["text_tier"] = json!(tier));
        l[0]["messages"][1]["content"] = json!(format!("use {key} here"));
        restamp(&mut l[0]);
        // The caller passes no rules: the validator applies the credential rules itself.
        let problems = session::read_corpus(&join(&l), &[]).unwrap_err();
        assert_eq!(problems[0].to_string(), "line 1: messages: matches the AWS access key rule", "{tier}");
        assert!(!problems[0].to_string().contains(&key));
    }
}

#[test]
fn the_deny_file_gates_the_synthetic_tier_only() {
    let deny = hygiene::deny_rules("# private words\nzebrawood\n").unwrap();
    let mut l = lines();
    l[0]["messages"][1]["content"] = json!("the zebrawood desk");
    restamp(&mut l[0]);
    let problems = session::read_corpus(&join(&l), &deny).unwrap_err();
    assert_eq!(
        problems.iter().map(ToString::to_string).collect::<Vec<_>>(),
        ["line 1: messages: matches the deny-file pattern 2 rule"]
    );
    l.iter_mut().for_each(|x| x["text_tier"] = json!("raw"));
    assert!(session::read_corpus(&join(&l), &deny).is_ok());
}

#[test]
fn unresolved_lineage_is_refused() {
    let p = refusal(|l| (3..5).for_each(|i| l[i]["lineage"][0]["session_id"] = json!("sid-9")));
    assert_eq!(p, "line 4: lineage: links a session that is not in the corpus");
    let p = refusal(|l| (3..5).for_each(|i| l[i]["lineage"][0]["session_id"] = json!("sid-1")));
    assert_eq!(p, "line 4: lineage: links the turn's own session");
}

#[test]
fn a_turn_sits_once_in_its_session_in_order() {
    let p = refusal(|l| l[1]["turn_index"] = json!(0));
    assert_eq!(p, "line 2: turn_index: not above the session's previous turn");
}

#[test]
fn frozen_above_cap_is_refused() {
    let p = refusal(|l| {
        l[0]["budget"]["frozen"] = json!(257);
        restamp(&mut l[0]);
    });
    assert_eq!(p, "line 1: budget.frozen: above budget.cap");
}

#[test]
fn the_summary_has_no_id_and_floors_small_cells() {
    let s = summary(&fixture());
    let text = serde_json::to_string_pretty(&s).unwrap();
    for private in ["sid-", "eng-a", "eng-b", "tool_", "call_", "amber"] {
        assert!(!text.contains(private), "{private} in\n{text}");
    }
    assert_eq!(s.by_kind.keys().collect::<Vec<_>>(), ["personal", "trial"]);
    // eng-b's one turn is under the floor, so the smallest named cell (unknown, 8 turns) folds into `other` with it.
    assert_eq!(s.by_serving_key.keys().collect::<Vec<_>>(), ["other", "serving_1"]);
    assert_eq!((s.by_serving_key["other"].turns, s.by_serving_key["other"].lineage_groups), (9, 4));
    for (part, key, turns, groups) in written_cells(&s) {
        assert!(turns >= 5 && groups >= 3, "{part}.{key}: {turns} turns, {groups} groups");
    }
    let totals = s.totals.clone().unwrap();
    assert_eq!(s.by_kind.values().map(|c| c.turns).sum::<u64>(), totals.turns);
    assert_eq!(s.by_serving_key.values().map(|c| c.turns).sum::<u64>(), totals.turns);
    let tracked = session::TRACKED.len() as u64;
    assert_eq!(s.by_provenance.values().map(|c| c.turns).sum::<u64>(), tracked * totals.turns);
    // One usage-less turn takes its fields' remainders to `<field>.other`, which then holds every turn.
    assert_eq!(s.by_provenance["input_tokens.other"].turns, totals.turns);
    assert_eq!(s.by_provenance["submit_s.source_usage"].turns, totals.turns);
    assert_eq!((totals.turns, totals.sessions, totals.lineage_groups), (19, 8, 6));
    let r = &s.reasons;
    assert_eq!((r.streamed_copies_dropped, r.sub_agent, r.interrupted), (2, 2, 1));
}

fn run(args: &[&str]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(args).output().unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    (out.status.code().unwrap_or(-1), text(&out.stdout), text(&out.stderr))
}

#[test]
fn two_runs_are_byte_identical() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = (dir.path().join("a.json"), dir.path().join("b.json"));
    let first = run(&["session", "check", FIXTURE, "--json-out", a.to_str().unwrap()]);
    let second = run(&["session", "check", FIXTURE, "--json-out", b.to_str().unwrap()]);
    assert_eq!(first.0, 0, "{}{}", first.1, first.2);
    assert_eq!((&first.1, &first.2), (&second.1, &second.2));
    assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
    let written: Value = serde_json::from_slice(&std::fs::read(&a).unwrap()).unwrap();
    assert_eq!(written["schema"], session::SUMMARY_SCHEMA);
    assert!(first.1.contains("history_rewritten 1"), "{}", first.1);
}

/// Every written cell of every partition: (partition, key, turns, lineage groups).
fn written_cells(s: &Summary) -> Vec<(String, String, u64, u64)> {
    let v = serde_json::to_value(s).unwrap();
    let mut out = Vec::new();
    for (name, part) in v.as_object().unwrap().iter().filter(|(k, _)| k.starts_with("by_")) {
        for (key, c) in part.as_object().into_iter().flatten() {
            let n = |f: &str| c[f].as_u64().unwrap();
            out.push((name.clone(), key.clone(), n("turns"), n("lineage_groups")));
        }
    }
    out
}

#[test]
fn the_floor_holds_for_other_so_no_small_cell_is_recovered() {
    // The personal sessions pass the floor; one trial session of two turns, one usage-less, does not.
    let l = lines();
    let mut picked: Vec<Value> = l.iter().filter(|x| x["source_kind"] == "personal").cloned().collect();
    picked.extend([l[7].clone(), l[8].clone()]);
    let s = summary(&join(&picked));
    for (part, key, turns, groups) in written_cells(&s) {
        assert!(turns >= 5 && groups >= 3, "{part}.{key}: {turns} turns, {groups} groups");
    }
    let v = serde_json::to_value(&s).unwrap();
    assert!(v["by_provenance"].get("input_tokens.missing").is_none());
    // A corpus under the floor as a whole writes its turn count only.
    let v = serde_json::to_value(summary(&join(&l[..2]))).unwrap();
    assert!(v["totals"].is_null() && v["turns"] == 2, "{v}");
    assert!(written_cells(&summary(&join(&l[..2]))).is_empty());
}

#[test]
fn the_summary_names_the_corpus_tier_and_passes_the_raw_rule() {
    let mut l = lines();
    l.iter_mut().for_each(|x| x["text_tier"] = json!("raw"));
    let s = summary(&join(&l));
    let v = serde_json::to_value(&s).unwrap();
    assert_eq!((&v["corpus_tier"], v.get("by_tier")), (&json!("raw"), None));
    // It holds no text, so the rule that flags a raw-tier line, keyed on `text_tier`, rightly passes it.
    assert!(hygiene::shareable_json(&s, &hygiene::rules(None).unwrap()).is_ok());
}

/// The fixture with a helper request inside session 5 and an identical retry inside session 6, both renumbered.
fn with_helper_and_retry() -> Vec<Value> {
    let mut l = lines();
    let mut helper = l[13].clone();
    helper["messages"] = json!([{"role": "system", "content": "prism onyx"}, {"role": "user", "content": "lumen"}]);
    helper["serving_key"] = json!("eng-b");
    helper["turn_index"] = json!(1);
    restamp(&mut helper);
    let mut retry = l[15].clone();
    retry["turn_index"] = json!(1);
    l[14]["turn_index"] = json!(2);
    l[16]["turn_index"] = json!(2);
    l.insert(16, retry);
    l.insert(14, helper);
    l
}

#[test]
fn side_requests_and_retries_are_not_rewritten_history() {
    let c = read(&join(&with_helper_and_retry())).unwrap();
    let r = session::summarize(&c).reasons;
    assert_eq!((r.history_rewritten, r.history_unrelated, r.history_retry), (1, 1, 1));
    // The main turn after the helper extends the turn before it; the turn after the retry extends the retry.
    let classes: Vec<History> = (0..3).map(|i| turn(&c, 5, i).history).collect();
    assert_eq!(classes, [History::First, History::Unrelated, History::Extends(0)]);
    let classes: Vec<History> = (0..3).map(|i| turn(&c, 6, i).history).collect();
    assert_eq!(classes, [History::First, History::Retry(0), History::Extends(1)]);
}

#[test]
fn a_null_request_or_expect_is_refused() {
    for key in ["request", "expect"] {
        let p = refusal(|l| {
            l[0][key] = Value::Null;
            restamp(&mut l[0]);
        });
        assert_eq!(p, format!("line 1: {key}: null: leave it out or give an object"));
    }
}

#[test]
fn frozen_is_the_usage_output_and_classes_fit_in_it() {
    let p = refusal(|l| {
        l[0]["budget"]["frozen"] = json!(41);
        restamp(&mut l[0]);
    });
    assert_eq!(p, "line 1: budget.frozen: differs from output_tokens");
    // An estimated or tokenizer count is still the count frozen replay forces: one count per line.
    let p = refusal(|l| {
        l[0]["recorded"]["provenance"]["output_tokens"] = json!("tokenizer");
        l[0]["budget"]["frozen"] = json!(41);
        restamp(&mut l[0]);
    });
    assert_eq!(p, "line 1: budget.frozen: differs from output_tokens");
    let p = refusal(|l| l[0]["recorded"]["class_tokens"]["code"] = json!(1));
    assert_eq!(p, "line 1: recorded.class_tokens: sum above output_tokens");
}

#[test]
fn lineage_is_constant_per_session_single_origin_and_acyclic() {
    let p = refusal(|l| l[4]["lineage"] = json!([{"kind": "fork", "session_id": "sid-2"}]));
    assert_eq!(p, "line 5: lineage: differs from the session's first line");
    let p = refusal(|l| (0..3).for_each(|i| l[i]["lineage"] = json!([{"kind": "parent", "session_id": "sid-1"}])));
    assert_eq!(p, "line 1: lineage: closes a cycle\nline 4: lineage: closes a cycle");
    // Sessions 5 (lines 14-15) and 6 (lines 16-17): a cycle of any link kind, or mixed kinds, is refused.
    for (a, b) in [("resume", "resume"), ("parent", "resume"), ("fork", "compact")] {
        let p = refusal(|l| {
            (13..15).for_each(|i| l[i]["lineage"] = json!([{"kind": a, "session_id": "sid-6"}]));
            (15..17).for_each(|i| l[i]["lineage"] = json!([{"kind": b, "session_id": "sid-5"}]));
        });
        assert_eq!(p, "line 14: lineage: closes a cycle\nline 16: lineage: closes a cycle", "{a} {b}");
    }
    let two = json!([{"kind": "resume", "session_id": "sid-0"}, {"kind": "compact", "session_id": "sid-3"}]);
    let p = refusal(|l| (13..15).for_each(|i| l[i]["lineage"] = two.clone()));
    assert_eq!(p, "line 14: lineage: more than one origin");
}

/// One synthetic line of session `sid-9` with these messages, from a fixture line.
fn probe_line(index: u64, messages: Value) -> Value {
    let mut l = lines()[13].clone();
    (l["session_id"], l["turn_index"], l["messages"]) = (json!("sid-9"), json!(index), messages);
    restamp(&mut l);
    l
}

#[test]
fn a_turn_extends_its_longest_prefix() {
    let m = |role: &str, text: &str| json!({"role": role, "content": text});
    let (sys, u1, a1, u2, a2, u3) = (
        m("system", "amber"),
        m("user", "birch"),
        m("assistant", "cobalt"),
        m("user", "dune"),
        m("assistant", "ember"),
        m("user", "fjord"),
    );
    // A side request that repeats the opening sits between two main turns.
    let session = [
        probe_line(0, json!([sys, u1])),
        probe_line(1, json!([sys, u1, a1, u2])),
        probe_line(2, json!([sys, u1])),
        probe_line(3, json!([sys, u1, a1, u2, a2, u3])),
    ];
    let c = read(&join(&session)).unwrap();
    let classes: Vec<History> = c.turns.iter().map(|t| t.history).collect();
    assert_eq!(classes, [History::First, History::Extends(0), History::Retry(0), History::Extends(1)]);
    // A compaction without a stable first message reads as unrelated: such a client starts a session with `compact`.
    let session = [probe_line(0, json!([u1, a1, u2])), probe_line(1, json!([m("user", "garnet"), u3]))];
    let c = read(&join(&session)).unwrap();
    assert_eq!(c.turns[1].history, History::Unrelated);
}

#[test]
fn token_sums_cannot_be_differenced_below_the_floor() {
    let v = serde_json::to_value(summary(&fixture())).unwrap();
    // Every cell that carries token sums, the totals included, by partition: cells of one partition are disjoint,
    // so only a cell of another partition can nest in one and be subtracted from it.
    let mut cells = vec![("totals", v["totals"].clone())];
    for (name, part) in v.as_object().unwrap().iter().filter(|(k, _)| k.starts_with("by_")) {
        for c in part.as_object().unwrap().values() {
            if c.get("input_tokens").is_some() {
                cells.push((name.as_str(), c.clone()));
            } else {
                let keys: Vec<&str> = c.as_object().unwrap().keys().map(String::as_str).collect();
                assert_eq!(keys, ["turns", "sessions", "lineage_groups"], "{name}");
            }
        }
    }
    let fields = ["turns", "input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens"];
    for (pa, a) in &cells {
        for (_, b) in cells.iter().filter(|(pb, _)| pb != pa) {
            let diff: Vec<i64> = fields.iter().map(|f| a[f].as_i64().unwrap() - b[f].as_i64().unwrap()).collect();
            if diff.iter().all(|d| *d >= 0) && diff[0] > 0 {
                assert!(diff[0] >= 5, "{a} minus {b} recovers {diff:?}");
            }
        }
    }
    assert!(v["by_kind"]["personal"]["input_tokens"].is_u64());
}
