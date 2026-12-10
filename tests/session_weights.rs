//! `session weights`: a turn's seconds (measured, modeled or uncovered), the causal shift, the blend, the shape match
//! and the two outputs. Corpora, maps and receipts are synthetic and built here; the default turn is modeled at 20 s
//! on the default receipts (100 cold prompt tokens at 100 tok/s, 95 prose tokens at 5 tok/s).

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

use serde_json::{Value, json};
use sonde_llm::bench::score::Profile;
use sonde_llm::hygiene;
use sonde_llm::session::{self, weights};
use weights::{Derived, Inputs, Label};

const BASE: &str = "eng-a";
const OTHER: &str = "eng-b";
const MODEL: &str = "mock-model";

fn digest() -> String {
    format!("sha256:{}", "b".repeat(64))
}

#[derive(Clone)]
struct T {
    session: usize,
    kind: &'static str,
    key: &'static str,
    /// submit, ttft, end.
    at: (f64, Option<f64>, Option<f64>),
    input: u64,
    cached: u64,
    /// thinking, prose, code, tool.
    class: [u64; 4],
    msgs: Msgs,
}

/// A turn's messages against the session's previous turn.
#[derive(Clone, Copy, PartialEq)]
enum Msgs {
    /// Its messages and their reply, then a new ask: it extends the previous turn and carries its reply.
    Chain,
    /// The previous turn's messages again: a retry, or a parallel sample.
    Same,
    /// Its messages, then a new ask without their reply: an extension sent before the reply.
    NoReply,
    /// Its own first message: a helper request, which extends no turn of the session.
    Helper,
}

/// A turn of `session` on `key` recorded over [submit, end], all decode (its first token at submit).
fn t(session: usize, key: &'static str, submit: f64, end: f64) -> T {
    let at = (submit, Some(submit), Some(end));
    T { session, kind: "personal", key, at, input: 100, cached: 0, class: [0, 95, 0, 0], msgs: Msgs::Chain }
}

/// The corpus of `turns` in file order; `links` are (session, kind, origin session). Each turn's messages follow
/// its `msgs` against the session's previous turn.
fn corpus(turns: &[T], links: &[(usize, &str, usize)]) -> String {
    let mut seen: BTreeMap<usize, (u64, Vec<Value>)> = BTreeMap::new();
    let mut out = String::new();
    for t in turns {
        let first = (u64::MAX, vec![json!({"role": "system", "content": format!("brief {}", t.session)})]);
        let (k, previous) = seen.get(&t.session).cloned().unwrap_or(first);
        let k = k.wrapping_add(1);
        let (ask, reply) = (format!("ask {} {k}", t.session), format!("reply {} {}", t.session, k.wrapping_sub(1)));
        let mut messages = previous.clone();
        match t.msgs {
            Msgs::Same if k > 0 => {}
            Msgs::Helper => messages = vec![json!({"role": "user", "content": format!("helper {} {k}", t.session)})],
            Msgs::NoReply => messages.push(json!({"role": "user", "content": ask})),
            _ => {
                if k > 0 {
                    messages.push(json!({"role": "assistant", "content": reply}));
                }
                messages.push(json!({"role": "user", "content": ask}));
            }
        }
        seen.insert(t.session, (k, if t.msgs == Msgs::Helper { previous } else { messages.clone() }));
        let lineage: Vec<Value> = links
            .iter()
            .filter(|(s, ..)| *s == t.session)
            .map(|(_, kind, to)| json!({"kind": kind, "session_id": format!("sid-{to}")}))
            .collect();
        let output: u64 = t.class.iter().sum();
        let p = |v: Option<f64>| if v.is_some() { "source_usage" } else { "missing" };
        let [thinking, prose, code, tool] = t.class;
        let mut line = json!({
            "schema": session::CORPUS_SCHEMA, "text_tier": "synthetic", "session_id": format!("sid-{}", t.session),
            "turn_index": k, "source_kind": t.kind, "serving_key": t.key, "lineage": lineage, "messages": messages,
            "messages_source": "as_sent", "request": {"max_tokens": 4096}, "request_source": "as_sent",
            "budget": {"cap": 4096, "frozen": output}, "images": [],
            "recorded": {
                "submit_s": t.at.0, "ttft_s": t.at.1, "end_s": t.at.2, "input_tokens": t.input,
                "cached_input_tokens": t.cached, "output_tokens": output,
                "class_tokens": {"thinking": thinking, "prose": prose, "code": code, "tool": tool},
                "finish_reason": "stop",
                "provenance": {"submit_s": "source_usage", "ttft_s": p(t.at.1), "end_s": p(t.at.2),
                    "input_tokens": "source_usage", "cached_input_tokens": "source_usage",
                    "output_tokens": "source_usage", "class_tokens": "estimated"},
            },
        });
        line["corpus_request_sha256"] = json!(session::request_sha256(&line));
        out += &(serde_json::to_string(&line).unwrap() + "\n");
    }
    out
}

fn map() -> Value {
    json!({
        "schema": weights::MAP_SCHEMA, "name": "synthetic sessions", "objective": "improvement", "min_coverage": 0.8,
        "baseline": {"serving_key": BASE, "model": MODEL, "image_digest": digest()},
        "depth_edges": [0, 4096, 65536], "concurrency_edges": [1.0, 1.5, 2.5, 4.5], "concurrency_levels": [1, 2, 4]
    })
}

/// A `measure` shape: (id, concurrency, context tokens, content, decode rate); `state` voids it or leaves it
/// unmeasured.
fn shape(id: &str, c: u32, context: u64, content: &str, rate: f64, state: Option<&str>) -> Value {
    let summary = json!({"passes": 1, "step_ms": 10.0, "step_ms_ex_stalls": 10.0, "stalls": 0,
        "tokens_per_step": 1.0, "tokens_per_step_exact": true, "decode_tok_s": rate, "ttft_s_p50": 0.1});
    json!({
        "shape": {"id": id, "concurrency": c, "context_tokens": context, "content": content, "answer_tokens": 256},
        "context_units": 10, "prompts_sha256": format!("sha256:{}", "c".repeat(64)), "passes": [], "flags": [],
        "summary": (state != Some("unmeasured")).then_some(summary),
        "unmeasured": (state == Some("unmeasured")).then_some("synthetic stop"),
        "void": (state == Some("void")).then_some("synthetic disturbance"),
    })
}

fn receipt(mode: &str, cells: Vec<Value>, block: Option<Value>) -> Value {
    json!({
        "schema": "sonde-llm/receipt/v1", "tool": "sonde-llm synthetic", "created_utc": "2026-01-01T00:00:00Z",
        "recipe": {"name": "synthetic", "model": MODEL, "image_digest": digest()}, "hardware": {"gpus": [], "notes": []},
        "mode": mode, "gates": [], "cells": cells, "measure": block,
    })
}

fn measure_receipt(shapes: Vec<Value>) -> Value {
    let key = json!({"model": MODEL, "image_digest": digest(), "shapes_sha256": "sha256:s",
        "request_sha256": "sha256:r", "verdict_sha256": "sha256:v"});
    let block = json!({"seed": "s", "block": 0, "arm": "base", "class": "identical", "key": key,
        "started_unix_s": 1000.0, "ended_unix_s": 1010.0, "skip_steps": 4, "shapes": shapes});
    receipt("measure", vec![], Some(block))
}

/// A bench receipt with a chained prefill ramp, (target tokens, prefill rate): each rung after the first read the
/// one before from cache.
fn ramp_receipt(rungs: &[(u64, f64)]) -> Value {
    ramp(rungs, true)
}

/// `chained` false: the ramp's cold fallback, where no rung carries cached tokens.
fn ramp(rungs: &[(u64, f64)], chained: bool) -> Value {
    let cells = rungs.iter().enumerate().map(|(i, (d, rate))| {
        let cached = (chained && i > 0).then(|| rungs[i - 1].0 as f64);
        json!({"id": format!("prefill@{}k", d / 1024), "kind": "prefill", "concurrency": 1, "requests": 1,
            "errors": 0, "wall_s": 1.0, "target_tokens": d, "prefill_tok_s": rate, "cached_tokens_p50": cached})
    });
    receipt("qualify", cells.collect(), None)
}

fn receipts() -> Vec<Value> {
    let shapes = vec![shape("decode@c1", 1, 100, "prose", 5.0, None), shape("decode@c2", 2, 100, "prose", 5.0, None)];
    vec![measure_receipt(shapes), ramp_receipt(&[(1024, 100.0), (4096, 100.0)])]
}

fn derive_with(
    turns: &[T],
    links: &[(usize, &str, usize)],
    map: &Value,
    receipts: &[Value],
    blend: &str,
) -> Result<Derived, String> {
    let corpus = session::read_corpus(&corpus(turns, links), &[]).unwrap();
    let map = serde_json::to_vec(map).unwrap();
    let receipts: Vec<Vec<u8>> = receipts.iter().map(|r| serde_json::to_vec(r).unwrap()).collect();
    weights::derive(&corpus, &Inputs { map: &map, receipts: &receipts, blend, baseline_serving: BASE })
}

fn derive(turns: &[T], links: &[(usize, &str, usize)]) -> Derived {
    derive_with(turns, links, &map(), &receipts(), "pooled").unwrap()
}

fn intervals(d: &Derived) -> Vec<Option<(f64, f64)>> {
    d.intervals.iter().map(|i| i.map(|(s, e)| ((s * 1e6).round() / 1e6, (e * 1e6).round() / 1e6))).collect()
}

/// `session-weights.json` as JSON.
fn shared(d: &Derived) -> Value {
    serde_json::to_value(&d.weights).unwrap()
}

/// The written cells of the `personal` kind.
fn cells(d: &Derived) -> Value {
    shared(d)["kinds"]["personal"]["cells"].clone()
}

fn weights_of(d: &Derived) -> Vec<(&str, f64)> {
    d.workload.weights.iter().map(|(k, w)| (k.as_str(), *w)).collect()
}

#[test]
fn a_slower_baseline_never_overlaps_a_sequential_session() {
    // Recorded at [0,5] and [6,11]; each modeled at 20 s: the second waits for the first's modeled end, plus the gap.
    let d = derive(&[t(0, OTHER, 0.0, 5.0), t(0, OTHER, 6.0, 11.0)], &[]);
    assert_eq!(intervals(&d), vec![Some((0.0, 20.0)), Some((21.0, 41.0))]);
    assert_eq!(d.busy_s["personal"], 40.0);
    assert_eq!(d.levels, vec![Some(1), Some(1)]);
    // S = B = 40 s: 3600 request-seconds per busy hour, all at c1 (rev 2's open-loop intervals gave B = 26).
    assert_eq!(weights_of(&d), vec![("decode@c1", 3420.0), ("prefill/cold/d0-4096/c1", 180.0)]);
    assert_eq!(d.labels, vec![Label::ModeledSeconds; 2]);
}

#[test]
fn a_child_session_shifts_with_its_parent() {
    // The parent's turn ends at 5, its sub-agent runs [6,11], and the parent's next turn waits for it until 12.
    let turns = [t(0, OTHER, 0.0, 5.0), t(1, OTHER, 6.0, 11.0), t(0, OTHER, 12.0, 17.0)];
    let d = derive(&turns, &[(1, "parent", 0)]);
    assert_eq!(intervals(&d), vec![Some((0.0, 20.0)), Some((21.0, 41.0)), Some((42.0, 62.0))]);
    assert_eq!(d.busy_s["personal"], 60.0);
    // Without the link the child is another session: it keeps its recorded submit and overlaps the parent.
    let d = derive(&turns, &[]);
    assert_eq!(intervals(&d), vec![Some((0.0, 20.0)), Some((6.0, 26.0)), Some((27.0, 47.0))]);
}

#[test]
fn a_faster_baseline_shifts_nothing() {
    let d = derive(&[t(0, OTHER, 0.0, 50.0), t(0, OTHER, 51.0, 101.0)], &[]);
    assert_eq!(intervals(&d), vec![Some((0.0, 20.0)), Some((51.0, 71.0))]);
    assert_eq!(d.busy_s["personal"], 40.0);
}

#[test]
fn parallel_turns_in_the_recording_stay_parallel() {
    // The second turn, the same request again, was sent before the first ended: no ordering, so it keeps its submit
    // and overlaps the first at c2.
    let again = T { msgs: Msgs::Same, ..t(0, OTHER, 1.0, 6.0) };
    let d = derive(&[t(0, OTHER, 0.0, 5.0), again, t(0, OTHER, 7.0, 12.0)], &[]);
    assert_eq!(intervals(&d), vec![Some((0.0, 20.0)), Some((1.0, 21.0)), Some((22.0, 42.0))]);
    assert_eq!(d.levels, vec![Some(2), Some(2), Some(1)]);
    assert!(d.workload.weights.contains_key("decode@c2") && d.workload.weights.contains_key("decode@c1"));
}

#[test]
fn cross_session_overlap_uses_the_corpus_epoch() {
    // Three measured sessions: the first two overlap for 6 s on the corpus clock, the third overlaps nothing.
    let d = derive(&[t(0, BASE, 10.0, 20.0), t(1, BASE, 14.0, 24.0), t(2, BASE, 40.0, 50.0)], &[]);
    assert_eq!(intervals(&d), vec![Some((10.0, 20.0)), Some((14.0, 24.0)), Some((40.0, 50.0))]);
    assert_eq!(d.levels, vec![Some(2), Some(2), Some(1)]);
    assert_eq!(d.busy_s["personal"], 24.0);
}

#[test]
fn unknown_serving_keys_never_share_overlap() {
    let pair = |key| [t(0, key, 0.0, 5.0), t(1, key, 1.0, 6.0)];
    assert_eq!(derive(&pair(OTHER), &[]).levels, vec![Some(2), Some(2)]);
    assert_eq!(derive(&pair("unknown"), &[]).levels, vec![Some(1), Some(1)]);
    // Not even inside one lineage group: each unknown session is its own server.
    assert_eq!(derive(&pair("unknown"), &[(1, "fork", 0)]).levels, vec![Some(1), Some(1)]);
}

#[test]
fn a_turn_recorded_off_baseline_is_modeled_never_measured() {
    let off = T { at: (0.0, Some(1.0), Some(5.0)), ..t(0, OTHER, 0.0, 5.0) };
    let d = derive(std::slice::from_ref(&off), &[]);
    assert_eq!((d.labels[0], intervals(&d)[0]), (Label::ModeledSeconds, Some((0.0, 20.0))));
    let on = derive(&[T { key: BASE, ..off }], &[]);
    assert_eq!((on.labels[0], intervals(&on)[0]), (Label::Measured, Some((0.0, 5.0))));
    // Measured seconds: 1 s of prefill and 4 s of decode, over a 5 s busy time.
    assert_eq!(weights_of(&on), vec![("decode@c1", 2880.0), ("prefill/cold/d0-4096/c1", 720.0)]);
}

#[test]
fn blend_normalizes_each_kind_before_mixing() {
    // Kind P: one measured turn [0,10] in D1 (c1). Kind T: two overlapping measured turns [0,100] in D2 (c2).
    let p = T { kind: "pp", class: [0, 100, 0, 0], ..t(0, BASE, 0.0, 10.0) };
    let tt = |s| T { kind: "tt", class: [0, 100, 0, 0], ..t(s, BASE, 0.0, 100.0) };
    let turns = [p, tt(1), tt(2)];
    let d = derive_with(&turns, &[], &map(), &receipts(), "pp=0.7,tt=0.3").unwrap();
    assert_eq!(weights_of(&d), vec![("decode@c1", 2520.0), ("decode@c2", 2160.0)]);
    // 3600 x (0.7 x 1 + 0.3 x 2): the mean concurrency of a blended busy hour.
    assert_eq!(d.workload.total_weight(), 4680.0);
    let d = derive_with(&turns, &[], &map(), &receipts(), "pooled").unwrap();
    assert_eq!(weights_of(&d), vec![("decode@c1", 327.272727), ("decode@c2", 6545.454545)]);
}

/// `n` single-turn sessions on `key`, 20 s apart, each recorded over 10 s.
fn solo(n: usize, key: &'static str, turn: impl Fn(T) -> T) -> Vec<T> {
    (0..n).map(|s| turn(t(s, key, 20.0 * s as f64, 20.0 * s as f64 + 10.0))).collect()
}

#[test]
fn classes_fold_into_one_shape_by_summing() {
    let d = derive(&solo(6, BASE, |t| T { class: [50, 50, 0, 0], ..t }), &[]);
    // Thinking and prose both land on the one prose shape at c1: their weights sum there.
    assert_eq!(weights_of(&d), vec![("decode@c1", 3600.0)]);
    let rows = cells(&d);
    let keys: Vec<&str> = rows.as_object().unwrap().keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        ["measured/decode/prose/d0-4096/c1", "measured/decode/thinking/d0-4096/c1", "measured/prefill/cold/d0-4096/c1"]
    );
    assert_eq!(rows["measured/decode/thinking/d0-4096/c1"]["weight"], json!(1800.0));
    let fold = vec!["decode/prose/d0-4096/c1".to_string(), "decode/thinking/d0-4096/c1".to_string()];
    assert_eq!(d.weights.folds, BTreeMap::from([("shape_1".to_string(), fold)]));
}

#[test]
fn an_ambiguous_shape_maps_by_content_or_refuses() {
    let shapes = |second: &str| {
        let code = shape(second, 1, 200, if second == "code@c1" { "code" } else { "prose" }, 20.0, None);
        vec![measure_receipt(vec![shape("prose@c1", 1, 100, "prose", 10.0, None), code]), receipts()[1].clone()]
    };
    let turn = [T { class: [10, 10, 10, 10], ..t(0, BASE, 0.0, 40.0) }];
    let d = derive_with(&turn, &[], &map(), &shapes("code@c1"), "pooled").unwrap();
    // Code picks the code shape; thinking, prose and tool pick prose. 10 s each over a 40 s busy time.
    assert_eq!(weights_of(&d), vec![("code@c1", 900.0), ("prose@c1", 2700.0)]);
    let mut hinted = map();
    hinted["class_content"] = json!({"tool": "code"});
    let d = derive_with(&turn, &[], &hinted, &shapes("code@c1"), "pooled").unwrap();
    assert_eq!(weights_of(&d), vec![("code@c1", 1800.0), ("prose@c1", 1800.0)]);
    let e = derive_with(&turn, &[], &map(), &shapes("prose-long@c1"), "pooled").err().unwrap();
    assert!(e.contains("prose-long@c1, prose@c1") && e.contains("separate them"), "{e}");
}

#[test]
fn a_void_or_zero_rate_shape_is_uncovered_never_infinite() {
    let turns = [t(0, OTHER, 0.0, 5.0), t(1, BASE, 100.0, 110.0)];
    // A block measured before `prefix` was recorded is void through its eviction note.
    let note = "decode@c1: 1 of 2 timed request(s) left over 10 % of the prompt and more than 256 tokens (a cache \
                page) uncached: their prompts were evicted after the prefill, so their TTFT includes one";
    for (state, rate) in [(Some("void"), 5.0), (Some("unmeasured"), 5.0), (None, 0.0), (Some("noted"), 5.0)] {
        let mut r =
            vec![measure_receipt(vec![shape("decode@c1", 1, 100, "prose", rate, state)]), receipts()[1].clone()];
        if state == Some("noted") {
            r[0]["notes"] = json!([note]);
        }
        let d = derive_with(&turns, &[], &map(), &r, "pooled").unwrap();
        assert_eq!(d.labels, vec![Label::Uncovered("no_baseline_rate"), Label::Measured], "{state:?}");
        assert_eq!(intervals(&d)[0], None);
        // The measured turn still maps to the shape; the modeled one adds nothing, never an infinite number.
        assert_eq!(weights_of(&d), vec![("decode@c1", 3600.0)]);
    }
    let zero_ramp = vec![receipts()[0].clone(), ramp_receipt(&[(4096, 0.0)])];
    let d = derive_with(&turns, &[], &map(), &zero_ramp, "pooled").unwrap();
    assert_eq!(d.labels[0], Label::Uncovered("no_baseline_rate"));
}

#[test]
fn a_depth_between_rungs_takes_the_rung_above() {
    let ramp = vec![receipts()[0].clone(), ramp_receipt(&[(1024, 1000.0), (4096, 500.0)])];
    let mut turns = solo(5, OTHER, |t| T { input: 2000, ..t });
    turns.push(T { input: 5000, ..t(5, OTHER, 200.0, 210.0) });
    let d = derive_with(&turns, &[], &map(), &ramp, "pooled").unwrap();
    // 2000 tokens at the 4K rung's 500 tok/s: 4 s, never a rate between the rungs; then 19 s of decode.
    assert_eq!(intervals(&d)[0], Some((0.0, 23.0)));
    assert_eq!(d.labels[5], Label::Uncovered("depth_above_ramp"));
    // The 4K rung read the 1K rung from cache: a cold cell priced on an append rung.
    let row = &cells(&d)["modeled_seconds/prefill/cold/d0-4096/c1"];
    assert_eq!((&row["seconds"], &row["assumptions"]), (&json!(20.0), &json!({"append_rate_for_cold": 5})));
    assert_eq!(row["rate_sources"], json!(["receipt_2/rung_4096"]));
}

#[test]
fn a_baseline_receipt_of_another_build_is_refused() {
    let turns = [t(0, BASE, 0.0, 10.0)];
    type Edit = (usize, fn(&mut Value));
    let edits: [Edit; 4] = [
        (1, |r| r["measure"]["key"]["model"] = json!("other-model")),
        (1, |r| r["measure"]["key"]["image_digest"] = json!(format!("sha256:{}", "d".repeat(64)))),
        (1, |r| r["measure"]["key"]["image_digest"] = Value::Null),
        (2, |r| r["recipe"]["image_digest"] = Value::Null),
    ];
    for (n, edit) in edits {
        let mut r = receipts();
        edit(&mut r[n - 1]);
        let e = derive_with(&turns, &[], &map(), &r, "pooled").err().unwrap();
        assert_eq!(
            e,
            format!(
                "--baseline-receipt {n} is not the map's baseline build: another model or image digest, or no digest"
            )
        );
    }
}

#[test]
fn a_blend_kind_without_busy_time_or_a_missing_kind_is_an_input_error() {
    let two = [t(0, BASE, 0.0, 10.0), T { kind: "trial", ..t(1, BASE, 20.0, 30.0) }];
    let err = |turns: &[T], blend| derive_with(turns, &[], &map(), &receipts(), blend).err().unwrap();
    assert!(err(&two, "personal=1").contains("missing from --blend"));
    assert!(err(&two, "personal=0.5,trial=0.3,extra=0.2").contains("no baseline busy time"));
    // Every trial turn is uncovered (its depth is outside every bucket): B = 0, under shares and pooled alike.
    let empty = [two[0].clone(), T { input: 70000, key: OTHER, ..two[1].clone() }];
    assert!(err(&empty, "personal=0.5,trial=0.5").contains("no baseline busy time"));
    assert!(err(&empty, "pooled").contains("no baseline busy time"));
    assert!(err(&two, "personal=0.5,trial=0.4").contains("do not sum to 1"));
    assert!(err(&two, "personal=x,trial=1").contains("not a number"));
}

struct Run {
    code: i32,
    stdout: String,
    stderr: String,
    workload: Option<Vec<u8>>,
    weights: Option<Vec<u8>>,
}

/// The CLI on `turns` with the default map and receipts, in `dir`; `marked` puts the private marker in place.
fn cli(dir: &Path, turns: &[T], marked: bool) -> Run {
    cli_with(dir, turns, marked, &[])
}

fn cli_with(dir: &Path, turns: &[T], marked: bool, extra: &[&str]) -> Run {
    let (private, out) = (dir.join("private"), dir.join("out"));
    std::fs::create_dir_all(&private).unwrap();
    if marked {
        std::fs::write(private.join(hygiene::PRIVATE_MARKER), "").unwrap();
    }
    std::fs::write(dir.join("corpus.jsonl"), corpus(turns, &[])).unwrap();
    std::fs::write(dir.join("map.json"), serde_json::to_vec(&map()).unwrap()).unwrap();
    let mut args: Vec<std::ffi::OsString> = vec!["session".into(), "weights".into(), dir.join("corpus.jsonl").into()];
    for (n, r) in receipts().iter().enumerate() {
        let path = dir.join(format!("receipt-{n}.json"));
        std::fs::write(&path, serde_json::to_vec(r).unwrap()).unwrap();
        args.extend(["--baseline-receipt".into(), path.into()]);
    }
    args.extend(["--blend".into(), "pooled".into(), "--baseline-serving".into(), BASE.into()]);
    args.extend(["--map".into(), dir.join("map.json").into(), "--private-dir".into(), private.clone().into()]);
    args.extend(["--out".into(), out.clone().into()]);
    args.extend(extra.iter().map(Into::into));
    let o = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(&args).output().unwrap();
    Run {
        code: o.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&o.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&o.stderr).into_owned(),
        workload: std::fs::read(private.join("workload.json")).ok(),
        weights: std::fs::read(out.join("session-weights.json")).ok(),
    }
}

#[test]
fn workload_json_is_read_by_score() {
    let dir = tempfile::tempdir().unwrap();
    let turns = solo(6, OTHER, |t| t);
    let run = cli(dir.path(), &turns, true);
    assert_eq!(run.code, 0, "{}", run.stderr);
    let (profile, bytes, _) = Profile::read(&dir.path().join("private").join("workload.json")).unwrap();
    assert_eq!(bytes, run.workload.unwrap());
    assert_eq!(profile, derive(&turns, &[]).workload);
    assert_eq!(profile.name, "synthetic sessions");
    assert!(run.stdout.contains("prefill share of the weight: 0.05\n"), "{}", run.stdout);
}

#[test]
fn workload_json_is_unfloored_and_refused_outside_a_marked_directory() {
    let dir = tempfile::tempdir().unwrap();
    let one = [t(0, OTHER, 0.0, 5.0)];
    let run = cli(dir.path(), &one, false);
    assert_eq!(run.code, 2, "{}", run.stderr);
    assert!(run.stderr.contains(".sonde-private") && run.workload.is_none() && run.weights.is_none());
    let run = cli(dir.path(), &one, true);
    assert_eq!(run.code, 0, "{}", run.stderr);
    // One turn: workload.json keeps its cells; the shareable file folds them away under the floor.
    let workload: Value = serde_json::from_slice(&run.workload.unwrap()).unwrap();
    assert_eq!(workload["weights"], json!({"decode@c1": 3420.0, "prefill/cold/d0-4096/c1": 180.0}));
    let shared: Value = serde_json::from_slice(&run.weights.unwrap()).unwrap();
    for part in ["kinds", "uncovered", "folds"] {
        assert_eq!(shared[part], json!({}), "{part}");
    }
    assert_eq!((shared["turns"].clone(), shared["coverage"]["prefill_share"].clone()), (json!(1), Value::Null));
    assert_eq!(shared["interval_rule"], "causal_shift/v1");
}

#[test]
fn two_runs_are_byte_identical() {
    let turns: Vec<T> = solo(6, OTHER, |t| T { class: [20, 40, 30, 5], ..t })
        .into_iter()
        .chain(solo(6, BASE, |t| T { session: t.session + 6, kind: "trial", ..t }))
        .collect();
    let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let (x, y) = (cli(a.path(), &turns, true), cli(b.path(), &turns, true));
    assert_eq!(x.code, 0, "{}", x.stderr);
    assert_eq!((x.workload, x.weights, x.stdout), (y.workload, y.weights, y.stdout));
}

/// Receipts whose c1, c2, c4 and c8 shapes decode at these per-stream rates; prefill runs at 100 tok/s.
fn rated(rates: &[f64]) -> Vec<Value> {
    let shapes =
        rates.iter().zip([1u32, 2, 4, 8]).map(|(r, c)| shape(&format!("decode@c{c}"), c, 100, "prose", *r, None));
    vec![measure_receipt(shapes.collect()), ramp_receipt(&[(1024, 100.0), (4096, 100.0)])]
}

/// `n` sessions of `k` turns on one key, staggered by `gap` seconds: a regular load.
fn staggered(n: usize, k: usize, gap: f64) -> Vec<T> {
    let at = |s: usize, j: usize| gap * s as f64 + 30.0 * j as f64 + (s * 7 % 5) as f64;
    (0..n).flat_map(|s| (0..k).map(move |j| t(s, OTHER, at(s, j), at(s, j) + 20.0))).collect()
}

#[test]
fn levels_only_rise_so_every_corpus_settles() {
    // A 10 % slower stream at c2 lowers X's own overlap share below the c2 edge: levels used to cycle c1, c2, c1.
    let x = t(0, OTHER, 0.0, 5.0);
    for y in [
        T { input: 1050, class: [0; 4], ..t(1, OTHER, 0.0, 5.0) },
        T { input: 1000, class: [0, 2, 0, 0], ..t(1, OTHER, 0.0, 5.0) },
    ] {
        let d = derive_with(&[x.clone(), y], &[], &map(), &rated(&[5.0, 4.5, 4.0]), "pooled").unwrap();
        assert_eq!(d.levels, vec![Some(2), Some(2)]);
        // X's own interval alone would give c1, and at c1 it gives c2: no level is self-consistent, so X is held at
        // c2 and counted. Its seconds are one turn's: withheld.
        let held = json!({"turns": 1, "seconds": null, "weight_share": null,
            "withheld": {"seconds": "under_floor", "weight_share": "under_floor"}});
        assert_eq!(shared(&d)["held_above_overlap"], held);
        assert_eq!(shared(&d)["level_rule"], json!("monotone_ascent_restart/v1"));
    }
    // A regular 12-turn load on a wide map, and 100 turns crossing the top edge of the default map.
    let mut wide = map();
    (wide["concurrency_edges"], wide["concurrency_levels"]) =
        (json!([1.0, 1.5, 2.5, 4.5, 1000.0]), json!([1, 2, 4, 8]));
    assert!(derive_with(&staggered(3, 4, 10.0), &[], &wide, &rated(&[5.0, 4.5, 4.0, 3.5]), "pooled").is_ok());
    assert!(derive_with(&staggered(10, 10, 12.0), &[], &map(), &rated(&[5.0, 4.5, 4.0]), "pooled").is_ok());
    // A cascade that raises one turn per round, 40 rounds deep: A_k overlaps B_k only once every earlier A is at c2.
    let k = 40;
    let mut turns: Vec<T> = (1..=k).map(|j| t(0, OTHER, 1000.0 * j as f64, 1000.0 * j as f64 + 20.0)).collect();
    for j in 1..=k {
        let b = 1000.0 * j as f64 + 19.0 * (j as f64 - 1.0) - 2.0;
        turns.push(T { input: 2400, class: [0; 4], ..t(j, OTHER, b, b + 5.0) });
    }
    let d = derive_with(&turns, &[], &map(), &rated(&[5.0, 2.5, 1.0]), "pooled").unwrap();
    assert!(d.levels[..k].iter().all(|l| *l == Some(2)), "{:?}", d.levels);
}

#[test]
fn a_parent_waits_for_every_sub_agent() {
    // Two sub-agents run in parallel; X ends last in the recording but Y runs far longer on the baseline.
    let turns = [
        t(0, OTHER, 0.0, 1.0),
        T { class: [0, 10, 0, 0], ..t(1, OTHER, 1.5, 10.0) },
        t(2, OTHER, 1.5, 9.9),
        t(0, OTHER, 11.0, 12.0),
    ];
    let d = derive(&turns, &[(1, "parent", 0), (2, "parent", 0)]);
    // The parent's next turn starts at Y's shifted end plus its recorded 1.1 s gap.
    let want = [(0.0, 20.0), (20.5, 23.5), (20.5, 40.5), (41.6, 61.6)];
    assert_eq!(intervals(&d), want.map(Some).to_vec());
    assert_eq!(d.busy_s["personal"], 60.0);
}

#[test]
fn a_turn_without_an_end_still_orders_the_turn_that_extends_it() {
    // t1 extends t0, so t0 was answered before t1 was sent; its recorded end is unknown, so the gap counts as 0.
    let t0 = T { at: (0.0, None, None), ..t(0, OTHER, 0.0, 0.0) };
    let d = derive(&[t0, t(0, OTHER, 6.0, 11.0)], &[]);
    assert_eq!(intervals(&d), vec![Some((0.0, 20.0)), Some((20.0, 40.0))]);
    assert_eq!((d.busy_s["personal"], d.levels.clone()), (40.0, vec![Some(1), Some(1)]));
}

#[test]
fn busy_time_sums_each_pools_union() {
    // Concurrency is counted per pool, so busy time is too: parallel unknown sessions are parallel servers.
    let total = |turns: &[T]| {
        let d = derive(turns, &[]);
        (d.levels.clone(), d.busy_s["personal"], d.workload.total_weight())
    };
    let pair = |a, b| [t(0, a, 0.0, 20.0), t(1, b, 0.0, 20.0)];
    assert_eq!(total(&pair("unknown", "unknown")), (vec![Some(1); 2], 40.0, 3600.0));
    assert_eq!(total(&pair(OTHER, "eng-c")), (vec![Some(1); 2], 40.0, 3600.0));
    assert_eq!(total(&pair(OTHER, OTHER)), (vec![Some(2); 2], 20.0, 7200.0));
    let eight: Vec<T> = (0..8).map(|s| t(s, "unknown", 0.0, 20.0)).collect();
    assert_eq!(total(&eight), (vec![Some(1); 8], 160.0, 3600.0));
    assert_eq!(shared(&derive(&eight, &[]))["busy_rule"], json!("sum_of_pool_unions/v1"));
}

#[test]
fn measured_time_outside_every_bucket_is_reported_not_busy() {
    let g0 = T { at: (0.0, Some(1.0), Some(10.0)), ..t(0, BASE, 0.0, 10.0) };
    let out = |s: usize| T {
        input: 70000,
        at: (100.0 * s as f64, Some(100.0 * s as f64 + 1.0), Some(100.0 * s as f64 + 40.0)),
        ..t(s, BASE, 0.0, 0.0)
    };
    let d = derive(&[g0.clone(), out(1)], &[]);
    // Measured or modeled, a turn with no cell is out of busy time: the kind's hour is the covered turn's alone.
    assert_eq!((d.busy_s["personal"], d.workload.total_weight()), (10.0, 3600.0));
    assert_eq!((d.labels[1], intervals(&d)[1]), (Label::Uncovered("depth_outside_buckets"), None));
    // Its recorded seconds are known, and reported with the reason.
    let d = derive(&[vec![g0], (1..6).map(out).collect()].concat(), &[]);
    let rows = &shared(&d)["uncovered"];
    assert_eq!(rows["depth_outside_buckets/decode"]["seconds"], json!(195.0));
    assert_eq!(rows["depth_outside_buckets/prefill"]["seconds"], json!(5.0));
    assert_eq!(rows["depth_outside_buckets/decode"].get("withheld"), None);
}

#[test]
fn no_number_in_the_weights_file_differences_a_turn_out_of_the_summary() {
    // One measured turn (under the floor, withheld) and six uncovered ones of the same kind.
    let mut turns =
        vec![T { at: (0.0, Some(0.5), Some(5.0)), input: 123, class: [0, 37, 0, 0], ..t(0, BASE, 0.0, 5.0) }];
    turns.extend((1..7).map(|s| T {
        input: 70000,
        class: [0, 50, 0, 0],
        ..t(s, OTHER, 100.0 * s as f64, 100.0 * s as f64 + 5.0)
    }));
    let dir = tempfile::tempdir().unwrap();
    let run = cli(dir.path(), &turns, true);
    assert_eq!(run.code, 0, "{}", run.stderr);
    let check = Command::new(env!("CARGO_BIN_EXE_sonde-llm"))
        .args([
            "session".as_ref(),
            "check".as_ref(),
            dir.path().join("corpus.jsonl").as_os_str(),
            "--json-out".as_ref(),
        ])
        .arg(dir.path().join("summary.json"))
        .output()
        .unwrap();
    assert!(check.status.success());
    let summary: Value = serde_json::from_slice(&std::fs::read(dir.path().join("summary.json")).unwrap()).unwrap();
    let kind = &summary["by_kind"]["personal"];
    let (input, output) = (kind["input_tokens"].as_f64().unwrap(), kind["output_tokens"].as_f64().unwrap());
    let found = numbers(&serde_json::from_slice(&run.weights.unwrap()).unwrap());
    assert!(!found.iter().any(|n| input - n == 123.0 || output - n == 37.0), "{found:?}");
}

#[test]
fn rung_assumptions_follow_the_cached_token_evidence() {
    // A cold-fallback ramp: no rung read its prefix from cache, whatever its position.
    let receipts = vec![receipts()[0].clone(), ramp(&[(1024, 100.0), (4096, 100.0)], false)];
    let turns: Vec<T> = (0..5)
        .flat_map(|s| {
            let at = 100.0 * s as f64;
            [
                T { input: 2000, ..t(s, OTHER, at, at + 5.0) },
                T { input: 2100, cached: 2000, ..t(s, OTHER, at + 30.0, at + 35.0) },
            ]
        })
        .collect();
    let d = derive_with(&turns, &[], &map(), &receipts, "pooled").unwrap();
    let rows = cells(&d);
    assert_eq!(rows["modeled_seconds/prefill/cold/d0-4096/c1"]["assumptions"], json!({}));
    assert_eq!(rows["modeled_seconds/prefill/append/d0-4096/c1"]["assumptions"], json!({"cold_rate_for_append": 5}));
}

#[test]
fn ties_do_not_depend_on_file_order() {
    // Two sub-agents end at 10 recorded and shifted alike; one carries a 3 s shift. The parent waits for both.
    let h = [
        T { at: (0.0, Some(0.2), Some(0.5)), ..t(0, BASE, 0.0, 0.5) },
        T { class: [0, 40, 0, 0], ..t(1, OTHER, 1.0, 10.0) },
        T { class: [0, 20, 0, 0], ..t(2, OTHER, 1.0, 3.0) },
        T { class: [0, 5, 0, 0], ..t(2, OTHER, 5.0, 10.0) },
        T { at: (12.0, Some(12.5), Some(13.0)), ..t(0, BASE, 12.0, 13.0) },
    ];
    let links = [(1, "parent", 0), (2, "parent", 0)];
    let (a, b) = (derive(&h, &links), derive(&[0, 2, 3, 1, 4].map(|i| h[i].clone()), &links));
    assert_eq!((intervals(&a)[4], intervals(&b)[4]), (Some((15.0, 16.0)), Some((15.0, 16.0))));
    assert_eq!(shared(&a), shared(&b));
}

#[test]
fn a_failed_write_leaves_neither_file() {
    let turns = solo(6, OTHER, |t| t);
    // The shareable file cannot be written: the private one is not written either.
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("out"), "").unwrap();
    let run = cli(dir.path(), &turns, true);
    assert_eq!((run.code, run.workload.is_some(), run.weights.is_some()), (1, false, false), "{}", run.stderr);
    // The private file cannot be written: the shareable one written before it is removed.
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("private").join("workload.json")).unwrap();
    let run = cli(dir.path(), &turns, true);
    assert_eq!((run.code, run.weights.is_some()), (1, false), "{}", run.stderr);
}

/// Every number in a JSON value.
fn numbers(v: &Value) -> Vec<f64> {
    match v {
        Value::Number(n) => vec![n.as_f64().unwrap()],
        Value::Array(a) => a.iter().flat_map(numbers).collect(),
        Value::Object(m) => m.values().flat_map(numbers).collect(),
        _ => vec![],
    }
}

/// A serving key of its own, beside `OTHER`.
const THIRD: &str = "eng-c";

#[test]
fn a_restart_releases_levels_the_ascent_held() {
    // A1 and C1 overlap on one key; A2 extends A1 on a second key, where B1 waits. At c1 rates A2 lands on B1, so
    // both rise to c2; once A1 runs at c2, A2 moves past B1, and nothing overlaps either. The ascent holds them at
    // c2; the restart from their intervals' levels is self-consistent, so weight returns to c1.
    let big = |s, submit: f64| T { class: [0, 1000, 0, 0], ..t(s, OTHER, submit, submit + 5.0) };
    let small = |s, submit: f64| T { key: THIRD, class: [0, 100, 0, 0], ..t(s, OTHER, submit, submit + 1.0) };
    let turns = [big(0, 0.0), big(2, 0.0), small(0, 6.0), small(1, 22.0)];
    let d = derive_with(&turns, &[], &map(), &rated(&[50.0, 40.0]), "pooled").unwrap();
    assert_eq!(d.levels, vec![Some(2), Some(2), Some(1), Some(1)]);
    let at_c1: f64 = d.workload.weights.iter().filter(|(k, _)| k.ends_with("c1")).map(|(_, w)| w).sum();
    assert_eq!((at_c1.round(), d.workload.total_weight().round()), (675.0, 6525.0));
    assert_eq!(shared(&d)["held_above_overlap"]["turns"], json!(0));
    // Four B turns: at c1 rates the five on the second key overflow the top bucket, and the ascent leaves them all
    // uncovered for good. The restart covers them: A2 alone at c1, the four B turns at c4.
    let mut turns = vec![big(0, 0.0), big(9, 0.0), small(0, 6.0)];
    turns.extend((1..5).map(|s| small(s, 22.0)));
    let d = derive_with(&turns, &[], &map(), &rated(&[50.0, 40.0, 40.0]), "pooled").unwrap();
    assert_eq!(d.levels, [2, 2, 1, 4, 4, 4, 4].map(Some).to_vec());
    assert!(d.labels.iter().all(|l| !matches!(l, Label::Uncovered(_))), "{:?}", d.labels);
}

#[test]
fn history_orders_turns_only_with_evidence_the_recording_lacks() {
    // The same request again, or an extension without the first reply, sent 0.5 s into the first turn: parallel,
    // as the same two turns in two sessions are.
    let first = t(0, OTHER, 0.0, 5.0);
    let control = derive(&[first.clone(), t(1, OTHER, 0.5, 5.5)], &[]);
    assert_eq!((control.levels.clone(), control.busy_s["personal"]), (vec![Some(2); 2], 20.5));
    for msgs in [Msgs::Same, Msgs::NoReply] {
        let d = derive(&[first.clone(), T { msgs, ..t(0, OTHER, 0.5, 5.5) }], &[]);
        assert_eq!((intervals(&d), d.levels.clone()), (intervals(&control), control.levels.clone()));
        assert_eq!(d.workload.total_weight(), control.workload.total_weight());
    }
    // The first reply in its messages: sent after the first turn was answered, whatever the recorded times say.
    let d = derive(&[first, t(0, OTHER, 0.5, 5.5)], &[]);
    assert_eq!(intervals(&d), vec![Some((0.0, 20.0)), Some((20.0, 40.0))]);
    // A recorded end 1 ms after the retry's submit is clock jitter: the retry waited.
    let d = derive(&[t(0, OTHER, 0.0, 5.001), T { msgs: Msgs::Same, ..t(0, OTHER, 5.0, 10.0) }], &[]);
    assert_eq!(intervals(&d), vec![Some((0.0, 20.0)), Some((20.0, 40.0))]);
}

#[test]
fn no_seconds_figure_rests_on_fewer_turns_than_the_floor() {
    // One measured turn: 1.25 s of prefill and 8.5 s of decode. None of its figures may show, nor its sum.
    let lone = T { at: (0.0, Some(1.25), Some(9.75)), ..t(0, BASE, 0.0, 9.75) };
    let deep = |s: usize| T { input: 70000, ..t(s, OTHER, 100.0 * s as f64, 100.0 * s as f64 + 5.0) };
    let later = |s: usize| t(s, OTHER, 1000.0 * s as f64, 1000.0 * s as f64 + 5.0);
    let check = |turns: Vec<T>| {
        let w = shared(&derive(&turns, &[]));
        let found = numbers(&w);
        assert!(![1.25, 8.5, 9.75].iter().any(|x| found.contains(x)), "{w}");
        w
    };
    // With five modeled turns outside the buckets: a row of six turns, one of them with seconds.
    let w = check(
        [vec![T { input: 70000, ..lone.clone() }], (1..6).map(deep).collect(), (6..12).map(later).collect()].concat(),
    );
    let row = json!({"turns": 6, "lineage_groups": 6, "seconds": null, "withheld": {"seconds": "under_floor"}});
    assert_eq!(
        (&w["uncovered"]["depth_outside_buckets/prefill"], &w["uncovered"]["depth_outside_buckets/decode"]),
        (&row, &row)
    );
    // The one covered turn of a kind of seven: no busy time, no prefill share.
    let w = check([vec![lone.clone()], (1..7).map(deep).collect()].concat());
    assert_eq!((&w["kinds"], &w["coverage"]["withheld"]), (&json!({}), &json!({"prefill_share": "under_floor"})));
    // Beside twenty modeled turns, busy time less the modeled rows would be its seconds: its cells fold in with
    // modeled ones. Its prefill would be the prefill share less the written prefill rows: that share is withheld.
    let w = check([vec![lone], (1..21).map(later).collect()].concat());
    let kind = &w["kinds"]["personal"];
    let rows = kind["cells"].as_object().unwrap();
    let modeled: f64 = rows
        .iter()
        .filter(|(k, _)| k.starts_with("modeled_seconds/"))
        .map(|(_, r)| r["seconds"].as_f64().unwrap())
        .sum();
    assert!((kind["busy_s"].as_f64().unwrap() - modeled - 9.75).abs() > 1.0, "{kind}");
    assert_eq!((rows["other"]["turns"].clone(), w["coverage"]["prefill_share"].clone()), (json!(21), Value::Null));
}

#[test]
fn cell_rows_never_mix_kinds_so_no_weight_splits_their_seconds() {
    // Two kinds on the same cells, blended by shares: a row mixing them would weigh each kind's seconds at its own
    // 3600 x share / busy time, and its weight and seconds together would split it by kind.
    let turns: Vec<T> = solo(6, OTHER, |t| t)
        .into_iter()
        .chain(solo(6, OTHER, |t| T { session: t.session + 6, kind: "trial", ..t }))
        .collect();
    let d = derive_with(&turns, &[], &map(), &receipts(), "personal=0.7,trial=0.3").unwrap();
    let kinds = shared(&d)["kinds"].clone();
    for kind in ["personal", "trial"] {
        let k = &kinds[kind];
        let ratio = 3600.0 * k["share"].as_f64().unwrap() / k["busy_s"].as_f64().unwrap();
        for (cell, row) in k["cells"].as_object().unwrap() {
            let (seconds, weight) = (row["seconds"].as_f64().unwrap(), row["weight"].as_f64().unwrap());
            assert!((weight - seconds * ratio).abs() < 1e-3, "{kind} {cell}: {row}");
        }
    }
}

#[test]
fn a_rerun_never_leaves_a_stale_private_file() {
    let dir = tempfile::tempdir().unwrap();
    let first = cli(dir.path(), &solo(6, OTHER, |t| t), true);
    assert_eq!(first.code, 0, "{}", first.stderr);
    // The earlier workload.json is read-only: the next run replaces it all the same, with its companion.
    let private = dir.path().join("private").join("workload.json");
    let mut perm = std::fs::metadata(&private).unwrap().permissions();
    perm.set_readonly(true);
    std::fs::set_permissions(&private, perm).unwrap();
    let second = cli(dir.path(), &solo(6, OTHER, |t| T { input: 300, ..t }), true);
    assert_eq!(second.code, 0, "{}", second.stderr);
    assert!(second.workload != first.workload && second.weights != first.weights);
    // A run that cannot write the shareable file leaves neither file, not the earlier private one.
    let shared = dir.path().join("out").join("session-weights.json");
    std::fs::remove_file(&shared).unwrap();
    std::fs::create_dir(&shared).unwrap();
    let third = cli(dir.path(), &solo(6, OTHER, |t| t), true);
    assert_eq!((third.code, third.workload.is_some()), (1, false), "{}", third.stderr);
}

#[test]
fn strata_hold_decode_seconds_and_every_turn_with_known_seconds() {
    // Two modeled turns of 1 s prefill and 19 s decode, on [0,20] and [21,41]; past the depth edges, a measured turn
    // of 10 s decode on [100,110] (uncovered, its seconds known) and a modeled one (uncovered, no seconds).
    let deep = |t: T| T { input: 70_000, ..t };
    let turns =
        [t(0, OTHER, 0.0, 5.0), t(0, OTHER, 6.0, 11.0), deep(t(1, BASE, 100.0, 110.0)), deep(t(2, OTHER, 9.0, 9.5))];
    let s = serde_json::to_value(derive(&turns, &[]).strata).unwrap();
    assert_eq!(s["strata"], json!({"d0-4096/c1": {"measured_s": 0.0, "modeled_s": 38.0}}));
    assert_eq!(s["uncovered"], json!({"depth_outside_buckets": {"turns": 2, "timed_turns": 1, "decode_s": 10.0}}));
    // Busy: 40 s on one pool and the measured uncovered turn's 10 s on its own; the span runs from 0 to 110.
    let den = json!({"request_s": 50.0, "decode_s": 48.0, "busy_s": 50.0, "clock_span_s": 110.0});
    assert_eq!((&s["denominators"], &s["source"]), (&den, &json!("session_weights")));
}

#[test]
fn strata_are_written_on_request_bound_to_the_corpus_and_read_by_session_coverage() {
    use sonde_llm::bench::score::sha256_bytes;
    let dir = tempfile::tempdir().unwrap();
    let turns = solo(6, OTHER, |t| t);
    let path = dir.path().join("private").join("workload-strata.json");
    let run = cli_with(dir.path(), &turns, true, &["--strata"]);
    assert_eq!(run.code, 0, "{}", run.stderr);
    let strata: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(strata["workload_sha256"], sha256_bytes(corpus(&turns, &[]).as_bytes()));
    assert_eq!(strata["map_sha256"], sha256_bytes(&serde_json::to_vec(&map()).unwrap()));
    // One class over the b=1 rows, on a log sampled on this corpus: its 6 × 19 modeled seconds save a tenth.
    let receipt = json!({"measured": format!("sha256:{}", "e".repeat(64))});
    let coverage = json!({"schema": "sonde-llm/engine-coverage/v1", "map_sha256": strata["map_sha256"],
        "baseline": {"image_digest": digest()}, "min_samples": 1, "attrs": ["b"],
        "samples": {"x": {"provenance": "log", "observed_on": strata["workload_sha256"],
            "rows": [{"attrs": {"b": 1}, "steps": 10}]}},
        "strata": {"d0-4096/c1": {"samples": ["x"], "step_ms": [{"attrs": {"b": 1}, "ms": 10, "basis": receipt}]}}});
    let patches = json!({"schema": "sonde-llm/coverage-patches/v1", "baseline": {"image_digest": digest()},
        "patches": ["p"], "attr": "b", "unchanged": [], "classes": [{"id": "all", "requires": ["p"], "values": [1],
            "savings": [{"stratum": "d0-4096/c1", "value": 1, "ms": 1, "basis": receipt}]}]});
    for (name, v) in [("coverage.json", &coverage), ("patches.json", &patches)] {
        std::fs::write(dir.path().join(name), serde_json::to_vec(v).unwrap()).unwrap();
    }
    let private = dir.path().join("private");
    let args = ["--strata", "--coverage", "--patches", "--private-dir"];
    let paths = [path.clone(), dir.path().join("coverage.json"), dir.path().join("patches.json"), private.clone()];
    let mut command = Command::new(env!("CARGO_BIN_EXE_sonde-llm"));
    command.args(["session", "coverage"]);
    for (a, p) in args.iter().zip(&paths) {
        command.arg(a).arg(p);
    }
    let o = command.output().unwrap();
    assert_eq!(o.status.code(), Some(1), "{}", String::from_utf8_lossy(&o.stderr));
    let report: Value = serde_json::from_slice(&std::fs::read(private.join("coverage-report.json")).unwrap()).unwrap();
    assert_eq!(report["status"], "modeled");
    assert_eq!(report["savings"]["total"]["modeled"]["saved_s"], 11.4);
    assert_eq!(report["labels"]["stratum_seconds_modeled"]["decode_s"], 114.0);
    // A run without --strata removes the earlier file, so none outlives its workload.json.
    assert_eq!(cli(dir.path(), &turns, true).code, 0);
    assert!(!path.exists());
}
