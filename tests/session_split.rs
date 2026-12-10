//! `session split`, `session export` and `session kl-coverage` on the synthetic session fixture: lineage groups stay
//! whole on one side, text on both sides is refused, each export file draws from one side, reserved request keys are
//! stripped and counted, every export keys its IDs afresh, and the KL coverage is floored.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Value, json};
use sonde_llm::hygiene;
use sonde_llm::kl::sampled::{RESERVED, SampledCorpus, prompt_sha256};
use sonde_llm::session::split::{self, IdMap, Side, Split};
use sonde_llm::session::{self, Corpus};

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/session/corpus.jsonl");

fn lines() -> Vec<Value> {
    std::fs::read_to_string(FIXTURE).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

fn join(lines: &[Value]) -> String {
    lines.iter().map(|l| serde_json::to_string(l).unwrap() + "\n").collect()
}

fn corpus(text: &str) -> Corpus {
    session::read_corpus(text, &[]).unwrap()
}

fn restamp(l: &mut Value) {
    l["corpus_request_sha256"] = json!(session::request_sha256(l));
}

/// The side of every session in `s`.
fn side_of(s: &Split, session: &str) -> Side {
    s.groups.iter().find(|g| g.sessions.iter().any(|x| x == session)).unwrap().side
}

/// The binary on `args`: (exit code, stdout + stderr).
fn sonde<S: AsRef<OsStr>>(args: impl IntoIterator<Item = S>) -> (i32, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(args).output().unwrap();
    let all = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    (o.status.code().unwrap_or(-1), all)
}

/// A fresh directory with the corpus `text` and a marked `private` directory in it.
fn workspace(text: &str) -> (tempfile::TempDir, PathBuf, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let (corpus, private) = (dir.path().join("corpus.jsonl"), dir.path().join("private"));
    std::fs::write(&corpus, text).unwrap();
    std::fs::create_dir(&private).unwrap();
    std::fs::write(private.join(hygiene::PRIVATE_MARKER), "").unwrap();
    (dir, corpus, private)
}

fn split_cli(corpus: &Path, private: &Path, seed: &str) -> (i32, String) {
    sonde(
        [OsStr::new("session"), "split".as_ref(), corpus.as_os_str(), "--seed".as_ref(), seed.as_ref()]
            .into_iter()
            .chain(["--holdout".as_ref(), "0.3".as_ref(), "--private-dir".as_ref(), private.as_os_str()]),
    )
}

fn export_cli(corpus: &Path, private: &Path, split: &Path, per_class: &str) -> (i32, String) {
    let args: [&OsStr; 11] = [
        "session".as_ref(),
        "export".as_ref(),
        corpus.as_os_str(),
        "--split".as_ref(),
        split.as_os_str(),
        "--per-class".as_ref(),
        per_class.as_ref(),
        "--seed".as_ref(),
        "e1".as_ref(),
        "--private-dir".as_ref(),
        private.as_os_str(),
    ];
    sonde(args)
}

fn read_json(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

/// What one export wrote: the manifest's entries, the calibration lines and the id map.
fn exported(private: &Path) -> (Value, Vec<Value>, IdMap) {
    let calibration = std::fs::read_to_string(private.join("calibration.jsonl")).unwrap();
    (
        read_json(&private.join("kl-prompts.json")),
        calibration.lines().map(|l| serde_json::from_str(l).unwrap()).collect(),
        serde_json::from_value(read_json(&private.join("id-map.json"))).unwrap(),
    )
}

#[test]
fn lineage_groups_never_straddle_the_split() {
    let c = corpus(&join(&lines()));
    let mut assignments = BTreeSet::new();
    for seed in 0..20 {
        let s = split::split(&c, "sha256:x", &format!("s{seed}"), 0.3, None).unwrap();
        // Every session in exactly one group; every lineage link on one side.
        let named: Vec<&String> = s.groups.iter().flat_map(|g| &g.sessions).collect();
        assert_eq!(named.len(), named.iter().collect::<BTreeSet<_>>().len());
        assert_eq!(named.len(), 8);
        for t in &c.turns {
            for link in &t.lineage {
                assert_eq!(side_of(&s, &t.session_id), side_of(&s, &link.session_id), "seed {seed}");
            }
        }
        // Each kind holds three groups: round(0.3 × 3) = 1 held out.
        for kind in ["personal", "trial"] {
            let held = s.groups.iter().filter(|g| g.stratum == kind && g.side == Side::Evaluation).count();
            assert_eq!(held, 1, "seed {seed}");
        }
        assert_eq!(serde_json::to_string(&s).unwrap(), {
            let again = split::split(&c, "sha256:x", &format!("s{seed}"), 0.3, None).unwrap();
            serde_json::to_string(&again).unwrap()
        });
        assignments.insert(s.groups.iter().map(|g| (g.sessions[0].clone(), g.side)).collect::<Vec<_>>());
    }
    assert!(assignments.len() > 3, "the seed orders the groups: {assignments:?}");

    // A kind of one lineage group (sessions 0 to 2) needs to be told its side.
    let one: Vec<Value> =
        lines().into_iter().filter(|l| l["session_id"] != "sid-5" && l["session_id"] != "sid-6").collect();
    let c = corpus(&join(&one));
    assert!(split::split(&c, "sha256:x", "s", 0.3, None).unwrap_err().contains("--single-group"));
    let s = split::split(&c, "sha256:x", "s", 0.3, Some(Side::Evaluation)).unwrap();
    assert_eq!(side_of(&s, "sid-1"), Side::Evaluation);
    assert!(split::split(&c, "sha256:x", "s", 1.0, Some(Side::Evaluation)).is_err());

    // The CLI writes split.json only into a marked directory, and a summary without IDs.
    let (_dir, corpus_path, private) = workspace(&join(&lines()));
    let plain = private.parent().unwrap().join("plain");
    std::fs::create_dir(&plain).unwrap();
    let (code, all) = split_cli(&corpus_path, &plain, "s1");
    assert_eq!(code, 2, "{all}");
    assert!(!plain.join("split.json").exists());
    let summary = private.parent().unwrap().join("summary.json");
    let (code, all) = sonde([
        OsStr::new("session"),
        "split".as_ref(),
        corpus_path.as_os_str(),
        "--seed".as_ref(),
        "s1".as_ref(),
        "--holdout".as_ref(),
        "0.3".as_ref(),
        "--private-dir".as_ref(),
        private.as_os_str(),
        "--json-out".as_ref(),
        summary.as_os_str(),
    ]);
    assert_eq!(code, 0, "{all}");
    let text = std::fs::read_to_string(&summary).unwrap();
    assert!(!text.contains("sid-") && !all.contains("sid-") && text.contains("\"evaluation\""), "{text}");
    // Four groups on the calibration side pass the floor as a whole; the evaluation side's two do not.
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["sides"]["calibration"]["totals"]["lineage_groups"], 4, "{v}");
    assert_eq!((&v["sides"]["evaluation"]["totals"], &v["sides"]["evaluation"]["by_kind"]), (&Value::Null, &json!({})));
    let written: Split = serde_json::from_value(read_json(&private.join("split.json"))).unwrap();
    assert_eq!(written.groups.len(), 6);
}

#[test]
fn a_request_hash_on_both_sides_is_refused() {
    // A copy of a turn in a session of its own: one request hash in two lineage groups of one kind.
    let mut l = lines();
    let mut copy = l.iter().find(|x| x["session_id"] == "sid-5").unwrap().clone();
    copy["session_id"] = json!("sid-copy");
    l.push(copy);
    let c = corpus(&join(&l));
    let (mut refused, mut kept) = (0, 0);
    for seed in 0..40 {
        match split::split(&c, "sha256:x", &format!("s{seed}"), 0.5, None) {
            Ok(s) => {
                assert_eq!(side_of(&s, "sid-5"), side_of(&s, "sid-copy"));
                kept += 1;
            }
            Err(e) => {
                assert!(e.contains("1 request hashes") && e.contains("on both sides"), "{e}");
                refused += 1;
            }
        }
    }
    assert!(refused > 0 && kept > 0, "{refused} refused, {kept} kept");

    // A long non-system message in two sessions with their own requests: refused on both sides. One system prompt in
    // every session but the last is shared by design, and counted.
    let long = "kestrel ".repeat(40);
    let mut l = lines();
    for x in &mut l {
        if x["session_id"] != "sid-7" {
            x["messages"][0]["content"] = json!("one system prompt");
        }
        if x["session_id"] == "sid-6" || x["session_id"] == "sid-7" {
            x["messages"][1]["content"] = json!(long);
        }
        restamp(x);
    }
    let c = corpus(&join(&l));
    let (mut refused, mut kept) = (0, 0);
    for seed in 0..40 {
        match split::split(&c, "sha256:x", &format!("s{seed}"), 0.5, None) {
            Ok(s) => {
                assert_eq!(side_of(&s, "sid-6"), side_of(&s, "sid-7"));
                assert_eq!(s.shared_by_both_sides.system_messages, 1);
                kept += 1;
            }
            Err(e) => {
                assert!(e.contains("0 request hashes and 1 non-system messages of 64+"), "{e}");
                refused += 1;
            }
        }
    }
    assert!(refused > 0 && kept > 0, "{refused} refused, {kept} kept");
    // The CLI exits 2 and writes nothing.
    let seed = (0..40).find(|s| split::split(&c, "sha256:x", &format!("s{s}"), 0.3, None).is_err()).unwrap();
    let (_dir, corpus_path, private) = workspace(&join(&l));
    let (code, all) = split_cli(&corpus_path, &private, &format!("s{seed}"));
    assert_eq!(code, 2, "{all}");
    assert!(!private.join("split.json").exists() && !all.contains("kestrel"), "{all}");

    // One long tool output read in two sessions, under each session's own call ID: the IDs are no text, so the
    // output is shared text all the same.
    let mut l = lines();
    for x in l.iter_mut().filter(|x| x["session_id"] == "sid-5" || x["session_id"] == "sid-6") {
        let call = format!("call_{}", x["session_id"].as_str().unwrap());
        let read = json!({"role": "assistant", "content": "", "tool_calls": [{"id": call, "type": "function",
            "function": {"name": "tool_0", "arguments": "{\"q\":\"notes\"}"}}]});
        let messages = x["messages"].as_array_mut().unwrap();
        let at = messages.len() - 1;
        messages.splice(at..at, [read, json!({"role": "tool", "tool_call_id": call, "content": long})]);
        restamp(x);
    }
    let c = corpus(&join(&l));
    let (mut refused, mut kept) = (0, 0);
    for seed in 0..40 {
        match split::split(&c, "sha256:x", &format!("s{seed}"), 0.5, None) {
            Ok(s) => {
                assert_eq!(side_of(&s, "sid-5"), side_of(&s, "sid-6"), "seed {seed}");
                kept += 1;
            }
            Err(e) => {
                assert!(e.contains("non-system messages of 64+"), "{e}");
                refused += 1;
            }
        }
    }
    assert!(refused > 0 && kept > 0, "{refused} refused, {kept} kept");
}

#[test]
fn export_draws_each_file_from_one_side_only() {
    let text = join(&lines());
    let (_dir, corpus_path, private) = workspace(&text);
    assert_eq!(split_cli(&corpus_path, &private, "s1").0, 0);
    let split_path = private.join("split.json");
    let s: Split = serde_json::from_value(read_json(&split_path)).unwrap();
    let (code, all) = export_cli(&corpus_path, &private, &split_path, "2");
    assert_eq!(code, 0, "{all}");
    let (prompts, calibration, map) = exported(&private);
    assert_eq!(
        (prompts["text_tier"].as_str(), prompts["category_source"].as_str()),
        (Some("synthetic"), Some("recorded_class"))
    );
    let c = corpus(&text);
    let entry = |id: &str| map.entries.iter().find(|e| e.id == id).unwrap();
    let turn =
        |session: &str, index: u64| c.turns.iter().find(|t| t.session_id == session && t.turn_index == index).unwrap();
    let kl: Vec<&Value> = prompts["prompts"].as_array().unwrap().iter().collect();
    assert!(!kl.is_empty() && !calibration.is_empty());
    for e in &kl {
        let m = entry(e["id"].as_str().unwrap());
        assert_eq!((m.side, side_of(&s, &m.session_id)), (Side::Evaluation, Side::Evaluation));
        assert_eq!(e["messages"], json!(turn(&m.session_id, m.turn_index).messages));
        assert_eq!(e["category"].as_str(), Some(m.recorded_class.as_str()));
    }
    for line in &calibration {
        let m = entry(line["id"].as_str().unwrap());
        assert_eq!((m.side, side_of(&s, &m.session_id)), (Side::Calibration, Side::Calibration));
        assert_eq!(line["text_tier"], "synthetic");
    }
    // At most two per side and category; the tool turn is `tool-syntax`, with its tools.
    let mut per: std::collections::BTreeMap<(Side, &str), usize> = Default::default();
    for m in &map.entries {
        *per.entry((m.side, m.recorded_class.as_str())).or_default() += 1;
    }
    assert!(per.values().all(|n| *n <= 2), "{per:?}");
    let tool = map.entries.iter().find(|m| m.session_id == "sid-0" && m.turn_index == 1);
    assert!(tool.is_none_or(|m| m.recorded_class == "tool-syntax"));
    // The image turn and the usage-less turn are left out, and counted.
    assert_eq!(map.excluded, [("images".to_string(), 1), ("no_class".to_string(), 1)].into());
    assert!(all.contains("left out: images 1, no_class 1"), "{all}");
    // A split edited after the fact, a session moved away from its lineage group: refused, nothing written.
    let mut moved = read_json(&split_path);
    let groups = moved["groups"].as_array_mut().unwrap();
    let from = groups.iter().position(|g| g["sessions"].as_array().unwrap().len() > 1).unwrap();
    let session = groups[from]["sessions"].as_array_mut().unwrap().pop().unwrap();
    let side = groups[from]["side"].clone();
    let to = groups.iter().position(|g| g["side"] != side).unwrap();
    groups[to]["sessions"].as_array_mut().unwrap().push(session);
    let edited = private.parent().unwrap().join("edited.json");
    std::fs::write(&edited, moved.to_string()).unwrap();
    let fresh = private.parent().unwrap().join("fresh");
    std::fs::create_dir(&fresh).unwrap();
    std::fs::write(fresh.join(hygiene::PRIVATE_MARKER), "").unwrap();
    let (code, all) = export_cli(&corpus_path, &fresh, &edited, "2");
    assert_eq!(code, 2, "{all}");
    assert!(all.contains("not the split") && std::fs::read_dir(&fresh).unwrap().count() == 1, "{all}");
    // A split of another corpus, or an unmarked private directory: refused, nothing written.
    let mut other = lines();
    other[0]["recorded"]["streamed_copies_dropped"] = json!(3);
    std::fs::write(&corpus_path, join(&other)).unwrap();
    let (code, all) = export_cli(&corpus_path, &private, &split_path, "2");
    assert_eq!(code, 2, "{all}");
    assert!(all.contains("another corpus"), "{all}");
    std::fs::write(&corpus_path, &text).unwrap();
    let plain = private.parent().unwrap().join("plain");
    std::fs::create_dir(&plain).unwrap();
    assert_eq!(export_cli(&corpus_path, &plain, &split_path, "2").0, 2);
    assert_eq!(std::fs::read_dir(&plain).unwrap().count(), 0);
}

#[test]
fn export_strips_reserved_keys() {
    let mut l = lines();
    for x in &mut l {
        for (k, v) in
            [("seed", json!(7)), ("n", json!(1)), ("stream", json!(true)), ("max_completion_tokens", json!(9))]
        {
            x["request"][k] = v;
        }
        restamp(x);
    }
    let (_dir, corpus_path, private) = workspace(&join(&l));
    assert_eq!(split_cli(&corpus_path, &private, "s1").0, 0);
    let (code, all) = export_cli(&corpus_path, &private, &private.join("split.json"), "3");
    assert_eq!(code, 0, "{all}");
    let (prompts, _, map) = exported(&private);
    let kl = prompts["prompts"].as_array().unwrap();
    for e in kl {
        let extra = e["extra_body"].as_object().unwrap();
        assert!(extra.keys().all(|k| !RESERVED.contains(&k.as_str())), "{extra:?}");
        assert_eq!(extra["temperature"], 0.5);
    }
    // Every reserved key of every KL entry, counted by name: the five the fixture's requests set.
    let n = kl.len() as u64;
    let want: std::collections::BTreeMap<String, u64> =
        ["max_completion_tokens", "max_tokens", "n", "seed", "stream"].map(|k| (k.to_string(), n)).into();
    assert_eq!(map.stripped, want);
    assert!(all.contains(&format!("stripped from extra_body: max_completion_tokens {n}, max_tokens {n}, n {n}")));
    // `kl sample` reads the manifest, with its tier.
    let (tier, entries) = sonde_llm::kl::sampled::load_prompts(&private.join("kl-prompts.json")).unwrap();
    assert_eq!((tier, entries.len()), (Some(session::Tier::Synthetic), kl.len()));
}

#[test]
fn one_request_is_exported_once_per_side() {
    // A later turn of the same session that resends a turn's request and was recorded as another class: one request
    // hash under two classes on one side.
    let mut l = lines();
    let mut copy = l.iter().find(|x| x["session_id"] == "sid-3" && x["turn_index"] == 0).unwrap().clone();
    copy["turn_index"] = json!(7);
    copy["recorded"]["class_tokens"] = json!({"thinking": 0, "prose": 0, "code": 40, "tool": 0});
    l.push(copy);
    let (_dir, corpus_path, private) = workspace(&join(&l));
    assert_eq!(split_cli(&corpus_path, &private, "s1").0, 0);
    let (code, all) = export_cli(&corpus_path, &private, &private.join("split.json"), "9");
    assert_eq!(code, 0, "{all}");
    let (prompts, calibration, map) = exported(&private);
    let mut texts: Vec<String> =
        prompts["prompts"].as_array().unwrap().iter().map(|e| e["messages"].to_string()).collect();
    texts.extend(calibration.iter().map(|e| e["messages"].to_string()));
    let distinct = texts.iter().collect::<BTreeSet<_>>().len();
    assert_eq!((distinct, texts.len()), (map.entries.len(), map.entries.len()), "{texts:?}");
    let has = |turn: u64| map.entries.iter().any(|e| e.session_id == "sid-3" && e.turn_index == turn);
    assert!(has(0) != has(7), "{:?}", map.entries);
}

#[test]
fn two_exports_share_no_id() {
    let (_dir, corpus_path, private) = workspace(&join(&lines()));
    assert_eq!(split_cli(&corpus_path, &private, "s1").0, 0);
    let split_path = private.join("split.json");
    let second = private.parent().unwrap().join("second");
    std::fs::create_dir(&second).unwrap();
    std::fs::write(second.join(hygiene::PRIVATE_MARKER), "").unwrap();
    assert_eq!(export_cli(&corpus_path, &private, &split_path, "2").0, 0);
    assert_eq!(export_cli(&corpus_path, &second, &split_path, "2").0, 0);
    let ((_, _, a), (_, _, b)) = (exported(&private), exported(&second));
    let ids = |m: &IdMap| m.entries.iter().map(|e| e.id.clone()).collect::<BTreeSet<_>>();
    let turns = |m: &IdMap| m.entries.iter().map(|e| (e.session_id.clone(), e.turn_index)).collect::<BTreeSet<_>>();
    assert_eq!(ids(&a).len(), a.entries.len());
    assert!(ids(&a).is_disjoint(&ids(&b)), "{:?} {:?}", ids(&a), ids(&b));
    // The same turns, under other IDs: the selection is the seed's, the keys the salt's.
    assert_eq!(turns(&a), turns(&b));
}

#[test]
fn kl_coverage_is_floored_and_counts_finish_disagreements() {
    let dir = tempfile::tempdir().unwrap();
    let lab = dir.path().join("lab");
    std::fs::create_dir(&lab).unwrap();
    std::fs::write(lab.join(hygiene::PRIVATE_MARKER), "").unwrap();
    // Six prose entries over three groups (one finished on a tool call), five tool-syntax entries over three groups
    // (two did not), two code entries in one group: code is under the floor, and so is `other` until tool-syntax
    // joins it.
    let plan: Vec<(&str, usize, &str)> = (0..6)
        .map(|i| ("prose", i % 3, if i == 0 { "tool_calls" } else { "stop" }))
        .chain((0..5).map(|i| ("tool-syntax", i % 3, if i < 2 { "stop" } else { "tool_calls" })))
        .chain((0..2).map(|_| ("code", 0, "stop")))
        .collect();
    let entries: Vec<Value> = plan
        .iter()
        .enumerate()
        .map(|(i, (class, g, _))| {
            json!({"id": format!("t{i}"), "side": "evaluation", "recorded_class": class, "group": format!("g{g}"),
                "session_id": format!("s{i}"), "turn_index": 0})
        })
        .collect();
    let map = json!({"schema": split::ID_MAP_SCHEMA, "text_tier": "synthetic", "category_source": "recorded_class",
        "stripped": {}, "excluded": {}, "entries": entries});
    let items: Vec<Value> = plan
        .iter()
        .enumerate()
        .map(|(i, (class, _, finish))| {
            json!({"id": format!("t{i}"), "category": class, "messages": [{"role": "user", "content": "x"}],
                "prompt_token_ids": [1, 2], "completion_token_ids": [3, 4], "finish_reason": finish})
        })
        .collect();
    let mut c: SampledCorpus = serde_json::from_value(json!({"schema": "sonde-llm/kl-corpus/v2",
        "created_utc": "2026-01-01T00:00:00Z", "model": "m", "corpus_sha256": "", "items": items,
        "text_tier": "synthetic"}))
    .unwrap();
    for it in &mut c.items {
        it.prompt_sha256 = Some(prompt_sha256(&it.prompt()));
    }
    c.corpus_sha256 = c.expected_sha256();
    let row = |cat: &str, positions: u64, kl: f64, top1: f64| json!({"category": cat, "positions": positions, "mean_kl": kl, "top1_agreement": top1});
    let report = |tier: &str| {
        json!({"schema": "sonde-llm/kl-compare/v1", "need": "N12", "status": "PASS", "reference_model": "m",
            "candidate_model": "m", "corpus_sha256": c.corpus_sha256, "methods": ["prompt_logprobs", "prompt_logprobs"],
            "top_logprobs": 5, "matched_by": "token_id", "positions": 26, "uncovered": 0, "mean_kl": 0.1,
            "p95_kl": 0.2, "max_kl": 0.3, "top1_agreement": 0.9, "top5_agreement": 0.95, "delta_positions": 0,
            "categories": [row("code", 4, 0.4, 0.5), row("prose", 12, 0.1, 1.0), row("tool-syntax", 10, 0.2, 0.8)],
            "worst": [], "thresholds": {}, "text_tier": tier})
    };
    let path = |n: &str| dir.path().join(n);
    std::fs::write(path("map.json"), map.to_string()).unwrap();
    std::fs::write(path("sampled.json"), serde_json::to_string(&c).unwrap()).unwrap();
    std::fs::write(path("report.json"), report("synthetic").to_string()).unwrap();
    let (report_path, sampled_path, map_path) = (path("report.json"), path("sampled.json"), path("map.json"));
    let run = |out: &Path| {
        let args: [&OsStr; 9] = [
            "session".as_ref(),
            "kl-coverage".as_ref(),
            report_path.as_os_str(),
            "--sampled".as_ref(),
            sampled_path.as_os_str(),
            "--id-map".as_ref(),
            map_path.as_os_str(),
            "--out".as_ref(),
            out.as_os_str(),
        ];
        sonde(args)
    };
    let (code, all) = run(&lab);
    assert_eq!(code, 0, "{all}");
    let v = read_json(&lab.join("kl-coverage.json"));
    assert_eq!((v["content_synthetic"].as_bool(), v["category_source"].as_str()), (Some(true), Some("recorded_class")));
    let cats = v["categories"].as_object().unwrap();
    assert_eq!(cats.keys().collect::<Vec<_>>(), ["other", "prose"], "{v}");
    let prose = &cats["prose"];
    assert_eq!((prose["entries"].as_u64(), prose["lineage_groups"].as_u64()), (Some(6), Some(3)));
    assert_eq!((prose["positions"].as_u64(), prose["finish_disagreements"].as_u64()), (Some(12), Some(1)));
    let other = &cats["other"];
    assert_eq!((other["entries"].as_u64(), other["lineage_groups"].as_u64()), (Some(7), Some(3)));
    assert_eq!((other["positions"].as_u64(), other["finish_disagreements"].as_u64()), (Some(14), Some(2)));
    // Weighted by positions: (4 × 0.4 + 10 × 0.2) / 14, and (4 × 0.5 + 10 × 0.8) / 14.
    assert!((other["mean_kl"].as_f64().unwrap() - 3.6 / 14.0).abs() < 1e-12, "{other}");
    assert!((other["top1_agreement"].as_f64().unwrap() - 10.0 / 14.0).abs() < 1e-12, "{other}");
    assert!(all.contains("content_synthetic") && all.contains("never on a public card"), "{all}");
    // A report of another tier, or an unmarked directory: refused.
    std::fs::write(path("report.json"), report("raw").to_string()).unwrap();
    assert_eq!(run(&lab).0, 2);
    std::fs::write(path("report.json"), report("synthetic").to_string()).unwrap();
    assert_eq!(run(dir.path()).0, 2);
    assert!(!dir.path().join("kl-coverage.json").exists());
}
