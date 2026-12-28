//! `session coverage` on the synthetic fixture in tests/fixtures/coverage/, shaped like the design's case: two
//! overlapping patches with a needs-both class, an engine stratum where b varies, proxy strata, a borrowed mix, an
//! unsampled region and turns session weights left uncovered.
//!
//! Hand check. Request 10,000 s, decode 8,000 s, busy 5,000 s, clock span 20,000 s. Classes on `rows`: A [p1] {8},
//! B [p2] {15}, AB [p1, p2] {9}, unchanged {4, 10}; min_samples 10 engine steps (request-steps ÷ b). A row's seconds
//! are stratum_s · n·t / Σ n·t and its saving stratum_s · n · saving_ms / Σ n·t, with n in request-steps.
//! - d0-4096/c1, 3,000 s: engine rows 4 (50 × 10 ms, 50 engine steps): unchanged 3,000.
//! - d0-4096/c2, 2,000 s, b varies: rows 4 at b=1 (100 request-steps × 10 ms) and rows 8 at b=2 (50 engine steps =
//!   100 request-steps × 10 ms), 150 engine steps, Σ 2,000: A 1,000 s saving 2,000·100·1/2,000 = 100 s measured,
//!   unchanged 1,000 s. Counted in engine steps, A would read 667 s and save 67 s.
//! - d4096-65536/c3, 2,000 s, proxy b=3 on `deep` (100 request-steps = 33.3 engine steps at b=3): rows 9 and 15,
//!   50 × 20 ms each, Σ 2,000: AB 1,000 s saving 2,000·50·2/2,000 = 100 s, B 1,000 s saving 50 s, modeled (proxy,
//!   modeled step times and savings).
//! - d4096-65536/c4, 600 s, proxy b=4: `deep` holds 44.8 engine steps but 30/4 = 7.5 at b=4 < 10, so it borrows
//!   `shallow` (40/4 = 10 at b=4, met at >=, sampled off the workload): rows 8, 40 × 10 ms: A 600 s saving
//!   600·40·0.5/400 = 30 s modeled.
//! - d4096-65536/c6, 300 s, proxy b=6: no sample has a b=6 row, uncovered `sparse_sample`.
//! - 3 turns session weights left uncovered, 2 timed with 100 decode s: uncovered `outside_strata` 100 s, and the third
//!   `outside_strata_without_seconds`, null seconds.
//!
//! Parts: A 1,600 + B 1,000 + AB 1,000 + unchanged 4,000 + uncovered 400 = 8,000 = decode_s. Saved: p1 = A = 130 s
//! (1.30 %), p2 = B = 50 s (0.50 %), p1+p2 = 280 s (2.80 % = 1.00 measured + 1.80 modeled): 280·3600/10,000 = 100.8 s
//! per 3600 request-s, 280·3600/5,000 = 201.6 s per busy hour, 280·3600/20,000 = 50.4 s per clock hour.

use std::path::Path;
use std::process::Command;

use serde_json::{Value, json};
use sonde_llm::hygiene;

fn fixture(name: &str) -> Value {
    let path = format!("{}/tests/fixtures/coverage/{name}.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

struct Run {
    code: i32,
    stdout: String,
    stderr: String,
    bytes: Option<Vec<u8>>,
}

impl Run {
    fn report(&self) -> Value {
        assert!(self.bytes.is_some(), "no report: {}", self.stderr);
        serde_json::from_slice(self.bytes.as_ref().unwrap()).unwrap()
    }
}

fn run_in(dir: &Path, inputs: [&Value; 3], marked: bool) -> Run {
    let private = dir.join("private");
    std::fs::create_dir_all(&private).unwrap();
    if marked {
        std::fs::write(private.join(hygiene::PRIVATE_MARKER), "").unwrap();
    }
    let mut args: Vec<std::ffi::OsString> = vec!["session".into(), "coverage".into()];
    for (flag, v) in ["--strata", "--coverage", "--patches"].into_iter().zip(inputs) {
        let path = dir.join(format!("{}.json", &flag[2..]));
        std::fs::write(&path, serde_json::to_vec_pretty(v).unwrap()).unwrap();
        args.extend([flag.into(), path.into()]);
    }
    args.extend(["--private-dir".into(), private.clone().into()]);
    let o = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(&args).output().unwrap();
    Run {
        code: o.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&o.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&o.stderr).into_owned(),
        bytes: std::fs::read(private.join("coverage-report.json")).ok(),
    }
}

/// The fixture, edited, in a fresh marked directory.
fn run(edit: impl FnOnce(&mut Value, &mut Value, &mut Value)) -> Run {
    let (mut s, mut c, mut p) = (fixture("strata"), fixture("coverage"), fixture("patches"));
    edit(&mut s, &mut c, &mut p);
    run_in(tempfile::tempdir().unwrap().path(), [&s, &c, &p], true)
}

/// Exit 2, nothing written; the message.
fn refused(edit: impl FnOnce(&mut Value, &mut Value, &mut Value)) -> String {
    let r = run(edit);
    assert_eq!((r.code, r.bytes.is_some()), (2, false), "{}", r.stderr);
    r.stderr
}

fn secs(r: &Value, path: &[&str]) -> f64 {
    path.iter().fold(&r["partition"], |v, k| &v[*k])["seconds"].as_f64().unwrap()
}

/// A savings row's (measured, modeled) seconds.
fn saved(r: &Value, group: &str, id: &str) -> (f64, f64) {
    let row = if group == "total" { &r["savings"]["total"] } else { &r["savings"][group][id] };
    (row["measured"]["saved_s"].as_f64().unwrap(), row["modeled"]["saved_s"].as_f64().unwrap())
}

/// The partition's known seconds sum to decode_s.
fn parts(r: &Value) -> f64 {
    let p = &r["partition"];
    let sum = |v: &Value| v.as_object().unwrap().values().filter_map(|x| x["seconds"].as_f64()).sum::<f64>();
    sum(&p["classes"]) + sum(&p["uncovered"]) + p["unchanged"]["seconds"].as_f64().unwrap()
}

#[test]
fn the_fixture_partitions_every_decode_second_once() {
    let r = run(|_, _, _| {});
    assert_eq!(r.code, 1, "{}", r.stderr);
    let rep = r.report();
    let text = String::from_utf8(r.bytes.clone().unwrap()).unwrap();
    assert!(text.find("\"denominators\"") < text.find("\"partition\""), "denominators first");
    assert!(r.stdout.starts_with("session coverage: partial\ndenominators: request 2.777778 h, decode 2.222222 h"));
    let d = &rep["denominators"];
    let hours = [&d["request_h"], &d["decode_h"], &d["busy_h"], &d["clock_span_h"]];
    assert_eq!(hours.map(Value::clone), [2.777778, 2.222222, 1.388889, 5.555556].map(|x| json!(x)));
    assert_eq!(d["turns_without_seconds"], 1);
    assert_eq!(rep["status"], "partial");
    let classes = ["A", "B", "AB"].map(|k| secs(&rep, &["classes", k]));
    assert_eq!(classes, [1600.0, 1000.0, 1000.0]);
    assert_eq!(secs(&rep, &["unchanged"]), 4000.0);
    let uncovered = ["sparse_sample", "outside_strata"].map(|k| secs(&rep, &["uncovered", k]));
    assert_eq!(uncovered, [300.0, 100.0]);
    let without = json!({"seconds": null, "pct_of_decode_s": null, "pct_of_request_s": null, "turns": 1});
    assert_eq!(rep["partition"]["uncovered"]["outside_strata_without_seconds"], without);
    assert_eq!(parts(&rep), 8000.0);
    // The terminal names classes and patches by their position in the patches file, never by ID.
    for line in ["  class 1: 1600 s, 20 %, 16 %\n", "saved, patches 1+2: 280 s = 2.8 %", "- s, - %, - %, 1 turns\n"] {
        assert!(r.stdout.contains(line), "{line}: {}", r.stdout);
    }
    assert!(!r.stdout.contains("class A") && !r.stdout.contains("p1"), "{}", r.stdout);
    assert_eq!(rep["partition"]["outside_decode"], json!({"seconds": 2000.0, "pct_of_request_s": 20.0}));
    assert_eq!(
        rep["partition"]["classes"]["A"],
        json!({"seconds": 1600.0, "pct_of_decode_s": 20.0, "pct_of_request_s": 16.0})
    );
    let by_class = ["A", "B", "AB"].map(|k| saved(&rep, "classes", k));
    assert_eq!(by_class, [(100.0, 30.0), (0.0, 50.0), (0.0, 100.0)]);
    // Every subset is a sum of whole classes; the needs-both class counts once, in p1+p2 only.
    let subsets = ["p1", "p2", "p1+p2"].map(|k| saved(&rep, "subsets", k));
    assert_eq!(subsets, [(100.0, 30.0), (0.0, 50.0), (100.0, 180.0)]);
    assert_eq!(saved(&rep, "total", ""), (100.0, 180.0));
    let total = &rep["savings"]["total"];
    assert_eq!(
        total["total"],
        json!({"saved_s": 280.0, "pct_of_request_s": 2.8, "s_per_3600_request_s": 100.8, "s_per_busy_hour": 201.6,
            "s_per_clock_hour": 50.4})
    );
    assert_eq!(
        (&total["measured"]["pct_of_request_s"], &total["modeled"]["pct_of_request_s"]),
        (&json!(1.0), &json!(1.8))
    );
    assert_eq!(rep["savings"]["subsets"]["p1"]["total"]["pct_of_request_s"], 1.3);
    let label = |d: f64, s: f64| json!({"decode_s": d, "saved_s": s});
    let labels = json!({"batch_from_client_overlap": label(2600.0, 180.0), "mix_borrowed": label(600.0, 30.0),
        "mix_sampled_off_workload": label(600.0, 30.0), "saving_modeled": label(2000.0, 150.0),
        "step_time_modeled": label(2000.0, 150.0)});
    assert_eq!(rep["labels"], labels);
    // `deep` passes min_samples on its total, not on its b=4 rows: c4 borrows `shallow`.
    let c4 = &rep["strata"]["d4096-65536/c4"];
    assert_eq!((&c4["sample"], &c4["uncovered"]), (&json!("shallow"), &Value::Null));
    assert_eq!(rep["strata"]["d4096-65536/c6"]["uncovered"], "sparse_sample");
    assert_eq!((&rep["no_gain"], &rep["regressions"]), (&json!([]), &json!([])));
}

#[test]
fn reruns_are_byte_identical_and_input_order_does_not_matter() {
    let (a, b) = (run(|_, _, _| {}), run(|_, _, _| {}));
    assert_eq!((&a.bytes, &a.stdout), (&b.bytes, &b.stdout));
    let reordered = run(|_, c, p| {
        let reverse = |v: &mut Value| v.as_array_mut().unwrap().reverse();
        reverse(&mut p["classes"]);
        reverse(&mut p["patches"]);
        reverse(&mut c["attrs"]);
        reverse(&mut c["samples"]["deep"]["rows"]);
    });
    let without_hashes = |r: &Run| {
        let mut v = r.report();
        v["inputs"] = Value::Null;
        v
    };
    assert_eq!(without_hashes(&a), without_hashes(&reordered));
}

#[test]
fn a_value_in_two_lists_is_refused() {
    let both = refused(|_, _, p| p["classes"][2]["values"] = json!([9, 8]));
    assert!(both.contains("class 1 and class 3 of the patches file") && !both.contains("AB"), "{both}");
    let unchanged = refused(|_, _, p| p["unchanged"] = json!([4, 10, 15]));
    assert!(unchanged.contains("the unchanged list and class 2 of the patches file"), "{unchanged}");
}

#[test]
fn a_value_in_no_list_is_uncovered_never_zero() {
    let rep = run(|_, _, p| p["unchanged"] = json!([10])).report();
    assert_eq!((secs(&rep, &["uncovered", "unclassified"]), secs(&rep, &["unchanged"])), (4000.0, 0.0));
    assert_eq!((parts(&rep), saved(&rep, "total", "")), (8000.0, (100.0, 180.0)));
}

#[test]
fn strata_without_coverage_or_samples_are_uncovered_with_their_reason() {
    let rep = run(|_, c, _| {
        c["strata"].as_object_mut().unwrap().remove("d0-4096/c1");
        c["strata"]["d4096-65536/c6"]["samples"] = json!([]);
    })
    .report();
    let reasons = ["no_coverage", "no_sample"].map(|k| secs(&rep, &["uncovered", k]));
    assert_eq!(reasons, [3000.0, 300.0]);
    assert_eq!((parts(&rep), saved(&rep, "total", "")), (8000.0, (100.0, 180.0)));
}

#[test]
fn proxy_only_batch_data_is_never_measured() {
    // Every stratum a proxy: c2 now reads its b=2 rows alone, so A takes all 2,000 s and saves 2,000·100·1/1,000.
    let rep =
        run(|_, c, _| (c["strata"]["d0-4096/c1"]["b"], c["strata"]["d0-4096/c2"]["b"]) = (json!(1), json!(2))).report();
    assert_eq!((secs(&rep, &["classes", "A"]), saved(&rep, "classes", "A")), (2600.0, (0.0, 230.0)));
    assert_eq!(saved(&rep, "total", "").0, 0.0);
    assert_eq!(rep["labels"]["batch_from_client_overlap"]["decode_s"], 8000.0 - 400.0);
}

#[test]
fn inputs_bound_to_another_workload_map_or_image_are_refused() {
    let other = json!(format!("sha256:{}", "f".repeat(64)));
    let o = other.clone();
    let other_workload = refused(|_, c, _| c["samples"]["c2"]["observed_on"] = o);
    assert!(other_workload.contains("sample 2 of the coverage file was observed on another"), "{other_workload}");
    let o = other.clone();
    assert!(refused(|_, c, _| c["baseline"]["image_digest"] = o).contains("image_digest"));
    let o = other.clone();
    assert!(refused(|_, _, p| p["baseline"]["image_digest"] = o).contains("image_digest"));
    assert!(refused(|_, c, _| c["map_sha256"] = other).contains("map_sha256"));
}

#[test]
fn zero_and_negative_savings_keep_their_sign() {
    let rep = run(|_, _, p| {
        (p["classes"][1]["savings"][0]["ms"], p["classes"][0]["savings"][1]["ms"]) = (json!(0.0), json!(-0.5))
    })
    .report();
    assert_eq!((&rep["no_gain"], &rep["regressions"]), (&json!(["B"]), &json!(["A"])));
    assert_eq!((saved(&rep, "classes", "A"), saved(&rep, "classes", "B")), ((100.0, -30.0), (0.0, 0.0)));
    assert_eq!((secs(&rep, &["classes", "B"]), saved(&rep, "total", "")), (1000.0, (100.0, 70.0)));
}

#[test]
fn min_samples_counts_the_selected_engine_steps_and_sparse_ends_the_list() {
    // At 11, `shallow`'s 10 engine steps at b=4 fail too: c4 joins c6 as sparse.
    let rep = run(|_, c, _| c["min_samples"] = json!(11)).report();
    assert_eq!((secs(&rep, &["uncovered", "sparse_sample"]), secs(&rep, &["classes", "A"])), (900.0, 1000.0));
    assert_eq!(saved(&rep, "subsets", "p1"), (100.0, 0.0));
    // At 34, c3's 100 request-steps at b=3 are 33.3 engine steps: sparse too.
    let rep = run(|_, c, _| c["min_samples"] = json!(34)).report();
    assert_eq!(secs(&rep, &["uncovered", "sparse_sample"]), 2900.0);
    assert!(refused(|_, c, _| c["min_samples"] = json!(0)).contains("min_samples"));
    // b is required, and at least 1 on every row and every proxy.
    assert!(refused(|_, c, _| c["attrs"] = json!(["rows"])).contains("holding b"));
    let row = refused(|_, c, _| c["samples"]["deep"]["rows"][2]["attrs"]["b"] = json!(0));
    assert!(row.contains("sample 3 of the coverage file") && row.contains("b below 1"), "{row}");
    let proxy = refused(|_, c, _| c["strata"]["d4096-65536/c6"]["b"] = json!(0));
    assert!(proxy.contains("stratum 5 of the coverage file is a proxy with b below 1"), "{proxy}");
}

#[test]
fn a_row_without_a_step_time_uncovers_its_whole_stratum() {
    let rep = run(|_, c, _| drop(c["strata"]["d0-4096/c2"]["step_ms"].as_array_mut().unwrap().remove(0))).report();
    assert_eq!((secs(&rep, &["uncovered", "no_step_time"]), secs(&rep, &["classes", "A"])), (2000.0, 600.0));
    assert_eq!((secs(&rep, &["unchanged"]), saved(&rep, "subsets", "p1")), (3000.0, (0.0, 30.0)));
    // A class row without its saving is uncovered alone: the rest of its stratum keeps its shares.
    let rep = run(|_, _, p| drop(p["classes"][0]["savings"].as_array_mut().unwrap().remove(0))).report();
    assert_eq!((secs(&rep, &["uncovered", "no_saving"]), secs(&rep, &["unchanged"])), (1000.0, 4000.0));
}

#[test]
fn strata_sums_hold_to_a_relative_tolerance() {
    assert_eq!(run(|s, _, _| s["denominators"]["decode_s"] = json!(8000.0 + 1e-7)).code, 1);
    let off = refused(|s, _, _| s["denominators"]["decode_s"] = json!(8000.01));
    assert!(off.contains("do not sum to decode_s") && !off.contains("8000"), "{off}");
    assert!(refused(|s, _, _| s["denominators"]["request_s"] = json!(7000)).contains("decode_s at most request_s"));
}

#[test]
fn an_unmarked_directory_gets_nothing() {
    let (s, c, p) = (fixture("strata"), fixture("coverage"), fixture("patches"));
    let r = run_in(tempfile::tempdir().unwrap().path(), [&s, &c, &p], false);
    assert_eq!((r.code, r.bytes.is_some()), (2, false));
    assert!(r.stderr.contains(".sonde-private"), "{}", r.stderr);
}

/// c1 and c2 alone, nothing uncovered: A saves 100 s, measured.
fn measured(s: &mut Value, c: &mut Value, p: &mut Value) {
    for (v, keep) in [(&mut s["strata"], 2), (&mut c["strata"], 2)] {
        let m = v.as_object_mut().unwrap();
        m.retain(|k, _| k.starts_with("d0-4096/"));
        assert_eq!(m.len(), keep);
    }
    s.as_object_mut().unwrap().remove("uncovered");
    (s["denominators"]["decode_s"], s["denominators"]["request_s"]) = (json!(5000), json!(7000));
    p["classes"][0]["savings"].as_array_mut().unwrap().truncate(1);
    (p["classes"][1]["savings"], p["classes"][2]["savings"]) = (json!([]), json!([]));
}

#[test]
fn a_sample_two_engine_strata_list_first_is_pooled_never_measured() {
    // One workload-wide counter splits both engine strata by the same mix: neither stratum's own mix was observed.
    // c1: A 3,000·1,000/2,500 = 1,200 s saving 120 s; c2: 800 s saving 80 s.
    let r = run(|s, c, p| {
        measured(s, c, p);
        let rows = json!([{"attrs": {"b": 1, "rows": 4}, "steps": 150}, {"attrs": {"b": 2, "rows": 8}, "steps": 100}]);
        c["samples"]["all"] = json!({"provenance": "counter", "observed_on": s["workload_sha256"], "rows": rows});
        let times = c["strata"]["d0-4096/c2"]["step_ms"].clone();
        for k in ["d0-4096/c1", "d0-4096/c2"] {
            c["strata"][k] = json!({"samples": ["all"], "step_ms": times});
        }
        let mut c1 = p["classes"][0]["savings"][0].clone();
        c1["stratum"] = json!("d0-4096/c1");
        p["classes"][0]["savings"].as_array_mut().unwrap().push(c1);
    });
    let rep = r.report();
    assert_eq!((r.code, &rep["status"], saved(&rep, "total", "")), (1, &json!("modeled"), (0.0, 200.0)));
    assert_eq!(rep["labels"], json!({"mix_pooled": {"decode_s": 5000.0, "saved_s": 200.0}}));
    assert!(r.stdout.contains("label mix_pooled: 5000 decode s, 200 saved s"), "{}", r.stdout);
}

#[test]
fn only_a_wholly_measured_workload_exits_0() {
    let r = run(measured);
    assert_eq!((r.code, r.report()["status"].clone()), (0, json!("measured")), "{}", r.stderr);
    assert_eq!((saved(&r.report(), "total", ""), r.report()["labels"].clone()), ((100.0, 0.0), json!({})));
    // External strata never count as measured.
    let r = run(|s, c, p| {
        measured(s, c, p);
        s["source"] = json!("external");
    });
    assert_eq!((r.code, saved(&r.report(), "total", "")), (1, (0.0, 100.0)));
    assert_eq!(r.report()["labels"]["external_strata"], json!({"decode_s": 5000.0, "saved_s": 100.0}));
    // A stratum's own modeled seconds carry their share of its saving.
    let r = run(|s, c, p| {
        measured(s, c, p);
        s["strata"]["d0-4096/c2"] = json!({"measured_s": 1500, "modeled_s": 500});
    });
    assert_eq!(
        (r.code, r.report()["status"].clone(), saved(&r.report(), "total", "")),
        (1, json!("modeled"), (75.0, 25.0))
    );
    assert_eq!(r.report()["labels"]["stratum_seconds_modeled"], json!({"decode_s": 500.0, "saved_s": 25.0}));
}

#[test]
fn malformed_inputs_are_refused() {
    assert!(refused(|s, _, _| s["extra"] = json!(1)).contains("unknown field `extra`"));
    assert!(
        refused(|_, c, _| c["strata"]["d9-10/c9"] = json!({"samples": []}))
            .contains("stratum 6 of the coverage file is not")
    );
    assert!(refused(|_, _, p| p["classes"][0]["requires"] = json!(["p3"])).contains("class 1 of the patches"));
    assert!(refused(|_, _, p| p["classes"][0]["requires"] = json!([])).contains("class 1 of the patches"));
    let twice = |_: &mut Value, _: &mut Value, p: &mut Value| {
        let first = p["classes"][1]["savings"][0].clone();
        p["classes"][1]["savings"].as_array_mut().unwrap().push(first);
    };
    assert!(refused(twice).contains("class 2 of the patches"));
    let step = |_: &mut Value, c: &mut Value, _: &mut Value| {
        let first = c["strata"]["d0-4096/c1"]["step_ms"][0].clone();
        c["strata"]["d0-4096/c1"]["step_ms"].as_array_mut().unwrap().push(first);
    };
    assert!(refused(step).contains("repeated"));
    assert!(refused(|_, _, p| p["classes"][1]["savings"][0]["ms"] = json!("x")).contains("patches"));
}

#[test]
fn a_patch_id_holding_plus_is_refused_by_position() {
    // "p1+p2" would be the key of the {p1, p2} subset too.
    let plus = |_: &mut Value, _: &mut Value, p: &mut Value| {
        p["patches"] = json!(["p1", "p2", "p1+p2"]);
        p["classes"][2]["requires"] = json!(["p1+p2"]);
    };
    let e = refused(plus);
    assert!(e.contains("patch 3 of the patches file"), "{e}");
}

#[test]
fn serde_messages_name_fields_never_values() {
    let e = refused(|_, _, p| p["patches"] = json!("secret-patch-id"));
    assert!(e.contains("a field missing or of the wrong type") && !e.contains("secret-patch-id"), "{e}");
    let e = refused(|_, _, p| p["classes"][0]["savings"][0]["basis"] = json!({"secret-basis": "x"}));
    assert!(!e.contains("secret-basis"), "{e}");
    let e = refused(|s, _, _| {
        s.as_object_mut().unwrap().remove("map_sha256");
    });
    assert!(e.contains("missing field `map_sha256`"), "{e}");
}

#[test]
fn a_saving_above_its_step_time_is_refused() {
    // Both are ms per engine step: 25 ms saved from a 10 ms step is impossible.
    let over = refused(|_, _, p| p["classes"][0]["savings"][0]["ms"] = json!(25.0));
    assert!(over.contains("saving 1 of class 1 of the patches file"), "{over}");
}

#[test]
fn a_refused_rerun_leaves_no_earlier_report() {
    let dir = tempfile::tempdir().unwrap();
    let (s, mut c, p) = (fixture("strata"), fixture("coverage"), fixture("patches"));
    assert!(run_in(dir.path(), [&s, &c, &p], true).bytes.is_some());
    c["map_sha256"] = json!(format!("sha256:{}", "f".repeat(64)));
    let r = run_in(dir.path(), [&s, &c, &p], true);
    assert_eq!((r.code, r.bytes.is_some()), (2, false), "{}", r.stderr);
}

#[test]
fn row_and_class_order_never_change_a_byte() {
    // (rows value, request-steps, step ms, saving ms) whose float sums round apart when summed in another order.
    let rows = [(1, 28, 11.1, 10.0), (2, 161, 7.4, 1.5), (3, 107, 5.4, 0.6)];
    let receipt = json!({"measured": format!("sha256:{}", "d".repeat(64))});
    let run_ordered = |row_order: [usize; 3], class_order: [usize; 3]| {
        run(|s, c, p| {
            s["strata"] = json!({"d0-4096/c2": {"measured_s": 2442.7, "modeled_s": 0}});
            s.as_object_mut().unwrap().remove("uncovered");
            s["denominators"]["decode_s"] = json!(2442.7);
            let attrs = |i: usize| json!({"b": 1, "rows": rows[i].0});
            let steps = row_order.map(|i| json!({"attrs": attrs(i), "steps": rows[i].1}));
            let times = row_order.map(|i| json!({"attrs": attrs(i), "ms": rows[i].2, "basis": receipt}));
            c["samples"]["c2"]["rows"] = json!(steps);
            c["strata"] = json!({"d0-4096/c2": {"samples": ["c2"], "step_ms": times}});
            c["min_samples"] = json!(1);
            let saving =
                |i: usize| json!({"stratum": "d0-4096/c2", "value": rows[i].0, "ms": rows[i].3, "basis": receipt});
            let id = ["A", "B", "C"];
            let class =
                |i: usize| json!({"id": id[i], "requires": ["p1"], "values": [rows[i].0], "savings": [saving(i)]});
            (p["patches"], p["unchanged"], p["classes"]) = (json!(["p1"]), json!([]), json!(class_order.map(class)));
        })
    };
    let bytes = |r: &Run| {
        let mut v = r.report();
        v["inputs"] = Value::Null;
        serde_json::to_string_pretty(&v).unwrap()
    };
    let (base, rows_reversed) = (run_ordered([0, 1, 2], [0, 1, 2]), run_ordered([2, 1, 0], [0, 1, 2]));
    assert_eq!(base.code, 0, "{}", base.stderr);
    assert_eq!((bytes(&base), &base.stdout), (bytes(&rows_reversed), &rows_reversed.stdout));
    assert_eq!(bytes(&base), bytes(&run_ordered([0, 1, 2], [2, 1, 0])));
}

#[test]
fn uncovered_turns_without_seconds_are_null_never_zero() {
    let r = run(|s, _, _| {
        s["strata"]["d4096-65536/c6"]["measured_s"] = json!(400);
        s["uncovered"] = json!({"depth_outside_buckets": {"turns": 50, "timed_turns": 0, "decode_s": 0}});
    });
    let (rep, null) = (r.report(), json!({"seconds": null, "pct_of_decode_s": null, "pct_of_request_s": null}));
    let uncovered = rep["partition"]["uncovered"].as_object().unwrap();
    assert_eq!((uncovered.get("outside_strata"), r.code, &rep["status"]), (None, 1, &json!("partial")));
    let mut without = null;
    without["turns"] = json!(50);
    assert_eq!(uncovered["outside_strata_without_seconds"], without);
    assert!(r.stdout.contains("outside_strata_without_seconds: - s, - %, - %, 50 turns"), "{}", r.stdout);
}
