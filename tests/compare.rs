//! `sonde-llm compare`: a self-contained dark HTML report over two or more qualify receipts.
#![cfg(feature = "render")]

use std::path::Path;
use std::process::Command;

use serde_json::{Value, json};

fn sonde_llm(args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(args).output().unwrap();
    (out.status.code(), String::from_utf8_lossy(&out.stdout).into(), String::from_utf8_lossy(&out.stderr).into())
}

fn sample() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sample_receipt.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn with_floor(rate: f64) -> Value {
    let mut receipt = sample();
    let cells = receipt["cells"].as_array_mut().unwrap();
    let cell = cells.iter_mut().find(|c| c["id"] == "floor@c1").unwrap();
    cell["decode_aggregate_tok_s"] = json!(rate);
    receipt
}

fn s(path: &Path) -> &str {
    path.to_str().unwrap()
}

#[test]
fn help_names_the_arm_and_html_flags() {
    let (code, out, err) = sonde_llm(&["compare", "--help"]);
    assert_eq!(code, Some(0), "{err}");
    assert!(out.contains("--arm") && out.contains("--html") && out.contains("--kl") && out.contains("--eval"), "{out}");
}

#[test]
fn two_arms_write_a_dark_report_with_an_exact_delta() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.json");
    let cand = dir.path().join("cand.json");
    let kl = dir.path().join("kl.json");
    let eval = dir.path().join("eval.json");
    let html = dir.path().join("out.html");
    let md = dir.path().join("out.md");
    let json_out = dir.path().join("out.json");
    std::fs::write(&base, serde_json::to_vec_pretty(&with_floor(100.0)).unwrap()).unwrap();
    std::fs::write(&cand, serde_json::to_vec_pretty(&with_floor(150.0)).unwrap()).unwrap();
    std::fs::write(&kl, r#"{"mean_kl": 0.0625}"#).unwrap();
    std::fs::write(&eval, r#"{"metrics": {"benchmark_name": 0.5}}"#).unwrap();

    let (code, out, err) = sonde_llm(&[
        "compare",
        "--arm",
        &format!("base={}", s(&base)),
        "--arm",
        &format!("cand={}", s(&cand)),
        "--kl",
        &format!("cand={}", s(&kl)),
        "--eval",
        &format!("base={}", s(&eval)),
        "--html",
        s(&html),
        "--markdown-out",
        s(&md),
        "--json-out",
        s(&json_out),
        "--title",
        "Loaded",
    ]);
    assert_eq!(code, Some(0), "{err}\n{out}");
    assert!(out.contains("compared 2 arms (baseline base)"), "{out}");

    let page = std::fs::read_to_string(&html).unwrap();
    assert!(page.contains("#0d1117") && page.contains("#141b26"), "{page}");
    assert!(page.contains("id=\"compare-decode\"") && page.contains("id=\"compare-decode-spec\""));
    assert!(page.contains("id=\"compare-prefill\"") && page.contains("id=\"compare-prefill-spec\""));
    assert!(page.contains("id=\"compare-pareto\"") && page.contains("id=\"compare-pareto-spec\""));
    assert!(page.contains("echarts.min.js") && page.contains("echarts.init("));
    assert!(
        page.contains("\"type\":\"bar\"")
            && page.contains("\"type\":\"line\"")
            && page.contains("\"type\":\"scatter\"")
    );
    assert!(page.contains("base") && page.contains("cand") && page.contains("+50.0%"));
    assert!(page.contains("class=\"best\""));
    assert!(page.contains("data-arm=\"cand\" data-best=\"1\" data-value=\"150.0\" data-delta-pct=\"50.0\""));

    let markdown = std::fs::read_to_string(&md).unwrap();
    assert!(markdown.contains("# Loaded") && markdown.contains("**150.0 (+50.0%)**"), "{markdown}");
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(&json_out).unwrap()).unwrap();
    assert_eq!(doc["schema"], "sonde-llm/compare/v1");
    assert_eq!(doc["baseline"], "base");
    let floor = doc["rows"].as_array().unwrap().iter().find(|r| r["id"] == "decode.floor.c1").unwrap();
    assert_eq!(floor["cells"][1]["delta_pct"], json!(50.0));
}

#[test]
fn one_arm_is_invalid_input() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.json");
    std::fs::write(&base, serde_json::to_vec_pretty(&sample()).unwrap()).unwrap();
    let (code, _out, err) =
        sonde_llm(&["compare", "--arm", &format!("only={}", s(&base)), "--html", s(&dir.path().join("out.html"))]);
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("at least two"), "{err}");
}

#[test]
fn card_out_writes_dark_png_without_requiring_html() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.json");
    let cand = dir.path().join("cand.json");
    let png = dir.path().join("compare.png");
    std::fs::write(&base, serde_json::to_vec_pretty(&with_floor(100.0)).unwrap()).unwrap();
    std::fs::write(&cand, serde_json::to_vec_pretty(&with_floor(125.0)).unwrap()).unwrap();

    let (code, out, err) = sonde_llm(&[
        "compare",
        "--arm",
        &format!("base={}", s(&base)),
        "--arm",
        &format!("cand={}", s(&cand)),
        "--card-out",
        s(&png),
    ]);
    assert_eq!(code, Some(0), "{err}\n{out}");
    let bytes = std::fs::read(&png).unwrap();
    assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
}
