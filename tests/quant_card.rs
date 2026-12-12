//! `sonde-llm quant-card`: dark-mode opaque Pareto/category charts and HF README.md generator.
#![cfg(feature = "render")]

use std::path::Path;
use std::process::Command;

use serde_json::json;

fn sonde_llm(args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(args).output().unwrap();
    (out.status.code(), String::from_utf8_lossy(&out.stdout).into(), String::from_utf8_lossy(&out.stderr).into())
}

fn kl_report_json(mean_kl: f64, top1_agreement: f64, code_kl: f64, prose_kl: f64) -> serde_json::Value {
    json!({
        "schema": "sonde-llm/kl-compare/v1",
        "need": "N12",
        "status": "PASS",
        "reference_model": "example-org/Example-32B",
        "candidate_model": "example-org/Example-32B-Quant",
        "corpus_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
        "methods": ["teacher_forced", "teacher_forced"],
        "top_logprobs": 20,
        "matched_by": "token_id",
        "positions": 200,
        "uncovered": 0,
        "mean_kl": mean_kl,
        "p95_kl": mean_kl * 3.5,
        "max_kl": mean_kl * 8.0,
        "top1_agreement": top1_agreement,
        "top5_agreement": 0.995,
        "delta_positions": 200,
        "categories": [
            { "category": "code", "positions": 100, "mean_kl": code_kl, "top1_agreement": top1_agreement + 0.005 },
            { "category": "prose", "positions": 100, "mean_kl": prose_kl, "top1_agreement": top1_agreement - 0.005 }
        ],
        "worst": [],
        "thresholds": {}
    })
}

fn s(path: &Path) -> &str {
    path.to_str().unwrap()
}

#[test]
fn help_lists_spec_out_dir_readme_and_png_flags() {
    let (code, out, err) = sonde_llm(&["quant-card", "--help"]);
    assert_eq!(code, Some(0), "{err}");
    assert!(
        out.contains("--spec") && out.contains("--out-dir") && out.contains("--readme-out") && out.contains("--png"),
        "{out}"
    );
}

#[test]
fn loads_inline_and_kl_json_renders_pending_and_is_byte_deterministic() {
    let dir = tempfile::tempdir().unwrap();
    let fp8_kl = dir.path().join("fp8_kl.json");
    let int4_kl = dir.path().join("int4_kl.json");
    std::fs::write(&fp8_kl, serde_json::to_vec_pretty(&kl_report_json(0.0112, 0.986, 0.0095, 0.0129)).unwrap())
        .unwrap();
    std::fs::write(&int4_kl, serde_json::to_vec_pretty(&kl_report_json(0.0348, 0.962, 0.0290, 0.0406)).unwrap())
        .unwrap();

    let spec_path = dir.path().join("quant-card.json");
    let spec = json!({
        "schema": "sonde-llm/quant-card/v1",
        "model": "Example-32B",
        "parent": "example-org/Example-32B@main",
        "license": "apache-2.0",
        "served_label": "NVFP4-candidate",
        "checkpoints": [
            {
                "label": "BF16",
                "format": "BF16",
                "gpu_gib": 64.0,
                "disk_gib": 64.5,
                "kv_pool_tokens": 32768,
                "mean_kl": 0.0,
                "top1_pct": 100.0,
                "categories": [
                    { "name": "code", "mean_kl": 0.0, "top1_pct": 100.0, "scored": 100 },
                    { "name": "prose", "mean_kl": 0.0, "top1_pct": 100.0, "scored": 100 }
                ],
                "status": "measured"
            },
            {
                "label": "FP8",
                "format": "FP8",
                "gpu_gib": 32.8,
                "disk_gib": 33.1,
                "kv_pool_tokens": 65536,
                "kl_frozen_json": "fp8_kl.json"
            },
            {
                "label": "INT4",
                "format": "INT4",
                "gpu_gib": 18.4,
                "disk_gib": 18.9,
                "kv_pool_tokens": 131072,
                "kl_sampled_json": "int4_kl.json"
            },
            {
                "label": "NVFP4-candidate",
                "format": "NVFP4",
                "gpu_gib": 17.6,
                "host_gib": 2.5,
                "disk_gib": 18.0,
                "kv_pool_tokens": 131072,
                "evals": [
                    { "name": "MMLU", "score": 81.4, "unit": "%" }
                ],
                "status": "pending"
            }
        ]
    });
    std::fs::write(&spec_path, serde_json::to_vec_pretty(&spec).unwrap()).unwrap();

    let out_a = dir.path().join("run_a");
    let readme_a = out_a.join("README.md");
    let (code, _, err) = sonde_llm(&[
        "quant-card",
        "--spec",
        s(&spec_path),
        "--out-dir",
        s(&out_a),
        "--readme-out",
        s(&readme_a),
        "--png",
    ]);
    assert_eq!(code, Some(0), "{err}");

    let out_b = dir.path().join("run_b");
    let readme_b = out_b.join("README.md");
    let (code, _, err) = sonde_llm(&[
        "quant-card",
        "--spec",
        s(&spec_path),
        "--out-dir",
        s(&out_b),
        "--readme-out",
        s(&readme_b),
        "--png",
    ]);
    assert_eq!(code, Some(0), "{err}");

    // Verify all expected files exist and are byte-for-byte identical across runs.
    for name in ["pareto.svg", "pareto.png", "categories.svg", "categories.png", "README.md"] {
        let bytes_a = std::fs::read(out_a.join(name)).unwrap_or_else(|e| panic!("missing {name} in run_a: {e}"));
        let bytes_b = std::fs::read(out_b.join(name)).unwrap_or_else(|e| panic!("missing {name} in run_b: {e}"));
        assert!(!bytes_a.is_empty(), "{name} is empty");
        assert_eq!(bytes_a, bytes_b, "{name} is not byte-for-byte deterministic");
    }

    // Verify PNG magic bytes.
    let pareto_png = std::fs::read(out_a.join("pareto.png")).unwrap();
    assert!(pareto_png.starts_with(b"\x89PNG\r\n\x1a\n"), "pareto.png lacks PNG header");

    // Verify dark-mode opaque SVGs.
    let pareto_svg = std::fs::read_to_string(out_a.join("pareto.svg")).unwrap();
    assert!(pareto_svg.contains("fill=\"#0d1117\""), "pareto.svg missing dark page fill");
    assert!(pareto_svg.contains("fill=\"#141b26\""), "pareto.svg missing dark surface fill");
    assert!(pareto_svg.contains("Pending KL: NVFP4-candidate"), "pareto.svg missing pending note");

    let categories_svg = std::fs::read_to_string(out_a.join("categories.svg")).unwrap();
    assert!(categories_svg.contains("fill=\"#0d1117\""), "categories.svg missing dark page fill");
    assert!(categories_svg.contains("0.0095") && categories_svg.contains("0.0406"));

    // Verify HF YAML frontmatter, embedded charts, KL-derived numbers, and Pending served row.
    let readme = std::fs::read_to_string(&readme_a).unwrap();
    assert!(readme.starts_with("---\nlicense: apache-2.0\nbase_model:\n  - example-org/Example-32B\ntags:\n"));
    assert!(readme.contains("![Pareto frontier: GPU footprint vs. mean forward KL](pareto.svg)"));
    assert!(readme.contains("![Per-category mean forward KL](categories.svg)"));
    assert!(readme.contains("| FP8 | FP8 | 32.8 | — | 33.1 | 65,536 | 0.0112 | 98.60% | Measured |"));
    assert!(readme.contains("| INT4 | INT4 | 18.4 | — | 18.9 | 131,072 | 0.0348 | 96.20% | Measured |"));
    assert!(readme.contains(
        "| **NVFP4-candidate** (served) | NVFP4 | 17.6 | 2.5 | 18.0 | 131,072 | Pending | Pending | Pending |"
    ));
}
