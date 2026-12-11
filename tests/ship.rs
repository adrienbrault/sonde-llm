//! `sonde-llm release ship`: charts, the README numbers block, the history chart, then recipe lint.
#![cfg(feature = "render")]

use std::path::Path;
use std::process::Command;

fn sonde_llm(args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(args).output().unwrap();
    (out.status.code(), String::from_utf8_lossy(&out.stdout).into(), String::from_utf8_lossy(&out.stderr).into())
}

fn s(path: &Path) -> &str {
    path.to_str().unwrap()
}

const RECEIPT: &str = include_str!("fixtures/sample_receipt.json");

fn fixture(history: bool) -> (tempfile::TempDir, std::path::PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("recipe");
    std::fs::create_dir_all(repo.join("bench/results")).unwrap();
    std::fs::write(repo.join("bench/receipt.json"), RECEIPT).unwrap();
    std::fs::write(repo.join("bench/results/qualify.json"), RECEIPT).unwrap();
    std::fs::write(
        repo.join("README.md"),
        "# Example recipe\n\
         \n\
         The decode chart for this image.\n\
         \n\
         ![Decode throughput](docs/img/decode.svg)\n\
         \n\
         <!-- sonde-llm:numbers:start receipt=bench/receipt.json -->\n\
         Kept until ship rewrites this block.\n\
         <!-- sonde-llm:numbers:end -->\n",
    )
    .unwrap();
    if history {
        std::fs::write(
            repo.join("bench/history-chart.json"),
            r#"{"title":"Serving history","releases":[{"source":"qualify.json","label":"Example"}]}"#,
        )
        .unwrap();
    }
    (tmp, repo)
}

#[test]
fn help_names_the_repo_and_dry_run_flags() {
    let (code, out, err) = sonde_llm(&["release", "ship", "--help"]);
    assert_eq!(code, Some(0), "{err}");
    assert!(out.contains("--repo") && out.contains("--receipt") && out.contains("--dry-run"), "{out}");
}

#[test]
fn dry_run_prints_the_steps_and_writes_nothing() {
    let (_tmp, repo) = fixture(true);
    let before = std::fs::read_to_string(repo.join("README.md")).unwrap();
    let (code, out, err) = sonde_llm(&[
        "release",
        "ship",
        "--repo",
        s(&repo),
        "--receipt",
        s(&repo.join("bench/receipt.json")),
        "--dry-run",
    ]);
    assert_eq!(code, Some(0), "{err}\n{out}");
    assert!(out.contains("[charts] would write") && out.contains("decode.svg") && out.contains("prefill.svg"), "{out}");
    assert!(out.contains("release-history.svg") && out.contains("[readme] would update"), "{out}");
    assert!(out.contains("[lint] would run recipe lint") && out.ends_with("[ship] dry-run\n"), "{out}");
    assert!(!out.contains("ttft.svg"), "{out}");
    assert_eq!(std::fs::read_to_string(repo.join("README.md")).unwrap(), before);
    assert!(!repo.join("docs/img").exists());
}

#[test]
fn ship_writes_the_charts_and_the_numbers_block() {
    let (_tmp, repo) = fixture(true);
    let (code, out, err) =
        sonde_llm(&["release", "ship", "--repo", s(&repo), "--receipt", s(&repo.join("bench/receipt.json"))]);
    assert_eq!(code, Some(0), "{err}\n{out}");
    assert!(out.contains("RECIPE_LINT_OK") && out.contains("[ship] ok"), "{out}");
    let img = repo.join("docs/img");
    assert!(img.join("decode.svg").is_file());
    assert!(img.join("decode-light.svg").is_file());
    assert!(img.join("prefill.svg").is_file());
    assert!(img.join("release-history.svg").is_file());
    assert!(img.join("release-history-wide.svg").is_file());
    assert!(img.join("release-history-wide.png").is_file());
    assert!(!img.join("ttft.svg").exists());
    let readme = std::fs::read_to_string(repo.join("README.md")).unwrap();
    assert!(readme.contains("variant=base") && readme.contains("receipt=bench/receipt.json"), "{readme}");
    assert!(readme.contains("receipt sha256 `") && !readme.contains("Kept until ship"), "{readme}");
}

#[test]
fn lint_failure_is_exit_one_after_the_writes() {
    let (_tmp, repo) = fixture(false);
    let readme = repo.join("README.md");
    let mut text = std::fs::read_to_string(&readme).unwrap();
    text.push_str("\nA robust line.\n");
    std::fs::write(&readme, text).unwrap();
    let (code, out, err) =
        sonde_llm(&["release", "ship", "--repo", s(&repo), "--receipt", s(&repo.join("bench/receipt.json"))]);
    assert_eq!(code, Some(1), "{err}\n{out}");
    assert!(out.contains("mannered word") && out.contains("[ship] lint failed"), "{out}");
    assert!(out.contains("[history] skipped"), "{out}");
    assert!(repo.join("docs/img/decode.svg").is_file());
    assert!(!repo.join("docs/img/release-history.svg").exists());
}
