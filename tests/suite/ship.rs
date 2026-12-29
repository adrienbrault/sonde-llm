//! `sonde-llm release ship`: charts, the README numbers block, the history chart, then recipe lint.

use std::path::Path;
use std::process::Command;

fn sonde_llm(args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(args).output().unwrap();
    (out.status.code(), String::from_utf8_lossy(&out.stdout).into(), String::from_utf8_lossy(&out.stderr).into())
}

fn s(path: &Path) -> &str {
    path.to_str().unwrap()
}

const RECEIPT: &str = include_str!("../fixtures/sample_receipt.json");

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

const CARD_RECIPE: &str = include_str!("../fixtures/render/card_recipe.json");

#[test]
fn card_recipe_and_card_cmd_end_to_end_via_cli() {
    let (_tmp, repo) = fixture(false);
    let recipe_path = repo.join("card-recipe.json");
    std::fs::write(&recipe_path, CARD_RECIPE).unwrap();

    // Seed a stale card and a README referencing it.
    let img_dir = repo.join("docs/img");
    std::fs::create_dir_all(&img_dir).unwrap();
    let stale = img_dir.join("recipe-card-deadbeef.png");
    std::fs::write(&stale, b"stale").unwrap();
    let readme_path = repo.join("README.md");
    let readme_text = format!(
        "![Recipe card](docs/img/recipe-card-deadbeef.png)\n\n{}",
        std::fs::read_to_string(&readme_path).unwrap()
    );
    std::fs::write(&readme_path, &readme_text).unwrap();

    // Prepare a real PNG for the external command to copy into {card_out}.
    let receipt: sonde_llm::bench::receipt::Receipt = serde_json::from_str(RECEIPT).unwrap();
    let png = sonde_llm::render::card::png_with_theme(&receipt, &[], sonde_llm::render::ThemeChoice::Dark).unwrap();
    let expected_name = sonde_llm::render::card::file_name(&png);
    let src_png = repo.join("out/rendered.png");
    std::fs::create_dir_all(src_png.parent().unwrap()).unwrap();
    std::fs::write(&src_png, &png).unwrap();

    // Dry-run leaves card-recipe.json and README.md untouched and does not run card_cmd.
    let (code, out, err) = sonde_llm(&[
        "release",
        "ship",
        "--repo",
        s(&repo),
        "--receipt",
        s(&repo.join("bench/receipt.json")),
        "--card-recipe",
        s(&recipe_path),
        "--card-cmd",
        "exit 1",
        "--card-out-src",
        s(&src_png),
        "--dry-run",
    ]);
    assert_eq!(code, Some(0), "{err}\n{out}");
    assert!(out.contains("[card-recipe] would update") && out.contains("[card] would run"), "{out}");
    assert_eq!(std::fs::read_to_string(&recipe_path).unwrap(), CARD_RECIPE);
    assert!(stale.is_file());

    // Real run using --card-out-src syncs card-recipe.json, hashes PNG, removes stale card, updates README, lints clean.
    let (code, out, err) = sonde_llm(&[
        "release",
        "ship",
        "--repo",
        s(&repo),
        "--receipt",
        s(&repo.join("bench/receipt.json")),
        "--card-recipe",
        s(&recipe_path),
        "--card-cmd",
        "true",
        "--card-out-src",
        s(&src_png),
    ]);
    assert_eq!(code, Some(0), "{err}\n{out}");
    assert!(out.contains("RECIPE_LINT_OK") && out.contains(&expected_name), "{out}");
    assert!(img_dir.join(&expected_name).is_file());
    assert!(!stale.exists());
    let updated_readme = std::fs::read_to_string(&readme_path).unwrap();
    assert!(updated_readme.contains(&format!("docs/img/{expected_name}")), "{updated_readme}");
    assert!(!updated_readme.contains("recipe-card-deadbeef.png"), "{updated_readme}");
    let updated_recipe: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&recipe_path).unwrap()).unwrap();
    assert_eq!(updated_recipe["many"]["sum"], serde_json::json!(331.7));

    // Also verify {card_out} placeholder works without --card-out-src.
    let cmd = format!("cp '{}' '{{card_out}}'", src_png.display());
    let (code, out, err) = sonde_llm(&[
        "release",
        "ship",
        "--repo",
        s(&repo),
        "--receipt",
        s(&repo.join("bench/receipt.json")),
        "--card-cmd",
        &cmd,
    ]);
    assert_eq!(code, Some(0), "{err}\n{out}");
    assert!(out.contains("RECIPE_LINT_OK") && out.contains(&expected_name), "{out}");
}

#[test]
fn ship_json_auto_discovery_and_cli_override_via_cli() {
    let (_tmp, repo) = fixture(false);
    let recipe_path = repo.join("card-recipe.json");
    std::fs::write(&recipe_path, CARD_RECIPE).unwrap();
    std::fs::write(repo.join("bench/ship.json"), r#"{"card_recipe":"card-recipe.json","theme":"dark"}"#).unwrap();

    // Zero extra flags: bench/ship.json drives card_recipe and theme=dark.
    let (code, out, err) =
        sonde_llm(&["release", "ship", "--repo", s(&repo), "--receipt", s(&repo.join("bench/receipt.json"))]);
    assert_eq!(code, Some(0), "{err}\n{out}");
    assert!(out.contains("[card-recipe] updated") && out.contains("RECIPE_LINT_OK"), "{out}");
    assert!(repo.join("docs/img/decode.svg").is_file());
    assert!(!repo.join("docs/img/decode-light.svg").exists());
    assert!(
        std::fs::read_to_string(repo.join("docs/img/decode.svg")).unwrap().contains(sonde_llm::render::DARK.surface)
    );

    // CLI --theme light overrides bench/ship.json.
    let (code, out, err) = sonde_llm(&[
        "release",
        "ship",
        "--repo",
        s(&repo),
        "--receipt",
        s(&repo.join("bench/receipt.json")),
        "--theme",
        "light",
    ]);
    assert_eq!(code, Some(0), "{err}\n{out}");
    assert!(
        std::fs::read_to_string(repo.join("docs/img/decode.svg")).unwrap().contains(sonde_llm::render::LIGHT.surface)
    );
}

#[test]
fn check_flag_passes_when_fresh_and_exits_one_when_stale() {
    let (_tmp, repo) = fixture(true);
    let recipe_path = repo.join("card-recipe.json");
    std::fs::write(&recipe_path, CARD_RECIPE).unwrap();

    // Ship first.
    let (code, out, err) = sonde_llm(&[
        "release",
        "ship",
        "--repo",
        s(&repo),
        "--receipt",
        s(&repo.join("bench/receipt.json")),
        "--card-recipe",
        s(&recipe_path),
    ]);
    assert_eq!(code, Some(0), "{err}\n{out}");

    // --check passes on freshly shipped repo.
    let (code, out, err) = sonde_llm(&[
        "release",
        "ship",
        "--repo",
        s(&repo),
        "--receipt",
        s(&repo.join("bench/receipt.json")),
        "--card-recipe",
        s(&recipe_path),
        "--check",
    ]);
    assert_eq!(code, Some(0), "{err}\n{out}");
    assert!(out.contains("[ship] check ok"), "{out}");

    // Modify README.md numbers block -> --check exits 1 and leaves README.md untouched.
    let readme_path = repo.join("README.md");
    let saved_readme = std::fs::read_to_string(&readme_path).unwrap();
    let stale_readme = saved_readme.replace("receipt sha256", "receipt stale-sha256");
    assert_ne!(stale_readme, saved_readme);
    std::fs::write(&readme_path, &stale_readme).unwrap();
    let (code, out, err) = sonde_llm(&[
        "release",
        "ship",
        "--repo",
        s(&repo),
        "--receipt",
        s(&repo.join("bench/receipt.json")),
        "--card-recipe",
        s(&recipe_path),
        "--check",
    ]);
    assert_eq!(code, Some(1), "{err}\n{out}");
    assert!(out.contains("[check] stale") && out.contains("README.md") && out.contains("[ship] check failed"), "{out}");
    assert_eq!(std::fs::read_to_string(&readme_path).unwrap(), stale_readme);
    std::fs::write(&readme_path, &saved_readme).unwrap();

    // Modify card-recipe.json -> --check exits 1 and leaves card-recipe.json untouched.
    std::fs::write(&recipe_path, CARD_RECIPE).unwrap();
    let (code, out, err) = sonde_llm(&[
        "release",
        "ship",
        "--repo",
        s(&repo),
        "--receipt",
        s(&repo.join("bench/receipt.json")),
        "--card-recipe",
        s(&recipe_path),
        "--check",
    ]);
    assert_eq!(code, Some(1), "{err}\n{out}");
    assert!(out.contains("card-recipe.json") && out.contains("[ship] check failed"), "{out}");
    assert_eq!(std::fs::read_to_string(&recipe_path).unwrap(), CARD_RECIPE);
}

#[test]
fn render_readme_and_ship_check_stay_in_sync_on_cache_busters() {
    let (_tmp, repo) = fixture(false);
    let readme_path = repo.join("README.md");
    let receipt_path = repo.join("bench/receipt.json");
    let img_dir = repo.join("docs/img");
    // README with card block, non-canonical ?v=/query params, <picture><source srcset>, and an unrelated stamped link.
    std::fs::write(
        &readme_path,
        "# Example recipe\n\
         \n\
         <!-- sonde-llm:card:start -->\n\
         <!-- sonde-llm:card:end -->\n\
         \n\
         <picture>\n\
           <source media=\"(prefers-color-scheme: light)\" srcset=\"docs/img/decode-light.svg?raw=true 1x\">\n\
           <img src=\"docs/img/decode.svg?v=ABCDEF12\" width=\"49%\" />\n\
         </picture>\n\
         \n\
         ![Decode](docs/img/decode.svg?v=1#gh-dark-mode-only)\n\
         ![External](https://example.com/other/docs/img/decode.svg)\n\
         ![Other chart](docs/img/other-chart.png?v=deadbeef)\n\
         \n\
         <!-- sonde-llm:numbers:start receipt=bench/receipt.json -->\n\
         Kept until render.\n\
         <!-- sonde-llm:numbers:end -->\n",
    )
    .unwrap();

    // 1. `render --out --readme` stamps decode.svg and decode-light.svg, preserves unrelated ?v=deadbeef & external URL.
    let (code, out, err) =
        sonde_llm(&["render", "--receipt", s(&receipt_path), "--out", s(&img_dir), "--readme", s(&readme_path)]);
    assert_eq!(code, Some(0), "{err}\n{out}");
    let readme = std::fs::read_to_string(&readme_path).unwrap();
    assert!(readme.contains("docs/img/other-chart.png?v=deadbeef"), "untouched chart clobbered:\n{readme}");
    assert!(readme.contains("https://example.com/other/docs/img/decode.svg)"), "external URL modified:\n{readme}");
    assert!(!readme.contains("?v=1#") && !readme.contains("?v=ABCDEF12") && !readme.contains("?raw=true"), "{readme}");
    assert!(readme.contains("#gh-dark-mode-only)"), "fragment dropped:\n{readme}");

    // 2. `release ship --check` agrees with `render --out --readme` (zero drift).
    let (code, out, err) =
        sonde_llm(&["release", "ship", "--repo", s(&repo), "--receipt", s(&receipt_path), "--check"]);
    assert_eq!(code, Some(0), "{err}\n{out}");
    assert!(out.contains("[ship] check ok"), "{out}");

    // 3. Updating receipt + re-running `render --out --readme` updates ?v= and keeps `ship --check` green.
    let mut updated_receipt: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&receipt_path).unwrap()).unwrap();
    updated_receipt["cells"][0]["decode_tok_s_p50"] = serde_json::json!(91.5);
    std::fs::write(&receipt_path, serde_json::to_string_pretty(&updated_receipt).unwrap()).unwrap();
    let (code, out, err) =
        sonde_llm(&["render", "--receipt", s(&receipt_path), "--out", s(&img_dir), "--readme", s(&readme_path)]);
    assert_eq!(code, Some(0), "{err}\n{out}");
    let readme2 = std::fs::read_to_string(&readme_path).unwrap();
    assert_ne!(readme2, readme, "expected updated cache-buster hash after receipt change");
    assert!(readme2.contains("docs/img/other-chart.png?v=deadbeef"), "{readme2}");
    let (code, out, err) =
        sonde_llm(&["release", "ship", "--repo", s(&repo), "--receipt", s(&receipt_path), "--check"]);
    assert_eq!(code, Some(0), "{err}\n{out}");
    assert!(out.contains("[ship] check ok"), "{out}");
}
