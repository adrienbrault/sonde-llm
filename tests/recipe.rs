//! `recipe init`, `recipe lint` and `render --readme` on synthetic repositories.

use std::path::Path;
use std::process::Command;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn sonde_llm(args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(args).output().unwrap();
    (out.status.code(), String::from_utf8_lossy(&out.stdout).into(), String::from_utf8_lossy(&out.stderr).into())
}

fn sample() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sample_receipt.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn put_json(path: &Path, v: &Value) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, serde_json::to_vec_pretty(v).unwrap()).unwrap();
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// A scaffolded repository plus a results directory holding the sample receipt and an older copy.
fn repo() -> (tempfile::TempDir, std::path::PathBuf, std::path::PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("recipe");
    let (code, _, err) = sonde_llm(&[
        "recipe",
        "init",
        s(&dir),
        "--name",
        "Example on two GPUs",
        "--author",
        "A. Author",
        "--year",
        "2026",
    ]);
    assert_eq!(code, Some(0), "{err}");
    let results = tmp.path().join("results");
    put_json(&results.join("b/receipt.json"), &sample());
    let mut older = sample();
    older["created_utc"] = json!("2026-11-30T08:00:00Z");
    older["cells"][0]["decode_aggregate_tok_s"] = json!(100.0);
    put_json(&results.join("a/receipt.json"), &older);
    let mut sweep: Value = serde_json::from_str(
        &std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sweep_receipt.json"))
            .unwrap(),
    )
    .unwrap();
    sweep["recipe"]["name"] = sample()["recipe"]["name"].clone();
    put_json(&results.join("c/sweep.json"), &sweep);
    let mut other = sample();
    other["recipe"]["name"] = json!("Another recipe");
    other["recipe"]["model"] = json!("other-model");
    put_json(&results.join("d/receipt.json"), &other);
    (tmp, dir, results)
}

fn lint_rules(dir: &Path) -> (Option<i32>, Vec<String>) {
    let (code, out, _) = sonde_llm(&["recipe", "lint", s(dir)]);
    let rules = out.lines().filter_map(|l| l.split(": ").nth(1)).filter(|r| !r.contains("finding")).map(String::from);
    (code, rules.collect())
}

#[test]
fn init_scaffolds_a_repository_that_lint_reports_only_as_unwritten() {
    let (_tmp, dir, _) = repo();
    for f in [
        "README.md",
        "CLAUDE.md",
        "THIRD_PARTY.md",
        "SOURCE-INVENTORY.json",
        "LICENSE",
        "Dockerfile",
        "patches/README.md",
        "scripts/host.env.example",
    ] {
        assert!(dir.join(f).is_file(), "{f}");
    }
    for (f, first) in [
        ("Dockerfile", "# SPDX-License-Identifier: MIT"),
        ("scripts/host.env.example", "# SPDX-License-Identifier: MIT"),
        ("patches/README.md", "<!-- SPDX-License-Identifier: MIT -->"),
    ] {
        assert_eq!(std::fs::read_to_string(dir.join(f)).unwrap().lines().next(), Some(first), "{f}");
    }
    let inventory: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("SOURCE-INVENTORY.json")).unwrap()).unwrap();
    assert_eq!(inventory, json!({"schema": "sonde-llm/source-inventory/v1", "files": []}));
    assert!(
        std::fs::read_to_string(dir.join("THIRD_PARTY.md"))
            .unwrap()
            .contains("| Component | Source | Commit | Licence (SPDX) |")
    );
    assert_eq!(std::fs::read_link(dir.join("AGENTS.md")).unwrap(), Path::new("CLAUDE.md"));
    assert!(std::fs::read_to_string(dir.join("LICENSE")).unwrap().contains("Copyright (c) 2026 A. Author"));
    let readme = std::fs::read_to_string(dir.join("README.md")).unwrap();
    // The fixed section order.
    let order = [
        "## Numbers",
        "## Quick start",
        "## How the configuration fits",
        "## Progression",
        "## Served",
        "## Hardware",
        "## Method",
    ];
    let at: Vec<usize> = order.iter().map(|h| readme.find(h).unwrap_or_else(|| panic!("{h}"))).collect();
    assert!(at.windows(2).all(|w| w[0] < w[1]), "{at:?}");
    assert!(readme.find("sonde-llm:card:start").unwrap() < readme.find("**Goal.**").unwrap());
    // Only the text still to write: the scaffold's own files are stamped, so no licence finding.
    let (code, rules) = lint_rules(&dir);
    assert_eq!(code, Some(1));
    assert!(!rules.is_empty() && rules.iter().all(|r| r == "placeholder"), "{rules:?}");
    assert!(licence_rules(&dir).is_empty());
    // A second init refuses without writing; --force overwrites.
    std::fs::write(dir.join("README.md"), "mine\n").unwrap();
    let (code, _, err) = sonde_llm(&["recipe", "init", s(&dir), "--name", "X", "--author", "Y"]);
    assert_eq!(code, Some(2), "{err}");
    assert_eq!(std::fs::read_to_string(dir.join("README.md")).unwrap(), "mine\n");
    let (code, _, _) = sonde_llm(&["recipe", "init", s(&dir), "--name", "X", "--author", "Y", "--force"]);
    assert_eq!(code, Some(0));
    assert!(std::fs::read_to_string(dir.join("README.md")).unwrap().starts_with("# X\n"));
}

/// The lint's rules other than the scaffold's own placeholders.
fn licence_rules(dir: &Path) -> Vec<String> {
    lint_rules(dir).1.into_iter().filter(|r| r != "placeholder").collect()
}

fn lint_output(dir: &Path) -> String {
    sonde_llm(&["recipe", "lint", s(dir)]).1
}

#[test]
fn every_patch_and_docker_file_needs_an_spdx_header_or_a_listing() {
    let (_tmp, dir, _) = repo();
    let commit = "0123456789abcdef0123456789abcdef01234567";
    let patch = dir.join("patches/0001-a.patch");
    let inventory = dir.join("SOURCE-INVENTORY.json");
    let entries =
        |files: Value| put_json(&inventory, &json!({"schema": "sonde-llm/source-inventory/v1", "files": files}));
    std::fs::write(dir.join("patches/.gitkeep"), "").unwrap();

    // Unstamped and unlisted: the finding says how to fix it.
    std::fs::write(&patch, "--- a/x.py\n+++ b/x.py\n").unwrap();
    assert_eq!(licence_rules(&dir), ["spdx"]);
    let out = lint_output(&dir);
    assert!(out.contains("patches/0001-a.patch:0: spdx: ") && out.contains("SOURCE-INVENTORY.json"), "{out}");

    // A header in the first lines clears it.
    std::fs::write(&patch, "# SPDX-License-Identifier: Apache-2.0\n--- a/x.py\n").unwrap();
    assert!(licence_rules(&dir).is_empty());

    // So does an inventory entry with upstream, full commit and SPDX expression; a short commit does not.
    std::fs::write(&patch, "--- a/x.py\n+++ b/x.py\n").unwrap();
    let entry = |commit: &str| json!({"path": "patches/0001-a.patch", "upstream": "example/engine", "commit": commit, "spdx": "Apache-2.0"});
    entries(json!([entry(commit)]));
    assert!(licence_rules(&dir).is_empty());
    entries(json!([entry("0123abc")]));
    assert_eq!(licence_rules(&dir), ["inventory"]);
    assert!(lint_output(&dir).contains("commit \"0123abc\" is not a full 40- or 64-hex commit"));

    // A THIRD_PARTY.md row with the path, a full commit and an SPDX expression.
    entries(json!([]));
    let third_party = dir.join("THIRD_PARTY.md");
    let table = std::fs::read_to_string(&third_party).unwrap();
    let row = format!("| Engine fix | `patches/0001-a.patch` from example/engine | `{commit}` | `Apache-2.0` |\n");
    std::fs::write(&third_party, format!("{table}{row}")).unwrap();
    assert!(licence_rules(&dir).is_empty());
    std::fs::write(&third_party, format!("{table}{}", row.replace(commit, "0123abc"))).unwrap();
    assert_eq!(licence_rules(&dir), ["spdx"]);
    assert!(lint_output(&dir).contains("lists it without a full commit"));
    std::fs::write(&third_party, &table).unwrap();

    // A `/`-ending inventory path covers every file below it; a path that names nothing is stale.
    std::fs::write(&patch, "# SPDX-License-Identifier: MIT\n").unwrap();
    std::fs::create_dir_all(dir.join("docker/vendor/sub")).unwrap();
    std::fs::write(dir.join("docker/vendor/x.py"), "print()\n").unwrap();
    std::fs::write(dir.join("docker/vendor/sub/y.py"), "print()\n").unwrap();
    assert_eq!(licence_rules(&dir), ["spdx", "spdx"]);
    let vendor = json!({"path": "docker/vendor/", "upstream": "https://example.com/vendor.git", "commit": commit,
                        "spdx": "MIT OR Apache-2.0"});
    entries(json!([vendor.clone()]));
    assert!(licence_rules(&dir).is_empty());
    let gone = json!({"path": "patches/0002-gone.patch", "upstream": "example/engine", "commit": commit,
                      "spdx": "MIT"});
    entries(json!([vendor.clone(), gone]));
    assert_eq!(licence_rules(&dir), ["inventory"]);
    assert!(lint_output(&dir).contains("patches/0002-gone.patch names no file or directory"));
    entries(json!([vendor]));

    // An unknown identifier is `spdx-id` (naming it), not also `spdx`.
    std::fs::write(&patch, "#!/bin/sh\n# SPDX-License-Identifier: Foo\n").unwrap();
    assert_eq!(licence_rules(&dir), ["spdx-id"]);
    assert!(lint_output(&dir).contains("patches/0001-a.patch:2: spdx-id: `Foo` is not a known SPDX licence ID"));
    std::fs::write(&patch, "#!/bin/sh\n# SPDX-License-Identifier: MIT\n").unwrap();

    // An inventory that is not the schema is reported, and lists nothing.
    std::fs::write(&inventory, "{\"schema\": \"other\", \"files\": []}").unwrap();
    assert_eq!(licence_rules(&dir), ["inventory", "spdx", "spdx"]);

    // `--file` lints prose only.
    let (code, out, _) = sonde_llm(&["recipe", "lint", s(&dir), "--file", s(&dir.join("patches/README.md"))]);
    assert_eq!(code, Some(0), "{out}");
}

#[test]
fn listings_cover_original_work_and_odd_layouts() {
    let (_tmp, dir, _) = repo();
    let commit = "0123456789abcdef0123456789abcdef01234567";
    let inventory = dir.join("SOURCE-INVENTORY.json");
    let entries =
        |files: Value| put_json(&inventory, &json!({"schema": "sonde-llm/source-inventory/v1", "files": files}));
    let write = |rel: &str, text: &str| {
        let path = dir.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };

    // Original work that cannot carry a comment: `spdx` alone, file by file (a directory can also hold vendored files).
    write("patches/data/table.json", "{}\n");
    write("patches/data/weights.bin", "\x00\x01");
    assert_eq!(licence_rules(&dir), ["spdx", "spdx"]);
    entries(
        json!([{"path": "patches/data/table.json", "spdx": "MIT"}, {"path": "patches/data/weights.bin", "spdx": "MIT"}]),
    );
    assert!(licence_rules(&dir).is_empty());
    entries(json!([{"path": "patches/", "spdx": "MIT"}]));
    assert_eq!(licence_rules(&dir), ["inventory"]);
    assert!(lint_output(&dir).contains("patches/: original work is listed file by file"));

    // An upstream without a commit, or the reverse, asks for both; a bad `spdx` is `spdx-id`, not also `spdx`.
    entries(json!([{"path": "patches/", "commit": commit, "spdx": "MIT"}]));
    assert_eq!(licence_rules(&dir), ["inventory"]);
    assert!(lint_output(&dir).contains("patches/: `commit` without `upstream`"));
    entries(json!([{"path": "patches/", "upstream": "example/engine", "spdx": "MIT"}]));
    assert_eq!(licence_rules(&dir), ["inventory"]);
    entries(
        json!([{"path": "patches/data/table.json", "spdx": "MIT OR"}, {"path": "patches/data/weights.bin", "spdx": "MIT"}]),
    );
    assert_eq!(licence_rules(&dir), ["spdx-id"]);
    let out = lint_output(&dir);
    assert!(
        out.contains("SOURCE-INVENTORY.json:5: spdx-id: patches/data/table.json: a licence is missing after `OR`"),
        "{out}"
    );

    // Malformed JSON is `inventory`, and lists nothing.
    std::fs::write(&inventory, "{\"schema\": \"sonde-llm/source-inventory/v1\", \"files\": [}").unwrap();
    assert_eq!(licence_rules(&dir), ["inventory", "spdx", "spdx"]);

    // `.` components are normalised before matching and before the stale check.
    let table = json!({"path": "./patches/data/table.json", "spdx": "MIT"});
    let weights = json!({"path": "patches/./data/weights.bin", "spdx": "MIT"});
    entries(json!([table, weights]));
    assert!(licence_rules(&dir).is_empty());
    entries(json!([table, weights, {"path": "patches/./gone.patch", "spdx": "MIT"}]));
    assert_eq!(licence_rules(&dir), ["inventory"]);
    assert!(lint_output(&dir).contains("patches/gone.patch names no file or directory"));
    entries(json!([table, weights]));

    // Comment closers, the 10-line window, and a listing that clears a tag that does not parse.
    write("patches/0001-a.c", "/* SPDX-License-Identifier: MIT */\n");
    write("patches/0002-b.j2", "{# SPDX-License-Identifier: Apache-2.0 #}\n");
    write("patches/0003-c.sh", &format!("{}# SPDX-License-Identifier: MIT\n", "#\n".repeat(10)));
    write("patches/0004-d.sh", "# SPDX-License-Identifier: GPL-2.0-only WITH Nonsense\n");
    assert_eq!(licence_rules(&dir), ["spdx", "spdx-id"]);
    let out = lint_output(&dir);
    assert!(out.contains("patches/0003-c.sh:0: spdx") && out.contains("patches/0004-d.sh:1: spdx-id"), "{out}");
    entries(json!([
        table,
        weights,
        {"path": "patches/0004-d.sh", "upstream": "example/engine", "commit": commit, "spdx": "GPL-2.0-only"},
    ]));
    assert_eq!(licence_rules(&dir), ["spdx"]);

    // THIRD_PARTY.md: a `dir/` prefix covers the files below; emphasis around the licence is formatting.
    write("patches/0003-c.sh", "#!/bin/sh\n# SPDX-License-Identifier: MIT\n");
    write("docker/vendor/x.py", "print()\n");
    write("docker/vendor/sub/y.py", "print()\n");
    assert_eq!(licence_rules(&dir), ["spdx", "spdx"]);
    let third_party = dir.join("THIRD_PARTY.md");
    let table = std::fs::read_to_string(&third_party).unwrap();
    let row = format!("| Vendored helpers | `docker/vendor/` from example/vendor | `{commit}` | **MIT** |\n");
    std::fs::write(&third_party, format!("{table}{row}")).unwrap();
    assert!(licence_rules(&dir).is_empty());
    // The licence is read from the licence column only.
    std::fs::write(&third_party, format!("{table}| MIT | `docker/vendor/` | `{commit}` | _To write_ |\n")).unwrap();
    assert_eq!(licence_rules(&dir), ["spdx", "spdx"]);
    assert!(lint_output(&dir).contains("lists it without an SPDX expression"));
    std::fs::write(&third_party, format!("{table}{row}")).unwrap();

    // A link to a file is checked by its own path; a linked directory is not followed.
    #[cfg(unix)]
    {
        write("outside/x.py", "print()\n");
        std::os::unix::fs::symlink("../outside/x.py", dir.join("docker/link.py")).unwrap();
        std::os::unix::fs::symlink("..", dir.join("docker/loop")).unwrap();
        assert_eq!(licence_rules(&dir), ["spdx"]);
        assert!(lint_output(&dir).contains("docker/link.py:0: spdx"));
    }
}

#[test]
fn readme_blocks_are_rewritten_in_place_and_nothing_else_changes() {
    let (tmp, dir, results) = repo();
    let readme = dir.join("README.md");
    let receipt = results.join("b/receipt.json");
    let before = std::fs::read_to_string(&readme).unwrap();
    let args = ["render", "--receipt", s(&receipt), "--readme", s(&readme), "--history-dir", s(&results)];
    let (code, out, err) = sonde_llm(&args);
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(out.contains("progression: 2 receipt(s) of variant `base`"), "{out}");
    let after = std::fs::read_to_string(&readme).unwrap();
    // Every line outside the blocks is kept, in order.
    let outside = |t: &str| {
        let mut keep = Vec::new();
        let mut inside = false;
        for l in t.lines() {
            if l.starts_with("<!-- sonde-llm:") {
                inside = l.contains(":start");
                continue;
            }
            if !inside {
                keep.push(l.to_string());
            }
        }
        keep
    };
    assert_eq!(outside(&before), outside(&after));
    // The card is named by its hash; the numbers name the receipt; the progression is newest first, one recipe.
    let png = std::fs::read_dir(dir.join("docs/img")).unwrap().next().unwrap().unwrap().path();
    let sha = hex::encode(Sha256::digest(std::fs::read(&png).unwrap()));
    assert_eq!(png.file_name().unwrap().to_str().unwrap(), format!("recipe-card-{}.png", &sha[..8]));
    assert!(after.contains(&format!("](docs/img/recipe-card-{}.png)", &sha[..8])));
    let receipt_sha = hex::encode(Sha256::digest(std::fs::read(&receipt).unwrap()));
    assert!(after.contains(&format!("receipt sha256 `{}`", &receipt_sha[..8])));
    assert!(after.contains("<!-- sonde-llm:numbers:start variant=base -->"));
    let newer = after.find("| 2026-12-03 09:00 |").unwrap();
    let older = after.find("| 2026-11-30 08:00 |").unwrap();
    assert!(newer < older);
    assert!(!after.contains("Another recipe") && !after.contains("a/receipt.json"));
    // Idempotent, and the generated text passes the lint (only the scaffold's own placeholders remain).
    sonde_llm(&args);
    assert_eq!(std::fs::read_to_string(&readme).unwrap(), after);
    let (_, rules) = lint_rules(&dir);
    assert!(rules.iter().all(|r| r == "placeholder"), "{rules:?}");
    drop(tmp);
}

#[test]
fn another_variant_or_an_unpublishable_receipt_is_refused_without_writing() {
    let (tmp, dir, results) = repo();
    let readme = dir.join("README.md");
    let receipt = results.join("b/receipt.json");
    let (code, _, err) = sonde_llm(&["render", "--receipt", s(&receipt), "--readme", s(&readme)]);
    assert_eq!(code, Some(0), "{err}");
    let rendered = std::fs::read_to_string(&readme).unwrap();
    let cards = || std::fs::read_dir(dir.join("docs/img")).unwrap().count();
    assert_eq!(cards(), 1);

    let mut lora = sample();
    lora["recipe"]["variant"] = json!("lora");
    let lora_path = tmp.path().join("lora.json");
    put_json(&lora_path, &lora);
    let (code, _, err) = sonde_llm(&["render", "--receipt", s(&lora_path), "--readme", s(&readme)]);
    assert_eq!(code, Some(2));
    assert!(err.contains("holds variant `base`") && err.contains("variant `lora`"), "{err}");
    // Forcing a switch needs every block re-rendered, the progression included.
    let (code, _, err) = sonde_llm(&["render", "--receipt", s(&lora_path), "--readme", s(&readme), "--force"]);
    assert_eq!(code, Some(2));
    assert!(err.contains("`progression` would be kept"), "{err}");

    let mut unqualified = sample();
    unqualified["gates"][0]["status"] = json!("WARN");
    let warn_path = tmp.path().join("warn.json");
    put_json(&warn_path, &unqualified);
    let (code, _, err) = sonde_llm(&["render", "--receipt", s(&warn_path), "--readme", s(&readme)]);
    assert_eq!(code, Some(2));
    assert!(err.contains("not publishable"), "{err}");
    assert_eq!(std::fs::read_to_string(&readme).unwrap(), rendered);
    assert_eq!(cards(), 1);

    // Allowed, it is labelled; the replaced card is deleted with the change.
    let (code, out, err) =
        sonde_llm(&["render", "--receipt", s(&warn_path), "--readme", s(&readme), "--allow-unpublishable"]);
    assert_eq!(code, Some(0), "{err}");
    assert!(std::fs::read_to_string(&readme).unwrap().contains("**Not publishable:** the gate report is WARN."));
    assert_eq!(cards(), 1, "{out}");
    assert!(out.contains("removed "), "{out}");
}

#[test]
fn malformed_markers_and_a_readme_without_blocks_are_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let readme = tmp.path().join("README.md");
    let receipt = tmp.path().join("r.json");
    put_json(&receipt, &sample());
    std::fs::write(&readme, "# T\n\n<!-- sonde-llm:numbers:start -->\nold\n").unwrap();
    let (code, _, err) = sonde_llm(&["render", "--receipt", s(&receipt), "--readme", s(&readme)]);
    assert_eq!(code, Some(2));
    assert!(err.contains("line 3: `numbers` starts and never ends"), "{err}");
    std::fs::write(&readme, "# T\n").unwrap();
    let (code, _, err) = sonde_llm(&["render", "--receipt", s(&receipt), "--readme", s(&readme)]);
    assert_eq!(code, Some(2));
    assert!(err.contains("no managed blocks"), "{err}");
    assert_eq!(std::fs::read_to_string(&readme).unwrap(), "# T\n");
}

#[test]
fn lint_checks_card_names_stale_cards_and_prose() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let img = dir.join("docs/img");
    std::fs::create_dir_all(&img).unwrap();
    let png = b"\x89PNG\r\n\x1a\nnot really";
    let sha = hex::encode(Sha256::digest(png));
    std::fs::write(img.join(format!("recipe-card-{}.png", &sha[..8])), png).unwrap();
    std::fs::write(img.join("recipe-card-00000000.png"), png).unwrap();
    std::fs::write(img.join("recipe-card-11111111.png"), png).unwrap();
    let readme = format!(
        "# T\n\n![card](docs/img/recipe-card-{}.png)\n![old](docs/img/recipe-card-00000000.png)\n\nA plain line.\n",
        &sha[..8]
    );
    std::fs::write(dir.join("README.md"), &readme).unwrap();
    std::fs::write(dir.join("docs/NOTES.md"), "A robust result!\nDoes it scale? Yes.\n```\nrobust\n```\n").unwrap();
    let (code, out, _) = sonde_llm(&["recipe", "lint", s(dir)]);
    assert_eq!(code, Some(1), "{out}");
    let lines: Vec<&str> = out.lines().collect();
    assert!(
        lines.iter().any(|l| l.starts_with("README.md:4: card: docs/img/recipe-card-00000000.png has sha256")),
        "{out}"
    );
    assert!(lines.iter().any(|l| l.starts_with("docs/img/recipe-card-11111111.png:0: stale card")), "{out}");
    assert!(lines.contains(&"docs/NOTES.md:1: mannered word: robust  |  A robust result!"), "{out}");
    assert!(lines.contains(&"docs/NOTES.md:1: exclamation mark  |  A robust result!"), "{out}");
    assert!(lines.iter().any(|l| l.starts_with("docs/NOTES.md:2: question in running text")), "{out}");
    assert_eq!(lines.last(), Some(&"recipe lint: 5 finding(s)"));
    // Fixed, it passes.
    std::fs::remove_file(img.join("recipe-card-00000000.png")).unwrap();
    std::fs::remove_file(img.join("recipe-card-11111111.png")).unwrap();
    std::fs::write(dir.join("README.md"), readme.replace("![old](docs/img/recipe-card-00000000.png)\n", "")).unwrap();
    std::fs::write(dir.join("docs/NOTES.md"), "A measured result.\n").unwrap();
    let (code, out, _) = sonde_llm(&["recipe", "lint", s(dir)]);
    assert_eq!((code, out.trim()), (Some(0), "RECIPE_LINT_OK (2 prose file(s))"));
}
