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
    let (code, out, err) = sonde_llm(&[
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
    // Eleven files and the AGENTS.md symlink.
    assert_eq!(out.lines().filter(|l| l.starts_with("wrote ")).count(), 12, "{out}");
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
    let findings = out.lines().filter(|l| !l.starts_with("RECIPE_LINT_OK"));
    let rules = findings.filter_map(|l| l.split(": ").nth(1)).filter(|r| !r.contains("finding")).map(String::from);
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
        "docs/CHECKPOINT.md",
        "docs/CONFIGURATION.md",
        "scripts/host.env.example",
        ".gitignore",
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
    // The fixed section order, and nothing else at those levels; the licence is the last line, not a section.
    let headings: Vec<&str> = readme.lines().filter(|l| l.starts_with("## ") || l.starts_with("### ")).collect();
    assert_eq!(
        headings,
        [
            "## Numbers",
            "### Quality against BF16",
            "### Serving checks and probes",
            "## Quick start",
            "## Changes, configs, and patches applied",
            "## Progression across served configurations",
            "## Hardware",
            "## Method, caveats and repository map",
        ]
    );
    let at = |s: &str| readme.find(s).unwrap_or_else(|| panic!("{s}"));
    let top = [
        "sonde-llm:card:start",
        "**Goal.**",
        "- **Model**",
        "- **Engine**",
        "- **Window and KV pool**",
        "- **Enabled features**",
        "## Numbers",
    ];
    let top: Vec<usize> = top.into_iter().map(at).collect();
    assert!(top.windows(2).all(|w| w[0] < w[1]), "{top:?}");
    let charts = [at("docs/img/decode.svg"), at("docs/img/prefill.svg"), at("sonde-llm:numbers:start")];
    assert!(at("## Numbers") < charts[0] && charts.windows(2).all(|w| w[0] < w[1]), "{charts:?}");
    assert!(at("## Progression") < at("sonde-llm:progression:start"));
    assert!(readme.lines().last().unwrap().starts_with("Original work in this repository is under the MIT licence"));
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
    // A reference page alone is enough to refuse, before anything is written.
    let other = dir.parent().unwrap().join("other");
    std::fs::create_dir_all(other.join("docs")).unwrap();
    std::fs::write(other.join("docs/CONFIGURATION.md"), "mine\n").unwrap();
    let (code, _, err) = sonde_llm(&["recipe", "init", s(&other), "--name", "X", "--author", "Y"]);
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("docs/CONFIGURATION.md already exist") && err.contains("--force"), "{err}");
    assert_eq!(std::fs::read_dir(&other).unwrap().count(), 1);
    assert_eq!(std::fs::read_to_string(other.join("docs/CONFIGURATION.md")).unwrap(), "mine\n");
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
    // A release note names the newer release; the older one's cannot be read, so it keeps its image tag and is said.
    let note = json!({"schema": "sonde-llm/release-note/v1", "release": "r2", "description": "Faster decode"});
    put_json(&results.join("b/receipt.release.json"), &note);
    std::fs::write(results.join("a/receipt.release.json"), "{").unwrap();
    let args = ["render", "--receipt", s(&receipt), "--readme", s(&readme), "--history-dir", s(&results)];
    let (code, out, err) = sonde_llm(&args);
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(out.contains("progression: 2 receipt(s) of variant `base`"), "{out}");
    assert!(out.contains("progression: unreadable a/receipt.release.json: "), "{out}");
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
    // Labelled by the release note, else the image tag, and dated by the measurement.
    let newer = after.find("| **r2**<br>`26-12-03` |").unwrap();
    let older = after.find("| **2026-12-03**<br>`26-11-30` |").unwrap();
    assert!(newer < older);
    assert!(after.contains("| Receipt | Description |") && after.contains(" | Faster decode |\n"), "{after}");
    assert!(!after.contains("Another recipe") && !after.contains("a/receipt.json"));
    // Idempotent, and the generated text passes the lint (only the scaffold's own placeholders remain).
    sonde_llm(&args);
    assert_eq!(std::fs::read_to_string(&readme).unwrap(), after);
    let (_, rules) = lint_rules(&dir);
    assert!(rules.iter().all(|r| r == "placeholder"), "{rules:?}");
    drop(tmp);
}

/// Rewrites one managed block's body in `text`, keeping its marker attributes, for a sentinel check.
fn set_block(text: &str, name: &str, body: &str) -> String {
    use sonde_llm::recipe::blocks;
    let found = blocks::parse(text).unwrap();
    let b = found.iter().find(|b| b.name == name).unwrap();
    let attrs: Vec<(&str, &str)> = b.attrs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    blocks::replace(text, &found, &[blocks::Update { name, attrs, body: body.into() }])
}

fn block_body(text: &str, name: &str) -> String {
    use sonde_llm::recipe::blocks;
    let found = blocks::parse(text).unwrap();
    let b = found.iter().find(|b| b.name == name).unwrap();
    blocks::body(text, b).join("\n").trim_matches('\n').to_string()
}

#[test]
fn only_rerenders_the_named_blocks_and_keeps_the_others_byte_for_byte() {
    let (tmp, dir, results) = repo();
    let readme = dir.join("README.md");
    let receipt = results.join("b/receipt.json");
    let full = ["render", "--receipt", s(&receipt), "--readme", s(&readme), "--history-dir", s(&results)];
    assert_eq!(sonde_llm(&full).0, Some(0));
    let rendered = std::fs::read_to_string(&readme).unwrap();
    let numbers = block_body(&rendered, "numbers");
    let progression = block_body(&rendered, "progression");
    let card = block_body(&rendered, "card");
    let sentinel = set_block(
        &set_block(&set_block(&rendered, "card", "OLD CARD"), "numbers", "OLD NUMBERS"),
        "progression",
        "OLD PROGRESSION",
    );
    std::fs::write(&readme, &sentinel).unwrap();

    // Only the card is rewritten; the other two blocks and every line outside stay as written.
    let (code, out, err) = sonde_llm(&["render", "--receipt", s(&receipt), "--readme", s(&readme), "--only", "card"]);
    assert_eq!(code, Some(0), "{out}{err}");
    assert!(out.contains("card: docs/img/") && out.contains("numbers: kept (--only)"), "{out}");
    assert!(out.contains("progression: kept (--only)"), "{out}");
    let after = std::fs::read_to_string(&readme).unwrap();
    assert_eq!(block_body(&after, "card"), card);
    assert_eq!(block_body(&after, "numbers"), "OLD NUMBERS");
    assert_eq!(block_body(&after, "progression"), "OLD PROGRESSION");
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
    assert_eq!(outside(&sentinel), outside(&after));

    // Comma-separated names: the numbers/progression come back; the card sentinel does not.
    std::fs::write(&readme, &sentinel).unwrap();
    let (code, out, err) = sonde_llm(&[
        "render",
        "--receipt",
        s(&receipt),
        "--readme",
        s(&readme),
        "--history-dir",
        s(&results),
        "--only",
        "numbers,progression",
    ]);
    assert_eq!(code, Some(0), "{out}{err}");
    let after = std::fs::read_to_string(&readme).unwrap();
    assert_eq!(block_body(&after, "card"), "OLD CARD");
    assert_eq!(block_body(&after, "numbers"), numbers);
    assert_eq!(block_body(&after, "progression"), progression);

    // Refusals write nothing.
    let before = std::fs::read_to_string(&readme).unwrap();
    let refused = |args: &[&str], why: &str| {
        let (code, _, err) = sonde_llm(args);
        assert_eq!(code, Some(2), "{err}");
        assert!(err.contains(why), "{err}");
        assert_eq!(std::fs::read_to_string(&readme).unwrap(), before);
    };
    let base = ["render", "--receipt", s(&receipt), "--readme", s(&readme)];
    let with = |flag: &'static str, value: &'static str| {
        let mut args = base.to_vec();
        args.extend([flag, value]);
        args
    };
    refused(&with("--only", "bogus"), "is not one of");
    refused(&with("--only", "progression"), "needs --history-dir");
    // A README without the named block is refused, not silently left alone.
    let cardless = before.lines().filter(|l| !l.contains("sonde-llm:card:")).collect::<Vec<_>>().join("\n") + "\n";
    std::fs::write(&readme, &cardless).unwrap();
    let (code, _, err) = sonde_llm(&with("--only", "card"));
    assert_eq!(code, Some(2));
    assert!(err.contains("which the README does not have"), "{err}");
    std::fs::write(&readme, &before).unwrap();

    // A variant switch needs every block, so --only cannot carry it.
    let mut lora = sample();
    lora["recipe"]["variant"] = json!("lora");
    let lora_path = tmp.path().join("lora.json");
    put_json(&lora_path, &lora);
    let switch = ["render", "--receipt", s(&lora_path), "--readme", s(&readme), "--force", "--only", "card"];
    refused(&switch, "cannot take --only");
}

#[test]
fn render_readme_appends_declared_legacy_summaries_under_the_progression() {
    let (_tmp, dir, results) = repo();
    put_json(
        &results.join("legacy/old.json"),
        &json!({
            "schema": "sonde-llm/legacy-summary/v1", "model": sample()["recipe"]["model"].clone(),
            "measured_utc": "2026-11-01T10:00:00Z", "release": "r0", "description": "Copied by hand",
            "floor": [{"concurrency": 1, "decode_aggregate_tok_s": 70.0, "ttft_s_p50": 0.5}],
            "prefill_tok_s": 8000.0
        }),
    );
    let readme = dir.join("README.md");
    let receipt = results.join("b/receipt.json");
    let args = ["render", "--receipt", s(&receipt), "--readme", s(&readme), "--history-dir", s(&results)];
    let (code, out, err) = sonde_llm(&args);
    assert_eq!(code, Some(0), "{out}{err}");
    let rendered = std::fs::read_to_string(&readme).unwrap();
    let progression = block_body(&rendered, "progression");
    assert!(
        progression.contains("<summary>Earlier measurements, before qualification receipts (1)</summary>"),
        "{progression}"
    );
    assert!(
        progression.contains("| **r0**<br>`26-11-01` |") && progression.contains("| — | Copied by hand |"),
        "{progression}"
    );
    // Idempotent, and the generated legacy table does not wake the prose or evidence rules.
    sonde_llm(&args);
    assert_eq!(std::fs::read_to_string(&readme).unwrap(), rendered);
    let (_, rules) = lint_rules(&dir);
    assert!(rules.iter().all(|r| r == "placeholder"), "{rules:?}");
}

#[test]
fn a_legacy_summary_never_satisfies_the_declared_receipt() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::create_dir_all(dir.join("bench")).unwrap();
    let legacy = json!({
        "schema": "sonde-llm/legacy-summary/v1", "model": "example/Model-27B",
        "measured_utc": "2026-11-01T10:00:00Z", "floor": []
    });
    put_json(&dir.join("bench/old.json"), &legacy);
    let sha = hex::encode(Sha256::digest(std::fs::read(dir.join("bench/old.json")).unwrap()));
    std::fs::write(
        dir.join("README.md"),
        format!(
            "# T\n\n<!-- sonde-llm:numbers:start receipt=bench/old.json -->\nreceipt sha256 `{}`\n\
             <!-- sonde-llm:numbers:end -->\n",
            &sha[..8]
        ),
    )
    .unwrap();
    let (code, out, _) = sonde_llm(&["recipe", "lint", s(dir)]);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("evidence: receipt=bench/old.json: bench/old.json is not a receipt"), "{out}");
}

/// An SVG with the stamp attributes slice E writes on its root element.
fn stamped_svg(receipt: Option<&str>, build: Option<&str>) -> String {
    let mut attrs = String::new();
    if let Some(r) = receipt {
        attrs.push_str(&format!(" data-sonde-llm-receipt=\"{r}\""));
    }
    if let Some(b) = build {
        attrs.push_str(&format!(" data-sonde-llm-build=\"{b}\""));
    }
    format!(r#"<svg xmlns="http://www.w3.org/2000/svg"{attrs}><title>chart</title><rect width="1" height="1"/></svg>"#)
}

#[test]
fn lint_checks_chart_stamps_against_the_declared_receipt() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::create_dir_all(dir.join("docs/img")).unwrap();
    let bytes = serde_json::to_vec_pretty(&sample()).unwrap();
    std::fs::create_dir_all(dir.join("bench")).unwrap();
    std::fs::write(dir.join("bench/receipt.json"), &bytes).unwrap();
    let hex_sha = hex::encode(Sha256::digest(&bytes));
    let correct = format!("sha256:{hex_sha}");
    std::fs::write(dir.join("docs/img/decode.svg"), stamped_svg(Some(&correct), Some("0.1.0-abc"))).unwrap();
    let stale = format!("sha256:{}", "ab".repeat(32));
    std::fs::write(dir.join("docs/img/prefill.svg"), stamped_svg(Some(&stale), Some("0.1.0-abc"))).unwrap();
    std::fs::write(dir.join("docs/img/ttft.svg"), stamped_svg(None, Some("0.1.0-abc"))).unwrap();
    let readme = format!(
        "# T\n\n![decode](docs/img/decode.svg)\n<img src=\"docs/img/prefill.svg\" alt=\"prefill\">\n\
         ![ttft](docs/img/ttft.svg)\n![gone](docs/img/gone.svg)\n\n\
         <!-- sonde-llm:numbers:start receipt=bench/receipt.json -->\nreceipt sha256 `{}`\n\
         <!-- sonde-llm:numbers:end -->\n",
        &hex_sha[..8]
    );
    std::fs::write(dir.join("README.md"), &readme).unwrap();
    let lint = || sonde_llm(&["recipe", "lint", s(dir)]);

    let (code, out, _) = lint();
    assert_eq!(code, Some(1), "{out}");
    // The correctly stamped chart is no finding.
    assert!(!out.lines().any(|l| l.contains("chart:") && l.contains("decode.svg")), "{out}");
    assert!(
        out.lines().any(|l| l.starts_with("README.md:4: chart: docs/img/prefill.svg: data-sonde-llm-receipt is")),
        "{out}"
    );
    assert!(
        out.lines().any(|l| l.starts_with("README.md:5: chart: docs/img/ttft.svg: no data-sonde-llm-receipt stamp")),
        "{out}"
    );
    assert!(out.lines().any(|l| l.starts_with("README.md:6: chart: docs/img/gone.svg: ")), "{out}");
    // The build is provenance, printed and not compared.
    assert!(
        out.contains(
            "charts: 4 shown, 1 stamped for the declared receipt, 1 stamped with another receipt, 1 unstamped, \
             1 unreadable; renderer build(s) 0.1.0-abc"
        ),
        "{out}"
    );

    // Regenerated from the declared receipt, every chart passes — including a history chart stamped with data-source-sha256.
    std::fs::write(dir.join("docs/img/prefill.svg"), stamped_svg(Some(&correct), Some("0.1.0-abc"))).unwrap();
    std::fs::write(
        dir.join("docs/img/ttft.svg"),
        format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" data-source-sha256="spec=sha256:{} row1={correct}"><rect width="1" height="1"/></svg>"#,
            "cd".repeat(32)
        ),
    )
    .unwrap();
    std::fs::write(dir.join("docs/img/gone.svg"), stamped_svg(Some(&correct), Some("0.1.0-abc"))).unwrap();
    let (code, out, _) = lint();
    assert_eq!(code, Some(0), "{out}");
    assert!(out.contains("charts: 4 shown, 4 stamped for the declared receipt"), "{out}");

    // A history chart whose data-source-sha256 omits the declared receipt is flagged stale.
    std::fs::write(
        dir.join("docs/img/ttft.svg"),
        format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" data-source-sha256="spec=sha256:{} row1={stale}"><rect width="1" height="1"/></svg>"#,
            "cd".repeat(32)
        ),
    )
    .unwrap();
    let (code, out, _) = lint();
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("data-source-sha256 does not include the declared receipt"), "{out}");

    // Without receipt=, charts are not checked: a stale stamp is no finding and the summary says so.
    std::fs::write(dir.join("docs/img/decode.svg"), stamped_svg(Some(&stale), Some("0.1.0-abc"))).unwrap();
    std::fs::write(dir.join("README.md"), readme.replace(" receipt=bench/receipt.json", "")).unwrap();
    let (code, out, _) = lint();
    assert_eq!(code, Some(0), "{out}");
    assert!(out.contains("charts were not checked"), "{out}");
}

#[test]
fn lint_traces_serving_numbers_in_readme_bullets_to_the_declared_receipt() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let bytes = serde_json::to_vec_pretty(&sample()).unwrap();
    std::fs::create_dir_all(dir.join("bench")).unwrap();
    std::fs::write(dir.join("bench/receipt.json"), &bytes).unwrap();
    let sha = hex::encode(Sha256::digest(&bytes));
    let readme = format!(
        "# T\n\n\
         - **Decode** 84.9 tok/s at one stream and 228.6 tok/s at four.\n\
         - **Prefill** 9.09k tok/s with 0.41 s TTFT.\n\
         - **Linked** 999 tok/s ([receipt](bench/receipt.json)).\n\
         - **Escaped** 999 tok/s prose-ok: copied from elsewhere.\n\
         - **Untraced** 123 tok/s.\n\
         - **Window** 128K tokens.\n\n\
         <!-- sonde-llm:numbers:start receipt=bench/receipt.json -->\nreceipt sha256 `{}`\n\
         <!-- sonde-llm:numbers:end -->\n",
        &sha[..8]
    );
    std::fs::write(dir.join("README.md"), &readme).unwrap();
    let lint = || sonde_llm(&["recipe", "lint", s(dir)]);

    let (code, out, _) = lint();
    assert_eq!(code, Some(1), "{out}");
    // Values at the printed precision are traced; a JSON link and prose-ok exempt their lines.
    assert!(out.contains("numbers: 4 traced, 2 untraced"), "{out}");
    assert!(
        out.contains("README.md:7: number: 123 tok/s is not a value the declared receipt renders (nearest: "),
        "{out}"
    );
    assert!(
        out.contains(
            "README.md:8: number: 128K is not a value the declared receipt renders (it renders no context depths)"
        ),
        "{out}"
    );
    assert_eq!(out.lines().filter(|l| l.contains(": number:")).count(), 2, "{out}");

    // Fixed, every number traces; without receipt= the numbers were not traced (and nothing is found).
    std::fs::write(
        dir.join("README.md"),
        readme.replace("123 tok/s", "84.9 tok/s").replace("128K tokens.", "128K tokens. prose-ok: not a receipt value"),
    )
    .unwrap();
    let (code, out, _) = lint();
    assert_eq!(code, Some(0), "{out}");
    assert!(out.contains("numbers: 5 traced"), "{out}");
    std::fs::write(dir.join("README.md"), readme.replace(" receipt=bench/receipt.json", "")).unwrap();
    let (code, out, _) = lint();
    assert_eq!(code, Some(0), "{out}");
    assert!(out.contains("numbers were not traced"), "{out}");
}

#[test]
fn lint_traces_a_serving_depth_without_the_word_token_and_keeps_other_units_out() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::create_dir_all(dir.join("bench")).unwrap();
    let mut receipt = sample();
    // A prefill rung at 128K is the only depth the receipt renders.
    receipt["cells"][6]["id"] = json!("prefill@128k");
    let bytes = serde_json::to_vec_pretty(&receipt).unwrap();
    std::fs::write(dir.join("bench/receipt.json"), &bytes).unwrap();
    let sha = hex::encode(Sha256::digest(&bytes));
    let readme = format!(
        "# T\n\n\
         1. **Window** 128K.\n\
         2. **Bare depth** 256K served.\n\
         - **Image set** 8K images.\n\n\
         <!-- sonde-llm:numbers:start receipt=bench/receipt.json -->\nreceipt sha256 `{}`\n\
         <!-- sonde-llm:numbers:end -->\n",
        &sha[..8]
    );
    std::fs::write(dir.join("README.md"), &readme).unwrap();

    let (code, out, _) = sonde_llm(&["recipe", "lint", s(dir)]);
    assert_eq!(code, Some(1), "{out}");
    // The window/depth nouns are serving vocabulary, so the K value is traced or found, never skipped.
    assert!(out.contains("numbers: 1 traced, 1 untraced"), "{out}");
    assert!(out.contains("README.md:4: number: 256K is not a value the declared receipt renders"), "{out}");
    assert!(!out.contains("128K is not a value"), "the 128K rung is traced: {out}");
    assert!(!out.contains("8K is not a value"), "a non-serving K value stays out: {out}");
}

#[test]
fn lint_exempts_a_bullet_that_links_in_repo_evidence_reference_style() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::create_dir_all(dir.join("bench")).unwrap();
    let bytes = serde_json::to_vec_pretty(&sample()).unwrap();
    std::fs::write(dir.join("bench/receipt.json"), &bytes).unwrap();
    let sha = hex::encode(Sha256::digest(&bytes));
    let readme = format!(
        "# T\n\n\
         - **X** 888 tok/s ([receipt][r]).\n\
         - **Bad** 888 tok/s.\n\n\
         <!-- sonde-llm:numbers:start receipt=bench/receipt.json -->\nreceipt sha256 `{}`\n\
         <!-- sonde-llm:numbers:end -->\n\n\
         [r]: bench/receipt.json\n",
        &sha[..8]
    );
    std::fs::write(dir.join("README.md"), &readme).unwrap();

    let (code, out, _) = sonde_llm(&["recipe", "lint", s(dir)]);
    assert_eq!(code, Some(1), "{out}");
    // Only the line without evidence is traced.
    assert!(out.contains("numbers: 0 traced, 1 untraced"), "{out}");
    assert!(out.lines().any(|l| l.starts_with("README.md:4: number: 888 tok/s")), "{out}");
    assert!(!out.lines().any(|l| l.starts_with("README.md:3: number:")), "{out}");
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
    assert!(lines.last().unwrap().starts_with("recipe lint: 5 finding(s); evidence: "), "{out}");
    // Fixed, it passes.
    std::fs::remove_file(img.join("recipe-card-00000000.png")).unwrap();
    std::fs::remove_file(img.join("recipe-card-11111111.png")).unwrap();
    std::fs::write(dir.join("README.md"), readme.replace("![old](docs/img/recipe-card-00000000.png)\n", "")).unwrap();
    std::fs::write(dir.join("docs/NOTES.md"), "A measured result.\n").unwrap();
    let (code, out, _) = sonde_llm(&["recipe", "lint", s(dir)]);
    assert_eq!(code, Some(0));
    let out = out.trim();
    assert!(
        out.starts_with(
            "RECIPE_LINT_OK (2 prose file(s); evidence: no receipt= on the numbers block (its receipt \
                         hash is not verified)"
        ) && out.ends_with("0 evidence link(s))"),
        "{out}"
    );
}

#[test]
fn code_in_link_text_is_a_readme_rule_and_applies_to_named_files() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::create_dir_all(dir.join("docs")).unwrap();
    let line = "Start it with [`scripts/serve.sh`](scripts/serve.sh); the `--port` flag is in the [launcher](x.sh).\n";
    std::fs::write(dir.join("README.md"), format!("# T\n\n{line}")).unwrap();
    std::fs::write(dir.join("docs/CONFIGURATION.md"), format!("# Configuration\n\n{line}")).unwrap();
    let (code, out, _) = sonde_llm(&["recipe", "lint", s(dir)]);
    assert_eq!(code, Some(1), "{out}");
    // A reference page may name a file in code; the README may not.
    let found: Vec<&str> = out.lines().filter(|l| l.contains(": code in link text: ")).collect();
    assert_eq!(found.len(), 1, "{out}");
    assert!(
        found[0].starts_with("README.md:3: code in link text: [`scripts/serve.sh`] renders as a code pill"),
        "{out}"
    );
    // --file reads every file it names for it.
    let (code, out, _) = sonde_llm(&["recipe", "lint", s(dir), "--file", s(&dir.join("docs/CONFIGURATION.md"))]);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.starts_with("docs/CONFIGURATION.md:3: code in link text: [`scripts/serve.sh`]"), "{out}");
    // Plain link text passes.
    std::fs::write(
        dir.join("README.md"),
        format!("# T\n\n{}", line.replace("[`scripts/serve.sh`]", "[scripts/serve.sh]")),
    )
    .unwrap();
    let (code, out, _) = sonde_llm(&["recipe", "lint", s(dir)]);
    assert_eq!(code, Some(0), "{out}");
}

/// A recipe whose README numbers block declares its receipt and two named KL reports, rendered from that receipt,
/// and links the receipt (quoting its hash) and one KL report.
fn evidence_repo() -> (tempfile::TempDir, std::path::PathBuf, String) {
    let (tmp, dir, _) = repo();
    std::fs::write(dir.join("CLAUDE.md"), "# Agents\n\nThe recipe's working notes.\n").unwrap();
    std::fs::write(dir.join("THIRD_PARTY.md"), "# Third-party components\n\nNone.\n").unwrap();
    for page in ["CHECKPOINT", "CONFIGURATION"] {
        std::fs::write(dir.join(format!("docs/{page}.md")), "# Reference\n\nWritten.\n").unwrap();
    }
    let mut receipt = sample();
    let kl = |name: &str| {
        json!({"name": name, "status": "PASS", "reference_model": format!("ref-{name}"), "candidate_model": "cand",
               "corpus_sha256": "sha256:00", "top_logprobs": 20, "thresholds": {"max_kl": 0.05}, "positions": 1800,
               "uncovered": 0, "mean_kl": 0.0123, "p95_kl": 0.05, "top1_agreement": 0.971, "top5_agreement": 0.93})
    };
    receipt["kl_reports"] = json!([kl("bf16"), kl("bf16-kv")]);
    put_json(&dir.join("bench/receipt.json"), &receipt);
    put_json(&dir.join("bench/kl-bf16.json"), &json!({"schema": "sonde-llm/kl-compare/v1"}));
    let sha = hex::encode(Sha256::digest(std::fs::read(dir.join("bench/receipt.json")).unwrap()));
    let readme = format!(
        "# Example on two GPUs\n\n<!-- sonde-llm:numbers:start receipt=bench/receipt.json kl=bf16,bf16-kv -->\n\
         <!-- sonde-llm:numbers:end -->\n\nThe numbers come from the [receipt sha256 {}](bench/receipt.json); the \
         [BF16 comparison](bench/kl-bf16.json) holds its positions.\n",
        &sha[..8]
    );
    std::fs::write(dir.join("README.md"), readme).unwrap();
    let (receipt, readme) = (dir.join("bench/receipt.json"), dir.join("README.md"));
    let (code, out, err) = sonde_llm(&["render", "--receipt", s(&receipt), "--readme", s(&readme)]);
    assert_eq!(code, Some(0), "{out}{err}");
    let rendered = std::fs::read_to_string(&readme).unwrap();
    (tmp, dir, rendered)
}

#[test]
fn lint_checks_the_declared_evidence_and_the_evidence_links() {
    let (_tmp, dir, readme) = evidence_repo();
    // Rendering kept the declarations and wrote both KL rows.
    assert!(
        readme.contains("<!-- sonde-llm:numbers:start variant=base receipt=bench/receipt.json kl=bf16,bf16-kv -->")
    );
    assert!(readme.contains("| bf16 | ref-bf16 | 0.0123 | 97.10 % | PASS |"), "{readme}");
    let (code, out, _) = sonde_llm(&["recipe", "lint", s(&dir)]);
    assert_eq!(code, Some(0), "{out}");
    let sha = hex::encode(Sha256::digest(std::fs::read(dir.join("bench/receipt.json")).unwrap()));
    let receipts = format!("receipt bench/receipt.json (sha256 {}), KL reports bf16, bf16-kv", &sha[..8]);
    assert!(
        out.starts_with("RECIPE_LINT_OK (")
            && out.contains(&receipts)
            && out.trim_end().ends_with("2 evidence link(s))"),
        "{out}"
    );
    let lint = || sonde_llm(&["recipe", "lint", s(&dir)]);
    let edit = |from: &str, to: &str| std::fs::write(dir.join("README.md"), readme.replace(from, to)).unwrap();

    // A declared KL report the receipt does not carry.
    edit("kl=bf16,bf16-kv", "kl=bf16,bf16-kv,fp8-kv");
    let (code, out, _) = lint();
    assert_eq!(code, Some(1), "{out}");
    assert!(
        out.contains(": evidence: kl=bf16,bf16-kv,fp8-kv: bench/receipt.json carries no KL report fp8-kv (it carries bf16, bf16-kv)"),
        "{out}"
    );
    // A link to a KL report that is not there.
    edit("(bench/kl-bf16.json)", "(bench/kl-gone.json)");
    let (code, out, _) = lint();
    assert_eq!(code, Some(1), "{out}");
    assert!(out.lines().any(|l| l.starts_with("README.md:") && l.contains(": link: bench/kl-gone.json: ")), "{out}");
    // kl= without receipt=.
    edit(" receipt=bench/receipt.json", "");
    assert!(lint().1.contains("kl=bf16,bf16-kv declares KL reports but no receipt=<path>"));
    // Evidence outside the repository: an absolute or escaping receipt=, a receipt symlinked out of the tree, a link
    // that leaves the repository; and a root-relative link to a missing file.
    let outside = dir.parent().unwrap().join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::copy(dir.join("bench/receipt.json"), outside.join("receipt.json")).unwrap();
    let absolute = format!("receipt={}", outside.join("receipt.json").display());
    edit("receipt=bench/receipt.json", &absolute);
    assert!(lint().1.contains(&format!("evidence: {absolute}: an absolute path")), "{}", lint().1);
    edit("receipt=bench/receipt.json", "receipt=../outside/receipt.json");
    let escaped = "evidence: receipt=../outside/receipt.json: ../outside/receipt.json: resolves outside the repository";
    assert!(lint().1.contains(escaped), "{}", lint().1);
    #[cfg(unix)]
    {
        std::fs::write(dir.join("README.md"), &readme).unwrap();
        let real = dir.join("bench/receipt.json");
        std::fs::rename(&real, outside.join("moved.json")).unwrap();
        std::os::unix::fs::symlink(outside.join("moved.json"), &real).unwrap();
        let out = lint().1;
        assert!(
            out.contains("receipt=bench/receipt.json: bench/receipt.json: resolves outside the repository"),
            "{out}"
        );
        std::fs::remove_file(&real).unwrap();
        std::fs::rename(outside.join("moved.json"), &real).unwrap();
    }
    edit("(bench/kl-bf16.json)", "(../outside/receipt.json)");
    assert!(lint().1.contains(": link: ../outside/receipt.json: resolves outside the repository"));
    edit("(bench/kl-bf16.json)", "(/bench/kl-missing.json)");
    assert!(lint().1.contains(": link: /bench/kl-missing.json: "));
    // A wrong hash quoted in another spelling.
    edit(&format!("receipt sha256 {}", &sha[..8]), "receipt SHA-256 deadbeef");
    assert!(lint().1.contains(": hash: [receipt SHA-256 deadbeef] quotes sha256 deadbeef"));
    std::fs::write(dir.join("README.md"), &readme).unwrap();
    assert_eq!(lint().0, Some(0));
    // The receipt changed after the README quoted it: the block's hash and the link's hash both stop matching.
    std::fs::write(dir.join("README.md"), &readme).unwrap();
    let mut bytes = std::fs::read(dir.join("bench/receipt.json")).unwrap();
    bytes.push(b'\n');
    std::fs::write(dir.join("bench/receipt.json"), &bytes).unwrap();
    let (code, out, _) = lint();
    assert_eq!(code, Some(1), "{out}");
    let now = hex::encode(Sha256::digest(&bytes));
    assert!(
        out.contains(&format!(
            "evidence: receipt=bench/receipt.json: the numbers block quotes receipt sha256 {}, bench/receipt.json has {}",
            &sha[..8],
            &now[..8]
        )),
        "{out}"
    );
    assert!(out.contains(&format!(": hash: [receipt sha256 {}] quotes sha256 {}", &sha[..8], &sha[..8])), "{out}");
    // Rendering from another file than the declared receipt, or a receipt without a declared report, is refused.
    let other = dir.join("other-receipt.json");
    put_json(&other, &sample());
    let (code, _, err) = sonde_llm(&["render", "--receipt", s(&other), "--readme", s(&dir.join("README.md"))]);
    assert_eq!(code, Some(2));
    assert!(err.contains("declares receipt=bench/receipt.json"), "{err}");
    edit("receipt=bench/receipt.json", "receipt=other-receipt.json");
    let (code, _, err) = sonde_llm(&["render", "--receipt", s(&other), "--readme", s(&dir.join("README.md"))]);
    assert_eq!(code, Some(2));
    assert!(err.contains("carries no KL report bf16"), "{err}");
    // Nor does it render from a declared receipt outside the repository.
    let moved = outside.join("receipt.json");
    for (declared, why) in [
        ("receipt=../outside/receipt.json", "resolves outside the repository"),
        (absolute.as_str(), "an absolute path"),
    ] {
        edit("receipt=bench/receipt.json", declared);
        let (code, _, err) = sonde_llm(&["render", "--receipt", s(&moved), "--readme", s(&dir.join("README.md"))]);
        assert_eq!(code, Some(2));
        assert!(err.contains(why), "{err}");
    }

    // `--file` lints prose only, and says the evidence went unchecked.
    let (code, out, _) = sonde_llm(&["recipe", "lint", s(&dir), "--file", s(&dir.join("README.md"))]);
    assert_eq!(code, Some(0), "{out}");
    assert!(out.contains("evidence checks did not run (--file lints prose only)"), "{out}");
}
