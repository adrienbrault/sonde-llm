//! `sonde-llm recipe lint`: the checks a public recipe repository runs before every commit, as data instead of a
//! copied script. Prose (the same rules as the recipe repositories' `check-prose.sh`: evaluative or promotional
//! words, exclamation marks, questions in running text), recipe card images whose names match their sha256, card
//! images the README no longer shows, managed-block markers, scaffold text still to write, and an SPDX licence for
//! every file under `patches/` and `docker/` (see [`super::spdx`]).

use std::path::{Path, PathBuf};

use regex::Regex;
use sha2::{Digest, Sha256};

use super::{blocks, spdx};

const WORDS: &str = include_str!("../../assets/recipe/prose-words.txt");
/// Text `recipe init` leaves for the author to replace.
pub const PLACEHOLDER: &str = "_To write";
/// A line carrying this keeps a flagged word (a quoted error string, a proper name).
const PROSE_OK: &str = "prose-ok:";
const CARD_DIR: &str = "docs/img";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    /// Relative to the repository, `/`-separated.
    pub file: String,
    /// 1-based; 0 for a finding about a whole file.
    pub line: usize,
    pub rule: &'static str,
    pub detail: String,
    /// The offending line, when there is one.
    pub text: String,
}

impl std::fmt::Display for Finding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}: {}", self.file, self.line, self.rule)?;
        if !self.detail.is_empty() {
            write!(f, ": {}", self.detail)?;
        }
        if !self.text.is_empty() {
            write!(f, "  |  {}", self.text)?;
        }
        Ok(())
    }
}

static RULES: std::sync::LazyLock<Rules> = std::sync::LazyLock::new(Rules::new);

struct Rules {
    words: Regex,
    bang: Regex,
    bang_end: Regex,
    question: Regex,
    code_question: Regex,
    link_definition: Regex,
    card_ref: Regex,
}

impl Rules {
    fn new() -> Self {
        let words: Vec<&str> = WORDS.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
        let re = |s: &str| Regex::new(s).expect("built-in lint pattern");
        Rules {
            words: re(&format!("(^|[^A-Za-z/_.-])({})([^A-Za-z/_-]|$)", words.join("|"))),
            bang: re(r"(^|[^!=\[])![^=\[]"),
            bang_end: re(r"![[:space:]]*$"),
            question: re(r"\?([[:space:]]|\*|$)"),
            code_question: re(r"`[^`]*\?[^`]*`"),
            link_definition: re(r"^\[[A-Za-z0-9_-]+\]: "),
            card_ref: re(r"docs/img/recipe-card-([0-9A-Za-z]*)\.png"),
        }
    }
}

/// The prose files `check-prose.sh` reads by default: README.md, THIRD_PARTY.md and docs/*.md (not recursive).
pub fn default_files(root: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = ["README.md", "THIRD_PARTY.md"].iter().map(|f| root.join(f)).collect();
    let mut docs: Vec<PathBuf> = std::fs::read_dir(root.join("docs"))
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x == "md"))
        .collect();
    docs.sort();
    files.extend(docs);
    files.into_iter().filter(|p| p.is_file()).collect()
}

/// Prose and placeholder findings in one Markdown text. Lines inside code fences (a line starting with three
/// backticks toggles one), lines carrying `prose-ok:`, reference link definitions and SPDX headers are not read for
/// prose.
pub fn prose(file: &str, text: &str) -> Vec<Finding> {
    let rules = &*RULES;
    let mut out = Vec::new();
    let mut fence = false;
    for (i, line) in text.lines().enumerate() {
        let finding =
            |rule, detail: String| Finding { file: file.into(), line: i + 1, rule, detail, text: line.into() };
        if line.starts_with("```") {
            fence = !fence;
            continue;
        }
        if line.contains(PLACEHOLDER) {
            out.push(finding("placeholder", "scaffold text still to write".into()));
        }
        // Managed-block markers and SPDX headers are syntax (often an HTML comment, `<!--`), checked elsewhere.
        if fence
            || line.contains(PROSE_OK)
            || spdx::is_header_line(line)
            || rules.link_definition.is_match(line)
            || blocks::is_marker(line)
        {
            continue;
        }
        let lc = line.to_ascii_lowercase();
        if let Some(c) = rules.words.captures(&lc) {
            out.push(finding("mannered word", c[2].to_string()));
        }
        if rules.bang.is_match(line) || rules.bang_end.is_match(line) {
            out.push(finding("exclamation mark", String::new()));
        }
        if !line.starts_with('|')
            && !line.starts_with("    ")
            && !rules.code_question.is_match(line)
            && rules.question.is_match(line)
        {
            out.push(finding("question in running text", String::new()));
        }
    }
    out
}

/// Card and managed-block findings for a recipe README at `root/README.md`: every `docs/img/recipe-card-<hex>.png`
/// it links exists and is named by the first eight hex digits of its sha256; no other card image sits in docs/img
/// (a README change replaces its card and removes the old file, so a cached image never lingers); the managed
/// blocks' markers parse.
pub fn cards_and_blocks(root: &Path, readme: &str) -> Vec<Finding> {
    let rules = &*RULES;
    let mut out = Vec::new();
    let mut linked = Vec::new();
    for (i, line) in readme.lines().enumerate() {
        for c in rules.card_ref.captures_iter(line) {
            let name = format!("recipe-card-{}.png", &c[1]);
            let finding = |detail: String| Finding {
                file: "README.md".into(),
                line: i + 1,
                rule: "card",
                detail,
                text: line.into(),
            };
            linked.push(name.clone());
            let hex = &c[1];
            if hex.len() != 8 || !hex.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
                out.push(finding(format!("{name}: a card is named by eight lowercase hex digits of its sha256")));
                continue;
            }
            match std::fs::read(root.join(CARD_DIR).join(&name)) {
                Err(e) => out.push(finding(format!("{CARD_DIR}/{name}: {e}"))),
                Ok(bytes) => {
                    let sha = hex::encode(Sha256::digest(&bytes));
                    if sha[..8] != *hex {
                        out.push(finding(format!(
                            "{CARD_DIR}/{name} has sha256 {}…: rename it recipe-card-{}.png and update the link",
                            &sha[..8],
                            &sha[..8]
                        )));
                    }
                }
            }
        }
    }
    let mut stale: Vec<String> = std::fs::read_dir(root.join(CARD_DIR))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.starts_with("recipe-card-") && n.ends_with(".png") && !linked.contains(n))
        .collect();
    stale.sort();
    out.extend(stale.into_iter().map(|n| Finding {
        file: format!("{CARD_DIR}/{n}"),
        line: 0,
        rule: "stale card",
        detail: "README.md does not show it: delete it in the change that replaced it".into(),
        text: String::new(),
    }));
    if let Err(errors) = blocks::parse(readme) {
        out.extend(errors.into_iter().map(|e| Finding {
            file: "README.md".into(),
            line: e.line,
            rule: "managed block",
            detail: e.message,
            text: readme.lines().nth(e.line - 1).unwrap_or("").into(),
        }));
    }
    out
}

/// Every finding for the repository at `root`, or for `files` (prose and placeholders only) when given.
pub fn lint(root: &Path, files: &[PathBuf]) -> Result<(Vec<Finding>, usize), String> {
    if !root.is_dir() {
        return Err(format!("{}: not a directory", root.display()));
    }
    let explicit = !files.is_empty();
    let files = if explicit { files.to_vec() } else { default_files(root) };
    let mut out = Vec::new();
    for path in &files {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        out.extend(prose(&shown(root, path), &text));
    }
    if !explicit {
        // CLAUDE.md is the agents' text, not published prose: only its placeholders are checked.
        if let Ok(text) = std::fs::read_to_string(root.join("CLAUDE.md")) {
            out.extend(prose("CLAUDE.md", &text).into_iter().filter(|f| f.rule == "placeholder"));
        }
        match std::fs::read_to_string(root.join("README.md")) {
            Ok(readme) => out.extend(cards_and_blocks(root, &readme)),
            Err(e) => out.push(Finding {
                file: "README.md".into(),
                line: 0,
                rule: "readme",
                detail: e.to_string(),
                text: String::new(),
            }),
        }
        out.extend(spdx::findings(root));
    }
    Ok((out, files.len()))
}

fn shown(root: &Path, path: &Path) -> String {
    path.strip_prefix(root).unwrap_or(path).to_string_lossy().replace('\\', "/")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rules_hit(line: &str) -> Vec<&'static str> {
        prose("f.md", line).into_iter().map(|f| f.rule).collect()
    }

    #[test]
    fn prose_rules_match_the_recipe_check() {
        assert_eq!(rules_hit("A robust server."), ["mannered word"]);
        assert_eq!(rules_hit("The cliff, again."), ["mannered word"]);
        assert!(rules_hit("The cliff-edge test.").is_empty());
        assert!(rules_hit("A robust_name in snake case and /cliff/ in a path.").is_empty());
        assert_eq!(rules_hit("It works!"), ["exclamation mark"]);
        assert!(rules_hit("![card](docs/img/x.png) and a != b").is_empty());
        assert_eq!(rules_hit("Does it scale? Yes."), ["question in running text"]);
        assert!(rules_hit("| Is it? | yes |").is_empty());
        assert!(rules_hit("Pass `?model=x` to it.").is_empty());
        assert!(rules_hit("A robust line. prose-ok: quoted error").is_empty());
        assert!(rules_hit("[robust]: https://example.com/robust").is_empty());
        assert_eq!(rules_hit("```\nrobust!\n```\n_To write: x_"), ["placeholder"]);
        assert!(rules_hit("<!-- sonde-llm:numbers:start variant=base -->").is_empty());
        assert_eq!(rules_hit("<!-- a comment -->"), ["exclamation mark"]);
        assert!(rules_hit("<!-- SPDX-License-Identifier: MIT -->").is_empty());
        assert!(rules_hit("  # SPDX-License-Identifier: MIT").is_empty());
        // A sentence that mentions the tag is prose.
        assert_eq!(rules_hit("Each file has an SPDX-License-Identifier: line!"), ["exclamation mark"]);
    }
}
