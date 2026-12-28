//! `sonde-llm recipe lint`: the checks a public recipe repository runs before every commit, as data instead of a
//! copied script. Prose (the same rules as the recipe repositories' `check-prose.sh`: evaluative or promotional
//! words, exclamation marks, questions in running text), recipe card images whose names match their sha256, card
//! images the README no longer shows, managed-block markers, scaffold text still to write, an SPDX licence for every
//! file under `patches/` and `docker/` (see [`super::spdx`]), the evidence the README declares and links
//! ([`evidence`]), and the README's editorial budgets, including link text set as code ([`code_in_link`]).

use std::path::{Path, PathBuf};

use regex::Regex;
use sha2::{Digest, Sha256};

use super::{blocks, spdx};
use crate::hygiene::Rule;

const WORDS: &str = include_str!("../../assets/recipe/prose-words.txt");
/// Text `recipe init` leaves for the author to replace.
pub const PLACEHOLDER: &str = "_To write";
/// A line carrying this keeps a flagged word (a quoted error string, a proper name).
const PROSE_OK: &str = "prose-ok:";
const CARD_DIR: &str = "docs/img";
/// Editorial budgets for a public recipe `README.md`, calibrated against the ~18 KB DeepSeek visual-showcase bar so
/// incremental releases rewrite in place instead of turning the landing page into an append-only lab diary.
const README_BODY_MAX_BYTES: usize = 24_000;
const README_LINE_MAX_WORDS: usize = 95;
const HOW_IT_FITS_MAX_BULLETS: usize = 7;
const CHANGES_MAX_BULLETS: usize = 6;
const METHOD_CAVEATS_MAX_BULLETS: usize = 6;
const TABLE_CELL_MAX_PCTS: usize = 3;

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
    md_link_inline: Regex,
    md_link_ref: Regex,
    lab_jargon: Regex,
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
            md_link_inline: re(r"\[([^\]]+)\]\([^)]+\)"),
            md_link_ref: re(r"\[([^\]]+)\]\[[^\]]+\]"),
            // Generic shorthand only: a lab's own prefixes and host names come from `--deny-file`, so they never ship.
            lab_jargon: re(r"(?i)(^|[^A-Za-z0-9_])(serve-kit|the owner)([^A-Za-z0-9_-]|$)"),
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

/// Shared CommonMark fenced-code-block tracker (0–3 spaces indent, `>= 3` backticks or tildes, matched closing fence
/// of length `>= opening`).
#[derive(Default)]
struct FenceState(Option<(char, usize)>);

impl FenceState {
    /// Advance by one line. Returns `true` when `line` is an opening/closing fence or sits inside a fenced block.
    fn step(&mut self, line: &str) -> bool {
        let width = indent(line);
        let t = line.trim_start_matches([' ', '\t']);
        let run = |c: char| t.chars().take_while(|x| *x == c).count();
        if let Some((ch, open_len)) = self.0 {
            if width < 4 && run(ch) >= open_len && t[run(ch)..].trim().is_empty() {
                self.0 = None;
            }
            return true;
        }
        if let Some(ch) = t.chars().next().filter(|c| width < 4 && matches!(c, '`' | '~')) {
            let n = run(ch);
            if n >= 3 && !(ch == '`' && t[n..].contains('`')) {
                self.0 = Some((ch, n));
                return true;
            }
        }
        false
    }
}

/// Prose and placeholder findings in one Markdown text. Lines inside fenced code blocks (` ``` ` or `~~~`, up to
/// three spaces indent), lines carrying `prose-ok:`, reference link definitions and SPDX headers are not read for
/// prose.
pub fn prose(file: &str, text: &str) -> Vec<Finding> {
    let rules = &*RULES;
    let mut out = Vec::new();
    let mut fence = FenceState::default();
    for (i, line) in text.lines().enumerate() {
        let finding =
            |rule, detail: String| Finding { file: file.into(), line: i + 1, rule, detail, text: line.into() };
        let in_fence = fence.step(line);
        if line.contains(PLACEHOLDER) {
            out.push(finding("placeholder", "scaffold text still to write".into()));
        }
        // Managed-block markers and SPDX headers are syntax (often an HTML comment, `<!--`), checked elsewhere.
        if in_fence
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
    let mut fence = FenceState::default();
    for (i, line) in readme.lines().enumerate() {
        if fence.step(line) {
            continue;
        }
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

/// Editorial guardrails for a public recipe `README.md`: total body size (excluding reference-link definitions),
/// per-paragraph/bullet word budget, section bullet caps (`How the configuration fits…`, kept for READMEs that still
/// carry it, and `Method, caveats…`), dense multi-metric table cells, link text set as code ([`code_in_link`]), and
/// internal lab shorthand leaked into public prose: the generic terms, plus every `private` pattern (the owner's deny
/// file), reported by label so the finding never repeats a private word.
pub fn readme_editorial(readme: &str, private: &[Rule]) -> Vec<Finding> {
    let rules = &*RULES;
    let mut out = Vec::new();
    let mut fence = FenceState::default();
    let mut body_bytes = 0usize;
    let mut section = String::new();
    let mut how_bullets = (0usize, 0usize); // (count, section_line)
    let mut changes_bullets = (0usize, 0usize);
    let mut method_bullets = (0usize, 0usize);

    for (i, line) in readme.lines().enumerate() {
        let lineno = i + 1;
        if fence.step(line) {
            body_bytes += line.len() + 1;
            continue;
        }
        if rules.link_definition.is_match(line) {
            continue;
        }
        body_bytes += line.len() + 1;
        if line.contains(PROSE_OK) || blocks::is_marker(line) || spdx::is_header_line(line) {
            continue;
        }
        if let Some(heading) = line.strip_prefix("## ") {
            section = heading.trim().to_ascii_lowercase();
            if section.starts_with("how the configuration fits") {
                how_bullets.1 = lineno;
            } else if section == "changes" || section.starts_with("changes,") || section.starts_with("recent changes") {
                changes_bullets.1 = lineno;
            } else if section.starts_with("method, caveats") || section.starts_with("method and caveats") {
                method_bullets.1 = lineno;
            }
            continue;
        }
        if line.starts_with("- ") {
            if section.starts_with("how the configuration fits") {
                how_bullets.0 += 1;
            } else if section == "changes" || section.starts_with("changes,") || section.starts_with("recent changes") {
                changes_bullets.0 += 1;
            } else if section.starts_with("method, caveats") || section.starts_with("method and caveats") {
                method_bullets.0 += 1;
            }
        }
        // Strip markdown link destinations so long URLs don't inflate word counts or trigger jargon hits.
        let stripped = rules.md_link_inline.replace_all(line, "$1");
        let plain = rules.md_link_ref.replace_all(&stripped, "$1");

        let jargon = match rules.lab_jargon.captures(&plain) {
            Some(c) => Some(format!("'{}'", &c[2])),
            None => private.iter().find(|r| r.re.is_match(&plain)).map(|r| r.label.clone()),
        };
        if let Some(what) = jargon {
            out.push(Finding {
                file: "README.md".into(),
                line: lineno,
                rule: "internal jargon",
                detail: format!("{what} belongs in docs/CONFIGURATION.md or internal notes, not README.md"),
                text: line.into(),
            });
        }
        if line.starts_with('|') {
            for cell in plain.trim_matches('|').split('|') {
                let c = cell.trim();
                if c.contains("<ul") || c.contains("<li>") {
                    continue;
                }
                let pcts = c.matches('%').count();
                if pcts > TABLE_CELL_MAX_PCTS {
                    out.push(Finding {
                        file: "README.md".into(),
                        line: lineno,
                        rule: "dense table cell",
                        detail: format!(
                            "{pcts} percentages in one cell (max {TABLE_CELL_MAX_PCTS}): summarize in 1-2 numbers and link the receipt"
                        ),
                        text: line.into(),
                    });
                    break;
                }
            }
            continue;
        }
        let words = plain.split_whitespace().count();
        if words > README_LINE_MAX_WORDS {
            out.push(Finding {
                file: "README.md".into(),
                line: lineno,
                rule: "wall of text",
                detail: format!(
                    "{words} words in one paragraph/bullet (max {README_LINE_MAX_WORDS}): split or move detail to docs/ or bench/README.md"
                ),
                text: line.into(),
            });
        }
    }

    if body_bytes > README_BODY_MAX_BYTES {
        out.push(Finding {
            file: "README.md".into(),
            line: 0,
            rule: "readme size",
            detail: format!(
                "body is {body_bytes} bytes (max {README_BODY_MAX_BYTES}): rewrite for the current release and move history to docs/ or bench/README.md"
            ),
            text: String::new(),
        });
    }
    if how_bullets.0 > HOW_IT_FITS_MAX_BULLETS {
        out.push(Finding {
            file: "README.md".into(),
            line: how_bullets.1,
            rule: "section bloat",
            detail: format!(
                "{} top-level bullets in 'How the configuration fits…' (max {HOW_IT_FITS_MAX_BULLETS}): group by mechanism, not per release",
                how_bullets.0
            ),
            text: String::new(),
        });
    }
    if changes_bullets.0 > CHANGES_MAX_BULLETS {
        out.push(Finding {
            file: "README.md".into(),
            line: changes_bullets.1,
            rule: "section bloat",
            detail: format!(
                "{} top-level bullets in 'Changes…' (max {CHANGES_MAX_BULLETS}): keep the latest milestones and move older waves to docs/HISTORY.md",
                changes_bullets.0
            ),
            text: String::new(),
        });
    }
    if method_bullets.0 > METHOD_CAVEATS_MAX_BULLETS {
        out.push(Finding {
            file: "README.md".into(),
            line: method_bullets.1,
            rule: "section bloat",
            detail: format!(
                "{} top-level bullets in 'Method, caveats…' (max {METHOD_CAVEATS_MAX_BULLETS}): move per-release exactness logs to bench/README.md",
                method_bullets.0
            ),
            text: String::new(),
        });
    }
    out.extend(code_in_link("README.md", readme));
    out
}

/// Links whose text holds a backtick, so the link renders as a code pill: inline links, full (`[text][label]`) and
/// collapsed (`[text][]`) references by their syntax, and shortcut references (`[text]`) a definition names. Images,
/// link reference definitions, code blocks, links that start inside a code span, marker lines and lines carrying
/// `prose-ok:` are not read; a backtick in a destination is not link text. One finding per link.
pub fn code_in_link(file: &str, text: &str) -> Vec<Finding> {
    let lines = text_lines(text);
    let defined: std::collections::HashSet<String> =
        lines.iter().filter_map(|(_, l)| REF_DEFINITION.captures(l)).map(|c| label(&c[1])).collect();
    let mut out = Vec::new();
    for (n, line) in lines {
        if line.contains(PROSE_OK) || blocks::is_marker(line) || REF_DEFINITION.is_match(line) {
            continue;
        }
        let spans = code_spans(line);
        let in_code = |at: usize| spans.iter().any(|s| s.contains(&at));
        let image = |at: usize| line[..at].ends_with('!');
        let (mut found, mut taken) = (Vec::new(), Vec::new());
        for m in INLINE_LINK.captures_iter(line) {
            let whole = m.get(0).expect("match");
            if in_code(whole.start()) {
                continue;
            }
            taken.push(whole.range());
            if !image(whole.start()) {
                found.push((whole.start(), m.get(1).expect("text").as_str()));
            }
        }
        for m in REF_LINK.captures_iter(line) {
            let whole = m.get(0).expect("match");
            let overlaps = taken.iter().any(|t| t.start < whole.end() && whole.start() < t.end);
            if in_code(whole.start()) || overlaps || image(whole.start()) || line[whole.end()..].starts_with('(') {
                continue;
            }
            // Bare brackets are text unless a definition makes them a link.
            if m.get(2).is_some() || defined.contains(&label(&m[1])) {
                found.push((whole.start(), m.get(1).expect("text").as_str()));
            }
        }
        found.sort_by_key(|(at, _)| *at);
        out.extend(found.into_iter().filter(|(_, t)| t.contains('`')).map(|(_, t)| Finding {
            file: file.into(),
            line: n,
            rule: "code in link text",
            detail: format!(
                "[{t}] renders as a code pill inside the link: drop the backticks (bold a headline number)"
            ),
            text: line.into(),
        }));
    }
    out
}

/// An inline link `[text](dest "title")`: the destination bare or in `<…>`, the title in `"…"`, `'…'` or `(…)`.
static INLINE_LINK: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
    Regex::new(r#"\[([^\]]*)\]\(\s*(<[^>]*>|[^)\s]+)(?:\s+(?:"[^"]*"|'[^']*'|\([^)]*\)))?\s*\)"#).expect("pattern")
});
/// A link reference definition `[label]: dest`.
static REF_DEFINITION: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| Regex::new(r"^ {0,3}\[([^\]]+)\]:\s*(<[^>]*>|\S+)").expect("pattern"));
/// A full (`[text][label]`), collapsed (`[label][]`) or shortcut (`[label]`) reference link.
static REF_LINK: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| Regex::new(r"\[([^\]]*)\](?:\[([^\]]*)\])?").expect("pattern"));
/// A sha256 quoted in a link's text: `sha256 1a2b3c4d`, `SHA-256: 1A2B…`, `sha256=…`, `sha256 `1a2b3c4d``.
static QUOTED_SHA: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| Regex::new(r"(?i)sha-?256[:= ]\s*`?([0-9a-f]{8,64})\b").expect("pattern"));
/// What `render --readme` writes into the numbers block: `receipt sha256 `<8 hex>``.
static NUMBERS_SHA: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| Regex::new(r"receipt sha256 `([0-9a-f]{8,64})`").expect("pattern"));
/// An inline Markdown image: the destination bare or in `<…>`.
static MD_IMAGE: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| Regex::new(r"!\[[^\]]*\]\(\s*(<[^>]*>|[^)\s]+)").expect("pattern"));
/// An HTML image: the `src` in double quotes, single quotes or bare.
static HTML_IMAGE: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
    Regex::new(r#"(?i)<img\b[^>]*?\bsrc\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))"#).expect("pattern")
});
/// The chart stamp contract slice E writes on the root `<svg>` element: `data-sonde-llm-receipt="sha256:<hex>"`.
const RECEIPT_STAMP: &str = "data-sonde-llm-receipt";
const SOURCE_SHA_STAMP: &str = "data-source-sha256";
const BUILD_STAMP: &str = "data-sonde-llm-build";
static SVG_RECEIPT_ATTR: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| Regex::new(&format!(r#"{RECEIPT_STAMP}\s*=\s*["']([^"']*)["']"#)).expect("pattern"));
static SVG_SOURCE_SHA_ATTR: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| Regex::new(&format!(r#"{SOURCE_SHA_STAMP}\s*=\s*["']([^"']*)["']"#)).expect("pattern"));
static SVG_BUILD_ATTR: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| Regex::new(&format!(r#"{BUILD_STAMP}\s*=\s*["']([^"']*)["']"#)).expect("pattern"));

/// `rel` as the published repository resolves it: from `root` when it starts with `/` (as GitHub does), else from
/// `base`; canonicalized, so `..` and symlinks resolve, and refused when the result leaves `root`.
pub fn in_repo(root: &Path, base: &Path, rel: &str) -> Result<PathBuf, String> {
    let p = match rel.strip_prefix('/') {
        Some(r) => root.join(r),
        None => base.join(rel),
    };
    let found = p.canonicalize().map_err(|e| e.to_string())?;
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    if found.starts_with(&root) { Ok(found) } else { Err("resolves outside the repository".into()) }
}

/// A link a reader of the rendered Markdown can follow.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Link {
    /// 1-based.
    pub line: usize,
    pub text: String,
    /// As written: `<…>` removed, percent-encoding and the fragment kept.
    pub dest: String,
    /// A reference link's use (`[text][label]`), whose destination its definition carries.
    pub reference: bool,
}

/// The column width of a line's leading whitespace, a tab to the next multiple of four.
fn indent(line: &str) -> usize {
    line.chars().take_while(|c| *c == ' ' || *c == '\t').fold(0, |w, c| if c == '\t' { w + 4 - w % 4 } else { w + 1 })
}

fn is_list_item(t: &str) -> bool {
    let digits = t.bytes().take_while(u8::is_ascii_digit).count();
    if digits > 0 {
        return t[digits..].starts_with(". ") || t[digits..].starts_with(") ");
    }
    ["- ", "* ", "+ "].iter().any(|m| t.starts_with(m))
}

/// The lines a renderer shows as text (1-based numbers): outside ``` and ~~~ fences (indented up to three spaces) and
/// outside indented code blocks, which start after a blank line outside a list.
fn text_lines(text: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut fence = FenceState::default();
    let (mut blank_before, mut indented, mut in_list) = (true, false, false);
    for (i, line) in text.lines().enumerate() {
        if fence.step(line) {
            (blank_before, indented) = (false, false);
            continue;
        }
        let (width, t) = (indent(line), line.trim_start_matches([' ', '\t']));
        if t.is_empty() {
            blank_before = true;
            continue;
        }
        if width >= 4 && !in_list && (blank_before || indented) {
            (blank_before, indented) = (false, true);
            continue;
        }
        if is_list_item(t) {
            in_list = true;
        } else if width == 0 && blank_before {
            in_list = false;
        }
        (blank_before, indented) = (false, false);
        out.push((i + 1, line));
    }
    out
}

/// Byte ranges of the code spans in one line: a run of backticks to the next run of the same length.
fn code_spans(line: &str) -> Vec<std::ops::Range<usize>> {
    let b = line.as_bytes();
    let run = |at: usize| b[at..].iter().take_while(|c| **c == b'`').count();
    let (mut out, mut i) = (Vec::new(), 0);
    while i < b.len() {
        if b[i] != b'`' {
            i += 1;
            continue;
        }
        let n = run(i);
        let mut j = i + n;
        let mut end = None;
        while j < b.len() {
            if b[j] != b'`' {
                j += 1;
            } else if run(j) == n {
                end = Some(j + n);
                break;
            } else {
                j += run(j);
            }
        }
        match end {
            Some(e) => {
                out.push(i..e);
                i = e;
            }
            None => i += n,
        }
    }
    out
}

/// A reference label as matched: case-folded, inner whitespace collapsed.
fn label(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// Every link in Markdown `text`: inline links and images, reference definitions, and reference links resolved to
/// their definitions; none inside code blocks or code spans.
pub fn links(text: &str) -> Vec<Link> {
    let lines = text_lines(text);
    let defs: std::collections::HashMap<String, String> = lines
        .iter()
        .filter_map(|(_, l)| REF_DEFINITION.captures(l))
        .map(|c| (label(&c[1]), c[2].trim_start_matches('<').trim_end_matches('>').to_string()))
        .collect();
    let mut out = Vec::new();
    for (n, l) in lines {
        if let Some(c) = REF_DEFINITION.captures(l) {
            let dest = c[2].trim_start_matches('<').trim_end_matches('>').to_string();
            out.push(Link { line: n, text: c[1].to_string(), dest, reference: false });
            continue;
        }
        let spans = code_spans(l);
        let in_code = |at: usize| spans.iter().any(|s| s.contains(&at));
        let mut taken: Vec<std::ops::Range<usize>> = Vec::new();
        for m in INLINE_LINK.captures_iter(l) {
            let whole = m.get(0).expect("match");
            if in_code(whole.start()) {
                continue;
            }
            taken.push(whole.range());
            let dest = m[2].trim_start_matches('<').trim_end_matches('>').to_string();
            out.push(Link { line: n, text: m[1].to_string(), dest, reference: false });
        }
        for m in REF_LINK.captures_iter(l) {
            let whole = m.get(0).expect("match");
            let overlaps = taken.iter().any(|t| t.start < whole.end() && whole.start() < t.end);
            if in_code(whole.start()) || overlaps || l[whole.end()..].starts_with('(') {
                continue;
            }
            let key = m.get(2).map(|g| g.as_str()).filter(|g| !g.is_empty()).unwrap_or(&m[1]);
            if let Some(dest) = defs.get(&label(key)) {
                out.push(Link { line: n, text: m[1].to_string(), dest: dest.clone(), reference: true });
            }
        }
    }
    out
}

/// A chart destination in `docs/img/` ending `.svg`: percent-decoded, query and fragment removed.
fn chart_rel(dest: &str) -> Option<String> {
    let decoded = percent_encoding::percent_decode_str(dest).decode_utf8_lossy().into_owned();
    let raw = decoded.split(['#', '?']).next().unwrap_or("");
    let rel = raw.strip_prefix("./").unwrap_or(raw);
    (rel.trim_start_matches('/').starts_with(&format!("{CARD_DIR}/")) && rel.ends_with(".svg")).then(|| raw.to_string())
}

/// Every SVG a README shows from `docs/img/`, by 1-based line: Markdown images and `<img src>`.
fn shown_charts(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for (n, line) in text_lines(text) {
        for c in MD_IMAGE.captures_iter(line) {
            let dest = c[1].trim_start_matches('<').trim_end_matches('>');
            if let Some(rel) = chart_rel(dest) {
                out.push((n, rel));
            }
        }
        for c in HTML_IMAGE.captures_iter(line) {
            let dest = c.get(1).or(c.get(2)).or(c.get(3)).map(|m| m.as_str()).unwrap_or("");
            if let Some(rel) = chart_rel(dest) {
                out.push((n, rel));
            }
        }
    }
    out
}

/// The root `<svg …>` tag of an SVG document.
fn svg_root(text: &str) -> &str {
    let Some(i) = text.find("<svg") else { return "" };
    let rest = &text[i..];
    &rest[..rest.find('>').unwrap_or(rest.len())]
}

/// Chart findings and a summary: every SVG the README shows must carry `data-sonde-llm-receipt` equal to the declared
/// receipt file's sha256. The `data-sonde-llm-build` stamp is reported, never compared: a tool update changes no data.
fn charts(root: &Path, readme: &str, sha: &str) -> (Vec<Finding>, String) {
    let charts = shown_charts(readme);
    if charts.is_empty() {
        return (Vec::new(), "charts: none shown".into());
    }
    let (mut ok, mut stale, mut unstamped, mut unreadable) = (0usize, 0usize, 0usize, 0usize);
    let mut builds = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    for (line, rel) in &charts {
        let text = readme.lines().nth(line - 1).unwrap_or("").to_string();
        let finding = |detail: String| Finding {
            file: "README.md".into(),
            line: *line,
            rule: "chart",
            detail,
            text: text.clone(),
        };
        match in_repo(root, root, rel).and_then(|p| std::fs::read(p).map_err(|e| e.to_string())) {
            Err(e) => {
                unreadable += 1;
                out.push(finding(format!("{rel}: {e}")));
            }
            Ok(bytes) => {
                let doc = String::from_utf8_lossy(&bytes);
                let tag = svg_root(&doc);
                if let Some(b) = SVG_BUILD_ATTR.captures(tag).map(|c| c[1].to_string()) {
                    builds.insert(b);
                }
                let expected_stamp = format!("sha256:{sha}");
                match SVG_RECEIPT_ATTR.captures(tag).map(|c| c[1].to_string()) {
                    Some(stamp) if stamp.eq_ignore_ascii_case(&expected_stamp) => ok += 1,
                    Some(stamp) => {
                        stale += 1;
                        out.push(finding(format!(
                            "{rel}: {RECEIPT_STAMP} is {stamp}, the declared receipt is {expected_stamp}: re-render it"
                        )));
                    }
                    None => match SVG_SOURCE_SHA_ATTR.captures(tag).map(|c| c[1].to_string()) {
                        // History charts stamp `data-source-sha256="spec=sha256:... rowN=sha256:..."` with every input receipt.
                        Some(sources)
                            if sources.split_whitespace().any(|tok| {
                                tok.split_once('=')
                                    .is_some_and(|(_, digest)| digest.eq_ignore_ascii_case(&expected_stamp))
                            }) =>
                        {
                            ok += 1;
                        }
                        Some(_) => {
                            stale += 1;
                            out.push(finding(format!(
                                "{rel}: {SOURCE_SHA_STAMP} does not include the declared receipt {expected_stamp}: re-render the history chart"
                            )));
                        }
                        None => {
                            unstamped += 1;
                            out.push(finding(format!(
                                "{rel}: no {RECEIPT_STAMP} stamp: re-render it from {CARD_DIR} with `render --out {CARD_DIR}`"
                            )));
                        }
                    },
                }
            }
        }
    }
    let mut summary = format!("charts: {} shown, {ok} stamped for the declared receipt", charts.len());
    if stale > 0 {
        summary.push_str(&format!(", {stale} stamped with another receipt"));
    }
    if unstamped > 0 {
        summary.push_str(&format!(", {unstamped} unstamped"));
    }
    if unreadable > 0 {
        summary.push_str(&format!(", {unreadable} unreadable"));
    }
    if !builds.is_empty() {
        summary.push_str(&format!("; renderer build(s) {}", builds.into_iter().collect::<Vec<_>>().join(", ")));
    }
    (out, summary)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Unit {
    Rate,
    Seconds,
    Depth,
}

impl Unit {
    fn name(self) -> &'static str {
        match self {
            Unit::Rate => "tok/s rates",
            Unit::Seconds => "TTFT values",
            Unit::Depth => "context depths",
        }
    }
}

/// A value the declared receipt renders, in its base unit (tok/s, seconds, tokens).
struct Candidate {
    value: f64,
    unit: Unit,
    label: String,
}

fn push_candidate(out: &mut Vec<Candidate>, value: Option<f64>, unit: Unit) {
    if let Some(v) = value.filter(|v| v.is_finite()) {
        out.push(Candidate { value: v, unit, label: candidate_label(v, unit) });
    }
}

fn candidate_label(value: f64, unit: Unit) -> String {
    match unit {
        Unit::Rate => format!("{value:.1} tok/s"),
        Unit::Seconds => format!("{value:.2} s"),
        Unit::Depth => format!("{}K", (value / 1024.0).round() as u64),
    }
}

/// The depth a prefill cell ID names (`prefill@4k` → 4096 tokens), so the lint works on receipts older than
/// `Cell.target_tokens` and on new ones alike.
fn depth_target(id: &str) -> Option<f64> {
    let tail = id.strip_prefix("prefill@")?;
    let tokens = match tail.strip_suffix('k').or_else(|| tail.strip_suffix('K')) {
        Some(k) => k.parse::<u64>().ok()?.checked_mul(1024)?,
        None => tail.parse::<u64>().ok()?,
    };
    Some(tokens as f64)
}

/// Every rate, TTFT and depth label the receipt renders.
fn number_candidates(receipt: &crate::bench::receipt::Receipt) -> Vec<Candidate> {
    let mut out = Vec::new();
    for c in &receipt.cells {
        push_candidate(&mut out, c.decode_aggregate_tok_s, Unit::Rate);
        push_candidate(&mut out, c.decode_tok_s_p50, Unit::Rate);
        push_candidate(&mut out, c.decode_tok_s_p10, Unit::Rate);
        push_candidate(&mut out, c.thinking_decode_tok_s_p50, Unit::Rate);
        push_candidate(&mut out, c.long_decode_tok_s_p50, Unit::Rate);
        push_candidate(&mut out, c.prefill_tok_s, Unit::Rate);
        push_candidate(&mut out, c.ttft_s_p50, Unit::Seconds);
        push_candidate(&mut out, c.request_time_s_p50(), Unit::Seconds);
        if c.kind == crate::bench::receipt::CellKind::Prefill
            && let Some(tokens) = depth_target(&c.id)
        {
            out.push(Candidate { value: tokens, unit: Unit::Depth, label: candidate_label(tokens, Unit::Depth) });
        } else if c.kind == crate::bench::receipt::CellKind::FloorDeep
            && let Some(tokens) = c.depth_tokens()
        {
            let t = tokens as f64;
            out.push(Candidate { value: t, unit: Unit::Depth, label: candidate_label(t, Unit::Depth) });
        }
    }
    if let Some(sweep) = &receipt.sweep {
        for l in &sweep.levels {
            push_candidate(&mut out, l.throughput_tok_s, Unit::Rate);
            push_candidate(&mut out, l.decode_aggregate_tok_s, Unit::Rate);
            push_candidate(&mut out, l.decode_tok_s_p50, Unit::Rate);
            push_candidate(&mut out, l.ttft_s_p50, Unit::Seconds);
        }
    }
    out
}

fn parsed_number(s: &str) -> Option<(f64, u32)> {
    let decimals = s.split_once('.').map_or(0, |(_, d)| d.len() as u32);
    s.replace(',', "").parse::<f64>().ok().map(|v| (v, decimals))
}

/// Whether `value` rounded at the bullet's precision reads as the printed number in its unit.
fn at_precision(value: f64, scale: f64, decimals: u32, printed: f64) -> bool {
    let f = 10f64.powi(decimals as i32);
    (value / scale * f).round() == (printed * f).round()
}

fn nearest_values(candidates: &[Candidate], unit: Unit, printed_base: f64) -> Vec<String> {
    let mut near: Vec<(f64, &Candidate)> =
        (candidates.iter()).filter(|c| c.unit == unit).map(|c| ((c.value - printed_base).abs(), c)).collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    near.into_iter().take(2).map(|(_, c)| c.label.clone()).collect()
}

fn overlaps(taken: &[std::ops::Range<usize>], r: std::ops::Range<usize>) -> bool {
    taken.iter().any(|t| t.start < r.end && r.start < t.end)
}

fn is_bullet(line: &str) -> bool {
    if ["- ", "* ", "+ "].iter().any(|m| line.starts_with(m)) {
        return true;
    }
    let digits = line.bytes().take_while(u8::is_ascii_digit).count();
    digits > 0 && (line[digits..].starts_with(". ") || line[digits..].starts_with(") "))
}

/// The 1-based lines that link a `.json`/`.json.gz` file inside the repository, resolving reference links against
/// definitions anywhere in the README: such a bullet cites its evidence instead of repeating a traced value.
fn evidence_lines(root: &Path, text: &str) -> std::collections::BTreeSet<usize> {
    (links(text).into_iter())
        .filter(|l| {
            let raw = l.dest.split(['#', '?']).next().unwrap_or("");
            let target = percent_encoding::percent_decode_str(raw).decode_utf8_lossy().into_owned();
            !target.contains("://")
                && !target.starts_with("//")
                && (target.ends_with(".json") || target.ends_with(".json.gz"))
                && in_repo(root, root, &target).is_ok()
        })
        .map(|l| l.line)
        .collect()
}

/// A number as the bullet prints it, with the unit and the scale that takes it to its base unit.
struct Printed<'a> {
    text: &'a str,
    unit: Unit,
    n: f64,
    scale: f64,
    decimals: u32,
}

fn number_finding(line_no: usize, line: &str, printed: &Printed, candidates: &[Candidate]) -> Option<Finding> {
    if candidates
        .iter()
        .filter(|c| c.unit == printed.unit)
        .any(|c| at_precision(c.value, printed.scale, printed.decimals, printed.n))
    {
        return None;
    }
    let nearest = nearest_values(candidates, printed.unit, printed.n * printed.scale);
    let detail = if nearest.is_empty() {
        format!("{} is not a value the declared receipt renders (it renders no {})", printed.text, printed.unit.name())
    } else {
        format!("{} is not a value the declared receipt renders (nearest: {})", printed.text, nearest.join(", "))
    };
    Some(Finding { file: "README.md".into(), line: line_no, rule: "number", detail, text: line.into() })
}

static RATE: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
    Regex::new(r"(?i)([0-9][0-9,]*(?:\.[0-9]+)?)\s*([kKmM])?\s*(?:tok/s|t/s)\b").expect("pattern")
});
static SECONDS: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| Regex::new(r"(?i)([0-9][0-9,]*(?:\.[0-9]+)?)\s*(ms|s)\b").expect("pattern"));
static DEPTH: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| Regex::new(r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*[kK]\b").expect("pattern"));

/// Trace the serving numbers in the README's top-level bullets above the numbers block to the declared receipt: each
/// `tok/s`/`t/s`, TTFT `s`/`ms` or context `K` value must match one of its rates, TTFTs or depth labels at the printed
/// precision. A bullet linking in-repo JSON evidence, or carrying `prose-ok:`, is exempt.
fn trace_numbers(
    root: &Path,
    readme: &str,
    receipt: &crate::bench::receipt::Receipt,
    start: usize,
) -> (Vec<Finding>, String) {
    let candidates = number_candidates(receipt);
    let evidence = evidence_lines(root, readme);
    let (mut traced, mut untraced) = (0usize, 0usize);
    let mut out = Vec::new();
    let mut fence = FenceState::default();
    for (i, line) in readme.lines().enumerate() {
        if i >= start {
            break;
        }
        if fence.step(line) || !is_bullet(line) || line.contains(PROSE_OK) || evidence.contains(&(i + 1)) {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        let mentions_ttft = lower.contains("ttft") || lower.contains("first token") || lower.contains("first-token");
        // A `K` value is a context depth only on a serving line; "8K images" stays out.
        let mentions_depth = ["token", "context", "window", "length", "depth"].iter().any(|n| lower.contains(n));
        let mut taken: Vec<std::ops::Range<usize>> = Vec::new();
        let mut record = |m: regex::Captures<'_>, unit: Unit, scale: f64, out: &mut Vec<Finding>| {
            let whole = m.get(0).expect("match");
            if overlaps(&taken, whole.range()) {
                return;
            }
            taken.push(whole.range());
            let Some((n, decimals)) = parsed_number(&m[1]) else { return };
            let printed = Printed { text: whole.as_str().trim(), unit, n, scale, decimals };
            match number_finding(i + 1, line, &printed, &candidates) {
                Some(f) => {
                    untraced += 1;
                    out.push(f);
                }
                None => traced += 1,
            }
        };
        for m in RATE.captures_iter(line) {
            let scale = match m.get(2).map(|g| g.as_str().to_ascii_lowercase()) {
                Some(k) if k == "k" => 1000.0,
                Some(k) if k == "m" => 1_000_000.0,
                _ => 1.0,
            };
            record(m, Unit::Rate, scale, &mut out);
        }
        if mentions_ttft {
            for m in SECONDS.captures_iter(line) {
                let scale = if m[2].eq_ignore_ascii_case("ms") { 0.001 } else { 1.0 };
                record(m, Unit::Seconds, scale, &mut out);
            }
        }
        if mentions_depth {
            for m in DEPTH.captures_iter(line) {
                let whole = m.get(0).expect("match");
                let tail = line[whole.end()..].trim_start();
                if tail.starts_with("tok/s") || tail.starts_with("t/s") {
                    continue;
                }
                record(m, Unit::Depth, 1024.0, &mut out);
            }
        }
    }
    let summary = if traced + untraced == 0 {
        "numbers: none to trace".into()
    } else if untraced == 0 {
        format!("numbers: {traced} traced")
    } else {
        format!("numbers: {traced} traced, {untraced} untraced")
    };
    (out, summary)
}

/// Evidence findings for the repository at `root` and a summary of what was checked. Declared on the README's
/// `numbers` block: `receipt=` names the receipt file its numbers were rendered from (the block's quoted sha256 must
/// match it) and `kl=` the named KL reports that receipt must carry. In every prose file, a link to a JSON file in the
/// repository (a receipt, a KL report) must resolve there, and one whose text quotes a sha256 must match it. Paths
/// resolve through [`in_repo`]: a path that leaves the repository (`..`, a symlink, an absolute `receipt=`) fails.
pub fn evidence(root: &Path, readme: &str, files: &[PathBuf]) -> (Vec<Finding>, String) {
    let mut out = Vec::new();
    let mut summary = Vec::new();
    let (mut charts_checked, mut numbers_traced) = (false, false);
    let numbers = blocks::parse(readme).ok().and_then(|b| b.into_iter().find(|b| b.name == "numbers"));
    let declared = |key| numbers.as_ref().and_then(|b| b.attr(key).map(str::to_string));
    let (receipt_attr, kl_attr) = (declared(blocks::RECEIPT_ATTR), declared(blocks::KL_ATTR));
    let line = numbers.as_ref().map_or(0, |b| b.start + 1);
    let marker = readme.lines().nth(line.saturating_sub(1)).unwrap_or("").to_string();
    let finding =
        |detail: String| Finding { file: "README.md".into(), line, rule: "evidence", detail, text: marker.clone() };
    let kl_names: Vec<&str> = kl_attr.as_deref().map(|k| k.split(',').collect()).unwrap_or_default();
    for n in kl_names.iter().filter(|n| !crate::bench::receipt::valid_variant(n)) {
        out.push(finding(format!("kl={}: {n:?} is not a KL report name", kl_attr.as_deref().unwrap_or(""))));
    }
    match (&receipt_attr, &kl_attr) {
        (None, Some(k)) => out.push(finding(format!(
            "kl={k} declares KL reports but no receipt=<path> names the receipt that must carry them"
        ))),
        (None, None) => summary.push("no receipt= on the numbers block (its receipt hash is not verified)".into()),
        (Some(rel), _) if rel.starts_with('/') || Path::new(rel).is_absolute() => out.push(finding(format!(
            "receipt={rel}: an absolute path names a file on this disk, not in the repository (and the README would \
             publish it): give the path from README.md"
        ))),
        (Some(rel), _) => {
            let at = format!("receipt={rel}");
            match in_repo(root, root, rel).and_then(|p| std::fs::read(p).map_err(|e| e.to_string())) {
                Err(e) => out.push(finding(format!("{at}: {rel}: {e}"))),
                Ok(bytes) => {
                    let sha = hex::encode(Sha256::digest(&bytes));
                    let (chart_findings, chart_summary) = charts(root, readme, &sha);
                    out.extend(chart_findings);
                    summary.push(chart_summary);
                    charts_checked = true;
                    let quoted = numbers
                        .as_ref()
                        .map(|b| blocks::body(readme, b).join("\n"))
                        .and_then(|body| NUMBERS_SHA.captures(&body).map(|c| c[1].to_string()));
                    match quoted {
                        None => out.push(finding(format!(
                            "{at}: the numbers block quotes no receipt sha256; render it from {rel}"
                        ))),
                        Some(q) if !sha.starts_with(&q) => out.push(finding(format!(
                            "{at}: the numbers block quotes receipt sha256 {q}, {rel} has {}: render the README from it",
                            &sha[..8]
                        ))),
                        Some(_) => {}
                    }
                    match serde_json::from_slice::<crate::bench::receipt::Receipt>(&bytes) {
                        Ok(r) if crate::bench::receipt::is_receipt_schema(&r.schema) => {
                            let carried: Vec<&str> = r.named_kl().into_iter().map(|(n, _)| n).collect();
                            for n in kl_names.iter().filter(|n| !carried.contains(n)) {
                                out.push(finding(format!(
                                    "kl={}: {rel} carries no KL report {n} (it carries {}); attach it with `bench \
                                     --kl-report {n}=<kl compare --json-out>`",
                                    kl_attr.as_deref().unwrap_or(""),
                                    if carried.is_empty() { "none".into() } else { carried.join(", ") }
                                )));
                            }
                            let kl = if kl_names.is_empty() {
                                "no KL report declared".to_string()
                            } else {
                                format!("KL reports {}", kl_names.join(", "))
                            };
                            summary.push(format!("receipt {rel} (sha256 {}), {kl}", &sha[..8]));
                            let start = numbers.as_ref().map_or(0, |b| b.start);
                            let (number_findings, number_summary) = trace_numbers(root, readme, &r, start);
                            out.extend(number_findings);
                            summary.push(number_summary);
                            numbers_traced = true;
                        }
                        Ok(r) => out.push(finding(format!("{at}: {rel} is not a receipt (schema {:?})", r.schema))),
                        Err(e) => out.push(finding(format!("{at}: {rel} is not a receipt ({e})"))),
                    }
                }
            }
        }
    }
    let mut checked = 0usize;
    for path in files {
        let Ok(text) = std::fs::read_to_string(path) else { continue };
        let file = shown(root, path);
        let base = path.parent().unwrap_or(root);
        for link in links(&text) {
            let raw = link.dest.split(['#', '?']).next().unwrap_or("");
            let target = percent_encoding::percent_decode_str(raw).decode_utf8_lossy().into_owned();
            let external = target.is_empty() || target.contains("://") || target.starts_with("//");
            // Evidence is a receipt or a KL report: a JSON file.
            if external || target.starts_with("mailto:") || !(target.ends_with(".json") || target.ends_with(".json.gz"))
            {
                continue;
            }
            let quoted = QUOTED_SHA.captures(&link.text).map(|c| c[1].to_ascii_lowercase());
            // A reference link resolves on its definition's line; its use is checked only for the hash it quotes.
            if link.reference && quoted.is_none() {
                continue;
            }
            checked += 1;
            let line = text.lines().nth(link.line - 1).unwrap_or("");
            let finding =
                |rule, detail| Finding { file: file.clone(), line: link.line, rule, detail, text: line.into() };
            match in_repo(root, base, &target).and_then(|p| std::fs::read(p).map_err(|e| e.to_string())) {
                Err(e) if !link.reference => out.push(finding("link", format!("{raw}: {e}"))),
                Err(_) => {}
                Ok(bytes) => {
                    let sha = hex::encode(Sha256::digest(&bytes));
                    if let Some(q) = quoted.filter(|q| !sha.starts_with(q.as_str())) {
                        let text = &link.text;
                        out.push(finding("hash", format!("[{text}] quotes sha256 {q}, {raw} has {}", &sha[..8])));
                    }
                }
            }
        }
    }
    if !charts_checked {
        summary.push("charts were not checked".into());
    }
    if !numbers_traced {
        summary.push("numbers were not traced".into());
    }
    summary.push(format!("{checked} evidence link(s)"));
    (out, summary.join("; "))
}

/// Every finding for the repository at `root`, or for `files` (prose, placeholders and code in link text only) when
/// given; the number of prose files read; and what [`evidence`] checked (None for `files`: the evidence was not
/// checked). `private`: the owner's deny-file patterns, flagged as internal jargon in README.md (empty without a deny
/// file).
pub fn lint(root: &Path, files: &[PathBuf], private: &[Rule]) -> Result<(Vec<Finding>, usize, Option<String>), String> {
    if !root.is_dir() {
        return Err(format!("{}: not a directory", root.display()));
    }
    let explicit = !files.is_empty();
    let files = if explicit { files.to_vec() } else { default_files(root) };
    let mut out = Vec::new();
    for path in &files {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        out.extend(prose(&shown(root, path), &text));
        // Without --file it is a README rule (in readme_editorial): reference pages may name files in code.
        if explicit {
            out.extend(code_in_link(&shown(root, path), &text));
        }
    }
    let mut checked = None;
    if !explicit {
        // CLAUDE.md is the agents' text, not published prose: only its placeholders are checked.
        if let Ok(text) = std::fs::read_to_string(root.join("CLAUDE.md")) {
            out.extend(prose("CLAUDE.md", &text).into_iter().filter(|f| f.rule == "placeholder"));
        }
        let readme = std::fs::read_to_string(root.join("README.md"));
        match &readme {
            Ok(readme) => {
                out.extend(cards_and_blocks(root, readme));
                out.extend(readme_editorial(readme, private));
            }
            Err(e) => out.push(Finding {
                file: "README.md".into(),
                line: 0,
                rule: "readme",
                detail: e.to_string(),
                text: String::new(),
            }),
        }
        let (found, summary) = evidence(root, readme.as_deref().unwrap_or(""), &files);
        out.extend(found);
        checked = Some(summary);
        out.extend(spdx::findings(root));
    }
    Ok((out, files.len(), checked))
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

    #[test]
    fn links_skip_code_and_read_every_destination_form() {
        let md = "\
[a](one.json) `[in code](no.json)` and ``[in `code`](no.json)``
~~~
[fenced](no.json)
~~~
  ```text
[fenced too](no.json)
  ```

    [indented code](no.json)

- a list item
    - [nested](two.json)
[angle](<my file.json> \"t\") [single](three.json 'title') [paren](four.json (title))
![image](img/c.png)
[full sha256 abcd1234][r] [R][] [r] [undefined][nowhere]

[r]: <five.json>
";
        let found = links(md);
        let got: Vec<(usize, &str, &str, bool)> =
            found.iter().map(|l| (l.line, l.text.as_str(), l.dest.as_str(), l.reference)).collect();
        assert_eq!(
            got,
            [
                (1, "a", "one.json", false),
                (12, "nested", "two.json", false),
                (13, "angle", "my file.json", false),
                (13, "single", "three.json", false),
                (13, "paren", "four.json", false),
                (14, "image", "img/c.png", false),
                (15, "full sha256 abcd1234", "five.json", true),
                (15, "R", "five.json", true),
                (15, "r", "five.json", true),
                (17, "r", "five.json", false),
            ]
        );
    }

    #[test]
    fn evidence_links_resolve_in_the_repository_and_quoted_hashes_match() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("repo");
        std::fs::create_dir_all(root.join("docs")).unwrap();
        std::fs::write(root.join("docs/kl.json"), b"{}").unwrap();
        std::fs::write(root.join("docs/my file.json"), b"{}").unwrap();
        std::fs::write(dir.path().join("outside.json"), b"{}").unwrap();
        let sha = hex::encode(Sha256::digest(b"{}"));
        let (s8, up) = (&sha[..8], sha[..12].to_ascii_uppercase());
        let card = format!(
            "# Card\n\n[report]: kl.json\n[gone]: ../bench/gone.json.gz\n\
             The [comparison sha256:{up}](kl.json#top), the [table](https://example.com/r.json) and ![chart](img/c.png).\n\
             [a SHA-256 deadbeef](kl.json) [b SHA256 deadbeef](kl.json) [c sha256=DEADBEEF](kl.json) [d sha256 {s8}](kl.json)\n\
             [spaced](my%20file.json) [rooted](/docs/kl.json) [rooted gone](/bench/kl-missing.json)\n\
             [escaped](../../outside.json) `[in code](missing.json)` [e sha256 deadbeef][report]\n"
        );
        std::fs::write(root.join("docs/CARD.md"), &card).unwrap();
        let (found, summary) = evidence(&root, "", &[root.join("docs/CARD.md")]);
        let got: Vec<(usize, &str, &str)> =
            found.iter().map(|f| (f.line, f.rule, f.detail.split(':').next().unwrap())).collect();
        assert_eq!(
            got,
            [
                (4, "link", "../bench/gone.json.gz"),
                (6, "hash", "[a SHA-256 deadbeef] quotes sha256 deadbeef, kl.json has 44136fa3"),
                (6, "hash", "[b SHA256 deadbeef] quotes sha256 deadbeef, kl.json has 44136fa3"),
                (6, "hash", "[c sha256=DEADBEEF] quotes sha256 deadbeef, kl.json has 44136fa3"),
                (7, "link", "/bench/kl-missing.json"),
                (8, "link", "../../outside.json"),
                (8, "hash", "[e sha256 deadbeef] quotes sha256 deadbeef, kl.json has 44136fa3"),
            ],
            "{found:?}"
        );
        assert!(found[5].detail.ends_with("resolves outside the repository") && found[0].file == "docs/CARD.md");
        assert!(
            summary.starts_with("no receipt= on the numbers block (its receipt hash is not verified)")
                && summary.ends_with("12 evidence link(s)"),
            "{summary}"
        );
    }

    #[test]
    fn code_in_link_text_is_flagged_in_every_link_form_and_nowhere_else() {
        let md = "\
[`foo`](a.md) and [see `x` here](b.md \"title\")
[`foo`][r] [`bar`][] [`baz`] [`undefined`] [plain][r]
![`alt`](img.png) `code` [link](c.md) `[x](d.md)` ``[`y`](e.md)`` [x](url-with-`backtick`) [z](f.md)`code`
```
[`fenced`](g.md)
```
~~~
[`tilde`](h.md)
~~~
[`kept`](i.md) prose-ok: a quoted name

    [`indented`](j.md)

[r]: k.md
[`baz`]: l.md
";
        let got: Vec<(usize, &str, String)> = code_in_link("f.md", md)
            .into_iter()
            .map(|f| (f.line, f.rule, f.detail.split(" renders").next().unwrap().to_string()))
            .collect();
        let rule = "code in link text";
        assert_eq!(
            got,
            [
                (1, rule, "[`foo`]".into()),
                (1, rule, "[see `x` here]".into()),
                (2, rule, "[`foo`]".into()),
                (2, rule, "[`bar`]".into()),
                (2, rule, "[`baz`]".into()),
            ]
        );
        // A README finding carries the same shape, beside the other editorial rules.
        let readme = readme_editorial("# Model\n\n- **Engine** ([`Dockerfile`](Dockerfile))\n", &[]);
        assert_eq!(readme.len(), 1, "{readme:?}");
        assert_eq!((readme[0].file.as_str(), readme[0].line, readme[0].rule), ("README.md", 3, rule));
        assert!(readme[0].detail.ends_with("drop the backticks (bold a headline number)"));
    }

    #[test]
    fn readme_editorial_catches_drift() {
        let wall = format!("# Model\n\n{}\n", vec!["word"; README_LINE_MAX_WORDS + 5].join(" "));
        assert!(readme_editorial(&wall, &[]).iter().any(|f| f.rule == "wall of text"));

        let jargon = "# Model\n\nSet `LAB_GDN_SLOTS=1` and run serve-kit for the owner.\n";
        assert_eq!(readme_editorial(jargon, &[]).iter().filter(|f| f.rule == "internal jargon").count(), 1);

        // A lab prefix is jargon only through the owner's deny file, and the finding names the rule, not the word.
        let prefix = "# Model\n\nSet `LAB_GDN_SLOTS=1` before the boot.\n";
        assert!(readme_editorial(prefix, &[]).is_empty());
        let private = crate::hygiene::deny_rules("# private\nlab_[a-z0-9_]+\n").unwrap();
        let found = readme_editorial(prefix, &private);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].detail.starts_with("deny-file pattern 2") && !found[0].detail.contains("LAB_"));

        let link_only = "# Model\n\nSee [bench](bench/serve-kit/lab_run.txt) for details.\n";
        assert!(readme_editorial(link_only, &private).is_empty());

        let dense = "| r15 | `-3.6%` c1 · `-3.0%` p · `-4.4%` c4 · `-4.6%` c8 |\n";
        assert!(readme_editorial(dense, &[]).iter().any(|f| f.rule == "dense table cell"));

        let grouped = "| GPU | <ul><li>`+1%` a</li><li>`+2%` b</li><li>`+3%` c</li><li>`+4%` d</li></ul> |\n";
        assert!(readme_editorial(grouped, &[]).is_empty());

        let bloat = format!(
            "## How the configuration fits and scales\n{}\n",
            (0..HOW_IT_FITS_MAX_BULLETS + 1).map(|i| format!("- **Item {i}**")).collect::<Vec<_>>().join("\n")
        );
        assert!(readme_editorial(&bloat, &[]).iter().any(|f| f.rule == "section bloat"));

        let changes_bloat = format!(
            "## Changes, configs, and patches applied\n{}\n",
            (0..CHANGES_MAX_BULLETS + 1).map(|i| format!("- **Release {i}**")).collect::<Vec<_>>().join("\n")
        );
        assert!(readme_editorial(&changes_bloat, &[]).iter().any(|f| f.rule == "section bloat"));
    }

    #[test]
    fn prose_flags_unbacked_lossless_claims() {
        for bad in [
            "The FP4 quant is lossless across coding tasks.",
            "This build is near-lossless on every benchmark.",
            "Expect zero quality loss versus BF16.",
            "Measured no degradation after quantizing KV cache.",
        ] {
            let found = prose("README.md", bad);
            assert!(found.iter().any(|f| f.rule == "mannered word"), "expected finding for {bad:?}, got {found:?}");
        }
        // Quoting actual measured KL stays clean.
        assert!(prose("README.md", "Mean KL is 0.0182 nats (97.9% top-1, 0/1,000 high-confidence flips).").is_empty());
    }

    #[test]
    fn prose_respects_tilde_indented_and_nested_code_fences() {
        let md = "\
~~~bash
echo \"lossless! Why?\"
~~~

  ```text
  indented fence with lossless!
  ```

````markdown
```bash
nested fence with lossless!
```
````
";
        assert!(prose("README.md", md).is_empty(), "{:?}", prose("README.md", md));
    }
}
