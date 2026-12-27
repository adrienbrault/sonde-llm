//! Licence provenance for a recipe repository: every regular file under `patches/` and `docker/` (what the image build
//! copies in) carries an `SPDX-License-Identifier` header in its first lines, or is listed by path in
//! SOURCE-INVENTORY.json or a THIRD_PARTY.md table row. A listing gives the SPDX expression and, for a file taken from
//! elsewhere, its upstream and full commit; an inventory entry with neither upstream nor commit is original work, for
//! files that cannot carry a comment (JSON, binaries), one file per entry. A path ending in `/` covers every file below
//! it, for files taken from elsewhere. Expressions
//! are checked against a curated, embedded subset of the SPDX lists, so the lint needs no network;
//! `LicenseRef-<name>` covers any other licence. No SBOM is generated.

use std::collections::HashSet;
use std::io::BufRead;
use std::path::Path;
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use super::lint::Finding;
use crate::bench::receipt::Credit;

const IDS: &str = include_str!("../../assets/recipe/spdx-ids.txt");
pub const INVENTORY: &str = "SOURCE-INVENTORY.json";
pub const INVENTORY_SCHEMA: &str = "sonde-llm/source-inventory/v1";
const HEADER: &str = "SPDX-License-Identifier:";
/// What may precede the tag on a header line besides whitespace.
const COMMENT_LEADERS: [&str; 8] = ["#", "//", "/*", "<!--", "--", ";", "{#", "*"];
/// Room for a shebang, an encoding line or a short banner above the header.
const HEADER_LINES: usize = 10;
/// The directories whose files ship in the image, so each needs a known licence.
const DIRS: [&str; 2] = ["patches", "docker"];

/// The known identifiers, lowercased: SPDX matches identifiers without regard to case.
struct Known {
    licenses: HashSet<String>,
    exceptions: HashSet<String>,
}

static KNOWN: LazyLock<Known> = LazyLock::new(|| {
    let mut known = Known { licenses: HashSet::new(), exceptions: HashSet::new() };
    let mut exceptions = false;
    for line in IDS.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        if line == "[exceptions]" {
            exceptions = true;
        } else if exceptions {
            known.exceptions.insert(line.to_ascii_lowercase());
        } else {
            known.licenses.insert(line.to_ascii_lowercase());
        }
    }
    known
});

static LICENSE_REF: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(DocumentRef-[A-Za-z0-9.-]+:)?LicenseRef-[A-Za-z0-9.-]+$").expect("built-in SPDX pattern")
});
/// A full git commit: SHA-1 (40 hex digits) or SHA-256 (64).
static COMMIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(?:[0-9a-fA-F]{64}|[0-9a-fA-F]{40})\b").expect("built-in commit pattern"));
static SEPARATOR_CELL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^:?-+:?$").expect("built-in table separator pattern"));
static CODE_SPAN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"`([^`]+)`").expect("built-in code span pattern"));

/// Checks an SPDX licence expression: known licence IDs or `LicenseRef-`s joined by `AND`/`OR` (upper case), an
/// exception after `WITH`, and balanced parentheses. The error names the offending token.
pub fn check(expr: &str) -> Result<(), String> {
    let tokens = tokenize(expr);
    let mut p = Parser { tokens: &tokens, at: 0 };
    p.or_expr()?;
    match p.peek() {
        None => Ok(()),
        Some(t) => {
            Err(format!("unexpected `{t}` after a complete expression (operators are AND, OR and WITH, upper case)"))
        }
    }
}

/// Whitespace-separated words, with each parenthesis its own token.
fn tokenize(expr: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for word in expr.split_whitespace() {
        let mut rest = word;
        while !rest.is_empty() {
            let cut = match rest.find(['(', ')']) {
                Some(0) => 1,
                Some(i) => i,
                None => rest.len(),
            };
            out.push(&rest[..cut]);
            rest = &rest[cut..];
        }
    }
    out
}

/// Recursive descent over SPDX's grammar: OR binds loosest, then AND; WITH applies to one licence.
struct Parser<'a> {
    tokens: &'a [&'a str],
    at: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&'a str> {
        self.tokens.get(self.at).copied()
    }

    fn next(&mut self) -> Option<&'a str> {
        let t = self.peek();
        self.at += usize::from(t.is_some());
        t
    }

    fn or_expr(&mut self) -> Result<(), String> {
        self.and_expr()?;
        while self.peek() == Some("OR") {
            self.at += 1;
            self.and_expr()?;
        }
        Ok(())
    }

    fn and_expr(&mut self) -> Result<(), String> {
        self.operand()?;
        while self.peek() == Some("AND") {
            self.at += 1;
            self.operand()?;
        }
        Ok(())
    }

    fn operand(&mut self) -> Result<(), String> {
        let before = self.at.checked_sub(1).map(|i| self.tokens[i]);
        match self.next() {
            None => Err(match before {
                Some(t) => format!("a licence is missing after `{t}`"),
                None => "an empty licence expression".into(),
            }),
            Some("(") => {
                self.or_expr()?;
                match self.next() {
                    Some(")") => Ok(()),
                    Some(t) => Err(format!("`{t}` where `)` belongs")),
                    None => Err("a `(` is never closed".into()),
                }
            }
            Some(t @ (")" | "AND" | "OR" | "WITH")) => Err(format!("`{t}` where a licence ID belongs")),
            Some(id) => {
                license(id)?;
                if self.peek() != Some("WITH") {
                    return Ok(());
                }
                self.at += 1;
                match self.next() {
                    Some(e) if KNOWN.exceptions.contains(&e.to_ascii_lowercase()) => Ok(()),
                    Some(e) => Err(format!("`{e}` after WITH is not a known SPDX exception")),
                    None => Err("an exception is missing after `WITH`".into()),
                }
            }
        }
    }
}

fn license(id: &str) -> Result<(), String> {
    // `<id>+` is SPDX's "this version or later" on a listed licence.
    let base = id.strip_suffix('+').filter(|b| !b.ends_with('+')).unwrap_or(id);
    let known = |s: &str| KNOWN.licenses.contains(&s.to_ascii_lowercase());
    if LICENSE_REF.is_match(id) || known(id) || known(base) {
        Ok(())
    } else {
        Err(format!("`{id}` is not a known SPDX licence ID (another licence is written LicenseRef-<name>)"))
    }
}

/// The empty SOURCE-INVENTORY.json `recipe init` writes.
pub fn empty_inventory() -> String {
    let v = serde_json::json!({"schema": INVENTORY_SCHEMA, "files": []});
    format!("{}\n", serde_json::to_string_pretty(&v).expect("a literal serializes"))
}

/// Whether `line` is an SPDX header: the tag preceded only by whitespace and a comment leader, so a sentence that
/// mentions the tag is still read as prose.
pub fn is_header_line(line: &str) -> bool {
    line.find(HEADER).is_some_and(|at| {
        let lead = line[..at].trim();
        lead.is_empty() || COMMENT_LEADERS.contains(&lead)
    })
}

#[derive(Deserialize, Serialize)]
struct Inventory {
    schema: String,
    #[serde(default)]
    files: Vec<Entry>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    credits: Vec<Credit>,
}

/// Missing fields read as empty, so each one is reported by name instead of failing the whole file.
#[derive(Deserialize, Serialize, Default)]
#[serde(default)]
struct Entry {
    path: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    upstream: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    commit: String,
    spdx: String,
}

/// Read the `credits` entries recorded in `<root>/SOURCE-INVENTORY.json` (empty when absent).
pub fn read_credits(root: &Path) -> Result<Vec<Credit>, String> {
    let path = if root.is_file() { root.to_path_buf() } else { root.join(INVENTORY) };
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let inv: Inventory = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    if inv.schema != INVENTORY_SCHEMA {
        return Err(format!("{}: schema {:?}, expected {INVENTORY_SCHEMA:?}", path.display(), inv.schema));
    }
    Ok(inv.credits)
}

/// Read `credits` from an explicit file or directory containing `SOURCE-INVENTORY.json`; missing path is an error.
pub fn read_credits_required(path: &Path) -> Result<Vec<Credit>, String> {
    let target = if path.is_dir() { path.join(INVENTORY) } else { path.to_path_buf() };
    let text = std::fs::read_to_string(&target).map_err(|e| format!("{}: {e}", target.display()))?;
    let inv: Inventory = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", target.display()))?;
    if inv.schema != INVENTORY_SCHEMA {
        return Err(format!("{}: schema {:?}, expected {INVENTORY_SCHEMA:?}", target.display(), inv.schema));
    }
    Ok(inv.credits)
}

/// Append (or deduplicate) a [`Credit`] entry in `<root>/SOURCE-INVENTORY.json`, creating the file if missing.
pub fn append_credit(root: &Path, credit: Credit) -> Result<std::path::PathBuf, String> {
    if credit.author.trim().is_empty() || credit.what.trim().is_empty() {
        return Err("credit requires non-empty --author and --what".into());
    }
    let path = root.join(INVENTORY);
    let mut inv = match std::fs::read_to_string(&path) {
        Ok(text) => {
            let parsed: Inventory = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            if parsed.schema != INVENTORY_SCHEMA {
                return Err(format!("{}: schema {:?}, expected {INVENTORY_SCHEMA:?}", path.display(), parsed.schema));
            }
            parsed
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            Inventory { schema: INVENTORY_SCHEMA.into(), files: Vec::new(), credits: Vec::new() }
        }
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    if !inv.credits.contains(&credit) {
        inv.credits.push(credit);
    }
    let mut bytes = serde_json::to_vec_pretty(&inv).map_err(|e| format!("serializing {INVENTORY}: {e}"))?;
    bytes.push(b'\n');
    std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

fn full_commit(s: &str) -> bool {
    matches!(s.len(), 40 | 64) && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// `p` without `.` components or doubled slashes, keeping the trailing `/` that marks a directory entry.
fn normalise(p: &str) -> String {
    let mut out = p.split('/').filter(|c| !c.is_empty() && *c != ".").collect::<Vec<_>>().join("/");
    if (p.ends_with('/') || p.ends_with("/.")) && !out.is_empty() {
        out.push('/');
    }
    out
}

/// Whether `pattern` names `file`: the same path, or a `/`-ending directory above it.
fn covers(pattern: &str, file: &str) -> bool {
    pattern == file || (pattern.ends_with('/') && file.starts_with(pattern))
}

/// A THIRD_PARTY.md table row: the paths in its code spans, and whether a cell holds a full commit and the licence
/// column a valid SPDX expression.
struct Row {
    line: usize,
    paths: Vec<String>,
    commit: bool,
    spdx: bool,
}

/// A table row's cells, without the outer pipes. An escaped `\|` (required inside a table, code spans included) stays
/// in its cell.
fn cells(line: &str) -> Vec<String> {
    let t = line.trim();
    let t = t.strip_prefix('|').unwrap_or(t);
    let t = t.strip_suffix('|').filter(|r| !r.ends_with('\\')).unwrap_or(t);
    let mut out = vec![String::new()];
    let mut chars = t.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek() == Some(&'|') => {
                out.last_mut().expect("never empty").push('|');
                chars.next();
            }
            '|' => out.push(String::new()),
            c => out.last_mut().expect("never empty").push(c),
        }
    }
    out.iter().map(|c| c.trim().to_string()).collect()
}

fn is_separator(line: &str) -> bool {
    line.trim_start().starts_with('|') && cells(line).iter().all(|c| SEPARATOR_CELL.is_match(c))
}

/// A cell as an expression: code spans and surrounding `*`/`_` emphasis are formatting, not part of the licence.
fn cell_expression(cell: &str) -> String {
    cell.replace('`', "").trim().trim_matches(['*', '_']).trim().to_string()
}

/// The table rows outside code fences. A table's header row (the row above its `|---|` separator) names the licence
/// columns (Licence, License, Licensing or SPDX); only a table without a header row reads the expression from any
/// cell, so a component name that happens to be a licence ID never stands in for a missing licence.
fn rows(text: &str) -> Vec<Row> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    let mut fence = false;
    let mut in_table = false;
    // None: the table has no header row.
    let mut licence_columns: Option<Vec<usize>> = None;
    for (i, line) in lines.iter().enumerate() {
        let t = line.trim_start();
        if t.starts_with("```") || t.starts_with("~~~") {
            fence = !fence;
        }
        if fence || !t.starts_with('|') {
            in_table = false;
            continue;
        }
        let cells = cells(line);
        if !in_table {
            in_table = true;
            licence_columns = None;
            if lines.get(i + 1).is_some_and(|next| is_separator(next)) {
                let names = |c: &str| ["licenc", "licens", "spdx"].iter().any(|n| c.to_lowercase().contains(n));
                licence_columns = Some(cells.iter().enumerate().filter(|(_, c)| names(c)).map(|(j, _)| j).collect());
                continue;
            }
        }
        if is_separator(line) {
            continue;
        }
        let valid = |c: &String| check(&cell_expression(c)).is_ok();
        let spdx = match &licence_columns {
            None => cells.iter().any(valid),
            Some(cols) => cols.iter().any(|&j| cells.get(j).is_some_and(valid)),
        };
        out.push(Row {
            line: i + 1,
            paths: CODE_SPAN.captures_iter(line).map(|c| normalise(c[1].trim())).collect(),
            commit: COMMIT.is_match(line),
            spdx,
        });
    }
    out
}

/// A tagged line among a file's first lines, and whether its expression parses.
struct Header {
    line: usize,
    text: String,
    parsed: Result<(), String>,
}

/// The expression after the tag on `line`, without a trailing comment closer.
fn tag(line: &str) -> Option<&str> {
    let at = line.find(HEADER)?;
    let mut expr = line[at + HEADER.len()..].trim();
    for closer in ["-->", "*/", "#}"] {
        expr = expr.strip_suffix(closer).unwrap_or(expr).trim_end();
    }
    Some(expr)
}

/// The first tagged line in the window whose expression parses, else the first tagged line.
fn header(path: &Path) -> std::io::Result<Option<Header>> {
    let mut reader = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut buf = Vec::new();
    let mut first = None;
    for i in 0..HEADER_LINES {
        buf.clear();
        if reader.read_until(b'\n', &mut buf)? == 0 {
            break;
        }
        let line = String::from_utf8_lossy(&buf);
        let Some(expr) = tag(&line) else { continue };
        let h = Header { line: i + 1, text: line.trim_end().into(), parsed: check(expr) };
        if h.parsed.is_ok() {
            return Ok(Some(h));
        }
        first.get_or_insert(h);
    }
    Ok(first)
}

/// Every regular file under `root/dir`, repository-relative and sorted; names starting with `.` are skipped.
fn files_under(root: &Path, dir: &str, out: &mut Vec<String>, errors: &mut Vec<Finding>) {
    let entries = match std::fs::read_dir(root.join(dir)) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => {
            errors.push(finding(dir, 0, "spdx", format!("cannot list the directory: {e}"), ""));
            return;
        }
    };
    let mut entries: Vec<_> = entries.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let rel = format!("{dir}/{name}");
        match e.file_type() {
            Ok(t) if t.is_dir() => files_under(root, &rel, out, errors),
            Ok(t) if t.is_file() => out.push(rel),
            // A link to a file ships as that file, checked by the link's path; a linked directory is not followed,
            // so a link cannot loop.
            Ok(t) if t.is_symlink() && std::fs::metadata(e.path()).is_ok_and(|m| m.is_file()) => out.push(rel),
            _ => {}
        }
    }
}

fn finding(file: &str, line: usize, rule: &'static str, detail: String, text: &str) -> Finding {
    Finding { file: file.into(), line, rule, detail, text: text.into() }
}

/// The inventory's normalised paths and the findings about the file and each entry: `inventory` for an unreadable
/// file, a path that is not repository-relative or names nothing, an upstream without a commit or the reverse, or a
/// short commit; `spdx-id` for an expression that does not parse. A missing file is an empty inventory.
fn inventory(root: &Path, out: &mut Vec<Finding>) -> Vec<String> {
    let text = match std::fs::read_to_string(root.join(INVENTORY)) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        Err(e) => {
            out.push(finding(INVENTORY, 0, "inventory", e.to_string(), ""));
            return Vec::new();
        }
    };
    let inv: Inventory = match serde_json::from_str(&text) {
        Ok(inv) => inv,
        Err(e) => {
            out.push(finding(INVENTORY, e.line(), "inventory", format!("not readable as {INVENTORY_SCHEMA}: {e}"), ""));
            return Vec::new();
        }
    };
    if inv.schema != INVENTORY_SCHEMA {
        let detail = format!("schema is {:?}, expected {INVENTORY_SCHEMA:?}", inv.schema);
        out.push(finding(INVENTORY, 0, "inventory", detail, ""));
        return Vec::new();
    }
    let mut paths = Vec::new();
    for e in &inv.files {
        // serde_json keeps no positions: the entry's line is where its path string first appears.
        let quoted = serde_json::to_string(&e.path).unwrap_or_default();
        let line = text.lines().position(|l| l.contains(&quoted)).map_or(0, |i| i + 1);
        let mut report = |rule, detail: String| out.push(finding(INVENTORY, line, rule, detail, ""));
        let name = normalise(&e.path);
        if e.path.starts_with('/') || name.is_empty() || name.split('/').any(|c| c == "..") {
            report("inventory", format!("path {:?} is not a repository-relative path", e.path));
            continue;
        }
        let target = root.join(&name);
        if !target.exists() {
            report("inventory", format!("{name} names no file or directory: remove the stale entry"));
        } else if !name.ends_with('/') && target.is_dir() {
            report("inventory", format!("{name} is a directory: end it with `/` to cover the files below it"));
        }
        let both = "a file taken from elsewhere names both, original work neither";
        match (e.upstream.trim().is_empty(), e.commit.trim().is_empty()) {
            (true, false) => report("inventory", format!("{name}: `commit` without `upstream`: {both}")),
            (false, true) => report("inventory", format!("{name}: `upstream` without `commit`: {both}")),
            // A directory can mix original files with vendored ones: original work is listed file by file.
            (true, true) if name.ends_with('/') => report(
                "inventory",
                format!(
                    "{name}: original work is listed file by file; a directory entry names its upstream and commit"
                ),
            ),
            _ => {}
        }
        if !e.commit.is_empty() && !full_commit(&e.commit) {
            report("inventory", format!("{name}: commit {:?} is not a full 40- or 64-hex commit", e.commit));
        }
        if let Err(why) = check(&e.spdx) {
            report("spdx-id", format!("{name}: {why}"));
        }
        paths.push(name);
    }
    for (idx, c) in inv.credits.iter().enumerate() {
        if c.author.trim().is_empty() || c.what.trim().is_empty() {
            out.push(finding(
                INVENTORY,
                0,
                "inventory",
                format!("credits[{idx}] must name a non-empty `author` and `what`"),
                "",
            ));
        }
    }
    paths
}

/// Every licence finding for the repository at `root`. A file passes with a header that parses or with a listing; an
/// unlisted file with a tag that does not parse is `spdx-id`, not also `spdx`. A file matched by an inventory entry
/// with a defect gets that entry's finding only.
pub fn findings(root: &Path) -> Vec<Finding> {
    let mut out = Vec::new();
    let listed = inventory(root, &mut out);
    let rows = std::fs::read_to_string(root.join("THIRD_PARTY.md")).map(|t| rows(&t)).unwrap_or_default();
    let mut files = Vec::new();
    for dir in DIRS {
        files_under(root, dir, &mut files, &mut out);
    }
    for file in &files {
        let header = match header(&root.join(file)) {
            Ok(h) => h,
            Err(e) => {
                out.push(finding(file, 0, "spdx", format!("cannot read the file: {e}"), ""));
                continue;
            }
        };
        if header.as_ref().is_some_and(|h| h.parsed.is_ok()) || listed.iter().any(|p| covers(p, file)) {
            continue;
        }
        let listing: Vec<&Row> = rows.iter().filter(|r| r.paths.iter().any(|p| covers(p, file))).collect();
        if listing.iter().any(|r| r.commit && r.spdx) {
            continue;
        }
        if let Some(Header { line, text, parsed: Err(why) }) = header {
            out.push(finding(file, line, "spdx-id", why, &text));
            continue;
        }
        let mut detail = format!(
            "no `{HEADER}` line in its first {HEADER_LINES} lines and no listing: add the header (MIT for original \
             work), or list it with its SPDX ID in {INVENTORY} (plus upstream and full commit when taken from \
             elsewhere) or in a THIRD_PARTY.md row with its full commit"
        );
        for r in listing {
            let missing = match (r.commit, r.spdx) {
                (false, false) => "a full commit and an SPDX expression",
                (false, true) => "a full commit",
                _ => "an SPDX expression",
            };
            detail.push_str(&format!("; THIRD_PARTY.md:{} lists it without {missing}", r.line));
        }
        out.push(finding(file, 0, "spdx", detail, ""));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expressions_follow_the_spdx_grammar() {
        for ok in [
            "MIT",
            "Apache-2.0 WITH LLVM-exception",
            "(MIT OR Apache-2.0) AND BSD-3-Clause",
            "LicenseRef-NVIDIA-Proprietary",
            "DocumentRef-spdx-tool-1.2:LicenseRef-MIT-Style-2",
            "mit OR apache-2.0",
            "GPL-2.0-or-later WITH Linux-syscall-note",
            "((MIT))",
            "Apache-2.0+",
            // Deprecated identifiers are still valid SPDX.
            "GPL-2.0",
            "GPL-2.0+ WITH Linux-syscall-note",
            "LGPL-2.1+",
            "wxWindows",
        ] {
            assert_eq!(check(ok), Ok(()), "{ok}");
        }
        for (bad, why) in [
            ("", "empty"),
            ("MIT OR", "missing after `OR`"),
            ("Foo-1.0", "`Foo-1.0` is not a known"),
            ("MIT WITH Apache-2.0", "`Apache-2.0` after WITH"),
            ("(MIT", "never closed"),
            ("MIT)", "unexpected `)`"),
            ("MIT or Apache-2.0", "unexpected `or`"),
            ("MIT Apache-2.0", "unexpected `Apache-2.0`"),
            ("LLVM-exception", "`LLVM-exception` is not a known"),
            ("(MIT OR Apache-2.0) WITH LLVM-exception", "unexpected `WITH`"),
            ("AND MIT", "`AND` where a licence"),
            ("LicenseRef-a_b", "`LicenseRef-a_b`"),
            ("GPL-2.0++", "`GPL-2.0++` is not a known"),
        ] {
            let err = check(bad).unwrap_err();
            assert!(err.contains(why), "{bad:?}: {err}");
        }
    }

    #[test]
    fn the_embedded_lists_hold_licences_and_exceptions() {
        assert!(KNOWN.licenses.len() > 50 && KNOWN.exceptions.len() > 10);
        assert!(KNOWN.licenses.is_disjoint(&KNOWN.exceptions));
        assert!(IDS.lines().filter(|l| !l.starts_with('#')).all(|l| {
            l == "[exceptions]"
                || (!l.is_empty() && l.bytes().all(|b| b.is_ascii_alphanumeric() || b"-.+".contains(&b)))
        }));
    }

    #[test]
    fn table_rows_read_the_licence_column_outside_code_fences() {
        let sha = "0".repeat(40);
        let rows = rows(&format!(
            "intro `patches/a`\n| C | S | Commit | Licence (SPDX) |\n| --- | :-- | --- | ---: |\n| x | `./patches/a.sh`, \
             `docker/./v/` | {sha} | `Apache-2.0` |\n| curl | `patches/b.sh` | abc123 | _To write_ |\n| z | \
             `patches/c.sh` | {sha} | **MIT** |\n\n```\n| q | `patches/d.sh` | {sha} | MIT |\n```\n\n| a | b |\n| \
             `patches/e.sh` | MIT |\n"
        ));
        let lines: Vec<usize> = rows.iter().map(|r| r.line).collect();
        assert_eq!(lines, [4, 5, 6, 12, 13], "the header, separators and the fenced row are not data");
        let (x, y, z) = (&rows[0], &rows[1], &rows[2]);
        assert_eq!((x.commit, x.spdx), (true, true));
        assert_eq!(x.paths, ["patches/a.sh", "docker/v/", "Apache-2.0"]);
        assert!(covers(&x.paths[1], "docker/v/w/z.py") && !covers(&x.paths[0], "patches/a.sh.orig"));
        // `curl` names a licence, but not in the licence column.
        assert_eq!((y.commit, y.spdx), (false, false));
        assert_eq!((z.commit, z.spdx), (true, true), "emphasis is formatting");
        // A table without a header row reads any cell.
        assert!(rows[4].spdx && !rows[3].spdx);
    }

    #[test]
    fn escaped_pipes_stay_in_their_cell_and_a_header_without_a_licence_column_names_none() {
        let sha = "0".repeat(40);
        let rows = rows(&format!(
            "| C | S | Commit | Licensing |\n| --- | --- | --- | --- |\n| fetch | `docker/fetch.sh`, run as \
             `fetch.sh \\| tee log` | {sha} | MIT |\n\n| C | S | Commit | Terms |\n|---|---|---|---|\n| curl | \
             `docker/x.sh` | {sha} | see upstream |\n"
        ));
        assert_eq!(rows.len(), 2);
        assert!(rows[0].commit && rows[0].spdx, "the escaped pipe does not shift the licence column");
        assert!(!rows[1].spdx, "a header without a licence column: `curl` is a component, not a licence");
        assert_eq!(cells("| a \\| b | c |"), ["a | b", "c"]);
    }

    #[test]
    fn paths_lose_dot_components_and_keep_the_directory_slash() {
        for (p, want) in [
            ("./patches/a.sh", "patches/a.sh"),
            ("patches/./a.sh", "patches/a.sh"),
            ("patches//a.sh", "patches/a.sh"),
            ("./docker/vendor/", "docker/vendor/"),
            ("docker/vendor/.", "docker/vendor/"),
            ("./", ""),
        ] {
            assert_eq!(normalise(p), want, "{p}");
        }
    }

    #[test]
    fn a_header_is_the_first_tag_that_parses_within_ten_lines() {
        let dir = tempfile::tempdir().unwrap();
        let read = |text: &str| {
            let path = dir.path().join("f");
            std::fs::write(&path, text).unwrap();
            header(&path).unwrap().map(|h| (h.line, h.parsed.is_ok()))
        };
        assert_eq!(read("/* SPDX-License-Identifier: MIT */\n"), Some((1, true)));
        assert_eq!(read("{# SPDX-License-Identifier: Apache-2.0 #}\n"), Some((1, true)));
        assert_eq!(read("<!-- SPDX-License-Identifier: MIT -->\n"), Some((1, true)));
        assert_eq!(read("# SPDX-License-Identifier: Foo\n# SPDX-License-Identifier: MIT\n"), Some((2, true)));
        assert_eq!(read("x\n# SPDX-License-Identifier: Foo\n# SPDX-License-Identifier: Bar\n"), Some((2, false)));
        assert_eq!(read(&format!("{}# SPDX-License-Identifier: MIT\n", "x\n".repeat(9))), Some((10, true)));
        assert_eq!(read(&format!("{}# SPDX-License-Identifier: MIT\n", "x\n".repeat(10))), None, "line 11");
    }

    #[test]
    fn only_a_comment_leader_may_precede_a_header_tag() {
        for header in
            ["SPDX-License-Identifier: MIT", "  // SPDX-License-Identifier: MIT", "-- SPDX-License-Identifier: MIT"]
        {
            assert!(is_header_line(header), "{header}");
        }
        assert!(!is_header_line("Each file has an SPDX-License-Identifier: line."));
        assert!(!is_header_line("+# SPDX-License-Identifier: MIT"));
    }

    #[test]
    fn append_and_read_credits_round_trip_and_deduplicate() {
        let dir = tempfile::tempdir().unwrap();
        assert!(read_credits(dir.path()).unwrap().is_empty());
        let c1 = Credit {
            author: "@alice".into(),
            repo: Some("https://example.invalid/alice/fast-fp4".into()),
            commit: Some("0123456789abcdef".into()),
            kind: Some("adapted".into()),
            what: "4-code warp shuffle dequant trick".into(),
        };
        let path = append_credit(dir.path(), c1.clone()).unwrap();
        assert!(path.ends_with(INVENTORY));
        // Appending an identical credit deduplicates cleanly.
        append_credit(dir.path(), c1.clone()).unwrap();
        assert_eq!(read_credits(dir.path()).unwrap(), vec![c1.clone()]);
        assert_eq!(read_credits_required(&path).unwrap(), vec![c1]);
        assert!(findings(dir.path()).is_empty(), "valid credit entry passes spdx lint");

        // An empty author/what in SOURCE-INVENTORY.json is caught by lint.
        let bad = serde_json::json!({
            "schema": INVENTORY_SCHEMA,
            "files": [],
            "credits": [{"author": "", "what": "something"}]
        });
        std::fs::write(&path, serde_json::to_vec_pretty(&bad).unwrap()).unwrap();
        let fs = findings(dir.path());
        assert!(fs.iter().any(|f| f.rule == "inventory" && f.detail.contains("credits[0]")), "{fs:?}");
    }
}
