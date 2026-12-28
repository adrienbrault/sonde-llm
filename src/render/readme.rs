//! `render --readme`: rewrites a recipe README's managed blocks (`card`, `numbers`, `progression`; see
//! [`crate::recipe::blocks`]) from a qualify receipt and, for the progression, a results directory; every other
//! line stays as written. Two guards keep the numbers comparable: a README records the variant its blocks were
//! rendered from and refuses another variant's receipt unless forced, and an unpublishable receipt is refused
//! unless allowed. The numbers block keeps its evidence declarations (`receipt=`, `kl=`; see
//! [`crate::recipe::blocks::RECEIPT_ATTR`]) and refuses a receipt that would break them. Everything is planned before
//! the first write, so a refusal leaves the repository untouched.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use regex::Regex;
use sha2::{Digest, Sha256};

use super::history::{self, History};
use super::{card, markdown, measured_on};
use crate::bench::receipt::Receipt;
use crate::recipe::blocks;

/// Where card images live, relative to the README.
pub const CARD_DIR: &str = "docs/img";

static CARD_REF: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| Regex::new(r"docs/img/(recipe-card-[0-9A-Za-z]*\.png)").expect("pattern"));

pub struct Options<'a> {
    pub receipt: &'a Receipt,
    /// The receipt file's bytes, hashed into the numbers block.
    pub receipt_bytes: &'a [u8],
    /// The results directory scan for the progression block; without it that block is kept as it is.
    pub history: Option<&'a History>,
    /// A card rendered elsewhere (PNG); without it, sonde-llm's own card for the receipt.
    pub card: Option<Vec<u8>>,
    /// Render a receipt of another variant than the README records.
    pub force: bool,
    /// Render a receipt that is not publishable (its blocks say so).
    pub allow_unpublishable: bool,
    /// The waivers that apply to the receipt, shown on sonde-llm's own card.
    pub waivers: &'a [crate::release::waiver::Waiver],
    /// Re-render only these managed blocks (`blocks::NAMES`); an empty slice re-renders every block it finds.
    pub only: &'a [String],
    /// In-memory files planned to be written into the repository (used by `release ship --stage-dir` so `receipt=`
    /// can be verified before anything is written to disk).
    pub staged: &'a [(PathBuf, Vec<u8>)],
}

fn clean_lexical(path: &Path) -> PathBuf {
    path.components().filter(|c| !matches!(c, std::path::Component::CurDir)).collect()
}

fn staged_receipt_bytes<'a>(dir: &Path, rel: &str, staged: &'a [(PathBuf, Vec<u8>)]) -> Option<&'a [u8]> {
    if staged.is_empty() {
        return None;
    }
    let rel_path = Path::new(rel);
    if rel_path.is_absolute()
        || rel_path.components().any(|c| {
            matches!(
                c,
                std::path::Component::ParentDir | std::path::Component::RootDir | std::path::Component::Prefix(_)
            )
        })
    {
        return None;
    }
    let want = clean_lexical(&dir.join(rel_path));
    staged.iter().find(|(p, _)| clean_lexical(p) == want).map(|(_, b)| b.as_slice())
}

/// What an update writes, removes and reports, computed before anything is touched.
#[derive(Debug)]
pub struct Plan {
    pub readme: String,
    pub write: Vec<(PathBuf, Vec<u8>)>,
    pub remove: Vec<PathBuf>,
    pub report: Vec<String>,
}

/// Plans the update of the README at `path`, whose current text is `current`.
pub fn plan(path: &Path, current: &str, o: &Options) -> Result<Plan, String> {
    let r = o.receipt;
    let found = blocks::parse(current).map_err(|errors| {
        let lines: Vec<String> = errors.iter().map(|e| format!("line {}: {}", e.line, e.message)).collect();
        format!("{}: managed-block markers: {}", path.display(), lines.join("; "))
    })?;
    if found.is_empty() {
        return Err(format!(
            "{}: no managed blocks; `sonde-llm recipe init` writes them, or add `{}` and `{}` around the lines to own",
            path.display(),
            blocks::start_marker("numbers", &[]),
            blocks::end_marker("numbers")
        ));
    }
    // `--only` narrows the rewrite; a name the README lacks is a typo, not a no-op.
    let only: Option<std::collections::BTreeSet<&str>> = if o.only.is_empty() {
        None
    } else {
        let mut names = std::collections::BTreeSet::new();
        for name in o.only {
            if !blocks::NAMES.contains(&name.as_str()) {
                return Err(format!(
                    "{}: --only names `{name}`, which is not one of {:?}",
                    path.display(),
                    blocks::NAMES
                ));
            }
            if !found.iter().any(|b| b.name == *name) {
                return Err(format!("{}: --only names `{name}`, which the README does not have", path.display()));
            }
            names.insert(name.as_str());
        }
        Some(names)
    };
    let re_renders = |name: &str| only.as_ref().is_none_or(|names| names.contains(name));
    if r.mode != "qualify" && !(o.allow_unpublishable && r.mode == "screen") {
        return Err(format!(
            "a {} receipt does not go into a README: publishable numbers come from `bench --mode qualify`",
            r.mode
        ));
    }
    let why = r.unpublishable_waiving(&crate::release::waiver::checks(o.waivers));
    if !why.is_empty() && !o.allow_unpublishable {
        return Err(format!("the receipt is not publishable ({}); --allow-unpublishable renders it labelled", why[0]));
    }
    let variant = r.recipe.variant();
    let recorded: std::collections::BTreeSet<&str> = found.iter().filter_map(|b| b.attr("variant")).collect();
    if recorded.len() > 1 {
        return Err(format!("{}: the managed blocks record several variants {recorded:?}", path.display()));
    }
    if let Some(&was) = recorded.first()
        && was != variant
        && !o.force
    {
        return Err(format!(
            "{} holds variant `{was}` and this receipt measured variant `{variant}` (profile `variant`): numbers of \
             different configurations do not replace each other; render into that variant's README, or pass --force \
             to switch this one",
            path.display()
        ));
    }
    if recorded.first().is_some_and(|was| *was != variant) && only.is_some() {
        return Err(format!(
            "{}: switching the variant re-renders every block, so it cannot take --only",
            path.display()
        ));
    }
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    // The numbers block's evidence declarations (`recipe lint` checks them): a README never quotes a receipt that
    // lacks a declared KL report or is not the declared file.
    if let Some(b) = found.iter().find(|b| b.name == "numbers") {
        if let Some(rel) = b.attr(blocks::RECEIPT_ATTR) {
            if rel.starts_with('/') || Path::new(rel).is_absolute() {
                return Err(format!(
                    "{}: the numbers block declares receipt={rel}, an absolute path the README would publish: give \
                     the path from the README",
                    path.display()
                ));
            }
            let declared = match staged_receipt_bytes(dir, rel, o.staged) {
                Some(bytes) => Ok(bytes.to_vec()),
                None => crate::recipe::lint::in_repo(dir, dir, rel)
                    .and_then(|p| std::fs::read(p).map_err(|e| e.to_string())),
            };
            if declared.as_deref().ok() != Some(o.receipt_bytes) {
                return Err(format!(
                    "{}: the numbers block declares receipt={rel}, which is not the receipt given ({}): copy the \
                     receipt into the repository there and render from it",
                    path.display(),
                    declared.err().unwrap_or_else(|| "other bytes".into())
                ));
            }
        }
        if let Some(names) = b.attr(blocks::KL_ATTR) {
            let carried: Vec<&str> = r.named_kl().into_iter().map(|(n, _)| n).collect();
            if let Some(missing) = names.split(',').find(|n| !carried.contains(n)) {
                return Err(format!(
                    "{}: the numbers block declares kl={names} and the receipt carries no KL report {missing}: \
                     attach it with `bench --kl-report {missing}=<kl compare --json-out>`",
                    path.display()
                ));
            }
        }
    }
    let mut out = Plan { readme: String::new(), write: Vec::new(), remove: Vec::new(), report: Vec::new() };
    let mut updates: Vec<blocks::Update> = Vec::new();
    let attrs = vec![("variant", variant)];
    for b in &found {
        if !re_renders(&b.name) {
            out.report.push(format!("{}: kept (--only)", b.name));
            continue;
        }
        match b.name.as_str() {
            "card" => {
                let png = match &o.card {
                    Some(p) if p.starts_with(b"\x89PNG\r\n\x1a\n") => p.clone(),
                    Some(_) => return Err("--card is not a PNG file".into()),
                    None => card::png_with(r, o.waivers).map_err(|e| format!("rendering the card: {e}"))?,
                };
                let name = card::file_name(&png);
                let rel = format!("{CARD_DIR}/{name}");
                let alt =
                    format!("Recipe card: {}, measured {}", r.recipe.name, measured_on(r)).replace(['[', ']'], "");
                updates.push(blocks::Update { name: "card", attrs: attrs.clone(), body: format!("![{alt}]({rel})") });
                let target = dir.join(&rel);
                if std::fs::read(&target).ok().as_deref() != Some(png.as_slice()) {
                    out.write.push((target, png));
                }
                for line in blocks::body(current, b) {
                    for c in CARD_REF.captures_iter(line) {
                        let old = dir.join(CARD_DIR).join(&c[1]);
                        if c[1] != name && old.is_file() && !out.remove.contains(&old) {
                            out.remove.push(old);
                        }
                    }
                }
                out.report.push(format!("card: {rel}"));
            }
            "numbers" => {
                let sha = hex::encode(Sha256::digest(o.receipt_bytes));
                let mut kept = attrs.clone();
                kept.extend(
                    [blocks::RECEIPT_ATTR, blocks::KL_ATTR].into_iter().filter_map(|k| b.attr(k).map(|v| (k, v))),
                );
                updates.push(blocks::Update {
                    name: "numbers",
                    attrs: kept,
                    body: markdown::readme_numbers(r, &sha[..8]),
                });
                out.report.push(format!("numbers: receipt {} measured {}", &sha[..8], measured_on(r)));
            }
            "progression" => match o.history {
                // Named in --only but impossible to render: say so instead of keeping it silently.
                None if only.is_some() => {
                    return Err(format!(
                        "{}: --only names `progression`, which needs --history-dir to re-render",
                        path.display()
                    ));
                }
                None => out.report.push("progression: kept (no --history-dir)".into()),
                Some(h) => match history::readme_table(h, &r.recipe.model, variant, o.allow_unpublishable) {
                    Some((table, rows)) => {
                        updates.push(blocks::Update { name: "progression", attrs: attrs.clone(), body: table });
                        out.report.push(format!("progression: {rows} receipt(s) of variant `{variant}`"));
                        // A receipt or release note left out of the table is said, never silently missing.
                        for u in &h.unreadable {
                            out.report.push(format!("progression: unreadable {}: {}", u.path, u.error));
                        }
                    }
                    None => {
                        return Err(format!(
                            "the results directory holds no {}qualify receipt of model `{}`, variant `{variant}`, \
                             for the progression",
                            if o.allow_unpublishable { "" } else { "publishable " },
                            r.recipe.model
                        ));
                    }
                },
            },
            _ => unreachable!("blocks::parse accepts only known names"),
        }
    }
    // A variant switch must re-render every block, or the README would hold two variants' numbers.
    if recorded.first().is_some_and(|was| *was != variant)
        && let Some(b) = found.iter().find(|b| !updates.iter().any(|u| u.name == b.name))
    {
        return Err(format!(
            "switching the variant re-renders every block; `{}` would be kept (give --history-dir)",
            b.name
        ));
    }
    out.readme = blocks::replace(current, &found, &updates);
    Ok(out)
}

/// Writes the new card, then the README (through a temporary file renamed over it), then removes the replaced
/// cards, so the README never links a card that is not there yet.
pub fn apply(path: &Path, plan: &Plan) -> Result<(), String> {
    for (target, bytes) in &plan.write {
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        std::fs::write(target, bytes).map_err(|e| format!("{}: {e}", target.display()))?;
    }
    let tmp = path.with_extension("md.sonde-llm-tmp");
    std::fs::write(&tmp, &plan.readme).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))?;
    for old in &plan.remove {
        std::fs::remove_file(old).map_err(|e| format!("{}: {e}", old.display()))?;
    }
    Ok(())
}

static REF_DEF: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| Regex::new(r"^( {0,3}\[[^\]]+\]:\s*)(<[^>]*>|\S+)").expect("pattern"));
static MD_DEST: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| Regex::new(r"(!?\[[^\]]*\]\(\s*)(<[^>]*>|[^)\s]+)").expect("pattern"));
static HTML_IMG_SRC: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
    Regex::new(r#"(?i)(<img\b[^>]*?\bsrc\s*=\s*)(?:"([^"]*)"|'([^']*)'|([^\s>]+))"#).expect("pattern")
});
static HTML_SOURCE_SRCSET: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
    Regex::new(r#"(?i)(<source\b[^>]*?\bsrcset\s*=\s*)(?:"([^"]*)"|'([^']*)'|([^\s>]+))"#).expect("pattern")
});

fn normalize_lexical(path: &Path) -> Option<PathBuf> {
    let abs = if path.is_absolute() { path.to_path_buf() } else { std::env::current_dir().ok()?.join(path) };
    let mut out = PathBuf::new();
    for c in abs.components() {
        match c {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !out.pop() {
                    return None;
                }
            }
            other => out.push(other),
        }
    }
    Some(out)
}

/// Path of `chart_out` relative to `readme_path`'s parent directory (`/`-separated, `""` when identical),
/// computed purely lexically so it works in `--dry-run` / `--check` before `chart_out` exists on disk.
pub fn chart_dir_rel(readme_path: &Path, chart_out: &Path) -> Option<String> {
    let readme_dir = readme_path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let base = normalize_lexical(readme_dir)?;
    let target = normalize_lexical(chart_out)?;
    let base_c: Vec<_> = base.components().collect();
    let target_c: Vec<_> = target.components().collect();
    if base_c.first() != target_c.first() {
        return None;
    }
    let common = base_c.iter().zip(&target_c).take_while(|(a, b)| a == b).count();
    let mut rel = Vec::new();
    for _ in common..base_c.len() {
        rel.push("..".to_string());
    }
    for c in &target_c[common..] {
        rel.push(c.as_os_str().to_string_lossy().into_owned());
    }
    Some(rel.join("/"))
}

/// Byte spans of inline CommonMark code spans (`` `...` ``) on a single line.
fn inline_code_spans(line: &str) -> Vec<(usize, usize)> {
    let bytes = line.as_bytes();
    let mut spans = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'`' {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && bytes[i] == b'`' {
            i += 1;
        }
        let ticks = i - start;
        let mut j = i;
        let mut closed = None;
        while j < bytes.len() {
            if bytes[j] == b'`' {
                let run_start = j;
                while j < bytes.len() && bytes[j] == b'`' {
                    j += 1;
                }
                if j - run_start == ticks {
                    closed = Some(j);
                    break;
                }
            } else {
                j += 1;
            }
        }
        if let Some(end) = closed {
            spans.push((start, end));
            i = end;
        }
    }
    spans
}

fn rewrite_chart_dest(dest: &str, hashes: &BTreeMap<String, String>) -> Option<String> {
    let q_idx = dest.find('?');
    let h_idx = dest.find('#');
    let path_end = match (q_idx, h_idx) {
        (Some(q), Some(h)) => q.min(h),
        (Some(q), None) => q,
        (None, Some(h)) => h,
        (None, None) => dest.len(),
    };
    let path_part = &dest[..path_end];
    if path_part.contains("://") || path_part.starts_with("//") {
        return None;
    }
    let fragment = h_idx.map_or("", |h| &dest[h..]);
    let (prefix, clean) = match path_part.strip_prefix("./") {
        Some(rest) => ("./", rest),
        None => ("", path_part),
    };
    let sha8 = hashes.get(clean)?;
    Some(format!("{prefix}{clean}?v={sha8}{fragment}"))
}

fn rewrite_srcset(srcset: &str, hashes: &BTreeMap<String, String>) -> Option<String> {
    let mut changed = false;
    let mut parts = Vec::new();
    for item in srcset.split(',') {
        let lead_len = item.len() - item.trim_start().len();
        let lead = &item[..lead_len];
        let rest = &item[lead_len..];
        let url_end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        let url = &rest[..url_end];
        let tail = &rest[url_end..];
        if let Some(new_url) = rewrite_chart_dest(url, hashes) {
            if new_url != url {
                changed = true;
            }
            parts.push(format!("{lead}{new_url}{tail}"));
        } else {
            parts.push(item.to_string());
        }
    }
    changed.then(|| parts.join(","))
}

fn rewrite_line_outside_code(line: &str, hashes: &BTreeMap<String, String>) -> String {
    let (body, eol) = match line.strip_suffix("\r\n") {
        Some(b) => (b, "\r\n"),
        None => match line.strip_suffix('\n') {
            Some(b) => (b, "\n"),
            None => (line, ""),
        },
    };
    // 1. Reference link definition (`[label]: dest` or `[label]: <dest>`).
    if let Some(c) = REF_DEF.captures(body) {
        let m = c.get(2).expect("dest");
        let raw = m.as_str();
        let (angle, inner) = match raw.strip_prefix('<').and_then(|s| s.strip_suffix('>')) {
            Some(s) => (true, s),
            None => (false, raw),
        };
        if let Some(new_dest) = rewrite_chart_dest(inner, hashes) {
            let replaced = if angle { format!("<{new_dest}>") } else { new_dest };
            return format!("{}{}{}{eol}", &body[..m.start()], replaced, &body[m.end()..]);
        }
        return line.to_string();
    }

    let spans = inline_code_spans(body);
    let in_code = |pos: usize| spans.iter().any(|&(s, e)| pos >= s && pos < e);
    let mut edits: Vec<(usize, usize, String)> = Vec::new();

    // 2. Inline Markdown images & links (`![alt](dest)`, `[text](dest)`).
    for c in MD_DEST.captures_iter(body) {
        let whole = c.get(0).expect("match");
        if in_code(whole.start()) {
            continue;
        }
        let m = c.get(2).expect("dest");
        let raw = m.as_str();
        let (angle, inner) = match raw.strip_prefix('<').and_then(|s| s.strip_suffix('>')) {
            Some(s) => (true, s),
            None => (false, raw),
        };
        if let Some(new_dest) = rewrite_chart_dest(inner, hashes) {
            let replaced = if angle { format!("<{new_dest}>") } else { new_dest };
            if replaced != raw {
                edits.push((m.start(), m.end(), replaced));
            }
        }
    }

    // 3. HTML `<img src="...">`.
    for c in HTML_IMG_SRC.captures_iter(body) {
        let whole = c.get(0).expect("match");
        if in_code(whole.start()) {
            continue;
        }
        if let Some(m) = c.get(2).or_else(|| c.get(3)).or_else(|| c.get(4))
            && let Some(new_dest) = rewrite_chart_dest(m.as_str(), hashes)
            && new_dest != m.as_str()
        {
            edits.push((m.start(), m.end(), new_dest));
        }
    }

    // 4. HTML `<source srcset="...">` (GitHub dark/light `<picture>` blocks).
    for c in HTML_SOURCE_SRCSET.captures_iter(body) {
        let whole = c.get(0).expect("match");
        if in_code(whole.start()) {
            continue;
        }
        if let Some(m) = c.get(2).or_else(|| c.get(3)).or_else(|| c.get(4))
            && let Some(new_srcset) = rewrite_srcset(m.as_str(), hashes)
        {
            edits.push((m.start(), m.end(), new_srcset));
        }
    }

    if edits.is_empty() {
        return line.to_string();
    }
    edits.sort_by_key(|(s, _, _)| *s);
    let mut out = String::with_capacity(line.len() + 32);
    let mut cursor = 0;
    for (s, e, rep) in edits {
        if s < cursor {
            continue;
        }
        out.push_str(&body[cursor..s]);
        out.push_str(&rep);
        cursor = e;
    }
    out.push_str(&body[cursor..]);
    out.push_str(eol);
    out
}

/// Stamp `?v=<sha8>` cache-busters onto README references pointing to files in `charts` (`.svg`/`.png`, excluding
/// content-addressed `recipe-card-*.png`). Rewrites Markdown inline images/links, reference link definitions,
/// HTML `<img src>`, and `<source srcset>` while ignoring fenced code blocks, inline code spans, external URLs,
/// and any chart filename absent from `charts`.
pub fn stamp_chart_cache_busters(
    readme: &str,
    readme_path: &Path,
    chart_out: &Path,
    charts: &[(&str, &[u8])],
) -> String {
    let Some(dir) = chart_dir_rel(readme_path, chart_out) else {
        return readme.to_string();
    };
    let dir = dir.trim_matches('/');
    let mut hashes: BTreeMap<String, String> = BTreeMap::new();
    for (name, bytes) in charts {
        if name.starts_with("recipe-card-") || !(name.ends_with(".svg") || name.ends_with(".png")) {
            continue;
        }
        let sha8 = hex::encode(Sha256::digest(bytes))[..8].to_string();
        let rel = if dir.is_empty() { (*name).to_string() } else { format!("{dir}/{name}") };
        hashes.insert(rel, sha8);
    }
    if hashes.is_empty() {
        return readme.to_string();
    }

    let mut out = String::with_capacity(readme.len() + 64);
    let mut fence: Option<(char, usize)> = None;
    for line in readme.split_inclusive('\n') {
        let stripped = line.trim_end_matches(['\r', '\n']);
        let leading_spaces = stripped.chars().take_while(|&c| c == ' ').count();
        let trimmed = stripped.trim_start_matches(' ');
        if let Some((fc, flen)) = fence {
            out.push_str(line);
            if leading_spaces < 4 {
                let run = trimmed.chars().take_while(|&c| c == fc).count();
                if run >= flen && trimmed[run * fc.len_utf8()..].trim().is_empty() {
                    fence = None;
                }
            }
            continue;
        }
        if leading_spaces < 4
            && let Some(ch) = trimmed.chars().next().filter(|c| matches!(c, '`' | '~'))
        {
            let run = trimmed.chars().take_while(|&c| c == ch).count();
            if run >= 3 && (ch == '~' || !trimmed[run..].contains('`')) {
                fence = Some((ch, run));
                out.push_str(line);
                continue;
            }
        }
        out.push_str(&rewrite_line_outside_code(line, &hashes));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chart_dir_rel_handles_subdirs_siblings_and_nonexistent_paths() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        assert_eq!(chart_dir_rel(&root.join("README.md"), &root.join("docs/img")).as_deref(), Some("docs/img"));
        assert_eq!(chart_dir_rel(&root.join("docs/README.md"), &root.join("docs/img")).as_deref(), Some("img"));
        assert_eq!(chart_dir_rel(&root.join("docs/README.md"), &root.join("img")).as_deref(), Some("../img"));
        assert_eq!(chart_dir_rel(&root.join("docs/README.md"), &root.join("docs")).as_deref(), Some(""));
        // Relative inputs with differing `./` spelling normalize identically without requiring disk existence.
        assert_eq!(
            chart_dir_rel(Path::new("./recipe/README.md"), Path::new("recipe/assets/img")).as_deref(),
            Some("assets/img")
        );
    }

    #[test]
    fn stamp_chart_cache_busters_rewrites_all_destinations_and_ignores_code_and_external_urls() {
        let dir = tempfile::tempdir().unwrap();
        let readme_path = dir.path().join("README.md");
        let chart_out = dir.path().join("docs/img");
        let svg_a = b"<svg>decode</svg>";
        let svg_b = b"<svg>decode-light</svg>";
        let sha_a = &hex::encode(Sha256::digest(svg_a))[..8];
        let sha_b = &hex::encode(Sha256::digest(svg_b))[..8];

        let input = concat!(
            "![Decode](docs/img/decode.svg?v=1)\n",
            "![Upper](./docs/img/decode.svg?v=ABCDEF12#gh-dark-mode-only)\n",
            "<picture>\n",
            "  <source media=\"(prefers-color-scheme: light)\" srcset=\"docs/img/decode-light.svg?raw=true 1x, docs/img/decode.svg 2x\">\n",
            "  <img src=\"docs/img/decode.svg?raw=true\" width=\"49%\" />\n",
            "</picture>\n",
            "[dec-ref]: docs/img/decode.svg?v=old#frag\n",
            "![History](docs/img/release-history.svg?v=deadbeef)\n",
            "![External](https://example.com/other/docs/img/decode.svg)\n",
            "Inline code `![x](docs/img/decode.svg)` stays untouched.\n",
            "```markdown\n",
            "![Fence](docs/img/decode.svg)\n",
            "<img src=\"docs/img/decode.svg\" />\n",
            "```\n",
        );

        let charts: Vec<(&str, &[u8])> =
            vec![("decode.svg", svg_a), ("decode-light.svg", svg_b), ("recipe-card-12345678.png", b"png")];
        let out = stamp_chart_cache_busters(input, &readme_path, &chart_out, &charts);
        assert!(out.contains(&format!("![Decode](docs/img/decode.svg?v={sha_a})\n")), "{out}");
        assert!(out.contains(&format!("![Upper](./docs/img/decode.svg?v={sha_a}#gh-dark-mode-only)\n")), "{out}");
        assert!(
            out.contains(&format!(
                "srcset=\"docs/img/decode-light.svg?v={sha_b} 1x, docs/img/decode.svg?v={sha_a} 2x\""
            )),
            "{out}"
        );
        assert!(out.contains(&format!("<img src=\"docs/img/decode.svg?v={sha_a}\" width=\"49%\" />")), "{out}");
        assert!(out.contains(&format!("[dec-ref]: docs/img/decode.svg?v={sha_a}#frag\n")), "{out}");
        // Untouched charts, external URLs, inline code spans, and fenced code blocks stay verbatim.
        assert!(out.contains("![History](docs/img/release-history.svg?v=deadbeef)\n"), "{out}");
        assert!(out.contains("![External](https://example.com/other/docs/img/decode.svg)\n"), "{out}");
        assert!(out.contains("Inline code `![x](docs/img/decode.svg)` stays untouched.\n"), "{out}");
        assert!(
            out.contains("```markdown\n![Fence](docs/img/decode.svg)\n<img src=\"docs/img/decode.svg\" />\n```"),
            "{out}"
        );
        // Idempotent across repeated passes.
        assert_eq!(stamp_chart_cache_busters(&out, &readme_path, &chart_out, &charts), out);
    }

    #[test]
    fn stamp_chart_cache_busters_resolves_relative_to_readme_subdirectory() {
        let dir = tempfile::tempdir().unwrap();
        let readme_path = dir.path().join("docs/README.md");
        let chart_out = dir.path().join("docs/img");
        let svg = b"<svg>sub</svg>";
        let sha = &hex::encode(Sha256::digest(svg))[..8];
        let out = stamp_chart_cache_busters("![D](img/decode.svg)\n", &readme_path, &chart_out, &[("decode.svg", svg)]);
        assert_eq!(out, format!("![D](img/decode.svg?v={sha})\n"));

        // Sibling chart directory (`../img`).
        let sib_out = dir.path().join("img");
        let out2 =
            stamp_chart_cache_busters("![D](../img/decode.svg)\n", &readme_path, &sib_out, &[("decode.svg", svg)]);
        assert_eq!(out2, format!("![D](../img/decode.svg?v={sha})\n"));
    }
}
