//! `render --readme`: rewrites a recipe README's managed blocks (`card`, `numbers`, `progression`; see
//! [`crate::recipe::blocks`]) from a qualify receipt and, for the progression, a results directory; every other
//! line stays as written. Two guards keep the numbers comparable: a README records the variant its blocks were
//! rendered from and refuses another variant's receipt unless forced, and an unpublishable receipt is refused
//! unless allowed. The numbers block keeps its evidence declarations (`receipt=`, `kl=`; see
//! [`crate::recipe::blocks::RECEIPT_ATTR`]) and refuses a receipt that would break them. Everything is planned before
//! the first write, so a refusal leaves the repository untouched.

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
