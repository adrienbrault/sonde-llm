//! `sonde-llm history`: every receipt under a results directory as one Markdown table, newest first (the progression
//! a recipe README keeps), and a JSON index of the same fields with each file's path and sha256. A pure function of
//! the files: no clock, and rows sort by measurement time then path, so two scans of one tree give the same bytes.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::markdown::{ABSENT, md, split_tag};
use super::{fmt_rate, fmt_secs};
use crate::bench::receipt::{CellKind, Receipt, Workload, is_receipt_schema};
use crate::release::waiver::{self, Waiver};
use crate::schema::Status;

/// What the table's columns hold (no digits, so every number on the page is a receipt value).
const LEGEND: &str = "Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in \
                      parentheses (tok/s); on a sweep row, the level's throughput. TTFT is the p50 at that \
                      concurrency (a sweep's at its level). Gate is the attached full gate report's status, followed \
                      by each row a human waived for this receipt, with its own FAIL and why; Publishable is yes, with \
                      waiver when the waived rows were all that stood in the way, or the first reason the receipt is \
                      not.";

/// The Build and Workload columns (no digits, as above).
const WORKLOAD_LEGEND: &str = "Build is the sonde-llm build that wrote the receipt; a new build alone is no workload \
                               change. Workload is the first eight hex digits of the receipt's workload sha256, or \
                               unknown when it records none; changed names the components that differ from the \
                               previous receipt of the same mode, model and variant, whose numbers it does not compare \
                               with.";

/// Components named in a table cell before the rest are counted.
const SHOWN_CHANGES: usize = 3;

/// Every receipt under a directory, and what was left out.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct History {
    /// The floor cells' concurrencies over every listed receipt, ascending: one column each.
    pub floor_concurrency: Vec<u32>,
    /// Newest first; ties by path.
    pub receipts: Vec<Entry>,
    /// JSON files whose top-level `schema` is not the receipt schema.
    pub skipped: usize,
    /// Measure blocks, which `verdict` reads.
    pub measure_blocks: usize,
    /// Files that could not be read, and receipts that failed to parse or validate, by path.
    pub unreadable: Vec<Unreadable>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Unreadable {
    pub path: String,
    pub error: String,
}

/// One receipt's row.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Entry {
    /// Relative to the scanned directory, `/`-separated.
    pub path: String,
    /// Hex sha256 of the file's bytes.
    pub sha256: String,
    pub created_utc: String,
    pub mode: String,
    pub model: String,
    /// The recipe's name as the receipt records it (bench's --recipe-name, else the served model).
    pub recipe: String,
    /// The recipe variant measured (`base` unless the profile named one).
    pub variant: String,
    /// The image reference as recorded.
    pub image: Option<String>,
    pub image_digest: Option<String>,
    /// One per [`History::floor_concurrency`], in its order.
    pub floor: Vec<AtConcurrency>,
    /// The attached full gate report's status (the worst, if several); None without one.
    pub gate: Option<Status>,
    pub publishable: bool,
    /// The first reason the receipt is not publishable ([`Receipt::unpublishable`]).
    pub unpublishable: Option<String>,
    /// Served GPU KV pool size in tokens, when recorded (`bench --kv-pool` or `--boot-audit`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_pool_tokens: Option<u64>,
    /// The sonde-llm build that wrote the receipt, when recorded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_build: Option<String>,
    /// The receipt's workload hash; absent: workload unknown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workload_sha256: Option<String>,
    /// The workload components that differ from the previous receipt of its progression (same mode, model and
    /// variant), when both record a workload: the boundary between numbers that do not compare.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub workload_changed: Vec<String>,
    #[serde(skip)]
    workload: Option<Workload>,
    /// Rows a human waived for this receipt (`release promote/publish --waive`), from the sidecar beside it, that still
    /// match the file's sha256. `gate`, `publishable` and `unpublishable` keep the receipt's own values.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub waivers: Vec<Waiver>,
    /// With waivers: whether nothing but the waived rows keeps the receipt from publication.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub publishable_with_waivers: Option<bool>,
    /// The first reason left once the waived rows are set aside.
    #[serde(skip)]
    left: Option<String>,
    #[serde(skip)]
    measured: DateTime<Utc>,
}

/// A receipt's numbers at one floor concurrency: its floor cell's, or a sweep level's throughput and TTFT.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AtConcurrency {
    pub concurrency: u32,
    pub decode_aggregate_tok_s: Option<f64>,
    pub decode_tok_s_p50: Option<f64>,
    /// Sweep rows only.
    pub throughput_tok_s: Option<f64>,
    pub ttft_s_p50: Option<f64>,
}

enum Found {
    Other,
    Measure,
    Receipt(Box<Receipt>, DateTime<Utc>),
}

/// Reads every `*.json` under `dir` (symlinked directories are not followed). Fails only when `dir` is not a
/// directory: an unreadable file or a receipt that fails to parse or validate is listed, never fatal.
pub fn scan(dir: &Path) -> Result<History, String> {
    if !dir.is_dir() {
        return Err(format!("{} is not a directory", dir.display()));
    }
    let (mut files, mut failed) = (Vec::new(), Vec::new());
    walk(dir, &mut files, &mut failed);
    let mut unreadable: Vec<Unreadable> =
        failed.into_iter().map(|(p, error)| Unreadable { path: relative(dir, &p), error }).collect();
    let (mut skipped, mut measure_blocks, mut found) = (0, 0, Vec::new());
    for file in files {
        let path = relative(dir, &file);
        let read = std::fs::read(&file).map_err(|e| e.to_string());
        match read.and_then(|bytes| Ok((classify(&bytes)?, bytes))) {
            Ok((Found::Other, _)) => skipped += 1,
            Ok((Found::Measure, _)) => measure_blocks += 1,
            Ok((Found::Receipt(r, measured), bytes)) => {
                found.push((path, file, hex::encode(Sha256::digest(&bytes)), r, measured))
            }
            Err(error) => unreadable.push(Unreadable { path, error }),
        }
    }
    let floor_concurrency: Vec<u32> = found
        .iter()
        .flat_map(|(_, _, _, r, _)| r.cells.iter().filter(|c| c.kind == CellKind::Floor).map(|c| c.concurrency))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut receipts: Vec<Entry> = found
        .into_iter()
        .map(|(path, file, sha256, r, measured)| {
            let why = r.unpublishable();
            // A sidecar that cannot be read hides no waiver silently: it is listed as unreadable.
            let waivers = waiver::applying(&file, &r, &sha256).unwrap_or_else(|error| {
                unreadable.push(Unreadable { path: relative(dir, &waiver::sidecar_path(&file)), error });
                Vec::new()
            });
            let left = r.unpublishable_waiving(&waiver::checks(&waivers));
            Entry {
                path,
                sha256,
                created_utc: r.created_utc.clone(),
                mode: r.mode.clone(),
                model: r.recipe.model.clone(),
                recipe: r.recipe.name.clone(),
                variant: r.recipe.variant().to_string(),
                image: r.recipe.image.clone(),
                image_digest: r.recipe.image_digest.clone(),
                floor: floor_concurrency.iter().map(|&c| at(&r, c)).collect(),
                gate: r.gates.iter().filter(|g| g.complete()).map(|g| g.status).max(),
                publishable: why.is_empty(),
                unpublishable: why.into_iter().next(),
                kv_pool_tokens: r.kv_pool_tokens,
                tool_build: r.tool_build.clone(),
                workload_sha256: r.workload.as_ref().map(|w| w.sha256.clone()),
                workload_changed: Vec::new(),
                workload: r.workload.clone(),
                publishable_with_waivers: (!waivers.is_empty()).then_some(left.is_empty()),
                waivers,
                left: left.into_iter().next(),
                measured,
            }
        })
        .collect();
    receipts.sort_by(|a, b| b.measured.cmp(&a.measured).then_with(|| a.path.cmp(&b.path)));
    mark_workload_changes(&mut receipts);
    unreadable.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(History { floor_concurrency, receipts, skipped, measure_blocks, unreadable })
}

/// Each receipt's workload against the one before it in its progression (oldest first): a receipt without a workload
/// on either side claims no boundary.
fn mark_workload_changes(newest_first: &mut [Entry]) {
    let mut previous: std::collections::BTreeMap<(String, String, String), Option<Workload>> = Default::default();
    for e in newest_first.iter_mut().rev() {
        let key = (e.mode.clone(), e.model.clone(), e.variant.clone());
        if let Some(Some(before)) = previous.get(&key)
            && let Some(now) = &e.workload
            && before.sha256 != now.sha256
        {
            e.workload_changed = before.differences(now);
        }
        previous.insert(key, e.workload.clone());
    }
}

fn walk(dir: &Path, files: &mut Vec<PathBuf>, failed: &mut Vec<(PathBuf, String)>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => return failed.push((dir.to_path_buf(), e.to_string())),
    };
    for entry in entries {
        // The entry's own type: a symlinked directory is not entered, so a link cycle cannot loop.
        match entry.and_then(|e| Ok((e.path(), e.file_type()?))) {
            Ok((path, t)) if t.is_dir() => walk(&path, files, failed),
            Ok((path, _)) if path.extension().is_some_and(|x| x == "json") => files.push(path),
            Ok(_) => {}
            Err(e) => failed.push((dir.to_path_buf(), e.to_string())),
        }
    }
}

/// A receipt only by its top-level `schema`; past that, a parse or validation failure is the receipt's error. A file
/// that is not JSON at all cannot say what it is, so it is an error too rather than silently skipped.
fn classify(bytes: &[u8]) -> Result<Found, String> {
    let v: serde_json::Value = serde_json::from_slice(bytes).map_err(|e| format!("not JSON: {e}"))?;
    if !v.get("schema").and_then(serde_json::Value::as_str).is_some_and(is_receipt_schema) {
        return Ok(Found::Other);
    }
    let r: Receipt = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    r.validate()?;
    if r.measure.is_some() {
        return Ok(Found::Measure);
    }
    let measured = DateTime::parse_from_rfc3339(&r.created_utc)
        .map_err(|e| format!("created_utc {:?} is not RFC 3339: {e}", r.created_utc))?
        .with_timezone(&Utc);
    Ok(Found::Receipt(Box::new(r), measured))
}

fn relative(dir: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(dir).unwrap_or(path);
    let parts: Vec<_> = rel.components().map(|c| c.as_os_str().to_string_lossy()).collect();
    if parts.is_empty() { ".".into() } else { parts.join("/") }
}

fn at(r: &Receipt, concurrency: u32) -> AtConcurrency {
    let mut a = AtConcurrency {
        concurrency,
        decode_aggregate_tok_s: None,
        decode_tok_s_p50: None,
        throughput_tok_s: None,
        ttft_s_p50: None,
    };
    if let Some(s) = &r.sweep {
        if let Some(l) = s.level(concurrency) {
            (a.throughput_tok_s, a.ttft_s_p50) = (l.throughput_tok_s, l.ttft_s_p50);
        }
    } else if let Some(c) = r.cells.iter().find(|c| c.kind == CellKind::Floor && c.concurrency == concurrency) {
        (a.decode_aggregate_tok_s, a.decode_tok_s_p50, a.ttft_s_p50) =
            (c.decode_aggregate_tok_s, c.decode_tok_s_p50, c.ttft_s_p50);
    }
    a
}

/// The table, newest first, then the legend, what was skipped and what could not be read.
pub fn to_markdown(h: &History) -> String {
    let concurrency = &h.floor_concurrency;
    // TTFT at one stream and at the highest floor concurrency, each only where some receipt has that floor cell.
    let mut ttft: Vec<u32> = concurrency.iter().copied().filter(|&c| c == 1).collect();
    ttft.extend(concurrency.last().copied().filter(|&c| c != 1));
    let has_kv = h.receipts.iter().any(|e| e.kv_pool_tokens.is_some());
    let has_build = h.receipts.iter().any(|e| e.tool_build.is_some());
    let has_workload = h.receipts.iter().any(|e| e.workload_sha256.is_some());
    let mut header: Vec<String> = ["Measured (UTC)", "Mode", "Model", "Image"].map(String::from).into();
    header.extend(concurrency.iter().map(|c| format!("Floor c{c} (tok/s)")));
    header.extend(ttft.iter().map(|c| format!("TTFT p50 c{c} (s)")));
    if has_kv {
        header.push("KV pool".into());
    }
    if has_build {
        header.push("Build".into());
    }
    if has_workload {
        header.push("Workload".into());
    }
    header.extend(["Gate", "Publishable", "File"].map(String::from));
    let numeric = 4..4 + concurrency.len() + ttft.len() + usize::from(has_kv);
    let align: Vec<String> =
        (0..header.len()).map(|i| if numeric.contains(&i) { "---:" } else { "---" }.to_string()).collect();
    let mut out = vec![row(&header), row(&align)];
    for e in &h.receipts {
        let mut cells = vec![e.measured.format("%Y-%m-%d %H:%M").to_string(), md(&e.mode), md(&e.model), image(e)];
        cells.extend(e.floor.iter().map(floor_value));
        cells.extend(ttft.iter().map(|&c| {
            let v = e.floor.iter().find(|a| a.concurrency == c).and_then(|a| a.ttft_s_p50);
            v.map_or_else(|| ABSENT.to_string(), fmt_secs)
        }));
        if has_kv {
            cells.push(e.kv_pool_tokens.map_or_else(|| ABSENT.to_string(), fmt_int));
        }
        if has_build {
            cells.push(e.tool_build.as_deref().map_or_else(|| ABSENT.to_string(), md));
        }
        if has_workload {
            cells.push(workload_cell(e));
        }
        // The waived row's own FAIL, whatever the full gate's status: the row may be another attached report's.
        let mut gate = e.gate.map_or_else(|| "none".to_string(), |s| s.to_string());
        for w in &e.waivers {
            gate.push_str(&format!("; {}", md(&w.label())));
        }
        cells.push(gate);
        cells.push(match (e.publishable, e.publishable_with_waivers) {
            (true, _) => "yes".into(),
            (false, Some(true)) => "with waiver".into(),
            (false, Some(false)) => e.left.as_deref().map_or_else(String::new, md),
            (false, None) => e.unpublishable.as_deref().map_or_else(String::new, md),
        });
        cells.push(md(&e.path));
        out.push(row(&cells));
    }
    out.extend(["".into(), LEGEND.into(), "".into()]);
    if has_build || has_workload {
        out.extend([WORKLOAD_LEGEND.into(), "".into()]);
    }
    out.push(format!(
        "{} receipt(s) listed; skipped {} other JSON file(s) and {} measure block(s), which `sonde-llm verdict` reads.",
        h.receipts.len(),
        h.skipped,
        h.measure_blocks
    ));
    if !h.unreadable.is_empty() {
        out.extend(["".into(), format!("Unreadable ({}):", h.unreadable.len()), "".into()]);
        out.extend(h.unreadable.iter().map(|u| format!("- {}: {}", md(&u.path), md(&u.error))));
    }
    out.push(String::new());
    out.join("\n")
}

/// What the README progression's columns hold (no digits, as above).
const README_LEGEND: &str = "Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in \
                             parentheses (tok/s); TTFT is the p50 at that concurrency. Receipt is the first eight hex \
                             digits of the receipt file's sha256.";

/// Under a README progression with a workload boundary (no digits, as above).
const README_BOUNDARY_LEGEND: &str = "A workload-changed row separates receipts that measured different workloads (the \
                                      named components differ): numbers above it do not compare with numbers below.";

/// A README's progression: the qualify receipts of one recipe and variant (publishable ones only unless
/// `allow_unpublishable`), newest first, without the results-directory paths a public README cannot resolve. Floor
/// columns no kept receipt measured are dropped. None when no receipt is kept.
pub fn readme_table(h: &History, model: &str, variant: &str, allow_unpublishable: bool) -> Option<(String, usize)> {
    let kept: Vec<&Entry> = (h.receipts.iter())
        .filter(|e| e.mode == "qualify" && e.model == model && e.variant == variant)
        .filter(|e| e.publishable || allow_unpublishable)
        .collect();
    let rows = kept.len();
    if kept.is_empty() {
        return None;
    }
    let measured =
        |i: usize| kept.iter().any(|e| e.floor[i].decode_aggregate_tok_s.or(e.floor[i].decode_tok_s_p50).is_some());
    let columns: Vec<usize> = (0..h.floor_concurrency.len()).filter(|&i| measured(i)).collect();
    let concurrency: Vec<u32> = columns.iter().map(|&i| h.floor_concurrency[i]).collect();
    let mut ttft: Vec<usize> = columns.iter().copied().filter(|&i| h.floor_concurrency[i] == 1).collect();
    ttft.extend(columns.last().copied().filter(|&i| h.floor_concurrency[i] != 1));
    let has_kv = kept.iter().any(|e| e.kv_pool_tokens.is_some());
    let mut header: Vec<String> = ["Measured (UTC)", "Model", "Image"].map(String::from).into();
    header.extend(concurrency.iter().map(|c| format!("Floor c{c} (tok/s)")));
    header.extend(ttft.iter().map(|&i| format!("TTFT p50 c{} (s)", h.floor_concurrency[i])));
    if has_kv {
        header.push("KV pool".into());
    }
    header.push("Receipt".into());
    let numeric = 3..3 + columns.len() + ttft.len() + usize::from(has_kv);
    let align: Vec<String> =
        (0..header.len()).map(|i| if numeric.contains(&i) { "---:" } else { "---" }.to_string()).collect();
    let mut out = vec![row(&header), row(&align)];
    let mut boundaries = false;
    for (i, e) in kept.iter().enumerate() {
        // Newest first: the boundary sits between this row and the older one before it, when both record a workload.
        if let (Some(newer), Some(now)) = (i.checked_sub(1).and_then(|n| kept[n].workload.as_ref()), &e.workload)
            && newer.sha256 != now.sha256
        {
            let changed = now.differences(newer);
            let mut marker = vec![format!(
                "*Workload changed between the rows above and below ({}): not comparable*",
                md(&changed.join(", "))
            )];
            marker.resize(header.len(), String::new());
            out.push(row(&marker));
            boundaries = true;
        }
        let mut cells = vec![e.measured.format("%Y-%m-%d %H:%M").to_string(), md(&e.model), image(e)];
        cells.extend(columns.iter().map(|&i| floor_value(&e.floor[i])));
        cells.extend(ttft.iter().map(|&i| e.floor[i].ttft_s_p50.map_or_else(|| ABSENT.to_string(), fmt_secs)));
        if has_kv {
            cells.push(e.kv_pool_tokens.map_or_else(|| ABSENT.to_string(), fmt_int));
        }
        cells.push(format!("`{}`", &e.sha256[..8]));
        out.push(row(&cells));
    }
    out.extend(["".into(), README_LEGEND.into()]);
    if boundaries {
        out.push(README_BOUNDARY_LEGEND.into());
    }
    Some((out.join("\n"), rows))
}

/// The workload's short hash, `unknown` without one, and at a boundary the components that changed.
fn workload_cell(e: &Entry) -> String {
    let Some(w) = &e.workload else { return "unknown".into() };
    if e.workload_changed.is_empty() {
        return md(w.short());
    }
    let mut named: Vec<String> = e.workload_changed.iter().take(SHOWN_CHANGES).map(|c| md(c)).collect();
    if e.workload_changed.len() > SHOWN_CHANGES {
        named.push(format!("+{} more", e.workload_changed.len() - SHOWN_CHANGES));
    }
    format!("{} changed: {}", md(w.short()), named.join(", "))
}

fn row(cells: &[String]) -> String {
    format!("| {} |", cells.join(" | "))
}

/// The tag when the reference has one, else the digest's first 12 hex digits.
fn image(e: &Entry) -> String {
    if let Some(tag) = e.image.as_deref().and_then(|i| split_tag(i).1) {
        return md(tag);
    }
    match e.image_digest.as_deref() {
        Some(d) => {
            let hex = d.strip_prefix("sha256:").unwrap_or(d);
            md(hex.get(..12).unwrap_or(hex))
        }
        None => ABSENT.into(),
    }
}

fn fmt_int(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// A floor cell's decode aggregate with its per-stream p50 in parentheses, or a sweep level's throughput.
fn floor_value(a: &AtConcurrency) -> String {
    let rate = |v: Option<f64>| v.map_or_else(|| ABSENT.to_string(), fmt_rate);
    match (a.throughput_tok_s, a.decode_tok_s_p50) {
        (Some(t), _) => fmt_rate(t),
        (None, Some(p50)) => format!("{} ({})", rate(a.decode_aggregate_tok_s), fmt_rate(p50)),
        (None, None) => rate(a.decode_aggregate_tok_s),
    }
}
