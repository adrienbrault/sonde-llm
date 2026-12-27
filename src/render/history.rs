//! `sonde-llm history`: every receipt under a results directory as one Markdown table, newest first (the progression
//! a recipe README keeps), and a JSON index of the same fields with each file's path and sha256; declared legacy
//! summaries of pre-qualification measurements follow in a second table, never as receipts. A pure function of the
//! files: no clock, and rows sort by measurement time then path, so two scans of one tree give the same bytes.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::markdown::{ABSENT, md, split_tag};
use super::{fmt_compact, fmt_rate, fmt_secs};
use crate::bench::receipt::{CellKind, Receipt, Workload, check_release_note, is_receipt_schema, valid_variant};
use crate::release::note;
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
const WORKLOAD_LEGEND: &str = "Build is the sonde-llm build that wrote the receipt, marked (changed) when it differs \
                               from the previous receipt of the same progression; a new build alone is no workload \
                               change. Workload is the first eight hex digits of the receipt's workload sha256, or \
                               unknown when it records none; changed names the components that differ from the \
                               previous receipt of the same mode, model and variant, whose numbers it does not compare \
                               with.";

/// The legacy summaries under the receipts (no digits, as above).
const LEGACY_LEGEND: &str = "Legacy summaries are hand-written presentation, not receipts: no build or workload, never \
                             publishable evidence, and never read by `diff` or the README progression.";

/// The Release and Description columns (no digits, as above).
const RELEASE_LEGEND: &str = "Release and Description are the receipt's release label and one-line description \
                              (bench --release and --description), or those of the release note beside it, which \
                              win.";

/// Components named in a table cell before the rest are counted.
const SHOWN_CHANGES: usize = 3;

/// Every receipt and declared legacy summary under a directory, and what was left out.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct History {
    /// The floor cells' concurrencies over every listed receipt, ascending: one column each.
    pub floor_concurrency: Vec<u32>,
    /// Newest first; ties by path.
    pub receipts: Vec<Entry>,
    /// JSON files whose top-level `schema` is neither the receipt nor the legacy-summary schema.
    pub skipped: usize,
    /// Measure blocks, which `verdict` reads.
    pub measure_blocks: usize,
    /// Hand-written summaries of measurements taken before qualification receipts existed, newest first; never
    /// receipts, never rows of the progression.
    pub legacy_summaries: Vec<LegacyEntry>,
    /// Files that could not be read, and receipts or summaries that failed to parse or validate, by path.
    pub unreadable: Vec<Unreadable>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Unreadable {
    pub path: String,
    pub error: String,
}

/// The declared schema of a hand-written summary of a pre-qualification measurement (the release-note precedent:
/// presentation, not evidence).
pub const LEGACY_SUMMARY_SCHEMA: &str = "sonde-llm/legacy-summary/v1";

/// Written by hand, so an unknown field is refused rather than dropped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LegacySummary {
    pub schema: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    pub measured_utc: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Where the numbers came from (an old summary, a note), shown by `history`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    pub floor: Vec<LegacyFloor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_tok_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_pool_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_kl: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyFloor {
    pub concurrency: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_aggregate_tok_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_tok_s_p50: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_tok_s_mean: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_s_p50: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_s_p99: Option<f64>,
}

impl LegacySummary {
    /// A wrong schema, unknown field, impossible time or value a table could not hold is an unreadable file.
    fn validate(&self) -> Result<DateTime<Utc>, String> {
        if self.schema != LEGACY_SUMMARY_SCHEMA {
            return Err(format!("summary schema {:?}, expected {LEGACY_SUMMARY_SCHEMA:?}", self.schema));
        }
        if self.model.trim().is_empty() || self.model.contains(['\n', '\r', '|']) {
            return Err(format!("model {:?} must be one non-blank line without `|`", self.model));
        }
        if let Some(v) = self.variant.as_deref().filter(|v| !valid_variant(v)) {
            return Err(format!("variant {v:?} must be letters, digits, `.`, `_`, `+` or `-`"));
        }
        if let Some(s) = self.source.as_deref().filter(|s| s.trim().is_empty() || s.contains(['\n', '\r', '|'])) {
            return Err(format!("source {s:?} must be one non-blank line without `|`"));
        }
        check_release_note(self.release.as_deref(), self.description.as_deref())?;
        if let Some(kl) = self.mean_kl
            && (!kl.is_finite() || kl < 0.0)
        {
            return Err(format!("mean_kl {kl:?} must be finite and non-negative"));
        }
        DateTime::parse_from_rfc3339(&self.measured_utc)
            .map(|t| t.with_timezone(&Utc))
            .map_err(|e| format!("measured_utc {:?} is not RFC 3339: {e}", self.measured_utc))
    }
}

/// A legacy summary's floor row as the index holds it: only the fields a summary may carry, so no sweep marker
/// leaks in and absent fields are omitted rather than serialized as nulls.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LegacyAtConcurrency {
    pub concurrency: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_aggregate_tok_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_tok_s_p50: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_tok_s_mean: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_s_p50: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_s_p99: Option<f64>,
}

/// One legacy summary in the JSON index: its file, numbers and presentation, with nothing a receipt needs.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LegacyEntry {
    /// Relative to the scanned directory, `/`-separated.
    pub path: String,
    /// Hex sha256 of the file's bytes.
    pub sha256: String,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    pub measured_utc: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub release: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    pub floor: Vec<LegacyAtConcurrency>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_tok_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_pool_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_kl: Option<f64>,
    #[serde(skip)]
    measured: DateTime<Utc>,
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
    /// The release label: the release note's beside the receipt (`<stem>.release.json`), else the receipt's own.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub release: Option<String>,
    /// What the release changed, one line of Markdown, from the same places as `release`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// One per [`History::floor_concurrency`], in its order.
    pub floor: Vec<AtConcurrency>,
    /// Mean appended-prefill rate (tok/s) over the prefill cells that appended to a cached prefix; without one, the
    /// mean cold prefill rate, with `prefill_cold`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_tok_s: Option<f64>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub prefill_cold: bool,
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
    /// The build differs from the previous receipt of its progression (same mode, model and variant): a marker, never
    /// a workload boundary.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub build_changed: bool,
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
    Legacy(Box<LegacySummary>, DateTime<Utc>),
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
    let (mut skipped, mut measure_blocks, mut found, mut legacy) = (0, 0, Vec::new(), Vec::new());
    for file in files {
        let path = relative(dir, &file);
        let read = std::fs::read(&file).map_err(|e| e.to_string());
        match read.and_then(|bytes| Ok((classify(&bytes)?, bytes))) {
            Ok((Found::Other, _)) => skipped += 1,
            Ok((Found::Measure, _)) => measure_blocks += 1,
            Ok((Found::Receipt(r, measured), bytes)) => {
                found.push((path, file, hex::encode(Sha256::digest(&bytes)), r, measured))
            }
            Ok((Found::Legacy(s, measured), bytes)) => {
                let floor = s
                    .floor
                    .iter()
                    .map(|f| LegacyAtConcurrency {
                        concurrency: f.concurrency,
                        decode_aggregate_tok_s: f.decode_aggregate_tok_s,
                        decode_tok_s_p50: f.decode_tok_s_p50,
                        decode_tok_s_mean: f.decode_tok_s_mean,
                        ttft_s_p50: f.ttft_s_p50,
                        ttft_s_p99: f.ttft_s_p99,
                    })
                    .collect();
                legacy.push(LegacyEntry {
                    path,
                    sha256: hex::encode(Sha256::digest(&bytes)),
                    model: s.model.clone(),
                    variant: s.variant.clone(),
                    measured_utc: s.measured_utc.clone(),
                    release: s.release.clone(),
                    description: s.description.clone(),
                    source: s.source.clone(),
                    floor,
                    prefill_tok_s: s.prefill_tok_s,
                    kv_pool_tokens: s.kv_pool_tokens,
                    mean_kl: s.mean_kl,
                    measured,
                });
            }
            Err(error) => unreadable.push(Unreadable { path, error }),
        }
    }
    let floor_concurrency: Vec<u32> = found
        .iter()
        .flat_map(|(_, _, _, r, _)| {
            r.cells.iter().filter(|c| c.kind == CellKind::Floor && !c.id.starts_with("sampled@")).map(|c| c.concurrency)
        })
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
            // Likewise a release note: the row keeps the receipt's own label and the note is listed.
            let note = note::read(&file).unwrap_or_else(|error| {
                unreadable.push(Unreadable { path: relative(dir, &note::sidecar_path(&file)), error });
                None
            });
            let (release, description) = match note {
                Some(n) => (n.release.or(r.recipe.release.clone()), n.description.or(r.recipe.description.clone())),
                None => (r.recipe.release.clone(), r.recipe.description.clone()),
            };
            let (prefill_tok_s, prefill_cold) = prefill(&r);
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
                release,
                description,
                floor: floor_concurrency.iter().map(|&c| at(&r, c)).collect(),
                prefill_tok_s,
                prefill_cold,
                gate: r.gates.iter().filter(|g| g.complete()).map(|g| g.status).max(),
                publishable: why.is_empty(),
                unpublishable: why.into_iter().next(),
                kv_pool_tokens: r.kv_pool_tokens,
                tool_build: r.tool_build.clone(),
                build_changed: false,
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
    mark_build_changes(&mut receipts);
    legacy.sort_by(|a, b| b.measured.cmp(&a.measured).then_with(|| a.path.cmp(&b.path)));
    unreadable.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(History { floor_concurrency, receipts, legacy_summaries: legacy, skipped, measure_blocks, unreadable })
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

/// Each receipt's build against the one before it in its progression (oldest first): a receipt without a build on
/// either side claims no change.
fn mark_build_changes(newest_first: &mut [Entry]) {
    let mut previous: std::collections::BTreeMap<(String, String, String), Option<String>> = Default::default();
    for e in newest_first.iter_mut().rev() {
        let key = (e.mode.clone(), e.model.clone(), e.variant.clone());
        if let Some(Some(before)) = previous.get(&key)
            && let Some(now) = &e.tool_build
            && before != now
        {
            e.build_changed = true;
        }
        previous.insert(key, e.tool_build.clone());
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

/// A receipt or a declared legacy summary by its top-level `schema`; past that, a parse or validation failure is the
/// file's error. A schema under `sonde-llm/legacy-summary/` is read as a summary so a wrong version is unreadable, not
/// silently counted as another JSON file. A file that is not JSON at all cannot say what it is, so it is an error too
/// rather than silently skipped.
fn classify(bytes: &[u8]) -> Result<Found, String> {
    let v: serde_json::Value = serde_json::from_slice(bytes).map_err(|e| format!("not JSON: {e}"))?;
    let schema = v.get("schema").and_then(serde_json::Value::as_str);
    if schema.is_some_and(is_receipt_schema) {
        let r: Receipt = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        r.validate()?;
        if r.measure.is_some() {
            return Ok(Found::Measure);
        }
        let measured = DateTime::parse_from_rfc3339(&r.created_utc)
            .map_err(|e| format!("created_utc {:?} is not RFC 3339: {e}", r.created_utc))?
            .with_timezone(&Utc);
        return Ok(Found::Receipt(Box::new(r), measured));
    }
    if schema.is_some_and(|s| s.starts_with("sonde-llm/legacy-summary/")) {
        let s: LegacySummary = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        let measured = s.validate()?;
        return Ok(Found::Legacy(Box::new(s), measured));
    }
    Ok(Found::Other)
}

fn relative(dir: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(dir).unwrap_or(path);
    let parts: Vec<_> = rel.components().map(|c| c.as_os_str().to_string_lossy()).collect();
    if parts.is_empty() { ".".into() } else { parts.join("/") }
}

/// The mean appended-prefill rate over the cells that appended to a cached prefix, else the mean cold prefill rate
/// (true), else none.
fn prefill(r: &Receipt) -> (Option<f64>, bool) {
    let rates = |append: bool| -> Vec<f64> {
        (r.cells.iter())
            .filter(|c| c.kind == CellKind::Prefill && c.cached_tokens_p50.is_some_and(|v| v > 0.0) == append)
            .filter_map(|c| c.prefill_tok_s)
            .collect()
    };
    match crate::stats::mean(&rates(true)) {
        Some(m) => (Some(m), false),
        None => crate::stats::mean(&rates(false)).map_or((None, false), |m| (Some(m), true)),
    }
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
    } else if let Some(c) = r
        .cells
        .iter()
        .find(|c| c.kind == CellKind::Floor && !c.id.starts_with("sampled@") && c.concurrency == concurrency)
    {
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
    let has_release = h.receipts.iter().any(|e| e.release.is_some());
    let has_description = h.receipts.iter().any(|e| e.description.is_some());
    let mut header: Vec<String> = ["Measured (UTC)", "Mode", "Model", "Image"].map(String::from).into();
    if has_release {
        header.push("Release".into());
    }
    let first_number = header.len();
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
    header.extend(["Gate", "Publishable"].map(String::from));
    if has_description {
        header.push("Description".into());
    }
    header.push("File".into());
    let numeric = first_number..first_number + concurrency.len() + ttft.len() + usize::from(has_kv);
    let align: Vec<String> =
        (0..header.len()).map(|i| if numeric.contains(&i) { "---:" } else { "---" }.to_string()).collect();
    let mut out = vec![row(&header), row(&align)];
    for e in &h.receipts {
        let mut cells = vec![e.measured.format("%Y-%m-%d %H:%M").to_string(), md(&e.mode), md(&e.model), image(e)];
        if has_release {
            cells.push(e.release.as_deref().map_or_else(|| ABSENT.to_string(), md));
        }
        cells.extend(e.floor.iter().map(floor_value));
        cells.extend(ttft.iter().map(|&c| {
            let v = e.floor.iter().find(|a| a.concurrency == c).and_then(|a| a.ttft_s_p50);
            v.map_or_else(|| ABSENT.to_string(), fmt_secs)
        }));
        if has_kv {
            cells.push(e.kv_pool_tokens.map_or_else(|| ABSENT.to_string(), fmt_int));
        }
        if has_build {
            cells.push(match (&e.tool_build, e.build_changed) {
                (None, _) => ABSENT.to_string(),
                (Some(b), true) => format!("{} (changed)", md(b)),
                (Some(b), false) => md(b),
            });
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
        if has_description {
            cells.push(description(e));
        }
        cells.push(md(&e.path));
        out.push(row(&cells));
    }
    // Declared legacy summaries are presentation between the receipts, never rows of the progression.
    if !h.legacy_summaries.is_empty() {
        let legacy = &h.legacy_summaries;
        let concurrency: Vec<u32> = legacy
            .iter()
            .flat_map(|e| e.floor.iter().map(|a| a.concurrency))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut ttft: Vec<u32> = concurrency.iter().copied().filter(|&c| c == 1).collect();
        ttft.extend(concurrency.last().copied().filter(|&c| c != 1));
        ttft.retain(|&c| legacy.iter().any(|e| e.floor.iter().any(|a| a.concurrency == c && a.ttft_s_p50.is_some())));
        let has_release = legacy.iter().any(|e| e.release.is_some());
        let has_prefill = legacy.iter().any(|e| e.prefill_tok_s.is_some());
        let has_kv = legacy.iter().any(|e| e.kv_pool_tokens.is_some());
        let has_description = legacy.iter().any(|e| e.description.is_some());
        let has_source = legacy.iter().any(|e| e.source.is_some());
        let mut header: Vec<String> = ["Measured (UTC)", "Model"].map(String::from).into();
        if has_release {
            header.push("Release".into());
        }
        let first_number = header.len();
        header.extend(concurrency.iter().map(|c| format!("Floor c{c} (tok/s)")));
        header.extend(ttft.iter().map(|c| format!("TTFT p50 c{c} (s)")));
        if has_prefill {
            header.push("Prefill".into());
        }
        if has_kv {
            header.push("KV pool".into());
        }
        if has_description {
            header.push("Description".into());
        }
        if has_source {
            header.push("Source".into());
        }
        header.push("File".into());
        let numeric = first_number..first_number + concurrency.len() + ttft.len() + usize::from(has_kv);
        let align: Vec<String> =
            (0..header.len()).map(|i| if numeric.contains(&i) { "---:" } else { "---" }.to_string()).collect();
        out.extend([
            "".into(),
            "Earlier measurements, before qualification receipts:".into(),
            "".into(),
            row(&header),
            row(&align),
        ]);
        for e in legacy {
            let mut cells = vec![e.measured.format("%Y-%m-%d %H:%M").to_string(), md(&e.model)];
            if has_release {
                cells.push(e.release.as_deref().map_or_else(|| ABSENT.to_string(), md));
            }
            cells.extend(concurrency.iter().map(|&c| {
                (e.floor.iter().find(|a| a.concurrency == c)).map_or_else(|| ABSENT.to_string(), legacy_floor_value)
            }));
            cells.extend(ttft.iter().map(|&c| {
                (e.floor.iter().find(|a| a.concurrency == c))
                    .and_then(|a| a.ttft_s_p50)
                    .map_or_else(|| ABSENT.to_string(), fmt_secs)
            }));
            if has_prefill {
                cells.push(e.prefill_tok_s.map_or_else(|| ABSENT.to_string(), fmt_compact));
            }
            if has_kv {
                cells.push(e.kv_pool_tokens.map_or_else(|| ABSENT.to_string(), |n| fmt_compact(n as f64)));
            }
            if has_description {
                cells.push(e.description.clone().unwrap_or_else(|| ABSENT.into()));
            }
            if has_source {
                cells.push(e.source.as_deref().map_or_else(|| ABSENT.to_string(), md));
            }
            cells.push(md(&e.path));
            out.push(row(&cells));
        }
        out.extend(["".into(), LEGACY_LEGEND.into(), "".into()]);
        out.push(format!(
            "{} legacy summar{} listed separately: hand-written, not receipts.",
            legacy.len(),
            if legacy.len() == 1 { "y" } else { "ies" }
        ));
        out.push(String::new());
    }
    out.extend(["".into(), LEGEND.into(), "".into()]);
    if has_build || has_workload {
        out.extend([WORKLOAD_LEGEND.into(), "".into()]);
    }
    if has_release || has_description {
        out.extend([RELEASE_LEGEND.into(), "".into()]);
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
const README_LEGEND: &str = "Release is the release label, else the image tag, above the date measured (UTC). Floor \
                             columns hold the floor cell's decode aggregate with its per-stream decode p50 in \
                             parentheses (tok/s); TTFT is the p50 at each concurrency its header lists, in seconds. \
                             Prefill is the mean appended prefill rate over the ramp steps on a cached prefix (tok/s), \
                             or the mean cold prefill rate, marked cold, without them. KV pool is the served pool in \
                             tokens. Receipt is the first eight hex digits of the receipt file's hash.";

/// Under a README progression with a workload boundary (no digits, as above).
const README_BOUNDARY_LEGEND: &str = "A workload-changed row, or the summary of the earlier releases when it names \
                                      one, separates receipts that measured different workloads (the named components \
                                      differ): numbers above it do not compare with numbers below.";

/// Rows of the README progression shown before the rest fold into a collapsible table.
const README_VISIBLE: usize = 5;

/// A README's progression: the qualify receipts of one recipe and variant (publishable ones only unless
/// `allow_unpublishable`), newest first, without the results-directory paths a public README cannot resolve. Floor,
/// Prefill and KV pool columns no kept receipt measured are dropped. The newest rows show; older ones follow in a
/// collapsible table with the same header. None when no receipt is kept.
pub fn readme_table(h: &History, model: &str, variant: &str, allow_unpublishable: bool) -> Option<(String, usize)> {
    let kept: Vec<&Entry> = (h.receipts.iter())
        .filter(|e| e.mode == "qualify" && e.model == model && e.variant == variant)
        .filter(|e| e.publishable || e.publishable_with_waivers == Some(true) || allow_unpublishable)
        .collect();
    let rows = kept.len();
    if kept.is_empty() {
        return None;
    }
    let measured =
        |i: usize| kept.iter().any(|e| e.floor[i].decode_aggregate_tok_s.or(e.floor[i].decode_tok_s_p50).is_some());
    let columns: Vec<usize> = (0..h.floor_concurrency.len()).filter(|&i| measured(i)).collect();
    // TTFT at one stream and at the highest kept floor concurrency, each only where kept.
    let mut ttft: Vec<usize> = columns.iter().copied().filter(|&i| h.floor_concurrency[i] == 1).collect();
    ttft.extend(columns.last().copied().filter(|&i| h.floor_concurrency[i] != 1));
    let has_prefill = kept.iter().any(|e| e.prefill_tok_s.is_some());
    let has_kv = kept.iter().any(|e| e.kv_pool_tokens.is_some());
    let mut header: Vec<String> = vec!["Release".into()];
    header.extend(columns.iter().map(|&i| format!("Floor c{} (tok/s)", h.floor_concurrency[i])));
    if !ttft.is_empty() {
        let at: Vec<String> = ttft.iter().map(|&i| format!("c{}", h.floor_concurrency[i])).collect();
        header.push(format!("TTFT (s)<br>{}", at.join("<br>")));
    }
    if has_prefill {
        header.push("Prefill".into());
    }
    if has_kv {
        header.push("KV pool".into());
    }
    header.extend(["Receipt", "Description"].map(String::from));
    let numeric = 1..header.len() - 2;
    let align: Vec<String> =
        (0..header.len()).map(|i| if numeric.contains(&i) { "---:" } else { "---" }.to_string()).collect();
    // Newest first: a boundary sits between row `i` and the newer row before it, when both record a workload.
    let boundary = |i: usize| -> Option<Vec<String>> {
        let newer = kept[i.checked_sub(1)?].workload.as_ref()?;
        let now = kept[i].workload.as_ref()?;
        (newer.sha256 != now.sha256).then(|| now.differences(newer))
    };
    let table = |range: std::ops::Range<usize>| -> Vec<String> {
        let mut out = vec![row(&header), row(&align)];
        for i in range.clone() {
            // A boundary just above a table's first row is no row of it: the collapsible table's summary names it.
            if let Some(changed) = boundary(i).filter(|_| i != range.start) {
                let mut marker = vec![format!(
                    "*Workload changed between the rows above and below ({}): not comparable*",
                    md(&changed.join(", "))
                )];
                marker.resize(header.len(), String::new());
                out.push(row(&marker));
            }
            let e = kept[i];
            let mut cells = vec![release_cell(e)];
            cells.extend(columns.iter().map(|&c| floor_value(&e.floor[c])));
            if !ttft.is_empty() {
                let at: Vec<String> =
                    ttft.iter().map(|&c| e.floor[c].ttft_s_p50.map_or_else(|| ABSENT.to_string(), fmt_secs)).collect();
                cells.push(at.join("<br>"));
            }
            if has_prefill {
                cells.push(e.prefill_tok_s.map_or_else(
                    || ABSENT.to_string(),
                    |v| format!("{}{}", fmt_compact(v), if e.prefill_cold { " cold" } else { "" }),
                ));
            }
            if has_kv {
                cells.push(e.kv_pool_tokens.map_or_else(|| ABSENT.to_string(), |n| fmt_compact(n as f64)));
            }
            cells.push(format!("`{}`", &e.sha256[..8]));
            cells.push(description(e));
            out.push(row(&cells));
        }
        out
    };
    let mut out = table(0..rows.min(README_VISIBLE));
    if rows > README_VISIBLE {
        // The summary is a raw HTML line, where a Markdown escape would show: HTML-escaped only.
        let split = boundary(README_VISIBLE)
            .map_or_else(String::new, |changed| format!("; workload changed: {}", html(&changed.join(", "))));
        out.extend([
            "".into(),
            "<details>".into(),
            format!("<summary>Earlier releases ({}{split})</summary>", rows - README_VISIBLE),
            "".into(),
        ]);
        out.extend(table(README_VISIBLE..rows));
        out.extend(["".into(), "</details>".into()]);
    }
    // Declared legacy summaries of the same model and variant: the progression's columns, no Receipt.
    let legacy: Vec<&LegacyEntry> = (h.legacy_summaries.iter())
        .filter(|e| e.model == model && e.variant.as_deref().unwrap_or("base") == variant)
        .collect();
    if !legacy.is_empty() {
        let mut shown = vec![row(&header), row(&align)];
        for e in &legacy {
            let mut cells = vec![legacy_release_cell(e)];
            cells.extend(columns.iter().map(|&i| {
                e.floor
                    .iter()
                    .find(|a| a.concurrency == h.floor_concurrency[i])
                    .map_or_else(|| ABSENT.to_string(), legacy_floor_value)
            }));
            if !ttft.is_empty() {
                let at: Vec<String> = (ttft.iter())
                    .map(|&i| {
                        (e.floor.iter().find(|a| a.concurrency == h.floor_concurrency[i]))
                            .and_then(|a| a.ttft_s_p50)
                            .map_or_else(|| ABSENT.to_string(), fmt_secs)
                    })
                    .collect();
                cells.push(at.join("<br>"));
            }
            if has_prefill {
                cells.push(e.prefill_tok_s.map_or_else(|| ABSENT.to_string(), fmt_compact));
            }
            if has_kv {
                cells.push(e.kv_pool_tokens.map_or_else(|| ABSENT.to_string(), |n| fmt_compact(n as f64)));
            }
            cells.push(ABSENT.into());
            cells.push(e.description.clone().unwrap_or_else(|| ABSENT.into()));
            shown.push(row(&cells));
        }
        out.extend([
            "".into(),
            "<details>".into(),
            format!("<summary>Earlier measurements, before qualification receipts ({})</summary>", legacy.len()),
            "".into(),
        ]);
        out.extend(shown);
        out.extend(["".into(), "</details>".into()]);
    }
    out.extend(["".into(), README_LEGEND.into()]);
    if (1..rows).any(|i| boundary(i).is_some()) {
        out.push(README_BOUNDARY_LEGEND.into());
    }
    Some((out.join("\n"), rows))
}

/// The release label in bold (else the image's tag or digest), above the date measured as `YY-MM-DD` in code so it
/// never wraps.
fn release_cell(e: &Entry) -> String {
    let label =
        e.release.as_deref().map(md).or_else(|| image_label(e)).map_or_else(|| ABSENT.into(), |l| format!("**{l}**"));
    format!("{label}<br>`{}`", e.measured.format("%y-%m-%d"))
}

/// A legacy summary's release label in bold (or `—`), above the date measured as `YY-MM-DD`.
fn legacy_release_cell(e: &LegacyEntry) -> String {
    let label = e.release.as_deref().map(md).map_or_else(|| ABSENT.into(), |l| format!("**{l}**"));
    format!("{label}<br>`{}`", e.measured.format("%y-%m-%d"))
}

/// The description as written: Markdown by design, and one line without `|`, so it stays inside its cell.
fn description(e: &Entry) -> String {
    e.description.clone().unwrap_or_else(|| ABSENT.into())
}

fn html(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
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
    image_label(e).unwrap_or_else(|| ABSENT.into())
}

fn image_label(e: &Entry) -> Option<String> {
    if let Some(tag) = e.image.as_deref().and_then(|i| split_tag(i).1) {
        return Some(md(tag));
    }
    let d = e.image_digest.as_deref()?;
    let hex = d.strip_prefix("sha256:").unwrap_or(d);
    Some(md(hex.get(..12).unwrap_or(hex)))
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

/// A legacy floor row: never a sweep level, so the same aggregate-and-p50 formatting without throughput.
fn legacy_floor_value(a: &LegacyAtConcurrency) -> String {
    let rate = |v: Option<f64>| v.map_or_else(|| ABSENT.to_string(), fmt_rate);
    match a.decode_tok_s_p50 {
        Some(p50) => format!("{} ({})", rate(a.decode_aggregate_tok_s), fmt_rate(p50)),
        None => rate(a.decode_aggregate_tok_s),
    }
}
