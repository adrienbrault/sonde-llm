//! `bench`: the floor and ceiling of what one server build delivers, written to a [`receipt::Receipt`].
//!
//! Floor cells load the server the way agents do (fresh prefixes, reasoning-length answers, every concurrency level,
//! and one cached high-context stream in the busiest mix). Ceiling cells decode in steady passes on cached code
//! prompts, one per stream, with nothing else prefilling. The prefill cell times cold prompts. Every request a cell
//! plans ends up in its `requests` or its `errors`, so a receipt never looks more complete than the run was.
//! [`measure`] runs one block of a comparison on the same steady pass; [`verdict`] decides a comparison from blocks.

pub mod code_ctx;
pub mod determinism;
pub mod diff;
pub mod fingerprint;
pub mod measure;
pub(crate) mod pass;
pub mod plan;
mod prefill;
pub(crate) mod pressure;
pub mod receipt;
pub(crate) mod runner;
pub mod score;
pub mod screen;
pub mod specbench;
pub mod status;
pub mod sweep;
pub mod verdict;
pub mod workloads;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::str::FromStr;
use std::time::Duration;

use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::check::Ctx;
use crate::cliff;
use crate::http::SendOpts;
use crate::schema::{Finding, TOOL_BUILD, TOOL_NAME, TOOL_VERSION, TargetProfile, config_err};
use crate::workload::nonce;
use receipt::{GpuInfo, Hardware, PromptSet, RECEIPT_SCHEMA, Receipt, Recipe};

/// Six decimals, as score and session weights write their numbers.
pub(crate) use pass::round6;

/// Cold prefill repetitions of the prefill cell.
const PREFILL_REPS: usize = 3;

/// What `bench` runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Mode {
    /// The profile's full counts: the publishable receipt.
    #[default]
    Qualify,
    /// Compact zero-config benchmark (c1/c4, shorter prompts, 4K–32K prefill ramp); never publishable.
    Quick,
    /// An adaptive concurrency curve to the knee ([`sweep`]); no cells, never publishable.
    Sweep,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Qualify => "qualify",
            Mode::Quick => "quick",
            Mode::Sweep => "sweep",
        }
    }
}

impl FromStr for Mode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "qualify" => Ok(Mode::Qualify),
            "quick" => Ok(Mode::Quick),
            "sweep" => Ok(Mode::Sweep),
            "screen" => Err("bench mode screen was removed: compare builds with `sonde-llm measure` blocks".into()),
            other => Err(format!("bench mode {other:?} is none of qualify, quick or sweep")),
        }
    }
}

/// Apply compact zero-config cell counts for `bench --quick` / `--mode quick`.
pub fn apply_quick_defaults(profile: &mut TargetProfile, keep_ramp: bool) {
    let b = &mut profile.bench;
    b.concurrency = vec![1, 4];
    b.sampled_concurrency.clear();
    b.floor_requests_c1 = 4;
    b.floor_requests = 8;
    b.floor_max_tokens = 256;
    b.floor_deep_max_tokens = None;
    b.floor_cycles = None;
    b.floor_prefix_tokens = 512;
    b.floor_deep_tokens = 0;
    b.code_ctx_tokens = 4096;
    b.code_gen_tokens = 512;
    b.ceiling_rounds = 1;
    b.prefill_tokens = 16_384;
    b.prefill_decode_tokens = 128;
    b.prefill_decode_min_depth = None;
    if !keep_ramp {
        b.prefill_ramp = Some(vec![4096, 8192, 16_384, 32_768]);
    }
}

#[derive(Debug, Clone)]
pub struct BenchOptions {
    pub mode: Mode,
    /// Recipe identity for the receipt; an empty model and an unknown window are filled from the listener.
    pub recipe: Recipe,
    /// Hardware facts the caller declares (CPU, interconnect, power policy), copied into the receipt.
    pub hardware_notes: Vec<String>,
    /// Read no Prometheus metrics: qualify cells carry no cache pressure, and a sweep does not use its preemptions
    /// stop rule.
    pub no_telemetry: bool,
    /// Rewrite this JSON file after each qualify cell or sweep level.
    pub status_file: Option<std::path::PathBuf>,
    /// Reuse two identical greedy completions from `ceiling@c1` for the N12 determinism digest when
    /// `bench.reference_digest` is unset, avoiding two redundant standalone greedy requests.
    pub reuse_determinism: bool,
    /// Optional `nvidia-smi` / Apple Silicon unified memory VRAM sampler attached directly around `prefill_cells`, so
    /// `qualify` / `bench --sample-vram` records the max-context memory watermark in `cliff/gpu-health` and the
    /// receipt's `hardware.memory`.
    pub vram_sampler: Option<cliff::telemetry::Sampler>,
    /// Run built-in (or profile-configured `bench.workloads`) diverse single-stream workloads (code, stochastic prose,
    /// tool calling) and record them on the receipt.
    pub run_workloads: bool,
    /// Optional measured DRAM / unified memory bandwidth (GB/s) for decode roofline annotation (overrides profile).
    pub dram_bandwidth_gbs: Option<f64>,
    /// Optional active weight bytes streamed per decode step (GB) for decode roofline annotation (overrides profile).
    pub active_bytes_gb: Option<f64>,
    /// Optional baseline `qualify.json` receipt for live per-cell `% delta` reporting (stderr + `--status-file`)
    /// and optional `--fail-fast-delta` early abort.
    pub baseline: Option<Receipt>,
    /// Path label for `baseline` (recorded in `fail-fast-abort.json`).
    pub baseline_path: Option<std::path::PathBuf>,
    /// When `Some(min_pct)` with `baseline`, abort `bench` immediately after any cell whose primary metric regresses
    /// below `min_pct`% vs `baseline` (or incurs cell errors).
    pub fail_fast_delta_pct: Option<f64>,
    /// Optional target relative standard error (e.g. `0.005` = 0.5%) for adaptive pass stopping on multi-round cells
    /// (`ceiling@c*`) and cycle-aligned within-prompt adaptive stopping on floor cells.
    pub target_rse: Option<f64>,
    /// Optional validated vision ingestion result already measured on the same live boot by `gate` (`live/image-ingest`),
    /// avoiding a redundant cold+warm multi-screenshot ingestion run at the end of `bench`.
    pub pre_measured_vision: Option<receipt::VisionBench>,
}

impl Default for BenchOptions {
    fn default() -> Self {
        BenchOptions {
            mode: Mode::default(),
            recipe: Recipe::default(),
            hardware_notes: Vec::new(),
            no_telemetry: false,
            status_file: None,
            reuse_determinism: true,
            vram_sampler: None,
            run_workloads: false,
            dram_bandwidth_gbs: None,
            active_bytes_gb: None,
            baseline: None,
            baseline_path: None,
            fail_fast_delta_pct: None,
            target_rse: None,
            pre_measured_vision: None,
        }
    }
}

/// Parses a single token count with optional `k`/`K` (1024) or `m`/`M` (1048576) suffix.
pub fn parse_token_count(raw: &str) -> Result<u64, String> {
    let s = raw.trim();
    let (num_str, mult) = if let Some(n) = s.strip_suffix(['k', 'K']) {
        (n, 1024u64)
    } else if let Some(n) = s.strip_suffix(['m', 'M']) {
        (n, 1024u64 * 1024)
    } else {
        (s, 1u64)
    };
    let n: u64 =
        num_str.trim().parse().map_err(|_| format!("invalid token count {s:?}: expected integer or <N>k / <N>m"))?;
    n.checked_mul(mult).ok_or_else(|| format!("token count {s:?} overflows u64"))
}

/// Parses a CLI `--prefill-ramp` specification (`"32k,64k,128k,256k,500k"` or `"32768,65536"`, or `""` / `"legacy"`
/// for the legacy single-length cold prefill cell).
pub fn parse_prefill_ramp(raw: &str) -> Result<Vec<u64>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("legacy") {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let s = part.trim();
        if s.is_empty() {
            continue;
        }
        let tokens = parse_token_count(s).map_err(|e| format!("invalid --prefill-ramp depth {s:?}: {e}"))?;
        if tokens == 0 {
            return Err("invalid --prefill-ramp depth 0: depths must be positive".into());
        }
        out.push(tokens);
    }
    if out.is_empty() {
        return Err(format!("invalid --prefill-ramp {raw:?}: no depths given"));
    }
    Ok(out)
}

/// One bench run: the receipt, the determinism finding (layer `bench`, N12), and notes on anything skipped or
/// failed (cells without a window, failed requests by cause, an exhausted budget).
#[derive(Debug, Clone)]
pub struct BenchRun {
    pub receipt: Receipt,
    pub findings: Vec<Finding>,
    pub notes: Vec<String>,
    /// Set when `--fail-fast-delta` stopped the bench run early on a regressed or errored cell.
    pub fail_fast_abort: Option<ScreenFirstReport>,
    /// Cold cache warm-up duration spent preparing `ceiling@c*` prompts before timed passes.
    pub ceiling_warmup_s: Option<f64>,
}

/// Cells a qualify run will write, so `--status-file` can name a total before the first cell finishes. A skipped
/// floor-long cell leaves the running total one high; the last write uses the cells actually kept.
fn qualify_plan(ctx: &Ctx, levels: &[u32], mode: Mode) -> usize {
    let cfg = &ctx.profile.bench;
    let top = *levels.last().unwrap_or(&1);
    let ceiling = usize::from(top > 1) + 1;
    let rungs = prefill::ramp_targets(cliff::window(ctx), cfg.prefill_tokens, cfg.prefill_ramp.as_deref());
    let prefill = if rungs.is_empty() { 1 } else { rungs.len() };
    let mut sampled = cfg.sampled_concurrency.clone();
    sampled.sort_unstable();
    sampled.dedup();
    let floor_deep = if mode == Mode::Quick { 0 } else { specbench::deep_levels(cfg).len() };
    let floor_long = usize::from(mode != Mode::Quick);
    levels.len() + sampled.len() + floor_deep + floor_long + ceiling + prefill
}

/// Parses `--floor-deep-concurrency <LEVELS>` (comma-separated positive integers, e.g. `1,8` or `1,4,8,16`).
pub fn parse_concurrency_list(raw: &str) -> Result<Vec<u32>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let s = part.trim();
        if s.is_empty() {
            continue;
        }
        let n: u32 = s.parse().map_err(|_| format!("invalid concurrency level {s:?} (expected positive integer)"))?;
        if n == 0 {
            return Err("concurrency level must be >= 1".into());
        }
        out.push(n);
    }
    if out.is_empty() {
        return Err("expected at least one concurrency level (e.g. 1,8)".into());
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Run-wide inputs every cell shares.
pub(crate) struct Plan {
    pub prompts: Vec<specbench::BenchPrompt>,
    /// Tokens per filler word on this server, so prefixes hit their token targets.
    pub tokens_per_word: f64,
    /// Fresh per run, so no cell reuses another run's (or another cell's) prefix cache.
    pub seed: String,
    /// The highest concurrency level.
    pub top: u32,
    /// Each cell's cache pressure, from the server's metrics.
    pub pressure: pressure::Watch,
}

pub const SCREEN_ABORT_SCHEMA: &str = "sonde-llm/screen-abort/v1";
pub const FAIL_FAST_ABORT_SCHEMA: &str = "sonde-llm/fail-fast-abort/v1";
/// Minimum prompt token depth for the default prefill rung added to `--screen-first` when `--screen-cells` is omitted.
pub const DEFAULT_SCREEN_PREFILL_MIN_TOKENS: u64 = 32_000;

/// Primary throughput metric for live progress and baseline delta comparisons on a bench cell.
pub fn cell_primary_metric(cell: &receipt::Cell) -> Option<f64> {
    if cell.kind == receipt::CellKind::Prefill {
        cell.prefill_tok_s
    } else {
        cell.decode_tok_s_p50.or(cell.decode_aggregate_tok_s).or(cell.step_ms_p50)
    }
}

/// Map from cell ID to primary throughput metric for live baseline `% delta` reporting.
pub fn baseline_metric_map(baseline: &Receipt) -> BTreeMap<String, f64> {
    baseline.cells.iter().filter_map(|c| cell_primary_metric(c).map(|m| (c.id.clone(), m))).collect()
}

/// A single cell targeted by `qualify --screen-first --screen-cells`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScreenTarget {
    Floor(u32),
    FloorDeep(u32),
    Sampled(u32),
    Prefill { id: String, target_tokens: u64 },
}

impl ScreenTarget {
    pub fn cell_id(&self) -> String {
        match self {
            ScreenTarget::Floor(c) => format!("floor@c{c}"),
            ScreenTarget::FloorDeep(c) => format!("floor-deep@c{c}"),
            ScreenTarget::Sampled(c) => format!("sampled@c{c}"),
            ScreenTarget::Prefill { id, .. } => id.clone(),
        }
    }
}

/// Inputs for the same-boot `--screen-first` gate inside `sonde-llm qualify`.
pub struct ScreenFirstOptions<'a> {
    pub baseline: &'a Receipt,
    pub baseline_path: &'a Path,
    pub targets: &'a [ScreenTarget],
    pub min_delta_pct: f64,
    pub hardware_notes: &'a [String],
    pub no_telemetry: bool,
    pub status_file: Option<std::path::PathBuf>,
    pub target_rse: Option<f64>,
}

/// Per-cell comparison against `--baseline` produced by `--screen-first`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ScreenCellResult {
    pub id: String,
    pub concurrency: u32,
    pub requests: u32,
    pub errors: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_decode_agg_tok_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_decode_agg_tok_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_agg_delta_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_decode_p50_tok_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_decode_p50_tok_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_p50_delta_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_prefill_tok_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_prefill_tok_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_delta_pct: Option<f64>,
    pub passed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Summary report written to `screen-abort.json` on abort and printed as `SCREEN_PASS` / `SCREEN_ABORT`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ScreenFirstReport {
    pub schema: String,
    pub status: String,
    pub baseline: String,
    pub min_delta_pct: f64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<String>,
    pub cells: Vec<ScreenCellResult>,
}

impl ScreenFirstReport {
    /// Formats a terminal table for `SCREEN_PASS` or `SCREEN_ABORT`.
    pub fn terminal(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        let _ = writeln!(out, "{} (min delta {:+.1}%):", self.status, self.min_delta_pct);
        let _ = writeln!(
            out,
            "{:<14} {:>9} {:>9} {:>8} {:>9} {:>9} {:>8} {:>4}  status",
            "cell", "base_agg", "cand_agg", "delta%", "base_p50", "cand_p50", "delta%", "err"
        );
        let num = |v: Option<f64>| v.map_or_else(|| "—".into(), |x| format!("{x:.1}"));
        let pct = |v: Option<f64>| v.map_or_else(|| "—".into(), |x| format!("{x:+.1}%"));
        for c in &self.cells {
            let st = if c.passed {
                "PASS".to_string()
            } else {
                format!("FAIL ({})", c.reason.as_deref().unwrap_or("regressed"))
            };
            let (b1, c1, d1, b2, c2, d2) = if c.baseline_prefill_tok_s.is_some() || c.candidate_prefill_tok_s.is_some()
            {
                (
                    num(c.baseline_prefill_tok_s),
                    num(c.candidate_prefill_tok_s),
                    pct(c.prefill_delta_pct),
                    "—".into(),
                    "—".into(),
                    "—".into(),
                )
            } else {
                (
                    num(c.baseline_decode_agg_tok_s),
                    num(c.candidate_decode_agg_tok_s),
                    pct(c.decode_agg_delta_pct),
                    num(c.baseline_decode_p50_tok_s),
                    num(c.candidate_decode_p50_tok_s),
                    pct(c.decode_p50_delta_pct),
                )
            };
            let _ = writeln!(
                out,
                "{:<14} {:>9} {:>9} {:>8} {:>9} {:>9} {:>8} {:>4}  {}",
                c.id, b1, c1, d1, b2, c2, d2, c.errors, st
            );
        }
        out
    }
}

/// Prepared bench state and already-measured screened floor cells carried into `run_bench_with_session` so
/// `qualify --screen-first` never re-measures screened cells in the same boot.
pub struct ScreenSession {
    created_utc: String,
    levels: Vec<u32>,
    hardware: Hardware,
    plan: Plan,
    notes: Vec<String>,
    pre_measured: BTreeMap<u32, receipt::Cell>,
    pre_measured_sampled: BTreeMap<u32, receipt::Cell>,
    pre_measured_deep: BTreeMap<u32, receipt::Cell>,
}

/// Result of running the `--screen-first` gate before `cliff` and the rest of `bench`.
pub enum ScreenFirstOutcome {
    Pass { report: ScreenFirstReport, session: Box<ScreenSession> },
    Abort(ScreenFirstReport),
}

/// Resolves which `floor@c*` concurrency levels `--screen-first` will measure (legacy helper).
pub fn resolve_screen_levels(profile: &TargetProfile, screen_cells: Option<&str>) -> anyhow::Result<Vec<u32>> {
    let targets = resolve_screen_targets(profile, None, screen_cells)?;
    let mut levels = Vec::with_capacity(targets.len());
    for t in targets {
        match t {
            ScreenTarget::Floor(c) => levels.push(c),
            ScreenTarget::FloorDeep(c) => {
                return Err(config_err(format!(
                    "--screen-cells \"floor-deep@c{c}\" is a deep floor cell; use resolve_screen_targets"
                )));
            }
            ScreenTarget::Sampled(c) => {
                return Err(config_err(format!(
                    "--screen-cells \"sampled@c{c}\" is a sampled cell; use resolve_screen_targets"
                )));
            }
            ScreenTarget::Prefill { id, .. } => {
                return Err(config_err(format!("--screen-cells {id:?} is a prefill cell; use resolve_screen_targets")));
            }
        }
    }
    Ok(levels)
}

fn default_screen_prefill_target(profile: &TargetProfile, baseline: &Receipt) -> Option<ScreenTarget> {
    if profile.bench.prefill_ramp.as_deref() == Some(&[]) {
        return None;
    }
    let ramp = prefill::ramp_targets(
        profile.context_window,
        profile.bench.prefill_tokens,
        profile.bench.prefill_ramp.as_deref(),
    );
    let mut ramp_ids = BTreeSet::new();
    let ramp_pairs: Vec<(String, u64)> = ramp.into_iter().map(|t| (prefill::rung_id(t, &mut ramp_ids), t)).collect();
    if let Some((id, target_tokens)) = ramp_pairs
        .into_iter()
        .filter(|(id, t)| {
            *t >= DEFAULT_SCREEN_PREFILL_MIN_TOKENS && baseline.cell(id).is_some_and(|c| c.prefill_tok_s.is_some())
        })
        .min_by_key(|(_, t)| *t)
    {
        return Some(ScreenTarget::Prefill { id, target_tokens });
    }
    let cap = profile.context_window.map(|w| w.saturating_sub(1024 + w / 50).max(1));
    baseline
        .cells
        .iter()
        .filter(|c| c.kind == receipt::CellKind::Prefill && c.id.starts_with("prefill@") && c.prefill_tok_s.is_some())
        .filter_map(|c| {
            let toks = c.target_tokens.or_else(|| c.prompt_tokens_p50.map(|v| v.round() as u64))?;
            (toks >= DEFAULT_SCREEN_PREFILL_MIN_TOKENS && cap.is_none_or(|m| toks <= m)).then(|| (toks, c.id.clone()))
        })
        .min_by_key(|(toks, _)| *toks)
        .map(|(target_tokens, id)| ScreenTarget::Prefill { id, target_tokens })
}

/// Resolves which `floor@c*` and/or `prefill@*` cells `--screen-first` will measure.
/// Defaults to all configured `bench.concurrency` levels with `c > 1`, plus the lowest `>= 32k` prefill rung present
/// in `--baseline` when the profile uses a prefill ramp.
pub fn resolve_screen_targets(
    profile: &TargetProfile,
    baseline: Option<&Receipt>,
    screen_cells: Option<&str>,
) -> anyhow::Result<Vec<ScreenTarget>> {
    let mut levels = profile.bench.concurrency.clone();
    levels.sort_unstable();
    levels.dedup();
    if levels.is_empty() {
        return Err(config_err("bench.concurrency lists no level"));
    }
    let Some(raw) = screen_cells else {
        let mut selected: Vec<ScreenTarget> = levels.into_iter().filter(|&c| c > 1).map(ScreenTarget::Floor).collect();
        if selected.is_empty() {
            return Err(config_err("no concurrent floor@c* cells (concurrency > 1) to screen; pass --screen-cells"));
        }
        if let Some(base) = baseline
            && let Some(pf) = default_screen_prefill_target(profile, base)
        {
            selected.push(pf);
        }
        return Ok(selected);
    };
    let ramp = prefill::ramp_targets(
        profile.context_window,
        profile.bench.prefill_tokens,
        profile.bench.prefill_ramp.as_deref(),
    );
    let mut ramp_ids = BTreeSet::new();
    let ramp_map: BTreeMap<String, u64> = ramp.into_iter().map(|t| (prefill::rung_id(t, &mut ramp_ids), t)).collect();

    let mut selected = Vec::new();
    let mut seen = BTreeSet::new();
    for part in raw.split(',') {
        let id = part.trim();
        if id.is_empty() {
            continue;
        }
        if let Some(rest) = id.strip_prefix("floor-deep@c") {
            let deep_levels = specbench::deep_levels(&profile.bench);
            if deep_levels.is_empty() {
                return Err(config_err(format!("--screen-cells {id:?} is disabled (bench.floor_deep_tokens = 0)")));
            }
            let c = rest.parse::<u32>().ok().filter(|n| deep_levels.contains(n) || levels.contains(n)).ok_or_else(
                || {
                    config_err(format!(
                        "--screen-cells {id:?} is not a configured floor-deep@c* cell in bench.floor_deep_concurrency"
                    ))
                },
            )?;
            if seen.insert(id.to_string()) {
                selected.push(ScreenTarget::FloorDeep(c));
            }
        } else if let Some(rest) = id.strip_prefix("floor@c") {
            let c = rest.parse::<u32>().ok().filter(|n| levels.contains(n)).ok_or_else(|| {
                config_err(format!("--screen-cells {id:?} is not a configured floor@c* cell in bench.concurrency"))
            })?;
            if seen.insert(id.to_string()) {
                selected.push(ScreenTarget::Floor(c));
            }
        } else if let Some(rest) = id.strip_prefix("sampled@c") {
            let mut sampled_levels = profile.bench.sampled_concurrency.clone();
            sampled_levels.sort_unstable();
            sampled_levels.dedup();
            let c = rest.parse::<u32>().ok().filter(|n| sampled_levels.contains(n) || levels.contains(n)).ok_or_else(
                || {
                    config_err(format!(
                        "--screen-cells {id:?} is not a configured sampled@c* cell in bench.sampled_concurrency"
                    ))
                },
            )?;
            if seen.insert(id.to_string()) {
                selected.push(ScreenTarget::Sampled(c));
            }
        } else if let Some(rest) = id.strip_prefix("prefill@") {
            let target_tokens = baseline
                .and_then(|b| b.cell(id))
                .and_then(|c| c.target_tokens.or_else(|| c.prompt_tokens_p50.map(|v| v.round() as u64)))
                .or_else(|| ramp_map.get(id).copied())
                .or_else(|| parse_prefill_ramp(rest).ok().and_then(|v| v.into_iter().next()))
                .ok_or_else(|| {
                    config_err(format!("--screen-cells {id:?} is not a valid prefill@* cell (e.g. prefill@64k)"))
                })?;
            if seen.insert(id.to_string()) {
                selected.push(ScreenTarget::Prefill { id: id.to_string(), target_tokens });
            }
        } else {
            return Err(config_err(format!("--screen-cells {id:?} must name a configured floor@c* or prefill@* cell")));
        }
    }
    if selected.is_empty() {
        return Err(config_err("--screen-cells must name at least one floor@c* or prefill@* cell"));
    }
    Ok(selected)
}

/// Validates that `--baseline` contains every selected screen cell before sending any requests.
pub fn validate_screen_baseline(baseline: &Receipt, targets: &[ScreenTarget], path: &Path) -> anyhow::Result<()> {
    for target in targets {
        let id = target.cell_id();
        if baseline.cell(&id).is_none() {
            return Err(config_err(format!("--baseline {} has no cell {id}", path.display())));
        }
    }
    Ok(())
}

fn pct_delta(candidate: Option<f64>, baseline: Option<f64>) -> Option<f64> {
    match (candidate, baseline) {
        (Some(c), Some(b)) if b > 0.0 => Some(round6(((c - b) / b) * 100.0)),
        _ => None,
    }
}

fn evaluate_screen_cell(cand: &receipt::Cell, base: &receipt::Cell, min_delta_pct: f64) -> ScreenCellResult {
    let mut reasons = Vec::new();
    if !min_delta_pct.is_finite() {
        reasons.push("screen min_delta_pct is not finite".into());
    }
    if cand.errors > 0 {
        reasons.push(format!("errors={} > 0", cand.errors));
    }

    if base.kind == receipt::CellKind::Prefill || cand.kind == receipt::CellKind::Prefill {
        let pf_delta = pct_delta(cand.prefill_tok_s, base.prefill_tok_s);
        if let Some(b) = base.prefill_tok_s {
            if !b.is_finite() || b <= 0.0 {
                reasons.push("baseline prefill_tok_s <= 0".into());
            } else if let Some(d) = pf_delta {
                if !d.is_finite() || d < min_delta_pct {
                    reasons.push(format!("prefill_tok_s {d:+.2}% < {min_delta_pct:+.2}%"));
                }
            } else {
                reasons.push("missing candidate prefill_tok_s".into());
            }
        } else {
            reasons.push("baseline cell has no prefill_tok_s metric".into());
        }
        let passed = reasons.is_empty();
        let reason = if passed { None } else { Some(reasons.join("; ")) };
        return ScreenCellResult {
            id: cand.id.clone(),
            concurrency: cand.concurrency,
            requests: cand.requests,
            errors: cand.errors,
            baseline_decode_agg_tok_s: None,
            candidate_decode_agg_tok_s: None,
            decode_agg_delta_pct: None,
            baseline_decode_p50_tok_s: None,
            candidate_decode_p50_tok_s: None,
            decode_p50_delta_pct: None,
            baseline_prefill_tok_s: base.prefill_tok_s,
            candidate_prefill_tok_s: cand.prefill_tok_s,
            prefill_delta_pct: pf_delta,
            passed,
            reason,
        };
    }

    let agg_delta = pct_delta(cand.decode_aggregate_tok_s, base.decode_aggregate_tok_s);
    let p50_delta = pct_delta(cand.decode_tok_s_p50, base.decode_tok_s_p50);
    if let Some(b) = base.decode_aggregate_tok_s {
        if !b.is_finite() || b <= 0.0 {
            reasons.push("baseline decode_aggregate_tok_s <= 0".into());
        } else if let Some(d) = agg_delta {
            if !d.is_finite() || d < min_delta_pct {
                reasons.push(format!("decode_aggregate_tok_s {d:+.2}% < {min_delta_pct:+.2}%"));
            }
        } else {
            reasons.push("missing candidate decode_aggregate_tok_s".into());
        }
    }
    if let Some(b) = base.decode_tok_s_p50 {
        if !b.is_finite() || b <= 0.0 {
            reasons.push("baseline decode_tok_s_p50 <= 0".into());
        } else if let Some(d) = p50_delta {
            if !d.is_finite() || d < min_delta_pct {
                reasons.push(format!("decode_tok_s_p50 {d:+.2}% < {min_delta_pct:+.2}%"));
            }
        } else {
            reasons.push("missing candidate decode_tok_s_p50".into());
        }
    }
    if base.decode_aggregate_tok_s.is_none() && base.decode_tok_s_p50.is_none() {
        reasons.push("baseline cell has no decode throughput metric".into());
    }

    let passed = reasons.is_empty();
    let reason = if passed { None } else { Some(reasons.join("; ")) };

    ScreenCellResult {
        id: cand.id.clone(),
        concurrency: cand.concurrency,
        requests: cand.requests,
        errors: cand.errors,
        baseline_decode_agg_tok_s: base.decode_aggregate_tok_s,
        candidate_decode_agg_tok_s: cand.decode_aggregate_tok_s,
        decode_agg_delta_pct: agg_delta,
        baseline_decode_p50_tok_s: base.decode_tok_s_p50,
        candidate_decode_p50_tok_s: cand.decode_tok_s_p50,
        decode_p50_delta_pct: p50_delta,
        baseline_prefill_tok_s: None,
        candidate_prefill_tok_s: None,
        prefill_delta_pct: None,
        passed,
        reason,
    }
}

/// Runs ONLY the selected screen cells before `cliff` and the rest of `bench`, comparing each cell against
/// `--baseline`. Aborts immediately on the first failing cell without running further cells.
pub async fn run_screen_first(ctx: &Ctx, opts: &ScreenFirstOptions<'_>) -> anyhow::Result<ScreenFirstOutcome> {
    let cfg = &ctx.profile.bench;
    let created_utc = now_utc();
    let prompts = prompts(ctx)?;
    let mut levels = cfg.concurrency.clone();
    levels.sort_unstable();
    levels.dedup();
    let top = *levels.last().ok_or_else(|| config_err("bench.concurrency lists no level"))?;
    let mut notes = Vec::new();
    let hardware = hardware(ctx, Mode::Qualify, opts.hardware_notes, &mut notes).await;
    let seed = nonce();
    let (tokens_per_word, _) = cliff::tokens_per_word(ctx, &seed).await?;
    let pressure = if opts.no_telemetry {
        notes.push(
            "cell pressure: not sampled (--no-telemetry): cells carry no KV-cache peak or preemption count".into(),
        );
        pressure::Watch::off()
    } else {
        pressure::Watch::default()
    };
    let plan = Plan { prompts, tokens_per_word, seed, top, pressure };

    let progress =
        status::Progress::with_baseline(opts.status_file.clone(), "screen", baseline_metric_map(opts.baseline));
    let planned = opts.targets.len().max(1);
    let mut pre_measured = BTreeMap::new();
    let mut pre_measured_sampled = BTreeMap::new();
    let mut pre_measured_deep = BTreeMap::new();
    let mut deep_cached: Option<prefill::CachedRampPrefix> = None;
    let mut results = Vec::with_capacity(opts.targets.len());
    let mut abort_reasons = Vec::new();

    for (idx, target) in opts.targets.iter().enumerate() {
        let cell = match target {
            ScreenTarget::Floor(c) => specbench::floor_cell(ctx, &plan, *c, opts.target_rse, &mut notes).await,
            ScreenTarget::FloorDeep(c) => {
                let (cell, warmed) =
                    specbench::floor_deep_cell(ctx, &plan, *c, deep_cached.as_ref(), opts.target_rse, &mut notes)
                        .await
                        .ok_or_else(|| config_err(format!("floor-deep@c{c} was skipped for this profile/window")))?;
                if warmed.is_some() {
                    deep_cached = warmed;
                }
                cell
            }
            ScreenTarget::Sampled(c) => {
                specbench::sampled_floor_cell(ctx, &plan, *c, opts.target_rse, &mut notes).await
            }
            ScreenTarget::Prefill { id, target_tokens } => {
                prefill::single_cold_rung(ctx, &plan, id, *target_tokens, &mut notes).await
            }
        };
        progress.tick(idx + 1, planned, &cell.id, cell_primary_metric(&cell));
        let base_cell = opts.baseline.cell(&cell.id).ok_or_else(|| {
            config_err(format!("--baseline {} has no cell {}", opts.baseline_path.display(), cell.id))
        })?;
        let res = evaluate_screen_cell(&cell, base_cell, opts.min_delta_pct);
        let failed = !res.passed;
        if let Some(ref r) = res.reason {
            abort_reasons.push(format!("{}: {r}", res.id));
        }
        results.push(res);
        match target {
            ScreenTarget::Floor(c) => {
                pre_measured.insert(*c, cell);
            }
            ScreenTarget::FloorDeep(c) => {
                pre_measured_deep.insert(*c, cell);
            }
            ScreenTarget::Sampled(c) => {
                pre_measured_sampled.insert(*c, cell);
            }
            ScreenTarget::Prefill { .. } => {}
        }
        if failed {
            return Ok(ScreenFirstOutcome::Abort(ScreenFirstReport {
                schema: SCREEN_ABORT_SCHEMA.into(),
                status: "SCREEN_ABORT".into(),
                baseline: opts.baseline_path.display().to_string(),
                min_delta_pct: opts.min_delta_pct,
                reasons: abort_reasons,
                cells: results,
            }));
        }
    }

    Ok(ScreenFirstOutcome::Pass {
        report: ScreenFirstReport {
            schema: SCREEN_ABORT_SCHEMA.into(),
            status: "SCREEN_PASS".into(),
            baseline: opts.baseline_path.display().to_string(),
            min_delta_pct: opts.min_delta_pct,
            reasons: Vec::new(),
            cells: results,
        },
        session: Box::new(ScreenSession {
            created_utc,
            levels,
            hardware,
            plan,
            notes,
            pre_measured,
            pre_measured_sampled,
            pre_measured_deep,
        }),
    })
}

/// Every cell in presentation order: floor cells by level, floor-long, ceiling, prefill. Determinism runs first, on
/// an idle server. Requests stop when the client's deadline passes; what was not sent counts as errors. Sweep mode
/// runs [`sweep::run`] instead.
pub async fn run_bench(ctx: &Ctx, opts: &BenchOptions) -> anyhow::Result<BenchRun> {
    run_bench_with_session(ctx, opts, None).await
}

/// Like [`run_bench`], optionally reusing already-measured floor cells from [`run_screen_first`] so `--screen-first`
/// continues in the same boot without re-measuring screened cells.
pub async fn run_bench_with_session(
    ctx: &Ctx,
    opts: &BenchOptions,
    session: Option<ScreenSession>,
) -> anyhow::Result<BenchRun> {
    if opts.mode == Mode::Sweep {
        return sweep::run(ctx, opts).await;
    }
    let (
        created_utc,
        levels,
        hardware,
        plan,
        mut notes,
        mut pre_measured,
        mut pre_measured_sampled,
        mut pre_measured_deep,
    ) = match session {
        Some(s) => (
            s.created_utc,
            s.levels,
            s.hardware,
            s.plan,
            s.notes,
            s.pre_measured,
            s.pre_measured_sampled,
            s.pre_measured_deep,
        ),
        None => {
            let cfg = &ctx.profile.bench;
            let created_utc = now_utc();
            let prompts = prompts(ctx)?;
            let mut levels = cfg.concurrency.clone();
            levels.sort_unstable();
            levels.dedup();
            let top = *levels.last().ok_or_else(|| config_err("bench.concurrency lists no level"))?;
            let mut notes = Vec::new();
            let hardware = hardware(ctx, opts.mode, &opts.hardware_notes, &mut notes).await;
            let seed = nonce();
            let (tokens_per_word, _) = cliff::tokens_per_word(ctx, &seed).await?;
            let pressure = if opts.no_telemetry {
                notes.push(
                    "cell pressure: not sampled (--no-telemetry): cells carry no KV-cache peak or preemption count"
                        .into(),
                );
                pressure::Watch::off()
            } else {
                pressure::Watch::default()
            };
            let plan = Plan { prompts, tokens_per_word, seed, top, pressure };
            (created_utc, levels, hardware, plan, notes, BTreeMap::new(), BTreeMap::new(), BTreeMap::new())
        }
    };
    let workload = fingerprint::qualify(ctx, &plan.prompts, &levels);

    let base_map = opts.baseline.as_ref().map(baseline_metric_map).unwrap_or_default();
    struct CellObserver<'a> {
        progress: status::Progress,
        planned: usize,
        completed: usize,
        baseline: Option<&'a Receipt>,
        baseline_label: String,
        fail_fast_delta_pct: Option<f64>,
        evaluated: Vec<ScreenCellResult>,
        abort: Option<ScreenFirstReport>,
    }
    impl CellObserver<'_> {
        fn observe(&mut self, cell: &receipt::Cell) -> bool {
            self.completed += 1;
            self.progress.tick(self.completed, self.planned.max(self.completed), &cell.id, cell_primary_metric(cell));
            if self.abort.is_some() {
                return false;
            }
            if let (Some(base), Some(min_delta)) = (self.baseline, self.fail_fast_delta_pct)
                && let Some(base_cell) = base.cell(&cell.id)
            {
                let res = evaluate_screen_cell(cell, base_cell, min_delta);
                let failed = !res.passed;
                let reason = res.reason.as_ref().map(|r| format!("{}: {r}", res.id));
                self.evaluated.push(res);
                if failed {
                    self.abort = Some(ScreenFirstReport {
                        schema: FAIL_FAST_ABORT_SCHEMA.into(),
                        status: "FAIL_FAST_ABORT".into(),
                        baseline: self.baseline_label.clone(),
                        min_delta_pct: min_delta,
                        reasons: reason.into_iter().collect(),
                        cells: std::mem::take(&mut self.evaluated),
                    });
                    return false;
                }
            }
            true
        }
        fn aborted(&self) -> bool {
            self.abort.is_some()
        }
    }
    let mut obs = CellObserver {
        progress: status::Progress::with_baseline(opts.status_file.clone(), "bench", base_map),
        planned: qualify_plan(ctx, &levels, opts.mode),
        completed: 0,
        baseline: opts.baseline.as_ref(),
        baseline_label: opts.baseline_path.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
        fail_fast_delta_pct: opts.fail_fast_delta_pct,
        evaluated: Vec::new(),
        abort: None,
    };

    let mut floor_cells = Vec::with_capacity(levels.len());
    for &c in &levels {
        let cell = match pre_measured.remove(&c) {
            Some(already) => already,
            None => specbench::floor_cell(ctx, &plan, c, opts.target_rse, &mut notes).await,
        };
        let keep_going = obs.observe(&cell);
        floor_cells.push(cell);
        if !keep_going {
            break;
        }
    }

    let mut sampled_cells = Vec::new();
    if !obs.aborted() {
        let mut sampled_levels = ctx.profile.bench.sampled_concurrency.clone();
        sampled_levels.sort_unstable();
        sampled_levels.dedup();
        sampled_cells.reserve(sampled_levels.len());
        for &c in &sampled_levels {
            let cell = match pre_measured_sampled.remove(&c) {
                Some(already) => already,
                None => specbench::sampled_floor_cell(ctx, &plan, c, opts.target_rse, &mut notes).await,
            };
            let keep_going = obs.observe(&cell);
            sampled_cells.push(cell);
            if !keep_going {
                break;
            }
        }
    }

    // Only reuse ceiling@c1 for N12 greedy determinism when qualify requests are explicitly greedy (`temperature: 0`).
    let ceiling_is_greedy = is_greedy(&qualify_request(ctx, 1));
    let reuse_det = opts.reuse_determinism && ceiling_is_greedy && ctx.profile.bench.reference_digest.is_none();
    let (ceiling_cells, det_pair, ceiling_warmup_s) = if !obs.aborted() {
        let (cells, det, warm_s) =
            code_ctx::ceiling_cells_with(ctx, &plan, reuse_det, opts.target_rse, &mut notes, |c| obs.observe(c)).await;
        if warm_s >= 1.0 {
            notes.push(format!("ceiling warmup: {warm_s:.1}s cold prefill for {} prompt(s)", plan.top));
        }
        (cells, det, Some(crate::http::round3(warm_s)))
    } else {
        (Vec::new(), None, None)
    };

    let prefill_out = if !obs.aborted() {
        if let Some(ref sampler) = opts.vram_sampler {
            sampler.start(ctx);
        }
        let out = prefill::prefill_cells_with(ctx, &plan, &mut notes, |c| obs.observe(c)).await;
        if let Some(ref sampler) = opts.vram_sampler {
            sampler.stop().await;
        }
        out
    } else {
        prefill::PrefillRun { cells: Vec::new(), cached_prefix: None }
    };

    let mut floor_deep_cells = Vec::new();
    let mut deep_cached = prefill_out.cached_prefix;
    if !obs.aborted() && opts.mode != Mode::Quick {
        let deep_levels = specbench::deep_levels(&ctx.profile.bench);
        floor_deep_cells.reserve(deep_levels.len());
        for c in deep_levels {
            let cell = if let Some(already) = pre_measured_deep.remove(&c) {
                Some(already)
            } else if let Some((cell, warmed)) =
                specbench::floor_deep_cell(ctx, &plan, c, deep_cached.as_ref(), opts.target_rse, &mut notes).await
            {
                if warmed.is_some() {
                    deep_cached = warmed;
                }
                Some(cell)
            } else {
                None
            };
            if let Some(cell) = cell {
                let keep_going = obs.observe(&cell);
                floor_deep_cells.push(cell);
                if !keep_going {
                    break;
                }
            } else {
                break;
            }
        }
    }

    let floor_long = if obs.aborted() || opts.mode == Mode::Quick {
        None
    } else {
        let cell = specbench::floor_long_cell(ctx, &plan, deep_cached.as_ref(), opts.target_rse, &mut notes).await;
        if let Some(ref c) = cell {
            let _ = obs.observe(c);
        }
        cell
    };

    // Keep exact presentation order: floor cells by level, sampled floor cells, floor-deep, floor-long, ceiling, prefill.
    let mut cells = floor_cells;
    cells.extend(sampled_cells);
    cells.extend(floor_deep_cells);
    if let Some(cell) = floor_long {
        cells.push(cell);
    }
    cells.extend(ceiling_cells);
    cells.extend(prefill_out.cells);

    if obs.aborted() {
        let mut hardware = hardware;
        if hardware.dram_bandwidth_gbs.is_none() {
            hardware.dram_bandwidth_gbs = opts.dram_bandwidth_gbs.or(ctx.profile.bench.dram_bandwidth_gbs);
        }
        if hardware.active_bytes_gb.is_none() {
            hardware.active_bytes_gb = opts.active_bytes_gb.or(ctx.profile.bench.active_bytes_gb);
        }
        let prompt_set = Some(specbench::prompt_set(&prompt_set_id(&ctx.profile), &plan.prompts));
        let mut receipt = receipt(ctx, opts, created_utc, hardware, notes.clone(), prompt_set);
        receipt.workload = Some(workload);
        receipt.cells = cells;
        return Ok(BenchRun { receipt, findings: Vec::new(), notes, fail_fast_abort: obs.abort, ceiling_warmup_s });
    }

    if let Some(last) = cells.last() {
        obs.progress.tick(cells.len(), cells.len(), &last.id, cell_primary_metric(last));
    }

    let (determinism, findings) = match det_pair {
        Some((a, b)) => determinism::from_pair(ctx, &a, &b),
        None => determinism::run(ctx).await,
    };

    let wl_cases = workloads::resolve(ctx, opts.run_workloads);
    let workloads = if !wl_cases.is_empty() {
        let (wl_res, wl_notes) = workloads::run(ctx, &wl_cases).await;
        notes.extend(wl_notes);
        wl_res
    } else {
        Vec::new()
    };

    let vision = if ctx.vision_expected() {
        if let Some(pre) = opts.pre_measured_vision.clone() {
            Some(pre)
        } else if ctx.client.deadline.left().is_ok() {
            let images = crate::check::vision::INGEST_IMAGES.min(ctx.profile.min_images.max(1));
            let salt_base =
                2000 + (plan.seed.bytes().fold(0u32, |a, b| a.wrapping_mul(31).wrapping_add(u32::from(b))) & 0xfff);
            match crate::check::vision::measure_ingest(
                ctx,
                images,
                crate::check::vision::INGEST_WIDTH,
                crate::check::vision::INGEST_HEIGHT,
                salt_base,
            )
            .await
            {
                Ok(res) => Some(receipt::VisionBench {
                    images: res.images,
                    width: res.width,
                    height: res.height,
                    prompt_tokens: res.prompt_tokens,
                    cached_tokens: res.cached_tokens,
                    cold_ttft_s: (res.cold_ttft_s * 1000.0).round() / 1000.0,
                    cold_wall_s: (res.cold_wall_s * 1000.0).round() / 1000.0,
                    warm_ttft_s: (res.warm_ttft_s * 1000.0).round() / 1000.0,
                    warm_wall_s: (res.warm_wall_s * 1000.0).round() / 1000.0,
                    cold_ms_per_image: (res.cold_ms_per_image * 10.0).round() / 10.0,
                    warm_ms_per_image: (res.warm_ms_per_image * 10.0).round() / 10.0,
                }),
                Err(e) => {
                    notes.push(format!("vision ingestion bench failed ({images} x 1280x800): {e}"));
                    None
                }
            }
        } else {
            None
        }
    } else {
        None
    };

    let mut hardware = hardware;
    if hardware.dram_bandwidth_gbs.is_none() {
        hardware.dram_bandwidth_gbs = opts.dram_bandwidth_gbs.or(ctx.profile.bench.dram_bandwidth_gbs);
    }
    if hardware.active_bytes_gb.is_none() {
        hardware.active_bytes_gb = opts.active_bytes_gb.or(ctx.profile.bench.active_bytes_gb);
    }
    let prompt_set = Some(specbench::prompt_set(&prompt_set_id(&ctx.profile), &plan.prompts));
    let mut receipt = receipt(ctx, opts, created_utc, hardware, notes.clone(), prompt_set);
    receipt.workload = Some(workload);
    receipt.cells = cells;
    receipt.determinism = determinism;
    receipt.vision = vision;
    receipt.workloads = workloads;
    Ok(BenchRun { receipt, findings, notes, fail_fast_abort: None, ceiling_warmup_s })
}

fn now_utc() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

/// The profile's dataset, else the built-in prompts, filtered by `bench.floor_categories`.
pub(crate) fn prompts_for(profile: &TargetProfile) -> anyhow::Result<Vec<specbench::BenchPrompt>> {
    let all = match &profile.bench.dataset {
        Some(path) => specbench::load_dataset(&profile.resolve(path))?,
        None => specbench::builtin(),
    };
    specbench::filter_floor(all, profile.bench.floor_categories.as_deref()).map_err(|e| config_err(&e))
}

fn prompts(ctx: &Ctx) -> anyhow::Result<Vec<specbench::BenchPrompt>> {
    prompts_for(&ctx.profile)
}

/// The id a profile's prompt set is named by: the built-in id, else `bench.dataset_id`, else the dataset path.
pub(crate) fn prompt_set_id(profile: &TargetProfile) -> String {
    let cfg = &profile.bench;
    match (&cfg.dataset, &cfg.dataset_id) {
        (None, _) => specbench::BUILTIN_PROMPT_SET_ID.into(),
        (Some(path), None) => path.display().to_string(),
        (Some(_), Some(id)) => id.clone(),
    }
}

/// A receipt with no measurements yet: identity (model and window filled from the listener), hardware and notes.
fn receipt(
    ctx: &Ctx,
    opts: &BenchOptions,
    created_utc: String,
    hardware: Hardware,
    notes: Vec<String>,
    prompt_set: Option<PromptSet>,
) -> Receipt {
    receipt_for(ctx, &opts.recipe, opts.mode.as_str(), created_utc, hardware, notes, prompt_set)
}

fn receipt_for(
    ctx: &Ctx,
    recipe: &Recipe,
    mode: &str,
    created_utc: String,
    hardware: Hardware,
    notes: Vec<String>,
    prompt_set: Option<PromptSet>,
) -> Receipt {
    let mut recipe = recipe.clone();
    if recipe.model.is_empty() {
        recipe.model = ctx.client.model.clone();
    }
    if recipe.max_model_len.is_none() {
        recipe.max_model_len = cliff::window(ctx);
    }
    Receipt {
        schema: RECEIPT_SCHEMA.into(),
        tool: format!("{TOOL_NAME} {TOOL_VERSION}"),
        tool_build: Some(TOOL_BUILD.into()),
        created_utc,
        recipe,
        hardware,
        mode: mode.into(),
        gates: Vec::new(),
        cells: Vec::new(),
        determinism: None,
        notes,
        sweep: None,
        measure: None,
        kl: None,
        kl_reports: Vec::new(),
        kv_pool_tokens: None,
        vision: None,
        workload: None,
        prompt_set,
        workloads: Vec::new(),
        speculative: None,
    }
}

/// Default sampling for published recipe benchmarks (`qualify`, `quick`, `sweep`), matching realistic agent
/// serving instead of greedy `temperature: 0` (which inflates speculative-decoding acceptance and skips the
/// non-greedy sampler path). Profiles override via `bench.request`.
pub(crate) const DEFAULT_SAMPLE_TEMP: f64 = 1.0;
pub(crate) const DEFAULT_SAMPLE_TOP_P: f64 = 0.95;

/// Streamed, greedy request with the cliff extras (e.g. ignore_eos), then the bench extras (e.g. an effort), then
/// `bench.length_field` set to this request's own `max_tokens`. Used by `measure`, `determinism`, and `identity`.
pub(crate) fn bench_request(ctx: &Ctx, max_tokens: u64) -> Map<String, Value> {
    let mut r = cliff::request(ctx, max_tokens);
    r.extend(ctx.profile.bench.request.clone());
    if let Some(field) = &ctx.profile.bench.length_field {
        r.insert(field.clone(), json!(max_tokens));
    }
    r
}

/// Streamed request for recipe benchmarks (`qualify`, `quick`, `sweep`): defaults to sampled
/// (`temperature: 1.0, top_p: 0.95`) so floor, ceiling, and decode-at-depth reflect real agent sampling; profiles
/// override via `bench.request` (setting `temperature: 0` opts back into greedy without adding a default `top_p`).
pub(crate) fn qualify_request(ctx: &Ctx, max_tokens: u64) -> Map<String, Value> {
    let mut r = cliff::request(ctx, max_tokens);
    let explicit_temp =
        ctx.profile.cliff.request.contains_key("temperature") || ctx.profile.bench.request.contains_key("temperature");
    let explicit_top_p =
        ctx.profile.cliff.request.contains_key("top_p") || ctx.profile.bench.request.contains_key("top_p");
    if !explicit_temp {
        r.insert("temperature".into(), json!(DEFAULT_SAMPLE_TEMP));
    }
    r.extend(ctx.profile.bench.request.clone());
    if !explicit_top_p && !is_greedy(&r) {
        r.insert("top_p".into(), json!(DEFAULT_SAMPLE_TOP_P));
    }
    if let Some(field) = &ctx.profile.bench.length_field {
        r.insert(field.clone(), json!(max_tokens));
    }
    r
}

/// True when a request map explicitly asks for greedy (`temperature == 0`) decode.
pub(crate) fn is_greedy(req: &Map<String, Value>) -> bool {
    req.get("temperature").and_then(Value::as_f64) == Some(0.0)
}

/// What to do about answers shorter than asked, for bench requests.
pub(crate) const EARLY_STOP_FIX: &str = "Streams ended early: set cliff.request {\"ignore_eos\": true} (or the \
                                         engine's equivalent) for fixed-length decode; a server that ignores it may \
                                         honour bench.length_field (e.g. \"min_tokens\"), set to each request's \
                                         max_tokens.";

/// Bench requests wait up to the long-request timeout per read: a cold 64K prefill or a queue at the top level
/// is a measurement, not a hang.
pub(crate) fn patient(ctx: &Ctx) -> SendOpts {
    SendOpts { idle: Some(Duration::from_secs_f64(ctx.profile.cliff.long_timeout_s)), ..Default::default() }
}

const GPU_QUERY: &str = "--query-gpu=name,memory.total,power.limit";

fn is_loopback_url(base_url: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(base_url) else {
        return false;
    };
    let host = url.host_str().unwrap_or_default().trim_matches(['[', ']']).to_ascii_lowercase();
    host == "localhost" || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// GPUs from nvidia-smi when the profile enables it (through its command prefix); otherwise when targeting loopback
/// without a command prefix (zero-profile, `--quick`, or `--profile-only` on Mac/AMD), silently auto-detect local
/// NVIDIA, AMD ROCm (`amd-smi` / `rocm-smi`), or Apple Silicon (`sysctl`) hardware.
async fn hardware(ctx: &Ctx, _mode: Mode, declared: &[String], notes: &mut Vec<String>) -> Hardware {
    let mut hw = Hardware { gpus: Vec::new(), notes: declared.to_vec(), ..Default::default() };
    if ctx.profile.telemetry.nvidia_smi {
        let out = cliff::telemetry::command(ctx, &["nvidia-smi", GPU_QUERY, "--format=csv,noheader,nounits"]).await;
        match out.and_then(|o| parse_gpus(&o)) {
            Ok(gpus) => hw.gpus = gpus,
            Err(e) => notes.push(format!("hardware: no GPUs recorded ({e})")),
        }
        return hw;
    }
    let auto_detect = ctx.profile.telemetry.command_prefix.is_empty() && is_loopback_url(&ctx.client.base);
    if auto_detect {
        hw.gpus = detect_local_gpus(ctx).await;
    }
    hw
}

async fn detect_local_gpus(ctx: &Ctx) -> Vec<GpuInfo> {
    if let Ok(out) = cliff::telemetry::command(ctx, &["nvidia-smi", GPU_QUERY, "--format=csv,noheader,nounits"]).await
        && let Ok(gpus) = parse_gpus(&out)
        && !gpus.is_empty()
    {
        return gpus;
    }
    if let Ok(out) =
        cliff::telemetry::command(ctx, &["amd-smi", "static", "--asic", "--vram", "--limit", "--json"]).await
        && let Ok(gpus) = parse_amd_smi_json(&out)
        && !gpus.is_empty()
    {
        return gpus;
    }
    if let Ok(out) = cliff::telemetry::command(
        ctx,
        &["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--showmaxpower", "--csv"],
    )
    .await
        && let Ok(gpus) = parse_rocm_smi_csv(&out)
        && !gpus.is_empty()
    {
        return gpus;
    }
    if cfg!(target_os = "macos")
        && let Ok(brand) = cliff::telemetry::command(ctx, &["sysctl", "-n", "machdep.cpu.brand_string"]).await
        && let Ok(mem) = cliff::telemetry::command(ctx, &["sysctl", "-n", "hw.memsize"]).await
        && let Some(gpu) = parse_apple_silicon(&brand, &mem)
    {
        return vec![gpu];
    }
    Vec::new()
}

fn parse_gpus(csv: &str) -> Result<Vec<GpuInfo>, String> {
    csv.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            let &[name, vram, power] = &f[..] else {
                return Err(format!("unexpected nvidia-smi row ({} fields)", f.len()));
            };
            let vram = match cliff::telemetry::smi_value(vram) {
                Some(v) => v.parse::<f64>().map_err(|_| format!("unexpected nvidia-smi memory.total {vram:?}"))? as u64,
                None => 0,
            };
            Ok(GpuInfo { name: name.into(), vram_mib: vram, power_limit_w: power.parse().ok(), ..Default::default() })
        })
        .collect()
}

fn parse_amd_smi_json(raw: &str) -> Result<Vec<GpuInfo>, String> {
    let val: Value = serde_json::from_str(raw).map_err(|e| format!("invalid amd-smi JSON: {e}"))?;
    let list = val
        .as_array()
        .or_else(|| val.get("gpu_data").and_then(Value::as_array))
        .ok_or_else(|| "amd-smi JSON has no GPU array".to_string())?;
    let mut out = Vec::new();
    for item in list {
        let name = item
            .pointer("/asic/market_name")
            .or_else(|| item.pointer("/asic/name"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("AMD GPU");
        let vram_mib = amd_value_mib(item.pointer("/vram/size")).unwrap_or(0);
        let power_limit_w = amd_value_watts(item.pointer("/limit/max_power"));
        out.push(GpuInfo { name: name.into(), vram_mib, power_limit_w, ..Default::default() });
    }
    Ok(out)
}

fn amd_value_mib(v: Option<&Value>) -> Option<u64> {
    let v = v?;
    if let Some(n) = v.as_f64() {
        return Some(n.max(0.0).round() as u64);
    }
    let obj = v.as_object()?;
    let n = obj.get("value").and_then(|x| x.as_f64().or_else(|| x.as_str()?.parse().ok()))?;
    let unit = obj.get("unit").and_then(Value::as_str).unwrap_or("MB").trim().to_ascii_lowercase();
    let mib = match unit.as_str() {
        "b" | "bytes" => n / (1024.0 * 1024.0),
        "kb" | "kib" => n / 1024.0,
        "gb" | "gib" => n * 1024.0,
        _ => n,
    };
    Some(mib.max(0.0).round() as u64)
}

fn amd_value_watts(v: Option<&Value>) -> Option<f64> {
    let v = v?;
    if let Some(n) = v.as_f64() {
        return Some(n);
    }
    let obj = v.as_object()?;
    let n = obj.get("value").and_then(|x| x.as_f64().or_else(|| x.as_str()?.parse().ok()))?;
    let unit = obj.get("unit").and_then(Value::as_str).unwrap_or("W").trim().to_ascii_lowercase();
    let w = match unit.as_str() {
        "uw" => n / 1_000_000.0,
        "mw" => n / 1_000.0,
        _ => n,
    };
    (w.is_finite() && w > 0.0).then_some(w)
}

fn parse_rocm_smi_csv(csv: &str) -> Result<Vec<GpuInfo>, String> {
    let mut lines = csv.lines().map(str::trim).filter(|l| !l.is_empty());
    let header_line = lines.next().ok_or_else(|| "empty rocm-smi CSV".to_string())?;
    let headers: Vec<String> = header_line.split(',').map(|h| h.trim().to_ascii_lowercase()).collect();
    let col = |needles: &[&str]| headers.iter().position(|h| needles.iter().any(|n| h.contains(n)));
    let name_col = col(&["card series", "card model", "product name"]);
    let vram_col = col(&["vram total memory"]);
    let power_col = col(&["max graphics package power", "power cap", "max power"]);
    if name_col.is_none() && vram_col.is_none() {
        return Err("rocm-smi CSV missing expected product/VRAM columns".into());
    }
    let mut out = Vec::new();
    for line in lines {
        let f: Vec<&str> = line.split(',').map(str::trim).collect();
        if f.len() < 2 || !f[0].to_ascii_lowercase().starts_with("card") {
            continue;
        }
        let name = name_col
            .and_then(|i| f.get(i))
            .copied()
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("n/a"))
            .unwrap_or("AMD GPU");
        let vram_mib = vram_col
            .and_then(|i| f.get(i))
            .and_then(|s| s.parse::<f64>().ok())
            .map(|b| (b / (1024.0 * 1024.0)).round() as u64)
            .unwrap_or(0);
        let power_limit_w = power_col.and_then(|i| f.get(i)).and_then(|s| s.parse::<f64>().ok()).filter(|w| *w > 0.0);
        out.push(GpuInfo { name: name.into(), vram_mib, power_limit_w, ..Default::default() });
    }
    Ok(out)
}

fn parse_apple_silicon(brand_string: &str, memsize_bytes: &str) -> Option<GpuInfo> {
    let brand = brand_string.trim();
    if !brand.starts_with("Apple ") {
        return None;
    }
    let bytes: u64 = memsize_bytes.trim().parse().ok()?;
    let vram_mib = bytes / (1024 * 1024);
    (vram_mib > 0).then(|| GpuInfo {
        name: format!("{brand} (unified)"),
        vram_mib,
        power_limit_w: None,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_parse_and_screen_points_at_measure() {
        assert_eq!("qualify".parse::<Mode>(), Ok(Mode::Qualify));
        assert_eq!("quick".parse::<Mode>(), Ok(Mode::Quick));
        assert_eq!("sweep".parse::<Mode>(), Ok(Mode::Sweep));
        assert!("screen".parse::<Mode>().unwrap_err().contains("sonde-llm measure"));
        assert!("fast".parse::<Mode>().is_err());
    }

    #[test]
    fn quick_defaults_keep_run_compact_and_respect_ramp_override() {
        let mut p = TargetProfile::default();
        apply_quick_defaults(&mut p, false);
        assert_eq!(p.bench.concurrency, vec![1, 4]);
        assert_eq!(p.bench.floor_requests_c1, 4);
        assert_eq!(p.bench.floor_requests, 8);
        assert_eq!(p.bench.prefill_ramp, Some(vec![4096, 8192, 16_384, 32_768]));

        let mut p2 = TargetProfile::default();
        p2.bench.prefill_ramp = Some(vec![8192]);
        apply_quick_defaults(&mut p2, true);
        assert_eq!(p2.bench.prefill_ramp, Some(vec![8192]));
    }

    #[test]
    fn amd_rocm_and_apple_silicon_hardware_parsers() {
        let amd_json = r#"{"gpu_data":[{"gpu":0,"asic":{"market_name":"AMD Radeon RX 7900 XTX"},"vram":{"size":{"value":24560,"unit":"MB"}},"limit":{"max_power":{"value":355,"unit":"W"}}}]}"#;
        let amd = parse_amd_smi_json(amd_json).unwrap();
        assert_eq!(amd.len(), 1);
        assert_eq!(amd[0].name, "AMD Radeon RX 7900 XTX");
        assert_eq!((amd[0].vram_mib, amd[0].power_limit_w), (24560, Some(355.0)));

        let rocm_csv = "device,Card series,VRAM Total Memory (B),Max Graphics Package Power (W)\ncard0,AMD Radeon RX 6900 XT,17163091968,289.0\n";
        let rocm = parse_rocm_smi_csv(rocm_csv).unwrap();
        assert_eq!(rocm.len(), 1);
        assert_eq!(rocm[0].name, "AMD Radeon RX 6900 XT");
        assert_eq!((rocm[0].vram_mib, rocm[0].power_limit_w), (16368, Some(289.0)));

        let mac = parse_apple_silicon("Apple M5 Max\n", "137438953472\n").unwrap();
        assert_eq!(mac.name, "Apple M5 Max (unified)");
        assert_eq!((mac.vram_mib, mac.power_limit_w), (131072, None));
        assert!(parse_apple_silicon("Intel(R) Core(TM) i9", "68719476736").is_none());

        assert!(is_loopback_url("http://127.0.0.1:8000/v1"));
        assert!(is_loopback_url("http://localhost:11434/v1"));
        assert!(!is_loopback_url("http://10.0.0.5:8000/v1"));
    }

    #[test]
    fn gpu_rows() {
        let g = parse_gpus("Example GPU 32GB, 32607, 575.00\nExample GPU 32GB, 32607, [N/A]\n").unwrap();
        assert_eq!(g.len(), 2);
        assert_eq!((g[0].vram_mib, g[0].power_limit_w), (32607, Some(575.0)));
        assert_eq!(g[1].power_limit_w, None);
        assert!(parse_gpus("only, two\n").is_err());
    }

    #[test]
    fn parse_prefill_ramp_handles_suffixes_and_legacy() {
        assert_eq!(parse_prefill_ramp("32k,64K,128k,262144").unwrap(), vec![32768, 65536, 131072, 262144]);
        assert_eq!(parse_prefill_ramp("1m").unwrap(), vec![1_048_576]);
        assert_eq!(parse_prefill_ramp("").unwrap(), Vec::<u64>::new());
        assert_eq!(parse_prefill_ramp("legacy").unwrap(), Vec::<u64>::new());
        assert!(parse_prefill_ramp("0").is_err());
        assert!(parse_prefill_ramp("abc").is_err());
    }

    #[test]
    fn resolve_screen_levels_defaults_and_overrides() {
        let mut profile = TargetProfile::default();
        profile.bench.concurrency = vec![1, 4, 8, 16];
        assert_eq!(resolve_screen_levels(&profile, None).unwrap(), vec![4, 8, 16]);
        assert_eq!(resolve_screen_levels(&profile, Some("floor@c8, floor@c4")).unwrap(), vec![8, 4]);
        assert!(resolve_screen_levels(&profile, Some("floor@c99")).is_err());

        profile.bench.concurrency = vec![1];
        assert!(resolve_screen_levels(&profile, None).is_err());
        assert_eq!(resolve_screen_levels(&profile, Some("floor@c1")).unwrap(), vec![1]);
    }

    #[test]
    fn evaluate_screen_cell_checks_deltas_and_errors() {
        let base = receipt::Cell {
            id: "floor@c4".into(),
            kind: receipt::CellKind::Floor,
            concurrency: 4,
            requests: 12,
            errors: 0,
            wall_s: 2.0,
            max_tokens: Some(64),
            gen_tokens_p50: Some(64.0),
            early_stops: 0,
            prompt_tokens_p50: Some(200.0),
            target_tokens: None,
            long_prompt_tokens: None,
            long_decode_tok_s_p50: None,
            cached_tokens_p50: None,
            decode_tok_s_p50: Some(30.0),
            decode_tok_s_p10: Some(28.0),
            thinking_decode_tok_s_p50: None,
            thinking_decode_tok_s_p10: None,
            decode_aggregate_tok_s: Some(120.0),
            burst_tok_s: Some(100.0),
            ttft_s_p50: Some(0.1),
            ttft_s_p99: Some(0.2),
            ttfa_s_p50: None,
            ttfa_samples: 0,
            thinking_truncated: 0,
            decode_tok_s_samples: Vec::new(),
            step_ms_p50: Some(33.0),
            tokens_per_step: Some(1.0),
            prefill_tok_s: None,
            pressure: None,
        };

        let mut cand = base.clone();
        cand.decode_aggregate_tok_s = Some(118.0); // -1.67% >= -2.0%
        cand.decode_tok_s_p50 = Some(29.5); // -1.67% >= -2.0%
        assert!(evaluate_screen_cell(&cand, &base, -2.0).passed);

        let mut regressed = base.clone();
        regressed.decode_aggregate_tok_s = Some(115.8); // -3.5% < -2.0%
        let r = evaluate_screen_cell(&regressed, &base, -2.0);
        assert!(!r.passed);
        assert!(r.reason.as_deref().unwrap().contains("decode_aggregate_tok_s"));

        let mut errored = base.clone();
        errored.errors = 1;
        let r = evaluate_screen_cell(&errored, &base, -2.0);
        assert!(!r.passed);
        assert!(r.reason.as_deref().unwrap().contains("errors=1 > 0"));
    }

    #[test]
    fn resolve_and_evaluate_prefill_and_sampled_screen_targets() {
        let mut profile = TargetProfile::default();
        profile.bench.concurrency = vec![1, 4, 8, 16];
        profile.bench.sampled_concurrency = vec![1, 16];
        profile.context_window = Some(524_288);
        let targets = resolve_screen_targets(
            &profile,
            None,
            Some("floor@c4,floor-deep@c1,floor-deep@c8,prefill@64k,sampled@c16"),
        )
        .unwrap();
        assert_eq!(
            targets,
            vec![
                ScreenTarget::Floor(4),
                ScreenTarget::FloorDeep(1),
                ScreenTarget::FloorDeep(8),
                ScreenTarget::Prefill { id: "prefill@64k".into(), target_tokens: 65_536 },
                ScreenTarget::Sampled(16),
            ]
        );
        profile.bench.floor_deep_tokens = 0;
        assert!(resolve_screen_targets(&profile, None, Some("floor-deep@c1")).is_err());

        let base_pf = receipt::Cell {
            id: "prefill@64k".into(),
            kind: receipt::CellKind::Prefill,
            concurrency: 1,
            requests: 1,
            errors: 0,
            wall_s: 10.0,
            max_tokens: Some(1),
            gen_tokens_p50: Some(1.0),
            early_stops: 0,
            prompt_tokens_p50: Some(65_536.0),
            target_tokens: Some(65_536),
            long_prompt_tokens: None,
            long_decode_tok_s_p50: None,
            cached_tokens_p50: Some(0.0),
            decode_tok_s_p50: None,
            decode_tok_s_p10: None,
            thinking_decode_tok_s_p50: None,
            thinking_decode_tok_s_p10: None,
            decode_aggregate_tok_s: None,
            burst_tok_s: None,
            ttft_s_p50: Some(10.0),
            ttft_s_p99: Some(10.0),
            ttfa_s_p50: None,
            ttfa_samples: 0,
            thinking_truncated: 0,
            decode_tok_s_samples: Vec::new(),
            step_ms_p50: None,
            tokens_per_step: None,
            prefill_tok_s: Some(6400.0),
            pressure: None,
        };
        let mut faster = base_pf.clone();
        faster.prefill_tok_s = Some(7200.0);
        let r_ok = evaluate_screen_cell(&faster, &base_pf, -2.0);
        assert!(r_ok.passed);
        assert!(r_ok.prefill_delta_pct.unwrap() > 10.0);

        let mut slower = base_pf.clone();
        slower.prefill_tok_s = Some(6000.0); // -6.25%
        let r_bad = evaluate_screen_cell(&slower, &base_pf, -2.0);
        assert!(!r_bad.passed);
        assert!(r_bad.reason.as_deref().unwrap().contains("prefill_tok_s"));
    }

    #[test]
    fn default_screen_targets_include_lowest_32k_prefill_rung_from_baseline() {
        let mut profile = TargetProfile::default();
        profile.bench.concurrency = vec![1, 4, 8];
        profile.context_window = Some(262_144);
        profile.bench.prefill_ramp = Some(vec![4096, 16_384, 32_768, 65_536, 131_072]);

        let pf_cell = |id: &str, toks: u64, rate: f64| receipt::Cell {
            id: id.into(),
            kind: receipt::CellKind::Prefill,
            concurrency: 1,
            requests: 1,
            errors: 0,
            wall_s: 5.0,
            max_tokens: Some(128),
            gen_tokens_p50: Some(128.0),
            early_stops: 0,
            prompt_tokens_p50: Some(toks as f64),
            target_tokens: Some(toks),
            long_prompt_tokens: None,
            long_decode_tok_s_p50: None,
            cached_tokens_p50: Some(0.0),
            decode_tok_s_p50: None,
            decode_tok_s_p10: None,
            thinking_decode_tok_s_p50: None,
            thinking_decode_tok_s_p10: None,
            decode_aggregate_tok_s: None,
            burst_tok_s: None,
            ttft_s_p50: Some(4.0),
            ttft_s_p99: Some(4.0),
            ttfa_s_p50: None,
            ttfa_samples: 0,
            thinking_truncated: 0,
            decode_tok_s_samples: Vec::new(),
            step_ms_p50: None,
            tokens_per_step: None,
            prefill_tok_s: Some(rate),
            pressure: None,
        };

        let mut base = Receipt {
            schema: RECEIPT_SCHEMA.into(),
            tool: "sonde-llm".into(),
            tool_build: None,
            created_utc: "2026-01-01T00:00:00Z".into(),
            recipe: Recipe::default(),
            hardware: Hardware::default(),
            mode: "qualify".into(),
            gates: Vec::new(),
            cells: vec![
                pf_cell("prefill@16k", 16_384, 7000.0),
                pf_cell("prefill@32k", 32_768, 8200.0),
                pf_cell("prefill@64k", 65_536, 8100.0),
            ],
            determinism: None,
            notes: Vec::new(),
            sweep: None,
            measure: None,
            kl: None,
            kl_reports: Vec::new(),
            kv_pool_tokens: None,
            vision: None,
            workload: None,
            prompt_set: None,
            workloads: Vec::new(),
            speculative: None,
        };
        let targets = resolve_screen_targets(&profile, Some(&base), None).unwrap();
        assert_eq!(
            targets,
            vec![
                ScreenTarget::Floor(4),
                ScreenTarget::Floor(8),
                ScreenTarget::Prefill { id: "prefill@32k".into(), target_tokens: 32_768 },
            ]
        );

        // When baseline only has < 32k rungs, no prefill rung is added by default.
        base.cells.retain(|c| c.id == "prefill@16k");
        let small_targets = resolve_screen_targets(&profile, Some(&base), None).unwrap();
        assert_eq!(small_targets, vec![ScreenTarget::Floor(4), ScreenTarget::Floor(8)]);

        // When profile disables the prefill ramp ([]), no prefill rung is added.
        base.cells.push(pf_cell("prefill@64k", 65_536, 8100.0));
        profile.bench.prefill_ramp = Some(Vec::new());
        let no_ramp = resolve_screen_targets(&profile, Some(&base), None).unwrap();
        assert_eq!(no_ramp, vec![ScreenTarget::Floor(4), ScreenTarget::Floor(8)]);
    }
}
