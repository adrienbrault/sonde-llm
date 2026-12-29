//! `sonde-llm measure`: one block of a comparison. Every shape of `bench.shapes` prefills all of its prompt sets, runs
//! one short untimed warm-up pass, then its timed steady passes ([`super::pass`]). Every prompt is a function of
//! (seed, block, shape, pass, stream), so two arms measured with the same seed and block send byte-identical prompts,
//! and blocks with other indexes share no prefix a cache could serve. `--inboot-pairs` can reuse one prefix across
//! pairs (`--reuse-prefix`, the default) while the block index on disk still advances, so a verdict can pair them.
//! GPU state is read once before and once after
//! the block, never during a pass; engine counters are read just around each timed pass to check that frames are
//! steps.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use regex::NoExpand;
use serde::Serialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::pass::{self, BUNCHED_SHARE, DOUBLE_SHARE, Sent, round6};
use super::receipt::{
    Block, Boot, ChangeClass, Comparability, ContentionSummary, CounterCheck, FLAG_BUNCHED, FLAG_COUNTERS, FLAG_MERGED,
    FLAG_SHORT_OVERLAP, FLAG_SKIPPED, GpuInfo, GpuState, Hardware, MeasuredShape, PassRecord, PassStats, PrefixCheck,
    ProfileSummary, Receipt, Recipe, ShapeSummary, VoidKind, pooled_double_share, valid_variant,
};
use super::runner;
use super::score::sha256_bytes;
use super::specbench::{self, BenchPrompt, PREFIX_LEAD, Strata};
use super::{bench_request, code_ctx, now_utc, prompt_set_id, prompts, receipt_for};
use crate::check::Ctx;
use crate::cliff::{self, telemetry};
use crate::http::{error_category, round3};
use crate::schema::{ContentKind, GUARD_MARGIN, ShapeConfig, ShapeKind, TOOL_BUILD, TargetProfile, config_err};
use crate::stats::{cv, mean, median};
use crate::workload::{code_text, filler};

/// Warm-up passes prefill and warm the engine at the shape's batch size; their decode is not measured.
pub(super) const WARMUP_TOKENS: u64 = 128;
/// Under this share of a stream's decode steps inside its pass's steady window (every stream decoding), the first
/// streams ended soon after the last one started, and the window measured little of the shape's load.
pub(super) const STEADY_MIN_SHARE: f64 = 0.5;
/// The largest prefix-cache page met (ExLlamaV3 keeps 256-token pages, vLLM 16-token blocks): a warmed prompt reports
/// up to one page short of fully cached, so only more than a page uncached is an eviction.
pub(crate) const CACHE_PAGE_TOKENS: u64 = 256;
/// The words of the eviction note that `verdict` reads in a block measured before `prefix` was recorded: keep them.
pub(crate) const EVICTION_NOTE: &str = "their prompts were evicted after the prefill";
/// A fixed calibration text: two arms on one tokenizer size their prompts identically.
pub(super) const SIZING_SEED: &str = "sonde-llm-measure-sizing";
pub(super) const GPU_STATE_QUERY: &str = "--query-gpu=index,name,memory.total,power.limit,power.draw,temperature.gpu,clocks.sm,\
                               clocks.mem,clocks_throttle_reasons.active";
/// Card identity and PCIe link, asked apart from `GPU_STATE_QUERY`: nvidia-smi refuses a whole query over one field
/// it does not know, and these fields vary by driver. The index joins its rows to the state query's.
pub(super) const GPU_LINK_QUERY: &str =
    "--query-gpu=index,uuid,pci.bus_id,driver_version,pstate,pcie.link.gen.current,pcie.link.width.current";
pub(super) const SMI_CSV: &str = "--format=csv,noheader,nounits";
/// The longest wait for `/v1/models` after a failed request.
pub(super) const ALIVE_S: f64 = 10.0;

#[derive(Debug, Clone, Default)]
pub struct MeasureOptions {
    pub seed: String,
    pub block: u32,
    pub arm: String,
    pub class: ChangeClass,
    /// Recipe identity; an empty model and an unknown window are filled from the listener.
    pub recipe: Recipe,
    pub hardware_notes: Vec<String>,
    /// The boot's identity when the caller knows it; else the server's process start time, when exported.
    pub boot_id: Option<String>,
    /// Write the block here as `<arm>-b<N>.json`, against the blocks already in it (see [`precheck`]).
    pub run_dir: Option<PathBuf>,
    /// The run id recorded in the block; default the run directory's name.
    pub run: Option<String>,
    /// Replace an existing block file in the run directory (it is not compared with itself).
    pub force: bool,
    /// Receives each failed request as it fails: private, since its `reply` is the server's.
    pub failures: Option<tokio::sync::mpsc::UnboundedSender<Value>>,
    /// Mark this block as captured in an interleaved in-boot A/B run.
    pub inboot: bool,
    /// Scrape Prometheus `/metrics` before and after the block and record delta telemetry.
    pub telemetry: bool,
    /// Explicit Prometheus `/metrics` URL (implies `telemetry: true`); default `<server root>/metrics`.
    pub metrics_url: Option<String>,
    /// Optional white-box profile hook invoked before/after each shape (`SONDE_PHASE=before|after`, `SONDE_SHAPE`,
    /// `SONDE_ARM`, `SONDE_BLOCK`, `SONDE_OUT_DIR`); reads `$SONDE_OUT_DIR/profile-summary.json` if written.
    pub profile_hook: Option<String>,
    /// Optional command run via `sh -c` before each shape (`SONDE_PHASE=pre`). Non-zero exit fails the run.
    pub pre_shape_cmd: Option<String>,
    /// Optional command run via `sh -c` after each shape (`SONDE_PHASE=post`, even on shape request errors).
    pub post_shape_cmd: Option<String>,
    /// Block index mixed into the prompt prefix. `None` uses [`Self::block`]. In-boot prefix reuse sets this to the
    /// first pair's index so later pairs keep that prefix while their receipts keep distinct block numbers.
    pub prefix_block: Option<u32>,
    /// Warn when a concurrent shape's steady overlap is shorter than this many seconds. `0` disables the warning.
    /// The CLI default is 5; [`Default`] is 0 so existing library callers stay quiet.
    pub min_overlap_s: f64,
    /// Rewrite this JSON file after each shape of a single block.
    pub status_file: Option<PathBuf>,
    /// Optional target relative standard error (e.g. `0.005` = 0.5%) for adaptive pass stopping: stops remaining
    /// redundant passes on a clean shape once at least 2 passes meet `RSE(step_ms) <= target_rse`.
    pub target_rse: Option<f64>,
}

/// How an interleaved in-boot A/B run flips between the base (OFF) and candidate (ON) arm on one running server.
#[derive(Debug, Clone, Default)]
pub enum InbootToggle {
    /// No external toggle (e.g. an in-boot A/A sanity check).
    #[default]
    None,
    /// Write `off_val` (base) or `on_val` (candidate) to `path` before each block.
    File { path: PathBuf, off_val: String, on_val: String },
    /// Run `sh -c cmd` with `SONDE_ARM`, `SONDE_VAL` and `SONDE_BLOCK` in the environment before each block.
    Cmd { cmd: String, off_val: String, on_val: String },
}

/// Options for interleaved in-boot A/B capture (`measure --inboot-pairs N`).
#[derive(Debug, Clone)]
pub struct InbootOptions {
    pub seed: String,
    pub start_block: u32,
    pub pairs: usize,
    pub base_arm: String,
    pub candidate_arm: String,
    pub class: ChangeClass,
    pub recipe: Recipe,
    pub hardware_notes: Vec<String>,
    pub boot_id: Option<String>,
    pub run_dir: PathBuf,
    pub run: Option<String>,
    pub force: bool,
    pub toggle: InbootToggle,
    pub telemetry: bool,
    pub metrics_url: Option<String>,
    pub profile_hook: Option<String>,
    pub pre_shape_cmd: Option<String>,
    pub post_shape_cmd: Option<String>,
    /// Reuse the first pair's prompt prefix for every later pair (the KV prefix stays warm across OFF/ON toggles).
    pub reuse_prefix: bool,
    /// Candidate arms beyond the single `--candidate-arm`, each `(label, toggle value)`. Empty: just `candidate_arm`.
    pub matrix: Vec<(String, String)>,
    /// Base arm's toggle value when [`Self::matrix`] is set. `None` uses the toggle's off value.
    pub toggle_base: Option<String>,
    /// Passed through to each block. `0` disables the short-overlap warning.
    pub min_overlap_s: f64,
    /// Rewrite this JSON file after each pair.
    pub status_file: Option<PathBuf>,
    /// `phase` written to [`Self::status_file`] (`inboot` or `screen`).
    pub status_phase: String,
    /// Optional target relative standard error for adaptive pass stopping on clean shapes.
    pub target_rse: Option<f64>,
}

/// Every output frame of one timed request, in seconds from its pass's submission (`--raw-out`, one JSON line each).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RawStream {
    pub shape: String,
    pub pass: usize,
    pub stream: usize,
    pub pass_started_unix_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub submit_s: Option<f64>,
    pub frames_s: Vec<f64>,
    /// Cumulative usage.completion_tokens per frame, when the server sent usage on every frame.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub step_tokens: Vec<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gen_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

pub struct MeasureRun {
    pub receipt: Receipt,
    pub raw: Vec<RawStream>,
}

impl MeasureRun {
    pub fn block(&self) -> &Block {
        self.receipt.measure.as_ref().expect("a measure run always holds its block")
    }
}

/// What [`precheck`] decided: the run id to record, and the unknowns that leave equality unproven (they go in the
/// receipt's notes).
#[derive(Debug)]
pub struct Precheck {
    pub run: Option<String>,
    pub notes: Vec<String>,
}

/// Refuse a `--run-dir` block before any request when the blocks already in the directory could not be compared with
/// it: a different tool build, seed, class, shapes, skip steps, verdict rule, prompt set, or request extras within the
/// same arm. Everything here comes from the profile and arguments, so the refusal costs no GPU time. Also refuses an
/// existing block file without `--force`.
pub fn precheck(profile: &TargetProfile, opts: &MeasureOptions) -> anyhow::Result<Precheck> {
    let kept = super::prompts_for(profile)?;
    precheck_kept(&kept, profile, opts)
}

pub(super) fn precheck_kept(
    kept: &[BenchPrompt],
    profile: &TargetProfile,
    opts: &MeasureOptions,
) -> anyhow::Result<Precheck> {
    let cfg = &profile.bench;
    let Some(dir) = &opts.run_dir else {
        if let Some(run) = &opts.run {
            valid_run_id(run)?;
        }
        return Ok(Precheck { run: opts.run.clone(), notes: Vec::new() });
    };
    if !valid_variant(&opts.arm) {
        return Err(config_err(format!(
            "--arm {:?} must be letters, digits, `.`, `_`, `+` or `-` with --run-dir (it names the file)",
            opts.arm
        )));
    }
    let run = match &opts.run {
        Some(run) => {
            valid_run_id(run)?;
            run.clone()
        }
        None => dir_run_id(dir)?,
    };
    let target = block_path(dir, &opts.arm, opts.block);
    if target.exists() && !opts.force {
        return Err(config_err(format!("{}: exists; pass --force to overwrite it", target.display())));
    }
    let mut notes = Vec::new();
    if build_unproven(TOOL_BUILD) {
        notes.push(format!(
            "tool build {TOOL_BUILD:?} is not a committed revision, so equal builds across blocks prove no more than \
             the string says"
        ));
    }
    let (shapes_sha256, request_sha256, verdict_sha256) = key_hashes(profile);
    let prompt_set = specbench::prompt_set(&super::prompt_set_id(profile), kept);
    let mut unknown_build = Vec::new();
    let mut unknown_prompt = Vec::new();
    for path in existing_blocks(dir)? {
        if path == target {
            continue;
        }
        let (receipt, block) = read_block(&path)?;
        let differ = |what: &str, old: &dyn std::fmt::Debug, new: &dyn std::fmt::Debug| {
            config_err(format!(
                "{}: {what} differs: {old:?} there, {new:?} here (one comparison's blocks must share it)",
                path.display()
            ))
        };
        match &receipt.tool_build {
            Some(build) if build == TOOL_BUILD => {}
            Some(build) => return Err(differ("tool_build", build, &TOOL_BUILD)),
            None => unknown_build.push(path.display().to_string()),
        }
        if let Some(old) = &block.run
            && old != &run
        {
            return Err(differ("run", old, &run));
        }
        if block.seed != opts.seed {
            return Err(differ("seed", &block.seed, &opts.seed));
        }
        if block.class != opts.class {
            return Err(differ("class", &block.class.as_str(), &opts.class.as_str()));
        }
        if block.skip_steps != cfg.skip_steps {
            return Err(differ("skip_steps", &block.skip_steps, &cfg.skip_steps));
        }
        if block.key.shapes_sha256 != shapes_sha256 {
            return Err(differ("shapes_sha256", &block.key.shapes_sha256, &shapes_sha256));
        }
        if block.key.verdict_sha256 != verdict_sha256 {
            return Err(differ("verdict_sha256", &block.key.verdict_sha256, &verdict_sha256));
        }
        if block.arm == opts.arm && block.key.request_sha256 != request_sha256 {
            return Err(differ("request_sha256", &block.key.request_sha256, &request_sha256));
        }
        // Blocks written before `prompt_set` existed still carry the same digest under their workload.
        let old_digest = match &receipt.prompt_set {
            Some(set) => Some(set.sha256.as_str()),
            None => receipt.workload.as_ref().and_then(|w| w.get("prompts.sha256")).and_then(Value::as_str),
        };
        match old_digest {
            Some(sha) if sha == prompt_set.sha256 => {}
            Some(sha) => return Err(differ("the prompt-set digest", &sha, &prompt_set.sha256)),
            None => unknown_prompt.push(path.display().to_string()),
        }
    }
    if !unknown_build.is_empty() {
        notes.push(format!(
            "the tool build is unknown in {} (written by a build that recorded none), so equality with this build is \
             not proven",
            unknown_build.join(", ")
        ));
    }
    if !unknown_prompt.is_empty() {
        notes.push(format!(
            "the prompt set is unknown in {} (neither the receipt's prompt_set nor its workload records one), so \
             equality is not proven",
            unknown_prompt.join(", ")
        ));
    }
    Ok(Precheck { run: Some(run), notes })
}

/// `DIR/<arm>-b<N>.json`.
pub fn block_path(dir: &Path, arm: &str, block: u32) -> PathBuf {
    dir.join(format!("{arm}-b{block}.json"))
}

pub(super) fn valid_run_id(run: &str) -> anyhow::Result<()> {
    if valid_variant(run) {
        return Ok(());
    }
    Err(config_err(format!("run id {run:?} must be letters, digits, `.`, `_`, `+` or `-`")))
}

/// The directory's own name as the run id; it must be a variant, else the caller names one.
pub(super) fn dir_run_id(dir: &Path) -> anyhow::Result<String> {
    dir.file_name()
        .and_then(std::ffi::OsStr::to_str)
        .filter(|name| valid_variant(name))
        .map(str::to_string)
        .ok_or_else(|| config_err(format!("--run-dir {} has no name usable as a run id: pass --run", dir.display())))
}

/// A build string that is a committed revision proves equality; a dirty or unknown one only repeats itself.
pub(crate) fn build_unproven(build: &str) -> bool {
    build.ends_with("-dirty") || build.eq_ignore_ascii_case("unknown") || build.trim().is_empty()
}

/// Every block file already in the run directory (top-level `*.json`), sorted; a missing directory holds none. Each
/// must be named `<arm>-b<N>.json`, the name `verdict --run-dir` reads, so a stray copy or report there is refused
/// before any load instead of after the slot.
pub(super) fn existing_blocks(dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(config_err(format!("--run-dir {}: {e}", dir.display()))),
    };
    let mut out = Vec::new();
    for entry in entries {
        let path = entry.map_err(|e| config_err(format!("--run-dir {}: {e}", dir.display())))?.path();
        if !(path.is_file() && path.extension().is_some_and(|x| x == "json")) {
            continue;
        }
        let name = path.file_name().and_then(std::ffi::OsStr::to_str).unwrap_or_default();
        let block_name = name.strip_suffix(".json").and_then(|stem| stem.rsplit_once("-b"));
        let named = block_name
            .is_some_and(|(arm, block)| valid_variant(arm) && !arm.is_empty() && block.parse::<u32>().is_ok());
        if !named {
            return Err(config_err(format!(
                "{}: not a run block named <arm>-b<N>.json: move it out of the run directory",
                path.display()
            )));
        }
        out.push(path);
    }
    out.sort();
    Ok(out)
}

/// A run directory's block: readable, valid, and a measure block. Anything else there is refused, never skipped.
pub(super) fn read_block(path: &Path) -> anyhow::Result<(Receipt, Block)> {
    let text = std::fs::read_to_string(path).map_err(|e| config_err(format!("{}: {e}", path.display())))?;
    let receipt: Receipt = serde_json::from_str(&text).map_err(|e| config_err(format!("{}: {e}", path.display())))?;
    receipt.validate().map_err(|e| config_err(format!("{}: {e}", path.display())))?;
    let block = receipt.measure.clone().ok_or_else(|| {
        config_err(format!(
            "{}: a {} receipt, not a measure block: remove it from the run directory",
            path.display(),
            receipt.mode
        ))
    })?;
    Ok((receipt, block))
}

/// The three profile hashes a block records: shapes (with the window settings), shared request extras, and the rule.
pub(crate) fn key_hashes(profile: &TargetProfile) -> (String, String, String) {
    let cfg = &profile.bench;
    (
        sha256_json(&json!({
            "shapes": cfg.shapes, "skip_steps": cfg.skip_steps, "continuous_usage": cfg.continuous_usage
        })),
        sha256_json(&json!({
            "cliff": profile.cliff.request, "bench": cfg.request, "length_field": cfg.length_field
        })),
        sha256_json(&cfg.verdict),
    )
}

/// One block. A shape that could not be measured carries its reason and no number; the block still completes.
pub async fn run(ctx: &Ctx, opts: &MeasureOptions) -> anyhow::Result<MeasureRun> {
    let cfg = &ctx.profile.bench;
    if cfg.shapes.is_empty() {
        return Err(config_err("bench.shapes lists no shape: measure needs at least one"));
    }
    if opts.arm.trim().is_empty() || opts.seed.trim().is_empty() {
        return Err(config_err("measure needs a non-empty --seed and --arm"));
    }
    let dataset = prompts(ctx)?;
    // Library callers reach this after discovery; the CLI refuses a run directory before it contacts the server.
    let pre = precheck_kept(&dataset, &ctx.profile, opts)?;
    let sizing = Sizing::new(ctx, &cfg.shapes).await;
    let progress = super::status::Progress::new(opts.status_file.clone(), "measure");
    run_with(ctx, opts, &dataset, pre, &sizing, None, &progress).await
}

async fn run_with(
    ctx: &Ctx,
    opts: &MeasureOptions,
    dataset: &[BenchPrompt],
    pre: Precheck,
    sizing: &Sizing,
    boot_override: Option<Boot>,
    progress: &super::status::Progress,
) -> anyhow::Result<MeasureRun> {
    let cfg = &ctx.profile.bench;
    let created_utc = now_utc();
    let mut notes = cfg.verdict.never_flat();
    notes.extend(pre.notes);
    if let Some(prefix) = opts.prefix_block {
        notes.push(format!(
            "prompt prefix reused from block {prefix} (this block's index stays {} so pairs still line up)",
            opts.block
        ));
    }
    let want_telemetry = opts.telemetry || opts.metrics_url.is_some();
    let telemetry_url = opts.metrics_url.clone().unwrap_or_else(|| telemetry::metrics_url(ctx));
    let same_url = opts.metrics_url.is_none() || telemetry_url == telemetry::metrics_url(ctx);
    let first = telemetry::scrape(ctx).await;
    let telem_before = if want_telemetry {
        if same_url { Some(first.clone()) } else { Some(telemetry::scrape_url(ctx, &telemetry_url).await) }
    } else {
        None
    };
    let counts = first.as_ref().ok().map(telemetry::EngineCounts::of);
    let counters_on = counts.is_some_and(|c| c.generated.is_some() || c.outputs.is_some());
    if !counters_on {
        notes.push(match &first {
            Ok(_) => "no engine token or output counters exported: frames checked against steps by timing only".into(),
            Err(e) => format!("no Prometheus counters ({e}): frames checked against steps by timing only"),
        });
    }
    let boot = match (boot_override, &opts.boot_id, &first) {
        (Some(b), _, _) => Some(b),
        (None, Some(id), _) => Some(Boot { id: id.clone(), source: "argument".into() }),
        (None, None, Ok(s)) => {
            telemetry::process_start(s).map(|t| Boot { id: t.to_string(), source: "process_start_time_seconds".into() })
        }
        (None, None, Err(_)) => None,
    };
    let gpus_before = gpu_state(ctx, "before", &mut notes).await;
    let started_unix_s = pass::unix_now();
    let mut shapes = Vec::new();
    let mut raw = Vec::new();
    let ids = pass::RequestIds::new();
    for shape in &cfg.shapes {
        let job = Job { opts, dataset, shape, counters_on, ids: &ids };
        if let Some(cmd) = &opts.pre_shape_cmd {
            run_shape_hook(cmd, "pre", shape, &opts.arm, opts.block).await?;
        }
        let hook_dir = if opts.profile_hook.is_some() { tempfile::tempdir().ok() } else { None };
        if let (Some(cmd), Some(dir)) = (&opts.profile_hook, &hook_dir)
            && let Err(e) = run_profile_hook(cmd, "before", &shape.id, &opts.arm, opts.block, dir.path()).await
        {
            notes.push(format!("{}: profile-hook (before) failed: {e}", shape.id));
        }
        let mut measured = measure_shape(ctx, &job, sizing.units(shape), &mut raw, &mut notes).await;
        let windows: Vec<f64> = measured.passes.iter().filter_map(|p| p.stats.as_ref().map(|s| s.window_s)).collect();
        if let Some(why) = short_overlap_note(&shape.id, shape.concurrency, &windows, opts.min_overlap_s) {
            eprintln!("warning: {why}");
            notes.push(why);
            if !measured.flags.iter().any(|f| f == FLAG_SHORT_OVERLAP) {
                measured.flags.push(FLAG_SHORT_OVERLAP.into());
            }
        }
        if let (Some(cmd), Some(dir)) = (&opts.profile_hook, &hook_dir) {
            if let Err(e) = run_profile_hook(cmd, "after", &shape.id, &opts.arm, opts.block, dir.path()).await {
                notes.push(format!("{}: profile-hook (after) failed: {e}", shape.id));
            }
            let summary_path = dir.path().join("profile-summary.json");
            if summary_path.is_file() {
                match std::fs::read_to_string(&summary_path)
                    .map_err(|e| e.to_string())
                    .and_then(|s| serde_json::from_str::<ProfileSummary>(&s).map_err(|e| e.to_string()))
                {
                    Ok(ps) => measured.profile = Some(ps),
                    Err(e) => notes.push(format!("{}: invalid profile-summary.json: {e}", shape.id)),
                }
            }
        }
        if let Some(cmd) = &opts.post_shape_cmd {
            run_shape_hook(cmd, "post", shape, &opts.arm, opts.block).await?;
        }
        let metric = measured.summary.as_ref().map(|m| m.step_ms_ex_stalls);
        shapes.push(measured);
        progress.tick(shapes.len(), cfg.shapes.len(), &shape.id, metric);
    }
    let ended_unix_s = pass::unix_now();
    let block_telem = if let Some(before) = telem_before {
        let after = telemetry::scrape_url(ctx, &telemetry_url).await;
        match (before, after) {
            (Ok(b), Ok(a)) => Some(telemetry::block_telemetry(Some(telemetry_url), &b, &a)),
            (Err(e), _) => {
                notes.push(format!("telemetry before block unavailable at {telemetry_url} ({e})"));
                None
            }
            (_, Err(e)) => {
                notes.push(format!("telemetry after block unavailable at {telemetry_url} ({e})"));
                None
            }
        }
    } else {
        None
    };
    let gpus_after = gpu_state(ctx, "after", &mut notes).await;
    notes.extend(unchecked_gpus(ctx, &gpus_before, &gpus_after));
    for m in &shapes {
        if let Some(why) = &m.unmeasured {
            notes.push(format!("{}: not measured: {why}", m.shape.id));
        }
    }
    let (shapes_sha256, request_sha256, verdict_sha256) = key_hashes(&ctx.profile);
    let key = Comparability {
        model: ctx.client.model.clone(),
        image_digest: opts.recipe.image_digest.clone(),
        power_limits_w: gpus_before.iter().map(|(_, s)| s.power_limit_w).collect(),
        shapes_sha256,
        request_sha256,
        verdict_sha256,
    };
    let hardware = Hardware {
        gpus: gpus_before.iter().map(|(g, _)| g.clone()).collect(),
        notes: opts.hardware_notes.clone(),
        ..Default::default()
    };
    let prompt_set = Some(specbench::prompt_set(&prompt_set_id(&ctx.profile), dataset));
    let mut receipt = receipt_for(ctx, &opts.recipe, "measure", created_utc, hardware, notes, prompt_set);
    receipt.workload = Some(super::fingerprint::measure(ctx, dataset, opts.class));
    receipt.measure = Some(Block {
        seed: opts.seed.clone(),
        block: opts.block,
        arm: opts.arm.clone(),
        run: pre.run,
        class: opts.class,
        key,
        verdict: Some(cfg.verdict.clone()),
        boot,
        inboot: opts.inboot,
        telemetry: block_telem,
        started_unix_s: round3(started_unix_s),
        ended_unix_s: round3(ended_unix_s),
        skip_steps: cfg.skip_steps,
        gpu_before: gpus_before.into_iter().map(|(_, s)| s).collect(),
        gpu_after: gpus_after.into_iter().map(|(_, s)| s).collect(),
        shapes,
    });
    Ok(MeasureRun { receipt, raw })
}

/// Run the optional white-box `--profile-hook` before or after a shape.
pub(super) async fn run_profile_hook(
    cmd: &str,
    phase: &str,
    shape: &str,
    arm: &str,
    block: u32,
    out_dir: &Path,
) -> Result<(), String> {
    let fut = tokio::process::Command::new("sh")
        .args(["-c", cmd])
        .env("SONDE_PHASE", phase)
        .env("SONDE_SHAPE", shape)
        .env("SONDE_ARM", arm)
        .env("SONDE_BLOCK", block.to_string())
        .env("SONDE_OUT_DIR", out_dir)
        .kill_on_drop(true)
        .output();
    let out = tokio::time::timeout(std::time::Duration::from_secs(120), fut)
        .await
        .map_err(|_| "timed out after 120s".to_string())?
        .map_err(|e| format!("could not start: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("exited {} ({})", out.status, stderr.trim()));
    }
    Ok(())
}

pub(super) fn stderr_tail(stderr: &str, max_bytes: usize) -> &str {
    let trimmed = stderr.trim();
    if trimmed.len() <= max_bytes {
        return trimmed;
    }
    let mut start = trimmed.len() - max_bytes;
    while !trimmed.is_char_boundary(start) {
        start += 1;
    }
    &trimmed[start..]
}

/// Run `--pre-shape-cmd` or `--post-shape-cmd` around a measured shape.
pub(super) async fn run_shape_hook(
    cmd: &str,
    phase: &str,
    shape: &ShapeConfig,
    arm: &str,
    block: u32,
) -> anyhow::Result<()> {
    let fut = tokio::process::Command::new("sh")
        .args(["-c", cmd])
        .env("SONDE_SHAPE_ID", &shape.id)
        .env("SONDE_CONCURRENCY", shape.concurrency.to_string())
        .env("SONDE_CONTEXT_TOKENS", shape.context_tokens.to_string())
        .env("SONDE_ARM", arm)
        .env("SONDE_BLOCK", block.to_string())
        .env("SONDE_PHASE", phase)
        .kill_on_drop(true)
        .output();
    let out = tokio::time::timeout(std::time::Duration::from_secs(120), fut)
        .await
        .map_err(|_| anyhow::anyhow!("--{phase}-shape-cmd timed out after 120s for shape {}", shape.id))?
        .map_err(|e| anyhow::anyhow!("--{phase}-shape-cmd could not start for shape {}: {e}", shape.id))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let tail = stderr_tail(&stderr, 512);
        return Err(anyhow::anyhow!("--{phase}-shape-cmd failed for shape {} ({}): {tail}", shape.id, out.status));
    }
    Ok(())
}

/// One step of an in-boot pair: `measure` is false for a base-value toggle inserted between candidate levers so the
/// previous lever is not left on while the next one is applied. The base arm is measured once per pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InbootStep {
    pub arm: String,
    pub candidate: bool,
    pub measure: bool,
}

/// Measurement order for one pair. A single candidate alternates with the base by [`crate::stats::rule::pair_order`].
/// Each extra candidate is measured on the same side of the one base measurement, with a non-measured base toggle
/// between candidates so the levers do not stack. Block numbers stay the pair index, which is what `verdict` pairs.
pub fn inboot_steps(seed: &str, block: u32, base: &str, candidates: &[String]) -> Vec<InbootStep> {
    let base_first = crate::stats::rule::pair_order(seed, block as usize) == crate::stats::rule::ArmOrder::BaseFirst;
    let base_step = |measure: bool| InbootStep { arm: base.to_string(), candidate: false, measure };
    let cand_step = |arm: &str| InbootStep { arm: arm.to_string(), candidate: true, measure: true };
    let mut steps = Vec::new();
    if candidates.is_empty() {
        return steps;
    }
    if base_first {
        steps.push(base_step(true));
        for (i, cand) in candidates.iter().enumerate() {
            steps.push(cand_step(cand));
            if i + 1 < candidates.len() {
                steps.push(base_step(false));
            }
        }
    } else {
        for (i, cand) in candidates.iter().enumerate() {
            steps.push(cand_step(cand));
            if i + 1 < candidates.len() {
                steps.push(base_step(false));
            }
        }
        steps.push(base_step(true));
    }
    steps
}

/// `NAME=VAL` specs from `--toggle-matrix` (comma-separated) and repeatable `--toggle-arm`.
pub fn parse_toggle_arms(specs: &[String]) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    for spec in specs {
        for part in spec.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let (name, val) = part.split_once('=').ok_or_else(|| format!("toggle arm {part:?} is not NAME=VAL"))?;
            let (name, val) = (name.trim(), val.trim());
            if name.is_empty() || val.is_empty() {
                return Err(format!("toggle arm {part:?} is not NAME=VAL"));
            }
            if !valid_variant(name) {
                return Err(format!(
                    "toggle arm {name:?} must be letters, digits, `.`, `_`, `+` or `-` (it names the block file)"
                ));
            }
            if out.iter().any(|(n, _)| n == name) {
                return Err(format!("toggle arm {name:?} is given twice"));
            }
            out.push((name.to_string(), val.to_string()));
        }
    }
    Ok(out)
}

pub(super) fn inboot_candidates(opts: &InbootOptions) -> Vec<String> {
    if opts.matrix.is_empty() {
        vec![opts.candidate_arm.clone()]
    } else {
        opts.matrix.iter().map(|(n, _)| n.clone()).collect()
    }
}

pub(super) fn toggle_value(opts: &InbootOptions, arm: &str, candidate: bool) -> String {
    if let Some((_, v)) = opts.matrix.iter().find(|(n, _)| n == arm) {
        return v.clone();
    }
    if !candidate && let Some(v) = &opts.toggle_base {
        return v.clone();
    }
    match &opts.toggle {
        InbootToggle::None => String::new(),
        InbootToggle::File { off_val, on_val, .. } | InbootToggle::Cmd { off_val, on_val, .. } => {
            if candidate {
                on_val.clone()
            } else {
                off_val.clone()
            }
        }
    }
}

/// The shortest steady-window overlap under `min_s`, when a concurrent shape's overlap is too short to use.
pub(crate) fn short_overlap_note(shape_id: &str, concurrency: u32, windows: &[f64], min_s: f64) -> Option<String> {
    if concurrency <= 1 || !(min_s.is_finite() && min_s > 0.0) {
        return None;
    }
    let short = windows.iter().copied().filter(|w| w.is_finite() && *w < min_s).reduce(f64::min)?;
    Some(format!(
        "{shape_id}: steady decode overlap {short:.3} s is shorter than --min-overlap-s {min_s:.1} s at concurrency \
         {concurrency}: the overlap window is too short to use as a concurrency measurement; increase answer_tokens"
    ))
}

pub(super) fn prompt_block(opts: &MeasureOptions) -> u32 {
    opts.prefix_block.unwrap_or(opts.block)
}

/// Apply an in-boot arm toggle before measuring a block. `value` is what the file receives or `SONDE_VAL` carries.
pub(crate) async fn apply_inboot_toggle(
    toggle: &InbootToggle,
    arm: &str,
    value: &str,
    block: u32,
) -> anyhow::Result<()> {
    match toggle {
        InbootToggle::None => Ok(()),
        InbootToggle::File { path, .. } => {
            if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
                std::fs::create_dir_all(dir)?;
            }
            std::fs::write(path, value).map_err(|e| anyhow::anyhow!("toggle file {}: {e}", path.display()))?;
            Ok(())
        }
        InbootToggle::Cmd { cmd, .. } => {
            let fut = tokio::process::Command::new("sh")
                .args(["-c", cmd])
                .env("SONDE_ARM", arm)
                .env("SONDE_VAL", value)
                .env("SONDE_BLOCK", block.to_string())
                .kill_on_drop(true)
                .output();
            let out = tokio::time::timeout(std::time::Duration::from_secs(120), fut)
                .await
                .map_err(|_| anyhow::anyhow!("--toggle-cmd timed out after 120s for arm {arm} block {block}"))?
                .map_err(|e| anyhow::anyhow!("--toggle-cmd could not start: {e}"))?;
            if !out.status.success() {
                let stderr = String::from_utf8_lossy(&out.stderr);
                return Err(anyhow::anyhow!(
                    "--toggle-cmd failed for arm {arm} block {block} ({}): {}",
                    out.status,
                    stderr.trim()
                ));
            }
            Ok(())
        }
    }
}

/// Precheck an interleaved in-boot run before contacting the server: validates arms, pairs, and run-dir compatibility
/// for every block that will be written.
pub fn precheck_inboot(profile: &TargetProfile, opts: &InbootOptions) -> anyhow::Result<()> {
    if opts.pairs == 0 {
        return Err(config_err("--inboot-pairs must be at least 1"));
    }
    let candidates = inboot_candidates(opts);
    if opts.base_arm.trim().is_empty() || candidates.iter().any(|c| c.trim().is_empty()) {
        return Err(config_err("--base-arm and every candidate arm must be non-empty"));
    }
    if candidates.iter().any(|c| c == &opts.base_arm) {
        return Err(config_err("--base-arm and --candidate-arm (or --toggle-arm) must be distinct labels"));
    }
    if opts.seed.trim().is_empty() {
        return Err(config_err("measure needs a non-empty --seed"));
    }
    let kept = super::prompts_for(profile)?;
    let mut arms = vec![opts.base_arm.clone()];
    arms.extend(candidates);
    for offset in 0..opts.pairs {
        let block = opts.start_block + offset as u32;
        for arm in &arms {
            let m = MeasureOptions {
                seed: opts.seed.clone(),
                block,
                arm: arm.clone(),
                class: opts.class,
                run_dir: Some(opts.run_dir.clone()),
                run: opts.run.clone(),
                force: opts.force,
                ..Default::default()
            };
            precheck_kept(&kept, profile, &m)?;
        }
    }
    Ok(())
}

/// Run `opts.pairs` interleaved OFF/ON pairs against one already-running server in the seed's balanced arm order,
/// stamping every block with one shared `boot_id` and `inboot: true`, without restarting or re-priming.
pub async fn run_inboot(ctx: &Ctx, opts: &InbootOptions) -> anyhow::Result<Vec<(PathBuf, MeasureRun)>> {
    run_inboot_until(ctx, opts, |_, _| false).await
}

/// Like [`run_inboot`], but calls `should_stop(completed_pairs, results)` after each completed pair and stops early
/// when it returns `true`.
pub async fn run_inboot_until<F>(
    ctx: &Ctx,
    opts: &InbootOptions,
    mut should_stop: F,
) -> anyhow::Result<Vec<(PathBuf, MeasureRun)>>
where
    F: FnMut(usize, &[(PathBuf, MeasureRun)]) -> bool,
{
    let cfg = &ctx.profile.bench;
    if cfg.shapes.is_empty() {
        return Err(config_err("bench.shapes lists no shape: measure needs at least one"));
    }
    precheck_inboot(&ctx.profile, opts)?;
    let candidates = inboot_candidates(opts);
    let dataset = prompts(ctx)?;
    let sizing = Sizing::new(ctx, &cfg.shapes).await;
    let initial_scrape = telemetry::scrape(ctx).await.ok();
    let initial_proc_start = initial_scrape.as_ref().and_then(telemetry::process_start);
    let shared_boot = match (&opts.boot_id, initial_proc_start) {
        (Some(id), _) => Boot { id: id.clone(), source: "argument".into() },
        (None, Some(t)) => Boot { id: t.to_string(), source: "process_start_time_seconds".into() },
        (None, None) => Boot { id: format!("inboot-{}", crate::workload::nonce()), source: "inboot".into() },
    };
    std::fs::create_dir_all(&opts.run_dir)?;
    let phase = if opts.status_phase.is_empty() { "inboot" } else { opts.status_phase.as_str() };
    let progress = super::status::Progress::new(opts.status_file.clone(), phase);
    let shape_name = cfg.shapes.iter().map(|s| s.id.as_str()).collect::<Vec<_>>().join(",");
    // Pair-level progress: a per-shape file inside each block would reset `completed` on every arm.
    let quiet = super::status::Progress::new(None, "measure");
    let mut results = Vec::with_capacity(opts.pairs * (1 + candidates.len()));
    let mut last_toggle_candidate = false;
    let mut stopped_early = false;
    let loop_res: anyhow::Result<()> = async {
        for offset in 0..opts.pairs {
            let k = opts.start_block + offset as u32;
            for step in inboot_steps(&opts.seed, k, &opts.base_arm, &candidates) {
                let value = toggle_value(opts, &step.arm, step.candidate);
                apply_inboot_toggle(&opts.toggle, &step.arm, &value, k).await?;
                last_toggle_candidate = step.candidate;
                if !step.measure {
                    continue;
                }
                // Guard against an unexpected mid-run server restart when the server exports process_start_time_seconds.
                if let Some(t0) = initial_proc_start
                    && let Ok(now) = telemetry::scrape(ctx).await
                    && let Some(t1) = telemetry::process_start(&now)
                    && t1 != t0
                {
                    return Err(anyhow::anyhow!(
                        "server restarted during in-boot measurement (process_start_time_seconds changed from {t0} to {t1})"
                    ));
                }
                let mopts = MeasureOptions {
                    seed: opts.seed.clone(),
                    block: k,
                    arm: step.arm.clone(),
                    class: opts.class,
                    recipe: opts.recipe.clone(),
                    hardware_notes: opts.hardware_notes.clone(),
                    boot_id: Some(shared_boot.id.clone()),
                    run_dir: Some(opts.run_dir.clone()),
                    run: opts.run.clone(),
                    force: opts.force,
                    failures: None,
                    inboot: true,
                    telemetry: opts.telemetry,
                    metrics_url: opts.metrics_url.clone(),
                    profile_hook: opts.profile_hook.clone(),
                    pre_shape_cmd: opts.pre_shape_cmd.clone(),
                    post_shape_cmd: opts.post_shape_cmd.clone(),
                    prefix_block: opts.reuse_prefix.then_some(opts.start_block),
                    min_overlap_s: opts.min_overlap_s,
                    status_file: None,
                    target_rse: opts.target_rse,
                };
                let pre = precheck_kept(&dataset, &ctx.profile, &mopts)?;
                let run = run_with(ctx, &mopts, &dataset, pre, &sizing, Some(shared_boot.clone()), &quiet).await?;
                run.receipt.validate().map_err(|e| anyhow::anyhow!("measure produced an invalid receipt: {e}"))?;
                let path = block_path(&opts.run_dir, &step.arm, k);
                let mut text = serde_json::to_string_pretty(&run.receipt)?;
                text.push('\n');
                let tmp = path.with_extension("json.tmp");
                std::fs::write(&tmp, text)?;
                std::fs::rename(&tmp, &path)?;
                results.push((path, run));
            }
            let metric = results.last().and_then(|(_, run)| {
                run.block().shapes.iter().rev().find_map(|s| s.summary.as_ref().map(|m| m.step_ms_ex_stalls))
            });
            progress.tick(offset + 1, opts.pairs, &shape_name, metric);
            if should_stop(offset + 1, &results) {
                stopped_early = true;
                break;
            }
        }
        Ok(())
    }
    .await;
    if (loop_res.is_err() || stopped_early) && last_toggle_candidate && !matches!(opts.toggle, InbootToggle::None) {
        let base_val = toggle_value(opts, &opts.base_arm, false);
        let _ = apply_inboot_toggle(&opts.toggle, &opts.base_arm, &base_val, opts.start_block).await;
    }
    loop_res?;
    Ok(results)
}

mod exec;
mod gpu;
#[cfg(test)]
mod tests;

use exec::*;
pub(crate) use exec::{prompt, sha256_json};
pub use gpu::terminal;
use gpu::*;
