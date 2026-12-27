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
const WARMUP_TOKENS: u64 = 128;
/// Under this share of a stream's decode steps inside its pass's steady window (every stream decoding), the first
/// streams ended soon after the last one started, and the window measured little of the shape's load.
const STEADY_MIN_SHARE: f64 = 0.5;
/// The largest prefix-cache page met (ExLlamaV3 keeps 256-token pages, vLLM 16-token blocks): a warmed prompt reports
/// up to one page short of fully cached, so only more than a page uncached is an eviction.
pub(crate) const CACHE_PAGE_TOKENS: u64 = 256;
/// The words of the eviction note that `verdict` reads in a block measured before `prefix` was recorded: keep them.
pub(crate) const EVICTION_NOTE: &str = "their prompts were evicted after the prefill";
/// A fixed calibration text: two arms on one tokenizer size their prompts identically.
const SIZING_SEED: &str = "sonde-llm-measure-sizing";
const GPU_STATE_QUERY: &str = "--query-gpu=index,name,memory.total,power.limit,power.draw,temperature.gpu,clocks.sm,\
                               clocks.mem,clocks_throttle_reasons.active";
/// Card identity and PCIe link, asked apart from `GPU_STATE_QUERY`: nvidia-smi refuses a whole query over one field
/// it does not know, and these fields vary by driver. The index joins its rows to the state query's.
const GPU_LINK_QUERY: &str =
    "--query-gpu=index,uuid,pci.bus_id,driver_version,pstate,pcie.link.gen.current,pcie.link.width.current";
const SMI_CSV: &str = "--format=csv,noheader,nounits";
/// The longest wait for `/v1/models` after a failed request.
const ALIVE_S: f64 = 10.0;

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

fn precheck_kept(kept: &[BenchPrompt], profile: &TargetProfile, opts: &MeasureOptions) -> anyhow::Result<Precheck> {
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

fn valid_run_id(run: &str) -> anyhow::Result<()> {
    if valid_variant(run) {
        return Ok(());
    }
    Err(config_err(format!("run id {run:?} must be letters, digits, `.`, `_`, `+` or `-`")))
}

/// The directory's own name as the run id; it must be a variant, else the caller names one.
fn dir_run_id(dir: &Path) -> anyhow::Result<String> {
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
fn existing_blocks(dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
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
fn read_block(path: &Path) -> anyhow::Result<(Receipt, Block)> {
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
async fn run_profile_hook(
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

fn stderr_tail(stderr: &str, max_bytes: usize) -> &str {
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
async fn run_shape_hook(cmd: &str, phase: &str, shape: &ShapeConfig, arm: &str, block: u32) -> anyhow::Result<()> {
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

fn inboot_candidates(opts: &InbootOptions) -> Vec<String> {
    if opts.matrix.is_empty() {
        vec![opts.candidate_arm.clone()]
    } else {
        opts.matrix.iter().map(|(n, _)| n.clone()).collect()
    }
}

fn toggle_value(opts: &InbootOptions, arm: &str, candidate: bool) -> String {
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

fn prompt_block(opts: &MeasureOptions) -> u32 {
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

/// Tokens per filler word and per code line on this server, measured once per block on a fixed text.
struct Sizing {
    per_word: Option<Result<f64, String>>,
    per_line: Option<Result<f64, String>>,
}

impl Sizing {
    async fn new(ctx: &Ctx, shapes: &[ShapeConfig]) -> Sizing {
        let wants = |k: ContentKind| shapes.iter().any(|s| s.content == k);
        let per_word = match wants(ContentKind::Prose) {
            true => Some(cliff::tokens_per_word(ctx, SIZING_SEED).await.map(|(t, _)| t).map_err(|e| e.to_string())),
            false => None,
        };
        let per_line = match wants(ContentKind::Code) {
            true => Some(code_ctx::tokens_per_line(ctx, SIZING_SEED).await.map_err(|e| e.to_string())),
            false => None,
        };
        Sizing { per_word, per_line }
    }

    /// Filler words or code lines for the shape's context.
    fn units(&self, shape: &ShapeConfig) -> Result<usize, String> {
        let rate = match shape.content {
            ContentKind::Prose => &self.per_word,
            ContentKind::Code => &self.per_line,
        };
        match rate {
            Some(Ok(per)) => Ok(cliff::words_for(shape.context_tokens, *per)),
            Some(Err(e)) => Err(format!("prompt sizing failed ({e})")),
            None => Err("prompt sizing was not run".into()),
        }
    }
}

/// A prompt's identity: no two (seed, block, shape, set, stream) share it, and it leads the prompt, so prompts of
/// different blocks differ from their first token and no prefix cache serves one with another.
fn tag(seed: &str, block: u32, shape: &str, set: usize, stream: usize) -> String {
    let d = Sha256::digest(format!("{seed}\u{1f}{block}\u{1f}{shape}\u{1f}{set}\u{1f}{stream}").as_bytes());
    hex::encode(&d[..8])
}

pub(crate) fn prompt(kind: ContentKind, units: usize, tag: &str, question: &BenchPrompt) -> Value {
    let content = match kind {
        ContentKind::Prose => format!("[{tag}] {PREFIX_LEAD}\n{}\n\n{}", filler(units, tag), question.text),
        ContentKind::Code => format!("[{tag}]\n```rust\n{}```\n\n{}", code_text(units, tag), code_ctx::TASK),
    };
    json!([{"role": "user", "content": content}])
}

/// Bench request extras, then the shape's own, then continuous usage when the profile asks for it.
fn request(ctx: &Ctx, shape: &ShapeConfig, max_tokens: u64) -> Map<String, Value> {
    let mut r = bench_request(ctx, max_tokens);
    r.extend(shape.request.clone());
    if ctx.profile.bench.continuous_usage {
        r.insert("stream_options".into(), json!({"continuous_usage_stats": true}));
    }
    r
}

struct Job<'a> {
    opts: &'a MeasureOptions,
    dataset: &'a [BenchPrompt],
    shape: &'a ShapeConfig,
    counters_on: bool,
    ids: &'a pass::RequestIds,
}

/// Each failed request of a pass to the caller's sink, after one `/v1/models` read: `engine_alive` true when it lists
/// models, false otherwise, null when no time was left to ask. Its position, id, error kind, status and category, and
/// the reply the error kept (at most 400 bytes): its size and sha256, and its text with credential shapes redacted.
/// Whether a failed request is reported: a time budget that ran out says nothing of the host, so its own timeouts
/// are no failed request; any other error (an HTTP reply, a broken stream) still is.
fn reported(budget_expired: bool, e: &crate::http::ApiError) -> bool {
    !(budget_expired && e.is_timeout())
}

async fn failed(ctx: &Ctx, job: &Job<'_>, sent: &Sent, (phase, at, batch): (&str, Option<usize>, usize)) {
    let expired = ctx.client.deadline.left().is_err();
    let errors: Vec<(usize, &crate::http::ApiError)> = sent
        .done
        .iter()
        .enumerate()
        .filter_map(|(i, r)| r.as_ref().err().filter(|e| reported(expired, e)).map(|e| (i, e)))
        .collect();
    let Some(sink) = job.opts.failures.as_ref().filter(|_| !errors.is_empty()) else { return };
    let alive = match expired {
        true => None,
        false => Some(ctx.client.scoped(ctx.client.deadline.capped(ALIVE_S)).models().await.is_ok()),
    };
    for (stream, e) in errors {
        let reply = e.status().map(|_| e.body());
        let redacted = reply.map(|r| {
            let rules = crate::hygiene::credential_rules();
            rules.iter().fold(r.to_string(), |t, x| x.re.replace_all(&t, NoExpand(&format!("[{}]", x.label))).into())
        });
        let _ = sink.send(json!({"shape": job.shape.id, "phase": phase, "pass": at, "batch": batch, "stream": stream,
            "request_id": sent.ids[stream], "error_kind": e.kind(), "status": e.status(),
            "error_category": reply.map(error_category), "reply_bytes": reply.map(str::len),
            "reply_sha256": reply.map(|r| sha256_bytes(r.as_bytes())), "engine_alive": alive, "reply": redacted}));
    }
}

async fn measure_shape(
    ctx: &Ctx,
    job: &Job<'_>,
    units: Result<usize, String>,
    raw: &mut Vec<RawStream>,
    notes: &mut Vec<String>,
) -> MeasuredShape {
    let (shape, opts) = (job.shape, job.opts);
    let mut m = MeasuredShape {
        shape: shape.clone(),
        context_units: 0,
        prompt_tokens_p50: None,
        prompts_sha256: String::new(),
        passes: Vec::new(),
        summary: None,
        unmeasured: None,
        flags: Vec::new(),
        counters: None,
        retried: false,
        void: None,
        void_kind: None,
        prefix: None,
        contention: None,
        profile: None,
    };
    let units = match units {
        Ok(u) => u,
        Err(e) => {
            m.unmeasured = Some(e);
            return m;
        }
    };
    m.context_units = units;
    if shape.kind == ShapeKind::WarmAppendContention {
        return measure_warm_append_contention(ctx, job, m, units, notes).await;
    }
    let c = shape.concurrency as usize;
    // `identical` and `kernel` reuse one prompt set, so nothing prefills again; `numerics` draws a set per pass.
    let set_of = |p: usize| match opts.class {
        ChangeClass::Identical | ChangeClass::Kernel => 0,
        ChangeClass::Numerics => p,
    };
    let strata = Strata::new(job.dataset);
    let sets: BTreeMap<usize, Vec<Value>> = (0..shape.passes)
        .map(set_of)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|set| {
            let prompts = (0..c)
                .map(|i| {
                    let question = strata.nth(set * c + i).expect("a dataset holds prompts");
                    prompt(shape.content, units, &tag(&opts.seed, prompt_block(opts), &shape.id, set, i), question)
                })
                .collect();
            (set, prompts)
        })
        .collect();
    let mut digest = Sha256::new();
    for p in 0..shape.passes {
        digest.update(serde_json::to_vec(&sets[&set_of(p)]).unwrap_or_default());
    }
    m.prompts_sha256 = format!("sha256:{}", hex::encode(digest.finalize()));

    // Every prompt set is prefilled before the warm-up, so what runs just before each timed pass is the same in both
    // arms of a same-boot pair, whichever ran first (the second one's prefills hit the cache the first one filled).
    for (set, prompts) in &sets {
        let pre = pass::send(ctx, prompts.clone(), &request(ctx, shape, 1), Some(job.ids)).await;
        failed(ctx, job, &pre, ("prefill", None, *set)).await;
        if let Err(why) = pass::complete(&pre.done, 1) {
            m.unmeasured = Some(format!("prefill of prompt set {set}: {why}"));
            return m;
        }
    }
    let warm_tokens = WARMUP_TOKENS.min(shape.answer_tokens);
    let warm = pass::send(ctx, sets[&set_of(0)].clone(), &request(ctx, shape, warm_tokens), Some(job.ids)).await;
    failed(ctx, job, &warm, ("warmup", None, set_of(0))).await;
    if let Err(why) = pass::complete(&warm.done, warm_tokens) {
        m.unmeasured = Some(format!("warm-up pass: {why}"));
        return m;
    }
    let extra = request(ctx, shape, shape.answer_tokens);
    // The larger of the profile's rule margin and the 4 % regression guard a later `verdict --guard` may read the
    // block with: measure cannot see that flag, and a cell the guard would accept must not be voided. Verdict still
    // refuses a loss between the two from the live pair (no effect on disk; costs no new profile field).
    let margin = ctx
        .profile
        .bench
        .verdict
        .rule(&shape.id, false)
        .map(|r| r.margin())
        .unwrap_or(ctx.profile.bench.verdict.margin)
        .max(GUARD_MARGIN);
    let mut kept = timed_attempt(ctx, job, &sets, &extra).await;
    let mut retried = false;
    let (mut void, mut kind) = (None, None);
    if kept.unmeasured.is_none() {
        let reasons = disturbance(&kept, margin);
        if !reasons.is_empty() {
            retried = true;
            let second = timed_attempt(ctx, job, &sets, &extra).await;
            match second.unmeasured.as_ref() {
                Some(why) => {
                    kind = Some(VoidKind::RetryUnmeasured);
                    void = Some(format!(
                        "the retry could not be measured ({why}); the first attempt's {}",
                        reasons.join("; ")
                    ));
                }
                // Two attempts in different prefix regimes cannot say which one the shape is in.
                None if second.prefix.cache_off != kept.prefix.cache_off => {
                    kind = Some(VoidKind::PrefixRegimeMismatch);
                    void = Some(format!(
                        "prefix_miss (one attempt read no cached prefix and the other did; the first attempt's {})",
                        reasons.join("; ")
                    ));
                }
                None => {
                    let (sb, ss) = attempt_score(&second);
                    let (kb, ks) = attempt_score(&kept);
                    if sb < kb || (sb == kb && ss < ks) {
                        kept = second;
                    }
                    let kept_reasons = disturbance(&kept, margin);
                    if !kept_reasons.is_empty() {
                        // The first one left, in `attempt_score`'s order.
                        kind = Some(match attempt_score(&kept).0 {
                            (true, _) => VoidKind::PrefixMiss,
                            (_, true) => VoidKind::BunchedFrames,
                            _ => VoidKind::StallCost,
                        });
                        void =
                            Some(format!("after a retry the better attempt still shows {}", kept_reasons.join("; ")));
                    }
                }
            }
        }
    }
    m.prompt_tokens_p50 = median(&kept.prompt_tokens);
    raw.extend(kept.raw);
    notes.extend(kept.notes);
    if kept.prefix.missed > 0 {
        let why = if kept.prefix.cache_off {
            "prefix cache off or every prompt evicted: the timed passes include prefill".to_string()
        } else {
            format!(
                "{EVICTION_NOTE}, so their TTFT includes one (every prompt set of a shape must fit the KV cache \
                 together: fewer passes or a shorter context)"
            )
        };
        notes.push(format!(
            "{}: {} of {} timed request(s) left over 10 % of the prompt and more than {CACHE_PAGE_TOKENS} tokens (a \
             cache page) uncached: {why}",
            shape.id, kept.prefix.missed, kept.prefix.timed
        ));
    }
    m.passes = kept.passes;
    m.counters = kept.counters;
    m.summary = kept.summary;
    m.flags = kept.flags;
    m.unmeasured = kept.unmeasured;
    m.retried = retried;
    (m.void, m.void_kind) = (void, kind);
    m.prefix = Some(kept.prefix);
    // Timed passes that stopped after at least one completed keep those passes' numbers, void: evidence short of the
    // shape's passes is never a pass. A time budget that ran out says nothing of the host: that stays unmeasured.
    let done: Vec<&PassStats> = m.passes.iter().filter_map(|p| p.stats.as_ref()).collect();
    if !done.is_empty()
        && ctx.client.deadline.left().is_ok()
        && let Some(why) = m.unmeasured.take()
    {
        m.void = Some(format!("partial: {} of {} timed passes ({why})", done.len(), shape.passes));
        (m.summary, m.void_kind) = (Some(summarize(&done)), Some(VoidKind::Partial));
    }
    m
}

/// Extract first-token top-k logprobs from a completion as `kl::Alt` entries.
fn first_token_alts(c: &crate::http::Completion) -> Vec<crate::kl::Alt> {
    let Some(first) = c.logprobs.as_ref().and_then(|v| v.first()) else {
        return Vec::new();
    };
    if !first.top.is_empty() {
        return first
            .top
            .iter()
            .map(|(tok, lp)| crate::kl::Alt { id: None, text: Some(tok.clone()), logprob: *lp })
            .collect();
    }
    first
        .logprob
        .map(|lp| vec![crate::kl::Alt { id: None, text: Some(first.token.clone()), logprob: lp }])
        .unwrap_or_default()
}

/// Build a non-streaming 1-token greedy request with top-k logprobs for a warm-append injection.
fn append_request(ctx: &Ctx, shape: &ShapeConfig, top_k: u32) -> Map<String, Value> {
    let mut r = request(ctx, shape, 1);
    r.insert("stream".into(), Value::Bool(false));
    r.insert("temperature".into(), json!(0.0));
    r.insert("logprobs".into(), Value::Bool(true));
    r.insert("top_logprobs".into(), json!(top_k));
    r.remove("stream_options");
    r
}

/// Executes a `kind: warm_append_contention` shape: holds `c` concurrent cached decode streams while injecting
/// repeated warm-append prefill requests, measuring append TTFT and background decode pace across ALL observed reps
/// (median) and gating correctness via first-token top-k logprob KL against the idle reference.
async fn measure_warm_append_contention(
    ctx: &Ctx,
    job: &Job<'_>,
    mut m: MeasuredShape,
    units: usize,
    notes: &mut Vec<String>,
) -> MeasuredShape {
    use tokio_util::sync::CancellationToken;

    let (shape, opts) = (job.shape, job.opts);
    let c = shape.concurrency as usize;
    let append_tokens = shape.append_tokens.unwrap_or(256);
    let append_reps = shape.append_reps.unwrap_or(3);
    let max_kl_limit = shape.max_kl.unwrap_or(0.05);
    let top_k = shape.top_logprobs.unwrap_or(5);
    let strata = Strata::new(job.dataset);

    let bg_prompts: Vec<Value> = (0..c)
        .map(|i| {
            let question = strata.nth(i).expect("a dataset holds prompts");
            prompt(shape.content, units, &tag(&opts.seed, prompt_block(opts), &shape.id, 0, i), question)
        })
        .collect();
    let append_base_tag = tag(&opts.seed, prompt_block(opts), &shape.id, 1, 0);
    let append_base_text = match shape.content {
        ContentKind::Prose => filler(units, &append_base_tag),
        ContentKind::Code => code_text(units, &append_base_tag),
    };
    let append_units =
        ((append_tokens as f64) * (units as f64) / (shape.context_tokens.max(1) as f64)).ceil().max(1.0) as usize;
    // Distinct suffixes per (pass, rep) so neither an earlier pass nor the idle reference pre-caches a timed append.
    let append_prompts: Vec<Vec<Value>> = (0..shape.passes)
        .map(|p| {
            (0..append_reps)
                .map(|r| {
                    let suffix_tag = tag(&opts.seed, prompt_block(opts), &shape.id, 2 + p, r);
                    let suffix = match shape.content {
                        ContentKind::Prose => filler(append_units, &suffix_tag),
                        ContentKind::Code => code_text(append_units, &suffix_tag),
                    };
                    json!([{"role": "user", "content": format!("{append_base_text}\n\n{suffix}")}])
                })
                .collect()
        })
        .collect();

    let mut digest = Sha256::new();
    digest.update(serde_json::to_vec(&bg_prompts).unwrap_or_default());
    digest.update(serde_json::to_vec(&append_prompts).unwrap_or_default());
    m.prompts_sha256 = format!("sha256:{}", hex::encode(digest.finalize()));

    // Prefill background decode prompts and the shared warm-append base prefix (never the timed suffixes).
    let pre_bg = pass::send(ctx, bg_prompts.clone(), &request(ctx, shape, 1), Some(job.ids)).await;
    if let Err(why) = pass::complete(&pre_bg.done, 1) {
        m.unmeasured = Some(format!("prefill of background prompts: {why}"));
        return m;
    }
    let base_prompt = json!([{"role": "user", "content": append_base_text}]);
    if let Err(e) = ctx.client.chat(base_prompt, request(ctx, shape, 1)).await {
        m.unmeasured = Some(format!("prefill of warm-append base prefix: {e}"));
        return m;
    }

    let app_req = append_request(ctx, shape, top_k);
    let bg_req = request(ctx, shape, shape.answer_tokens.saturating_mul(8).max(256));
    let mut all_ttfts = Vec::new();
    let mut all_bg_paces = Vec::new();
    let mut all_bg_ratios = Vec::new();
    let mut all_kls = Vec::new();
    let mut contention_tops: Vec<(usize, usize, Vec<crate::kl::Alt>)> = Vec::new();
    let mut pace_unit = "steps/s".to_string();
    let mut prompt_tokens = Vec::new();

    for (p, pass_prompts) in append_prompts.iter().enumerate() {
        let pass_started = pass::unix_now();
        let stop = CancellationToken::new();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut handles = Vec::with_capacity(c);
        for bg in &bg_prompts {
            let client = ctx.client.clone();
            let prompt = bg.clone();
            let req = bg_req.clone();
            let opts_bg =
                crate::http::SendOpts { stop: Some(stop.clone()), first: Some(tx.clone()), ..Default::default() };
            handles.push(tokio::spawn(async move { client.chat_opts(prompt, req, opts_bg).await }));
        }
        drop(tx);
        // Wait for all c background streams to emit their first token.
        let mut started_count = 0usize;
        let wait_limit = std::time::Duration::from_secs(60);
        let _ = tokio::time::timeout(wait_limit, async {
            while rx.recv().await.is_some() {
                started_count += 1;
                if started_count >= c {
                    break;
                }
            }
        })
        .await;
        if started_count < c {
            stop.cancel();
            for h in handles {
                let _ = h.await;
            }
            m.unmeasured = Some(format!("pass {p}: only {started_count} of {c} background decode streams started"));
            return m;
        }
        // Brief steady baseline decode window before injecting warm appends.
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;

        let mut rep_windows: Vec<(f64, f64, f64)> = Vec::with_capacity(append_reps);
        for (r, ap) in pass_prompts.iter().enumerate() {
            match ctx.client.chat(ap.clone(), app_req.clone()).await {
                Ok(comp) => {
                    let ttft = comp.ttft_s.unwrap_or(comp.wall_s);
                    let w0 = comp.t_submit;
                    let w1 = comp.t_submit + comp.wall_s.max(1e-6);
                    if let Some(pt) = comp.prompt_tokens() {
                        prompt_tokens.push(pt as f64);
                    }
                    contention_tops.push((p, r, first_token_alts(&comp)));
                    rep_windows.push((w0, w1, ttft));
                }
                Err(e) => {
                    notes.push(format!("{}: pass {p} append rep {r} failed ({e})", shape.id));
                }
            }
        }
        stop.cancel();
        let mut bg_done = Vec::with_capacity(c);
        for h in handles {
            if let Ok(Ok(comp)) = h.await {
                bg_done.push(comp);
            }
        }
        let pass_ended = pass::unix_now();
        if rep_windows.is_empty() || bg_done.is_empty() {
            m.passes.push(PassRecord {
                index: p,
                started_unix_s: round3(pass_started),
                ended_unix_s: round3(pass_ended),
                stats: None,
                unmeasured: Some("no warm-append rep or background stream completed".into()),
            });
            m.unmeasured = Some(format!("pass {p}: no warm-append rep or background stream completed"));
            return m;
        }

        let first_w0 = rep_windows[0].0;
        let mut pass_ttfts = Vec::with_capacity(rep_windows.len());
        let mut pass_paces = Vec::with_capacity(rep_windows.len());
        let mut pass_steps = 0u64;
        for &(w0, w1, ttft) in &rep_windows {
            pass_ttfts.push(ttft);
            all_ttfts.push(ttft);
            let mut stream_paces = Vec::new();
            let mut stream_ratios = Vec::new();
            for d in &bg_done {
                let first_t = d.step_times.first().copied().unwrap_or(first_w0);
                let (b_steps, b_toks) =
                    cliff::contention::pace(&d.step_times, &d.step_tokens, first_t + 0.05, first_w0);
                let (m_steps, m_toks) = cliff::contention::pace(&d.step_times, &d.step_tokens, w0, w1);
                let (base, mixed) = match (b_toks, m_toks) {
                    (Some(b), Some(mx)) => {
                        pace_unit = "tok/s".into();
                        (Some(b), Some(mx))
                    }
                    _ => (b_steps, m_steps.or(Some(0.0))),
                };
                if let Some(mx) = mixed {
                    stream_paces.push(mx);
                }
                if let (Some(b), Some(mx)) = (base, mixed)
                    && b > 0.0
                {
                    stream_ratios.push(mx / b);
                }
                pass_steps += d.step_times.len() as u64;
            }
            if let Some(mp) = median(&stream_paces) {
                pass_paces.push(mp);
                all_bg_paces.push(mp);
            }
            if let Some(mr) = median(&stream_ratios) {
                all_bg_ratios.push(mr);
            }
        }
        let p_ttft = median(&pass_ttfts).unwrap_or(0.0);
        let p_pace = median(&pass_paces).unwrap_or(0.0);
        let step_ms = if p_pace > 0.0 { 1000.0 / p_pace } else { 0.0 };
        let stats = PassStats {
            window_s: round6(pass_ended - pass_started),
            gaps: rep_windows.len() as u32,
            step_ms: round6(step_ms),
            step_ms_p50: round6(step_ms),
            stalls: 0,
            step_ms_ex_stalls: round6(step_ms),
            clocks: 1,
            missing_frames: 0.0,
            double_gaps: 0.0,
            lone_gaps: Some(rep_windows.len() as u32),
            bunched: 0.0,
            tokens_per_step: 1.0,
            tokens_per_step_exact: false,
            decode_tok_s_p50: round6(p_pace),
            decode_in_window: true,
            decode_aggregate_tok_s: Some(round6(p_pace * bg_done.len() as f64)),
            tail_share: 0.0,
            ttft_s_p50: round6(p_ttft),
            gen_tokens: pass_steps,
            frames: pass_steps as u32,
            stream_steps: pass_steps.max(1),
        };
        m.passes.push(PassRecord {
            index: p,
            started_unix_s: round3(pass_started),
            ended_unix_s: round3(pass_ended),
            stats: Some(stats),
            unmeasured: None,
        });
    }

    // Idle reference runs AFTER timed passes so the timed suffixes are never pre-cached before contention.
    for (p, r, got) in &contention_tops {
        match ctx.client.chat(append_prompts[*p][*r].clone(), app_req.clone()).await {
            Ok(comp) => {
                let ref_tops = first_token_alts(&comp);
                if let Some(kl_val) = crate::kl::position_kl(&ref_tops, got, top_k as usize) {
                    all_kls.push(kl_val);
                }
            }
            Err(e) => {
                m.unmeasured = Some(format!("idle reference for pass {p} append rep {r}: {e}"));
                return m;
            }
        }
    }

    let append_ttft_s_p50 = round6(median(&all_ttfts).unwrap_or(0.0));
    let bg_decode_pace_p50 = round6(median(&all_bg_paces).unwrap_or(0.0));
    let bg_pace_ratio_p50 = median(&all_bg_ratios).map(round6);
    let max_kl = all_kls.iter().copied().reduce(f64::max).map(round6);
    let mean_kl = mean(&all_kls).map(round6);
    let kl_checked = all_kls.len();
    let kl_ok = max_kl.is_none_or(|k| k <= max_kl_limit);
    if !kl_ok {
        let mk = max_kl.unwrap_or(0.0);
        m.void = Some(format!("kl_breach (max KL {mk:.4} nats > {max_kl_limit:.4} nats across {kl_checked} reps)"));
        notes.push(format!(
            "{}: warm-append first-token KL breached tolerance: max {mk:.4} nats > {max_kl_limit:.4} nats",
            shape.id
        ));
    }
    m.prompt_tokens_p50 = median(&prompt_tokens);
    let done: Vec<&PassStats> = m.passes.iter().filter_map(|p| p.stats.as_ref()).collect();
    if !done.is_empty() {
        let mut s = summarize(&done);
        s.ttft_s_p50 = append_ttft_s_p50;
        s.decode_tok_s = bg_decode_pace_p50;
        m.summary = Some(s);
    }
    m.contention = Some(ContentionSummary {
        reps: all_ttfts.len(),
        append_ttft_s_p50,
        bg_decode_pace_p50,
        bg_pace_ratio_p50,
        bg_pace_unit: pace_unit,
        max_kl,
        mean_kl,
        max_kl_limit,
        kl_checked,
        kl_ok,
    });
    m
}

/// One run of a shape's timed passes: the records, raw frames, counters and summary, with the notes describing them.
struct Attempt {
    passes: Vec<PassRecord>,
    raw: Vec<RawStream>,
    prompt_tokens: Vec<f64>,
    prefix: PrefixCheck,
    counters: Option<CounterCheck>,
    summary: Option<ShapeSummary>,
    flags: Vec<String>,
    notes: Vec<String>,
    unmeasured: Option<String>,
}

/// Runs the shape's timed passes once over its prompt sets. The retry calls it again on the same sets and requests.
async fn timed_attempt(
    ctx: &Ctx,
    job: &Job<'_>,
    sets: &BTreeMap<usize, Vec<Value>>,
    extra: &Map<String, Value>,
) -> Attempt {
    let (shape, opts) = (job.shape, job.opts);
    let c = shape.concurrency as usize;
    let set_of = |p: usize| match opts.class {
        ChangeClass::Identical | ChangeClass::Kernel => 0,
        ChangeClass::Numerics => p,
    };
    let mut passes: Vec<PassRecord> = Vec::new();
    let mut raw = Vec::new();
    let mut notes = Vec::new();
    let mut check = job.counters_on.then_some(CounterCheck {
        usage_tokens: 0,
        generated_tokens: Some(0.0),
        frame_gaps: 0,
        stream_steps: 0,
        outputs: Some(0.0),
    });
    let mut prompt_tokens = Vec::new();
    let mut prefix = PrefixCheck::default();
    // Timed requests the cache served nothing of: with every one of them cold, the server serves no prefix.
    let mut cold = 0;
    let mut unmeasured = None;
    for p in 0..shape.passes {
        let set = set_of(p);
        let before = match check {
            Some(_) => Some(telemetry::scrape(ctx).await),
            None => None,
        };
        let sent = pass::send(ctx, sets[&set].clone(), extra, Some(job.ids)).await;
        let after = match before {
            Some(_) => Some(telemetry::scrape(ctx).await),
            None => None,
        };
        failed(ctx, job, &sent, ("timed", Some(p), set)).await;
        raw.extend(raw_streams(&shape.id, p, &sent));
        let mut record = PassRecord {
            index: p,
            started_unix_s: round3(sent.started_unix_s),
            ended_unix_s: round3(sent.ended_unix_s),
            stats: None,
            unmeasured: None,
        };
        match pass::analyze(&sent.done, shape.answer_tokens, ctx.profile.bench.skip_steps, shape.concurrency) {
            Ok(stats) => {
                tally(&mut check, before.zip(after), &sent, &stats, &shape.id, &mut notes);
                record.stats = Some(stats);
                let ok: Vec<_> = sent.done.iter().flatten().collect();
                prompt_tokens.extend(ok.iter().filter_map(|c| c.prompt_tokens()).map(|n| n as f64));
                prefix.timed += ok.len();
                prefix.missed += ok.iter().filter(|c| runner::cache_missed_past(c, CACHE_PAGE_TOKENS)).count();
                prefix.unreported +=
                    ok.iter().filter(|c| c.cached_tokens().is_none() || c.prompt_tokens().is_none()).count();
                cold += ok.iter().filter(|c| c.cached_tokens() == Some(0)).count();
                passes.push(record);
            }
            Err(why) => {
                record.unmeasured = Some(why.clone());
                passes.push(record);
                unmeasured = Some(format!("pass {p}: {why}"));
                break;
            }
        }
    }
    let measured: Vec<&PassStats> = passes.iter().filter_map(|p| p.stats.as_ref()).collect();
    let skip = ctx.profile.bench.skip_steps as u64;
    if let Some((p, share, window, steps)) = short_window(&measured, c, skip) {
        notes.push(format!(
            "{}: short steady window: in pass {p} all {c} streams decoded together for {window} of the {steps} \
             decode steps each stream had after its first {skip} ({:.0} %), under {:.0} %: the first streams ended \
             soon after the last one started, so the window measured little of the shape's load; raise its \
             answer_tokens",
            shape.id,
            share * 100.0,
            STEADY_MIN_SHARE * 100.0
        ));
    }
    let mut flags = Vec::new();
    if measured.iter().any(|s| s.bunched > BUNCHED_SHARE) {
        flags.push(FLAG_BUNCHED.into());
    }
    if let Some(k) = check.as_ref().filter(|k| k.stream_steps > 0) {
        let usage = k.usage_tokens as f64;
        let steps = k.stream_steps as f64;
        if k.generated_tokens.is_some_and(|g| (g - usage).abs() > (0.005 * usage).max(1.0)) {
            flags.push(FLAG_COUNTERS.into());
        }
        // Read on its own: a token counter that disagrees does not make merged frames steps. At least one step per
        // pass for every stream: a clock rebuilt from delivered frames may misplace one.
        let slack = (0.01 * steps).max((c * measured.len()) as f64);
        if k.outputs.is_some_and(|o| o - steps > slack) {
            flags.push(FLAG_MERGED.into());
        }
    }
    if frames_skipped(&measured) {
        flags.push(FLAG_SKIPPED.into());
    }
    if let Some(n) = measured.iter().map(|s| s.clocks).max().filter(|n| *n > 1) {
        notes.push(format!(
            "{}: the streams' frames fell on up to {n} separate step clocks (interleaved batches, or several \
             replicas), so a frame a stream skipped is counted only against streams on its own clock",
            shape.id
        ));
    }
    // Every request read nothing from the cache: the server serves no cached prefix here, a regime of its own rather
    // than an eviction. A request that read part of its prefix is a miss or a hit, never this regime.
    prefix.cache_off = prefix.timed > 0 && cold == prefix.timed;
    let summary = unmeasured.is_none().then(|| summarize(&measured));
    Attempt { passes, raw, prompt_tokens, prefix, counters: check, summary, flags, notes, unmeasured }
}

/// Why an attempt must be retried: a timed request that missed its prefilled prefix (it prefilled beside the others;
/// every request reading 0 cached tokens is `cache_off`, a regime `verdict` matches), bunched frames, or a stall cost
/// `ln(step_ms / step_ms_ex_stalls)` past `margin` (the larger of the shape's rule margin and the guard's 4 %, so a
/// cell a `--guard` verdict accepts is not voided).
fn disturbance(a: &Attempt, margin: f64) -> Vec<String> {
    if a.unmeasured.is_some() {
        return Vec::new();
    }
    let mut out = Vec::new();
    if a.prefix.partial_miss() {
        out.push(format!(
            "prefix_miss ({} of {} timed request(s) missed their prefilled prefix)",
            a.prefix.missed, a.prefix.timed
        ));
    }
    if a.flags.iter().any(|f| f == FLAG_BUNCHED) {
        out.push("bunched_frames".to_string());
    }
    if let Some(s) = &a.summary
        && s.step_ms > 0.0
        && s.step_ms_ex_stalls > 0.0
    {
        let cost = (s.step_ms / s.step_ms_ex_stalls).ln();
        if cost > margin {
            out.push(format!("stall cost {:.2} % above the {:.2} % margin", cost * 100.0, margin * 100.0));
        }
    }
    out
}

/// How good an attempt is: no partial prefix miss first, then no bunched frames, then a lower stall cost. A tie keeps
/// the first attempt.
fn attempt_score(a: &Attempt) -> ((bool, bool), f64) {
    let disturbed = (a.prefix.partial_miss(), a.flags.iter().any(|f| f == FLAG_BUNCHED));
    let stall = a
        .summary
        .as_ref()
        .and_then(|s| (s.step_ms > 0.0 && s.step_ms_ex_stalls > 0.0).then(|| (s.step_ms / s.step_ms_ex_stalls).ln()))
        .unwrap_or(0.0);
    (disturbed, stall)
}

/// The pass whose steady window held the smallest share of a stream's decode steps past its first `skip` (which no
/// window holds), when that share is under [`STEADY_MIN_SHARE`]: (pass, share, window steps, those steps per stream).
/// Window steps are per step clock.
fn short_window(measured: &[&PassStats], c: usize, skip: u64) -> Option<(usize, f64, u64, u64)> {
    measured
        .iter()
        .enumerate()
        .filter(|(_, s)| s.stream_steps > 0)
        .map(|(p, s)| {
            let window = u64::from(s.gaps) / u64::from(s.clocks.max(1));
            let steps = (s.stream_steps / c.max(1) as u64).saturating_sub(skip);
            (p, window as f64 / steps.max(1) as f64, window, steps)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .filter(|w| w.1 < STEADY_MIN_SHARE)
}

/// Over [`DOUBLE_SHARE`] of the one-stream step gaps nearest twice the median, pooled over the shape's passes: a
/// single pass's share is a few gaps, which a loaded host's late wakes can supply.
fn frames_skipped(measured: &[&PassStats]) -> bool {
    pooled_double_share(measured.iter().copied()).is_some_and(|share| share > DOUBLE_SHARE)
}

/// Adds one pass's counter growth and client totals; a failed scrape ends the check for the shape.
fn tally(
    check: &mut Option<CounterCheck>,
    scrapes: Option<(Result<telemetry::Samples, String>, Result<telemetry::Samples, String>)>,
    sent: &Sent,
    stats: &PassStats,
    shape: &str,
    notes: &mut Vec<String>,
) {
    let (Some(k), Some(scrapes)) = (check.as_mut(), scrapes) else { return };
    let (b, a) = match scrapes {
        (Ok(b), Ok(a)) => (telemetry::EngineCounts::of(&b), telemetry::EngineCounts::of(&a)),
        (Err(e), _) | (_, Err(e)) => {
            notes.push(format!("{shape}: engine counters not read ({e}); frames checked by timing only"));
            *check = None;
            return;
        }
    };
    let grow = |sum: Option<f64>, b: Option<f64>, a: Option<f64>| Some(sum? + (a? - b?));
    k.generated_tokens = grow(k.generated_tokens, b.generated, a.generated);
    k.outputs = grow(k.outputs, b.outputs, a.outputs);
    k.stream_steps += stats.stream_steps;
    for c in sent.done.iter().flatten() {
        k.usage_tokens += c.gen_tokens().unwrap_or(0);
        k.frame_gaps += c.step_times.len().saturating_sub(1) as u64;
    }
}

/// Means over the passes, and how much they spread.
fn summarize(s: &[&PassStats]) -> ShapeSummary {
    let col = |f: fn(&PassStats) -> f64| s.iter().map(|x| f(x)).collect::<Vec<f64>>();
    let avg = |f: fn(&PassStats) -> f64| round3(mean(&col(f)).unwrap_or(0.0));
    let (step, decode) = (col(|x| x.step_ms), col(|x| x.decode_tok_s_p50));
    let aggregates: Vec<f64> = s.iter().filter_map(|x| x.decode_aggregate_tok_s).collect();
    let share = |f: fn(&PassStats) -> f64| round6(mean(&col(f)).unwrap_or(0.0));
    ShapeSummary {
        passes: s.len(),
        step_ms: avg(|x| x.step_ms),
        step_ms_cv: cv(&step).map(round6),
        step_ms_ex_stalls: avg(|x| x.step_ms_ex_stalls),
        stalls: s.iter().map(|x| x.stalls).sum(),
        missing_frames: share(|x| x.missing_frames),
        double_gaps: share(|x| x.double_gaps),
        tokens_per_step: avg(|x| x.tokens_per_step),
        tokens_per_step_exact: s.iter().all(|x| x.tokens_per_step_exact),
        decode_tok_s: avg(|x| x.decode_tok_s_p50),
        decode_tok_s_cv: cv(&decode).map(round6),
        decode_in_window: s.iter().all(|x| x.decode_in_window),
        decode_aggregate_tok_s: mean(&aggregates).map(round3),
        tail_share: share(|x| x.tail_share),
        ttft_s_p50: round3(median(&col(|x| x.ttft_s_p50)).unwrap_or(0.0)),
    }
}

fn raw_streams<'a>(shape: &'a str, pass: usize, sent: &'a Sent) -> impl Iterator<Item = RawStream> + 'a {
    sent.done.iter().enumerate().map(move |(stream, r)| {
        let mut row = RawStream {
            shape: shape.into(),
            pass,
            stream,
            pass_started_unix_s: round3(sent.started_unix_s),
            submit_s: None,
            frames_s: Vec::new(),
            step_tokens: Vec::new(),
            gen_tokens: None,
            error: None,
        };
        match r {
            Ok(c) => {
                row.submit_s = Some(round6(c.t_submit - sent.t0));
                row.frames_s = c.step_times.iter().map(|t| round6(t - sent.t0)).collect();
                row.step_tokens = c.step_tokens.clone();
                row.gen_tokens = c.gen_tokens();
            }
            Err(e) => row.error = Some(e.to_string()),
        }
        row
    })
}

/// sha256 of a value with every object's keys sorted, so key order in a profile never changes it.
pub(crate) fn sha256_json<T: Serialize>(v: &T) -> String {
    fn canonical(v: Value) -> Value {
        match v {
            Value::Object(o) => {
                let mut entries: Vec<(String, Value)> = o.into_iter().collect();
                entries.sort_by(|a, b| a.0.cmp(&b.0));
                Value::Object(entries.into_iter().map(|(k, v)| (k, canonical(v))).collect())
            }
            Value::Array(a) => Value::Array(a.into_iter().map(canonical).collect()),
            other => other,
        }
    }
    let text = canonical(serde_json::to_value(v).unwrap_or_default()).to_string();
    format!("sha256:{}", hex::encode(Sha256::digest(text.as_bytes())))
}

/// Why the block's power caps or throttling went unchecked, if they did: `verdict` refuses such a block unless told to
/// waive GPU state, so `measure` says so when it happens.
fn unchecked_gpus(ctx: &Ctx, before: &[(GpuInfo, GpuState)], after: &[(GpuInfo, GpuState)]) -> Option<String> {
    let all = || before.iter().chain(after).map(|(_, s)| s);
    let why = if !ctx.profile.telemetry.nvidia_smi {
        "telemetry.nvidia_smi is off"
    } else if before.is_empty() || after.is_empty() {
        "nvidia-smi gave no GPU state"
    } else if all().any(|s| s.power_limit_w.is_none()) {
        "a GPU reported no power limit"
    } else if all().any(|s| s.throttle_reasons.is_none()) {
        return Some(
            "GPU throttling not checked (a GPU reported no throttle reasons): verdict refuses this block \
                     unless --waive-gpu-state"
                .into(),
        );
    } else {
        return None;
    };
    Some(format!(
        "GPU power limits not checked ({why}): the block's power caps and throttling are unknown, and verdict refuses \
         it unless --waive-gpu-state"
    ))
}

/// Each GPU's identity and state when the profile enables nvidia-smi (through its command prefix); none otherwise.
async fn gpu_state(ctx: &Ctx, when: &str, notes: &mut Vec<String>) -> Vec<(GpuInfo, GpuState)> {
    if !ctx.profile.telemetry.nvidia_smi {
        return Vec::new();
    }
    let out = telemetry::command(ctx, &["nvidia-smi", GPU_STATE_QUERY, SMI_CSV]).await;
    let mut gpus = match out.and_then(|o| parse_gpu_state(&o)) {
        Ok(g) => g,
        Err(e) => {
            notes.push(format!("GPU state {when} the block not recorded ({e})"));
            return Vec::new();
        }
    };
    let link = telemetry::command(ctx, &["nvidia-smi", GPU_LINK_QUERY, SMI_CSV]).await;
    if let Err(e) = link.and_then(|o| add_links(&mut gpus, &o)) {
        notes.push(format!("GPU identity, driver and PCIe link {when} the block not recorded ({e})"));
    }
    gpus
}

/// Adds the second query's fields to the GPUs of the first, joined by GPU index (never by row order); a malformed
/// answer, or one that lists other GPUs, changes nothing.
fn add_links(gpus: &mut [(GpuInfo, GpuState)], csv: &str) -> Result<(), String> {
    let rows = csv
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<Option<&str>> = l.split(',').map(telemetry::smi_value).collect();
            let [index, fields @ ..] = <[Option<&str>; 7]>::try_from(f)
                .map_err(|f| format!("unexpected nvidia-smi row ({} fields)", f.len()))?;
            let index = index.and_then(|i| i.parse::<u32>().ok()).ok_or("unexpected nvidia-smi index")?;
            Ok((index, fields))
        })
        .collect::<Result<BTreeMap<u32, [Option<&str>; 6]>, String>>()?;
    if rows.len() != gpus.len() || gpus.iter().any(|(_, s)| !rows.contains_key(&s.index)) {
        let listed = |i: &mut dyn Iterator<Item = u32>| i.map(|x| x.to_string()).collect::<Vec<_>>().join(", ");
        return Err(format!(
            "nvidia-smi listed GPUs [{}] here and [{}] in the state query",
            listed(&mut rows.keys().copied()),
            listed(&mut gpus.iter().map(|(_, s)| s.index))
        ));
    }
    let text = |v: Option<&str>| v.map(str::to_string);
    let num = |v: Option<&str>| v?.parse().ok();
    for (info, state) in gpus.iter_mut() {
        let [uuid, bus, driver, pstate, link_gen, width] = rows[&state.index];
        (info.uuid, info.pci_bus_id, state.driver, state.pstate) = (text(uuid), text(bus), text(driver), text(pstate));
        (state.pcie_gen, state.pcie_width) = (num(link_gen), num(width));
    }
    Ok(())
}

fn parse_gpu_state(csv: &str) -> Result<Vec<(GpuInfo, GpuState)>, String> {
    csv.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            let &[index, name, vram, limit, draw, temp, sm, mem, throttle] = &f[..] else {
                return Err(format!("unexpected nvidia-smi row ({} fields)", f.len()));
            };
            let num = |s: &str| telemetry::smi_value(s)?.parse::<f64>().ok().filter(|x| x.is_finite());
            let info = GpuInfo {
                name: name.into(),
                vram_mib: num(vram).ok_or_else(|| format!("unexpected nvidia-smi memory.total {vram:?}"))? as u64,
                power_limit_w: num(limit),
                ..Default::default()
            };
            let state = GpuState {
                index: index.parse().map_err(|_| format!("unexpected nvidia-smi index {index:?}"))?,
                power_limit_w: num(limit),
                power_draw_w: num(draw),
                temperature_c: num(temp),
                sm_clock_mhz: num(sm),
                mem_clock_mhz: num(mem),
                throttle_reasons: telemetry::smi_value(throttle).map(str::to_string),
                ..Default::default()
            };
            Ok((info, state))
        })
        .collect()
}

/// One line per shape: its pass means and spread, its flags, or why it was not measured; then what the columns mean.
pub fn terminal(b: &Block) -> String {
    let mut out = format!(
        "{:<16} {:>4} {:>5} {:>9} {:>6} {:>9} {:>6} {:>7} {:>8} {:>9} {:>10} {:>6} {:>7}  flags\n",
        "shape",
        "conc",
        "pass",
        "step ms",
        "cv %",
        "ex-stall",
        "stalls",
        "miss %",
        "tok/step",
        "decode",
        "decode agg",
        "tail %",
        "ttft s"
    );
    for m in &b.shapes {
        let s = &m.shape;
        match &m.summary {
            Some(x) => {
                let pct = |v: Option<f64>| v.map_or_else(|| "—".to_string(), |v| format!("{:.2}", v * 100.0));
                let agg = x.decode_aggregate_tok_s.map_or_else(|| "—".to_string(), |v| format!("{v:.1}"));
                let star = |exact: bool| if exact { "" } else { "*" };
                let tps = format!("{:.3}{}", x.tokens_per_step, star(x.tokens_per_step_exact));
                let decode = format!("{:.1}{}", x.decode_tok_s, star(x.decode_in_window));
                let missing = match s.concurrency {
                    1 => format!("{:.2}~", x.double_gaps * 100.0),
                    _ => format!("{:.2}", x.missing_frames * 100.0),
                };
                let flags = if m.flags.is_empty() { "-".to_string() } else { m.flags.join(",") };
                out.push_str(&format!(
                    "{:<16} {:>4} {:>5} {:>9.3} {:>6} {:>9.3} {:>6} {:>7} {:>8} {:>9} {:>10} {:>6.2} {:>7.3}  {flags}\n",
                    s.id,
                    s.concurrency,
                    x.passes,
                    x.step_ms,
                    pct(x.step_ms_cv),
                    x.step_ms_ex_stalls,
                    x.stalls,
                    missing,
                    tps,
                    decode,
                    agg,
                    x.tail_share * 100.0,
                    x.ttft_s_p50
                ));
            }
            None => out.push_str(&format!(
                "{:<16} {:>4}  unmeasured: {}\n",
                s.id,
                s.concurrency,
                m.unmeasured.as_deref().unwrap_or("no reason recorded")
            )),
        }
        if m.retried {
            out.push_str(&format!("{}: retried once, the better attempt kept\n", s.id));
        }
        if let Some(why) = &m.void {
            out.push_str(&format!("{}: VOID: {why}\n", s.id));
        }
        if let Some(ct) = &m.contention {
            let ratio = ct.bg_pace_ratio_p50.map_or_else(|| "—".to_string(), |r| format!("{r:.2}x"));
            let kl = match (ct.mean_kl, ct.max_kl) {
                (Some(mean_k), Some(max_k)) => {
                    format!(
                        "kl mean={mean_k:.4} max={max_k:.4} (limit {:.4}, {})",
                        ct.max_kl_limit,
                        if ct.kl_ok { "ok" } else { "BREACH" }
                    )
                }
                _ => "kl unchecked".to_string(),
            };
            out.push_str(&format!(
                "{}: contention ({} reps): append_ttft_p50={:.3}s, bg_pace_p50={:.1} {} ({ratio}), {kl}\n",
                s.id, ct.reps, ct.append_ttft_s_p50, ct.bg_decode_pace_p50, ct.bg_pace_unit
            ));
        }
        if let Some(p) = &m.profile {
            let mut parts = Vec::new();
            if let Some(ms) = p.step_ms {
                parts.push(format!("step_ms={ms:.3}"));
            }
            let mut bs: Vec<(&String, &f64)> = p.buckets.iter().collect();
            bs.sort_by(|a, b| b.1.total_cmp(a.1));
            for (k, v) in bs.into_iter().take(4) {
                parts.push(format!("{k}={v:.3}ms"));
            }
            if !parts.is_empty() {
                out.push_str(&format!("{}: profile: {}\n", s.id, parts.join(", ")));
            }
        }
    }
    if let Some(t) = &b.telemetry {
        let mut parts = Vec::new();
        if let Some(ms) = t.step_ms {
            let src = t.step_metric.as_deref().unwrap_or("metrics");
            parts.push(format!("step_ms={ms:.3} ({src})"));
        }
        if let Some(acc) = t.accepted_per_step {
            parts.push(format!("accepted/step={acc:.3}"));
        }
        if let Some(kv) = t.kv_cache_usage {
            parts.push(format!("kv={:.1}%", kv * 100.0));
        }
        if let Some(p) = t.preemptions {
            parts.push(format!("preemptions={p:.0}"));
        }
        if !parts.is_empty() {
            out.push_str(&format!("telemetry: {}\n", parts.join(", ")));
        }
    }
    out.push_str(
        "means over passes; step ms: the steady window (all streams decoding) over its engine steps, rebuilt from every \
         stream's frames, ex-stall without step gaps over 3x the median; miss %: stream-steps without a frame (text \
         held back), ~ at one stream: gaps of about two steps (a skipped frame or a slow step); decode: per-stream \
         tokens inside the window over its time, median per pass; decode agg: the sum over the concurrent streams; \
         tail %: decode time outside the window; * from whole requests (no usage on every frame): tokens over each \
         stream's steps, decode (n-1)/(t_last-t_first) over each stream, tail included. A flagged shape is decided on \
         decode, never on step time.\n",
    );
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_expired_budget_drops_only_its_own_timeouts() {
        use crate::http::ApiError;
        let http = ApiError::Http { path: "/v1/x".into(), status: 400, category: "c".into(), body: String::new() };
        let (timeout, protocol) = (ApiError::Timeout("t".into()), ApiError::Protocol("p".into()));
        assert!(reported(false, &timeout) && reported(false, &http));
        assert!(!reported(true, &timeout));
        assert!(reported(true, &http) && reported(true, &protocol));
    }

    use super::*;

    #[test]
    fn tags_separate_every_coordinate() {
        let base = tag("s", 1, "decode@c4", 0, 0);
        assert_eq!(base, tag("s", 1, "decode@c4", 0, 0));
        let others = [tag("t", 1, "decode@c4", 0, 0), tag("s", 2, "decode@c4", 0, 0), tag("s", 1, "decode@c8", 0, 0)];
        let others = [others.as_slice(), &[tag("s", 1, "decode@c4", 1, 0), tag("s", 1, "decode@c4", 0, 1)]].concat();
        assert!(others.iter().all(|o| *o != base && o.len() == 16), "{base} {others:?}");
        // The separator keeps ("s", 11) and ("s1", 1) apart.
        assert_ne!(tag("s", 11, "x", 0, 0), tag("s1", 1, "x", 0, 0));
    }

    /// One pass at one stream: `doubles` of `gaps` step gaps nearest twice the median.
    fn lone_pass(doubles: u32, gaps: u32) -> PassStats {
        PassStats {
            window_s: 3.0,
            gaps,
            step_ms: 10.0,
            step_ms_p50: 10.0,
            stalls: 0,
            step_ms_ex_stalls: 10.0,
            clocks: 1,
            missing_frames: 0.0,
            double_gaps: round6(f64::from(doubles) / f64::from(gaps)),
            lone_gaps: Some(gaps),
            bunched: 0.0,
            tokens_per_step: 2.0,
            tokens_per_step_exact: true,
            decode_tok_s_p50: 200.0,
            decode_in_window: true,
            decode_aggregate_tok_s: Some(200.0),
            tail_share: 0.05,
            ttft_s_p50: 0.05,
            gen_tokens: 2 * u64::from(gaps),
            frames: gaps + 1,
            stream_steps: u64::from(gaps),
        }
    }

    #[test]
    fn a_window_under_half_a_streams_steps_is_short() {
        let pass = |gaps: u32, stream_steps: u64, clocks: u32| PassStats {
            gaps,
            stream_steps,
            clocks,
            ..lone_pass(0, gaps.max(1))
        };
        // 16 streams of 1,000 decode steps each: 900 steps together is enough, 300 is not.
        let (long, short) = (pass(900, 16_000, 1), pass(300, 16_000, 1));
        assert!(short_window(&[&long], 16, 0).is_none());
        let (p, share, window, steps) = short_window(&[&long, &short], 16, 0).unwrap();
        assert_eq!((p, window, steps), (1, 300, 1_000));
        assert!((share - 0.3).abs() < 1e-9, "{share}");
        // Two step clocks over one window count their steps per clock: 600 of 1,000.
        assert!(short_window(&[&pass(1_200, 16_000, 2)], 16, 0).is_none());
        // A pass measured before the step clock (no stream steps) is not judged.
        assert!(short_window(&[&pass(10, 0, 1)], 16, 0).is_none());
        // One stream of 40 steps with a window of 18: no window holds its first 16, so 18 of 24 is not short.
        assert!(short_window(&[&pass(18, 40, 1)], 1, 0).is_some());
        assert!(short_window(&[&pass(18, 40, 1)], 1, 16).is_none());
    }

    #[test]
    fn skipped_frames_are_decided_on_the_pooled_share() {
        // A loaded host's one-stream passes (a live A/A, 277 gaps each): one pass at 1.81 %, the shape at 0.90 %.
        let scattered: Vec<PassStats> = [5, 2, 1, 2].map(|d| lone_pass(d, 277)).into();
        let refs: Vec<&PassStats> = scattered.iter().collect();
        assert!(refs.iter().any(|p| p.double_gaps > DOUBLE_SHARE));
        assert!(!frames_skipped(&refs));
        // A stream that skips in every pass.
        let skipping: Vec<PassStats> = [4, 3, 4, 3].map(|d| lone_pass(d, 277)).into();
        assert!(frames_skipped(&skipping.iter().collect::<Vec<_>>()));
        // No one-stream gaps: nothing to count.
        assert!(!frames_skipped(&[&lone_pass(0, 0)]));
        // Blocks measured before lone_gaps was recorded count every step gap.
        let old = PassStats { lone_gaps: None, ..lone_pass(3, 200) };
        assert_eq!(old.double_gap_counts(), (3.0, 200.0));
    }

    /// The default profile's measure workload is pinned: this slice adds `prompt_set` outside the workload, so the
    /// workload hash of an unchanged profile must stay exactly where it was.
    #[test]
    fn the_default_profiles_measure_workload_sha_is_pinned() {
        use crate::http::{Client, Deadline};
        use crate::schema::TargetProfile;
        let profile: TargetProfile = serde_json::from_value(json!({"model": "m"})).unwrap();
        let client = Client::new("http://127.0.0.1:9/v1", "m", None, 1.0, Deadline::after(1.0)).unwrap();
        let ctx = Ctx::new(client, profile, false, None);
        let kept = crate::bench::prompts_for(&ctx.profile).unwrap();
        let w = crate::bench::fingerprint::measure(&ctx, &kept, ChangeClass::Identical);
        assert_eq!(w.sha256, "sha256:73624569d26d0ab897de9e81ef572f853567c75dfe0ba2c6fd5fc76ec0a9f992");
        let digest = crate::bench::specbench::consumed_sha256(&kept);
        assert_eq!(w.get("prompts.sha256").and_then(|v| v.as_str()), Some(digest.as_str()));
    }

    #[test]
    fn a_dirty_or_unknown_build_proves_nothing() {
        for unproven in ["abc1234-dirty", "unknown", "UNKNOWN", ""] {
            assert!(build_unproven(unproven), "{unproven:?}");
        }
        assert!(!build_unproven("abc1234"));
    }

    #[test]
    fn hashes_ignore_key_order() {
        let a: Value = serde_json::from_str(r#"{"b": 1, "a": {"y": 2, "x": [3, {"q": 1, "p": 0}]}}"#).unwrap();
        let b: Value = serde_json::from_str(r#"{"a": {"x": [3, {"p": 0, "q": 1}], "y": 2}, "b": 1}"#).unwrap();
        assert_eq!(sha256_json(&a), sha256_json(&b));
        assert_ne!(sha256_json(&a), sha256_json(&json!({"b": 1})));
    }

    /// Re-analyses a `--raw-out` file pass by pass with this build's estimator: `SONDE_LLM_REPLAY_FRAMES=<file>
    /// [SONDE_LLM_REPLAY_SKIP=16] cargo test --lib replay_raw_frames -- --ignored --nocapture`.
    #[test]
    #[ignore = "reads the raw frames file named by SONDE_LLM_REPLAY_FRAMES"]
    fn replay_raw_frames() {
        let Some(path) = std::env::var_os("SONDE_LLM_REPLAY_FRAMES") else { return };
        let skip = std::env::var("SONDE_LLM_REPLAY_SKIP").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
        let mut passes: BTreeMap<(String, u64), Vec<Value>> = BTreeMap::new();
        for line in std::fs::read_to_string(path).unwrap().lines() {
            let row: Value = serde_json::from_str(line).unwrap();
            let key = (row["shape"].as_str().unwrap().to_string(), row["pass"].as_u64().unwrap());
            passes.entry(key).or_default().push(row);
        }
        let nums = |v: &Value| -> Vec<f64> { v.as_array().into_iter().flatten().filter_map(Value::as_f64).collect() };
        for ((shape, p), rows) in passes {
            let done: Vec<crate::http::ApiResult<crate::http::Completion>> = rows
                .iter()
                .map(|r| {
                    let frames = nums(&r["frames_s"]);
                    let usage =
                        crate::http::Usage { completion_tokens: r["gen_tokens"].as_u64(), ..Default::default() };
                    Ok(crate::http::Completion {
                        finish: Some("length".into()),
                        done: true,
                        usage: Some(usage),
                        t_submit: r["submit_s"].as_f64().unwrap_or(0.0),
                        step_tokens: nums(&r["step_tokens"]).into_iter().map(|t| t as u64).collect(),
                        frame_times: frames.clone(),
                        step_times: frames,
                        ..Default::default()
                    })
                })
                .collect();
            let max = rows.iter().filter_map(|r| r["gen_tokens"].as_u64()).min().unwrap_or(0);
            match pass::analyze(&done, max, skip, rows.len() as u32) {
                Ok(s) => println!(
                    "{shape} pass {p}: step_ms {} p50 {} ex_stalls {} stalls {} gaps {} clocks {} missing {} double {} \
                     bunched {} tok/step {} decode {} in_window {} tail {}",
                    s.step_ms,
                    s.step_ms_p50,
                    s.step_ms_ex_stalls,
                    s.stalls,
                    s.gaps,
                    s.clocks,
                    s.missing_frames,
                    s.double_gaps,
                    s.bunched,
                    s.tokens_per_step,
                    s.decode_tok_s_p50,
                    s.decode_in_window,
                    s.tail_share
                ),
                Err(e) => println!("{shape} pass {p}: {e}"),
            }
        }
    }

    #[test]
    fn gpu_state_rows() {
        let csv = "0, Example GPU, 32607, 575.00, 312.40, 61, 2805, 14001, 0x0000000000000004\n\
                   1, Example GPU, 32607, [N/A], [N/A], 40, 210, 405, [N/A]\n";
        let g = parse_gpu_state(csv).unwrap();
        assert_eq!((g[0].0.vram_mib, g[0].0.power_limit_w), (32607, Some(575.0)));
        let s = &g[0].1;
        assert_eq!(
            (s.index, s.power_draw_w, s.temperature_c, s.sm_clock_mhz),
            (0, Some(312.4), Some(61.0), Some(2805.0))
        );
        assert_eq!(s.throttle_reasons.as_deref(), Some("0x0000000000000004"));
        assert_eq!((g[1].1.power_limit_w, g[1].1.throttle_reasons.as_deref()), (None, None));
        assert!(parse_gpu_state("0, x, 1\n").is_err());
    }

    #[test]
    fn gpu_link_rows_fill_only_their_own_fields() {
        let state = "0, Example GPU, 32607, 575.00, 312.40, 61, 2805, 14001, 0x0000000000000004\n\
                     1, Example GPU, 32607, 600.00, 300.10, 60, 2805, 14001, [Not Supported]\n";
        let fresh = || parse_gpu_state(state).unwrap();
        // Any bracketed non-value is unknown, as [N/A] always was.
        assert_eq!(fresh()[1].1.throttle_reasons, None);
        let mut g = fresh();
        // Listed in reverse: rows join by index, not by order.
        let link = "1, GPU-1a, 00000000:03:00.0, [N/A], [Not Supported], [N/A], [Not Supported]\n\
                    0, GPU-0a, 00000000:01:00.0, 500.10.01, P1, 5, 8\n";
        add_links(&mut g, link).unwrap();
        assert_eq!(
            (g[0].0.uuid.as_deref(), g[0].0.pci_bus_id.as_deref(), g[1].0.uuid.as_deref()),
            (Some("GPU-0a"), Some("00000000:01:00.0"), Some("GPU-1a"))
        );
        let s = &g[0].1;
        assert_eq!(
            (s.driver.as_deref(), s.pstate.as_deref(), s.pcie_gen, s.pcie_width),
            (Some("500.10.01"), Some("P1"), Some(5), Some(8))
        );
        let s = &g[1].1;
        assert_eq!((s.driver.as_deref(), s.pstate.as_deref(), s.pcie_gen, s.pcie_width), (None, None, None, None));
        // The state query's evidence is untouched.
        let old = fresh();
        assert_eq!(
            (g[0].1.power_limit_w, &g[0].1.throttle_reasons, g[0].0.vram_mib),
            (old[0].1.power_limit_w, &old[0].1.throttle_reasons, old[0].0.vram_mib)
        );
        // Error text instead of rows (a field nvidia-smi rejects), another GPU count, a short row: nothing changes.
        for bad in [
            "Field \"driver_version\" is not a valid field to query.\n",
            "0, GPU-0a, 00000000:01:00.0, 500.10.01, P1, 5, 8\n",
            "0, GPU-0a, 00000000:01:00.0, 500.10.01, P1, 5, 8\n1, GPU-1a, 00000000:03:00.0\n",
            // The right count, but another GPU or the same one twice.
            "0, GPU-0a, 00000000:01:00.0, 500.10.01, P1, 5, 8\n2, GPU-2a, 00000000:04:00.0, 500.10.01, P1, 5, 8\n",
            "0, GPU-0a, 00000000:01:00.0, 500.10.01, P1, 5, 8\n0, GPU-0a, 00000000:01:00.0, 500.10.01, P1, 5, 8\n",
        ] {
            let mut g = fresh();
            assert!(add_links(&mut g, bad).is_err(), "{bad}");
            assert_eq!(g, fresh());
        }
    }

    #[test]
    fn toggle_arm_specs_parse_and_reject() {
        assert_eq!(
            parse_toggle_arms(&["a=1,b=2".into()]).unwrap(),
            vec![("a".into(), "1".into()), ("b".into(), "2".into())]
        );
        assert_eq!(
            parse_toggle_arms(&["a=1".into(), " b = 2 ".into()]).unwrap(),
            vec![("a".into(), "1".into()), ("b".into(), "2".into())]
        );
        assert!(parse_toggle_arms(&["a=1".into(), "a=2".into()]).unwrap_err().contains("twice"));
        assert!(parse_toggle_arms(&["novalue".into()]).unwrap_err().contains("NAME=VAL"));
        assert!(parse_toggle_arms(&["bad name=1".into()]).unwrap_err().contains("letters"));
    }

    #[test]
    fn inboot_steps_alternate_one_candidate_and_share_a_side_for_a_matrix() {
        use crate::stats::rule::{ArmOrder, pair_order};
        let seed = "s";
        for block in 0..4u32 {
            let steps = inboot_steps(seed, block, "base", &["candidate".into()]);
            assert!(steps.iter().all(|s| s.measure), "{steps:?}");
            assert_eq!(steps.len(), 2, "{steps:?}");
            let base_first = pair_order(seed, block as usize) == ArmOrder::BaseFirst;
            if base_first {
                assert_eq!((steps[0].arm.as_str(), steps[1].arm.as_str()), ("base", "candidate"));
            } else {
                assert_eq!((steps[0].arm.as_str(), steps[1].arm.as_str()), ("candidate", "base"));
            }
        }
        let matrix = inboot_steps(seed, 0, "base", &["a".into(), "b".into()]);
        assert_eq!(matrix.iter().filter(|s| s.measure && s.arm == "base").count(), 1);
        assert!(matrix.iter().any(|s| !s.measure && s.arm == "base"));
        let base_at = matrix.iter().position(|s| s.measure && s.arm == "base").unwrap();
        let cand_at: Vec<usize> =
            matrix.iter().enumerate().filter(|(_, s)| s.candidate && s.measure).map(|(i, _)| i).collect();
        assert_eq!(cand_at.len(), 2);
        assert!(cand_at.iter().all(|i| *i < base_at) || cand_at.iter().all(|i| *i > base_at), "{matrix:?}");
    }

    #[test]
    fn short_overlap_note_fires_only_for_a_short_concurrent_window() {
        assert!(short_overlap_note("s", 1, &[1.0], 5.0).is_none());
        assert!(short_overlap_note("s", 2, &[1.0], 0.0).is_none());
        assert!(short_overlap_note("s", 2, &[6.0], 5.0).is_none());
        let n = short_overlap_note("decode@c2", 2, &[6.0, 1.0], 5.0).unwrap();
        assert!(n.contains("increase answer_tokens"), "{n}");
        assert!(n.contains("1.000"), "{n}");
    }
}
