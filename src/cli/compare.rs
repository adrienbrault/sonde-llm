//! Measure, screen, verdict, score, plan, and profile CLI handlers.

use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Args, Subcommand};
use serde_json::json;
use sonde_llm::bench::receipt::Recipe;
use sonde_llm::http::Deadline;
use sonde_llm::schema::GateReport;

use super::{ProfileArgs, Target, context, load_profile, read_json, read_receipt, write_json};

#[derive(Args)]
pub(crate) struct MeasureCmdArgs {
    #[command(flatten)]
    pub(super) target: Target,
    /// With --block, fixes every prompt: the same seed and block send byte-identical prompts in both arms.
    #[arg(long)]
    pub(super) seed: String,
    /// The block's index; blocks with different indexes share no prompt prefix. With --inboot-pairs, the first
    /// pair's index (default 0).
    #[arg(long, required_unless_present = "inboot_pairs")]
    pub(super) block: Option<u32>,
    /// The arm's label, e.g. base or candidate. Not used with --inboot-pairs (use --base-arm / --candidate-arm).
    #[arg(long, required_unless_present = "inboot_pairs", conflicts_with = "inboot_pairs")]
    pub(super) arm: Option<String>,
    /// Run N interleaved OFF/ON pairs against one already-running server without restarting or re-priming,
    /// stamping every block with one shared boot_id and `inboot: true`. Writes <base>-b<k>.json and
    /// <candidate>-b<k>.json into --run-dir in the seed's randomized pair order.
    #[arg(long, value_name = "N", requires = "run_dir", conflicts_with = "receipt_out")]
    pub(super) inboot_pairs: Option<usize>,
    /// Base (OFF) arm label for --inboot-pairs.
    #[arg(long, default_value = "base")]
    pub(super) base_arm: String,
    /// Candidate (ON) arm label for --inboot-pairs.
    #[arg(long, default_value = "candidate")]
    pub(super) candidate_arm: String,
    /// Write --off-val / --on-val to this file before each arm's block in --inboot-pairs.
    #[arg(long, requires = "inboot_pairs", conflicts_with = "toggle_cmd")]
    pub(super) toggle_file: Option<PathBuf>,
    /// Run `sh -c CMD` (with SONDE_ARM, SONDE_VAL, SONDE_BLOCK) before each arm's block in --inboot-pairs.
    #[arg(long, requires = "inboot_pairs", conflicts_with = "toggle_file")]
    pub(super) toggle_cmd: Option<String>,
    /// Value written or passed in SONDE_VAL for the base (OFF) arm in --inboot-pairs.
    #[arg(long, default_value = "0")]
    pub(super) off_val: String,
    /// Value written or passed in SONDE_VAL for the candidate (ON) arm in --inboot-pairs.
    #[arg(long, default_value = "1")]
    pub(super) on_val: String,
    /// Reuse the first pair's prompt prefix across --inboot-pairs (the default), so a deep-context KV cache stays
    /// warm across OFF/ON toggles. Block numbers on disk still advance.
    #[arg(long, action = clap::ArgAction::SetTrue, requires = "inboot_pairs", conflicts_with = "no_reuse_prefix")]
    pub(super) reuse_prefix: bool,
    /// Give each --inboot-pairs pair its own prompt prefix (the block index), which drops a deep-context KV cache
    /// between pairs.
    #[arg(long, action = clap::ArgAction::SetTrue, requires = "inboot_pairs")]
    pub(super) no_reuse_prefix: bool,
    /// Candidate levers for one boot, comma-separated `NAME=VAL`. Each lever is interleaved with the base arm.
    #[arg(long, value_name = "NAME=VAL[,NAME=VAL...]", requires = "inboot_pairs")]
    pub(super) toggle_matrix: Option<String>,
    /// One candidate lever `NAME=VAL` for --inboot-pairs. Repeatable. Combined with --toggle-matrix.
    #[arg(long, value_name = "NAME=VAL", requires = "inboot_pairs")]
    pub(super) toggle_arm: Vec<String>,
    /// Toggle value for the base arm when --toggle-matrix or --toggle-arm is set. Default: --off-val.
    #[arg(long, requires = "inboot_pairs")]
    pub(super) toggle_base: Option<String>,
    /// Warn when a concurrent shape's steady decode overlap is shorter than this many seconds (`0` disables).
    #[arg(long, default_value_t = 5.0)]
    pub(super) min_overlap_s: f64,
    /// Atomically rewrite this JSON file after each shape, or after each in-boot pair.
    #[arg(long, value_name = "PATH")]
    pub(super) status_file: Option<PathBuf>,
    /// Scrape Prometheus /metrics before and after each block to record step_ms, accepted_per_step,
    /// kv_cache_usage and preemptions in the block receipt.
    #[arg(long)]
    pub(super) telemetry: bool,
    /// Explicit Prometheus /metrics URL (implies --telemetry); default <server root>/metrics.
    #[arg(long)]
    pub(super) metrics_url: Option<String>,
    /// Optional white-box profile hook invoked before/after each measured shape (`SONDE_PHASE=before|after`,
    /// `SONDE_SHAPE`, `SONDE_ARM`, `SONDE_BLOCK`, `SONDE_OUT_DIR`); attaches `$SONDE_OUT_DIR/profile-summary.json`
    /// to the shape receipt when written.
    #[arg(long, value_name = "CMD")]
    pub(super) profile_hook: Option<String>,
    /// Run `sh -c CMD` before each measured shape (`SONDE_SHAPE_ID`, `SONDE_CONCURRENCY`,
    /// `SONDE_CONTEXT_TOKENS`, `SONDE_ARM`, `SONDE_BLOCK`, `SONDE_PHASE=pre`).
    #[arg(long, value_name = "CMD")]
    pub(super) pre_shape_cmd: Option<String>,
    /// Run `sh -c CMD` after each measured shape (`SONDE_PHASE=post`, even on shape request errors).
    #[arg(long, value_name = "CMD")]
    pub(super) post_shape_cmd: Option<String>,
    /// Scan this directory for `.json` / `.json.gz` Chrome-trace files after measurement and reduce them.
    #[arg(long, value_name = "DIR")]
    pub(super) profile_trace_dir: Option<PathBuf>,
    /// Kernel classification preset for --profile-trace-dir (`default`, `moe-sm80`, `moe-sm120`, `dense-cuda`).
    #[arg(long, value_name = "NAME", default_value = "default")]
    pub(super) profile_reduce_preset: String,
    /// Write the reduced GPU profile JSON (`sonde-llm/profile-reduce/v1`) here when --profile-trace-dir is set.
    #[arg(long, value_name = "FILE")]
    pub(super) profile_reduce_out: Option<PathBuf>,
    /// What the change may move, named before the data: `identical` (one prompt set per block; decided on step
    /// time), `numerics` (new prompts per pass; decided on decode rate), or `kernel` (a kernel or graph change: one
    /// prompt set per block, step time decides, tokens per step reported apart, and verdict --kl-report gates PASS).
    #[arg(long)]
    pub(super) class: sonde_llm::bench::receipt::ChangeClass,
    /// The serving boot's identity; default the server's process_start_time_seconds when it exports one.
    #[arg(long)]
    pub(super) boot_id: Option<String>,
    /// Recipe name recorded in the receipt.
    #[arg(long)]
    pub(super) recipe_name: Option<String>,
    /// Image reference as served.
    #[arg(long)]
    pub(super) image: Option<String>,
    /// The exact image measured (`sha256:...`), part of the block's comparability key. `--image-id` is the same flag.
    #[arg(long, alias = "image-id")]
    pub(super) image_digest: Option<String>,
    /// Hardware fact for the receipt; repeatable.
    #[arg(long)]
    pub(super) hardware_note: Vec<String>,
    /// Write the block receipt here, overwriting any file; one of --receipt-out (`--out` / `--json-out`) or --run-dir.
    #[arg(long, aliases = ["out", "json-out"], conflicts_with = "run_dir", required_unless_present = "run_dir")]
    pub(super) receipt_out: Option<PathBuf>,
    /// Write the block to DIR/<arm>-b<N>.json and refuse, before any request, a block of another tool build, seed,
    /// class, shapes/verdict/request hash or prompt set already in DIR (and an existing file without --force);
    /// one of --run-dir or --receipt-out.
    #[arg(long, value_name = "DIR", conflicts_with = "receipt_out", required_unless_present = "receipt_out")]
    pub(super) run_dir: Option<PathBuf>,
    /// The run id recorded in the block (letters, digits, `.`, `_`, `+`, `-`); default the run directory's name.
    #[arg(long, value_name = "ID")]
    pub(super) run: Option<String>,
    /// Overwrite this block's file in --run-dir (the other blocks are still compared).
    #[arg(long, requires = "run_dir")]
    pub(super) force: bool,
    /// Also write every timed output frame as JSONL (one line per request).
    #[arg(long)]
    pub(super) raw_out: Option<PathBuf>,
    /// Target relative standard error (e.g. `0.005` = 0.5%) for adaptive pass stopping: stops remaining redundant
    /// passes on a clean shape once >=2 passes meet `RSE(step_ms) <= FRAC` (noisy shapes still run all passes).
    #[arg(long, value_name = "FRAC")]
    pub(super) target_rse: Option<f64>,
    /// Hard wall-clock seconds; default 15 min.
    #[arg(long)]
    pub(super) budget: Option<f64>,
}

#[derive(Args)]
pub(crate) struct VerdictCmdArgs {
    /// Block receipts of both arms, in any order.
    #[arg(required_unless_present_any = ["seed", "run_dir"], conflicts_with = "run_dir")]
    pub(super) blocks: Vec<PathBuf>,
    /// Before any block: print the first pair's arm order for this seed (exit 3).
    #[arg(long, conflicts_with = "blocks")]
    pub(super) seed: Option<String>,
    /// Read DIR/<base>-b<N>.json and DIR/<candidate>-b<N>.json instead of naming files (labels from --base and
    /// --candidate; default base and candidate).
    #[arg(long, value_name = "DIR", conflicts_with_all = ["blocks", "seed"], required_unless_present_any = ["blocks", "seed"])]
    pub(super) run_dir: Option<PathBuf>,
    /// The base arm's label; the blocks' other label is the candidate.
    #[arg(long, alias = "baseline", default_value = "base")]
    pub(crate) base: String,
    /// The candidate arm's label: named in the first pair's order (default `candidate`); with blocks, theirs must
    /// match it.
    #[arg(long)]
    pub(super) candidate: Option<String>,
    /// The arms' shared request extras may differ: the arm switch is a request field.
    #[arg(long)]
    pub(super) allow_request_diff: bool,
    /// Accept blocks without GPU state; the arms' power caps and clock throttling then go unchecked.
    #[arg(long)]
    pub(super) waive_gpu_state: bool,
    /// Blocks that carry no boot id ran on the boot of the others: both arms in one process.
    #[arg(long, conflicts_with = "assume_different_boots")]
    pub(super) assume_same_boot: bool,
    /// Blocks that carry no boot id ran one boot per arm.
    #[arg(long)]
    pub(super) assume_different_boots: bool,
    /// Use the tighter in-boot sequential noise model (min_pairs = 2, no cross-boot floor); auto-detected when
    /// all blocks carry `inboot: true`.
    #[arg(long, conflicts_with = "assume_different_boots")]
    pub(super) inboot: bool,
    /// Override the deciding metric (e.g. `step-ms` or `engine-step-ms` to decide directly on step time without
    /// speculative acceptance variance masking wins).
    #[arg(long, value_enum, conflicts_with = "seed")]
    pub(super) metric: Option<sonde_llm::bench::verdict::MetricOverride>,
    /// Read the blocks as a regression guard even under a flatness rule: every margin at least 4 %; under `class
    /// identical`, step time decides and tokens per step / decode rate refuse a PASS only on a credible loss; under
    /// `class numerics`, per-stream decode rate decides directly; under `class kernel`, step time decides, tokens
    /// per step is reported apart, and decode rate refuses a PASS only on a credible loss.
    #[arg(long, conflicts_with = "seed")]
    pub(crate) guard: bool,
    /// A judged KL comparison (`kl compare` / `kl score --json-out`) to show beside the outcome; class `kernel`
    /// needs one re-judged from its metrics against declared thresholds (status labels are not evidence) and whose
    /// candidate image digest is on every paired candidate block.
    #[arg(long, conflicts_with = "seed")]
    pub(super) kl_report: Option<PathBuf>,
    /// Also write the verdict as Markdown (`--markdown` is the same flag).
    #[arg(long, alias = "markdown")]
    pub(super) markdown_out: Option<PathBuf>,
    /// Also write the verdict as JSON.
    #[arg(long)]
    pub(super) json_out: Option<PathBuf>,
}

#[derive(Args)]
pub(crate) struct ScoreCmdArgs {
    /// Block receipts of both arms, in any order.
    #[arg(required_unless_present_any = ["run_dir", "qualify_base"], conflicts_with_all = ["run_dir", "qualify_base"])]
    pub(super) blocks: Vec<PathBuf>,
    /// Read DIR/<base>-b<N>.json and DIR/<candidate>-b<N>.json instead of naming files.
    #[arg(long, value_name = "DIR", conflicts_with_all = ["blocks", "qualify_base"], required_unless_present_any = ["blocks", "qualify_base"])]
    pub(super) run_dir: Option<PathBuf>,
    /// The base arm's label; the blocks' other label is the candidate.
    #[arg(long, alias = "baseline", default_value = "base")]
    pub(crate) base: String,
    /// The candidate arm's label: named in `next` (default `candidate`); with blocks, theirs must match it.
    #[arg(long)]
    pub(super) candidate: Option<String>,
    /// Private workload profile (`sonde-llm/workload/v1`): exact shape IDs to baseline request-seconds per
    /// baseline request-hour.
    #[arg(long, value_name = "PATH")]
    pub(super) workload: PathBuf,
    /// The arms' shared request extras may differ: the arm switch is a request field.
    #[arg(long)]
    pub(super) allow_request_diff: bool,
    /// Accept blocks without GPU state; the arms' power caps and clock throttling then go unchecked.
    #[arg(long)]
    pub(super) waive_gpu_state: bool,
    /// Blocks that carry no boot id ran on the boot of the others: both arms in one process.
    #[arg(long, conflicts_with = "assume_different_boots")]
    pub(super) assume_same_boot: bool,
    /// Blocks that carry no boot id ran one boot per arm.
    #[arg(long)]
    pub(super) assume_different_boots: bool,
    /// Read the blocks as a regression guard even under a flatness rule (same forward as `verdict --guard`).
    #[arg(long)]
    pub(super) guard: bool,
    /// A judged KL comparison to show beside the outcome, and to gate a class `kernel` PASS (as `verdict`).
    #[arg(long)]
    pub(super) kl_report: Option<PathBuf>,
    /// Two non-measure receipts for the old-receipt path: the result is `not_decidable` (exit 2), never a score.
    #[arg(long, value_name = "PATH", requires = "qualify_candidate", conflicts_with_all = ["blocks", "run_dir"])]
    pub(super) qualify_base: Option<PathBuf>,
    /// The candidate's non-measure receipt, with --qualify-base.
    #[arg(long, value_name = "PATH", requires = "qualify_base", conflicts_with_all = ["blocks", "run_dir"])]
    pub(super) qualify_candidate: Option<PathBuf>,
    /// Also write the workload score as Markdown (`--markdown` is the same flag).
    #[arg(long, alias = "markdown")]
    pub(super) markdown_out: Option<PathBuf>,
    /// Also write the workload score as JSON.
    #[arg(long)]
    pub(super) json_out: Option<PathBuf>,
    /// Write workload-score.json, workload-score.md and the exact workload bytes to DIR; refuses an existing score
    /// receipt of another profile sha256 unless --force, which records reweighted_from.
    #[arg(long, value_name = "DIR")]
    pub(super) out: Option<PathBuf>,
    /// Overwrite a score receipt of another profile, recording `reweighted_from`.
    #[arg(long, requires = "out")]
    pub(super) force: bool,
}

#[derive(Args)]
pub(crate) struct PlanArgs {
    /// The profile the run will measure under: its bench.shapes, bench.verdict (boot floors) and request extras.
    #[arg(long)]
    pub(super) profile: PathBuf,
    /// Private workload profile (`sonde-llm/workload/v1`): exact shape-ID weights, objective and margin.
    #[arg(long, value_name = "PATH")]
    pub(super) workload: PathBuf,
    /// The base arm's label, as `measure --arm` will write it.
    #[arg(long)]
    pub(super) base: String,
    /// The candidate arm's label.
    #[arg(long)]
    pub(super) candidate: String,
    /// `improvement` or `rebase`: must be the workload profile's, which score reads.
    #[arg(long, value_parser = parse_objective)]
    pub(super) objective: sonde_llm::bench::score::Objective,
    /// The rebase margin; when given, it must equal the workload profile's.
    #[arg(long, value_name = "S")]
    pub(super) margin_s_per_request_hour: Option<f64>,
    /// `same-boot` (a runtime switch, no floor) or `one-boot-per-arm` (a floor bound to each shape).
    #[arg(long)]
    pub(super) boot_layout: sonde_llm::bench::plan::Layout,
    /// The time the first look may take; its known part past this is `over_budget`.
    #[arg(long)]
    pub(super) budget_minutes: f64,
    /// The run's `measure --seed`: it fixes the arm order of every block.
    #[arg(long)]
    pub(super) seed: String,
    /// A cell's three independent axes: prompts fixed|fresh|frozen, cache warm|cold|append, statistic
    /// step_ms_ex_stalls|decode_tok_s|ttft_s_p50|prefill_tok_s. Repeatable, one per shape.
    #[arg(long = "cell", value_name = "SHAPE=PROMPTS,CACHE,STATISTIC", required = true)]
    pub(super) cells: Vec<sonde_llm::bench::plan::CellRequest>,
    /// The class of fixed-prompt cells: identical or kernel (fresh prompts are numerics).
    #[arg(long)]
    pub(super) fixed_class: Option<sonde_llm::bench::receipt::ChangeClass>,
    /// The base build's image (`sha256:...`), which a floor's binding must name; else the base evidence's.
    #[arg(long)]
    pub(super) base_image_digest: Option<String>,
    /// A boot log or `boot-audit --json-out` of an arm: only its ready_s (a lower bound) is read. Repeatable.
    #[arg(long = "boot-audit", value_name = "ARM=FILE")]
    pub(super) boot_audits: Vec<String>,
    /// A declared cost in seconds: boot.ARM, switch or restore. Repeatable; unnamed costs stay unknown.
    #[arg(long = "cost", value_name = "NAME=SECONDS")]
    pub(super) costs: Vec<String>,
    /// Measure block receipts or legacy pairs, read-only: a file, or a directory's *.json (at least one). Repeatable.
    #[arg(long = "evidence", value_name = "DIR|FILE")]
    pub(super) evidence: Vec<PathBuf>,
    /// The plausible effect on a shape, as ln(candidate / base) speed (positive: faster), for ranking. Repeatable.
    #[arg(long = "assume", value_name = "SHAPE=LOG_RATIO")]
    pub(super) assume: Vec<String>,
    /// A shape kept in the plan whatever its weight or cost (`guard: true` in plan.json; not `verdict --guard`).
    /// Repeatable.
    #[arg(long = "keep", value_name = "SHAPE")]
    pub(super) keep: Vec<String>,
    /// The plan's timestamp (RFC 3339); default now. The only clock the plan reads: give it for byte-identical output.
    #[arg(long, value_name = "RFC3339")]
    pub(super) created_utc: Option<String>,
    /// Writes DIR/plan.json and DIR/plan.md.
    #[arg(long, value_name = "DIR")]
    pub(super) out: PathBuf,
}

fn parse_objective(s: &str) -> Result<sonde_llm::bench::score::Objective, String> {
    use sonde_llm::bench::score::Objective;
    match s {
        "improvement" => Ok(Objective::Improvement),
        "rebase" => Ok(Objective::Rebase),
        _ => Err(format!("{s:?} is neither improvement nor rebase")),
    }
}

/// `NAME=VALUE` pairs of a repeatable flag; the name ends at the first `=`, so a file path may hold one.
fn pairs<T: std::str::FromStr>(flag: &str, raw: &[String]) -> anyhow::Result<Vec<(String, T)>> {
    let bad = |r: &String| sonde_llm::schema::config_err(format!("--{flag} {r:?}: expected NAME=VALUE"));
    raw.iter()
        .map(|r| {
            let (k, v) = r.split_once('=').ok_or_else(|| bad(r))?;
            Ok((k.to_string(), v.parse().map_err(|_| bad(r))?))
        })
        .collect()
}

pub(super) fn run_plan(a: PlanArgs) -> anyhow::Result<i32> {
    use sonde_llm::bench::plan;
    use sonde_llm::schema::config_err;
    let read = |p: &Path| std::fs::read(p).map_err(|e| config_err(format!("{}: {e}", p.display())));
    let profile_bytes = read(&a.profile)?;
    let profile = load_profile(&ProfileArgs { profile: Some(a.profile.clone()), ..Default::default() }, None)?
        .expect("a profile path was given");
    let (workload, workload_bytes, _) = sonde_llm::bench::score::Profile::read(&a.workload).map_err(config_err)?;
    let mut evidence = Vec::new();
    for path in &a.evidence {
        let mut files = vec![path.clone()];
        if path.is_dir() {
            files = std::fs::read_dir(path)?.filter_map(|e| e.ok().map(|e| e.path())).collect();
            files.retain(|f| f.is_file() && f.extension().is_some_and(|x| x == "json"));
            files.sort();
            if files.is_empty() {
                return Err(config_err(format!("--evidence {}: the directory holds no .json file", path.display())));
            }
        }
        for f in files {
            evidence.push((f.display().to_string(), read(&f)?));
        }
    }
    let mut boot_audits = Vec::new();
    for (arm, file) in pairs::<PathBuf>("boot-audit", &a.boot_audits)? {
        boot_audits.push((arm, read(&file)?));
    }
    let created_utc = match a.created_utc {
        Some(t) => chrono::DateTime::parse_from_rfc3339(&t)
            .map_err(|e| config_err(format!("--created-utc {t:?}: {e}")))?
            .with_timezone(&chrono::Utc),
        None => chrono::Utc::now(),
    };
    let inputs = plan::PlanInputs {
        profile,
        profile_bytes,
        workload,
        workload_bytes,
        base: a.base,
        candidate: a.candidate,
        objective: a.objective,
        margin_s_per_request_hour: a.margin_s_per_request_hour,
        layout: a.boot_layout,
        budget_minutes: a.budget_minutes,
        seed: a.seed,
        cells: a.cells,
        fixed_class: a.fixed_class,
        base_image_digest: a.base_image_digest,
        boot_audits,
        costs: pairs("cost", &a.costs)?,
        evidence,
        assume: pairs("assume", &a.assume)?,
        keep: a.keep,
        created_utc: created_utc.to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
    };
    let (json, readiness) = plan::plan(&inputs).map_err(config_err)?;
    let markdown = plan::to_markdown(&json);
    write_json(&a.out.join("plan.json"), &json)?;
    std::fs::write(a.out.join("plan.md"), &markdown)?;
    print!("{markdown}");
    println!("plan: {}", a.out.join("plan.json").display());
    Ok(readiness.exit_code())
}

pub(crate) struct ScoreArgs {
    pub(super) blocks: Vec<PathBuf>,
    pub(super) run_dir: Option<PathBuf>,
    pub(super) base: String,
    pub(super) candidate: Option<String>,
    pub(super) workload: PathBuf,
    pub(super) allow_request_diff: bool,
    pub(super) waive_gpu_state: bool,
    pub(super) assume: Option<sonde_llm::bench::verdict::BootAssumption>,
    pub(super) guard: bool,
    pub(super) kl_report: Option<PathBuf>,
    pub(super) qualify_base: Option<PathBuf>,
    pub(super) qualify_candidate: Option<PathBuf>,
    pub(super) json_out: Option<PathBuf>,
    pub(super) markdown_out: Option<PathBuf>,
    pub(super) out: Option<PathBuf>,
    pub(super) force: bool,
}

#[derive(Subcommand)]
pub(crate) enum ProfileCmd {
    /// Reduce one or more Kineto / Chrome-trace `.json` / `.json.gz` files (or directories of them) into GPU kernel
    /// bucket, timeline (active union, idle gap, DtoH syncs), and top-kernel tables.
    ///
    /// `--preset` selects `default`, `moe-sm80`, `moe-sm120`, or `dense-cuda`. `--buckets` reads a custom JSON array.
    /// Without either, the legacy generic rules are used. `--json-out` includes per-bucket `us`, `pct`, `count`, and
    /// `top_kernels` (the three longest kernels in that bucket).
    Reduce {
        /// Chrome-trace `.json` / `.json.gz` files or directories to aggregate (pass `-` to stream plain or gzip JSON
        /// from stdin).
        #[arg(required = true)]
        traces: Vec<PathBuf>,
        /// Built-in architecture map: `default`, `moe-sm80`, `moe-sm120`, or `dense-cuda`.
        #[arg(
            long,
            value_name = "NAME",
            conflicts_with_all = ["rules", "buckets"],
            value_parser = ["default", "moe-sm80", "moe-sm120", "dense-cuda"]
        )]
        preset: Option<String>,
        /// Custom buckets JSON: `[{"bucket": name, "patterns": [regex, ...]}]` in priority order (first match wins).
        #[arg(long, value_name = "FILE", conflicts_with_all = ["rules", "preset"])]
        buckets: Option<PathBuf>,
        /// Legacy regex rules JSON (`[{"bucket": "...", "pattern": "..."}]` or `{"rules": [...]}`).
        #[arg(long, value_name = "FILE")]
        rules: Option<PathBuf>,
        /// Override step count for ms/step normalization (default: auto-detected from ProfilerStep events).
        #[arg(long)]
        steps: Option<u64>,
        /// Also write the structured profile summary (`sonde-llm/profile-reduce/v1`) as JSON (`--out` is the same flag).
        #[arg(long, alias = "out", value_name = "FILE")]
        json_out: Option<PathBuf>,
        /// Also write the Markdown summary here (`--markdown` is the same flag).
        #[arg(long, alias = "markdown", value_name = "FILE")]
        markdown_out: Option<PathBuf>,
    },
    /// Compare two `profile reduce --json-out` reports side by side (step time, GPU timeline, bucket deltas, top kernel movers).
    Diff {
        /// Baseline `profile-reduce/v1` JSON report.
        base: PathBuf,
        /// Candidate `profile-reduce/v1` JSON report.
        candidate: PathBuf,
        /// Also write the structured diff (`sonde-llm/profile-diff/v1`) as JSON (`--out` is the same flag).
        #[arg(long, alias = "out", value_name = "FILE")]
        json_out: Option<PathBuf>,
        /// Also write the Markdown diff here (`--markdown` is the same flag).
        #[arg(long, alias = "markdown", value_name = "FILE")]
        markdown_out: Option<PathBuf>,
    },
    /// Replay Kineto / Chrome-trace multi-stream GPU timelines to separate exposed (critical-path) vs overlapped
    /// (hidden) time, detect cross-stream launch-queue / SM starvation, and estimate wall-time impact under `--scale`
    /// and `--delta` kernel perturbations.
    WhatIf {
        /// Chrome-trace `.json` / `.json.gz` files or directories to replay (pass `-` for stdin).
        #[arg(required = true)]
        traces: Vec<PathBuf>,
        /// Multiply matching kernel durations by a factor, repeatable (e.g. `--scale "nccl|allreduce=0.5"`).
        #[arg(long = "scale", value_name = "REGEX=FACTOR")]
        scales: Vec<String>,
        /// Add a signed per-call duration delta to matching kernels, repeatable (e.g. `--delta "quant_local=+15us"`).
        #[arg(long = "delta", value_name = "REGEX=±Nus|ms")]
        deltas: Vec<String>,
        /// Built-in architecture map: `default`, `moe-sm80`, `moe-sm120`, or `dense-cuda`.
        #[arg(
            long,
            value_name = "NAME",
            conflicts_with_all = ["rules", "buckets"],
            value_parser = ["default", "moe-sm80", "moe-sm120", "dense-cuda"]
        )]
        preset: Option<String>,
        /// Custom buckets JSON: `[{"bucket": name, "patterns": [regex, ...]}]` in priority order (first match wins).
        #[arg(long, value_name = "FILE", conflicts_with_all = ["rules", "preset"])]
        buckets: Option<PathBuf>,
        /// Legacy regex rules JSON (`[{"bucket": "...", "pattern": "..."}]` or `{"rules": [...]}`).
        #[arg(long, value_name = "FILE")]
        rules: Option<PathBuf>,
        /// Override step count for ms/step normalization (default: auto-detected from ProfilerStep events).
        #[arg(long)]
        steps: Option<u64>,
        /// Minimum cross-stream launch-queue wait (microseconds) flagged as potential SM starvation.
        #[arg(long, value_name = "US", default_value_t = sonde_llm::profile::what_if::DEFAULT_STARVATION_US)]
        starvation_us: f64,
        /// Also write the structured report (`sonde-llm/profile-what-if/v1`) as JSON (`--out` is the same flag).
        #[arg(long, alias = "out", value_name = "FILE")]
        json_out: Option<PathBuf>,
        /// Also write the ranked Amdahl optimization target queue (`sonde-llm/profile-targets/v1`) as JSON.
        #[arg(long, value_name = "FILE")]
        targets_out: Option<PathBuf>,
        /// Also write the Markdown summary here (`--markdown` is the same flag).
        #[arg(long, alias = "markdown", value_name = "FILE")]
        markdown_out: Option<PathBuf>,
    },
}

pub(super) fn run_profile(cmd: ProfileCmd) -> anyhow::Result<i32> {
    match cmd {
        ProfileCmd::Reduce { traces, preset, buckets, rules, steps, json_out, markdown_out } => {
            let specs = if let Some(path) = buckets {
                sonde_llm::profile::read_buckets(&path).map_err(sonde_llm::schema::config_err)?
            } else if let Some(name) = preset {
                sonde_llm::profile::preset_rules(&name).map_err(sonde_llm::schema::config_err)?
            } else if let Some(path) = rules {
                sonde_llm::profile::read_rules(&path).map_err(sonde_llm::schema::config_err)?
            } else {
                sonde_llm::profile::default_rules()
            };
            let report =
                sonde_llm::profile::reduce_files(&traces, &specs, steps).map_err(sonde_llm::schema::config_err)?;
            let md = report.markdown();
            print!("{md}");
            if let Some(out) = markdown_out {
                if let Some(dir) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
                    std::fs::create_dir_all(dir)?;
                }
                std::fs::write(&out, &md)?;
            }
            if let Some(out) = json_out {
                write_json(&out, &report)?;
            }
            Ok(0)
        }
        ProfileCmd::Diff { base, candidate, json_out, markdown_out } => {
            let b = sonde_llm::profile::read_report(&base).map_err(sonde_llm::schema::config_err)?;
            let c = sonde_llm::profile::read_report(&candidate).map_err(sonde_llm::schema::config_err)?;
            let bl = base.file_stem().and_then(|s| s.to_str()).unwrap_or("base");
            let cl = candidate.file_stem().and_then(|s| s.to_str()).unwrap_or("candidate");
            let diff = sonde_llm::profile::diff_reports(&b, &c, bl, cl);
            let md = diff.markdown();
            print!("{md}");
            if let Some(out) = markdown_out {
                if let Some(dir) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
                    std::fs::create_dir_all(dir)?;
                }
                std::fs::write(&out, &md)?;
            }
            if let Some(out) = json_out {
                write_json(&out, &diff)?;
            }
            Ok(0)
        }
        ProfileCmd::WhatIf {
            traces,
            scales,
            deltas,
            preset,
            buckets,
            rules,
            steps,
            starvation_us,
            json_out,
            targets_out,
            markdown_out,
        } => {
            let specs = if let Some(path) = buckets {
                sonde_llm::profile::read_buckets(&path).map_err(sonde_llm::schema::config_err)?
            } else if let Some(name) = preset {
                sonde_llm::profile::preset_rules(&name).map_err(sonde_llm::schema::config_err)?
            } else if let Some(path) = rules {
                sonde_llm::profile::read_rules(&path).map_err(sonde_llm::schema::config_err)?
            } else {
                sonde_llm::profile::default_rules()
            };
            let mut perts = Vec::with_capacity(scales.len() + deltas.len());
            for s in &scales {
                perts.push(
                    sonde_llm::profile::what_if::Perturbation::parse_scale(s).map_err(sonde_llm::schema::config_err)?,
                );
            }
            for d in &deltas {
                perts.push(
                    sonde_llm::profile::what_if::Perturbation::parse_delta(d).map_err(sonde_llm::schema::config_err)?,
                );
            }
            let report = sonde_llm::profile::what_if::analyze_files(&traces, &specs, steps, &perts, starvation_us)
                .map_err(sonde_llm::schema::config_err)?;
            let md = report.markdown();
            print!("{md}");
            if let Some(out) = markdown_out {
                if let Some(dir) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
                    std::fs::create_dir_all(dir)?;
                }
                std::fs::write(&out, &md)?;
            }
            if let Some(out) = json_out {
                write_json(&out, &report)?;
            }
            if let Some(out) = targets_out {
                write_json(&out, &report.targets_manifest())?;
            }
            Ok(0)
        }
    }
}

pub(crate) struct MeasureArgs {
    pub(super) seed: String,
    pub(super) block: Option<u32>,
    pub(super) arm: Option<String>,
    pub(super) inboot_pairs: Option<usize>,
    pub(super) base_arm: String,
    pub(super) candidate_arm: String,
    pub(super) toggle_file: Option<PathBuf>,
    pub(super) toggle_cmd: Option<String>,
    pub(super) off_val: String,
    pub(super) on_val: String,
    pub(super) reuse_prefix: bool,
    pub(super) no_reuse_prefix: bool,
    pub(super) toggle_matrix: Option<String>,
    pub(super) toggle_arm: Vec<String>,
    pub(super) toggle_base: Option<String>,
    pub(super) min_overlap_s: f64,
    pub(super) status_file: Option<PathBuf>,
    pub(super) telemetry: bool,
    pub(super) metrics_url: Option<String>,
    pub(super) profile_hook: Option<String>,
    pub(super) pre_shape_cmd: Option<String>,
    pub(super) post_shape_cmd: Option<String>,
    pub(super) profile_trace_dir: Option<PathBuf>,
    pub(super) profile_reduce_preset: String,
    pub(super) profile_reduce_out: Option<PathBuf>,
    pub(super) class: sonde_llm::bench::receipt::ChangeClass,
    pub(super) boot_id: Option<String>,
    pub(super) recipe_name: Option<String>,
    pub(super) image: Option<String>,
    pub(super) image_digest: Option<String>,
    pub(super) hardware_note: Vec<String>,
    pub(super) receipt_out: Option<PathBuf>,
    pub(super) run_dir: Option<PathBuf>,
    pub(super) run: Option<String>,
    pub(super) force: bool,
    pub(super) raw_out: Option<PathBuf>,
    pub(super) target_rse: Option<f64>,
    pub(super) budget: Option<f64>,
}

pub(super) async fn run_measure(target: Target, a: MeasureArgs) -> anyhow::Result<i32> {
    let started = Instant::now();
    if a.target_rse.is_some_and(|v| !v.is_finite() || v <= 0.0 || v > 0.25) {
        return Err(sonde_llm::schema::config_err("--target-rse must be in (0, 0.25] (e.g. 0.005 for 0.5%)"));
    }
    if let Some(d) = a.image_digest.as_deref().filter(|d| !sonde_llm::release::is_digest(d)) {
        return Err(sonde_llm::schema::config_err(format!("--image-digest {d} is not sha256:<64 hex>")));
    }
    if a.profile_trace_dir.is_some() {
        sonde_llm::profile::preset_rules(&a.profile_reduce_preset).map_err(sonde_llm::schema::config_err)?;
    }
    let profile = load_profile(&target.profile, target.model.as_deref())?
        .ok_or_else(|| sonde_llm::schema::config_err("measure reads its shapes from a profile: pass --profile"))?;
    // Said before any load: such a shape cannot pass a one-boot-per-arm comparison whatever the blocks show.
    for n in profile.bench.verdict.never_flat() {
        eprintln!("note: {n}");
    }
    if let Some(pairs) = a.inboot_pairs {
        let run_dir =
            a.run_dir.clone().ok_or_else(|| sonde_llm::schema::config_err("--inboot-pairs requires --run-dir"))?;
        let toggle = match (a.toggle_file, a.toggle_cmd) {
            (Some(path), _) => {
                sonde_llm::bench::measure::InbootToggle::File { path, off_val: a.off_val, on_val: a.on_val }
            }
            (_, Some(cmd)) => {
                sonde_llm::bench::measure::InbootToggle::Cmd { cmd, off_val: a.off_val, on_val: a.on_val }
            }
            (None, None) => sonde_llm::bench::measure::InbootToggle::None,
        };
        let mut specs = Vec::new();
        if let Some(m) = a.toggle_matrix.clone() {
            specs.push(m);
        }
        specs.extend(a.toggle_arm.iter().cloned());
        let matrix = sonde_llm::bench::measure::parse_toggle_arms(&specs).map_err(sonde_llm::schema::config_err)?;
        if matrix.iter().any(|(n, _)| n == &a.base_arm) {
            return Err(sonde_llm::schema::config_err(
                "--toggle-arm names the base arm; set its value with --toggle-base",
            ));
        }
        // `--reuse-prefix` is the default whenever `--inboot-pairs` is set; `--no-reuse-prefix` opts out.
        let reuse_prefix = a.reuse_prefix || !a.no_reuse_prefix;
        let pre_opts = sonde_llm::bench::measure::InbootOptions {
            seed: a.seed.clone(),
            start_block: a.block.unwrap_or(0),
            pairs,
            base_arm: a.base_arm.clone(),
            candidate_arm: a.candidate_arm.clone(),
            class: a.class,
            recipe: Recipe::default(),
            hardware_notes: a.hardware_note.clone(),
            boot_id: a.boot_id.clone(),
            run_dir: run_dir.clone(),
            run: a.run.clone(),
            force: a.force,
            toggle: toggle.clone(),
            telemetry: a.telemetry,
            metrics_url: a.metrics_url.clone(),
            profile_hook: a.profile_hook.clone(),
            pre_shape_cmd: a.pre_shape_cmd.clone(),
            post_shape_cmd: a.post_shape_cmd.clone(),
            reuse_prefix,
            matrix,
            toggle_base: a.toggle_base.clone(),
            min_overlap_s: a.min_overlap_s,
            status_file: a.status_file.clone(),
            status_phase: "inboot".into(),
            target_rse: a.target_rse,
        };
        sonde_llm::bench::measure::precheck_inboot(&profile, &pre_opts)?;
        let default_budget = (pairs as f64) * 2.0 * 900.0;
        let (ctx, discovery) =
            context(&target, Some(profile), Deadline::after(a.budget.unwrap_or(default_budget))).await?;
        let Some(ctx) = ctx else {
            let report = GateReport::new("measure", vec![discovery], started.elapsed().as_secs_f64(), false, None);
            print!("{}", report.terminal());
            return Ok(1);
        };
        let opts = sonde_llm::bench::measure::InbootOptions {
            recipe: Recipe {
                name: a.recipe_name.unwrap_or_else(|| ctx.client.model.clone()),
                image: a.image,
                image_digest: a.image_digest,
                variant: ctx.profile.variant.clone(),
                ..Default::default()
            },
            ..pre_opts
        };
        let runs = sonde_llm::bench::measure::run_inboot(&ctx, &opts).await?;
        let mut ok = true;
        for (path, run) in &runs {
            let block = run.block();
            println!("=== {} block {} ===", block.arm, block.block);
            print!("{}", sonde_llm::bench::measure::terminal(block));
            for n in &run.receipt.notes {
                println!("note: {n}");
            }
            println!("receipt: {}", path.display());
            if !block.shapes.iter().all(|s| s.summary.is_some() && s.void.is_none()) {
                ok = false;
            }
        }
        maybe_reduce_profile_traces(
            a.profile_trace_dir.as_deref(),
            &a.profile_reduce_preset,
            a.profile_reduce_out.as_deref(),
        )?;
        return Ok(if ok { 0 } else { 1 });
    }
    let block_idx = a.block.ok_or_else(|| sonde_llm::schema::config_err("measure needs --block"))?;
    let arm = a.arm.ok_or_else(|| sonde_llm::schema::config_err("measure needs --arm"))?;
    // A run directory is checked against the blocks already in it before discovery: a refusal costs no GPU time.
    let pre = sonde_llm::bench::measure::MeasureOptions {
        seed: a.seed.clone(),
        block: block_idx,
        arm: arm.clone(),
        class: a.class,
        run_dir: a.run_dir.clone(),
        run: a.run.clone(),
        force: a.force,
        ..Default::default()
    };
    sonde_llm::bench::measure::precheck(&profile, &pre)?;
    let (ctx, discovery) = context(&target, Some(profile), Deadline::after(a.budget.unwrap_or(900.0))).await?;
    let Some(ctx) = ctx else {
        let report = GateReport::new("measure", vec![discovery], started.elapsed().as_secs_f64(), false, None);
        print!("{}", report.terminal());
        return Ok(1);
    };
    let opts = sonde_llm::bench::measure::MeasureOptions {
        seed: a.seed,
        block: block_idx,
        arm,
        class: a.class,
        recipe: Recipe {
            name: a.recipe_name.unwrap_or_else(|| ctx.client.model.clone()),
            image: a.image,
            image_digest: a.image_digest,
            variant: ctx.profile.variant.clone(),
            ..Default::default()
        },
        hardware_notes: a.hardware_note,
        boot_id: a.boot_id,
        run_dir: a.run_dir,
        run: a.run,
        force: a.force,
        failures: None,
        inboot: false,
        telemetry: a.telemetry,
        metrics_url: a.metrics_url,
        profile_hook: a.profile_hook,
        pre_shape_cmd: a.pre_shape_cmd,
        post_shape_cmd: a.post_shape_cmd,
        prefix_block: None,
        min_overlap_s: a.min_overlap_s,
        status_file: a.status_file,
        target_rse: a.target_rse,
    };
    let run = sonde_llm::bench::measure::run(&ctx, &opts).await?;
    run.receipt.validate().map_err(|e| anyhow::anyhow!("measure produced an invalid receipt: {e}"))?;
    let block_ref = run.block();
    let out = match &opts.run_dir {
        Some(dir) => sonde_llm::bench::measure::block_path(dir, &block_ref.arm, block_ref.block),
        None => {
            a.receipt_out.ok_or_else(|| sonde_llm::schema::config_err("measure needs --receipt-out or --run-dir"))?
        }
    };
    write_json(&out, &run.receipt)?;
    if let Some(path) = &a.raw_out {
        let mut text = String::new();
        for row in &run.raw {
            text.push_str(&serde_json::to_string(row)?);
            text.push('\n');
        }
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, text)?;
    }
    let block = run.block();
    print!("{}", sonde_llm::bench::measure::terminal(block));
    for n in &run.receipt.notes {
        println!("note: {n}");
    }
    println!("receipt: {}", out.display());
    maybe_reduce_profile_traces(
        a.profile_trace_dir.as_deref(),
        &a.profile_reduce_preset,
        a.profile_reduce_out.as_deref(),
    )?;
    // A block with a shape left unmeasured, or void after its retry, cannot be paired shape by shape: incomplete,
    // never a pass.
    Ok(if block.shapes.iter().all(|s| s.summary.is_some() && s.void.is_none()) { 0 } else { 1 })
}

fn maybe_reduce_profile_traces(trace_dir: Option<&Path>, preset: &str, out_path: Option<&Path>) -> anyhow::Result<()> {
    let Some(dir) = trace_dir else {
        return Ok(());
    };
    match sonde_llm::profile::reduce_dir(dir, preset, out_path).map_err(sonde_llm::schema::config_err)? {
        Some(report) => {
            print!("{}", report.markdown());
            if let Some(out) = out_path {
                write_json(out, &report)?;
            }
        }
        None => {
            eprintln!("note: no .json or .json.gz trace files found in {}", dir.display());
        }
    }
    Ok(())
}

#[derive(Args)]
pub(crate) struct ScreenArgs {
    #[command(flatten)]
    pub(super) target: Target,
    /// Private workload profile (`sonde-llm/workload/v1`): exact shape IDs to baseline request-seconds per hour.
    #[arg(long, alias = "workload", value_name = "PATH")]
    pub(super) workload_profile: PathBuf,
    /// Run only the top N highest-weight shapes from the workload profile.
    #[arg(long, default_value_t = sonde_llm::bench::screen::DEFAULT_TOP_CELLS)]
    pub(super) top_cells: usize,
    /// Prompt seed for deterministic paired prompts.
    #[arg(long, default_value = "screen")]
    pub(super) seed: String,
    /// Change class for the screen blocks (`identical`, `numerics`, or `kernel`).
    #[arg(long, default_value = "identical")]
    pub(super) class: sonde_llm::bench::receipt::ChangeClass,
    /// Interleaved in-boot pairs to measure (at least 2).
    #[arg(long, default_value_t = 2)]
    pub(super) inboot_pairs: usize,
    /// Base (OFF) arm label.
    #[arg(long, default_value = "base")]
    pub(super) base_arm: String,
    /// Candidate (ON) arm label.
    #[arg(long, default_value = "candidate")]
    pub(super) candidate_arm: String,
    /// Write --off-val / --on-val to this file before each arm's block.
    #[arg(long, conflicts_with = "toggle_cmd")]
    pub(super) toggle_file: Option<PathBuf>,
    /// Run `sh -c CMD` (with SONDE_ARM, SONDE_VAL, SONDE_BLOCK) before each arm's block.
    #[arg(long, conflicts_with = "toggle_file")]
    pub(super) toggle_cmd: Option<String>,
    /// Value written or passed in SONDE_VAL for the base (OFF) arm.
    #[arg(long, default_value = "0")]
    pub(super) off_val: String,
    /// Value written or passed in SONDE_VAL for the candidate (ON) arm.
    #[arg(long, default_value = "1")]
    pub(super) on_val: String,
    /// Reuse one prompt prefix across the screen's in-boot pairs (the default).
    #[arg(long, action = clap::ArgAction::SetTrue, conflicts_with = "no_reuse_prefix")]
    pub(super) reuse_prefix: bool,
    /// Give each screen pair its own prompt prefix.
    #[arg(long, action = clap::ArgAction::SetTrue)]
    pub(super) no_reuse_prefix: bool,
    /// Warn when a concurrent shape's steady decode overlap is shorter than this many seconds (`0` disables).
    #[arg(long, default_value_t = 5.0)]
    pub(super) min_overlap_s: f64,
    /// Atomically rewrite this JSON file after each screen pair.
    #[arg(long, value_name = "PATH")]
    pub(super) status_file: Option<PathBuf>,
    /// Scrape Prometheus /metrics before and after each block.
    #[arg(long)]
    pub(super) telemetry: bool,
    /// Explicit Prometheus /metrics URL (implies --telemetry).
    #[arg(long)]
    pub(super) metrics_url: Option<String>,
    /// Optional white-box profile hook invoked before/after each measured shape.
    #[arg(long, value_name = "CMD")]
    pub(super) profile_hook: Option<String>,
    /// Override the deciding metric (`step-ms`, `engine-step-ms`, `decode-tok-s`, or `ttft`).
    #[arg(long, value_enum)]
    pub(super) metric: Option<sonde_llm::bench::verdict::MetricOverride>,
    /// Explicit shared boot ID; default process_start_time_seconds or a synthetic in-boot ID.
    #[arg(long)]
    pub(super) boot_id: Option<String>,
    /// Keep block receipts in this directory (default: temporary directory).
    #[arg(long, value_name = "DIR")]
    pub(super) run_dir: Option<PathBuf>,
    /// Overwrite existing block files in --run-dir.
    #[arg(long, requires = "run_dir")]
    pub(super) force: bool,
    /// Fast teacher-forced KL canary: score up to N positions against --kl-ref (e.g. 64).
    #[arg(long, value_name = "POSITIONS", requires = "kl_ref")]
    pub(super) kl_canary: Option<usize>,
    /// Reference KL record (`sonde-llm/kl/v1`) for --kl-canary.
    #[arg(long, value_name = "PATH")]
    pub(super) kl_ref: Option<PathBuf>,
    /// Mean KL tolerance in nats for --kl-canary.
    #[arg(long, default_value_t = sonde_llm::bench::screen::DEFAULT_CANARY_MAX_KL)]
    pub(super) max_kl: f64,
    /// Optional per-position max KL tolerance in nats for --kl-canary.
    #[arg(long)]
    pub(super) max_pos_kl: Option<f64>,
    /// Write the structured screen report (`sonde-llm/screen/v1`) as JSON.
    #[arg(long)]
    pub(super) json_out: Option<PathBuf>,
    /// Hard wall-clock seconds; default 30 min.
    #[arg(long)]
    pub(super) budget: Option<f64>,
}

pub(super) async fn run_screen(a: ScreenArgs) -> anyhow::Result<i32> {
    let started = Instant::now();
    let profile = load_profile(&a.target.profile, a.target.model.as_deref())?
        .ok_or_else(|| sonde_llm::schema::config_err("screen reads its shapes from a profile: pass --profile"))?;
    let toggle = match (a.toggle_file, a.toggle_cmd) {
        (Some(path), _) => sonde_llm::bench::measure::InbootToggle::File { path, off_val: a.off_val, on_val: a.on_val },
        (_, Some(cmd)) => sonde_llm::bench::measure::InbootToggle::Cmd { cmd, off_val: a.off_val, on_val: a.on_val },
        (None, None) => sonde_llm::bench::measure::InbootToggle::None,
    };
    let (ctx, discovery) = context(&a.target, Some(profile), Deadline::after(a.budget.unwrap_or(1800.0))).await?;
    let Some(ctx) = ctx else {
        let report = GateReport::new("screen", vec![discovery], started.elapsed().as_secs_f64(), false, None);
        print!("{}", report.terminal());
        return Ok(1);
    };
    let opts = sonde_llm::bench::screen::ScreenOptions {
        workload_path: a.workload_profile,
        top_cells: a.top_cells,
        seed: a.seed,
        class: a.class,
        inboot_pairs: a.inboot_pairs,
        base_arm: a.base_arm,
        candidate_arm: a.candidate_arm,
        toggle,
        telemetry: a.telemetry,
        metrics_url: a.metrics_url,
        profile_hook: a.profile_hook,
        metric: a.metric,
        boot_id: a.boot_id,
        run_dir: a.run_dir,
        force: a.force,
        min_overlap_s: a.min_overlap_s,
        reuse_prefix: a.reuse_prefix || !a.no_reuse_prefix,
        status_file: a.status_file,
        kl_canary: a.kl_canary,
        kl_ref: a.kl_ref,
        max_kl: a.max_kl,
        max_pos_kl: a.max_pos_kl,
        recipe: Recipe { name: ctx.client.model.clone(), variant: ctx.profile.variant.clone(), ..Default::default() },
        hardware_notes: Vec::new(),
    };
    let report = sonde_llm::bench::screen::run(&ctx, &opts).await?;
    print!("{}", report.terminal());
    if let Some(path) = &a.json_out {
        write_json(path, &report)?;
    }
    Ok(report.decision.exit_code())
}

pub(super) fn run_verdict(
    paths: Vec<PathBuf>,
    run_dir: Option<PathBuf>,
    seed: Option<String>,
    mut opts: sonde_llm::bench::verdict::Options,
    kl_report: Option<PathBuf>,
    markdown_out: Option<PathBuf>,
    json_out: Option<PathBuf>,
) -> anyhow::Result<i32> {
    use sonde_llm::bench::verdict;
    if let Some(seed) = seed {
        let next = verdict::first_pair(&seed, &opts.base, opts.candidate.as_deref().unwrap_or("candidate"));
        println!(
            "verdict: no blocks yet, seed {seed}
next: block 0: measure {}",
            next.arms.join(", then ")
        );
        if let Some(path) = json_out {
            write_json(&path, &json!({"outcome": "more", "seed": seed, "pairs": 0, "next": next}))?;
        }
        return Ok(verdict::Outcome::More.exit_code());
    }
    if let Some(path) = kl_report {
        let comparison = sonde_llm::kl::io::read_comparison(&path).map_err(sonde_llm::schema::config_err)?;
        opts.fidelity = Some(verdict::FidelityEvidence { path: path.display().to_string(), comparison });
    }
    let paths = match run_dir {
        Some(dir) => {
            let candidate = opts.candidate.clone().unwrap_or_else(|| "candidate".into());
            verdict::run_dir_blocks(&dir, &[opts.base.as_str(), candidate.as_str()])
                .map_err(sonde_llm::schema::config_err)?
        }
        None => paths,
    };
    let mut inputs = Vec::new();
    for path in &paths {
        let r = read_receipt(path)?;
        let name = path.display().to_string();
        let mut block = r.measure.ok_or_else(|| {
            sonde_llm::schema::config_err(format!("{name}: a {} receipt, not a measure block", r.mode))
        })?;
        verdict::read_legacy_misses(&mut block, &r.notes);
        let tool_build = r.tool_build;
        inputs.push(verdict::Input { name, block, gpus: r.hardware.gpus, notes: r.notes, tool_build });
    }
    let v = verdict::verdict(&inputs, &opts).map_err(sonde_llm::schema::config_err)?;
    print!("{}", verdict::terminal(&v));
    if let Some(path) = markdown_out {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, verdict::to_markdown(&v))?;
    }
    if let Some(path) = json_out {
        write_json(&path, &v)?;
    }
    Ok(v.outcome.exit_code())
}

pub(super) fn run_score(a: ScoreArgs) -> anyhow::Result<i32> {
    use sonde_llm::bench::score;
    use sonde_llm::bench::verdict::{self, FidelityEvidence, Input, Options};
    use sonde_llm::schema::config_err;

    let (profile, profile_bytes, profile_sha256) = score::Profile::read(&a.workload).map_err(config_err)?;
    let mut opts = Options {
        base: a.base.clone(),
        candidate: a.candidate.clone(),
        allow_request_diff: a.allow_request_diff,
        waive_gpu_state: a.waive_gpu_state,
        assume: a.assume,
        guard: a.guard,
        fidelity: None,
        ..Default::default()
    };
    if let Some(path) = &a.kl_report {
        let comparison = sonde_llm::kl::io::read_comparison(path).map_err(config_err)?;
        opts.fidelity = Some(FidelityEvidence { path: path.display().to_string(), comparison });
    }
    let mode = if a.qualify_base.is_some() {
        "qualify"
    } else if a.run_dir.is_some() {
        "run-dir"
    } else {
        "blocks"
    };
    let base_label = opts.base.clone();
    let candidate_label = opts.candidate.clone().unwrap_or_else(|| "candidate".into());
    let qualify = a.qualify_base.is_some();
    let paths: Vec<PathBuf> = if let (Some(base), Some(candidate)) = (&a.qualify_base, &a.qualify_candidate) {
        vec![base.clone(), candidate.clone()]
    } else if let Some(dir) = &a.run_dir {
        verdict::run_dir_blocks(dir, &[base_label.as_str(), candidate_label.as_str()]).map_err(config_err)?
    } else {
        a.blocks.clone()
    };
    if paths.is_empty() {
        return Err(config_err("score needs block receipts: name files or pass --run-dir"));
    }

    // Read each receipt once, keeping its exact bytes for the audit hash.
    let mut receipts = Vec::new();
    for path in &paths {
        let bytes = std::fs::read(path).map_err(|e| config_err(format!("{}: {e}", path.display())))?;
        receipts.push((path.clone(), bytes, read_receipt(path)?));
    }
    let mut meta = score::Meta {
        mode: mode.into(),
        files: Vec::new(),
        profile_source: a.workload.display().to_string(),
        profile_sha256: profile_sha256.clone(),
    };
    for (path, bytes, receipt) in &receipts {
        meta.files.push(score::BlockFile {
            path: path.display().to_string(),
            sha256: score::sha256_bytes(bytes),
            workload_sha256: receipt.workload.as_ref().map(|w| w.sha256.clone()),
            prompt_set_sha256: receipt.prompt_set.as_ref().map(|p| p.sha256.clone()),
        });
    }
    let created_utc = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let any_measure = receipts.iter().any(|(_, _, r)| r.measure.is_some());
    let mut out = if receipts.iter().any(|(_, _, r)| r.measure.is_none()) {
        if qualify && any_measure {
            return Err(config_err(
                "--qualify-base/--qualify-candidate read non-measure receipts; pass measure blocks positionally or \
                 with --run-dir",
            ));
        }
        let files: Vec<score::ReceiptFile> = receipts
            .iter()
            .enumerate()
            .map(|(i, (path, bytes, receipt))| score::ReceiptFile {
                path: path.display().to_string(),
                sha256: score::sha256_bytes(bytes),
                arm: if qualify {
                    Some(if i == 0 { base_label.clone() } else { candidate_label.clone() })
                } else {
                    receipt.measure.as_ref().map(|b| b.arm.clone())
                },
                receipt: receipt.clone(),
            })
            .collect();
        score::not_decidable(&files, &base_label, &candidate_label, &profile, &meta, &created_utc)
    } else {
        let mut inputs = Vec::new();
        for (path, _, receipt) in receipts {
            let mut block = receipt.measure.clone().expect("checked above");
            verdict::read_legacy_misses(&mut block, &receipt.notes);
            inputs.push(Input {
                name: path.display().to_string(),
                block,
                gpus: receipt.hardware.gpus,
                notes: receipt.notes,
                tool_build: receipt.tool_build,
            });
        }
        score::score(&inputs, &opts, &profile, &meta, &created_utc).map_err(config_err)?
    };

    if let Some(dir) = &a.out {
        std::fs::create_dir_all(dir)?;
        let score_path = dir.join("workload-score.json");
        if score_path.is_file() {
            let previous = match existing_profile_sha(&score_path) {
                Ok(Some(sha)) => Some(sha),
                Ok(None) => {
                    if !a.force {
                        return Err(config_err(format!(
                            "{}: an existing file is not a workload score receipt; pass --force to overwrite",
                            score_path.display()
                        )));
                    }
                    None
                }
                Err(e) if a.force => {
                    eprintln!("warning: overwriting {e:#}");
                    None
                }
                Err(e) => return Err(e),
            };
            if let Some(previous) = previous
                && previous != profile_sha256
            {
                if !a.force {
                    return Err(config_err(format!(
                        "{}: an existing score receipt freezes profile {}; this profile is {}: pass --force to \
                         overwrite and record reweighted_from",
                        score_path.display(),
                        previous,
                        profile_sha256
                    )));
                }
                out.reweighted_from = Some(previous);
            }
        }
        let copied = dir.join("workload-profile.json");
        std::fs::write(&copied, &profile_bytes)?;
        out.profile.bytes_file = copied.display().to_string();
        write_json(&score_path, &out)?;
        std::fs::write(dir.join("workload-score.md"), score::to_markdown(&out))?;
    }
    if let Some(path) = a.json_out {
        write_json(&path, &out)?;
    }
    if let Some(path) = a.markdown_out {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, score::to_markdown(&out))?;
    }
    print!("{}", score::terminal(&out));
    Ok(out.decision.exit_code())
}

fn existing_profile_sha(path: &Path) -> anyhow::Result<Option<String>> {
    let v: serde_json::Value = read_json(path).map_err(|e| {
        sonde_llm::schema::config_err(format!("{}: not a workload score receipt ({e:#})", path.display()))
    })?;
    Ok(v.get("profile").and_then(|p| p.get("sha256")).and_then(|s| s.as_str()).map(str::to_string))
}
