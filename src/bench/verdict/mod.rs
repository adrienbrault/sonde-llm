//! `sonde-llm verdict`: pairs two arms' block receipts by index and decides every shape with the paired sequential rule
//! (`stats::rule`), then the comparison: PASS, FAIL (VOID when its own controls contradict it), or MORE with the next
//! block and arm order. Inert: it reads receipts and nothing else. Anything that makes the blocks incomparable is an
//! error (exit 2), never a number.
//!
//! The design comes from the blocks' boot ids: one boot for both arms needs no floor; one boot per arm adds each
//! shape's boot floor (its 95 % upper bound) to every half-width; more boots per arm are refused, since pooling pairs
//! clustered by boot would understate the error.
//!
//! A regression guard (`bench.verdict.guard`, or `--guard` over a flatness rule) asks only whether the candidate is
//! worse than a margin sized for speculative serving: under `class identical`, step time decides (decode rate where
//! frames are flagged) and tokens per step and decode rate refuse a PASS only on a credible loss past the margin;
//! under `class numerics` (drafter, draft-width, or numerics changes), per-stream decode rate decides directly at the
//! guard margin; and a frames flag only the candidate carries is a warning.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::json;

use super::measure::{EVICTION_NOTE, sha256_json};
use super::receipt::{
    Block, ChangeClass, FLAG_SHORT_OVERLAP, FLAG_SKIPPED, GpuInfo, GpuState, MeasuredShape, PrefixCheck, ShapeSummary,
    pooled_double_share, valid_variant,
};
use crate::schema::{GUARD_MARGIN, Status, VerdictConfig};
use crate::stats::rule::{ArmOrder, Decision, Faster, Look, Rule, pair_order, paired_summary, speed_log_ratio};
use crate::stats::{count_excess, credibly_positive, lag1_autocorrelation, mean};

/// nvidia-smi throttle reasons that are normal operation: idle, an applications-clocks setting, the software power cap
/// (a GPU under load sits on its cap), sync boost and the display clock setting. Any other bit (hardware slowdown,
/// thermal slowdowns, the power brake, a reason newer than this list) holds clocks down for a cause the arms may not
/// share.
const BENIGN_THROTTLE: u64 = 0x1 | 0x2 | 0x4 | 0x10 | 0x100;
const THROTTLE_NAMES: [(u64, &str); 4] = [
    (0x8, "hardware slowdown"),
    (0x20, "software thermal slowdown"),
    (0x40, "hardware thermal slowdown"),
    (0x80, "hardware power brake slowdown"),
];

/// Paired blocks further apart than this across boots: calendar drift the boot floor may not cover.
const ARM_GAP_WARN_S: f64 = 24.0 * 3600.0;

/// How to read blocks that carry no boot id; never a substitute for ids the receipts carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BootAssumption {
    SameBoot,
    DifferentBoots,
}

/// Metric override for `verdict --metric`: decides every shape on this metric instead of the class default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum MetricOverride {
    /// Stall-free step time (ms), deciding directly on step time without speculative acceptance variance blocking PASS.
    StepMs,
    /// Engine step time (ms) from Prometheus `/metrics` deltas (`block.telemetry.step_ms`).
    EngineStepMs,
    /// Per-stream decode throughput (tok/s).
    DecodeTokS,
    /// Time to first token p50 (s).
    Ttft,
}

impl MetricOverride {
    pub fn as_str(self) -> &'static str {
        match self {
            MetricOverride::StepMs => "step-ms",
            MetricOverride::EngineStepMs => "engine-step-ms",
            MetricOverride::DecodeTokS => "decode-tok-s",
            MetricOverride::Ttft => "ttft",
        }
    }

    pub fn is_step_time(self) -> bool {
        matches!(self, MetricOverride::StepMs | MetricOverride::EngineStepMs)
    }
}

#[derive(Debug, Clone)]
pub struct Options {
    /// The base arm's label; the blocks' other label is the candidate.
    pub base: String,
    /// The candidate arm's label, when given: the blocks' other label must be it.
    pub candidate: Option<String>,
    /// The arms' shared request extras may differ: the arm switch is a request field.
    pub allow_request_diff: bool,
    /// Accept blocks whose GPU state was not recorded, leaving the arms' power caps and throttling unchecked.
    pub waive_gpu_state: bool,
    pub assume: Option<BootAssumption>,
    /// Read the blocks as a regression guard whatever their rule: every margin at least `GUARD_MARGIN`.
    pub guard: bool,
    /// A judged KL comparison (`verdict --kl-report`): shown beside the outcome for every class, and a PASS's
    /// condition under class `kernel`.
    pub fidelity: Option<FidelityEvidence>,
    /// Use the tighter in-boot sequential noise model (`min_pairs = 2`, no cross-boot floor); auto-enabled when every
    /// block carries `inboot: true`.
    pub inboot: bool,
    /// Override the deciding metric (e.g., `step-ms` to decide directly on step time regardless of acceptance).
    pub metric: Option<MetricOverride>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            base: "base".into(),
            candidate: None,
            allow_request_diff: false,
            waive_gpu_state: false,
            assume: None,
            guard: false,
            fidelity: None,
            inboot: false,
            metric: None,
        }
    }
}

/// A KL comparison read from `verdict --kl-report PATH`, kept with its path so a reason names the evidence.
#[derive(Debug, Clone)]
pub struct FidelityEvidence {
    pub path: String,
    pub comparison: crate::kl::Comparison,
}

/// One block receipt and the name messages use for it (its path).
pub struct Input {
    pub name: String,
    pub block: Block,
    /// The receipt's `hardware.gpus`, whose UUIDs and bus IDs name the cards that served the block.
    pub gpus: Vec<GpuInfo>,
    /// What `measure` recorded beside the numbers (a short steady window, prompt eviction): the verdict shows them,
    /// so a PASS is read with the same caveats the block carries. Eviction is gated, not shown: through `prefix`, or
    /// in an older block through its note ([`read_legacy_misses`]).
    pub notes: Vec<String>,
    /// The receipt's build string; absent in blocks written before it was recorded, so no equality is assumed.
    pub tool_build: Option<String>,
}

/// Reads a block as `verdict` does, in memory only (the file is never rewritten): a shape measured before `prefix` was
/// recorded whose eviction note `measure` wrote beside it missed its prefilled prefix, and is void. Every such note
/// voids, whatever its `N of M`: an old note cannot tell a server that cached nothing from one that served part of
/// every prefix, and a garbled count is no evidence of a clean cell. A note belongs to the longest shape ID it starts
/// with, followed by `": "`, so shape `x` never reads shape `x: y`'s note.
pub fn read_legacy_misses(block: &mut Block, notes: &[String]) {
    let owners: Vec<String> = notes
        .iter()
        .filter(|n| n.contains(EVICTION_NOTE))
        .filter_map(|n| {
            let ids = block.shapes.iter().map(|m| m.shape.id.as_str());
            ids.filter(|id| n.strip_prefix(id).is_some_and(|rest| rest.starts_with(": ")))
                .max_by_key(|id| id.len())
                .map(str::to_string)
        })
        .collect();
    for m in block.shapes.iter_mut().filter(|m| m.prefix.is_none() && m.void.is_none() && m.summary.is_some()) {
        if owners.contains(&m.shape.id) {
            m.void = Some("prefix_miss (the block's eviction note, from before prefix was recorded)".into());
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Pass,
    Fail,
    /// A FAIL that names a contradiction in the measurement itself (drift, a frozen decision the later pairs refute).
    Void,
    /// Measure the next pair and run the verdict again.
    More,
}

impl Outcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Outcome::Pass => "PASS",
            Outcome::Fail => "FAIL",
            Outcome::Void => "VOID",
            Outcome::More => "MORE",
        }
    }

    pub fn exit_code(self) -> i32 {
        match self {
            Outcome::Pass => 0,
            Outcome::Fail | Outcome::Void => 1,
            Outcome::More => 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Design {
    /// Both arms on one boot: boot effects cancel within every pair.
    SameBoot,
    /// Each arm on its own boot: the boot offset is common to every pair, so the boot floor joins the half-width.
    OneBootPerArm,
}

/// Where a regression guard came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum GuardSource {
    /// The blocks' own rule.
    #[serde(rename = "bench.verdict.guard")]
    Rule,
    /// `verdict --guard` over the blocks' flatness rule.
    #[serde(rename = "--guard")]
    Flag,
}

/// The regression guard a verdict was read under.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Guard {
    /// The rule's margin (each shape's own is in its `margin`).
    pub margin: f64,
    pub source: GuardSource,
    /// With `--guard`: the margin of the blocks' flatness rule, which the guard raised.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocks_margin: Option<f64>,
}

/// The statistic a shape is decided on, named before the data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Statistic {
    /// Mean step time without stalls (class `identical`): lower is faster.
    StepMsExStalls,
    /// Per-stream decode rate (class `numerics`, or frames that may not be steps): higher is faster.
    DecodeTokS,
    /// Mean engine step time from Prometheus `/metrics` deltas (`--metric engine-step-ms`): lower is faster.
    EngineStepMs,
    /// Time to first token p50 (`--metric ttft`): lower is faster.
    TtftSP50,
}

impl Statistic {
    pub fn label(self) -> &'static str {
        match self {
            Statistic::StepMsExStalls => "step ms ex-stalls",
            Statistic::DecodeTokS => "decode tok/s",
            Statistic::EngineStepMs => "engine step ms",
            Statistic::TtftSP50 => "ttft p50 s",
        }
    }
    fn faster(self) -> Faster {
        match self {
            Statistic::StepMsExStalls | Statistic::EngineStepMs | Statistic::TtftSP50 => Faster::Lower,
            Statistic::DecodeTokS => Faster::Higher,
        }
    }
    fn of_block(self, b: &Block, id: &str) -> Result<f64, String> {
        match self {
            Statistic::StepMsExStalls => Ok(summary(b, id).step_ms_ex_stalls),
            Statistic::DecodeTokS => Ok(summary(b, id).decode_tok_s),
            Statistic::TtftSP50 => Ok(summary(b, id).ttft_s_p50),
            Statistic::EngineStepMs => b.telemetry.as_ref().and_then(|t| t.step_ms).ok_or_else(|| {
                format!(
                    "arm {} block {}: missing telemetry.step_ms (measure with --telemetry or --metrics-url)",
                    b.arm, b.block
                )
            }),
        }
    }
}

/// One look of the rule, as reported.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct LookRecord {
    pub pairs: usize,
    /// Mean log ratio, signed so positive is faster.
    pub mean: f64,
    pub sd: f64,
    pub half_width: f64,
    pub decision: Decision,
}

impl From<Look> for LookRecord {
    fn from(l: Look) -> Self {
        LookRecord {
            pairs: l.summary.n,
            mean: l.summary.mean,
            sd: l.summary.sd,
            half_width: l.half_width,
            decision: l.decision,
        }
    }
}

/// A value per arm.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ByArm<T> {
    pub base: T,
    pub candidate: T,
}

/// A boot floor as given, and the upper bound the rule used.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct FloorUsed {
    pub sd: f64,
    pub boots: usize,
    pub bound: f64,
}

/// The block whose frames flag moved a step-time shape to decode rate after earlier blocks had none.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Switch {
    pub arm: String,
    pub block: u32,
    pub flags: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ShapeVerdict {
    pub id: String,
    pub concurrency: u32,
    pub statistic: Statistic,
    /// Why this statistic: the class, or a frames flag.
    pub statistic_reason: String,
    /// A frames flag that first appeared after block 0 and switched the class's step time to decode rate: every look
    /// is read on decode rate, the earlier pairs' included.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub switched: Option<Switch>,
    pub margin: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boot_floor: Option<FloorUsed>,
    /// Named in `bench.verdict.gain_shapes`: it looks past a first flat for a gain.
    pub gain_shape: bool,
    /// The look the comparison reads: frozen at the first decided one (a gain shape looks past flat); absent before
    /// the first look, which never passes.
    pub decision: Option<LookRecord>,
    /// The look on every pair so far (up to max_pairs), beside the frozen one.
    pub all_pairs: Option<LookRecord>,
    /// Per pair in index order, ln(candidate / base) of the statistic, signed so positive is faster.
    pub d: Vec<f64>,
    /// Lag-1 autocorrelation of `d`: the rule assumes independent pairs.
    pub lag1: Option<f64>,
    /// Mean per-pair log ratio of the stall-free step time (positive: faster steps) and of tokens per step (positive:
    /// more tokens per step): per-stream decode is the second over the first.
    pub step: Option<f64>,
    pub tokens_per_step: Option<f64>,
    /// Mean per-pair log ratio of per-stream decode tok/s (positive: faster decode).
    pub decode: Option<f64>,
    /// The same two ratios as percentages (`100·(exp(x) − 1)`) beside the log forms, plus per-stream decode tok/s.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_per_step_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_pct: Option<f64>,
    /// While the shape is undecided on its deciding statistic: the smallest look size within `max_pairs` at which the
    /// observed mean and spread would decide (an estimate at this variance, never an outcome).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pairs_to_decide: Option<usize>,
    /// Mean per-pair log ratio of the step time with its stalls (positive: faster), over the pairs the rule reads: a
    /// flat stall-free step and stalls inside their own allowance can still add up past the margin.
    pub step_with_stalls: Option<f64>,
    /// Class `identical`: the rule on tokens per step, without the boot floor (acceptance does not depend on the
    /// boot). Outside the guard, PASS needs it flat or a gain (an identical change cannot move it); under the guard,
    /// only that it is no regression.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acceptance: Option<LookRecord>,
    /// The guard under `class identical`, when step time decides: the deciding rule on per-stream decode rate over
    /// every pair. Step time and tokens per step can each stay inside the margin while their quotient does not, so a
    /// regression refuses a PASS.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_rate: Option<LookRecord>,
    /// Stall gaps summed over the paired blocks.
    pub stalls: ByArm<u64>,
    /// Maximum observed independent step clocks across the shape's measured passes (1 for batched engines, up to
    /// `concurrency` for unbatched/independent-clock streams): dispersion bound for `count_excess` on stalls.
    #[serde(skip)]
    pub(super) max_clocks: u32,
    /// ln(decode time / its stall-free time) over the paired blocks: what the stalls cost.
    pub stall_cost: ByArm<f64>,
    /// Pairs dropped for this shape because a cell is void: the block indices per arm, omitted when none. Looks,
    /// stalls and the same-arm controls read the remaining pairs.
    #[serde(default, skip_serializing_if = "no_voids")]
    pub void: ByArm<Vec<u32>>,
    /// Frames flags over every non-void block of the arm.
    pub flags: ByArm<Vec<String>>,
    /// Flags read as chance, which neither switch the statistic nor refuse a PASS: `skipped_frames` when the flagged
    /// arm's share of double gaps does not credibly exceed the other arm's, block pair by block pair.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub chance_flags: Vec<String>,
    /// With a `skipped_frames` flag in either arm: each arm's double-gap share, pooled over each paired block's passes
    /// and averaged over the pairs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skipped_share: Option<ByArm<f64>>,
}

/// The same rule on one arm's blocks, its earlier half against its later half: anything but flat or undecided is drift
/// or contamination.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Control {
    pub arm: String,
    pub shape: String,
    pub blocks: usize,
    pub look: LookRecord,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ArmInfo {
    pub label: String,
    pub blocks: usize,
    pub boot: Option<String>,
    pub models: Vec<String>,
    pub image_digests: Vec<String>,
}

/// The block to measure next, and the arms in the order to measure them (an arm that already has it is left out).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Next {
    pub block: usize,
    pub arms: Vec<String>,
    /// While MORE: how many further pairs, at the variance observed, the undecided shapes need (the largest); absent
    /// when no look within the cap would decide, which the terminal says in words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairs_estimate: Option<usize>,
}

/// The KL comparison a verdict was given, as reported: its path, status, metrics and own thresholds.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Fidelity {
    pub path: String,
    pub status: Status,
    pub mean_kl: f64,
    pub top1_agreement: f64,
    pub thresholds: crate::kl::Thresholds,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_image_digest: Option<String>,
    /// The report's text tier, so a verdict read on a raw-tier report is flagged by hygiene as the report is; the
    /// kernel gate reads the same overall KL and top-1 on every tier.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_tier: Option<crate::session::Tier>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Verdict {
    pub outcome: Outcome,
    pub reasons: Vec<String>,
    pub warnings: Vec<String>,
    /// What to read beside the outcome that is not a fault: a statistic switched by a later flag, controls that could
    /// not decide.
    pub notes: Vec<String>,
    pub seed: String,
    pub class: ChangeClass,
    pub design: Design,
    /// True when evaluated with the tighter in-boot sequential model (`--inboot` or all blocks stamped `inboot: true`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub inboot: bool,
    /// Explicit deciding metric override (`verdict --metric ...`), when set. Also set when step time was chosen
    /// automatically because every block carries `telemetry.step_ms` (see [`Verdict::auto_step`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric: Option<MetricOverride>,
    /// Step time was selected because paired blocks carry `telemetry.step_ms`, not because `--metric step-ms` was
    /// passed. Acceptance and decode tok/s still refuse a PASS when they regress past the guard margin.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub auto_step: bool,
    /// The regression guard the blocks were read under; null for the flatness rule.
    pub guard: Option<Guard>,
    /// `verdict --kl-report`: shown beside the outcome for every class; under class `kernel` a PASS needs it judged
    /// and bound to the candidate's image.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fidelity: Option<Fidelity>,
    /// Class `kernel`: what speed alone decided, before the fidelity gate (a PASS withheld by fidelity shows PASS
    /// here and FAIL above).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed: Option<Outcome>,
    /// One boot per arm: the largest time between a pair's two blocks, in seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arm_gap_s: Option<f64>,
    pub base: ArmInfo,
    pub candidate: ArmInfo,
    pub pairs: usize,
    pub min_pairs: usize,
    pub max_pairs: usize,
    pub gain_shapes: Vec<String>,
    pub shapes: Vec<ShapeVerdict>,
    /// Same-arm controls, evaluated when the outcome was otherwise final and an arm had 2 × min_pairs blocks.
    pub controls: Vec<Control>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next: Option<Next>,
}

/// Before any block: the first pair's arm order, drawn from the seed like every later pair's, so the loop that
/// measures what `verdict` prints starts balanced.
pub fn first_pair(seed: &str, base: &str, candidate: &str) -> Next {
    let arms = match pair_order(seed, 0) {
        ArmOrder::BaseFirst => [base, candidate],
        ArmOrder::CandidateFirst => [candidate, base],
    };
    Next { block: 0, arms: arms.map(str::to_string).to_vec(), pairs_estimate: None }
}

/// A run directory's block files for `arms`, `<arm>-b<N>.json`, sorted by arm and then block index. Refuses labels
/// outside the variant alphabet, a matching name whose index is not a number, and a directory with no block for any
/// arm; other files (explicit `--receipt-out` names, other arms) are left alone.
pub fn run_dir_blocks(dir: &Path, arms: &[&str]) -> Result<Vec<PathBuf>, String> {
    for arm in arms {
        if !valid_variant(arm) {
            return Err(format!("arm label {arm:?} must be letters, digits, `.`, `_`, `+` or `-` with --run-dir"));
        }
    }
    let entries = std::fs::read_dir(dir).map_err(|e| format!("--run-dir {}: {e}", dir.display()))?;
    let mut found: Vec<(usize, u32, PathBuf)> = Vec::new();
    for entry in entries {
        let path = entry.map_err(|e| format!("--run-dir {}: {e}", dir.display()))?.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(std::ffi::OsStr::to_str) else { continue };
        for (k, arm) in arms.iter().enumerate() {
            let Some(rest) = name.strip_prefix(&format!("{arm}-b")).and_then(|r| r.strip_suffix(".json")) else {
                continue;
            };
            let block: u32 =
                rest.parse().map_err(|_| format!("{}: not a block name <arm>-b<N>.json", path.display()))?;
            found.push((k, block, path.clone()));
        }
    }
    if found.is_empty() {
        return Err(format!("{}: no <arm>-b<N>.json block for {}", dir.display(), arms.join(" or ")));
    }
    found.sort_by_key(|(k, block, _)| (*k, *block));
    Ok(found.into_iter().map(|(_, _, path)| path).collect())
}

/// What `verdict` checks before it reads a shape, and what those checks found.
pub(super) struct Prepared<'a> {
    first: &'a Block,
    candidate: String,
    base: Vec<&'a Input>,
    cand: Vec<&'a Input>,
    warnings: Vec<String>,
    ids: Vec<&'a str>,
    cfg: VerdictConfig,
    guard: Option<Guard>,
    pairs: usize,
    design: Design,
    boots: Boots,
    inboot: bool,
}

fn shape_rule(cfg: &VerdictConfig, shape: &str, inboot: bool, different_boots: bool) -> Result<Rule, String> {
    if inboot {
        let margin = cfg.shape_margins.get(shape).copied().unwrap_or(cfg.margin);
        Rule::inboot(margin, cfg.alpha, cfg.max_pairs)
    } else {
        cfg.rule(shape, different_boots)
    }
}

fn prepare<'a>(inputs: &'a [Input], opts: &Options) -> Result<Prepared<'a>, String> {
    let first = &inputs.first().ok_or("no block receipts given")?.block;
    if first.shapes.is_empty() {
        return Err("the blocks measured no shapes: nothing was compared".into());
    }
    let candidate = candidate_label(inputs, &opts.base, opts.candidate.as_deref())?;
    no_block_twice(inputs)?;
    no_overlap(inputs)?;
    let base = arm(inputs, &opts.base)?;
    let cand = arm(inputs, &candidate)?;
    let warnings = comparable(inputs, opts)?;
    let own = rule_of(inputs)?;
    let ids: Vec<&str> = first.shapes.iter().map(|m| m.shape.id.as_str()).collect();
    own.validate(&ids).map_err(|e| format!("the blocks' rule: {e}"))?;
    let (mut cfg, guard) = read_as(own, opts.guard);
    let pairs = base.len().min(cand.len());
    same_prompts(&base[..pairs], &cand[..pairs])?;
    let inboot = opts.inboot || inputs.iter().all(|i| i.block.inboot);
    let assume = match (opts.assume, inboot) {
        (Some(a), _) => Some(a),
        (None, true) if inputs.iter().any(|i| i.block.boot.is_none()) => Some(BootAssumption::SameBoot),
        (None, _) => None,
    };
    let (design, boots) = design(&base, &cand, assume)?;
    if inboot && design != Design::SameBoot {
        return Err(format!(
            "in-boot verdict requires both arms on one boot (base {}, candidate {})",
            boots.base.as_deref().unwrap_or("?"),
            boots.candidate.as_deref().unwrap_or("?")
        ));
    }
    if inboot {
        cfg.min_pairs = 2;
    }
    one_image(&base, &cand, design)?;
    Ok(Prepared { first, candidate, base, cand, warnings, ids, cfg, guard, pairs, design, boots, inboot })
}

/// The design `verdict` reads from these blocks after every check it makes before reading a shape: when `verdict`
/// refuses blocks that pass here, it stopped at a shape (across boots, a missing floor), not at their comparability.
pub fn design_of(inputs: &[Input], opts: &Options) -> Result<Design, String> {
    prepare(inputs, opts).map(|p| p.design)
}

/// Across boots, a shape of these blocks whose rule has no usable boot floor: what `verdict` refuses them for until a
/// floor is calibrated, as opposed to any other refusal.
pub fn lacks_floor(inputs: &[Input], opts: &Options) -> bool {
    prepare(inputs, opts).is_ok_and(|p| {
        p.design == Design::OneBootPerArm
            && p.ids.iter().any(|id| p.cfg.rule(id, true).is_err() && p.cfg.rule(id, false).is_ok())
    })
}

/// `--metric` when it was passed; otherwise step time when every block carries a finite positive `telemetry.step_ms`.
/// The bool is that automatic choice (explicit `--metric step-ms` stays false, so acceptance does not guard it).
fn resolve_metric(inputs: &[Input], explicit: Option<MetricOverride>) -> (Option<MetricOverride>, bool) {
    if let Some(m) = explicit {
        return (Some(m), false);
    }
    let telemetry = !inputs.is_empty()
        && inputs
            .iter()
            .all(|i| i.block.telemetry.as_ref().and_then(|t| t.step_ms).is_some_and(|ms| ms.is_finite() && ms > 0.0));
    if telemetry { (Some(MetricOverride::StepMs), true) } else { (None, false) }
}

/// The comparison, or why these blocks cannot be compared.
pub fn verdict(inputs: &[Input], opts: &Options) -> Result<Verdict, String> {
    let Prepared { first, candidate, base, cand, warnings, ids, cfg, guard, pairs, design, boots, inboot } =
        prepare(inputs, opts)?;
    let (metric, auto_step) = resolve_metric(inputs, opts.metric);
    if metric == Some(MetricOverride::EngineStepMs) && ids.len() > 1 {
        return Err(format!(
            "--metric engine-step-ms uses block-wide telemetry.step_ms and cannot compare {} shapes ({}) in one \
             block: use --metric step-ms for per-shape step times or measure one shape per block",
            ids.len(),
            ids.join(", ")
        ));
    }
    let arms = Arms { base: blocks(&base), cand: blocks(&cand), pairs };
    let mut shapes = Vec::new();
    let mut shadows = Vec::new();
    for id in &ids {
        let rule =
            shape_rule(&cfg, id, inboot, design == Design::OneBootPerArm).map_err(|e| floor_missing(id, &boots, e))?;
        let same = shape_rule(&cfg, id, inboot, false)?;
        shapes.push(shape_verdict(id, &cfg, &rule, &same, first.class, metric, &arms, false, auto_step)?);
        // The same read over every paired block, void cells' kept summaries included: a PASS must survive it too.
        shadows.push(shape_verdict(id, &cfg, &rule, &same, first.class, metric, &arms, true, auto_step)?);
    }
    let arm_gap_s = (design == Design::OneBootPerArm).then(|| {
        (0..pairs).map(|k| (arms.cand[k].started_unix_s - arms.base[k].started_unix_s).abs()).fold(0.0, f64::max)
    });
    let info = |label: &str, a: &[&Block], boot: &Option<String>| ArmInfo {
        label: label.into(),
        blocks: a.len(),
        boot: boot.clone(),
        models: a.iter().map(|b| b.key.model.clone()).collect::<BTreeSet<_>>().into_iter().collect(),
        image_digests: a
            .iter()
            .filter_map(|b| b.key.image_digest.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect(),
    };
    let mut v = Verdict {
        outcome: Outcome::More,
        reasons: Vec::new(),
        warnings,
        notes: Vec::new(),
        seed: first.seed.clone(),
        class: first.class,
        design,
        inboot,
        metric,
        auto_step,
        guard,
        fidelity: None,
        speed: None,
        arm_gap_s,
        base: info(&opts.base, &arms.base, &boots.base),
        candidate: info(&candidate, &arms.cand, &boots.candidate),
        pairs,
        min_pairs: cfg.min_pairs,
        max_pairs: cfg.max_pairs,
        gain_shapes: cfg.gain_shapes.clone(),
        shapes,
        controls: Vec::new(),
        next: None,
    };
    for i in inputs {
        for n in &i.notes {
            v.notes.push(format!("{}: {n}", i.name));
        }
    }
    decide(&mut v, &cfg, &arms, &shadows)?;
    v.speed = (v.class == ChangeClass::Kernel).then_some(v.outcome);
    if let Some(ev) = &opts.fidelity {
        v.fidelity = Some(Fidelity {
            path: ev.path.clone(),
            status: ev.comparison.status,
            mean_kl: ev.comparison.mean_kl,
            top1_agreement: ev.comparison.top1_agreement,
            thresholds: ev.comparison.thresholds,
            candidate_image_digest: ev.comparison.candidate_image_digest.clone(),
            text_tier: ev.comparison.text_tier,
        });
    }
    // A kernel PASS additionally needs the judged report; a speed FAIL/VOID/MORE is not rewritten (the sequential
    // loop runs verdict before KL exists and must keep printing its speed answer and next). Every paired candidate
    // block must name the image the report scored, not just one digest found somewhere in the arm.
    let paired_candidate: Vec<Option<String>> = (0..pairs).map(|k| arms.cand[k].key.image_digest.clone()).collect();
    if v.class == ChangeClass::Kernel
        && v.outcome == Outcome::Pass
        && let Some(why) = fidelity_blocker(opts.fidelity.as_ref(), &paired_candidate)
    {
        v.outcome = Outcome::Fail;
        v.reasons = vec![why];
    }
    Ok(v)
}

mod checks;
mod decide;
mod render;
#[cfg(test)]
mod tests;

use checks::*;
use decide::*;
use render::duration;
pub use render::{terminal, to_markdown};
