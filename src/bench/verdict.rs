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
struct Prepared<'a> {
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

/// The thresholds a comparison was judged against, as a reason quotes them.
fn thresholds_label(t: &crate::kl::Thresholds) -> String {
    let mut parts = Vec::new();
    if let Some(m) = t.max_kl {
        parts.push(format!("mean KL <= {m} nats"));
    }
    if let Some(m) = t.min_top1 {
        parts.push(format!("top-1 >= {:.2} %", m * 100.0));
    }
    parts.join(", ")
}

/// The fidelity line beside the outcome: judged or not, the metrics and the report's candidate image, and lab-only
/// when the report is raw tier.
fn fidelity_line(f: &Fidelity) -> String {
    let judged = if f.thresholds.max_kl.is_none() && f.thresholds.min_top1.is_none() {
        "measured, not judged".to_string()
    } else {
        format!("thresholds {}", thresholds_label(&f.thresholds))
    };
    let image = f.candidate_image_digest.as_deref().unwrap_or("no image digest");
    let raw = if crate::session::is_raw(f.text_tier) { "; raw tier, lab-only" } else { "" };
    format!(
        "{judged}; mean KL {:.4} nats, top-1 {:.2} %; candidate image {image}{raw}",
        f.mean_kl,
        f.top1_agreement * 100.0
    )
}

/// Why a kernel PASS is withheld for its KL evidence, or None when the report is judged (by its metrics and
/// thresholds, not its status label), passing, and every paired candidate block names its scored image.
fn fidelity_blocker(ev: Option<&FidelityEvidence>, paired_candidate: &[Option<String>]) -> Option<String> {
    let Some(ev) = ev else {
        return Some(
            "class kernel needs a judged KL report bound to the candidate's image: pass verdict --kl-report PATH \
             (kl compare/kl score --json-out)"
                .into(),
        );
    };
    let c = &ev.comparison;
    let judged = c.thresholds.max_kl.is_some() || c.thresholds.min_top1.is_some();
    if !judged {
        return Some(format!(
            "the KL report {} was measured without thresholds: judge it (kl compare --max-kl / --min-top1) before a \
             kernel PASS",
            ev.path
        ));
    }
    if let Err(e) = c.thresholds.validate() {
        return Some(format!(
            "the KL report {} declares invalid thresholds ({}): a kernel PASS needs judged, valid limits",
            ev.path, e
        ));
    }
    if !c.mean_kl.is_finite()
        || c.mean_kl < 0.0
        || !c.top1_agreement.is_finite()
        || !(0.0..=1.0).contains(&c.top1_agreement)
    {
        return Some(format!(
            "the KL report {} carries metrics outside their ranges (mean KL {}, top-1 {}): not evidence for a PASS",
            ev.path, c.mean_kl, c.top1_agreement
        ));
    }
    // `kl compare` WARNs on these; a hand-edited PASS label must not turn incomplete coverage into evidence.
    if c.positions == 0 || c.uncovered > 0 {
        return Some(format!(
            "the KL report {} covers {} positions with {} uncovered: judged evidence needs at least one compared \
             position and none uncovered",
            ev.path, c.positions, c.uncovered
        ));
    }
    // The evidence, recomputed from the numbers: a stale or edited status label cannot turn a breach into a PASS.
    let mut breaches = c.breaches.clone();
    let mut breach = |s: String| {
        if !breaches.contains(&s) {
            breaches.push(s);
        }
    };
    if let Some(m) = c.thresholds.max_kl.filter(|m| c.mean_kl > *m) {
        breach(format!("mean KL {:.4} nats above --max-kl {m}", c.mean_kl));
    }
    if let Some(m) = c.thresholds.min_top1.filter(|m| c.top1_agreement < *m) {
        breach(format!("top-1 agreement {:.2} % below --min-top1 {m}", c.top1_agreement * 100.0));
    }
    if c.status != Status::Pass || !breaches.is_empty() {
        let detail = if breaches.is_empty() { String::new() } else { format!(" ({})", breaches.join("; ")) };
        return Some(format!(
            "the KL report {} is {} under its thresholds ({}){detail}: mean KL {:.4} nats, top-1 {:.2} %",
            ev.path,
            c.status,
            thresholds_label(&c.thresholds),
            c.mean_kl,
            c.top1_agreement * 100.0
        ));
    }
    let Some(d) = c.candidate_image_digest.as_deref() else {
        return Some(format!(
            "the KL report {} names no candidate image digest: it cannot be bound to the candidate arm",
            ev.path
        ));
    };
    if paired_candidate.is_empty() {
        return Some(format!(
            "the KL report {} names candidate image {d}, but the arms have no paired candidate block to bind it to",
            ev.path
        ));
    }
    let missing = paired_candidate.iter().filter(|x| x.is_none()).count();
    if missing > 0 {
        return Some(format!(
            "the KL report {} scored image {d}, but {missing} of {} paired candidate blocks name no image digest \
             (measure --image-digest): the report cannot be bound to all that was measured",
            ev.path,
            paired_candidate.len()
        ));
    }
    if let Some(other) = paired_candidate.iter().flatten().find(|x| x.as_str() != d) {
        return Some(format!(
            "the KL report {} scored image {d}, but a paired candidate block ran {other}: a report of another image \
             is not this change's fidelity",
            ev.path
        ));
    }
    None
}

fn blocks<'a>(a: &[&'a Input]) -> Vec<&'a Block> {
    a.iter().map(|i| &i.block).collect()
}

struct Arms<'a> {
    /// Every block of each arm in index order; the first `pairs` of each are paired.
    base: Vec<&'a Block>,
    cand: Vec<&'a Block>,
    pairs: usize,
}

fn candidate_label(inputs: &[Input], base: &str, want: Option<&str>) -> Result<String, String> {
    let labels: BTreeSet<&str> = inputs.iter().map(|i| i.block.arm.as_str()).collect();
    match labels.iter().find(|l| **l != base) {
        Some(c) if labels.len() == 2 && labels.contains(base) && want.is_none_or(|w| w == *c) => Ok(c.to_string()),
        _ => Err(format!(
            "verdict compares two arms, a base labelled {base:?} (--base) and {}; the blocks carry {}",
            want.map_or_else(|| "one candidate".to_string(), |w| format!("a candidate labelled {w:?} (--candidate)")),
            labels.iter().map(|l| format!("{l:?}")).collect::<Vec<_>>().join(", ")
        )),
    }
}

/// The same measurement under two names (a file given twice, or a copy relabelled as the other arm) would pair a block
/// with itself: zero spread, an instant decision. The fingerprint is the measured statistics, never their timestamps:
/// a copy retimed to dodge `no_overlap` still holds the same numbers.
fn no_block_twice(inputs: &[Input]) -> Result<(), String> {
    let mut seen: BTreeMap<String, &str> = BTreeMap::new();
    for i in inputs {
        let b = &i.block;
        let mut measured = json!({
            "seed": b.seed,
            "skip_steps": b.skip_steps,
            "shapes": b.shapes.iter().map(|m| json!({
                "shape": &m.shape,
                "prompts": &m.prompts_sha256,
                "summary": &m.summary,
                "unmeasured": &m.unmeasured,
                "passes": m.passes.iter().map(|p| json!({"index": p.index, "stats": &p.stats}))
                    .collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
        });
        // In-boot prefix reuse sends the same prompts again under the next block index. The index is what pairs the
        // arms, so two reused-prefix blocks are not one measurement copied under two names.
        if b.inboot {
            measured["block"] = json!(b.block);
        }
        let print = sha256_json(&measured);
        if let Some(prev) = seen.insert(print, &i.name) {
            return Err(format!("{prev} and {} hold the same measurement: a block counts once, in one arm", i.name));
        }
    }
    Ok(())
}

/// One server runs one block at a time: blocks whose measurement times overlap ran on different servers (or their
/// clocks disagree), and neither design covers that.
fn no_overlap(inputs: &[Input]) -> Result<(), String> {
    let mut by_start: Vec<&Input> = inputs.iter().collect();
    by_start.sort_by(|x, y| x.block.started_unix_s.total_cmp(&y.block.started_unix_s));
    let mut latest: Option<&Input> = None;
    for i in by_start {
        if let Some(p) = latest.filter(|p| p.block.ended_unix_s > i.block.started_unix_s) {
            return Err(format!(
                "{} started {:.1} s before {} ended: two blocks cannot have run at once on one server, so they ran on \
                 different servers (or with different clocks), which no design compares",
                i.name,
                p.block.ended_unix_s - i.block.started_unix_s,
                p.name
            ));
        }
        if latest.is_none_or(|p| i.block.ended_unix_s > p.block.ended_unix_s) {
            latest = Some(i);
        }
    }
    Ok(())
}

/// One arm's blocks in index order, numbered from 0 without gaps or repeats.
fn arm<'a>(inputs: &'a [Input], label: &str) -> Result<Vec<&'a Input>, String> {
    let mut by: BTreeMap<u32, &Input> = BTreeMap::new();
    for i in inputs.iter().filter(|i| i.block.arm == label) {
        if let Some(prev) = by.insert(i.block.block, i) {
            return Err(format!("{label} block {} is given twice ({} and {})", i.block.block, prev.name, i.name));
        }
    }
    if let Some((k, (index, i))) = by.iter().enumerate().find(|(k, (index, _))| **index as usize != *k) {
        return Err(format!(
            "{label} blocks must be numbered from 0 without gaps: block {k} is missing ({} is block {index})",
            i.name
        ));
    }
    Ok(by.into_values().collect())
}

/// Everything two blocks must share: the seed, class, shapes, window, rule, request extras (between arms only with
/// `allow_request_diff`), every shape measured on the step clock with decode and tokens per step counted the same way,
/// and GPU state that is known, equal in power limits and unthrottled. Returns what a waiver left unchecked.
fn comparable(inputs: &[Input], opts: &Options) -> Result<Vec<String>, String> {
    let differ = |what: &str, r: &Input, a: &dyn std::fmt::Debug, i: &Input, b: &dyn std::fmt::Debug| {
        format!("{what} differs: {a:?} in {}, {b:?} in {}", r.name, i.name)
    };
    let first = &inputs[0];
    let f = &first.block;
    // Anchored to the first block that carries each field, never to inputs[0]: a field-less first block (a block of
    // the shape written before the field existed) must not hide two later, different runs or builds.
    let run_ref = inputs.iter().find(|i| i.block.run.is_some());
    let build_ref = inputs.iter().find(|i| i.tool_build.is_some());
    let known = |x: &Block| !x.key.power_limits_w.is_empty() && x.key.power_limits_w.iter().all(Option::is_some);
    let powered = inputs.iter().find(|i| known(&i.block));
    for i in inputs {
        let b = &i.block;
        // Two runs' blocks were measured against different directories' blocks, so nothing pairs them.
        if let Some(r) = run_ref
            && let (Some(a), Some(other)) = (&r.block.run, &b.run)
            && a != other
        {
            return Err(format!(
                "the run differs: {a:?} in {}, {other:?} in {} (blocks of two runs are not one comparison)",
                r.name, i.name
            ));
        }
        if let Some(r) = build_ref
            && let (Some(a), Some(other)) = (&r.tool_build, &i.tool_build)
            && a != other
        {
            return Err(differ("tool_build", r, a, i, other));
        }
        if b.seed != f.seed {
            return Err(differ("the seed", first, &f.seed, i, &b.seed));
        }
        if b.class != f.class {
            return Err(differ("the change class", first, &f.class.as_str(), i, &b.class.as_str()));
        }
        if b.key.shapes_sha256 != f.key.shapes_sha256 {
            let what = "the shape definitions (shapes_sha256)";
            return Err(differ(what, first, &f.key.shapes_sha256, i, &b.key.shapes_sha256));
        }
        if b.skip_steps != f.skip_steps {
            return Err(differ("skip_steps", first, &f.skip_steps, i, &b.skip_steps));
        }
        if b.key.verdict_sha256 != f.key.verdict_sha256 {
            let what = "the verdict rule (verdict_sha256)";
            return Err(differ(what, first, &f.key.verdict_sha256, i, &b.key.verdict_sha256));
        }
        // Within an arm the request extras never change; between arms only when the switch is a request field.
        let what = "the shared request extras (request_sha256)";
        let own = inputs.iter().find(|j| j.block.arm == b.arm).expect("the block itself");
        if b.key.request_sha256 != own.block.key.request_sha256 {
            return Err(differ(what, own, &own.block.key.request_sha256, i, &b.key.request_sha256) + " within one arm");
        }
        if b.key.request_sha256 != f.key.request_sha256 && !opts.allow_request_diff {
            let hint = " (pass --allow-request-diff when the arm switch is a request field)";
            return Err(differ(what, first, &f.key.request_sha256, i, &b.key.request_sha256) + hint);
        }
        let ids = |x: &Block| x.shapes.iter().map(|m| m.shape.id.clone()).collect::<Vec<_>>();
        if ids(b) != ids(f) {
            return Err(differ("the measured shapes", first, &ids(f), i, &ids(b)));
        }
        if let Some(m) = b.shapes.iter().find(|m| m.summary.is_none()) {
            return Err(format!(
                "{}: shape {} was not measured ({}): re-measure that block",
                i.name,
                m.shape.id,
                m.unmeasured.as_deref().unwrap_or("no reason recorded")
            ));
        }
        // Older blocks timed pooled frame gaps, which read a skipped frame as a slow step.
        let pre_clock =
            |m: &MeasuredShape| m.passes.iter().filter_map(|p| p.stats.as_ref()).any(|s| s.stream_steps == 0);
        if let Some(m) = b.shapes.iter().find(|m| pre_clock(m)) {
            return Err(format!(
                "{}: shape {} was measured before the shared step clock (an older sonde-llm): re-measure that block",
                i.name, m.shape.id
            ));
        }
        let counted_alike = |what: &str, exact: fn(&ShapeSummary) -> bool, yes: &str, no: &str| {
            let exact = |m: &MeasuredShape| m.summary.as_ref().is_some_and(exact);
            match f.shapes.iter().zip(&b.shapes).find(|(x, y)| exact(x) != exact(y)) {
                Some((x, y)) => Err(format!(
                    "shape {}: {what} was counted {} in {} and {} in {} (usage on every frame missing in one): the \
                     values are not comparable",
                    x.shape.id,
                    if exact(x) { yes } else { no },
                    first.name,
                    if exact(y) { yes } else { no },
                    i.name
                )),
                None => Ok(()),
            }
        };
        counted_alike("decode", |s| s.decode_in_window, "inside the steady window", "over whole streams")?;
        counted_alike(
            "tokens per step",
            |s| s.tokens_per_step_exact,
            "exactly over the window",
            "over whole requests",
        )?;
        gpu_state(i, opts.waive_gpu_state)?;
        if let Some(p) = powered.filter(|p| known(b) && p.block.key.power_limits_w != b.key.power_limits_w) {
            let what = "the GPU power limits (W)";
            return Err(differ(what, p, &p.block.key.power_limits_w, i, &b.key.power_limits_w));
        }
    }
    // A build string unknown in any block, or a shared dirty/unknown one, proves less than a committed revision.
    let unknown: Vec<&str> = inputs.iter().filter(|i| i.tool_build.is_none()).map(|i| i.name.as_str()).collect();
    let builds: BTreeSet<&str> = inputs.iter().filter_map(|i| i.tool_build.as_deref()).collect();
    let mut build_warnings = Vec::new();
    if unknown.is_empty() && builds.len() == 1 {
        let build = *builds.first().expect("one build string");
        if super::measure::build_unproven(build) {
            build_warnings.push(format!(
                "tool build {build:?} is not a committed revision: equal strings across blocks prove no more than \
                 that"
            ));
        }
    }
    if !unknown.is_empty() {
        build_warnings.push(format!(
            "the tool build is unknown in {} (written before receipts recorded one): a build change could pass for \
             the arms' difference",
            unknown.join(", ")
        ));
    }
    // Under the waiver, limits known for some blocks and not others leave the arms' caps uncompared.
    let mut by_arm: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for i in inputs {
        let e = by_arm.entry(i.block.arm.as_str()).or_default();
        e.0 += usize::from(known(&i.block));
        e.1 += 1;
    }
    let partial = by_arm.values().any(|&(k, _)| k > 0) && by_arm.values().any(|&(k, n)| k < n);
    let mut warnings = match powered.filter(|_| partial) {
        Some(p) => vec![format!(
            "power limits recorded in {} blocks ({:?} W): --waive-gpu-state leaves the rest unchecked, so the arms' \
             power caps may differ",
            by_arm.iter().map(|(arm, (k, n))| format!("{k} of {n} {arm}")).collect::<Vec<_>>().join(", "),
            p.block.key.power_limits_w
        )],
        None => Vec::new(),
    };
    warnings.extend(build_warnings);
    warnings.extend(hardware(inputs)?);
    Ok(warnings)
}

/// The driver the block's GPU samples report (one per host); None when none reports it.
fn drivers(b: &Block) -> Option<Vec<String>> {
    let d: BTreeSet<&str> = b.gpu_before.iter().chain(&b.gpu_after).filter_map(|g| g.driver.as_deref()).collect();
    (!d.is_empty()).then(|| d.into_iter().map(str::to_string).collect())
}

/// The cards' UUIDs ordered by bus ID, so enumeration order does not matter; None unless every card has both.
fn cards(i: &Input) -> Option<Vec<String>> {
    let mut c: Vec<(&str, &str)> =
        i.gpus.iter().map(|g| Some((g.pci_bus_id.as_deref()?, g.uuid.as_deref()?))).collect::<Option<_>>()?;
    c.sort_unstable();
    (!c.is_empty()).then(|| c.into_iter().map(|(_, uuid)| uuid.to_string()).collect())
}

/// Every card's link width after the last pass, sorted (which card is which is `cards`' rule); None unless all known.
fn widths(b: &Block) -> Option<Vec<String>> {
    let mut w: Vec<u32> = b.gpu_after.iter().map(|g| g.pcie_width).collect::<Option<_>>()?;
    w.sort_unstable();
    (!w.is_empty()).then(|| w.into_iter().map(|x| format!("x{x}")).collect())
}

/// The hardware blocks must share where both know it: the driver, the cards and the after-pass link width (link
/// generation and an idle width drop with the load, so neither is compared). Unknown in a block (an older sonde-llm,
/// a field nvidia-smi did not report) is a warning naming the field, never a refusal and never the GPU-state waiver's.
fn hardware(inputs: &[Input]) -> Result<Vec<String>, String> {
    let moved =
        |b: &Block| !b.gpu_before.is_empty() && !b.gpu_after.is_empty() && b.gpu_before.len() != b.gpu_after.len();
    if let Some(i) = inputs.iter().find(|i| moved(&i.block)) {
        let (before, after) = (i.block.gpu_before.len(), i.block.gpu_after.len());
        return Err(format!("{}: the GPU count changed during the block ({before} before, {after} after)", i.name));
    }
    type Of = fn(&Input) -> Option<Vec<String>>;
    let fields: [(&str, Of); 3] = [
        ("the GPU driver", |i| drivers(&i.block)),
        ("the GPU card set (UUIDs by bus ID)", cards),
        ("the after-pass PCIe link width", |i| widths(&i.block)),
    ];
    let mut warnings = Vec::new();
    for (what, of) in fields {
        let values: Vec<(&Input, Option<Vec<String>>)> = inputs.iter().map(|i| (i, of(i))).collect();
        let mut known = values.iter().filter_map(|(i, v)| Some((i, v.as_ref()?)));
        if let Some((p, pv)) = known.next()
            && let Some((i, v)) = known.find(|(_, v)| *v != pv)
        {
            let (a, b) = (pv.join(", "), v.join(", "));
            let why = "a hardware change between blocks would pass for the arms' difference";
            return Err(format!("{what} differs: {a} in {}, {b} in {} ({why})", p.name, i.name));
        }
        let mut by_arm: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
        for (i, v) in &values {
            let e = by_arm.entry(i.block.arm.as_str()).or_default();
            e.0 += usize::from(v.is_none());
            e.1 += 1;
        }
        if by_arm.values().any(|&(unknown, _)| unknown > 0) {
            warnings.push(format!(
                "{what} unknown in {} blocks (an older sonde-llm, or nvidia-smi gave no value): not compared there, \
                 so a change in it could pass for the arms' difference",
                by_arm.iter().map(|(arm, (u, n))| format!("{u} of {n} {arm}")).collect::<Vec<_>>().join(", ")
            ));
        }
    }
    Ok(warnings)
}

/// A block's GPU state must be known (unless waived), keep its power limits through the block, and show no throttle
/// reason outside normal operation.
fn gpu_state(i: &Input, waive: bool) -> Result<(), String> {
    let b = &i.block;
    let all = || b.gpu_before.iter().map(|g| ("before", g)).chain(b.gpu_after.iter().map(|g| ("after", g)));
    let unknown = if b.key.power_limits_w.is_empty() || b.gpu_before.is_empty() || b.gpu_after.is_empty() {
        Some("no GPU state recorded (telemetry.nvidia_smi off, or nvidia-smi failed)")
    } else if b.key.power_limits_w.iter().any(Option::is_none) || all().any(|(_, g)| g.power_limit_w.is_none()) {
        Some("a GPU reported no power limit")
    } else if all().any(|(_, g)| g.throttle_reasons.is_none()) {
        Some("a GPU reported no throttle reasons")
    } else {
        None
    };
    if let Some(why) = unknown
        && !waive
    {
        return Err(format!(
            "{}: {why}, so the arms' power caps and clock throttling are unknown: record GPU state \
             (telemetry.nvidia_smi) or pass --waive-gpu-state",
            i.name
        ));
    }
    let after = |g: &GpuState| b.gpu_after.iter().find(|a| a.index == g.index);
    for g in &b.gpu_before {
        if let Some(a) = after(g)
            && a.power_limit_w.is_some()
            && g.power_limit_w.is_some()
            && a.power_limit_w != g.power_limit_w
        {
            return Err(format!(
                "{}: GPU {}'s power limit changed during the block ({:?} W before, {:?} W after)",
                i.name, g.index, g.power_limit_w, a.power_limit_w
            ));
        }
    }
    for (when, g) in all() {
        let Some(raw) = &g.throttle_reasons else { continue };
        let digits = raw.trim().trim_start_matches("0x").trim_start_matches("0X");
        let bits = u64::from_str_radix(digits, 16)
            .map_err(|_| format!("{}: GPU {}'s throttle reasons {raw:?} are not a hex bitmask", i.name, g.index))?;
        let abnormal = bits & !BENIGN_THROTTLE;
        if abnormal != 0 {
            let mut names: Vec<String> =
                THROTTLE_NAMES.iter().filter(|(bit, _)| abnormal & bit != 0).map(|(_, n)| n.to_string()).collect();
            let unknown = abnormal & !THROTTLE_NAMES.iter().fold(0, |m, (bit, _)| m | bit);
            if unknown != 0 {
                names.push(format!("unrecognized reason {unknown:#x}"));
            }
            return Err(format!(
                "{}: GPU {} was throttled {when} the block ({}; reasons {raw}): its clocks were held down for a cause \
                 the other blocks may not share",
                i.name,
                g.index,
                names.join(", ")
            ));
        }
    }
    Ok(())
}

/// The rule every block was measured under, copied into each and matching its hash.
fn rule_of(inputs: &[Input]) -> Result<VerdictConfig, String> {
    for i in inputs {
        let Some(cfg) = &i.block.verdict else {
            return Err(format!(
                "{}: the block carries no copy of bench.verdict (measured by an older sonde-llm): re-measure it",
                i.name
            ));
        };
        if sha256_json(cfg) != i.block.key.verdict_sha256 {
            return Err(format!("{}: the block's copy of bench.verdict does not match its verdict_sha256", i.name));
        }
    }
    Ok(inputs[0].block.verdict.clone().expect("checked above"))
}

/// The rule the blocks are read under: their own, or with `--guard` over a flatness rule a guard whose every margin is
/// at least `GUARD_MARGIN`. A guard rule reads the same with or without the flag.
fn read_as(own: VerdictConfig, flag: bool) -> (VerdictConfig, Option<Guard>) {
    if own.guard {
        let g = Guard { margin: own.margin, source: GuardSource::Rule, blocks_margin: None };
        return (own, Some(g));
    }
    if !flag {
        return (own, None);
    }
    let lifted = VerdictConfig {
        margin: own.margin.max(GUARD_MARGIN),
        shape_margins: own.shape_margins.iter().map(|(k, m)| (k.clone(), m.max(GUARD_MARGIN))).collect(),
        guard: true,
        ..own.clone()
    };
    let g = Guard { margin: lifted.margin, source: GuardSource::Flag, blocks_margin: Some(own.margin) };
    (lifted, Some(g))
}

/// Blocks with one index must have sent the same prompts in both arms.
fn same_prompts(base: &[&Input], cand: &[&Input]) -> Result<(), String> {
    for (b, c) in base.iter().zip(cand) {
        for (x, y) in b.block.shapes.iter().zip(&c.block.shapes) {
            if x.prompts_sha256 != y.prompts_sha256 {
                return Err(format!(
                    "block {}, shape {}: the arms sent different prompts (context sized to {} units in {}, {} in {}): a \
                     different tokenizer or template sizes them differently, so the arms did not run the same requests",
                    b.block.block, x.shape.id, x.context_units, b.name, y.context_units, c.name
                ));
            }
        }
    }
    Ok(())
}

/// The boot each arm ran on, after any assumption.
struct Boots {
    base: Option<String>,
    candidate: Option<String>,
}

/// The design from the blocks' boot ids; an assumption only fills in blocks that carry none, and never contradicts
/// those that do.
fn design(base: &[&Input], cand: &[&Input], assume: Option<BootAssumption>) -> Result<(Design, Boots), String> {
    let ids = |a: &[&Input]| -> (BTreeSet<String>, Vec<String>) {
        let known = a.iter().filter_map(|i| i.block.boot.as_ref().map(|b| b.id.clone())).collect();
        let missing = a.iter().filter(|i| i.block.boot.is_none()).map(|i| i.name.clone()).collect();
        (known, missing)
    };
    let ((bk, bm), (ck, cm)) = (ids(base), ids(cand));
    for (label, known) in [(&base[0].block.arm, &bk), (&cand[0].block.arm, &ck)] {
        if known.len() > 1 {
            return Err(format!(
                "the {label} blocks ran on {} boots ({}): replicated boots are out of scope, since pooling pairs \
                 clustered by boot would understate the error; compare inside one boot, or one boot per arm",
                known.len(),
                known.iter().cloned().collect::<Vec<_>>().join(", ")
            ));
        }
    }
    let (b, c) = (bk.into_iter().next(), ck.into_iter().next());
    let same = match (&b, &c) {
        (Some(x), Some(y)) => Some(x == y),
        _ => None,
    };
    let missing: Vec<String> = bm.into_iter().chain(cm).collect();
    if !missing.is_empty() && assume.is_none() {
        return Err(format!(
            "{} carry no boot id, so the design cannot be read from the blocks: pass --boot-id to measure, or say \
             which design ran with --assume-same-boot or --assume-different-boots",
            missing.join(", ")
        ));
    }
    let design = match (assume, same) {
        (None, Some(true)) | (Some(BootAssumption::SameBoot), Some(true) | None) => Design::SameBoot,
        (None, Some(false)) | (Some(BootAssumption::DifferentBoots), Some(false) | None) => Design::OneBootPerArm,
        (None, None) => unreachable!("blocks without a boot id need an assumption, checked above"),
        (Some(a), Some(_)) => {
            return Err(format!(
                "--assume-{} contradicts the boot ids the blocks carry (base {}, candidate {})",
                if a == BootAssumption::SameBoot { "same-boot" } else { "different-boots" },
                b.as_deref().unwrap_or("?"),
                c.as_deref().unwrap_or("?")
            ));
        }
    };
    let boots = match design {
        Design::SameBoot => {
            let one = b.or(c);
            Boots { base: one.clone(), candidate: one }
        }
        Design::OneBootPerArm => Boots { base: b, candidate: c },
    };
    Ok((design, boots))
}

/// An image change needs a boot: an arm holds one image, and arms in one boot hold the same one.
fn one_image(base: &[&Input], cand: &[&Input], design: Design) -> Result<(), String> {
    let digests =
        |a: &[&Input]| -> BTreeSet<String> { a.iter().filter_map(|i| i.block.key.image_digest.clone()).collect() };
    let list = |d: &BTreeSet<String>| d.iter().cloned().collect::<Vec<_>>().join(", ");
    let (b, c) = (digests(base), digests(cand));
    for (a, d) in [(base, &b), (cand, &c)] {
        if d.len() > 1 {
            return Err(format!(
                "the {} blocks ran {} image digests ({}): an image change needs a boot, so the arm ran on more than \
                 one; compare inside one boot, or one boot per arm",
                a[0].block.arm,
                d.len(),
                list(d)
            ));
        }
    }
    if design == Design::SameBoot && !b.is_empty() && !c.is_empty() && b != c {
        return Err(format!(
            "the arms ran different images ({} {}, {} {}), which one process cannot: the same-boot design (one boot \
             id, or --assume-same-boot) would drop the boot floor their separate boots need; give each arm its own \
             --boot-id",
            base[0].block.arm,
            list(&b),
            cand[0].block.arm,
            list(&c)
        ));
    }
    Ok(())
}

fn floor_missing(shape: &str, boots: &Boots, e: String) -> String {
    format!(
        "{e}. The arms ran on different boots (base {}, candidate {}), so every shape needs \
         bench.verdict.boot_floors.{shape} = {{\"sd\": ..., \"boots\": ...}} in the profile before measuring (blocks \
         copy the rule). To calibrate: measure one build on several boots with the same seed and block layout, take \
         sd = √2 × the standard deviation of the boots' mean ln(statistic), pass noise kept in, and boots = their \
         count; or compare both arms inside one boot",
        boots.base.as_deref().unwrap_or("?"),
        boots.candidate.as_deref().unwrap_or("?")
    )
}

/// When a cross-boot `BootFloor` declares a `calibration` binding, verify its five binding keys against this shape's
/// actual deciding statistic, class, shape definition hash and base build (`model`, `image_digest`). Legacy
/// shape-only floors (`calibration: None`) remain accepted for backwards compatibility.
fn floor_calibration_mismatch(
    id: &str,
    cfg: &VerdictConfig,
    statistic: Statistic,
    block: &Block,
    base: &Block,
) -> Option<String> {
    let cal = cfg.boot_floors.get(id).and_then(|f| f.calibration.as_ref())?;
    let shape_cfg = &measured(block, id).shape;
    let shapes: Vec<&crate::schema::ShapeConfig> = block.shapes.iter().map(|m| &m.shape).collect();
    let continuous_usage = [true, false].into_iter().find(|&cu| {
        sha256_json(&json!({"shapes": shapes, "skip_steps": block.skip_steps, "continuous_usage": cu}))
            == block.key.shapes_sha256
    });
    let shape_sha = continuous_usage
        .map(|cu| sha256_json(&json!({"shape": shape_cfg, "skip_steps": block.skip_steps, "continuous_usage": cu})));
    let mut mismatched = Vec::new();
    if cal.statistic != statistic {
        mismatched.push(format!("statistic (calibrated {:?}, deciding {:?})", cal.statistic, statistic));
    }
    if cal.class != block.class {
        mismatched.push(format!("class (calibrated {}, block {})", cal.class.as_str(), block.class.as_str()));
    }
    if shape_sha.as_deref() != Some(cal.shape_sha256.as_str()) {
        mismatched.push("shape_sha256".to_string());
    }
    if cal.model != base.key.model {
        mismatched.push(format!("model (calibrated {:?}, base {:?})", cal.model, base.key.model));
    }
    if base.key.image_digest.as_deref() != Some(cal.image_digest.as_str()) {
        mismatched.push("image_digest".to_string());
    }
    (!mismatched.is_empty()).then(|| {
        format!(
            "{id}: boot floor calibration does not match this run in {}: recalibrate the boot floor for this \
             statistic, class, shape and base build, or compare inside one boot",
            mismatched.join(", ")
        )
    })
}

fn measured<'a>(b: &'a Block, id: &str) -> &'a MeasuredShape {
    b.shape(id).expect("comparable() checked every block measures every shape")
}

fn summary<'a>(b: &'a Block, id: &str) -> &'a ShapeSummary {
    measured(b, id).summary.as_ref().expect("comparable() checked every shape has a summary")
}

/// Why this block's cell for the shape is void, when it is: a disturbance measure retried and could not better.
fn void_reason<'a>(b: &'a Block, id: &str) -> Option<&'a str> {
    b.shape(id).and_then(|m| m.void.as_deref())
}

/// The block indices whose cells for this shape are not void in either arm: the pairs a look may read.
fn live_pairs(a: &Arms, id: &str) -> Vec<usize> {
    (0..a.pairs).filter(|&k| void_reason(a.base[k], id).is_none() && void_reason(a.cand[k], id).is_none()).collect()
}

/// The block indices whose cell for this shape is void, per arm, among the paired blocks.
fn void_blocks(a: &Arms, id: &str) -> ByArm<Vec<u32>> {
    let pick = |arm: &[&Block]| -> Vec<u32> {
        (0..a.pairs).filter(|&k| void_reason(arm[k], id).is_some()).map(|k| k as u32).collect()
    };
    ByArm { base: pick(&a.base), candidate: pick(&a.cand) }
}

fn no_voids(v: &ByArm<Vec<u32>>) -> bool {
    v.base.is_empty() && v.candidate.is_empty()
}

/// ln(decode time / its stall-free time) over these blocks: each pass's gaps at their mean, against the same gaps at
/// the mean without stalls.
fn stall_cost(blocks: &[&Block], id: &str) -> f64 {
    let (mut total, mut steady) = (0.0, 0.0);
    for p in blocks.iter().flat_map(|b| &measured(b, id).passes).filter_map(|p| p.stats.as_ref()) {
        total += f64::from(p.gaps) * p.step_ms;
        steady += f64::from(p.gaps) * p.step_ms_ex_stalls;
    }
    if total > 0.0 && steady > 0.0 { (total / steady).ln() } else { 0.0 }
}

fn flags(blocks: &[&Block], id: &str) -> Vec<String> {
    // A void cell's frames are not evidence for the statistic, in either read: only the kept summaries of the void
    // pairs enter the shadow.
    blocks
        .iter()
        .filter(|b| void_reason(b, id).is_none())
        .flat_map(|b| measured(b, id).flags.iter().filter(|f| f.as_str() != FLAG_SHORT_OVERLAP).cloned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Per-pair log ratios of one summary field.
fn ratios(a: &Arms, id: &str, field: impl Fn(&ShapeSummary) -> f64, faster: Faster) -> Result<Vec<f64>, String> {
    (0..a.pairs)
        .map(|k| {
            let (b, c) = (field(summary(a.base[k], id)), field(summary(a.cand[k], id)));
            speed_log_ratio(b, c, faster).ok_or_else(|| {
                format!("block {k}, shape {id}: a non-positive value ({b} against {c}) cannot be compared")
            })
        })
        .collect()
}

/// The first block (by index, then start time) whose frames carry a flag for this shape, other than `chance` ones.
fn first_flagged(a: &Arms, id: &str, chance: &[String]) -> Option<Switch> {
    let real = |b: &Block| -> Vec<String> {
        measured(b, id)
            .flags
            .iter()
            .filter(|f| !chance.contains(f) && f.as_str() != FLAG_SHORT_OVERLAP)
            .cloned()
            .collect()
    };
    a.base
        .iter()
        .chain(&a.cand)
        .filter(|b| void_reason(b, id).is_none() && !real(b).is_empty())
        .min_by(|x, y| x.block.cmp(&y.block).then(x.started_unix_s.total_cmp(&y.started_unix_s)))
        .map(|b| Switch { arm: b.arm.clone(), block: b.block, flags: real(b) })
}

/// A block's share of double gaps for this shape, pooled over its passes.
fn skipped_share(b: &Block, id: &str) -> f64 {
    pooled_double_share(measured(b, id).passes.iter().filter_map(|p| p.stats.as_ref())).unwrap_or(0.0)
}

/// Whether `more`'s skipped-frame share credibly exceeds `less`'s, block pair by block pair (one index, one prompt
/// set): a held-back frame recurs where the same text comes back, so double gaps cluster by prompt set and the gaps
/// are not independent samples. Under two pairs the flag is taken as given.
fn skips_more(more: &[&Block], less: &[&Block], pairs: usize, id: &str) -> bool {
    let d: Vec<f64> = (0..pairs).map(|k| skipped_share(more[k], id) - skipped_share(less[k], id)).collect();
    credibly_positive(&d).unwrap_or(true)
}

/// `rule` decides the shape (with the boot floor across boots); `same` is the rule within one boot, for tokens per
/// step.
#[allow(clippy::too_many_arguments)]
fn shape_verdict(
    id: &str,
    cfg: &VerdictConfig,
    rule: &Rule,
    same: &Rule,
    class: ChangeClass,
    metric: Option<MetricOverride>,
    a: &Arms,
    include_void: bool,
    auto_step: bool,
) -> Result<ShapeVerdict, String> {
    // Frames flags come from non-void blocks in both reads: a cell voided for a disturbance cannot switch the
    // statistic, and its kept summary is the only evidence the shadow takes from it.
    let fl = ByArm { base: flags(&a.base, id), candidate: flags(&a.cand, id) };
    // Void cells are not evidence for the statistic: the reported read uses the pairs and blocks that remain. The
    // shadow read (`include_void`) keeps their summaries, so a dropped pair can only ever refuse a PASS, never add one.
    let reads = if include_void { (0..a.pairs).collect::<Vec<_>>() } else { live_pairs(a, id) };
    let p = Arms {
        base: reads.iter().map(|&k| a.base[k]).collect(),
        cand: reads.iter().map(|&k| a.cand[k]).collect(),
        pairs: reads.len(),
    };
    // A skipped-frames flag is real only where the flagged arm skips more than the other beyond chance: a loaded host
    // scatters a few double gaps over every arm.
    let skipped = |f: &Vec<String>| f.iter().any(|x| x == FLAG_SKIPPED);
    let (sb, sc) = (skipped(&fl.base), skipped(&fl.candidate));
    let real = (sc && skips_more(&p.cand, &p.base, p.pairs, id)) || (sb && skips_more(&p.base, &p.cand, p.pairs, id));
    let chance_flags: Vec<String> = if (sb || sc) && !real { vec![FLAG_SKIPPED.into()] } else { Vec::new() };
    let mean_share = |x: &[&Block]| mean(&x.iter().map(|b| skipped_share(b, id)).collect::<Vec<_>>());
    let shares = (sb || sc)
        .then(|| mean_share(&p.base).zip(mean_share(&p.cand)).map(|(base, candidate)| ByArm { base, candidate }))
        .flatten();
    let any: Vec<&String> = fl
        .base
        .iter()
        .chain(&fl.candidate)
        .filter(|f| !chance_flags.contains(f))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    // Explicit `--metric` overrides everything; otherwise flagged frames fall back to decode rate (frames may not be
    // engine steps) even when `auto_step` is active; otherwise automatic step time (every block carries
    // telemetry.step_ms) decides on stall-free step time, or the class default applies.
    let (statistic, statistic_reason) = if let Some(m) = metric.filter(|_| !auto_step) {
        match m {
            MetricOverride::StepMs => (Statistic::StepMsExStalls, "--metric step-ms".to_string()),
            MetricOverride::EngineStepMs => (Statistic::EngineStepMs, "--metric engine-step-ms".to_string()),
            MetricOverride::DecodeTokS => (Statistic::DecodeTokS, "--metric decode-tok-s".to_string()),
            MetricOverride::Ttft => (Statistic::TtftSP50, "--metric ttft".to_string()),
        }
    } else if !any.is_empty() {
        let names = any.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ");
        (Statistic::DecodeTokS, format!("frames flagged {names}: frames may not be steps"))
    } else if auto_step {
        (
            Statistic::StepMsExStalls,
            "auto: paired blocks carry telemetry.step_ms; step time decides (lower is better)".to_string(),
        )
    } else {
        match class {
            ChangeClass::Identical => (Statistic::StepMsExStalls, "class identical".to_string()),
            ChangeClass::Numerics => (Statistic::DecodeTokS, "class numerics".to_string()),
            // A kernel or graph change: step time decides, with acceptance reported apart and a judged KL report
            // gating a PASS.
            ChangeClass::Kernel => (Statistic::StepMsExStalls, "class kernel".to_string()),
        }
    };
    let reads_step = auto_step || (metric.is_none() && matches!(class, ChangeClass::Identical | ChangeClass::Kernel));
    // Step time is read until a flag appears; one that appears after block 0 changes every look.
    let switched = reads_step.then(|| first_flagged(a, id, &chance_flags)).flatten().filter(|f| f.block > 0);
    let d: Vec<f64> = (0..p.pairs)
        .map(|k| {
            let b = statistic.of_block(p.base[k], id)?;
            let c = statistic.of_block(p.cand[k], id)?;
            speed_log_ratio(b, c, statistic.faster()).ok_or_else(|| {
                format!("block {k}, shape {id}: a non-positive value ({b} against {c}) cannot be compared")
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let gain_shape = cfg.gain_shapes.iter().any(|g| g == id);
    let decision = if gain_shape { rule.seeking_gain(&d) } else { rule.sequential(&d) };
    let cap = |x: &[f64]| x[..x.len().min(rule.max_pairs())].to_vec();
    let capped = &cap(&d);
    let tps_all = ratios(&p, id, |s| s.tokens_per_step, Faster::Higher)?;
    let tps = cap(&tps_all);
    let step = mean(&ratios(&p, id, |s| s.step_ms_ex_stalls, Faster::Lower)?);
    let tokens_per_step = mean(&tps_all);
    let decode_logs: Option<Vec<f64>> = (0..p.pairs)
        .map(|k| {
            speed_log_ratio(summary(p.base[k], id).decode_tok_s, summary(p.cand[k], id).decode_tok_s, Faster::Higher)
        })
        .collect();
    let decode = decode_logs.as_ref().and_then(|d| mean(d));
    let pct = |x: Option<f64>| x.map(|v| (v.exp() - 1.0) * 100.0);
    // An estimate only while the deciding statistic is still undecided (a frozen decision is not reopened).
    let pairs_to_decide = match decision.map(|l| l.decision) {
        None | Some(Decision::Undecided) => paired_summary(capped).and_then(|s| rule.pairs_to_decide(&s)),
        _ => None,
    };
    let (pb, pc) = (&p.base, &p.cand);
    let stalls = |x: &[&Block]| x.iter().map(|b| u64::from(summary(b, id).stalls)).sum::<u64>();
    let floor = cfg.boot_floors.get(id).filter(|_| rule.boot_floor() > 0.0);
    // Under the guard, or for a kernel change, stepped time decides while interpolation cannot see a net decode loss;
    // the decode-rate look refuses a PASS on a credible regression past the margin. When `--metric step-ms` or
    // `engine-step-ms` is explicit, step time decides directly without decode-rate/acceptance masking wins. Automatic
    // step time still records the look so a loss past the guard margin can refuse a PASS.
    let decode_rate = if auto_step && statistic == Statistic::StepMsExStalls {
        decode_logs.as_ref().and_then(|d| rule.look(&cap(d)).map(LookRecord::from))
    } else if !auto_step
        && metric.is_none_or(|m| !m.is_step_time())
        && (cfg.guard || class == ChangeClass::Kernel)
        && statistic == Statistic::StepMsExStalls
    {
        rule.look(&cap(&ratios(&p, id, |s| s.decode_tok_s, Faster::Higher)?)).map(LookRecord::from)
    } else {
        None
    };
    Ok(ShapeVerdict {
        id: id.into(),
        concurrency: measured(a.base[0], id).shape.concurrency,
        statistic,
        statistic_reason,
        switched,
        margin: rule.margin(),
        boot_floor: floor.map(|f| FloorUsed { sd: f.sd, boots: f.boots, bound: rule.boot_floor() }),
        gain_shape,
        decision: decision.map(LookRecord::from),
        all_pairs: rule.look(capped).map(LookRecord::from),
        lag1: lag1_autocorrelation(&d),
        step,
        tokens_per_step,
        decode,
        step_pct: pct(step),
        tokens_per_step_pct: pct(tokens_per_step),
        decode_pct: pct(decode),
        pairs_to_decide,
        step_with_stalls: mean(&cap(&ratios(&p, id, |s| s.step_ms, Faster::Lower)?)),
        acceptance: reads_step.then(|| same.look(&tps).map(LookRecord::from)).flatten(),
        decode_rate,
        stalls: ByArm { base: stalls(pb), candidate: stalls(pc) },
        stall_cost: ByArm { base: stall_cost(pb, id), candidate: stall_cost(pc, id) },
        void: void_blocks(a, id),
        flags: fl,
        chance_flags,
        skipped_share: shares,
        d,
    })
}

fn pct(x: f64) -> String {
    format!("{:+.2} %", x * 100.0)
}

/// The outcome from the shapes' decisions, what refuses a PASS, the same-arm controls once the outcome is otherwise
/// final, and the next pair while it is not.
fn decide(v: &mut Verdict, cfg: &VerdictConfig, a: &Arms, shadows: &[ShapeVerdict]) -> Result<(), String> {
    let n = v.pairs;
    let decision = |s: &ShapeVerdict| s.decision.map(|l| l.decision);
    // A look can still help a shape while its live pairs are under the cap and the loop can physically add a pair:
    // voids shorten a shape's looks, but a permanently voiding arm must not be asked for pairs past the cap forever.
    let can_look = |s: &ShapeVerdict| s.d.len() < cfg.max_pairs && n < cfg.max_pairs;
    let mut void = Vec::new();
    let mut blockers = Vec::new();
    for s in &v.shapes {
        // A frozen flat or gain that every pair so far calls a regression is a contradiction, not a decision.
        if let (Some(f), Some(all)) = (s.decision, s.all_pairs)
            && matches!(f.decision, Decision::Flat | Decision::Gain)
            && all.decision == Decision::Regression
        {
            void.push(format!(
                "{}: {} frozen at {} pairs, but all {} pairs say regression ({} ±{:.2} %)",
                s.id,
                f.decision,
                f.pairs,
                all.pairs,
                pct(all.mean),
                all.half_width * 100.0
            ));
        }
        if v.design == Design::OneBootPerArm
            && let Some(reason) = floor_calibration_mismatch(&s.id, cfg, s.statistic, a.base[0], a.base[0])
        {
            void.push(reason);
        }
        // A cell whose every timed request prefilled against one that read its prefix is no speed difference: the
        // shape decides neither a gain nor a loss.
        let off = |b: &Block| b.shape(&s.id).and_then(|m| m.prefix).is_some_and(|p| p.cache_off);
        let split: Vec<String> =
            (0..a.pairs).filter(|&k| off(a.base[k]) != off(a.cand[k])).map(|k| k.to_string()).collect();
        if !split.is_empty() {
            void.push(format!(
                "{}: prefix_regime_mismatch in block(s) {}: one arm's timed passes read no cached prefix (prefix cache \
                 off or every prompt evicted) and the other's did not record that regime, so the two arms' timed \
                 passes cannot be taken to include the same prefill",
                s.id,
                split.join(", ")
            ));
        }
        blockers.extend(pass_blockers(s, s.d.len(), cfg.guard, v.class, v.metric, v.auto_step));
        // A disturbance the candidate causes cannot be dropped without the change being blamed.
        let (bv, cv) = (s.void.base.len(), s.void.candidate.len());
        if cv > bv {
            blockers.push(format!(
                "{}: the candidate voided {cv} pair(s), the base {bv}: a disturbance the change causes cannot be \
                 dropped without the change being blamed (re-measure the candidate's block or narrow the shape)",
                s.id
            ));
        }
        // Decode rate already decides a flagged shape, so under the guard a flag only the candidate carries is said,
        // not refused; its tokens per step are a guard check, not a test of identity.
        if cfg.guard {
            v.warnings.extend(candidate_only_flags(s));
        } else if v.class == ChangeClass::Identical
            && let Some(acc) = s.acceptance.filter(|l| matches!(l.decision, Decision::Gain | Decision::Regression))
        {
            v.warnings.push(format!(
                "{}: tokens per step moved under class identical ({} ±{:.2} %, {}): the change may not be identical; \
                 a numerics comparison decides on decode rate",
                s.id,
                pct(acc.mean),
                acc.half_width * 100.0,
                acc.decision
            ));
        }
    }
    blockers.extend(order_blockers(v, a));
    let ids = |pick: &dyn Fn(&ShapeVerdict) -> bool| {
        v.shapes.iter().filter(|s| pick(s)).map(|s| s.id.clone()).collect::<Vec<_>>()
    };
    let regressions = ids(&|s| decision(s) == Some(Decision::Regression));
    let pending: Vec<&ShapeVerdict> =
        v.shapes.iter().filter(|s| matches!(decision(s), None | Some(Decision::Undecided))).collect();
    // Class identical decides on step time, so tokens per step must show no loss before a PASS: more pairs can settle
    // an undecided look. The guard asks only for no credible loss, and explicit `--metric step-ms` / `engine-step-ms`
    // decides directly on step time without speculative acceptance variance stalling on MORE.
    let step_override = v.metric.is_some_and(MetricOverride::is_step_time);
    let unsettled: Vec<&ShapeVerdict> = v
        .shapes
        .iter()
        .filter(|s| {
            matches!(decision(s), Some(Decision::Flat | Decision::Gain))
                && v.class == ChangeClass::Identical
                && !cfg.guard
                && !step_override
                && s.acceptance.is_none_or(|l| l.decision == Decision::Undecided)
        })
        .collect();
    let acceptance_note = |s: &ShapeVerdict| {
        s.acceptance.map_or_else(String::new, |l| format!(" ({} ±{:.2} %)", pct(l.mean), l.half_width * 100.0))
    };
    let acceptance_pairs = |s: &ShapeVerdict| s.acceptance.map_or(s.d.len(), |l| l.pairs);
    let gained = v.shapes.iter().any(|s| s.gain_shape && decision(s) == Some(Decision::Gain));
    // Gain shapes keep looking past flat until one gains, while looks remain.
    let seeking = !cfg.gain_shapes.is_empty()
        && !gained
        && v.shapes.iter().any(|s| s.gain_shape && decision(s) == Some(Decision::Flat) && can_look(s));
    let more = pending.iter().any(|s| can_look(s)) || unsettled.iter().any(|s| can_look(s)) || seeking;
    let (mut outcome, mut reasons) = if !void.is_empty() {
        (Outcome::Void, void)
    } else if !regressions.is_empty() {
        let r = v.shapes.iter().filter(|s| regressions.contains(&s.id)).map(|s| {
            let l = s.decision.expect("a regression is a look");
            format!(
                "{}: regression ({} ±{:.2} % at {} pairs, margin {:.2} %)",
                s.id,
                pct(l.mean),
                l.half_width * 100.0,
                l.pairs,
                s.margin * 100.0
            )
        });
        (Outcome::Fail, r.collect())
    } else if more {
        let mut r: Vec<String> = pending
            .iter()
            .map(|s| match s.decision {
                None => format!("{}: {} pairs, the first look comes at {}", s.id, s.d.len(), cfg.min_pairs),
                Some(l) => {
                    format!(
                        "{}: undecided after {} pairs ({} ±{:.2} %)",
                        s.id,
                        l.pairs,
                        pct(l.mean),
                        l.half_width * 100.0
                    )
                }
            })
            .collect();
        r.extend(unsettled.iter().map(|s| {
            format!(
                "{}: tokens per step undecided after {} pairs{}: class identical decides on step time, so a PASS \
                 needs them flat",
                s.id,
                acceptance_pairs(s),
                acceptance_note(s)
            )
        }));
        if seeking {
            r.push(format!("no gain yet on {}: gain shapes look past flat", cfg.gain_shapes.join(", ")));
        }
        (Outcome::More, r)
    } else if !pending.is_empty() || !unsettled.is_empty() {
        let mut r = Vec::new();
        if !pending.is_empty() {
            let mut short = Vec::new();
            let mut long = Vec::new();
            for s in &pending {
                if s.d.len() < cfg.min_pairs {
                    short.push(format!(
                        "{}: {} pairs measured, {} dropped, still short of the first look of {}: re-measure the voided \
                         blocks",
                        s.id,
                        n,
                        n.saturating_sub(s.d.len()),
                        cfg.min_pairs
                    ));
                } else {
                    long.push(s.id.as_str());
                }
            }
            r.extend(short);
            if !long.is_empty() {
                r.push(format!(
                    "{}: still undecided at the cap of {} pairs: the owner's call",
                    long.join(", "),
                    cfg.max_pairs
                ));
            }
        }
        r.extend(unsettled.iter().map(|s| {
            format!(
                "{}: tokens per step still undecided at the cap of {} pairs{}: under class identical a PASS needs \
                 them flat; the owner's call",
                s.id,
                cfg.max_pairs,
                acceptance_note(s)
            )
        }));
        (Outcome::Fail, r)
    } else if !cfg.gain_shapes.is_empty() && !gained {
        (
            Outcome::Fail,
            vec![format!(
                "no gain on any gain shape ({}) by the cap of {} pairs",
                cfg.gain_shapes.join(", "),
                cfg.max_pairs
            )],
        )
    } else if !blockers.is_empty() {
        (Outcome::Fail, blockers.clone())
    } else {
        (Outcome::Pass, Vec::new())
    };
    // A PASS must also survive the shadow read that keeps the void cells' summaries: a dropped pair can only ever
    // refuse a PASS, never add one.
    if outcome == Outcome::Pass {
        // The shadow's same-arm controls come first: a drift the dropped blocks hide is a VOID, as the reported
        // controls' drift would be. The shadow look then refuses a PASS the dropped numbers contradict.
        let drift = shadow_control_drift(v, cfg, a, shadows)?;
        let shadow = shadow_blockers(v, cfg, shadows);
        if !drift.is_empty() {
            outcome = Outcome::Void;
            reasons = drift;
        } else if !shadow.is_empty() {
            outcome = Outcome::Fail;
            reasons = shadow;
        }
    }
    if outcome != Outcome::Fail || reasons != blockers {
        v.warnings.extend(blockers.iter().map(|b| format!("refuses a PASS: {b}")));
    }
    v.outcome = outcome;
    v.reasons = reasons;
    if matches!(v.outcome, Outcome::Pass | Outcome::Fail) {
        controls(v, cfg, a)?;
    }
    if v.outcome == Outcome::More {
        let order = pair_order(&v.seed, n);
        let (first, second) = match order {
            ArmOrder::BaseFirst => (&v.base, &v.candidate),
            ArmOrder::CandidateFirst => (&v.candidate, &v.base),
        };
        let arms = [first, second].into_iter().filter(|arm| arm.blocks <= n).map(|arm| arm.label.clone()).collect();
        // How many further pairs the undecided shapes need: the hard first look for a shape still short of it, the
        // variance estimate otherwise. A shape no look within the cap would decide makes the single estimate None:
        // a number for another shape must not hide it (its per-shape `pairs_to_decide` stays).
        let mut estimate: Option<usize> = None;
        let mut undecidable = false;
        for s in &v.shapes {
            if s.d.len() >= cfg.max_pairs {
                continue;
            }
            match s.decision.map(|l| l.decision) {
                None => {
                    let need = cfg.min_pairs.saturating_sub(s.d.len());
                    estimate = Some(estimate.map_or(need, |e| e.max(need)));
                }
                Some(Decision::Undecided) => match s.pairs_to_decide {
                    Some(total) => {
                        let need = total.saturating_sub(s.d.len());
                        estimate = Some(estimate.map_or(need, |e| e.max(need)));
                    }
                    None => undecidable = true,
                },
                _ => {}
            }
        }
        let pairs_estimate = (!undecidable).then_some(estimate).flatten();
        v.next = Some(Next { block: n, arms, pairs_estimate });
    }
    notes(v, cfg, a);
    Ok(())
}

/// Why a PASS would hide a slowdown the deciding statistic cannot see: stalls the candidate has beyond the base's
/// (counted beyond chance, or costing more time than the margin), stalls and a stall-free loss that add up past the
/// margin, later pairs whose mean fell past the margin after the decision froze, frames flags only the candidate
/// shows (outside the guard), and under class identical or the guard a credible loss of tokens per step; under the
/// guard, a credible loss of decode rate.
fn pass_blockers(
    s: &ShapeVerdict,
    pairs: usize,
    guard: bool,
    class: ChangeClass,
    metric: Option<MetricOverride>,
    auto_step: bool,
) -> Vec<String> {
    let mut out = Vec::new();
    let c = s.concurrency;
    // One engine stall is one stall per step clock, and streams on separate clocks have one each: at most c.
    if count_excess(s.stalls.candidate as f64, s.stalls.base as f64, f64::from(c)) {
        out.push(format!(
            "{}: the candidate stalled {} times against the base's {} over {pairs} pairs, beyond chance (one engine \
             stall counts once per step clock, at most {c} times)",
            s.id, s.stalls.candidate, s.stalls.base
        ));
    }
    let extra = s.stall_cost.candidate - s.stall_cost.base;
    if extra > s.margin {
        out.push(format!(
            "{}: stalls cost the candidate {:.2} % of its decode time against the base's {:.2} %, more than the {:.2} % \
             margin",
            s.id,
            s.stall_cost.candidate * 100.0,
            s.stall_cost.base * 100.0,
            s.margin * 100.0
        ));
    }
    // Decode rate already counts stalls; a stall-free step time decided flat or a gain needs them added back (while
    // undecided, its own mean past the margin says the same).
    let settled = matches!(s.decision.map(|l| l.decision), Some(Decision::Flat | Decision::Gain));
    if let Some(w) =
        s.step_with_stalls.filter(|w| settled && s.statistic == Statistic::StepMsExStalls && *w < -s.margin)
    {
        out.push(format!(
            "{}: with stalls counted, steps ran {} over all pairs, past the {:.2} % margin (stall-free {}): what the \
             stall rules and the stall-free decision each allow adds up past it",
            s.id,
            pct(w),
            s.margin * 100.0,
            s.step.map_or_else(|| "—".to_string(), pct)
        ));
    }
    if let (Some(f), Some(all)) = (s.decision, s.all_pairs)
        && matches!(f.decision, Decision::Flat | Decision::Gain)
        && all.decision != Decision::Regression
        && all.mean < -s.margin
    {
        out.push(format!(
            "{}: {} froze at {} pairs, but all {} pairs average {}, past the {:.2} % margin: later blocks ran slower",
            s.id,
            f.decision,
            f.pairs,
            all.pairs,
            pct(all.mean),
            s.margin * 100.0
        ));
    }
    if !guard {
        out.extend(candidate_only_flags(s));
    }
    // Under class kernel or explicit `--metric step-ms` / `engine-step-ms`, tokens per step is reported and never
    // blocks a step-time decision.
    if class != ChangeClass::Kernel && !metric.is_some_and(MetricOverride::is_step_time) {
        match s.acceptance.filter(|l| l.decision == Decision::Regression) {
            Some(acc) if guard => out.push(format!(
                "{}: tokens per step fell {} ±{:.2} %, past the {:.2} % margin: step time, which decides, cannot see \
                 an acceptance loss",
                s.id,
                pct(acc.mean),
                acc.half_width * 100.0,
                s.margin * 100.0
            )),
            Some(acc) => out.push(format!(
                "{}: tokens per step fell {} under class identical, which decides on step time alone",
                s.id,
                pct(acc.mean)
            )),
            None => {}
        }
    }
    // Automatic step time decides on the step, but a decode or acceptance loss whose whole interval sits past the
    // guard margin still refuses a PASS. The shape's own margin is tighter than that guard, so the look's decision
    // is not what flags it.
    if auto_step && s.statistic == Statistic::StepMsExStalls {
        if let Some(l) = s.acceptance.filter(|l| l.mean + l.half_width < -GUARD_MARGIN) {
            out.push(format!(
                "{}: tokens per step fell {} ±{:.2} %, past the {:.2} % guard margin",
                s.id,
                pct(l.mean),
                l.half_width * 100.0,
                GUARD_MARGIN * 100.0
            ));
        }
        if let Some(l) = s.decode_rate.filter(|l| l.mean + l.half_width < -GUARD_MARGIN) {
            out.push(format!(
                "{}: decode tok/s fell {} ±{:.2} %, past the {:.2} % guard margin",
                s.id,
                pct(l.mean),
                l.half_width * 100.0,
                GUARD_MARGIN * 100.0
            ));
        }
    } else if let Some(l) = s.decode_rate.filter(|l| l.decision == Decision::Regression) {
        out.push(format!(
            "{}: decode rate (tokens per step over step time) fell {} ±{:.2} % over all pairs, past the {:.2} % \
             margin",
            s.id,
            pct(l.mean),
            l.half_width * 100.0,
            s.margin * 100.0
        ));
    }
    out
}

/// Why a PASS must be withheld when the pairs dropped as void are read too: the shadow look over every paired block,
/// its decision, its blockers (stalls, flags, acceptance, decode rate) and an unsettled tokens-per-step look must also
/// be PASS. Only shapes with dropped pairs are checked, so a verdict without voids is unchanged; the shadow can only
/// refuse, never add, a PASS.
fn shadow_blockers(v: &Verdict, cfg: &VerdictConfig, shadows: &[ShapeVerdict]) -> Vec<String> {
    let mut out = Vec::new();
    for (s, live) in shadows.iter().zip(&v.shapes) {
        let dropped = s.d.len().saturating_sub(live.d.len());
        if dropped == 0 {
            continue;
        }
        let decision = s.decision.map(|l| l.decision);
        let mut why = Vec::new();
        match s.decision {
            Some(l) if l.decision == Decision::Regression => why.push(format!(
                "regression ({} ±{:.2} % at {} pairs, margin {:.2} %)",
                pct(l.mean),
                l.half_width * 100.0,
                l.pairs,
                s.margin * 100.0
            )),
            None => why.push(format!("still short of the first look at {} pairs", cfg.min_pairs)),
            Some(l) if l.decision == Decision::Undecided => {
                why.push(format!("undecided after {} pairs ({} ±{:.2} %)", l.pairs, pct(l.mean), l.half_width * 100.0))
            }
            _ => {}
        }
        let prefix = format!("{}: ", s.id);
        for b in pass_blockers(s, s.d.len(), cfg.guard, v.class, v.metric, v.auto_step) {
            why.push(b.strip_prefix(&prefix).unwrap_or(&b).to_string());
        }
        if let (Some(f), Some(all)) = (s.decision, s.all_pairs)
            && matches!(f.decision, Decision::Flat | Decision::Gain)
            && all.decision == Decision::Regression
        {
            why.push(format!(
                "{} frozen at {} pairs, but all {} pairs say regression ({} ±{:.2} %)",
                f.decision,
                f.pairs,
                all.pairs,
                pct(all.mean),
                all.half_width * 100.0
            ));
        }
        if v.class == ChangeClass::Identical
            && !cfg.guard
            && !v.auto_step
            && matches!(decision, Some(Decision::Flat | Decision::Gain))
            && s.acceptance.is_none_or(|l| l.decision == Decision::Undecided)
        {
            why.push(format!(
                "tokens per step undecided after {} pairs{}: a PASS needs them flat",
                s.acceptance.map_or(s.d.len(), |l| l.pairs),
                s.acceptance.map_or_else(String::new, |l| format!(" ({} ±{:.2} %)", pct(l.mean), l.half_width * 100.0))
            ));
        }
        if !why.is_empty() {
            out.push(format!("{}: with {dropped} pair(s) dropped as void counted, {}", s.id, why.join("; ")));
        }
    }
    // A gain comparison needs its gain in the shadow too: the dropped pairs must not be the only place it appears.
    if !v.gain_shapes.is_empty()
        && !shadows.iter().any(|s| s.gain_shape && s.decision.map(|l| l.decision) == Some(Decision::Gain))
    {
        out.push(format!(
            "with the dropped pairs counted, no gain on any gain shape ({}) by the {} pairs measured: a PASS needs one",
            v.gain_shapes.join(", "),
            v.pairs
        ));
    }
    out
}

/// Symmetric two-sided A/A drift check: `rule` already carries the per-tail level `α′ / (2 × total_tests)`, so
/// either direction (`mean - h > 0` or `mean + h < 0`) flags drift equally (never hiding a thermal slowdown behind
/// a wide guard margin), an interval straddling 0 inside `±margin` is flat, and a wider interval is undecided.
fn aa_control_look(rule: &Rule, d: &[f64]) -> Option<LookRecord> {
    let mut look = LookRecord::from(rule.look(d)?);
    look.decision = if look.mean - look.half_width > 0.0 {
        Decision::Gain
    } else if look.mean + look.half_width < 0.0 {
        Decision::Regression
    } else if look.mean.abs() + look.half_width < rule.margin() {
        Decision::Flat
    } else {
        Decision::Undecided
    };
    Some(look)
}

/// The same-arm controls over every block of each arm, void cells and unpaired blocks included: a PASS must also be
/// free of drift the reported (non-void) controls cannot see. Only shapes with a void block are checked; with no voids
/// the live controls read the same blocks.
fn shadow_control_drift(
    v: &Verdict,
    cfg: &VerdictConfig,
    a: &Arms,
    shadows: &[ShapeVerdict],
) -> Result<Vec<String>, String> {
    let mut drift = Vec::new();
    let arms = [(v.base.label.clone(), &a.base), (v.candidate.label.clone(), &a.cand)];
    let tests_for: Vec<usize> =
        shadows.iter().map(|_| arms.iter().filter(|(_, blocks)| blocks.len() / 2 >= cfg.min_pairs).count()).collect();
    let rules = shadows
        .iter()
        .zip(&tests_for)
        .map(|(s, tests)| {
            shape_rule(cfg, &s.id, v.inboot, false)?
                .shared_among(shadows.len().saturating_mul(*tests).saturating_mul(2))
        })
        .collect::<Result<Vec<_>, _>>()?;
    for (label, blocks) in &arms {
        for (s, rule) in shadows.iter().zip(&rules) {
            // Every block counts here, void or unpaired; the reported control already reads the no-void case.
            let voids = a.base.iter().chain(&a.cand).filter(|b| void_reason(b, &s.id).is_some()).count();
            if voids == 0 {
                continue;
            }
            let mut sorted: Vec<&Block> = blocks.to_vec();
            sorted.sort_by(|x, y| x.started_unix_s.total_cmp(&y.started_unix_s));
            let half = sorted.len() / 2;
            if half < cfg.min_pairs {
                continue;
            }
            let (early, late) = (&sorted[..half], &sorted[sorted.len() - half..]);
            let Some(look) = early
                .iter()
                .zip(late)
                .take(rule.max_pairs())
                .map(|(x, y)| {
                    let bx = s.statistic.of_block(x, &s.id).ok()?;
                    let by = s.statistic.of_block(y, &s.id).ok()?;
                    speed_log_ratio(bx, by, s.statistic.faster())
                })
                .collect::<Option<Vec<f64>>>()
                .and_then(|d| aa_control_look(rule, &d))
            else {
                continue;
            };
            if matches!(look.decision, Decision::Gain | Decision::Regression) {
                drift.push(format!(
                    "{label} A/A with {voids} void block(s) counted, {}: its later {half} blocks ran {} against its \
                     earlier {half} ({} ±{:.2} %): drift or contamination within the arm",
                    s.id,
                    pct(look.mean),
                    look.decision,
                    look.half_width * 100.0
                ));
            }
        }
    }
    Ok(drift)
}

/// A frames flag the candidate carries and the base does not (other than one read as chance).
fn candidate_only_flags(s: &ShapeVerdict) -> Option<String> {
    let new: Vec<&str> = s
        .flags
        .candidate
        .iter()
        .filter(|f| !s.flags.base.contains(f) && !s.chance_flags.contains(f))
        .map(String::as_str)
        .collect();
    (!new.is_empty()).then(|| format!("{}: the candidate's frames carry {}, the base's do not", s.id, new.join(", ")))
}

/// Same boot: the randomized order is what cancels drift between the arms, so a pair measured in the other order than
/// the seed's leaves that drift in d. Across boots the arms cannot alternate.
fn order_blockers(v: &Verdict, a: &Arms) -> Vec<String> {
    if v.design != Design::SameBoot {
        return Vec::new();
    }
    let off: Vec<String> = (0..v.pairs)
        .filter(|&k| {
            let base_first = a.base[k].started_unix_s <= a.cand[k].started_unix_s;
            base_first != (pair_order(&v.seed, k) == ArmOrder::BaseFirst)
        })
        .map(|k| k.to_string())
        .collect();
    if off.is_empty() {
        return Vec::new();
    }
    vec![format!(
        "pairs {} ran in the other order than the seed's: the randomized order is what cancels drift between the arms \
         in one boot (verdict prints each next order)",
        off.join(", ")
    )]
}

/// The same rule on each arm's earlier half against its later half (by start time; the middle block of an odd count
/// is left out), on every block the arm has. Its per-look level is shared among the controls run (shapes × arms), so
/// together they VOID an unchanged comparison about α′ of the time, not α′ per control.
fn controls(v: &mut Verdict, cfg: &VerdictConfig, a: &Arms) -> Result<(), String> {
    let mut drift = Vec::new();
    let mut undecided = Vec::new();
    let arms = [(v.base.label.clone(), &a.base), (v.candidate.label.clone(), &a.cand)];
    // Per shape and arm, a void cell is not evidence: the halves read the remaining blocks. The per-look level is
    // shared among the controls that run for that shape.
    let tests_for: Vec<usize> = v
        .shapes
        .iter()
        .map(|s| {
            arms.iter()
                .filter(|(_, blocks)| {
                    blocks.iter().filter(|b| void_reason(b, &s.id).is_none()).count() / 2 >= cfg.min_pairs
                })
                .count()
        })
        .collect();
    let total_tests: usize = tests_for.iter().sum();
    let rules = v
        .shapes
        .iter()
        .map(|s| shape_rule(cfg, &s.id, v.inboot, false)?.shared_among(total_tests.saturating_mul(2)))
        .collect::<Result<Vec<_>, _>>()?;
    for (label, blocks) in &arms {
        for (s, rule) in v.shapes.iter().zip(&rules) {
            let mut sorted: Vec<&Block> = blocks.iter().copied().filter(|b| void_reason(b, &s.id).is_none()).collect();
            sorted.sort_by(|x, y| x.started_unix_s.total_cmp(&y.started_unix_s));
            let half = sorted.len() / 2;
            if half < cfg.min_pairs {
                continue;
            }
            let (early, late) = (&sorted[..half], &sorted[sorted.len() - half..]);
            let d = early
                .iter()
                .zip(late)
                .take(rule.max_pairs())
                .map(|(x, y)| {
                    let bx = s.statistic.of_block(x, &s.id)?;
                    let by = s.statistic.of_block(y, &s.id)?;
                    speed_log_ratio(bx, by, s.statistic.faster()).ok_or_else(|| {
                        format!("{label} blocks, shape {}: a non-positive value cannot be compared", s.id)
                    })
                })
                .collect::<Result<Vec<f64>, _>>()?;
            let Some(look) = aa_control_look(rule, &d) else { continue };
            match look.decision {
                Decision::Gain | Decision::Regression => drift.push(format!(
                    "{label} A/A, {}: its later {half} blocks ran {} against its earlier {half} ({}, ±{:.2} %): drift \
                     or contamination within the arm",
                    s.id,
                    pct(look.mean),
                    look.decision,
                    look.half_width * 100.0
                )),
                Decision::Undecided => undecided.push(format!("{label} {}", s.id)),
                Decision::Flat => {}
            }
            v.controls.push(Control { arm: label.clone(), shape: s.id.clone(), blocks: 2 * half, look });
        }
    }
    if !undecided.is_empty() {
        v.notes.push(format!(
            "A/A undecided on {}: its halves neither show drift nor rule it out at the controls' level; accepted, not \
             confirmed",
            undecided.join(", ")
        ));
    }
    if !drift.is_empty() {
        let was = v.outcome.as_str();
        v.outcome = Outcome::Void;
        let mut reasons = drift;
        if v.reasons.is_empty() {
            reasons.push(format!("otherwise {was}"));
        }
        reasons.extend(v.reasons.drain(..).map(|r| format!("otherwise {was}: {r}")));
        v.reasons = reasons;
    }
    // Non-void blocks are what a control can read: a void-reduced arm is short even when its block count is not.
    let mut uncontrolled: Vec<String> = Vec::new();
    for (label, blocks) in &arms {
        let short: Vec<(String, usize)> = v
            .shapes
            .iter()
            .filter_map(|s| {
                let live = blocks.iter().filter(|b| void_reason(b, &s.id).is_none()).count();
                (live / 2 < cfg.min_pairs).then(|| (s.id.clone(), live))
            })
            .collect();
        if !short.is_empty() {
            let min = short.iter().map(|(_, n)| *n).min().unwrap_or(0);
            let ids = short.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>().join(", ");
            uncontrolled.push(format!("{label} {min} non-void blocks ({ids})"));
        }
    }
    if v.outcome == Outcome::Pass && !uncontrolled.is_empty() {
        v.warnings.push(format!(
            "no same-arm control: {} against the {} non-void blocks per arm a shape's A/A needs, so nothing checks this \
             PASS for drift within an arm",
            uncontrolled.join(", "),
            2 * cfg.min_pairs
        ));
    }
    Ok(())
}

/// What to read beside the outcome: blocks awaiting a partner, ignored pairs, shapes whose cache service is unverified,
/// paired blocks far apart across boots, shapes a one-boot design can never call flat, and statistics a later flag
/// switched.
fn notes(v: &mut Verdict, cfg: &VerdictConfig, a: &Arms) {
    let n = v.pairs;
    for (label, blocks) in [(&v.base.label, a.base.len()), (&v.candidate.label, a.cand.len())] {
        if blocks > n {
            let which = if blocks == n + 1 {
                format!("block {n} awaits")
            } else {
                format!("blocks {n} to {} await", blocks - 1)
            };
            v.warnings.push(format!("{label} {which} a partner: unpaired blocks enter only the same-arm control"));
        }
    }
    // Voids shorten a shape's live looks; only a shape with more live pairs than the cap loses them to it.
    if v.shapes.iter().any(|s| s.d.len() > cfg.max_pairs) {
        v.warnings.push(format!("pairs past max_pairs ({}) are ignored by the rule", cfg.max_pairs));
    }
    if v.design == Design::OneBootPerArm {
        v.warnings.extend(cfg.never_flat());
    }
    // A request whose usage carries no cached tokens may have missed its prefix unseen, and a cache-off cell's timed
    // passes include prefill: said, never refused (`decide` refuses only a cache-off cell paired with a cached one).
    for s in &v.shapes {
        let at = |pick: fn(&PrefixCheck) -> bool| -> String {
            let arms = [(&v.base.label, &a.base), (&v.candidate.label, &a.cand)].into_iter();
            let per_arm: Vec<String> = arms
                .filter_map(|(label, blocks)| {
                    let ks: Vec<String> = blocks
                        .iter()
                        .filter(|b| b.shape(&s.id).and_then(|m| m.prefix.as_ref()).is_some_and(pick))
                        .map(|b| b.block.to_string())
                        .collect();
                    (!ks.is_empty()).then(|| format!("{label} block(s) {}", ks.join(", ")))
                })
                .collect();
            per_arm.join(" and ")
        };
        let unverified = at(|p| p.unreported > 0);
        if !unverified.is_empty() {
            v.warnings.push(format!(
                "{}: cache service unverified: timed requests of {unverified} reported no cached tokens, so a prefix \
                 miss there could not be seen",
                s.id
            ));
        }
        let off = at(|p| p.cache_off);
        if !off.is_empty() {
            v.warnings.push(format!(
                "{}: prefix cache off or every prompt evicted: timed passes include prefill ({off})",
                s.id
            ));
        }
    }
    if let Some(gap) = v.arm_gap_s.filter(|g| *g > ARM_GAP_WARN_S) {
        // A driver every block reports was compared, so it is no longer drift.
        let driver = if a.base.iter().chain(&a.cand).all(|b| drivers(b).is_some()) { "" } else { "driver, " };
        v.warnings.push(format!(
            "the arms' paired blocks ran up to {} apart: calendar drift ({driver}firmware, thermals, other load) that \
             the boot floor's calibration may not cover can pass for the change; measure the base arm on the \
             candidate's day",
            duration(gap)
        ));
    }
    for s in &v.shapes {
        if let (false, Some(share)) = (s.chance_flags.is_empty(), s.skipped_share.as_ref()) {
            v.notes.push(format!(
                "{}: {} within chance: double gaps {:.2} % of the {}'s one-stream steps against {:.2} % of the {}'s, \
                 averaged over {} block pairs, not credibly more in the flagged arm; step time kept, no PASS refused",
                s.id,
                s.chance_flags.join(", "),
                share.candidate * 100.0,
                v.candidate.label,
                share.base * 100.0,
                v.base.label,
                n
            ));
        }
        if let Some(sw) = &s.switched {
            v.notes.push(format!(
                "{}: decided on decode rate since {} block {}, whose frames carry {}: every look, the earlier pairs' \
                 included, is now read on decode rate instead of step time",
                s.id,
                sw.arm,
                sw.block,
                sw.flags.join(", ")
            ));
        }
        if v.class == ChangeClass::Identical
            && let Some(acc) = s.acceptance.filter(|l| cfg.guard && l.decision == Decision::Undecided)
        {
            v.notes.push(format!(
                "{}: tokens per step undecided ({} ±{:.2} %): acceptance unresolved at this noise; the guard refuses a \
                 PASS only on a credible loss past its {:.2} % margin",
                s.id,
                pct(acc.mean),
                acc.half_width * 100.0,
                s.margin * 100.0
            ));
        }
    }
}

fn duration(seconds: f64) -> String {
    match seconds {
        s if s >= 3600.0 => format!("{:.1} h", s / 3600.0),
        s if s >= 60.0 => format!("{:.0} min", s / 60.0),
        s => format!("{s:.0} s"),
    }
}

/// One line per pair dropped for a void cell: the shape, the block index and which arm's cell is void.
fn dropped_lines(v: &Verdict) -> Vec<String> {
    let mut out = Vec::new();
    for s in &v.shapes {
        let ks: BTreeSet<u32> = s.void.base.iter().chain(&s.void.candidate).copied().collect();
        for k in ks {
            let mut arms = Vec::new();
            if s.void.base.contains(&k) {
                arms.push("base");
            }
            if s.void.candidate.contains(&k) {
                arms.push("candidate");
            }
            out.push(format!("{} block {k} ({} void)", s.id, arms.join(", ")));
        }
    }
    out
}

/// The MORE estimate as one line: the hard first look for a shape still short of it, how many further pairs at this
/// variance would decide, or that no look within the cap would for a named shape. None when no undecided shape can
/// look further (MORE for another reason, such as unsettled acceptance).
fn pairs_note(v: &Verdict) -> Option<String> {
    // Only MORE has a next pair to estimate; a FAIL at the physical cap already names its own next step.
    if v.outcome != Outcome::More {
        return None;
    }
    let lookable = |s: &ShapeVerdict| {
        matches!(s.decision.map(|l| l.decision), None | Some(Decision::Undecided)) && s.d.len() < v.max_pairs
    };
    let pending: Vec<&ShapeVerdict> =
        v.shapes.iter().filter(|s| s.decision.is_none() && s.d.len() < v.max_pairs).collect();
    let undecided: Vec<&ShapeVerdict> = v
        .shapes
        .iter()
        .filter(|s| s.decision.map(|l| l.decision) == Some(Decision::Undecided) && s.d.len() < v.max_pairs)
        .collect();
    let undecidable: Vec<&ShapeVerdict> = undecided.iter().copied().filter(|s| s.pairs_to_decide.is_none()).collect();
    let need = |s: &ShapeVerdict| -> Option<usize> {
        match s.decision.map(|l| l.decision) {
            None => Some(v.min_pairs.saturating_sub(s.d.len())),
            Some(Decision::Undecided) => s.pairs_to_decide.map(|total| total.saturating_sub(s.d.len())),
            _ => None,
        }
    };
    let rest = pending.iter().chain(undecided.iter()).filter_map(|s| need(s)).max();
    if !undecidable.is_empty() {
        let ids = undecidable.iter().map(|s| s.id.as_str()).collect::<Vec<_>>().join(", ");
        let mut out = format!("not decidable within the cap of {} pairs at this variance for {ids}", v.max_pairs);
        if let Some(k) = rest {
            out.push_str(&format!("; ≈{k} more pair(s) for the rest"));
        }
        return Some(out);
    }
    match v.next.as_ref().and_then(|n| n.pairs_estimate) {
        Some(k) if !pending.is_empty() && undecided.is_empty() => {
            Some(format!("≈{k} more pair(s) to reach the first look at {} pairs", v.min_pairs))
        }
        Some(k) => Some(format!("≈{k} more pair(s) to decide at this variance")),
        None if v.shapes.iter().any(lookable) => {
            Some(format!("not decidable within the cap of {} pairs at this variance", v.max_pairs))
        }
        None => None,
    }
}

/// The verdict for a terminal: one row per shape, then the controls, the outcome, the next pair and the warnings.
pub fn terminal(v: &Verdict) -> String {
    let mut out = header(v) + "\n";
    out.push_str(&format!(
        "{:<16} {:<10} {:<10} {:>8} {:>7} {:>6}  {:<17} {:>8} {:>9} {:>8} {:>6} {:>10}  flags\n",
        "shape",
        "decision",
        "all pairs",
        "d %",
        "±h %",
        "pairs",
        "statistic",
        "step %",
        "tok/step %",
        "decode %",
        "lag1",
        "stalls b/c"
    ));
    for s in &v.shapes {
        let r = Row::of(s, v.max_pairs);
        out.push_str(&format!(
            "{:<16} {:<10} {:<10} {:>8} {:>7} {:>6}  {:<17} {:>8} {:>9} {:>8} {:>6} {:>10}  {}\n",
            r.id, r.decision, r.all, r.d, r.h, r.pairs, r.statistic, r.step, r.tps, r.decode, r.lag1, r.stalls, r.flags
        ));
    }
    for line in dropped_lines(v) {
        out.push_str(&format!("dropped: {line}\n"));
    }
    for c in &v.controls {
        out.push_str(&format!(
            "A/A {} {} ({} blocks, later half against earlier): {} ({} ±{:.2} %)\n",
            c.arm,
            c.shape,
            c.blocks,
            c.look.decision,
            pct(c.look.mean),
            c.look.half_width * 100.0
        ));
    }
    out.push_str(&format!("outcome: {}\n", v.outcome.as_str()));
    for r in &v.reasons {
        out.push_str(&format!("  - {r}\n"));
    }
    if let Some(speed) = v.speed {
        out.push_str(&format!("speed: {}\n", speed.as_str()));
    }
    if let Some(f) = &v.fidelity {
        out.push_str(&format!("fidelity: {}: {} ({})\n", f.path, f.status, fidelity_line(f)));
    }
    if let Some(next) = &v.next {
        out.push_str(&format!("next: block {}: measure {}\n", next.block, next.arms.join(", then ")));
    }
    if let Some(note) = pairs_note(v) {
        out.push_str(&format!("pairs: {note}\n"));
    }
    for w in &v.warnings {
        out.push_str(&format!("warning: {w}\n"));
    }
    for n in &v.notes {
        out.push_str(&format!("note: {n}\n"));
    }
    out.push_str(LEGEND);
    out.push('\n');
    out
}

const LEGEND: &str = "d: ln(candidate / base) of the deciding statistic per pair, signed so positive is faster, \
                      mean shown x100 (about %); ±h: the half-width at the decision's look, with z times the boot \
                      floor's upper bound across boots; decision: frozen at the first decided look (a gain shape looks past \
                      flat), pending before the first look; all pairs: the look on every pair so far; step and \
                      tok/step: the same mean log ratio of the stall-free step time (positive: faster steps) and of \
                      tokens per step (per-stream decode is their quotient); decode: the same mean log ratio of \
                      per-stream decode tok/s; lag1: lag-1 autocorrelation of d, which the rule assumes is near 0.";

fn header(v: &Verdict) -> String {
    let design = match v.design {
        Design::SameBoot => format!("same boot ({})", v.base.boot.as_deref().unwrap_or("assumed")),
        Design::OneBootPerArm => format!(
            "one boot per arm ({} {}, {} {}; boot floors at their 95 % bound; paired blocks up to {} apart)",
            v.base.label,
            v.base.boot.as_deref().unwrap_or("assumed"),
            v.candidate.label,
            v.candidate.boot.as_deref().unwrap_or("assumed"),
            duration(v.arm_gap_s.unwrap_or(0.0))
        ),
    };
    let mut h = format!(
        "verdict: {} ({} blocks) against {} ({} blocks), seed {}, class {}, {design}; {} pairs, looks {} to {}",
        v.base.label,
        v.base.blocks,
        v.candidate.label,
        v.candidate.blocks,
        v.seed,
        v.class.as_str(),
        v.pairs,
        v.min_pairs,
        v.max_pairs
    );
    if v.inboot {
        h.push_str("; in-boot mode");
    }
    if let Some(m) = v.metric {
        h.push_str(&format!("; metric {}", m.as_str()));
        if v.auto_step {
            h.push_str(" (auto, telemetry.step_ms)");
        }
    }
    if !v.gain_shapes.is_empty() {
        h.push_str(&format!("; gain shapes {}", v.gain_shapes.join(", ")));
    }
    if let Some(g) = &v.guard {
        let mut margins = format!("{:.2} %", g.margin * 100.0);
        for s in v.shapes.iter().filter(|s| s.margin != g.margin) {
            margins.push_str(&format!(", {} {:.2} %", s.id, s.margin * 100.0));
        }
        let source = match (g.source, g.blocks_margin) {
            (GuardSource::Flag, Some(m)) => {
                format!("read with --guard; the blocks' rule: flat within {:.2} %", m * 100.0)
            }
            _ => "bench.verdict.guard".to_string(),
        };
        h.push_str(&format!("\nrule: regression guard, margin {margins} ({source})"));
    }
    for (what, b, c) in
        [("model", &v.base.models, &v.candidate.models), ("image", &v.base.image_digests, &v.candidate.image_digests)]
    {
        if b != c {
            h.push_str(&format!("\n{what}: {} {}, {} {}", v.base.label, b.join(" "), v.candidate.label, c.join(" ")));
        }
    }
    h
}

/// One shape's cells, as text.
struct Row {
    id: String,
    decision: String,
    all: String,
    d: String,
    h: String,
    pairs: String,
    statistic: &'static str,
    step: String,
    tps: String,
    decode: String,
    lag1: String,
    stalls: String,
    flags: String,
}

impl Row {
    fn of(s: &ShapeVerdict, max: usize) -> Row {
        let opt = |x: Option<f64>| x.map_or_else(|| "—".to_string(), |x| format!("{:+.2}", x * 100.0));
        let dec = |l: Option<LookRecord>| l.map_or_else(|| "pending".to_string(), |l| l.decision.to_string());
        let mut flags: Vec<String> = s.flags.base.iter().map(|f| format!("base:{f}")).collect();
        flags.extend(s.flags.candidate.iter().map(|f| format!("candidate:{f}")));
        Row {
            id: s.id.clone(),
            decision: dec(s.decision),
            all: dec(s.all_pairs),
            d: opt(s.decision.map(|l| l.mean)),
            h: s.decision.map_or_else(|| "—".to_string(), |l| format!("{:.2}", l.half_width * 100.0)),
            pairs: format!("{}/{max}", s.decision.map_or(s.d.len(), |l| l.pairs)),
            statistic: s.statistic.label(),
            step: opt(s.step),
            tps: opt(s.tokens_per_step),
            decode: opt(s.decode),
            lag1: s.lag1.map_or_else(|| "—".to_string(), |r| format!("{r:+.2}")),
            stalls: format!("{}/{}", s.stalls.base, s.stalls.candidate),
            flags: if flags.is_empty() { "-".into() } else { flags.join(",") },
        }
    }
}

/// The verdict as Markdown: the same table, outcome, next pair and warnings.
pub fn to_markdown(v: &Verdict) -> String {
    let esc = |s: &str| s.replace('|', "\\|");
    let mut out = format!("# Verdict: {}\n\n{}\n\n", v.outcome.as_str(), esc(&header(v)).replace('\n', "  \n"));
    out.push_str(
        "| Shape | Decision | All pairs | d (%) | ±h (%) | Pairs | Statistic | Step (%) | Tokens/step (%) | \
         Decode (%) | Lag-1 | Stalls base/candidate | Flags |\n|---|---|---|--:|--:|--:|---|--:|--:|--:|--:|--:|---|\n",
    );
    for s in &v.shapes {
        let r = Row::of(s, v.max_pairs);
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            esc(&r.id),
            r.decision,
            r.all,
            r.d,
            r.h,
            r.pairs,
            r.statistic,
            r.step,
            r.tps,
            r.decode,
            r.lag1,
            r.stalls,
            esc(&r.flags)
        ));
    }
    let dropped = dropped_lines(v);
    if !dropped.is_empty() {
        out.push_str("\nDropped pairs (a void cell is not evidence):\n\n");
        for line in dropped {
            out.push_str(&format!("- {line}\n"));
        }
    }
    if !v.controls.is_empty() {
        out.push_str("\nSame-arm controls (later half against earlier):\n\n");
        for c in &v.controls {
            out.push_str(&format!(
                "- {} {} ({} blocks): {} ({} ±{:.2} %)\n",
                esc(&c.arm),
                esc(&c.shape),
                c.blocks,
                c.look.decision,
                pct(c.look.mean),
                c.look.half_width * 100.0
            ));
        }
    }
    if !v.reasons.is_empty() {
        out.push_str("\nWhy:\n\n");
        for r in &v.reasons {
            out.push_str(&format!("- {}\n", esc(r)));
        }
    }
    if let Some(speed) = v.speed {
        out.push_str(&format!("\nSpeed: {}.\n", speed.as_str()));
    }
    if let Some(f) = &v.fidelity {
        out.push_str(&format!("\nFidelity: {} — {} ({}).\n", esc(&f.path), f.status, esc(&fidelity_line(f))));
    }
    if let Some(next) = &v.next {
        out.push_str(&format!("\nNext: block {}: measure {}.\n", next.block, esc(&next.arms.join(", then "))));
    }
    if let Some(note) = pairs_note(v) {
        out.push_str(&format!("\nPairs to decide: {note}.\n"));
    }
    for (title, lines) in [("Warnings", &v.warnings), ("Notes", &v.notes)] {
        if !lines.is_empty() {
            out.push_str(&format!("\n{title}:\n\n"));
            for l in lines {
                out.push_str(&format!("- {}\n", esc(l)));
            }
        }
    }
    out.push_str(&format!("\n{LEGEND}\n"));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::receipt::{BlockTelemetry, Boot, Comparability, FLAG_SHORT_OVERLAP, PassRecord, PassStats};
    use crate::schema::{BootFloor, ShapeConfig};

    const SEED: &str = "s";
    const SHAPES: [(&str, u32); 2] = [("decode@c1", 1), ("decode@c4", 4)];

    /// A measured block: every shape at its step time (ms), two tokens per step, no stalls, one GPU on its power cap.
    fn block(arm: &str, k: usize, started: f64, cfg: &VerdictConfig, steps: [f64; 2]) -> Block {
        let shapes = SHAPES
            .iter()
            .zip(steps)
            .map(|(&(id, c), step)| {
                let decode = 2000.0 / step;
                let stats = PassStats {
                    window_s: 4.0,
                    gaps: 400 * c,
                    step_ms: step,
                    step_ms_p50: step,
                    stalls: 0,
                    step_ms_ex_stalls: step,
                    clocks: 1,
                    missing_frames: 0.0,
                    double_gaps: 0.0,
                    lone_gaps: Some(if c == 1 { 400 } else { 0 }),
                    bunched: 0.0,
                    tokens_per_step: 2.0,
                    tokens_per_step_exact: true,
                    decode_tok_s_p50: decode,
                    decode_in_window: true,
                    decode_aggregate_tok_s: Some(decode * f64::from(c)),
                    tail_share: 0.05,
                    ttft_s_p50: 0.05,
                    gen_tokens: 800 * u64::from(c),
                    frames: 400 * c,
                    stream_steps: 400 * u64::from(c),
                };
                let summary = ShapeSummary {
                    passes: 1,
                    step_ms: step,
                    step_ms_cv: None,
                    step_ms_ex_stalls: step,
                    stalls: 0,
                    missing_frames: 0.0,
                    double_gaps: 0.0,
                    tokens_per_step: 2.0,
                    tokens_per_step_exact: true,
                    decode_tok_s: decode,
                    decode_tok_s_cv: None,
                    decode_in_window: true,
                    decode_aggregate_tok_s: Some(decode * f64::from(c)),
                    tail_share: 0.05,
                    ttft_s_p50: 0.05,
                };
                let shape: ShapeConfig = serde_json::from_value(
                    json!({"id": id, "concurrency": c, "context_tokens": 100, "content": "prose"}),
                )
                .unwrap();
                let pass = PassRecord {
                    index: 0,
                    started_unix_s: started + 1.0,
                    ended_unix_s: started + 5.0,
                    stats: Some(stats),
                    unmeasured: None,
                };
                MeasuredShape {
                    shape,
                    context_units: 50,
                    prompt_tokens_p50: None,
                    prompts_sha256: format!("sha256:{id}/{k}"),
                    passes: vec![pass],
                    summary: Some(summary),
                    unmeasured: None,
                    flags: Vec::new(),
                    counters: None,
                    retried: false,
                    void: None,
                    void_kind: None,
                    prefix: None,
                    contention: None,
                    profile: None,
                }
            })
            .collect();
        let gpu = GpuState {
            index: 0,
            power_limit_w: Some(575.0),
            power_draw_w: Some(570.0),
            temperature_c: Some(60.0),
            sm_clock_mhz: Some(2500.0),
            mem_clock_mhz: Some(14000.0),
            throttle_reasons: Some("0x0000000000000004".into()),
            driver: Some(DRIVER.into()),
            pstate: Some("P1".into()),
            pcie_gen: Some(5),
            pcie_width: Some(8),
        };
        Block {
            seed: SEED.into(),
            block: k as u32,
            arm: arm.into(),
            run: None,
            class: ChangeClass::Identical,
            key: Comparability {
                model: "m".into(),
                image_digest: None,
                power_limits_w: vec![Some(575.0)],
                shapes_sha256: "sha256:shapes".into(),
                request_sha256: "sha256:request".into(),
                verdict_sha256: sha256_json(cfg),
            },
            verdict: Some(cfg.clone()),
            boot: Some(Boot { id: "boot-1".into(), source: "argument".into() }),
            inboot: false,
            telemetry: None,
            started_unix_s: started,
            ended_unix_s: started + 6.0,
            skip_steps: 16,
            gpu_before: vec![gpu.clone()],
            gpu_after: vec![gpu],
            shapes,
        }
    }

    const DRIVER: &str = "500.10.01";

    /// The card every fixture block ran on.
    fn card(uuid: &str, bus: &str) -> GpuInfo {
        GpuInfo { uuid: Some(uuid.into()), pci_bus_id: Some(bus.into()), ..Default::default() }
    }

    /// Both arms' blocks, pair by pair in the seed's arm order; `None` leaves an arm's block out.
    fn arms(cfg: &VerdictConfig, base: &[Option<[f64; 2]>], cand: &[Option<[f64; 2]>]) -> Vec<Input> {
        let mut out = Vec::new();
        let mut t = 1_000.0;
        for k in 0..base.len().max(cand.len()) {
            let mut pair = [("base", base.get(k).copied().flatten()), ("candidate", cand.get(k).copied().flatten())];
            if pair_order(SEED, k) == ArmOrder::CandidateFirst {
                pair.reverse();
            }
            for (label, steps) in pair {
                // The candidate's own small noise, so the pairs' differences spread.
                let wobble = if label == "candidate" { 1.0 + [-0.0002, 0.0003, -0.0001][k % 3] } else { 1.0 };
                if let Some(steps) = steps.map(|s| s.map(|x| x * wobble)) {
                    let (name, gpus) = (format!("{label}-{k}.json"), vec![card("GPU-0a", "00000000:01:00.0")]);
                    out.push(Input {
                        name,
                        block: block(label, k, t, cfg, steps),
                        gpus,
                        notes: Vec::new(),
                        tool_build: Some("test-build".into()),
                    });
                    t += 10.0;
                }
            }
        }
        out
    }

    /// Step times around 10 ms with a little deterministic noise, scaled by `factor`.
    fn steps(n: usize, factor: f64) -> Vec<Option<[f64; 2]>> {
        const NOISE: [f64; 6] = [0.0004, -0.0003, 0.0001, -0.0002, 0.0003, -0.0001];
        (0..n)
            .map(|k| {
                let x = 10.0 * factor * (1.0 + NOISE[k % 6]);
                Some([x, x * (1.0 - NOISE[(k + 3) % 6])])
            })
            .collect()
    }

    fn run(inputs: &[Input]) -> Result<Verdict, String> {
        verdict(inputs, &Options::default())
    }

    fn by_name<'a>(inputs: &'a mut [Input], name: &str) -> &'a mut Block {
        &mut inputs.iter_mut().find(|i| i.name == name).unwrap_or_else(|| panic!("no block {name}")).block
    }

    fn summary_mut<'a>(b: &'a mut Block, id: &str) -> &'a mut ShapeSummary {
        b.shapes.iter_mut().find(|m| m.shape.id == id).unwrap().summary.as_mut().unwrap()
    }

    fn decisions(v: &Verdict) -> Vec<Option<Decision>> {
        v.shapes.iter().map(|s| s.decision.map(|l| l.decision)).collect()
    }

    #[test]
    fn equal_arms_pass_flat_and_speed_changes_decide() {
        let cfg = VerdictConfig::default();
        let v = run(&arms(&cfg, &steps(3, 1.0), &steps(3, 1.0))).unwrap();
        assert_eq!((v.outcome, v.design), (Outcome::Pass, Design::SameBoot), "{}", terminal(&v));
        assert_eq!(decisions(&v), [Some(Decision::Flat); 2]);
        assert!(v.reasons.is_empty() && v.notes.is_empty() && v.arm_gap_s.is_none(), "{}", terminal(&v));
        // Three blocks per arm are too few for the same-arm control, which a PASS says.
        assert_eq!(v.warnings.len(), 1, "{:?}", v.warnings);
        assert!(v.warnings[0].starts_with(
            "no same-arm control: base 3 non-void blocks (decode@c1, decode@c4), candidate 3 non-void blocks \
             (decode@c1, decode@c4) against the 6 non-void blocks per arm"
        ));
        let six = run(&arms(&cfg, &steps(6, 1.0), &steps(6, 1.0))).unwrap();
        assert_eq!((six.outcome, six.controls.len()), (Outcome::Pass, 4), "{}", terminal(&six));
        assert!(six.warnings.is_empty(), "{:?}", six.warnings);
        let s = &v.shapes[1];
        assert_eq!((s.statistic, s.d.len(), s.stalls.candidate), (Statistic::StepMsExStalls, 3, 0));
        assert!(s.lag1.is_some() && s.tokens_per_step == Some(0.0), "{s:?}");
        // 3 % slower steps: a regression and a FAIL; 3 % faster: a gain and a PASS.
        let slow = run(&arms(&cfg, &steps(3, 1.0), &steps(3, 1.03))).unwrap();
        assert_eq!((slow.outcome, decisions(&slow)[0]), (Outcome::Fail, Some(Decision::Regression)));
        assert!(slow.reasons[0].starts_with("decode@c1: regression (-2.9"), "{:?}", slow.reasons);
        let fast = run(&arms(&cfg, &steps(3, 1.0), &steps(3, 1.0 / 1.03))).unwrap();
        assert_eq!((fast.outcome, decisions(&fast)), (Outcome::Pass, vec![Some(Decision::Gain); 2]));
        assert_eq!(fast.outcome.exit_code(), 0);
        assert_eq!((slow.outcome.exit_code(), Outcome::Void.exit_code(), Outcome::More.exit_code()), (1, 1, 3));
    }

    #[test]
    fn fewer_pairs_than_the_first_look_ask_for_more_never_a_pass() {
        let cfg = VerdictConfig::default();
        let v = run(&arms(&cfg, &steps(2, 1.0), &steps(2, 1.0))).unwrap();
        assert_eq!((v.outcome, decisions(&v)), (Outcome::More, vec![None, None]));
        let want: Vec<String> = match pair_order(SEED, 2) {
            ArmOrder::BaseFirst => vec!["base".into(), "candidate".into()],
            ArmOrder::CandidateFirst => vec!["candidate".into(), "base".into()],
        };
        let next = v.next.clone().unwrap();
        assert_eq!((next.block, next.arms), (2, want));
        assert!(v.reasons[0].contains("the first look comes at 3"), "{:?}", v.reasons);
        assert!(terminal(&v).contains("next: block 2: measure "), "{}", terminal(&v));
        // One arm ahead: only the other arm is asked for.
        let v = run(&arms(&cfg, &steps(3, 1.0), &steps(2, 1.0))).unwrap();
        let next = v.next.clone().unwrap();
        assert_eq!((next.block, next.arms), (2, vec!["candidate".to_string()]));
        assert!(v.warnings.iter().any(|w| w.starts_with("base block 2 awaits a partner")), "{:?}", v.warnings);
    }

    #[test]
    fn more_estimates_the_first_look_or_the_pairs_left_at_the_observed_variance() {
        let cfg = VerdictConfig::default();
        // One live pair: the first look at three is a hard fact, not a variance estimate (and never "not decidable").
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        void_cell(&mut x, "base", 0, "decode@c1", "bunched_frames");
        void_cell(&mut x, "base", 1, "decode@c1", "bunched_frames");
        let v = run(&x).unwrap();
        assert_eq!(v.outcome, Outcome::More, "{}", terminal(&v));
        assert_eq!(v.next.as_ref().unwrap().pairs_estimate, Some(2));
        assert!(terminal(&v).contains("pairs: ≈2 more pair(s) to reach the first look at 3 pairs"), "{}", terminal(&v));
        // No live pair at all: three more to the first look.
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        for k in 0..3 {
            void_cell(&mut x, "base", k, "decode@c1", "bunched_frames");
        }
        let v = run(&x).unwrap();
        assert_eq!(v.outcome, Outcome::More, "{}", terminal(&v));
        assert_eq!(v.next.as_ref().unwrap().pairs_estimate, Some(3));
        assert!(terminal(&v).contains("pairs: ≈3 more pair(s) to reach the first look at 3 pairs"), "{}", terminal(&v));
        // Three live pairs undecided at the observed spread: the variance estimate says how many more would decide.
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        candidate_steps(&mut x, "decode@c1", &[1.008, 0.992, 1.0]);
        candidate_steps(&mut x, "decode@c4", &[1.006, 0.994, 1.0]);
        let v = run(&x).unwrap();
        assert_eq!(v.outcome, Outcome::More, "{}", terminal(&v));
        let want = v.shapes.iter().filter_map(|s| s.pairs_to_decide.map(|n| n - 3)).max().unwrap();
        assert!(want > 0, "{:?}", v.shapes);
        assert_eq!(v.next.as_ref().unwrap().pairs_estimate, Some(want), "{:?}", v.next);
        let t = terminal(&v);
        assert!(t.contains(&format!("pairs: ≈{want} more pair(s) to decide at this variance")), "{t}");
        assert!(to_markdown(&v).contains("Pairs to decide: ≈"), "{}", to_markdown(&v));
        assert!(serde_json::to_value(&v).unwrap()["next"]["pairs_estimate"].is_number());
        // One shape a spread no look within the cap tames, beside one a few more pairs would decide: the undecidable
        // shape is named and no single estimate hides it.
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        candidate_steps(&mut x, "decode@c1", &[1.05, 0.95, 1.0]);
        candidate_steps(&mut x, "decode@c4", &[1.008, 0.992, 1.0]);
        let v = run(&x).unwrap();
        assert_eq!(v.outcome, Outcome::More, "{}", terminal(&v));
        assert_eq!(v.shapes[0].pairs_to_decide, None);
        let need = v.shapes[1].pairs_to_decide.unwrap() - 3;
        assert!(need > 0, "{}", terminal(&v));
        assert_eq!(v.next.as_ref().unwrap().pairs_estimate, None);
        let t = terminal(&v);
        assert!(t.contains("pairs: not decidable within the cap of 12 pairs at this variance for decode@c1"), "{t}");
        assert!(t.contains(&format!("≈{need} more pair(s) for the rest")), "{t}");
    }

    #[test]
    fn percent_fields_beside_the_log_ratios() {
        let cfg = VerdictConfig::default();
        let v = run(&arms(&cfg, &steps(3, 1.0), &steps(3, 1.03))).unwrap();
        let s = &v.shapes[0];
        let pct = |x: Option<f64>| x.map(|v| (v.exp() - 1.0) * 100.0);
        assert_eq!(s.step_pct, pct(s.step), "{s:?}");
        assert_eq!(s.tokens_per_step_pct, pct(s.tokens_per_step), "{s:?}");
        // A decided shape is not estimated.
        assert_eq!(s.pairs_to_decide, None);
        let j = serde_json::to_value(&v).unwrap();
        assert!(j["shapes"][0]["step_pct"].is_number() && j["shapes"][0]["tokens_per_step_pct"].is_number());
        assert!((j["shapes"][0]["step_pct"].as_f64().unwrap() + 2.9).abs() < 0.2, "{j}");
        assert_eq!(s.decode_pct, pct(s.decode), "{s:?}");
    }

    fn stamp_step_telemetry(inputs: &mut [Input]) {
        for i in inputs {
            i.block.telemetry = Some(BlockTelemetry { step_ms: Some(12.0), ..Default::default() });
        }
    }

    fn scale_candidate(x: &mut [Input], id: &str, tps: Option<f64>, decode: Option<f64>) {
        for i in x.iter_mut().filter(|i| i.block.arm == "candidate") {
            let s = summary_mut(&mut i.block, id);
            if let Some(f) = tps {
                s.tokens_per_step *= f;
            }
            if let Some(f) = decode {
                s.decode_tok_s *= f;
            }
        }
    }

    #[test]
    fn auto_step_ms_when_telemetry_is_present_and_guards_secondary_columns() {
        let cfg = VerdictConfig::default();
        let plain = run(&arms(&cfg, &steps(3, 1.0), &steps(3, 1.0))).unwrap();
        assert!(!plain.auto_step && plain.metric.is_none(), "{:?}", (plain.auto_step, plain.metric));
        assert_eq!(plain.shapes[0].statistic_reason, "class identical");
        assert!(!terminal(&plain).contains("(auto"));

        let mut numerics = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        for i in &mut numerics {
            i.block.class = ChangeClass::Numerics;
        }
        let n = run(&numerics).unwrap();
        assert_eq!(
            (n.shapes[0].statistic, n.shapes[0].statistic_reason.as_str()),
            (Statistic::DecodeTokS, "class numerics")
        );
        assert!(!n.auto_step);

        stamp_step_telemetry(&mut numerics);
        let auto = run(&numerics).unwrap();
        assert!(auto.auto_step);
        assert_eq!(auto.metric, Some(MetricOverride::StepMs));
        assert_eq!(auto.shapes[0].statistic, Statistic::StepMsExStalls);
        assert!(auto.shapes[0].statistic_reason.contains("telemetry.step_ms"), "{}", auto.shapes[0].statistic_reason);
        assert!(terminal(&auto).contains("metric step-ms (auto, telemetry.step_ms)"), "{}", terminal(&auto));
        // One block without a usable step time keeps the class default.
        numerics[0].block.telemetry.as_mut().unwrap().step_ms = Some(f64::NAN);
        let mixed = run(&numerics).unwrap();
        assert!(!mixed.auto_step && mixed.metric.is_none());
        assert_eq!(mixed.shapes[0].statistic, Statistic::DecodeTokS);

        let mut with = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        stamp_step_telemetry(&mut with);
        let explicit =
            verdict(&with, &Options { metric: Some(MetricOverride::DecodeTokS), ..Default::default() }).unwrap();
        assert_eq!(explicit.shapes[0].statistic, Statistic::DecodeTokS);
        assert!(!explicit.auto_step);
        assert!(terminal(&explicit).contains("; metric decode-tok-s") && !terminal(&explicit).contains("(auto"));

        // Explicit step-ms does not let a 10 % acceptance or decode drop refuse the PASS.
        let mut dropped = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        candidate_acceptance(&mut dropped, "decode@c1", &[0.9, 0.9, 0.9]);
        candidate_acceptance(&mut dropped, "decode@c4", &[0.9, 0.9, 0.9]);
        let step = verdict(&dropped, &Options { metric: Some(MetricOverride::StepMs), ..Default::default() }).unwrap();
        assert_eq!(step.outcome, Outcome::Pass, "{}", terminal(&step));
        assert!(!step.auto_step);
        assert!(terminal(&step).contains("; metric step-ms") && !terminal(&step).contains("(auto"));

        // Auto step time flags a 10 % tokens-per-step drop, and separately a 10 % decode tok/s drop.
        let mut tps = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        stamp_step_telemetry(&mut tps);
        scale_candidate(&mut tps, "decode@c1", Some(0.9), None);
        scale_candidate(&mut tps, "decode@c4", Some(0.9), None);
        let tps_v = run(&tps).unwrap();
        assert_eq!(tps_v.outcome, Outcome::Fail, "{}", terminal(&tps_v));
        assert!(
            tps_v.reasons.iter().any(|r| r.contains("tokens per step") && r.contains("guard margin")),
            "{:?}",
            tps_v.reasons
        );

        let mut dec = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        stamp_step_telemetry(&mut dec);
        scale_candidate(&mut dec, "decode@c1", None, Some(0.9));
        scale_candidate(&mut dec, "decode@c4", None, Some(0.9));
        let dec_v = run(&dec).unwrap();
        assert_eq!(dec_v.outcome, Outcome::Fail, "{}", terminal(&dec_v));
        assert!(
            dec_v.reasons.iter().any(|r| r.contains("decode tok/s") && r.contains("guard margin")),
            "{:?}",
            dec_v.reasons
        );
    }

    #[test]
    fn a_short_overlap_flag_does_not_switch_the_statistic() {
        let mut x = arms(&VerdictConfig::default(), &steps(3, 1.0), &steps(3, 1.0));
        for i in &mut x {
            for s in &mut i.block.shapes {
                s.flags.push(FLAG_SHORT_OVERLAP.into());
            }
        }
        let v = run(&x).unwrap();
        assert_eq!(v.outcome, Outcome::Pass, "{}", terminal(&v));
        for s in &v.shapes {
            assert_eq!((s.statistic, s.statistic_reason.as_str()), (Statistic::StepMsExStalls, "class identical"));
            assert!(s.switched.is_none() && s.flags.base.is_empty() && s.flags.candidate.is_empty(), "{s:?}");
        }
    }

    #[test]
    fn inboot_reused_prefixes_are_distinct_blocks() {
        let cfg = VerdictConfig::default();
        let mut x = arms(&cfg, &steps(2, 1.0), &steps(2, 1.0));
        for i in &mut x {
            i.block.inboot = true;
        }
        let src = by_name(&mut x, "base-0.json").clone();
        let cand = by_name(&mut x, "candidate-0.json").clone();
        for (from, name) in [(src.clone(), "base-1.json"), (cand, "candidate-1.json")] {
            let dst = by_name(&mut x, name);
            let (block, started, ended) = (dst.block, dst.started_unix_s, dst.ended_unix_s);
            *dst = from;
            dst.block = block;
            dst.started_unix_s = started;
            dst.ended_unix_s = ended;
            dst.inboot = true;
        }
        assert!(run(&x).is_ok(), "{:?}", run(&x).err());
        let mut copy = src;
        copy.arm = "candidate".into();
        copy.inboot = true;
        x.retain(|i| i.name != "candidate-0.json");
        x.push(Input {
            name: "copy.json".into(),
            block: copy,
            gpus: x[0].gpus.clone(),
            notes: Vec::new(),
            tool_build: None,
        });
        assert!(run(&x).unwrap_err().contains("hold the same measurement"), "{:?}", run(&x).err());
    }

    #[test]
    fn the_first_pair_follows_the_seed_too() {
        let first = first_pair(SEED, "base", "candidate");
        let v = run(&arms(&VerdictConfig::default(), &steps(2, 1.0), &steps(2, 1.0))).unwrap();
        // Pair 0 and pair 1 run both orders; pair 2 starts a new group.
        assert_eq!(first.block, 0);
        let second: Vec<String> = first.arms.iter().rev().cloned().collect();
        assert_eq!(pair_order(SEED, 1) == ArmOrder::BaseFirst, second[0] == "base");
        assert!(v.warnings.is_empty(), "{:?}", v.warnings);
    }

    #[test]
    fn pairing_is_by_index_and_each_block_counts_once() {
        let cfg = VerdictConfig::default();
        let three = || arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        let mut x = three();
        by_name(&mut x, "candidate-2.json").arm = "other".into();
        assert!(run(&x).unwrap_err().contains("two arms, a base labelled \"base\""));
        assert!(verdict(&three(), &Options { base: "control".into(), ..Default::default() }).is_err());
        // A candidate named on the command line must be the blocks' other label.
        let named = |c: &str| Options { candidate: Some(c.into()), ..Default::default() };
        assert!(verdict(&three(), &named("candidate")).is_ok());
        let e = verdict(&three(), &named("fast")).unwrap_err();
        assert!(e.contains("a candidate labelled \"fast\" (--candidate); the blocks carry"), "{e}");
        let mut x = three();
        by_name(&mut x, "candidate-2.json").block = 1;
        assert!(run(&x).unwrap_err().contains("candidate block 1 is given twice"), "{:?}", run(&x).err());
        let mut x = three();
        by_name(&mut x, "base-2.json").block = 3;
        assert!(run(&x).unwrap_err().contains("block 2 is missing"), "{:?}", run(&x).err());
        // A base block relabelled as the candidate's would pair a measurement with itself.
        let mut x = three();
        let mut copy = by_name(&mut x, "base-2.json").clone();
        copy.arm = "candidate".into();
        x.retain(|i| i.name != "candidate-2.json");
        x.push(Input {
            name: "copy.json".into(),
            block: copy,
            gpus: x[0].gpus.clone(),
            notes: Vec::new(),
            tool_build: None,
        });
        assert!(run(&x).unwrap_err().contains("hold the same measurement"), "{:?}", run(&x).err());
    }

    #[test]
    fn incomparable_blocks_are_refused_naming_the_difference() {
        let cfg = VerdictConfig::default();
        let three = || arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        type Spoil = fn(&mut Block);
        let cases: [(&str, Spoil); 13] = [
            ("the seed differs", |b| b.seed = "t".into()),
            ("the change class differs", |b| b.class = ChangeClass::Numerics),
            ("shapes_sha256", |b| b.key.shapes_sha256 = "sha256:other".into()),
            ("skip_steps differs", |b| b.skip_steps = 8),
            ("the verdict rule (verdict_sha256) differs", |b| {
                let other = VerdictConfig { margin: 0.02, ..Default::default() };
                b.key.verdict_sha256 = sha256_json(&other);
                b.verdict = Some(other);
            }),
            (
                "request_sha256) differs: \"sha256:request\" in candidate-0.json, \"sha256:fast\" in candidate-1.json within one arm",
                |b| b.key.request_sha256 = "sha256:fast".into(),
            ),
            ("shape decode@c4 was not measured (pass 1: reset)", |b| {
                let m = &mut b.shapes[1];
                (m.summary, m.unmeasured) = (None, Some("pass 1: reset".into()));
            }),
            ("different prompts (context sized to 50 units in base-1.json, 49 in candidate-1.json)", |b| {
                b.shapes[0].prompts_sha256 = "sha256:resized".into();
                b.shapes[0].context_units = 49;
            }),
            ("does not match its verdict_sha256", |b| b.verdict.as_mut().unwrap().margin = 0.02),
            ("shape decode@c4 was measured before the shared step clock", |b| {
                b.shapes[1].passes[0].stats.as_mut().unwrap().stream_steps = 0
            }),
            ("over whole streams in candidate-1.json (usage on every frame missing in one)", |b| {
                b.shapes[0].summary.as_mut().unwrap().decode_in_window = false
            }),
            ("tokens per step was counted exactly over the window in ", |b| {
                b.shapes[1].summary.as_mut().unwrap().tokens_per_step_exact = false
            }),
            // Every block runs 6 s, 10 s after the previous one started.
            ("candidate-1.json started 3.0 s before ", |b| b.started_unix_s -= 7.0),
        ];
        for (needle, spoil) in cases {
            let mut x = three();
            spoil(by_name(&mut x, "candidate-1.json"));
            let e = run(&x).unwrap_err();
            assert!(e.contains(needle), "{needle}: {e}");
        }
        // A request-field switch is legitimate when the operator says so, never within one arm.
        let mut x = three();
        for k in 0..3 {
            by_name(&mut x, &format!("candidate-{k}.json")).key.request_sha256 = "sha256:fast".into();
        }
        assert!(run(&x).unwrap_err().contains("pass --allow-request-diff when the arm switch is a request field"));
        let allow = Options { allow_request_diff: true, ..Default::default() };
        assert_eq!(verdict(&x, &allow).unwrap().outcome, Outcome::Pass);
        by_name(&mut x, "candidate-2.json").key.request_sha256 = "sha256:faster".into();
        assert!(verdict(&x, &allow).unwrap_err().contains("within one arm"));
        // Blocks measured before the rule was copied into them.
        let mut x = three();
        by_name(&mut x, "base-0.json").verdict = None;
        assert!(run(&x).unwrap_err().contains("carries no copy of bench.verdict"));
        // A rule key that matches no measured shape.
        let typo = VerdictConfig { shape_margins: [("decode@c9".to_string(), 0.02)].into(), ..Default::default() };
        let e = run(&arms(&typo, &steps(3, 1.0), &steps(3, 1.0))).unwrap_err();
        assert!(e.contains("shape_margins names \"decode@c9\", which is no shape"), "{e}");
    }

    #[test]
    fn gpu_state_must_be_known_unthrottled_and_at_one_power_limit() {
        let cfg = VerdictConfig::default();
        let three = || arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        type Spoil = fn(&mut Block);
        let cases: [(&str, Spoil); 6] = [
            ("no GPU state recorded", |b| (b.gpu_before, b.gpu_after, b.key.power_limits_w) = Default::default()),
            ("a GPU reported no throttle reasons", |b| b.gpu_after[0].throttle_reasons = None),
            ("hardware thermal slowdown", |b| b.gpu_after[0].throttle_reasons = Some("0x0000000000000044".into())),
            ("unrecognized reason 0x200", |b| b.gpu_before[0].throttle_reasons = Some("0x0000000000000204".into())),
            ("power limit changed during the block", |b| b.gpu_after[0].power_limit_w = Some(450.0)),
            ("the GPU power limits (W) differs", |b| {
                b.key.power_limits_w = vec![Some(450.0)];
                for g in b.gpu_before.iter_mut().chain(&mut b.gpu_after) {
                    g.power_limit_w = Some(450.0);
                }
            }),
        ];
        for (needle, spoil) in cases {
            let mut x = three();
            spoil(by_name(&mut x, "candidate-1.json"));
            let e = run(&x).unwrap_err();
            assert!(e.contains(needle), "{needle}: {e}");
        }
        // Unknown state passes only when waived, and then known limits still have to agree.
        let mut x = three();
        let b = by_name(&mut x, "base-0.json");
        (b.gpu_before, b.gpu_after, b.key.power_limits_w) = Default::default();
        assert!(run(&x).unwrap_err().contains("--waive-gpu-state"));
        let waive = Options { waive_gpu_state: true, ..Default::default() };
        let v = verdict(&x, &waive).unwrap();
        assert_eq!(v.outcome, Outcome::Pass);
        // Limits known for one arm only: the waiver says what it left unchecked.
        assert!(
            v.warnings.iter().any(|w| w.starts_with(
                "power limits recorded in 2 of 3 base, 3 of 3 candidate blocks ([Some(575.0)] W): --waive-gpu-state"
            )),
            "{:?}",
            v.warnings
        );
        let mut x = three();
        for i in &mut x {
            (i.block.gpu_before, i.block.gpu_after, i.block.key.power_limits_w) = Default::default();
        }
        assert!(!verdict(&x, &waive).unwrap().warnings.iter().any(|w| w.starts_with("power limits")));
        // Idle, applications clocks and the software power cap are normal.
        let mut x = three();
        by_name(&mut x, "base-1.json").gpu_before[0].throttle_reasons = Some("0x0000000000000007".into());
        assert!(run(&x).is_ok());
    }

    fn input<'a>(inputs: &'a mut [Input], name: &str) -> &'a mut Input {
        inputs.iter_mut().find(|i| i.name == name).unwrap_or_else(|| panic!("no block {name}"))
    }

    fn samples(b: &mut Block) -> impl Iterator<Item = &mut GpuState> {
        b.gpu_before.iter_mut().chain(b.gpu_after.iter_mut())
    }

    /// Two cards in every block, the second on bus 03 at index 1.
    fn two_cards(x: &mut [Input]) {
        for i in x {
            i.gpus.push(card("GPU-1a", "00000000:03:00.0"));
            i.block.key.power_limits_w.push(Some(575.0));
            for s in [&mut i.block.gpu_before, &mut i.block.gpu_after] {
                s.push(GpuState { index: 1, ..s[0].clone() });
            }
        }
    }

    #[test]
    fn hardware_is_refused_only_when_both_blocks_know_it_and_it_differs() {
        let cfg = VerdictConfig::default();
        let three = || arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        type Spoil = fn(&mut Input);
        let cases: [(&[&str], Spoil); 4] = [
            (&["the GPU driver differs: 500.10.01 in ", ", 500.20.02 in candidate-1.json"], |i| {
                samples(&mut i.block).for_each(|g| g.driver = Some("500.20.02".into()))
            }),
            (&["the GPU card set (UUIDs by bus ID) differs: GPU-0a in ", ", GPU-0b in candidate-1.json"], |i| {
                i.gpus[0].uuid = Some("GPU-0b".into())
            }),
            (&["the after-pass PCIe link width differs: x8 in ", ", x4 in candidate-1.json"], |i| {
                i.block.gpu_after[0].pcie_width = Some(4)
            }),
            // A card more in the after sample than in the before one.
            (&["candidate-1.json: the GPU count changed during the block (1 before, 2 after)"], |i| {
                let extra = GpuState { index: 1, ..i.block.gpu_after[0].clone() };
                i.block.gpu_after.push(extra)
            }),
        ];
        for (needles, spoil) in cases {
            let mut x = three();
            spoil(input(&mut x, "candidate-1.json"));
            let e = run(&x).unwrap_err();
            assert!(needles.iter().all(|n| e.contains(n)), "{needles:?}: {e}");
        }
        // A card more in one block, its power limit unknown and waived: the card set still refuses.
        let mut x = three();
        let i = input(&mut x, "candidate-1.json");
        i.gpus.push(card("GPU-1a", "00000000:03:00.0"));
        i.block.key.power_limits_w.push(None);
        for s in [&mut i.block.gpu_before, &mut i.block.gpu_after] {
            s.push(GpuState { index: 1, power_limit_w: None, ..s[0].clone() });
        }
        let waive = Options { waive_gpu_state: true, ..Default::default() };
        let e = verdict(&x, &waive).unwrap_err();
        assert!(
            e.contains("card set (UUIDs by bus ID) differs: GPU-0a in ")
                && e.contains(", GPU-0a, GPU-1a in candidate-1"),
            "{e}"
        );

        let clean = |x: &[Input]| {
            let v = run(x).unwrap();
            let hw: Vec<&String> = v.warnings.iter().filter(|w| w.contains("nvidia-smi gave no value")).collect();
            assert!(hw.is_empty(), "{hw:?}");
            v.outcome
        };
        // The same two cards enumerated in the other order.
        let mut x = three();
        two_cards(&mut x);
        assert_eq!(clean(&x), Outcome::Pass);
        input(&mut x, "candidate-1.json").gpus.reverse();
        assert_eq!(clean(&x), Outcome::Pass);
        // The two cards swapped slots: another card set.
        let swapped = &mut input(&mut x, "candidate-1.json").gpus;
        (swapped[0].pci_bus_id, swapped[1].pci_bus_id) = (swapped[1].pci_bus_id.take(), swapped[0].pci_bus_id.take());
        let e = run(&x).unwrap_err();
        assert!(e.contains("GPU-0a, GPU-1a in ") && e.contains(", GPU-1a, GPU-0a in candidate-1.json"), "{e}");
        // An idle before sample at a lower generation and width, another pstate and generation after: recorded only.
        let mut x = three();
        let b = by_name(&mut x, "candidate-1.json");
        (b.gpu_before[0].pstate, b.gpu_before[0].pcie_gen, b.gpu_before[0].pcie_width) =
            (Some("P8".into()), Some(1), Some(4));
        (b.gpu_after[0].pstate, b.gpu_after[0].pcie_gen) = (Some("P0".into()), Some(3));
        assert_eq!(clean(&x), Outcome::Pass);
    }

    #[test]
    fn unknown_hardware_warns_naming_the_field_and_never_refuses() {
        let cfg = VerdictConfig::default();
        let three = || arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        let hw = |v: &Verdict| -> Vec<String> {
            v.warnings.iter().filter(|w| w.contains("nvidia-smi gave no value")).cloned().collect()
        };
        // A block from an older sonde-llm beside new ones: one warning per field, no refusal, no waiver needed.
        let mut x = three();
        let old = input(&mut x, "base-0.json");
        old.gpus[0] = GpuInfo::default();
        samples(&mut old.block).for_each(|g| (g.driver, g.pstate, g.pcie_gen, g.pcie_width) = (None, None, None, None));
        let v = run(&x).unwrap();
        assert_eq!(v.outcome, Outcome::Pass);
        let tail = " unknown in 1 of 3 base, 0 of 3 candidate blocks (an older sonde-llm, or nvidia-smi gave no value)";
        let want: Vec<String> =
            ["the GPU driver", "the GPU card set (UUIDs by bus ID)", "the after-pass PCIe link width"]
                .map(|f| f.to_string() + tail)
                .into();
        let got = hw(&v);
        assert!(got.len() == 3 && got.iter().zip(&want).all(|(g, w)| g.starts_with(w.as_str())), "{got:?}");
        // [N/A] for one field in one block names that field only, without --waive-gpu-state.
        let mut x = three();
        input(&mut x, "candidate-2.json").block.gpu_after[0].pcie_width = None;
        let v = run(&x).unwrap();
        assert_eq!(v.outcome, Outcome::Pass);
        let got = hw(&v);
        assert!(
            got.len() == 1 && got[0].starts_with("the after-pass PCIe link width unknown in 0 of 3 base, 1 of 3"),
            "{got:?}"
        );
        // A card without a UUID makes the set unknown, and the power and throttle checks still run as before.
        let mut x = three();
        input(&mut x, "candidate-0.json").gpus[0].uuid = None;
        let got = hw(&run(&x).unwrap());
        assert!(
            got.len() == 1 && got[0].starts_with("the GPU card set (UUIDs by bus ID) unknown in 0 of 3 base, 1 of 3")
        );
        by_name(&mut x, "candidate-0.json").gpu_after[0].throttle_reasons = None;
        assert!(run(&x).unwrap_err().contains("a GPU reported no throttle reasons"));
    }

    fn floors(sd: f64, boots: usize) -> VerdictConfig {
        let f = BootFloor { sd, boots, calibration: None };
        let boot_floors = SHAPES.iter().map(|(id, _)| (id.to_string(), f.clone())).collect();
        VerdictConfig { boot_floors, ..Default::default() }
    }

    fn boot(x: &mut [Input], arm: &str, id: Option<&str>) {
        for i in x.iter_mut().filter(|i| i.block.arm == arm) {
            i.block.boot = id.map(|id| Boot { id: id.into(), source: "argument".into() });
        }
    }

    #[test]
    fn the_design_comes_from_boot_ids() {
        // One boot per arm without floors: refused, saying how to calibrate.
        let cfg = VerdictConfig::default();
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        boot(&mut x, "candidate", Some("boot-2"));
        let e = run(&x).unwrap_err();
        assert!(e.contains("boot_floors.decode@c1") && e.contains("To calibrate"), "{e}");
        assert!(lacks_floor(&x, &Options::default()));
        // With floors, a refusal past them (a value no ratio can read) is not a missing floor.
        let mut x = arms(&floors(0.0005, 30), &steps(3, 1.0), &steps(3, 0.0));
        boot(&mut x, "candidate", Some("boot-2"));
        assert!(run(&x).unwrap_err().contains("non-positive") && !lacks_floor(&x, &Options::default()));
        // With floors, the bound joins every half-width.
        let cfg = floors(0.0005, 30);
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        boot(&mut x, "candidate", Some("boot-2"));
        let v = run(&x).unwrap();
        assert_eq!((v.design, v.outcome), (Design::OneBootPerArm, Outcome::Pass), "{}", terminal(&v));
        let floor = v.shapes[0].boot_floor.unwrap();
        assert!(floor.bound > 0.0005 && floor.bound < 0.0007, "{floor:?}");
        let same = run(&arms(&cfg, &steps(3, 1.0), &steps(3, 1.0))).unwrap();
        assert_eq!(same.design, Design::SameBoot);
        assert!(v.shapes[0].decision.unwrap().half_width > same.shapes[0].decision.unwrap().half_width + 0.001);
        // More than one boot in an arm: replicated boots are out of scope.
        by_name(&mut x, "base-2.json").boot = Some(Boot { id: "boot-3".into(), source: "argument".into() });
        assert!(run(&x).unwrap_err().contains("the base blocks ran on 2 boots"));
        // A block without a boot id needs an explicit assumption, which may not contradict the ids.
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        boot(&mut x, "candidate", None);
        assert!(run(&x).unwrap_err().contains("carry no boot id"));
        let assume = |a| Options { assume: Some(a), ..Default::default() };
        assert_eq!(verdict(&x, &assume(BootAssumption::SameBoot)).unwrap().design, Design::SameBoot);
        assert_eq!(verdict(&x, &assume(BootAssumption::DifferentBoots)).unwrap().design, Design::OneBootPerArm);
        let both = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        assert!(verdict(&both, &assume(BootAssumption::DifferentBoots)).unwrap_err().contains("contradicts"));
    }

    #[test]
    fn a_floor_that_fills_the_margin_is_named_and_stays_undecided() {
        // 0.3 % from three boots bounds at 1.3 %: across boots no shape can be flat, up to the cap.
        let cfg = floors(0.003, 3);
        let mut x = arms(&cfg, &steps(12, 1.0), &steps(12, 1.0));
        boot(&mut x, "candidate", Some("boot-2"));
        let v = run(&x).unwrap();
        assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
        assert!(v.reasons[0].contains("still undecided at the cap of 12 pairs"), "{:?}", v.reasons);
        assert_eq!(v.warnings.iter().filter(|w| w.contains("can never be called flat")).count(), 2, "{:?}", v.warnings);
    }

    #[test]
    fn a_frozen_flat_that_all_pairs_call_a_regression_is_void() {
        let cfg = VerdictConfig::default();
        // Three tight pairs freeze flat; nine more at 5 % slower make all twelve a regression.
        let mut cand = steps(3, 1.0);
        cand.extend(steps(9, 1.05).into_iter().map(|s| s.map(|[a, _]| [a, a])));
        let base: Vec<_> = steps(12, 1.0).into_iter().map(|s| s.map(|[a, _]| [a, a])).collect();
        let mut cand3 = cand.clone();
        cand3.truncate(3);
        let v = run(&arms(&cfg, &base, &cand)).unwrap();
        assert_eq!(v.outcome, Outcome::Void, "{}", terminal(&v));
        assert!(v.reasons[0].contains("flat frozen at 3 pairs, but all 12 pairs say regression"), "{:?}", v.reasons);
        assert_eq!(v.shapes[0].all_pairs.unwrap().decision, Decision::Regression);
    }

    #[test]
    fn drift_within_an_arm_voids_the_comparison() {
        let cfg = VerdictConfig::default();
        // The base's later three blocks ran 5 % slower: every shape froze flat at three pairs, but its halves differ.
        let mut base = steps(3, 1.0);
        base.extend(steps(3, 1.05));
        let v = run(&arms(&cfg, &base, &steps(6, 1.0))).unwrap();
        assert_eq!(v.outcome, Outcome::Void, "{}", terminal(&v));
        assert!(v.reasons[0].starts_with("base A/A, decode@c1: its later 3 blocks ran -4.8"), "{:?}", v.reasons);
        assert_eq!(v.reasons.last().unwrap(), "otherwise PASS", "{:?}", v.reasons);
        let control = |arm: &str| v.controls.iter().find(|c| c.arm == arm && c.shape == "decode@c1").unwrap();
        assert_eq!(control("base").look.decision, Decision::Regression);
        assert_eq!(control("candidate").look.decision, Decision::Flat);
        // Too few blocks for halves of three pairs: no control.
        assert!(run(&arms(&cfg, &steps(5, 1.0), &steps(5, 1.0))).unwrap().controls.is_empty());
    }

    #[test]
    fn candidate_stalls_and_frames_flags_refuse_a_pass() {
        let cfg = VerdictConfig::default();
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        for k in 0..3 {
            let b = by_name(&mut x, &format!("candidate-{k}.json"));
            summary_mut(b, "decode@c4").stalls = 20;
            let p = b.shapes[1].passes[0].stats.as_mut().unwrap();
            (p.stalls, p.step_ms) = (20, p.step_ms_ex_stalls * 1.05);
        }
        let v = run(&x).unwrap();
        assert_eq!((v.outcome, decisions(&v)), (Outcome::Fail, vec![Some(Decision::Flat); 2]), "{}", terminal(&v));
        assert!(v.reasons[0].contains("the candidate stalled 60 times against the base's 0"), "{:?}", v.reasons);
        assert!(v.reasons[1].contains("stalls cost the candidate 4.88 %"), "{:?}", v.reasons);
        // A frames flag only the candidate shows: decided on decode rate, and no PASS.
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        by_name(&mut x, "candidate-0.json").shapes[0].flags = vec!["merged_outputs".into()];
        let v = run(&x).unwrap();
        assert_eq!(v.shapes[0].statistic, Statistic::DecodeTokS);
        assert!(v.shapes[0].statistic_reason.contains("merged_outputs"));
        assert_eq!(v.outcome, Outcome::Fail);
        assert!(v.reasons[0].contains("the candidate's frames carry merged_outputs, the base's do not"));
        // From block 0 the shape never read step time: nothing switched.
        assert!(v.notes.is_empty() && v.shapes[0].switched.is_none(), "{:?}", v.notes);
    }

    #[test]
    fn a_flag_in_a_later_block_switches_every_look_and_says_so() {
        let cfg = VerdictConfig::default();
        // decode@c1's candidate runs 3 % slower steps but 3 % more tokens per step, so decode is unchanged: step time
        // calls it a regression, decode rate flat. A flag in block 3 moves it to decode rate, the first three pairs
        // included.
        let mut x = arms(&cfg, &steps(4, 1.0), &steps(4, 1.03));
        for k in 0..4 {
            let b = by_name(&mut x, &format!("candidate-{k}.json"));
            let s = summary_mut(b, "decode@c1");
            (s.decode_tok_s, s.tokens_per_step) = (s.decode_tok_s * 1.03, 2.06);
            let s = summary_mut(b, "decode@c4");
            s.step_ms_ex_stalls /= 1.03;
            s.step_ms /= 1.03;
        }
        let before = run(&x[..6]).unwrap();
        assert_eq!(before.shapes[0].decision.unwrap().decision, Decision::Regression, "{}", terminal(&before));
        by_name(&mut x, "candidate-3.json").shapes[0].flags = vec!["bunched_frames".into()];
        by_name(&mut x, "base-3.json").shapes[0].flags = vec!["bunched_frames".into()];
        let v = run(&x).unwrap();
        let s = &v.shapes[0];
        assert_eq!(s.statistic, Statistic::DecodeTokS);
        assert_eq!(s.decision.map(|l| (l.pairs, l.decision)), Some((3, Decision::Flat)), "{}", terminal(&v));
        let sw = s.switched.as_ref().unwrap();
        assert_eq!((sw.block, sw.flags.as_slice()), (3, ["bunched_frames".to_string()].as_slice()));
        assert_eq!(v.notes.len(), 1, "{:?}", v.notes);
        assert!(v.notes[0].starts_with(&format!("decode@c1: decided on decode rate since {} block 3", sw.arm)));
        assert!(terminal(&v).contains("note: decode@c1: decided on decode rate since"), "{}", terminal(&v));
    }

    #[test]
    fn acceptance_moved_under_class_identical_is_reported() {
        let cfg = VerdictConfig::default();
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        for k in 0..3 {
            let s = summary_mut(by_name(&mut x, &format!("candidate-{k}.json")), "decode@c4");
            s.tokens_per_step = 1.8 + 0.001 * k as f64;
        }
        let v = run(&x).unwrap();
        let s = &v.shapes[1];
        // Step time decides, and it is flat; the acceptance split shows the loss.
        assert_eq!((s.statistic, s.decision.unwrap().decision), (Statistic::StepMsExStalls, Decision::Flat));
        assert!((s.tokens_per_step.unwrap() - (1.801f64 / 2.0).ln()).abs() < 0.001, "{s:?}");
        assert_eq!(s.acceptance.unwrap().decision, Decision::Regression);
        assert!(v.warnings.iter().any(|w| w.starts_with("decode@c4: tokens per step moved under class identical")));
        assert_eq!(v.outcome, Outcome::Fail);
        assert!(v.reasons[0].contains("tokens per step fell -10.4"), "{:?}", v.reasons);
    }

    #[test]
    fn gain_shapes_look_past_flat_and_one_gain_suffices() {
        let cfg = VerdictConfig { gain_shapes: vec!["decode@c4".into()], ..Default::default() };
        // decode@c4 is flat for three pairs, then 3 % faster; decode@c1 stays flat.
        let cand = |n: usize| -> Vec<Option<[f64; 2]>> {
            steps(n, 1.0)
                .into_iter()
                .enumerate()
                .map(|(k, s)| s.map(|[a, b]| [a, if k < 3 { b } else { b / 1.03 }]))
                .collect()
        };
        let v = run(&arms(&cfg, &steps(4, 1.0), &cand(4))).unwrap();
        assert_eq!(v.outcome, Outcome::More, "{}", terminal(&v));
        assert!(v.reasons.iter().any(|r| r.starts_with("no gain yet on decode@c4")), "{:?}", v.reasons);
        let v = run(&arms(&cfg, &steps(10, 1.0), &cand(10))).unwrap();
        assert_eq!((v.outcome, decisions(&v)), (Outcome::Pass, vec![Some(Decision::Flat), Some(Decision::Gain)]));
        // Flat to the cap: no gain, no PASS.
        let v = run(&arms(&cfg, &steps(12, 1.0), &steps(12, 1.0))).unwrap();
        assert_eq!(v.outcome, Outcome::Fail);
        assert!(v.reasons[0].starts_with("no gain on any gain shape (decode@c4) by the cap"), "{:?}", v.reasons);
    }

    /// Sets decode@c1's double gaps in each of an arm's blocks, of 1,108 one-stream gaps (a live A/A's four passes),
    /// flagging the blocks the old per-pass rule flagged.
    fn doubles(x: &mut [Input], arm: &str, counts: &[u32], flagged: &[usize]) {
        for (k, n) in counts.iter().enumerate() {
            let b = by_name(x, &format!("{arm}-{k}.json"));
            let p = b.shapes[0].passes[0].stats.as_mut().unwrap();
            (p.gaps, p.lone_gaps, p.double_gaps) = (1108, Some(1108), f64::from(*n) / 1108.0);
            if flagged.contains(&k) {
                b.shapes[0].flags = vec![FLAG_SKIPPED.into()];
            }
        }
    }

    #[test]
    fn skipped_frames_count_only_beyond_chance_between_the_arms() {
        let cfg = VerdictConfig::default();
        // The live A/A on a loaded host: shares per block from 0 to 0.9 %, candidate blocks 0 to 2 flagged on one pass
        // each, the base's not. Paired by block the candidate skips no more than chance.
        let mut x = arms(&cfg, &steps(5, 1.0), &steps(5, 1.0));
        doubles(&mut x, "candidate", &[10, 7, 8, 1, 0], &[0, 1, 2]);
        doubles(&mut x, "base", &[1, 8, 4, 0, 1], &[]);
        let v = run(&x).unwrap();
        let s = &v.shapes[0];
        assert_eq!(
            (s.statistic, s.chance_flags.as_slice()),
            (Statistic::StepMsExStalls, [FLAG_SKIPPED.to_string()].as_slice())
        );
        assert_eq!(v.outcome, Outcome::Pass, "{}", terminal(&v));
        assert!(
            v.notes[0].starts_with(
                "decode@c1: skipped_frames within chance: double gaps 0.47 % of the candidate's one-stream steps against \
                 0.25 % of the base's, averaged over 5 block pairs"
            ),
            "{:?}",
            v.notes
        );
        // A candidate that skips in every block: real, decided on decode rate, and no PASS.
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        doubles(&mut x, "candidate", &[33, 30, 36], &[0, 1, 2]);
        doubles(&mut x, "base", &[3, 0, 5], &[]);
        let v = run(&x).unwrap();
        let s = &v.shapes[0];
        assert!(s.chance_flags.is_empty() && s.statistic == Statistic::DecodeTokS, "{s:?}");
        assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
        assert!(v.reasons[0].contains("the candidate's frames carry skipped_frames, the base's do not"));
        // Both arms flagged at one share: the skips bias both step times alike, so step time stays.
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        doubles(&mut x, "candidate", &[17, 14, 19], &[0, 1, 2]);
        doubles(&mut x, "base", &[17, 17, 17], &[0, 1, 2]);
        let v = run(&x).unwrap();
        assert_eq!((v.shapes[0].statistic, v.outcome), (Statistic::StepMsExStalls, Outcome::Pass), "{}", terminal(&v));
    }

    /// Scales one shape's tokens per step in the candidate's blocks, pair by pair.
    fn candidate_tps(x: &mut [Input], id: &str, factors: &[f64]) {
        for (k, f) in factors.iter().enumerate() {
            summary_mut(by_name(x, &format!("candidate-{k}.json")), id).tokens_per_step = 2.0 * f;
        }
    }

    #[test]
    fn a_noisy_fall_in_tokens_per_step_never_passes_under_identical() {
        let cfg = VerdictConfig::default();
        // Review P1-1: step flat, tokens per step ×0.99/0.93/0.98 (decode −3.4 %), its look undecided.
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        candidate_tps(&mut x, "decode@c4", &[0.99, 0.93, 0.98]);
        let v = run(&x).unwrap();
        assert_eq!(decisions(&v), [Some(Decision::Flat); 2]);
        assert_eq!(v.shapes[1].acceptance.unwrap().decision, Decision::Undecided);
        assert_eq!(v.outcome, Outcome::More, "{}", terminal(&v));
        assert!(
            v.reasons[0].starts_with("decode@c4: tokens per step undecided after 3 pairs (-3.4"),
            "{:?}",
            v.reasons
        );
        // Still undecided at the cap: a FAIL, never a PASS.
        let mut x = arms(&cfg, &steps(12, 1.0), &steps(12, 1.0));
        candidate_tps(&mut x, "decode@c4", &[1.04, 0.95, 1.0].repeat(4));
        let v = run(&x).unwrap();
        assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
        assert!(v.reasons[0].starts_with("decode@c4: tokens per step still undecided at the cap of 12 pairs"));
        // Across boots tokens per step is read without the boot floor: acceptance does not depend on the boot. With
        // the floor (z × 0.35 % = 0.78 %) this look would be undecided.
        let cfg = floors(0.0027, 30);
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        boot(&mut x, "candidate", Some("boot-2"));
        candidate_tps(&mut x, "decode@c4", &[1.001, 0.999, 1.0005]);
        let v = run(&x).unwrap();
        let acc = v.shapes[1].acceptance.unwrap();
        assert_eq!((v.design, v.outcome, acc.decision), (Design::OneBootPerArm, Outcome::Pass, Decision::Flat));
        assert!(acc.half_width < 0.005 && v.shapes[1].decision.unwrap().half_width > 0.0078, "{}", terminal(&v));
    }

    #[test]
    fn a_frozen_flat_that_later_slow_blocks_pull_past_the_margin_never_passes() {
        // Review P1-2, on decode rate (class numerics): flat freezes at three pairs; candidate blocks 4 and 9 run 25 %
        // slow, so all twelve pairs average −3.7 % yet stay undecided, and no stall rule sees them.
        let cfg = VerdictConfig::default();
        let cand: Vec<_> = steps(12, 1.0)
            .into_iter()
            .enumerate()
            .map(|(k, s)| s.map(|x| x.map(|v| if k % 5 == 4 { v * 1.25 } else { v })))
            .collect();
        let mut x = arms(&cfg, &steps(12, 1.0), &cand);
        for i in &mut x {
            i.block.class = ChangeClass::Numerics;
        }
        let v = run(&x).unwrap();
        let s = &v.shapes[0];
        assert_eq!(
            (s.statistic, s.decision.unwrap().pairs, s.decision.unwrap().decision),
            (Statistic::DecodeTokS, 3, Decision::Flat)
        );
        assert_eq!(s.all_pairs.unwrap().decision, Decision::Undecided, "{}", terminal(&v));
        assert!(
            v.controls.iter().all(|c| c.look.decision != Decision::Gain && c.look.decision != Decision::Regression)
        );
        assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
        assert!(
            v.reasons[0].starts_with("decode@c1: flat froze at 3 pairs, but all 12 pairs average -3.7"),
            "{:?}",
            v.reasons
        );
    }

    #[test]
    fn stalls_and_a_stall_free_loss_that_add_past_the_margin_never_pass() {
        // Review P2-3: stall-free steps 0.8 % slower (flat) and stalls costing 0.9 % more (inside the margin, no excess
        // count): together 1.7 % slower.
        let cfg = VerdictConfig::default();
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.008));
        for k in 0..3 {
            let b = by_name(&mut x, &format!("candidate-{k}.json"));
            let s = summary_mut(b, "decode@c4");
            s.step_ms = s.step_ms_ex_stalls * 1.009;
            let p = b.shapes[1].passes[0].stats.as_mut().unwrap();
            p.step_ms = p.step_ms_ex_stalls * 1.009;
        }
        let v = run(&x).unwrap();
        assert_eq!(decisions(&v), [Some(Decision::Flat); 2], "{}", terminal(&v));
        assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
        assert_eq!(v.reasons.len(), 1, "{:?}", v.reasons);
        assert!(v.reasons[0].starts_with("decode@c4: with stalls counted, steps ran -1.69 %"), "{:?}", v.reasons);
    }

    #[test]
    fn same_boot_breaches_refuse_a_pass_or_the_design() {
        let cfg = VerdictConfig::default();
        // Review P2-4: every base block, then every candidate block, on one boot.
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        for i in &mut x {
            let t = if i.block.arm == "base" { 1_000.0 } else { 2_000.0 } + 10.0 * f64::from(i.block.block);
            (i.block.started_unix_s, i.block.ended_unix_s) = (t, t + 6.0);
        }
        let v = run(&x).unwrap();
        assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
        assert!(v.reasons[0].contains("ran in the other order than the seed's"), "{:?}", v.reasons);
        // Different images cannot share one process, whether the boot ids or --assume-same-boot say so.
        let digest = |x: &mut [Input], arm: &str, d: &str| {
            for i in x.iter_mut().filter(|i| i.block.arm == arm) {
                i.block.key.image_digest = Some(d.into());
            }
        };
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        digest(&mut x, "base", "sha256:a");
        digest(&mut x, "candidate", "sha256:b");
        let e = run(&x).unwrap_err();
        assert!(e.starts_with("the arms ran different images (base sha256:a, candidate sha256:b)"), "{e}");
        boot(&mut x, "candidate", None);
        let assume = Options { assume: Some(BootAssumption::SameBoot), ..Default::default() };
        assert!(verdict(&x, &assume).unwrap_err().starts_with("the arms ran different images"));
        // Across boots different images are the point; two in one arm are two boots.
        let mut x = arms(&floors(0.0005, 30), &steps(3, 1.0), &steps(3, 1.0));
        boot(&mut x, "candidate", Some("boot-2"));
        digest(&mut x, "base", "sha256:a");
        digest(&mut x, "candidate", "sha256:b");
        assert_eq!(run(&x).unwrap().outcome, Outcome::Pass);
        by_name(&mut x, "candidate-2.json").key.image_digest = Some("sha256:c".into());
        let e = run(&x).unwrap_err();
        assert!(e.starts_with("the candidate blocks ran 2 image digests (sha256:b, sha256:c)"), "{e}");
    }

    #[test]
    fn an_undecided_control_is_accepted_and_said() {
        let cfg = VerdictConfig::default();
        // Both arms swing ±3 % in their later half, pair for pair: the comparison is flat, each A/A undecided.
        let swing: Vec<_> = [1.0, 1.0, 1.0, 1.03, 0.97, 1.0]
            .iter()
            .zip(steps(6, 1.0))
            .map(|(f, s)| s.map(|x| x.map(|v| v * f)))
            .collect();
        let v = run(&arms(&cfg, &swing, &swing)).unwrap();
        assert_eq!(v.outcome, Outcome::Pass, "{}", terminal(&v));
        assert!(v.controls.iter().all(|c| c.look.decision == Decision::Undecided), "{:?}", v.controls);
        assert_eq!(
            v.notes,
            ["A/A undecided on base decode@c1, base decode@c4, candidate decode@c1, candidate decode@c4: its halves \
              neither show drift nor rule it out at the controls' level; accepted, not confirmed"]
        );
    }

    /// Review P2-5: each control at α′ alone gave about α′ false VOIDs per shape and arm (about 4.8 % here, 7 % with
    /// three shapes). Shared among the controls, an unchanged comparison is VOID about α′ of the time in all.
    #[test]
    fn controls_falsely_void_an_unchanged_comparison_about_alpha_look_of_the_time() {
        let cfg = VerdictConfig::default();
        let alpha_look = cfg.rule("decode@c1", false).unwrap().alpha_look();
        let runs = 4_000;
        let workers = 8;
        let per = runs / workers;
        let (controlled, void) = std::thread::scope(|s| {
            let handles: Vec<_> = (0..workers)
                .map(|w| {
                    let cfg = &cfg;
                    s.spawn(move || {
                        let mut g = crate::stats::rule::sim::Gauss::new(&format!("controls/null/{w}"));
                        let (mut c, mut v_cnt) = (0, 0);
                        for _ in 0..per {
                            // Six blocks per arm, 0.1 % noise per block and shape: every shape is flat at three pairs.
                            let mut arm = || -> Vec<Option<[f64; 2]>> {
                                (0..6)
                                    .map(|_| Some([10.0 * (0.001 * g.next()).exp(), 10.0 * (0.001 * g.next()).exp()]))
                                    .collect()
                            };
                            let (base, cand) = (arm(), arm());
                            let v = run(&arms(cfg, &base, &cand)).unwrap();
                            c += usize::from(v.controls.len() == 4);
                            v_cnt += usize::from(v.outcome == Outcome::Void);
                        }
                        (c, v_cnt)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).fold((0, 0), |(c, v), (dc, dv)| (c + dc, v + dv))
        });
        let rate = void as f64 / runs as f64;
        println!(
            "controls on null data: {void} VOID of {runs} ({:.2} %), α′ {:.2} %",
            rate * 100.0,
            alpha_look * 100.0
        );
        assert_eq!(controlled, runs);
        assert!((0.5 * alpha_look..1.5 * alpha_look).contains(&rate), "false VOID {rate}, α′ {alpha_look}");
    }

    #[test]
    fn one_boot_per_arm_prints_the_arms_time_gap_and_warns_past_a_day() {
        let cfg = floors(0.0005, 30);
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        boot(&mut x, "candidate", Some("boot-2"));
        let v = run(&x).unwrap();
        assert!(v.arm_gap_s.unwrap() <= 10.0 && !v.warnings.iter().any(|w| w.contains("apart")), "{:?}", v.warnings);
        assert!(terminal(&v).contains("paired blocks up to 10 s apart)"), "{}", terminal(&v));
        for i in x.iter_mut().filter(|i| i.block.arm == "candidate") {
            i.block.started_unix_s += 25.0 * 3600.0;
            i.block.ended_unix_s += 25.0 * 3600.0;
        }
        let v = run(&x).unwrap();
        assert!(terminal(&v).contains("paired blocks up to 25.0 h apart)"), "{}", terminal(&v));
        assert!(
            v.warnings.iter().any(|w| w.starts_with("the arms' paired blocks ran up to 25.0 h apart: calendar drift"))
        );
        // The driver every block reports was compared, so drift no longer lists it; one block without it does.
        let drift = |v: &Verdict| v.warnings.iter().find(|w| w.contains("calendar drift")).cloned().unwrap();
        assert!(drift(&v).contains("drift (firmware, thermals"), "{}", drift(&v));
        samples(by_name(&mut x, "base-1.json")).for_each(|g| g.driver = None);
        assert!(drift(&run(&x).unwrap()).contains("drift (driver, firmware, thermals"));
        // In one boot the arms alternate: no gap to report.
        assert_eq!(run(&arms(&cfg, &steps(3, 1.0), &steps(3, 1.0))).unwrap().arm_gap_s, None);
    }

    /// A guard rule as a profile writes it: `{"guard": true}` and nothing else.
    fn guard_rule() -> VerdictConfig {
        serde_json::from_value(json!({"guard": true})).unwrap()
    }

    /// Scales one shape's tokens per step and decode rate together in the candidate's blocks, pair by pair: the
    /// acceptance a forking or changed decode would move.
    fn candidate_acceptance(x: &mut [Input], id: &str, factors: &[f64]) {
        for (k, f) in factors.iter().enumerate() {
            let s = summary_mut(by_name(x, &format!("candidate-{k}.json")), id);
            (s.tokens_per_step, s.decode_tok_s) = (s.tokens_per_step * f, s.decode_tok_s * f);
        }
    }

    /// Scales one shape's step times (with stalls and stall-free together) in the candidate's blocks, pair by pair.
    fn arm_steps(x: &mut [Input], arm: &str, id: &str, factors: &[f64]) {
        for (k, f) in factors.iter().enumerate() {
            let s = summary_mut(by_name(x, &format!("{arm}-{k}.json")), id);
            (s.step_ms, s.step_ms_ex_stalls) = (s.step_ms * f, s.step_ms_ex_stalls * f);
        }
    }

    fn candidate_steps(x: &mut [Input], id: &str, factors: &[f64]) {
        arm_steps(x, "candidate", id, factors);
    }

    #[test]
    fn a_rule_without_guard_keeps_the_hash_blocks_were_measured_under() {
        // The default rule's verdict_sha256 as blocks measured before `guard` existed carry it.
        const BEFORE: &str = "sha256:2b7409366e85be5467c6ff195de57463825f5d00c976aee0f165ccaed6c6903c";
        let old = r#"{"margin": 0.01, "alpha": 0.05, "min_pairs": 3, "max_pairs": 12, "shape_margins": {},
                      "boot_floors": {}, "gain_shapes": []}"#;
        let old: VerdictConfig = serde_json::from_str(old).unwrap();
        assert_eq!((old.clone(), sha256_json(&old)), (VerdictConfig::default(), BEFORE.to_string()));
        assert!(serde_json::to_value(&old).unwrap().get("guard").is_none());
        let g = guard_rule();
        assert_eq!((g.guard, g.margin), (true, GUARD_MARGIN));
        assert_eq!(serde_json::to_value(&g).unwrap()["guard"], true);
        assert_ne!(sha256_json(&g), BEFORE);
    }

    #[test]
    fn a_floor_without_calibration_keeps_the_hash_blocks_were_measured_under() {
        // The rule as written before floors could carry a binding: the same bytes, hence the same verdict_sha256.
        let old = r#"{"margin": 0.01, "alpha": 0.05, "min_pairs": 3, "max_pairs": 12, "shape_margins": {},
                      "boot_floors": {"decode@c1": {"sd": 0.01, "boots": 3}}, "gain_shapes": []}"#;
        let cfg: VerdictConfig = serde_json::from_str(old).unwrap();
        assert_eq!(sha256_json(&cfg), sha256_json(&serde_json::from_str::<serde_json::Value>(old).unwrap()));
        assert!(serde_json::to_value(&cfg).unwrap()["boot_floors"]["decode@c1"].get("calibration").is_none());
        // A binding reads back whole, changes the hash, and leaves the verdict's rule as it was.
        let bound = r#"{"sd": 0.01, "boots": 3, "calibration": {"statistic": "decode_tok_s", "class": "numerics",
            "shape_sha256": "sha256:s", "model": "m", "image_digest": "sha256:i", "tool_build": "b", "seed": "x",
            "blocks": 3, "blocks_sha256": "sha256:b"}}"#;
        let mut with = cfg.clone();
        with.boot_floors.insert("decode@c1".into(), serde_json::from_str(bound).unwrap());
        let back: VerdictConfig = serde_json::from_value(serde_json::to_value(&with).unwrap()).unwrap();
        assert_eq!(back, with);
        assert_ne!(sha256_json(&with), sha256_json(&cfg));
        assert_eq!(with.rule("decode@c1", true).unwrap(), cfg.rule("decode@c1", true).unwrap());
        with.boot_floors.get_mut("decode@c1").unwrap().calibration.as_mut().unwrap().blocks = 0;
        assert!(with.validate(&["decode@c1"]).unwrap_err().contains("calibration"));
    }

    #[test]
    fn under_the_guard_step_time_decides_and_noisy_acceptance_never_blocks() {
        // Flat steps; tokens per step (and with them decode) swing ±10 % between arms, as forking greedy decode does.
        let noisy = [1.10, 0.85, 1.05];
        let mut x = arms(&VerdictConfig::default(), &steps(3, 1.0), &steps(3, 1.0));
        candidate_acceptance(&mut x, "decode@c4", &noisy);
        let flatness = run(&x).unwrap();
        assert_eq!((flatness.outcome, flatness.guard), (Outcome::More, None), "{}", terminal(&flatness));
        assert!(flatness.reasons[0].starts_with("decode@c4: tokens per step undecided after 3 pairs"));
        let mut x = arms(&guard_rule(), &steps(3, 1.0), &steps(3, 1.0));
        candidate_acceptance(&mut x, "decode@c4", &noisy);
        let v = run(&x).unwrap();
        let s = &v.shapes[1];
        assert_eq!(v.outcome, Outcome::Pass, "{}", terminal(&v));
        assert_eq!(
            (s.statistic, s.margin, s.decision.unwrap().decision),
            (Statistic::StepMsExStalls, 0.04, Decision::Flat)
        );
        assert_eq!(
            (s.acceptance.unwrap().decision, s.decode_rate.unwrap().decision),
            (Decision::Undecided, Decision::Undecided)
        );
        assert_eq!(v.guard, Some(Guard { margin: 0.04, source: GuardSource::Rule, blocks_margin: None }));
        assert_eq!(v.notes.len(), 1, "{:?}", v.notes);
        assert!(v.notes[0].starts_with("decode@c4: tokens per step undecided (-0.6"), "{:?}", v.notes);
        assert!(v.notes[0].contains("acceptance unresolved at this noise"), "{:?}", v.notes);
        assert!(
            terminal(&v).contains("\nrule: regression guard, margin 4.00 % (bench.verdict.guard)\n"),
            "{}",
            terminal(&v)
        );
        // A margin written beside the guard wins.
        let two: VerdictConfig = serde_json::from_value(json!({"guard": true, "margin": 0.02})).unwrap();
        let v = run(&arms(&two, &steps(3, 1.0), &steps(3, 1.0))).unwrap();
        assert_eq!((v.guard.unwrap().margin, v.shapes[0].margin), (0.02, 0.02));
        assert!(terminal(&v).contains("rule: regression guard, margin 2.00 % (bench.verdict.guard)"));
    }

    #[test]
    fn under_the_guard_a_credible_loss_of_acceptance_or_decode_fails() {
        // Tokens per step 10 % down in every pair: steps flat, acceptance and decode rate regress.
        let mut x = arms(&guard_rule(), &steps(3, 1.0), &steps(3, 1.0));
        candidate_acceptance(&mut x, "decode@c4", &[0.90, 0.905, 0.895]);
        let v = run(&x).unwrap();
        assert_eq!((v.outcome, decisions(&v)), (Outcome::Fail, vec![Some(Decision::Flat); 2]), "{}", terminal(&v));
        assert!(v.reasons[0].starts_with("decode@c4: tokens per step fell -10.5"), "{:?}", v.reasons);
        assert!(v.reasons[0].contains("past the 4.00 % margin"), "{:?}", v.reasons);
        assert!(
            v.reasons[1].starts_with("decode@c4: decode rate (tokens per step over step time) fell -10.5"),
            "{:?}",
            v.reasons
        );
        // Steps 2.5 % slower and 2.5 % fewer tokens per step: each flat at 4 %, decode 5 % down is not.
        let mut x = arms(&guard_rule(), &steps(3, 1.0), &steps(3, 1.025));
        candidate_acceptance(&mut x, "decode@c4", &[0.975, 0.9752, 0.9748]);
        let v = run(&x).unwrap();
        let s = &v.shapes[1];
        assert_eq!((s.decision.unwrap().decision, s.acceptance.unwrap().decision), (Decision::Flat, Decision::Flat));
        assert_eq!((v.outcome, v.reasons.len()), (Outcome::Fail, 1), "{}", terminal(&v));
        assert!(
            v.reasons[0].starts_with("decode@c4: decode rate (tokens per step over step time) fell -5.0"),
            "{:?}",
            v.reasons
        );
    }

    #[test]
    fn under_the_guard_a_candidate_only_frames_flag_warns_instead_of_refusing() {
        let flag = |cfg: &VerdictConfig| {
            let mut x = arms(cfg, &steps(3, 1.0), &steps(3, 1.0));
            by_name(&mut x, "candidate-0.json").shapes[0].flags = vec!["merged_outputs".into()];
            run(&x).unwrap()
        };
        let refused = flag(&VerdictConfig::default());
        assert_eq!(refused.outcome, Outcome::Fail);
        let v = flag(&guard_rule());
        assert_eq!((v.outcome, v.shapes[0].statistic), (Outcome::Pass, Statistic::DecodeTokS), "{}", terminal(&v));
        assert!(v.shapes[0].decode_rate.is_none(), "decode rate already decides");
        let said = "decode@c1: the candidate's frames carry merged_outputs, the base's do not";
        assert!(v.warnings.iter().any(|w| w == said), "{:?}", v.warnings);
        assert!(!v.warnings.iter().any(|w| w.starts_with("refuses a PASS")), "{:?}", v.warnings);
    }

    #[test]
    fn the_guard_flag_lifts_a_flatness_rule_and_says_so() {
        let cfg = VerdictConfig {
            shape_margins: [("decode@c1".to_string(), 0.02), ("decode@c4".to_string(), 0.06)].into(),
            ..Default::default()
        };
        let x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        let guard = Options { guard: true, ..Default::default() };
        let v = verdict(&x, &guard).unwrap();
        assert_eq!(v.guard, Some(Guard { margin: 0.04, source: GuardSource::Flag, blocks_margin: Some(0.01) }));
        // Every margin at least the guard's: 2 % lifted, 6 % kept.
        assert_eq!(v.shapes.iter().map(|s| s.margin).collect::<Vec<_>>(), [0.04, 0.06]);
        let t = terminal(&v);
        assert!(
            t.contains(
                "\nrule: regression guard, margin 4.00 %, decode@c4 6.00 % (read with --guard; the blocks' rule: \
                        flat within 1.00 %)\n"
            ),
            "{t}"
        );
        assert!(to_markdown(&v).contains("rule: regression guard, margin 4.00 %"));
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!(j["guard"], json!({"margin": 0.04, "source": "--guard", "blocks_margin": 0.01}));
        // Without the flag nothing says guard; a guard rule reads the same with or without it.
        let plain = run(&x).unwrap();
        assert!(!terminal(&plain).contains("rule:") && serde_json::to_value(&plain).unwrap()["guard"].is_null());
        let g = arms(&guard_rule(), &steps(3, 1.0), &steps(3, 1.0));
        assert_eq!(verdict(&g, &guard).unwrap(), run(&g).unwrap());
    }

    #[test]
    fn class_numerics_under_the_guard_decides_on_decode_rate() {
        // A stronger drafter (e.g. drafting more tokens per step) slows each step (+15 %) while raising tokens per
        // step (+40 %), yielding a clear net decode gain (+21.7 %). Under `class numerics` + guard, decode rate
        // decides so the drafter passes as a gain instead of failing on step time.
        let mut x = arms(&guard_rule(), &steps(3, 1.0), &steps(3, 1.15));
        for i in &mut x {
            i.block.class = ChangeClass::Numerics;
        }
        candidate_acceptance(&mut x, "decode@c1", &[1.40, 1.40, 1.40]);
        candidate_acceptance(&mut x, "decode@c4", &[1.40, 1.40, 1.40]);
        let v = run(&x).unwrap();
        let s = &v.shapes[0];
        assert_eq!((s.statistic, s.statistic_reason.as_str()), (Statistic::DecodeTokS, "class numerics"));
        assert!(s.acceptance.is_none());
        assert!(s.decode_rate.is_none());
        assert_eq!(s.decision.unwrap().decision, Decision::Gain);
        assert_eq!(v.outcome, Outcome::Pass, "{}", terminal(&v));

        // A net decode regression past the 4 % guard margin still fails.
        let mut reg = arms(&guard_rule(), &steps(3, 1.0), &steps(3, 1.15));
        for i in &mut reg {
            i.block.class = ChangeClass::Numerics;
        }
        candidate_acceptance(&mut reg, "decode@c1", &[1.05, 1.05, 1.05]);
        candidate_acceptance(&mut reg, "decode@c4", &[1.05, 1.05, 1.05]);
        let vr = run(&reg).unwrap();
        assert_eq!(vr.outcome, Outcome::Fail, "{}", terminal(&vr));
    }

    #[test]
    fn only_a_legacy_shapes_own_eviction_note_voids_it() {
        let mut b = block("base", 0, 1_000.0, &VerdictConfig::default(), [10.0, 10.0]);
        let note =
            |id: &str, n: u32| format!("{id}: {n} of 2 timed request(s) left over 10 % of the prompt: {EVICTION_NOTE}");
        let evicted = |id: &str| note(id, 1);
        // Another shape's note, a note that only quotes this one, and a shape that records `prefix` void nothing.
        b.shapes[1].prefix = Some(PrefixCheck { timed: 8, ..Default::default() });
        let notes = [evicted("decode@c10"), format!("x: {}", evicted("decode@c1")), evicted("decode@c4")];
        read_legacy_misses(&mut b, &notes);
        assert!(b.shapes.iter().all(|m| m.void.is_none()), "{:?}", b.shapes);
        read_legacy_misses(&mut b, &[evicted("decode@c1")]);
        assert!(b.shapes[0].void.as_deref().is_some_and(|w| w.starts_with("prefix_miss")), "{:?}", b.shapes[0]);
        assert!(b.shapes[1].void.is_none());
        // Shape `agent` never reads shape `agent: deep`'s note, in either order of the block's shapes.
        for order in [["agent", "agent: deep"], ["agent: deep", "agent"]] {
            let mut b = block("base", 0, 1_000.0, &VerdictConfig::default(), [10.0, 10.0]);
            (b.shapes[0].shape.id, b.shapes[1].shape.id) = (order[0].into(), order[1].into());
            read_legacy_misses(&mut b, &[evicted("agent: deep")]);
            for m in &b.shapes {
                assert_eq!(m.void.is_some(), m.shape.id == "agent: deep", "{:?}", b.shapes);
            }
        }
        // Every request missing, and a garbled or empty count, void too: an old note is never read as clean.
        for n in [
            note("decode@c1", 2),
            format!("decode@c1: x of 2 timed request(s): {EVICTION_NOTE}"),
            format!("decode@c1: {EVICTION_NOTE}"),
        ] {
            let mut b = block("base", 0, 1_000.0, &VerdictConfig::default(), [10.0, 10.0]);
            read_legacy_misses(&mut b, &[n]);
            assert!(b.shapes[0].void.is_some() && b.shapes[0].prefix.is_none(), "{:?}", b.shapes[0]);
        }
    }

    /// Makes one arm's cell void for a shape (its summary and numbers stay, as `measure` writes them).
    fn void_cell(x: &mut [Input], arm: &str, k: usize, id: &str, why: &str) {
        let b = by_name(x, &format!("{arm}-{k}.json"));
        b.shapes.iter_mut().find(|m| m.shape.id == id).unwrap().void = Some(why.into());
    }

    #[test]
    fn a_void_cell_drops_its_pair_and_is_visible_everywhere() {
        let cfg = VerdictConfig::default();
        // One base cell void at block 1 of three: two live pairs, short of the first look, so MORE.
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        void_cell(&mut x, "base", 1, "decode@c1", "after a retry the better attempt still shows bunched_frames");
        let v = run(&x).unwrap();
        assert_eq!(v.outcome, Outcome::More, "{}", terminal(&v));
        let s = v.shapes.iter().find(|s| s.id == "decode@c1").unwrap();
        assert_eq!((s.d.len(), s.void.base.clone()), (2, vec![1]), "{s:?}");
        assert!(s.void.candidate.is_empty(), "{s:?}");
        let t = terminal(&v);
        assert!(t.contains("dropped: decode@c1 block 1 (base void)"), "{t}");
        assert!(to_markdown(&v).contains("- decode@c1 block 1 (base void)"), "{}", to_markdown(&v));
        let j = serde_json::to_value(&v).unwrap();
        let s = j["shapes"].as_array().unwrap().iter().find(|s| s["id"] == "decode@c1").unwrap();
        assert_eq!((&s["void"]["base"], &s["void"]["candidate"]), (&json!([1]), &json!([])), "{s}");
        // The look counts the remaining pairs, so the first-look message says two.
        assert!(
            v.reasons.iter().any(|r| r.starts_with("decode@c1: 2 pairs, the first look comes at 3")),
            "{:?}",
            v.reasons
        );
    }

    #[test]
    fn a_candidate_heavy_void_refuses_a_pass_and_equal_counts_do_not() {
        let cfg = VerdictConfig::default();
        let mut x = arms(&cfg, &steps(12, 1.0), &steps(12, 1.0));
        void_cell(&mut x, "candidate", 0, "decode@c1", "stall cost 4.20 % above the 1.00 % margin");
        let v = run(&x).unwrap();
        assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
        let s = v.shapes.iter().find(|s| s.id == "decode@c1").unwrap();
        assert_eq!(s.void.candidate, vec![0], "{s:?}");
        assert!(
            v.reasons.iter().any(|r| r.starts_with("decode@c1: the candidate voided 1 pair(s), the base 0")),
            "{:?}",
            v.reasons
        );
        // The same pair void in both arms: no candidate-heavy refusal; the comparison passes on the other looks.
        void_cell(&mut x, "base", 0, "decode@c1", "stall cost 4.20 % above the 1.00 % margin");
        let v = run(&x).unwrap();
        assert_eq!(v.outcome, Outcome::Pass, "{}", terminal(&v));
        assert!(terminal(&v).contains("dropped: decode@c1 block 0 (base, candidate void)"), "{}", terminal(&v));
    }

    #[test]
    fn dropping_pairs_never_turns_a_fail_into_a_pass() {
        let cfg = VerdictConfig::default();
        // Every candidate pair 3 % slower; a void on one of them leaves five, still a regression.
        let mut x = arms(&cfg, &steps(6, 1.0), &steps(6, 1.03));
        void_cell(&mut x, "candidate", 2, "decode@c1", "bunched_frames");
        let v = run(&x).unwrap();
        assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
        assert!(v.reasons.iter().any(|r| r.starts_with("decode@c1: regression")), "{:?}", v.reasons);
    }

    #[test]
    fn a_base_only_void_cannot_hide_the_candidates_regression() {
        let cfg = VerdictConfig::default();
        // Three flat pairs; the candidate's fourth is 30 % slower, and only the base's fourth cell is void.
        let mut x = arms(&cfg, &steps(4, 1.0), &steps(4, 1.0));
        candidate_steps(&mut x, "decode@c1", &[1.0, 1.0, 1.0, 1.30]);
        void_cell(&mut x, "base", 3, "decode@c1", "bunched_frames");
        let v = run(&x).unwrap();
        // The live three pairs are flat, but the dropped pair's numbers still refuse a PASS.
        assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
        assert!(terminal(&v).contains("dropped: decode@c1 block 3 (base void)"), "{}", terminal(&v));
        assert!(v.reasons.iter().any(|r| r.contains("dropped as void")), "{:?}", v.reasons);
    }

    #[test]
    fn an_equal_count_both_void_cannot_hide_the_candidates_stalls() {
        let cfg = VerdictConfig::default();
        // Four flat pairs; the candidate's first cell carries 20 stalls, and both arms' first cells are void, so the
        // counts tie. The dropped cell's stalls still refuse a PASS.
        let mut x = arms(&cfg, &steps(4, 1.0), &steps(4, 1.0));
        summary_mut(by_name(&mut x, "candidate-0.json"), "decode@c1").stalls = 20;
        void_cell(&mut x, "base", 0, "decode@c1", "bunched_frames");
        void_cell(&mut x, "candidate", 0, "decode@c1", "bunched_frames");
        let v = run(&x).unwrap();
        assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
        assert!(v.reasons.iter().any(|r| r.contains("stalled 20") && r.contains("dropped as void")), "{:?}", v.reasons);
    }

    #[test]
    fn a_void_cannot_hide_drift_its_arms_control_would_show() {
        let cfg = VerdictConfig::default();
        // Both arms run 30 % slower in their last three blocks; the pair ratios stay flat, but each arm's A/A drifts.
        // The live control reads the three flat live blocks and cannot run; the all-blocks shadow control can.
        let mut x = arms(&cfg, &steps(6, 1.0), &steps(6, 1.0));
        for arm in ["base", "candidate"] {
            arm_steps(&mut x, arm, "decode@c1", &[1.0, 1.0, 1.0, 1.30, 1.30, 1.30]);
        }
        for k in 3..6 {
            void_cell(&mut x, "base", k, "decode@c1", "bunched_frames");
            void_cell(&mut x, "candidate", k, "decode@c1", "bunched_frames");
        }
        let v = run(&x).unwrap();
        assert_eq!(v.outcome, Outcome::Void, "{}", terminal(&v));
        assert!(v.reasons.iter().any(|r| r.contains("A/A") && r.contains("drift")), "{:?}", v.reasons);
        assert!(terminal(&v).contains("dropped: decode@c1 block 3 (base, candidate void)"), "{}", terminal(&v));
    }

    #[test]
    fn a_void_frames_flag_does_not_switch_the_shadow_to_decode_rate() {
        // A kernel comparison; the candidate's dropped pair trades 30 % slower steps for 30 % more tokens per step,
        // net decode flat. The base cell that voids is also the one whose frames carry bunched_frames; that void flag
        // is not evidence, so the shadow must stay on step time and refuse the PASS.
        let mut x = arms(&VerdictConfig::default(), &steps(4, 1.0), &steps(4, 1.0));
        kernel_blocks(&mut x);
        set_image(&mut x, "candidate", "sha256:b");
        let s = summary_mut(by_name(&mut x, "candidate-3.json"), "decode@c1");
        (s.step_ms, s.step_ms_ex_stalls) = (s.step_ms * 1.30, s.step_ms_ex_stalls * 1.30);
        s.tokens_per_step *= 1.30;
        by_name(&mut x, "base-3.json").shapes[0].flags = vec!["bunched_frames".into()];
        void_cell(&mut x, "base", 3, "decode@c1", "bunched_frames");
        let opts = Options {
            fidelity: Some(kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"))),
            ..Default::default()
        };
        let v = verdict(&x, &opts).unwrap();
        assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
        assert!(v.reasons.iter().any(|r| r.contains("dropped as void")), "{:?}", v.reasons);
    }

    #[test]
    fn a_void_reduced_control_is_warned_on_a_pass() {
        let cfg = VerdictConfig::default();
        // Six blocks per arm; two of the base's are void for one shape, leaving four and halves of two, below the
        // three a same-arm control needs.
        let mut x = arms(&cfg, &steps(6, 1.0), &steps(6, 1.0));
        void_cell(&mut x, "base", 0, "decode@c1", "bunched_frames");
        void_cell(&mut x, "base", 1, "decode@c1", "bunched_frames");
        let v = run(&x).unwrap();
        assert_eq!(v.outcome, Outcome::Pass, "{}", terminal(&v));
        let w = v
            .warnings
            .iter()
            .find(|w| w.starts_with("no same-arm control"))
            .unwrap_or_else(|| panic!("{:?}", v.warnings));
        assert!(w.contains("base 4 non-void blocks (decode@c1)"), "{w}");
    }

    #[test]
    fn an_all_void_candidate_fails_at_the_cap_instead_of_asking_forever() {
        let cfg = VerdictConfig::default();
        // Every candidate cell for one shape is void; at the physical cap there is no pair left to ask for.
        let mut x = arms(&cfg, &steps(12, 1.0), &steps(12, 1.0));
        for k in 0..12 {
            void_cell(&mut x, "candidate", k, "decode@c1", "bunched_frames");
        }
        let v = run(&x).unwrap();
        assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
        assert!(
            v.reasons.iter().any(|r| r.contains("measured") && r.contains("dropped") && r.contains("first look")),
            "{:?}",
            v.reasons
        );
        // The cap FAIL carries its own next step; a second `pairs:` note would contradict it (the legend also says
        // "all pairs:", so look at line starts).
        assert!(!terminal(&v).lines().any(|l| l.starts_with("pairs:")), "{}", terminal(&v));
    }

    /// Sets one arm's image digest on every block (the same-boot `one_image` check only refuses two known, differing
    /// digests).
    fn set_image(x: &mut [Input], arm: &str, digest: &str) {
        for i in x.iter_mut().filter(|i| i.block.arm == arm) {
            i.block.key.image_digest = Some(digest.into());
        }
    }

    /// A judged KL comparison of two identical records: one position at KL 0 and top-1 agreement 1, then override the
    /// status and the candidate image the report names as the case needs.
    fn kl_evidence(
        status: crate::schema::Status,
        thresholds: crate::kl::Thresholds,
        report_image: Option<&str>,
    ) -> FidelityEvidence {
        use crate::kl::{Alt, Item, PROMPT_LOGPROBS, Position, Record, SCHEMA, compare};
        let rec = |image: Option<&str>| Record {
            schema: SCHEMA.into(),
            image_digest: image.map(str::to_string),
            method: PROMPT_LOGPROBS.into(),
            corpus_sha256: "sha256:00".into(),
            top_logprobs: 5,
            items: vec![Item {
                id: "a".into(),
                category: "code".into(),
                positions: vec![Position {
                    id: Some(1),
                    text: Some("x".into()),
                    logprob: Some(-0.1),
                    top: vec![Alt { id: Some(1), text: Some("x".into()), logprob: 0.0 }],
                }],
            }],
            ..Default::default()
        };
        let mut c = compare(&rec(None), &rec(report_image), thresholds).unwrap();
        c.status = status;
        FidelityEvidence { path: "kl.json".into(), comparison: c }
    }

    fn kernel_blocks(x: &mut [Input]) {
        for i in x {
            i.block.class = ChangeClass::Kernel;
        }
    }

    fn judged() -> crate::kl::Thresholds {
        crate::kl::Thresholds { max_kl: Some(0.05), min_top1: Some(0.90) }
    }

    #[test]
    fn class_kernel_decides_on_step_time_and_reports_acceptance_apart() {
        // Flat steps; tokens per step swing ±15 % between the arms, as a forking kernel or a draft change can move it.
        let mut x = arms(&guard_rule(), &steps(3, 1.0), &steps(3, 1.0));
        kernel_blocks(&mut x);
        candidate_acceptance(&mut x, "decode@c4", &[1.10, 0.85, 1.05]);
        set_image(&mut x, "candidate", "sha256:b");
        let opts = Options {
            fidelity: Some(kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"))),
            ..Default::default()
        };
        let v = verdict(&x, &opts).unwrap();
        assert_eq!((v.class, v.outcome, v.speed), (ChangeClass::Kernel, Outcome::Pass, Some(Outcome::Pass)));
        let s = &v.shapes[1];
        assert_eq!(s.statistic, Statistic::StepMsExStalls);
        // Reported, never a blocker: the look is undecided and the outcome is still PASS.
        assert_eq!(s.acceptance.unwrap().decision, Decision::Undecided);
        assert!(s.decode_rate.is_some());
        assert!(v.notes.iter().all(|n| !n.contains("acceptance unresolved")), "{:?}", v.notes);
        let t = terminal(&v);
        assert!(t.contains("speed: PASS") && t.contains("fidelity: kl.json: PASS"), "{t}");
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!((j["speed"].as_str(), j["fidelity"]["path"].as_str()), (Some("pass"), Some("kl.json")));
    }

    #[test]
    fn a_raw_tier_fidelity_line_reads_lab_only() {
        let mut x = arms(&guard_rule(), &steps(3, 1.0), &steps(3, 1.0));
        kernel_blocks(&mut x);
        set_image(&mut x, "candidate", "sha256:b");
        let mut ev = kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"));
        ev.comparison.text_tier = Some(crate::session::Tier::Raw);
        let v = verdict(&x, &Options { fidelity: Some(ev), ..Default::default() }).unwrap();
        for text in [to_markdown(&v), terminal(&v)] {
            assert!(text.contains("candidate image sha256:b; raw tier, lab-only"), "{text}");
        }
    }

    #[test]
    fn class_kernel_decode_rate_still_refuses_a_pass() {
        // Steps 2.5 % slower (flat at the 4 % guard margin), 2.5 % fewer tokens per step: decode rate 5 % down.
        let mut x = arms(&guard_rule(), &steps(3, 1.0), &steps(3, 1.025));
        kernel_blocks(&mut x);
        candidate_acceptance(&mut x, "decode@c4", &[0.975, 0.9752, 0.9748]);
        set_image(&mut x, "candidate", "sha256:b");
        let opts = Options {
            fidelity: Some(kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"))),
            ..Default::default()
        };
        let v = verdict(&x, &opts).unwrap();
        assert_eq!(v.outcome, Outcome::Fail, "{}", terminal(&v));
        assert!(v.reasons.iter().any(|r| r.starts_with("decode@c4: decode rate")), "{:?}", v.reasons);
        assert!(v.reasons.iter().all(|r| !r.contains("tokens per step fell")), "{:?}", v.reasons);
    }

    #[test]
    fn a_kernel_pass_needs_a_judged_report_bound_to_the_candidate_image() {
        let cfg = guard_rule();
        let three = || {
            let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
            kernel_blocks(&mut x);
            set_image(&mut x, "candidate", "sha256:b");
            x
        };
        let gate = |x: &[Input], ev: Option<FidelityEvidence>| -> Verdict {
            verdict(x, &Options { fidelity: ev, ..Default::default() }).unwrap()
        };
        // A judged, passing report of the candidate's image: PASS, with speed apart.
        let good = gate(&three(), Some(kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"))));
        assert_eq!((good.outcome, good.speed), (Outcome::Pass, Some(Outcome::Pass)), "{}", terminal(&good));
        // Missing, unjudged, another image, no digest on either side, a failing status, a declaration whose numbers
        // breach its thresholds, and invalid thresholds: FAIL, speed still PASS.
        let cases: [(&str, Option<FidelityEvidence>); 10] = [
            ("needs a judged KL report", None),
            (
                "measured without thresholds",
                Some(kl_evidence(crate::schema::Status::Pass, Default::default(), Some("sha256:b"))),
            ),
            (
                "scored image sha256:c, but a paired candidate block ran sha256:b",
                Some(kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:c"))),
            ),
            ("names no candidate image digest", Some(kl_evidence(crate::schema::Status::Pass, judged(), None))),
            ("is FAIL under its thresholds", {
                let mut ev = kl_evidence(crate::schema::Status::Fail, judged(), Some("sha256:b"));
                ev.comparison.breaches = vec!["mean KL 0.2 nats above --max-kl 0.05".into()];
                Some(ev)
            }),
            ("mean KL 1.0000 nats above --max-kl 0.05", {
                let mut ev = kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"));
                ev.comparison.mean_kl = 1.0;
                ev.comparison.breaches.clear();
                Some(ev)
            }),
            ("at least 0", {
                let mut ev = kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"));
                ev.comparison.thresholds = crate::kl::Thresholds { max_kl: Some(-1.0), min_top1: None };
                Some(ev)
            }),
            ("outside their ranges", {
                let mut ev = kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"));
                ev.comparison.mean_kl = f64::NAN;
                Some(ev)
            }),
            ("covers 0 positions", {
                let mut ev = kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"));
                ev.comparison.positions = 0;
                Some(ev)
            }),
            ("2 uncovered", {
                let mut ev = kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"));
                ev.comparison.uncovered = 2;
                Some(ev)
            }),
        ];
        for (needle, ev) in cases {
            let v = gate(&three(), ev);
            assert_eq!((v.outcome, v.speed), (Outcome::Fail, Some(Outcome::Pass)), "{needle}: {}", terminal(&v));
            assert!(v.reasons.iter().any(|r| r.contains(needle)), "{needle}: {:?}", v.reasons);
        }
        // A candidate arm with no image digest cannot bind the report either.
        let mut x = three();
        for i in x.iter_mut().filter(|i| i.block.arm == "candidate") {
            i.block.key.image_digest = None;
        }
        let v = gate(&x, Some(kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"))));
        assert_eq!(v.outcome, Outcome::Fail);
        assert!(v.reasons.iter().any(|r| r.contains("name no image digest")), "{:?}", v.reasons);
        // One paired candidate block without a digest cannot bind it either, even though the other blocks name it.
        let mut x = three();
        by_name(&mut x, "candidate-1.json").key.image_digest = None;
        let v = gate(&x, Some(kl_evidence(crate::schema::Status::Pass, judged(), Some("sha256:b"))));
        assert_eq!((v.outcome, v.speed), (Outcome::Fail, Some(Outcome::Pass)), "{}", terminal(&v));
        assert!(
            v.reasons.iter().any(|r| r.contains("paired candidate block") && r.contains("no image digest")),
            "{:?}",
            v.reasons
        );
        // A speed MORE is never rewritten by a missing report: the loop still has a next pair.
        let mut x = arms(&cfg, &steps(2, 1.0), &steps(2, 1.0));
        kernel_blocks(&mut x);
        let v = verdict(&x, &Options::default()).unwrap();
        assert_eq!((v.outcome, v.speed), (Outcome::More, Some(Outcome::More)), "{}", terminal(&v));
        assert!(v.next.is_some());
        // For another class the report is shown and never changes the outcome.
        let x = arms(&VerdictConfig::default(), &steps(3, 1.0), &steps(3, 1.0));
        let opts = Options {
            fidelity: Some(kl_evidence(crate::schema::Status::Fail, Default::default(), None)),
            ..Default::default()
        };
        let v = verdict(&x, &opts).unwrap();
        assert_eq!((v.class, v.outcome, v.speed), (ChangeClass::Identical, Outcome::Pass, None));
        assert!(v.fidelity.is_some() && terminal(&v).contains("fidelity: kl.json: FAIL"), "{}", terminal(&v));
    }

    #[test]
    fn the_verdict_prints_and_serializes() {
        let cfg = VerdictConfig::default();
        let v = run(&arms(&cfg, &steps(3, 1.0), &steps(3, 1.03))).unwrap();
        let t = terminal(&v);
        assert!(t.starts_with("verdict: base (3 blocks) against candidate (3 blocks), seed s, class identical"), "{t}");
        assert!(t.contains("\ndecode@c4 ") && t.contains("regression") && t.contains("outcome: FAIL"), "{t}");
        let md = to_markdown(&v);
        assert!(md.starts_with("# Verdict: FAIL") && md.contains("| decode@c1 | regression |"), "{md}");
        let j = serde_json::to_value(&v).unwrap();
        assert_eq!((j["outcome"].as_str(), j["design"].as_str()), (Some("fail"), Some("same_boot")));
        assert_eq!(j["shapes"][0]["decision"]["decision"], "regression");
    }

    #[test]
    fn bound_boot_floor_calibration_is_enforced_across_boots() {
        let base_digest = "sha256:1111111111111111111111111111111111111111111111111111111111111111";
        let cand_digest = "sha256:2222222222222222222222222222222222222222222222222222222222222222";
        // Build a baseline template to read its shapes and exact shapes_sha256 / shape_sha256.
        let sample = arms(&VerdictConfig::default(), &steps(3, 1.0), &steps(3, 1.0));
        let shapes_cfg: Vec<&crate::schema::ShapeConfig> = sample[0].block.shapes.iter().map(|m| &m.shape).collect();
        let skip_steps = sample[0].block.skip_steps;
        let shapes_sha =
            sha256_json(&json!({"shapes": shapes_cfg, "skip_steps": skip_steps, "continuous_usage": true}));
        let model = sample[0].block.key.model.clone();
        let make_cal = |shape: &crate::schema::ShapeConfig, stat: Statistic, class: ChangeClass, digest: &str| {
            crate::schema::FloorCalibration {
                statistic: stat,
                class,
                shape_sha256: sha256_json(&json!({"shape": shape, "skip_steps": skip_steps, "continuous_usage": true})),
                model: model.clone(),
                image_digest: digest.into(),
                tool_build: "prev-build".into(),
                seed: "calib".into(),
                blocks: 3,
                blocks_sha256: "sha256:calib".into(),
            }
        };
        let make_blocks = |cfg: &VerdictConfig, base_img: Option<&str>| {
            let mut x = arms(cfg, &steps(3, 1.0), &steps(3, 1.0));
            for i in &mut x {
                i.block.key.shapes_sha256 = shapes_sha.clone();
                if i.block.arm == "base" {
                    i.block.key.image_digest = base_img.map(str::to_string);
                } else {
                    i.block.boot.as_mut().unwrap().id = "boot-2".into();
                    i.block.key.image_digest = Some(cand_digest.into());
                }
            }
            x
        };
        let mut cfg = VerdictConfig::default();
        for s in &shapes_cfg {
            cfg.boot_floors.insert(
                s.id.clone(),
                crate::schema::BootFloor {
                    sd: 0.0005,
                    boots: 30,
                    calibration: Some(make_cal(s, Statistic::StepMsExStalls, ChangeClass::Identical, base_digest)),
                },
            );
        }
        // Matching binding passes across boots.
        let v = run(&make_blocks(&cfg, Some(base_digest))).unwrap();
        assert_eq!((v.design, v.outcome), (Design::OneBootPerArm, Outcome::Pass), "{}", terminal(&v));

        // Each binding key mismatch voids the verdict, naming the mismatched key.
        let assert_void = |v: Verdict, key: &str| {
            assert_eq!(v.outcome, Outcome::Void, "{key}: {}", terminal(&v));
            assert!(v.reasons.iter().any(|r| r.contains(key)), "{key}: {:?}", v.reasons);
        };
        let mut bad_stat = cfg.clone();
        bad_stat.boot_floors.get_mut("decode@c1").unwrap().calibration.as_mut().unwrap().statistic =
            Statistic::DecodeTokS;
        assert_void(run(&make_blocks(&bad_stat, Some(base_digest))).unwrap(), "statistic");

        let mut bad_class = cfg.clone();
        bad_class.boot_floors.get_mut("decode@c1").unwrap().calibration.as_mut().unwrap().class = ChangeClass::Numerics;
        assert_void(run(&make_blocks(&bad_class, Some(base_digest))).unwrap(), "class");

        let mut bad_shape = cfg.clone();
        bad_shape.boot_floors.get_mut("decode@c1").unwrap().calibration.as_mut().unwrap().shape_sha256 =
            "sha256:wrong".into();
        assert_void(run(&make_blocks(&bad_shape, Some(base_digest))).unwrap(), "shape_sha256");

        let mut bad_model = cfg.clone();
        bad_model.boot_floors.get_mut("decode@c1").unwrap().calibration.as_mut().unwrap().model = "other-model".into();
        assert_void(run(&make_blocks(&bad_model, Some(base_digest))).unwrap(), "model");

        assert_void(run(&make_blocks(&cfg, Some(cand_digest))).unwrap(), "image_digest");
        assert_void(run(&make_blocks(&cfg, None)).unwrap(), "image_digest");

        // Same-boot runs do not use boot floors, so a mismatched cross-boot floor does not block them.
        let mut same_boot = arms(&bad_stat, &steps(3, 1.0), &steps(3, 1.0));
        for i in &mut same_boot {
            i.block.key.shapes_sha256 = shapes_sha.clone();
        }
        assert_eq!(run(&same_boot).unwrap().outcome, Outcome::Pass);
    }

    #[test]
    fn auto_step_falls_back_on_flagged_frames_engine_step_refuses_multishape_and_markdown_aligns() {
        let cfg = VerdictConfig::default();
        let mut x = arms(&cfg, &steps(3, 1.0), &steps(3, 1.0));
        stamp_step_telemetry(&mut x);
        // Flagged frames on decode@c1 must fall back to DecodeTokS even under auto_step.
        by_name(&mut x, "candidate-0.json").shapes[0].flags = vec!["merged_outputs".into()];
        let v = run(&x).unwrap();
        assert!(v.auto_step);
        assert_eq!(v.shapes[0].statistic, Statistic::DecodeTokS);
        assert_eq!(v.shapes[1].statistic, Statistic::StepMsExStalls);

        // Multi-shape blocks cannot use block-wide --metric engine-step-ms.
        let err =
            verdict(&x, &Options { metric: Some(MetricOverride::EngineStepMs), ..Default::default() }).unwrap_err();
        assert!(err.contains("block-wide telemetry.step_ms"), "{err}");

        // Markdown table header and separator row have the same column count (13).
        let md = to_markdown(&v);
        let mut table_lines = md.lines().filter(|l| l.starts_with('|'));
        let header_cols = table_lines.next().unwrap().matches('|').count();
        let sep_cols = table_lines.next().unwrap().matches('|').count();
        assert_eq!(header_cols, sep_cols, "{md}");

        // Symmetric A/A drift catches a -3.5 % thermal slowdown even in 4 % guard mode.
        let guard_cfg = VerdictConfig { guard: true, margin: GUARD_MARGIN, ..VerdictConfig::default() };
        let mut slow_base = steps(3, 1.0);
        slow_base.extend(steps(3, 1.036));
        let v = run(&arms(&guard_cfg, &slow_base, &steps(6, 1.0))).unwrap();
        assert_eq!(v.outcome, Outcome::Void, "{}", terminal(&v));
        assert!(v.reasons.iter().any(|r| r.contains("base A/A")), "{:?}", v.reasons);
    }
}
