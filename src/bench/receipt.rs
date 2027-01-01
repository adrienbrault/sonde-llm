//! `receipt.json`: everything a published recipe claims, from one run against one image digest. Rendered charts,
//! cards and tables are pure functions of receipts, so no number is ever typed by hand.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::schema::{Counts, GateReport, Status};

pub const RECEIPT_SCHEMA: &str = "sonde-llm/receipt/v1";
/// Pre-rename schema accepted when reading historical receipts (`diff`, `history`, `render`).
pub const LEGACY_RECEIPT_SCHEMA: &str = "serve-kit/receipt/v1";

pub fn is_receipt_schema(s: &str) -> bool {
    s == RECEIPT_SCHEMA || s == LEGACY_RECEIPT_SCHEMA
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Receipt {
    pub schema: String,
    /// `sonde-llm <version>`.
    pub tool: String,
    /// The exact build that wrote it ([`crate::schema::TOOL_BUILD`]): `tool` alone names two builds of one version
    /// alike. Absent in receipts written before it was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_build: Option<String>,
    /// RFC 3339, UTC.
    pub created_utc: String,
    pub recipe: Recipe,
    pub hardware: Hardware,
    /// `qualify` (full counts, publishable), `sweep` (a concurrency curve) or `measure` (one block of a comparison).
    /// Receipts written before screen mode was removed may say `screen` (reduced counts); they stay readable.
    pub mode: String,
    /// Gate reports run against the same digest (check, cliff, gate), summarised.
    #[serde(default)]
    pub gates: Vec<GateSummary>,
    pub cells: Vec<Cell>,
    #[serde(default)]
    pub determinism: Option<Determinism>,
    /// What the run skipped or could not measure (a cell left out, requests that failed and why).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// The concurrency curve of a `sweep` run (which has no cells).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sweep: Option<Sweep>,
    /// One block of a `measure` run (which has no cells).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measure: Option<Block>,
    /// One `bench --kl-report` from before reports were named: still read (as [`crate::kl::DEFAULT_KL_NAME`]),
    /// never written; see [`Receipt::named_kl`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kl: Option<crate::kl::KlSummary>,
    /// `bench --kl-report [NAME=]PATH`: the served model's teacher-forced divergence from each named reference, beside
    /// its speed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kl_reports: Vec<crate::kl::NamedKl>,
    /// `bench --kv-pool` / `--boot-audit`: served GPU KV pool size in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_pool_tokens: Option<u64>,
    /// Multi-screenshot cold + warm ingestion latency measured during `bench` when the profile expects vision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<VisionBench>,
    /// What the run asked the server to do; absent in receipts written before it was recorded (workload unknown).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workload: Option<Workload>,
    /// The prompt set the run measured: named, digested and counted outside `workload`, so a set that changes under one
    /// name is visible without moving the workload hash. Absent in receipts written before it was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_set: Option<PromptSet>,
    /// Opt-in diverse real-world single-stream workloads (`bench --workloads` / `bench.workloads`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub workloads: Vec<WorkloadResult>,
    /// Optional speculative-decoding & optimization stats parsed from a server log (`bench --server-log` /
    /// `--boot-audit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculative: Option<SpeculativeStats>,
}

/// Measured throughput and outcome of one diverse single-stream workload (`bench --workloads`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkloadResult {
    pub id: String,
    pub kind: String,
    pub temperature: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    pub max_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gen_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_s: Option<f64>,
    pub wall_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_tok_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish: Option<String>,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub tool_calls: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

/// Speculative-decoding cycle statistics parsed from engine logs (e.g. oMLX Lightning MTP).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeStats {
    pub requests: usize,
    pub total_tokens: u64,
    pub total_cycles: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_tok_per_cycle: Option<f64>,
    #[serde(default)]
    pub accepted_drafts: u64,
    #[serde(default)]
    pub proposed_drafts: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accept_rate_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backbone_ms_per_cycle: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_ms_per_cycle: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_ms_per_cycle: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_ms_per_cycle: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub optimizations: Vec<String>,
}

/// Memory-bandwidth roofline derivation for single-stream decode.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RooflineSummary {
    pub c1_decode_tok_s: f64,
    pub dram_bandwidth_gbs: f64,
    pub active_bytes_gb: f64,
    pub effective_bw_gbs: f64,
    /// Theoretical single-token/step decode ceiling (`dram_bandwidth_gbs / active_bytes_gb`).
    pub single_tok_ceiling_tok_s: f64,
    /// `effective_bw_gbs / dram_bandwidth_gbs * 100` (exceeds 100 % when speculative decoding amortizes weight reads).
    pub roofline_pct: f64,
}

/// A run's workload ([`super::fingerprint`]): named components, and the sha256 of their canonical JSON. Two receipts
/// with one hash asked the server for the same work; [`Workload::differences`] names what moved between two.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Workload {
    /// `sha256:<hex>` of `components` with every object's keys sorted.
    pub sha256: String,
    pub components: Map<String, Value>,
}

impl Workload {
    pub fn new(components: Map<String, Value>) -> Self {
        Workload { sha256: super::measure::sha256_json(&components), components }
    }

    /// The hash's first eight hex digits.
    pub fn short(&self) -> &str {
        let hex = self.sha256.strip_prefix("sha256:").unwrap_or(&self.sha256);
        hex.get(..8).unwrap_or(hex)
    }

    /// Dotted paths of the components that differ, sorted: objects are compared key by key, anything else whole.
    pub fn differences(&self, other: &Workload) -> Vec<String> {
        fn walk(path: &str, a: Option<&Value>, b: Option<&Value>, out: &mut Vec<String>) {
            match (a, b) {
                (Some(Value::Object(x)), Some(Value::Object(y))) => walk_maps(path, x, y, out),
                (x, y) if x != y => out.push(path.to_string()),
                _ => {}
            }
        }
        fn walk_maps(path: &str, x: &Map<String, Value>, y: &Map<String, Value>, out: &mut Vec<String>) {
            let keys: std::collections::BTreeSet<&String> = x.keys().chain(y.keys()).collect();
            for k in keys {
                let p = if path.is_empty() { k.clone() } else { format!("{path}.{k}") };
                walk(&p, x.get(k), y.get(k), out);
            }
        }
        let mut out = Vec::new();
        walk_maps("", &self.components, &other.components, &mut out);
        out
    }

    /// The component at a dotted path from [`Workload::differences`].
    pub fn get(&self, path: &str) -> Option<&Value> {
        let mut parts = path.split('.');
        let first = self.components.get(parts.next()?)?;
        parts.try_fold(first, |v, k| v.get(k))
    }
}

/// A run's prompt set, as data: the id it is named by, the sha256 of the kept prompts as every mode consumes them
/// (category-grouped, dataset order within one), and their count. Equal digests promise the same prompts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptSet {
    pub id: String,
    /// `sha256:<hex>`, the same digest as `workload.components.prompts.sha256` for the same kept set.
    pub sha256: String,
    pub count: usize,
}

/// Multi-screenshot cold and warm (repeat) ingestion throughput recorded on vision recipes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionBench {
    pub images: u32,
    pub width: u32,
    pub height: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    pub cold_ttft_s: f64,
    pub cold_wall_s: f64,
    pub warm_ttft_s: f64,
    pub warm_wall_s: f64,
    pub cold_ms_per_image: f64,
    pub warm_ms_per_image: f64,
}

/// One `sonde-llm measure` block: every shape of `bench.shapes` measured once, on prompts that (seed, block, shape,
/// pass, stream) fix. Blocks of two arms with the same seed and index sent byte-identical prompts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Block {
    pub seed: String,
    pub block: u32,
    /// The arm's label (e.g. `base`, `candidate`).
    pub arm: String,
    /// The run the block belongs to (`measure --run`, default the run directory's name): blocks of one comparison share
    /// it, and `verdict` refuses two runs. Absent in blocks measured before it was recorded, or with `--receipt-out`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<String>,
    pub class: ChangeClass,
    pub key: Comparability,
    /// The profile's `bench.verdict` the block was measured under (its hash is `key.verdict_sha256`), so `verdict`
    /// reads the rule from the blocks themselves. Absent in blocks measured before it was copied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<crate::schema::VerdictConfig>,
    /// Which boot served the block; absent when neither given nor exported, so no design is assumed from it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boot: Option<Boot>,
    /// True when this block was captured as part of an interleaved in-boot A/B run against one running server.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub inboot: bool,
    /// Delta Prometheus telemetry scraped before and after the block (`measure --telemetry` / `--metrics-url`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry: Option<BlockTelemetry>,
    /// Seconds since the Unix epoch.
    pub started_unix_s: f64,
    pub ended_unix_s: f64,
    pub skip_steps: usize,
    /// GPU state read once before and once after the block, never during a pass; empty without
    /// `telemetry.nvidia_smi`.
    #[serde(default)]
    pub gpu_before: Vec<GpuState>,
    #[serde(default)]
    pub gpu_after: Vec<GpuState>,
    pub shapes: Vec<MeasuredShape>,
}

/// Prometheus `/metrics` delta telemetry scraped just before and just after a `measure` block.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BlockTelemetry {
    /// The Prometheus metrics URL scraped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics_url: Option<String>,
    /// Mean engine step time (ms) from before/after duration counter deltas.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_ms: Option<f64>,
    /// The Prometheus metric family that supplied `step_ms`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_metric: Option<String>,
    /// Observation count delta behind `step_ms`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_count: Option<f64>,
    /// Speculative decoding accepted tokens per draft step from before/after counter deltas.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accepted_per_step: Option<f64>,
    /// KV-cache usage fraction (0..=1, max of before/after scrapes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_cache_usage: Option<f64>,
    /// Preemption counter delta over the block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preemptions: Option<f64>,
}

impl Block {
    pub fn shape(&self, id: &str) -> Option<&MeasuredShape> {
        self.shapes.iter().find(|s| s.shape.id == id)
    }
}

/// What a change may move, named before the data: `identical` reuses one prompt set across a block's passes (output
/// bitwise unchanged, so speed is step time); `numerics` draws new prompts per pass (acceptance may move); `kernel`
/// keeps one prompt set (a kernel or graph change) but decides on step time with acceptance reported apart and a
/// judged KL report gating a PASS.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChangeClass {
    #[default]
    Identical,
    Numerics,
    Kernel,
}

impl ChangeClass {
    pub fn as_str(self) -> &'static str {
        match self {
            ChangeClass::Identical => "identical",
            ChangeClass::Numerics => "numerics",
            ChangeClass::Kernel => "kernel",
        }
    }
}

impl std::str::FromStr for ChangeClass {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "identical" => Ok(ChangeClass::Identical),
            "numerics" => Ok(ChangeClass::Numerics),
            "kernel" => Ok(ChangeClass::Kernel),
            other => Err(format!("change class {other:?} is none of identical, numerics or kernel")),
        }
    }
}

/// A boot's identity and where it came from: `argument` (`--boot-id`) or `process_start_time_seconds` (the server's
/// own exposition).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Boot {
    pub id: String,
    pub source: String,
}

/// What two blocks must share to be compared, recorded field by field so a verdict can name the difference: arms
/// may differ by design in model or image, never in the shapes, the rule or the power limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Comparability {
    pub model: String,
    #[serde(default)]
    pub image_digest: Option<String>,
    /// Every GPU's power limit before the block, by index; empty without `telemetry.nvidia_smi`.
    #[serde(default)]
    pub power_limits_w: Vec<Option<f64>>,
    /// sha256 of the canonical shape definitions with `skip_steps` and `continuous_usage`.
    pub shapes_sha256: String,
    /// sha256 of the canonical request extras every shape shares (cliff and bench extras, `length_field`).
    pub request_sha256: String,
    /// sha256 of the canonical `bench.verdict` section.
    pub verdict_sha256: String,
}

/// One GPU as nvidia-smi reports it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuState {
    pub index: u32,
    #[serde(default)]
    pub power_limit_w: Option<f64>,
    #[serde(default)]
    pub power_draw_w: Option<f64>,
    #[serde(default)]
    pub temperature_c: Option<f64>,
    #[serde(default)]
    pub sm_clock_mhz: Option<f64>,
    #[serde(default)]
    pub mem_clock_mhz: Option<f64>,
    /// The active clock throttle reasons bitmask as reported (e.g. `0x0000000000000004`).
    #[serde(default)]
    pub throttle_reasons: Option<String>,
    /// From a second nvidia-smi query, so a field it rejects costs only these four; absent in older blocks. The
    /// current link generation and width may drop while the GPU idles, so only the after sample's width is compared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driver: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pstate: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pcie_gen: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pcie_width: Option<u32>,
}

/// Over 5 % of a pass's window frames had no step of their own on the step clock (more frames than the time since a
/// stream's previous one holds steps): frames arrived in bunches the clock cannot tell from steps.
pub const FLAG_BUNCHED: &str = "bunched_frames";
/// The engine counted more outputs than the client's step clock holds steps: the server merged steps into frames for
/// every stream (or, at one stream, held text back on more than 1 % of its steps).
pub const FLAG_MERGED: &str = "merged_outputs";
/// The engine's generated-token counter disagreed with the summed usage (other traffic, or another server behind the
/// metrics URL): the output check could not be trusted.
pub const FLAG_COUNTERS: &str = "counter_mismatch";
/// Over 1 % of the step gaps of streams alone on their step clock (one stream, or interleaved batches) nearest twice
/// the median, pooled over the shape's passes: skipped frames or steps twice as slow, which such a stream cannot tell
/// apart.
pub const FLAG_SKIPPED: &str = "skipped_frames";
/// A concurrent shape's steady decode overlap was shorter than `--min-overlap-s`. A measurement warning, not a frames
/// flag: `verdict` does not switch the statistic on it.
pub const FLAG_SHORT_OVERLAP: &str = "short_overlap";

/// One shape's passes in a block. A frames flag ([`FLAG_BUNCHED`], [`FLAG_MERGED`], [`FLAG_COUNTERS`],
/// [`FLAG_SKIPPED`]) means frames may not be steps: such a shape is decided on decode rate, never on step time.
/// [`FLAG_SHORT_OVERLAP`] is recorded beside them and is not a frames flag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeasuredShape {
    pub shape: crate::schema::ShapeConfig,
    /// Filler words or code lines that sized the context on this server.
    pub context_units: usize,
    /// Prompt tokens per timed request (usage), median.
    #[serde(default)]
    pub prompt_tokens_p50: Option<f64>,
    /// sha256 over the timed passes' messages in (pass, stream) order: equal in two blocks exactly when they sent the
    /// same prompts.
    pub prompts_sha256: String,
    /// Timed passes in order; the last one names why the shape stopped, if it did.
    pub passes: Vec<PassRecord>,
    /// Absent when any pass (or the warm-up) could not be measured: then `unmeasured` says why.
    #[serde(default)]
    pub summary: Option<ShapeSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unmeasured: Option<String>,
    /// [`FLAG_BUNCHED`], [`FLAG_MERGED`], [`FLAG_COUNTERS`], [`FLAG_SKIPPED`], [`FLAG_SHORT_OVERLAP`].
    #[serde(default)]
    pub flags: Vec<String>,
    /// Engine counters against client frames over the timed passes; absent when the server exports none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counters: Option<CounterCheck>,
    /// The timed passes ran once more because the first attempt carried a partial prefix miss, bunched frames or a
    /// stall cost past the margin; the better attempt's numbers are kept. Absent in blocks measured before it was
    /// recorded.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub retried: bool,
    /// The kept numbers came from an attempt still over the threshold (or a retry that could not be measured): the
    /// shape's pairs are dropped. Absent when the shape is usable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub void: Option<String>,
    /// Why `void`, as an enum. Absent in blocks measured before it was recorded, which read as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub void_kind: Option<VoidKind>,
    /// The kept attempt's timed requests against the prefix they were prefilled with. Absent in blocks measured before
    /// it was recorded: `verdict` then reads the eviction note `measure` wrote for the shape.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix: Option<PrefixCheck>,
    /// For `kind: warm_append_contention`: warm-append TTFT, background decode pace across all observed reps (median),
    /// and first-token top-k logprob KL correctness check.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contention: Option<ContentionSummary>,
    /// White-box GPU profile summary attached by `--profile-hook` (`$SONDE_OUT_DIR/profile-summary.json`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<ProfileSummary>,
}

/// One GPU kernel's aggregated duration in a profile summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KernelStat {
    pub name: String,
    pub bucket: String,
    pub count: u64,
    pub total_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_step_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub share_pct: Option<f64>,
}

/// White-box GPU profile summary attached to a measured shape (written by `--profile-hook` at
/// `$SONDE_OUT_DIR/profile-summary.json`, or produced by `sonde-llm profile reduce --json-out`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProfileSummary {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub buckets: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_kernels: Vec<KernelStat>,
}

/// Summary of a `warm_append_contention` shape across all observed warm-append injections.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContentionSummary {
    /// Total warm-append injections observed across all passes (every observed rep counted).
    pub reps: usize,
    /// Median warm-append TTFT (s) across all observed reps.
    pub append_ttft_s_p50: f64,
    /// Median background decode pace (`tok/s` or `steps/s`) during the append windows across all observed reps.
    pub bg_decode_pace_p50: f64,
    /// Median ratio of background decode pace during append vs pre-append baseline across all observed reps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bg_pace_ratio_p50: Option<f64>,
    /// Unit of `bg_decode_pace_p50`: `"tok/s"` or `"steps/s"`.
    pub bg_pace_unit: String,
    /// Maximum forward KL (nats) at the injected append's first token against the idle reference across all reps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_kl: Option<f64>,
    /// Mean forward KL (nats) at the injected append's first token across all reps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_kl: Option<f64>,
    /// KL tolerance threshold used (nats).
    pub max_kl_limit: f64,
    /// Number of reps whose first-token top-k logprobs were compared.
    pub kl_checked: usize,
    /// True when every checked rep stayed within `max_kl_limit`.
    pub kl_ok: bool,
}

/// Why a shape is void: timed passes that stopped after at least one completed (`partial`, its summary over those), the
/// kept attempt's first disturbance after the retry, a retry in another prefix regime, or one that was not measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoidKind {
    Partial,
    PrefixMiss,
    BunchedFrames,
    StallCost,
    PrefixRegimeMismatch,
    RetryUnmeasured,
}

/// What the timed requests' own usage said about their prefilled prefix.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixCheck {
    /// Timed requests that completed.
    pub timed: usize,
    /// Of those, the ones whose usage left over 10 % of the prompt and more than a cache page uncached: evicted after
    /// the prefill, so they prefilled again inside the timed pass. Some but not all make the shape `void`
    /// (`prefix_miss`).
    pub missed: usize,
    /// Of those, the ones whose usage carried no cached or no prompt tokens, so a miss could not be seen.
    pub unreported: usize,
    /// Every timed request reported 0 cached tokens (prefix caching off, or every prompt evicted whole): a regime, not a
    /// disturbance. Every timed pass includes its prefill, so `verdict` compares it only with the same regime. A request
    /// that read any part of its prefix is a miss or a hit, never this regime. Absent when false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cache_off: bool,
}

impl PrefixCheck {
    /// Some timed requests missed their prefix and others did not: an eviction inside the timed passes.
    pub fn partial_miss(&self) -> bool {
        self.missed > 0 && !self.cache_off
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PassRecord {
    pub index: usize,
    /// Seconds since the Unix epoch, so a verdict can split a run by time.
    pub started_unix_s: f64,
    pub ended_unix_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stats: Option<PassStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unmeasured: Option<String>,
}

/// One synchronized pass over its steady window: from the latest stream's `skip_steps`-th frame to the earliest
/// stream's last frame, when exactly c streams decode and nothing prefills. Times are on the engine's step clock,
/// rebuilt from every stream's frames (frames of one step arrive together).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PassStats {
    pub window_s: f64,
    /// Step gaps inside the window (engine steps − 1).
    pub gaps: u32,
    /// The window's span over its step gaps (ms): throughput is made of every step, slow ones included.
    pub step_ms: f64,
    pub step_ms_p50: f64,
    /// Step gaps over three times the median: one engine stall is one stall on each step clock.
    pub stalls: u32,
    /// Mean step gap without the stalls.
    pub step_ms_ex_stalls: f64,
    /// Step clocks the streams' frames were on: 1 when the engine stepped them together; more with interleaved
    /// batches (pipeline stages) or several replicas.
    #[serde(default)]
    pub clocks: u32,
    /// Share of the window's stream-steps on which a stream sent no frame (its text held back to a later frame),
    /// counted against the other streams on its clock; a stream alone on one has none to count against.
    #[serde(default)]
    pub missing_frames: f64,
    /// Share of the step gaps of streams alone on their clock nearest twice the median (1.5 to 2.5 ×): a skipped
    /// frame or a step twice as slow.
    #[serde(default)]
    pub double_gaps: f64,
    /// Step gaps of streams alone on their clock, which `double_gaps` is a share of; absent in blocks measured before
    /// it was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lone_gaps: Option<u32>,
    /// Share of the window's frames without a step of their own on the step clock: one step's text split over
    /// frames, or frames closer than steps (a buffering proxy). Frames a client hiccup delivered at once are their
    /// steps.
    pub bunched: f64,
    pub tokens_per_step: f64,
    /// Tokens per step from usage on every frame over the window; false: the whole requests' tokens over their steps.
    pub tokens_per_step_exact: bool,
    /// Per-stream decode, median over the streams: the stream's tokens inside the window over its time there when
    /// `decode_in_window`, else (n − 1) / (t_last − t_first) over its whole life.
    pub decode_tok_s_p50: f64,
    /// Decode counted inside the window (usage on every frame); false: over whole streams, `tail_share` included.
    #[serde(default)]
    pub decode_in_window: bool,
    /// The sum of the concurrent streams' rates: inside the window when `decode_in_window`, else over the instants all
    /// c decoded.
    #[serde(default)]
    pub decode_aggregate_tok_s: Option<f64>,
    /// Share of the streams' decode time (first to last frame) spent outside the window: the first `skip_steps` steps
    /// and the tail after the earliest stream ended, when fewer streams ran.
    #[serde(default)]
    pub tail_share: f64,
    /// Time to the first output frame on warmed prompts, median over the streams.
    pub ttft_s_p50: f64,
    pub gen_tokens: u64,
    pub frames: u32,
    /// Steps each stream took part in after its first frame, summed: the outputs an engine counts. 0 in blocks
    /// measured before the step clock.
    #[serde(default)]
    pub stream_steps: u64,
}

impl PassStats {
    /// The double gaps and the one-stream step gaps they were counted among. Blocks measured before `lone_gaps` was
    /// recorded count every step gap, which is exact at one stream.
    pub fn double_gap_counts(&self) -> (f64, f64) {
        let lone = f64::from(self.lone_gaps.unwrap_or(self.gaps));
        ((self.double_gaps * lone).round(), lone)
    }
}

/// Double gaps over one-stream step gaps, pooled over passes: one pass holds too few gaps to tell a skipping stream
/// from a few late wakes on a loaded host (at one stream, 3 doubles in 290 gaps cross 1 %). None without such gaps.
pub fn pooled_double_share<'a>(passes: impl IntoIterator<Item = &'a PassStats>) -> Option<f64> {
    let (doubles, lone) =
        passes.into_iter().map(PassStats::double_gap_counts).fold((0.0, 0.0), |(d, n), (x, y)| (d + x, n + y));
    (lone > 0.0).then_some(doubles / lone)
}

/// A shape's passes together: means over passes, and their spread.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapeSummary {
    pub passes: usize,
    pub step_ms: f64,
    /// Coefficient of variation of the passes' step times.
    #[serde(default)]
    pub step_ms_cv: Option<f64>,
    pub step_ms_ex_stalls: f64,
    pub stalls: u32,
    /// Means of the passes' shares.
    #[serde(default)]
    pub missing_frames: f64,
    #[serde(default)]
    pub double_gaps: f64,
    pub tokens_per_step: f64,
    pub tokens_per_step_exact: bool,
    /// Mean of the passes' per-stream decode medians.
    pub decode_tok_s: f64,
    #[serde(default)]
    pub decode_tok_s_cv: Option<f64>,
    /// Every pass counted decode inside its window.
    #[serde(default)]
    pub decode_in_window: bool,
    #[serde(default)]
    pub decode_aggregate_tok_s: Option<f64>,
    #[serde(default)]
    pub tail_share: f64,
    pub ttft_s_p50: f64,
}

/// Engine counters read just before and just after each timed pass, summed over the passes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CounterCheck {
    /// Summed usage.completion_tokens of the timed requests.
    pub usage_tokens: u64,
    #[serde(default)]
    pub generated_tokens: Option<f64>,
    /// Summed (frames − 1) over the timed requests: the client's outputs after each request's first.
    pub frame_gaps: u64,
    /// Summed steps each timed request took part in after its first frame, on its pass's step clock: what the engine
    /// should count as outputs.
    #[serde(default)]
    pub stream_steps: u64,
    #[serde(default)]
    pub outputs: Option<f64>,
}

/// An adaptive concurrency sweep: one closed loop stepped up level by level, each level measured over a window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sweep {
    /// Levels in the order they were measured: the climb, then at most one refinement level.
    pub levels: Vec<SweepLevel>,
    /// Set only when the curve bent (a saturated, collapse, stream-floor or TTFT-ceiling stop): the highest measured
    /// concurrency whose throughput gained at least `min_gain` over every lower level, without errors, preemptions
    /// or a broken floor.
    pub knee: Option<u32>,
    /// The curve had not bent at the highest level measured without errors or preemptions: the knee lies above it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub knee_not_reached_above: Option<u32>,
    /// The measured concurrency with the highest throughput among levels without errors.
    pub peak: Option<u32>,
    pub stop_reason: StopReason,
    /// The level and numbers that stopped the sweep, from the final (exact) numbers.
    pub stop_detail: String,
    /// The final numbers still satisfy the stop rule the live estimates triggered.
    pub stop_confirmed: bool,
    /// `max_tokens` of every request.
    pub max_tokens: u64,
    /// Fresh (uncached) prefix tokens on every request.
    pub prefix_tokens: u64,
    /// From the first request to the last cancellation.
    pub wall_s: f64,
    pub settings: crate::schema::SweepConfig,
}

impl Sweep {
    pub fn level(&self, concurrency: u32) -> Option<&SweepLevel> {
        self.levels.iter().find(|l| l.concurrency == concurrency)
    }

    /// Levels by concurrency.
    pub fn sorted(&self) -> Vec<&SweepLevel> {
        let mut v: Vec<&SweepLevel> = self.levels.iter().collect();
        v.sort_by_key(|l| l.concurrency);
        v
    }

    /// What to read a level's numbers with: `refined`, then the quality flags (see [`Sweep::quality_flags`]).
    pub fn flags(&self, l: &SweepLevel) -> Vec<&'static str> {
        let mut f = if l.refinement { vec!["refined"] } else { Vec::new() };
        f.extend(self.quality_flags(l));
        f
    }

    /// Why a level's numbers deserve caution: its final batch throughputs did not settle, its gain
    /// stayed inside the noise band, errors or queueing or the budget cut it short, requests failed, or the server
    /// preempted.
    pub fn quality_flags(&self, l: &SweepLevel) -> Vec<&'static str> {
        let unsettled = l.window_s > 0.0 && !l.rse.is_some_and(|r| r <= self.settings.rse);
        [
            (unsettled, "unsettled"),
            (l.inconclusive, "inconclusive"),
            (l.cut, "cut"),
            (l.errors > 0, "errors"),
            (l.preemptions.is_some_and(|p| p > 0.0), "preemptions"),
        ]
        .into_iter()
        .filter_map(|(on, f)| on.then_some(f))
        .collect()
    }
}

/// One level's numbers over its window. `throughput_tok_s` is every token emitted inside the window over its length:
/// prefill, queueing and resubmission included, so it is what saturates. Per-stream decode is a stream's tokens
/// inside the window over its decode-active time there (each request's first to last output frame); the decode
/// aggregate is, as in the cells, the sum of the rates of the streams decoding together over the instants when all of
/// them did, never a per-stream rate times the count.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepLevel {
    pub concurrency: u32,
    /// Measured after the stop, between the last good level and the first one that stopped the climb.
    #[serde(default)]
    pub refinement: bool,
    /// Window length; 0 when the level ended before its minimum window (errors, queueing, budget).
    pub window_s: f64,
    /// Relative standard error of the window's batch throughputs (three batches or more); settled when at most
    /// `settings.rse`.
    #[serde(default)]
    pub rse: Option<f64>,
    /// Every token inside the window over its length.
    #[serde(default)]
    pub throughput_tok_s: Option<f64>,
    /// As in the cells: the sum of the rates of the streams decoding at each instant, over the instants when all of
    /// the level's streams decoded together; None when that never happened (above a server's concurrency limit).
    #[serde(default)]
    pub decode_aggregate_tok_s: Option<f64>,
    /// Per-stream decode rate, median and 10th percentile.
    #[serde(default)]
    pub decode_tok_s_p50: Option<f64>,
    #[serde(default)]
    pub decode_tok_s_p10: Option<f64>,
    /// Time to the first output frame of the requests submitted during the level, the ramp's burst of new streams
    /// included; a request still waiting when the sweep stopped counts its wait so far.
    #[serde(default)]
    pub ttft_s_p50: Option<f64>,
    #[serde(default)]
    pub ttft_s_p90: Option<f64>,
    /// Requests that finished during the level.
    pub requests: u32,
    /// Requests that failed during the level (an error, no terminal finish, no usage or no output frame).
    pub errors: u32,
    /// Growth of the server's preemption counter over the level; absent without the counter.
    #[serde(default)]
    pub preemptions: Option<f64>,
    /// Its gain stayed within the noise band of `min_gain` up to `window_max_s`: the stop rule used the point
    /// estimate.
    #[serde(default)]
    pub inconclusive: bool,
    /// Errors, queueing or the budget ended the level before its window closed normally.
    #[serde(default)]
    pub cut: bool,
}

/// Why a sweep stopped climbing; the first rule that held wins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// A request failed at the level.
    Errors,
    /// The server's preemption counter grew during the level.
    Preemptions,
    /// The throughput gained less than `min_gain` and fell past the noise band.
    Collapse,
    /// The throughput gained less than `min_gain` over the previous level.
    Saturated,
    /// Per-stream decode p50 fell below `min_stream_tok_s`.
    StreamFloor,
    /// TTFT p90 rose above `ttft_p90_max_s`.
    TtftCeiling,
    /// Some streams produced no output within `window_max_s`: the server queues them.
    Queued,
    /// The last of `levels` was measured.
    LevelsExhausted,
    /// The time budget ran out.
    Budget,
}

impl StopReason {
    pub fn as_str(self) -> &'static str {
        match self {
            StopReason::Errors => "errors",
            StopReason::Preemptions => "preemptions",
            StopReason::Collapse => "collapse",
            StopReason::Saturated => "saturated",
            StopReason::StreamFloor => "stream_floor",
            StopReason::TtftCeiling => "ttft_ceiling",
            StopReason::Queued => "queued",
            StopReason::LevelsExhausted => "levels_exhausted",
            StopReason::Budget => "budget",
        }
    }

    /// The sweep broke off rather than finding where the curve ends: incomplete, never a pass.
    pub fn incomplete(self) -> bool {
        matches!(self, StopReason::Errors | StopReason::Preemptions | StopReason::Queued | StopReason::Budget)
    }

    /// The curve bent: the knee is defined.
    pub fn bent(self) -> bool {
        matches!(self, StopReason::Saturated | StopReason::Collapse | StopReason::StreamFloor | StopReason::TtftCeiling)
    }
}

impl std::fmt::Display for StopReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Attribution for an adapted or inspired kernel, patch, quant format, calibration set, or serving trick.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Credit {
    /// Author, handle, or project name (e.g. `@wrldsuksgo2mars`, `Morrowmake`).
    pub author: String,
    /// Upstream repository URL or reference, when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    /// Upstream commit, PR, or release tag, when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    /// Relationship: `adapted`, `inspired`, `ported`, `upstream`, `calibration`, `checkpoint`, etc.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// Short summary of what was leveraged (e.g. "FITQ2 4-code warp shuffle trick").
    pub what: String,
}

impl Credit {
    /// Parse `--credit` strings of the form:
    /// - `"Author (https://github.com/org/repo): what was adapted"`
    /// - `"Author: what was adapted"`
    pub fn parse_cli(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        let mut depth = 0usize;
        let sep = trimmed.char_indices().find_map(|(i, c)| match c {
            '(' => {
                depth += 1;
                None
            }
            ')' => {
                depth = depth.saturating_sub(1);
                None
            }
            ':' if depth == 0 => Some(i),
            _ => None,
        });
        let Some(sep) = sep else {
            return Err(format!("invalid --credit {raw:?}: expected \"Author [(repo)]: what\" (missing `:`)"));
        };
        let (head, what) = (&trimmed[..sep], &trimmed[sep + 1..]);
        let what = what.trim();
        if what.is_empty() || what.contains(['\n', '\r']) {
            return Err(format!("invalid --credit {raw:?}: description after `:` must be one non-empty line"));
        }
        let head = head.trim();
        let (author, repo) = if let Some(open) = head.rfind('(')
            && head.ends_with(')')
        {
            let a = head[..open].trim();
            let r = head[open + 1..head.len() - 1].trim();
            (a, (!r.is_empty()).then(|| r.to_string()))
        } else {
            (head, None)
        };
        if author.is_empty() || author.contains(['\n', '\r']) {
            return Err(format!("invalid --credit {raw:?}: author before `:` must be non-empty"));
        }
        Ok(Credit { author: author.to_string(), repo, commit: None, kind: None, what: what.to_string() })
    }

    /// Compact one-line attribution for cards and summaries: `Author (what)`.
    pub fn short_label(&self) -> String {
        format!("{} ({})", self.author, self.what)
    }

    /// Markdown bullet line with escaped text, safe link, and char-safe commit prefix.
    pub fn markdown_line(&self) -> String {
        let esc = |s: &str| {
            s.replace('\\', "\\\\")
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
                .replace('[', "\\[")
                .replace(']', "\\]")
                .replace('|', "\\|")
                .replace('`', "\\`")
        };
        let author = esc(&self.author);
        let who = match &self.repo {
            Some(r) if r.starts_with("http://") || r.starts_with("https://") => {
                let url = r.replace([' ', '(', ')', '<', '>', '\n', '\r'], "");
                format!("[{author}]({url})")
            }
            Some(r) => format!("{author} (`{}`)", r.replace('`', "")),
            None => author,
        };
        let kind = self.kind.as_deref().map(|k| format!(" [{}]", esc(k))).unwrap_or_default();
        let commit = self
            .commit
            .as_deref()
            .map(|c| {
                let short: String = c.chars().take(12).collect();
                format!(" @ `{}`", short.replace('`', ""))
            })
            .unwrap_or_default();
        format!("- {who}{kind}{commit}: {}", esc(&self.what))
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Recipe {
    /// Human name of the recipe (e.g. the README title).
    pub name: String,
    pub model: String,
    /// Image reference as served, e.g. `ghcr.io/org/recipe:2026-12-03`.
    #[serde(default)]
    pub image: Option<String>,
    /// `sha256:...` of the exact image measured.
    #[serde(default)]
    pub image_digest: Option<String>,
    /// Engine and version string as reported (e.g. a system_fingerprint).
    #[serde(default)]
    pub engine: Option<String>,
    #[serde(default)]
    pub max_model_len: Option<u64>,
    /// The profile's `variant` (absent: `base`); written only when set, so older receipts read unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    /// The release manifest measured (image, checkpoint, serving flags), when bench was given the checkpoint; what
    /// `release promote --manifest` and `release publish --manifest` compare against.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest: Option<crate::release::manifest::Manifest>,
    /// The release this receipt measured, as a README progression labels it (`bench --release`); a release note beside
    /// the receipt overrides it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release: Option<String>,
    /// What the release changed: one line of Markdown (`bench --description`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Attributions for adapted kernels, patches, quant formats, or tricks carried with the receipt and card.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub credits: Vec<Credit>,
}

impl Recipe {
    /// The configuration measured: the profile's `variant`, or `base`.
    pub fn variant(&self) -> &str {
        self.variant.as_deref().unwrap_or(BASE_VARIANT)
    }
}

/// The variant of a recipe measured without a profile `variant`.
pub const BASE_VARIANT: &str = "base";

/// A variant label fits a README marker attribute: letters, digits, `.`, `_`, `+` and `-`.
pub fn valid_variant(v: &str) -> bool {
    !v.is_empty() && v.bytes().all(|b| b.is_ascii_alphanumeric() || b"._+-".contains(&b))
}

/// A release label and description a README progression can show: the label in a variant's characters, the
/// description one non-blank line without `|`, so it never splits its table row. Err names the field.
pub fn check_release_note(release: Option<&str>, description: Option<&str>) -> Result<(), String> {
    if let Some(r) = release.filter(|r| !valid_variant(r)) {
        return Err(format!("release {r:?} must be letters, digits, `.`, `_`, `+` or `-`"));
    }
    if let Some(d) = description.filter(|d| d.trim().is_empty() || d.contains(['\n', '\r', '|'])) {
        return Err(format!("description {d:?} must be one non-blank line of Markdown without `|` (a table cell)"));
    }
    Ok(())
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Hardware {
    #[serde(default)]
    pub gpus: Vec<GpuInfo>,
    /// Free-text facts the profile declares (CPU, interconnect, power policy).
    #[serde(default)]
    pub notes: Vec<String>,
    /// Optional memory watermark sampled around the run (Apple Silicon unified memory or NVIDIA VRAM).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<MemoryTelemetry>,
    /// Optional measured DRAM / unified memory bandwidth (GB/s) for decode roofline annotation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dram_bandwidth_gbs: Option<f64>,
    /// Optional active weight bytes streamed per decode step (GB) for decode roofline annotation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_bytes_gb: Option<f64>,
}

/// Peak memory / VRAM telemetry captured during a `bench --sample-vram` run.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MemoryTelemetry {
    /// True on Apple Silicon unified-memory systems, false on discrete GPUs.
    #[serde(default)]
    pub unified: bool,
    pub total_mib: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used_before_mib: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used_after_mib: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_used_mib: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_free_mib: Option<u64>,
    /// Minimum Apple Silicon `memory_pressure -Q` free percentage observed during the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_free_pressure_pct: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_cores: Option<u32>,
    #[serde(default)]
    pub samples: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub vram_mib: u64,
    #[serde(default)]
    pub power_limit_w: Option<f64>,
    /// The card itself and its PCIe slot (`measure` only); absent when not recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uuid: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pci_bus_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateSummary {
    pub command: String,
    pub status: Status,
    pub counts: Counts,
    pub rows: Vec<RowSummary>,
}

impl GateSummary {
    /// A report of the whole profile. Only `gate` runs it; a preflight-only, auto-mode, --smoke or --no-cliff PASS
    /// covers part of it (a smoke report's command is `gate --smoke`, a row replay's `gate --only`).
    pub fn complete(&self) -> bool {
        self.command == "gate" && ["live", "cliff"].iter().all(|l| self.rows.iter().any(|r| r.layer == *l))
    }

    /// The `waived` checks (`layer/id`) it holds a FAIL or WARN row of, each once.
    pub fn waived_rows(&self, waived: &[String]) -> Vec<String> {
        let flagged = |c: &String| {
            self.rows
                .iter()
                .any(|r| matches!(r.status, Status::Fail | Status::Warn) && format!("{}/{}", r.layer, r.id) == *c)
        };
        waived.iter().filter(|c| flagged(c)).cloned().collect()
    }

    /// Its status with the waived checks' FAIL or WARN rows set aside, judged by its rows: FAIL while any FAIL row is
    /// not a waived check's sole flagged row (another check's, or a second of the same check), or while `counts.fail`
    /// disagrees with the FAIL rows; WARN while any WARN row is not covered or `counts.warn` disagrees with the WARN
    /// rows; otherwise PASS. Its own status when nothing it holds is waived.
    pub fn status_waiving(&self, waived: &[String]) -> Status {
        if self.waived_rows(waived).is_empty() {
            return self.status;
        }
        let flagged: Vec<(String, Status)> = self
            .rows
            .iter()
            .filter(|r| matches!(r.status, Status::Fail | Status::Warn))
            .map(|r| (format!("{}/{}", r.layer, r.id), r.status))
            .collect();
        let covered = |c: &String| waived.contains(c) && flagged.iter().filter(|(f, _)| f == c).count() == 1;
        let failing: Vec<&String> = flagged.iter().filter(|(_, s)| *s == Status::Fail).map(|(c, _)| c).collect();
        if !failing.iter().all(|c| covered(c)) || self.counts.fail != failing.len() {
            return Status::Fail;
        }
        let warning: Vec<&String> = flagged.iter().filter(|(_, s)| *s == Status::Warn).map(|(c, _)| c).collect();
        if !warning.iter().all(|c| covered(c)) || self.counts.warn != warning.len() {
            return Status::Warn;
        }
        Counts { fail: 0, warn: 0, ..self.counts }.overall()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RowSummary {
    pub layer: String,
    pub id: String,
    pub need: String,
    pub status: Status,
}

impl From<&GateReport> for GateSummary {
    fn from(r: &GateReport) -> Self {
        GateSummary {
            command: r.command.clone(),
            status: r.status,
            counts: r.counts,
            rows: r
                .findings
                .iter()
                .map(|f| RowSummary {
                    layer: f.layer.clone(),
                    id: f.id.clone(),
                    need: f.need.clone(),
                    status: f.status,
                })
                .collect(),
        }
    }
}

/// Which bound a cell measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CellKind {
    /// Worst realistic case: fresh prefixes plus reasoning decode at the target concurrency.
    Floor,
    /// Deep-context single-stream floor: cached 128K prefix plus hard reasoning prompts at sampled settings.
    FloorDeep,
    /// The floor with one high-context stream in the mix.
    FloorLong,
    /// Best case: decode on a cached code prompt, no prefill interference.
    Ceiling,
    /// Cold prefill input rate.
    Prefill,
}

/// A context depth in 1,024-token units, upper-case `K` (`4K`, `501K`, `1024K`); full digits below 1,024. The one
/// depth formatter: cell IDs keep their lower-case spelling for `diff`/`history` joins, so a depth never switches to
/// another unit and renames an existing rung.
pub fn fmt_depth(tokens: u64) -> String {
    if tokens >= 1024 { format!("{}K", (tokens as f64 / 1024.0).round() as u64) } else { tokens.to_string() }
}

impl Cell {
    /// The token depth a cell measures: a prefill or deep-floor cell's target, else the target a prefill ID records
    /// (`prefill@501k`), else the legacy single-length cell's measured prompt. None for a cell without a depth.
    pub fn depth_tokens(&self) -> Option<u64> {
        if !matches!(self.kind, CellKind::Prefill | CellKind::FloorDeep) {
            return None;
        }
        self.target_tokens
            .or_else(|| {
                let rest = self.id.strip_prefix("prefill@")?;
                Some(match rest.strip_suffix('k').and_then(|n| n.parse::<u64>().ok()) {
                    Some(k) => k.saturating_mul(1024),
                    None => match rest.strip_suffix('m').and_then(|n| n.parse::<f64>().ok()) {
                        Some(m) => (m * 1_048_576.0).round() as u64,
                        None => rest.parse::<u64>().ok()?,
                    },
                })
            })
            .or_else(|| self.prompt_tokens_p50.map(|v| v.round().max(0.0) as u64))
    }

    /// [`Cell::depth_tokens`] as the one depth label.
    pub fn depth_label(&self) -> Option<String> {
        self.depth_tokens().map(fmt_depth)
    }

    /// The server preempted work inside this cell (and recomputed it): a measured fact, not a declaration. A cell
    /// without pressure data, or without the preemption counter, claims nothing.
    pub fn capacity_bound(&self) -> bool {
        self.pressure.as_ref().and_then(|p| p.preemptions).is_some_and(|n| n > 0.0)
    }

    /// Median end-to-end request time in seconds: `ttft_s_p50 + gen_tokens_p50 / decode_tok_s_p50`.
    pub fn request_time_s_p50(&self) -> Option<f64> {
        let ttft = self.ttft_s_p50?;
        let tokens = self.gen_tokens_p50?;
        let rate = self.decode_tok_s_p50?;
        if !ttft.is_finite() || !tokens.is_finite() || !rate.is_finite() || rate <= 0.0 || tokens <= 0.0 {
            return None;
        }
        Some(ttft + tokens / rate)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cell {
    /// Stable key, e.g. `floor@c4`, `ceiling@c1`, `prefill`.
    pub id: String,
    pub kind: CellKind,
    pub concurrency: u32,
    /// Measured requests: a terminal finish, `usage.completion_tokens` and at least one output frame (prefill cells
    /// also need `usage.prompt_tokens`).
    pub requests: u32,
    /// Every other request the cell planned: failed, unfinished, unsent or without usage. A publishable cell has none.
    pub errors: u32,
    pub wall_s: f64,
    /// `max_tokens` each request asked for.
    #[serde(default)]
    pub max_tokens: Option<u64>,
    /// Generated tokens (`usage.completion_tokens`), median over measured requests.
    #[serde(default)]
    pub gen_tokens_p50: Option<f64>,
    /// Measured requests that stopped before `max_tokens`: their rates come from less work than asked.
    #[serde(default)]
    pub early_stops: u32,
    #[serde(default)]
    pub prompt_tokens_p50: Option<f64>,
    /// A prefill rung's intended prompt tokens (the ramp target), recorded by newer receipts. [`Cell::depth_tokens`]
    /// reads it, else the cell's ID, else the measured prompt, so one depth has one label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_tokens: Option<u64>,
    /// On `floor-long@cN`, the long stream's measured prompt tokens (`usage.prompt_tokens`, median over its requests):
    /// the mixed cell's high-context request really was that deep.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_prompt_tokens: Option<f64>,
    /// On `floor-long@cN`, the long stream's own per-stream decode rate (tok/s, median over its requests), kept
    /// separate from the shorter concurrent streams' rates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_decode_tok_s_p50: Option<f64>,
    /// Cached prefix tokens (`usage.prompt_tokens_details.cached_tokens`), median, when a prefill ramp rung or deep
    /// floor cell reused a prior prefix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens_p50: Option<f64>,
    /// Per-stream decode rate, (n − 1) / (t_last − t_first) over a request's first and last output frames (first
    /// token excluded), median and 10th percentile over requests.
    #[serde(default)]
    pub decode_tok_s_p50: Option<f64>,
    #[serde(default)]
    pub decode_tok_s_p10: Option<f64>,
    /// Per-stream decode rate (tok/s) measured over the thinking phase only (median and p10 across requests that
    /// carried exact thinking-token evidence).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_decode_tok_s_p50: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_decode_tok_s_p10: Option<f64>,
    /// Sum of the per-stream decode rates of the streams decoding together, averaged over the time `concurrency`
    /// streams decoded at once (prefill, queueing and ramps left out).
    #[serde(default)]
    pub decode_aggregate_tok_s: Option<f64>,
    /// End-to-end burst: every measured request's generated tokens over the cell's wall time, prefill, queueing and
    /// ramps included. Not a decode rate.
    #[serde(default)]
    pub burst_tok_s: Option<f64>,
    /// Time to the first output frame.
    #[serde(default)]
    pub ttft_s_p50: Option<f64>,
    #[serde(default)]
    pub ttft_s_p99: Option<f64>,
    /// Time to the first non-empty answer token after a thinking phase (median over measured requests that reached an
    /// answer). Absent for non-thinking models or when every request stopped mid-thought.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttfa_s_p50: Option<f64>,
    /// Count of measured requests that contributed to [`Cell::ttfa_s_p50`].
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub ttfa_samples: u32,
    /// Measured requests that hit `finish_reason == "length"` mid-thought before emitting any answer token.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub thinking_truncated: u32,
    /// Per-request decode throughput samples (tok/s, rounded to 0.1) for strip-plot distribution rendering in reports.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub decode_tok_s_samples: Vec<f64>,
    /// Median gap between output frames: one engine step (a speculative verify step where enabled).
    #[serde(default)]
    pub step_ms_p50: Option<f64>,
    /// Generated tokens per output frame (> 1 when speculative tokens are accepted).
    #[serde(default)]
    pub tokens_per_step: Option<f64>,
    /// Prompt tokens per second of time to the first output frame (prefill cells).
    #[serde(default)]
    pub prefill_tok_s: Option<f64>,
    /// The server's cache pressure while the cell ran; absent without its Prometheus metrics, and in receipts written
    /// before it was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure: Option<Pressure>,
}

/// What the server's metrics said while a cell ran ([`super::pressure`]): a cell whose cache filled and preempted
/// recomputed requests inside its own time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pressure {
    /// Scrapes that answered: one just before the cell, one about every half second while it ran, one just after.
    pub samples: u32,
    /// The highest KV-cache usage the scrapes while the cell ran read (the fullest engine), in percent; absent without
    /// the gauge, and for a cell over before its first in-cell scrape (the scrapes around it read an idle server).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_peak_pct: Option<f64>,
    /// The preemption counter just after the cell minus the counter just before it; absent unless both scrapes
    /// answered and carried it, and when the counter went backwards or the serving process's start time changed (a
    /// restart), so never negative.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preemptions: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Determinism {
    /// `<evidence>:sha256:<hex>` of the greedy output (token IDs when the server returns them, else text).
    pub digest: String,
    /// `token_ids` or `text`.
    pub evidence: String,
    /// The same request twice in this run gave the same output.
    pub repeat_identical: bool,
    #[serde(default)]
    pub reference: Option<String>,
    /// None without a reference, or when the reference came from other evidence (not comparable).
    #[serde(default)]
    pub matches_reference: Option<bool>,
    /// The profile's `bench.determinism_advisory`: why this engine's greedy output may differ. A difference is then
    /// reported, never a reason to withhold the receipt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advisory: Option<String>,
    /// Divergence diagnostics when `repeat_identical` is false: first-diff index, normalized edit distance,
    /// similarity, and snippets around the fork so tie-flips are immediately distinguishable from broken state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub divergence: Option<DeterminismDivergence>,
}

/// Quantified difference between two greedy outputs that failed to match identically (N12).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeterminismDivergence {
    /// 0-based index of the first differing token (when `evidence == "token_ids"`) or word/char (`evidence == "text"`).
    pub first_diff_index: usize,
    /// Unit of `first_diff_index` (`"token"`, `"word"`, or `"char"`).
    pub unit: String,
    pub len_a: usize,
    pub len_b: usize,
    /// Levenshtein edit distance divided by `max(len_a, len_b)` in `[0.0, 1.0]`.
    pub normalized_edit_distance: f64,
    /// `(1.0 - normalized_edit_distance) * 100.0`, rounded to 2 decimals.
    pub similarity_pct: f64,
    /// Heuristic classification: `"late_tie_flip"` vs `"early_divergence"`.
    pub classification: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snippet_a: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snippet_b: Option<String>,
}

impl Receipt {
    pub fn cell(&self, id: &str) -> Option<&Cell> {
        self.cells.iter().find(|c| c.id == id)
    }

    /// Derive the single-stream decode memory-bandwidth roofline when both `hardware.dram_bandwidth_gbs` and
    /// `hardware.active_bytes_gb` are recorded alongside a `c1` decode cell.
    pub fn decode_roofline(&self) -> Option<RooflineSummary> {
        let bw = self.hardware.dram_bandwidth_gbs.filter(|v| v.is_finite() && *v > 0.0)?;
        let active = self.hardware.active_bytes_gb.filter(|v| v.is_finite() && *v > 0.0)?;
        let c1 = self
            .cells
            .iter()
            .find(|c| c.kind == CellKind::Floor && c.concurrency == 1 && !c.id.starts_with("sampled@"))
            .or_else(|| self.cells.iter().find(|c| c.kind == CellKind::Ceiling && c.concurrency == 1))
            .and_then(|c| c.decode_tok_s_p50)
            .filter(|v| v.is_finite() && *v > 0.0)?;
        let effective_bw_gbs = (c1 * active * 10.0).round() / 10.0;
        let single_tok_ceiling_tok_s = ((bw / active) * 10.0).round() / 10.0;
        let roofline_pct = ((c1 * active / bw * 100.0) * 10.0).round() / 10.0;
        Some(RooflineSummary {
            c1_decode_tok_s: c1,
            dram_bandwidth_gbs: bw,
            active_bytes_gb: active,
            effective_bw_gbs,
            single_tok_ceiling_tok_s,
            roofline_pct,
        })
    }

    /// Why these numbers may not be published or promoted; empty when they may. Structural validity is
    /// [`Receipt::validate`]'s job; this is the qualification bar on top of it.
    pub fn unpublishable(&self) -> Vec<String> {
        self.unpublishable_waiving(&[])
    }

    /// [`Receipt::unpublishable`] with the gate rows `waived` (`layer/id`, waived by a human for this receipt) taken
    /// out of their reports' judgement; the receipt itself, and every other reason, is unchanged.
    pub fn unpublishable_waiving(&self, waived: &[String]) -> Vec<String> {
        let mut why = Vec::new();
        if self.mode == "sweep" {
            why.push("mode sweep (an exploration curve; publishable numbers come from qualify)".into());
        } else if self.mode == "measure" {
            why.push("mode measure (one block of a comparison; publishable numbers come from qualify)".into());
        } else if self.mode != "qualify" {
            why.push(format!("mode {} (publishable numbers come from qualify)", self.mode));
        }
        if !self.recipe.image_digest.as_deref().is_some_and(crate::release::is_digest) {
            why.push("no sha256 image digest recorded".into());
        }
        for c in self.cells.iter().filter(|c| c.errors > 0) {
            why.push(format!("cell {} has {} failed request(s)", c.id, c.errors));
        }
        for (name, k) in self.named_kl() {
            if crate::session::is_raw(k.text_tier) {
                why.push(format!("KL report {name} is raw tier (lab-only)"));
            }
            let exact_vocab = k.exact_vocab == Some(true);
            let external_has_positions = exact_vocab && k.high_conf_positions.is_some_and(|n| n > 0);
            if k.status != Status::Pass {
                why.push(format!("KL report {name} is {}", k.status));
            } else if (!exact_vocab && k.top_logprobs == 0)
                || (k.positions == 0 && !external_has_positions)
                || k.uncovered > 0
            {
                why.push(format!(
                    "KL report {name} has incomplete coverage (top_logprobs {}, {} positions, {} uncovered)",
                    k.top_logprobs, k.positions, k.uncovered
                ));
            } else if !k.mean_kl.is_finite()
                || k.mean_kl < 0.0
                || !k.top1_agreement.is_finite()
                || !(0.0..=1.0).contains(&k.top1_agreement)
                || k.thresholds.validate().is_err()
            {
                why.push(format!(
                    "KL report {name} carries invalid metrics or thresholds (mean_kl {}, top1 {})",
                    k.mean_kl, k.top1_agreement
                ));
            } else if k.thresholds.max_kl.is_some_and(|m| k.mean_kl > m)
                || k.thresholds.min_top1.is_some_and(|m| k.top1_agreement < m)
                || k.thresholds.max_tv.is_some_and(|m| {
                    k.mean_tv.is_none_or(|tv| {
                        let upper = k
                            .mean_tv_upper
                            .or_else(|| (k.exact_vocab == Some(true)).then_some(tv))
                            .or_else(|| k.mean_tv_tail_bound.map(|tb| tv + tb));
                        !tv.is_finite()
                            || !(0.0..=1.0).contains(&tv)
                            || tv > m
                            || upper.is_none_or(|u| !u.is_finite() || u > m)
                    })
                })
                || k.thresholds.max_cvar1_tv.is_some_and(|m| {
                    k.cvar1_tv.is_none_or(|c1| {
                        let upper = k.cvar1_tv_upper.or_else(|| (k.exact_vocab == Some(true)).then_some(c1));
                        !c1.is_finite()
                            || !(0.0..=1.0).contains(&c1)
                            || c1 > m
                            || upper.is_none_or(|u| !u.is_finite() || u > m)
                    })
                })
            {
                let tv_note = match (k.mean_tv, k.cvar1_tv) {
                    (Some(tv), Some(c1)) => format!(", mean_tv {:.2}%, cvar1_tv {:.2}%", tv * 100.0, c1 * 100.0),
                    (Some(tv), None) => format!(", mean_tv {:.2}%", tv * 100.0),
                    (None, Some(c1)) => format!(", cvar1_tv {:.2}%", c1 * 100.0),
                    (None, None) => String::new(),
                };
                why.push(format!(
                    "KL report {name} breaches its thresholds (mean_kl {:.4}, top1 {:.2}%{tv_note})",
                    k.mean_kl,
                    k.top1_agreement * 100.0
                ));
            }
        }
        if self.gates.is_empty() {
            why.push("no gate report attached".into());
        } else if !self.gates.iter().any(GateSummary::complete) {
            why.push(
                "no `sonde-llm gate` report with live and cliff rows (a check, preflight, --smoke or --no-cliff run)"
                    .into(),
            );
        }
        for g in &self.gates {
            let rows = g.waived_rows(waived);
            match g.status_waiving(waived) {
                Status::Pass => {}
                s if rows.is_empty() => why.push(format!("the {} report is {s}", g.command)),
                s => why.push(format!("the {} report is {s} beyond the waived {}", g.command, rows.join(", "))),
            }
        }
        match &self.determinism {
            None => why.push("no determinism check".into()),
            Some(d) if d.advisory.is_none() && (!d.repeat_identical || d.matches_reference == Some(false)) => {
                why.push("greedy output not deterministic or not matching its reference".into())
            }
            // A declared reference that could not be compared leaves the identity unproven.
            Some(d) if d.reference.is_some() && d.matches_reference.is_none() => {
                why.push("the reference digest is of another evidence kind and was not compared".into())
            }
            Some(_) => {}
        }
        why
    }

    /// Every attached KL report with its name, in attachment order: `kl_reports`, else a single legacy `kl`.
    pub fn named_kl(&self) -> Vec<(&str, &crate::kl::KlSummary)> {
        if self.kl_reports.is_empty() {
            self.kl.iter().map(|k| (crate::kl::DEFAULT_KL_NAME, k)).collect()
        } else {
            self.kl_reports.iter().map(|k| (k.name.as_str(), &k.summary)).collect()
        }
    }

    /// Fails on a wrong schema tag or impossible numbers, so a renderer never draws a broken receipt.
    pub fn validate(&self) -> Result<(), String> {
        if !is_receipt_schema(&self.schema) {
            return Err(format!("receipt schema {:?}, expected {RECEIPT_SCHEMA:?}", self.schema));
        }
        if !matches!(self.mode.as_str(), "screen" | "quick" | "qualify" | "sweep" | "measure") {
            return Err(format!("receipt mode {:?} is none of qualify, quick, sweep, measure or screen", self.mode));
        }
        if let Some(v) = self.recipe.variant.as_deref().filter(|v| !valid_variant(v)) {
            return Err(format!("recipe variant {v:?} must be letters, digits, `.`, `_`, `+` or `-`"));
        }
        check_release_note(self.recipe.release.as_deref(), self.recipe.description.as_deref())
            .map_err(|e| format!("recipe {e}"))?;
        // An edited component would otherwise keep the hash `history` and `diff` compare.
        if let Some(w) = self.workload.as_ref().filter(|w| Workload::new(w.components.clone()).sha256 != w.sha256) {
            return Err(format!("workload sha256 {} does not match its components", w.sha256));
        }
        if let Some(p) = &self.prompt_set
            && (p.id.trim().is_empty() || p.count == 0 || !p.sha256.starts_with("sha256:"))
        {
            return Err(format!("prompt set {:?} needs a non-empty id, a sha256 digest and a count", p.id));
        }
        match (&self.sweep, self.mode == "sweep") {
            (Some(s), true) if self.cells.is_empty() => s.validate()?,
            (Some(_), true) => return Err("a sweep receipt carries no cells".into()),
            (None, true) => return Err("receipt mode sweep without a sweep section".into()),
            (Some(_), false) => return Err(format!("a sweep section in a {} receipt", self.mode)),
            (None, false) => {}
        }
        match (&self.measure, self.mode == "measure") {
            (Some(b), true) if self.cells.is_empty() => b.validate()?,
            (Some(_), true) => return Err("a measure receipt carries no cells".into()),
            (None, true) => return Err("receipt mode measure without a measure section".into()),
            (Some(_), false) => return Err(format!("a measure section in a {} receipt", self.mode)),
            (None, false) => {}
        }
        if self.kl.is_some() && !self.kl_reports.is_empty() {
            return Err("a receipt carries the legacy `kl` or `kl_reports`, not both".into());
        }
        let mut names = std::collections::BTreeSet::new();
        for k in &self.kl_reports {
            // A name is quoted in a README marker (`kl=`), so it follows the variant's alphabet.
            if !valid_variant(&k.name) {
                return Err(format!("KL report name {:?} must be letters, digits, `.`, `_`, `+` or `-`", k.name));
            }
            if !names.insert(&k.name) {
                return Err(format!("KL report {} attached twice", k.name));
            }
        }
        let mut ids = std::collections::BTreeSet::new();
        for c in &self.cells {
            if !ids.insert(&c.id) {
                return Err(format!("duplicate cell {}", c.id));
            }
            if c.early_stops > c.requests {
                return Err(format!("cell {} has more early stops than measured requests", c.id));
            }
            let nums = [
                c.gen_tokens_p50,
                c.prompt_tokens_p50,
                c.long_prompt_tokens,
                c.long_decode_tok_s_p50,
                c.cached_tokens_p50,
                c.decode_tok_s_p50,
                c.decode_tok_s_p10,
                c.thinking_decode_tok_s_p50,
                c.thinking_decode_tok_s_p10,
                c.decode_aggregate_tok_s,
                c.burst_tok_s,
                c.ttft_s_p50,
                c.ttft_s_p99,
                c.step_ms_p50,
                c.tokens_per_step,
                c.prefill_tok_s,
                c.pressure.as_ref().and_then(|p| p.kv_peak_pct),
                c.pressure.as_ref().and_then(|p| p.preemptions),
            ];
            if nums.iter().flatten().any(|x| !x.is_finite() || *x < 0.0) || !c.wall_s.is_finite() {
                return Err(format!("cell {} has a negative or non-finite value", c.id));
            }
            if c.pressure.as_ref().and_then(|p| p.kv_peak_pct).is_some_and(|k| k > 100.0) {
                return Err(format!("cell {} has a KV-cache peak above 100 %", c.id));
            }
        }
        if self.hardware.dram_bandwidth_gbs.is_some_and(|v| !v.is_finite() || v <= 0.0) {
            return Err("hardware.dram_bandwidth_gbs must be positive and finite".into());
        }
        if self.hardware.active_bytes_gb.is_some_and(|v| !v.is_finite() || v <= 0.0) {
            return Err("hardware.active_bytes_gb must be positive and finite".into());
        }
        let mut wl_ids = std::collections::BTreeSet::new();
        for w in &self.workloads {
            if w.id.trim().is_empty() || !wl_ids.insert(w.id.as_str()) {
                return Err(format!("duplicate or empty workload id {:?}", w.id));
            }
            if [Some(w.wall_s), w.ttft_s, w.decode_tok_s].into_iter().flatten().any(|x| !x.is_finite() || x < 0.0) {
                return Err(format!("workload {} has a negative or non-finite value", w.id));
            }
        }
        Ok(())
    }
}

impl Block {
    /// A shape measured twice, a summary beside a reason it was not measured (or neither), or an impossible number is
    /// refused.
    pub fn validate(&self) -> Result<(), String> {
        let bad = |x: f64| !x.is_finite() || x < 0.0;
        if bad(self.started_unix_s) || bad(self.ended_unix_s) {
            return Err("measure block has a negative or non-finite time".into());
        }
        if self.run.as_deref().is_some_and(|r| !valid_variant(r)) {
            return Err("measure block run id must be letters, digits, `.`, `_`, `+` or `-`".into());
        }
        let mut ids = std::collections::BTreeSet::new();
        for m in &self.shapes {
            let id = &m.shape.id;
            if !ids.insert(id) {
                return Err(format!("measure shape {id} measured twice"));
            }
            if m.summary.is_some() == m.unmeasured.is_some() {
                return Err(format!("measure shape {id} needs exactly one of a summary and an unmeasured reason"));
            }
            if m.void.is_some() && m.summary.is_none() {
                return Err(format!("measure shape {id} is void without its summary: a void keeps its numbers"));
            }
            if m.void_kind.is_some() && m.void.is_none() {
                return Err(format!("measure shape {id} has a void_kind without its void"));
            }
            let mut nums: Vec<f64> = m.prompt_tokens_p50.into_iter().collect();
            if let Some(s) = &m.summary {
                nums.extend([s.step_ms, s.step_ms_ex_stalls, s.tokens_per_step, s.decode_tok_s, s.ttft_s_p50]);
                nums.extend([s.missing_frames, s.double_gaps, s.tail_share]);
                nums.extend([s.step_ms_cv, s.decode_tok_s_cv, s.decode_aggregate_tok_s].into_iter().flatten());
            }
            for p in m.passes.iter() {
                // A pass ran inside its block; a stamp outside it is a retimed or corrupted block, not evidence.
                if p.ended_unix_s < p.started_unix_s
                    || p.started_unix_s < self.started_unix_s - 1.0
                    || p.ended_unix_s > self.ended_unix_s + 1.0
                {
                    return Err(format!("measure shape {id} has a pass outside its block"));
                }
                nums.extend([p.started_unix_s, p.ended_unix_s]);
                if let Some(s) = &p.stats {
                    nums.extend([s.window_s, s.step_ms, s.step_ms_p50, s.step_ms_ex_stalls, s.bunched]);
                    nums.extend([s.missing_frames, s.double_gaps, s.tail_share]);
                    nums.extend([s.tokens_per_step, s.decode_tok_s_p50, s.ttft_s_p50]);
                    nums.extend(s.decode_aggregate_tok_s);
                }
            }
            if nums.into_iter().any(bad) {
                return Err(format!("measure shape {id} has a negative or non-finite value"));
            }
        }
        Ok(())
    }
}

impl Sweep {
    /// Impossible numbers, a level measured twice, a knee or peak that names no measured level, or a knee on a level
    /// with errors or preemptions are refused.
    pub fn validate(&self) -> Result<(), String> {
        let mut seen = std::collections::BTreeSet::new();
        for l in &self.levels {
            let c = l.concurrency;
            if c == 0 || !seen.insert(c) {
                return Err(format!("sweep level {c} is zero or measured twice"));
            }
            let nums = [
                l.rse,
                l.throughput_tok_s,
                l.decode_aggregate_tok_s,
                l.decode_tok_s_p50,
                l.decode_tok_s_p10,
                l.ttft_s_p50,
                l.ttft_s_p90,
                l.preemptions,
            ];
            if nums.iter().flatten().chain([&l.window_s]).any(|x| !x.is_finite() || *x < 0.0) {
                return Err(format!("sweep level {c} has a negative or non-finite value"));
            }
            let ordered = |lo: Option<f64>, hi: Option<f64>| lo.zip(hi).is_none_or(|(a, b)| a <= b);
            if !ordered(l.decode_tok_s_p10, l.decode_tok_s_p50) || !ordered(l.ttft_s_p50, l.ttft_s_p90) {
                return Err(format!("sweep level {c} has decode p10 above p50 or TTFT p50 above p90"));
            }
            if (l.throughput_tok_s.is_some() || l.decode_aggregate_tok_s.is_some()) && l.window_s <= 0.0 {
                return Err(format!("sweep level {c} has a rate without a window"));
            }
        }
        for (name, at) in
            [("knee", self.knee), ("knee_not_reached_above", self.knee_not_reached_above), ("peak", self.peak)]
        {
            if let Some(c) = at
                && self.level(c).and_then(|l| l.throughput_tok_s).is_none()
            {
                return Err(format!("sweep {name} c{c} names no measured level"));
            }
        }
        if let Some(l) = self.knee.and_then(|c| self.level(c))
            && (l.errors > 0 || l.preemptions.is_some_and(|p| p > 0.0))
        {
            return Err(format!("sweep knee c{} is a level with errors or preemptions", l.concurrency));
        }
        if self.knee.is_some() && self.knee_not_reached_above.is_some() {
            return Err("a sweep knee cannot be both found and not reached".into());
        }
        if !(self.wall_s.is_finite() && self.wall_s >= 0.0) {
            return Err("sweep wall_s is negative or non-finite".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Receipt {
        serde_json::from_str(include_str!("../../tests/fixtures/sample_receipt.json")).unwrap()
    }

    #[test]
    fn the_sample_is_valid_and_publishable() {
        let r = sample();
        r.validate().unwrap();
        assert!(r.unpublishable().is_empty(), "{:?}", r.unpublishable());
    }

    #[test]
    fn every_reason_to_withhold_is_listed() {
        let mut r = sample();
        r.mode = "screen".into();
        r.recipe.image_digest = None;
        r.cells[0].errors = 2;
        r.gates[0].status = Status::Warn;
        r.determinism.as_mut().unwrap().repeat_identical = false;
        let why = r.unpublishable();
        assert_eq!(why.len(), 5, "{why:?}");
        r.gates.clear();
        assert!(r.unpublishable().iter().any(|w| w.contains("no gate report")));
    }

    fn sweep() -> Receipt {
        serde_json::from_str(include_str!("../../tests/fixtures/sweep_receipt.json")).unwrap()
    }

    #[test]
    fn a_sweep_receipt_is_valid_but_never_publishable() {
        let r = sweep();
        r.validate().unwrap();
        let why = r.unpublishable();
        assert!(why[0].starts_with("mode sweep (an exploration curve"), "{why:?}");
        let s = r.sweep.as_ref().unwrap();
        assert_eq!(s.sorted().iter().map(|l| l.concurrency).collect::<Vec<_>>(), [1, 2, 4, 8, 12, 14, 16]);
        assert_eq!(
            (s.knee, s.peak, s.stop_reason, s.stop_confirmed),
            (Some(12), Some(16), StopReason::Saturated, true)
        );
        // Flags: the refinement level, and the one whose window closed before it settled.
        assert_eq!(s.flags(s.level(14).unwrap()), ["refined"]);
        assert_eq!(s.flags(s.level(16).unwrap()), ["unsettled", "inconclusive"]);
    }

    #[test]
    fn broken_sweeps_are_refused() {
        type Spoil = fn(&mut Receipt);
        let broken: [(&str, Spoil); 10] = [
            ("without a sweep section", |r| r.sweep = None),
            ("a sweep section in a qualify receipt", |r| r.mode = "qualify".into()),
            ("carries no cells", |r| r.cells = sample().cells),
            ("knee c3 names no measured level", |r| r.sweep.as_mut().unwrap().knee = Some(3)),
            ("measured twice", |r| r.sweep.as_mut().unwrap().levels[1].concurrency = 1),
            ("negative or non-finite", |r| r.sweep.as_mut().unwrap().levels[0].ttft_s_p50 = Some(-1.0)),
            ("p10 above p50", |r| r.sweep.as_mut().unwrap().levels[0].decode_tok_s_p10 = Some(500.0)),
            ("knee c12 is a level with errors", |r| r.sweep.as_mut().unwrap().levels[4].errors = 1),
            ("knee c12 is a level with errors or preemptions", |r| {
                r.sweep.as_mut().unwrap().levels[4].preemptions = Some(2.0)
            }),
            ("both found and not reached", |r| r.sweep.as_mut().unwrap().knee_not_reached_above = Some(16)),
        ];
        for (needle, spoil) in broken {
            let mut r = sweep();
            spoil(&mut r);
            let e = r.validate().unwrap_err();
            assert!(e.contains(needle), "{needle}: {e}");
        }
        // A qualify receipt never holds a sweep, and the sample stays valid.
        let mut q = sample();
        q.sweep = sweep().sweep;
        assert!(q.validate().is_err());
    }

    /// A block with one measured shape (`decode@c4`) of one pass.
    fn block() -> Receipt {
        let stats = PassStats {
            window_s: 4.0,
            gaps: 800,
            step_ms: 20.0,
            step_ms_p50: 19.9,
            stalls: 1,
            step_ms_ex_stalls: 19.95,
            clocks: 1,
            missing_frames: 0.003,
            double_gaps: 0.0,
            lone_gaps: Some(0),
            bunched: 0.0,
            tokens_per_step: 3.0,
            tokens_per_step_exact: true,
            decode_tok_s_p50: 150.0,
            decode_in_window: true,
            decode_aggregate_tok_s: Some(600.0),
            tail_share: 0.1,
            ttft_s_p50: 0.05,
            gen_tokens: 4096,
            frames: 1365,
            stream_steps: 1360,
        };
        let summary = ShapeSummary {
            passes: 1,
            step_ms: 20.0,
            step_ms_cv: None,
            step_ms_ex_stalls: 19.95,
            stalls: 1,
            missing_frames: 0.003,
            double_gaps: 0.0,
            tokens_per_step: 3.0,
            tokens_per_step_exact: true,
            decode_tok_s: 150.0,
            decode_tok_s_cv: None,
            decode_in_window: true,
            decode_aggregate_tok_s: Some(600.0),
            tail_share: 0.1,
            ttft_s_p50: 0.05,
        };
        let shape: crate::schema::ShapeConfig = serde_json::from_value(serde_json::json!({
            "id": "decode@c4", "concurrency": 4, "context_tokens": 2000, "content": "prose"
        }))
        .unwrap();
        let mut r = sample();
        (r.mode, r.cells, r.gates, r.determinism) = ("measure".into(), Vec::new(), Vec::new(), None);
        r.measure = Some(Block {
            seed: "7".into(),
            block: 1,
            arm: "base".into(),
            run: None,
            class: ChangeClass::Identical,
            key: Comparability {
                model: "m".into(),
                image_digest: None,
                power_limits_w: vec![Some(575.0)],
                shapes_sha256: "sha256:a".into(),
                request_sha256: "sha256:b".into(),
                verdict_sha256: "sha256:c".into(),
            },
            verdict: Some(crate::schema::VerdictConfig::default()),
            boot: None,
            inboot: false,
            telemetry: None,
            started_unix_s: 1.0,
            ended_unix_s: 9.0,
            skip_steps: 16,
            gpu_before: Vec::new(),
            gpu_after: Vec::new(),
            shapes: vec![MeasuredShape {
                shape,
                context_units: 2000,
                prompt_tokens_p50: Some(2050.0),
                prompts_sha256: "sha256:d".into(),
                passes: vec![PassRecord {
                    index: 0,
                    started_unix_s: 2.0,
                    ended_unix_s: 8.0,
                    stats: Some(stats),
                    unmeasured: None,
                }],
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
            }],
        });
        r
    }

    #[test]
    fn a_measure_block_is_valid_but_never_publishable_and_broken_ones_are_refused() {
        let r = block();
        r.validate().unwrap();
        assert!(r.unpublishable()[0].starts_with("mode measure"), "{:?}", r.unpublishable());
        let back: Receipt = serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
        assert_eq!(back, r);
        type Spoil = fn(&mut Receipt);
        let broken: [(&str, Spoil); 8] = [
            ("without a measure section", |r| r.measure = None),
            ("a measure section in a qualify receipt", |r| r.mode = "qualify".into()),
            ("carries no cells", |r| r.cells = sample().cells),
            ("measured twice", |r| {
                let b = r.measure.as_mut().unwrap();
                b.shapes.push(b.shapes[0].clone())
            }),
            ("exactly one of a summary", |r| {
                r.measure.as_mut().unwrap().shapes[0].unmeasured = Some("pass 0: reset".into())
            }),
            ("is void without its summary", |r| {
                let m = &mut r.measure.as_mut().unwrap().shapes[0];
                (m.summary, m.unmeasured, m.void) = (None, Some("pass 0: reset".into()), Some("bunched".into()));
            }),
            ("a void_kind without its void", |r| {
                r.measure.as_mut().unwrap().shapes[0].void_kind = Some(VoidKind::Partial)
            }),
            ("negative or non-finite", |r| {
                r.measure.as_mut().unwrap().shapes[0].passes[0].stats.as_mut().unwrap().step_ms = f64::NAN
            }),
        ];
        for (needle, spoil) in broken {
            let mut r = block();
            spoil(&mut r);
            let e = r.validate().unwrap_err();
            assert!(e.contains(needle), "{needle}: {e}");
        }
    }

    #[test]
    fn a_block_without_the_retry_fields_reads_as_never_retried_and_never_void() {
        let r = block();
        let mut v = serde_json::to_value(&r).unwrap();
        for shape in v["measure"]["shapes"].as_array_mut().unwrap() {
            let o = shape.as_object_mut().unwrap();
            o.remove("retried");
            o.remove("void");
        }
        let back: Receipt = serde_json::from_value(v).unwrap();
        back.validate().unwrap();
        let m = &back.measure.as_ref().unwrap().shapes[0];
        assert!(!m.retried && m.void.is_none() && m.void_kind.is_none());
        // A void without its kind (a block written before void_kind) reads as before, and serializes without one.
        let mut old = r.clone();
        old.measure.as_mut().unwrap().shapes[0].void = Some("bunched_frames".into());
        old.validate().unwrap();
        assert!(!serde_json::to_string(&old).unwrap().contains("void_kind"));
    }

    #[test]
    fn only_a_complete_gate_qualifies() {
        let smoke = crate::schema::SMOKE_COMMAND;
        // A row replay that reached a receipt anyway (bench refuses its report) still never qualifies it.
        let only = crate::check::row_replay::COMMAND;
        let cases = [("check", None), ("preflight", None), ("gate", Some("cliff")), (smoke, None), (only, None)];
        for (command, drop_layer) in cases {
            let mut r = sample();
            r.gates[0].command = command.into();
            if let Some(l) = drop_layer {
                r.gates[0].rows.retain(|row| row.layer != l);
            }
            let why = r.unpublishable();
            assert_eq!(why.len(), 1, "{command} {drop_layer:?}: {why:?}");
            assert!(why[0].contains("live and cliff rows"), "{why:?}");
        }
    }

    #[test]
    fn a_workload_whose_components_were_edited_is_refused() {
        let mut r = sample();
        let components: Map<String, Value> = serde_json::from_value(serde_json::json!({"mode": "qualify"})).unwrap();
        r.workload = Some(Workload::new(components));
        r.validate().unwrap();
        r.workload.as_mut().unwrap().components.insert("mode".into(), "sweep".into());
        assert!(r.validate().unwrap_err().contains("does not match its components"));
    }

    #[test]
    fn a_kv_peak_is_a_percentage() {
        let mut r = sample();
        for (pct, ok) in [(0.0, true), (100.0, true), (170.0, false), (-1.0, false)] {
            r.cells[0].pressure = Some(Pressure { samples: 3, kv_peak_pct: Some(pct), preemptions: Some(0.0) });
            assert_eq!(r.validate().is_ok(), ok, "{pct}");
        }
    }

    #[test]
    fn a_workload_with_seventeen_digit_floats_validates_after_a_write_and_read() {
        // Without serde_json's float_roundtrip, these profile values parse back one ulp off after a pretty write, and
        // the receipt bench wrote would be refused.
        let profile = r#"{"request": {"top_p": 0.14561174866199742, "min_p": 0.10288368568276058}}"#;
        let components: Map<String, Value> = serde_json::from_str(profile).unwrap();
        let mut r = sample();
        r.workload = Some(Workload::new(components));
        let read: Receipt = serde_json::from_str(&serde_json::to_string_pretty(&r).unwrap()).unwrap();
        read.validate().unwrap();
        assert_eq!(read.workload.as_ref().unwrap().sha256, r.workload.as_ref().unwrap().sha256);
        assert_eq!(read.workload.unwrap().components["request"]["top_p"], 0.14561174866199742);
    }

    #[test]
    fn one_depth_formatter_reads_the_target_then_the_id_then_the_legacy_prompt() {
        assert_eq!(
            [fmt_depth(512), fmt_depth(4096), fmt_depth(255_878), fmt_depth(513_024)],
            ["512", "4K", "250K", "501K"]
        );
        assert_eq!(fmt_depth(1_048_576), "1024K");
        assert_eq!(fmt_depth(2_054_185), "2006K");
        let mut r = sample();
        let c = r.cells.iter_mut().find(|c| c.kind == CellKind::Prefill).unwrap();
        c.id = "prefill@501k".into();
        c.target_tokens = None;
        c.prompt_tokens_p50 = Some(500_120.0);
        assert_eq!(c.depth_label().as_deref(), Some("501K"));
        c.target_tokens = Some(496_722);
        assert_eq!(c.depth_label().as_deref(), Some("485K"));
        c.id = "prefill".into();
        c.target_tokens = None;
        assert_eq!(c.depth_label().as_deref(), Some("488K"), "the legacy cell falls back to its measured prompt");
        c.kind = CellKind::Floor;
        assert_eq!(c.depth_label(), None);
    }

    #[test]
    fn change_classes_parse_and_serialize() {
        let cases = [
            ("identical", ChangeClass::Identical),
            ("numerics", ChangeClass::Numerics),
            ("kernel", ChangeClass::Kernel),
        ];
        for (s, c) in cases {
            assert_eq!(s.parse::<ChangeClass>().unwrap(), c);
            assert_eq!(c.as_str(), s);
            assert_eq!(serde_json::to_value(c).unwrap(), serde_json::json!(s));
        }
        assert!("other".parse::<ChangeClass>().is_err());
        assert_eq!(ChangeClass::default(), ChangeClass::Identical);
    }

    #[test]
    fn legacy_serve_kit_receipt_schema_is_accepted_on_read() {
        let mut r = sample();
        r.schema = LEGACY_RECEIPT_SCHEMA.into();
        r.validate().unwrap();
        assert!(is_receipt_schema(LEGACY_RECEIPT_SCHEMA));
        assert!(is_receipt_schema(RECEIPT_SCHEMA));
        assert!(!is_receipt_schema("other/receipt/v1"));
    }

    #[test]
    fn credit_parse_cli_and_formatting() {
        let c1 = Credit::parse_cli("@dev (https://example.invalid/org/repo): warp shuffle dequant").unwrap();
        assert_eq!(c1.author, "@dev");
        assert_eq!(c1.repo.as_deref(), Some("https://example.invalid/org/repo"));
        assert_eq!(c1.what, "warp shuffle dequant");
        assert_eq!(c1.short_label(), "@dev (warp shuffle dequant)");
        assert_eq!(c1.markdown_line(), "- [@dev](https://example.invalid/org/repo): warp shuffle dequant");

        let c2 = Credit::parse_cli("Morrowmake: FITQ2 calibration").unwrap();
        assert_eq!(c2.author, "Morrowmake");
        assert_eq!(c2.repo, None);
        assert_eq!(c2.markdown_line(), "- Morrowmake: FITQ2 calibration");

        assert!(Credit::parse_cli("missing colon").is_err());
        assert!(Credit::parse_cli(": empty author").is_err());
        assert!(Credit::parse_cli("author:   ").is_err());
    }

    #[test]
    fn unpublishable_rejects_failed_or_incomplete_kl_reports() {
        let mut r = sample();
        assert!(r.unpublishable().is_empty(), "{:?}", r.unpublishable());
        let mk_kl = |status: Status, top_k: u32, pos: usize, uncov: usize| crate::kl::NamedKl {
            name: "bf16".into(),
            summary: crate::kl::KlSummary {
                status,
                reference_model: "ref".into(),
                reference_label: None,
                candidate_model: "cand".into(),
                candidate_label: None,
                candidate_image_digest: r.recipe.image_digest.clone(),
                corpus_sha256: "sha256:00".into(),
                top_logprobs: top_k,
                thresholds: crate::kl::Thresholds::default(),
                positions: pos,
                uncovered: uncov,
                mean_kl: 0.01,
                p95_kl: 0.02,
                mean_tv: Some(0.02),
                mean_tv_upper: Some(0.025),
                cvar10_tv: Some(0.08),
                cvar10_tv_upper: Some(0.10),
                cvar1_tv: Some(0.18),
                cvar1_tv_upper: Some(0.22),
                answer_nats: Some(0.4),
                mean_retained_mass: Some(0.99),
                mean_tv_tail_bound: Some(0.005),
                top1_agreement: 0.99,
                top5_agreement: 0.99,
                mean_abs_delta_logprob: None,
                high_conf_positions: None,
                high_conf_flips: None,
                margin_conf_positions: None,
                margin_conf_flips: None,
                scored_items: None,
                greedy_preserved_items: None,
                confidence_assessed_items: None,
                confidence_preserved_items: None,
                delta_nll: None,
                exact_vocab: None,
                text_tier: None,
            },
        };
        r.kl_reports = vec![mk_kl(Status::Pass, 20, 100, 0)];
        assert!(r.unpublishable().is_empty(), "{:?}", r.unpublishable());

        r.kl_reports = vec![mk_kl(Status::Fail, 20, 100, 0)];
        assert!(r.unpublishable().iter().any(|w| w.contains("KL report bf16 is FAIL")), "{:?}", r.unpublishable());

        r.kl_reports = vec![mk_kl(Status::Warn, 20, 100, 1)];
        assert!(r.unpublishable().iter().any(|w| w.contains("KL report bf16 is WARN")), "{:?}", r.unpublishable());

        r.kl_reports = vec![mk_kl(Status::Pass, 0, 100, 0)];
        assert!(r.unpublishable().iter().any(|w| w.contains("incomplete coverage")), "{:?}", r.unpublishable());

        // External exact-KL report (exact_vocab = true, top_logprobs = 0, high_conf_positions > 0) stays publishable.
        let mut ext = mk_kl(Status::Pass, 0, 0, 0);
        ext.summary.exact_vocab = Some(true);
        ext.summary.high_conf_positions = Some(400);
        r.kl_reports = vec![ext];
        assert!(r.unpublishable().is_empty(), "{:?}", r.unpublishable());

        // Hand-edited PASS label on a KL report that breaches its own thresholds must still be unpublishable.
        let mut breached = mk_kl(Status::Pass, 20, 100, 0);
        breached.summary.mean_kl = 0.25;
        breached.summary.thresholds.max_kl = Some(0.05);
        r.kl_reports = vec![breached];
        assert!(r.unpublishable().iter().any(|w| w.contains("breaches its thresholds")), "{:?}", r.unpublishable());

        // Same for --max-tv, --max-cvar1-tv, and missing TV when --max-tv is declared.
        let mut breached_tv = mk_kl(Status::Pass, 20, 100, 0);
        breached_tv.summary.mean_tv = Some(0.12);
        breached_tv.summary.thresholds.max_tv = Some(0.05);
        r.kl_reports = vec![breached_tv];
        assert!(r.unpublishable().iter().any(|w| w.contains("breaches its thresholds")), "{:?}", r.unpublishable());

        let mut breached_c1 = mk_kl(Status::Pass, 20, 100, 0);
        breached_c1.summary.cvar1_tv = Some(0.40);
        breached_c1.summary.thresholds.max_cvar1_tv = Some(0.25);
        r.kl_reports = vec![breached_c1];
        assert!(r.unpublishable().iter().any(|w| w.contains("breaches its thresholds")), "{:?}", r.unpublishable());

        let mut missing_tv = mk_kl(Status::Pass, 20, 100, 0);
        missing_tv.summary.mean_tv = None;
        missing_tv.summary.thresholds.max_tv = Some(0.05);
        r.kl_reports = vec![missing_tv];
        assert!(r.unpublishable().iter().any(|w| w.contains("breaches its thresholds")), "{:?}", r.unpublishable());

        // Hand-edited PASS when TV lower bound passes but TV upper bound exceeds --max-tv must still be unpublishable.
        let mut inconclusive_tv = mk_kl(Status::Pass, 20, 100, 0);
        inconclusive_tv.summary.mean_tv = Some(0.0);
        inconclusive_tv.summary.mean_tv_upper = Some(0.10);
        inconclusive_tv.summary.thresholds.max_tv = Some(0.01);
        r.kl_reports = vec![inconclusive_tv];
        assert!(r.unpublishable().iter().any(|w| w.contains("breaches its thresholds")), "{:?}", r.unpublishable());
    }
}
