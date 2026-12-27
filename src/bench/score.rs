//! `sonde-llm score`: a workload objective over completed paired `measure` blocks. It calls [`verdict::verdict`] once
//! for comparability, pairing, voids, the boot design and the PASS gate, then converts each paired shape's request time
//! into saved seconds per baseline request-hour with the exact shape-ID weights of a private `sonde-llm/workload/v1`
//! profile. It is a sibling of `verdict`, never a flag on it, and not a promotion gate.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::pass::round6;
use super::receipt::{CellKind, MeasuredShape, Receipt, ShapeSummary};
use super::verdict::{self, Design, Input, Options, Outcome, Verdict};
use crate::http::round3;
use crate::schema::TOOL_BUILD;
use crate::stats::rule::{Faster, speed_log_ratio};
use crate::stats::{credible_lower, credible_upper, credibly_positive, mean};

pub const WORKLOAD_SCHEMA: &str = "sonde-llm/workload/v1";
pub const SCORE_SCHEMA: &str = "sonde-llm/workload-score/v1";

/// The profile's objective: save time outright, or hold a declared margin against baseline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Objective {
    Improvement,
    Rebase,
}

impl Objective {
    pub fn as_str(self) -> &'static str {
        match self {
            Objective::Improvement => "improvement",
            Objective::Rebase => "rebase",
        }
    }
}

/// A private workload profile: exact [`crate::schema::ShapeConfig::id`] keys, weighted in baseline model-request
/// seconds per baseline request-hour. At concurrency c one baseline hour holds more than 3600 request-seconds, so the
/// weights are not required to sum to 3600; coverage is over the profile's own total.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub schema: String,
    pub name: String,
    pub objective: Objective,
    /// Required and >= 0 for `rebase`; optional (and only validated when present) for `improvement`.
    #[serde(default)]
    pub margin_s_per_request_hour: Option<f64>,
    pub min_coverage: f64,
    /// Shape ID to baseline request-seconds per baseline request-hour. Every weight is finite and > 0.
    pub weights: BTreeMap<String, f64>,
}

impl Profile {
    /// The exact profile bytes, their sha256 and the parsed profile; an unreadable, non-UTF-8 or invalid profile is an
    /// error (exit 2), never a number.
    pub fn read(path: &Path) -> Result<(Profile, Vec<u8>, String), String> {
        let bytes = std::fs::read(path).map_err(|e| format!("--workload {}: {e}", path.display()))?;
        let text =
            std::str::from_utf8(&bytes).map_err(|e| format!("--workload {} is not UTF-8: {e}", path.display()))?;
        let profile: Profile = serde_json::from_str(text).map_err(|e| format!("--workload {}: {e}", path.display()))?;
        profile.validate().map_err(|e| format!("--workload {}: {e}", path.display()))?;
        let sha256 = sha256_bytes(&bytes);
        Ok((profile, bytes, sha256))
    }

    /// The schema tag, a non-empty name, a non-empty weight map of finite positive weights with a positive total, a
    /// coverage fraction in [0, 1], and a margin: required and >= 0 for `rebase`, optional for `improvement`.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != WORKLOAD_SCHEMA {
            return Err(format!("workload schema {:?}, expected {WORKLOAD_SCHEMA:?}", self.schema));
        }
        if self.name.trim().is_empty() {
            return Err("workload name must be non-empty".into());
        }
        if self.weights.is_empty() {
            return Err("workload weights must not be empty".into());
        }
        if let Some((id, _)) = self.weights.iter().find(|(id, _)| id.trim().is_empty()) {
            return Err(format!("workload weight id {id:?} must be non-empty"));
        }
        if let Some((id, w)) = self.weights.iter().find(|(_, w)| !(w.is_finite() && **w > 0.0)) {
            return Err(format!("workload weight {id:?} must be a finite number > 0, not {w}"));
        }
        let total = self.total_weight();
        if !(total.is_finite() && total > 0.0) {
            return Err("the workload weights must have a positive finite total".into());
        }
        if !(self.min_coverage.is_finite() && (0.0..=1.0).contains(&self.min_coverage)) {
            return Err(format!("workload min_coverage must be in [0, 1], not {}", self.min_coverage));
        }
        match (self.objective, self.margin_s_per_request_hour) {
            (Objective::Improvement, Some(m)) if !(m.is_finite() && m >= 0.0) => {
                return Err(format!("workload margin_s_per_request_hour must be finite and >= 0, not {m}"));
            }
            (Objective::Improvement, _) => {}
            (Objective::Rebase, Some(m)) if m.is_finite() && m >= 0.0 => {}
            (Objective::Rebase, Some(m)) => {
                return Err(format!("workload margin_s_per_request_hour must be finite and >= 0, not {m}"));
            }
            (Objective::Rebase, None) => {
                return Err("a rebase workload needs margin_s_per_request_hour".into());
            }
        }
        Ok(())
    }

    pub fn total_weight(&self) -> f64 {
        self.weights.values().sum()
    }
}

/// The exact bytes' sha256, `sha256:<hex>`: the profile's and every block receipt's audit hash.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    format!("sha256:{}", hex::encode(Sha256::digest(bytes)))
}

/// Printed in every result: the score is a speed objective, not a promotion gate.
pub const SCOPE: &str = "Speed objective over completed paired measure blocks. It is not a promotion gate: it does not \
read daily acceptance, qualify, serving, tail-latency or capacity gates, and it cannot turn a non-PASS verdict into a \
score PASS.";
/// The gates a score never reads, named in every result.
pub const GATES_NOT_READ: [&str; 5] = ["daily acceptance", "qualify", "serving", "tail latency", "capacity"];
/// What "declared before the run" can mean to a tool that reads the profile at score time.
pub const RETROSPECTIVE: &str = "The profile is read when score runs: this tool cannot prove it predates the \
measurements. It is frozen at this invocation, and the receipt records its exact bytes and sha256.";

/// How the blocks were named and what the audit hashes are.
#[derive(Debug, Clone)]
pub struct Meta {
    /// `blocks`, `run-dir` or `qualify`.
    pub mode: String,
    /// One per [`Input`], in the same order: the file bytes' sha256 and the receipt's audit fields.
    pub files: Vec<BlockFile>,
    /// The `--workload` path as given.
    pub profile_source: String,
    /// The exact profile bytes' sha256.
    pub profile_sha256: String,
}

/// A block file's audit record: its bytes' sha256 (not the measurement fingerprint) and the receipt's own digests.
#[derive(Debug, Clone)]
pub struct BlockFile {
    pub path: String,
    pub sha256: String,
    pub workload_sha256: Option<String>,
    pub prompt_set_sha256: Option<String>,
}

/// A receipt named for `not_decidable`, with the arm it was offered as (when known).
#[derive(Debug, Clone)]
pub struct ReceiptFile {
    pub path: String,
    pub sha256: String,
    pub arm: Option<String>,
    pub receipt: Receipt,
}

/// The score's single decision, with its own exit map (never [`Outcome::exit_code`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    Decided,
    NotMet,
    Covered,
    Blocked,
    Insufficient,
    NotDecidable,
}

impl Decision {
    pub fn as_str(self) -> &'static str {
        match self {
            Decision::Decided => "decided",
            Decision::NotMet => "not_met",
            Decision::Covered => "covered",
            Decision::Blocked => "blocked",
            Decision::Insufficient => "insufficient",
            Decision::NotDecidable => "not_decidable",
        }
    }

    pub fn exit_code(self) -> i32 {
        match self {
            Decision::Decided => 0,
            Decision::NotMet | Decision::Covered | Decision::Blocked | Decision::Insufficient => 1,
            Decision::NotDecidable => 2,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ScoreOutput {
    pub schema: String,
    pub tool_build: String,
    /// The only clock field; deterministic tests pass it frozen.
    pub created_utc: String,
    pub scope: String,
    pub gates_not_read: Vec<String>,
    pub profile: ProfileRecord,
    pub inputs: InputsRecord,
    pub coverage: Option<CoverageRecord>,
    pub modeled: Option<ModeledRecord>,
    pub buckets: Vec<BucketRecord>,
    pub score: Option<ScoreRecord>,
    pub decision: Decision,
    pub decision_reasons: Vec<String>,
    /// Usable pairs < 2, even when a verdict block outranks the `insufficient` decision.
    pub insufficient: bool,
    pub retrospective: String,
    pub reweighted_from: Option<String>,
    pub not_decidable: Option<NotDecidable>,
    pub next: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProfileRecord {
    pub sha256: String,
    pub name: String,
    pub objective: String,
    pub margin_s_per_request_hour: Option<f64>,
    pub min_coverage: f64,
    pub bytes_file: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct InputsRecord {
    pub base: String,
    pub candidate: String,
    pub mode: String,
    pub pairs: usize,
    pub pairs_used: usize,
    pub pairs_dropped: Vec<DroppedPair>,
    pub blocks: Vec<BlockRecord>,
    pub verdict: Option<VerdictRecord>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DroppedPair {
    pub index: usize,
    pub shape: String,
    pub arm: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct BlockRecord {
    pub path: String,
    pub sha256: String,
    pub tool_build: Option<String>,
    pub workload_sha256: Option<String>,
    pub prompt_set_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct VerdictRecord {
    pub outcome: String,
    pub reasons: Vec<String>,
    pub warnings: Vec<String>,
    pub design: String,
    /// The verdict's own exit code, for reference; the score's process exit is [`Decision::exit_code`].
    pub exit: i32,
}

#[derive(Debug, Clone, Serialize)]
pub struct CoverageRecord {
    pub total_weight: f64,
    pub covered_weight: f64,
    pub share: f64,
    pub status: String,
    pub uncovered_shapes: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModeledRecord {
    /// Modeled covered shapes over covered shapes, by count (never a float equality).
    pub share: f64,
    pub decode_in_window_shapes: Vec<String>,
    pub note: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct BucketRecord {
    pub shape: String,
    pub weight: f64,
    /// `covered`, `modeled` or `unsupported`.
    pub status: String,
    pub reason: Option<String>,
    pub n: usize,
    pub answer_tokens: Option<u64>,
    pub context_tokens: Option<u64>,
    pub prompt_tokens_p50: Option<f64>,
    pub decode_in_window: Option<bool>,
    pub skip_steps: Option<usize>,
    pub tail_share: Option<f64>,
    #[serde(rename = "base_T")]
    pub base_t: Option<f64>,
    #[serde(rename = "candidate_T")]
    pub candidate_t: Option<f64>,
    /// Per usable pair, in pair order.
    pub d_b: Vec<f64>,
    pub mean_d_b: Option<f64>,
    pub saved_fraction: Option<f64>,
    pub saved_s_per_request_hour: Option<f64>,
    pub lower_bound: Option<f64>,
    pub credible_positive: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ScoreRecord {
    pub covered_saved_s_per_request_hour: Option<f64>,
    pub lower_bound: Option<f64>,
    pub upper_bound: Option<f64>,
    pub credible_positive: Option<bool>,
    /// Uncertainty is always paired-only; a one-boot-per-arm interval also excludes the verdict's boot floor.
    pub paired_only: bool,
    pub boot_floor_excluded: bool,
    /// The verdict was not PASS: the point estimate is a speed reading, never an objective decision.
    pub speed_only: bool,
    pub biggest_contributor: Option<Contributor>,
    pub regressions: Vec<String>,
    /// The objective's own test on the interval (the decision's `objective_pass`), copied so a reader never recomputes
    /// it; null without usable pairs.
    pub objective_met: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Contributor {
    pub shape: String,
    pub saved_s_per_request_hour: f64,
    /// `gain` or `loss`.
    pub sign: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct NotDecidable {
    pub reasons: Vec<String>,
    pub readable_cells: Vec<ReadableCell>,
    pub unreadable: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReadableCell {
    pub arm: Option<String>,
    pub id: String,
    pub kind: CellKind,
    pub concurrency: u32,
    pub decode_tok_s_p50: Option<f64>,
    pub ttft_s_p50: Option<f64>,
}

/// The score for paired measure blocks: calls [`verdict::verdict`] once for comparability, pairing, voids, boot design
/// and the gate, then weighs each covered shape's measured request time by its exact profile weight.
pub fn score(
    inputs: &[Input],
    opts: &Options,
    profile: &Profile,
    meta: &Meta,
    created_utc: &str,
) -> Result<ScoreOutput, String> {
    let v = verdict::verdict(inputs, opts)?;
    let pairs = v.pairs;
    let base_arm = arm_order(inputs, &v.base.label);
    let cand_arm = arm_order(inputs, &v.candidate.label);

    let mut supported: Vec<Supported> = Vec::new();
    let mut uncovered: Vec<Uncovered> = Vec::new();
    for (id, weight) in &profile.weights {
        let Some(sv) = v.shapes.iter().find(|s| s.id == *id) else {
            uncovered.push(Uncovered { id: id.clone(), reason: "not measured in these blocks".into() });
            continue;
        };
        let void_base: Vec<usize> = sv.void.base.iter().map(|&k| k as usize).collect();
        let void_cand: Vec<usize> = sv.void.candidate.iter().map(|&k| k as usize).collect();
        let live: Vec<usize> = (0..pairs).filter(|k| !void_base.contains(k) && !void_cand.contains(k)).collect();
        if live.is_empty() {
            uncovered
                .push(Uncovered { id: id.clone(), reason: "void in every pair, so no pair carries fixed work".into() });
            continue;
        }
        let Some(first) = base_arm.first().and_then(|i| i.block.shape(id)) else {
            uncovered.push(Uncovered { id: id.clone(), reason: "not measured in every block".into() });
            continue;
        };
        let answer_tokens = first.shape.answer_tokens;
        let (mut base_t, mut cand_t, mut d_by_pair) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
        let mut failure = None;
        for &k in &live {
            let bm = base_arm.get(k).and_then(|i| i.block.shape(id));
            let cm = cand_arm.get(k).and_then(|i| i.block.shape(id));
            let (Some(bm), Some(cm)) = (bm, cm) else {
                failure = Some(format!("pair {k} does not carry shape {id} in both arms"));
                break;
            };
            if let Err(e) = fixed_work(bm, answer_tokens) {
                failure = Some(format!("pair {k}, base arm: {e}"));
                break;
            }
            if let Err(e) = fixed_work(cm, answer_tokens) {
                failure = Some(format!("pair {k}, candidate arm: {e}"));
                break;
            }
            let (bt, ct) = (
                request_time(bm.summary.as_ref().expect("fixed_work checked the summary"), answer_tokens),
                request_time(cm.summary.as_ref().expect("fixed_work checked the summary"), answer_tokens),
            );
            let Some(d) = speed_log_ratio(bt, ct, Faster::Lower) else {
                failure = Some(format!("pair {k}: request times {bt} and {ct} cannot be compared"));
                break;
            };
            base_t.insert(k, bt);
            cand_t.insert(k, ct);
            d_by_pair.insert(k, d);
        }
        if let Some(reason) = failure {
            uncovered.push(Uncovered { id: id.clone(), reason });
            continue;
        }
        supported.push(Supported {
            id: id.clone(),
            weight: *weight,
            live,
            void_base,
            void_cand,
            base_t,
            cand_t,
            d_by_pair,
        });
    }

    // The weight vector never changes between pairs: a pair is dropped whole when any covered shape is void in either
    // arm. With no supported shape there is nothing to drop.
    let usable: Vec<usize> = if supported.is_empty() {
        (0..pairs).collect()
    } else {
        let mut set: BTreeSet<usize> = (0..pairs).collect();
        for s in &supported {
            for k in 0..pairs {
                if !s.live.contains(&k) {
                    set.remove(&k);
                }
            }
        }
        set.into_iter().collect()
    };
    let mut pairs_dropped = Vec::new();
    for k in 0..pairs {
        if usable.contains(&k) {
            continue;
        }
        for s in &supported {
            if s.void_base.contains(&k) {
                pairs_dropped.push(DroppedPair { index: k, shape: s.id.clone(), arm: v.base.label.clone() });
            }
            if s.void_cand.contains(&k) {
                pairs_dropped.push(DroppedPair { index: k, shape: s.id.clone(), arm: v.candidate.label.clone() });
            }
        }
    }
    pairs_dropped
        .sort_by(|a, b| a.index.cmp(&b.index).then_with(|| a.shape.cmp(&b.shape)).then_with(|| a.arm.cmp(&b.arm)));

    let mut s_series = vec![0.0; usable.len()];
    for s in &supported {
        for (i, &k) in usable.iter().enumerate() {
            if let Some(d) = s.d_by_pair.get(&k) {
                s_series[i] += s.weight * (1.0 - (-d).exp());
            }
        }
    }

    let mut buckets = Vec::new();
    // The displayed per-shape saved seconds, summed for the headline so the table reconciles to its own digits.
    let mut bucket_saved = Vec::new();
    let mut saved_by_shape: BTreeMap<String, f64> = BTreeMap::new();
    let mut best: Option<(String, f64)> = None;
    let mut modeled_ids = Vec::new();
    let mut regressions = Vec::new();
    for (id, weight) in &profile.weights {
        let sup = supported.iter().find(|s| &s.id == id);
        let unc = uncovered.iter().find(|u| &u.id == id);
        let measured = base_arm.first().and_then(|i| i.block.shape(id));
        let mut bucket = BucketRecord {
            shape: id.clone(),
            weight: *weight,
            status: "unsupported".into(),
            reason: None,
            n: 0,
            answer_tokens: measured.map(|m| m.shape.answer_tokens),
            context_tokens: measured.map(|m| m.shape.context_tokens),
            prompt_tokens_p50: measured.and_then(|m| m.prompt_tokens_p50),
            decode_in_window: measured.and_then(|m| m.summary.as_ref().map(|s| s.decode_in_window)),
            skip_steps: measured.map(|_| base_arm[0].block.skip_steps),
            tail_share: measured.and_then(|m| m.summary.as_ref().map(|s| s.tail_share)),
            base_t: None,
            candidate_t: None,
            d_b: Vec::new(),
            mean_d_b: None,
            saved_fraction: None,
            saved_s_per_request_hour: None,
            lower_bound: None,
            credible_positive: None,
        };
        if let Some(s) = sup {
            let d_pairs: Vec<f64> = usable.iter().filter_map(|k| s.d_by_pair.get(k).copied()).collect();
            let terms: Vec<f64> = d_pairs.iter().map(|d| s.weight * (1.0 - (-d).exp())).collect();
            let base_ts: Vec<f64> = usable.iter().filter_map(|k| s.base_t.get(k).copied()).collect();
            let cand_ts: Vec<f64> = usable.iter().filter_map(|k| s.cand_t.get(k).copied()).collect();
            bucket.n = d_pairs.len();
            bucket.base_t = mean(&base_ts).map(round3);
            bucket.candidate_t = mean(&cand_ts).map(round3);
            bucket.d_b = d_pairs.iter().map(|d| round6(*d)).collect();
            bucket.mean_d_b = mean(&d_pairs).map(round6);
            bucket.saved_fraction = mean(&d_pairs.iter().map(|d| 1.0 - (-d).exp()).collect::<Vec<_>>()).map(round6);
            bucket.saved_s_per_request_hour = mean(&terms).map(round3);
            bucket.lower_bound = credible_lower(&terms).map(round3);
            bucket.credible_positive = credibly_positive(&terms);
            if bucket.decode_in_window == Some(true) {
                bucket.status = "modeled".into();
                bucket.reason =
                    Some("decode_in_window=true: the decode term models the whole answer at the window rate".into());
                modeled_ids.push(id.clone());
            } else {
                bucket.status = "covered".into();
            }
            if let Some(saved) = bucket.saved_s_per_request_hour {
                bucket_saved.push(saved);
                saved_by_shape.insert(id.clone(), saved);
                if best.as_ref().is_none_or(|(_, b)| saved.abs() > b.abs()) {
                    best = Some((id.clone(), saved));
                }
            }
            let negated: Vec<f64> = d_pairs.iter().map(|d| -d).collect();
            if credibly_positive(&negated) == Some(true) {
                regressions.push(id.clone());
            }
        } else {
            bucket.reason = Some(unc.map(|u| u.reason.clone()).unwrap_or_else(|| "not measured".into()));
        }
        buckets.push(bucket);
    }

    let total_weight = profile.total_weight();
    let covered_weight = supported.iter().map(|s| s.weight).sum::<f64>();
    let share = covered_weight / total_weight;
    let uncovered_shapes: Vec<String> = uncovered.iter().map(|u| u.id.clone()).collect();
    let coverage = CoverageRecord {
        total_weight,
        covered_weight,
        share: round6(share),
        status: if uncovered.is_empty() { "complete" } else { "partial" }.into(),
        uncovered_shapes,
    };
    let modeled = ModeledRecord {
        share: round6(if supported.is_empty() { 0.0 } else { modeled_ids.len() as f64 / supported.len() as f64 }),
        decode_in_window_shapes: modeled_ids.clone(),
        note: "a modeled decode term is applied to the full answer length; any modeled shape prevents a decided \
               objective, whichever weight it carries"
            .into(),
    };

    let lower_raw = credible_lower(&s_series);
    let credible_positive = credibly_positive(&s_series);
    let objective_pass = match profile.objective {
        Objective::Improvement => credible_positive == Some(true),
        Objective::Rebase => lower_raw.is_some_and(|l| l >= -profile.margin_s_per_request_hour.unwrap_or(0.0)),
    };
    // The headline is the sum of the displayed per-shape saved seconds: the same estimator as mean(s_i), rounded once
    // per shape, so every row adds up to it.
    let headline = (!usable.is_empty()).then(|| bucket_saved.iter().sum::<f64>());
    let biggest_contributor = best.map(|(shape, saved)| Contributor {
        shape,
        saved_s_per_request_hour: saved,
        sign: if saved >= 0.0 { "gain" } else { "loss" }.into(),
    });
    let score_record = ScoreRecord {
        covered_saved_s_per_request_hour: headline,
        lower_bound: lower_raw.map(round3),
        upper_bound: credible_upper(&s_series).map(round3),
        credible_positive,
        paired_only: true,
        boot_floor_excluded: v.design == Design::OneBootPerArm,
        speed_only: v.outcome != Outcome::Pass,
        biggest_contributor,
        regressions: regressions.clone(),
        objective_met: (!usable.is_empty()).then_some(objective_pass),
    };

    let complete = uncovered.is_empty();
    let modeled_any = !modeled_ids.is_empty();
    let same_boot = v.design == Design::SameBoot;
    let insufficient = usable.len() < 2;
    let decision = if v.outcome != Outcome::Pass {
        Decision::Blocked
    } else if insufficient {
        Decision::Insufficient
    } else if !complete || modeled_any || !same_boot {
        // A partial profile, a modeled decode term or a one-boot-per-arm interval is never the full objective.
        Decision::Covered
    } else if objective_pass && regressions.is_empty() {
        Decision::Decided
    } else {
        Decision::NotMet
    };
    let decision_reasons = reasons_for(
        decision,
        &v,
        usable.len(),
        &coverage,
        &modeled,
        &regressions,
        &saved_by_shape,
        objective_pass,
        profile.objective,
        lower_raw,
    );
    let next = next_line(&v, decision, profile, &coverage, &regressions, &modeled);

    let blocks = inputs.iter().zip(&meta.files).map(|(i, f)| block_record(f, i)).collect::<Vec<_>>();
    Ok(ScoreOutput {
        schema: SCORE_SCHEMA.into(),
        tool_build: TOOL_BUILD.into(),
        created_utc: created_utc.into(),
        scope: SCOPE.into(),
        gates_not_read: GATES_NOT_READ.iter().map(|s| (*s).to_string()).collect(),
        profile: profile_record(profile, meta),
        inputs: InputsRecord {
            base: v.base.label.clone(),
            candidate: v.candidate.label.clone(),
            mode: meta.mode.clone(),
            pairs,
            pairs_used: usable.len(),
            pairs_dropped,
            blocks,
            verdict: Some(VerdictRecord {
                outcome: v.outcome.as_str().into(),
                reasons: v.reasons.clone(),
                warnings: v.warnings.clone(),
                design: design_str(v.design).into(),
                exit: outcome_exit(v.outcome),
            }),
        },
        coverage: Some(coverage),
        modeled: Some(modeled),
        buckets,
        score: Some(score_record),
        decision,
        decision_reasons,
        insufficient,
        retrospective: RETROSPECTIVE.into(),
        reweighted_from: None,
        not_decidable: None,
        next,
    })
}

/// Two non-measure receipts (the old `qualify` path): no verdict can run, so the result is first-class `not_decidable`
/// with what is readable and what is not.
pub fn not_decidable(
    receipts: &[ReceiptFile],
    base: &str,
    candidate: &str,
    profile: &Profile,
    meta: &Meta,
    created_utc: &str,
) -> ScoreOutput {
    let mut reasons = Vec::new();
    for r in receipts.iter().filter(|r| r.receipt.measure.is_none()) {
        reasons.push(format!("{}: a {} receipt, not a measure block", r.path, r.receipt.mode));
    }
    reasons.push(
        "no paired measure blocks: no pairs, fixed-work answer lengths, shape and prompt hashes, comparability or \
         verdict"
            .into(),
    );
    let mut readable_cells: Vec<ReadableCell> = receipts
        .iter()
        .flat_map(|r| {
            r.receipt.cells.iter().map(move |c| ReadableCell {
                arm: r.arm.clone(),
                id: c.id.clone(),
                kind: c.kind,
                concurrency: c.concurrency,
                decode_tok_s_p50: c.decode_tok_s_p50,
                ttft_s_p50: c.ttft_s_p50,
            })
        })
        .collect();
    readable_cells.sort_by(|a, b| a.arm.cmp(&b.arm).then_with(|| a.id.cmp(&b.id)));
    let blocks = receipts
        .iter()
        .map(|r| BlockRecord {
            path: r.path.clone(),
            sha256: r.sha256.clone(),
            tool_build: r.receipt.tool_build.clone(),
            workload_sha256: r.receipt.workload.as_ref().map(|w| w.sha256.clone()),
            prompt_set_sha256: r.receipt.prompt_set.as_ref().map(|p| p.sha256.clone()),
        })
        .collect();
    ScoreOutput {
        schema: SCORE_SCHEMA.into(),
        tool_build: TOOL_BUILD.into(),
        created_utc: created_utc.into(),
        scope: SCOPE.into(),
        gates_not_read: GATES_NOT_READ.iter().map(|s| (*s).to_string()).collect(),
        profile: profile_record(profile, meta),
        inputs: InputsRecord {
            base: base.into(),
            candidate: candidate.into(),
            mode: meta.mode.clone(),
            pairs: 0,
            pairs_used: 0,
            pairs_dropped: Vec::new(),
            blocks,
            verdict: None,
        },
        coverage: None,
        modeled: None,
        buckets: Vec::new(),
        score: None,
        decision: Decision::NotDecidable,
        decision_reasons: reasons.clone(),
        insufficient: false,
        retrospective: RETROSPECTIVE.into(),
        reweighted_from: None,
        not_decidable: Some(NotDecidable {
            reasons,
            readable_cells,
            unreadable: [
                "measure block",
                "pairs",
                "answer lengths",
                "shape and prompt hashes",
                "comparability",
                "verdict",
            ]
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        }),
        next: "produce paired measure blocks for these shapes".into(),
    }
}

struct Supported {
    id: String,
    weight: f64,
    live: Vec<usize>,
    void_base: Vec<usize>,
    void_cand: Vec<usize>,
    base_t: BTreeMap<usize, f64>,
    cand_t: BTreeMap<usize, f64>,
    d_by_pair: BTreeMap<usize, f64>,
}

struct Uncovered {
    id: String,
    reason: String,
}

/// One arm's blocks in block-index order, the order [`verdict::verdict`] pairs them in.
fn arm_order<'a>(inputs: &'a [Input], label: &str) -> Vec<&'a Input> {
    let mut arm: Vec<&Input> = inputs.iter().filter(|i| i.block.arm == label).collect();
    arm.sort_by_key(|i| i.block.block);
    arm
}

/// Fixed work is proven only when the summary exists, every timed pass generated exactly the shape's per-stream
/// `answer_tokens` once per concurrent stream, and the shape's TTFT and decode are positive finite.
fn fixed_work(m: &MeasuredShape, answer_tokens: u64) -> Result<(), String> {
    let Some(s) = m.summary.as_ref() else {
        return Err("no summary".into());
    };
    if !(s.ttft_s_p50.is_finite() && s.ttft_s_p50 > 0.0) {
        return Err(format!("ttft_s_p50 {} is not positive finite", s.ttft_s_p50));
    }
    if !(s.decode_tok_s.is_finite() && s.decode_tok_s > 0.0) {
        return Err(format!("decode_tok_s {} is not positive finite", s.decode_tok_s));
    }
    if m.passes.is_empty() {
        return Err("no timed pass".into());
    }
    let expected = answer_tokens.saturating_mul(m.shape.concurrency as u64);
    for p in &m.passes {
        let Some(stats) = p.stats.as_ref() else {
            return Err(format!("timed pass {} has no statistics", p.index));
        };
        if stats.gen_tokens != expected {
            return Err(format!(
                "timed pass {} generated {} tokens, not the shape's fixed {} ({} x {} streams)",
                p.index, stats.gen_tokens, expected, answer_tokens, m.shape.concurrency
            ));
        }
    }
    Ok(())
}

/// `T = ttft_s_p50 + answer_tokens / decode_tok_s`: TTFT and decode are exclusive, with no aggregate mixed in.
fn request_time(s: &ShapeSummary, answer_tokens: u64) -> f64 {
    s.ttft_s_p50 + answer_tokens as f64 / s.decode_tok_s
}

fn profile_record(profile: &Profile, meta: &Meta) -> ProfileRecord {
    ProfileRecord {
        sha256: meta.profile_sha256.clone(),
        name: profile.name.clone(),
        objective: profile.objective.as_str().into(),
        margin_s_per_request_hour: profile.margin_s_per_request_hour,
        min_coverage: profile.min_coverage,
        bytes_file: meta.profile_source.clone(),
    }
}

fn block_record(file: &BlockFile, input: &Input) -> BlockRecord {
    BlockRecord {
        path: file.path.clone(),
        sha256: file.sha256.clone(),
        tool_build: input.tool_build.clone(),
        workload_sha256: file.workload_sha256.clone(),
        prompt_set_sha256: file.prompt_set_sha256.clone(),
    }
}

fn design_str(design: Design) -> &'static str {
    match design {
        Design::SameBoot => "same_boot",
        Design::OneBootPerArm => "one_boot_per_arm",
    }
}

/// The verdict's own exit, quoted for reference only; the score never returns it.
fn outcome_exit(outcome: Outcome) -> i32 {
    match outcome {
        Outcome::Pass => 0,
        Outcome::Fail | Outcome::Void => 1,
        Outcome::More => 3,
    }
}

#[allow(clippy::too_many_arguments)]
fn reasons_for(
    decision: Decision,
    v: &Verdict,
    usable: usize,
    coverage: &CoverageRecord,
    modeled: &ModeledRecord,
    regressions: &[String],
    saved_by_shape: &BTreeMap<String, f64>,
    objective_pass: bool,
    objective: Objective,
    lower: Option<f64>,
) -> Vec<String> {
    let mut reasons = Vec::new();
    match decision {
        Decision::Blocked => {
            reasons.push(if v.reasons.is_empty() {
                format!("verdict {}", v.outcome.as_str())
            } else {
                format!("verdict {}: {}", v.outcome.as_str(), v.reasons.join("; "))
            });
            if usable < 2 {
                reasons.push(format!("insufficient: {usable} usable pair(s); a paired interval needs at least 2"));
            }
            if !coverage.uncovered_shapes.is_empty() {
                reasons.push(format!(
                    "partial coverage: {:.1}% of the profile's weight; uncovered {}",
                    coverage.share * 100.0,
                    coverage.uncovered_shapes.join(", ")
                ));
            }
            if !modeled.decode_in_window_shapes.is_empty() {
                reasons.push(format!("modeled decode: {}", modeled.decode_in_window_shapes.join(", ")));
            }
        }
        Decision::Insufficient => {
            reasons.push(format!("insufficient: {usable} usable pair(s); a paired interval needs at least 2"));
        }
        Decision::Covered => {
            if !coverage.uncovered_shapes.is_empty() {
                reasons.push(format!(
                    "partial coverage: {:.1}% of the profile's weight; uncovered {}",
                    coverage.share * 100.0,
                    coverage.uncovered_shapes.join(", ")
                ));
            }
            if !modeled.decode_in_window_shapes.is_empty() {
                reasons.push(format!("modeled decode: {}", modeled.decode_in_window_shapes.join(", ")));
            }
            if v.design == Design::OneBootPerArm {
                reasons.push(
                    "one boot per arm: the interval is paired-only, excludes the boot floor and cannot decide the \
                     objective"
                        .into(),
                );
            }
        }
        Decision::NotMet => {
            if objective_pass {
                reasons.push("objective met on the net, but a covered shape regressed".into());
            } else {
                reasons.push(match objective {
                    Objective::Improvement => format!(
                        "objective not met: the improvement lower bound is {} s/request-hour, not above 0",
                        num(lower)
                    ),
                    Objective::Rebase => format!(
                        "objective not met: the lower bound is {} s/request-hour, below the declared margin",
                        num(lower)
                    ),
                });
            }
            for id in regressions {
                reasons.push(format!("regression in {id}: {} s/request-hour", num(saved_by_shape.get(id).copied())));
            }
        }
        Decision::Decided => reasons.push(
            "verdict PASS, full coverage, no modeled decode, same boot, no covered regression and the objective met"
                .into(),
        ),
        Decision::NotDecidable => {}
    }
    reasons
}

fn next_line(
    v: &Verdict,
    decision: Decision,
    profile: &Profile,
    coverage: &CoverageRecord,
    regressions: &[String],
    modeled: &ModeledRecord,
) -> String {
    if v.outcome != Outcome::Pass {
        if v.design == Design::OneBootPerArm {
            return "no further pair under this design; re-measure both arms on one boot".into();
        }
        return match &v.next {
            Some(next) => format!("block {}: measure {}", next.block, next.arms.join(", then ")),
            None => format!("stop: verdict {}", v.outcome.as_str()),
        };
    }
    match decision {
        Decision::Insufficient => "one more pair".into(),
        Decision::Covered => {
            if !coverage.uncovered_shapes.is_empty() {
                let mut missing: Vec<(&String, f64)> = coverage
                    .uncovered_shapes
                    .iter()
                    .map(|id| (id, profile.weights.get(id).copied().unwrap_or(0.0)))
                    .collect();
                missing.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
                let (id, weight) = missing[0];
                return format!("measure {id} (weight {weight:.3} s/request-hour) or remove it from the profile");
            }
            if !modeled.decode_in_window_shapes.is_empty() {
                let mut shapes: Vec<(&String, f64)> = modeled
                    .decode_in_window_shapes
                    .iter()
                    .map(|id| (id, profile.weights.get(id).copied().unwrap_or(0.0)))
                    .collect();
                shapes.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
                return format!("measure {} with whole-stream decode (decode_in_window=false)", shapes[0].0);
            }
            "re-measure both arms on one boot".into()
        }
        Decision::NotMet => match regressions.first() {
            Some(id) => format!("stop: regression in {id}"),
            None => "one more pair".into(),
        },
        Decision::Decided => "stop: objective met".into(),
        Decision::Blocked | Decision::NotDecidable => unreachable!("handled above"),
    }
}

/// One float for a line of prose; an absent number is an em dash.
fn num(v: Option<f64>) -> String {
    v.map_or_else(|| "—".into(), |x| format!("{x:.3}"))
}

fn cell_kind_str(kind: CellKind) -> &'static str {
    match kind {
        CellKind::Floor => "floor",
        CellKind::FloorDeep => "floor-deep",
        CellKind::FloorLong => "floor-long",
        CellKind::Ceiling => "ceiling",
        CellKind::Prefill => "prefill",
    }
}

/// The terminal summary.
pub fn terminal(out: &ScoreOutput) -> String {
    let mut s = format!("score: {} (exit {})\n", out.decision.as_str(), out.decision.exit_code());
    if let Some(score) = &out.score {
        s.push_str(&format!(
            "saved: {} s/request-hour over {:.1}% of the profile's weight; paired-only interval [{}, {}]\n",
            num(score.covered_saved_s_per_request_hour),
            out.coverage.as_ref().map_or(0.0, |c| c.share) * 100.0,
            num(score.lower_bound),
            num(score.upper_bound)
        ));
        if let Some(c) = &score.biggest_contributor {
            s.push_str(&format!(
                "biggest contributor: {} {} s/request-hour ({})\n",
                c.shape,
                num(Some(c.saved_s_per_request_hour)),
                c.sign
            ));
        }
        if !score.regressions.is_empty() {
            s.push_str(&format!("regressions: {}\n", score.regressions.join(", ")));
        }
    } else {
        s.push_str("score: not decidable\n");
    }
    for b in &out.buckets {
        s.push_str(&format!(
            "{:16} weight {:>10.3} {:>9} n={} saved {} s/request-hour\n",
            b.shape,
            b.weight,
            b.status,
            b.n,
            num(b.saved_s_per_request_hour)
        ));
    }
    for r in &out.decision_reasons {
        s.push_str(&format!("reason: {r}\n"));
    }
    s.push_str(&format!("next: {}\n", out.next));
    s
}

/// The Markdown receipt: the same fields as the JSON, deterministic and sorted by shape ID.
pub fn to_markdown(out: &ScoreOutput) -> String {
    let mut s = format!("# Workload score\n\nSchema `{}`.\n\n{}\n\n", out.schema, out.scope);
    s.push_str(&format!("Gates not read: {}.\n\n", out.gates_not_read.join(", ")));
    s.push_str(&format!(
        "Profile `{}` ({}): objective {}, margin {}, min_coverage {}.\n\n",
        out.profile.name,
        out.profile.sha256,
        out.profile.objective,
        num(out.profile.margin_s_per_request_hour),
        out.profile.min_coverage
    ));
    s.push_str(&format!("**decision:** `{}`\n\n", out.decision.as_str()));
    for r in &out.decision_reasons {
        s.push_str(&format!("- {r}\n"));
    }
    s.push('\n');
    if let Some(c) = &out.coverage {
        s.push_str(&format!(
            "Coverage: {:.1}% ({:.3} of {:.3} request-seconds per request-hour), {}; uncovered: {}.\n\n",
            c.share * 100.0,
            c.covered_weight,
            c.total_weight,
            c.status,
            if c.uncovered_shapes.is_empty() { "none".to_string() } else { c.uncovered_shapes.join(", ") }
        ));
    }
    if let Some(m) = &out.modeled {
        s.push_str(&format!(
            "Modeled decode: {:.1}% ({}). {}\n\n",
            m.share * 100.0,
            if m.decode_in_window_shapes.is_empty() {
                "none".to_string()
            } else {
                m.decode_in_window_shapes.join(", ")
            },
            m.note
        ));
    }
    if let Some(score) = &out.score {
        s.push_str(&format!(
            "Saved{}: {} s/request-hour; one-sided interval [{}, {}]; credible positive: {}; regressions: {}.\n\n",
            if score.speed_only { " (speed only; no objective decision)" } else { "" },
            num(score.covered_saved_s_per_request_hour),
            num(score.lower_bound),
            num(score.upper_bound),
            score.credible_positive.map_or("—".into(), |b| b.to_string()),
            if score.regressions.is_empty() { "none".to_string() } else { score.regressions.join(", ") }
        ));
        if let Some(c) = &score.biggest_contributor {
            s.push_str(&format!(
                "Biggest contributor: {} ({}, {} s/request-hour).\n\n",
                c.shape,
                c.sign,
                num(Some(c.saved_s_per_request_hour))
            ));
        }
    }
    if !out.buckets.is_empty() {
        s.push_str(
            "| shape | weight | status | n | answer | context | base T | candidate T | mean d | saved fraction | \
             saved s/request-hour | lower bound | credible positive |\n",
        );
        s.push_str("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
        for b in &out.buckets {
            s.push_str(&format!(
                "| {} | {:.3} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                b.shape,
                b.weight,
                b.status,
                b.n,
                opt_u64(b.answer_tokens),
                opt_u64(b.context_tokens),
                num(b.base_t),
                num(b.candidate_t),
                b.mean_d_b.map_or_else(|| "—".into(), |x| format!("{x:.6}")),
                b.saved_fraction.map_or_else(|| "—".into(), |x| format!("{x:.6}")),
                num(b.saved_s_per_request_hour),
                num(b.lower_bound),
                b.credible_positive.map_or("—".into(), |x| x.to_string()),
            ));
        }
        s.push('\n');
    }
    if let Some(nd) = &out.not_decidable {
        s.push_str("## Not decidable\n\n");
        for r in &nd.reasons {
            s.push_str(&format!("- {r}\n"));
        }
        s.push_str(&format!("\nUnreadable: {}.\n\n", nd.unreadable.join(", ")));
        if !nd.readable_cells.is_empty() {
            s.push_str("| arm | cell | kind | concurrency | decode tok/s p50 | ttft s p50 |\n");
            s.push_str("|---|---|---|---:|---:|---:|\n");
            for c in &nd.readable_cells {
                s.push_str(&format!(
                    "| {} | {} | {} | {} | {} | {} |\n",
                    c.arm.as_deref().unwrap_or("—"),
                    c.id,
                    cell_kind_str(c.kind),
                    c.concurrency,
                    num(c.decode_tok_s_p50),
                    num(c.ttft_s_p50)
                ));
            }
            s.push('\n');
        }
    }
    s.push_str(&format!("Next: {}\n", out.next));
    s
}

fn opt_u64(v: Option<u64>) -> String {
    v.map_or_else(|| "—".into(), |x| x.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(objective: Objective, margin: Option<f64>) -> Profile {
        Profile {
            schema: WORKLOAD_SCHEMA.into(),
            name: "synthetic".into(),
            objective,
            margin_s_per_request_hour: margin,
            min_coverage: 0.8,
            weights: BTreeMap::from([("code@c1".into(), 120.0), ("code@c4".into(), 900.0)]),
        }
    }

    #[test]
    fn a_workload_profile_is_exact_and_positive() {
        let p = profile(Objective::Improvement, None);
        p.validate().unwrap();
        assert_eq!(p.total_weight(), 1020.0);
        // At concurrency 4 an hour holds more than 3600 request-seconds: coverage is over this total, never 3600.
        assert_ne!(p.total_weight(), 3600.0);

        let mut wrong = p.clone();
        wrong.schema = "sonde-llm/workload/v2".into();
        assert!(wrong.validate().unwrap_err().contains("schema"));

        let mut empty = p.clone();
        empty.weights.clear();
        assert!(empty.validate().unwrap_err().contains("must not be empty"));

        for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            let mut w = p.clone();
            w.weights.insert("code@c8".into(), bad);
            assert!(w.validate().is_err(), "{bad}");
        }

        let mut coverage = p.clone();
        coverage.min_coverage = 1.5;
        assert!(coverage.validate().unwrap_err().contains("min_coverage"));

        let mut improvement_margin = p.clone();
        improvement_margin.margin_s_per_request_hour = Some(-0.5);
        assert!(improvement_margin.validate().is_err());
    }

    #[test]
    fn rebase_needs_a_non_negative_margin() {
        profile(Objective::Rebase, None).validate().unwrap_err();
        profile(Objective::Rebase, Some(-0.1)).validate().unwrap_err();
        profile(Objective::Rebase, Some(0.0)).validate().unwrap();
        profile(Objective::Rebase, Some(12.5)).validate().unwrap();
    }
}
