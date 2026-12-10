//! The evidence: every file by its schema, verdict and score run once over the measure blocks, and what the blocks
//! show without an interval.

use std::collections::BTreeMap;

use serde::{Serialize, Serializer};
use serde_json::Value;

use super::legacy::{self, LEGACY_PAIR_SCHEMA, LegacyPair};
use super::table::class_statistic;
use super::{Fault, NO_INTERVAL, PlanInputs, Severity, fault, round6};
use crate::bench::measure::sha256_json;
use crate::bench::receipt::{Block, ChangeClass, Receipt, ShapeSummary, is_receipt_schema};
use crate::bench::score::{self, BlockFile, Meta, sha256_bytes};
use crate::bench::verdict::{self, Design, Input, Options, Outcome, Statistic};
use crate::stats::mean;
use crate::stats::rule::{Faster, speed_log_ratio};

/// One evidence file as read: its hash, schema, kind, and why it is legacy.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FileRecord {
    pub sha256: String,
    pub schema: String,
    /// `measure_block`, `legacy_pair`, `legacy_summary` or `receipt`.
    pub kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arm: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class: Option<ChangeClass>,
    pub legacy: Vec<&'static str>,
}

/// What verdict made of the measure blocks: `not_run`, `read`, `refused_floor_missing` or `refused`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EvidenceRecord {
    pub verdict: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub why: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub design: Option<Design>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outcome: Option<Outcome>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pairs: Option<usize>,
    /// Per shape id, in verdict's order.
    #[serde(skip_serializing_if = "Option::is_none", serialize_with = "in_order")]
    pub shapes: Option<Vec<(String, ShapeRead)>>,
    /// Score's reading when verdict reads the blocks; null when score refuses them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<Option<ScoreRead>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shapes_without_floor: Option<Vec<String>>,
    pub files: Vec<FileRecord>,
}

impl EvidenceRecord {
    pub(super) fn of(verdict: &'static str) -> Self {
        EvidenceRecord {
            verdict,
            why: None,
            design: None,
            outcome: None,
            pairs: None,
            shapes: None,
            score: None,
            shapes_without_floor: None,
            files: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ShapeRead {
    pub statistic: Statistic,
    pub pairs_to_decide: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ScoreRead {
    pub decision: score::Decision,
    pub coverage: Option<f64>,
}

/// A list of pairs as a JSON object, keys in list order.
fn in_order<S: Serializer>(v: &Option<Vec<(String, ShapeRead)>>, s: S) -> Result<S::Ok, S::Error> {
    s.collect_map(v.iter().flatten().map(|(k, x)| (k, x)))
}

/// Mean log ratios over paired blocks or per legacy pair: descriptive, without an interval.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Observed {
    pub source: &'static str,
    pub pairs: usize,
    pub decode_log_ratio: Option<f64>,
    /// Measure blocks only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step_log_ratio: Option<Option<f64>>,
    pub ttft_log_ratio: Option<f64>,
    pub label: &'static str,
}

/// What verdict decided a shape's evidence on, in its own words, and the pairs it estimates the shape still needs:
/// read from evidence of the run's class only.
pub(super) struct ShapeStat {
    pub statistic: Statistic,
    pub reason: String,
    pub pairs_to_decide: Option<usize>,
}

pub(super) type Statistics = BTreeMap<String, ShapeStat>;

/// What verdict will decide a measured shape on in this run: the same-class evidence's statistic, else the class's.
pub(super) fn deciding(statistics: &Statistics, class: Option<ChangeClass>, id: &str) -> Option<Statistic> {
    class.map(|k| statistics.get(id).map_or(class_statistic(k), |r| r.statistic))
}

/// The evidence as read: measure blocks, this run's own first (`own` of them), legacy pairs, and one record per file.
pub(super) struct Evidence {
    pub blocks: Vec<Input>,
    pub own: usize,
    pub pairs: Vec<LegacyPair>,
    pub files: Vec<FileRecord>,
}

/// The one legacy-summary version the history renderer reads (`render` is an optional feature, so it is named here).
const LEGACY_SUMMARY_SCHEMA: &str = "sonde-llm/legacy-summary/v1";

/// Every evidence file by its schema: measure blocks, legacy pairs, and listed-only receipts and summaries; anything
/// else is refused, never skipped, and without echoing the file. A block is this run's own when it differs from the
/// run in no `mismatch` key and has no legacy gap: only those reach verdict, the rest price and describe the run.
pub(super) fn read(i: &PlanInputs, class: Option<ChangeClass>, hashes: [&String; 3]) -> Result<Evidence, String> {
    let (mut blocks, mut pairs, mut files) = (Vec::new(), Vec::new(), Vec::new());
    for (name, bytes) in &i.evidence {
        let err = |e: String| format!("evidence {name}: {e}");
        let v: Value = serde_json::from_slice(bytes).map_err(|e| err(e.to_string()))?;
        let schema = v["schema"].as_str().unwrap_or_default().to_string();
        let sha256 = sha256_bytes(bytes);
        let mut file =
            FileRecord { sha256, schema, kind: "receipt", arm: None, block: None, class: None, legacy: Vec::new() };
        if is_receipt_schema(&file.schema) {
            let r: Receipt = serde_json::from_value(v).map_err(|e| err(e.to_string()))?;
            r.validate().map_err(err)?;
            let Some(mut b) = r.measure else {
                file.legacy = vec!["not a measure block: listed, not read"];
                files.push(file);
                continue;
            };
            if b.arm != i.base && b.arm != i.candidate {
                return Err(err(format!("arm {:?} is neither --base nor --candidate", b.arm)));
            }
            let gaps = [
                (r.tool_build.is_none(), "no tool build"),
                (b.boot.is_none(), "no boot id"),
                (b.verdict.is_none(), "no copied rule"),
                (r.workload.is_none(), "no workload"),
            ];
            file.kind = "measure_block";
            (file.arm, file.block, file.class) = (Some(b.arm.clone()), Some(b.block), Some(b.class));
            file.legacy = gaps.iter().filter(|g| g.0).map(|g| g.1).collect();
            let foreign = !file.legacy.is_empty() || !mismatch(i, &b, class, hashes).is_empty();
            let name = format!("{}-b{}", b.arm, b.block);
            verdict::read_legacy_misses(&mut b, &r.notes);
            let input = Input { name, block: b, gpus: r.hardware.gpus, notes: Vec::new(), tool_build: r.tool_build };
            blocks.push((foreign, input));
        } else if file.schema == LEGACY_PAIR_SCHEMA {
            pairs.push(legacy::read(bytes, i).map_err(err)?);
            file.kind = "legacy_pair";
            file.legacy = vec!["hand-written pair from a non-measure driver: no blocks, spans or boot timings"];
        } else if file.schema == LEGACY_SUMMARY_SCHEMA {
            file.kind = "legacy_summary";
            file.legacy = vec!["single-arm presentation without shape ids or pairing: listed, not read"];
        } else {
            let known = format!("a measure receipt, {LEGACY_PAIR_SCHEMA} or {LEGACY_SUMMARY_SCHEMA}");
            return Err(err(format!("its schema is not one this plan reads ({known})")));
        }
        files.push(file);
    }
    blocks.sort_by_key(|(foreign, x)| (*foreign, x.block.arm != i.base, x.block.block));
    let own = blocks.iter().filter(|(foreign, _)| !foreign).count();
    Ok(Evidence { blocks: blocks.into_iter().map(|(_, x)| x).collect(), own, pairs, files })
}

/// The keys in which a block differs from the run this plan prices (its copied rule judges it, not the profile's).
pub(super) fn mismatch(i: &PlanInputs, b: &Block, class: Option<ChangeClass>, h: [&String; 3]) -> Vec<&'static str> {
    let checks = [
        (b.seed != i.seed, "seed"),
        (class.is_some_and(|k| k != b.class), "class"),
        (&b.key.shapes_sha256 != h[0], "shapes_sha256"),
        (b.arm == i.base && &b.key.request_sha256 != h[1], "request_sha256"),
        (&b.key.verdict_sha256 != h[2], "verdict_sha256"),
    ];
    checks.iter().filter(|c| c.0).map(|c| c.1).collect()
}

/// Verdict once over this run's own blocks, never another run's: no foreign block can relax what they show. When it
/// refuses, its own checks up to the boot design (`design_of`) tell a missing floor from blocks that are not one
/// comparison; that blocks the plan when both arms are there, and only prices it for one arm. Score runs once when
/// verdict reads them. Only they say what verdict decides a shape on and how many pairs it still needs.
pub(super) fn read_blocks(
    i: &PlanInputs,
    blocks: &[Input],
    class: Option<ChangeClass>,
    statistics: &mut Statistics,
    faults: &mut Vec<Fault>,
) -> EvidenceRecord {
    if blocks.is_empty() {
        let mut e = EvidenceRecord::of("not_run");
        e.why = Some("no block is this run's own (each has a mismatch or a legacy gap): they price and describe it");
        return e;
    }
    let matches = [&i.base, &i.candidate].iter().all(|arm| blocks.iter().any(|x| &x.block.arm == *arm));
    let opts = Options { base: i.base.clone(), candidate: Some(i.candidate.clone()), ..Default::default() };
    if let Ok(v) = verdict::verdict(blocks, &opts) {
        let mut shapes = Vec::new();
        for s in &v.shapes {
            if Some(v.class) == class {
                let stat = ShapeStat {
                    statistic: s.statistic,
                    reason: s.statistic_reason.clone(),
                    pairs_to_decide: s.pairs_to_decide,
                };
                statistics.insert(s.id.clone(), stat);
            }
            shapes.push((s.id.clone(), ShapeRead { statistic: s.statistic, pairs_to_decide: s.pairs_to_decide }));
        }
        let file = |x: &Input| BlockFile {
            path: x.name.clone(),
            sha256: sha256_json(&x.block),
            workload_sha256: None,
            prompt_set_sha256: None,
        };
        let meta = Meta {
            mode: "plan".into(),
            files: blocks.iter().map(file).collect(),
            profile_source: "workload".into(),
            profile_sha256: sha256_bytes(&i.workload_bytes),
        };
        let score = score::score(blocks, &opts, &i.workload, &meta, &i.created_utc).ok();
        let mut e = EvidenceRecord::of("read");
        (e.design, e.outcome, e.pairs, e.shapes) = (Some(v.design), Some(v.outcome), Some(v.pairs), Some(shapes));
        e.score = Some(score.map(|s| ScoreRead { decision: s.decision, coverage: s.coverage.map(|c| c.share) }));
        return e;
    }
    let own = blocks[0].block.verdict.as_ref();
    let unfloored: Vec<String> = blocks[0]
        .block
        .shapes
        .iter()
        .map(|m| m.shape.id.clone())
        .filter(|id| own.is_some_and(|r| !r.boot_floors.contains_key(id)))
        .collect();
    match verdict::design_of(blocks, &opts) {
        Ok(Design::OneBootPerArm) if !unfloored.is_empty() => {
            let mut e = EvidenceRecord::of("refused_floor_missing");
            (e.design, e.shapes_without_floor) = (Some(Design::OneBootPerArm), Some(unfloored));
            e
        }
        _ if matches => {
            let detail = "verdict refuses these blocks as one comparison: run sonde-llm verdict on them for the reason";
            faults.push(fault("evidence_incomparable", None, detail, Vec::new()));
            EvidenceRecord::of("refused")
        }
        _ => {
            let detail = "verdict refuses this run's blocks of one arm as a comparison: they only price the run";
            faults.push(Fault { severity: Severity::Info, ..fault("evidence_incomparable", None, detail, Vec::new()) });
            EvidenceRecord::of("refused")
        }
    }
}

/// Mean log ratios over same-index block pairs: descriptive, without an interval.
pub(super) fn observed(blocks: &[Input], i: &PlanInputs, shape: &str) -> Option<Observed> {
    let of = |arm: &str| -> BTreeMap<u32, (&ShapeSummary, bool)> {
        let arm_blocks = blocks.iter().map(|x| &x.block).filter(|b| b.arm == arm);
        // A void cell's numbers are not evidence, here as in `verdict`: its pair is left out.
        let usable = arm_blocks.filter_map(|b| b.shape(shape).filter(|m| m.void.is_none()).map(|m| (b.block, m)));
        let off = |m: &crate::bench::receipt::MeasuredShape| m.prefix.is_some_and(|p| p.cache_off);
        usable.filter_map(|(k, m)| m.summary.as_ref().map(|s| (k, (s, off(m))))).collect()
    };
    let (b, c) = (of(&i.base), of(&i.candidate));
    // Two cells in different prefix regimes (`verdict`'s `prefix_regime_mismatch`) are no pair either.
    let paired: Vec<(&ShapeSummary, &ShapeSummary)> =
        b.iter().filter_map(|(k, (x, xo))| c.get(k).filter(|(_, yo)| yo == xo).map(|(y, _)| (*x, *y))).collect();
    let ratio = |f: fn(&ShapeSummary) -> f64, faster| {
        let d: Vec<f64> = paired.iter().filter_map(|(x, y)| speed_log_ratio(f(x), f(y), faster)).collect();
        (d.len() == paired.len()).then(|| mean(&d).map(round6)).flatten()
    };
    (!paired.is_empty()).then(|| Observed {
        source: "measure",
        pairs: paired.len(),
        decode_log_ratio: ratio(|s| s.decode_tok_s, Faster::Higher),
        step_log_ratio: Some(ratio(|s| s.step_ms_ex_stalls, Faster::Lower)),
        ttft_log_ratio: ratio(|s| s.ttft_s_p50, Faster::Lower),
        label: NO_INTERVAL,
    })
}
