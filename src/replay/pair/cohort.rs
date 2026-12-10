//! `replay pair` over steady-cohort block records (`session-replay-run/v2`): every declared block of both arms, joined
//! by (block, repetition, stream). The pair gets one status: `broken` when a fault was observed on either arm,
//! `unproven` when evidence is absent, else `ok`. Only `ok` writes a ratio: one bad request breaks the whole pair,
//! since dropping its row would select coverage by outcome. Intervals are over block means.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{ForcingPair, PAIR_SCHEMA, Parsed, Ratio, Record, RecordTurn, Sides, join, ln_ratio, status, typed};
use crate::replay::cohort::{Declared, MIN_BLOCKS, MIN_WINDOW_TOKENS, REGIME};
use crate::replay::{Evidence, Status};
use crate::schema::TOOL_BUILD;
use crate::session::Tier;

/// The run's own `missing_evidence` labels.
const MISSING: [&str; 6] =
    ["no_cached_tokens", "no_usage", "no_timing", "no_preemption_counter", "no_frame_usage", "expected_hit_unstable"];
/// Reasons that say evidence is absent beside those; every other reason is a fault observed.
const UNPROVEN: [&str; 3] = ["short_window", "warmup_unproven", "too_few_blocks"];

pub struct CohortRecord {
    frozen: Record,
    extra: Extra,
}

/// The cohort fields a pair reads.
#[derive(Deserialize)]
struct Extra {
    regime: String,
    arm: String,
    concurrency: u32,
    declared: Declared,
    skip_steps: usize,
    cohort: Selection,
    stopped: Option<String>,
    missing_evidence: BTreeMap<String, u64>,
    repetitions: Vec<Rep>,
}

#[derive(Deserialize)]
struct Selection {
    selection_sha256: String,
}

#[derive(Deserialize)]
struct Rep {
    window_tokens_min: Option<u64>,
    overlap: Option<f64>,
    preemptions: Option<f64>,
}

pub(super) fn parse(v: Value) -> Result<CohortRecord, &'static str> {
    let extra: Extra = serde_json::from_value(v.clone()).map_err(|_| "is not a replay run record")?;
    if extra.regime != REGIME {
        return Err("is of a regime this build does not pair: mixed-session records never join a steady cohort");
    }
    if !matches!(extra.stopped.as_deref(), None | Some("warmup_unproven" | "error")) {
        return Err("has an unknown stop reason");
    }
    if extra.missing_evidence.keys().any(|k| !MISSING.contains(&k.as_str())) {
        return Err("has an unknown missing-evidence label");
    }
    if extra.repetitions.iter().any(|r| r.preemptions.is_some_and(|p| p < 0.0)) {
        return Err("has a negative preemption count");
    }
    let frozen = typed(v)?;
    if frozen.turns.iter().any(|t| t.repetition.is_none() || t.stream.is_none()) {
        return Err("has a cohort row without its repetition or stream");
    }
    Ok(CohortRecord { frozen, extra })
}

#[derive(Debug, Clone, Serialize)]
pub struct Reason {
    pub reason: &'static str,
    /// `base`, `candidate`, or `pair` for a join gap.
    pub arm: &'static str,
    pub block: Option<u32>,
    pub count: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BlockRow {
    pub block: u32,
    pub overlap_min: Sides<Option<f64>>,
    /// exp of the block's mean ln(candidate / base) decode rate; only on `ok`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_tok_s_ratio: Option<f64>,
}

/// A ratio with the direction that favours the candidate.
#[derive(Debug, Clone, Serialize)]
pub struct Directed {
    pub better: &'static str,
    #[serde(flatten)]
    pub ratio: Ratio,
}

/// `sonde-llm/replay-pair/v1` for a steady cohort: closed labels, counts, shares and, on `ok` only, ratios.
#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub schema: &'static str,
    pub tool: &'static str,
    pub mode: &'static str,
    pub text_tier: Tier,
    pub regime: &'static str,
    pub cell: String,
    pub status: &'static str,
    pub reasons: Vec<Reason>,
    pub declared: Declared,
    pub interval_unit: &'static str,
    pub boot_floor_excluded: bool,
    pub forcing: ForcingPair,
    pub input: Sides<Evidence>,
    pub blocks: Vec<BlockRow>,
    /// `decode_tok_s`, `ttft_s` and `wall_s`, each candidate / base over block means; only on `ok`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ratios: Option<BTreeMap<&'static str, Directed>>,
}

type Reasons = BTreeMap<(&'static str, &'static str, Option<u32>), u64>;

/// What every block record of both arms must share.
fn key(r: &CohortRecord) -> (Tier, &str, &str, u32, &Declared, usize, &str) {
    let (f, x) = (&r.frozen, &r.extra);
    (f.text_tier, &f.corpus_sha256, &f.seed, x.concurrency, &x.declared, x.skip_steps, &x.cohort.selection_sha256)
}

fn cohort(p: &Parsed) -> Result<&CohortRecord, &'static str> {
    match p {
        Parsed::Cohort(c) => Ok(c),
        Parsed::Frozen(_) => Err("a c1 pair takes one record per arm, and c1 and steady-cohort records never join"),
    }
}

fn find<'a>(records: &[&'a CohortRecord], block: u32) -> Option<&'a CohortRecord> {
    records.iter().find(|r| r.frozen.block == block).copied()
}

/// A row's gap: its status unless fixed work, else its cached tokens re-checked against its expected hit.
fn row_fault(t: &RecordTurn) -> Option<&'static str> {
    if !t.fixed_work {
        return Some(status(&t.status).map_or("error", Status::label));
    }
    match (t.cached_tokens, t.expected_cached_tokens) {
        (Some(read), Some(hit)) if read < hit || t.prompt_tokens.is_some_and(|p| read > p) => Some("prefix_miss"),
        (Some(read), Some(hit)) if read > hit => Some("expected_hit_unstable"),
        (Some(_), Some(_)) => None,
        _ => Some("no_cached_tokens"),
    }
}

/// The rows by (repetition, stream), if they are exactly one per declared repetition and stream.
fn keyed(r: &CohortRecord, n: u32) -> Option<BTreeMap<(u32, u32), &RecordTurn>> {
    let rows: BTreeMap<_, _> =
        r.frozen.turns.iter().map(|t| Some((t.repetition.zip(t.stream)?, t))).collect::<Option<_>>()?;
    let reps = r.extra.declared.repetitions;
    let all = rows.len() == r.frozen.turns.len() && rows.len() == reps as usize * n as usize;
    (all && rows.keys().all(|(k, s)| *k < reps && *s < n)).then_some(rows)
}

/// What one arm's block record shows on its own: its stop, a short count, each row's gap, each repetition's
/// preemptions and window, and the evidence it names missing.
fn faults(r: &CohortRecord, arm: &'static str, n: u32, reasons: &mut Reasons) {
    let (d, x, block) = (&r.extra.declared, &r.extra, Some(r.frozen.block));
    let mut add = |reason: &'static str| *reasons.entry((reason, arm, block)).or_default() += 1;
    match x.stopped.as_deref() {
        Some("warmup_unproven") => return add("warmup_unproven"),
        Some(_) => add("error"),
        None => {}
    }
    if x.repetitions.len() != d.repetitions as usize {
        add("repetitions_short");
    } else if keyed(r, n).is_none() {
        add("rows_unkeyed");
    }
    r.frozen.turns.iter().filter_map(row_fault).for_each(&mut add);
    for rep in &x.repetitions {
        match rep.preemptions {
            None => add("no_preemption_counter"),
            Some(p) if p != 0.0 => add("preempted"),
            _ => {}
        }
        if rep.window_tokens_min.is_none_or(|t| t < MIN_WINDOW_TOKENS) {
            add("short_window");
        }
    }
    // Counted again from the rows above; the larger count stands.
    for (label, &count) in &x.missing_evidence {
        let Some(label) = MISSING.into_iter().find(|m| m == label) else { continue };
        let e = reasons.entry((label, arm, block)).or_default();
        *e = (*e).max(count);
    }
}

/// The pair of two arms' block records, or why they cannot join (exit 2); the reason names no value from either.
pub fn pair(base: &[Parsed], cand: &[Parsed], allow_forcing_diff: bool) -> Result<Report, &'static str> {
    let base: Vec<&CohortRecord> = base.iter().map(cohort).collect::<Result<_, _>>()?;
    let cand: Vec<&CohortRecord> = cand.iter().map(cohort).collect::<Result<_, _>>()?;
    let (base, cand) = (&base[..], &cand[..]);
    let (Some(b0), Some(c0)) = (base.first(), cand.first()) else { return Err("each arm needs a record") };
    if base.iter().chain(cand).any(|r| key(r) != key(b0)) {
        return Err(
            "the records differ in tier, corpus, seed, concurrency, declared counts, skip_steps or cohort: they never join",
        );
    }
    let one_arm = |rs: &[&CohortRecord]| rs.iter().all(|r| r.extra.arm == rs[0].extra.arm);
    if !one_arm(base) || !one_arm(cand) || b0.extra.arm == c0.extra.arm {
        return Err("each side's records must name one arm, and the two sides different arms: a record was swapped \
                    between --base and --candidate, or given on both");
    }
    let (d, n) = (b0.extra.declared.clone(), b0.extra.concurrency);
    let mut reasons = Reasons::new();
    if d.blocks < MIN_BLOCKS {
        reasons.insert(("too_few_blocks", "pair", None), u64::from(d.blocks));
    }
    for (arm, records) in [("base", base), ("candidate", cand)] {
        let mut seen = BTreeSet::new();
        if records.iter().any(|r| r.frozen.block >= d.blocks || !seen.insert(r.frozen.block)) {
            return Err("an arm holds one block twice, or a block outside its declared blocks");
        }
        if seen.len() < d.blocks as usize {
            *reasons.entry(("blocks_short", arm, None)).or_default() += u64::from(d.blocks) - seen.len() as u64;
        }
        records.iter().for_each(|r| faults(r, arm, n, &mut reasons));
    }
    let bare = b0.frozen.forcing != c0.frozen.forcing && allow_forcing_diff;
    // (block, ln decode rate, ln wall, ln TTFT), each candidate over base.
    let mut pairs: Vec<(u32, f64, f64, f64)> = Vec::new();
    for (rb, rc) in (0..d.blocks).filter_map(|b| find(base, b).zip(find(cand, b))) {
        // Unkeyed rows are already a fault on their arm.
        let (Some(kb), Some(kc)) = (keyed(rb, n), keyed(rc, n)) else { continue };
        for (at, bt) in kb.into_iter().filter(|r| r.1.fixed_work) {
            let Some(ct) = kc.get(&at).filter(|t| t.fixed_work) else { continue };
            let rate = |t: &RecordTurn| t.window_decode_tok_s;
            let joined = join(&rb.frozen, &rc.frozen, bt, ct, bare)
                .and_then(|(w, t)| ln_ratio(rate(bt), rate(ct)).map(|r| (r, w, t)).ok_or("no_timing"));
            match joined {
                Ok((r, w, t)) => pairs.push((rb.frozen.block, r, w, t)),
                Err(gap) => *reasons.entry((gap, "pair", Some(rb.frozen.block))).or_default() += 1,
            }
        }
    }
    let status = match reasons.keys().any(|k| !UNPROVEN.contains(&k.0) && !MISSING.contains(&k.0)) {
        true => "broken",
        false if reasons.is_empty() => "ok",
        false => "unproven",
    };
    let ok = status == "ok";
    let low = |records: &[&CohortRecord], b: u32| {
        let v = find(records, b)?.extra.repetitions.iter().map(|r| r.overlap).collect::<Option<Vec<f64>>>()?;
        v.into_iter().reduce(f64::min)
    };
    let blocks = (0..d.blocks)
        .map(|b| BlockRow {
            block: b,
            overlap_min: Sides { base: low(base, b), candidate: low(cand, b) },
            decode_tok_s_ratio: ok
                .then(|| Ratio::of(pairs.iter().filter(|p| p.0 == b).map(|p| (0, p.1))).ratio)
                .flatten(),
        })
        .collect();
    let directed = |name, better, f: fn(&(u32, f64, f64, f64)) -> f64| {
        (name, Directed { better, ratio: Ratio::of(pairs.iter().map(|p| (p.0 as usize, f(p)))) })
    };
    let kind = |f: &str| if f == "ignore_eos" { "ignore_eos" } else { "length_field" };
    Ok(Report {
        schema: PAIR_SCHEMA,
        tool: TOOL_BUILD,
        mode: "frozen",
        text_tier: b0.frozen.text_tier,
        regime: REGIME,
        cell: format!("warm@c{n}"),
        status,
        reasons: reasons
            .into_iter()
            .map(|((reason, arm, block), count)| Reason { reason, arm, block, count })
            .collect(),
        declared: d,
        interval_unit: "block",
        boot_floor_excluded: true,
        forcing: ForcingPair {
            kind: Sides { base: kind(&b0.frozen.forcing), candidate: kind(&c0.frozen.forcing) },
            differs: b0.frozen.forcing != c0.frozen.forcing,
            joined_without_forcing: bare,
        },
        input: Sides { base: b0.frozen.input.evidence, candidate: c0.frozen.input.evidence },
        blocks,
        ratios: ok.then(|| {
            let decode = directed("decode_tok_s", "higher", |p| p.1);
            [decode, directed("wall_s", "lower", |p| p.2), directed("ttft_s", "lower", |p| p.3)].into()
        }),
    })
}

impl Report {
    /// The status and its reasons first; counts, closed labels and ratios only.
    pub fn terminal(&self) -> String {
        let reasons: Vec<String> = (self.reasons.iter())
            .map(|r| {
                format!(
                    "{} ({}{}) {}",
                    r.reason,
                    r.arm,
                    r.block.map_or(String::new(), |b| format!(", block {b}")),
                    r.count
                )
            })
            .collect();
        let d = &self.declared;
        let mut out = format!(
            "replay pair: steady cohort {}, {}: {}\n{} declared blocks of {} repetitions at {} tokens; interval over \
             block means; one run per arm, so no boot floor\n",
            self.cell,
            self.status,
            if reasons.is_empty() { "no fault, no missing evidence".into() } else { reasons.join(", ") },
            d.blocks,
            d.repetitions,
            d.cohort_tokens,
        );
        for (name, x) in self.ratios.iter().flatten() {
            out += &format!("{name}: {} candidate / base, {} is better\n", x.ratio.terminal(), x.better);
        }
        if self.ratios.is_none() {
            out += "no ratio: only an ok pair is decidable\n";
        }
        out
    }
}
