//! `replay pair`: two frozen run records joined turn by turn, offline, into paired request-time ratios with coverage
//! (`sonde-llm/replay-pair/v1`, docs/replay.md). A turn pairs only when both arms completed the same fixed work: the
//! same sent request, input, budget, forcing, deviations and cache preparation. Every other turn is a gap with a reason.
//! Descriptive only, never PASS or FAIL. The report holds counts and ratios per cell, never a turn, an ID or a hash.
//! Steady-cohort block records pair under their own rule ([`cohort`]).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::live::LIVE_SCHEMA;
use super::{Cache, Evidence, RUN_SCHEMA, Status};
use crate::schema::TOOL_BUILD;
use crate::session::{Floor, FloorCell, MIN_LINEAGE_GROUPS, MIN_TURNS, Tier, floor_partition};
use crate::stats::rule::{Faster, paired_summary, speed_log_ratio};
use crate::stats::{credible_lower, credible_upper, mean};

pub mod cohort;

pub const PAIR_SCHEMA: &str = "sonde-llm/replay-pair/v1";

/// The fields of a run record a pair reads; the rest is ignored.
#[derive(Deserialize)]
pub struct Record {
    pub text_tier: Tier,
    corpus_sha256: String,
    seed: String,
    block: u32,
    forcing: String,
    input: RecordInput,
    turns: Vec<RecordTurn>,
}

#[derive(Deserialize)]
struct RecordInput {
    evidence: Evidence,
    template_sha256: String,
}

#[derive(Deserialize)]
struct RecordTurn {
    line: usize,
    corpus_request_sha256: String,
    lineage_group: usize,
    cache_preparation: Cache,
    budget: Value,
    request_deviation: BTreeSet<String>,
    input_evidence: Evidence,
    input_token_sha256: Option<String>,
    sent_request_sha256: Option<String>,
    sent_request_sha256_without_forcing: Option<String>,
    status: String,
    fixed_work: bool,
    ttft_s: Option<f64>,
    wall_s: Option<f64>,
    #[serde(default)]
    repetition: Option<u32>,
    #[serde(default)]
    stream: Option<u32>,
    #[serde(default)]
    prompt_tokens: Option<u64>,
    #[serde(default)]
    cached_tokens: Option<u64>,
    #[serde(default)]
    expected_cached_tokens: Option<u64>,
    #[serde(default)]
    window_decode_tok_s: Option<f64>,
}

/// A c1 frozen record, or the blocks of a steady cohort, which pair only with each other.
pub enum Parsed {
    Frozen(Record),
    Cohort(cohort::CohortRecord),
}

/// A frozen run record, or why not; the reason names no value from the file.
pub fn parse(bytes: &[u8]) -> Result<Parsed, &'static str> {
    let v: Value = serde_json::from_slice(bytes).map_err(|_| "is not a replay run record")?;
    // Before the typed parse: a live record's turns have another shape. Its schema alone refuses it.
    let run = v["schema"] == RUN_SCHEMA || v["schema"] == super::cohort::RUN_SCHEMA_V2;
    if v["schema"] == LIVE_SCHEMA || (run && v["mode"] != "frozen") {
        return Err("is not_fixed_work: only frozen records pair, since a live turn follows its own arm's replies");
    }
    if v["schema"] == super::cohort::RUN_SCHEMA_V2 {
        return cohort::parse(v).map(Parsed::Cohort);
    }
    let mut turns = v["turns"].as_array().into_iter().flatten();
    if v["schema"] == RUN_SCHEMA && turns.any(|t| t.get("lineage_group").is_none()) {
        return Err("was written by an older build, without lineage_group: re-run `replay run`");
    }
    if v["schema"] != RUN_SCHEMA {
        return Err("is not a replay run record");
    }
    typed(v).map(Parsed::Frozen)
}

/// The typed record: a known forcing, and every status known and in step with `fixed_work`.
fn typed(v: Value) -> Result<Record, &'static str> {
    let r: Record = serde_json::from_value(v).map_err(|_| "is not a replay run record")?;
    if r.forcing != "ignore_eos" && !r.forcing.starts_with("length_field:") {
        return Err("has an unknown forcing mechanism");
    }
    // A gap reason is a status label: only the closed set reaches a report, and only `completed` is fixed work.
    let known = |t: &RecordTurn| status(&t.status).is_some_and(|s| (s == Status::Completed) == t.fixed_work);
    if !r.turns.iter().all(known) {
        return Err("has a turn whose status is unknown or disagrees with its fixed_work");
    }
    Ok(r)
}

fn status(label: &str) -> Option<Status> {
    Status::ALL.into_iter().find(|s| s.label() == label)
}

/// ln(candidate / base) of one time: `Faster::Higher` keeps the sign, so above 0 the candidate took longer.
fn ln_ratio(base: Option<f64>, candidate: Option<f64>) -> Option<f64> {
    speed_log_ratio(base?, candidate?, Faster::Higher)
}

/// A turn's (wall, TTFT) log ratios, or the first join condition it fails, base side first. `bare` joins on the hash
/// without the forcing key (the arms force differently, and that is allowed).
fn join(base: &Record, cand: &Record, b: &RecordTurn, c: &RecordTurn, bare: bool) -> Result<(f64, f64), &'static str> {
    if let Some(gap) = [b, c].into_iter().find(|t| !t.fixed_work) {
        return Err(status(&gap.status).map_or("error", Status::label));
    }
    if b.input_evidence != c.input_evidence {
        return Err("input_mismatch");
    }
    // Token IDs on a token arm, the template identity on a text arm; `unknown` equals nothing.
    let template = |r: &Record| Some(r.input.template_sha256.clone()).filter(|t| t != "unknown");
    let identity = match b.input_evidence {
        Evidence::TokenIds => (b.input_token_sha256.clone(), c.input_token_sha256.clone()),
        Evidence::Text => (template(base), template(cand)),
    };
    match identity {
        (Some(x), Some(y)) if x == y => {}
        (Some(_), Some(_)) => return Err("input_mismatch"),
        _ => return Err("input_unknown"),
    }
    if b.budget != c.budget {
        return Err("budget_mismatch");
    }
    if base.forcing != cand.forcing && !bare {
        return Err("forcing_mismatch");
    }
    if b.request_deviation != c.request_deviation {
        return Err("deviation_mismatch");
    }
    if b.cache_preparation != c.cache_preparation {
        return Err("cache_prep_mismatch");
    }
    let sent = |t: &RecordTurn| match bare {
        true => t.sent_request_sha256_without_forcing.clone(),
        false => t.sent_request_sha256.clone(),
    };
    if sent(b).is_none() || sent(b) != sent(c) {
        return Err("request_mismatch");
    }
    match (ln_ratio(b.wall_s, c.wall_s), ln_ratio(b.ttft_s, c.ttft_s)) {
        (Some(w), Some(t)) => Ok((w, t)),
        _ => Err("no_timing"),
    }
}

/// One cell's turns: gaps by reason, and each paired turn's lineage group with its wall and TTFT log ratios.
#[derive(Default)]
struct Acc {
    turns: u64,
    gaps: BTreeMap<&'static str, u64>,
    pairs: Vec<(usize, f64, f64)>,
}

impl Acc {
    fn add(&mut self, joined: Result<(f64, f64), &'static str>, group: usize) {
        self.turns += 1;
        match joined {
            Ok((w, t)) => self.pairs.push((group, w, t)),
            Err(reason) => *self.gaps.entry(reason).or_default() += 1,
        }
    }

    fn coverage(&self) -> Coverage {
        let paired = self.pairs.len() as u64;
        let share = if self.turns == 0 { 0.0 } else { paired as f64 / self.turns as f64 };
        Coverage { turns: self.turns, paired, share, gaps: self.gaps.clone() }
    }
}

/// The floor counts paired turns and their lineage groups: a written ratio describes those alone.
impl FloorCell for Acc {
    fn turns(&self) -> u64 {
        self.pairs.len() as u64
    }

    fn lineage_groups(&self) -> u64 {
        self.pairs.iter().map(|p| p.0).collect::<BTreeSet<_>>().len() as u64
    }

    fn absorb(&mut self, o: Self) {
        self.turns += o.turns;
        o.gaps.into_iter().for_each(|(k, n)| *self.gaps.entry(k).or_default() += n);
        self.pairs.extend(o.pairs);
    }
}

/// Paired turns over corpus turns, and the unpaired ones by reason.
#[derive(Debug, Clone, Serialize)]
pub struct Coverage {
    pub turns: u64,
    pub paired: u64,
    pub share: f64,
    pub gaps: BTreeMap<&'static str, u64>,
}

/// ln(candidate / base) with the lineage group as the unit: a group's turns share history and server state, and each
/// arm ran once, so turns are not independent. Each group's mean ln ratio counts once: `ln_mean` is their mean and
/// `ratio` its exp, `ln_sd` their sample sd, `ln_lower` and `ln_upper` one-sided 95 % bounds over them (a 90 %
/// interval). Under two groups there is no interval, and `no_interval` says why.
#[derive(Debug, Clone, Serialize)]
pub struct Ratio {
    pub ln_mean: Option<f64>,
    pub ln_sd: Option<f64>,
    pub ln_lower: Option<f64>,
    pub ln_upper: Option<f64>,
    pub ratio: Option<f64>,
    pub no_interval: Option<&'static str>,
}

impl Ratio {
    fn of(d: impl Iterator<Item = (usize, f64)>) -> Ratio {
        let mut groups: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
        d.for_each(|(g, x)| groups.entry(g).or_default().push(x));
        let means: Vec<f64> = groups.values().filter_map(|v| mean(v)).collect();
        let s = paired_summary(&means);
        let ln_mean = mean(&means);
        Ratio {
            ln_mean,
            ln_sd: s.map(|s| s.sd),
            ln_lower: s.and(credible_lower(&means)),
            ln_upper: s.and(credible_upper(&means)),
            ratio: ln_mean.map(f64::exp),
            no_interval: s.is_none().then_some(if means.is_empty() { "no_pair" } else { "one_lineage_group" }),
        }
    }

    fn terminal(&self) -> String {
        match (self.ratio, self.ln_lower, self.ln_upper, self.no_interval) {
            (Some(r), Some(l), Some(u), _) => format!("{r:.3} [{:.3}, {:.3}]", l.exp(), u.exp()),
            (Some(r), _, _, Some(why)) => format!("{r:.3} (no interval: {why})"),
            _ => "n/a".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Cell {
    pub coverage: Coverage,
    pub paired_lineage_groups: u64,
    pub wall_s: Ratio,
    pub ttft_s: Ratio,
}

#[derive(Debug, Clone, Serialize)]
pub struct Sides<T> {
    pub base: T,
    pub candidate: T,
}

#[derive(Debug, Clone, Serialize)]
pub struct ForcingPair {
    /// `length_field` or `ignore_eos`: the field's name stays in the records.
    pub kind: Sides<&'static str>,
    pub differs: bool,
    /// The arms force differently and `--allow-forcing-diff` joined them on the hash without the forcing key.
    pub joined_without_forcing: bool,
}

/// `sonde-llm/replay-pair/v1`: every key a closed label, every value a count, a share or a ratio.
#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub schema: &'static str,
    pub tool: &'static str,
    pub mode: &'static str,
    pub text_tier: Tier,
    /// What keys `cells`: the turn's cache preparation (the records carry no depth bucket).
    pub cell: &'static str,
    /// What one sample of an interval is: a lineage group's mean.
    pub interval_unit: &'static str,
    /// One run per arm: no run-to-run or boot variance enters the interval, as `score` records for one boot per arm.
    pub boot_floor_excluded: bool,
    pub floor: Floor,
    pub forcing: ForcingPair,
    pub input: Sides<Evidence>,
    pub coverage: Coverage,
    /// Cells under the floor of paired turns fold into `other`, all of them when every paired turn together is under
    /// it. A cell with no pair carries no ratio, so it stays under its own name with its coverage and gaps.
    pub cells: BTreeMap<&'static str, Cell>,
    pub cells_withheld: bool,
}

/// The pair, or why the two records cannot pair (exit 2); the reason names no value from either.
pub fn pair(base: &Record, cand: &Record, allow_forcing_diff: bool) -> Result<Report, &'static str> {
    if base.text_tier != cand.text_tier {
        return Err("the records' text tiers differ");
    }
    if base.corpus_sha256 != cand.corpus_sha256 {
        return Err("the records replay different corpora");
    }
    if base.seed != cand.seed || base.block != cand.block {
        return Err("the records' seeds or blocks differ, so their tags and seeds differ and no request can pair");
    }
    let same = |(b, c): (&RecordTurn, &RecordTurn)| {
        (b.line, &b.corpus_request_sha256, b.lineage_group) == (c.line, &c.corpus_request_sha256, c.lineage_group)
    };
    if base.turns.len() != cand.turns.len() || !base.turns.iter().zip(&cand.turns).all(same) {
        return Err("the records disagree on the corpus's turns");
    }
    let differs = base.forcing != cand.forcing;
    let bare = differs && allow_forcing_diff;
    let (mut total, mut cells) = (Acc::default(), BTreeMap::<String, Acc>::new());
    for (b, c) in base.turns.iter().zip(&cand.turns) {
        let label = if b.cache_preparation == Cache::Append { "append" } else { "cold" };
        let joined = join(base, cand, b, c, bare);
        total.add(joined, b.lineage_group);
        cells.entry(label.into()).or_default().add(joined, b.lineage_group);
    }
    let (paired, gap_only): (BTreeMap<_, _>, BTreeMap<_, _>) =
        cells.into_iter().partition(|(_, a)| !a.pairs.is_empty());
    let floored = floor_partition(paired, "other");
    let label = |k: &str| ["append", "cold"].into_iter().find(|l| *l == k).unwrap_or("other");
    let cell = |a: &Acc| Cell {
        coverage: a.coverage(),
        paired_lineage_groups: a.lineage_groups(),
        wall_s: Ratio::of(a.pairs.iter().map(|p| (p.0, p.1))),
        ttft_s: Ratio::of(a.pairs.iter().map(|p| (p.0, p.2))),
    };
    let kind = |f: &str| if f == "ignore_eos" { "ignore_eos" } else { "length_field" };
    Ok(Report {
        schema: PAIR_SCHEMA,
        tool: TOOL_BUILD,
        mode: "frozen",
        text_tier: base.text_tier,
        cell: "cache_preparation",
        interval_unit: "lineage_group",
        boot_floor_excluded: true,
        floor: Floor { min_turns: MIN_TURNS, min_lineage_groups: MIN_LINEAGE_GROUPS },
        forcing: ForcingPair {
            kind: Sides { base: kind(&base.forcing), candidate: kind(&cand.forcing) },
            differs,
            joined_without_forcing: bare,
        },
        input: Sides { base: base.input.evidence, candidate: cand.input.evidence },
        coverage: total.coverage(),
        cells_withheld: floored.is_none(),
        cells: floored.unwrap_or_default().iter().chain(&gap_only).map(|(k, a)| (label(k), cell(a))).collect(),
    })
}

impl Report {
    /// Counts, closed labels and ratios only.
    pub fn terminal(&self) -> String {
        let gaps = |g: &BTreeMap<&str, u64>| match g.is_empty() {
            true => "none".to_string(),
            false => g.iter().map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", "),
        };
        let tier = if self.text_tier == Tier::Raw { "raw" } else { "synthetic" };
        let (f, c) = (&self.forcing, &self.coverage);
        let mut out = format!(
            "replay pair: frozen, {tier} tier, forcing {} / {}{}\nturns {}: {} paired ({:.1} %); gaps: {}\n",
            f.kind.base,
            f.kind.candidate,
            match (f.joined_without_forcing, f.differs) {
                (true, _) => ", joined without the forcing key",
                (false, true) => ", mechanisms differ",
                (false, false) => "",
            },
            c.turns,
            c.paired,
            100.0 * c.share,
            gaps(&c.gaps),
        );
        for (k, cell) in &self.cells {
            let c = &cell.coverage;
            out += &format!(
                "cell {k}: {} of {} turns paired over {} lineage groups; wall {}, ttft {}\n",
                c.paired,
                c.turns,
                cell.paired_lineage_groups,
                cell.wall_s.terminal(),
                cell.ttft_s.terminal(),
            );
        }
        if self.cells_withheld {
            out += &format!(
                "cells withheld: the paired turns are under the floor of {MIN_TURNS} turns and {MIN_LINEAGE_GROUPS} \
                 lineage groups\n"
            );
        }
        out + "ratios are candidate / base seconds (above 1 is slower): geometric mean over lineage groups [90 % \
               interval over lineage groups]; one run per arm, so no boot floor; descriptive, no verdict\n"
    }
}

#[cfg(test)]
mod tests {
    use super::Ratio;

    #[test]
    fn one_lineage_group_has_a_mean_and_no_interval() {
        let r = Ratio::of([(4, 0.25), (4, 0.75)].into_iter());
        assert_eq!((r.ln_mean, r.ln_lower, r.no_interval), (Some(0.5), None, Some("one_lineage_group")));
        assert_eq!(Ratio::of(std::iter::empty()).no_interval, Some("no_pair"));
    }
}
