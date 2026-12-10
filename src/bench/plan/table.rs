//! The cell table: three independent axes, the row they match, and the one table of which statistic decides which
//! class.

use std::str::FromStr;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::bench::receipt::ChangeClass;
use crate::bench::verdict::Statistic;

/// How a cell's timed passes get their prompts: one set per block, a new set per pass, or recorded histories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Prompts {
    Fixed,
    Fresh,
    Frozen,
}

/// What is cached before a timed pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cache {
    Warm,
    Cold,
    Append,
}

/// The statistic a cell asks to decide on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CellStatistic {
    StepMsExStalls,
    DecodeTokS,
    TtftSP50,
    PrefillTokS,
}

/// The run's boot layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Layout {
    SameBoot,
    OneBootPerArm,
}

impl FromStr for Layout {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        axis(s, "boot layout", "same-boot or one-boot-per-arm")
    }
}

/// An enum from its wire name.
fn axis<T: DeserializeOwned>(s: &str, what: &str, one_of: &str) -> Result<T, String> {
    serde_json::from_value(Value::String(s.trim().into())).map_err(|_| format!("{what} {s:?} is not {one_of}"))
}

/// An enum's wire name.
pub(super) fn wire<T: Serialize>(v: &T) -> String {
    serde_json::to_value(v).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default()
}

/// One `--cell SHAPE=PROMPTS,CACHE,STATISTIC`: three independent axes, none implied by another.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellRequest {
    pub shape: String,
    pub prompts: Prompts,
    pub cache: Cache,
    pub statistic: CellStatistic,
}

impl FromStr for CellRequest {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let bad = || format!("--cell {s:?}: expected SHAPE=PROMPTS,CACHE,STATISTIC");
        let (shape, axes) = s.rsplit_once('=').ok_or_else(bad)?;
        let [p, c, st] = axes.split(',').collect::<Vec<_>>()[..] else { return Err(bad()) };
        Ok(CellRequest {
            shape: shape.trim().into(),
            prompts: axis(p, "prompts", "fixed, fresh or frozen")?,
            cache: axis(c, "cache", "warm, cold or append")?,
            statistic: axis(st, "statistic", "step_ms_ex_stalls, decode_tok_s, ttft_s_p50 or prefill_tok_s")?,
        })
    }
}

impl CellRequest {
    /// As given on the command line, from the parsed axes.
    pub(super) fn given(&self) -> String {
        format!("{}={},{},{}", self.shape, wire(&self.prompts), wire(&self.cache), wire(&self.statistic))
    }
}

/// A row's runner: verdict decides on the cell's statistic, it runs but nothing decides it (`not_decidable`), or
/// nothing runs it (`unsupported_combination`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RowState {
    Decidable,
    Descriptive,
    Unsupported,
}

/// One row of the cell table: its number, state, whether its blocks reuse one prompt set (`--fixed-class`) or draw
/// one per pass (`numerics`), and why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Row {
    pub number: u8,
    pub state: RowState,
    pub fixed_prompts: Option<bool>,
    pub reason: &'static str,
}

/// The row of a cell: the first match from the top, the last arm the fail-closed default (row 10). A cell is never
/// moved to a neighbouring row.
pub fn row(prompts: Prompts, cache: Cache, statistic: CellStatistic) -> Row {
    use {Cache::*, CellStatistic::*, Prompts::*, RowState::*};
    let r = |number, state, fixed_prompts, reason| Row { number, state, fixed_prompts, reason };
    match (prompts, cache, statistic) {
        (Frozen, _, _) => r(1, Unsupported, None, "no command replays recorded histories"),
        (_, Cold, _) => {
            r(2, Unsupported, None, "measure prefills and warms every prompt set; bench's cold prefill is single-arm")
        }
        (_, Append, _) => {
            r(3, Unsupported, None, "no paired runner appends to a cached prefix; bench's ramp is single-arm")
        }
        (Fixed, Warm, StepMsExStalls) => {
            r(4, Decidable, Some(true), "verdict decides fixed-prompt blocks on step time")
        }
        (Fresh, Warm, DecodeTokS) => {
            r(5, Decidable, Some(false), "verdict decides class numerics on per-stream decode")
        }
        (Fixed, Warm, DecodeTokS) => r(
            6,
            Descriptive,
            Some(true),
            "verdict decides fixed-prompt blocks on step time: decode only after a frames flag, or as a refuse-only look",
        ),
        (_, Warm, TtftSP50) => r(
            7,
            Descriptive,
            Some(prompts == Fixed),
            "measure times TTFT on warmed prompts; verdict has no TTFT statistic",
        ),
        (Fresh, Warm, StepMsExStalls) => r(8, Unsupported, None, "class numerics always decides on decode"),
        (Fixed | Fresh, Warm, PrefillTokS) => r(9, Unsupported, None, "measure records no prefill rate"),
        // Unreachable over today's axes (the table test walks all 36); a new axis value lands here, never on a row.
        #[allow(unreachable_patterns)]
        _ => r(10, Unsupported, None, "no row of the cell table matches: the fail-closed default"),
    }
}

impl Row {
    /// The class its blocks run under: `--fixed-class` for fixed prompts, numerics for fresh ones, none unsupported.
    pub(super) fn class(self, fixed: Option<ChangeClass>) -> Option<ChangeClass> {
        match self.fixed_prompts {
            Some(true) => fixed,
            Some(false) => Some(ChangeClass::Numerics),
            None => None,
        }
    }
}

/// The two decidable rows by statistic, the one table the plan reads them from: the verdict statistic, the cell
/// statistic of the same name, the class (none: `--fixed-class`) and the cell to restate to.
const DECIDING: [(Statistic, CellStatistic, Option<ChangeClass>, &str); 2] = [
    (
        Statistic::StepMsExStalls,
        CellStatistic::StepMsExStalls,
        None,
        "fixed,warm,step_ms_ex_stalls (class identical or kernel)",
    ),
    (
        Statistic::DecodeTokS,
        CellStatistic::DecodeTokS,
        Some(ChangeClass::Numerics),
        "fresh,warm,decode_tok_s (measure --class numerics)",
    ),
];

/// The verdict statistic of the same name, when verdict has one.
pub(super) fn verdict_statistic(c: CellStatistic) -> Option<Statistic> {
    DECIDING.iter().find(|d| d.1 == c).map(|d| d.0)
}

/// The statistic verdict decides a class's blocks on when no frames are flagged.
pub(super) fn class_statistic(k: ChangeClass) -> Statistic {
    let own = DECIDING.iter().find(|d| d.2 == Some(k));
    own.or_else(|| DECIDING.iter().find(|d| d.2.is_none())).map_or(Statistic::StepMsExStalls, |d| d.0)
}

/// The class of the decidable row for a statistic.
pub(super) fn deciding_class(s: Statistic, fixed: Option<ChangeClass>) -> Option<ChangeClass> {
    DECIDING.iter().find(|d| d.0 == s).and_then(|d| d.2).or(fixed)
}

/// The decidable cell for a statistic, as `next` offers it.
pub(super) fn restate(s: Statistic) -> &'static str {
    DECIDING.iter().find(|d| d.0 == s).map_or("", |d| d.3)
}

pub(super) fn command(class: Option<ChangeClass>) -> Option<String> {
    class.map(|k| match k {
        ChangeClass::Kernel => "measure --class kernel, then verdict --kl-report KL.json".into(),
        k => format!("measure --class {}", k.as_str()),
    })
}

pub(super) fn preparation(c: Cache) -> &'static str {
    match c {
        Cache::Warm => {
            "each prompt set prefilled with a 1-token request, then one untimed warm-up pass: the first timed pass is \
             warm"
        }
        Cache::Cold => "the first send of a nonce-unique prompt, nothing cached",
        Cache::Append => "a cached prefix plus a new suffix",
    }
}
