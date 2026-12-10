//! `session weights`: workload weights from a session corpus, in baseline request-seconds per busy server-hour
//! (docs/session-weights.md). A turn's seconds are measured (recorded on the baseline serving key, with its three
//! times), `modeled_seconds` (token counts over the baseline receipts' rates) or uncovered (a reason, never 0 s).
//! Intervals follow the causal shift, so a slower baseline delays what waited on a turn instead of overlapping it.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::coverage::{self, Strata, StratumSeconds, UncoveredTurns};
use super::{Corpus, Floor, FloorCell, History, LinkKind, MIN_LINEAGE_GROUPS, MIN_TURNS, Tier, Turn};
use super::{floor_partition, groups, passes_floor};
use crate::bench::receipt::{CellKind, Receipt};
use crate::bench::round6;
use crate::bench::score::{Objective, Profile, WORKLOAD_SCHEMA, sha256_bytes};
use crate::schema::{ContentKind, ShapeConfig};

pub const MAP_SCHEMA: &str = "sonde-llm/session-weights-map/v1";
pub const WEIGHTS_SCHEMA: &str = "sonde-llm/session-weights/v1";
/// A turn starts no earlier than every turn it waited on, at that turn's shifted end plus the recorded gap.
pub const INTERVAL_RULE: &str = "causal_shift/v1";
/// Levels start at the first bucket and only rise, each to the level its overlap gives, until none rises; outside
/// every bucket is the top. A round raises a level or ends the ascent, so it ends whatever the corpus or its order.
/// When it leaves a turn above the level its interval gives, the ascent runs once more from those levels, and that
/// result is kept only if no turn is left so.
pub const LEVEL_RULE: &str = "monotone_ascent_restart/v1";
/// A turn's recorded end this close after the submit of the turn that extends or retries it is clock jitter: the
/// later turn still waited for it.
pub const ORDER_JITTER_S: f64 = 0.05;
/// A kind's busy time sums its pools' busy times (a pool is one serving key, or one session on `unknown`): the same
/// grouping as concurrency, so the unit is the busy server-hour.
pub const BUSY_RULE: &str = "sum_of_pool_unions/v1";
/// `check --replay`'s full cache read: a turn extending an earlier one is an append when it read 90 % of that prompt.
const FULL_READ: f64 = 0.9;
/// What a modeled row assumed, counted in turns: a rung's cache evidence differs from the cell's, or a one-stream
/// rung prices a cell above c1.
const ASSUMPTIONS: [&str; 3] = ["append_rate_for_cold", "cold_rate_for_append", "c1_rate_at_cN"];
pub const COVERAGE_NOTE: &str = "Cold and append prefill cells never map to a measure shape (measure always \
prefills and warms): they keep their cell ID, and score reports them as not measured in these blocks. Coverage \
therefore stays below 1 by the prefill share until a paired cold or append runner exists; where that share exceeds \
1 - min_coverage, score answers not covered.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Class {
    Thinking,
    Prose,
    Code,
    Tool,
}

const CLASSES: [Class; 4] = [Class::Thinking, Class::Prose, Class::Code, Class::Tool];

impl Class {
    fn name(self) -> &'static str {
        ["thinking", "prose", "code", "tool"][self as usize]
    }
}

/// `sonde-llm/session-weights-map/v1`, private: the baseline build, the bucket edges, and the workload's own fields.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Map {
    pub schema: String,
    pub name: String,
    pub objective: Objective,
    #[serde(default)]
    pub margin_s_per_request_hour: Option<f64>,
    pub min_coverage: f64,
    pub baseline: Baseline,
    /// Strictly increasing: depth bucket i holds prompts of `[edges[i], edges[i + 1])` tokens.
    pub depth_edges: Vec<u64>,
    /// Strictly increasing: concurrency bucket i is `[edges[i], edges[i + 1])`, labelled `concurrency_levels[i]`.
    pub concurrency_edges: Vec<f64>,
    pub concurrency_levels: Vec<u32>,
    /// The content a class picks when two shapes match its cell; by default code picks `code`, the rest `prose`.
    #[serde(default)]
    pub class_content: BTreeMap<Class, ContentKind>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Baseline {
    pub serving_key: String,
    pub model: String,
    pub image_digest: String,
}

impl Map {
    /// Errors name fields, never values: the map holds the baseline's serving key and model.
    fn parse(bytes: &[u8]) -> Result<Map, String> {
        let map: Map = serde_json::from_slice(bytes)
            .map_err(|_| "the map is not a session-weights map (a field missing, unknown or of the wrong type)")?;
        let (d, c, levels) = (&map.depth_edges, &map.concurrency_edges, &map.concurrency_levels);
        let b = &map.baseline;
        let problem = if map.schema != MAP_SCHEMA {
            format!("schema: not {MAP_SCHEMA}")
        } else if d.len() < 2 || d.windows(2).any(|w| w[0] >= w[1]) {
            "depth_edges: two or more, strictly increasing".into()
        } else if c.len() < 2 || c.iter().any(|x| !x.is_finite()) || c.windows(2).any(|w| w[0] >= w[1]) {
            "concurrency_edges: two or more, finite and strictly increasing".into()
        } else if levels.len() != c.len() - 1
            || levels.iter().zip(c.windows(2)).any(|(&l, w)| !(w[0]..w[1]).contains(&(l as f64)))
        {
            "concurrency_levels: one per bucket, each inside its bucket".into()
        } else if b.serving_key == "unknown" || b.model.is_empty() || b.image_digest.len() < 8 {
            "baseline: a serving key other than `unknown`, a model and an image digest are required".into()
        } else if !b.image_digest.starts_with("sha256:") {
            "baseline.image_digest: not sha256:<hex>".into()
        } else {
            return Ok(map);
        };
        Err(format!("the map is refused: {problem}"))
    }

    fn depth(&self, tokens: u64) -> Option<usize> {
        self.depth_edges.windows(2).position(|w| (w[0]..w[1]).contains(&tokens))
    }

    /// The concurrency bucket's index; outside every bucket is the top, `concurrency_levels.len()`.
    fn bucket(&self, concurrency: f64) -> usize {
        let edges = self.concurrency_edges.windows(2);
        edges.clone().position(|w| (w[0]..w[1]).contains(&concurrency)).unwrap_or(edges.len())
    }

    fn content(&self, class: Class) -> ContentKind {
        let default = if class == Class::Code { ContentKind::Code } else { ContentKind::Prose };
        self.class_content.get(&class).copied().unwrap_or(default)
    }
}

/// A `measure` shape of a baseline receipt, and its decode rate when the shape is usable.
struct Shape {
    config: ShapeConfig,
    rate: Option<f64>,
    receipt: usize,
}

/// A prefill ramp rung of a baseline receipt; `append`: it read cached tokens, the evidence of an append rung.
struct Rung {
    depth: u64,
    rate: Option<f64>,
    receipt: usize,
    append: bool,
}

/// Every receipt must be the map's baseline build: `measure` blocks by their comparability key, other receipts by
/// their recipe. A usable decode rate needs a summary, neither `unmeasured` nor `void`, and a finite rate above 0.
fn rates(map: &Map, receipts: &[Vec<u8>]) -> Result<(Vec<Shape>, Vec<Rung>), String> {
    let (mut shapes, mut rungs) = (Vec::new(), Vec::new());
    let usable = |x: Option<f64>| x.filter(|x| x.is_finite() && *x > 0.0);
    for (n, bytes) in receipts.iter().enumerate().map(|(i, b)| (i + 1, b)) {
        let r = serde_json::from_slice::<Receipt>(bytes).ok().filter(|r| r.validate().is_ok());
        let mut r = r.ok_or_else(|| format!("--baseline-receipt {n} is not a valid receipt"))?;
        if let Some(b) = r.measure.as_mut() {
            crate::bench::verdict::read_legacy_misses(b, &r.notes);
        }
        let (model, digest) = match &r.measure {
            Some(b) => (&b.key.model, &b.key.image_digest),
            None => (&r.recipe.model, &r.recipe.image_digest),
        };
        if *model != map.baseline.model || digest.as_deref() != Some(map.baseline.image_digest.as_str()) {
            return Err(format!(
                "--baseline-receipt {n} is not the map's baseline build: another model or image digest, or no digest"
            ));
        }
        for m in r.measure.iter().flat_map(|b| &b.shapes) {
            let summary = m.summary.as_ref().filter(|_| m.unmeasured.is_none() && m.void.is_none());
            shapes.push(Shape { config: m.shape.clone(), rate: usable(summary.map(|s| s.decode_tok_s)), receipt: n });
        }
        for c in r.cells.iter().filter(|c| c.kind == CellKind::Prefill) {
            let (rate, append) = (usable(c.prefill_tok_s.filter(|_| c.requests > 0)), c.cached_tokens_p50 > Some(0.0));
            rungs.extend(c.depth_tokens().map(|depth| Rung { depth, rate, receipt: n, append }));
        }
    }
    shapes.sort_by(|a, b| a.config.id.cmp(&b.config.id));
    rungs.sort_by_key(|r| r.depth);
    if let Some(w) = shapes.windows(2).find(|w| w[0].config.id == w[1].config.id) {
        return Err(format!("shape {} is in two baseline receipts", w[0].config.id));
    }
    if rungs.windows(2).any(|w| w[0].depth == w[1].depth) {
        return Err("two baseline prefill rungs share one depth".into());
    }
    Ok((shapes, rungs))
}

/// The shape each decode cell maps to: equal concurrency and a depth bucket that holds the shape's `context_tokens`;
/// two matches are split by content; anything still ambiguous is refused, naming the shape IDs.
type Table = BTreeMap<(Class, usize, u32), Option<usize>>;

fn table(map: &Map, shapes: &[Shape]) -> Result<Table, String> {
    let mut table = Table::new();
    for (b, w) in map.depth_edges.windows(2).enumerate() {
        for &level in &map.concurrency_levels {
            let fits = |s: &ShapeConfig| s.concurrency == level && (w[0]..w[1]).contains(&s.context_tokens);
            let hits: Vec<usize> = (0..shapes.len()).filter(|&i| fits(&shapes[i].config)).collect();
            for class in CLASSES {
                let pick: Vec<usize> = match hits.len() {
                    0 | 1 => hits.clone(),
                    _ => hits.iter().copied().filter(|&i| shapes[i].config.content == map.content(class)).collect(),
                };
                if pick.len() != hits.len().min(1) {
                    let ids: Vec<&str> = hits.iter().map(|&i| shapes[i].config.id.as_str()).collect();
                    return Err(format!(
                        "shapes {} match the {} cell at c{level}, depth {} to {}, and content picks none or several: \
                         separate them with the map's buckets",
                        ids.join(", "),
                        class.name(),
                        w[0],
                        w[1]
                    ));
                }
                table.insert((class, b, level), pick.first().copied());
            }
        }
    }
    Ok(table)
}

/// How a turn's seconds were found; an uncovered turn names why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Label {
    Measured,
    ModeledSeconds,
    Uncovered(&'static str),
}

/// One cell's share of a turn: the prefill part, or one generation class's decode.
#[derive(Debug, Clone)]
struct Part {
    label: Label,
    /// The cell ID, or the family alone when the turn's cell is unknown.
    cell: String,
    /// None only for an uncovered modeled part: a measured part's seconds are known even when uncovered.
    seconds: Option<f64>,
    shape: Option<usize>,
    source: Option<String>,
    /// Indices into [`ASSUMPTIONS`].
    assumes: Vec<usize>,
}

fn part(label: Label, cell: String, seconds: Option<f64>) -> Part {
    Part { label, cell, seconds, shape: None, source: None, assumes: Vec::new() }
}

struct Ctx<'a> {
    corpus: &'a Corpus,
    map: Map,
    shapes: Vec<Shape>,
    rungs: Vec<Rung>,
    table: Table,
    measured: Vec<bool>,
    /// Per turn: an append (it extends an earlier turn and read 90 % of that prompt from cache), and its fresh
    /// prompt tokens (all of them when cold). None without `input_tokens`.
    prefill: Vec<Option<(bool, u64)>>,
    /// Per turn: the earlier turn it extends or retries, when the recording does not show them in parallel: its end
    /// is unknown or within [`ORDER_JITTER_S`] of this submit, or this turn's messages carry its reply.
    waits: Vec<Option<usize>>,
    session: Vec<usize>,
    group: Vec<usize>,
    /// Per session: its sub-agent sessions (a `parent` link to it), and the session it links to, of any kind.
    children: Vec<Vec<usize>>,
    origin: Vec<Option<usize>>,
}

type Placed = Vec<Option<(f64, Option<f64>)>>;

impl Ctx<'_> {
    /// A turn's parts, label and covered duration at a concurrency level. A turn has a duration only when every part
    /// has a cell, and a modeled one only when every part has a rate: a turn short of one is uncovered as a whole,
    /// measured or modeled. Only a covered turn is busy time.
    fn evaluate(&self, t: usize, level: Option<u32>) -> (Label, Vec<Part>, Option<f64>) {
        let r = &self.corpus.turns[t].recorded;
        let measured = self.measured[t];
        let bucket = r.input_tokens.and_then(|d| self.map.depth(d));
        let counts = r.class_tokens.as_ref().map(|c| [c.thinking, c.prose, c.code, c.tool]);
        let classified = counts.map(|c| c.iter().sum::<u64>());
        let classes = CLASSES.into_iter().zip(counts.unwrap_or_default()).filter(|(_, n)| *n > 0);
        let classes: Vec<(Class, u64)> = classes.collect();
        let rest = r.output_tokens.unwrap_or(0).saturating_sub(classified.unwrap_or(0));
        let (s, f, e) = (r.submit_s.unwrap_or(0.0), r.ttft_s.unwrap_or(0.0), r.end_s.unwrap_or(0.0));
        let split = r.output_tokens.filter(|&out| out > 0 && classified.is_some());
        let whole = if r.submit_s.is_none() {
            Some("no_submit_time")
        } else if self.prefill[t].is_none() || (!measured && (r.output_tokens.is_none() || classified.is_none())) {
            Some("no_counts")
        } else if bucket.is_none() {
            Some("depth_outside_buckets")
        } else if level.is_none() {
            Some("concurrency_outside_buckets")
        } else if measured && e > f && split.is_none() {
            Some("no_class_tokens")
        } else if rest > 0 {
            Some("unclassified_output")
        } else {
            None
        };
        let (append, fresh) = self.prefill[t].unwrap_or((false, 0));
        let edges = &self.map.depth_edges;
        let cell = bucket.zip(level).map(|(b, l)| (format!("d{}-{}", edges[b], edges[b + 1]), b, l));
        let prefill_cell = cell.as_ref().map_or("prefill".into(), |(d, _, l)| {
            format!("prefill/{}/{d}/c{l}", if append { "append" } else { "cold" })
        });
        let decode_cell =
            |c: Class| cell.as_ref().map_or("decode".into(), |(d, _, l)| format!("decode/{}/{d}/c{l}", c.name()));
        let shape = |c: Class| cell.as_ref().and_then(|(_, b, l)| self.table[&(c, *b, *l)]);
        if measured {
            let mut parts = vec![part(Label::Measured, prefill_cell, Some(f - s))];
            match split {
                Some(out) => {
                    let share = |n: u64| Some((e - f) * n as f64 / out as f64);
                    let decode = |&(c, n): &(Class, u64)| Part {
                        shape: shape(c),
                        ..part(Label::Measured, decode_cell(c), share(n))
                    };
                    parts.extend(classes.iter().map(decode));
                    parts.extend((rest > 0).then(|| part(Label::Measured, "decode".into(), share(rest))));
                }
                None => parts.extend((e > f).then(|| part(Label::Measured, "decode".into(), Some(e - f)))),
            }
            return match whole {
                // Uncovered: its recorded seconds are reported with the reason, out of busy time and concurrency.
                Some(why) => {
                    parts.iter_mut().for_each(|p| p.label = Label::Uncovered(why));
                    (Label::Uncovered(why), parts, None)
                }
                None => (Label::Measured, parts, Some(e - s)),
            };
        }
        let uncovered = |why: &'static str| {
            let mut parts = vec![part(Label::Uncovered(why), prefill_cell.clone(), None)];
            parts.extend(classes.iter().map(|&(c, _)| part(Label::Uncovered(why), decode_cell(c), None)));
            parts.extend((rest > 0).then(|| part(Label::Uncovered(why), "decode".into(), None)));
            (Label::Uncovered(why), parts, None)
        };
        let (Some(level), None) = (level, whole) else { return uncovered(whole.unwrap_or("no_counts")) };
        let (mut parts, mut why) = (Vec::new(), None);
        match self.rungs.iter().find(|g| g.depth >= r.input_tokens.unwrap_or(0)) {
            None => why = Some("depth_above_ramp"),
            Some(Rung { rate: None, .. }) => why = Some("no_baseline_rate"),
            Some(g @ Rung { rate: Some(rate), .. }) => parts.push(Part {
                source: Some(format!("receipt_{}/rung_{}", g.receipt, g.depth)),
                assumes: [!append && g.append, append && !g.append, level > 1]
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &on)| on.then_some(i))
                    .collect(),
                ..part(Label::ModeledSeconds, prefill_cell.clone(), Some(fresh as f64 / rate))
            }),
        }
        for &(c, n) in &classes {
            match shape(c).map(|i| (i, self.shapes[i].rate)) {
                None => why = why.or(Some("no_shape")),
                Some((_, None)) => why = why.or(Some("no_baseline_rate")),
                Some((i, Some(rate))) => parts.push(Part {
                    shape: Some(i),
                    source: Some(format!("receipt_{}/shape_{}", self.shapes[i].receipt, i + 1)),
                    ..part(Label::ModeledSeconds, decode_cell(c), Some(n as f64 / rate))
                }),
            }
        }
        match why {
            Some(why) => uncovered(why),
            None => {
                let duration = parts.iter().filter_map(|p| p.seconds).sum();
                (Label::ModeledSeconds, parts, Some(duration))
            }
        }
    }

    /// The causal shift, in recorded submit order. A turn's ordered predecessors are every placed turn of its session
    /// or of its sub-agent sessions whose recorded end is at or before its submit, plus the turn it waits for (see
    /// `waits`); failing any, its origin's ended turns, up the lineage chain. It starts at the latest
    /// of its submit, each predecessor's submit plus that one's shift, and each one's shifted end plus the recorded
    /// gap (0 when unknown): a max, so no tie or file order matters. A turn without a duration of its own keeps its
    /// recorded one, to hold its place.
    fn place(&self, durations: &[Option<f64>]) -> Placed {
        let turns = &self.corpus.turns;
        let rec = |i: usize| (turns[i].recorded.submit_s.unwrap_or(0.0), turns[i].recorded.end_s);
        let mut order: Vec<usize> = (0..turns.len()).filter(|&i| turns[i].recorded.submit_s.is_some()).collect();
        let key = |&i: &usize| (rec(i).0, rec(i).1.unwrap_or(f64::INFINITY), &turns[i].session_id, turns[i].turn_index);
        order.sort_by(|a, b| {
            let (x, y) = (key(a), key(b));
            x.0.total_cmp(&y.0).then(x.1.total_cmp(&y.1)).then((x.2, x.3).cmp(&(y.2, y.3)))
        });
        let mut placed: Placed = vec![None; turns.len()];
        let mut done: Vec<Vec<usize>> = vec![Vec::new(); self.children.len()];
        for i in order {
            let (submit, end) = rec(i);
            let via = |j: usize| {
                let (start, shifted_end) = placed[j]?;
                let gap = rec(j).1.map_or(0.0, |e| (submit - e).max(0.0));
                Some((submit + start - rec(j).0).max(shifted_end.map_or(start, |e| e + gap)))
            };
            let ended = |sessions: &[usize]| -> Vec<usize> {
                let mut v: Vec<usize> = sessions.iter().flat_map(|&s| done[s].iter().copied()).collect();
                v.retain(|&j| rec(j).1.is_some_and(|e| e <= submit));
                v
            };
            let s = self.session[i];
            let mut preds = ended(&[[s].as_slice(), &self.children[s]].concat());
            preds.extend(self.waits[i]);
            let mut at = s;
            while preds.is_empty()
                && let Some(o) = self.origin[at]
            {
                (preds, at) = (ended(&[o]), o);
            }
            let start = preds.into_iter().filter_map(via).fold(submit, f64::max);
            let length = durations[i].or_else(|| end.map(|e| e - submit));
            placed[i] = Some((start, length.map(|d| start + d)));
            done[s].push(i);
        }
        placed
    }

    /// The overlap pool: one kind and one serving key, and an `unknown` key is its session's alone.
    fn pool(&self, i: usize) -> (&str, &str, usize) {
        let t = &self.corpus.turns[i];
        let alone = if t.serving_key == "unknown" { self.session[i] } else { usize::MAX };
        (t.source_kind.as_str(), t.serving_key.as_str(), alone)
    }

    /// Each turn's concurrency bucket: its time-weighted overlap with the covered intervals of its pool, itself
    /// included. An unplaced turn is at the top.
    fn overlap(&self, placed: &Placed, covered: &[bool]) -> Vec<usize> {
        let mut pools: BTreeMap<_, Vec<(usize, f64, f64)>> = BTreeMap::new();
        for (i, p) in placed.iter().enumerate() {
            if let Some((s, Some(e))) = p.filter(|_| covered[i]) {
                pools.entry(self.pool(i)).or_default().push((i, s, e));
            }
        }
        let bucket = |i: usize| {
            let Some((s, e)) = placed[i] else { return self.map.concurrency_levels.len() };
            let e = e.unwrap_or(s);
            let others = pools.get(&self.pool(i)).into_iter().flatten().filter(|(j, ..)| *j != i);
            let share = |&(_, a, b): &(usize, f64, f64)| match e > s {
                true => (b.min(e) - a.max(s)).max(0.0) / (e - s),
                false => f64::from(u8::from(a <= s && s < b)),
            };
            self.map.bucket(1.0 + others.map(share).sum::<f64>())
        };
        (0..placed.len()).map(bucket).collect()
    }
}

/// What [`derive`] gives. Only `weights` and `terminal` may be shared; the per-turn vectors, in corpus order (the
/// shifted interval of a covered turn, its level, its label) and the busy seconds per kind are for tests.
pub struct Derived {
    pub workload: Profile,
    pub weights: Weights,
    pub intervals: Vec<Option<(f64, f64)>>,
    pub levels: Vec<Option<u32>>,
    pub labels: Vec<Label>,
    pub busy_s: BTreeMap<String, f64>,
    pub terminal: String,
    /// The private `workload-strata.json`; its `workload_sha256` is the caller's to set (the corpus bytes' sha256).
    pub strata: Strata,
}

pub struct Inputs<'a> {
    pub map: &'a [u8],
    pub receipts: &'a [Vec<u8>],
    /// `kind=share,…` summing to 1, or `pooled`.
    pub blend: &'a str,
    pub baseline_serving: &'a str,
}

/// `sonde-llm/session-weights/v1`: shareable, so keys are closed labels or cell IDs built from numbers, serving keys
/// are numbered as in the summary, and no token sum appears (the summary's by-kind sums would difference it). Every
/// seconds figure rests on the floor's turns and lineage groups among the turns that contribute seconds to it, or is
/// null with its reason in `withheld`.
#[derive(Debug, Clone, Serialize)]
pub struct Weights {
    pub schema: &'static str,
    pub corpus_tier: Tier,
    pub interval_rule: &'static str,
    pub level_rule: &'static str,
    pub busy_rule: &'static str,
    pub map_sha256: String,
    pub baseline: BaselineOut,
    pub floor: Floor,
    pub turns: u64,
    /// `shares` from `--blend`, or `pooled`.
    pub blend: &'static str,
    pub held_above_overlap: Held,
    /// Floored on covered turns: a kind with too few folds into `other`, which writes no cells.
    pub kinds: BTreeMap<String, KindRow>,
    pub uncovered: BTreeMap<String, UncoveredRow>,
    /// `shape_<n>` to the written cells that fold into it by summing.
    pub folds: BTreeMap<String, Vec<String>>,
    pub coverage: Coverage,
}

/// Why a figure is null: `under_floor` (the turns behind it are too few), `no_measured_turns` (no recorded seconds),
/// `folded_kinds` (the cells of kinds folded into `other`).
type Withheld = BTreeMap<&'static str, &'static str>;

#[derive(Debug, Clone, Serialize)]
pub struct BaselineOut {
    /// `serving_<n>` in the summary's numbering; null when the corpus has no turn on it.
    pub serving: Option<String>,
    /// sha256 of each `--baseline-receipt`, in argument order: `receipt_<n>` in rate sources.
    pub receipts: Vec<String>,
}

/// Covered turns whose level stayed above the one their final interval gives: their seconds and share of the weight.
#[derive(Debug, Clone, Serialize)]
pub struct Held {
    pub turns: u64,
    pub seconds: Option<f64>,
    pub weight_share: Option<f64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub withheld: Withheld,
}

#[derive(Debug, Clone, Serialize)]
pub struct KindRow {
    pub turns: u64,
    pub lineage_groups: u64,
    pub covered_turns: u64,
    pub share: f64,
    pub busy_s: f64,
    pub shifted_turns: u64,
    pub total_shift_s: Option<f64>,
    /// Per `measured/<cell>` or `modeled_seconds/<cell>`, floored: one kind's seconds and weights alone.
    pub cells: Option<BTreeMap<String, Row>>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub withheld: Withheld,
}

#[derive(Debug, Clone, Serialize)]
pub struct Row {
    pub turns: u64,
    pub lineage_groups: u64,
    pub seconds: f64,
    pub weight: f64,
    pub shape: Option<String>,
    pub rate_sources: Vec<String>,
    /// Turns per assumption that applies to the row.
    pub assumptions: BTreeMap<&'static str, u64>,
}

/// Turns without a cell: the measured ones' recorded seconds, outside the weights.
#[derive(Debug, Clone, Serialize)]
pub struct UncoveredRow {
    pub turns: u64,
    pub lineage_groups: u64,
    pub seconds: Option<f64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub withheld: Withheld,
}

#[derive(Debug, Clone, Serialize)]
pub struct Coverage {
    /// The prefill cells' share of the weight.
    pub prefill_share: Option<f64>,
    pub min_coverage: f64,
    pub note: &'static str,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub withheld: Withheld,
}

/// The turns and lineage groups behind a figure.
#[derive(Default)]
struct Who {
    turns: BTreeSet<usize>,
    groups: BTreeSet<usize>,
}

impl Who {
    fn add(&mut self, turn: usize, group: usize) {
        self.turns.insert(turn);
        self.groups.insert(group);
    }

    /// A figure over these turns may be written: none (it is 0) or the floor's.
    fn writable(&self) -> bool {
        self.turns.is_empty() || passes_floor(self)
    }
}

impl FloorCell for Who {
    fn turns(&self) -> u64 {
        self.turns.len() as u64
    }

    fn lineage_groups(&self) -> u64 {
        self.groups.len() as u64
    }

    fn absorb(&mut self, o: Self) {
        self.turns.extend(o.turns);
        self.groups.extend(o.groups);
    }
}

/// A cell or uncovered row: `who` is every turn in it (its floor), `timed` the turns whose seconds it sums.
#[derive(Default)]
struct Acc {
    who: Who,
    timed: Who,
    seconds: f64,
    weight: f64,
    shapes: BTreeSet<usize>,
    sources: BTreeSet<String>,
    assumed: [BTreeSet<usize>; 3],
}

impl FloorCell for Acc {
    fn turns(&self) -> u64 {
        self.who.turns()
    }

    fn lineage_groups(&self) -> u64 {
        self.who.lineage_groups()
    }

    fn absorb(&mut self, o: Self) {
        self.who.absorb(o.who);
        self.timed.absorb(o.timed);
        (self.seconds, self.weight) = (self.seconds + o.seconds, self.weight + o.weight);
        self.shapes.extend(o.shapes);
        self.sources.extend(o.sources);
        self.assumed.iter_mut().zip(o.assumed).for_each(|(a, b)| a.extend(b));
    }
}

/// A kind, floored on its covered turns: its busy time and every cell rest on them. A folded kind keeps no cells.
#[derive(Default)]
struct KindAcc {
    covered: Who,
    all: Who,
    shifted: Who,
    shift_s: f64,
    members: BTreeSet<String>,
    cells: BTreeMap<String, Acc>,
}

impl FloorCell for KindAcc {
    fn turns(&self) -> u64 {
        self.covered.turns()
    }

    fn lineage_groups(&self) -> u64 {
        self.covered.lineage_groups()
    }

    fn absorb(&mut self, o: Self) {
        self.covered.absorb(o.covered);
        self.all.absorb(o.all);
        self.shifted.absorb(o.shifted);
        self.shift_s += o.shift_s;
        self.members.extend(o.members);
    }
}

fn union_length(mut v: Vec<(f64, f64)>) -> f64 {
    v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let (mut total, mut run) = (0.0, None::<(f64, f64)>);
    for (s, e) in v {
        run = match run {
            Some((a, b)) if s <= b => Some((a, b.max(e))),
            Some((a, b)) => {
                total += b - a;
                Some((s, e))
            }
            None => Some((s, e)),
        };
    }
    total + run.map_or(0.0, |(a, b)| b - a)
}

/// `--blend`: `kind=share,…`, each share finite and above 0, summing to 1; or `pooled` (None).
fn parse_blend(s: &str) -> Result<Option<BTreeMap<String, f64>>, String> {
    if s == "pooled" {
        return Ok(None);
    }
    let mut shares = BTreeMap::new();
    for item in s.split(',') {
        let (kind, share) = item.split_once('=').ok_or("--blend is not kind=share,… or pooled")?;
        let share: f64 = share.trim().parse().map_err(|_| "a --blend share is not a number")?;
        if !(share.is_finite() && share > 0.0) || shares.insert(kind.trim().to_string(), share).is_some() {
            return Err("a --blend share is not above 0, or a kind is named twice".into());
        }
    }
    if (shares.values().sum::<f64>() - 1.0).abs() > 1e-6 {
        return Err("the --blend shares do not sum to 1".into());
    }
    Ok(Some(shares))
}

/// Weights from a validated corpus. Every error is an input error (exit 2) and names no corpus value.
pub fn derive(corpus: &Corpus, inputs: &Inputs) -> Result<Derived, String> {
    let map = Map::parse(inputs.map)?;
    if inputs.baseline_serving != map.baseline.serving_key {
        return Err("--baseline-serving differs from the map's baseline serving key".into());
    }
    let blend = parse_blend(inputs.blend)?;
    let (shapes, rungs) = rates(&map, inputs.receipts)?;
    let table = table(&map, &shapes)?;
    let turns = &corpus.turns;
    let (ids, group) = groups(corpus);
    let session: Vec<usize> = turns.iter().map(|t| ids[t.session_id.as_str()]).collect();
    let (mut children, mut origin) = (vec![Vec::new(); ids.len()], vec![None; ids.len()]);
    for (t, &s) in turns.iter().zip(&session) {
        if let Some(link) = t.lineage.first() {
            let o = ids[link.session_id.as_str()];
            origin[s] = Some(o);
            if link.kind == LinkKind::Parent && !children[o].contains(&s) {
                children[o].push(s);
            }
        }
    }
    let index: BTreeMap<(&str, u64), usize> =
        turns.iter().enumerate().map(|(i, t)| ((t.session_id.as_str(), t.turn_index), i)).collect();
    let follows: Vec<Option<usize>> = turns
        .iter()
        .map(|t| match t.history {
            History::Extends(k) | History::Retry(k) => index.get(&(t.session_id.as_str(), k)).copied(),
            _ => None,
        })
        .collect();
    let prefill = turns.iter().zip(&follows).map(|(t, f)| {
        let (input, cached) = (t.recorded.input_tokens?, t.recorded.cached_input_tokens);
        let prev = f.filter(|_| matches!(t.history, History::Extends(_))).and_then(|k| turns[k].recorded.input_tokens);
        let append = prev.zip(cached).is_some_and(|(p, c)| c as f64 >= FULL_READ * p as f64);
        Some((append, if append { input - cached.unwrap_or(0) } else { input }))
    });
    // Messages carry the reply when the one after the earlier turn's messages is an assistant message.
    let replied = |t: &Turn, k: usize| {
        let next = t.messages.get(turns[k].messages.len()).and_then(|m| m.get("role"));
        matches!(t.history, History::Extends(_)) && next.and_then(Value::as_str) == Some("assistant")
    };
    let waits = turns.iter().zip(&follows).map(|(t, f)| {
        let submit = t.recorded.submit_s.unwrap_or(f64::INFINITY);
        f.filter(|&k| replied(t, k) || turns[k].recorded.end_s.is_none_or(|e| e <= submit + ORDER_JITTER_S))
    });
    let baseline = |t: &Turn| t.serving_key == inputs.baseline_serving;
    let times = |t: &Turn| t.recorded.submit_s.is_some() && t.recorded.ttft_s.is_some() && t.recorded.end_s.is_some();
    let ctx = Ctx {
        corpus,
        measured: turns.iter().map(|t| baseline(t) && times(t)).collect(),
        prefill: prefill.collect(),
        waits: waits.collect(),
        group: session.iter().map(|&s| group[s]).collect(),
        session,
        children,
        origin,
        map,
        shapes,
        rungs,
        table,
    };
    let top = ctx.map.concurrency_levels.len();
    let first = ctx.ascend(vec![0; turns.len()]);
    let round = match first.stuck(top) {
        true => Some(ctx.ascend(first.overlap.clone())).filter(|again| !again.stuck(top)).unwrap_or(first),
        false => first,
    };
    finish(&ctx, inputs, blend, round)
}

/// One settled ascent: each turn's level index, its parts, its placement and the bucket its interval gives.
struct Round {
    levels: Vec<usize>,
    evals: Vec<(Label, Vec<Part>, Option<f64>)>,
    placed: Placed,
    overlap: Vec<usize>,
}

impl Round {
    /// The ascent left a turn above its interval's level: a covered turn held above it, or a turn uncovered at the
    /// top whose interval now fits a bucket.
    fn stuck(&self, top: usize) -> bool {
        (0..self.levels.len()).any(|t| match self.evals[t] {
            (_, _, Some(_)) => self.levels[t] > self.overlap[t],
            (label, ..) => label == Label::Uncovered("concurrency_outside_buckets") && self.overlap[t] < top,
        })
    }
}

impl Ctx<'_> {
    /// Monotone ascent from `levels`: a round either raises a level or ends it, and levels are bounded by the top.
    fn ascend(&self, mut levels: Vec<usize>) -> Round {
        loop {
            let level = |t: usize| self.map.concurrency_levels.get(levels[t]).copied();
            let evals: Vec<_> = (0..levels.len()).map(|t| self.evaluate(t, level(t))).collect();
            let durations: Vec<Option<f64>> = evals.iter().map(|e| e.2).collect();
            let placed = self.place(&durations);
            let overlap = self.overlap(&placed, &durations.iter().map(Option::is_some).collect::<Vec<_>>());
            let raised: Vec<usize> = levels.iter().zip(&overlap).map(|(a, b)| *a.max(b)).collect();
            if raised == levels {
                return Round { levels, evals, placed, overlap };
            }
            levels = raised;
        }
    }
}

fn finish(ctx: &Ctx, inputs: &Inputs, blend: Option<BTreeMap<String, f64>>, round: Round) -> Result<Derived, String> {
    let Round { levels, evals, placed, overlap } = round;
    let turns = &ctx.corpus.turns;
    let intervals: Vec<Option<(f64, f64)>> = placed
        .iter()
        .zip(&evals)
        .map(|(p, e)| p.and_then(|(s, end)| end.filter(|_| e.2.is_some()).map(|end| (s, end))))
        .collect();
    let mut busy_s: BTreeMap<String, f64> = turns.iter().map(|t| (t.source_kind.clone(), 0.0)).collect();
    let mut pools: BTreeMap<_, Vec<(f64, f64)>> = BTreeMap::new();
    for (i, iv) in intervals.iter().enumerate() {
        pools.entry(ctx.pool(i)).or_default().extend(*iv);
    }
    for ((kind, ..), v) in pools {
        *busy_s.entry(kind.to_string()).or_default() += union_length(v);
    }
    let pooled = blend.is_none();
    let shares = blend.unwrap_or_else(|| {
        let total: f64 = busy_s.values().sum();
        busy_s.iter().map(|(k, b)| (k.clone(), b / total)).collect()
    });
    if busy_s.keys().any(|k| !shares.contains_key(k)) {
        return Err("a corpus kind is missing from --blend".into());
    }
    if shares.keys().any(|k| busy_s.get(k).is_none_or(|b| *b <= 0.0)) {
        return Err(
            "a --blend kind has no baseline busy time: it is not in the corpus, or no turn of it has seconds".into()
        );
    }
    let per_hour = |t: &Turn| shares[&t.source_kind] * 3600.0 / busy_s[&t.source_kind];
    let (mut kinds, mut uncovered) = (BTreeMap::<String, KindAcc>::new(), BTreeMap::<String, Acc>::new());
    let (mut weights, mut total, mut prefill) = (BTreeMap::<String, f64>::new(), 0.0, Vec::new());
    let (mut held, mut held_s, mut held_w) = (Who::default(), 0.0, 0.0);
    for (i, (t, (_, parts, duration))) in turns.iter().zip(&evals).enumerate() {
        let g = ctx.group[i];
        let kind = kinds.entry(t.source_kind.clone()).or_default();
        kind.members.insert(t.source_kind.clone());
        kind.all.add(i, g);
        let shift = placed[i].map_or(0.0, |(s, _)| s - t.recorded.submit_s.unwrap_or(s));
        if shift > 1e-9 {
            kind.shifted.add(i, g);
            kind.shift_s += shift;
        }
        let is_held = duration.is_some() && levels[i] > overlap[i];
        if let Some(d) = duration {
            kind.covered.add(i, g);
            if is_held {
                held.add(i, g);
                held_s += d;
            }
        }
        for p in parts {
            let (key, covered) = match p.label {
                Label::Measured => (format!("measured/{}", p.cell), true),
                Label::ModeledSeconds => (format!("modeled_seconds/{}", p.cell), true),
                Label::Uncovered(why) => (format!("{why}/{}", p.cell), false),
            };
            let acc = if covered {
                kind.cells.entry(key.clone()).or_default()
            } else {
                uncovered.entry(key.clone()).or_default()
            };
            acc.who.add(i, g);
            if let Some(s) = p.seconds {
                acc.timed.add(i, g);
                acc.seconds += s;
            }
            acc.shapes.extend(p.shape);
            acc.sources.extend(p.source.clone());
            for &a in &p.assumes {
                acc.assumed[a].insert(i);
            }
            if covered {
                let w = p.seconds.unwrap_or(0.0) * per_hour(t);
                acc.weight += w;
                total += w;
                held_w += if is_held { w } else { 0.0 };
                let id = p.shape.map_or(p.cell.clone(), |s| ctx.shapes[s].config.id.clone());
                *weights.entry(id).or_default() += w;
                if p.cell.starts_with("prefill") {
                    prefill.push((i, key, w));
                }
            }
        }
    }
    let row = |key: &str, a: &Acc| Row {
        turns: a.turns(),
        lineage_groups: a.lineage_groups(),
        seconds: round6(a.seconds),
        weight: round6(a.weight),
        // A cell maps to at most one shape; `other` merges cells, so it names none.
        shape: a.shapes.first().filter(|_| key != "other").map(|s| format!("shape_{}", s + 1)),
        rate_sources: a.sources.iter().cloned().collect(),
        assumptions: ASSUMPTIONS
            .into_iter()
            .zip(&a.assumed)
            .filter(|(_, s)| !s.is_empty())
            .map(|(n, s)| (n, s.len() as u64))
            .collect(),
    };
    // Cells are written per kind, so no row mixes two kinds' seconds-to-weight ratios (under `--blend` shares
    // they differ, and a mixed row's weight would split its seconds by kind); a folded kind writes none.
    let (mut kind_rows, mut written) = (BTreeMap::new(), BTreeSet::new());
    for (k, a) in floor_partition(kinds, "other").unwrap_or_default() {
        let total_shift_s = a.shifted.writable().then(|| round6(a.shift_s));
        let cells = (k != "other").then(|| {
            let cells = floor_partition(a.cells, "other").unwrap_or_default();
            written.extend(cells.keys().filter(|c| *c != "other").map(|c| (k.clone(), c.clone())));
            cells.iter().map(|(c, acc)| (c.clone(), row(c, acc))).collect::<BTreeMap<_, _>>()
        });
        let mut withheld = Withheld::new();
        withheld.extend(total_shift_s.is_none().then_some(("total_shift_s", "under_floor")));
        withheld.extend(cells.is_none().then_some(("cells", "folded_kinds")));
        let row = KindRow {
            turns: a.all.turns(),
            lineage_groups: a.all.lineage_groups(),
            covered_turns: a.covered.turns(),
            share: round6(a.members.iter().map(|m| shares[m]).sum()),
            busy_s: round6(a.members.iter().map(|m| busy_s[m]).sum()),
            shifted_turns: a.shifted.turns(),
            total_shift_s,
            cells,
            withheld,
        };
        kind_rows.insert(k, row);
    }
    let uncovered = floor_partition(uncovered, "other").unwrap_or_default().into_iter().map(|(k, a)| {
        let why = match a.timed.turns.is_empty() {
            true => Some("no_measured_turns"),
            false => (!passes_floor(&a.timed)).then_some("under_floor"),
        };
        let row = UncoveredRow {
            turns: a.turns(),
            lineage_groups: a.lineage_groups(),
            seconds: why.is_none().then(|| round6(a.seconds)),
            withheld: why.map(|w| ("seconds", w)).into_iter().collect(),
        };
        (k, row)
    });
    let mut folds: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (cell, row) in kind_rows.values().flat_map(|k| k.cells.iter().flatten()) {
        if let (Some(shape), Some((_, cell))) = (&row.shape, cell.split_once('/')) {
            folds.entry(shape.clone()).or_default().insert(cell.to_string());
        }
    }
    let folds = folds.into_iter().filter(|(_, v)| v.len() > 1).map(|(k, v)| (k, v.into_iter().collect())).collect();
    let weights: BTreeMap<String, f64> =
        weights.into_iter().map(|(k, w)| (k, round6(w))).filter(|(_, w)| *w > 0.0).collect();
    let map = &ctx.map;
    let workload = Profile {
        schema: WORKLOAD_SCHEMA.into(),
        name: map.name.clone(),
        objective: map.objective,
        margin_s_per_request_hour: map.margin_s_per_request_hour,
        min_coverage: map.min_coverage,
        weights,
    };
    workload.validate().map_err(|e| format!("the derived workload is refused: {e}"))?;
    let keys: BTreeSet<&str> = turns.iter().map(|t| t.serving_key.as_str()).filter(|k| *k != "unknown").collect();
    let serving = keys.iter().position(|k| *k == inputs.baseline_serving).map(|n| format!("serving_{}", n + 1));
    // The prefill share less the written prefill rows is the prefill weight of the turns not in one: in `other`
    // cells, or in folded kinds. Those turns must pass the floor.
    let mut unwritten = Who::default();
    for (i, key, _) in &prefill {
        if !written.contains(&(turns[*i].source_kind.clone(), key.clone())) {
            unwritten.add(*i, ctx.group[*i]);
        }
    }
    let prefill_w: f64 = prefill.iter().map(|p| p.2).sum();
    let prefill_share = (!kind_rows.is_empty() && unwritten.writable()).then(|| round6(prefill_w / total));
    let held_ok = held.writable();
    let held_withheld = [("seconds", "under_floor"), ("weight_share", "under_floor")];
    let held = Held {
        turns: held.turns(),
        seconds: held_ok.then(|| round6(held_s)),
        weight_share: held_ok.then(|| round6(held_w / total)),
        withheld: if held_ok { Withheld::new() } else { held_withheld.into() },
    };
    let coverage = Coverage {
        prefill_share,
        min_coverage: map.min_coverage,
        note: COVERAGE_NOTE,
        withheld: prefill_share.map_or_else(|| [("prefill_share", "under_floor")].into(), |_| Withheld::new()),
    };
    let labels: Vec<Label> = evals.iter().map(|e| e.0).collect();
    let count = |f: fn(&Label) -> bool| labels.iter().filter(|l| f(l)).count();
    let withheld = |v: Option<f64>| v.map_or("withheld: under the floor".into(), |s| s.to_string());
    let terminal = format!(
        "session weights: {} turns: {} measured, {} modeled_seconds, {} uncovered; intervals by {INTERVAL_RULE}, \
         levels by {LEVEL_RULE}; {} weights\ncovered turns held above their overlap: {}, weight share {}\n\
         prefill share of the weight: {}\n{COVERAGE_NOTE}\n",
        turns.len(),
        count(|l| *l == Label::Measured),
        count(|l| *l == Label::ModeledSeconds),
        count(|l| matches!(l, Label::Uncovered(_))),
        workload.weights.len(),
        held.turns,
        withheld(held.weight_share),
        withheld(prefill_share),
    );
    let weights = Weights {
        schema: WEIGHTS_SCHEMA,
        corpus_tier: ctx.corpus.tier,
        interval_rule: INTERVAL_RULE,
        level_rule: LEVEL_RULE,
        busy_rule: BUSY_RULE,
        map_sha256: sha256_bytes(inputs.map),
        baseline: BaselineOut { serving, receipts: inputs.receipts.iter().map(|r| sha256_bytes(r)).collect() },
        floor: Floor { min_turns: MIN_TURNS, min_lineage_groups: MIN_LINEAGE_GROUPS },
        turns: turns.len() as u64,
        blend: if pooled { "pooled" } else { "shares" },
        held_above_overlap: held,
        kinds: kind_rows,
        uncovered: uncovered.collect(),
        folds,
        coverage,
    };
    let strata = strata(ctx, inputs, &evals, &placed);
    let levels = levels.iter().map(|&l| map.concurrency_levels.get(l).copied()).collect();
    Ok(Derived { workload, weights, intervals, levels, labels, busy_s, terminal, strata })
}

/// `session coverage`'s strata: decode seconds per `d<lo>-<hi>/c<level>`, every class and kind pooled, split measured
/// and modeled; the uncovered turns per reason; denominators over every turn with known seconds, uncovered measured
/// turns included (their recorded interval at its shifted start), so the busy time here can exceed the weights'.
fn strata(ctx: &Ctx, inputs: &Inputs, evals: &[(Label, Vec<Part>, Option<f64>)], placed: &Placed) -> Strata {
    let (mut strata, mut uncovered) = (BTreeMap::<String, StratumSeconds>::new(), BTreeMap::new());
    let (mut prefill, mut pools, mut span) = (0.0, BTreeMap::<_, Vec<_>>::new(), (f64::INFINITY, f64::NEG_INFINITY));
    for (i, (label, parts, _)) in evals.iter().enumerate() {
        let timed = parts.iter().any(|p| p.seconds.is_some());
        if let Label::Uncovered(why) = label {
            let u: &mut UncoveredTurns = uncovered.entry(why.to_string()).or_default();
            (u.turns, u.timed_turns) = (u.turns + 1, u.timed_turns + u64::from(timed));
        }
        for p in parts {
            let (Some(s), stratum) = (p.seconds, p.cell.splitn(3, '/').nth(2)) else { continue };
            match (p.label, stratum) {
                _ if p.cell.starts_with("prefill") => prefill += s,
                (Label::Uncovered(why), _) => uncovered.entry(why.to_string()).or_default().decode_s += s,
                (Label::Measured, Some(k)) => strata.entry(k.to_string()).or_default().measured_s += s,
                (_, Some(k)) => strata.entry(k.to_string()).or_default().modeled_s += s,
                (_, None) => unreachable!("a covered decode part has a cell"),
            }
        }
        if let Some((a, Some(b))) = placed[i].filter(|_| timed) {
            pools.entry(ctx.pool(i)).or_default().push((a, b));
            span = (span.0.min(a), span.1.max(b));
        }
    }
    for x in strata.values_mut() {
        (x.measured_s, x.modeled_s) = (round6(x.measured_s), round6(x.modeled_s));
    }
    uncovered.values_mut().for_each(|u| u.decode_s = round6(u.decode_s));
    // Summed from the rounded figures, in the order `session coverage` sums them, so its identity holds to the bit.
    let decode_s = strata.values().map(|x| x.measured_s + x.modeled_s).sum::<f64>()
        + uncovered.values().map(|u| u.decode_s).sum::<f64>();
    Strata {
        schema: coverage::STRATA_SCHEMA.into(),
        source: coverage::Source::SessionWeights,
        workload_sha256: String::new(),
        map_sha256: sha256_bytes(inputs.map),
        baseline: coverage::Baseline { image_digest: ctx.map.baseline.image_digest.clone() },
        busy_rule: coverage::BusyRule::SumOfPoolUnions,
        denominators: coverage::Denominators {
            request_s: decode_s + round6(prefill),
            decode_s,
            busy_s: round6(pools.into_values().map(union_length).sum()),
            clock_span_s: round6((span.1 - span.0).max(0.0)),
        },
        strata,
        uncovered,
    }
}
