//! `session split`, `session export` and `session kl-coverage` (docs/session-split.md). Lineage groups go to a
//! calibration or an evaluation side, stratified by kind; KL prompts come from the evaluation side only and calibration
//! text from the calibration side only; the KL those prompts gave is then summed per category, floored. Every file here
//! is private, except the split summary (shareable) and `kl-coverage.json` (a lab file).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::{Acc, Corpus, Counts, Floor, FloorCell, MIN_LINEAGE_GROUPS, MIN_TURNS, Tier, Turn, floor_partition};
use crate::hygiene::keyed;
use crate::kl::sampled::{PROMPTS_SCHEMA, RESERVED, SampledCorpus, canonical_json, parse_prompts, sha256_hex};
use crate::kl::{Comparison, same_tier};

pub const SPLIT_SCHEMA: &str = "sonde-llm/session-split/v1";
pub const SPLIT_SUMMARY_SCHEMA: &str = "sonde-llm/session-split-summary/v1";
pub const ID_MAP_SCHEMA: &str = "sonde-llm/session-id-map/v1";
pub const COVERAGE_SCHEMA: &str = "sonde-llm/kl-coverage/v1";
/// A non-system message at least this long, in `session check`'s estimate (canonical JSON bytes / 4), may not appear
/// on both sides.
pub const SHARED_MESSAGE_TOKENS: u64 = 64;
/// An entry's category, from its recorded turn's dominant class (tool, code, thinking, prose); a tie goes to the
/// earlier one here.
pub const CATEGORIES: [&str; 4] = ["tool-syntax", "code", "reasoning", "prose"];
/// What an entry's category describes: the recorded turn, not the sampled completion.
pub const CATEGORY_SOURCE: &str = "recorded_class";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Calibration,
    Evaluation,
}

impl Side {
    pub fn label(self) -> &'static str {
        match self {
            Side::Calibration => "calibration",
            Side::Evaluation => "evaluation",
        }
    }
}

/// `split.json` (`sonde-llm/session-split/v1`): private, since it names sessions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Split {
    pub schema: String,
    pub text_tier: Tier,
    /// sha256 of the corpus file's bytes: `session export` reads this corpus only.
    pub corpus_sha256: String,
    pub seed: String,
    pub holdout: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub single_group: Option<Side>,
    pub shared_by_both_sides: Shared,
    pub groups: Vec<Group>,
}

/// System prompts and tool definitions are shared by both sides by design: the distinct ones that are.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shared {
    pub system_messages: u64,
    pub tool_definitions: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Group {
    pub side: Side,
    /// The group's kinds, joined by `+`: the stratum it was assigned in.
    pub stratum: String,
    /// sha256 of (seed, the group's first session ID): the order groups are assigned in.
    pub key: String,
    pub sessions: Vec<String>,
}

/// Every turn's side and lineage group key, by session.
fn sides(split: &Split) -> BTreeMap<&str, (Side, &str)> {
    let each = split.groups.iter().map(|g| g.sessions.iter().map(move |s| (s.as_str(), (g.side, g.key.as_str()))));
    each.flatten().collect()
}

/// A message's text: without the call IDs a client draws per session (`tool_call_id`, `tool_calls[].id`), so one tool
/// output read in two sessions is one text.
fn without_ids(m: &Value) -> Value {
    let mut m = m.clone();
    if let Some(o) = m.as_object_mut() {
        o.remove("tool_call_id");
        for call in o.get_mut("tool_calls").and_then(Value::as_array_mut).into_iter().flatten() {
            if let Some(c) = call.as_object_mut() {
                c.remove("id");
            }
        }
    }
    m
}

/// Per hash, the first line on the calibration and on the evaluation side; the pairs seen on both.
fn straddling<K>(seen: &BTreeMap<K, [Option<usize>; 2]>) -> Vec<(usize, usize)> {
    seen.values().filter_map(|[a, b]| a.zip(*b)).collect()
}

/// Assigns each lineage group a side: within each stratum, groups in sha256(seed, group) order, the first
/// `round(holdout × n)` (at least one, and one short of all) to evaluation. Refused: a stratum of one group without
/// `single`, and a request hash or a long non-system message on both sides.
pub fn split(
    corpus: &Corpus,
    corpus_sha256: &str,
    seed: &str,
    holdout: f64,
    single: Option<Side>,
) -> Result<Split, String> {
    if !(holdout > 0.0 && holdout < 1.0) {
        return Err("--holdout is a fraction strictly between 0 and 1".into());
    }
    let (ids, group) = super::groups(corpus);
    let mut members: BTreeMap<usize, (Vec<&str>, BTreeSet<&str>)> = BTreeMap::new();
    for (session, i) in &ids {
        members.entry(group[*i]).or_default().0.push(session);
    }
    for t in &corpus.turns {
        members.entry(group[ids[t.session_id.as_str()]]).or_default().1.insert(&t.source_kind);
    }
    let mut strata: BTreeMap<String, Vec<(String, usize)>> = BTreeMap::new();
    for (g, (sessions, kinds)) in &members {
        let key = sha256_hex(&canonical_json(&json!([seed, sessions[0]])));
        strata.entry(kinds.iter().copied().collect::<Vec<_>>().join("+")).or_default().push((key, *g));
    }
    let (mut side, mut lone) = (BTreeMap::new(), 0);
    for groups in strata.values_mut() {
        groups.sort();
        let n = groups.len();
        let evaluation = match (n, single) {
            (1, Some(s)) => usize::from(s == Side::Evaluation),
            (1, None) => {
                lone += 1;
                continue;
            }
            _ => ((holdout * n as f64).round() as usize).clamp(1, n - 1),
        };
        for (k, (_, g)) in groups.iter().enumerate() {
            side.insert(*g, if k < evaluation { Side::Evaluation } else { Side::Calibration });
        }
    }
    if lone > 0 {
        return Err(format!(
            "{lone} kind(s) hold a single lineage group, which one side would lack: pass --single-group \
             calibration|evaluation"
        ));
    }
    let side_of = |t: &Turn| side[&group[ids[t.session_id.as_str()]]];
    let mut requests: BTreeMap<&str, [Option<usize>; 2]> = BTreeMap::new();
    let mut messages: BTreeMap<String, [Option<usize>; 2]> = BTreeMap::new();
    let (mut system, mut tools): (BTreeMap<String, [bool; 2]>, BTreeMap<String, [bool; 2]>) = Default::default();
    for t in &corpus.turns {
        let s = side_of(t) as usize;
        requests.entry(&t.corpus_request_sha256).or_default()[s].get_or_insert(t.line);
        for m in &t.messages {
            let canon = canonical_json(&without_ids(m));
            if m.get("role").and_then(Value::as_str) == Some("system") {
                system.entry(sha256_hex(&canon)).or_default()[s] = true;
            } else if (canon.len() as u64).div_ceil(4) >= SHARED_MESSAGE_TOKENS {
                messages.entry(sha256_hex(&canon)).or_default()[s].get_or_insert(t.line);
            }
        }
        for tool in t.request.get("tools").and_then(Value::as_array).into_iter().flatten() {
            tools.entry(sha256_hex(&canonical_json(tool))).or_default()[s] = true;
        }
    }
    let (r, m) = (straddling(&requests), straddling(&messages));
    if let Some((a, b)) = r.first().or(m.first()) {
        return Err(format!(
            "{} request hashes and {} non-system messages of {SHARED_MESSAGE_TOKENS}+ estimated tokens appear on both \
             sides (first: lines {a} and {b}): the sides would share text",
            r.len(),
            m.len()
        ));
    }
    let both = |m: &BTreeMap<String, [bool; 2]>| m.values().filter(|[a, b]| *a && *b).count() as u64;
    let mut groups: Vec<Group> = strata
        .iter()
        .flat_map(|(stratum, gs)| gs.iter().map(move |(key, g)| (stratum, key, g)))
        .map(|(stratum, key, g)| Group {
            side: side[g],
            stratum: stratum.clone(),
            key: key.clone(),
            sessions: members[g].0.iter().map(|s| s.to_string()).collect(),
        })
        .collect();
    groups.sort_by(|a, b| a.key.cmp(&b.key));
    Ok(Split {
        schema: SPLIT_SCHEMA.into(),
        text_tier: corpus.tier,
        corpus_sha256: corpus_sha256.into(),
        seed: seed.into(),
        holdout,
        single_group: single,
        shared_by_both_sides: Shared { system_messages: both(&system), tool_definitions: both(&tools) },
        groups,
    })
}

/// `sonde-llm/session-split-summary/v1`: shareable, counts only, no ID, floored per side.
#[derive(Debug, Clone, Serialize)]
pub struct SplitSummary {
    pub schema: &'static str,
    pub corpus_tier: Tier,
    pub floor: Floor,
    pub holdout: f64,
    pub shared_by_both_sides: Shared,
    pub sides: BTreeMap<&'static str, SideSummary>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct SideSummary {
    /// Null when the side as a whole is under the floor.
    pub totals: Option<Counts>,
    /// Per kind, floored: a cell under the floor folds into `other`, then named cells follow until `other` passes.
    pub by_kind: BTreeMap<String, Counts>,
}

pub fn summarize(corpus: &Corpus, split: &Split) -> SplitSummary {
    let (ids, group) = super::groups(corpus);
    let of = sides(split);
    let mut acc: BTreeMap<Side, (Acc, BTreeMap<String, Acc>)> = BTreeMap::new();
    for t in &corpus.turns {
        let (s, g) = (ids[t.session_id.as_str()], group[ids[t.session_id.as_str()]]);
        let (all, kinds) = acc.entry(of[t.session_id.as_str()].0).or_default();
        all.add(t, s, g);
        kinds.entry(t.source_kind.clone()).or_default().add(t, s, g);
    }
    let mut side_summary = |side: Side| {
        let Some((all, kinds)) = acc.remove(&side) else { return SideSummary::default() };
        let kinds = floor_partition(kinds, "other").unwrap_or_default();
        SideSummary {
            totals: super::passes_floor(&all).then(|| all.counts()),
            by_kind: kinds.iter().map(|(k, a)| (k.clone(), a.counts())).collect(),
        }
    };
    let sides = [Side::Calibration, Side::Evaluation].map(|s| (s.label(), side_summary(s)));
    SplitSummary {
        schema: SPLIT_SUMMARY_SCHEMA,
        corpus_tier: corpus.tier,
        floor: Floor { min_turns: MIN_TURNS, min_lineage_groups: MIN_LINEAGE_GROUPS },
        holdout: split.holdout,
        shared_by_both_sides: split.shared_by_both_sides.clone(),
        sides: sides.into_iter().collect(),
    }
}

impl SplitSummary {
    /// The console lines: counts and closed labels only.
    pub fn terminal(&self) -> String {
        let tier = serde_json::to_value(self.corpus_tier).unwrap_or_default();
        let mut s = format!("session split: {} corpus, holdout {}\n", tier.as_str().unwrap_or_default(), self.holdout);
        for (side, v) in &self.sides {
            let totals = match &v.totals {
                Some(c) => format!("{} turns, {} sessions, {} lineage groups", c.turns, c.sessions, c.lineage_groups),
                None => "under the floor".into(),
            };
            let kinds: Vec<String> = v.by_kind.iter().map(|(k, c)| format!("{k} {}", c.lineage_groups)).collect();
            let kinds = if kinds.is_empty() { "none written".into() } else { kinds.join(", ") };
            s += &format!("{side}: {totals}; lineage groups by kind: {kinds}\n");
        }
        let shared = &self.shared_by_both_sides;
        s += &format!(
            "shared by both sides by design: {} system messages, {} tool definitions\n",
            shared.system_messages, shared.tool_definitions
        );
        s
    }
}

/// `id-map.json` (`sonde-llm/session-id-map/v1`): private, each opaque ID back to its turn.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdMap {
    pub schema: String,
    pub text_tier: Tier,
    pub category_source: String,
    /// Reserved request keys removed from the KL entries' `extra_body`, per key.
    pub stripped: BTreeMap<String, u64>,
    /// Turns left out of both files, per reason: `images` (no image bytes to send), `no_class` (no class tokens).
    pub excluded: BTreeMap<String, u64>,
    pub entries: Vec<IdEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdEntry {
    pub id: String,
    pub side: Side,
    pub recorded_class: String,
    /// The split's key of the entry's lineage group.
    pub group: String,
    pub session_id: String,
    pub turn_index: u64,
}

/// What `session export` writes, all private: `kl-prompts.json`, `calibration.jsonl` and `id-map.json`.
pub struct Export {
    pub prompts: Value,
    pub calibration: String,
    pub id_map: IdMap,
    /// Entries per `<side>/<category>`.
    pub written: BTreeMap<String, u64>,
}

/// The recorded turn's dominant class as a category, or None without class tokens.
fn recorded_class(t: &Turn) -> Option<&'static str> {
    let c = t.recorded.class_tokens.as_ref()?;
    let counts = [c.tool, c.code, c.thinking, c.prose];
    let max = counts.into_iter().max().filter(|m| *m > 0)?;
    Some(CATEGORIES[counts.iter().position(|n| *n == max)?])
}

/// Up to `per_class` turns per side and category, in sha256(seed, session, turn) order, one per request hash and
/// side: the evaluation side's as `kl sample` entries, the calibration side's as calibration lines. Each carries an
/// opaque ID, HMAC-SHA256 of its session and turn under `salt`, which a caller draws fresh for each export. The split
/// must be the one [`split`] gives this corpus with its recorded parameters, so its guarantees hold here too.
pub fn export(corpus: &Corpus, split: &Split, per_class: usize, seed: &str, salt: &[u8]) -> Result<Export, String> {
    if split.schema != SPLIT_SCHEMA || split.text_tier != corpus.tier {
        return Err(format!("the split is not a {SPLIT_SCHEMA} of this corpus's tier"));
    }
    if per_class == 0 {
        return Err("--per-class must be at least 1".into());
    }
    if self::split(corpus, &split.corpus_sha256, &split.seed, split.holdout, split.single_group)? != *split {
        return Err("--split is not the split `session split` gives this corpus with its seed and holdout".into());
    }
    let of = sides(split);
    let mut excluded: BTreeMap<String, u64> = BTreeMap::new();
    let mut pools: BTreeMap<(Side, &str), Vec<(String, &Turn)>> = BTreeMap::new();
    for t in &corpus.turns {
        let class = recorded_class(t);
        let Some(class) = class.filter(|_| t.images.is_empty()) else {
            let reason = if t.images.is_empty() { "no_class" } else { "images" };
            *excluded.entry(reason.into()).or_default() += 1;
            continue;
        };
        let order = sha256_hex(&canonical_json(&json!([seed, t.session_id, t.turn_index])));
        pools.entry((of[t.session_id.as_str()].0, class)).or_default().push((order, t));
    }
    let (mut prompts, mut calibration, mut entries) = (Vec::new(), String::new(), Vec::new());
    let (mut ids, mut stripped, mut written) = (BTreeSet::new(), BTreeMap::new(), BTreeMap::new());
    let mut requests = BTreeSet::new();
    for ((side, class), mut pool) in pools {
        pool.sort_by(|a, b| a.0.cmp(&b.0));
        let pool = pool.into_iter().filter(|(_, t)| requests.insert((side, t.corpus_request_sha256.as_str())));
        for (_, t) in pool.take(per_class) {
            let id = format!("t{}", &keyed(salt, &canonical_json(&json!([t.session_id, t.turn_index])))[..24]);
            if !ids.insert(id.clone()) {
                return Err("two entries drew the same opaque ID: run the export again".into());
            }
            // A calibration line carries the tier itself, so hygiene flags a raw-tier copy line by line.
            let mut entry = match side {
                Side::Evaluation => {
                    json!({"id": id, "category": class, "messages": t.messages, "text_tier": corpus.tier})
                }
                Side::Calibration => {
                    json!({"text_tier": corpus.tier, "id": id, "category": class, "messages": t.messages})
                }
            };
            if let Some(tools) = t.request.get("tools") {
                entry["tools"] = tools.clone();
            }
            match side {
                Side::Evaluation => {
                    let mut extra = Map::new();
                    for (k, v) in t.request.iter().filter(|(k, _)| *k != "tools") {
                        match RESERVED.contains(&k.as_str()) {
                            true => *stripped.entry(k.clone()).or_default() += 1,
                            false => drop(extra.insert(k.clone(), v.clone())),
                        }
                    }
                    if !extra.is_empty() {
                        entry["extra_body"] = Value::Object(extra);
                    }
                    if let Some(n) = t.budget.frozen.filter(|n| *n > 0) {
                        entry["max_tokens"] = json!(n);
                    }
                    prompts.push(entry);
                }
                Side::Calibration => calibration += &(entry.to_string() + "\n"),
            }
            let (_, group) = of[t.session_id.as_str()];
            entries.push(IdEntry {
                id,
                side,
                recorded_class: class.into(),
                group: group.into(),
                session_id: t.session_id.clone(),
                turn_index: t.turn_index,
            });
            *written.entry(format!("{}/{class}", side.label())).or_default() += 1;
        }
    }
    let prompts = json!({"schema": PROMPTS_SCHEMA, "text_tier": corpus.tier, "category_source": CATEGORY_SOURCE,
        "prompts": prompts});
    parse_prompts(&prompts).map_err(|e| format!("kl-prompts.json would be refused by kl sample: {e}"))?;
    let id_map = IdMap {
        schema: ID_MAP_SCHEMA.into(),
        text_tier: corpus.tier,
        category_source: CATEGORY_SOURCE.into(),
        stripped,
        excluded,
        entries,
    };
    Ok(Export { prompts, calibration, id_map, written })
}

impl Export {
    /// The console lines: counts and closed labels only.
    pub fn terminal(&self) -> String {
        let pairs =
            |m: &BTreeMap<String, u64>| m.iter().map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", ");
        let m = &self.id_map;
        format!(
            "session export: entries {}\nstripped from extra_body: {}\nleft out: {}\n",
            pairs(&self.written),
            if m.stripped.is_empty() { "none".into() } else { pairs(&m.stripped) },
            if m.excluded.is_empty() { "none".into() } else { pairs(&m.excluded) },
        )
    }
}

/// `kl-coverage.json` (`sonde-llm/kl-coverage/v1`): a lab file, typed and floored like a shareable one. KL from a
/// private corpus never reaches a public card, and from the synthetic tier it is never workload fidelity.
#[derive(Debug, Clone, Serialize)]
pub struct Coverage {
    pub schema: &'static str,
    pub text_tier: Tier,
    /// The synthetic tier: KL on generated text, never reported as workload fidelity nor deciding a workload question.
    pub content_synthetic: bool,
    pub category_source: &'static str,
    pub floor: Floor,
    pub categories: BTreeMap<String, CoverageRow>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CoverageRow {
    pub entries: u64,
    pub lineage_groups: u64,
    pub positions: u64,
    pub mean_kl: Option<f64>,
    pub top1_agreement: Option<f64>,
    /// Entries whose recorded class disagrees with the sampled completion's finish: a `tool-syntax` entry that did not
    /// finish `tool_calls`, or another that did.
    pub finish_disagreements: u64,
}

#[derive(Default)]
struct CoverageCell {
    entries: u64,
    groups: BTreeSet<String>,
    positions: u64,
    kl: f64,
    top1: f64,
    disagreements: u64,
}

impl FloorCell for CoverageCell {
    fn turns(&self) -> u64 {
        self.entries
    }

    fn lineage_groups(&self) -> u64 {
        self.groups.len() as u64
    }

    fn absorb(&mut self, o: Self) {
        self.entries += o.entries;
        self.groups.extend(o.groups);
        self.positions += o.positions;
        (self.kl, self.top1) = (self.kl + o.kl, self.top1 + o.top1);
        self.disagreements += o.disagreements;
    }
}

/// Per category of an exported, sampled and compared corpus: entries, lineage groups, positions, mean KL and top-1,
/// and finish disagreements, floored on entries and groups. Refused: inputs of another tier or corpus, an item that is
/// no evaluation entry of the map, or a category outside [`CATEGORIES`].
pub fn coverage(cmp: &Comparison, sampled: &SampledCorpus, map: &IdMap) -> Result<Coverage, String> {
    let tier = same_tier(cmp.text_tier, sampled.text_tier, "the report and the sampled corpus")?;
    let tier = same_tier(tier, Some(map.text_tier), "the sampled corpus and the id map")?.unwrap_or(map.text_tier);
    if map.schema != ID_MAP_SCHEMA || cmp.corpus_sha256 != sampled.corpus_sha256 {
        return Err(format!("the id map is not a {ID_MAP_SCHEMA}, or the report scored another corpus"));
    }
    let evaluation = map.entries.iter().filter(|e| e.side == Side::Evaluation);
    let groups: BTreeMap<&str, &str> = evaluation.map(|e| (e.id.as_str(), e.group.as_str())).collect();
    let mut cells: BTreeMap<String, CoverageCell> = BTreeMap::new();
    for it in &sampled.items {
        let group = groups.get(it.id.as_str()).ok_or("a sampled item is not an evaluation entry of the id map")?;
        if !CATEGORIES.contains(&it.category.as_str()) {
            return Err(format!("a sampled item's category is none of {}", CATEGORIES.join(", ")));
        }
        let c = cells.entry(it.category.clone()).or_default();
        c.entries += 1;
        c.groups.insert(group.to_string());
        c.disagreements +=
            u64::from((it.category == "tool-syntax") != (it.finish_reason.as_deref() == Some("tool_calls")));
    }
    for row in &cmp.categories {
        let c = cells.get_mut(&row.category).ok_or("the report has a category the sampled corpus has not")?;
        let n = row.positions as f64;
        (c.positions, c.kl, c.top1) =
            (c.positions + row.positions as u64, c.kl + row.mean_kl * n, c.top1 + row.top1_agreement * n);
    }
    let per = |sum: f64, c: &CoverageCell| (c.positions > 0).then_some(sum / c.positions as f64);
    let categories = floor_partition(cells, "other").unwrap_or_default().into_iter().map(|(k, c)| {
        let row = CoverageRow {
            entries: c.entries,
            lineage_groups: c.groups.len() as u64,
            positions: c.positions,
            mean_kl: per(c.kl, &c),
            top1_agreement: per(c.top1, &c),
            finish_disagreements: c.disagreements,
        };
        (k, row)
    });
    Ok(Coverage {
        schema: COVERAGE_SCHEMA,
        text_tier: tier,
        content_synthetic: tier == Tier::Synthetic,
        category_source: CATEGORY_SOURCE,
        floor: Floor { min_turns: MIN_TURNS, min_lineage_groups: MIN_LINEAGE_GROUPS },
        categories: categories.collect(),
    })
}

impl Coverage {
    pub fn terminal(&self) -> String {
        let num = |x: Option<f64>, scale: f64| x.map_or_else(|| "-".to_string(), |v| format!("{:.4}", v * scale));
        let mut s = format!("kl coverage ({CATEGORY_SOURCE} categories; a lab file, never on a public card)\n");
        for (k, r) in &self.categories {
            s += &format!(
                "  {k:<11} {:>4} entries {:>3} groups {:>6} positions  mean KL {}  top-1 {} %  finish disagreements {}\n",
                r.entries,
                r.lineage_groups,
                r.positions,
                num(r.mean_kl, 1.0),
                num(r.top1_agreement, 100.0),
                r.finish_disagreements
            );
        }
        if self.categories.is_empty() {
            s += "  every category is under the floor: nothing written per category\n";
        }
        if self.content_synthetic {
            s += "content_synthetic: KL on synthetic text, never workload fidelity\n";
        }
        s
    }
}
