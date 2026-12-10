//! The session corpus (`sonde-llm/session-replay-corpus/v1`, one recorded turn per JSONL line) and its shareable
//! summary. [`read_corpus`] is the one validator every session reader calls, so a corpus that never passed `session
//! check` cannot reach a server. A corpus holds private text: a problem names a line and a field, never a value.

use std::collections::{BTreeMap, BTreeSet};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::check::context_replay::RECORDED_REQUEST_KEYS;
use crate::hygiene::{Rule, credential_rules, decoded_hit};
use crate::kl::sampled::{canonical_json, parse_json, sha256_hex};

pub mod coverage;
pub mod split;
pub mod weights;

pub const CORPUS_SCHEMA: &str = "sonde-llm/session-replay-corpus/v1";
pub const SUMMARY_SCHEMA: &str = "sonde-llm/session-summary/v1";
/// A summary cell with fewer turns, or fewer distinct lineage groups, merges into `other`.
pub const MIN_TURNS: u64 = 5;
pub const MIN_LINEAGE_GROUPS: u64 = 3;
/// The offline size estimate of a line's messages and tools, in tokens: canonical JSON bytes / 4, rounded up. A line
/// whose estimate over `recorded.input_tokens` falls outside these bounds counts as a rendered-size mismatch.
pub const RENDERED_RATIO: (f64, f64) = (0.5, 2.0);

const FIELDS: &[&str] = &[
    "schema",
    "text_tier",
    "session_id",
    "turn_index",
    "source_kind",
    "serving_key",
    "lineage",
    "messages",
    "messages_source",
    "request",
    "request_source",
    "expect",
    "budget",
    "images",
    "corpus_request_sha256",
    "recorded",
];
/// The `recorded` fields that carry a provenance; null means missing, and missing is never a number.
pub const TRACKED: [&str; 8] = [
    "submit_s",
    "ttft_s",
    "end_s",
    "input_tokens",
    "cached_input_tokens",
    "cache_write_tokens",
    "output_tokens",
    "class_tokens",
];
const RECORDED_FIELDS: [&str; 3] = ["finish_reason", "streamed_copies_dropped", "provenance"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    Raw,
    Synthetic,
}

/// Whether a file or figure of this tier (absent: public) is raw: lab-only, written only into a marked directory and
/// never rendered onto a public page.
pub fn is_raw(tier: Option<Tier>) -> bool {
    tier == Some(Tier::Raw)
}

/// Whether a line's messages or request are the bytes the client sent, or rebuilt by the adapter (a system prompt or
/// tool definitions the transcript left out).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    AsSent,
    Reconstructed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkKind {
    Parent,
    Resume,
    Fork,
    Compact,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provenance {
    SourceUsage,
    Tokenizer,
    Estimated,
    Missing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Finish {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
    Interrupted,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Link {
    pub kind: LinkKind,
    pub session_id: String,
}

/// `cap`: the client's recorded output limit; `frozen`: the recorded output-token count, which frozen replay forces.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    pub cap: Option<u64>,
    pub frozen: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Image {
    pub sha256: String,
    /// A file under the private directory, for a raw-tier replay to send; the replay resolves it there.
    #[serde(default)]
    pub private_ref: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClassTokens {
    pub thinking: u64,
    pub prose: u64,
    pub code: u64,
    pub tool: u64,
}

/// How a turn's messages relate to the earlier turns of its session, by the turn indices compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum History {
    First,
    /// The earlier turn whose messages are the longest strict prefix of these (the latest of equals): the turn an
    /// append preparation sends.
    Extends(u64),
    /// The latest earlier turn with the same messages.
    Retry(u64),
    /// No earlier turn shares the first message: a helper or side request inside the session, or a compaction by a
    /// client whose first message is not stable (such a client starts a new session with a `compact` link instead).
    Unrelated,
    /// An earlier turn shares the first message but none is a prefix: compaction or an edit. Counted, not refused.
    Rewritten,
}

/// What the source recorded. Times are seconds from one per-corpus epoch, the earliest submit. `input_tokens` counts
/// the whole prompt, cache reads and writes included.
#[derive(Debug, Clone)]
pub struct Recorded {
    pub submit_s: Option<f64>,
    pub ttft_s: Option<f64>,
    pub end_s: Option<f64>,
    pub input_tokens: Option<u64>,
    pub cached_input_tokens: Option<u64>,
    pub cache_write_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub class_tokens: Option<ClassTokens>,
    pub finish_reason: Option<Finish>,
    pub streamed_copies_dropped: u64,
    /// One entry per [`TRACKED`] field; an absent entry is `missing`.
    pub provenance: BTreeMap<String, Provenance>,
}

#[derive(Debug, Clone)]
pub struct Turn {
    /// 1-based line in the corpus file.
    pub line: usize,
    pub session_id: String,
    pub turn_index: u64,
    pub source_kind: String,
    /// The engine and build that served this turn, or `unknown`, which never equals another session's `unknown`.
    pub serving_key: String,
    pub lineage: Vec<Link>,
    pub messages: Vec<Value>,
    pub messages_source: Source,
    pub request: Map<String, Value>,
    pub request_source: Source,
    pub expect: Option<Map<String, Value>>,
    pub budget: Budget,
    pub images: Vec<Image>,
    pub corpus_request_sha256: String,
    pub recorded: Recorded,
    pub history: History,
}

impl Turn {
    /// `check --replay --recorded` reads the line: its request uses only that reader's allowed keys.
    pub fn check_recorded_compatible(&self) -> bool {
        self.request.keys().all(|k| RECORDED_REQUEST_KEYS.contains(&k.as_str()))
    }

    pub fn rendered_size_mismatch(&self) -> bool {
        let est = rendered_tokens(&self.messages, &self.request) as f64;
        self.recorded.input_tokens.is_some_and(|n| {
            let n = n as f64;
            est < RENDERED_RATIO.0 * n || est > RENDERED_RATIO.1 * n
        })
    }

    fn provenance(&self, field: &str) -> Provenance {
        self.recorded.provenance.get(field).copied().unwrap_or(Provenance::Missing)
    }
}

#[derive(Debug)]
pub struct Corpus {
    pub tier: Tier,
    pub turns: Vec<Turn>,
}

/// Why a corpus is refused: a line (0 for the corpus as a whole) and a field path from the schema, never a value.
#[derive(Debug, Clone, PartialEq)]
pub struct Problem {
    pub line: usize,
    pub field: String,
    pub reason: String,
}

impl std::fmt::Display for Problem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.line {
            0 => write!(f, "corpus: {}: {}", self.field, self.reason),
            n => write!(f, "line {n}: {}: {}", self.field, self.reason),
        }
    }
}

fn problem(line: usize, field: impl Into<String>, reason: impl Into<String>) -> Problem {
    Problem { line, field: field.into(), reason: reason.into() }
}

/// The offline, deterministic size estimate of what a server renders, in tokens: the canonical JSON bytes of the
/// messages and the request's tools / 4, rounded up. No tokenizer is read: it is labelled an estimate.
pub fn rendered_tokens(messages: &[Value], request: &Map<String, Value>) -> u64 {
    (canonical_json(&json!([messages, request.get("tools")])).len() as u64).div_ceil(4)
}

/// `corpus_request_sha256`: [`canonical_json`] over the line's messages, request, budget and image hashes, so it
/// survives reserialization and moves with any of them.
pub fn request_sha256(line: &Value) -> String {
    let budget = |k: &str| line.get("budget").and_then(|b| b.get(k)).cloned().unwrap_or(Value::Null);
    let images: Vec<Value> = line
        .get("images")
        .and_then(Value::as_array)
        .map(|a| a.iter().map(|i| i.get("sha256").cloned().unwrap_or(Value::Null)).collect())
        .unwrap_or_default();
    let request = line.get("request").filter(|r| !r.is_null()).cloned().unwrap_or_else(|| json!({}));
    let canon = json!({"messages": line.get("messages"), "request": request,
        "budget": {"cap": budget("cap"), "frozen": budget("frozen")}, "images": images});
    sha256_hex(&canonical_json(&canon))
}

/// A field of one JSON object, typed; the serde error, which can quote the value, is dropped.
struct Fields<'a> {
    o: &'a Map<String, Value>,
    at: &'static str,
    line: usize,
}

impl Fields<'_> {
    fn get<T: DeserializeOwned>(&self, key: &str) -> Result<T, Problem> {
        T::deserialize(self.o.get(key).unwrap_or(&Value::Null))
            .map_err(|_| problem(self.line, format!("{}{key}", self.at), "missing, or of the wrong type or value"))
    }

    fn known(&self, keys: &[&str]) -> Result<(), Problem> {
        match self.o.keys().any(|k| !keys.contains(&k.as_str())) {
            true => Err(problem(self.line, if self.at.is_empty() { "line" } else { self.at }, "an unknown field")),
            false => Ok(()),
        }
    }
}

/// Validates a corpus: the schema, every field, the built-in credential rules on both tiers and `deny` on the
/// synthetic tier, one tier, turn order, lineage, budgets and token counts; then classes each turn's history. A caller
/// can add deny patterns, never drop the credential rules. All problems are returned.
pub fn read_corpus(text: &str, deny: &[Rule]) -> Result<Corpus, Vec<Problem>> {
    let credentials = &credential_rules();
    let mut problems = Vec::new();
    let mut turns: Vec<(Tier, Turn)> = Vec::new();
    for (i, raw) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        match parse_line(i + 1, raw, credentials, deny) {
            Ok(t) => turns.push(t),
            Err(p) => problems.push(p),
        }
    }
    if turns.is_empty() && problems.is_empty() {
        problems.push(problem(0, "lines", "no turns"));
    }
    if !problems.is_empty() {
        return Err(problems);
    }
    let tier = turns[0].0;
    let sessions: BTreeSet<&str> = turns.iter().map(|(_, t)| t.session_id.as_str()).collect();
    let mut heads: BTreeMap<&str, &Turn> = BTreeMap::new();
    let mut earlier: BTreeMap<&str, Vec<(u64, &[Value])>> = BTreeMap::new();
    let mut history = Vec::with_capacity(turns.len());
    for (t_tier, t) in &turns {
        if *t_tier != tier {
            problems.push(problem(t.line, "text_tier", "differs from the first line's: a corpus holds one tier"));
        }
        let head = *heads.entry(&t.session_id).or_insert(t);
        if head.lineage != t.lineage {
            problems.push(problem(t.line, "lineage", "differs from the session's first line"));
        } else if head.line == t.line {
            for link in &t.lineage {
                if link.session_id == t.session_id {
                    problems.push(problem(t.line, "lineage", "links the turn's own session"));
                } else if !sessions.contains(link.session_id.as_str()) {
                    problems.push(problem(t.line, "lineage", "links a session that is not in the corpus"));
                }
            }
            if t.lineage.len() > 1 {
                problems.push(problem(t.line, "lineage", "more than one origin"));
            }
        }
        let prev = earlier.entry(&t.session_id).or_default();
        if prev.last().is_some_and(|(index, _)| *index >= t.turn_index) {
            problems.push(problem(t.line, "turn_index", "not above the session's previous turn"));
        }
        history.push(classify(prev, &t.messages));
        prev.push((t.turn_index, &t.messages));
    }
    // Each session has one origin of any kind, so its links form chains; a link points back in time, so a chain that
    // returns to its session is refused. A self-link is refused above.
    let origin: BTreeMap<&str, &str> = heads
        .iter()
        .filter_map(|(s, t)| t.lineage.first().filter(|l| l.session_id != **s).map(|l| (*s, l.session_id.as_str())))
        .collect();
    for (s, head) in &heads {
        let mut at = *s;
        for _ in 0..origin.len() {
            at = match origin.get(at) {
                Some(o) => o,
                None => break,
            };
            if at == *s {
                problems.push(problem(head.line, "lineage", "closes a cycle"));
                break;
            }
        }
    }
    if !problems.is_empty() {
        return Err(problems);
    }
    let turns = turns.into_iter().zip(history).map(|((_, t), history)| Turn { history, ..t });
    Ok(Corpus { tier, turns: turns.collect() })
}

/// A turn's [`History`] against the earlier turns of its session.
fn classify(earlier: &[(u64, &[Value])], m: &[Value]) -> History {
    let prefix = |p: &[Value]| p.len() < m.len() && m[..p.len()] == *p;
    if earlier.is_empty() {
        History::First
    } else if let Some((i, _)) = earlier.iter().rev().find(|(_, p)| *p == m) {
        History::Retry(*i)
    } else if let Some((i, _)) = earlier.iter().filter(|(_, p)| prefix(p)).max_by_key(|(_, p)| p.len()) {
        History::Extends(*i)
    } else if earlier.iter().any(|(_, p)| p.first() == m.first()) {
        History::Rewritten
    } else {
        History::Unrelated
    }
}

fn parse_line(line: usize, raw: &str, credentials: &[Rule], deny: &[Rule]) -> Result<(Tier, Turn), Problem> {
    let Ok(Value::Object(o)) = parse_json(raw) else { return Err(problem(line, "line", "not a JSON object")) };
    let f = Fields { o: &o, at: "", line };
    f.known(FIELDS)?;
    if o.get("schema").and_then(Value::as_str) != Some(CORPUS_SCHEMA) {
        return Err(problem(line, "schema", format!("not {CORPUS_SCHEMA}")));
    }
    let tier: Tier = f.get("text_tier")?;
    for (key, value) in &o {
        let hit = decoded_hit(value, credentials)
            .or_else(|| (tier == Tier::Synthetic).then(|| decoded_hit(value, deny)).flatten());
        if let Some(label) = hit {
            return Err(problem(line, key.as_str(), format!("matches the {label} rule")));
        }
    }
    let label = |key: &str, ok: fn(&str) -> bool| -> Result<String, Problem> {
        let s: String = f.get(key)?;
        if ok(&s) { Ok(s) } else { Err(problem(line, key, "outside its closed pattern")) }
    };
    let messages: Vec<Value> = f.get("messages")?;
    if messages.is_empty() || !messages.iter().all(|m| m.get("role").is_some_and(Value::is_string)) {
        return Err(problem(line, "messages", "not a non-empty array of messages with a role"));
    }
    for key in ["request", "expect"] {
        if o.get(key).is_some_and(Value::is_null) {
            return Err(problem(line, key, "null: leave it out or give an object"));
        }
    }
    let session_id: String = f.get("session_id")?;
    if session_id.is_empty() {
        return Err(problem(line, "session_id", "empty"));
    }
    let budget: Budget = f.get("budget")?;
    if budget.cap == Some(0) {
        return Err(problem(line, "budget.cap", "zero"));
    }
    if budget.frozen.zip(budget.cap).is_some_and(|(frozen, cap)| frozen > cap) {
        return Err(problem(line, "budget.frozen", "above budget.cap"));
    }
    let images: Option<Vec<Image>> = f.get("images")?;
    let images = images.unwrap_or_default();
    for img in &images {
        let hex = img.sha256.strip_prefix("sha256:").unwrap_or_default();
        if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
            return Err(problem(line, "images.sha256", "not sha256:<64 lowercase hex>"));
        }
    }
    let corpus_request_sha256: String = f.get("corpus_request_sha256")?;
    if corpus_request_sha256 != request_sha256(&Value::Object(o.clone())) {
        return Err(problem(line, "corpus_request_sha256", "does not match the messages, request, budget and images"));
    }
    let turn = Turn {
        line,
        session_id,
        turn_index: f.get("turn_index")?,
        source_kind: label("source_kind", |s| {
            s.len() <= 32
                && s.starts_with(|c: char| c.is_ascii_lowercase())
                && s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
        })?,
        serving_key: label("serving_key", |s| {
            (1..=128).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"._:+-".contains(&b))
        })?,
        lineage: f.get::<Option<Vec<Link>>>("lineage")?.unwrap_or_default(),
        messages,
        messages_source: f.get("messages_source")?,
        request: f.get::<Option<Map<String, Value>>>("request")?.unwrap_or_default(),
        request_source: f.get("request_source")?,
        expect: f.get("expect")?,
        budget,
        images,
        corpus_request_sha256,
        recorded: recorded(line, &o)?,
        history: History::First,
    };
    // One count per line, whatever its provenance: replay forces the count that weights read.
    if turn.budget.frozen.zip(turn.recorded.output_tokens).is_some_and(|(f, o)| f != o) {
        return Err(problem(line, "budget.frozen", "differs from output_tokens"));
    }
    Ok((tier, turn))
}

fn recorded(line: usize, o: &Map<String, Value>) -> Result<Recorded, Problem> {
    let Some(Value::Object(r)) = o.get("recorded") else {
        return Err(problem(line, "recorded", "missing, or not an object"));
    };
    let f = Fields { o: r, at: "recorded.", line };
    let mut known: Vec<&str> = TRACKED.to_vec();
    known.extend(RECORDED_FIELDS);
    Fields { at: "recorded", ..f }.known(&known)?;
    let provenance: BTreeMap<String, Provenance> = f.get::<Option<_>>("provenance")?.unwrap_or_default();
    if provenance.keys().any(|k| !TRACKED.contains(&k.as_str())) {
        return Err(problem(line, "recorded.provenance", "an unknown field"));
    }
    for field in TRACKED {
        let present = r.get(field).is_some_and(|v| !v.is_null());
        let reason = match provenance.get(field) {
            None if present => "has a value but no provenance",
            Some(Provenance::Missing) if present => "has a value but its provenance is missing (missing is null)",
            Some(p) if !present && *p != Provenance::Missing => "is null but its provenance is not missing",
            _ => continue,
        };
        return Err(problem(line, format!("recorded.{field}"), reason));
    }
    let rec = Recorded {
        submit_s: f.get("submit_s")?,
        ttft_s: f.get("ttft_s")?,
        end_s: f.get("end_s")?,
        input_tokens: f.get("input_tokens")?,
        cached_input_tokens: f.get("cached_input_tokens")?,
        cache_write_tokens: f.get("cache_write_tokens")?,
        output_tokens: f.get("output_tokens")?,
        class_tokens: f.get("class_tokens")?,
        finish_reason: f.get("finish_reason")?,
        streamed_copies_dropped: f.get::<Option<u64>>("streamed_copies_dropped")?.unwrap_or(0),
        provenance,
    };
    let times = [("submit_s", rec.submit_s), ("ttft_s", rec.ttft_s), ("end_s", rec.end_s)];
    if let Some((name, _)) = times.iter().find(|(_, t)| t.is_some_and(|t| t < 0.0)) {
        return Err(problem(line, format!("recorded.{name}"), "negative"));
    }
    let present: Vec<(&str, f64)> = times.iter().filter_map(|(n, t)| t.map(|t| (*n, t))).collect();
    if let Some(w) = present.windows(2).find(|w| w[1].1 < w[0].1) {
        return Err(problem(line, format!("recorded.{}", w[1].0), "before an earlier event of the turn"));
    }
    let (input, cached, write) = (rec.input_tokens, rec.cached_input_tokens, rec.cache_write_tokens);
    if cached.zip(input).is_some_and(|(c, i)| c > i) {
        return Err(problem(line, "recorded.cached_input_tokens", "above input_tokens, which counts cache reads"));
    }
    if input.is_some_and(|i| cached.unwrap_or(0) as u128 + write.unwrap_or(0) as u128 > i as u128) {
        return Err(problem(line, "recorded.cache_write_tokens", "cache reads plus writes above input_tokens"));
    }
    if let (Some(c), Some(out)) = (&rec.class_tokens, rec.output_tokens)
        && [c.thinking, c.prose, c.code, c.tool].iter().map(|&n| n as u128).sum::<u128>() > out as u128
    {
        return Err(problem(line, "recorded.class_tokens", "sum above output_tokens"));
    }
    Ok(rec)
}

/// Turn counts and token sums of one summary cell; sessions and lineage groups are counted, never named.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Cell {
    pub turns: u64,
    pub sessions: u64,
    pub lineage_groups: u64,
    pub input_tokens: u64,
    pub cached_input_tokens: u64,
    pub cache_write_tokens: u64,
    pub output_tokens: u64,
}

/// A cell without token sums: every partition but `by_kind` carries counts only, so no two partitions' token sums
/// can be subtracted to recover a set of turns under the floor.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Counts {
    pub turns: u64,
    pub sessions: u64,
    pub lineage_groups: u64,
}

#[derive(Default)]
struct Acc {
    turns: u64,
    sessions: BTreeSet<usize>,
    groups: BTreeSet<usize>,
    tokens: [u64; 4],
}

impl Acc {
    fn add(&mut self, t: &Turn, session: usize, group: usize) {
        self.turns += 1;
        self.sessions.insert(session);
        self.groups.insert(group);
        let r = &t.recorded;
        for (sum, v) in
            self.tokens.iter_mut().zip([r.input_tokens, r.cached_input_tokens, r.cache_write_tokens, r.output_tokens])
        {
            *sum = sum.saturating_add(v.unwrap_or(0));
        }
    }

    fn merge(&mut self, o: Acc) {
        self.turns += o.turns;
        self.sessions.extend(o.sessions);
        self.groups.extend(o.groups);
        self.tokens.iter_mut().zip(o.tokens).for_each(|(a, b)| *a = a.saturating_add(b));
    }

    fn counts(&self) -> Counts {
        Counts { turns: self.turns, sessions: self.sessions.len() as u64, lineage_groups: self.groups.len() as u64 }
    }

    fn cell(&self) -> Cell {
        let [input_tokens, cached_input_tokens, cache_write_tokens, output_tokens] = self.tokens;
        Cell {
            turns: self.turns,
            sessions: self.sessions.len() as u64,
            lineage_groups: self.groups.len() as u64,
            input_tokens,
            cached_input_tokens,
            cache_write_tokens,
            output_tokens,
        }
    }
}

/// A cell of a shareable partition: what the floor counts, and how two cells merge.
pub trait FloorCell: Default {
    fn turns(&self) -> u64;
    fn lineage_groups(&self) -> u64;
    fn absorb(&mut self, other: Self);
}

impl FloorCell for Acc {
    fn turns(&self) -> u64 {
        self.turns
    }

    fn lineage_groups(&self) -> u64 {
        self.groups.len() as u64
    }

    fn absorb(&mut self, other: Self) {
        self.merge(other)
    }
}

/// At least [`MIN_TURNS`] turns and [`MIN_LINEAGE_GROUPS`] lineage groups: a cell that may be written.
pub fn passes_floor(c: &impl FloorCell) -> bool {
    c.turns() >= MIN_TURNS && c.lineage_groups() >= MIN_LINEAGE_GROUPS
}

/// One partition of a shareable output, floored so that neither a written cell nor the total minus the written cells
/// describes fewer turns or lineage groups than the floor. Cells under it fold into `other`; while `other` is
/// non-empty and still under it, the smallest named cell folds in too. `None`: the partition as a whole is under the
/// floor, and nothing of it may be written.
pub fn floor_partition<C: FloorCell>(cells: BTreeMap<String, C>, other: &str) -> Option<BTreeMap<String, C>> {
    let (mut named, mut rest) = (BTreeMap::new(), C::default());
    for (k, c) in cells {
        if k != other && passes_floor(&c) {
            named.insert(k, c);
        } else {
            rest.absorb(c);
        }
    }
    while rest.turns() > 0 && !passes_floor(&rest) {
        let smallest = named.iter().min_by_key(|&(k, c)| (c.turns(), c.lineage_groups(), k)).map(|(k, _)| k.clone())?;
        rest.absorb(named.remove(&smallest).expect("a named cell"));
    }
    if rest.turns() > 0 {
        named.insert(other.to_string(), rest);
    }
    Some(named)
}

#[derive(Debug, Clone, Serialize)]
pub struct Floor {
    pub min_turns: u64,
    pub min_lineage_groups: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RenderedSize {
    pub estimator: &'static str,
    pub min_ratio: f64,
    pub max_ratio: f64,
}

/// Turns that carry each recorded time.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Timing {
    pub submit_s: u64,
    pub ttft_s: u64,
    pub end_s: u64,
    pub all_three: u64,
}

/// One count per reconciliation reason, which the lab's import compares with its own counts field by field.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Reasons {
    /// Streamed copies of a request the adapter collapsed into its last complete one (a sum of copies).
    pub streamed_copies_dropped: u64,
    /// Turns where neither input nor output tokens come from the source's usage.
    pub usage_less: u64,
    /// Turns of a session that has a `parent` link.
    pub sub_agent: u64,
    pub interrupted: u64,
    /// Turns classed [`History::Rewritten`], [`History::Retry`] and [`History::Unrelated`].
    pub history_rewritten: u64,
    pub history_retry: u64,
    pub history_unrelated: u64,
    pub messages_reconstructed: u64,
    pub request_reconstructed: u64,
    /// Turns whose rendered-size estimate is outside [`RENDERED_RATIO`] of `recorded.input_tokens`.
    pub rendered_size_mismatch: u64,
    /// Turns whose request has a key `check --replay --recorded` does not read (a sampler field): replay only.
    pub replay_only: u64,
}

/// `sonde-llm/session-summary/v1`: shareable, so every key is a closed label and no session, turn or text appears.
#[derive(Debug, Clone, Serialize)]
pub struct Summary {
    pub schema: &'static str,
    /// A closed label, not text: the raw-tier line rule, keyed on `text_tier`, rightly passes a raw corpus's summary.
    pub corpus_tier: Tier,
    pub floor: Floor,
    pub rendered_size: RenderedSize,
    pub turns: u64,
    /// The corpus as one cell; null, with every partition empty, when the corpus as a whole is under the floor.
    pub totals: Option<Cell>,
    /// The one partition with token sums.
    pub by_kind: BTreeMap<String, Cell>,
    /// Serving keys as `serving_<n>`, numbered in sorted key order; `unknown` stays `unknown`.
    pub by_serving_key: BTreeMap<String, Counts>,
    /// `<field>.<provenance>` per tracked field, floored per field; the remainder is `<field>.other`.
    pub by_provenance: BTreeMap<String, Counts>,
    pub timing: Timing,
    pub reasons: Reasons,
}

/// Lineage groups: the connected components of the sessions over every lineage link.
fn groups(corpus: &Corpus) -> (BTreeMap<&str, usize>, Vec<usize>) {
    let ids: BTreeMap<&str, usize> = corpus
        .turns
        .iter()
        .map(|t| t.session_id.as_str())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .enumerate()
        .map(|(i, s)| (s, i))
        .collect();
    let mut parent: Vec<usize> = (0..ids.len()).collect();
    fn root(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for t in &corpus.turns {
        for l in &t.lineage {
            let (a, b) = (root(&mut parent, ids[t.session_id.as_str()]), root(&mut parent, ids[l.session_id.as_str()]));
            parent[a.max(b)] = a.min(b);
        }
    }
    let group = (0..ids.len()).map(|i| root(&mut parent, i)).collect();
    (ids, group)
}

/// Each turn's lineage group as an ordinal (its smallest session's rank among the sorted session IDs), for the floor
/// of a later report: private, never a session ID.
pub fn turn_groups(corpus: &Corpus) -> Vec<usize> {
    let (ids, group) = groups(corpus);
    corpus.turns.iter().map(|t| group[ids[t.session_id.as_str()]]).collect()
}

pub fn summarize(corpus: &Corpus) -> Summary {
    let (ids, group) = groups(corpus);
    let keys: BTreeSet<&str> =
        corpus.turns.iter().map(|t| t.serving_key.as_str()).filter(|k| *k != "unknown").collect();
    let key_label = |k: &str| match keys.iter().position(|x| *x == k) {
        Some(i) => format!("serving_{}", i + 1),
        None => "unknown".to_string(),
    };
    let children: BTreeSet<&str> = corpus
        .turns
        .iter()
        .filter(|t| t.lineage.iter().any(|l| l.kind == LinkKind::Parent))
        .map(|t| t.session_id.as_str())
        .collect();
    let (mut totals, mut kind, mut serving) = (Acc::default(), BTreeMap::new(), BTreeMap::new());
    let mut prov: BTreeMap<&str, BTreeMap<String, Acc>> = BTreeMap::new();
    let (mut timing, mut reasons) = (Timing::default(), Reasons::default());
    for t in &corpus.turns {
        let (s, g) = (ids[t.session_id.as_str()], group[ids[t.session_id.as_str()]]);
        totals.add(t, s, g);
        kind.entry(t.source_kind.clone()).or_insert_with(Acc::default).add(t, s, g);
        serving.entry(key_label(&t.serving_key)).or_insert_with(Acc::default).add(t, s, g);
        for field in TRACKED {
            let p = serde_json::to_value(t.provenance(field)).ok();
            let label = p.as_ref().and_then(Value::as_str).unwrap_or_default().to_string();
            prov.entry(field).or_default().entry(label).or_default().add(t, s, g);
        }
        let r = &t.recorded;
        timing.submit_s += r.submit_s.is_some() as u64;
        timing.ttft_s += r.ttft_s.is_some() as u64;
        timing.end_s += r.end_s.is_some() as u64;
        timing.all_three += (r.submit_s.is_some() && r.ttft_s.is_some() && r.end_s.is_some()) as u64;
        reasons.streamed_copies_dropped += r.streamed_copies_dropped;
        reasons.usage_less +=
            ["input_tokens", "output_tokens"].iter().all(|f| t.provenance(f) != Provenance::SourceUsage) as u64;
        reasons.sub_agent += children.contains(t.session_id.as_str()) as u64;
        reasons.interrupted += (r.finish_reason == Some(Finish::Interrupted)) as u64;
        reasons.history_rewritten += (t.history == History::Rewritten) as u64;
        reasons.history_retry += matches!(t.history, History::Retry(_)) as u64;
        reasons.history_unrelated += (t.history == History::Unrelated) as u64;
        reasons.messages_reconstructed += (t.messages_source == Source::Reconstructed) as u64;
        reasons.request_reconstructed += (t.request_source == Source::Reconstructed) as u64;
        reasons.rendered_size_mismatch += t.rendered_size_mismatch() as u64;
        reasons.replay_only += !t.check_recorded_compatible() as u64;
    }
    fn cells<T>(m: BTreeMap<String, Acc>, out: fn(&Acc) -> T) -> BTreeMap<String, T> {
        floor_partition(m, "other").unwrap_or_default().iter().map(|(k, a)| (k.clone(), out(a))).collect()
    }
    let by_provenance = prov
        .into_iter()
        .flat_map(|(f, m)| cells(m, Acc::counts).into_iter().map(move |(k, c)| (format!("{f}.{k}"), c)))
        .collect();
    Summary {
        schema: SUMMARY_SCHEMA,
        corpus_tier: corpus.tier,
        floor: Floor { min_turns: MIN_TURNS, min_lineage_groups: MIN_LINEAGE_GROUPS },
        rendered_size: RenderedSize {
            estimator: "canonical JSON bytes of messages and tools / 4, rounded up",
            min_ratio: RENDERED_RATIO.0,
            max_ratio: RENDERED_RATIO.1,
        },
        turns: totals.turns,
        totals: passes_floor(&totals).then(|| totals.cell()),
        by_kind: cells(kind, Acc::cell),
        by_serving_key: cells(serving, Acc::counts),
        by_provenance,
        timing,
        reasons,
    }
}

impl Summary {
    /// The console lines: counts and closed labels only.
    pub fn terminal(&self) -> String {
        let pairs = |v: Value| {
            let pairs: Vec<String> = v.as_object().into_iter().flatten().map(|(k, v)| format!("{k} {v}")).collect();
            pairs.join(", ")
        };
        let tier = serde_json::to_value(self.corpus_tier).unwrap_or_default();
        let totals = match &self.totals {
            Some(t) => pairs(serde_json::to_value(t).unwrap_or_default()),
            None => format!("turns {}, totals and cells withheld: the corpus is under the floor", self.turns),
        };
        format!(
            "session check: {} corpus, {totals}\nreasons: {}\nturns with a time: {}\ncells under {MIN_TURNS} turns \
             or {MIN_LINEAGE_GROUPS} lineage groups fold into `other` until it passes too\n",
            tier.as_str().unwrap_or_default(),
            pairs(serde_json::to_value(&self.reasons).unwrap_or_default()),
            pairs(serde_json::to_value(&self.timing).unwrap_or_default()),
        )
    }
}
