//! Built-in frozen corpora `kl record` scores.
//!
//! [`EXTENDED`] (`--corpus-preset extended`, the default) holds 16 items across 8 domains (`code`, `structured`,
//! `stem`, `agentic`, `long_context`, `multilingual`, `chat`, `raw_anchor`), including multi-thousand-token
//! `long_context` excerpts for deeper quantization and kernel fidelity evaluation. [`CORPUS`] (`--corpus-preset
//! standard`) holds the original 8 compact items across 4 categories (`code`, `math`, `structured`, `prose`).
//! Changing a byte changes the corpus sha256, and records of different corpora never compare.

use sha2::{Digest, Sha256};

/// Built-in frozen corpus preset selected by `kl record --corpus-preset`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum CorpusPreset {
    /// Original 8-item frozen corpus across 4 categories (`code`, `math`, `structured`, `prose`).
    Standard,
    /// Broader 16-item frozen corpus across 8 domains (`code`, `structured`, `stem`, `agentic`, `long_context`,
    /// `multilingual`, `chat`, `raw_anchor`) with multi-thousand-token long-context excerpts (default).
    #[default]
    Extended,
}

impl CorpusPreset {
    pub fn as_str(self) -> &'static str {
        match self {
            CorpusPreset::Standard => "standard",
            CorpusPreset::Extended => "extended",
        }
    }
}

/// Items of a built-in frozen corpus preset.
pub fn preset_items(preset: CorpusPreset) -> &'static [(&'static str, &'static str, &'static str)] {
    match preset {
        CorpusPreset::Standard => &CORPUS,
        CorpusPreset::Extended => EXTENDED,
    }
}

/// `sha256:<hex>` of a built-in frozen corpus preset.
pub fn preset_sha256(preset: CorpusPreset) -> String {
    frozen_sha256(preset_items(preset).iter().copied())
}

/// Match a `corpus_sha256` against the built-in frozen corpus presets (`Standard` or `Extended`).
pub fn preset_for_sha256(sha: &str) -> Option<CorpusPreset> {
    if sha == preset_sha256(CorpusPreset::Standard) {
        Some(CorpusPreset::Standard)
    } else if sha == preset_sha256(CorpusPreset::Extended) {
        Some(CorpusPreset::Extended)
    } else {
        None
    }
}

/// (id, category, text).
pub const CORPUS: [(&str, &str, &str); 8] = [
    (
        "code-python",
        "code",
        r#"from dataclasses import dataclass, field
from typing import Iterable


@dataclass
class Inventory:
    """Track stock levels and reorder points for a small warehouse."""

    items: dict[str, int] = field(default_factory=dict)
    reorder_at: dict[str, int] = field(default_factory=dict)

    def receive(self, sku: str, quantity: int) -> None:
        if quantity <= 0:
            raise ValueError(f"quantity must be positive, got {quantity}")
        self.items[sku] = self.items.get(sku, 0) + quantity

    def ship(self, sku: str, quantity: int) -> bool:
        available = self.items.get(sku, 0)
        if quantity > available:
            return False
        self.items[sku] = available - quantity
        return True

    def to_reorder(self) -> list[str]:
        return sorted(
            sku for sku, level in self.items.items()
            if level <= self.reorder_at.get(sku, 0)
        )


def total_units(inventories: Iterable[Inventory]) -> int:
    return sum(sum(inv.items.values()) for inv in inventories)
"#,
    ),
    (
        "code-rust",
        "code",
        r#"use std::collections::HashMap;

/// Counts how often each word appears, ignoring case and punctuation.
pub fn word_counts(text: &str) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    for word in text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()) {
        *counts.entry(word.to_lowercase()).or_insert(0) += 1;
    }
    counts
}

/// Returns the `n` most frequent words, ties broken alphabetically.
pub fn top_words(counts: &HashMap<String, usize>, n: usize) -> Vec<(&str, usize)> {
    let mut pairs: Vec<(&str, usize)> = counts.iter().map(|(w, c)| (w.as_str(), *c)).collect();
    pairs.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    pairs.truncate(n);
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_ignore_case() {
        let counts = word_counts("The cat saw the other cat.");
        assert_eq!(counts["the"], 2);
        assert_eq!(top_words(&counts, 1), vec![("cat", 2)]);
    }
}
"#,
    ),
    (
        "math-rates",
        "math",
        "Problem: A tank holds 1,200 litres. Pipe A fills it in 6 hours and pipe B in 4 hours, while a drain empties it \
         in 12 hours. Starting empty, with all three open, how long does it take to fill the tank?\n\nSolution: Work in \
         fractions of the tank per hour. Pipe A adds 1/6, pipe B adds 1/4, and the drain removes 1/12. The net rate is \
         1/6 + 1/4 - 1/12. With a common denominator of 12 this is 2/12 + 3/12 - 1/12 = 4/12 = 1/3 of the tank per hour. \
         The tank is full when the rate times the time equals 1, so the time is 1 / (1/3) = 3 hours. Check: in 3 hours \
         pipe A adds 600 litres, pipe B adds 900 litres and the drain removes 300 litres, for a total of \
         600 + 900 - 300 = 1,200 litres. The answer is 3 hours.\n",
    ),
    (
        "math-logic",
        "math",
        "Three friends, Ana, Ben and Chloe, each own exactly one pet: a cat, a dog or a parrot. Ana is allergic to fur. \
         Ben's pet cannot fly. Chloe does not own the dog.\n\nReasoning: Ana is allergic to fur, so she cannot own the cat \
         or the dog; she owns the parrot. That leaves the cat and the dog for Ben and Chloe. Chloe does not own the dog, \
         so Chloe owns the cat, and Ben owns the dog. Checking the clue about Ben: a dog cannot fly, which is consistent. \
         So Ana has the parrot, Ben has the dog, and Chloe has the cat. Every clue is satisfied and every pet has exactly \
         one owner, so the solution is unique.\n",
    ),
    (
        "structured-json",
        "structured",
        r#"{
  "service": "orders-api",
  "version": "2.4.1",
  "replicas": 3,
  "resources": {"cpu": "500m", "memory": "512Mi"},
  "env": [
    {"name": "LOG_LEVEL", "value": "info"},
    {"name": "DB_POOL_SIZE", "value": "20"},
    {"name": "FEATURE_FLAGS", "value": "checkout-v2,fast-search"}
  ],
  "healthcheck": {"path": "/healthz", "interval_s": 10, "timeout_s": 2, "retries": 3},
  "routes": [
    {"method": "GET", "path": "/orders/{id}", "auth": true},
    {"method": "POST", "path": "/orders", "auth": true, "rate_limit_per_min": 120},
    {"method": "GET", "path": "/status", "auth": false}
  ]
}
"#,
    ),
    (
        "structured-tools",
        "structured",
        r#"User: What is the weather in Oslo tomorrow, and should I take an umbrella?
Assistant: {"tool_calls": [{"id": "call_01", "type": "function", "function": {"name": "get_forecast", "arguments": "{\"city\": \"Oslo\", \"country\": \"NO\", \"days\": 1, \"units\": \"metric\"}"}}]}
Tool (get_forecast): {"city": "Oslo", "date": "tomorrow", "high_c": 9, "low_c": 3, "precipitation_mm": 6.5, "precipitation_probability": 0.8, "wind_kmh": 22}
Assistant: Tomorrow in Oslo expect a high of 9 °C and a low of 3 °C, with an 80 % chance of rain (about 6.5 mm) and wind around 22 km/h. Yes, take an umbrella.
"#,
    ),
    (
        "prose-explain",
        "prose",
        "Tides are the regular rise and fall of the sea, caused mainly by the Moon's gravity. Because the pull is \
         strongest on the side of the Earth facing the Moon and weakest on the far side, the oceans bulge in two places \
         at once, and most coasts see two high tides and two low tides a little more than a day apart. The Sun adds a \
         smaller pull of its own. When the Sun and the Moon line up, at new and full moon, their effects combine into \
         spring tides with the largest range; when they sit at right angles, the ranges shrink into neap tides. Local \
         geography then shapes what any harbour actually sees: a funnel-shaped bay can amplify the range to many metres, \
         while an enclosed sea may barely notice the tide at all.\n",
    ),
    (
        "prose-story",
        "prose",
        "The lighthouse keeper had kept the same routine for eleven years. At dusk she climbed the hundred and twelve \
         steps, wiped the salt from the great lens, and lit the lamp. At midnight she wrote the weather in a ledger whose \
         first pages had turned the colour of weak tea. On the night the radio failed, a fishing boat appeared at the edge \
         of the beam, drifting with its engine silent. She could not call the harbour, so she did the only thing left to \
         her: she began to flash the light by hand, three long and three short, over and over, until a second set of \
         lights answered from the mouth of the bay. In the morning the ledger had one more line than usual, written in a \
         hand that was not quite steady.\n",
    ),
];

/// Extended 8-domain frozen corpus (`--corpus-preset extended`): two items each across `code`, `structured`, `stem`,
/// `agentic`, `long_context`, `multilingual`, `chat`, and `raw_anchor`.
pub const EXTENDED: &[(&str, &str, &str)] = &[
    CORPUS[0],
    CORPUS[1],
    CORPUS[4],
    CORPUS[5],
    (
        "stem-math",
        "stem",
        "Problem: Let A be a symmetric positive-definite n x n matrix with eigenvalues 0 < lambda_1 <= ... <= lambda_n \
         and condition number kappa = lambda_n / lambda_1. Show that steepest descent with exact line search satisfies \
         ||x_{k+1} - x*||_A <= ((kappa - 1) / (kappa + 1)) ||x_k - x*||_A.\n\n\
         Proof sketch: Write e_k = x_k - x* and r_k = A e_k. Exact line search minimizes f(x_k - alpha r_k) at \
         alpha_k = (r_k^T r_k) / (r_k^T A r_k). Expanding ||e_{k+1}||_A^2 = e_k^T A e_k - (r_k^T r_k)^2 / (r_k^T A r_k) \
         yields ||e_{k+1}||_A^2 / ||e_k||_A^2 = 1 - (r_k^T r_k)^2 / ((r_k^T A r_k)(r_k^T A^{-1} r_k)). By the \
         Kantorovich inequality, (r^T A r)(r^T A^{-1} r) / (r^T r)^2 <= (lambda_1 + lambda_n)^2 / (4 lambda_1 lambda_n) \
         = (kappa + 1)^2 / (4 kappa). Substituting gives 1 - 4 kappa / (kappa + 1)^2 = ((kappa - 1) / (kappa + 1))^2, \
         and taking square roots completes the bound.\n",
    ),
    (
        "stem-systems",
        "stem",
        "Write amplification in a leveled log-structured merge-tree (LSM-tree) with size ratio T between adjacent \
         levels and L sorted runs on disk: each inserted key is written once to the write-ahead log, flushed once from \
         the in-memory memtable to level 0, and merged roughly T / 2 times on average when compacting into each deeper \
         level. Total write amplification is approximately WA = 1 + L * (T / 2), while space amplification stays \
         bounded by O(1 / T) because only the largest level holds the bulk of live keys. By contrast, size-tiered \
         compaction reduces write amplification to O(L) at the cost of up to 2x temporary disk overhead during major \
         merges. Choosing T = 10 with 4 levels balances SSD endurance against point-lookup Bloom filter memory.\n",
    ),
    (
        "agentic-debug",
        "agentic",
        r#"User: The integration test `test_monthly_invoice_cutoff` failed in CI with `AssertionError: expected 2026-03-31, got 2026-04-01`. Inspect `billing/schedule.py` and fix the root cause.
Assistant: <think>A one-day shift at month end usually comes from converting a UTC timestamp to a local timezone or using naive datetime arithmetic across a DST boundary. Let's read `billing/schedule.py` first.</think>
{"tool_calls": [{"id": "call_a1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"billing/schedule.py\", \"start_line\": 1, \"end_line\": 45}"}}]}
Tool (call_a1):
```python
from datetime import datetime, timedelta, timezone

def next_cutoff(anchor: datetime, days: int = 30) -> datetime:
    local = anchor.astimezone()
    return (local + timedelta(days=days)).replace(hour=0, minute=0, second=0, microsecond=0)
```
Assistant: <think>`anchor.astimezone()` converts into the runner's local timezone instead of staying in UTC, so a timestamp late on March 31 UTC rolls over to April 1 in positive-offset timezones. Let's anchor in `timezone.utc` and run pytest.</think>
{"tool_calls": [{"id": "call_a2", "type": "function", "function": {"name": "edit_file", "arguments": "{\"path\": \"billing/schedule.py\", \"target\": \"local = anchor.astimezone()\", \"replacement\": \"local = anchor.astimezone(timezone.utc)\"}"}}]}
Tool (call_a2): ok (1 replacement)
{"tool_calls": [{"id": "call_a3", "type": "function", "function": {"name": "run_command", "arguments": "{\"cmd\": \"pytest tests/test_schedule.py -q\"}"}}]}
Tool (call_a3): 6 passed in 0.14s
Assistant: Fixed `billing/schedule.py` to normalize `anchor` to `timezone.utc` before adding `timedelta(days=days)`. All 6 tests in `tests/test_schedule.py` now pass.
"#,
    ),
    (
        "agentic-patch",
        "agentic",
        r##"User: Add a regression test ensuring zero-weight buckets are skipped in `aggregate_buckets`, then run `cargo test`.
Assistant: {"tool_calls": [{"id": "call_b1", "type": "function", "function": {"name": "grep", "arguments": "{\"pattern\": \"fn aggregate_buckets\", \"path\": \"src/\"}"}}]}
Tool (call_b1): src/metrics.rs:42:pub fn aggregate_buckets(buckets: &[(String, f64, f64)]) -> Vec<Summary> {
Assistant: {"tool_calls": [{"id": "call_b2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"src/metrics.rs\", \"start_line\": 40, \"end_line\": 80}"}}]}
Tool (call_b2):
```rust
pub fn aggregate_buckets(buckets: &[(String, f64, f64)]) -> Vec<Summary> {
    buckets.iter().filter(|(_, w, _)| *w > 0.0).map(|(k, w, v)| Summary { key: k.clone(), weight: *w, value: *v }).collect()
}
```
Assistant: {"tool_calls": [{"id": "call_b3", "type": "function", "function": {"name": "edit_file", "arguments": "{\"path\": \"src/metrics.rs\", \"target\": \"#[cfg(test)]\\nmod tests {\", \"replacement\": \"#[cfg(test)]\\nmod tests {\\n    #[test]\\n    fn skips_zero_weight_buckets() {\\n        let out = aggregate_buckets(&[(\\\"a\\\".into(), 0.0, 9.0), (\\\"b\\\".into(), 1.5, 4.0)]);\\n        assert_eq!(out.len(), 1);\\n        assert_eq!(out[0].key, \\\"b\\\");\\n    }\"}"}}]}
Tool (call_b3): ok
Assistant: Added `skips_zero_weight_buckets` to `src/metrics.rs` and verified the test passes.
"##,
    ),
    (
        "long-context-code",
        "long_context",
        concat!(
            "// Multi-module event-sourced double-entry ledger, WAL compaction, snapshot reader, and HTTP rate limiter.\n",
            "// This excerpt spans ~2.8K tokens so attention at later lines must resolve definitions introduced early.\n\n",
            "// ===== module 1: ledger_core.rs =====\n",
            "use std::collections::{BTreeMap, HashMap, VecDeque};\n\n",
            "pub type AccountId = u64;\n",
            "pub type SequenceNo = u64;\n",
            "pub type MinorUnits = i64;\n\n",
            "#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n",
            "pub enum Currency { Eur, Usd, Gbp, Jpy }\n\n",
            "#[derive(Debug, Clone, PartialEq, Eq)]\n",
            "pub struct Posting {\n",
            "    pub account: AccountId,\n",
            "    pub delta: MinorUnits,\n",
            "    pub currency: Currency,\n",
            "}\n\n",
            "#[derive(Debug, Clone, PartialEq, Eq)]\n",
            "pub struct JournalEntry {\n",
            "    pub seq: SequenceNo,\n",
            "    pub idempotency_key: String,\n",
            "    pub timestamp_ms: u64,\n",
            "    pub postings: Vec<Posting>,\n",
            "}\n\n",
            "#[derive(Debug, Clone, PartialEq, Eq)]\n",
            "pub enum LedgerError {\n",
            "    EmptyPostings,\n",
            "    UnbalancedCurrency(Currency, MinorUnits),\n",
            "    DuplicateKey(String),\n",
            "    InsufficientFunds { account: AccountId, available: MinorUnits, requested: MinorUnits },\n",
            "    OutOfOrderSequence { expected: SequenceNo, got: SequenceNo },\n",
            "    ChecksumMismatch { seq: SequenceNo, expected: u32, actual: u32 },\n",
            "}\n\n",
            "impl JournalEntry {\n",
            "    /// Double-entry invariant: within every currency touched by this entry, postings sum to zero.\n",
            "    pub fn validate(&self) -> Result<(), LedgerError> {\n",
            "        if self.postings.is_empty() {\n",
            "            return Err(LedgerError::EmptyPostings);\n",
            "        }\n",
            "        let mut totals: BTreeMap<u8, (Currency, MinorUnits)> = BTreeMap::new();\n",
            "        for p in &self.postings {\n",
            "            let k = p.currency as u8;\n",
            "            let slot = totals.entry(k).or_insert((p.currency, 0));\n",
            "            slot.1 = slot.1.saturating_add(p.delta);\n",
            "        }\n",
            "        for (cur, sum) in totals.into_values() {\n",
            "            if sum != 0 {\n",
            "                return Err(LedgerError::UnbalancedCurrency(cur, sum));\n",
            "            }\n",
            "        }\n",
            "        Ok(())\n",
            "    }\n",
            "}\n\n",
            "#[derive(Debug, Default, Clone)]\n",
            "pub struct AccountBook {\n",
            "    balances: HashMap<(AccountId, u8), MinorUnits>,\n",
            "    allow_overdraft: HashMap<AccountId, bool>,\n",
            "    seen_keys: HashMap<String, SequenceNo>,\n",
            "    last_seq: SequenceNo,\n",
            "}\n\n",
            "impl AccountBook {\n",
            "    pub fn set_overdraft(&mut self, account: AccountId, allowed: bool) {\n",
            "        self.allow_overdraft.insert(account, allowed);\n",
            "    }\n\n",
            "    pub fn balance(&self, account: AccountId, currency: Currency) -> MinorUnits {\n",
            "        self.balances.get(&(account, currency as u8)).copied().unwrap_or(0)\n",
            "    }\n\n",
            "    pub fn last_seq(&self) -> SequenceNo {\n",
            "        self.last_seq\n",
            "    }\n\n",
            "    pub fn apply(&mut self, entry: &JournalEntry) -> Result<SequenceNo, LedgerError> {\n",
            "        if let Some(&prev) = self.seen_keys.get(&entry.idempotency_key) {\n",
            "            return Err(LedgerError::DuplicateKey(format!(\"{}@seq={prev}\", entry.idempotency_key)));\n",
            "        }\n",
            "        if entry.seq != self.last_seq + 1 {\n",
            "            return Err(LedgerError::OutOfOrderSequence { expected: self.last_seq + 1, got: entry.seq });\n",
            "        }\n",
            "        entry.validate()?;\n",
            "        // Two-phase check so a failing posting never mutates earlier accounts.\n",
            "        let mut staged: HashMap<(AccountId, u8), MinorUnits> = HashMap::new();\n",
            "        for p in &entry.postings {\n",
            "            let key = (p.account, p.currency as u8);\n",
            "            let cur = staged.get(&key).copied().unwrap_or_else(|| self.balance(p.account, p.currency));\n",
            "            let next = cur + p.delta;\n",
            "            if next < 0 && !self.allow_overdraft.get(&p.account).copied().unwrap_or(false) {\n",
            "                return Err(LedgerError::InsufficientFunds {\n",
            "                    account: p.account,\n",
            "                    available: cur,\n",
            "                    requested: -p.delta,\n",
            "                });\n",
            "            }\n",
            "            staged.insert(key, next);\n",
            "        }\n",
            "        for (key, value) in staged {\n",
            "            self.balances.insert(key, value);\n",
            "        }\n",
            "        self.seen_keys.insert(entry.idempotency_key.clone(), entry.seq);\n",
            "        self.last_seq = entry.seq;\n",
            "        Ok(entry.seq)\n",
            "    }\n",
            "}\n\n",
            "// ===== module 2: wal_segment.rs =====\n",
            "pub const FRAME_MAGIC: u32 = 0x4C45_4447;\n\n",
            "#[derive(Debug, Clone)]\n",
            "pub struct WalFrame {\n",
            "    pub seq: SequenceNo,\n",
            "    pub checksum: u32,\n",
            "    pub entry: JournalEntry,\n",
            "}\n\n",
            "pub fn frame_checksum(entry: &JournalEntry) -> u32 {\n",
            "    // Simple FNV-1a 32-bit digest over sequence, timestamp, and postings.\n",
            "    let mut h: u32 = 0x811c_9dc5;\n",
            "    let mut mix = |bytes: &[u8]| {\n",
            "        for &b in bytes {\n",
            "            h ^= u32::from(b);\n",
            "            h = h.wrapping_mul(0x0100_0193);\n",
            "        }\n",
            "    };\n",
            "    mix(&FRAME_MAGIC.to_le_bytes());\n",
            "    mix(&entry.seq.to_le_bytes());\n",
            "    mix(&entry.timestamp_ms.to_le_bytes());\n",
            "    mix(entry.idempotency_key.as_bytes());\n",
            "    for p in &entry.postings {\n",
            "        mix(&p.account.to_le_bytes());\n",
            "        mix(&p.delta.to_le_bytes());\n",
            "        mix(&[p.currency as u8]);\n",
            "    }\n",
            "    h\n",
            "}\n\n",
            "#[derive(Debug, Default)]\n",
            "pub struct WalLog {\n",
            "    frames: Vec<WalFrame>,\n",
            "    compacted_through: SequenceNo,\n",
            "}\n\n",
            "impl WalLog {\n",
            "    pub fn append(&mut self, entry: JournalEntry) -> SequenceNo {\n",
            "        let seq = entry.seq;\n",
            "        let checksum = frame_checksum(&entry);\n",
            "        self.frames.push(WalFrame { seq, checksum, entry });\n",
            "        seq\n",
            "    }\n\n",
            "    pub fn truncate_through(&mut self, snapshot_seq: SequenceNo) -> usize {\n",
            "        let before = self.frames.len();\n",
            "        self.frames.retain(|f| f.seq > snapshot_seq);\n",
            "        self.compacted_through = self.compacted_through.max(snapshot_seq);\n",
            "        before - self.frames.len()\n",
            "    }\n\n",
            "    pub fn replay_after(&self, snapshot_seq: SequenceNo, book: &mut AccountBook) -> Result<usize, LedgerError> {\n",
            "        let mut applied = 0usize;\n",
            "        for f in &self.frames {\n",
            "            if f.seq <= snapshot_seq {\n",
            "                continue;\n",
            "            }\n",
            "            let actual = frame_checksum(&f.entry);\n",
            "            if actual != f.checksum {\n",
            "                return Err(LedgerError::ChecksumMismatch { seq: f.seq, expected: f.checksum, actual });\n",
            "            }\n",
            "            book.apply(&f.entry)?;\n",
            "            applied += 1;\n",
            "        }\n",
            "        Ok(applied)\n",
            "    }\n",
            "}\n\n",
            "// ===== module 3: snapshot.rs =====\n",
            "#[derive(Debug, Clone)]\n",
            "pub struct Snapshot {\n",
            "    pub at_seq: SequenceNo,\n",
            "    pub created_ms: u64,\n",
            "    pub book: AccountBook,\n",
            "}\n\n",
            "#[derive(Debug, Default)]\n",
            "pub struct SnapshotStore {\n",
            "    snapshots: BTreeMap<SequenceNo, Snapshot>,\n",
            "    max_retained: usize,\n",
            "}\n\n",
            "impl SnapshotStore {\n",
            "    pub fn new(max_retained: usize) -> Self {\n",
            "        Self { snapshots: BTreeMap::new(), max_retained: max_retained.max(1) }\n",
            "    }\n\n",
            "    pub fn record(&mut self, created_ms: u64, book: &AccountBook) -> SequenceNo {\n",
            "        let seq = book.last_seq();\n",
            "        self.snapshots.insert(seq, Snapshot { at_seq: seq, created_ms, book: book.clone() });\n",
            "        while self.snapshots.len() > self.max_retained {\n",
            "            if let Some(&oldest) = self.snapshots.keys().next() {\n",
            "                self.snapshots.remove(&oldest);\n",
            "            }\n",
            "        }\n",
            "        seq\n",
            "    }\n\n",
            "    pub fn latest(&self) -> Option<&Snapshot> {\n",
            "        self.snapshots.values().next_back()\n",
            "    }\n\n",
            "    pub fn recover(&self, wal: &WalLog) -> Result<(AccountBook, usize), LedgerError> {\n",
            "        let (mut book, start_seq) = match self.latest() {\n",
            "            Some(snap) => (snap.book.clone(), snap.at_seq),\n",
            "            None => (AccountBook::default(), 0),\n",
            "        };\n",
            "        let replayed = wal.replay_after(start_seq, &mut book)?;\n",
            "        Ok((book, replayed))\n",
            "    }\n",
            "}\n\n",
            "// ===== module 4: sliding_window_limiter.rs =====\n",
            "#[derive(Debug, Clone)]\n",
            "pub struct RateLimitPolicy {\n",
            "    pub window_ms: u64,\n",
            "    pub max_requests: usize,\n",
            "    pub burst_penalty_ms: u64,\n",
            "}\n\n",
            "#[derive(Debug, Default)]\n",
            "pub struct TenantLimiter {\n",
            "    hits: HashMap<String, VecDeque<u64>>,\n",
            "    cooldown_until: HashMap<String, u64>,\n",
            "}\n\n",
            "impl TenantLimiter {\n",
            "    pub fn check(&mut self, tenant: &str, now_ms: u64, policy: &RateLimitPolicy) -> Result<usize, u64> {\n",
            "        if let Some(&until) = self.cooldown_until.get(tenant) && now_ms < until {\n",
            "            return Err(until - now_ms);\n",
            "        }\n",
            "        let q = self.hits.entry(tenant.to_string()).or_default();\n",
            "        let cutoff = now_ms.saturating_sub(policy.window_ms);\n",
            "        while q.front().is_some_and(|&ts| ts <= cutoff) {\n",
            "            q.pop_front();\n",
            "        }\n",
            "        if q.len() >= policy.max_requests {\n",
            "            let retry_after = policy.burst_penalty_ms.max(\n",
            "                q.front().map_or(policy.window_ms, |&oldest| (oldest + policy.window_ms).saturating_sub(now_ms)),\n",
            "            );\n",
            "            self.cooldown_until.insert(tenant.to_string(), now_ms + retry_after);\n",
            "            return Err(retry_after);\n",
            "        }\n",
            "        q.push_back(now_ms);\n",
            "        Ok(policy.max_requests - q.len())\n",
            "    }\n",
            "}\n\n",
            "// ===== module 5: reconciliation.rs =====\n",
            "#[derive(Debug, Clone, PartialEq, Eq)]\n",
            "pub struct DriftReport {\n",
            "    pub currency: Currency,\n",
            "    pub ledger_net: MinorUnits,\n",
            "    pub external_net: MinorUnits,\n",
            "    pub delta: MinorUnits,\n",
            "}\n\n",
            "pub fn reconcile_accounts(\n",
            "    book: &AccountBook,\n",
            "    accounts: &[AccountId],\n",
            "    currency: Currency,\n",
            "    external_statement_total: MinorUnits,\n",
            ") -> DriftReport {\n",
            "    let ledger_net: MinorUnits = accounts.iter().map(|&a| book.balance(a, currency)).sum();\n",
            "    DriftReport {\n",
            "        currency,\n",
            "        ledger_net,\n",
            "        external_net: external_statement_total,\n",
            "        delta: ledger_net - external_statement_total,\n",
            "    }\n",
            "}\n\n",
            "// ===== Architecture & invariant summary =====\n",
            "// 1. `AccountBook::apply` enforces idempotency (`seen_keys`), strict sequence contiguity (`last_seq + 1`),\n",
            "//    per-currency zero-sum balance (`JournalEntry::validate`), and non-negative balances unless overdraft is\n",
            "//    explicitly opted in via `set_overdraft`. Because updates are staged in a local map before commit, an\n",
            "//    `InsufficientFunds` error on posting N leaves postings 0..N-1 untouched.\n",
            "// 2. `WalLog::append` seals every entry with a 32-bit FNV-1a `frame_checksum` covering `FRAME_MAGIC`, `seq`,\n",
            "//    `timestamp_ms`, `idempotency_key`, and every posting tuple. During recovery, `SnapshotStore::recover`\n",
            "//    clones `latest()` and asks `WalLog::replay_after(snap.at_seq, &mut book)` to verify checksums and apply\n",
            "//    all frames with `f.seq > snap.at_seq`.\n",
            "// 3. Compaction safety: `WalLog::truncate_through(snapshot_seq)` may only be invoked AFTER `SnapshotStore::record`\n",
            "//    has durably persisted the snapshot at `snapshot_seq`; otherwise a crash before flush would skip entries\n",
            "//    between the previous snapshot and `compacted_through`, causing `OutOfOrderSequence` on the next restart.\n",
            "// 4. At the API boundary, `TenantLimiter::check` prunes timestamps older than `now_ms - window_ms`, enforces\n",
            "//    `max_requests`, and installs a `cooldown_until` penalty so bursts cannot repeatedly hammer the ledger.\n",
            "// 5. Finally, `reconcile_accounts` aggregates balances across clearing accounts and compares `ledger_net`\n",
            "//    against `external_statement_total`, surfacing any settlement drift as a non-zero `DriftReport::delta`.\n",
        ),
    ),
    (
        "long-context-log",
        "long_context",
        concat!(
            "Incident Postmortem #412 — Checkout Outage from PgBouncer Pool Exhaustion & DNS Failover Cascade\n",
            "Date: 2026-10-18 | Severity: SEV-1 | Affected Service: checkout-api (eu-west)\n",
            "Incident Commander: M. Laurent | Duration: 34 minutes (09:12–09:46 UTC)\n\n",
            "1. Executive Summary\n",
            "Between 09:12 and 09:46 UTC on October 18, 2026, `checkout-api` returned HTTP 503 for 68% of card payment\n",
            "confirmations in eu-west. The outage was triggered by a planned primary-to-replica PostgreSQL failover whose\n",
            "internal DNS record carried a 300-second TTL while PgBouncer kept idle server connections pinned to the\n",
            "demoted read-only host. Combined with an unindexed migration query introduced two days earlier (`idx_refunds`\n",
            "missing on `refund_ledger.order_id`), connection checkout time climbed from 4 ms to 28,400 ms, saturating all\n",
            "400 worker threads across 20 application pods and cascading into upstream API gateway timeouts.\n\n",
            "2. Detailed Timeline (UTC)\n",
            "- 09:05:00 Maintenance window started for routine kernel patching on `pg-primary-01` (PostgreSQL 16.4).\n",
            "- 09:10:12 Controlled switchover promoted `pg-replica-02` to primary and switched `pg-primary-01` to read-only.\n",
            "- 09:10:15 Internal DNS `db-orders.internal` updated from `198.51.100.11` to `198.51.100.12` (TTL 300 s).\n",
            "- 09:11:02 `checkout-api` pods began logging `ERROR: cannot execute INSERT in a read-only transaction` on\n",
            "  connections pooled by `pgbouncer-eu-01` and `pgbouncer-eu-02`.\n",
            "- 09:12:04 Application retry interceptor retried every failed write 4 times with fixed 250 ms sleep, multiplying\n",
            "  write traffic by 5x while holding open transactions waiting for pool slots.\n",
            "- 09:13:18 PgBouncer `cl_waiting` jumped from 0 to 1,420; `maxwait` reached 19.2 s; HTTP 503 rate crossed 25%.\n",
            "- 09:14:30 Automated PagerDuty alert `CheckoutSuccessRateBelow99` paged the on-call engineer.\n",
            "- 09:16:05 On-call verified `pg-replica-02` CPU was only 14% and had only 38 active connections—confirming\n",
            "  traffic was not reaching the new primary.\n",
            "- 09:18:40 `dig @198.51.100.2 db-orders.internal` returned `198.51.100.12`, but `SHOW SERVERS;` on PgBouncer\n",
            "  showed 120 pooled server sockets still bound to `198.51.100.11` because `dns_max_ttl` was left at default\n",
            "  15 s while `server_lifetime` was 3600 s and `RECONNECT` had not been issued by the failover hook.\n",
            "- 09:21:15 On-call ran `RECONNECT;` on `pgbouncer-eu-01` and `pgbouncer-eu-02`. All 120 stale read-only\n",
            "  connections closed and re-established to `pg-replica-02` within 6 seconds.\n",
            "- 09:22:00 Error rate dropped from 68% to 31%, but did NOT recover to baseline. `pg-replica-02` CPU spiked\n",
            "  immediately from 14% to 96% with 84 active queries stuck on `IO:DataFileRead`.\n",
            "- 09:25:42 `pg_stat_activity` revealed 62 concurrent executions of `SELECT id, amount_cents, state FROM\n",
            "  refund_ledger WHERE order_id = $1 ORDER BY created_at DESC LIMIT 1`, each taking 4.8–7.1 seconds.\n",
            "- 09:27:10 `EXPLAIN (ANALYZE, BUFFERS)` confirmed a sequential scan over 41.2 million rows in `refund_ledger`\n",
            "  (shared read=218,400 blocks) because `pg-replica-02` had a cold OS page cache after promotion AND migration\n",
            "  `20261016_add_refund_ledger.sql` created a primary key on `id` without an index on `(order_id, created_at)`.\n",
            "- 09:29:50 On-call enabled feature flag `checkout.skip_refund_lookup_on_confirm=true` to shed the sequential\n",
            "  scan from the hot payment path while preserving async refund reconciliation.\n",
            "- 09:31:08 `pg-replica-02` CPU fell from 96% to 22%; `cl_waiting` drained from 1,180 to 0 in 14 seconds.\n",
            "- 09:33:00 HTTP 503 rate returned to 0.01%; p99 checkout latency fell from 24,100 ms to 185 ms.\n",
            "- 09:36:15 DBA launched `CREATE INDEX CONCURRENTLY idx_refund_ledger_order_created ON refund_ledger\n",
            "  (order_id, created_at DESC);`.\n",
            "- 09:44:52 Index build finished cleanly without blocking writes; query latency dropped from 5,400 ms to 0.42 ms.\n",
            "- 09:46:00 Feature flag disabled; end-to-end synthetic checkout probes passed 200/200; incident resolved.\n\n",
            "3. Telemetry & Query Plan Snapshot\n",
            "Before fix (09:27 UTC, cold page cache on promoted primary):\n",
            "  Limit  (actual time=5391.4..5391.4 rows=1 loops=1)\n",
            "    -> Sort  (actual time=5391.4..5391.4 rows=1 loops=1)\n",
            "       Sort Key: created_at DESC\n",
            "       -> Seq Scan on refund_ledger  (actual time=1240.1..5390.8 rows=2 loops=1)\n",
            "          Filter: (order_id = 'ord_8841920')  Rows Removed by Filter: 41208411\n",
            "          Buffers: shared hit=1209 read=217191\n\n",
            "After index creation (09:45 UTC):\n",
            "  Limit  (actual time=0.39..0.41 rows=1 loops=1)\n",
            "    -> Index Scan using idx_refund_ledger_order_created on refund_ledger\n",
            "       Index Cond: (order_id = 'ord_8841920')  Buffers: shared hit=4 read=1\n\n",
            "Service metrics across the window:\n",
            "| Window (UTC) | RPS  | 503 % | p50 ms | p99 ms | PgBouncer cl_waiting | Primary CPU % |\n",
            "|--------------|------|-------|--------|--------|----------------------|---------------|\n",
            "| 09:05-09:10  | 410  | 0.01  | 42     | 170    | 0                    | 19            |\n",
            "| 09:12-09:20  | 1890 | 68.4  | 18200  | 29800  | 1420                 | 14 (new pri)  |\n",
            "| 09:22-09:29  | 920  | 31.2  | 6400   | 24100  | 1180                 | 96 (new pri)  |\n",
            "| 09:32-09:46  | 425  | 0.01  | 44     | 185    | 0                    | 22            |\n\n",
            "4. Contributing Root Causes\n",
            "A. Missing PgBouncer failover hook: promoting `pg-replica-02` updated DNS (`09:10:15`), but PgBouncer reused\n",
            "   already-open TCP sockets to `198.51.100.11` for up to `server_lifetime=3600s` until manual `RECONNECT;` at\n",
            "   `09:21:15`. Lowering `db-orders.internal` TTL to 10 s and invoking `RECONNECT` automatically from the\n",
            "   Patroni `on_role_change` callback closes the 11-minute blind window.\n",
            "B. Non-idempotent fixed-delay retry storm: retrying PostgreSQL read-only errors (`SQLSTATE 25006`) 4 times at\n",
            "   250 ms inflated RPS from 410 to 1,890 during `09:12-09:20` and starved healthy read endpoints sharing the\n",
            "   same pool. Retries must classify SQLSTATE codes, use jittered exponential backoff, and respect a circuit\n",
            "   breaker tied to pool wait time.\n",
            "C. Unindexed table masked by warm page cache: `migration 20261016_add_refund_ledger.sql` had been live on\n",
            "   `pg-primary-01` for 48 hours without alerting because the hot blocks fit in RAM (1.7 GB) and only low-QPS\n",
            "   traffic queried it. Failover to `pg-replica-02` flushed the warm cache and exposed the 41.2M-row sequential\n",
            "   scan immediately after `RECONNECT` restored write traffic at `09:21:15`.\n\n",
            "5. Remediation & Verification Action Items\n",
            "- [P0] Add `pgbouncer-reconnect` step to Patroni `on_role_change` and reduce internal DB DNS TTL from 300 s to\n",
            "  10 s; verify via monthly game-day failover drill (target recovery < 15 s).\n",
            "- [P0] Add CI migration linter rejecting any query in `checkout-api` whose `EXPLAIN` plan performs a `Seq Scan`\n",
            "  on tables with > 100K rows, plus enforce `statement_timeout = 2000ms` on the checkout PgBouncer pool.\n",
            "- [P1] Replace fixed 250 ms retries with bounded exponential backoff + full jitter and short-circuit retries\n",
            "  when pool wait exceeds 500 ms so retry storms cannot recur.\n",
            "- [P2] Enable `pg_prewarm` autopilot on standby replicas before scheduled promotions so page cache state\n",
            "  tracks the active primary working set.\n",
        ),
    ),
    (
        "multilingual-fr",
        "multilingual",
        "Régulation de fréquence sur un réseau hydroélectrique : lorsqu'une hausse soudaine de la demande provoque une \
         légère baisse de la fréquence en dessous de 50 Hz, les turbines Pelton et Francis ouvrent automatiquement leurs \
         vannes d'admission grâce à la réserve primaire en moins de trente secondes. Les stations de transfert d'énergie \
         par pompage (STEP) complètent cet équilibre en pompant l'eau vers le réservoir supérieur pendant les heures \
         creuses et en la turbinant lors des pointes hivernales, avec un rendement global compris entre 75 % et 82 %.\n",
    ),
    (
        "multilingual-ja-es",
        "multilingual",
        "現代の高層建築における免震構造では、建物と基礎の間に積層ゴム支承とオイルダンパーを配置し、地震動の周期を長くずらすことで\
         上部構造へ伝わる水平加速度を大幅に低減する。特に長周期地震動に対しては、ダンパーの減衰特性と変位クリアランスの確保が\
         設計上の重要な制約となる。\n\n\
         En las redes eléctricas insulares con alta penetración solar y eólica, los sistemas de almacenamiento con \
         baterías de flujo y volantes de inercia sintética permiten absorber rampas bruscas de nubosidad sin activar \
         generadores diésel de respaldo durante cada variación menor.\n",
    ),
    (
        "chat-explain",
        "chat",
        "User: Why did TLS 1.3 remove static RSA key exchange, and how does 0-RTT avoid replay attacks?\n\
         Assistant: Static RSA key exchange lacked forward secrecy: if a server's private certificate key was ever \
         compromised years later, an attacker who had recorded past ciphertexts could decrypt every archived session. \
         TLS 1.3 mandates ephemeral Diffie-Hellman (ECDHE/DHE) so session keys are erased as soon as the handshake \
         completes. For 0-RTT early data, there is no fresh server nonce yet, so TLS 1.3 does not provide replay \
         protection at the transport layer by itself—servers must restrict 0-RTT strictly to idempotent requests (such \
         as safe HTTP GETs) and pair it with single-use ticket tracking or short strike registers.\n",
    ),
    (
        "chat-review",
        "chat",
        "User: Can you review this retry loop? It retries every HTTP error up to 5 times with `sleep(1)`.\n\
         Assistant: Two issues stand out: (1) retrying 4xx client errors like 400 or 422 wastes time because the request \
         payload itself is invalid—only retry transient statuses (429, 502, 503, 504) and network timeouts; (2) a fixed \
         1-second sleep causes synchronized retry storms under load. Use exponential backoff with jitter capped by an \
         overall request deadline so callers never hang past their budget.\n",
    ),
    ("raw-anchor-tides", "raw_anchor", CORPUS[6].2),
    ("raw-anchor-lighthouse", "raw_anchor", CORPUS[7].2),
];

/// `sha256:<hex>` over every item's id, category and text.
pub fn corpus_sha256() -> String {
    frozen_sha256(CORPUS)
}

/// The frozen corpus rule over any `(id, category, text)` items, in order: `kl export` recomputes it from a bundle.
pub fn frozen_sha256<'a>(items: impl IntoIterator<Item = (&'a str, &'a str, &'a str)>) -> String {
    let mut h = Sha256::new();
    for (id, category, text) in items {
        h.update(format!("{id}\0{category}\0{text}\0").as_bytes());
    }
    format!("sha256:{}", hex::encode(h.finalize()))
}
