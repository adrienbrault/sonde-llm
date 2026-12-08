//! The frozen corpus `kl record` scores: two items each of code, math and reasoning, structured JSON and tool syntax,
//! and prose. Changing a byte changes [`corpus_sha256`], and records of different corpora never compare.

use sha2::{Digest, Sha256};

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
