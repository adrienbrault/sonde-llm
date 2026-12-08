//! Deterministic synthetic text: prose filler, code context and nonces.
//!
//! The same seed always gives the same text (stable prefixes for cache tests and A/B screens); a fresh
//! nonce per run keeps one run from measuring another run's cache.

use rand_chacha::ChaCha8Rng;
use rand_core::{Rng as _, SeedableRng};
use sha2::{Digest, Sha256};

/// A reproducible generator seeded from a string (ChaCha8: same stream on every platform and release).
pub struct Rng(ChaCha8Rng);

impl Rng {
    pub fn new(seed: &str) -> Self {
        let d = Sha256::digest(seed.as_bytes());
        let mut key = [0u8; 32];
        key.copy_from_slice(&d);
        Rng(ChaCha8Rng::from_seed(key))
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 { 0 } else { (self.next_u64() % n as u64) as usize }
    }
    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

pub(crate) const PROSE: &str = "The maintainers agreed that the loader should verify every shard before the model is placed \
because a silent mismatch costs more than a refused boot. The change touches the manifest reader the placement \
planner and the two tests that cover them.";

/// `words` words of shuffled, grammatical-looking prose from a fixed vocabulary.
pub fn filler(words: usize, seed: &str) -> String {
    let vocab: Vec<&str> = PROSE.split_whitespace().collect();
    let mut rng = Rng::new(seed);
    let mut out = String::with_capacity(words * 7);
    for i in 0..words {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(rng.pick(&vocab));
    }
    out
}

pub(crate) const IDENTS: &[&str] = &[
    "shard", "manifest", "planner", "buffer", "offset", "layer", "tensor", "block", "slot", "queue", "cache", "page",
    "index", "length", "count", "budget", "window", "stride", "rank", "group",
];

/// The binary operators [`code_text`] draws.
pub(crate) const BIN_OPS: &[&str] = &["+", "-", "*", "^", "|", "&"];

/// Roughly `lines` lines of synthetic, syntactically plausible code (Rust-like), deterministic per seed.
pub fn code_text(lines: usize, seed: &str) -> String {
    let mut rng = Rng::new(seed);
    let mut out = String::with_capacity(lines * 48);
    let mut n = 0;
    let mut f = 0;
    while n < lines {
        let a = rng.pick(IDENTS);
        let b = rng.pick(IDENTS);
        let c = rng.pick(IDENTS);
        out.push_str(&format!(
            "/// Computes the {a} {b} for one {c}.\npub fn {a}_{b}_{f}({c}: &[u64], {b}: usize) -> u64 {{\n"
        ));
        let body = 3 + rng.below(6);
        for k in 0..body {
            let x = rng.pick(IDENTS);
            let op = rng.pick(BIN_OPS);
            out.push_str(&format!(
                "    let {x}_{k} = {c}.get({b} % {c}.len().max(1)).copied().unwrap_or({k}) {op} {};\n",
                rng.below(4096)
            ));
        }
        out.push_str(&format!("    {}_{}\n}}\n\n", rng.pick(IDENTS), body - 1));
        n += body + 5;
        f += 1;
    }
    out
}

/// A random 16-hex-character nonce from the OS generator (not for security).
pub fn nonce() -> String {
    let mut b = [0u8; 8];
    if getrandom::fill(&mut b).is_err() {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        b = ((t as u64) ^ ((std::process::id() as u64) << 32)).to_le_bytes();
    }
    hex::encode(b)
}

/// Rough words-per-token used only before a tokenizer calibrates a prompt.
pub const WORDS_PER_TOKEN: f64 = 0.75;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic() {
        assert_eq!(filler(50, "a"), filler(50, "a"));
        assert_ne!(filler(50, "a"), filler(50, "b"));
        assert_eq!(filler(50, "a").split_whitespace().count(), 50);
        assert_eq!(code_text(40, "s"), code_text(40, "s"));
        assert_ne!(nonce(), nonce());
    }
}
