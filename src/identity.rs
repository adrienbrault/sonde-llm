//! Token-level identity of greedy output (N12). `record` sends a frozen set of greedy prompts, one at a time, and
//! keeps each output's strongest evidence: the generated token IDs when the server returns them, else the sampled
//! tokens of `logprobs`, else the text. `compare` diffs a candidate record against a baseline and names the first
//! divergence of every prompt: its index in the common evidence and the baseline and candidate values there.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::bench::determinism::{digest_ids, digest_text_parts};
use crate::bench::{bench_request, patient};
use crate::check::Ctx;
use crate::http::{ApiError, Completion};
use crate::schema::{Status, ToolInfo};

pub const SCHEMA: &str = "sonde-llm/identity/v1";
const LEGACY_SCHEMA: &str = "serve-kit/identity/v1";
pub const COMPARE_SCHEMA: &str = "sonde-llm/identity-compare/v1";
pub const NEED: &str = "N12";
pub const DEFAULT_MAX_TOKENS: u64 = 128;

pub mod repeat;

/// The frozen prompts: changing one changes [`prompt_set`], and records of different sets never compare.
pub const PROMPTS: [(&str, &str); 6] = [
    ("count", "Count from 1 to 40, separated by commas."),
    (
        "primes",
        "List the first twelve prime numbers, then explain in three sentences how the sieve of Eratosthenes finds them.",
    ),
    ("code", "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring."),
    (
        "json",
        "Return a JSON object with the keys name, year and tags describing the Rust programming language. Output only \
         the JSON.",
    ),
    ("translate", "Translate into French: The quick brown fox jumps over the lazy dog near the river bank."),
    ("reason", "A train leaves at 14:05 and arrives at 17:50. How long is the journey? Explain step by step."),
];

/// `sha256:<hex>` over the prompt names and texts and the token budget.
pub fn prompt_set(max_tokens: u64) -> String {
    let mut h = Sha256::new();
    for (name, text) in PROMPTS {
        h.update(format!("{name}\0{text}\0").as_bytes());
    }
    h.update(max_tokens.to_string().as_bytes());
    format!("sha256:{}", hex::encode(h.finalize()))
}

/// `logprobs:sha256:…` over the sampled tokens, NUL-separated so token boundaries count.
pub fn digest_tokens(tokens: &[String]) -> String {
    format!("logprobs:sha256:{}", hex::encode(Sha256::digest(tokens.join("\0").as_bytes())))
}

/// One prompt's greedy output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub name: String,
    /// `token_ids`, `logprobs` or `text`: the strongest evidence this output carries.
    pub evidence: String,
    /// `<evidence>:sha256:<hex>`.
    pub digest: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_ids: Option<Vec<u64>>,
    /// The sampled tokens as text, from `logprobs`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<Vec<String>>,
    #[serde(default)]
    pub reasoning: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub completion_tokens: Option<u64>,
}

impl Entry {
    pub(crate) fn of(name: &str, c: &Completion) -> Self {
        let ids = c.token_ids.clone().filter(|t| !t.is_empty());
        let tokens = c.logprob_tokens.clone().filter(|t| !t.is_empty());
        let (evidence, digest) = match (&ids, &tokens) {
            (Some(i), _) => ("token_ids", digest_ids(i)),
            (None, Some(t)) => ("logprobs", digest_tokens(t)),
            _ => ("text", digest_text_parts(&c.message.reasoning, &c.message.content)),
        };
        Entry {
            name: name.into(),
            evidence: evidence.into(),
            digest,
            token_ids: ids,
            tokens,
            reasoning: c.message.reasoning.clone(),
            content: c.message.content.clone(),
            finish_reason: c.finish.clone(),
            completion_tokens: c.gen_tokens(),
        }
    }
}

/// `identity record` output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub schema: String,
    pub tool: ToolInfo,
    pub created_utc: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub max_tokens: u64,
    pub prompt_set: String,
    /// The request fields besides the messages (sampling, template kwargs, the evidence fields asked for).
    pub request: Map<String, Value>,
    pub entries: Vec<Entry>,
}

/// The fields that ask for evidence, strongest first: decided on the first prompt, then sent with every prompt.
const ASKS: [(&str, &str); 2] = [("return_token_ids", "token_ids"), ("logprobs", "logprobs")];

fn base_request(ctx: &Ctx, max_tokens: u64) -> Map<String, Value> {
    let mut r = bench_request(ctx, max_tokens);
    r.insert("stream".into(), json!(false));
    r.insert("temperature".into(), json!(0));
    r
}

fn messages(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

async fn send(ctx: &Ctx, text: &str, req: &Map<String, Value>) -> Result<Completion, ApiError> {
    ctx.client.chat_opts(messages(text), req.clone(), patient(ctx)).await
}

/// The request `text` decides: `base` with the strongest evidence field the server accepts and answers, else `base`
/// (text), with that request's completion.
async fn negotiate(
    ctx: &Ctx,
    base: &Map<String, Value>,
    text: &str,
) -> Result<(Map<String, Value>, Completion), ApiError> {
    for (field, _) in ASKS {
        let mut req = base.clone();
        req.insert(field.into(), json!(true));
        match send(ctx, text, &req).await {
            Ok(c) if Entry::of("", &c).evidence != "text" => return Ok((req, c)),
            Ok(_) => {}
            Err(e) if matches!(e.status(), Some(400 | 422)) => {}
            Err(e) => return Err(e),
        }
    }
    let c = send(ctx, text, base).await?;
    Ok((base.clone(), c))
}

/// Records the frozen prompts, sequentially (batching can change greedy output on batch-variant kernels).
pub async fn record(ctx: &Ctx, max_tokens: u64, label: Option<String>) -> Result<Record, ApiError> {
    let (first_name, first_text) = PROMPTS[0];
    // The first prompt decides the request: the strongest evidence field the server accepts and answers.
    let (req, first) = negotiate(ctx, &base_request(ctx, max_tokens), first_text).await?;
    let mut entries = vec![Entry::of(first_name, &first)];
    for (name, text) in &PROMPTS[1..] {
        entries.push(Entry::of(name, &send(ctx, text, &req).await?));
    }
    Ok(Record {
        schema: SCHEMA.into(),
        tool: ToolInfo::default(),
        created_utc: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        model: ctx.client.model.clone(),
        label,
        max_tokens,
        prompt_set: prompt_set(max_tokens),
        request: req,
        entries,
    })
}

/// Where two outputs part: the index in the common evidence, and each side's value there (None past its end).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Divergence {
    pub index: usize,
    pub base: Option<String>,
    pub cand: Option<String>,
    pub base_len: usize,
    pub cand_len: usize,
    /// The text around the first differing character, when the texts differ (context for token-level evidence).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<TextDivergence>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextDivergence {
    pub char_index: usize,
    pub base: String,
    pub cand: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptResult {
    pub name: String,
    /// identical, diverged or missing.
    pub result: String,
    /// The evidence both records carry for this prompt (the weaker of the two), `+text` when its tokens cover part of
    /// the output only.
    pub evidence: String,
    pub units: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub divergence: Option<Divergence>,
}

/// Reasoning-length & hesitation-marker drift across compared prompts that carried `reasoning_content`
/// (Lotfi et al., arXiv:2606.00206: quantized reasoning models often inflate CoT length via overthinking markers).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReasoningDrift {
    pub prompts: usize,
    pub base_reasoning_chars: usize,
    pub cand_reasoning_chars: usize,
    /// `cand_reasoning_chars / base_reasoning_chars` (1.0 when equal; absent when base had 0 reasoning chars).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length_ratio: Option<f64>,
    pub base_hesitations: usize,
    pub cand_hesitations: usize,
}

/// `identity compare` output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Comparison {
    pub schema: String,
    pub need: String,
    /// PASS: every prompt identical on token IDs or logprob tokens covering the whole output; WARN: identical, but
    /// some only or partly on text; FAIL: a prompt diverged or is missing.
    pub status: Status,
    pub identical: usize,
    pub diverged: usize,
    pub missing: usize,
    pub results: Vec<PromptResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_drift: Option<ReasoningDrift>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

const CONTEXT_CHARS: usize = 24;

fn first_difference<T: PartialEq>(a: &[T], b: &[T]) -> Option<usize> {
    let common = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    (common < a.len().max(b.len())).then_some(common)
}

fn text_divergence(a: &str, b: &str) -> Option<TextDivergence> {
    let (ca, cb): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let i = first_difference(&ca, &cb)?;
    let from = i.saturating_sub(8);
    let window = |c: &[char]| c.iter().skip(from).take(CONTEXT_CHARS).collect::<String>();
    Some(TextDivergence { char_index: i, base: window(&ca), cand: window(&cb) })
}

/// Compares two outputs on the strongest evidence both carry. A token list covers the whole output only when its
/// length is `completion_tokens` (a server may give logprobs for the answer only, never the reasoning). Otherwise the
/// list cannot place a fork (it may skip the reasoning or cover another span), so the text (reasoning, NUL, content)
/// decides and the evidence is labelled `<tokens>+text`.
pub(crate) fn compare_entry(b: &Entry, c: &Entry) -> PromptResult {
    let (bt, ct) = (format!("{}\0{}", b.reasoning, b.content), format!("{}\0{}", c.reasoning, c.content));
    let text = text_divergence(&bt, &ct).map(|mut t| {
        t.base = t.base.replace('\0', "⏎");
        t.cand = t.cand.replace('\0', "⏎");
        t
    });
    let at = |v: Option<String>, w: Option<String>, i, bl, cl| Divergence {
        index: i,
        base: v,
        cand: w,
        base_len: bl,
        cand_len: cl,
        text: text.clone(),
    };
    let (bc, cc): (Vec<char>, Vec<char>) = (bt.chars().collect(), ct.chars().collect());
    let by_text = || {
        first_difference(&bc, &cc).map(|i| {
            let ch = |v: &[char]| v.get(i).map(|c| c.to_string());
            at(ch(&bc), ch(&cc), i, bc.len(), cc.len())
        })
    };
    let covers = |e: &Entry, n: usize| e.completion_tokens == Some(n as u64);
    let (evidence, units, divergence, whole) = match (&b.token_ids, &c.token_ids, &b.tokens, &c.tokens) {
        (Some(x), Some(y), _, _) => (
            "token_ids",
            x.len(),
            first_difference(x, y)
                .map(|i| at(x.get(i).map(u64::to_string), y.get(i).map(u64::to_string), i, x.len(), y.len())),
            covers(b, x.len()) && covers(c, y.len()),
        ),
        (_, _, Some(x), Some(y)) => (
            "logprobs",
            x.len(),
            first_difference(x, y).map(|i| at(x.get(i).cloned(), y.get(i).cloned(), i, x.len(), y.len())),
            covers(b, x.len()) && covers(c, y.len()),
        ),
        _ => ("text", bc.len(), by_text(), true),
    };
    let (evidence, units, divergence) = if whole {
        (evidence.to_string(), units, divergence)
    } else {
        (format!("{evidence}+text"), bc.len(), by_text())
    };
    PromptResult {
        name: b.name.clone(),
        result: if divergence.is_some() { "diverged" } else { "identical" }.into(),
        evidence,
        units,
        divergence,
    }
}

/// Diffs `cand` against `base`. Records of another prompt set or token budget are not comparable: an error.
pub fn compare(base: &Record, cand: &Record) -> Result<Comparison, String> {
    for (r, which) in [(base, "baseline"), (cand, "candidate")] {
        if r.schema != SCHEMA && r.schema != LEGACY_SCHEMA {
            return Err(format!("the {which} is not a {SCHEMA} record (schema {:?})", r.schema));
        }
    }
    if base.prompt_set != cand.prompt_set || base.max_tokens != cand.max_tokens {
        return Err(format!(
            "not comparable: prompt set {} ({} tokens) vs {} ({} tokens)",
            base.prompt_set, base.max_tokens, cand.prompt_set, cand.max_tokens
        ));
    }
    let mut notes = Vec::new();
    if base.model != cand.model {
        notes.push(format!("model {} vs {}", base.model, cand.model));
    }
    let keys: std::collections::BTreeSet<&String> = base.request.keys().chain(cand.request.keys()).collect();
    let differ: Vec<String> = keys
        .into_iter()
        .filter(|k| base.request.get(*k) != cand.request.get(*k))
        .map(|k| {
            let show = |r: &Record| r.request.get(k).map_or_else(|| "absent".to_string(), Value::to_string);
            format!("{k} {} vs {}", show(base), show(cand))
        })
        .collect();
    if !differ.is_empty() {
        notes.push(format!("request fields differ: {}", differ.join(", ")));
    }
    let mut results = Vec::new();
    let (mut r_prompts, mut base_r_chars, mut cand_r_chars, mut base_hes, mut cand_hes) = (0usize, 0, 0, 0, 0);
    for b in &base.entries {
        match cand.entries.iter().find(|c| c.name == b.name) {
            Some(c) => {
                if !b.reasoning.is_empty() || !c.reasoning.is_empty() {
                    r_prompts += 1;
                    base_r_chars += b.reasoning.chars().count();
                    cand_r_chars += c.reasoning.chars().count();
                    base_hes += count_hesitations(&b.reasoning);
                    cand_hes += count_hesitations(&c.reasoning);
                }
                results.push(compare_entry(b, c));
            }
            None => results.push(PromptResult {
                name: b.name.clone(),
                result: "missing".into(),
                evidence: b.evidence.clone(),
                units: 0,
                divergence: None,
            }),
        }
    }
    let reasoning_drift = (r_prompts > 0).then(|| {
        let length_ratio = (base_r_chars > 0).then(|| crate::http::round3(cand_r_chars as f64 / base_r_chars as f64));
        if base_r_chars >= 40 && length_ratio.is_some_and(|r| r >= 1.25) {
            notes.push(format!(
                "reasoning length inflated {:.2}x ({base_r_chars} -> {cand_r_chars} chars, hesitations {base_hes} -> \
                 {cand_hes} across {r_prompts} prompt(s)): possible quantized overthinking (arXiv:2606.00206)",
                length_ratio.unwrap_or(1.0)
            ));
        } else if cand_hes > base_hes + 2 {
            notes.push(format!(
                "reasoning hesitation markers rose from {base_hes} to {cand_hes} across {r_prompts} prompt(s) \
                 (arXiv:2606.00206)"
            ));
        }
        ReasoningDrift {
            prompts: r_prompts,
            base_reasoning_chars: base_r_chars,
            cand_reasoning_chars: cand_r_chars,
            length_ratio,
            base_hesitations: base_hes,
            cand_hesitations: cand_hes,
        }
    });
    let count = |r: &str| results.iter().filter(|p| p.result == r).count();
    let (identical, diverged, missing) = (count("identical"), count("diverged"), count("missing"));
    let identical_on =
        |on: fn(&str) -> bool| results.iter().filter(|p| p.result == "identical" && on(&p.evidence)).count();
    let text_only = identical_on(|e| e == "text");
    if text_only > 0 {
        notes.push(format!(
            "{text_only} prompt(s) compared on text only: two token sequences can detokenize alike, so token-level \
             identity is unproven"
        ));
    }
    let partial = identical_on(|e| e.ends_with("+text"));
    if partial > 0 {
        notes.push(format!(
            "{partial} prompt(s) carry a token list that does not cover the output (its length is not completion_tokens, \
             e.g. logprobs for the answer only): compared on text"
        ));
    }
    let status = if diverged + missing > 0 || results.is_empty() {
        Status::Fail
    } else if text_only + partial > 0 {
        Status::Warn
    } else {
        Status::Pass
    };
    Ok(Comparison {
        schema: COMPARE_SCHEMA.into(),
        need: NEED.into(),
        status,
        identical,
        diverged,
        missing,
        results,
        reasoning_drift,
        notes,
    })
}

fn count_hesitations(text: &str) -> usize {
    text.split_whitespace().filter(|w| crate::kl::is_hesitation_token(w)).count()
}

fn quote(v: &Option<String>) -> String {
    v.as_ref().map_or_else(|| "(end)".to_string(), |s| format!("{s:?}"))
}

impl Divergence {
    /// `first divergence at token …` (or `char …`), naming the two sides `a` and `b`.
    /// `evidence` names the unit: a text-decided comparison counts characters, the others tokens.
    pub(crate) fn describe(&self, evidence: &str, a: &str, b: &str) -> String {
        let (i, bl, cl, v, w) = (self.index, self.base_len, self.cand_len, quote(&self.base), quote(&self.cand));
        let unit = if evidence == "text" || evidence.ends_with("+text") { "char" } else { "token" };
        format!("first divergence at {unit} {i} (lengths {bl} vs {cl}): {a} {v} vs {b} {w}")
    }
}

impl Comparison {
    pub fn terminal(&self) -> String {
        let mut out = String::new();
        for r in &self.results {
            let head = format!("{:9} {:10} {:9}", r.result.to_uppercase(), r.name, r.evidence);
            match &r.divergence {
                None if r.result == "missing" => out.push_str(&format!("{head} not in the candidate record\n")),
                None => out.push_str(&format!("{head} {} units\n", r.units)),
                Some(d) => {
                    out.push_str(&format!("{head} {}\n", d.describe(&r.evidence, "base", "cand")));
                    if let Some(t) = &d.text {
                        out.push_str(&format!(
                            "          text from char {}: base {:?} vs cand {:?}\n",
                            t.char_index, t.base, t.cand
                        ));
                    }
                }
            }
        }
        if let Some(ref rd) = self.reasoning_drift {
            let ratio = rd.length_ratio.map_or_else(|| "n/a".into(), |r| format!("{r:.2}x"));
            out.push_str(&format!(
                "reasoning: {} prompt(s), {} -> {} chars ({ratio}), hesitations {} -> {}\n",
                rd.prompts, rd.base_reasoning_chars, rd.cand_reasoning_chars, rd.base_hesitations, rd.cand_hesitations
            ));
        }
        for n in &self.notes {
            out.push_str(&format!("note: {n}\n"));
        }
        out.push_str(&format!(
            "{}: {} identical, {} diverged, {} missing (need {})\n",
            self.status, self.identical, self.diverged, self.missing, self.need
        ));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An output whose token list (when it has one) covers every generated token.
    fn entry(name: &str, ids: Option<Vec<u64>>, tokens: Option<Vec<&str>>, content: &str) -> Entry {
        let n = ids.as_ref().map(Vec::len).or(tokens.as_ref().map(Vec::len));
        partial(name, ids, tokens, ("", content), n.map(|n| n as u64))
    }

    fn partial(
        name: &str,
        ids: Option<Vec<u64>>,
        tokens: Option<Vec<&str>>,
        (reasoning, content): (&str, &str),
        completion_tokens: Option<u64>,
    ) -> Entry {
        let mut c = Completion {
            token_ids: ids,
            logprob_tokens: tokens.map(|t| t.into_iter().map(String::from).collect()),
            usage: Some(crate::http::Usage { completion_tokens, ..Default::default() }),
            ..Default::default()
        };
        (c.message.reasoning, c.message.content) = (reasoning.into(), content.into());
        Entry::of(name, &c)
    }

    fn record(entries: Vec<Entry>) -> Record {
        Record {
            schema: SCHEMA.into(),
            tool: ToolInfo::default(),
            created_utc: "2026-01-01T00:00:00Z".into(),
            model: "m".into(),
            label: None,
            max_tokens: 8,
            prompt_set: prompt_set(8),
            request: Map::new(),
            entries,
        }
    }

    #[test]
    fn evidence_is_the_strongest_the_output_carries() {
        assert_eq!(entry("a", Some(vec![1, 2]), Some(vec!["x"]), "x").evidence, "token_ids");
        assert_eq!(entry("a", None, Some(vec!["x"]), "x").evidence, "logprobs");
        let t = entry("a", Some(vec![]), None, "x");
        assert_eq!((t.evidence.as_str(), t.digest.starts_with("text:sha256:")), ("text", true));
    }

    #[test]
    fn the_first_divergence_names_its_prompt_index_and_values() {
        let base = record(vec![
            entry("same", Some(vec![1, 2, 3]), None, "abc"),
            entry("drift", Some(vec![5, 6, 7, 8]), None, "the cat sat"),
            entry("short", None, Some(vec!["a", "b"]), "ab"),
            entry("gone", None, None, "x"),
        ]);
        let cand = record(vec![
            entry("same", Some(vec![1, 2, 3]), None, "abc"),
            entry("drift", Some(vec![5, 6, 9, 8]), None, "the cow sat"),
            entry("short", None, Some(vec!["a", "b", "c"]), "abc"),
        ]);
        let c = compare(&base, &cand).unwrap();
        assert_eq!((c.status, c.identical, c.diverged, c.missing), (Status::Fail, 1, 2, 1));
        let d = c.results[1].divergence.as_ref().unwrap();
        assert_eq!((d.index, d.base.as_deref(), d.cand.as_deref()), (2, Some("7"), Some("9")));
        assert_eq!(d.text.as_ref().unwrap().char_index, 6);
        // One side ended: the shorter side has no value at the divergence.
        let d = c.results[2].divergence.as_ref().unwrap();
        assert_eq!(
            (c.results[2].evidence.as_str(), d.index, d.base.clone(), d.cand.as_deref()),
            ("logprobs", 2, None, Some("c"))
        );
        let t = c.terminal();
        assert!(
            t.contains(
                "DIVERGED  drift      token_ids first divergence at token 2 (lengths 4 vs 4): base \"7\" vs cand \"9\""
            ),
            "{t}"
        );
        assert!(t.ends_with("FAIL: 1 identical, 2 diverged, 1 missing (need N12)\n"), "{t}");
    }

    #[test]
    fn text_only_identity_warns_and_other_prompt_sets_do_not_compare() {
        let base = record(vec![entry("a", None, None, "same")]);
        let mut cand = record(vec![entry("a", Some(vec![1]), None, "same")]);
        let c = compare(&base, &cand).unwrap();
        assert_eq!((c.status, c.results[0].evidence.as_str()), (Status::Warn, "text"));
        cand.request.insert("temperature".into(), json!(0.5));
        assert!(compare(&base, &cand).unwrap().notes.iter().any(|n| n.contains("temperature absent vs 0.5")));
        cand.max_tokens = 16;
        assert!(compare(&base, &cand).unwrap_err().contains("not comparable"));
    }

    #[test]
    fn tokens_that_miss_part_of_the_output_never_prove_the_rest() {
        // Logprob entries for the answer only (2 of 5 generated tokens): equal answers, a reasoning fork.
        let lp = |r: &str| partial("a", None, Some(vec!["4", "2"]), (r, "42"), Some(5));
        let c = compare(&record(vec![lp("so it is")]), &record(vec![lp("so it was")])).unwrap();
        let r = &c.results[0];
        assert_eq!((c.status, r.result.as_str(), r.evidence.as_str()), (Status::Fail, "diverged", "logprobs+text"));
        let d = r.divergence.as_ref().unwrap();
        assert_eq!((d.index, d.base.as_deref(), d.cand.as_deref()), (6, Some("i"), Some("w")));
        // Identical on both: still not a PASS, since the reasoning was compared on text only.
        let c = compare(&record(vec![lp("so it is")]), &record(vec![lp("so it is")])).unwrap();
        assert_eq!((c.status, c.results[0].evidence.as_str()), (Status::Warn, "logprobs+text"));
        assert!(c.notes.iter().any(|n| n.contains("does not cover the output")), "{:?}", c.notes);
        // Token IDs with no completion_tokens to check them against cannot place a fork: the text decides, and an
        // identical text is still not a PASS.
        let ids = |last: u64, text: &str| partial("a", Some(vec![1, 2, last]), None, ("", text), None);
        let c = compare(&record(vec![ids(3, "x")]), &record(vec![ids(4, "x")])).unwrap();
        assert_eq!(
            (c.status, c.results[0].result.as_str(), c.results[0].evidence.as_str()),
            (Status::Warn, "identical", "token_ids+text")
        );
        let c = compare(&record(vec![ids(3, "x")]), &record(vec![ids(3, "y")])).unwrap();
        let (r, d) = (&c.results[0], c.results[0].divergence.as_ref().unwrap());
        assert_eq!((r.evidence.as_str(), d.index, d.cand.as_deref()), ("token_ids+text", 1, Some("y")));
    }

    #[test]
    fn compare_tracks_reasoning_length_inflation_and_hesitation_markers() {
        let base_r = "Step one computes 14:05 to 17:50 which is 3 hours and 45 minutes.";
        let cand_r = "Step one computes 14:05 to 17:50. Wait, let me recheck. But actually 14 to 17 is 3 hours. \
                      Wait, alternatively check minutes: 50 minus 5 is 45. Hmm, however let me recheck again.";
        let base = record(vec![partial("reason", None, None, (base_r, "3h45m"), None)]);
        let cand = record(vec![partial("reason", None, None, (cand_r, "3h45m"), None)]);
        let c = compare(&base, &cand).unwrap();
        let rd = c.reasoning_drift.as_ref().expect("reasoning drift populated");
        assert_eq!(rd.prompts, 1);
        assert!(rd.length_ratio.unwrap() > 2.0, "{rd:?}");
        assert!(rd.cand_hesitations >= 5 && rd.base_hesitations == 0, "{rd:?}");
        assert!(c.notes.iter().any(|n| n.contains("2606.00206")), "{:?}", c.notes);
        assert!(c.terminal().contains("reasoning: 1 prompt(s)"), "{}", c.terminal());
    }
}
