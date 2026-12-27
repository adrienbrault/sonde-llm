//! Greedy determinism (N12): one fixed greedy request sent twice must give the same output, and the recipe's
//! recorded output when a reference digest is set. Output token IDs are the evidence when the server returns them;
//! text equality is weaker (two token sequences can detokenize alike), so a text-only result is WARN at best. Each
//! digest names its evidence; a reference of other evidence is not comparable (WARN, never FAIL). A profile that
//! declares `bench.determinism_advisory` (an engine whose kernels are not batch-invariant) gets WARN for a difference.

use std::sync::{Arc, Mutex};

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::receipt::{Determinism, DeterminismDivergence};
use super::{bench_request, patient};
use crate::check::{Ctx, Probe, run_probe};
use crate::http::{ApiError, Completion};
use crate::schema::{Finding, Findings, Status};

const ID: &str = "determinism";
const NEED: &str = "N12";
const FIX: &str = "Greedy output changed between identical requests or against the recorded reference: look for \
                   batch-variant kernels, a changed checkpoint or quantization, or a sampler that ignores \
                   temperature 0. Record a new bench.reference_digest only after the change is understood.";
pub(crate) const PROMPT: &str = "List the first twelve prime numbers, then explain in three sentences how the sieve \
                                 of Eratosthenes finds them.";
pub(crate) const MAX_TOKENS: u64 = 256;

/// `token_ids:sha256:…` over the IDs as decimal text joined by commas, so the digest does not depend on integer width.
pub fn digest_ids(ids: &[u64]) -> String {
    let text = ids.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
    format!("token_ids:sha256:{}", hex::encode(Sha256::digest(text.as_bytes())))
}

/// `text:sha256:…` over reasoning and answer, NUL-separated so text moving between the two still changes the digest.
pub fn digest_text(c: &Completion) -> String {
    digest_text_parts(&c.message.reasoning, &c.message.content)
}

/// [`digest_text`] of a reasoning and an answer.
pub fn digest_text_parts(reasoning: &str, content: &str) -> String {
    let text = format!("{reasoning}\0{content}");
    format!("text:sha256:{}", hex::encode(Sha256::digest(text.as_bytes())))
}

/// The evidence a digest names (`token_ids` or `text`); None for a digest that names none. Digests of different
/// evidence never compare: the same output hashes differently as IDs and as text.
pub fn evidence_of(digest: &str) -> Option<&str> {
    let (kind, rest) = digest.split_once(':')?;
    (matches!(kind, "token_ids" | "text") && rest.starts_with("sha256:")).then_some(kind)
}

/// Exactly one `bench/determinism` row, plus the receipt's determinism block when both requests completed.
pub async fn run(ctx: &Ctx) -> (Option<Determinism>, Vec<Finding>) {
    let slot = Arc::new(Mutex::new(None));
    let mut f = Findings::new("bench");
    let (c, s) = (ctx.clone(), slot.clone());
    run_probe(&mut f, &ctx.client, ID, NEED, FIX, Box::pin(async move { measure(&c, &s).await })).await;
    let det = slot.lock().ok().and_then(|mut s| s.take());
    (det, f.items)
}

pub(crate) fn greedy_request(ctx: &Ctx) -> Map<String, Value> {
    let mut r = bench_request(ctx, MAX_TOKENS);
    r.insert("stream".into(), json!(false));
    r.insert("temperature".into(), json!(0));
    // Strip sampling controls that bench.request may carry for sampled qualify runs.
    for k in ["top_p", "top_k", "min_p"] {
        r.remove(k);
    }
    r
}

/// The greedy request with `return_token_ids`, resent without it when the server refuses the field.
async fn greedy(ctx: &Ctx) -> Result<Completion, ApiError> {
    let messages = json!([{"role": "user", "content": PROMPT}]);
    let mut with_ids = greedy_request(ctx);
    with_ids.insert("return_token_ids".into(), json!(true));
    match ctx.client.chat_opts(messages.clone(), with_ids, patient(ctx)).await {
        Err(e) if matches!(e.status(), Some(400 | 422)) => {
            ctx.client.chat_opts(messages, greedy_request(ctx), patient(ctx)).await
        }
        other => other,
    }
}

fn ids(c: &Completion) -> Option<&[u64]> {
    c.token_ids.as_deref().filter(|t| !t.is_empty())
}

/// Evaluates two already-completed identical greedy requests (e.g. reused from `ceiling@c1`) as the `bench/determinism`
/// N12 finding and receipt block, avoiding two extra standalone requests when `bench.reference_digest` is unset.
pub(crate) fn from_pair(ctx: &Ctx, a: &Completion, b: &Completion) -> (Option<Determinism>, Vec<Finding>) {
    let (det, probe) = evaluate_pair(ctx, a, b);
    let mut f = Findings::new("bench");
    f.add(ID, NEED, probe.status, probe.detail).fix(FIX).metrics(probe.metrics);
    (det, f.items)
}

async fn measure(ctx: &Ctx, slot: &Mutex<Option<Determinism>>) -> Result<Probe, ApiError> {
    let a = greedy(ctx).await?;
    let b = greedy(ctx).await?;
    let (det, probe) = evaluate_pair(ctx, &a, &b);
    if let (Some(det), Ok(mut s)) = (det, slot.lock()) {
        *s = Some(det);
    }
    Ok(probe)
}

fn evaluate_pair(ctx: &Ctx, a: &Completion, b: &Completion) -> (Option<Determinism>, Probe) {
    let runs = json!([a.metrics(), b.metrics()]);
    if let Some(r) = [a, b].into_iter().find(|r| !r.terminal_ok()) {
        return (
            None,
            Probe::new(
                Status::Fail,
                format!("greedy request ended without a terminal finish ({:?})", r.finish),
                json!({"runs": runs}),
            ),
        );
    }
    let (da, db, evidence) = match (ids(a), ids(b)) {
        (Some(x), Some(y)) => (digest_ids(x), digest_ids(y), "token_ids"),
        _ => (digest_text(a), digest_text(b), "text"),
    };
    let divergence = (da != db).then(|| compute_divergence(a, b, evidence));
    let reference = ctx.profile.bench.reference_digest.clone();
    let det = Determinism {
        repeat_identical: da == db,
        matches_reference: reference.as_ref().filter(|r| evidence_of(r) == Some(evidence)).map(|r| *r == da),
        digest: da,
        evidence: evidence.into(),
        reference,
        advisory: ctx.profile.bench.determinism_advisory.clone(),
        divergence,
    };
    let mut failed = Vec::new();
    if !det.repeat_identical {
        let diag = det.divergence.as_ref().map_or_else(String::new, |d| {
            format!(
                "; first diff at {} {}/{} (similarity {:.1}%, {})",
                d.unit,
                d.first_diff_index,
                d.len_a.max(d.len_b),
                d.similarity_pct,
                d.classification
            )
        });
        failed.push(format!("two identical greedy requests differ ({db} after {}){diag}", det.digest));
    }
    if det.matches_reference == Some(false) {
        failed.push(format!("{} differs from the reference {}", det.digest, det.reference.as_deref().unwrap_or("")));
    }
    let metrics = json!({"determinism": det, "runs": runs});
    if !failed.is_empty() {
        let (status, why) = match &det.advisory {
            Some(r) => (Status::Warn, format!("; advisory by the profile (bench.determinism_advisory: {r})")),
            None => (Status::Fail, String::new()),
        };
        return (Some(det), Probe::new(status, format!("{} (evidence: {evidence}){why}", failed.join("; ")), metrics));
    }
    // A reference of other evidence is not a failure, but the declared comparison did not happen: WARN at best.
    let (against, compared) = match (&det.reference, det.matches_reference) {
        (Some(_), Some(_)) => (", matching the reference".to_string(), true),
        (Some(r), None) => {
            let kind = evidence_of(r).unwrap_or("unnamed");
            (format!("; the reference {r} names {kind} evidence, not {evidence}, so it is not comparable"), false)
        }
        (None, _) => (String::new(), true),
    };
    if evidence == "text" {
        let probe = Probe::new(
            Status::Warn,
            format!(
                "two greedy runs gave identical text ({}){against}; no output token IDs returned, so token-level \
                 identity is unproven",
                det.digest
            ),
            metrics,
        );
        return (Some(det), probe);
    }
    let status = if compared { Status::Pass } else { Status::Warn };
    let probe = Probe::new(
        status,
        format!("two greedy runs gave identical output token IDs ({}){against}", det.digest),
        metrics,
    );
    (Some(det), probe)
}

/// Quantify where and how strongly two greedy completions diverged so late tie-flips are distinguished from early
/// state corruption.
pub fn compute_divergence(a: &Completion, b: &Completion, evidence: &str) -> DeterminismDivergence {
    let text_a = combined_text(a);
    let text_b = combined_text(b);
    let (first_diff_index, unit, len_a, len_b, edit_dist, snippet_a, snippet_b) = if evidence == "token_ids"
        && let (Some(xa), Some(xb)) = (ids(a), ids(b))
    {
        let first = first_diff(xa, xb);
        let dist = bounded_levenshtein(xa, xb, 512);
        let (sa, sb) = if text_a != text_b {
            text_snippets(&text_a, &text_b)
        } else {
            (token_snippet(xa, first), token_snippet(xb, first))
        };
        (first, "token".to_string(), xa.len(), xb.len(), dist, sa, sb)
    } else {
        let wa: Vec<&str> = text_a.split_whitespace().collect();
        let wb: Vec<&str> = text_b.split_whitespace().collect();
        let (sa, sb) = text_snippets(&text_a, &text_b);
        if wa.len() >= 4 && wb.len() >= 4 && wa != wb {
            let first = first_diff(&wa, &wb);
            let dist = bounded_levenshtein(&wa, &wb, 512);
            (first, "word".to_string(), wa.len(), wb.len(), dist, sa, sb)
        } else {
            let ca: Vec<char> = text_a.chars().collect();
            let cb: Vec<char> = text_b.chars().collect();
            let first = first_diff(&ca, &cb);
            let dist = bounded_levenshtein(&ca, &cb, 512);
            (first, "char".to_string(), ca.len(), cb.len(), dist, sa, sb)
        }
    };
    let denom = len_a.max(len_b).max(1) as f64;
    let raw_ned = (edit_dist as f64 / denom).clamp(0.0, 1.0);
    let normalized_edit_distance = (raw_ned * 10_000.0).round() / 10_000.0;
    let similarity_pct = ((1.0 - raw_ned) * 10_000.0).round() / 100.0;
    let late = (first_diff_index >= 8 && similarity_pct >= 50.0) || first_diff_index >= 16 || similarity_pct >= 85.0;
    let classification = if late { "late_tie_flip" } else { "early_divergence" }.to_string();
    DeterminismDivergence {
        first_diff_index,
        unit,
        len_a,
        len_b,
        normalized_edit_distance,
        similarity_pct,
        classification,
        snippet_a,
        snippet_b,
    }
}

fn combined_text(c: &Completion) -> String {
    if c.message.reasoning.is_empty() {
        c.message.content.clone()
    } else if c.message.content.is_empty() {
        c.message.reasoning.clone()
    } else {
        format!("{}\n{}", c.message.reasoning, c.message.content)
    }
}

fn first_diff<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    a.iter().zip(b.iter()).position(|(x, y)| x != y).unwrap_or_else(|| a.len().min(b.len()))
}

/// Levenshtein edit distance after stripping identical prefix and suffix; caps the DP matrix at `cap` items per side
/// so pathological completions stay O(1) fast.
fn bounded_levenshtein<T: PartialEq>(a: &[T], b: &[T], cap: usize) -> usize {
    let prefix = first_diff(a, b);
    let mut a = &a[prefix..];
    let mut b = &b[prefix..];
    let suffix = a.iter().rev().zip(b.iter().rev()).take_while(|(x, y)| x == y).count();
    a = &a[..a.len() - suffix];
    b = &b[..b.len() - suffix];
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let overflow = a.len().saturating_sub(cap).max(b.len().saturating_sub(cap));
    let a = &a[..a.len().min(cap)];
    let b = &b[..b.len().min(cap)];
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, x) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let cost = usize::from(x != y);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()] + overflow
}

fn text_snippets(a: &str, b: &str) -> (Option<String>, Option<String>) {
    let ca: Vec<char> = a.chars().collect();
    let cb: Vec<char> = b.chars().collect();
    let diff = first_diff(&ca, &cb);
    let extract = |cs: &[char]| -> Option<String> {
        if cs.is_empty() {
            return None;
        }
        let start = diff.saturating_sub(16);
        let end = (diff + 48).min(cs.len());
        let mut s = String::new();
        if start > 0 {
            s.push('…');
        }
        s.extend(&cs[start..end]);
        if end < cs.len() {
            s.push('…');
        }
        Some(s.replace('\n', " "))
    };
    (extract(&ca), extract(&cb))
}

fn token_snippet(ids: &[u64], diff: usize) -> Option<String> {
    if ids.is_empty() {
        return None;
    }
    let start = diff.saturating_sub(2);
    let end = (diff + 6).min(ids.len());
    let joined = ids[start..end].iter().map(u64::to_string).collect::<Vec<_>>().join(",");
    Some(format!("[{joined}]"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digests_are_stable_and_separate_reasoning_from_answer() {
        assert_eq!(digest_ids(&[1, 2, 3]), digest_ids(&[1, 2, 3]));
        assert_ne!(digest_ids(&[1, 23]), digest_ids(&[12, 3]));
        assert!(digest_ids(&[]).starts_with("token_ids:sha256:"));
        assert_eq!(evidence_of(&digest_ids(&[1])), Some("token_ids"));
        assert_eq!(evidence_of(&digest_text(&Completion::default())), Some("text"));
        assert_eq!(evidence_of(&format!("sha256:{}", "0".repeat(64))), None);
        let mut a = Completion::default();
        a.message.reasoning = "ab".into();
        let mut b = Completion::default();
        b.message.reasoning = "a".into();
        b.message.content = "b".into();
        assert_ne!(digest_text(&a), digest_text(&b));
    }

    #[test]
    fn divergence_distinguishes_late_tie_flip_from_early_divergence() {
        let mut a = Completion::default();
        let mut b = Completion::default();
        // Late single-token flip at position 24 of 30 -> late_tie_flip with high similarity.
        let mut ids_a: Vec<u64> = (100..130).collect();
        let mut ids_b = ids_a.clone();
        ids_b[24] = 999;
        a.token_ids = Some(ids_a.clone());
        b.token_ids = Some(ids_b);
        let late = compute_divergence(&a, &b, "token_ids");
        assert_eq!(
            (late.first_diff_index, late.unit.as_str(), late.classification.as_str()),
            (24, "token", "late_tie_flip")
        );
        assert!(late.similarity_pct > 95.0 && late.normalized_edit_distance < 0.05, "{late:?}");
        assert!(late.snippet_a.is_some() && late.snippet_b.is_some());

        // Early total divergence at token 1 -> early_divergence with low similarity.
        ids_a = (1..25).collect();
        let ids_c: Vec<u64> = std::iter::once(1).chain(500..523).collect();
        a.token_ids = Some(ids_a);
        b.token_ids = Some(ids_c);
        let early = compute_divergence(&a, &b, "token_ids");
        assert_eq!((early.first_diff_index, early.classification.as_str()), (1, "early_divergence"));
        assert!(early.similarity_pct < 15.0, "{early:?}");

        // Text-only mode compares words and captures snippets around the fork.
        let mut ta = Completion::default();
        let mut tb = Completion::default();
        ta.message.content = "The first twelve prime numbers are 2 3 5 7 11 13 17 19 23 29 31 37 and done.".into();
        tb.message.content = "The first twelve prime numbers are 2 3 5 7 11 13 17 19 23 29 31 37 plus more.".into();
        let td = compute_divergence(&ta, &tb, "text");
        assert_eq!((td.unit.as_str(), td.classification.as_str()), ("word", "late_tie_flip"));
        assert!(td.first_diff_index >= 16, "{td:?}");
        assert!(td.snippet_a.as_deref().unwrap().contains("and done."));
        assert!(td.snippet_b.as_deref().unwrap().contains("plus more."));
    }
}
