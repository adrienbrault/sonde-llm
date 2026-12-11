//! Greedy determinism (N12): one fixed greedy request sent twice must give the same output, and the recipe's
//! recorded output when a reference digest is set. Output token IDs are the evidence when the server returns them;
//! text equality is weaker (two token sequences can detokenize alike), so a text-only result is WARN at best. Each
//! digest names its evidence; a reference of other evidence is not comparable (WARN, never FAIL). A profile that
//! declares `bench.determinism_advisory` (an engine whose kernels are not batch-invariant) gets WARN for a difference.

use std::sync::{Arc, Mutex};

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::receipt::Determinism;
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
    let reference = ctx.profile.bench.reference_digest.clone();
    let det = Determinism {
        repeat_identical: da == db,
        matches_reference: reference.as_ref().filter(|r| evidence_of(r) == Some(evidence)).map(|r| *r == da),
        digest: da,
        evidence: evidence.into(),
        reference,
        advisory: ctx.profile.bench.determinism_advisory.clone(),
    };
    let mut failed = Vec::new();
    if !det.repeat_identical {
        failed.push(format!("two identical greedy requests differ ({db} after {})", det.digest));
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
}
