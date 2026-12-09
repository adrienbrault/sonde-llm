//! N24: a cached prefix survives a server restart the operator performs. `check --tier-seed` caches nonce-unique
//! prefixes, proves each is a hit on a resend, and records their evidence and the server's boot time; `check
//! --tier-verify` resends each once after the restart. The restart is proven from the metrics' process start time,
//! never declared.

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::quality::user;
use super::{Ctx, Probe, run_probe};
use crate::cliff::telemetry;
use crate::http::ApiError;
use crate::schema::{Finding, Findings, Status};
use crate::workload::nonce;

pub const SCHEMA: &str = "sonde-llm/tier-seed/v1";
/// The row both runs emit.
pub const ID: &str = "tier-persist";
/// How many prefixes a seed caches and a verify resends.
pub const PREFIXES: usize = 4;
const NEED: &str = "N24";
/// A prefix counts as kept when it reads this fraction of its prompt back from the cache.
const HIT: f64 = 0.9;
const FIX: &str = "Keep the KV tier's persistent store mounted and sized for the prefixes the recipe reuses; a prefix \
                    read back after a restart must be the one the seed cached.";

/// The private seed file: the prompts are kept because a verify run must resend them, and each carries the digest the
/// verify checks before using it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Seed {
    pub schema: String,
    pub created_utc: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_started_unix_s: Option<f64>,
    pub prefixes: Vec<SeedPrefix>,
    /// `sha256:<hex>` over the seed's canonical JSON with this field removed: every verdict-bearing field, including
    /// the start time, prompt sizes and cold TTFTs, is authenticated.
    #[serde(default)]
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedPrefix {
    pub digest: String,
    pub messages: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cold_ttft_s: Option<f64>,
}

impl Seed {
    /// Read and verify a seed file: the schema, a non-empty prefix list, and every prompt's digest.
    pub fn read(path: &Path) -> Result<Seed, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("cannot read {} ({})", path.display(), e.kind()))?;
        let seed: Seed =
            serde_json::from_str(&text).map_err(|e| format!("{} is not a {SCHEMA} file: {e}", path.display()))?;
        if seed.schema != SCHEMA {
            return Err(format!("{} is not a {SCHEMA} file (schema {:?})", path.display(), seed.schema));
        }
        if seed.prefixes.is_empty() {
            return Err(format!("{} lists no prefixes", path.display()));
        }
        for (i, p) in seed.prefixes.iter().enumerate() {
            if p.messages.is_empty() {
                return Err(format!("{}: prefix {} has no messages", path.display(), i));
            }
            if digest(&p.messages) != p.digest {
                return Err(format!("{}: prefix {} does not match its digest", path.display(), i));
            }
        }
        if seed.sha256.is_empty() {
            return Err(format!("{} carries no sha256: rewrite it with --tier-seed", path.display()));
        }
        if payload_digest(&seed) != seed.sha256 {
            return Err(format!(
                "{} does not match its sha256: a field was edited after the seed was written",
                path.display()
            ));
        }
        Ok(seed)
    }
}

/// `sha256:<hex>` over the seed's canonical JSON with its own `sha256` field removed, so every field that decides a
/// verdict is authenticated, not only the messages.
fn payload_digest(seed: &Seed) -> String {
    let mut value = serde_json::to_value(seed).unwrap_or(Value::Null);
    if let Some(object) = value.as_object_mut() {
        object.remove("sha256");
    }
    let canonical = serde_json::to_string(&value).unwrap_or_default();
    format!("sha256:{}", hex::encode(Sha256::digest(canonical.as_bytes())))
}

/// `sha256:<hex>` over each message's role and content, NUL-separated so boundaries count.
fn digest(messages: &[Value]) -> String {
    let mut h = Sha256::new();
    for m in messages {
        h.update(m.get("role").and_then(Value::as_str).unwrap_or("").as_bytes());
        h.update([0]);
        h.update(serde_json::to_string(m.get("content").unwrap_or(&Value::Null)).unwrap_or_default().as_bytes());
        h.update([0]);
    }
    format!("sha256:{}", hex::encode(h.finalize()))
}

/// The pair's request fields plus a one-token, streamed send.
fn request(ctx: &Ctx) -> Map<String, Value> {
    let mut kw = ctx.profile.cache_request.clone();
    kw.insert("stream".into(), json!(true));
    kw.insert("max_tokens".into(), json!(1));
    kw
}

/// The serving process's start time, when its metrics export one.
async fn started(ctx: &Ctx) -> Option<f64> {
    telemetry::scrape(ctx).await.ok().and_then(|s| telemetry::process_start(&s))
}

fn show(v: Option<u64>) -> String {
    v.map_or_else(|| "?".into(), |v| v.to_string())
}

/// N24: write the seed. Each prefix is sent cold for its prefill baseline, then once more to prove the cache hit.
pub async fn run_seed(ctx: &Ctx, path: &Path) -> Vec<Finding> {
    let c = ctx.clone();
    let path = path.to_path_buf();
    let fut = Box::pin(async move {
        let n = nonce();
        let kw = request(&c);
        let mut prefixes = Vec::new();
        let mut misses = Vec::new();
        let (mut proven, mut reported) = (0usize, false);
        for i in 0..PREFIXES {
            let doc: Vec<String> = (0..c.profile.cache_records)
                .map(|k| {
                    format!("Tier record {k}, prefix {n}-{i}: sensor {} read {}.", k % 17, (k as u64 * 7919) % 1000)
                })
                .collect();
            let messages = user(&format!("{}\nCopy record 7 exactly as written, and nothing else.", doc.join("\n")));
            let sent = messages.as_array().cloned().unwrap_or_default();
            let cold = c.client.chat(Value::Array(sent.clone()), kw.clone()).await?;
            let resend = c.client.chat(Value::Array(sent.clone()), kw.clone()).await?;
            let prompt = cold.prompt_tokens();
            let cached = resend.cached_tokens();
            reported |= cached.is_some();
            let hit = matches!((cached, prompt), (Some(cached), Some(prompt)) if cached as f64 >= HIT * prompt as f64);
            if hit {
                proven += 1;
            } else {
                misses.push(format!("#{i} cached {} of {} prompt tokens", show(cached), show(prompt)));
            }
            prefixes.push(SeedPrefix {
                digest: digest(&sent),
                messages: sent,
                prompt_tokens: prompt,
                cold_ttft_s: cold.ttft_s,
            });
        }
        let start = started(&c).await;
        let mut seed = Seed {
            schema: SCHEMA.into(),
            created_utc: chrono::Utc::now().to_rfc3339(),
            model: c.client.model.clone(),
            server_started_unix_s: start,
            prefixes,
            sha256: String::new(),
        };
        seed.sha256 = payload_digest(&seed);
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)
                .map_err(|e| ApiError::Config(format!("cannot create {} ({})", dir.display(), e.kind())))?;
        }
        let text = serde_json::to_string_pretty(&seed)
            .map_err(|e| ApiError::Config(format!("cannot serialize the tier seed ({e})")))?;
        std::fs::write(&path, text + "\n")
            .map_err(|e| ApiError::Config(format!("cannot write {} ({})", path.display(), e.kind())))?;
        let status = if proven == PREFIXES {
            Status::Pass
        } else if !reported {
            c.absent()
        } else {
            c.soft()
        };
        let why = if misses.is_empty() { String::new() } else { format!("; unproven: {}", misses.join("; ")) };
        let detail = format!(
            "{proven}/{PREFIXES} prefixes read at least 0.9x their prompt on a resend{why}; wrote {} prefixes, \
             digests, prompt sizes, cold TTFTs and the start time ({})",
            seed.prefixes.len(),
            start.map_or_else(|| "not reported".into(), |s| format!("{s:.3}")),
        );
        let metrics = json!({
            "proven": proven, "server_started_unix_s": start,
            "prefixes": seed.prefixes.iter().map(|p| json!({
                "digest": p.digest, "prompt_tokens": p.prompt_tokens, "cold_ttft_s": p.cold_ttft_s,
            })).collect::<Vec<_>>(),
        });
        Ok(Probe::new(status, detail, metrics))
    });
    let mut f = Findings::new("live");
    run_probe(&mut f, &ctx.client, ID, NEED, FIX, fut).await;
    f.items
}

/// N24: resend every seeded prefix once after the restart, for one token, and hold the cache reads and the restart
/// evidence to the row.
pub async fn run_verify(ctx: &Ctx, seed: &Seed) -> Vec<Finding> {
    let c = ctx.clone();
    let seed = seed.clone();
    let fut = Box::pin(async move {
        if seed.model != c.client.model {
            return Ok(Probe::new(
                Status::Fail,
                format!(
                    "the seed was written for model {} and this server serves {}: not comparable",
                    seed.model, c.client.model
                ),
                json!({"seed_model": seed.model, "served_model": c.client.model}),
            ));
        }
        let kw = request(&c);
        let now = started(&c).await;
        let (shown, why) = match (seed.server_started_unix_s, now) {
            (Some(a), Some(b)) if a != b => {
                (true, format!("restart shown: the server start time moved from {a:.3} to {b:.3}"))
            }
            (Some(a), Some(b)) => {
                (false, format!("restart not shown: the start time is unchanged ({a:.3} and {b:.3})"))
            }
            (None, Some(_)) => (false, "restart not shown: the seed carries no server start time".into()),
            (Some(_), None) => (false, "restart not shown: this run reports no process_start_time_seconds".into()),
            (None, None) => (false, "restart not shown: neither run reports a server start time".into()),
        };
        let mut rows = Vec::new();
        let mut lost = Vec::new();
        let (mut hits, mut unreported) = (0usize, 0usize);
        for (i, p) in seed.prefixes.iter().enumerate() {
            let r = c.client.chat(Value::Array(p.messages.clone()), kw.clone()).await?;
            let cached = r.cached_tokens();
            let prompt = r.prompt_tokens().or(p.prompt_tokens);
            let cached_ratio = match (cached, prompt) {
                (Some(cached), Some(prompt)) if prompt > 0 => Some(cached as f64 / prompt as f64),
                _ => None,
            };
            let hit = cached_ratio.is_some_and(|r| r >= HIT);
            if cached.is_none() {
                unreported += 1;
            } else if hit {
                hits += 1;
            } else {
                lost.push(format!("#{i} read {} of {} prompt tokens", show(cached), show(prompt)));
            }
            // An unproven hit is never a TTFT ratio: it is reported only once the prefix read back.
            let ttft_ratio = if hit {
                match (r.ttft_s, p.cold_ttft_s) {
                    (Some(a), Some(b)) if b > 0.0 => Some(a / b),
                    _ => None,
                }
            } else {
                None
            };
            rows.push(json!({
                "digest": p.digest, "prompt_tokens": prompt, "cached_tokens": cached, "cached_ratio": cached_ratio,
                "hit": hit, "ttft_s": r.ttft_s, "seed_cold_ttft_s": p.cold_ttft_s, "ttft_ratio": ttft_ratio,
            }));
        }
        let n = seed.prefixes.len();
        let ttfts: Vec<String> =
            rows.iter().map(|r| r["ttft_ratio"].as_f64().map_or_else(|| "?".into(), |r| format!("{r:.3} x"))).collect();
        let short = if lost.is_empty() { String::new() } else { format!("; short: {}", lost.join("; ")) };
        let output = format!(
            "{hits}/{n} prefixes read at least 0.9x their prompt on their first send after the restart{short}; \
             first-send TTFT against the seed's cold prefill: {}",
            ttfts.join(", "),
        );
        let metrics = json!({
            "prefixes": rows, "hits": hits, "unreported": unreported, "restart_shown": shown,
            "server_started_unix_s": {"seed": seed.server_started_unix_s, "verify": now},
        });
        let probe = if !shown {
            Probe::new(Status::Warn, format!("{why}; {output}"), metrics)
        } else if unreported > 0 {
            let status = if c.auto {
                Status::Skip
            } else if c.profile.kv_tier.persist {
                Status::Fail
            } else {
                Status::Warn
            };
            Probe::new(
                status,
                format!(
                    "{why}; {unreported} of {n} prefixes report no cached_tokens: persistence unverifiable; {output}"
                ),
                metrics,
            )
        } else if hits < n {
            let status = if c.profile.kv_tier.persist { Status::Fail } else { Status::Warn };
            Probe::new(status, format!("{why}; the tier did not keep every prefix; {output}"), metrics)
        } else {
            Probe::new(Status::Pass, format!("{why}; {output}"), metrics)
        };
        Ok(probe)
    });
    let mut f = Findings::new("live");
    run_probe(&mut f, &ctx.client, ID, NEED, FIX, fut).await;
    f.items
}
