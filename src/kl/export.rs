//! `kl export`: a reference record and its corpus as one versioned bundle, so a scorer outside sonde-llm can
//! teacher-force a candidate on the same token IDs and compare it with the reference without reading this source.
//! Each item carries the prompt as given, its hash, the full token sequence to send, where the scored positions start,
//! and the reference's positions (token, logprob, top-k) there. `bundle_sha256` covers all of it; [`Bundle::verify`]
//! recomputes every hash.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[cfg(test)]
use super::corpus::CORPUS;
use super::corpus::{CorpusPreset, frozen_sha256, preset_for_sha256, preset_items, preset_sha256};
use super::sampled::{SAMPLED_CORPUS_SCHEMA, SampledCorpus, canonical_json, prompt_sha256, sha256_hex};
use super::{Position, Record, SCHEMA, io, same_tier};
use crate::schema::ToolInfo;
use crate::session::Tier;

pub const EXPORT_SCHEMA: &str = "sonde-llm/kl-export/v1";
/// Corpus-only export (no reference positions) so an offline scorer (e.g. PyTorch / layer-stream) can score a
/// sampled corpus and emit a `sonde-llm/kl/v1` record directly.
pub const CORPUS_EXPORT_SCHEMA: &str = "sonde-llm/kl-corpus-export/v1";
/// `corpus_hash` values: the rule that recomputes `corpus_sha256` from the items.
pub const HASH_FROZEN: &str = "frozen";
pub const HASH_SAMPLED_V1: &str = "sampled/v1";
pub const HASH_SAMPLED_V2: &str = "sampled/v2";

/// The record the positions come from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reference {
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_digest: Option<String>,
    /// How the reference was scored: `prompt_logprobs` or `echo`.
    pub method: String,
    pub top_logprobs: u32,
    pub created_utc: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportItem {
    pub id: String,
    /// The category `kl compare` groups the item under.
    pub category: String,
    /// The corpus's own category where it differs (a built-in `--thinking` item is reported as `<category>-think`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus_category: Option<String>,
    /// `{"text": ...}` for the frozen corpus (scored raw, no chat template); `{"messages", "tools"?, "extra_body"?}`
    /// for a sampled one.
    pub prompt: Value,
    /// sha256 of `prompt`'s canonical JSON (keys sorted, compact).
    pub prompt_sha256: String,
    /// The whole sequence to send as the completions prompt.
    pub token_ids: Vec<u64>,
    /// Index in `token_ids` of the first listed position; positions cover `token_ids[scored_from..]`.
    pub scored_from: usize,
    pub positions: Vec<Position>,
}

impl ExportItem {
    fn corpus_category(&self) -> &str {
        self.corpus_category.as_deref().unwrap_or(&self.category)
    }
}

/// `kl export` output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bundle {
    pub schema: String,
    pub tool: ToolInfo,
    pub created_utc: String,
    pub corpus_sha256: String,
    /// [`HASH_FROZEN`], [`HASH_SAMPLED_V1`] or [`HASH_SAMPLED_V2`].
    pub corpus_hash: String,
    /// sha256 of the bundle's canonical JSON without this field: the token IDs to send, the reference positions and
    /// metadata, which the corpus hash alone does not pin.
    pub bundle_sha256: String,
    pub reference: Reference,
    pub items: Vec<ExportItem>,
    /// The reference's text tier; absent: public. `bundle_sha256` covers it, so a raw bundle cannot pass for public.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_tier: Option<Tier>,
}

/// Bundles reference `r` with its corpus: the built-in frozen corpus when `corpus` is absent, else that sampled one.
/// Refused when the record is of another corpus or tier, misses an item, tokenized differently, or names no token IDs
/// (an `echo` record of the frozen corpus).
pub fn export(r: &Record, corpus: Option<&SampledCorpus>) -> Result<Bundle, String> {
    if !io::RECORD_SCHEMAS.contains(&r.schema.as_str()) {
        return Err(format!("the reference is not a {SCHEMA} record (schema {:?})", r.schema));
    }
    let text_tier = same_tier(r.text_tier, corpus.and_then(|c| c.text_tier), "the reference and its corpus")?;
    let preset = match corpus {
        None => preset_for_sha256(&r.corpus_sha256),
        Some(_) => None,
    };
    let expected = match corpus {
        Some(c) => c.corpus_sha256.clone(),
        None => preset.map_or_else(|| preset_sha256(CorpusPreset::Standard), preset_sha256),
    };
    if r.corpus_sha256 != expected {
        let what = if corpus.is_some() { "the --corpus file" } else { "a built-in corpus (pass its --corpus)" };
        if crate::session::is_raw(text_tier) {
            return Err(format!("the reference scored another corpus than {what}"));
        }
        return Err(format!("the reference scored corpus {}, not {what} {expected}", r.corpus_sha256));
    }
    let find = |id: &str| r.items.iter().find(|i| i.id == id).ok_or_else(|| format!("the reference has no item {id}"));
    let mut items = Vec::new();
    let corpus_hash = match corpus {
        None => {
            for &(id, category, text) in preset_items(preset.unwrap_or(CorpusPreset::Standard)) {
                let it = find(id)?;
                let token_ids = it
                    .positions
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        p.id.ok_or_else(|| {
                            format!(
                                "{id} position {i} names no token ID (a {} record): export needs a record scored \
                                 with prompt_logprobs",
                                r.method
                            )
                        })
                    })
                    .collect::<Result<Vec<u64>, String>>()?;
                let prompt = json!({"text": text});
                items.push(ExportItem {
                    id: id.into(),
                    category: it.category.clone(),
                    corpus_category: (it.category != category).then(|| category.to_string()),
                    prompt_sha256: prompt_sha256(&prompt),
                    prompt,
                    token_ids,
                    scored_from: 0,
                    positions: it.positions.clone(),
                });
            }
            HASH_FROZEN
        }
        Some(c) => {
            for ci in &c.items {
                let it = find(&ci.id)?;
                if it.positions.len() != ci.completion_token_ids.len()
                    || it.positions.iter().zip(&ci.completion_token_ids).any(|(p, id)| p.id != Some(*id))
                {
                    return Err(format!("{}: the reference's positions are not the corpus's completion tokens", ci.id));
                }
                let prompt = ci.prompt();
                let mut token_ids = ci.prompt_token_ids.clone();
                token_ids.extend(&ci.completion_token_ids);
                items.push(ExportItem {
                    id: ci.id.clone(),
                    category: it.category.clone(),
                    corpus_category: (it.category != ci.category).then(|| ci.category.clone()),
                    prompt_sha256: prompt_sha256(&prompt),
                    prompt,
                    token_ids,
                    scored_from: ci.prompt_token_ids.len(),
                    positions: it.positions.clone(),
                });
            }
            if c.schema == SAMPLED_CORPUS_SCHEMA { HASH_SAMPLED_V2 } else { HASH_SAMPLED_V1 }
        }
    };
    let mut bundle = Bundle {
        schema: EXPORT_SCHEMA.into(),
        tool: ToolInfo::default(),
        created_utc: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        corpus_sha256: r.corpus_sha256.clone(),
        corpus_hash: corpus_hash.into(),
        bundle_sha256: String::new(),
        reference: Reference {
            model: r.model.clone(),
            label: r.label.clone(),
            image_digest: r.image_digest.clone(),
            method: r.method.clone(),
            top_logprobs: r.top_logprobs,
            created_utc: r.created_utc.clone(),
        },
        items,
        text_tier,
    };
    bundle.bundle_sha256 = bundle.content_sha256();
    // What a reader of the bundle will check holds before it is written.
    bundle.verify()?;
    Ok(bundle)
}

impl Bundle {
    /// sha256 of the canonical JSON of the bundle without `bundle_sha256`.
    fn content_sha256(&self) -> String {
        let mut v = serde_json::to_value(self).expect("a bundle serializes");
        v.as_object_mut().expect("a bundle is an object").remove("bundle_sha256");
        sha256_hex(&canonical_json(&v))
    }

    /// Recomputes `bundle_sha256` first (any edit fails there), then every prompt hash and the corpus hash, and checks
    /// each listed position's token against `token_ids`.
    pub fn verify(&self) -> Result<(), String> {
        if self.schema != EXPORT_SCHEMA {
            return Err(format!("schema {:?}, expected {EXPORT_SCHEMA:?}", self.schema));
        }
        let content = self.content_sha256();
        if content != self.bundle_sha256 {
            return Err(format!("bundle_sha256 {} but the bundle hashes to {content}", self.bundle_sha256));
        }
        for it in &self.items {
            let p = prompt_sha256(&it.prompt);
            if p != it.prompt_sha256 {
                return Err(format!("{}: prompt_sha256 {} but the prompt hashes to {p}", it.id, it.prompt_sha256));
            }
            if it.scored_from + it.positions.len() != it.token_ids.len() {
                return Err(format!(
                    "{}: {} positions from token {} do not cover {} token IDs",
                    it.id,
                    it.positions.len(),
                    it.scored_from,
                    it.token_ids.len()
                ));
            }
            let scored = &it.token_ids[it.scored_from..];
            if let Some(j) = it.positions.iter().zip(scored).position(|(p, id)| p.id != Some(*id)) {
                return Err(format!("{}: position {j} names another token than token_ids, or none", it.id));
            }
        }
        let rows = |with_prompt: bool| -> Vec<Value> {
            self.items
                .iter()
                .map(|it| {
                    let (prompt, completion) = it.token_ids.split_at(it.scored_from);
                    if with_prompt {
                        json!([it.id, it.corpus_category(), it.prompt_sha256, prompt, completion])
                    } else {
                        json!([it.id, it.corpus_category(), prompt, completion])
                    }
                })
                .collect()
        };
        let hashed = match self.corpus_hash.as_str() {
            HASH_FROZEN => {
                let texts: Vec<(&str, &str, &str)> = self
                    .items
                    .iter()
                    .map(|it| {
                        let text = it.prompt.get("text").and_then(Value::as_str);
                        text.map(|t| (it.id.as_str(), it.corpus_category(), t))
                            .ok_or_else(|| format!("{}: a frozen-corpus prompt carries its `text`", it.id))
                    })
                    .collect::<Result<_, String>>()?;
                frozen_sha256(texts)
            }
            HASH_SAMPLED_V1 => sha256_hex(&serde_json::to_vec(&rows(false)).expect("JSON")),
            HASH_SAMPLED_V2 => sha256_hex(&serde_json::to_vec(&rows(true)).expect("JSON")),
            other => return Err(format!("corpus_hash {other:?} is none of frozen, sampled/v1, sampled/v2")),
        };
        let hashed = super::sampled::tiered_sha256(hashed, self.text_tier);
        if hashed != self.corpus_sha256 {
            return Err(format!("corpus_sha256 {} but the items hash to {hashed}", self.corpus_sha256));
        }
        Ok(())
    }
}

/// One item in a corpus-only export (`sonde-llm/kl-corpus-export/v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorpusExportItem {
    pub id: String,
    /// Category `kl record --corpus` and `kl compare` assign to this item (`<category>-think` when built-in thinking).
    pub category: String,
    /// The corpus's own category where it differs from `category`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus_category: Option<String>,
    /// The prompt as sent: `{"messages", "tools"?, "extra_body"?}`.
    pub prompt: Value,
    /// sha256 of `prompt`'s canonical JSON (keys sorted, compact).
    pub prompt_sha256: String,
    /// Full sequence (`prompt_token_ids ++ completion_token_ids`) to teacher-force.
    pub token_ids: Vec<u64>,
    /// Index in `token_ids` of the first completion token to score (`token_ids[scored_from..]`).
    pub scored_from: usize,
    /// Number of completion positions to emit (`token_ids.len() - scored_from`).
    pub scored_len: usize,
}

impl CorpusExportItem {
    fn corpus_category(&self) -> &str {
        self.corpus_category.as_deref().unwrap_or(&self.category)
    }
}

/// `kl export --corpus <sampled>` (without `--ref`) output: everything an offline reference scorer needs to score a
/// sampled corpus on identical token IDs and emit a `sonde-llm/kl/v1` record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorpusExport {
    pub schema: String,
    /// Target record schema the offline scorer should emit (`sonde-llm/kl/v1`).
    pub record_schema: String,
    pub tool: ToolInfo,
    pub created_utc: String,
    /// Model that sampled the corpus.
    pub model: String,
    pub corpus_sha256: String,
    /// [`HASH_SAMPLED_V1`] or [`HASH_SAMPLED_V2`].
    pub corpus_hash: String,
    /// sha256 of the export's canonical JSON without this field.
    pub bundle_sha256: String,
    pub items: Vec<CorpusExportItem>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_tier: Option<Tier>,
}

/// Exports a sampled corpus without a reference record so an offline scorer can compute reference logprobs and write
/// a `sonde-llm/kl/v1` record with matching `corpus_sha256`, item IDs, categories, and completion token IDs.
pub fn export_corpus(c: &SampledCorpus) -> Result<CorpusExport, String> {
    if c.items.is_empty() {
        return Err("sampled corpus has no items".into());
    }
    let expected = c.expected_sha256();
    if c.corpus_sha256 != expected {
        return Err(format!("sampled corpus hash mismatch: {} vs {expected}", c.corpus_sha256));
    }
    let mut items = Vec::with_capacity(c.items.len());
    for ci in &c.items {
        if ci.prompt_token_ids.is_empty() {
            return Err(format!("{}: empty prompt_token_ids", ci.id));
        }
        if ci.completion_token_ids.is_empty() {
            return Err(format!("{}: empty completion_token_ids", ci.id));
        }
        let category = if ci.thinking { format!("{}-think", ci.category) } else { ci.category.clone() };
        let prompt = ci.prompt();
        let mut token_ids = ci.prompt_token_ids.clone();
        token_ids.extend(&ci.completion_token_ids);
        items.push(CorpusExportItem {
            id: ci.id.clone(),
            corpus_category: (category != ci.category).then(|| ci.category.clone()),
            category,
            prompt_sha256: prompt_sha256(&prompt),
            prompt,
            scored_from: ci.prompt_token_ids.len(),
            scored_len: ci.completion_token_ids.len(),
            token_ids,
        });
    }
    let corpus_hash = if c.schema == SAMPLED_CORPUS_SCHEMA { HASH_SAMPLED_V2 } else { HASH_SAMPLED_V1 };
    let mut out = CorpusExport {
        schema: CORPUS_EXPORT_SCHEMA.into(),
        record_schema: SCHEMA.into(),
        tool: ToolInfo::default(),
        created_utc: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        model: c.model.clone(),
        corpus_sha256: c.corpus_sha256.clone(),
        corpus_hash: corpus_hash.into(),
        bundle_sha256: String::new(),
        items,
        text_tier: c.text_tier,
    };
    out.bundle_sha256 = out.content_sha256();
    out.verify()?;
    Ok(out)
}

impl CorpusExport {
    fn content_sha256(&self) -> String {
        let mut v = serde_json::to_value(self).expect("a corpus export serializes");
        v.as_object_mut().expect("a corpus export is an object").remove("bundle_sha256");
        sha256_hex(&canonical_json(&v))
    }

    pub fn verify(&self) -> Result<(), String> {
        if self.schema != CORPUS_EXPORT_SCHEMA {
            return Err(format!("schema {:?}, expected {CORPUS_EXPORT_SCHEMA:?}", self.schema));
        }
        let content = self.content_sha256();
        if content != self.bundle_sha256 {
            return Err(format!("bundle_sha256 {} but the export hashes to {content}", self.bundle_sha256));
        }
        for it in &self.items {
            let p = prompt_sha256(&it.prompt);
            if p != it.prompt_sha256 {
                return Err(format!("{}: prompt_sha256 {} but the prompt hashes to {p}", it.id, it.prompt_sha256));
            }
            if it.scored_from == 0 || it.scored_len == 0 || it.scored_from + it.scored_len != it.token_ids.len() {
                return Err(format!(
                    "{}: scored_from {} + scored_len {} does not match {} token IDs",
                    it.id,
                    it.scored_from,
                    it.scored_len,
                    it.token_ids.len()
                ));
            }
        }
        let rows = |with_prompt: bool| -> Vec<Value> {
            self.items
                .iter()
                .map(|it| {
                    let (prompt, completion) = it.token_ids.split_at(it.scored_from);
                    if with_prompt {
                        json!([it.id, it.corpus_category(), it.prompt_sha256, prompt, completion])
                    } else {
                        json!([it.id, it.corpus_category(), prompt, completion])
                    }
                })
                .collect()
        };
        let hashed = match self.corpus_hash.as_str() {
            HASH_SAMPLED_V1 => sha256_hex(&serde_json::to_vec(&rows(false)).expect("JSON")),
            HASH_SAMPLED_V2 => sha256_hex(&serde_json::to_vec(&rows(true)).expect("JSON")),
            other => return Err(format!("corpus_hash {other:?} is neither sampled/v1 nor sampled/v2")),
        };
        let hashed = super::sampled::tiered_sha256(hashed, self.text_tier);
        if hashed != self.corpus_sha256 {
            return Err(format!("corpus_sha256 {} but the items hash to {hashed}", self.corpus_sha256));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::sampled::{SAMPLED_CORPUS_SCHEMA_V1, SampledItem};
    use super::super::{Alt, Item, PROMPT_LOGPROBS, corpus_sha256};
    use super::*;

    fn pos(id: u64, first: bool) -> Position {
        Position {
            id: Some(id),
            text: Some(format!("t{id}")),
            logprob: (!first).then_some(-0.4),
            top: if first {
                Vec::new()
            } else {
                vec![
                    Alt { id: Some(id), text: Some(format!("t{id}")), logprob: -0.4 },
                    Alt { id: Some(id + 1), text: None, logprob: -1.6 },
                ]
            },
        }
    }

    fn record(corpus_sha256: String, items: Vec<Item>) -> Record {
        Record {
            schema: SCHEMA.into(),
            tool: ToolInfo::default(),
            created_utc: "2026-01-01T00:00:00Z".into(),
            model: "ref-model".into(),
            label: Some("reference".into()),
            image_digest: None,
            method: PROMPT_LOGPROBS.into(),
            corpus_sha256,
            top_logprobs: 2,
            items,
            producer: None,
            text_tier: None,
            unknown_fields: Vec::new(),
        }
    }

    fn sampled(schema: &str) -> SampledCorpus {
        let item = |id: &str, thinking: bool, extra: Value, completion: Vec<u64>| {
            let mut it = SampledItem {
                id: id.into(),
                category: "chat".into(),
                thinking,
                seed: Some(2000),
                depth_target: None,
                messages: Some(json!([{"role": "user", "content": "hi"}])),
                tools: Some(json!([{"type": "function", "function": {"name": "f"}}])),
                extra_body: extra.as_object().cloned(),
                prompt_sha256: None,
                prompt_token_ids: vec![11, 12, 13],
                completion_token_ids: completion,
                finish_reason: Some("stop".into()),
            };
            it.prompt_sha256 = (schema == SAMPLED_CORPUS_SCHEMA).then(|| prompt_sha256(&it.prompt()));
            it
        };
        let mut c = SampledCorpus {
            schema: schema.into(),
            created_utc: "2026-01-01T00:00:00Z".into(),
            model: "ref-model".into(),
            max_tokens: Some(8),
            corpus_sha256: String::new(),
            items: vec![
                item("chat-0", false, json!({"chat_template_kwargs": {"enable_thinking": false}}), vec![21, 22]),
                item("chat-1", true, json!({"chat_template_kwargs": {"enable_thinking": true}}), vec![31, 32, 33]),
            ],
            text_tier: None,
        };
        c.corpus_sha256 = c.expected_sha256();
        c
    }

    /// The record `kl record --corpus` writes for `c`: completion positions only, a thinking item as `-think`.
    fn sampled_record(c: &SampledCorpus) -> Record {
        let items = c
            .items
            .iter()
            .map(|it| Item {
                id: it.id.clone(),
                category: if it.thinking { format!("{}-think", it.category) } else { it.category.clone() },
                positions: it.completion_token_ids.iter().map(|&id| pos(id, false)).collect(),
            })
            .collect();
        record(c.corpus_sha256.clone(), items)
    }

    /// `b` with its bundle hash recomputed, verified: the checks behind that hash.
    fn resealed(mut b: Bundle) -> Result<(), String> {
        b.bundle_sha256 = b.content_sha256();
        b.verify()
    }

    #[test]
    fn a_sampled_export_round_trips_with_the_same_hashes_and_positions() {
        for schema in [SAMPLED_CORPUS_SCHEMA, SAMPLED_CORPUS_SCHEMA_V1] {
            let c = sampled(schema);
            let r = sampled_record(&c);
            let b = export(&r, Some(&c)).unwrap();
            let parsed: Bundle = serde_json::from_str(&serde_json::to_string_pretty(&b).unwrap()).unwrap();
            assert_eq!(parsed, b);
            parsed.verify().unwrap();
            assert_eq!(parsed.corpus_sha256, c.corpus_sha256);
            for ((it, ci), ri) in parsed.items.iter().zip(&c.items).zip(&r.items) {
                assert_eq!(it.positions, ri.positions);
                assert_eq!((&it.category, it.scored_from), (&ri.category, ci.prompt_token_ids.len()));
                assert_eq!(it.prompt_sha256, prompt_sha256(&ci.prompt()));
                assert_eq!(&it.token_ids[it.scored_from..], ci.completion_token_ids.as_slice());
            }
            // The thinking item keeps the category the corpus hashed.
            assert_eq!(parsed.items[1].corpus_category.as_deref(), Some("chat"));
            assert_eq!(parsed.items[1].category, "chat-think");
            // Any edit fails on bundle_sha256; resealed, the hashes underneath still catch it.
            let mut bad = parsed.clone();
            bad.items[0].prompt["extra_body"]["chat_template_kwargs"]["enable_thinking"] = json!(true);
            assert!(bad.verify().unwrap_err().contains("bundle_sha256"));
            assert!(resealed(bad).unwrap_err().contains("prompt_sha256"));
            let mut bad = parsed.clone();
            bad.items[0].token_ids[0] = 99;
            assert!(bad.verify().unwrap_err().contains("bundle_sha256"));
            assert!(resealed(bad).unwrap_err().contains("corpus_sha256"));
            let mut bad = parsed;
            bad.items[0].positions.pop();
            assert!(resealed(bad).unwrap_err().contains("do not cover"));
        }
        assert_eq!(
            export(&sampled_record(&sampled(SAMPLED_CORPUS_SCHEMA)), Some(&sampled(SAMPLED_CORPUS_SCHEMA)))
                .unwrap()
                .corpus_hash,
            HASH_SAMPLED_V2
        );
    }

    #[test]
    fn a_bundle_of_server_logprobs_verifies_after_a_file_round_trip() {
        // Float32 logprobs widened to doubles, as a server sends them, a third of them a confident token's tiny one:
        // some are exact decimal ties (where Rust's `{:e}` and Python's repr part), some do not survive a float parse
        // that does not round-trip.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut logprob = |i: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = (state >> 11) as f64 / (1u64 << 53) as f64;
            let lp = match i % 3 {
                0 => -u * 30.0,
                1 => -u * 1e-5,
                _ => u.max(1e-300).ln(),
            };
            f64::from(lp as f32)
        };
        let mut n = 0;
        let items: Vec<Item> = CORPUS
            .iter()
            .enumerate()
            .map(|(k, (id, category, _))| Item {
                id: (*id).into(),
                category: (*category).into(),
                positions: (0..60)
                    .map(|i| {
                        let mut p = pos(1000 * k as u64 + i, i == 0);
                        if i > 0 {
                            p.logprob = Some(logprob(n));
                            p.top[0].logprob = p.logprob.unwrap();
                            p.top[1].logprob = logprob(n + 1);
                            n += 2;
                        }
                        p
                    })
                    .collect(),
            })
            .collect();
        let mut items = items;
        // A server's text read once: the double a parse that does not round-trip gets wrong.
        items[0].positions[1].logprob = Some(serde_json::from_str("-1.1536734234596224e-07").unwrap());
        let digits = |s: &str| -> String {
            let m = s.split(['e', 'E']).next().unwrap();
            m.chars().filter(char::is_ascii_digit).collect::<String>().trim_matches('0').to_string()
        };
        let lps = items.iter().flat_map(|it| &it.positions).flat_map(|p| p.top.iter().map(|a| a.logprob));
        let ties = lps.filter(|x| digits(&format!("{x:e}")) != digits(ryu::Buffer::new().format_finite(*x))).count();
        assert!(ties >= 3, "{ties} ties");
        // The `kl record` hop, export, the bundle file, and back.
        let r: Record = serde_json::from_str(&serde_json::to_string(&record(corpus_sha256(), items)).unwrap()).unwrap();
        let b = export(&r, None).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bundle.json");
        std::fs::write(&path, serde_json::to_string_pretty(&b).unwrap()).unwrap();
        let read: Bundle = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(read, b);
        read.verify().unwrap();
    }

    #[test]
    fn a_frozen_export_needs_token_ids_and_its_own_corpus() {
        let items: Vec<Item> = CORPUS
            .iter()
            .enumerate()
            .map(|(n, (id, category, _))| Item {
                id: (*id).into(),
                category: (*category).into(),
                positions: (0..5).map(|i| pos(100 * n as u64 + i, i == 0)).collect(),
            })
            .collect();
        let r = record(corpus_sha256(), items);
        let b = export(&r, None).unwrap();
        let parsed: Bundle = serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
        parsed.verify().unwrap();
        assert_eq!(
            (parsed.corpus_hash.as_str(), parsed.corpus_sha256.as_str()),
            (HASH_FROZEN, r.corpus_sha256.as_str())
        );
        assert_eq!(parsed.items[0].prompt["text"], CORPUS[0].2);
        assert_eq!((parsed.items[0].scored_from, parsed.items[0].token_ids.len()), (0, 5));
        // Every edit fails: the reference's distribution, the sequence to send (a nulled ID, a dropped first token),
        // the reported category, the reference's metadata.
        let edits: [fn(&mut Bundle); 6] = [
            |b| {
                b.items[0].positions[2].logprob = Some(-9.0);
                b.items[0].positions[2].top[0].logprob = -9.0;
            },
            |b| {
                b.items[0].positions[2].id = None;
                b.items[0].token_ids[2] = 1;
            },
            |b| {
                b.items[0].token_ids.remove(0);
                b.items[0].positions.remove(0);
            },
            |b| {
                b.items[0].token_ids[3] = 7;
                b.items[0].positions[3].id = Some(7);
            },
            |b| b.items[1].category = "other".into(),
            |b| b.reference.model = "other-model".into(),
        ];
        for edit in edits {
            let mut e = parsed.clone();
            edit(&mut e);
            assert!(e.verify().unwrap_err().contains("bundle_sha256"));
        }
        let mut nulled = parsed.clone();
        nulled.items[0].positions[2].id = None;
        assert!(resealed(nulled).unwrap_err().contains("or none"));
        // A record under the pre-rename schema exports as compare reads it.
        let legacy = Record { schema: "serve-kit/kl/v1".into(), ..r.clone() };
        export(&legacy, None).unwrap().verify().unwrap();
        // An echo record names tokens by text only; another corpus needs its --corpus.
        let mut echo = r.clone();
        echo.items[2].positions[3].id = None;
        assert!(export(&echo, None).unwrap_err().contains("names no token ID"));
        let c = sampled(SAMPLED_CORPUS_SCHEMA);
        assert!(export(&r, Some(&c)).unwrap_err().contains("not the --corpus file"));
        assert!(export(&sampled_record(&c), None).unwrap_err().contains("pass its --corpus"));
        let mut short = sampled_record(&c);
        short.items[1].positions.pop();
        assert!(export(&short, Some(&c)).unwrap_err().contains("not the corpus's completion tokens"));
    }

    #[test]
    fn corpus_export_round_trips_and_rejects_tampering() {
        for schema in [SAMPLED_CORPUS_SCHEMA, SAMPLED_CORPUS_SCHEMA_V1] {
            let c = sampled(schema);
            let exp = export_corpus(&c).unwrap();
            exp.verify().unwrap();
            assert_eq!(exp.schema, CORPUS_EXPORT_SCHEMA);
            assert_eq!(exp.record_schema, SCHEMA);
            assert_eq!(exp.corpus_sha256, c.corpus_sha256);
            assert_eq!(exp.items.len(), 2);
            assert_eq!(
                (exp.items[0].category.as_str(), exp.items[0].scored_from, exp.items[0].scored_len),
                ("chat", 3, 2)
            );
            assert_eq!(
                (exp.items[1].category.as_str(), exp.items[1].corpus_category.as_deref(), exp.items[1].scored_len),
                ("chat-think", Some("chat"), 3)
            );
            let mut tampered = exp.clone();
            tampered.items[0].token_ids[4] = 999;
            assert!(tampered.verify().unwrap_err().contains("bundle_sha256"));
            tampered.bundle_sha256 = tampered.content_sha256();
            assert!(tampered.verify().unwrap_err().contains("corpus_sha256"));
        }
    }
}
