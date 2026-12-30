//! Reading and writing KL files: records (`kl record`, `kl score --out`, external producers) and comparisons (`kl
//! compare --json-out`). Every command that reads one goes through here, so a reference one command accepts is never
//! refused by another. Gzip is recognised by its magic bytes, not the file name, and the schema is judged before the
//! typed parse, so an unknown one is named instead of surfacing as a missing field.

use std::fmt;
use std::io::{Read, Write};
use std::path::Path;

use serde::de::{DeserializeOwned, IgnoredAny, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use super::{
    COMPARE_SCHEMA, Comparison, KlSummary, LEGACY_COMPARE_SCHEMA, LEGACY_SCHEMA, RECORD_FIELDS, Record, SCHEMA,
    Thresholds,
};
use crate::schema::Status;

const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];

/// Record schemas this build reads: the current one and the pre-rename one, which has the same shape.
pub const RECORD_SCHEMAS: [&str; 2] = [SCHEMA, LEGACY_SCHEMA];
/// Comparison report schemas this build reads.
pub const COMPARE_SCHEMAS: [&str; 2] = [COMPARE_SCHEMA, LEGACY_COMPARE_SCHEMA];

/// The file's bytes, gunzipped when they start with the gzip magic (several members read as one, as `gzip -c a b`
/// writes them). A corrupt or truncated stream is an error naming the file.
pub fn read_bytes(path: &Path) -> Result<Vec<u8>, String> {
    let raw = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !raw.starts_with(&GZIP_MAGIC) {
        return Ok(raw);
    }
    let mut out = Vec::new();
    flate2::read::MultiGzDecoder::new(raw.as_slice())
        .read_to_end(&mut out)
        .map_err(|e| format!("{}: corrupt gzip: {e}", path.display()))?;
    Ok(out)
}

/// A JSON file's top level before its typed parse: its `schema` and every key it carries, values skipped.
#[derive(Debug, Default)]
pub(crate) struct Head {
    pub schema: Option<String>,
    pub keys: Vec<String>,
}

impl<'de> Deserialize<'de> for Head {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Head;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Head, A::Error> {
                let mut h = Head::default();
                while let Some(k) = m.next_key::<String>()? {
                    if k == "schema" {
                        h.schema = m.next_value()?;
                    } else {
                        m.next_value::<IgnoredAny>()?;
                    }
                    h.keys.push(k);
                }
                Ok(h)
            }
        }
        d.deserialize_map(V)
    }
}

pub(crate) fn head(bytes: &[u8]) -> Result<Head, String> {
    serde_json::from_slice(bytes).map_err(|e| format!("not a JSON object: {e}"))
}

/// Parses `bytes` as `T` when their schema is one of `accepted`.
fn typed<T: DeserializeOwned>(bytes: &[u8], what: &str, accepted: &[&str]) -> Result<(T, Head), String> {
    let h = head(bytes)?;
    match h.schema.as_deref() {
        Some(s) if accepted.contains(&s) => {}
        Some(s) => return Err(format!("schema {s:?} is not a {what} (reads {})", accepted.join(", "))),
        None => return Err(format!("no schema: not a {what} (reads {})", accepted.join(", "))),
    }
    Ok((serde_json::from_slice(bytes).map_err(|e| format!("invalid {what}: {e}"))?, h))
}

/// A KL record, plain or gzip, of a schema this build reads.
pub fn read_record(path: &Path) -> Result<Record, String> {
    let bytes = read_bytes(path)?;
    let (mut r, h) =
        typed::<Record>(&bytes, "KL record", &RECORD_SCHEMAS).map_err(|e| format!("{}: {e}", path.display()))?;
    r.unknown_fields = h.keys.into_iter().filter(|k| !RECORD_FIELDS.contains(&k.as_str())).collect();
    Ok(r)
}

/// A `kl compare` / `kl score` report (`--json-out`), plain or gzip, of a schema this build reads.
pub fn read_comparison(path: &Path) -> Result<Comparison, String> {
    comparison_from(&read_bytes(path)?).map_err(|e| format!("{}: {e}", path.display()))
}

/// Reads either a full `sonde-llm/kl-compare/v1` report OR a compact external exact-KL summary JSON
/// (e.g. `{"mean_kl_nats": 0.008, "p95_kl_nats": 0.025, "hiconf_flips": 0, "hiconf_total": 400,
/// "top1_agree_pct": 98.5, "delta_nll": 0.001}`, flat or nested under a summary object), plain or gzip.
/// Any file declaring a `sonde-llm/*` or `serve-kit/*` schema is validated strictly as a KL comparison report and
/// never silently falls back to the external parser.
pub fn read_summary_or_comparison(path: &Path) -> Result<KlSummary, String> {
    let bytes = read_bytes(path)?;
    let h = head(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    if let Some(schema) = h.schema.as_deref()
        && (COMPARE_SCHEMAS.contains(&schema) || schema.starts_with("sonde-llm/") || schema.starts_with("serve-kit/"))
    {
        return comparison_from(&bytes).map(|c| KlSummary::from(&c)).map_err(|e| format!("{}: {e}", path.display()));
    }
    let val: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|e| format!("{}: not a valid KL report or JSON object ({e})", path.display()))?;
    summary_from_external(&val).map_err(|e| format!("{}: {e}", path.display()))
}

fn norm_key(k: &str) -> String {
    k.chars().filter(|c| c.is_ascii_alphanumeric()).flat_map(char::to_lowercase).collect()
}

fn pick_f64(value: &serde_json::Value, keys: &[(&str, u8, bool)]) -> Option<f64> {
    struct Hit {
        rank: u8,
        depth: u16,
        order: u32,
        value: f64,
    }
    fn walk(v: &serde_json::Value, depth: u16, order: &mut u32, keys: &[(&str, u8, bool)], hits: &mut Vec<Hit>) {
        match v {
            serde_json::Value::Object(map) => {
                for (k, child) in map {
                    let nk = norm_key(k);
                    if let Some((_, rank, pct)) = keys.iter().find(|(c, _, _)| *c == nk)
                        && let Some(n) = child.as_f64().or_else(|| child.as_str().and_then(|s| s.trim().parse().ok()))
                        && n.is_finite()
                    {
                        let value = if *pct && n > 1.0 && n <= 100.0 { n / 100.0 } else { n };
                        hits.push(Hit { rank: *rank, depth, order: *order, value });
                        *order += 1;
                    }
                    walk(child, depth.saturating_add(1), order, keys, hits);
                }
            }
            serde_json::Value::Array(items) => {
                for it in items {
                    walk(it, depth.saturating_add(1), order, keys, hits);
                }
            }
            _ => {}
        }
    }
    let mut hits = Vec::new();
    walk(value, 0, &mut 0, keys, &mut hits);
    hits.sort_by(|a, b| a.rank.cmp(&b.rank).then(a.depth.cmp(&b.depth)).then(a.order.cmp(&b.order)));
    hits.first().map(|h| h.value)
}

fn pick_str(value: &serde_json::Value, keys: &[&str]) -> Option<String> {
    let map = value.as_object()?;
    for (k, v) in map {
        let nk = norm_key(k);
        if keys.contains(&nk.as_str())
            && let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty())
        {
            return Some(s.to_string());
        }
    }
    None
}

/// Parses an external exact-KL summary JSON (flat or nested) into a [`KlSummary`].
pub fn summary_from_external(value: &serde_json::Value) -> Result<KlSummary, String> {
    if !value.is_object() {
        return Err("expected a KL comparison report or JSON object with mean_kl / mean_kl_nats".into());
    }
    // Reject any sonde-llm / serve-kit schema here so malformed native reports or raw KL records never degrade silently.
    if let Some(schema) = value.get("schema").and_then(serde_json::Value::as_str) {
        if RECORD_SCHEMAS.contains(&schema) {
            return Err(format!("schema {schema:?} is a KL record, not a KL comparison report or exact-KL summary"));
        }
        if COMPARE_SCHEMAS.contains(&schema) || schema.starts_with("sonde-llm/") || schema.starts_with("serve-kit/") {
            return Err(format!("schema {schema:?} must be validated as a native KL comparison report"));
        }
    }
    // Preserve declared text_tier (especially `raw`) so private-tier guards and unpublishable checks are never bypassed.
    let text_tier: Option<crate::session::Tier> = match value.get("text_tier") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => Some(
            serde_json::from_value(v.clone()).map_err(|e| format!("invalid text_tier in external KL summary: {e}"))?,
        ),
    };
    let status = match pick_str(value, &["status"]) {
        None => Status::Pass,
        Some(s) => match s.to_ascii_uppercase().as_str() {
            "PASS" => Status::Pass,
            "WARN" => Status::Warn,
            "FAIL" => Status::Fail,
            "SKIP" => Status::Skip,
            other => return Err(format!("invalid status {other:?} in external KL summary")),
        },
    };
    let mean_kl =
        pick_f64(value, &[("meanklnats", 0, false), ("meankl", 1, false), ("klmean", 2, false), ("kl", 3, false)])
            .filter(|v| *v >= 0.0)
            .ok_or_else(|| {
                format!(
                    "not a KL comparison report ({}) and carries no mean_kl / mean_kl_nats",
                    COMPARE_SCHEMAS.join(", ")
                )
            })?;
    let p95_kl =
        pick_f64(value, &[("p95klnats", 0, false), ("p95kl", 1, false), ("klp95nats", 2, false), ("klp95", 3, false)])
            .filter(|v| *v >= 0.0)
            .unwrap_or(0.0);
    let top1_agreement = pick_f64(
        value,
        &[("top1agreement", 0, true), ("top1agreepct", 1, true), ("top1agree", 2, true), ("top1", 3, true)],
    )
    .map(|v| v.clamp(0.0, 1.0))
    .unwrap_or(0.0);
    let top5_agreement = pick_f64(
        value,
        &[("top5agreement", 0, true), ("top5agreepct", 1, true), ("top5agree", 2, true), ("top5", 3, true)],
    )
    .map(|v| v.clamp(0.0, 1.0))
    .unwrap_or(0.0);
    let high_conf_flips = pick_f64(value, &[("hiconfflips", 0, false), ("highconfflips", 1, false)])
        .filter(|v| *v >= 0.0)
        .map(|v| v.round() as usize);
    let high_conf_positions =
        pick_f64(value, &[("hiconftotal", 0, false), ("highconfpositions", 1, false), ("highconftotal", 2, false)])
            .filter(|v| *v >= 0.0)
            .map(|v| v.round() as usize);
    let delta_nll = pick_f64(value, &[("deltanll", 0, false), ("deltanllnats", 1, false), ("meandeltanll", 2, false)]);
    let mean_abs_delta_logprob = pick_f64(value, &[("meanabsdeltalogprob", 0, false), ("meandeltalogprob", 1, false)]);
    let positions = pick_f64(
        value,
        &[("positions", 0, false), ("totalpositions", 1, false), ("ntokens", 2, false), ("tokens", 3, false)],
    )
    .filter(|v| *v >= 0.0)
    .map(|v| v.round() as usize)
    .unwrap_or(0);
    let top_logprobs =
        pick_f64(value, &[("toplogprobs", 0, false)]).filter(|v| *v >= 0.0).map(|v| v.round() as u32).unwrap_or(0);
    let exact_vocab =
        value.get("exact_vocab").and_then(serde_json::Value::as_bool).or_else(|| (top_logprobs == 0).then_some(true));
    let reference_model =
        pick_str(value, &["referencemodel", "refmodel", "reference"]).unwrap_or_else(|| "external-ref".into());
    let candidate_model = pick_str(value, &["candidatemodel", "model", "candidate"]).unwrap_or_default();
    let reference_label = pick_str(value, &["referencelabel", "reflabel"]);
    let candidate_label = pick_str(value, &["candidatelabel", "label"]);
    let candidate_image_digest = pick_str(value, &["candidateimagedigest", "imagedigest"]);
    let corpus_sha256 = pick_str(value, &["corpussha256", "corpus"]).unwrap_or_else(|| "external".into());
    let mean_tv = pick_f64(value, &[("meantv", 0, true), ("tvmean", 1, true), ("tv", 2, true)])
        .filter(|v| (0.0..=1.0).contains(v));
    let cvar10_tv =
        pick_f64(value, &[("cvar10tv", 0, true), ("tvcvar10", 1, true)]).filter(|v| (0.0..=1.0).contains(v));
    let cvar1_tv = pick_f64(value, &[("cvar1tv", 0, true), ("tvcvar1", 1, true)]).filter(|v| (0.0..=1.0).contains(v));
    let answer_nats = pick_f64(value, &[("answernats", 0, false)]).filter(|v| *v >= 0.0);
    Ok(KlSummary {
        status,
        reference_model,
        reference_label,
        candidate_model,
        candidate_label,
        candidate_image_digest,
        corpus_sha256,
        top_logprobs,
        thresholds: Thresholds::default(),
        positions,
        uncovered: 0,
        mean_kl,
        p95_kl,
        mean_tv,
        mean_tv_upper: (exact_vocab == Some(true)).then_some(mean_tv).flatten(),
        cvar10_tv,
        cvar10_tv_upper: (exact_vocab == Some(true)).then_some(cvar10_tv).flatten(),
        cvar1_tv,
        cvar1_tv_upper: (exact_vocab == Some(true)).then_some(cvar1_tv).flatten(),
        answer_nats,
        mean_retained_mass: None,
        mean_tv_tail_bound: (exact_vocab == Some(true) && mean_tv.is_some()).then_some(0.0),
        top1_agreement,
        top5_agreement,
        mean_abs_delta_logprob,
        high_conf_positions,
        high_conf_flips,
        margin_conf_positions: None,
        margin_conf_flips: None,
        scored_items: None,
        greedy_preserved_items: None,
        confidence_assessed_items: None,
        confidence_preserved_items: None,
        delta_nll,
        exact_vocab,
        text_tier,
    })
}

/// A comparison report from a file's (gunzipped) bytes; an error when they hold another kind of file.
pub(crate) fn comparison_from(bytes: &[u8]) -> Result<Comparison, String> {
    Ok(typed::<Comparison>(bytes, "KL comparison report", &COMPARE_SCHEMAS)?.0)
}

/// The comparison report in `bytes`, or None when they hold another kind of JSON (a record, a receipt, an array):
/// what a directory walk keeps and what it skips. Only bytes that are not JSON at all, or a report that does not
/// parse, are errors.
pub(crate) fn comparison_in(bytes: &[u8]) -> Result<Option<Comparison>, String> {
    let schema = match head(bytes) {
        Ok(h) => h.schema,
        Err(e) => return if serde_json::from_slice::<IgnoredAny>(bytes).is_ok() { Ok(None) } else { Err(e) },
    };
    if !schema.is_some_and(|s| COMPARE_SCHEMAS.contains(&s.as_str())) {
        return Ok(None);
    }
    comparison_from(bytes).map(Some)
}

/// Writes `value` as pretty JSON, gzip-compressed when the path ends in `.gz` (so an archive needs no inflated
/// scratch copy), creating parent directories.
pub fn write<T: Serialize>(path: &Path, value: &T) -> std::io::Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let text = serde_json::to_string_pretty(value)? + "\n";
    if path.extension().is_some_and(|x| x == "gz") {
        let mut gz = flate2::write::GzEncoder::new(std::fs::File::create(path)?, flate2::Compression::default());
        gz.write_all(text.as_bytes())?;
        gz.finish()?.sync_all()
    } else {
        std::fs::write(path, text)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;
    use crate::kl::{Item, PROMPT_LOGPROBS, Position, Producer, Thresholds, compare};
    use crate::schema::{Status, ToolInfo};

    fn record(schema: &str) -> Record {
        Record {
            schema: schema.into(),
            tool: ToolInfo::default(),
            created_utc: "2026-01-01T00:00:00Z".into(),
            model: "m".into(),
            label: None,
            image_digest: None,
            method: crate::kl::PROMPT_LOGPROBS.into(),
            corpus_sha256: "sha256:00".into(),
            top_logprobs: 5,
            items: vec![Item { id: "a".into(), category: "code".into(), positions: vec![Position::default()] }],
            ..Default::default()
        }
    }

    fn gz(bytes: &[u8]) -> Vec<u8> {
        let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        e.write_all(bytes).unwrap();
        e.finish().unwrap()
    }

    #[test]
    fn gzip_is_recognised_by_content_and_a_broken_stream_names_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let text = serde_json::to_vec(&record(SCHEMA)).unwrap();
        // Gzip under a plain name, and plain JSON under a .gz name: both read by what they hold.
        let (zipped, plain) = (dir.path().join("ref.json"), dir.path().join("ref.json.gz"));
        std::fs::write(&zipped, gz(&text)).unwrap();
        std::fs::write(&plain, &text).unwrap();
        assert_eq!(read_record(&zipped).unwrap(), record(SCHEMA));
        assert_eq!(read_record(&plain).unwrap(), record(SCHEMA));
        // Truncated, or a corrupt body behind a valid header.
        let full = gz(&text);
        let cut = dir.path().join("cut.json.gz");
        std::fs::write(&cut, &full[..full.len() / 2]).unwrap();
        let e = read_record(&cut).unwrap_err();
        assert!(e.contains("cut.json.gz") && e.contains("corrupt gzip"), "{e}");
        let mut bad = full.clone();
        for b in bad.iter_mut().skip(12).take(16) {
            *b ^= 0x5a;
        }
        std::fs::write(&cut, &bad).unwrap();
        assert!(read_record(&cut).unwrap_err().contains("corrupt gzip"));
    }

    #[test]
    fn the_schema_is_judged_before_the_typed_parse() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("r.json");
        // The pre-rename record reads, and compares with a current one.
        write(&p, &record(LEGACY_SCHEMA)).unwrap();
        let legacy = read_record(&p).unwrap();
        assert!(compare(&legacy, &record(SCHEMA), Thresholds::default()).is_ok());
        // An unknown schema is named, even when the rest would not parse.
        std::fs::write(&p, r#"{"schema": "other/kl/v9", "items": 3}"#).unwrap();
        let e = read_record(&p).unwrap_err();
        assert!(e.contains("\"other/kl/v9\"") && e.contains("sonde-llm/kl/v1"), "{e}");
        std::fs::write(&p, r#"{"model": "m"}"#).unwrap();
        assert!(read_record(&p).unwrap_err().contains("no schema"));
        std::fs::write(&p, "[1, 2]").unwrap();
        assert!(read_record(&p).unwrap_err().contains("not a JSON object"));
        // A record is not a comparison report, and the other way round.
        write(&p, &record(SCHEMA)).unwrap();
        assert!(read_comparison(&p).unwrap_err().contains("not a KL comparison report"));
    }

    #[test]
    fn a_gz_path_writes_gzip_that_reads_back() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("sub/ref.json.gz");
        write(&p, &record(SCHEMA)).unwrap();
        assert!(std::fs::read(&p).unwrap().starts_with(&GZIP_MAGIC));
        assert_eq!(read_record(&p).unwrap(), record(SCHEMA));
        let c = compare(&record(SCHEMA), &record(SCHEMA), Thresholds::default()).unwrap();
        let q = dir.path().join("kl.json.gz");
        write(&q, &c).unwrap();
        assert_eq!(read_comparison(&q).unwrap(), c);
        // Archived reports carry the pre-rename schema.
        let mut old = c.clone();
        old.schema = LEGACY_COMPARE_SCHEMA.into();
        write(&q, &old).unwrap();
        assert_eq!(read_comparison(&q).unwrap(), old);
    }

    /// The minimal record docs/kl-records.md publishes for producers.
    fn documented_example() -> String {
        const MARK: &str = "<!-- minimal-record -->\n```json\n";
        let page = include_str!("../../docs/kl-records.md");
        let start = page.find(MARK).expect("the page marks its example") + MARK.len();
        let end = start + page[start..].find("\n```").expect("the example's fence closes");
        page[start..end].to_string()
    }

    #[test]
    fn the_documented_producer_example_reads_compares_and_keeps_its_provenance() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("ext.json");
        std::fs::write(&p, documented_example()).unwrap();
        let ext = read_record(&p).unwrap();
        assert!(ext.unknown_fields.is_empty());
        let c = compare(&ext, &ext, Thresholds::default()).unwrap();
        assert_eq!((c.status, c.positions, c.uncovered), (Status::Pass, 2, 0));
        assert!(c.mean_kl.abs() < 1e-12);
        assert_eq!(c.candidate_producer.as_ref().and_then(|p| p.checkpoint.as_deref()), Some("org/model@0123abc"));

        // Keys a producer adds under `producer` reach the report; top-level ones outside the schema are named.
        let mut v: Value = serde_json::from_str(&documented_example()).unwrap();
        v["producer"]["batch_size"] = json!(4);
        v["note"] = json!("free text");
        std::fs::write(&p, v.to_string()).unwrap();
        let more = read_record(&p).unwrap();
        assert_eq!(more.unknown_fields, ["note"]);
        let c = compare(&ext, &more, Thresholds::default()).unwrap();
        assert_eq!(serde_json::to_value(&c).unwrap()["candidate_producer"]["batch_size"], 4);
        assert!(c.notes.iter().any(|n| n.contains("fields outside") && n.contains("(note)")), "{:?}", c.notes);

        // Against a served reference: another engine and execution path, said once.
        let served = Record {
            method: PROMPT_LOGPROBS.into(),
            producer: Some(Producer {
                engine: Some("vllm".into()),
                engine_version: Some("1.2.3".into()),
                execution: Some(PROMPT_LOGPROBS.into()),
                ..Default::default()
            }),
            ..ext.clone()
        };
        let t = compare(&served, &ext, Thresholds::default()).unwrap().terminal();
        assert_eq!(t.matches("engine or execution path differs").count(), 1, "{t}");
        assert!(t.contains("reference vllm 1.2.3 via prompt_logprobs, candidate torch via reference-forward"), "{t}");
        // The same engine named on one side only is no evidence of another.
        let unnamed = Record { producer: None, ..served.clone() };
        assert!(!compare(&unnamed, &served, Thresholds::default()).unwrap().terminal().contains("differs"));
    }

    #[test]
    fn read_summary_or_comparison_imports_external_exact_kl_json() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("exact_kl.json");
        std::fs::write(
            &p,
            r#"{
              "reference_model": "ref-bf16",
              "summary": {
                "mean_kl_nats": 0.0085,
                "p95_kl_nats": 0.0294,
                "hiconf_flips": 1,
                "hiconf_total": 412,
                "top1_agree_pct": 98.7,
                "delta_nll": 0.0012,
                "positions": 512
              }
            }"#,
        )
        .unwrap();
        let s = read_summary_or_comparison(&p).unwrap();
        assert!((s.mean_kl - 0.0085).abs() < 1e-9);
        assert!((s.p95_kl - 0.0294).abs() < 1e-9);
        assert_eq!(s.high_conf_flips, Some(1));
        assert_eq!(s.high_conf_positions, Some(412));
        assert!((s.top1_agreement - 0.987).abs() < 1e-6);
        assert!((s.delta_nll.unwrap() - 0.0012).abs() < 1e-9);
        assert_eq!(s.exact_vocab, Some(true));
        assert_eq!(s.reference_model, "ref-bf16");

        // Standard sonde-llm comparison reports still read cleanly through the same helper.
        let cmp = compare(&record(SCHEMA), &record(SCHEMA), Thresholds::default()).unwrap();
        let cp = dir.path().join("cmp.json.gz");
        write(&cp, &cmp).unwrap();
        let s2 = read_summary_or_comparison(&cp).unwrap();
        assert_eq!(s2.reference_model, "m");
        assert_eq!(s2.exact_vocab, None);

        // Raw KL records are rejected explicitly.
        let rp = dir.path().join("rec.json");
        write(&rp, &record(SCHEMA)).unwrap();
        assert!(read_summary_or_comparison(&rp).unwrap_err().contains("not a KL comparison report"));

        // Malformed native kl-compare/v1 never falls back to the external parser.
        let bad_cmp = dir.path().join("bad_cmp.json");
        std::fs::write(&bad_cmp, r#"{"schema": "sonde-llm/kl-compare/v1", "mean_kl": 0.01, "status": "FAIL"}"#)
            .unwrap();
        assert!(read_summary_or_comparison(&bad_cmp).unwrap_err().contains("invalid KL comparison report"));

        // External JSON preserves FAIL status and raw text_tier instead of bypassing guards.
        let raw_ext = dir.path().join("raw_ext.json");
        let raw_tier = "raw";
        std::fs::write(&raw_ext, format!(r#"{{"mean_kl_nats": 0.42, "status": "FAIL", "text_tier": "{raw_tier}"}}"#))
            .unwrap();
        let rs = read_summary_or_comparison(&raw_ext).unwrap();
        assert_eq!(rs.status, Status::Fail);
        assert_eq!(rs.text_tier, Some(crate::session::Tier::Raw));
    }
}
