//! Reading and writing KL files: records (`kl record`, `kl score --out`, external producers) and comparisons (`kl
//! compare --json-out`). Every command that reads one goes through here, so a reference one command accepts is never
//! refused by another. Gzip is recognised by its magic bytes, not the file name, and the schema is judged before the
//! typed parse, so an unknown one is named instead of surfacing as a missing field.

use std::fmt;
use std::io::{Read, Write};
use std::path::Path;

use serde::de::{DeserializeOwned, IgnoredAny, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use super::{COMPARE_SCHEMA, Comparison, LEGACY_COMPARE_SCHEMA, LEGACY_SCHEMA, RECORD_FIELDS, Record, SCHEMA};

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
}
