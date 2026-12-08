//! Reading and writing KL files: records (`kl record`, `kl score --out`, external producers) and comparisons (`kl
//! compare --json-out`). Every command that reads one goes through here, so a reference one command accepts is never
//! refused by another. Gzip is recognised by its magic bytes, not the file name, and the schema is judged before the
//! typed parse, so an unknown one is named instead of surfacing as a missing field.

use std::fmt;
use std::io::{Read, Write};
use std::path::Path;

use serde::de::{DeserializeOwned, IgnoredAny, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use super::{COMPARE_SCHEMA, Comparison, LEGACY_COMPARE_SCHEMA, LEGACY_SCHEMA, Record, SCHEMA};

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
    let (r, _) =
        typed::<Record>(&bytes, "KL record", &RECORD_SCHEMAS).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(r)
}

/// A `kl compare` / `kl score` report (`--json-out`), plain or gzip, of a schema this build reads.
pub fn read_comparison(path: &Path) -> Result<Comparison, String> {
    let bytes = read_bytes(path)?;
    let (c, _) = typed::<Comparison>(&bytes, "KL comparison report", &COMPARE_SCHEMAS)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(c)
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
    use super::*;
    use crate::kl::{Item, Position, Thresholds, compare};
    use crate::schema::ToolInfo;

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
}
