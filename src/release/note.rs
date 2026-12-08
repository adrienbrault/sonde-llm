//! Release notes: a release label and a one-line description for a receipt, kept beside it in
//! `<stem>.release.json`, for receipts written before `bench --release/--description` or named after the decision.
//! A field the note sets wins over the receipt's own. Presentation, not evidence: unlike a waiver, a note does not bind
//! to the receipt's sha256.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::bench::receipt::check_release_note;

pub const RELEASE_NOTE_SCHEMA: &str = "sonde-llm/release-note/v1";

/// Written by hand, so an unknown field (a misspelt `description`) is refused rather than dropped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReleaseNote {
    pub schema: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// `<receipt stem>.release.json` beside the receipt.
pub fn sidecar_path(receipt: &Path) -> PathBuf {
    let stem = receipt.file_stem().map_or_else(|| "receipt".into(), |s| s.to_string_lossy().into_owned());
    receipt.with_file_name(format!("{stem}.release.json"))
}

/// The note beside `receipt_path`; None without one. Err names the file when it cannot be read, is not a note of this
/// schema, or holds a label or description a receipt could not.
pub fn read(receipt_path: &Path) -> Result<Option<ReleaseNote>, String> {
    let path = sidecar_path(receipt_path);
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let note: ReleaseNote = serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    if note.schema != RELEASE_NOTE_SCHEMA {
        return Err(format!("{}: schema {:?}, not {RELEASE_NOTE_SCHEMA:?}", path.display(), note.schema));
    }
    check_release_note(note.release.as_deref(), note.description.as_deref())
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Some(note))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_note_beside_the_receipt_is_read_and_a_bad_one_names_its_file() {
        let dir = tempfile::tempdir().unwrap();
        let receipt = dir.path().join("qualify.json");
        assert_eq!(sidecar_path(&receipt), dir.path().join("qualify.release.json"));
        assert_eq!(read(&receipt), Ok(None));
        let put = |text: &str| std::fs::write(sidecar_path(&receipt), text).unwrap();
        put(r#"{"schema": "sonde-llm/release-note/v1", "release": "r2"}"#);
        let note = read(&receipt).unwrap().unwrap();
        assert_eq!((note.release.as_deref(), note.description), (Some("r2"), None));
        for (text, why) in [
            (r#"{"schema": "sonde-llm/release-note/v2"}"#, "schema"),
            (r#"{"schema": "sonde-llm/release-note/v1", "descripton": "x"}"#, "unknown field"),
            (r#"{"schema": "sonde-llm/release-note/v1", "release": "r 2"}"#, "release \"r 2\""),
            (r#"{"schema": "sonde-llm/release-note/v1", "description": "a | b"}"#, "without `|`"),
            (r#"{"schema": "sonde-llm/release-note/v1", "description": "a\nb"}"#, "one non-blank line"),
            ("{", "EOF"),
        ] {
            put(text);
            let e = read(&receipt).unwrap_err();
            assert!(e.contains("qualify.release.json") && e.contains(why), "{text}: {e}");
        }
    }
}
