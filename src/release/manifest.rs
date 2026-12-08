//! The release manifest: the image, the checkpoint and the resolved serving flags as one unit under one sha256. An
//! image digest alone cannot say which checkpoint was qualified or restore it, so `bench` records the manifest in the
//! receipt, `release promote` and `release publish` refuse a release whose manifest differs from the qualified one,
//! and `promote` pins it beside the image so a rollback restores both. The host maps a pinned manifest to its own
//! mounts; nothing here names a host path.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::is_digest;

pub const MANIFEST_SCHEMA: &str = "sonde-llm/manifest/v1";
/// Checkpoint files up to this size are hashed whole (configs, tokenizer, templates, index); larger ones, the
/// weights, by path and size only, so a manifest of a checkpoint of hundreds of GB reads a few MB.
pub const HASHED_FILE_MAX_BYTES: u64 = 64 << 20;
/// Flag sources, best evidence first.
pub const FROM_BOOT_AUDIT: &str = "boot-audit";
pub const FROM_LAUNCHER: &str = "launcher";

/// Where the server listens, its TLS files and the key its clients present: not part of the recipe (a staging port or
/// key is not another configuration), so not recorded at all. Every other flag that may hold a credential
/// ([`crate::bootaudit::is_credential`], the boot audit's list) is withheld: its name recorded, its value never.
const LEFT_OUT: [&str; 9] =
    ["host", "port", "uds", "root_path", "api_key", "ssl_keyfile", "ssl_certfile", "ssl_ca_certs", "ssl_cert_reqs"];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub schema: String,
    /// `sha256:...` of the image.
    pub image_digest: String,
    pub checkpoint: Checkpoint,
    pub flags: Flags,
    /// `sha256:` over the canonical JSON (keys sorted) of every other field.
    pub sha256: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Checkpoint {
    /// What the operator states the checkpoint is (a hub commit, a producer's digest): the only component that can
    /// name the weights' bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// `sha256:` over the canonical JSON of `files`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata_sha256: Option<String>,
    /// Every file under the checkpoint directory, by path relative to it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<CheckpointFile>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointFile {
    pub path: String,
    pub bytes: u64,
    /// Hex sha256 of the bytes; absent above [`HASHED_FILE_MAX_BYTES`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Flags {
    /// [`FROM_BOOT_AUDIT`] (the engine's own record of its arguments) or [`FROM_LAUNCHER`] (the launcher analyzer).
    pub source: String,
    /// snake_case name without dashes → value as the source spells it.
    pub args: BTreeMap<String, String>,
    /// Names (never values) of the flags set but withheld as possible credentials, sorted: whether such a flag is set
    /// is part of what was qualified, so it is hashed and compared. Absent from manifests written before it was.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub withheld: Vec<String>,
}

fn flag_name(k: &str) -> String {
    k.trim_start_matches('-').replace('-', "_")
}

impl Flags {
    /// Names normalised (`--max-model-len` and `max_model_len` are one key), listener placement left out, and
    /// possible credentials withheld (named in `withheld`, their values dropped).
    pub fn new(source: &str, args: impl IntoIterator<Item = (String, String)>) -> Self {
        let mut f = Flags { source: source.into(), args: BTreeMap::new(), withheld: Vec::new() };
        let mut withheld = Vec::new();
        for (k, v) in args {
            let k = flag_name(&k);
            if crate::bootaudit::is_credential(&k) {
                withheld.push(k);
            } else if !LEFT_OUT.contains(&k.as_str()) {
                f.args.insert(k, v);
            }
        }
        f.withholding(withheld)
    }

    /// Records names the source already withheld (the boot audit's), beside those `new` held back.
    pub fn withholding(mut self, names: impl IntoIterator<Item = String>) -> Self {
        let mut all: std::collections::BTreeSet<String> = std::mem::take(&mut self.withheld).into_iter().collect();
        all.extend(names.into_iter().map(|n| flag_name(&n)).filter(|n| !LEFT_OUT.contains(&n.as_str())));
        self.withheld = all.into_iter().collect();
        self
    }
}

impl Checkpoint {
    /// From what the operator states and, with `dir`, a walk of its files (dot-entries and symlinked directories are
    /// not entered; a symlinked file, as in a hub snapshot, counts as the file it points at).
    pub fn new(revision: Option<String>, dir: Option<&Path>) -> Result<Self, String> {
        let revision = revision.map(|r| r.trim().to_string());
        if revision.as_deref() == Some("") {
            return Err("the checkpoint revision is empty".into());
        }
        if revision.is_none() && dir.is_none() {
            return Err("a manifest needs the checkpoint: a revision, a directory or both".into());
        }
        let mut files = Vec::new();
        if let Some(dir) = dir {
            if !dir.is_dir() {
                return Err(format!("checkpoint directory {}: not a directory", dir.display()));
            }
            walk(dir, dir, &mut files)?;
            if files.is_empty() {
                return Err(format!("checkpoint directory {} holds no file", dir.display()));
            }
            files.sort_by(|a, b| a.path.cmp(&b.path));
        }
        let metadata_sha256 = (!files.is_empty()).then(|| crate::bench::measure::sha256_json(&files));
        Ok(Checkpoint { revision, metadata_sha256, files })
    }
}

fn walk(root: &Path, dir: &Path, out: &mut Vec<CheckpointFile>) -> Result<(), String> {
    let err = |p: &Path, e: std::io::Error| format!("checkpoint {}: {e}", p.display());
    for entry in std::fs::read_dir(dir).map_err(|e| err(dir, e))? {
        let entry = entry.map_err(|e| err(dir, e))?;
        let path = entry.path();
        if entry.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        let kind = entry.file_type().map_err(|e| err(&path, e))?;
        if kind.is_dir() {
            walk(root, &path, out)?;
            continue;
        }
        let meta = std::fs::metadata(&path).map_err(|e| err(&path, e))?;
        if !meta.is_file() {
            continue;
        }
        let rel = path.strip_prefix(root).unwrap_or(&path);
        let rel: Vec<_> = rel.components().map(|c| c.as_os_str().to_string_lossy()).collect();
        let sha256 = if meta.len() <= HASHED_FILE_MAX_BYTES {
            Some(hex::encode(Sha256::digest(std::fs::read(&path).map_err(|e| err(&path, e))?)))
        } else {
            None
        };
        out.push(CheckpointFile { path: rel.join("/"), bytes: meta.len(), sha256 });
    }
    Ok(())
}

impl Manifest {
    pub fn new(image_digest: &str, checkpoint: Checkpoint, flags: Flags) -> Result<Self, String> {
        if !is_digest(image_digest) {
            return Err(format!("image digest {image_digest} is not sha256:<64 hex>"));
        }
        if checkpoint.revision.is_none() && checkpoint.metadata_sha256.is_none() {
            return Err("a manifest needs the checkpoint: a revision, a directory or both".into());
        }
        if flags.args.is_empty() {
            return Err(format!("the {} gave no serving flags", flags.source));
        }
        let mut m = Manifest {
            schema: MANIFEST_SCHEMA.into(),
            image_digest: image_digest.into(),
            checkpoint,
            flags,
            sha256: String::new(),
        };
        m.sha256 = m.body_sha256();
        Ok(m)
    }

    /// The sha256 its fields give, whatever `sha256` says.
    pub fn body_sha256(&self) -> String {
        let mut v = serde_json::to_value(self).expect("a manifest serializes");
        if let Some(o) = v.as_object_mut() {
            o.shift_remove("sha256");
        }
        crate::bench::measure::sha256_json(&v)
    }

    /// Err names a wrong schema or a sha256 its fields do not give (an edited manifest).
    pub fn verify(&self) -> Result<(), String> {
        if self.schema != MANIFEST_SCHEMA {
            return Err(format!("has schema {:?}, not {MANIFEST_SCHEMA:?}", self.schema));
        }
        let body = self.body_sha256();
        if self.sha256 != body {
            return Err(format!("says sha256 {} but its fields give {body}: it was edited", self.sha256));
        }
        Ok(())
    }

    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let m: Manifest = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        m.verify().map_err(|e| format!("manifest {} {e}", path.display()))?;
        Ok(m)
    }

    /// One line per component in which `released` differs from this, the qualified manifest; empty when equal.
    pub fn differences(&self, released: &Manifest) -> Vec<String> {
        let mut out = Vec::new();
        let or_none = |v: &Option<String>| v.clone().unwrap_or_else(|| "none".into());
        if self.image_digest != released.image_digest {
            out.push(format!(
                "image: the receipt qualified {}, the release is {}",
                self.image_digest, released.image_digest
            ));
        }
        let (q, r) = (&self.checkpoint, &released.checkpoint);
        if q.revision != r.revision {
            out.push(format!(
                "checkpoint revision: the receipt qualified {}, the release is {}",
                or_none(&q.revision),
                or_none(&r.revision)
            ));
        }
        if q.metadata_sha256 != r.metadata_sha256 {
            let files = file_differences(&q.files, &r.files);
            let files = if files.is_empty() { String::new() } else { format!(" ({})", listed(&files)) };
            out.push(format!(
                "checkpoint files: the receipt qualified {}, the release is {}{files}",
                or_none(&q.metadata_sha256),
                or_none(&r.metadata_sha256)
            ));
        }
        let (q, r) = (&self.flags, &released.flags);
        if q.source != r.source {
            out.push(format!(
                "flags: the receipt's come from the {}, the release's from the {}, which spell them differently; \
                 build both manifests from the same evidence",
                q.source, r.source
            ));
        } else if q.args != r.args {
            let keys: std::collections::BTreeSet<&String> = q.args.keys().chain(r.args.keys()).collect();
            let diffs: Vec<String> = keys
                .into_iter()
                .filter_map(|k| match (q.args.get(k), r.args.get(k)) {
                    (Some(a), Some(b)) if a != b => Some(format!("{k} {a} qualified, {b} released")),
                    (Some(_), None) => Some(format!("{k} qualified only")),
                    (None, Some(_)) => Some(format!("{k} released only")),
                    _ => None,
                })
                .collect();
            out.push(format!("flags: {}", listed(&diffs)));
        }
        if q.source == r.source && q.withheld != r.withheld {
            let names = |w: &[String]| if w.is_empty() { "none".to_string() } else { w.join(", ") };
            out.push(format!(
                "flags withheld as possible credentials (names only): the receipt qualified {}, the release has {}",
                names(&q.withheld),
                names(&r.withheld)
            ));
        }
        out
    }
}

/// The paths whose content or size differ, or that only one side holds.
fn file_differences(q: &[CheckpointFile], r: &[CheckpointFile]) -> Vec<String> {
    let index = |fs: &[CheckpointFile]| fs.iter().map(|f| (f.path.clone(), (f.bytes, f.sha256.clone()))).collect();
    let (q, r): (BTreeMap<_, _>, BTreeMap<_, _>) = (index(q), index(r));
    let paths: std::collections::BTreeSet<&String> = q.keys().chain(r.keys()).collect();
    paths
        .into_iter()
        .filter_map(|p| match (q.get(p), r.get(p)) {
            (Some(a), Some(b)) if a != b => Some(p.clone()),
            (Some(_), None) => Some(format!("{p} qualified only")),
            (None, Some(_)) => Some(format!("{p} released only")),
            _ => None,
        })
        .collect()
}

/// At most five items, then how many more.
fn listed(items: &[String]) -> String {
    let mut s = items.iter().take(5).cloned().collect::<Vec<_>>().join(", ");
    if items.len() > 5 {
        s.push_str(&format!(" and {} more", items.len() - 5));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(c: char) -> String {
        format!("sha256:{}", c.to_string().repeat(64))
    }

    fn flags(pairs: &[(&str, &str)]) -> Flags {
        Flags::new(FROM_LAUNCHER, pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())))
    }

    fn checkpoint(dir: &Path, config: &str) -> Checkpoint {
        std::fs::write(dir.join("config.json"), config).unwrap();
        Checkpoint::new(Some("rev-1".into()), Some(dir)).unwrap()
    }

    #[test]
    fn the_digest_reads_metadata_and_only_sizes_of_large_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        std::fs::write(dir.path().join("sub/tokenizer.json"), "{}").unwrap();
        std::fs::create_dir(dir.path().join(".cache")).unwrap();
        std::fs::write(dir.path().join(".cache/download.lock"), "changes per copy").unwrap();
        // A sparse file past the cap: its size is read, its bytes are not.
        let big = std::fs::File::create(dir.path().join("model.safetensors")).unwrap();
        big.set_len(HASHED_FILE_MAX_BYTES + 1).unwrap();
        let c = checkpoint(dir.path(), "{\"a\": 1}");
        let paths: Vec<_> = c.files.iter().map(|f| (f.path.as_str(), f.sha256.is_some())).collect();
        assert_eq!(paths, [("config.json", true), ("model.safetensors", false), ("sub/tokenizer.json", true)]);
        assert_eq!(c.files[1].bytes, HASHED_FILE_MAX_BYTES + 1);
        let again = Checkpoint::new(Some("rev-1".into()), Some(dir.path())).unwrap();
        assert_eq!(c, again, "the walk is deterministic");
        std::fs::write(dir.path().join("config.json"), "{\"a\": 2}").unwrap();
        let changed = Checkpoint::new(Some("rev-1".into()), Some(dir.path())).unwrap();
        assert_ne!(c.metadata_sha256, changed.metadata_sha256);
        assert!(Checkpoint::new(None, None).is_err());
        assert!(Checkpoint::new(Some(" ".into()), None).is_err());
    }

    #[test]
    fn flags_leave_out_placement_and_credentials() {
        let f = flags(&[
            ("--port", "8000"),
            ("--api-key", "k"),
            ("--admin-api-key", "k"),
            ("--otlp-headers", "authorization=Bearer z"),
            ("--model-loader-extra-config", "{\"s3_secret_access_key\": \"z\"}"),
            ("--Some-Token", "z"),
            ("--max-model-len", "4096"),
            ("--max-num-batched-tokens", "8192"),
            ("tensor_parallel_size", "2"),
        ]);
        // Names only: the server's own key is placement, every other possible credential is named.
        assert_eq!(f.withheld, ["Some_Token", "admin_api_key", "model_loader_extra_config", "otlp_headers"]);
        let text = serde_json::to_string(&f).unwrap();
        assert!(!text.contains("Bearer") && !text.contains("s3_secret"), "{text}");
        assert_eq!(
            f.args.keys().collect::<Vec<_>>(),
            ["max_model_len", "max_num_batched_tokens", "tensor_parallel_size"]
        );
    }

    #[test]
    fn whether_a_withheld_flag_is_set_is_hashed_and_compared_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let without =
            Manifest::new(&digest('a'), checkpoint(dir.path(), "x"), flags(&[("--max-num-seqs", "16")])).unwrap();
        let keyed = flags(&[("--max-num-seqs", "16"), ("--admin-api-key", "one")]);
        let with = Manifest::new(&digest('a'), without.checkpoint.clone(), keyed).unwrap();
        assert_ne!(with.sha256, without.sha256);
        let d = without.differences(&with);
        assert_eq!(
            d,
            ["flags withheld as possible credentials (names only): the receipt qualified none, the release has \
                        admin_api_key"]
        );
        // Another value of the same withheld flag is the same manifest: the value is never recorded.
        let other = flags(&[("--max-num-seqs", "16"), ("--admin-api-key", "two")]);
        assert_eq!(Manifest::new(&digest('a'), without.checkpoint.clone(), other).unwrap().sha256, with.sha256);
        // A manifest written before the field existed reads and verifies: nothing withheld, the same hash.
        let mut old = serde_json::to_value(&without).unwrap();
        assert!(old["flags"].get("withheld").is_none(), "nothing withheld adds no field");
        old.as_object_mut().unwrap().shift_remove("sha256");
        old["sha256"] = serde_json::json!(crate::bench::measure::sha256_json(&old));
        let read: Manifest = serde_json::from_value(old).unwrap();
        read.verify().unwrap();
        assert_eq!((read.sha256, read.flags.withheld), (without.sha256, Vec::<String>::new()));
    }

    #[test]
    fn every_differing_component_is_named() {
        let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let q = Manifest::new(&digest('a'), checkpoint(a.path(), "x"), flags(&[("--max-num-seqs", "16")])).unwrap();
        q.verify().unwrap();
        assert!(q.differences(&q.clone()).is_empty());
        let r = Manifest::new(&digest('a'), checkpoint(b.path(), "y"), flags(&[("--max-num-seqs", "16")])).unwrap();
        assert_ne!(r.sha256, q.sha256);
        let d = q.differences(&r);
        assert_eq!(d.len(), 1, "{d:?}");
        assert!(d[0].starts_with("checkpoint files:") && d[0].ends_with("(config.json)"), "{d:?}");
        let mut other = r.clone();
        other.image_digest = digest('b');
        other.checkpoint.revision = Some("rev-2".into());
        other.flags = flags(&[("--max-num-seqs", "32"), ("--enforce-eager", "true")]);
        let d = q.differences(&other);
        assert!(d[0].contains(&digest('b')), "{d:?}");
        assert!(d[1].contains("revision") && d[1].contains("rev-2"), "{d:?}");
        assert_eq!(d[3], "flags: enforce_eager released only, max_num_seqs 16 qualified, 32 released", "{d:?}");
        let mut audited = q.clone();
        audited.flags.source = FROM_BOOT_AUDIT.into();
        assert!(q.differences(&audited)[0].contains("same evidence"));
    }

    #[test]
    fn an_edited_manifest_fails_its_own_sha() {
        let dir = tempfile::tempdir().unwrap();
        let mut m = Manifest::new(&digest('a'), checkpoint(dir.path(), "x"), flags(&[("--a", "1")])).unwrap();
        m.flags.args.insert("b".into(), "2".into());
        assert!(m.verify().unwrap_err().contains("edited"));
        assert!(Manifest::new("sha256:abc", Checkpoint::default(), flags(&[("--a", "1")])).is_err());
        assert!(Manifest::new(&digest('a'), Checkpoint::default(), flags(&[])).is_err());
    }
}
