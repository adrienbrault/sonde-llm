//! Publication hygiene: no file in a tree, and no commit message that touched it, may match a private pattern or
//! look like a credential. Private patterns come from a deny file that the owner keeps outside the tree being
//! scanned, so the list itself never ships. Ignore files are not trusted (a force-added ignored file still ships);
//! only build output (`target/`) and `.git/` are skipped. Private-tier data is a hit too: a directory marked
//! [`PRIVATE_MARKER`] and a line labelled `text_tier` raw, but not a schema string, which sources and fixtures carry.

use std::path::{Path, PathBuf};

use regex::{Regex, RegexBuilder};

/// Generic credential shapes, checked on every scan.
const SECRET_PATTERNS: &[(&str, &str)] = &[
    ("private key block", r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ("AWS access key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ("GitHub token", r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    ("API secret key", r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{32,}\b"),
    ("Slack token", r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    ("bearer credential", r#"(?i)authorization["']?\s*:\s*["']?(?:bearer|basic)\s+[A-Za-z0-9._~+/=-]{20,}"#),
    ("API key header", r#"(?i)\b(?:x-api-key|api-key)["']?\s*:\s*["']?[A-Za-z0-9._~+/=-]{20,}"#),
    ("GitHub fine-grained token", r"\bgithub_pat_[A-Za-z0-9_]{22,}\b"),
    ("Hugging Face token", r"\bhf_[A-Za-z0-9]{34,}\b"),
    ("Google API key", r"\bAIza[0-9A-Za-z_-]{35}\b"),
    ("JSON web token", r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
];

/// The file that marks a directory as private: only there may a private-tier file be written, and a tree that holds
/// one is never published.
pub const PRIVATE_MARKER: &str = ".sonde-private";

/// A JSON line of the private tier. Matching the label, not a schema name, keeps sonde-llm's own sources clean.
const RAW_TIER_PATTERN: &str = r#""text_tier"\s*:\s*"raw""#;

pub struct Rule {
    /// Shown instead of the pattern text, so a report never repeats a private word.
    pub label: String,
    pub re: Regex,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub path: PathBuf,
    /// 0 = the file name itself.
    pub line: usize,
    pub label: String,
}

/// Built-in secret rules, the raw-tier line rule, plus one case-insensitive rule per pattern line of the deny file
/// (not empty, `#` or `@`).
pub fn rules(deny: Option<&str>) -> Result<Vec<Rule>, regex::Error> {
    let mut out = credential_rules();
    out.push(Rule { label: "raw-tier line".into(), re: Regex::new(RAW_TIER_PATTERN)? });
    out.extend(deny_rules(deny.unwrap_or_default())?);
    Ok(out)
}

/// The generic credential shapes alone: what a private corpus is held to on every tier.
pub fn credential_rules() -> Vec<Rule> {
    let rule = |(label, p): &(&str, &str)| Rule { label: (*label).to_string(), re: Regex::new(p).expect("built-in") };
    SECRET_PATTERNS.iter().map(rule).collect()
}

/// The deny file's own patterns, one case-insensitive rule per pattern line, labelled by line number.
pub fn deny_rules(deny: &str) -> Result<Vec<Rule>, regex::Error> {
    let mut out = Vec::new();
    for (i, line) in deny.lines().enumerate() {
        let p = line.trim();
        if p.is_empty() || p.starts_with('#') || p.starts_with('@') {
            continue;
        }
        let re = RegexBuilder::new(p).case_insensitive(true).build()?;
        out.push(Rule { label: format!("deny-file pattern {}", i + 1), re });
    }
    Ok(out)
}

/// Inflated gzip bytes read per file: past this, the file is a hit of its own, so an archive that inflates without end
/// neither exhausts memory nor passes unread.
const INFLATE_LIMIT: u64 = 256 << 20;

/// Every path and text line under `root` that matches a rule; gzip files are read inflated, other binary files are
/// checked by name only.
pub fn scan(root: &Path, rules: &[Rule]) -> std::io::Result<Vec<Hit>> {
    scan_limited(root, rules, INFLATE_LIMIT)
}

/// [`scan`], reading at most `limit` inflated bytes of a gzip file: as far as it inflates when truncated, its NULs
/// (an archive's headers) read as line breaks.
fn scan_limited(root: &Path, rules: &[Rule], limit: u64) -> std::io::Result<Vec<Hit>> {
    use std::io::Read;
    let mut hits = Vec::new();
    let walk = ignore::WalkBuilder::new(root)
        .standard_filters(false)
        .filter_entry(|e| !(e.depth() > 0 && matches!(e.file_name().to_str(), Some(".git" | "target"))))
        .build();
    for entry in walk {
        let entry = entry.map_err(std::io::Error::other)?;
        let path = entry.path();
        let rel = path.strip_prefix(root).unwrap_or(path);
        let name = rel.to_string_lossy();
        for r in rules.iter().filter(|r| r.re.is_match(&name)) {
            hits.push(Hit { path: rel.to_path_buf(), line: 0, label: r.label.clone() });
        }
        if entry.file_name() == PRIVATE_MARKER {
            hits.push(Hit { path: rel.to_path_buf(), line: 0, label: "private-tier marker".into() });
        }
        if !entry.file_type().is_some_and(|t| t.is_file()) {
            continue;
        }
        let mut bytes = Vec::new();
        std::fs::File::open(path)?.take(limit + 1).read_to_end(&mut bytes)?;
        let truncated = bytes.len() as u64 > limit;
        if truncated {
            bytes.truncate(limit as usize);
        }
        // A gzipped KL file is read as it decompresses, so a raw-tier copy cannot hide in an archive.
        if bytes.starts_with(&[0x1f, 0x8b]) {
            let mut inflated = Vec::new();
            let res = flate2::read::MultiGzDecoder::new(std::fs::File::open(path)?)
                .take(limit + 1)
                .read_to_end(&mut inflated);
            if res.is_err() {
                hits.push(Hit { path: rel.to_path_buf(), line: 0, label: "corrupt gzip stream".into() });
            }
            if inflated.len() as u64 > limit {
                hits.push(Hit { path: rel.to_path_buf(), line: 0, label: "gzip inflates past the scan limit".into() });
                inflated.truncate(limit as usize);
            }
            inflated.iter_mut().filter(|b| **b == 0).for_each(|b| *b = b'\n');
            bytes = inflated;
        } else if bytes.contains(&0) {
            continue;
        } else if truncated {
            hits.push(Hit { path: rel.to_path_buf(), line: 0, label: "file exceeds scan limit".into() });
        }
        let text = String::from_utf8_lossy(&bytes);
        for (n, line) in text.lines().enumerate() {
            for r in rules.iter().filter(|r| r.re.is_match(line)) {
                hits.push(Hit { path: rel.to_path_buf(), line: n + 1, label: r.label.clone() });
            }
        }
        // Decode JSON unicode escapes (e.g. `"text_tier": "\u0072aw"`) so values cannot bypass raw line matching.
        if name.ends_with(".json") || name.ends_with(".json.gz") {
            if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes)
                && let Some(label) = decoded_hit(&val, rules)
                && !hits.iter().any(|h| h.path == rel && h.label == label)
            {
                hits.push(Hit { path: rel.to_path_buf(), line: 0, label: label.to_string() });
            }
        } else if name.ends_with(".jsonl") || name.ends_with(".jsonl.gz") {
            for (n, line) in text.lines().enumerate() {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(line)
                    && let Some(label) = decoded_hit(&val, rules)
                    && !hits.iter().any(|h| h.path == rel && h.line == n + 1 && h.label == label)
                {
                    hits.push(Hit { path: rel.to_path_buf(), line: n + 1, label: label.to_string() });
                }
            }
        }
    }
    hits.sort_by(|a, b| (&a.path, a.line).cmp(&(&b.path, b.line)));
    Ok(hits)
}

/// The label of the first rule that matches a string or a key anywhere in `v`: JSON escapes are decoded first, so
/// a value cannot hide from a rule the way it can in raw lines.
pub fn decoded_hit<'r>(v: &serde_json::Value, rules: &'r [Rule]) -> Option<&'r str> {
    use serde_json::Value;
    let hit = |s: &str| rules.iter().find(|r| r.re.is_match(s)).map(|r| r.label.as_str());
    match v {
        Value::String(s) => hit(s),
        Value::Array(a) => a.iter().find_map(|x| decoded_hit(x, rules)),
        Value::Object(m) => m.iter().find_map(|(k, x)| {
            hit(k)
                .or_else(|| x.as_str().and_then(|s| hit(&format!("\"{k}\": \"{s}\""))))
                .or_else(|| decoded_hit(x, rules))
        }),
        _ => None,
    }
}

/// The bytes of a shareable JSON file, refused before anything is written (never deleted after) when a decoded
/// string, a key or a serialized line matches a rule: the error is the first hit's label.
pub fn shareable_json(v: &impl serde::Serialize, rules: &[Rule]) -> Result<Vec<u8>, String> {
    let mut bytes = serde_json::to_vec_pretty(v).map_err(|_| "not serializable".to_string())?;
    bytes.push(b'\n');
    let decoded: serde_json::Value = serde_json::from_slice(&bytes).map_err(|_| "not JSON".to_string())?;
    let text = String::from_utf8_lossy(&bytes);
    let line_hit = || text.lines().find_map(|l| rules.iter().find(|r| r.re.is_match(l)).map(|r| r.label.as_str()));
    match decoded_hit(&decoded, rules).or_else(line_hit) {
        Some(label) => Err(label.to_string()),
        None => Ok(bytes),
    }
}

/// The directory `path` is written into holds [`PRIVATE_MARKER`], and `path` is no link out of it: a private-tier
/// file may go there.
pub fn marked(path: &Path) -> bool {
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    dir.join(PRIVATE_MARKER).is_file() && !path.is_symlink()
}

/// Writes a private-tier file, only into a directory that holds [`PRIVATE_MARKER`]; the error names no path.
pub fn write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    refuse_unmarked(path)?;
    std::fs::write(path, bytes)
}

/// As [`write_private`], but never over an existing file: of two runs racing for one path, the second fails.
pub fn create_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    refuse_unmarked(path)?;
    std::io::Write::write_all(&mut std::fs::File::create_new(path)?, bytes)
}

fn refuse_unmarked(path: &Path) -> std::io::Result<()> {
    if marked(path) {
        return Ok(());
    }
    let why = format!("a private-tier file is written only into a directory holding {PRIVATE_MARKER}");
    Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, why))
}

/// 32 random bytes from the operating system: the salt of one export or one attachment, never reused.
pub fn fresh_salt() -> std::io::Result<[u8; 32]> {
    let mut salt = [0u8; 32];
    getrandom::fill(&mut salt).map_err(|_| std::io::Error::other("no system randomness for a salt"))?;
    Ok(salt)
}

/// HMAC-SHA256 of `value` under `salt`, hex: how a hash over raw text, or a private ID, reaches a shared file.
pub fn keyed(salt: &[u8], value: &[u8]) -> String {
    let key = ring::hmac::Key::new(ring::hmac::HMAC_SHA256, salt);
    hex::encode(ring::hmac::sign(&key, value).as_ref())
}

/// `@acknowledged-commit <sha> [why]` lines of the deny file: commits already pushed whose messages match a pattern
/// and are to be reworded when the history is published. Their hits are counted apart, never silently dropped.
pub fn acknowledged_commits(deny: Option<&str>) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for line in deny.unwrap_or_default().lines().map(str::trim).filter(|l| l.starts_with('@')) {
        let mut words = line.split_whitespace();
        match (words.next(), words.next()) {
            (Some("@acknowledged-commit"), Some(sha))
                if sha.len() >= 7 && sha.chars().all(|c| c.is_ascii_hexdigit()) =>
            {
                out.push(sha.to_ascii_lowercase())
            }
            _ => {
                return Err(format!(
                    "unknown directive {line:?} (expected @acknowledged-commit <sha of 7+ hex digits>)"
                ));
            }
        }
    }
    Ok(out)
}

/// What the commit messages gave: the hits, and those in acknowledged commits, listed apart.
#[derive(Debug, Default)]
pub struct History {
    pub hits: Vec<Hit>,
    pub acknowledged: Vec<Hit>,
}

/// Commit messages of every commit that touched `root`: a subtree split publishes them with the code.
pub fn scan_history(root: &Path, rules: &[Rule], acknowledged: &[String]) -> anyhow::Result<History> {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["log", "--format=%H%x00%B%x01", "--", "."])
        .output()?;
    if !out.status.success() {
        anyhow::bail!("git log failed in {}: {}", root.display(), String::from_utf8_lossy(&out.stderr).trim());
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut history = History::default();
    for record in text.split('\u{1}') {
        let Some((sha, message)) = record.trim_start_matches('\n').split_once('\0') else { continue };
        let known = acknowledged.iter().any(|a| sha.starts_with(a.as_str()));
        let short = &sha[..sha.len().min(9)];
        for (n, line) in message.lines().enumerate() {
            for r in rules.iter().filter(|r| r.re.is_match(line)) {
                let hit = Hit { path: PathBuf::from(format!("commit {short}")), line: n + 1, label: r.label.clone() };
                if known { history.acknowledged.push(hit) } else { history.hits.push(hit) }
            }
        }
    }
    Ok(history)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deny_patterns_and_secrets_are_found_by_label_only() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("ok.txt"), "nothing to see\n").unwrap();
        std::fs::write(dir.path().join("notes.md"), "line one\nserver at Example-Internal.lan\n").unwrap();
        // Assembled at run time so this source file does not trip its own scan.
        std::fs::write(dir.path().join("key.pem"), format!("-----BEGIN {} PRIVATE KEY-----\n", "OPENSSH")).unwrap();
        std::fs::create_dir(dir.path().join("target")).unwrap();
        std::fs::write(dir.path().join("target/out.txt"), "example-internal\n").unwrap();
        std::fs::write(dir.path().join(".gitignore"), "/target\n").unwrap();
        let rules = rules(Some("# private hosts\nexample-internal\n")).unwrap();
        let hits = scan(dir.path(), &rules).unwrap();
        let got: Vec<(String, usize, String)> =
            hits.iter().map(|h| (h.path.display().to_string(), h.line, h.label.clone())).collect();
        assert_eq!(
            got,
            vec![
                ("key.pem".into(), 1, "private key block".into()),
                ("notes.md".into(), 2, "deny-file pattern 2".into()),
            ]
        );
    }

    #[test]
    fn ignore_files_do_not_hide_a_file() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(".gitignore"), "*.log\n").unwrap();
        std::fs::write(dir.path().join("run.log"), "example-internal\n").unwrap();
        let hits = scan(dir.path(), &rules(Some("example-internal")).unwrap()).unwrap();
        assert_eq!(hits.len(), 1, "{hits:?}");
    }

    #[test]
    fn commit_messages_that_touched_the_tree_are_scanned() {
        let dir = tempfile::tempdir().unwrap();
        let git = |args: &[&str]| {
            let ok = std::process::Command::new("git")
                .arg("-C")
                .arg(dir.path())
                .args(["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"])
                .args(args)
                .output()
                .unwrap()
                .status
                .success();
            assert!(ok, "git {args:?}");
        };
        git(&["init", "-q"]);
        std::fs::write(dir.path().join("a.txt"), "clean\n").unwrap();
        git(&["add", "a.txt"]);
        git(&["commit", "-q", "-m", "measured on example-internal\n\nbody line"]);
        let deny = "example-internal";
        let h = scan_history(dir.path(), &rules(Some(deny)).unwrap(), &[]).unwrap();
        assert_eq!((h.hits.len(), h.acknowledged.len()), (1, 0), "{h:?}");
        assert!(h.hits[0].path.display().to_string().starts_with("commit "));
        assert_eq!(h.hits[0].line, 1);
        // Acknowledging the commit lists its hit apart; another commit's would still count.
        let sha = h.hits[0].path.display().to_string().trim_start_matches("commit ").to_string();
        let deny = format!("example-internal\n@acknowledged-commit {sha} reworded at publication\n");
        let ack = acknowledged_commits(Some(&deny)).unwrap();
        let h = scan_history(dir.path(), &rules(Some(&deny)).unwrap(), &ack).unwrap();
        assert_eq!((h.hits.len(), h.acknowledged.len()), (0, 1), "{h:?}");
        assert!(acknowledged_commits(Some("@acknowledge-commit abcdef1")).is_err());
        assert!(acknowledged_commits(Some("@acknowledged-commit xyz")).is_err());
    }

    #[test]
    fn the_newer_credential_shapes_match_tokens_but_not_hashes_or_base64() {
        let rules = credential_rules();
        let label = |s: &str| rules.iter().find(|r| r.re.is_match(s)).map(|r| r.label.clone());
        // Assembled at run time so this source file does not trip its own scan.
        let jwt =
            format!("eyJ{}.eyJ{}.{}", "hbGciOiJIUzI1NiJ9", "zdWIiOiIxMjM0NTY3ODkwIn0", "dozjgNryP4J3jVmNHl0w5N_X");
        let tokens = [
            (format!("github_pat_{}", "11ABCDEFG0".repeat(3)), "GitHub fine-grained token"),
            (format!("hf_{}", "aBcD3fGh1j".repeat(4)), "Hugging Face token"),
            (format!("AIza{}abc", "SyB-x_7Q".repeat(4)), "Google API key"),
            (jwt, "JSON web token"),
        ];
        for (token, want) in tokens {
            assert_eq!(label(&format!("key: {token} end")).as_deref(), Some(want), "{token}");
        }
        let hex = "0123456789abcdef".repeat(4);
        let base64 = "U29uZGUgYmFzZTY0IGJsb2IgZm9yIGEgbmVnYXRpdmUgdGVzdCE+/w==";
        let two_segments = format!("eyJ{}.eyJ{}", "a".repeat(12), "b".repeat(12));
        for clean in [hex.clone(), format!("sha256:{hex}"), base64.into(), "hf_hub_download".into(), two_segments] {
            assert_eq!(label(&clean), None, "{clean}");
        }
    }

    #[test]
    fn a_file_name_can_leak_too() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("example-internal.json"), "{}\n").unwrap();
        let hits = scan(dir.path(), &rules(Some("example-internal")).unwrap()).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].line, 0);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_in_a_marked_directory_is_not_written_through() {
        let dir = tempfile::tempdir().unwrap();
        let (private, outside) = (dir.path().join("private"), dir.path().join("outside.json"));
        std::fs::create_dir(&private).unwrap();
        std::fs::write(private.join(PRIVATE_MARKER), "").unwrap();
        std::os::unix::fs::symlink(&outside, private.join("out.json")).unwrap();
        assert!(marked(&private.join("plain.json")) && !marked(&private.join("out.json")));
        assert!(write_private(&private.join("out.json"), b"{}").is_err() && !outside.exists());
    }

    #[test]
    fn gzip_is_read_as_far_as_it_inflates_and_no_further_than_the_limit() {
        use std::io::Write;
        let gz = |bytes: &[u8]| {
            let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
            e.write_all(bytes).unwrap();
            e.finish().unwrap()
        };
        let dir = tempfile::tempdir().unwrap();
        let line = format!("{{\"text_tier\": \"{}\"}}\n", "raw");
        // A tar member: its text between NUL-padded headers.
        let tar = [&[0u8; 512][..], line.as_bytes(), &[0u8; 512]].concat();
        std::fs::write(dir.path().join("a.tar.gz"), gz(&tar)).unwrap();
        // A truncated stream, scanned as far as it inflates.
        let whole = gz(line.repeat(400).as_bytes());
        std::fs::write(dir.path().join("cut.json.gz"), &whole[..whole.len() * 3 / 4]).unwrap();
        // Past the limit: a hit of its own, the part read still scanned.
        let big = [line.as_bytes(), &[b' '; 4096]].concat();
        std::fs::write(dir.path().join("big.gz"), gz(&big)).unwrap();
        let hits = scan_limited(dir.path(), &rules(None).unwrap(), 1024).unwrap();
        for (file, label) in [
            ("a.tar.gz", "raw-tier line"),
            ("cut.json.gz", "raw-tier line"),
            ("big.gz", "raw-tier line"),
            ("big.gz", "gzip inflates past the scan limit"),
        ] {
            assert!(hits.iter().any(|h| h.path == Path::new(file) && h.label == label), "{file} {label}: {hits:?}");
        }
    }

    #[test]
    fn json_quoted_bearer_and_api_key_headers_are_caught() {
        let dir = tempfile::tempdir().unwrap();
        let json_sample =
            format!("{{\"Authorization\": \"Bearer {}\", \"x-api-key\": \"{}\"}}\n", "A".repeat(28), "B".repeat(28));
        std::fs::write(dir.path().join("headers.json"), json_sample).unwrap();
        let hits = scan(dir.path(), &rules(None).unwrap()).unwrap();
        assert!(hits.iter().any(|h| h.label == "bearer credential"), "{hits:?}");
        assert!(hits.iter().any(|h| h.label == "API key header"), "{hits:?}");
    }
}
