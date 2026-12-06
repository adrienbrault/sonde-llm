//! Files the profile depends on: declared fixtures (with an optional SHA-256), the local tokenizer and the chat
//! template. A missing, unreadable or changed file shows up here, before a serving daily is stopped.

use std::io::Read;
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::schema::{Findings, Status, TargetProfile};

pub fn run(f: &mut Findings, profile: &TargetProfile) {
    for (i, fx) in profile.fixtures.iter().enumerate() {
        let (status, detail) = fixture(&profile.resolve(&fx.path), fx.sha256.as_deref());
        f.add(&format!("fixture.{}", i + 1), "N10", status, detail)
            .at(declared_at(profile, &fx.path))
            .fix("Restore the file, or declare the new sha256 once its content is verified.");
    }
    if let Some(p) = &profile.tokenizer {
        let (status, detail) = tokenizer(&profile.resolve(p));
        f.add("tokenizer", "N13", status, detail)
            .at(declared_at(profile, p))
            .fix("Point profile tokenizer at the model's tokenizer.json.");
    }
    if let Some(p) = &profile.chat_template {
        let (status, detail) = chat_template(&profile.resolve(p));
        f.add("chat-template", "N05", status, detail)
            .at(declared_at(profile, p))
            .fix("Point profile chat_template at the Jinja template the server renders.");
    }
}

/// The profile line that names `path`, so a finding points where the declaration can be fixed.
fn declared_at(profile: &TargetProfile, path: &Path) -> String {
    let needle = path.display().to_string();
    let line = std::fs::read_to_string(&profile.source)
        .ok()
        .and_then(|t| t.lines().position(|l| l.contains(&needle)))
        .map_or(1, |i| i + 1);
    format!("{}:{line}", profile.source)
}

fn fixture(path: &Path, sha256: Option<&str>) -> (Status, String) {
    let shown = path.display();
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(e) => return (Status::Fail, format!("{shown}: {e}")),
    };
    if meta.is_dir() {
        return match (sha256, std::fs::read_dir(path)) {
            (Some(_), _) => (Status::Fail, format!("{shown} is a directory; a sha256 needs a file")),
            (None, Ok(_)) => (Status::Pass, format!("{shown}: readable directory")),
            (None, Err(e)) => (Status::Fail, format!("{shown}: {e}")),
        };
    }
    let Some(want) = sha256 else {
        return match std::fs::File::open(path).and_then(|mut f| f.read(&mut [0u8; 1])) {
            Ok(_) => (Status::Pass, format!("{shown}: readable, {} bytes", meta.len())),
            Err(e) => (Status::Fail, format!("{shown}: {e}")),
        };
    };
    let want = want.trim().trim_start_matches("sha256:").to_ascii_lowercase();
    if want.len() != 64 || !want.chars().all(|c| c.is_ascii_hexdigit()) {
        return (Status::Fail, format!("declared sha256 {want:?} is not 64 hex digits"));
    }
    match sha256_file(path) {
        Ok(got) if got == want => (Status::Pass, format!("{shown}: sha256 matches")),
        Ok(got) => (Status::Fail, format!("{shown}: sha256 {got} differs from the declared {want}")),
        Err(e) => (Status::Fail, format!("{shown}: {e}")),
    }
}

fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            return Ok(hex::encode(hasher.finalize()));
        }
        hasher.update(&buf[..n]);
    }
}

/// The exact path the check layer loads: a tokenizer that does not load there fails here too.
fn tokenizer(path: &Path) -> (Status, String) {
    let shown = path.display();
    if let Err(e) = std::fs::File::open(path).and_then(|mut f| f.read(&mut [0u8; 1])) {
        return (Status::Fail, format!("{shown}: {e}"));
    }
    if !cfg!(feature = "tokenizer") {
        return (Status::Warn, format!("{shown}: readable; not parsed (built without the tokenizer feature)"));
    }
    if crate::tokenize::loads(path) {
        (Status::Pass, format!("{shown}: loads as a HuggingFace tokenizer"))
    } else {
        (Status::Fail, format!("{shown}: does not load as a HuggingFace tokenizer.json"))
    }
}

fn chat_template(path: &Path) -> (Status, String) {
    let shown = path.display();
    match std::fs::read_to_string(path) {
        Err(e) => (Status::Fail, format!("{shown}: {e}")),
        // A template with no Jinja markup cannot render the conversation.
        Ok(t) if !t.contains("{{") && !t.contains("{%") => {
            (Status::Fail, format!("{shown}: no Jinja markup ({{{{ }}}} or {{% %}})"))
        }
        Ok(t) => (Status::Pass, format!("{shown}: readable Jinja template, {} bytes", t.len())),
    }
}
