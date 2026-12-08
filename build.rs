//! Embeds the exact build as `SONDE_LLM_BUILD`, so a receipt names the code that measured it, not only the crate
//! version: `SONDE_LLM_BUILD` from the environment when set (a Docker build gets no `.git`), else the checkout's short
//! commit with `-dirty` when the binary's inputs have uncommitted changes, else `unknown`. Building never needs git.
//!
//! The rerun set holds only paths that exist (cargo reruns the script, and so recompiles the crate, on every build
//! while a watched path is missing) and never the index, so staging or committing other files rebuilds nothing.

use std::path::{Path, PathBuf};
use std::process::Command;

/// What the binary is built from: a change elsewhere (docs, tests) leaves the build clean.
const INPUTS: &[&str] = &["src", "assets", "needs.json", "build.rs", "Cargo.toml", "Cargo.lock"];

fn main() {
    println!("cargo:rerun-if-env-changed=SONDE_LLM_BUILD");
    let dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    for input in INPUTS.iter().filter(|i| dir.join(i).exists()) {
        println!("cargo:rerun-if-changed={input}");
    }
    let build = match std::env::var("SONDE_LLM_BUILD") {
        Ok(v) if !v.trim().is_empty() => v.trim().to_string(),
        _ => from_git(&dir).unwrap_or_else(|| "unknown".into()),
    };
    println!("cargo:rustc-env=SONDE_LLM_BUILD={build}");
}

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    // --no-optional-locks: `status` must not refresh the index behind a concurrent git command.
    let out = Command::new("git").arg("--no-optional-locks").arg("-C").arg(dir).args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Watches `path` when it exists.
fn watch(path: &Path) -> bool {
    let exists = path.exists();
    if exists {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    exists
}

fn from_git(dir: &Path) -> Option<String> {
    // Only this package's own repository: a copy vendored or unpacked inside another repository is `unknown`, not
    // that repository's commit.
    let top = git(dir, &["rev-parse", "--show-toplevel"])?;
    if Path::new(&top).canonicalize().ok()? != dir.canonicalize().ok()? {
        return None;
    }
    let commit = git(dir, &["rev-parse", "--short=7", "HEAD"]).filter(|c| !c.is_empty())?;
    // Every move of HEAD (commit, amend, reset, checkout, pull) rewrites HEAD or appends to its reflog; edits to the
    // inputs are watched above. Without a reflog, the loose branch ref stands in when there is one.
    if let Some(git_dir) = git(dir, &["rev-parse", "--absolute-git-dir"]) {
        let git_dir = Path::new(&git_dir);
        watch(&git_dir.join("HEAD"));
        if !watch(&git_dir.join("logs").join("HEAD"))
            && let Some(branch) = git(dir, &["symbolic-ref", "-q", "HEAD"])
            && let Some(loose) = git(dir, &["rev-parse", "--path-format=absolute", "--git-path", &branch])
        {
            watch(Path::new(&loose));
        }
    }
    let mut status = vec!["status", "--porcelain", "--untracked-files=no", "--"];
    status.extend(INPUTS);
    let dirty = git(dir, &status).is_none_or(|s| !s.is_empty());
    Some(if dirty { format!("{commit}-dirty") } else { commit })
}
