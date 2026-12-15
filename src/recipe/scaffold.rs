//! `sonde-llm recipe init`: a new public recipe repository with the README in its fixed section order and the
//! managed blocks `render --readme` fills, the agents' working agreement, a staged Dockerfile, the MIT licence, the
//! third-party table, an empty source inventory, the host settings template, and the two reference pages the README
//! points to (docs/CHECKPOINT.md, docs/CONFIGURATION.md). The Dockerfile, the host settings template and
//! patches/README.md start with an MIT `SPDX-License-Identifier` header. Text still to write is marked `_To write`,
//! which `recipe lint` reports until it is replaced.

use std::path::{Path, PathBuf};

use super::spdx;
use crate::init::Engine;

const README: &str = include_str!("../../assets/recipe/README.md");
const CLAUDE: &str = include_str!("../../assets/recipe/CLAUDE.md");
const THIRD_PARTY: &str = include_str!("../../assets/recipe/THIRD_PARTY.md");
const DOCKERFILE: &str = include_str!("../../assets/recipe/Dockerfile");
const LICENSE: &str = include_str!("../../assets/recipe/LICENSE");
const HOST_ENV: &str = include_str!("../../assets/recipe/host.env.example");
const GITIGNORE: &str = include_str!("../../assets/recipe/gitignore");
const PATCHES: &str = include_str!("../../assets/recipe/patches-README.md");
const CHECKPOINT: &str = include_str!("../../assets/recipe/docs-CHECKPOINT.md");
const CONFIGURATION: &str = include_str!("../../assets/recipe/docs-CONFIGURATION.md");

/// What `recipe init` needs to know.
#[derive(Debug, Clone)]
pub struct Options {
    /// The README title, e.g. `<model> on <hardware>`.
    pub name: String,
    /// The copyright holder in LICENSE.
    pub author: String,
    pub year: i32,
    pub engine: Engine,
    /// The engine image repository (no tag or digest); default the engine's public image.
    pub image: Option<String>,
    pub force: bool,
}

/// The files written, relative to the repository root, in the order they are written. `AGENTS.md` is a symlink to
/// `CLAUDE.md` and not listed.
pub const FILES: [&str; 11] = [
    "README.md",
    "CLAUDE.md",
    "THIRD_PARTY.md",
    spdx::INVENTORY,
    "LICENSE",
    "Dockerfile",
    "patches/README.md",
    "docs/CHECKPOINT.md",
    "docs/CONFIGURATION.md",
    "scripts/host.env.example",
    ".gitignore",
];

/// The files' contents, in [`FILES`] order.
pub fn render(o: &Options) -> Result<Vec<(&'static str, String)>, String> {
    for (what, v) in [("--name", &o.name), ("--author", &o.author)] {
        if v.trim().is_empty() || v.contains(['\n', '\r']) {
            return Err(format!("{what} must be one non-empty line"));
        }
    }
    let image = o.image.clone().unwrap_or_else(|| o.engine.default_image().to_string());
    if image.trim().is_empty() || image.chars().any(char::is_whitespace) {
        return Err(format!("--image {image:?} must be a non-empty image repository without whitespace"));
    }
    if image.contains('@') || image.rsplit('/').next().is_some_and(|last| last.contains(':')) {
        return Err(format!("--image {image:?} is a repository: leave the tag and digest to the Dockerfile"));
    }
    let check = match o.engine {
        Engine::Vllm => {
            "python3 -c \"import importlib.metadata as m, torch, vllm; print('vllm', m.version('vllm'), 'torch', \
             torch.__version__, 'cuda', torch.version.cuda)\""
        }
        Engine::Tabby => {
            "python3 -c \"import importlib.metadata as m, torch, exllamav3; print('exllamav3', \
             m.version('exllamav3'), 'torch', torch.__version__, 'cuda', torch.version.cuda)\""
        }
    };
    let year = o.year.to_string();
    let vars: [(&str, &str); 5] = [
        ("{{name}}", o.name.trim()),
        ("{{author}}", o.author.trim()),
        ("{{year}}", &year),
        ("{{engine_image}}", &image),
        ("{{engine_check}}", check),
    ];
    let fill = |t: &str| vars.iter().fold(t.to_string(), |acc, (k, v)| acc.replace(k, v));
    let inventory = spdx::empty_inventory();
    let texts = [
        README,
        CLAUDE,
        THIRD_PARTY,
        &inventory,
        LICENSE,
        DOCKERFILE,
        PATCHES,
        CHECKPOINT,
        CONFIGURATION,
        HOST_ENV,
        GITIGNORE,
    ];
    let out: Vec<(&'static str, String)> = FILES.iter().copied().zip(texts.iter().map(|t| fill(t))).collect();
    if let Some((f, _)) = out.iter().find(|(_, t)| t.contains("{{")) {
        return Err(format!("{f}: a template placeholder was left unfilled"));
    }
    Ok(out)
}

/// Writes the scaffold into `dir` (created if missing). Refuses, before writing anything, when any of its files
/// (or AGENTS.md) already exists, unless `force`.
pub fn write(dir: &Path, o: &Options) -> Result<Vec<PathBuf>, String> {
    let files = render(o)?;
    let agents = dir.join("AGENTS.md");
    if !o.force {
        let existing: Vec<String> = FILES
            .iter()
            .map(|f| dir.join(f))
            .chain([agents.clone()])
            .filter(|p| p.symlink_metadata().is_ok())
            .map(|p| p.display().to_string())
            .collect();
        if !existing.is_empty() {
            return Err(format!("{} already exist: pass --force to overwrite them", existing.join(", ")));
        }
    }
    let mut written = Vec::new();
    for (rel, text) in &files {
        let path = dir.join(rel);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        written.push(path);
    }
    if agents.symlink_metadata().is_ok() {
        std::fs::remove_file(&agents).map_err(|e| format!("{}: {e}", agents.display()))?;
    }
    link_agents(&agents)?;
    written.push(agents);
    Ok(written)
}

#[cfg(unix)]
fn link_agents(agents: &Path) -> Result<(), String> {
    std::os::unix::fs::symlink("CLAUDE.md", agents).map_err(|e| format!("{}: {e}", agents.display()))
}

#[cfg(not(unix))]
fn link_agents(agents: &Path) -> Result<(), String> {
    let claude = agents.with_file_name("CLAUDE.md");
    std::fs::copy(&claude, agents).map(|_| ()).map_err(|e| format!("{}: {e}", agents.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(engine: Engine) -> Options {
        Options {
            name: "Example-Model on two GPUs".into(),
            author: "Example Author".into(),
            year: 2026,
            engine,
            image: None,
            force: false,
        }
    }

    #[test]
    fn every_placeholder_is_filled_for_both_engines() {
        for e in [Engine::Vllm, Engine::Tabby] {
            let files = render(&opts(e)).unwrap();
            assert_eq!(files.len(), FILES.len());
            assert!(files.iter().all(|(_, t)| !t.contains("{{")));
        }
        let mut o = opts(Engine::Vllm);
        o.image = Some("repo/image:tag".into());
        assert!(render(&o).unwrap_err().contains("is a repository"));
        o.image = Some("localhost:5000/repo/image".into());
        assert!(render(&o).is_ok());
    }
}
