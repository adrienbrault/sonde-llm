//! Bake: stage the finished files into the recipe's build context and build it once. The image ID that comes
//! out is what gets qualified, promoted and published.

use std::path::{Component, Path, PathBuf};

use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{Docker, LONG, is_digest};

pub const BAKE_SCHEMA: &str = "sonde-llm/bake/v1";

#[derive(Debug, Clone, Default)]
pub struct BakeOptions {
    pub context: PathBuf,
    /// Default: `<context>/Dockerfile`.
    pub dockerfile: Option<PathBuf>,
    pub tag: String,
    pub platform: Option<String>,
    pub build_args: Vec<(String, String)>,
    /// (source file, destination relative to the context) copied in before the build.
    pub stage: Vec<(PathBuf, PathBuf)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BakeRecord {
    pub schema: String,
    pub tag: String,
    pub image_id: String,
    pub dockerfile_sha256: String,
    /// sha256 of every staged file, by destination.
    pub staged: Vec<(String, String)>,
    pub built_utc: String,
}

fn sha256_file(p: &Path) -> anyhow::Result<String> {
    let bytes = std::fs::read(p).with_context(|| format!("cannot read {}", p.display()))?;
    Ok(hex::encode(Sha256::digest(&bytes)))
}

/// A destination must stay inside the context: relative, no `..`.
fn inside(dest: &Path) -> bool {
    !dest.as_os_str().is_empty() && dest.components().all(|c| matches!(c, Component::Normal(_)))
}

pub async fn bake(docker: &Docker<'_>, o: &BakeOptions) -> anyhow::Result<BakeRecord> {
    if docker.ssh_host.is_some() {
        bail!(
            "release bake cannot use --ssh-host because the build context and Dockerfile are local; \
             use --docker-host ssh://<host> or --docker-context instead (or run bake on the remote host)"
        );
    }
    let dockerfile = o.dockerfile.clone().unwrap_or_else(|| o.context.join("Dockerfile"));
    let dockerfile_sha256 = sha256_file(&dockerfile)?;
    let canon_ctx =
        o.context.canonicalize().with_context(|| format!("cannot resolve build context {}", o.context.display()))?;
    let mut staged = Vec::new();
    for (src, dest) in &o.stage {
        if !inside(dest) {
            bail!("stage destination {} must be a relative path inside the context", dest.display());
        }
        // Reject symlinks anywhere along the staged path so copying cannot escape the build context.
        let mut walk = o.context.clone();
        for comp in dest.components() {
            walk.push(comp);
            if let Ok(meta) = std::fs::symlink_metadata(&walk)
                && meta.file_type().is_symlink()
            {
                bail!("stage destination {} traverses a symlink at {}", dest.display(), walk.display());
            }
        }
        let to = o.context.join(dest);
        if let Some(dir) = to.parent() {
            std::fs::create_dir_all(dir)?;
            let canon_dir = dir.canonicalize().with_context(|| format!("cannot resolve {}", dir.display()))?;
            if !canon_dir.starts_with(&canon_ctx) {
                bail!("stage destination {} resolves outside the build context", dest.display());
            }
        }
        std::fs::copy(src, &to).with_context(|| format!("cannot stage {} -> {}", src.display(), to.display()))?;
        staged.push((dest.display().to_string(), sha256_file(&to)?));
    }
    let iid = tempfile::NamedTempFile::new()?;
    let iid_path = iid.path().to_string_lossy().into_owned();
    let df = dockerfile.to_string_lossy().into_owned();
    let ctx = o.context.to_string_lossy().into_owned();
    let mut args: Vec<String> = ["build", "-t", &o.tag, "-f", &df, "--iidfile", &iid_path].map(String::from).to_vec();
    if let Some(p) = &o.platform {
        args.extend(["--platform".into(), p.clone()]);
    }
    for (k, v) in &o.build_args {
        args.extend(["--build-arg".into(), format!("{k}={v}")]);
    }
    args.push(ctx);
    docker.run(&args.iter().map(String::as_str).collect::<Vec<_>>(), LONG).await?;
    let image_id = std::fs::read_to_string(iid.path())?.trim().to_string();
    if !is_digest(&image_id) {
        bail!("docker build did not report an image ID");
    }
    // The tag must resolve to what was just built, or a concurrent build raced us.
    let tagged = docker.image_id(&o.tag).await?;
    if tagged != image_id {
        bail!("{} resolves to {tagged}, not the image just built ({image_id})", o.tag);
    }
    Ok(BakeRecord {
        schema: BAKE_SCHEMA.into(),
        tag: o.tag.clone(),
        image_id,
        dockerfile_sha256,
        staged,
        built_utc: chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::release::fake::Fake;

    #[test]
    fn stage_destinations_stay_inside() {
        assert!(inside(Path::new("patches/a.py")));
        assert!(!inside(Path::new("../a.py")));
        assert!(!inside(Path::new("/etc/a")));
        assert!(!inside(Path::new("")));
    }

    #[tokio::test]
    async fn bake_stages_builds_and_checks_the_tag() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Dockerfile"), "FROM scratch\nCOPY patches/ /p/\n").unwrap();
        let src = dir.path().join("fix.py");
        std::fs::write(&src, "print('fixed')\n").unwrap();
        let id = format!("sha256:{}", "b".repeat(64));
        let calls = std::sync::Mutex::new(Vec::new());
        let runner = crate::release::fake::FnRunner(|argv: &[String], timeout| {
            calls.lock().unwrap().push((argv.join(" "), timeout));
            if argv.iter().any(|a| a == "build") {
                let i = argv.iter().position(|a| a == "--iidfile").unwrap();
                std::fs::write(&argv[i + 1], &id).unwrap();
                return Ok(String::new());
            }
            Ok(format!("{id}\n"))
        });
        let docker = Docker { runner: &runner, target: vec!["--context".into(), "builder".into()], ssh_host: None };
        let o = BakeOptions {
            context: dir.path().into(),
            tag: "example/recipe:dev".into(),
            build_args: vec![("BASE".into(), "x".into())],
            stage: vec![(src, "patches/fix.py".into())],
            ..Default::default()
        };
        let rec = bake(&docker, &o).await.unwrap();
        assert_eq!(rec.image_id, id);
        assert_eq!(rec.staged[0].0, "patches/fix.py");
        assert!(dir.path().join("patches/fix.py").exists());
        let calls = calls.into_inner().unwrap();
        assert!(calls[0].0.starts_with("docker --context builder build -t example/recipe:dev"), "{calls:?}");
        assert!(calls[0].0.contains("--build-arg BASE=x"), "{calls:?}");
        assert_eq!(calls[0].1, LONG, "a build gets hours");
        assert!(calls[1].0.contains("image inspect"), "{calls:?}");
        assert_eq!(calls[1].1, crate::release::QUICK);
    }

    #[tokio::test]
    async fn bake_refuses_an_escaping_stage_path() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Dockerfile"), "FROM scratch\n").unwrap();
        let fake = Fake::default();
        let docker = Docker { runner: &fake, target: vec![], ssh_host: None };
        let o = BakeOptions {
            context: dir.path().into(),
            tag: "example/recipe:dev".into(),
            stage: vec![(dir.path().join("Dockerfile"), "../x".into())],
            ..Default::default()
        };
        assert!(bake(&docker, &o).await.is_err());
        assert!(fake.calls().is_empty(), "nothing built");
    }

    #[tokio::test]
    async fn bake_refuses_ssh_host() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Dockerfile"), "FROM scratch\n").unwrap();
        let fake = Fake::default();
        let docker = Docker { runner: &fake, target: vec![], ssh_host: Some("builder".into()) };
        let o = BakeOptions { context: dir.path().into(), tag: "example/recipe:dev".into(), ..Default::default() };
        let err = bake(&docker, &o).await.unwrap_err().to_string();
        assert!(err.contains("--ssh-host") && err.contains("--docker-host"), "{err}");
        assert!(fake.calls().is_empty(), "nothing built");
    }
}
