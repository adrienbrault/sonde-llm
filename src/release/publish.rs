//! Publish: tag the qualified image ID with a date and `latest`, push both from the credential-holding engine, and
//! record the registry digest. The ID is checked on that engine first, so a rebuilt look-alike is never pushed.

use anyhow::bail;
use serde::{Deserialize, Serialize};

use super::manifest::Manifest;
use super::waiver::Waiver;
use super::{Docker, LONG, QUICK, is_digest};

pub const PUBLISH_SCHEMA: &str = "sonde-llm/publish/v1";

#[derive(Debug, Clone)]
pub struct PublishOptions {
    /// The qualified image ID (`sha256:...`).
    pub image_id: String,
    /// Repository without a tag, e.g. `ghcr.io/org/recipe`.
    pub repo: String,
    /// Dated tag, `YYYY-MM-DD` (UTC) by default.
    pub date_tag: String,
    pub latest: bool,
    /// Tag and verify, but do not push.
    pub dry_run: bool,
    /// The release manifest published (already compared with the qualifying receipt's), listed in the record.
    pub manifest: Option<Manifest>,
    /// The waivers the qualification used, listed in the record.
    pub waivers: Vec<Waiver>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PublishRecord {
    pub schema: String,
    pub image_id: String,
    pub tags: Vec<String>,
    /// `repo@sha256:...` after the push; None on a dry run.
    pub repo_digest: Option<String>,
    pub pushed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest: Option<Manifest>,
    /// The FAIL rows of the qualifying receipt a human waived for this publication, with their reasons.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub waivers: Vec<Waiver>,
}

pub fn today_utc() -> String {
    chrono::Utc::now().format("%Y-%m-%d").to_string()
}

pub async fn publish(docker: &Docker<'_>, o: &PublishOptions) -> anyhow::Result<PublishRecord> {
    if !is_digest(&o.image_id) {
        bail!("{} is not an image ID (sha256:...)", o.image_id);
    }
    if o.repo.contains('@') || o.repo.rsplit('/').next().is_some_and(|last| last.contains(':')) {
        bail!("{} must be a repository without a tag or digest", o.repo);
    }
    if o.date_tag.is_empty()
        || o.date_tag.len() > 128
        || !o.date_tag.as_bytes()[0].is_ascii_alphanumeric() && o.date_tag.as_bytes()[0] != b'_'
        || !o.date_tag.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
    {
        bail!("{} is not a valid Docker tag", o.date_tag);
    }
    let found = docker.image_id(&o.image_id).await?;
    if found != o.image_id {
        bail!("the engine resolves {} to {found}", o.image_id);
    }
    let mut tags = vec![format!("{}:{}", o.repo, o.date_tag)];
    if o.latest {
        tags.push(format!("{}:latest", o.repo));
    }
    for t in &tags {
        docker.run(&["tag", &o.image_id, t], QUICK).await?;
        let now = docker.image_id(t).await?;
        if now != o.image_id {
            bail!("{t} resolves to {now} after tagging, not {}", o.image_id);
        }
    }
    if o.dry_run {
        return Ok(PublishRecord {
            schema: PUBLISH_SCHEMA.into(),
            image_id: o.image_id.clone(),
            tags,
            repo_digest: None,
            pushed: false,
            manifest: o.manifest.clone(),
            waivers: o.waivers.clone(),
        });
    }
    for t in &tags {
        docker.run(&["push", t], LONG).await?;
    }
    let prefix = format!("{}@", o.repo);
    let mut repo_digest: Option<String> = None;
    for t in &tags {
        let digests = docker.run(&["image", "inspect", "--format", "{{json .RepoDigests}}", t], QUICK).await?;
        let digests: Vec<String> = serde_json::from_str(digests.trim()).unwrap_or_default();
        let found = digests.into_iter().find(|d| d.starts_with(&prefix));
        match (&repo_digest, found) {
            (_, None) => bail!("pushed {t}, but no {prefix}sha256 digest is recorded on the engine"),
            (None, Some(d)) => repo_digest = Some(d),
            (Some(prev), Some(curr)) if prev != &curr => {
                bail!("pushed tags resolved to different digests: {prev} vs {curr} ({t})");
            }
            (Some(_), Some(_)) => {}
        }
    }
    Ok(PublishRecord {
        schema: PUBLISH_SCHEMA.into(),
        image_id: o.image_id.clone(),
        tags,
        repo_digest,
        pushed: true,
        manifest: o.manifest.clone(),
        waivers: o.waivers.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::release::fake::Fake;

    fn opts(id: &str) -> PublishOptions {
        PublishOptions {
            image_id: id.into(),
            repo: "ghcr.io/example/recipe".into(),
            date_tag: "2026-12-03".into(),
            latest: true,
            dry_run: false,
            manifest: None,
            waivers: Vec::new(),
        }
    }

    #[tokio::test]
    async fn pushes_the_qualified_id_under_both_tags() {
        let id = format!("sha256:{}", "c".repeat(64));
        let repo_digest = format!("ghcr.io/example/recipe@sha256:{}", "d".repeat(64));
        let fake = Fake::default()
            .on(&["{{json .RepoDigests}}"], Ok(&format!("[\"{repo_digest}\"]")))
            .on(&["{{.Id}}"], Ok(&format!("{id}\n")));
        let docker = Docker { runner: &fake, target: vec!["-H".into(), "ssh://builder".into()], ssh_host: None };
        let rec = publish(&docker, &opts(&id)).await.unwrap();
        assert_eq!(rec.repo_digest.as_deref(), Some(repo_digest.as_str()));
        let calls = fake.calls.lock().unwrap().clone();
        let pushes: Vec<_> = calls.iter().filter(|(c, _)| c.contains(" push ")).collect();
        assert_eq!(pushes.len(), 2, "{calls:?}");
        assert!(calls.iter().all(|(c, _)| c.starts_with("docker -H ssh://builder ")), "{calls:?}");
        // Every step has a deadline: hours for a push, a minute for the rest.
        assert!(calls.iter().all(|(c, t)| *t == if c.contains(" push ") { LONG } else { QUICK }), "{calls:?}");
    }

    #[tokio::test]
    async fn a_different_image_on_the_engine_is_never_pushed() {
        let id = format!("sha256:{}", "c".repeat(64));
        let other = format!("sha256:{}", "e".repeat(64));
        let fake = Fake::default().on(&["{{.Id}}"], Ok(&format!("{other}\n")));
        let docker = Docker { runner: &fake, target: vec![], ssh_host: None };
        assert!(publish(&docker, &opts(&id)).await.is_err());
        assert!(fake.calls().iter().all(|c| !c.contains(" push ") && !c.contains(" tag ")));
    }

    #[tokio::test]
    async fn a_docker_failure_between_the_two_tags_pushes_nothing() {
        let id = format!("sha256:{}", "c".repeat(64));
        let fake = Fake::default()
            .on(&["tag", "ghcr.io/example/recipe:latest"], Err("Cannot connect to the Docker daemon"))
            .on(&["{{.Id}}"], Ok(&format!("{id}\n")));
        let docker = Docker { runner: &fake, target: vec![], ssh_host: None };
        let err = publish(&docker, &opts(&id)).await.unwrap_err();
        assert!(format!("{err:#}").contains("Docker daemon"), "{err:#}");
        let calls = fake.calls();
        assert!(calls.contains(&format!("docker tag {id} ghcr.io/example/recipe:2026-12-03")), "{calls:?}");
        assert!(calls.iter().all(|c| !c.contains(" push ")), "{calls:?}");
    }

    #[tokio::test]
    async fn tags_in_the_repository_are_refused() {
        let id = format!("sha256:{}", "c".repeat(64));
        let fake = Fake::default();
        let docker = Docker { runner: &fake, target: vec![], ssh_host: None };
        let mut o = opts(&id);
        o.repo = "ghcr.io/example/recipe:latest".into();
        assert!(publish(&docker, &o).await.is_err());
        assert!(fake.calls().is_empty());
        // A registry port is not a tag: validation passes and the engine is consulted.
        o.repo = "localhost:5000/recipe".into();
        let _ = publish(&docker, &o).await;
        assert!(!fake.calls().is_empty());
    }

    #[tokio::test]
    async fn ssh_host_runs_docker_over_ssh_with_remote_credentials() {
        let id = format!("sha256:{}", "c".repeat(64));
        let repo_digest = format!("ghcr.io/example/recipe@sha256:{}", "d".repeat(64));
        let fake = Fake::default()
            .on(&["ssh", "builder"], Ok(&format!("[\"{repo_digest}\"]")));
        let runner = crate::release::fake::FnRunner(|argv: &[String], _| {
            let joined = argv.join(" ");
            assert_eq!(argv[0], "ssh");
            assert_eq!(argv[1], "builder");
            if joined.contains("{{.Id}}") {
                Ok(format!("{id}\n"))
            } else if joined.contains("{{json .RepoDigests}}") {
                Ok(format!("[\"{repo_digest}\"]\n"))
            } else {
                Ok(String::new())
            }
        });
        let _ = fake;
        let docker = Docker { runner: &runner, target: vec![], ssh_host: Some("builder".into()) };
        let rec = publish(&docker, &opts(&id)).await.unwrap();
        assert!(rec.pushed);
        assert_eq!(rec.repo_digest.as_deref(), Some(repo_digest.as_str()));
    }
}
