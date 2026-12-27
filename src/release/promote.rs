//! Promote: point the serving unit at a qualified digest by swapping its pin file atomically (and, with a release
//! manifest, the manifest pin the unit reads its checkpoint and flags from), restart it, wait for health, check the
//! container runs that image, verify, and put the previous pins back (or remove a pin when there was none) and
//! restart again if anything fails. The two pins move together: a manifest pin that cannot be written puts the
//! image pin back before anything restarts, and a rollback restores both.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};

use super::manifest::Manifest;
use super::waiver::Waiver;
use super::{Docker, QUICK, is_digest, is_pinned};
use crate::http::{Client, Deadline};
use crate::schema::{GateReport, Status};

pub const PROMOTE_SCHEMA: &str = "sonde-llm/promote/v1";

#[derive(Debug, Clone)]
pub struct PromoteOptions {
    /// File the serving unit reads its image reference from.
    pub pin_file: PathBuf,
    /// Digest-pinned reference (`name@sha256:...` or an image ID).
    pub image: String,
    /// Argv that restarts the serving unit (no shell).
    pub restart: Vec<String>,
    /// A restart still running after this is killed and counts as a failed cutover.
    pub restart_timeout: Duration,
    pub health_timeout: Duration,
    /// Container the unit runs; after the restart it must run the promoted image. None leaves that unverified.
    pub container: Option<String>,
    /// The release manifest promoted (already compared with the qualifying receipt's), listed in the record.
    pub manifest: Option<Manifest>,
    /// File the serving unit (or its host wrapper) reads the manifest from; needs `manifest`.
    pub manifest_pin: Option<PathBuf>,
    /// The waivers the qualification used, listed in the record.
    pub waivers: Vec<Waiver>,
    /// On failure, restore the previous pin file(s) without restarting the serving unit.
    pub no_rollback: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromoteRecord {
    pub schema: String,
    pub image: String,
    /// The pin before the cutover; None when there was no pin file.
    pub previous: Option<String>,
    /// `promoted`, `rolled-back`, `rolled-back-no-restart` or `rollback-failed`.
    pub outcome: String,
    pub verify_status: Option<Status>,
    pub detail: String,
    /// The release manifest promoted, when one was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest: Option<Manifest>,
    /// The file the manifest was pinned to; None when the manifest was only compared (no manifest pin).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_pin: Option<PathBuf>,
    /// The manifest pin before the cutover (its JSON, or its text when it is not JSON); None when there was no such
    /// file, or no manifest pin (`manifest_pin` tells which).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_manifest: Option<serde_json::Value>,
    /// The FAIL rows of the qualifying receipt a human waived for this promotion, with their reasons.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub waivers: Vec<Waiver>,
}

/// Write-then-rename in the same directory, so a reader sees the old pin or the new one, never half of either.
/// The pin keeps its mode (a new one is 0644 on unix): the unit may read it as another user.
pub fn write_pin(path: &Path, value: &str) -> anyhow::Result<()> {
    write_pin_bytes(path, format!("{value}\n").as_bytes())
}

/// [`write_pin`] of exact bytes: a restored pin is the previous file byte for byte.
pub fn write_pin_bytes(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(dir).with_context(|| format!("cannot write in {}", dir.display()))?;
    match std::fs::metadata(path) {
        Ok(m) => {
            // Owner and group too: a root promote must leave a service-owned pin readable by the service.
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                let t = tmp.as_file().metadata()?;
                if (t.uid(), t.gid()) != (m.uid(), m.gid()) {
                    std::os::unix::fs::fchown(tmp.as_file(), Some(m.uid()), Some(m.gid()))
                        .with_context(|| format!("cannot give the new pin the owner of {}", path.display()))?;
                }
            }
            tmp.as_file().set_permissions(m.permissions())?
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                tmp.as_file().set_permissions(std::fs::Permissions::from_mode(0o644))?;
            }
        }
        Err(e) => return Err(e).with_context(|| format!("cannot read the mode of {}", path.display())),
    }
    tmp.write_all(bytes)?;
    tmp.as_file().sync_all()?;
    tmp.persist(path).with_context(|| format!("cannot replace {}", path.display()))?;
    Ok(())
}

/// Polls /models until it answers 200 or `timeout` passes, on a deadline of its own: a rollback must not inherit
/// the budget a slow verify used up.
pub async fn wait_healthy(client: &Client, timeout: Duration) -> anyhow::Result<()> {
    let deadline = Deadline::after(timeout.as_secs_f64());
    let client = client.scoped(deadline);
    loop {
        if let Ok((200, _)) = client.get("/models", false).await {
            return Ok(());
        }
        let left = deadline.remaining_s();
        if left <= 0.0 {
            bail!("listener not healthy within {timeout:?}");
        }
        tokio::time::sleep(Duration::from_secs_f64(left.min(2.0))).await;
    }
}

async fn restart(docker: &Docker<'_>, client: &Client, o: &PromoteOptions) -> anyhow::Result<()> {
    docker.runner.run(&o.restart, o.restart_timeout).await?;
    wait_healthy(client, o.health_timeout).await
}

/// A restart that missed the pin (wrong unit, a no-op) leaves the old server answering, and verify would pass
/// against it; the container's image ID is the evidence that the promoted image is what answers.
async fn running_image(docker: &Docker<'_>, o: &PromoteOptions) -> anyhow::Result<String> {
    let Some(container) = &o.container else {
        return Ok("running image not verified (no container named)".into());
    };
    let want = if is_digest(&o.image) { o.image.clone() } else { docker.image_id(&o.image).await? };
    let running =
        docker.run(&["container", "inspect", "--format", "{{.Image}}", container], QUICK).await?.trim().to_string();
    if running != want {
        bail!("container {container} runs {running}, not {want}");
    }
    Ok(format!("container {container} runs {want}"))
}

/// `verify` runs after the restart (normally `check`, or `gate`) and decides whether the cutover stands.
/// `docker` runs the restart through its runner and, with `container`, inspects the engine that serves.
pub async fn promote<V>(
    docker: &Docker<'_>,
    client: &Client,
    o: &PromoteOptions,
    verify: V,
) -> anyhow::Result<PromoteRecord>
where
    V: AsyncFn() -> anyhow::Result<GateReport>,
{
    if !is_pinned(&o.image) {
        bail!("{} is not digest-pinned (name@sha256:... or sha256:...): a tag can drift after qualification", o.image);
    }
    if o.restart.is_empty() {
        bail!("no restart command given");
    }
    let manifest = match (&o.manifest_pin, &o.manifest) {
        (Some(_), None) => bail!("a manifest pin needs the manifest it pins"),
        (Some(path), Some(m)) => Some((path, serde_json::to_string_pretty(m)? + "\n")),
        (None, _) => None,
    };
    // Restored from these bytes, as read; the record shows them trimmed.
    let previous_pin = read_pin(&o.pin_file)?;
    let previous = previous_pin.as_deref().map(|b| String::from_utf8_lossy(b).trim().to_string());
    let previous_manifest = match &manifest {
        Some((path, _)) => read_pin(path)?,
        None => None,
    };
    let record = |outcome: &str, verify_status, detail: String| PromoteRecord {
        schema: PROMOTE_SCHEMA.into(),
        image: o.image.clone(),
        previous: previous.clone(),
        outcome: outcome.into(),
        verify_status,
        detail,
        manifest: o.manifest.clone(),
        manifest_pin: manifest.as_ref().map(|(path, _)| path.to_path_buf()),
        previous_manifest: previous_manifest.as_deref().map(|b| {
            serde_json::from_slice(b).unwrap_or_else(|_| serde_json::Value::String(String::from_utf8_lossy(b).into()))
        }),
        waivers: o.waivers.clone(),
    };
    let restore_image = || match &previous_pin {
        Some(prev) => write_pin_bytes(&o.pin_file, prev),
        None => remove_pin(&o.pin_file),
    };

    write_pin(&o.pin_file, &o.image)?;
    if let Some((path, text)) = &manifest
        && let Err(e) = write_pin_bytes(path, text.as_bytes())
    {
        // Nothing restarted yet: put the image pin back so the unit never reads one pin without the other.
        return Err(match restore_image() {
            Ok(()) => e.context("the image pin was restored; nothing changed"),
            Err(r) => e.context(format!("restoring the image pin failed too: {r:#}")),
        });
    }
    let cutover = async {
        restart(docker, client, o).await?;
        let running = running_image(docker, o).await?;
        anyhow::Ok((verify().await?, running))
    };
    let failure = match cutover.await {
        Ok((report, running)) => {
            // A WARN verify is missing evidence (timed-out or unrun probes), so only PASS keeps the new image.
            if report.status == Status::Pass {
                return Ok(record("promoted", Some(report.status), format!("verify {}; {running}", report.status)));
            }
            (Some(report.status), format!("verify {} after cutover", report.status))
        }
        Err(e) => (None, format!("cutover failed: {e:#}")),
    };

    let rollback = async {
        // Both pins are put back before the restart, each tried even when the other fails; a restart onto half the
        // previous state would be worse than none. The detail says which pin failed, or that both were restored and
        // only the restart failed: the two need different responses.
        let mut restored = Vec::new();
        let mut failed = Vec::new();
        let (ing, ed) = match &previous {
            Some(prev) => (format!("restoring {prev}"), format!("restored {prev}")),
            None => {
                ("removing the pin (there was none before)".into(), "removed the pin (there was none before)".into())
            }
        };
        match restore_image() {
            Ok(()) => restored.push(ed),
            Err(e) => failed.push(format!("{ing} failed: {e:#}")),
        }
        if let Some((path, _)) = &manifest {
            let (ing, ed, result) = match &previous_manifest {
                Some(prev) => (
                    "restoring the previous manifest pin",
                    "restored the previous manifest pin",
                    write_pin_bytes(path, prev),
                ),
                None => ("removing the manifest pin", "removed the manifest pin", remove_pin(path)),
            };
            match result {
                Ok(()) => restored.push(ed.into()),
                Err(e) => failed.push(format!("{ing} failed: {e:#}")),
            }
        }
        let restored = restored.join(" and ");
        if !failed.is_empty() {
            let kept = if restored.is_empty() { String::new() } else { format!("; {restored}") };
            return Err(format!("{}{kept}; not restarted", failed.join("; ")));
        }
        if o.no_rollback {
            return Ok((restored, true));
        }
        match restart(docker, client, o).await {
            Ok(()) => {
                if let (Some(container), Some(prev)) = (&o.container, &previous)
                    && prev != &o.image
                {
                    let failed_id =
                        if is_digest(&o.image) { Ok(o.image.clone()) } else { docker.image_id(&o.image).await };
                    if let Ok(bad) = failed_id {
                        match docker.run(&["container", "inspect", "--format", "{{.Image}}", container], QUICK).await {
                            Ok(running) if running.trim() == bad => {
                                return Err(format!(
                                    "{restored}, but container {container} still runs the failed image {bad}"
                                ));
                            }
                            Ok(_) => {}
                            Err(e) => return Err(format!("{restored}, but rollback container check failed: {e:#}")),
                        }
                    }
                }
                Ok((restored, false))
            }
            Err(e) => Err(format!("{restored}, but the restart that followed failed: {e:#}")),
        }
    };
    Ok(match rollback.await {
        Ok((restored, true)) => record(
            "rolled-back-no-restart",
            failure.0,
            format!("{}; {restored}; rollback restart skipped (--no-rollback)", failure.1),
        ),
        Ok((restored, false)) => record("rolled-back", failure.0, format!("{}; {restored}", failure.1)),
        Err(why) => record("rollback-failed", failure.0, format!("{}; {why}", failure.1)),
    })
}

/// A pin's bytes; None only when the file does not exist. A pin that cannot be read could not be restored either, so
/// that aborts before anything changes.
fn read_pin(path: &Path) -> anyhow::Result<Option<Vec<u8>>> {
    match std::fs::read(path) {
        Ok(b) => Ok(Some(b)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("cannot read {}; nothing changed", path.display())),
    }
}

fn remove_pin(path: &Path) -> anyhow::Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            Err(e).with_context(|| format!("cannot remove {}", path.display()))
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pin_writes_are_whole() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("image.pin");
        write_pin(&p, "a@sha256:1").unwrap();
        write_pin(&p, "b@sha256:2").unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "b@sha256:2\n");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1, "no temp files left behind");
    }

    #[cfg(unix)]
    #[test]
    fn pin_writes_keep_the_mode() {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        let dir = tempfile::tempdir().unwrap();
        let fresh = dir.path().join("new.pin");
        write_pin(&fresh, "a@sha256:1").unwrap();
        assert_eq!(mode(&fresh), 0o644, "a new pin is readable by the unit's user");
        let kept = dir.path().join("kept.pin");
        std::fs::write(&kept, "old\n").unwrap();
        std::fs::set_permissions(&kept, std::fs::Permissions::from_mode(0o640)).unwrap();
        write_pin(&kept, "a@sha256:1").unwrap();
        assert_eq!(mode(&kept), 0o640);
    }

    #[tokio::test]
    async fn an_unreadable_pin_aborts_before_anything_changes() {
        let dir = tempfile::tempdir().unwrap();
        // A directory where the pin should be: it exists, so it is not "no previous pin", and it cannot be read.
        let pin = dir.path().join("image.pin");
        std::fs::create_dir(&pin).unwrap();
        let fake = crate::release::fake::Fake::default();
        let docker = Docker { runner: &fake, target: vec![], ssh_host: None };
        let client = Client::new("http://127.0.0.1:9/v1", "m", None, 1.0, Deadline::after(1.0)).unwrap();
        let o = PromoteOptions {
            pin_file: pin.clone(),
            image: format!("sha256:{}", "a".repeat(64)),
            restart: vec!["true".into()],
            restart_timeout: QUICK,
            health_timeout: Duration::from_secs(1),
            container: None,
            manifest: None,
            manifest_pin: None,
            waivers: Vec::new(),
            no_rollback: false,
        };
        let verify = async || -> anyhow::Result<GateReport> { unreachable!() };
        assert!(promote(&docker, &client, &o, verify).await.is_err());
        assert!(pin.is_dir() && fake.calls().is_empty());
    }

    #[tokio::test]
    async fn a_manifest_pin_that_cannot_be_written_puts_the_image_pin_back() {
        let dir = tempfile::tempdir().unwrap();
        let pin = dir.path().join("image.pin");
        std::fs::write(&pin, "old").unwrap();
        let fake = crate::release::fake::Fake::default();
        let docker = Docker { runner: &fake, target: vec![], ssh_host: None };
        let client = Client::new("http://127.0.0.1:9/v1", "m", None, 1.0, Deadline::after(1.0)).unwrap();
        let image = format!("sha256:{}", "a".repeat(64));
        let flags = crate::release::manifest::Flags::new("launcher", [("--a".to_string(), "1".to_string())]);
        let checkpoint = crate::release::manifest::Checkpoint::new(Some("r".into()), None).unwrap();
        let o = PromoteOptions {
            pin_file: pin.clone(),
            image: image.clone(),
            restart: vec!["true".into()],
            restart_timeout: QUICK,
            health_timeout: Duration::from_secs(1),
            container: None,
            manifest: Some(Manifest::new(&image, checkpoint, flags).unwrap()),
            // Its directory does not exist: the write fails after the image pin was swapped.
            manifest_pin: Some(dir.path().join("missing/manifest.pin")),
            waivers: Vec::new(),
            no_rollback: false,
        };
        let verify = async || -> anyhow::Result<GateReport> { unreachable!() };
        let err = promote(&docker, &client, &o, verify).await.unwrap_err();
        assert!(format!("{err:#}").contains("image pin was restored"), "{err:#}");
        assert_eq!(std::fs::read_to_string(&pin).unwrap(), "old", "byte for byte");
        assert!(fake.calls().is_empty(), "nothing restarted");
    }
}
