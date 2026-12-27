//! Zero-drift release: the image that was qualified is, byte for byte, the image that is promoted and published.
//! Every step names an image by digest, never by a mutable tag; a release manifest binds the checkpoint and serving
//! flags to it. `release ship` refreshes one recipe repository's charts, README numbers and history chart, then lints
//! it. Docker runs as the CLI (credential helpers, contexts and `-H ssh://` stay the operator's), through [`Runner`]
//! so tests can script it.

pub mod bake;
pub mod manifest;
pub mod note;
pub mod promote;
pub mod publish;
pub mod qualify;
#[cfg(feature = "render")]
pub mod ship;
pub mod waiver;

use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

use anyhow::{Context, bail};

/// Deadline for steps that only read or relabel local state (`image inspect`, `tag`, `container inspect`).
pub const QUICK: Duration = Duration::from_secs(60);
/// Deadline for steps that move or build gigabytes (`build`, `push`).
pub const LONG: Duration = Duration::from_secs(6 * 3600);

pub type RunFuture<'a> = Pin<Box<dyn Future<Output = anyhow::Result<String>> + Send + 'a>>;

/// Runs one argv (no shell) and returns stdout; a nonzero exit is an error carrying the tail of stderr, and a run
/// that outlasts `timeout` is killed and reported as an error.
pub trait Runner: Send + Sync {
    fn run<'a>(&'a self, argv: &'a [String], timeout: Duration) -> RunFuture<'a>;
}

pub struct Process;

/// The command as an error names it: the whole argv, cut short.
fn shown(argv: &[String]) -> String {
    let line = argv.join(" ");
    if line.chars().count() > 160 { format!("{}...", line.chars().take(160).collect::<String>()) } else { line }
}

impl Runner for Process {
    fn run<'a>(&'a self, argv: &'a [String], timeout: Duration) -> RunFuture<'a> {
        Box::pin(async move {
            let (program, args) = argv.split_first().context("empty command")?;
            let mut cmd = tokio::process::Command::new(program);
            // output() drains stdout and stderr concurrently; dropping it on timeout kills the child.
            cmd.args(args).kill_on_drop(true);
            let out = match tokio::time::timeout(timeout, cmd.output()).await {
                Ok(out) => out.with_context(|| format!("cannot start {program}"))?,
                Err(_) => bail!("{} did not finish within {timeout:?}; killed", shown(argv)),
            };
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                let tail: Vec<&str> = err.lines().rev().take(5).collect();
                bail!("{} exited with {}: {}", shown(argv), out.status, tail.join(" | "));
            }
            Ok(String::from_utf8_lossy(&out.stdout).into_owned())
        })
    }
}

/// The docker CLI, optionally aimed at another engine (`--context NAME`, `-H ssh://host`, or `ssh <host> docker ...`).
pub struct Docker<'a> {
    pub runner: &'a dyn Runner,
    pub target: Vec<String>,
    /// When set, runs `docker` on this remote host via `ssh <host>` so the remote host's daemon and registry
    /// credentials (`~/.docker/config.json`) are used directly.
    pub ssh_host: Option<String>,
}

fn shell_quote(arg: &str) -> String {
    if !arg.is_empty() && arg.bytes().all(|b| b.is_ascii_alphanumeric() || b"@%+=:,./-_".contains(&b)) {
        arg.to_string()
    } else {
        format!("'{}'", arg.replace('\'', "'\\''"))
    }
}

/// Reject option-like or whitespace-bearing SSH host names before invoking `ssh`.
pub fn validate_ssh_host(host: &str) -> anyhow::Result<()> {
    if host.is_empty() || host.starts_with('-') || host.chars().any(|c| c.is_whitespace() || c.is_control()) {
        bail!("invalid --ssh-host {host:?}: must be a non-empty host name not starting with '-'");
    }
    Ok(())
}

impl Docker<'_> {
    pub async fn run(&self, args: &[&str], timeout: Duration) -> anyhow::Result<String> {
        let docker_argv: Vec<String> = std::iter::once("docker".to_string())
            .chain(self.target.iter().cloned())
            .chain(args.iter().map(|s| s.to_string()))
            .collect();
        let argv = match &self.ssh_host {
            Some(host) => {
                validate_ssh_host(host)?;
                let remote_cmd = docker_argv.iter().map(|a| shell_quote(a)).collect::<Vec<_>>().join(" ");
                vec![
                    "ssh".to_string(),
                    "-o".to_string(),
                    "BatchMode=yes".to_string(),
                    "--".to_string(),
                    host.clone(),
                    remote_cmd,
                ]
            }
            None => docker_argv,
        };
        self.runner.run(&argv, timeout).await
    }

    /// The local image ID (`sha256:...`) a reference resolves to on this engine.
    pub async fn image_id(&self, reference: &str) -> anyhow::Result<String> {
        let id = self.run(&["image", "inspect", "--format", "{{.Id}}", reference], QUICK).await?.trim().to_string();
        if !is_digest(&id) {
            bail!("docker returned an unexpected image ID for {reference}");
        }
        Ok(id)
    }
}

/// `sha256:` followed by 64 lowercase hex digits.
pub fn is_digest(s: &str) -> bool {
    s.strip_prefix("sha256:")
        .is_some_and(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()))
}

/// A reference that cannot drift: an image ID, or `name@sha256:...`.
pub fn is_pinned(reference: &str) -> bool {
    is_digest(reference) || reference.rsplit_once('@').is_some_and(|(name, d)| !name.is_empty() && is_digest(d))
}

#[cfg(test)]
pub(crate) mod fake {
    use std::sync::Mutex;
    use std::time::Duration;

    use super::{RunFuture, Runner};

    /// Scripted runner: the first rule whose words all appear in the argv answers; every call is recorded with
    /// the timeout it was given.
    #[derive(Default)]
    pub struct Fake {
        pub calls: Mutex<Vec<(String, Duration)>>,
        pub rules: Vec<(Vec<&'static str>, Result<String, String>)>,
    }

    impl Fake {
        pub fn on(mut self, words: &[&'static str], out: Result<&str, &str>) -> Self {
            self.rules.push((words.to_vec(), out.map(str::to_string).map_err(str::to_string)));
            self
        }
        pub fn calls(&self) -> Vec<String> {
            self.calls.lock().unwrap().iter().map(|(c, _)| c.clone()).collect()
        }
    }

    /// A runner with side effects (e.g. writing the --iidfile docker build would write).
    pub struct FnRunner<F>(pub F);

    impl<F: Fn(&[String], Duration) -> anyhow::Result<String> + Send + Sync> Runner for FnRunner<F> {
        fn run<'a>(&'a self, argv: &'a [String], timeout: Duration) -> RunFuture<'a> {
            let out = (self.0)(argv, timeout);
            Box::pin(async move { out })
        }
    }

    impl Runner for Fake {
        fn run<'a>(&'a self, argv: &'a [String], timeout: Duration) -> RunFuture<'a> {
            self.calls.lock().unwrap().push((argv.join(" "), timeout));
            let rule = self.rules.iter().find(|(words, _)| words.iter().all(|w| argv.iter().any(|a| a == w)));
            let out = rule.map_or(Ok(String::new()), |(_, out)| out.clone().map_err(|e| anyhow::anyhow!(e)));
            Box::pin(async move { out })
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    #[test]
    fn pinned_references() {
        let d = format!("sha256:{}", "a".repeat(64));
        assert!(is_digest(&d));
        assert!(is_pinned(&d));
        assert!(is_pinned(&format!("ghcr.io/example/recipe@{d}")));
        assert!(!is_pinned("ghcr.io/example/recipe:latest"));
        assert!(!is_pinned(&format!("@{d}")));
        assert!(!is_digest(&format!("sha256:{}", "A".repeat(64))));
    }

    fn argv(words: &[&str]) -> Vec<String> {
        words.iter().map(|s| s.to_string()).collect()
    }

    #[tokio::test]
    async fn a_hung_command_is_killed_at_its_deadline() {
        let started = Instant::now();
        let err = Process.run(&argv(&["sleep", "30"]), Duration::from_millis(300)).await.unwrap_err().to_string();
        assert!(started.elapsed() < Duration::from_secs(5), "returned after {:?}", started.elapsed());
        assert!(err.contains("sleep 30") && err.contains("300ms"), "{err}");
    }

    #[tokio::test]
    async fn full_pipes_do_not_deadlock() {
        // Several MiB on both pipes, far past a pipe buffer, before the exit status is read.
        let script = "head -c 4000000 /dev/zero; head -c 4000000 /dev/zero >&2";
        let out = Process.run(&argv(&["sh", "-c", script]), Duration::from_secs(30)).await.unwrap();
        assert_eq!(out.len(), 4_000_000);
    }

    #[tokio::test]
    async fn a_failure_names_the_command_and_its_stderr() {
        let err = Process.run(&argv(&["sh", "-c", "echo nope >&2; exit 3"]), QUICK).await.unwrap_err().to_string();
        assert!(err.contains("sh -c") && err.contains("nope"), "{err}");
    }

    #[tokio::test]
    async fn ssh_host_uses_batch_mode_terminator_and_rejects_flags() {
        for bad in ["", "-oProxyCommand=evil", "-J", "host name", "host\nnext"] {
            let fake = fake::Fake::default();
            let docker = Docker { runner: &fake, target: vec![], ssh_host: Some(bad.into()) };
            let err = docker.run(&["ps"], QUICK).await.unwrap_err().to_string();
            assert!(err.contains("--ssh-host"), "{bad:?}: {err}");
            assert!(fake.calls().is_empty(), "{bad:?} must not invoke runner");
        }
        let seen = std::sync::Mutex::new(Vec::<Vec<String>>::new());
        let runner = fake::FnRunner(|argv: &[String], _| {
            seen.lock().unwrap().push(argv.to_vec());
            Ok(String::new())
        });
        let docker = Docker { runner: &runner, target: vec![], ssh_host: Some("user@builder.example".into()) };
        docker.run(&["push", "ghcr.io/org/recipe:2026-12-27"], QUICK).await.unwrap();
        let calls = seen.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0],
            vec![
                "ssh",
                "-o",
                "BatchMode=yes",
                "--",
                "user@builder.example",
                "docker push ghcr.io/org/recipe:2026-12-27"
            ]
        );
    }
}
