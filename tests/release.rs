//! Promote against the mock: a healthy cutover stands; a failing verify, a failing or hung restart, a dead
//! listener or a container on the wrong image puts the previous pin back (or removes a pin that did not exist)
//! and restarts again.
#![cfg(unix)]

mod common;

use std::os::unix::fs::PermissionsExt;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use common::{MODEL, Mock, Mode, healthy_profile, profile, start};
use sonde_llm::check::{Ctx, run_check};
use sonde_llm::http::{Client, Deadline};
use sonde_llm::release::promote::{PromoteOptions, PromoteRecord, promote};
use sonde_llm::release::{Docker, Process, RunFuture, Runner};
use sonde_llm::schema::GateReport;

/// The serving host: restarts succeed after `failing_restarts` failures, and docker reports the given images.
#[derive(Default)]
struct Host {
    log: Mutex<Vec<String>>,
    failing_restarts: usize,
    /// `docker container inspect --format {{.Image}}`.
    container_image: String,
    /// `docker image inspect --format {{.Id}}`.
    image_id: String,
}

impl Host {
    fn restarts(&self) -> usize {
        self.log.lock().unwrap().iter().filter(|c| !c.starts_with("docker ")).count()
    }
    fn docker_calls(&self) -> Vec<String> {
        self.log.lock().unwrap().iter().filter(|c| c.starts_with("docker ")).cloned().collect()
    }
}

impl Runner for Host {
    fn run<'a>(&'a self, argv: &'a [String], _timeout: Duration) -> RunFuture<'a> {
        self.log.lock().unwrap().push(argv.join(" "));
        let out = if argv[0] == "docker" {
            let image = if argv.iter().any(|a| a == "container") { &self.container_image } else { &self.image_id };
            Ok(format!("{image}\n"))
        } else if self.restarts() <= self.failing_restarts {
            Err(anyhow::anyhow!("Job for recipe.service failed because the control process exited with error code"))
        } else {
            Ok(String::new())
        };
        Box::pin(async move { out })
    }
}

fn digest(c: char) -> String {
    format!("ghcr.io/example/recipe@sha256:{}", c.to_string().repeat(64))
}

fn image_id(c: char) -> String {
    format!("sha256:{}", c.to_string().repeat(64))
}

struct Run {
    rec: PromoteRecord,
    /// The pin afterwards; None when the file is absent.
    pin: Option<String>,
    mode: Option<u32>,
    verified: usize,
}

/// A previous pin is written with mode 0640, so every run also shows whether promote kept it.
async fn promote_with(
    server: &Mock,
    runner: &dyn Runner,
    client: &Client,
    pin_before: Option<&str>,
    edit: impl FnOnce(&mut PromoteOptions),
) -> Run {
    let dir = tempfile::tempdir().unwrap();
    let pin = dir.path().join("image.pin");
    if let Some(p) = pin_before {
        std::fs::write(&pin, format!("{p}\n")).unwrap();
        std::fs::set_permissions(&pin, std::fs::Permissions::from_mode(0o640)).unwrap();
    }
    let mut o = PromoteOptions {
        pin_file: pin.clone(),
        image: digest('a'),
        restart: vec!["systemctl".into(), "restart".into(), "recipe.service".into()],
        restart_timeout: Duration::from_secs(5),
        health_timeout: Duration::from_secs(5),
        container: None,
    };
    edit(&mut o);
    let verified = AtomicUsize::new(0);
    let verify = async || -> anyhow::Result<GateReport> {
        verified.fetch_add(1, Ordering::SeqCst);
        let ctx = Ctx::new(common::client(server, 60.0), profile(healthy_profile()), false, None);
        let fs = run_check(&ctx, false, None, ctx.client.deadline).await;
        Ok(GateReport::new("check", fs, 0.0, false, None))
    };
    let docker = Docker { runner, target: vec!["--context".into(), "serving".into()] };
    let rec = promote(&docker, client, &o, verify).await.unwrap();
    Run {
        rec,
        pin: std::fs::read_to_string(&pin).ok().map(|s| s.trim().to_string()),
        mode: std::fs::metadata(&pin).ok().map(|m| m.permissions().mode() & 0o777),
        verified: verified.load(Ordering::SeqCst),
    }
}

/// A cold prefill slow enough for the prefix-cache check to see the warm request win.
async fn mock(faults: &[&'static str]) -> Mock {
    start(Mode { faults: faults.to_vec(), prefill_us_per_token: 10, ..Default::default() }).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_passing_cutover_stands() {
    let server = mock(&[]).await;
    let host = Host::default();
    let r = promote_with(&server, &host, &common::client(&server, 60.0), Some(&digest('0')), |_| {}).await;
    assert_eq!(r.rec.outcome, "promoted", "{}", r.rec.detail);
    assert!(r.rec.detail.contains("running image not verified"), "{}", r.rec.detail);
    assert_eq!(r.pin, Some(digest('a')));
    assert_eq!(r.mode, Some(0o640), "the pin keeps its mode");
    assert_eq!(host.restarts(), 1);
    assert!(host.docker_calls().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failing_check_rolls_back() {
    let server = mock(&["wrong_image"]).await;
    let host = Host::default();
    let r = promote_with(&server, &host, &common::client(&server, 60.0), Some(&digest('0')), |_| {}).await;
    assert_eq!(r.rec.outcome, "rolled-back", "{}", r.rec.detail);
    assert_eq!(r.pin, Some(digest('0')));
    assert_eq!(r.mode, Some(0o640), "the restored pin keeps its mode");
    assert_eq!(host.restarts(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn without_a_previous_pin_a_failure_removes_the_pin() {
    let server = mock(&["wrong_image"]).await;
    let host = Host::default();
    let r = promote_with(&server, &host, &common::client(&server, 60.0), None, |_| {}).await;
    assert_eq!(r.rec.outcome, "rolled-back", "{}", r.rec.detail);
    assert!(r.rec.detail.contains("removed the pin"), "{}", r.rec.detail);
    assert_eq!(r.rec.previous, None);
    assert_eq!(r.pin, None, "the state before the cutover was no pin file");
    assert_eq!(host.restarts(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failing_restart_rolls_back() {
    let server = mock(&[]).await;
    let host = Host { failing_restarts: 1, ..Default::default() };
    let r = promote_with(&server, &host, &common::client(&server, 60.0), Some(&digest('0')), |_| {}).await;
    assert_eq!(r.rec.outcome, "rolled-back", "{}", r.rec.detail);
    assert!(r.rec.detail.contains("Job for recipe.service failed"), "{}", r.rec.detail);
    assert_eq!(r.pin, Some(digest('0')));
    assert_eq!(host.restarts(), 2);
    assert_eq!(r.verified, 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_hung_restart_is_killed_and_rolled_back() {
    let server = mock(&[]).await;
    let started = Instant::now();
    // A real process: it hangs while the new image is pinned and returns at once for the previous one.
    let r = promote_with(&server, &Process, &common::client(&server, 60.0), Some(&digest('0')), |o| {
        let script = r#"grep -qF "$1" "$2" && exec sleep 30; exit 0"#;
        let pin = o.pin_file.to_string_lossy().into_owned();
        o.restart = ["sh", "-c", script, "sh", &digest('a'), &pin].map(String::from).to_vec();
        o.restart_timeout = Duration::from_millis(500);
    })
    .await;
    assert_eq!(r.rec.outcome, "rolled-back", "{}", r.rec.detail);
    assert!(r.rec.detail.contains("did not finish within 500ms"), "{}", r.rec.detail);
    assert_eq!(r.pin, Some(digest('0')));
    assert_eq!(r.verified, 0);
    assert!(started.elapsed() < Duration::from_secs(20), "took {:?}", started.elapsed());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_listener_that_never_becomes_healthy_is_reported() {
    let server = mock(&[]).await;
    let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let client =
        Client::new(&format!("http://127.0.0.1:{closed}/v1"), MODEL, None, 5.0, Deadline::after(60.0)).unwrap();
    let host = Host::default();
    let started = Instant::now();
    let r =
        promote_with(&server, &host, &client, Some(&digest('0')), |o| o.health_timeout = Duration::from_secs(1)).await;
    // The rollback restarts onto the same dead port, so it cannot report success.
    assert_eq!(r.rec.outcome, "rollback-failed", "{}", r.rec.detail);
    assert!(r.rec.detail.contains("not healthy within"), "{}", r.rec.detail);
    assert_eq!(r.pin, Some(digest('0')), "the previous pin is back even so");
    assert_eq!(host.restarts(), 2);
    assert_eq!(r.verified, 0);
    assert!(started.elapsed() < Duration::from_secs(15), "took {:?}", started.elapsed());
}

#[tokio::test(flavor = "multi_thread")]
async fn the_rollback_waits_on_its_own_deadline() {
    let server = mock(&["wrong_image"]).await;
    let host = Host::default();
    // The caller's budget is already spent; each health wait still gets its full health_timeout.
    let r = promote_with(&server, &host, &common::client(&server, 0.0), Some(&digest('0')), |_| {}).await;
    assert_eq!(r.rec.outcome, "rolled-back", "{}", r.rec.detail);
    assert_eq!(r.pin, Some(digest('0')));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_container_runs_the_promoted_image() {
    let server = mock(&[]).await;
    let host = Host { container_image: image_id('b'), image_id: image_id('b'), ..Default::default() };
    let r = promote_with(&server, &host, &common::client(&server, 60.0), Some(&digest('0')), |o| {
        o.container = Some("recipe".into());
    })
    .await;
    assert_eq!(r.rec.outcome, "promoted", "{}", r.rec.detail);
    assert!(r.rec.detail.contains(&format!("container recipe runs {}", image_id('b'))), "{}", r.rec.detail);
    let calls = host.docker_calls();
    assert!(calls.contains(&format!("docker --context serving image inspect --format {{{{.Id}}}} {}", digest('a'))));
    assert!(calls.contains(&"docker --context serving container inspect --format {{.Image}} recipe".to_string()));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_container_on_another_image_rolls_back() {
    let server = mock(&[]).await;
    let host = Host { container_image: image_id('0'), image_id: image_id('b'), ..Default::default() };
    let r = promote_with(&server, &host, &common::client(&server, 60.0), Some(&digest('0')), |o| {
        o.container = Some("recipe".into());
    })
    .await;
    assert_eq!(r.rec.outcome, "rolled-back", "{}", r.rec.detail);
    assert!(r.rec.detail.contains(&format!("runs {}, not {}", image_id('0'), image_id('b'))), "{}", r.rec.detail);
    assert_eq!(r.pin, Some(digest('0')));
    assert_eq!(r.verified, 0, "verify never runs against the old server");
    assert_eq!(host.restarts(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_tag_is_refused_before_anything_changes() {
    let server = start(Mode::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let pin = dir.path().join("image.pin");
    std::fs::write(&pin, "old\n").unwrap();
    let o = PromoteOptions {
        pin_file: pin.clone(),
        image: "ghcr.io/example/recipe:latest".into(),
        restart: vec!["true".into()],
        restart_timeout: Duration::from_secs(1),
        health_timeout: Duration::from_secs(1),
        container: None,
    };
    let host = Host::default();
    let docker = Docker { runner: &host, target: vec![] };
    let verify = async || -> anyhow::Result<GateReport> { unreachable!() };
    assert!(promote(&docker, &common::client(&server, 5.0), &o, verify).await.is_err());
    assert_eq!(std::fs::read_to_string(&pin).unwrap(), "old\n");
    assert!(host.log.lock().unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_verify_that_only_warns_rolls_back() {
    // Timed-out or unrun probes are WARN: missing evidence is no reason to keep a new image.
    let server = mock(&[]).await;
    let host = Host::default();
    let dir = tempfile::tempdir().unwrap();
    let pin = dir.path().join("image.pin");
    std::fs::write(&pin, format!("{}\n", digest('0'))).unwrap();
    let o = PromoteOptions {
        pin_file: pin.clone(),
        image: digest('a'),
        restart: vec!["true".into()],
        restart_timeout: Duration::from_secs(5),
        health_timeout: Duration::from_secs(5),
        container: None,
    };
    let verify = async || -> anyhow::Result<GateReport> {
        let timed_out =
            sonde_llm::check::row("live", "chat-mult", "N02", sonde_llm::schema::Status::Warn, "timed out", "");
        Ok(GateReport::new("check", vec![timed_out], 0.0, false, None))
    };
    let docker = Docker { runner: &host, target: vec![] };
    let rec = promote(&docker, &common::client(&server, 60.0), &o, verify).await.unwrap();
    assert_eq!(rec.outcome, "rolled-back", "{}", rec.detail);
    assert_eq!(std::fs::read_to_string(&pin).unwrap().trim(), digest('0'));
}
