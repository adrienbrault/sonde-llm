//! `sonde-llm/host-adapter/v1`: the runner's only door to a host. One invocation per verb, in its own process group:
//! the request JSON on stdin, one reply JSON on stdout, stderr kept as a private log, all three files under
//! `RUN/adapter/`. The sonde never learns how a host boots.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use futures_util::FutureExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::signal::unix::{Signal, SignalKind, signal};

use crate::bench::score::sha256_bytes;
use crate::release::is_digest;

pub const ADAPTER_SCHEMA: &str = "sonde-llm/host-adapter/v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verb {
    Boot,
    Verify,
    Restore,
}

impl Verb {
    pub fn as_str(self) -> &'static str {
        match self {
            Verb::Boot => "boot",
            Verb::Verify => "verify",
            Verb::Restore => "restore",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeaseState {
    None,
    Queued,
    Held,
    Expired,
    Released,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Holder {
    #[serde(rename = "self")]
    Me,
    Other,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServingKind {
    Arm,
    Route,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RestoreStatus {
    Restored,
    Deferred,
    NotHeld,
    Failed,
}

/// What the host serves now.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Serving {
    pub kind: ServingKind,
    pub id: Option<String>,
    pub boot_id: Option<String>,
    pub image_digest: Option<String>,
    pub model: Option<String>,
}

/// What the host would restore, whatever serves now.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteTarget {
    pub id: String,
    pub image_digest: String,
}

/// A boot's own fields. `call` (the journal seq of `boot_started`) keys it with the lease and arm; a restore is
/// keyed on the lease alone.
#[derive(Debug, Clone, Serialize)]
pub struct BootRequest {
    pub arm: String,
    pub call: u64,
    pub dry_run: bool,
    pub hold_s: f64,
    pub acquire_timeout_s: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Request {
    pub schema: &'static str,
    pub verb: Verb,
    pub lease: String,
    pub timeout_s: f64,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub boot: Option<BootRequest>,
    /// `verify` under `adapter-test` only: the one check the adapter must report failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inject: Option<String>,
}

/// One itemized check of a `verify` reply, judged on its own. `ok` is required: null says the check does not apply
/// to what serves now (the adapter scopes its checks by `serving.kind`). `detail` is private.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Check {
    pub id: String,
    #[serde(deserialize_with = "Option::deserialize")]
    pub ok: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// A dry run's refusal: a value the arm would force that the engine's own supported list does not hold.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Refusal {
    pub param: String,
    pub value: Value,
    pub supported: Vec<Value>,
}

/// Two JSON values as the same setting: numbers by value (4 and 4.0 agree), anything else exactly.
pub fn same_value(a: &Value, b: &Value) -> bool {
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => x == y,
        _ => a == b,
    }
}

/// One reply: the envelope every verb carries, then the boot's identity or the restore's status.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reply {
    pub schema: String,
    pub state: LeaseState,
    /// This lease holds the host's exclusive lock now or ever did.
    pub held: bool,
    /// Relative, so clock skew does not matter; set whenever `state` is `held`.
    pub lease_remaining_s: Option<f64>,
    pub holder: Holder,
    /// Who holds the host when it is not this lease (private: journal only).
    pub holder_name: Option<String>,
    pub serving: Serving,
    pub route_target: RouteTarget,
    pub boot_id: Option<String>,
    pub image_digest: Option<String>,
    pub argv: Option<Vec<String>>,
    pub model: Option<String>,
    pub base_url: Option<String>,
    pub api_key_env: Option<String>,
    pub boot_log: Option<String>,
    pub waited_s: Option<f64>,
    pub status: Option<RestoreStatus>,
    /// `verify` only: the host's checks, each judged on its own, and the adapter's own verdict over them.
    pub checks: Option<Vec<Check>>,
    pub ok: Option<bool>,
    /// A dry run only: the values the arm's argv forces, by parameter, or the refusal of one the engine lacks.
    pub forced: Option<BTreeMap<String, Value>>,
    pub refused: Option<Refusal>,
    /// A real boot or a `verify`: each forced parameter as the engine reports it now, null while not observable yet.
    pub effective: Option<BTreeMap<String, Value>>,
}

/// A boot's identity, as a dry run promises it and a real boot must deliver it.
#[derive(Debug, Clone, PartialEq)]
pub struct Identity {
    pub argv: Vec<String>,
    pub image_digest: String,
    pub model: String,
}

impl Reply {
    fn check(&self, req: &Request) -> Result<(), String> {
        let digest = |d: Option<&str>| d.is_none_or(is_digest);
        if self.schema != ADAPTER_SCHEMA {
            return Err(format!("schema {:?}, not {ADAPTER_SCHEMA}", self.schema));
        }
        if self.state == LeaseState::Held && !(self.held && self.lease_remaining_s.is_some_and(|s| s >= 0.0)) {
            return Err("state held needs held: true and a lease_remaining_s >= 0".into());
        }
        if self.waited_s.is_some_and(|s| !(s.is_finite() && s >= 0.0)) {
            return Err("waited_s must be seconds >= 0".into());
        }
        let s = &self.serving;
        if s.kind != ServingKind::None && (s.id.is_none() || s.image_digest.is_none()) {
            return Err("serving needs an id and an image_digest".into());
        }
        if !digest(s.image_digest.as_deref()) || !is_digest(&self.route_target.image_digest) {
            return Err("an image_digest is not sha256:<64 hex>".into());
        }
        let (verify, dry) = (req.verb == Verb::Verify, req.boot.as_ref().is_some_and(|b| b.dry_run));
        if !verify && (self.checks.is_some() || self.ok.is_some()) {
            return Err("checks and ok belong to a verify reply".into());
        }
        if self.ok.is_some() && self.checks.is_none() {
            return Err("ok needs the checks it sums up".into());
        }
        let ids = self.checks.iter().flatten().map(|c| c.id.as_str());
        if ids.clone().any(str::is_empty) || ids.clone().collect::<BTreeSet<_>>().len() != ids.count() {
            return Err("each check needs its own non-empty id".into());
        }
        if !dry && (self.forced.is_some() || self.refused.is_some()) {
            return Err("forced and refused belong to a dry run".into());
        }
        if self.effective.is_some() && (dry || req.verb == Verb::Restore) {
            return Err("effective belongs to a real boot or a verify".into());
        }
        if let Some(r) = &self.refused
            && (r.supported.is_empty() || r.supported.iter().any(|v| same_value(v, &r.value)))
        {
            return Err("a refusal names a value outside its non-empty supported list".into());
        }
        match &req.boot {
            Some(b) if (b.dry_run && self.refused.is_none()) || self.state == LeaseState::Held => {
                self.identity().map(|_| ()).ok_or("a boot reply needs argv, image_digest and model")?;
                if !b.dry_run && (self.boot_id.as_deref().is_none_or(str::is_empty) || self.base_url.is_none()) {
                    return Err("a real boot needs a boot_id and a base_url".into());
                }
            }
            _ if req.verb == Verb::Restore && self.status.is_none() => {
                return Err("a restore reply needs a status".into());
            }
            _ => {}
        }
        Ok(())
    }

    pub fn identity(&self) -> Option<Identity> {
        let argv = self.argv.clone().filter(|a| !a.is_empty())?;
        let image_digest = self.image_digest.clone().filter(|d| is_digest(d))?;
        Some(Identity { argv, image_digest, model: self.model.clone()? })
    }

    /// The reply as the private journal keeps it: argv as its sha256, no boot log.
    pub fn summary(&self) -> Value {
        let mut v = serde_json::to_value(self).unwrap_or_default();
        if let Some(m) = v.as_object_mut() {
            m.retain(|k, x| !x.is_null() && !["schema", "argv", "boot_log"].contains(&k.as_str()));
            if let Some(a) = &self.argv {
                m.insert("argv_sha256".into(), argv_sha256(a).into());
            }
        }
        v
    }
}

pub fn argv_sha256(argv: &[String]) -> String {
    sha256_bytes(&serde_json::to_vec(argv).unwrap_or_default())
}

/// Why a verb's effect is unknown: always followed by a restore.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Unknown {
    /// The adapter could not be started, or its files written.
    Spawn,
    Timeout,
    Interrupted,
    /// Exit status other than 0.
    Exit,
    /// Exit 0 without a valid reply.
    Invalid,
}

pub struct Called {
    pub reply: Result<Reply, Unknown>,
    pub wall_s: f64,
    /// Private: the unknown's cause.
    pub detail: Option<String>,
    /// A valid reply that itemizes checks beside a non-zero exit: the effect stays unknown, the items are still read.
    pub exited: Option<Reply>,
}

/// SIGINT, SIGTERM and SIGHUP, caught for the whole run: each ends it through a restore.
pub struct Interrupts {
    int: Signal,
    term: Signal,
    hup: Signal,
    /// Signals that arrived during a shielded verb (a restore): journaled, otherwise ignored.
    pub ignored: Vec<&'static str>,
}

impl Interrupts {
    pub fn new() -> std::io::Result<Self> {
        let (int, term) = (signal(SignalKind::interrupt())?, signal(SignalKind::terminate())?);
        Ok(Self { int, term, hup: signal(SignalKind::hangup())?, ignored: Vec::new() })
    }

    pub async fn recv(&mut self) -> &'static str {
        tokio::select! {
            _ = self.int.recv() => "SIGINT",
            _ = self.term.recv() => "SIGTERM",
            _ = self.hup.recv() => "SIGHUP",
        }
    }

    /// A signal that already arrived, without waiting.
    pub fn pending(&mut self) -> Option<&'static str> {
        self.recv().now_or_never()
    }
}

pub struct Adapter {
    pub exe: PathBuf,
    /// `RUN/adapter/`: the adapter's working directory and its files.
    pub dir: PathBuf,
}

impl Adapter {
    /// Runs one verb under a kill timer. The reply is read when the adapter exits, never at pipe EOF, so a holder
    /// that inherited stdout cannot stall the run. A `shield`ed verb (a restore) lets signals pass, noting them.
    pub async fn call(&self, seq: u64, req: &Request, wait: Duration, sig: &mut Interrupts, shield: bool) -> Called {
        let started = Instant::now();
        let stem = self.dir.join(format!("{seq}-{}", req.verb.as_str()));
        let unknown = |why, detail: String| Called {
            reply: Err(why),
            wall_s: started.elapsed().as_secs_f64(),
            detail: Some(detail),
            exited: None,
        };
        let files = (|| -> std::io::Result<_> {
            std::fs::write(stem.with_extension("in.json"), serde_json::to_vec(req)?)?;
            let (i, o) = (File::open(stem.with_extension("in.json"))?, File::create(stem.with_extension("out.json"))?);
            Ok((i, o, File::create(stem.with_extension("err.log"))?))
        })();
        let mut cmd = tokio::process::Command::new(&self.exe);
        cmd.current_dir(&self.dir).process_group(0);
        let child = files.and_then(|(i, o, e)| cmd.stdin(i).stdout(o).stderr(e).spawn());
        let mut child = match child {
            Ok(c) => c,
            Err(e) => return unknown(Unknown::Spawn, format!("cannot start the adapter: {e}")),
        };
        let deadline = tokio::time::Instant::now() + wait;
        enum Ev {
            Exit(std::io::Result<std::process::ExitStatus>),
            Timeout,
            Signal(&'static str),
        }
        let status = loop {
            let ev = tokio::select! {
                biased;
                s = child.wait() => Ev::Exit(s),
                _ = tokio::time::sleep_until(deadline) => Ev::Timeout,
                s = sig.recv() => Ev::Signal(s),
            };
            match ev {
                Ev::Exit(s) => break s,
                Ev::Signal(s) if shield => sig.ignored.push(s),
                Ev::Timeout | Ev::Signal(_) => {
                    kill_group(&child);
                    // Bounded: a leader stuck in the kernel must not hang the run; the verb is unknown either way.
                    let _ = tokio::time::timeout(Duration::from_secs(10), child.wait()).await;
                    return match ev {
                        Ev::Signal(s) => unknown(Unknown::Interrupted, format!("{s} during {}", req.verb.as_str())),
                        _ => unknown(
                            Unknown::Timeout,
                            format!("no exit within {:.0} s; group killed", wait.as_secs_f64()),
                        ),
                    };
                }
            }
        };
        let text = std::fs::read(stem.with_extension("out.json")).unwrap_or_default();
        let reply = serde_json::from_slice::<Reply>(&text).map_err(|e| e.to_string());
        let reply = reply.and_then(|r| r.check(req).map(|()| r));
        match status {
            Ok(s) if s.success() => {}
            Ok(s) => {
                let exited = reply.ok().filter(|r| r.checks.is_some());
                let why = if exited.is_some() { " beside its reply: exit 0 whenever a reply is printed" } else { "" };
                return Called { exited, ..unknown(Unknown::Exit, format!("adapter exited with {s}{why}")) };
            }
            Err(e) => return unknown(Unknown::Spawn, format!("cannot wait for the adapter: {e}")),
        }
        match reply {
            Ok(r) => Called { reply: Ok(r), wall_s: started.elapsed().as_secs_f64(), detail: None, exited: None },
            Err(e) => unknown(Unknown::Invalid, format!("invalid reply: {e}")),
        }
    }
}

/// Kills a child's own process group (the adapter's, a qualification child's), and only it: its leader is still
/// unreaped, so the pgid cannot have been reused; never group 1 or the runner's own; `kill(2)` with a negative pid,
/// never an external `kill`.
pub(super) fn kill_group(child: &tokio::process::Child) {
    let Some(pgid) = child.id().and_then(|p| libc::pid_t::try_from(p).ok()) else { return };
    // SAFETY: getpgrp and kill take plain integers and touch no memory of ours.
    let own = unsafe { libc::getpgrp() };
    if pgid > 1 && pgid != own {
        // SAFETY: as above; the guard keeps the target to the adapter's own group.
        unsafe { libc::kill(-pgid, libc::SIGKILL) };
    }
}
