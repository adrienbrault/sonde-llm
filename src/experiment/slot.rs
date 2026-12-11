//! `sonde-llm run`: generic GPU-slot runner backed by a `sonde-llm/host-adapter/v1` host adapter.
//!
//! Acquires an exclusive GPU slot through the adapter (pre-check hardware -> acquire/stop daily -> verify), runs an
//! arbitrary command `<CMD...>` with stdout/stderr streamed live, runs a post-check hardware verify, and either leaves
//! the daily down (`--keep-down` on clean exit 0 with passing checks) or restores the daily on any error, non-zero
//! exit, failed check, timeout, or signal.

use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Duration, Instant};

use serde::Serialize;

use super::adapter::{ADAPTER_SCHEMA, Adapter, BootRequest, Interrupts, LeaseState, Reply, Request, Verb, kill_group};
use super::{EXIT_INCOMPLETE, EXIT_OK, EXIT_OUTSTANDING, EXIT_REFUSED, Timeouts, checked, judge};
use crate::http::round3;

pub const RUN_SCHEMA: &str = "sonde-llm/run/v1";
const MAX_TIMEOUT_S: f64 = 2_592_000.0;

pub struct SlotArgs {
    pub adapter: PathBuf,
    pub arm: String,
    pub hold_s: f64,
    pub timeouts: Timeouts,
    pub keep_down: bool,
    pub json_out: Option<PathBuf>,
    pub cmd: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SlotReport {
    pub schema: String,
    pub lease: String,
    pub arm: String,
    pub cmd: Vec<String>,
    pub exit_code: Option<i32>,
    pub wall_s: f64,
    pub pre_check_ok: bool,
    pub post_check_ok: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub failed_checks: Vec<String>,
    pub interrupted: bool,
    pub timed_out: bool,
    pub kept_down: bool,
    pub restoration: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[allow(clippy::too_many_arguments)]
async fn call_verb(
    adapter: &Adapter,
    seq: &mut u64,
    lease: &str,
    verb: Verb,
    mut boot: Option<BootRequest>,
    timeout_s: f64,
    wait_s: f64,
    sig: &mut Interrupts,
    shield: bool,
) -> Result<Reply, String> {
    let id = *seq;
    *seq += 1;
    if let Some(b) = boot.as_mut() {
        b.call = id;
    }
    let req = Request { schema: ADAPTER_SCHEMA, verb, lease: lease.to_string(), timeout_s, boot, inject: None };
    let res = adapter.call(id, &req, Duration::from_secs_f64(wait_s), sig, shield).await;
    match res.reply {
        Ok(r) => Ok(r),
        Err(u) => Err(format!("{} {u:?}: {}", verb.as_str(), res.detail.unwrap_or_default())),
    }
}

async fn restore_slot(
    adapter: &Adapter,
    seq: &mut u64,
    lease: &str,
    t: Timeouts,
    sig: &mut Interrupts,
    itemized: bool,
) -> (String, bool) {
    let reply = call_verb(adapter, seq, lease, Verb::Restore, None, t.restore_s, t.restore_s, sig, true).await;
    let judged = reply.as_ref().map_err(|_| "restore_unknown").and_then(judge);
    match judged {
        Ok((outcome, route)) => {
            if route && itemized {
                match call_verb(adapter, seq, lease, Verb::Verify, None, t.verify_s, t.verify_s, sig, true).await {
                    Ok(v) if checked(&v, "restore").is_ok() => (outcome.to_string(), true),
                    _ => ("restore_check_failed".to_string(), false),
                }
            } else {
                (outcome.to_string(), true)
            }
        }
        Err(reason) => (reason.to_string(), false),
    }
}

fn write_report(path: &Option<PathBuf>, rep: &SlotReport) {
    let Some(p) = path else { return };
    if let Some(dir) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Ok(mut text) = serde_json::to_string_pretty(rep) {
        text.push('\n');
        let _ = std::fs::write(p, text);
    }
}

/// Run `<CMD...>` inside an exclusive GPU slot managed by `a.adapter`.
pub async fn run(a: SlotArgs) -> i32 {
    if !a.adapter.is_file() {
        tell!("invalid input: --adapter {}: no such file", a.adapter.display());
        return EXIT_REFUSED;
    }
    if a.cmd.is_empty() {
        tell!("invalid input: sonde-llm run needs a command after --");
        return EXIT_REFUSED;
    }
    let t = a.timeouts;
    if !(a.hold_s.is_finite() && a.hold_s > 0.0)
        || ![t.acquire_s, t.boot_s, t.verify_s, t.restore_s].iter().all(|s| *s > 0.0 && *s <= MAX_TIMEOUT_S)
    {
        tell!("invalid input: hold and timeouts must be positive finite seconds <= {MAX_TIMEOUT_S}");
        return EXIT_REFUSED;
    }
    let mut sig = match Interrupts::new() {
        Ok(s) => s,
        Err(e) => {
            tell!("invalid input: cannot watch signals: {e}");
            return EXIT_REFUSED;
        }
    };
    let tmp = match tempfile::tempdir() {
        Ok(d) => d,
        Err(e) => {
            tell!("cannot create adapter scratch dir: {e}");
            return EXIT_INCOMPLETE;
        }
    };
    let adapter = Adapter { exe: a.adapter.clone(), dir: tmp.path().to_path_buf() };
    let lease = format!("slot.{}.1", crate::workload::nonce());
    let mut seq = 1u64;
    let mut rep = SlotReport {
        schema: RUN_SCHEMA.into(),
        lease: lease.clone(),
        arm: a.arm.clone(),
        cmd: a.cmd.clone(),
        exit_code: None,
        wall_s: 0.0,
        pre_check_ok: false,
        post_check_ok: false,
        failed_checks: Vec::new(),
        interrupted: false,
        timed_out: false,
        kept_down: false,
        restoration: "not_held".into(),
        error: None,
    };

    // 1. Pre-check hardware before acquiring the lease.
    let pre = match call_verb(&adapter, &mut seq, &lease, Verb::Verify, None, t.verify_s, t.verify_s, &mut sig, false)
        .await
    {
        Ok(v) => v,
        Err(e) => {
            rep.error = Some(format!("pre-check verify failed: {e}"));
            tell!("FAIL: pre-check verify: {e}");
            write_report(&a.json_out, &rep);
            return EXIT_INCOMPLETE;
        }
    };
    let mut itemized = pre.checks.as_ref().is_some_and(|c| !c.is_empty());
    if let Err(f) = checked(&pre, "pre_check") {
        rep.failed_checks = f.checks;
        rep.error = Some(format!("pre-check failed: {}", f.detail));
        tell!("FAIL: pre-check: {}", f.detail);
        write_report(&a.json_out, &rep);
        return EXIT_REFUSED;
    }

    // 2. Acquire exclusive slot / stop daily via `boot`.
    let boot_req =
        BootRequest { arm: a.arm.clone(), call: 0, dry_run: false, hold_s: a.hold_s, acquire_timeout_s: t.acquire_s };
    let acquired = call_verb(
        &adapter,
        &mut seq,
        &lease,
        Verb::Boot,
        Some(boot_req),
        t.boot_s,
        t.boot_s + t.acquire_s,
        &mut sig,
        false,
    )
    .await;
    let boot_reply = match acquired {
        Ok(r) if r.state == LeaseState::Held && r.held => r,
        Ok(r) => {
            rep.error = Some(format!("slot not acquired: state {:?}", r.state));
            tell!("FAIL: slot not acquired ({:?})", r.state);
            let (rest, clean) = restore_slot(&adapter, &mut seq, &lease, t, &mut sig, itemized).await;
            rep.restoration = rest;
            write_report(&a.json_out, &rep);
            return if clean { EXIT_INCOMPLETE } else { EXIT_OUTSTANDING };
        }
        Err(e) => {
            rep.interrupted = sig.pending().is_some() || !sig.ignored.is_empty();
            rep.error = Some(format!("acquire failed: {e}"));
            tell!("FAIL: acquire: {e}");
            let (rest, clean) = restore_slot(&adapter, &mut seq, &lease, t, &mut sig, itemized).await;
            rep.restoration = rest;
            write_report(&a.json_out, &rep);
            return if clean { EXIT_INCOMPLETE } else { EXIT_OUTSTANDING };
        }
    };
    let remaining_s = boot_reply.lease_remaining_s.unwrap_or(a.hold_s);
    let acquired_at = Instant::now();

    // 3. Verify hardware checks after slot acquire.
    match call_verb(&adapter, &mut seq, &lease, Verb::Verify, None, t.verify_s, t.verify_s, &mut sig, false).await {
        Ok(v) => {
            itemized |= v.checks.as_ref().is_some_and(|c| !c.is_empty());
            if let Err(f) = checked(&v, "pre_check") {
                rep.failed_checks = f.checks;
                rep.error = Some(format!("post-acquire check failed: {}", f.detail));
                tell!("FAIL: post-acquire check: {}", f.detail);
                let (rest, clean) = restore_slot(&adapter, &mut seq, &lease, t, &mut sig, itemized).await;
                rep.restoration = rest;
                write_report(&a.json_out, &rep);
                return if clean { EXIT_REFUSED } else { EXIT_OUTSTANDING };
            }
            rep.pre_check_ok = true;
        }
        Err(e) => {
            rep.error = Some(format!("post-acquire verify failed: {e}"));
            tell!("FAIL: post-acquire verify: {e}");
            let (rest, clean) = restore_slot(&adapter, &mut seq, &lease, t, &mut sig, itemized).await;
            rep.restoration = rest;
            write_report(&a.json_out, &rep);
            return if clean { EXIT_INCOMPLETE } else { EXIT_OUTSTANDING };
        }
    }

    // 4. Execute `<CMD...>` with stdout/stderr streamed live, in its own process group.
    let cmd_start = Instant::now();
    let mut cmd = tokio::process::Command::new(&a.cmd[0]);
    cmd.args(&a.cmd[1..])
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .process_group(0)
        .kill_on_drop(true);
    if let Some(url) = &boot_reply.base_url {
        cmd.env("SONDE_BASE_URL", url);
    }
    cmd.env("SONDE_LEASE", &lease);
    match cmd.spawn() {
        Ok(mut child) => {
            let budget_left = (remaining_s - acquired_at.elapsed().as_secs_f64()).max(1.0);
            let deadline = tokio::time::Instant::now() + Duration::from_secs_f64(budget_left);
            tokio::select! {
                res = child.wait() => match res {
                    Ok(status) => rep.exit_code = status.code(),
                    Err(e) => rep.error = Some(format!("command wait failed: {e}")),
                },
                _ = tokio::time::sleep_until(deadline) => {
                    rep.timed_out = true;
                    rep.error = Some("command exceeded remaining slot hold".into());
                    kill_group(&child);
                    let _ = child.start_kill();
                    let _ = tokio::time::timeout(Duration::from_secs(10), child.wait()).await;
                }
                s = sig.recv() => {
                    rep.interrupted = true;
                    rep.error = Some(format!("interrupted by {s}"));
                    kill_group(&child);
                    let _ = child.start_kill();
                    let _ = tokio::time::timeout(Duration::from_secs(10), child.wait()).await;
                }
            }
        }
        Err(e) => {
            rep.error = Some(format!("failed to start {}: {e}", a.cmd[0]));
            tell!("FAIL: start {}: {e}", a.cmd[0]);
        }
    }
    rep.wall_s = round3(cmd_start.elapsed().as_secs_f64());

    // 5. Post-check hardware (when not interrupted or timed out).
    if !rep.interrupted && !rep.timed_out {
        match call_verb(&adapter, &mut seq, &lease, Verb::Verify, None, t.verify_s, t.verify_s, &mut sig, false).await {
            Ok(v) => {
                itemized |= v.checks.as_ref().is_some_and(|c| !c.is_empty());
                if let Err(f) = checked(&v, "post_check") {
                    rep.failed_checks = f.checks;
                    rep.error = Some(format!("post-check failed: {}", f.detail));
                    tell!("FAIL: post-check: {}", f.detail);
                } else {
                    rep.post_check_ok = true;
                }
            }
            Err(e) => {
                rep.error = Some(format!("post-check verify failed: {e}"));
                tell!("FAIL: post-check verify: {e}");
            }
        }
    }

    // 6. Keep down on clean exit 0 with passing checks + `--keep-down`; otherwise ALWAYS restore.
    let clean_success = rep.exit_code == Some(0)
        && rep.pre_check_ok
        && rep.post_check_ok
        && !rep.interrupted
        && !rep.timed_out
        && sig.pending().is_none()
        && rep.error.is_none();
    let restore_clean = if a.keep_down && clean_success {
        rep.kept_down = true;
        rep.restoration = "kept_down".into();
        say!("kept_down: daily restore skipped (--keep-down)");
        true
    } else {
        let (rest, clean) = restore_slot(&adapter, &mut seq, &lease, t, &mut sig, itemized).await;
        rep.restoration = rest;
        clean
    };

    write_report(&a.json_out, &rep);

    if !restore_clean {
        EXIT_OUTSTANDING
    } else if !rep.post_check_ok && !rep.interrupted && !rep.timed_out {
        EXIT_REFUSED
    } else if rep.interrupted || rep.timed_out {
        EXIT_INCOMPLETE
    } else {
        rep.exit_code.unwrap_or(if rep.error.is_none() { EXIT_OK } else { EXIT_INCOMPLETE })
    }
}
