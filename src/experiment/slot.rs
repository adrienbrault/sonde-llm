//! `sonde-llm run`: generic GPU-slot runner backed by a `sonde-llm/host-adapter/v1` host adapter.
//!
//! Acquires an exclusive GPU slot through the adapter (pre-check hardware -> acquire/stop daily -> verify), runs an
//! optional `--pre-cmd`, then `<CMD...>` with stdout/stderr streamed live, then an optional `--post-cmd`, runs a
//! post-check hardware verify, and either leaves the daily down (`--keep-down` on clean exit 0 with passing checks)
//! or restores the daily on any error, non-zero exit, failed check, timeout, or signal. A failing pre-cmd aborts
//! before the main command. The post-cmd still runs after a non-zero main command so a runtime toggle can be reset.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use serde::Serialize;
use tokio::io::AsyncReadExt;

use super::adapter::{ADAPTER_SCHEMA, Adapter, BootRequest, Interrupts, LeaseState, Reply, Request, Verb, kill_group};
use super::{EXIT_INCOMPLETE, EXIT_OK, EXIT_OUTSTANDING, EXIT_REFUSED, Timeouts, checked, judge};
use crate::http::round3;
use crate::schema::ScriptResult;

pub const RUN_SCHEMA: &str = "sonde-llm/run/v1";
const MAX_TIMEOUT_S: f64 = 2_592_000.0;
/// Last bytes of a command's stderr kept for the failure recap. The live stream is not truncated.
const STDERR_TAIL_MAX: usize = 4096;

pub struct SlotArgs {
    pub adapter: PathBuf,
    pub arm: String,
    pub hold_s: f64,
    pub timeouts: Timeouts,
    pub keep_down: bool,
    /// `sh -c` inside the slot, before the main command. Non-zero aborts the command and restores.
    pub pre_cmd: Option<String>,
    /// `sh -c` inside the slot, after the main command and before release. Skipped on timeout or signal.
    pub post_cmd: Option<String>,
    pub json_out: Option<PathBuf>,
    /// Optional structured script result JSON (`sonde-llm/script-result/v1`) to embed into `--json-out`.
    pub result_file: Option<PathBuf>,
    pub cmd: Vec<String>,
}

fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SlotReport {
    pub schema: String,
    pub lease: String,
    pub arm: String,
    pub cmd: Vec<String>,
    /// Main command exit. Null when `--pre-cmd` aborted before it started.
    pub exit_code: Option<i32>,
    pub pre_exit: Option<i32>,
    pub cmd_exit: Option<i32>,
    pub post_exit: Option<i32>,
    /// Main command wall time. Zero when it did not start.
    pub wall_s: f64,
    /// Wall time of the pre-cmd, main command, and post-cmd that actually ran.
    pub duration_s: f64,
    pub pre_check_ok: bool,
    pub post_check_ok: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub failed_checks: Vec<String>,
    pub interrupted: bool,
    pub timed_out: bool,
    pub kept_down: bool,
    /// True when the daily restore finished cleanly. False when the slot was kept down or restore did not.
    pub restored: bool,
    pub restoration: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stderr_tail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub script_result: Option<ScriptResult>,
    #[serde(skip_serializing_if = "is_false")]
    pub correctness_failed: bool,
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
        let tmp = p.with_extension("json.tmp");
        if std::fs::write(&tmp, text).is_ok() {
            let _ = std::fs::rename(&tmp, p);
        }
    }
}

#[derive(Debug, Clone, Default)]
struct CmdOutcome {
    exit_code: Option<i32>,
    stderr_tail: String,
    duration_s: f64,
    timed_out: bool,
    interrupted: bool,
    error: Option<String>,
}

fn command_ok(o: &CmdOutcome) -> bool {
    o.exit_code == Some(0) && o.error.is_none() && !o.timed_out && !o.interrupted
}

fn failure_line(phase: &str, o: &CmdOutcome) -> String {
    if o.timed_out {
        return format!("{phase} exceeded remaining slot hold");
    }
    if o.interrupted {
        return o.error.clone().unwrap_or_else(|| format!("{phase} interrupted"));
    }
    if let Some(err) = &o.error {
        return if err.starts_with("failed to start") { err.clone() } else { format!("{phase}: {err}") };
    }
    format!("{phase} exited {}", o.exit_code.unwrap_or(-1))
}

fn shell_argv(cmd: &str) -> Vec<String> {
    vec!["sh".into(), "-c".into(), cmd.to_string()]
}

/// Drop a partial first line once the buffer has been cut down to the tail.
fn finish_tail(acc: &[u8], dropped: bool) -> String {
    let text = String::from_utf8_lossy(acc).into_owned();
    if !dropped {
        return text;
    }
    match text.find('\n') {
        Some(i) if i + 1 < text.len() => text[i + 1..].to_string(),
        _ => text,
    }
}

async fn drain_stderr(mut stderr: tokio::process::ChildStderr) -> String {
    let mut acc = Vec::new();
    let mut buf = [0u8; 1024];
    let mut dropped = false;
    loop {
        let n = match stderr.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        // Same path as `tell!`: stderr is a terminal or a pipe the parent is already reading.
        let _ = std::io::Write::write_all(&mut std::io::stderr(), &buf[..n]);
        acc.extend_from_slice(&buf[..n]);
        if acc.len() > STDERR_TAIL_MAX {
            acc.drain(..acc.len() - STDERR_TAIL_MAX);
            dropped = true;
        }
    }
    finish_tail(&acc, dropped)
}

/// What actually runs a slot command. Production spawns a process; tests script a [`MockShell`].
trait Shell {
    async fn run(&mut self, argv: &[String], env: &[(String, String)]) -> CmdOutcome;
}

struct OsShell<'a> {
    sig: &'a mut Interrupts,
    acquired_at: Instant,
    remaining_s: f64,
}

impl Shell for OsShell<'_> {
    async fn run(&mut self, argv: &[String], env: &[(String, String)]) -> CmdOutcome {
        let left = (self.remaining_s - self.acquired_at.elapsed().as_secs_f64()).max(1.0);
        run_process(argv, env, left, self.sig).await
    }
}

async fn run_process(argv: &[String], env: &[(String, String)], budget_s: f64, sig: &mut Interrupts) -> CmdOutcome {
    let started = Instant::now();
    let mut outcome = CmdOutcome::default();
    if argv.is_empty() {
        outcome.error = Some("empty command".into());
        return outcome;
    }
    let mut cmd = tokio::process::Command::new(&argv[0]);
    cmd.args(&argv[1..])
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::piped())
        .process_group(0)
        .kill_on_drop(true);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) => {
            outcome.duration_s = round3(started.elapsed().as_secs_f64());
            outcome.error = Some(format!("failed to start {}: {e}", argv[0]));
            return outcome;
        }
    };
    // Read stderr on the side so a full pipe cannot stall the child, and so a failure can reprint the tail.
    let stderr = child.stderr.take();
    let drain = tokio::spawn(async move {
        match stderr {
            Some(stderr) => drain_stderr(stderr).await,
            None => String::new(),
        }
    });
    let deadline = tokio::time::Instant::now() + Duration::from_secs_f64(budget_s.max(1.0));
    tokio::select! {
        res = child.wait() => match res {
            Ok(status) => {
                outcome.exit_code = status.code();
                if outcome.exit_code.is_none() {
                    use std::os::unix::process::ExitStatusExt;
                    let sig_num = status.signal().map(|s| format!("signal {s}")).unwrap_or_else(|| "signal".into());
                    outcome.error = Some(format!("command terminated by {sig_num}"));
                }
            }
            Err(e) => outcome.error = Some(format!("command wait failed: {e}")),
        },
        _ = tokio::time::sleep_until(deadline) => {
            outcome.timed_out = true;
            outcome.error = Some("exceeded remaining slot hold".into());
            kill_group(&child);
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_secs(10), child.wait()).await;
        }
        s = sig.recv() => {
            outcome.interrupted = true;
            outcome.error = Some(format!("interrupted by {s}"));
            kill_group(&child);
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_secs(10), child.wait()).await;
        }
    }
    // A stuck reader must not hold the restore. The live bytes were already written as they arrived.
    outcome.stderr_tail = match tokio::time::timeout(Duration::from_secs(2), drain).await {
        Ok(Ok(tail)) => tail,
        _ => String::new(),
    };
    outcome.duration_s = round3(started.elapsed().as_secs_f64());
    outcome
}

#[derive(Debug, Default)]
struct PhaseReport {
    pre_exit: Option<i32>,
    cmd_exit: Option<i32>,
    post_exit: Option<i32>,
    duration_s: f64,
    cmd_wall_s: f64,
    timed_out: bool,
    interrupted: bool,
    stderr_tail: String,
    error: Option<String>,
}

impl PhaseReport {
    fn note(&mut self, phase: &str, outcome: &CmdOutcome) {
        self.duration_s += outcome.duration_s;
        self.timed_out |= outcome.timed_out;
        self.interrupted |= outcome.interrupted;
        if !command_ok(outcome) && self.error.is_none() {
            self.error = Some(failure_line(phase, outcome));
        }
        let tail = outcome.stderr_tail.trim();
        if !command_ok(outcome) && !tail.is_empty() {
            if !self.stderr_tail.is_empty() {
                self.stderr_tail.push('\n');
            }
            self.stderr_tail.push_str(phase);
            self.stderr_tail.push_str(" stderr tail:\n");
            self.stderr_tail.push_str(tail);
        }
    }
}

/// Pre, then the main command, then post. A failed pre-cmd stops the rest. Timeout or a signal skips post; a
/// non-zero main command still runs post so the caller can undo a toggle.
async fn run_phases<S: Shell>(
    shell: &mut S,
    pre: Option<&str>,
    cmd: &[String],
    post: Option<&str>,
    env: &[(String, String)],
) -> PhaseReport {
    let mut rep = PhaseReport::default();
    if let Some(pre) = pre {
        let outcome = shell.run(&shell_argv(pre), env).await;
        rep.pre_exit = outcome.exit_code;
        rep.note("pre-cmd", &outcome);
        if !command_ok(&outcome) {
            rep.duration_s = round3(rep.duration_s);
            return rep;
        }
    }
    let outcome = shell.run(cmd, env).await;
    rep.cmd_exit = outcome.exit_code;
    rep.cmd_wall_s = outcome.duration_s;
    let stop = outcome.timed_out || outcome.interrupted;
    rep.note("command", &outcome);
    if stop {
        rep.duration_s = round3(rep.duration_s);
        return rep;
    }
    if let Some(post) = post {
        let outcome = shell.run(&shell_argv(post), env).await;
        rep.post_exit = outcome.exit_code;
        rep.note("post-cmd", &outcome);
    }
    rep.duration_s = round3(rep.duration_s);
    rep
}

fn blank_hook(cmd: &Option<String>) -> bool {
    cmd.as_ref().is_some_and(|s| s.trim().is_empty())
}

/// Read and validate `--result-file` if it exists; `Ok(None)` when absent.
fn load_script_result(path: &Path) -> Result<Option<ScriptResult>, String> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    ScriptResult::parse(&bytes).map(Some)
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
    if blank_hook(&a.pre_cmd) || blank_hook(&a.post_cmd) {
        tell!("invalid input: --pre-cmd and --post-cmd must be non-empty");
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
        pre_exit: None,
        cmd_exit: None,
        post_exit: None,
        wall_s: 0.0,
        duration_s: 0.0,
        pre_check_ok: false,
        post_check_ok: false,
        failed_checks: Vec::new(),
        interrupted: false,
        timed_out: false,
        kept_down: false,
        restored: false,
        restoration: "not_held".into(),
        stderr_tail: None,
        error: None,
        script_result: None,
        correctness_failed: false,
    };

    // 1. Pre-check hardware before acquiring the lease.
    let pre = match call_verb(&adapter, &mut seq, &lease, Verb::Verify, None, t.verify_s, t.verify_s, &mut sig, false)
        .await
    {
        Ok(v) => v,
        Err(e) => {
            rep.interrupted |= sig.pending().is_some() || !sig.ignored.is_empty();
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
            rep.restored = clean;
            write_report(&a.json_out, &rep);
            return if clean { EXIT_INCOMPLETE } else { EXIT_OUTSTANDING };
        }
        Err(e) => {
            rep.interrupted = sig.pending().is_some() || !sig.ignored.is_empty();
            rep.error = Some(format!("acquire failed: {e}"));
            tell!("FAIL: acquire: {e}");
            let (rest, clean) = restore_slot(&adapter, &mut seq, &lease, t, &mut sig, itemized).await;
            rep.restoration = rest;
            rep.restored = clean;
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
                rep.restored = clean;
                write_report(&a.json_out, &rep);
                return if clean { EXIT_REFUSED } else { EXIT_OUTSTANDING };
            }
            rep.pre_check_ok = true;
        }
        Err(e) => {
            rep.interrupted |= sig.pending().is_some() || !sig.ignored.is_empty();
            rep.error = Some(format!("post-acquire verify failed: {e}"));
            tell!("FAIL: post-acquire verify: {e}");
            let (rest, clean) = restore_slot(&adapter, &mut seq, &lease, t, &mut sig, itemized).await;
            rep.restoration = rest;
            rep.restored = clean;
            write_report(&a.json_out, &rep);
            return if clean { EXIT_INCOMPLETE } else { EXIT_OUTSTANDING };
        }
    }

    // 4. Pre-cmd, main command, post-cmd. Stdout stays inherited; stderr is streamed live and tailed on failure.
    let mut env = vec![("SONDE_LEASE".to_string(), lease.clone())];
    if let Some(url) = boot_reply.base_url.clone() {
        env.push(("SONDE_BASE_URL".to_string(), url));
    }
    let phases = {
        let mut shell = OsShell { sig: &mut sig, acquired_at, remaining_s };
        run_phases(&mut shell, a.pre_cmd.as_deref(), &a.cmd, a.post_cmd.as_deref(), &env).await
    };
    rep.pre_exit = phases.pre_exit;
    rep.cmd_exit = phases.cmd_exit;
    rep.exit_code = phases.cmd_exit;
    rep.post_exit = phases.post_exit;
    rep.wall_s = round3(phases.cmd_wall_s);
    rep.duration_s = phases.duration_s;
    rep.timed_out = phases.timed_out;
    rep.interrupted = phases.interrupted;
    if let Some(err) = &phases.error {
        if phases.stderr_tail.is_empty() {
            tell!("FAIL: {err}");
        } else {
            tell!("FAIL: {err}\n{}", phases.stderr_tail);
        }
    }
    rep.error = phases.error;
    if !phases.stderr_tail.is_empty() {
        rep.stderr_tail = Some(phases.stderr_tail);
    }

    let mut result_file_invalid = false;
    if let Some(result_path) = &a.result_file {
        match load_script_result(result_path) {
            Ok(Some(res)) => {
                if res.has_correctness_failure() {
                    rep.correctness_failed = true;
                    let bad: Vec<&str> =
                        res.metrics.iter().filter(|m| m.correctness == Some(false)).map(|m| m.name.as_str()).collect();
                    tell!(
                        "WARN: --result-file {} reported correctness=false for: {}",
                        result_path.display(),
                        bad.join(", ")
                    );
                }
                rep.script_result = Some(res);
            }
            Ok(None) => {}
            Err(e) => {
                let msg = format!("invalid --result-file {}: {e}", result_path.display());
                if rep.error.is_none() {
                    rep.error = Some(msg.clone());
                }
                tell!("FAIL: {msg}");
                result_file_invalid = true;
            }
        }
    }

    // 5. Post-check hardware (when not interrupted or timed out).
    if !rep.interrupted && !rep.timed_out {
        match call_verb(&adapter, &mut seq, &lease, Verb::Verify, None, t.verify_s, t.verify_s, &mut sig, false).await {
            Ok(v) => {
                itemized |= v.checks.as_ref().is_some_and(|c| !c.is_empty());
                if let Err(f) = checked(&v, "post_check") {
                    rep.failed_checks = f.checks;
                    let msg = format!("post-check failed: {}", f.detail);
                    rep.error = Some(match rep.error.take() {
                        Some(prev) => format!("{prev}; {msg}"),
                        None => msg,
                    });
                    tell!("FAIL: post-check: {}", f.detail);
                } else {
                    rep.post_check_ok = true;
                }
            }
            Err(e) => {
                rep.interrupted |= sig.pending().is_some() || !sig.ignored.is_empty();
                let msg = format!("post-check verify failed: {e}");
                rep.error = Some(match rep.error.take() {
                    Some(prev) => format!("{prev}; {msg}"),
                    None => msg,
                });
                tell!("FAIL: post-check verify: {e}");
            }
        }
    }

    // 6. Keep down on clean exit 0 with passing checks + `--keep-down`; otherwise ALWAYS restore.
    let hooks_ok = a.pre_cmd.is_none() || rep.pre_exit == Some(0);
    let post_ok = a.post_cmd.is_none() || rep.post_exit == Some(0);
    let clean_success = rep.exit_code == Some(0)
        && hooks_ok
        && post_ok
        && rep.pre_check_ok
        && rep.post_check_ok
        && !rep.correctness_failed
        && !rep.interrupted
        && !rep.timed_out
        && sig.pending().is_none()
        && rep.error.is_none();
    let restore_clean = if a.keep_down && clean_success {
        rep.kept_down = true;
        rep.restoration = "kept_down".into();
        rep.restored = false;
        say!("kept_down: daily restore skipped (--keep-down)");
        true
    } else {
        let (rest, clean) = restore_slot(&adapter, &mut seq, &lease, t, &mut sig, itemized).await;
        rep.restoration = rest;
        rep.restored = clean;
        clean
    };

    write_report(&a.json_out, &rep);

    if !restore_clean {
        EXIT_OUTSTANDING
    } else if !rep.post_check_ok && !rep.interrupted && !rep.timed_out {
        EXIT_REFUSED
    } else if rep.interrupted || rep.timed_out {
        EXIT_INCOMPLETE
    } else if let Some(code) = rep.pre_exit.filter(|c| *c != 0) {
        code
    } else if rep.exit_code == Some(0)
        && let Some(code) = rep.post_exit.filter(|c| *c != 0)
    {
        code
    } else if (result_file_invalid || rep.correctness_failed) && rep.exit_code == Some(0) {
        EXIT_REFUSED
    } else {
        rep.exit_code.unwrap_or(if rep.error.is_none() { EXIT_OK } else { EXIT_INCOMPLETE })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    struct MockShell {
        calls: Vec<Vec<String>>,
        script: VecDeque<CmdOutcome>,
    }

    impl Shell for MockShell {
        async fn run(&mut self, argv: &[String], _env: &[(String, String)]) -> CmdOutcome {
            self.calls.push(argv.to_vec());
            self.script.pop_front().unwrap_or_else(|| CmdOutcome {
                error: Some("mock shell has no scripted result".into()),
                ..CmdOutcome::default()
            })
        }
    }

    fn outcome(exit_code: Option<i32>, tail: &str, duration_s: f64) -> CmdOutcome {
        CmdOutcome { exit_code, stderr_tail: tail.into(), duration_s, ..CmdOutcome::default() }
    }

    fn argv_text(calls: &[Vec<String>]) -> Vec<String> {
        calls.iter().map(|c| c.join(" ")).collect()
    }

    #[test]
    fn stderr_tail_starts_on_a_line_after_truncation() {
        let raw = format!("{}\nkept-sentinel\n", "a".repeat(STDERR_TAIL_MAX + 32));
        let mut acc = raw.into_bytes();
        let mut dropped = false;
        if acc.len() > STDERR_TAIL_MAX {
            acc.drain(..acc.len() - STDERR_TAIL_MAX);
            dropped = true;
        }
        let tail = finish_tail(&acc, dropped);
        assert_eq!(tail, "kept-sentinel\n");
        assert_eq!(finish_tail(b"short-line\n", false), "short-line\n");
    }

    #[tokio::test]
    async fn mock_shell_pre_cmd_failure_skips_the_command_and_keeps_the_stderr_tail() {
        let mut shell =
            MockShell { calls: Vec::new(), script: VecDeque::from([outcome(Some(7), "pre-boom-sentinel\n", 0.25)]) };
        let rep = run_phases(&mut shell, Some("toggle-on"), &["bench".into()], Some("toggle-off"), &[]).await;
        assert_eq!(argv_text(&shell.calls), vec!["sh -c toggle-on"]);
        assert_eq!((rep.pre_exit, rep.cmd_exit, rep.post_exit), (Some(7), None, None));
        assert_eq!(rep.duration_s, 0.25);
        assert!(rep.stderr_tail.contains("pre-cmd stderr tail:") && rep.stderr_tail.contains("pre-boom-sentinel"));
        assert!(rep.error.unwrap().contains("pre-cmd exited 7"));
    }

    #[tokio::test]
    async fn mock_shell_runs_post_cmd_after_a_failed_command() {
        let mut shell = MockShell {
            calls: Vec::new(),
            script: VecDeque::from([
                outcome(Some(0), "", 0.1),
                outcome(Some(3), "cmd-fail-tail\n", 1.5),
                outcome(Some(0), "", 0.2),
            ]),
        };
        let rep =
            run_phases(&mut shell, Some("toggle-on"), &["bench".into(), "--n".into()], Some("toggle-off"), &[]).await;
        assert_eq!(
            argv_text(&shell.calls),
            vec!["sh -c toggle-on".to_string(), "bench --n".to_string(), "sh -c toggle-off".to_string()]
        );
        assert_eq!((rep.pre_exit, rep.cmd_exit, rep.post_exit), (Some(0), Some(3), Some(0)));
        assert_eq!(rep.duration_s, round3(0.1 + 1.5 + 0.2));
        assert_eq!(rep.cmd_wall_s, 1.5);
        assert!(rep.stderr_tail.contains("command stderr tail:\ncmd-fail-tail"));
        assert!(!rep.stderr_tail.contains("post-cmd"));
    }

    #[tokio::test]
    async fn mock_shell_skips_post_cmd_when_the_command_times_out() {
        let mut shell = MockShell {
            calls: Vec::new(),
            script: VecDeque::from([CmdOutcome {
                timed_out: true,
                error: Some("exceeded remaining slot hold".into()),
                duration_s: 2.0,
                stderr_tail: "still-running\n".into(),
                ..CmdOutcome::default()
            }]),
        };
        let rep = run_phases(&mut shell, None, &["bench".into()], Some("toggle-off"), &[]).await;
        assert_eq!(argv_text(&shell.calls), vec!["bench"]);
        assert!(rep.timed_out);
        assert_eq!(rep.post_exit, None);
        assert!(rep.stderr_tail.contains("still-running"));
        assert!(rep.error.unwrap().contains("command exceeded remaining slot hold"));
    }

    #[tokio::test]
    async fn mock_shell_records_exits_and_a_post_cmd_failure() {
        let mut shell = MockShell {
            calls: Vec::new(),
            script: VecDeque::from([
                outcome(Some(0), "", 1.0),
                outcome(Some(0), "", 2.0),
                outcome(Some(5), "post-boom\n", 0.5),
            ]),
        };
        let rep = run_phases(&mut shell, Some(":"), &["true".into()], Some("reset"), &[]).await;
        assert_eq!(shell.calls.len(), 3);
        assert_eq!((rep.pre_exit, rep.cmd_exit, rep.post_exit), (Some(0), Some(0), Some(5)));
        assert_eq!(rep.duration_s, 3.5);
        assert!(rep.error.unwrap().contains("post-cmd exited 5"));
        assert!(rep.stderr_tail.contains("post-cmd stderr tail:\npost-boom"));
    }

    #[test]
    fn load_script_result_handles_missing_valid_and_invalid_files() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.json");
        assert_eq!(load_script_result(&missing).unwrap(), None);

        let valid = dir.path().join("ok.json");
        std::fs::write(
            &valid,
            serde_json::to_vec(&serde_json::json!({
                "schema": crate::schema::SCRIPT_RESULT_SCHEMA,
                "candidate": "c1",
                "metrics": [{"name": "tok_s", "value": 42.0, "unit": "tok/s", "direction": "higher", "correctness": false}]
            }))
            .unwrap(),
        )
        .unwrap();
        let loaded = load_script_result(&valid).unwrap().unwrap();
        assert!(loaded.has_correctness_failure());

        let bad = dir.path().join("bad.json");
        std::fs::write(&bad, b"{not json").unwrap();
        assert!(load_script_result(&bad).is_err());
    }
}
