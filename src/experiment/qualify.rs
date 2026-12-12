//! Qualification under `--qualify`, for a candidate the run found adoptable: unified `sonde-llm qualify`
//! (boot-audit when a boot log was captured, strict gate with deferred deep prefill, and `bench --mode qualify`
//! sharing one deep prefill ramp) as a single child of this very build (`std::env::current_exe()`), its output under
//! `RUN/qualify/` (private), its exit and file hashes journaled. One boot per arm: on the candidate's live boot, before
//! the restore. Same boot (a runtime switch is not the candidate as served), or a run whose candidate boot is gone: the
//! candidate alone on a new lease, after the restore and the cleanup check. Only a judgement (the child's exit, the
//! receipt's publishability) is journaled `qualified`, and it is final; a stop before one (a signal, the host not
//! acquired, the hold, a stale candidate) leaves it `not_run`.

use std::ffi::OsString;
use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};

use serde_json::json;

use super::adapter::kill_group;
use super::blocks::write_synced;
use super::{Attempt, Fail, Runner, Setup, fail};
use crate::bench::receipt::Receipt;
use crate::bench::score::sha256_bytes;
use crate::http::round3;
use crate::schema::GateReport;

impl Runner {
    /// One child, `sonde-llm ARGS`, in its own process group (a terminal's Ctrl-C reaches only the runner), the group
    /// killed at the deadline or on a signal. Its exit code; one a signal ended gave no judgement.
    async fn child(&mut self, a: &Attempt, step: &'static str, args: Vec<OsString>, end: Instant) -> Result<i32, Fail> {
        let log = |x: &str| std::fs::File::create(self.dir.join("qualify").join(format!("{}-{step}.{x}", a.n)));
        let exe = std::env::current_exe();
        // Tests only: the fake adapter stands in for this build's `gate` and `bench`.
        #[cfg(feature = "fake-adapter")]
        let exe = std::env::var_os("SONDE_FAKE_QUALIFY").map_or(exe, |p| Ok(p.into()));
        let spawned = exe.and_then(|exe| {
            let mut cmd = tokio::process::Command::new(exe);
            cmd.args(&args).stdin(Stdio::null()).stdout(log("out")?).stderr(log("err")?);
            cmd.process_group(0).kill_on_drop(true).spawn()
        });
        let mut child = spawned.map_err(|e| fail("qualify", "child_unknown", format!("{step}: {e}")))?;
        let t0 = Instant::now();
        let ended = tokio::select! {
            r = child.wait() => r.map_err(|e| ("child_unknown", format!("{step}: {e}"))),
            _ = tokio::time::sleep_until(end.into()) => Err(("hold_exhausted", format!("{step} ran past the hold"))),
            sig = self.sig.recv() => Err(("interrupted", format!("{sig} during {step}"))),
        };
        let code = match ended {
            Ok(status) => status.code(),
            Err((kind, detail)) => {
                // Its own group, so what it started dies too (the leader is unreaped, so the pgid is still its), then
                // the leader by its pid.
                kill_group(&child);
                let _ = child.start_kill();
                let _ = tokio::time::timeout(Duration::from_secs(10), child.wait()).await;
                self.interrupted |= kind == "interrupted";
                return Err(fail("qualify", kind, detail));
            }
        };
        let wall = round3(t0.elapsed().as_secs_f64());
        self.note("qualify_step", json!({"attempt": a.n, "step": step, "exit": code, "wall_s": wall}));
        code.ok_or_else(|| fail("qualify", "child_signaled", format!("{step} ended by a signal")))
    }

    /// The candidate served now, qualified: passed when gate and bench both exit 0 and the receipt is publishable
    /// (its own judgement), failed on any other exit or receipt. A stop before that judgement is `aborted`.
    pub(super) async fn qualify_here(&mut self, a: &Attempt, s: &Setup) -> Result<(), Fail> {
        let r = self.qualify_children(a, s).await;
        match &r {
            Ok(passed) => self.qualification = Some(*passed),
            Err(f) => self.aborted = Some(f.kind),
        }
        r.map(|_| ())
    }

    async fn qualify_children(&mut self, a: &Attempt, s: &Setup) -> Result<bool, Fail> {
        let cand = &s.plan.inputs.candidate;
        self.verify_arm(a).await?;
        // Outside the plan's budget, inside the hold: priced only by the restore it must leave room for.
        self.gate(a, s, "qualification", cand, None)?;
        let ready = self.serving.clone().unwrap_or_default();
        let argv = self.promised.iter().find(|(x, _)| x == cand).map(|(_, w)| w.argv.clone()).unwrap_or_default();
        let path = |x: &str| self.dir.join("qualify").join(format!("{}-{x}", a.n));
        let (launcher, report, receipt) = (path("argv.json"), path("gate.json"), path("qualify.json"));
        let argv = serde_json::to_vec(&argv).unwrap_or_default();
        write_synced(&launcher, &argv).map_err(|e| fail("qualify", "child_unknown", e.to_string()))?;
        let field = |f: &str| OsString::from(ready[f].as_str().unwrap_or_default());
        let left = (self.remaining(s.hold_s) - s.plan.cost("restore").unwrap_or(0.0)).max(0.0);
        let end = Instant::now() + Duration::from_secs_f64(left);
        let digest = ready["image_digest"].as_str().unwrap_or_default();
        let mut cmd: Vec<OsString> = vec![
            "qualify".into(),
            "--base-url".into(),
            field("base_url"),
            "--model".into(),
            field("model"),
            "--profile".into(),
            s.profile_path.clone().into_os_string(),
            "--launcher".into(),
            launcher.as_os_str().to_owned(),
            "--image-digest".into(),
            digest.into(),
            "--gate-out".into(),
            report.as_os_str().to_owned(),
            "--receipt-out".into(),
            receipt.as_os_str().to_owned(),
            "--budget".into(),
            format!("{left:.3}").into(),
        ];
        if let Some(env) = ready["api_key_env"].as_str() {
            cmd.extend(["--api-key-env".into(), env.into()]);
        }
        let boot_log = path(&format!("{cand}-boot.log"));
        if boot_log.is_file() {
            cmd.extend([
                "--boot-log".into(),
                boot_log.as_os_str().to_owned(),
                "--boot-audit-out".into(),
                path("boot-audit.json").as_os_str().to_owned(),
            ]);
        }
        let code = self.child(a, "qualify", cmd, end).await?;
        let bytes = |p: &Path| std::fs::read(p).ok();
        let gate_bytes = bytes(&report);
        let receipt_bytes = bytes(&receipt);
        let gate_passed = gate_bytes
            .as_deref()
            .and_then(|b| serde_json::from_slice::<GateReport>(b).ok())
            .is_some_and(|g| g.exit_code() == 0);
        let (gate_exit, bench_exit) =
            if receipt_bytes.is_some() || (code == 0 && gate_passed) { (0, Some(code)) } else { (code, None) };
        let publishable = code == 0
            && receipt_bytes
                .as_deref()
                .and_then(|b| serde_json::from_slice::<Receipt>(b).ok())
                .is_some_and(|r| r.unpublishable().is_empty());
        let status = if publishable { "passed" } else { "failed" };
        say!(
            "qualification: {status} (qualify exit {code}, gate exit {gate_exit}, bench exit {})",
            bench_exit.map_or("—".into(), |b| b.to_string())
        );
        self.note(
            "qualified",
            json!({"attempt": a.n, "status": status, "qualify_exit": code, "gate_exit": gate_exit,
                "gate_report_sha256": gate_bytes.as_deref().map(sha256_bytes), "bench_exit": bench_exit,
                "receipt_sha256": receipt_bytes.as_deref().map(sha256_bytes), "publishable": publishable}),
        );
        Ok(publishable)
    }

    /// The candidate alone on a new lease: its dry run (still the measured candidate, else stale), boot, verify, the
    /// children, then the restore. A failure before the judgement aborts the qualification, never the measurement.
    pub(super) async fn qualify_attempt(&mut self, s: &Setup) {
        let Ok(a) = self.open(s, "qualify") else { return self.aborted = Some("not_opened") };
        let cand = s.plan.inputs.candidate.clone();
        let r = async {
            self.verify(&a, false).await?;
            let want = self.dry_run(&a, s, &cand).await?;
            self.stale(&cand, &want)?;
            self.promised = vec![(cand.clone(), want.clone())];
            self.boot_arm(&a, s, &cand, &want).await?;
            self.qualify_here(&a, s).await
        }
        .await;
        if let Err(f) = &r {
            self.aborted.get_or_insert(f.kind);
            self.failed(&a, f);
        }
        if s.keep_down
            && r.is_ok()
            && self.qualification == Some(true)
            && !self.interrupted
            && self.sig.pending().is_none()
            && !self.broken
        {
            self.keep_down_close(&a);
        } else {
            self.restore(&a).await;
        }
    }
}
