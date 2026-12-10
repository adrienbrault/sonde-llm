//! `experiment run --pairs 0` and `experiment status` against the scripted fake adapter (feature `fake-adapter`):
//! the lease, the journal, reconcile, restore on every path and the exit table. Each test owns its directory, its
//! loopback listener (which must see zero requests) and its fake host.
#![cfg(all(unix, feature = "fake-adapter"))]

use std::collections::BTreeSet;
use std::net::TcpListener;
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

/// Planted by the fake in every free-text field it returns.
const SENTINEL: &str = "SENTINEL-HOST-5c1e";
const HOLD: Option<&str> = Some("3600");

fn fixture(p: &str) -> String {
    format!("{}/tests/fixtures/plan/drafter/{p}", env!("CARGO_MANIFEST_DIR"))
}

struct Lab {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    listener: TcpListener,
    /// Generous for every verb a test does not time out on purpose, so load never decides an outcome.
    timeouts: Vec<(&'static str, &'static str)>,
}

fn out(o: Output) -> (i32, String, String) {
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    (o.status.code().unwrap_or(-1), text(&o.stdout), text(&o.stderr))
}

fn lines(path: PathBuf) -> Vec<Value> {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    // A line still being written (no newline yet) is not read.
    text.split_inclusive('\n').filter(|l| l.ends_with('\n')).map(|l| serde_json::from_str(l).unwrap()).collect()
}

/// The first record of a kind.
fn first<'a>(j: &'a [Value], kind: &str) -> &'a Value {
    j.iter().find(|r| r["kind"] == kind).unwrap_or_else(|| panic!("no {kind} in {j:#?}"))
}

fn seq(j: &[Value], kind: &str) -> u64 {
    first(j, kind)["seq"].as_u64().unwrap()
}

/// Our own child runner, by its own pid.
fn signal(child: &Child, sig: i32) {
    // SAFETY: a positive pid of a child this test spawned and has not reaped.
    assert_eq!(unsafe { libc::kill(child.id() as i32, sig) }, 0);
}

fn alive(pid: i64) -> bool {
    assert!(pid > 1, "a pid from the fake's log: {pid}");
    // SAFETY: signal 0 only probes whether the process exists.
    unsafe { libc::kill(pid as i32, 0) == 0 }
}

impl Lab {
    /// A plan of `layout` with declared boot, switch and restore costs, and a fake host scripted by `scenario`.
    fn new(layout: &str, scenario: Value) -> Lab {
        let second = if layout == "same-boot" { "switch=5" } else { "boot.candidate=60" };
        Lab::costed(layout, scenario, &["boot.base=60", "restore=30", second])
    }

    fn costed(layout: &str, mut scenario: Value, costs: &[&str]) -> Lab {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_path_buf();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        scenario["base_url"] = format!("http://{}/v1", listener.local_addr().unwrap()).into();
        std::fs::write(root.join("scenario.json"), scenario.to_string()).unwrap();
        let o = Command::new(env!("CARGO_BIN_EXE_sonde-llm"))
            .args(["plan", "--created-utc", "2026-01-01T00:00:00Z", "--out", root.to_str().unwrap()])
            .args(["--base", "base", "--candidate", "candidate", "--objective", "improvement", "--boot-layout", layout])
            .args(["--budget-minutes", "120", "--seed", "runner-seed", "--profile", &fixture("profile.yaml")])
            .args(["--workload", &fixture("workload.json"), "--fixed-class", "identical"])
            .args(["--cell", "deep@c4=fixed,warm,decode_tok_s"])
            .args(costs.iter().flat_map(|c| ["--cost", c]))
            .output()
            .unwrap();
        assert!(o.status.code().unwrap() < 2, "{}", String::from_utf8_lossy(&o.stderr));
        let timeouts = [("--acquire-timeout", "30"), ("--boot-timeout", "60"), ("--verify-timeout", "30")];
        let timeouts = timeouts.into_iter().chain([("--restore-timeout", "30")]).collect();
        Lab { _tmp: tmp, root, listener, timeouts }
    }

    /// A short timer for the one verb a test hangs on purpose.
    fn timeout(mut self, flag: &str, seconds: &'static str) -> Lab {
        self.timeouts.iter_mut().find(|t| t.0 == flag).unwrap().1 = seconds;
        self
    }

    fn run_dir(&self) -> PathBuf {
        self.root.join("run-1")
    }

    /// The lease key of attempt `n`: `<run>.<the journal's nonce>.<n>`.
    fn lease(&self, n: u64) -> String {
        format!("run-1.{}.{n}", self.journal()[0]["nonce"].as_str().unwrap())
    }

    fn command(&self, hold: Option<&str>) -> Command {
        self.command_in(&self.run_dir(), hold)
    }

    fn command_in(&self, run_dir: &Path, hold: Option<&str>) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_sonde-llm"));
        c.args(["experiment", "run", "--plan"]).arg(self.root.join("plan.json"));
        c.args(["--profile", &fixture("profile.yaml"), "--workload", &fixture("workload.json")]);
        c.arg("--adapter").arg(env!("CARGO_BIN_EXE_sonde-fake-adapter")).arg("--run-dir").arg(run_dir);
        c.args(["--pairs", "0"]).args(self.timeouts.iter().flat_map(|(f, s)| [f, s]));
        c.args(hold.map(|h| ["--hold", h]).into_iter().flatten());
        c.env("SONDE_FAKE_SCENARIO", self.root.join("scenario.json"))
            .env("SONDE_FAKE_STATE", self.root.join("host.json"));
        c.stdout(Stdio::piped()).stderr(Stdio::piped());
        c
    }

    fn run(&self, hold: Option<&str>) -> (i32, String, String) {
        out(self.command(hold).output().unwrap())
    }

    fn status(&self) -> (i32, String, String) {
        let mut c = Command::new(env!("CARGO_BIN_EXE_sonde-llm"));
        out(c.args(["experiment", "status", "--run-dir"]).arg(self.run_dir()).output().unwrap())
    }

    fn journal(&self) -> Vec<Value> {
        lines(self.run_dir().join("journal.jsonl"))
    }

    /// The fake host's call log: `start`, `hang` and `end` entries.
    fn calls(&self) -> Vec<Value> {
        lines(self.root.join("host.json.log"))
    }

    fn started(&self, verb: &str) -> usize {
        self.calls().iter().filter(|e| e["phase"] == "start" && e["verb"] == verb).count()
    }

    fn host(&self) -> Value {
        serde_json::from_slice(&std::fs::read(self.root.join("host.json")).unwrap()).unwrap()
    }

    fn requests(&self) -> usize {
        std::iter::from_fn(|| self.listener.accept().ok()).count()
    }

    fn wait_log(&self, what: impl Fn(&Value) -> bool) {
        let t = Instant::now();
        while !self.calls().iter().any(&what) {
            assert!(t.elapsed() < Duration::from_secs(20), "the fake never logged it: {:#?}", self.calls());
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

#[test]
fn interrupt_during_boot_restores_and_verifies_route() {
    let steps = json!([{"verb": "boot", "n": 1, "delay_s": 30}, {"verb": "restore", "n": 1, "delay_s": 4}]);
    let lab = Lab::new("one-boot-per-arm", json!({"steps": steps}));
    let child = lab.command(HOLD).spawn().unwrap();
    // Inside the boot: the host is acquired and the arm is starting.
    lab.wait_log(|e| e["phase"] == "acquired");
    let (_, o, _) = lab.status();
    assert!(o.contains("runner: live") && o.contains("next: wait_for_runner"), "{o}");
    signal(&child, libc::SIGINT);
    lab.wait_log(|e| e["phase"] == "start" && e["verb"] == "restore");
    signal(&child, libc::SIGTERM);
    let (code, o, e) = out(child.wait_with_output().unwrap());
    assert_eq!(code, 4, "{o}{e}");
    let j = lab.journal();
    let boot = j.iter().find(|r| r["kind"] == "boot_finished" && r["result"] == "unknown").unwrap();
    assert_eq!(boot["reason"], "interrupted");
    assert_eq!(
        (&first(&j, "failure")["phase"], &first(&j, "failure")["failure"]),
        (&json!("boot"), &json!("interrupted"))
    );
    assert!(seq(&j, "failure") < seq(&j, "restore_started"));
    // A signal during the restore is journaled and ignored: the restore completes and the route is checked.
    assert_eq!(first(&j, "signal_ignored")["signal"], "SIGTERM");
    let closed = first(&j, "attempt_closed");
    assert_eq!((&closed["outcome"], &closed["route_verified"]), (&json!("restored"), &json!(true)));
    assert_eq!(lab.host()["serving"]["kind"], "route");
    assert!(!lab.calls().iter().any(|e| e["phase"] == "end" && e["verb"] == "boot"), "the boot was killed mid-way");
    assert_eq!(lab.requests(), 0);
}

#[test]
fn killed_during_boot_is_reconciled_before_any_arm() {
    let lab = Lab::new("one-boot-per-arm", json!({"steps": [{"verb": "boot", "n": 1, "delay_s": 1.5}]}));
    let mut child = lab.command(HOLD).spawn().unwrap();
    lab.wait_log(|e| e["phase"] == "acquired");
    child.kill().unwrap();
    child.wait().unwrap();
    // The orphaned adapter finishes its boot: the host is held and serves the arm, which no journal record shows.
    lab.wait_log(|e| e["phase"] == "end" && e["verb"] == "boot");
    let (code, o, _) = lab.status();
    assert!(code == 5 && o.contains("reconcile needed") && o.contains("next: reconcile"), "{code} {o}");
    let before = lab.calls().len();
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 0, "{o}{e}");
    let calls: Vec<Value> = lab.calls()[before..].iter().filter(|e| e["phase"] == "start").cloned().collect();
    let first_two: Vec<(&Value, &Value)> = calls[..2].iter().map(|c| (&c["verb"], &c["lease"])).collect();
    let (one, two) = (json!(lab.lease(1)), json!(lab.lease(2)));
    assert_eq!(first_two, [(&json!("verify"), &one), (&json!("restore"), &one)]);
    assert!(calls[2..].iter().all(|c| c["lease"] == two), "{calls:#?}");
    let j = lab.journal();
    let lost = j.iter().find(|r| r["kind"] == "failure" && r["attempt"] == 1).unwrap();
    assert_eq!((&lost["phase"], &lost["failure"]), (&json!("reconcile"), &json!("runner_lost")));
    let closed: Vec<&Value> = j.iter().filter(|r| r["kind"] == "attempt_closed").map(|r| &r["outcome"]).collect();
    assert_eq!(closed, [&json!("restored"), &json!("restored")]);
    assert_eq!(lab.requests(), 0);
}

#[test]
fn restore_failure_keeps_the_original_failure_and_exits_5() {
    let steps = json!([{"verb": "boot", "n": 2, "exit": 3}, {"verb": "restore", "n": 1, "noop": true}]);
    let lab = Lab::new("one-boot-per-arm", json!({"steps": steps}));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 5, "{o}{e}");
    let j = lab.journal();
    let failures: Vec<&Value> = j.iter().filter(|r| r["kind"] == "failure").collect();
    assert_eq!(failures.len(), 1, "write-once: {failures:#?}");
    assert_eq!((&failures[0]["phase"], &failures[0]["failure"]), (&json!("boot"), &json!("adapter_unknown")));
    assert!(seq(&j, "failure") < seq(&j, "restore_started"));
    assert_eq!(first(&j, "restore_finished")["reply"]["status"], "failed");
    assert_eq!(first(&j, "attempt_outstanding")["reason"], "restore_failed");
    assert!(!j.iter().any(|r| r["kind"] == "attempt_closed"));
}

#[test]
fn unknown_restore_is_outstanding_never_restored() {
    let hang = json!({"steps": [{"verb": "restore", "n": 1, "hang": true}]});
    let lab = Lab::new("one-boot-per-arm", hang).timeout("--restore-timeout", "2");
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 5, "{o}{e}");
    let j = lab.journal();
    let restore = first(&j, "restore_finished");
    assert_eq!((&restore["result"], &restore["reason"]), (&json!("unknown"), &json!("timeout")));
    assert_eq!(first(&j, "attempt_outstanding")["reason"], "restore_unknown");
    assert!(!j.iter().any(|r| r["kind"] == "attempt_closed"));
    assert_eq!(lab.host()["leases"][lab.lease(1)]["state"], "held");
    let (code, o, _) = lab.status();
    assert_eq!(code, 5);
    assert!(o.contains("attempt 1: outstanding(restore_unknown)") && o.contains("next: clear_cleanup"), "{o}");
    // A restore that says `restored` while the route does not serve as declared is outstanding too.
    let says = json!([{"verb": "restore", "n": 1, "reply": {"serving": {"kind": "none"}}}]);
    let lab = Lab::new("one-boot-per-arm", json!({"steps": says}));
    assert_eq!(lab.run(HOLD).0, 5);
    assert_eq!(first(&lab.journal(), "attempt_outstanding")["reason"], "restore_failed");
}

#[test]
fn torn_journal_tail_is_dropped_a_bad_line_refuses() {
    let lab = Lab::new("one-boot-per-arm", json!({}));
    assert_eq!(lab.run(HOLD).0, 0);
    let path = lab.run_dir().join("journal.jsonl");
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.extend(br#"{"seq":99,"ki"#);
    std::fs::write(&path, &bytes).unwrap();
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 0, "{o}{e}");
    let j = lab.journal();
    assert_eq!(first(&j, "torn_tail_dropped")["bytes"], 13);
    assert!(j.iter().enumerate().all(|(n, r)| r["seq"] == n));
    // A bad line before the tail, or a gap in seq, refuses with the file untouched and no adapter call.
    let good = std::fs::read_to_string(&path).unwrap();
    let mut rows: Vec<&str> = good.lines().collect();
    let calls = lab.calls().len();
    for bad in ["not json".to_string(), String::new()] {
        let edited = if bad.is_empty() {
            rows.remove(3);
            rows.join("\n") + "\n"
        } else {
            good.replacen(rows[3], &bad, 1)
        };
        std::fs::write(&path, &edited).unwrap();
        let (code, _, e) = lab.run(HOLD);
        assert_eq!(code, 2, "{e}");
        assert!(e.contains("journal line 4"), "{e}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), edited);
        assert_eq!(lab.calls().len(), calls);
    }
}

#[test]
fn torn_tail_then_append_then_third_invocation_reads() {
    let lab = Lab::new("same-boot", json!({"same_boot": true}));
    assert_eq!(lab.run(HOLD).0, 0);
    let path = lab.run_dir().join("journal.jsonl");
    let mut f = std::fs::OpenOptions::new().append(true).open(&path).unwrap();
    std::io::Write::write_all(&mut f, br#"{"seq":40,"kind":"boot_st"#).unwrap();
    for _ in 0..2 {
        let (code, o, e) = lab.run(HOLD);
        assert_eq!(code, 0, "{o}{e}");
    }
    let j = lab.journal();
    assert!(j.iter().enumerate().all(|(n, r)| r["seq"] == n));
    assert_eq!(j.iter().filter(|r| r["kind"] == "torn_tail_dropped").count(), 1);
    let ready: Vec<&Value> = j.iter().filter(|r| r["kind"] == "arm_ready").map(|r| &r["boot_id"]).collect();
    assert_eq!((ready.len(), ready[0] == ready[1]), (6, true), "same boot: the candidate is a runtime switch");
    let (code, o, _) = lab.status();
    assert_eq!(code, 0);
    assert!(o.contains("attempt 3: closed(restored)") && o.contains("next: next_block"), "{o}");
}

#[test]
fn never_held_lease_restore_touches_nothing() {
    let lab = Lab::new("one-boot-per-arm", json!({"busy": "other-holder"}));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 4, "{o}{e}");
    let j = lab.journal();
    assert_eq!(first(&j, "failure")["failure"], "not_acquired");
    let closed = first(&j, "attempt_closed");
    assert_eq!((&closed["outcome"], &closed["route_verified"]), (&json!("not_held"), &json!(false)));
    let host = lab.host();
    let lease = &host["leases"][lab.lease(1)]["state"];
    assert_eq!((&host["serving"]["id"], lease), (&json!("other-holder"), &json!("none")));
    let restore = lab.calls().into_iter().find(|e| e["phase"] == "end" && e["verb"] == "restore").unwrap();
    assert_eq!(restore["effect"], false);
}

#[test]
fn deferred_restore_is_clean_and_named() {
    let lab = Lab::new("one-boot-per-arm", json!({"defer_to": "next-holder", "sentinel": SENTINEL}));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 0, "{o}{e}");
    let j = lab.journal();
    let closed = first(&j, "attempt_closed");
    assert_eq!((&closed["outcome"], &closed["route_verified"]), (&json!("deferred"), &json!(false)));
    assert_eq!(closed["holder_name"], format!("next-holder-{SENTINEL}"));
    assert!(e.contains("next-holder"), "named on stderr: {e}");
    // Stdout carries labels, enums, numbers and seqs: no adapter string reaches it.
    let (_, status, _) = lab.status();
    assert!(!o.contains(SENTINEL) && !status.contains(SENTINEL), "{o}{status}");
}

#[test]
fn outstanding_cleanup_refuses_the_next_arm() {
    let steps = json!([{"verb": "restore", "n": 1, "noop": true}, {"verb": "restore", "n": 2, "noop": true}]);
    let lab = Lab::new("one-boot-per-arm", json!({"steps": steps}));
    assert_eq!(lab.run(HOLD).0, 5);
    let boots = lab.started("boot") + lab.started("dry_run");
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 5, "{o}{e}");
    assert!(o.contains("outstanding: attempt 1 outstanding(restore_failed)"), "{o}");
    assert_eq!(lab.started("boot") + lab.started("dry_run"), boots, "zero boots, not even a dry run");
    assert!(!lab.journal().iter().any(|r| r["kind"] == "attempt_opened" && r["attempt"] == 2));
    let (code, o, _) = lab.status();
    assert!(code == 5 && o.contains("next: clear_cleanup"), "{o}");
    // The third invocation's restore shows the route: the cleanup clears, then the arms boot.
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 0, "{o}{e}");
    let j = lab.journal();
    let closed: Vec<(&Value, &Value)> =
        j.iter().filter(|r| r["kind"] == "attempt_closed").map(|r| (&r["attempt"], &r["outcome"])).collect();
    assert_eq!(closed, [(&json!(1), &json!("restored")), (&json!(2), &json!("restored"))]);
}

#[test]
fn expired_lease_verbs_have_no_effect_and_never_reacquire() {
    // Calls: verify, two dry runs, boot(base), verify, then the lease expires as boot(candidate) arrives.
    let lab = Lab::new("one-boot-per-arm", json!({"expire_on_call": 6}));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 4, "{o}{e}");
    let j = lab.journal();
    assert_eq!(first(&j, "failure")["failure"], "lease_lost");
    let closed = first(&j, "attempt_closed");
    assert_eq!((&closed["outcome"], &closed["route_verified"]), (&json!("expired"), &json!(true)));
    let calls = lab.calls();
    let boots: Vec<&Value> = calls.iter().filter(|e| e["phase"] == "end" && e["verb"] == "boot").collect();
    assert_eq!((boots.len(), &boots[1]["effect"]), (2, &json!(false)));
    let starts: Vec<&Value> = calls.iter().filter(|e| e["phase"] == "start").collect();
    assert_eq!(starts.last().unwrap()["verb"], "restore", "nothing after the expiry but the restore");
    assert_eq!(lab.host()["serving"]["kind"], "route");
    // An expiry first seen by the verify after a boot is a lost lease too (4), never a refusal (2).
    let lab = Lab::new("one-boot-per-arm", json!({"expire_on_call": 5}));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 4, "{o}{e}");
    assert_eq!(first(&lab.journal(), "failure")["failure"], "lease_lost");
}

#[test]
fn a_step_the_hold_cannot_cover_never_starts() {
    // No priced candidate boot: without --hold, refused before a journal or a lease exists.
    let lab = Lab::costed("one-boot-per-arm", json!({}), &["boot.base=60", "restore=30"]);
    let (code, _, e) = out(lab.command(None).output().unwrap());
    assert_eq!(code, 2, "{e}");
    assert!(e.contains("--hold") && !lab.run_dir().exists() && lab.calls().is_empty(), "{e}");
    // Priced: the default hold is the conformance run's own steps, (60 + 60 + 2 x 30 verify + 30 restore) x 1.25,
    // not the whole measurement. The host grants 50 s: the base boot fits, the candidate's (60 + 30) does not.
    let lab = Lab::new("one-boot-per-arm", json!({"grant_s": 50}));
    let (code, o, e) = lab.run(None);
    assert_eq!(code, 4, "{o}{e}");
    let j = lab.journal();
    assert_eq!(first(&j, "attempt_opened")["hold_s"], 263.0);
    assert_eq!(first(&j, "failure")["failure"], "hold_exhausted");
    assert_eq!(lab.started("boot"), 1);
    assert_eq!(first(&j, "attempt_closed")["outcome"], "restored");
    // The gate's inputs are journaled, the refused step's included.
    let gates: Vec<&Value> = j.iter().filter(|r| r["kind"] == "hold_checked").collect();
    assert_eq!((gates.len(), &gates[1]["arm"], &gates[1]["known_s"]), (2, &json!("candidate"), &json!(60.0)));
    assert!(gates[1]["left_s"].as_f64().unwrap() < gates[1]["need_s"].as_f64().unwrap(), "{:?}", gates[1]);
}

#[test]
fn adapter_timeout_kills_only_its_group_and_restores() {
    // The boot hangs after acquiring; its kill timer is --boot-timeout plus --acquire-timeout.
    let hang = json!({"steps": [{"verb": "boot", "n": 1, "hang": true}]});
    let lab = Lab::new("one-boot-per-arm", hang).timeout("--boot-timeout", "3").timeout("--acquire-timeout", "1");
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 4, "the runner itself survives: {o}{e}");
    let hang = lab.calls().into_iter().find(|e| e["phase"] == "hang").unwrap();
    let t = Instant::now();
    while [&hang["pid"], &hang["child"]].iter().any(|p| alive(p.as_i64().unwrap())) {
        assert!(t.elapsed() < Duration::from_secs(5), "the adapter's group outlived the kill: {hang}");
        std::thread::sleep(Duration::from_millis(20));
    }
    let j = lab.journal();
    let boot = j.iter().find(|r| r["kind"] == "boot_finished" && r["result"] == "unknown").unwrap();
    assert_eq!(boot["reason"], "timeout");
    let failure = first(&j, "failure");
    assert_eq!((&failure["phase"], &failure["failure"]), (&json!("boot"), &json!("adapter_unknown")));
    assert_eq!(first(&j, "attempt_closed")["outcome"], "restored");
}

#[test]
fn dry_run_argv_must_equal_the_boot_argv() {
    let lab = Lab::new(
        "one-boot-per-arm",
        json!({"steps": [{"verb": "boot", "n": 1, "reply": {"argv": ["serve", "--port", "40123"]}}]}),
    );
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 2, "{o}{e}");
    let j = lab.journal();
    assert_eq!(first(&j, "failure")["failure"], "argv_mismatch");
    assert_eq!((lab.started("boot"), &first(&j, "attempt_closed")["outcome"]), (1, &json!("restored")));
    // A boot id that contradicts the plan's layout is refused the same way.
    let lab = Lab::new("same-boot", json!({}));
    assert_eq!(lab.run(HOLD).0, 2);
    assert_eq!(first(&lab.journal(), "failure")["failure"], "layout_mismatch");
}

#[test]
fn status_is_read_only() {
    let lab = Lab::new("one-boot-per-arm", json!({"steps": [{"verb": "restore", "n": 1, "noop": true}]}));
    assert_eq!(lab.run(HOLD).0, 5);
    let path = lab.run_dir().join("journal.jsonl");
    let mut f = std::fs::OpenOptions::new().append(true).open(&path).unwrap();
    std::io::Write::write_all(&mut f, b"{\"seq\":").unwrap();
    let snapshot = || {
        let mut files: Vec<(PathBuf, Vec<u8>, std::time::SystemTime)> = Vec::new();
        let mut dirs = vec![lab.run_dir()];
        while let Some(d) = dirs.pop() {
            for e in std::fs::read_dir(d).unwrap().map(Result::unwrap) {
                let (p, m) = (e.path(), e.metadata().unwrap());
                if m.is_dir() {
                    dirs.push(p)
                } else {
                    files.push((p.clone(), std::fs::read(&p).unwrap(), m.modified().unwrap()))
                }
            }
        }
        files.sort();
        files
    };
    let before = snapshot();
    let (code, o, _) = lab.status();
    assert_eq!(code, 5);
    for line in ["runner: none", "outstanding: 1", "torn tail: 7 bytes", "next: clear_cleanup"] {
        assert!(o.contains(line), "{line:?} in {o}");
    }
    assert_eq!(snapshot(), before);
}

#[test]
fn closed_output_still_records_the_failure_and_restores() {
    // Stdout and stderr are pipes nobody reads: every print fails (EPIPE), and the boot fails too.
    let lab = Lab::new("one-boot-per-arm", json!({"steps": [{"verb": "boot", "n": 1, "exit": 3}]}));
    let ((out_r, out_w), (err_r, err_w)) = (std::io::pipe().unwrap(), std::io::pipe().unwrap());
    drop((out_r, err_r));
    let status = lab.command(HOLD).stdout(out_w).stderr(err_w).status().unwrap();
    assert_eq!(status.code(), Some(4), "{status}");
    let j = lab.journal();
    assert_eq!(first(&j, "failure")["failure"], "adapter_unknown");
    assert!(seq(&j, "failure") < seq(&j, "restore_started"));
    assert_eq!(first(&j, "attempt_closed")["outcome"], "restored");
}

#[test]
fn hangup_on_a_dead_terminal_still_restores() {
    let lab = Lab::new("one-boot-per-arm", json!({"steps": [{"verb": "boot", "n": 1, "delay_s": 30}]}));
    // A pty stands in for the operator's terminal; closing its master side makes every later write fail (EIO).
    // SAFETY: libc calls on a descriptor this test opened and owns.
    let (master, name) = unsafe {
        let m = libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY);
        // Close-on-exec, or the runner would inherit the master and keep its own terminal alive.
        assert!(m >= 0 && libc::fcntl(m, libc::F_SETFD, libc::FD_CLOEXEC) == 0);
        assert!(libc::grantpt(m) == 0 && libc::unlockpt(m) == 0);
        let name = std::ffi::CStr::from_ptr(libc::ptsname(m)).to_str().unwrap().to_string();
        (<std::os::fd::OwnedFd as std::os::fd::FromRawFd>::from_raw_fd(m), name)
    };
    let tty = std::fs::OpenOptions::new().read(true).write(true).custom_flags(libc::O_NOCTTY).open(name).unwrap();
    let mut c = lab.command(HOLD);
    let mut child = c.stdout(tty.try_clone().unwrap()).stderr(tty).spawn().unwrap();
    drop(c);
    lab.wait_log(|e| e["phase"] == "acquired");
    drop(master);
    signal(&child, libc::SIGHUP);
    assert_eq!(child.wait().unwrap().code(), Some(4));
    let j = lab.journal();
    let failure = first(&j, "failure");
    assert_eq!((&failure["phase"], &failure["failure"]), (&json!("boot"), &json!("interrupted")));
    assert!(seq(&j, "failure") < seq(&j, "restore_started"));
    assert_eq!(first(&j, "attempt_closed")["outcome"], "restored");
}

#[test]
fn signal_during_reconcile_ends_the_run_before_a_new_lease() {
    let steps = json!([{"verb": "restore", "n": 1, "noop": true}, {"verb": "restore", "n": 2, "delay_s": 4}]);
    let lab = Lab::new("one-boot-per-arm", json!({"steps": steps}));
    assert_eq!(lab.run(HOLD).0, 5);
    let child = lab.command(HOLD).spawn().unwrap();
    lab.wait_log(|e| e["phase"] == "start" && e["verb"] == "restore" && e["n"] == 2);
    signal(&child, libc::SIGINT);
    let (code, o, e) = out(child.wait_with_output().unwrap());
    assert_eq!(code, 4, "{o}{e}");
    let j = lab.journal();
    // The restore is not cut short, and the stop request is kept: no new lease, no boot.
    assert_eq!(first(&j, "signal_ignored")["signal"], "SIGINT");
    assert_eq!(first(&j, "attempt_closed")["outcome"], "restored");
    assert!(!j.iter().any(|r| r["kind"] == "attempt_opened" && r["attempt"] == 2));
    assert_eq!(lab.started("dry_run"), 2, "only the first invocation's dry runs");
}

#[test]
fn lease_keys_differ_across_run_directories_of_one_name() {
    let lab = Lab::new("one-boot-per-arm", json!({}));
    assert_eq!(lab.run(HOLD).0, 0);
    // Another directory of the same name on the same host: a new key, never a replay of the first run's.
    let again = lab.root.join("again").join("run-1");
    std::fs::create_dir_all(again.parent().unwrap()).unwrap();
    let (code, o, e) = out(lab.command_in(&again, HOLD).output().unwrap());
    assert_eq!(code, 0, "{o}{e}");
    let leases: BTreeSet<String> = lab.calls().iter().filter_map(|e| e["lease"].as_str()).map(str::to_string).collect();
    assert_eq!(leases.len(), 2, "{leases:?}");
    for l in &leases {
        let nonce = l.strip_prefix("run-1.").and_then(|r| r.strip_suffix(".1")).unwrap();
        assert!(nonce.len() == 16 && nonce.bytes().all(|b| b.is_ascii_hexdigit()), "{l}");
    }
}
