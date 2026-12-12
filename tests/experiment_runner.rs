//! `experiment run` and `experiment status` against the scripted fake adapter (feature `fake-adapter`): the lease, the
//! journal, reconcile, restore on every path and the exit table (`--pairs 0`, whose loopback listener must see zero
//! requests), then blocks measured under the lease on the mock server: pins, staleness, adoption, resume and retry;
//! then the per-pair looks, score, the shareable report and qualification. Each test owns its directory, its listener
//! or mock and its fake host.
#![cfg(all(unix, feature = "fake-adapter"))]

mod common;

use std::collections::BTreeSet;
use std::net::TcpListener;
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

use common::{Load, MODEL};
use serde_json::{Value, json};

/// Planted by the fake in every free-text field it returns.
const SENTINEL: &str = "SENTINEL-HOST-5c1e";
const HOLD: Option<&str> = Some("3600");

fn fixture(p: &str) -> String {
    format!("{}/tests/fixtures/plan/drafter/{p}", env!("CARGO_MANIFEST_DIR"))
}

/// What a measuring run's dry runs report: an argv the blocks' profile passes preflight with.
const ARGV: [&str; 12] = [
    "vllm",
    "serve",
    "m",
    "--enable-prefix-caching",
    "--enable-prompt-tokens-details",
    "--tool-call-parser",
    "hermes",
    "--enable-auto-tool-choice",
    "--reasoning-parser",
    "qwen3",
    "--max-num-seqs",
    "8",
];

struct Lab {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    listener: TcpListener,
    /// Generous for every verb a test does not time out on purpose, so load never decides an outcome.
    timeouts: Vec<(&'static str, &'static str)>,
    profile: PathBuf,
    workload: PathBuf,
    pairs: &'static str,
    /// The arms' listener when blocks are measured: the mock, on its own runtime.
    server: Option<(common::Mock, tokio::runtime::Runtime)>,
    /// Runner flags beyond the inputs, pairs, timeouts and hold (`--qualify`).
    flags: Vec<&'static str>,
    /// `--adapter`: the fake.
    adapter: PathBuf,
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

fn all<'a>(j: &'a [Value], kind: &str) -> Vec<&'a Value> {
    j.iter().filter(|r| r["kind"] == kind).collect()
}

/// The blocks started, in order, as `<arm>-b<N>`.
fn started_blocks(j: &[Value]) -> Vec<String> {
    all(j, "block_started").iter().map(|r| format!("{}-b{}", r["arm"].as_str().unwrap(), r["block"])).collect()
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

    fn costed(layout: &str, scenario: Value, costs: &[&str]) -> Lab {
        Lab::build(layout, scenario, costs, None)
    }

    /// Blocks measured on the mock under `load`, one prose shape small enough for a block in a second or two: every
    /// boot's base_url names the mock, the fake reports its model and an argv preflight passes.
    fn measuring(layout: &str, scenario: Value, load: Load) -> Lab {
        let second = if layout == "same-boot" { "switch=5" } else { "boot.candidate=60" };
        Lab::build(layout, scenario, &["boot.base=60", "restore=30", second], Some(load))
    }

    fn build(layout: &str, scenario: Value, costs: &[&str], load: Option<Load>) -> Lab {
        Lab::build_with(layout, scenario, costs, load, |_, _| {}, &[])
    }

    /// [`Lab::build`] with the blocks' profile and workload edited before the plan is made, and extra plan arguments.
    fn build_with(
        layout: &str,
        mut scenario: Value,
        costs: &[&str],
        load: Option<Load>,
        edit: impl FnOnce(&mut Value, &mut Value),
        plan: &[&str],
    ) -> Lab {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_path_buf();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        scenario["base_url"] = format!("http://{}/v1", listener.local_addr().unwrap()).into();
        let (mut profile, mut workload) =
            (PathBuf::from(fixture("profile.yaml")), PathBuf::from(fixture("workload.json")));
        let mut cell = "deep@c4=fixed,warm,decode_tok_s";
        let server = load.map(|load| {
            let shape = json!({"id": "decode@c2", "concurrency": 2, "context_tokens": 100, "content": "prose",
                "answer_tokens": 48, "passes": 2});
            // A boot floor, so verdict can read one boot per arm.
            let floor = json!({"boot_floors": {"decode@c2": {"sd": 0.01, "boots": 4}}});
            let bench = json!({"request": {"ignore_eos": true}, "continuous_usage": true, "skip_steps": 4,
                "shapes": [shape], "verdict": floor});
            // A stand-in nvidia-smi (one GPU, then its link), so blocks carry the GPU state verdict wants.
            let smi = "case \"$1\" in *uuid*) echo '0, GPU-0a, 00000000:01:00.0, 500.10.01, P1, 5, 8' ;; \
                *) echo '0, Example GPU, 32607, 575.00, 500.00, 60, 2500, 14001, 0x0000000000000004' ;; esac";
            let telemetry = json!({"nvidia_smi": true, "command_prefix": ["sh", "-c", smi]});
            // Class identical decides on step time.
            (profile, workload) = (root.join("profile.json"), root.join("workload.json"));
            cell = "decode@c2=fixed,warm,step_ms_ex_stalls";
            let mut p = json!({"model": MODEL, "telemetry": telemetry, "bench": bench});
            let mut w = json!({"schema": "sonde-llm/workload/v1", "name": "w", "objective": "improvement",
                "min_coverage": 0.5, "weights": {"decode@c2": 1.0}});
            edit(&mut p, &mut w);
            std::fs::write(&profile, p.to_string()).unwrap();
            std::fs::write(&workload, w.to_string()).unwrap();
            let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
            let mock = rt.block_on(common::start(common::Mode { load: Some(load), ..Default::default() }));
            (scenario["base_url"], scenario["model"], scenario["argv"]) =
                (mock.base.clone().into(), MODEL.into(), json!(ARGV));
            (mock, rt)
        });
        std::fs::write(root.join("scenario.json"), scenario.to_string()).unwrap();
        let w: Value = serde_json::from_slice(&std::fs::read(&workload).unwrap()).unwrap();
        let objective = w["objective"].as_str().unwrap();
        let o = Command::new(env!("CARGO_BIN_EXE_sonde-llm"))
            .args(["plan", "--created-utc", "2026-01-01T00:00:00Z", "--out", root.to_str().unwrap()])
            .args(["--base", "base", "--candidate", "candidate", "--objective", objective, "--boot-layout", layout])
            .args(["--budget-minutes", "120", "--seed", "runner-seed", "--profile"])
            .arg(&profile)
            .arg("--workload")
            .arg(&workload)
            .args(["--fixed-class", "identical", "--cell", cell])
            .args(costs.iter().flat_map(|c| ["--cost", c]))
            .args(plan)
            .output()
            .unwrap();
        assert!(o.status.code().unwrap() < 2, "{}", String::from_utf8_lossy(&o.stderr));
        let timeouts = [("--acquire-timeout", "30"), ("--boot-timeout", "60"), ("--verify-timeout", "30")];
        let timeouts = timeouts.into_iter().chain([("--restore-timeout", "30")]).collect();
        let pairs = if server.is_some() { "1" } else { "0" };
        let adapter = PathBuf::from(env!("CARGO_BIN_EXE_sonde-fake-adapter"));
        Lab { _tmp: tmp, root, listener, timeouts, profile, workload, pairs, server, flags: Vec::new(), adapter }
    }

    /// `--qualify`, its children the fake's stand-ins for `gate` and `bench`: the gate passes and bench writes the
    /// sample receipt (a publishable qualify receipt), unless the scenario's `qualify` says otherwise.
    fn qualify(mut self) -> Lab {
        self.flags.push("--qualify");
        let sample = format!("{}/tests/fixtures/sample_receipt.json", env!("CARGO_MANIFEST_DIR"));
        let receipt: Value = serde_json::from_slice(&std::fs::read(sample).unwrap()).unwrap();
        self.script(|sc| sc["qualify"] = json!({"gate": {"exit": 0}, "bench": {"exit": 0, "receipt": receipt}}));
        self
    }

    /// The argv of each qualification child the fake stood in for, in order.
    fn children(&self) -> Vec<Vec<String>> {
        let logged = self.calls().into_iter().filter(|e| e["phase"] == "child");
        logged.map(|e| serde_json::from_value(e["argv"].clone()).unwrap()).collect()
    }

    /// The plan, rewritten before the first run pins it.
    fn edit_plan(&self, edit: impl FnOnce(&mut Value)) {
        let path = self.root.join("plan.json");
        let mut plan: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        edit(&mut plan);
        std::fs::write(path, plan.to_string()).unwrap();
    }

    /// RUN/report.json and RUN/report.md.
    fn report(&self) -> (Value, String) {
        let read = |f: &str| std::fs::read_to_string(self.run_dir().join(f)).unwrap_or_else(|e| panic!("{f}: {e}"));
        (serde_json::from_str(&read("report.json")).unwrap(), read("report.md"))
    }

    fn pairs(mut self, n: &'static str) -> Lab {
        self.pairs = n;
        self
    }

    /// Every request the mock received, discovery and metrics included.
    fn served(&self) -> usize {
        self.server.as_ref().unwrap().0.state.auth_seen.lock().unwrap().len()
    }

    /// The scenario, rewritten between invocations: the fake reads it on every call.
    fn script(&self, edit: impl FnOnce(&mut Value)) {
        let path = self.root.join("scenario.json");
        let mut sc: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        edit(&mut sc);
        std::fs::write(path, sc.to_string()).unwrap();
    }

    /// RUN/<sub>'s file names, sorted.
    fn files(&self, sub: &str) -> Vec<String> {
        let names = std::fs::read_dir(self.run_dir().join(sub)).into_iter().flatten();
        let mut names: Vec<String> = names.map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        names
    }

    fn wait_blocks(&self, n: usize) {
        let t = Instant::now();
        while all(&self.journal(), "block_started").len() < n {
            assert!(t.elapsed() < Duration::from_secs(60), "{:#?}", self.journal());
            std::thread::sleep(Duration::from_millis(20));
        }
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
        c.env("SONDE_LLM_CLIFF_TIME_SCALE", "0.1");
        c.args(["experiment", "run", "--plan"]).arg(self.root.join("plan.json"));
        c.arg("--profile").arg(&self.profile).arg("--workload").arg(&self.workload);
        c.arg("--adapter").arg(&self.adapter).arg("--run-dir").arg(run_dir);
        c.args(["--pairs", self.pairs]).args(self.timeouts.iter().flat_map(|(f, s)| [f, s]));
        c.args(hold.map(|h| ["--hold", h]).into_iter().flatten()).args(&self.flags);
        c.env("SONDE_FAKE_SCENARIO", self.root.join("scenario.json"))
            .env("SONDE_FAKE_STATE", self.root.join("host.json"))
            .env("SONDE_FAKE_QUALIFY", env!("CARGO_BIN_EXE_sonde-fake-adapter"));
        c.stdout(Stdio::piped()).stderr(Stdio::piped());
        c
    }

    fn run(&self, hold: Option<&str>) -> (i32, String, String) {
        out(self.command(hold).output().unwrap())
    }

    /// `experiment adapter-test` against the fake, its files under `adapter-test/`.
    fn adapter_test(&self) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_sonde-llm"));
        c.env("SONDE_LLM_CLIFF_TIME_SCALE", "0.1");
        c.args(["experiment", "adapter-test", "--adapter"]).arg(&self.adapter).arg("--out");
        c.arg(self.root.join("adapter-test")).args(["--verify-timeout", "30"]);
        c.env("SONDE_FAKE_SCENARIO", self.root.join("scenario.json"))
            .env("SONDE_FAKE_STATE", self.root.join("host.json"));
        c.stdout(Stdio::piped()).stderr(Stdio::piped());
        c
    }

    fn status(&self) -> (i32, String, String) {
        let mut c = Command::new(env!("CARGO_BIN_EXE_sonde-llm"));
        c.env("SONDE_LLM_CLIFF_TIME_SCALE", "0.1");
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

    /// [`Lab::wait_log`] for an entry that comes after a measurement, as long as `runner` runs: a runner that exits
    /// first fails at once, and a loaded host's slower blocks never race a short deadline. A runner still running
    /// after 10 minutes is killed and fails the test, so a hang never stalls QC.
    fn wait_log_while(&self, runner: &mut Child, what: impl Fn(&Value) -> bool) {
        let t = Instant::now();
        loop {
            let exited = runner.try_wait().unwrap();
            if self.calls().iter().any(&what) {
                return;
            }
            assert!(exited.is_none(), "the runner exited ({exited:?}) before the fake logged it: {:#?}", self.calls());
            if t.elapsed() > Duration::from_secs(600) {
                let _ = runner.kill();
                panic!("the runner ran 10 minutes without the fake logging it: {:#?}", self.calls());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

#[test]
fn interrupt_during_boot_restores_and_verifies_route() {
    let steps = json!([{"verb": "boot", "n": 1, "delay_s": 30}, {"verb": "restore", "n": 1, "delay_s": 0.8}]);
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
    let lab = Lab::new("one-boot-per-arm", json!({"steps": [{"verb": "boot", "n": 1, "delay_s": 0.4}]}));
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
    let lab = Lab::new("one-boot-per-arm", hang).timeout("--restore-timeout", "0.5");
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
    // Long enough that a loaded machine starts the fake and logs its hang before the kill.
    let lab = Lab::new("one-boot-per-arm", hang).timeout("--boot-timeout", "1.5").timeout("--acquire-timeout", "0.5");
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
    let lab = Lab::new("same-boot", json!({"one_image": true}));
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
    let steps = json!([{"verb": "restore", "n": 1, "noop": true}, {"verb": "restore", "n": 2, "delay_s": 0.8}]);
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

/// The mock engine at `token_ms` a step: four tokens a step keeps `engine(2.0)` blocks fast.
fn engine(token_ms: f64) -> Load {
    Load { token_ms, slowdown: 0.0, tokens_per_frame: 4, ..Default::default() }
}

/// The engine of a run whose verdict must decide: four tokens a step at `token_ms`, so a block takes as long as one
/// token a step at a quarter of it, but every step lasts long against a loaded host's late wakes. Measure's step clock
/// reads a stream's frames under a quarter step apart as one step's text and rounds a late frame's gap to whole steps,
/// so at 4 or 5 ms a step the few milliseconds a busy host holds a frame back void a block (bunched frames) or lose a
/// step the engine counted (merged outputs), on one arm only: a FAIL.
fn coarse(token_ms: f64) -> Load {
    Load { tokens_per_frame: 4, ..engine(token_ms) }
}

#[test]
fn interrupt_during_measurement_sets_the_partial_block_aside() {
    // A block of about 3 s, so the signal lands inside the second one even on a loaded machine.
    let lab = Lab::measuring("same-boot", json!({"same_boot": true}), Load { tokens_per_frame: 1, ..engine(20.0) });
    let child = lab.command(HOLD).spawn().unwrap();
    // Inside the second block: the first is measured, the candidate's is in flight.
    lab.wait_blocks(2);
    signal(&child, libc::SIGINT);
    let (code, o, e) = out(child.wait_with_output().unwrap());
    assert_eq!(code, 4, "{o}{e}");
    let j = lab.journal();
    let aside = first(&j, "block_set_aside");
    assert_eq!(
        (&aside["arm"], &aside["block"], &aside["reason"]),
        (&json!("candidate"), &json!(0), &json!("interrupted"))
    );
    let failure = first(&j, "failure");
    assert_eq!((&failure["phase"], &failure["failure"]), (&json!("measure"), &json!("interrupted")));
    assert!(seq(&j, "block_set_aside") < seq(&j, "restore_started") && seq(&j, "failure") < seq(&j, "restore_started"));
    let closed = first(&j, "attempt_closed");
    assert_eq!((&closed["outcome"], &closed["route_verified"]), (&json!("restored"), &json!(true)));
    // The partial block never lands where verdict reads, so it is never paired; the same-boot run is over.
    assert_eq!(lab.files("blocks"), ["base-b0.json"]);
    assert!(o.contains("next: new_run"), "{o}");
    let (code, o, _) = lab.status();
    assert!(code == 0 && o.contains("next: new_run"), "{o}");
}

/// A same-boot `--pairs 1` run killed during its last verify, after every block: the lease still holds the candidate
/// on its boot. Verifies: the pre-run one, then one before and one after each block.
fn killed_after_the_last_block() -> Lab {
    let steps = json!([{"verb": "verify", "n": 5, "delay_s": 0.5}]);
    let lab = Lab::measuring("same-boot", json!({"same_boot": true, "steps": steps}), engine(2.0));
    let mut child = lab.command(HOLD).spawn().unwrap();
    lab.wait_log(|e| e["phase"] == "start" && e["verb"] == "verify" && e["n"] == 5);
    child.kill().unwrap();
    child.wait().unwrap();
    // The orphaned verify is read-only; let it finish before the next invocation.
    lab.wait_log(|e| e["phase"] == "end" && e["verb"] == "verify" && e["n"] == 5);
    lab
}

/// Cuts the journal right after its first record of `kind`, as a crash there would leave it.
fn cut_after(lab: &Lab, kind: &str) {
    let path = lab.run_dir().join("journal.jsonl");
    let text = std::fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let at = lines.iter().position(|l| serde_json::from_str::<Value>(l).unwrap()["kind"] == kind).unwrap();
    std::fs::write(&path, lines[..=at].concat()).unwrap();
}

/// A flag's value in a child's argv.
fn flag<'a>(argv: &'a [String], name: &str) -> &'a str {
    argv.iter().position(|a| a == name).map(|i| argv[i + 1].as_str()).unwrap_or_else(|| panic!("{name}: {argv:?}"))
}

/// Cuts the journal before its last `block_measured`, as a crash after the write path would leave it.
fn unjournal_the_last_block(lab: &Lab) {
    let path = lab.run_dir().join("journal.jsonl");
    let text = std::fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let measured = |l: &&str| serde_json::from_str::<Value>(l).unwrap()["kind"] == "block_measured";
    let cut = lines.iter().rposition(measured).unwrap();
    std::fs::write(&path, lines[..cut].concat()).unwrap();
}

/// verdict reads the run's blocks: no refusal (exit 2), and its outcome line.
fn verdict_reads(lab: &Lab) {
    let blocks = lab.run_dir().join("blocks");
    let mut c = Command::new(env!("CARGO_BIN_EXE_sonde-llm"));
    let (code, o, e) = out(c
        .args(["verdict", "--base", "base", "--candidate", "candidate", "--run-dir"])
        .arg(&blocks)
        .output()
        .unwrap());
    assert!(
        code != 2 && o.lines().any(|l| l.starts_with("verdict:")) && !o.contains("not comparable"),
        "{code}\n{o}{e}"
    );
}

#[test]
fn completed_block_is_not_measured_twice() {
    let lab = killed_after_the_last_block();
    let (served, boots) = (lab.served(), lab.started("boot"));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 3, "{o}{e}");
    assert_eq!((lab.served(), lab.started("boot")), (served, boots), "no request and no boot: both blocks reused");
    let j = lab.journal();
    assert_eq!(started_blocks(&j), ["base-b0", "candidate-b0"]);
    assert_eq!(
        (all(&j, "attempt_opened").len(), first(&j, "attempt_continued")["arm"].clone()),
        (1, json!("candidate"))
    );
    assert_eq!(first(&j, "attempt_closed")["outcome"], "restored");
    // One pair is short of verdict's first look: MORE, and a same-boot run ends with its restore.
    assert!(o.contains("look: 1 pair(s), MORE") && o.contains("next: new_run"), "{o}{e}");
    // One boot, one image: verdict reads a same-boot run's blocks.
    verdict_reads(&lab);
}

#[test]
fn block_written_but_not_journaled_is_adopted_once() {
    let lab = killed_after_the_last_block();
    // As if the crash came after the write path, before `block_measured`: the candidate's block sits in tmp/, and a
    // stray copy of the base's block under the candidate's name in blocks/.
    unjournal_the_last_block(&lab);
    let (blocks, tmp) = (lab.run_dir().join("blocks"), lab.run_dir().join("tmp"));
    std::fs::rename(blocks.join("candidate-b0.json"), tmp.join("candidate-b0.json")).unwrap();
    std::fs::copy(blocks.join("base-b0.json"), blocks.join("candidate-b0.json")).unwrap();
    let served = lab.served();
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 3, "{o}{e}");
    let j = lab.journal();
    let adopted: Vec<&Value> = all(&j, "block_measured").into_iter().filter(|r| r["adopted"] == true).collect();
    assert_eq!((adopted.len(), &adopted[0]["arm"]), (1, &json!("candidate")));
    assert_eq!(first(&j, "block_set_aside")["reason"], "other_block");
    assert_eq!(
        (lab.files("blocks"), lab.files("tmp").len(), lab.files("set-aside").len()),
        (vec!["base-b0.json".to_string(), "candidate-b0.json".into()], 0, 1)
    );
    // Once: a third invocation finds every key measured, and calls nothing.
    let calls = lab.calls().len();
    assert_eq!(lab.run(HOLD).0, 3);
    let j = lab.journal();
    assert_eq!(all(&j, "block_measured").iter().filter(|r| r["adopted"] == true).count(), 1);
    assert_eq!((lab.calls().len(), lab.served()), (calls, served));
}

#[test]
fn stale_baseline_is_refused_before_any_request() {
    // One boot per arm: the base arm completes, then the candidate's boot fails; the base arm alone is reusable.
    let lab = Lab::measuring("one-boot-per-arm", json!({"steps": [{"verb": "boot", "n": 2, "exit": 3}]}), engine(2.0));
    assert_eq!(lab.run(HOLD).0, 4);
    let had = first(&lab.journal(), "arm_ready")["image_digest"].as_str().unwrap().to_string();
    let now = format!("sha256:{}", "0".repeat(64));
    lab.script(|sc| sc["steps"] = json!([{"verb": "dry_run", "n": 3, "reply": {"image_digest": now}}]));
    let (served, boots) = (lab.served(), lab.started("boot"));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 2, "{o}{e}");
    assert!(e.contains("image_digest") && e.contains(&had) && e.contains(&now), "{e}");
    assert_eq!((lab.served(), lab.started("boot")), (served, boots), "zero requests, zero boots");
    assert_eq!(all(&lab.journal(), "failure").last().unwrap()["failure"], "stale_arm");
    // The base's image back: its block is reused and only the candidate boots.
    lab.script(|sc| sc["steps"] = json!([]));
    assert_eq!(lab.run(HOLD).0, 3);
    assert_eq!(started_blocks(&lab.journal()), ["base-b0", "candidate-b0"]);
    assert_eq!(lab.started("boot"), boots + 1);
    // Same boot: a restore strands the measured block; the journal says so before any lease.
    let lab = Lab::measuring(
        "same-boot",
        json!({"same_boot": true, "steps": [{"verb": "boot", "n": 2, "exit": 3}]}),
        engine(2.0),
    );
    let (code, o, _) = lab.run(HOLD);
    assert!(code == 4 && o.contains("next: new_run"), "{o}");
    let (calls, served) = (lab.calls().len(), lab.served());
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 2, "{o}{e}");
    assert!(o.contains("next: new_run") && e.contains("start a new run"), "{o}{e}");
    assert_eq!((lab.calls().len(), lab.served()), (calls, served), "not a dry run, not a boot, not a request");
}

#[test]
fn pin_mismatch_names_field_and_both_values() {
    let lab = Lab::new("one-boot-per-arm", json!({}));
    assert_eq!(lab.run(HOLD).0, 0);
    let path = lab.root.join("plan.json");
    let mut plan: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    plan["blocks"]["class"] = "numerics".into();
    std::fs::write(&path, plan.to_string()).unwrap();
    let calls = lab.calls().len();
    let (code, _, e) = lab.run(HOLD);
    assert_eq!(code, 2, "{e}");
    assert!(e.contains(r#"pins class "identical" and this invocation has "numerics""#), "{e}");
    assert_eq!(lab.calls().len(), calls);
}

#[test]
fn wrong_arm_served_is_refused_before_a_block() {
    // The verify before the first block shows the candidate on another boot.
    let other = json!({"kind": "arm", "id": "candidate", "boot_id": "elsewhere", "image_digest": format!("sha256:{}", "1".repeat(64))});
    let steps = json!([{"verb": "verify", "n": 2, "reply": {"serving": other}}]);
    let lab = Lab::measuring("same-boot", json!({"same_boot": true, "steps": steps}), engine(2.0));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 2, "{o}{e}");
    let j = lab.journal();
    assert_eq!(first(&j, "failure")["failure"], "wrong_arm");
    assert!(all(&j, "block_started").is_empty());
    assert_eq!((lab.served(), &first(&j, "attempt_closed")["outcome"]), (0, &json!("restored")));
}

#[test]
fn block_not_started_past_lease_expiry() {
    // A block is 144 engine steps (a 48-token warm-up, two 48-token passes), 4.3 s at 30 ms a step. The host grants
    // the 30 s restore plus 7 s: the first block starts; the second needs the first's time plus the restore, more than
    // is left. Under heavy load the first is cut short by its deadline (the hold left before the restore) and set
    // aside; its retry is refused the same way.
    let costs = ["boot.base=1", "boot.candidate=1", "restore=10"];
    let lab = Lab::build(
        "one-boot-per-arm",
        json!({"grant_s": 13}),
        &costs,
        Some(Load { tokens_per_frame: 1, ..engine(12.0) }),
    )
    .pairs("2");
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 4, "{o}{e}");
    let j = lab.journal();
    assert_eq!(started_blocks(&j), ["base-b0"]);
    let failure = first(&j, "failure");
    assert_eq!((&failure["phase"], &failure["failure"]), (&json!("block"), &json!("hold_exhausted")));
    let gate = *all(&j, "hold_checked").last().unwrap();
    assert!(gate["step"] == "block" && gate["left_s"].as_f64() < gate["need_s"].as_f64(), "{gate}");
    assert!(gate["observed_s"].as_f64().unwrap() > 0.0, "{gate}");
    assert_eq!(first(&j, "attempt_closed")["outcome"], "restored");
}

#[test]
fn unmeasured_retry_keeps_the_seed_order() {
    // The first streamed request fails: the base's block 0 is unmeasured, set aside, and measured again at once,
    // before the candidate's block 0.
    let lab = Lab::measuring("same-boot", json!({"same_boot": true}), Load { fail_first: 1, ..engine(2.0) });
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 3, "{o}{e}");
    let j = lab.journal();
    assert_eq!(started_blocks(&j), ["base-b0", "base-b0", "candidate-b0"]);
    assert_eq!(first(&j, "block_set_aside")["reason"], "unmeasured");
    assert_eq!((lab.files("blocks").len(), lab.files("set-aside").len()), (2, 1));
    // Unmeasured twice: both set aside, the run stops incomplete, the other arm never starts.
    let lab = Lab::measuring("same-boot", json!({"same_boot": true}), Load { fail_first: 1 << 20, ..engine(2.0) });
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 4, "{o}{e}");
    let j = lab.journal();
    assert_eq!(
        (started_blocks(&j), &first(&j, "failure")["failure"]),
        (vec!["base-b0".to_string(), "base-b0".into()], &json!("unmeasured"))
    );
    assert_eq!((lab.files("blocks").len(), lab.files("set-aside").len()), (0, 2));
}

fn sha256(text: &str) -> String {
    use sha2::Digest as _;
    format!("sha256:{}", hex::encode(sha2::Sha256::digest(text.as_bytes())))
}

/// A same-boot run whose mock refuses these requests (counted past one token from the base block's warm-up: 0 and 1
/// are its warm-up, 2 and 3 its first timed pass) with HTTP 400, no reason, and a credential-shaped token.
fn refusing(requests: Vec<usize>) -> Lab {
    Lab::measuring("same-boot", json!({"same_boot": true}), Load { refuse_requests: requests, ..engine(2.0) })
}

#[test]
fn a_refused_request_keeps_its_identity_and_reply_in_the_journal_only() {
    // The base block's first timed request: the block is unmeasured, set aside and measured again, as before.
    let lab = refusing(vec![2]);
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 3, "{o}{e}");
    let j = lab.journal();
    assert_eq!(started_blocks(&j), ["base-b0", "base-b0", "candidate-b0"]);
    let failed = all(&j, "request_failed");
    assert_eq!(failed.len(), 1, "{failed:#?}");
    let f = failed[0];
    let want = json!({"arm": "base", "block": 0, "shape": "decode@c2", "phase": "timed", "pass": 0, "batch": 0,
        "error_kind": "http", "status": 400, "error_category": "error (body not kept)", "engine_alive": true,
        "started": first(&j, "block_started")["seq"]});
    for (k, v) in want.as_object().unwrap() {
        assert_eq!(&f[k], v, "{k}: {f}");
    }
    assert!(f["stream"] == 0 || f["stream"] == 1, "{f}");
    // The reply the server sent, its token redacted; its size and sha256 are the original's.
    let (body, key) = (common::refusal().to_string(), common::refusal()["trace"].as_str().unwrap().to_string());
    let reply = f["reply"].as_str().unwrap();
    assert!(reply.contains("[API secret key]") && !reply.contains(&key), "{reply}");
    assert_eq!((&f["reply_bytes"], &f["reply_sha256"]), (&json!(body.len()), &json!(sha256(&body))));
    // Every measure request carried its own id, the refused one the journal's; no other request carried any.
    let seen = lab.server.as_ref().unwrap().0.state.request_ids.lock().unwrap().clone();
    let chat: Vec<&(String, Option<String>, u16)> =
        seen.iter().filter(|r| r.0.ends_with("/chat/completions")).collect();
    let ids: BTreeSet<&str> = chat.iter().filter_map(|r| r.1.as_deref()).collect();
    assert!(chat.len() > 12 && ids.len() == chat.len(), "{seen:#?}");
    assert!(seen.iter().all(|r| r.1.is_some() == r.0.ends_with("/chat/completions")), "{seen:#?}");
    let refused: Vec<&str> = chat.iter().filter(|r| r.2 == 400).filter_map(|r| r.1.as_deref()).collect();
    assert_eq!(refused, [f["request_id"].as_str().unwrap()]);
    // Stdout and the shareable report: enums, numbers and the sha256, never the reply, the id, a path or a URL.
    let (report, md) = lab.report();
    let shared = &report["attempts"][0]["request_failed"][0];
    for k in ["error_kind", "status", "error_category", "reply_bytes", "reply_sha256", "pass", "stream"] {
        assert_eq!(shared[k], f[k], "{k}: {report}");
    }
    assert!(shared.get("reply").is_none() && shared.get("request_id").is_none(), "{shared}");
    assert!(md.contains("request failed: arm base, block 0, shape decode@c2, phase timed, pass 0"), "{md}");
    assert!(o.contains("block base b0: request failed [\"timed\",\"http\",400,"), "{o}");
    for text in [o, report.to_string(), md] {
        for private in [f["request_id"].as_str().unwrap(), &key, "API secret key", "completions", "127.0.0.1"] {
            assert!(!text.contains(private), "{private}: {text}");
        }
    }
}

#[test]
fn a_second_block_with_a_failed_request_stops_the_run() {
    // The base block's first timed request, then every request from 12 on (the candidate's warm-up, or a retry of the
    // base block's measured attempt): two blocks with a failed request, exit 4, and no retry of the second.
    let lab = refusing([2].into_iter().chain(12..10_000).collect());
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 4, "{o}{e}");
    let j = lab.journal();
    let failure = first(&j, "failure");
    assert_eq!((&failure["phase"], &failure["failure"]), (&json!("measure"), &json!("requests_failed")));
    let blocks: BTreeSet<u64> = all(&j, "request_failed").iter().map(|r| r["started"].as_u64().unwrap()).collect();
    assert_eq!(blocks.len(), 2, "{j:#?}");
    let last = all(&j, "block_started").last().unwrap()["seq"].as_u64().unwrap();
    assert_eq!(blocks.last(), Some(&last), "no block starts after the second: {j:#?}");
    assert_eq!(first(&j, "attempt_closed")["outcome"], "restored");
    assert_eq!(lab.report().0["status"]["measurement"], "incomplete");
}

#[test]
fn the_second_failure_stop_counts_one_attempt_never_an_earlier_invocation() {
    // Run 1: base b0's first timed request is refused, then its retry's: unmeasured again, exit 4, the run left open.
    let lab = refusing(vec![2, 6]);
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 4, "{o}{e}");
    let j = lab.journal();
    assert_eq!((&first(&j, "failure")["failure"], all(&j, "request_failed").len()), (&json!("unmeasured"), 2));
    // Run 2, every request answered: its attempt has no failed request, so it measures on (MORE).
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 3, "{o}{e}");
    let j = lab.journal();
    assert_eq!((all(&j, "failure").len(), all(&j, "request_failed").len()), (1, 2), "{j:#?}");
}

#[test]
fn preflight_fail_refuses_before_the_lease() {
    let bare = json!([{"verb": "dry_run", "n": 1, "reply": {"argv": ["vllm", "serve", "m"]}}]);
    let lab = Lab::measuring("same-boot", json!({"same_boot": true, "steps": bare}), engine(2.0));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 2, "{o}{e}");
    let j = lab.journal();
    let failure = first(&j, "failure");
    assert_eq!((&failure["phase"], &failure["failure"]), (&json!("preflight"), &json!("preflight_fail")));
    assert!(first(&j, "preflight_checked")["fail"].as_u64().unwrap() > 0 && e.contains("FAIL [prefix-caching]"), "{e}");
    // The lease never held the host: no boot, no request, nothing to restore.
    assert_eq!((lab.started("boot"), lab.served()), (0, 0));
    assert_eq!(first(&j, "attempt_closed")["outcome"], "not_held");
}

#[test]
fn one_boot_per_arm_measures_base_then_candidate_and_verdict_reads_the_blocks() {
    let lab = Lab::measuring("one-boot-per-arm", json!({}), engine(2.0)).pairs("2");
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 3, "{o}{e}");
    let j = lab.journal();
    assert_eq!(started_blocks(&j), ["base-b0", "base-b1", "candidate-b0", "candidate-b1"]);
    let boots: Vec<&Value> = all(&j, "arm_ready").iter().map(|r| &r["boot_id"]).collect();
    assert!(boots.len() == 2 && boots[0] != boots[1], "{boots:?}");
    assert_eq!(lab.files("blocks"), ["base-b0.json", "base-b1.json", "candidate-b0.json", "candidate-b1.json"]);
    assert!(o.contains("next: new_run"), "{o}");
    verdict_reads(&lab);
}

#[test]
fn same_boot_arms_must_share_one_image() {
    // One boot id, two images: verdict would refuse every block, so the run is refused before the lease.
    let lab = Lab::measuring("same-boot", json!({"same_boot": true, "one_image": false}), engine(2.0));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 2, "{o}{e}");
    let j = lab.journal();
    let failure = first(&j, "failure");
    assert_eq!((&failure["phase"], &failure["failure"]), (&json!("dry_run"), &json!("image_mismatch")));
    let images: Vec<&str> = e.matches("sha256:").collect();
    assert!(images.len() >= 2, "both digests named: {e}");
    assert_eq!((lab.started("boot"), lab.served()), (0, 0));
    // The conformance run, where an adapter author learns the contract, refuses it too.
    let lab = lab.pairs("0");
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 2, "{o}{e}");
    assert_eq!(all(&lab.journal(), "failure").last().unwrap()["failure"], "image_mismatch");
    assert_eq!(lab.started("boot"), 0);
}

#[test]
fn a_rejected_block_that_cannot_be_moved_stops_the_run() {
    // A started key whose file in blocks/ is not its block (the base's, under the candidate's name), and a
    // set-aside/ that cannot be created.
    let lab = killed_after_the_last_block();
    unjournal_the_last_block(&lab);
    let (run, blocks) = (lab.run_dir(), lab.run_dir().join("blocks"));
    std::fs::copy(blocks.join("base-b0.json"), blocks.join("candidate-b0.json")).unwrap();
    std::fs::write(run.join("set-aside"), "not a directory").unwrap();
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 2, "{o}{e}");
    assert!(e.contains("candidate-b0.json: cannot set it aside (other_block)"), "{e}");
    let j = lab.journal();
    // Not journaled as set aside, and the attempt is restored, never continued with the file in place.
    assert!(all(&j, "block_set_aside").is_empty() && all(&j, "attempt_continued").is_empty(), "{j:#?}");
    assert_eq!(first(&j, "attempt_closed")["outcome"], "restored");
    // Once it can move, it is set aside; one that reappears in blocks/ (a move a power loss undid) goes again.
    std::fs::remove_file(run.join("set-aside")).unwrap();
    assert_eq!(lab.run(HOLD).0, 2);
    let back = run.join("set-aside").join(&lab.files("set-aside")[0]);
    std::fs::copy(back, blocks.join("candidate-b0.json")).unwrap();
    assert_eq!(lab.run(HOLD).0, 2);
    let j = lab.journal();
    let reasons: Vec<&Value> = all(&j, "block_set_aside").iter().map(|r| &r["reason"]).collect();
    assert_eq!(reasons, [&json!("other_block"), &json!("stray")]);
    assert_eq!(lab.files("blocks"), ["base-b0.json"]);
}

#[test]
fn a_failed_verify_after_a_block_sets_it_aside() {
    // One boot per arm: the verify after the base's last block (the 3rd) shows the base on another boot, before the
    // run leaves that arm for the candidate's boot.
    let image = format!("sha256:{}", "1".repeat(64));
    let moved = json!({"kind": "arm", "id": "base", "boot_id": "elsewhere", "image_digest": image});
    let steps = json!([{"verb": "verify", "n": 3, "reply": {"serving": moved}}]);
    let lab = Lab::measuring("one-boot-per-arm", json!({"steps": steps}), engine(2.0));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 2, "{o}{e}");
    let j = lab.journal();
    assert_eq!(first(&j, "failure")["failure"], "wrong_arm");
    let aside = first(&j, "block_set_aside");
    assert_eq!((&aside["arm"], &aside["reason"]), (&json!("base"), &json!("verify_failed")));
    assert_eq!((lab.files("blocks").len(), lab.files("set-aside").len(), lab.started("boot")), (0, 1, 1));
}

#[test]
fn a_void_shape_is_kept_and_its_block_lands() {
    // Frames bunched on every request: each shape's retry is bunched too, so it is void, with its numbers kept.
    let lab = Lab::measuring("same-boot", json!({"same_boot": true}), Load { bunch: 2, ..engine(2.0) });
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 3, "{o}{e}");
    let j = lab.journal();
    let voids: Vec<&Value> = all(&j, "block_measured").iter().map(|r| &r["void"]).collect();
    assert_eq!(voids, [&json!(["decode@c2"]), &json!(["decode@c2"])]);
    assert_eq!((lab.files("blocks").len(), lab.files("set-aside").len()), (2, 0));
}

#[test]
fn a_partial_shape_is_a_void_kept_once_and_reported() {
    // Eight timed passes of two streams: past the base block's warm-up (0, 1), its eighth pass is 16 and 17; 16 is
    // refused. The shape keeps its seven passes as a partial void, the block lands, and its key is never measured again.
    let edit = |p: &mut Value, _: &mut Value| p["bench"]["shapes"][0]["passes"] = 8.into();
    let load = Load { refuse_requests: vec![16], ..engine(2.0) };
    let lab = Lab::build_with("same-boot", json!({"same_boot": true}), &COSTS, Some(load), edit, &[]);
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 3, "{o}{e}");
    let j = lab.journal();
    assert_eq!(started_blocks(&j), ["base-b0", "candidate-b0"]);
    assert_eq!(first(&j, "block_measured")["void"], json!(["decode@c2"]));
    assert_eq!(
        (first(&j, "request_failed")["phase"].clone(), first(&j, "request_failed")["pass"].clone()),
        ("timed".into(), 7.into())
    );
    assert_eq!((lab.files("blocks").len(), lab.files("set-aside").len()), (2, 0));
    let block: Value =
        serde_json::from_slice(&std::fs::read(lab.run_dir().join("blocks/base-b0.json")).unwrap()).unwrap();
    assert_eq!(block["measure"]["shapes"][0]["void_kind"], "partial");
    // The look drops the pair; the report names the partial cell with its passes, and never a pass.
    let (report, md) = lab.report();
    let shape = &report["verdict"]["shapes"][0];
    assert_eq!((&shape["void"]["base"], &report["verdict"]["outcome"]), (&json!([0]), &json!("MORE")), "{report}");
    let base = shape["voids"].as_array().unwrap().iter().find(|d| d["arm"] == "base").cloned();
    let want = json!({"arm": "base", "block": 0, "void_kind": "partial", "observed": 7, "required": 8});
    assert_eq!(base, Some(want), "{report}");
    assert!(md.contains("\npartial: decode@c2 base block 0, 7/8 passes\n"), "{md}");
}

const COSTS: [&str; 3] = ["boot.base=60", "restore=30", "switch=5"];

/// A same-boot run whose blocks decide at verdict's first look (3 pairs, up to 6): [`coarse`] 20 ms steps, the
/// candidate on its own listener, 20 % faster, so no pair reads as a regression; a 10 % margin; no continuous usage, so
/// no shape is modeled; the rebase objective. Verdict PASSes, score is `decided` with its objective met: a candidate
/// eligible for qualification.
fn deciding(scenario: Value, plan: &[&str]) -> Lab {
    let edit = |p: &mut Value, w: &mut Value| {
        (p["bench"]["continuous_usage"], p["bench"]["verdict"]["margin"]) = (false.into(), 0.1.into());
        (w["objective"], w["margin_s_per_request_hour"]) = ("rebase".into(), 1000.0.into());
    };
    paced(Lab::build_with("same-boot", scenario, &COSTS, Some(coarse(10.0)), edit, plan).pairs("6"), 10.0, 0.8)
}

/// The candidate on a second [`coarse`] mock, its step time `speed` times `token_ms`.
fn paced(lab: Lab, token_ms: f64, speed: f64) -> Lab {
    let rt = &lab.server.as_ref().unwrap().1;
    let mode = common::Mode { load: Some(Load { speed, ..coarse(token_ms) }), ..Default::default() };
    let fast = rt.block_on(common::start(mode));
    lab.script(|sc| sc["base_urls"] = json!({"candidate": fast.base}));
    lab
}

/// [`deciding`] on one boot per arm (up to 4 pairs, the base's blocks all first), its margin wide enough for the boot
/// floor, and [`coarse`] steps 40 ms apart: score is `covered`.
/// A floor bound to its build would make the plan decidable; the plan says so here directly. `margin` is the
/// objective's.
fn deciding_per_arm(scenario: Value, margin: f64) -> Lab {
    let edit = |p: &mut Value, w: &mut Value| {
        (p["bench"]["continuous_usage"], p["bench"]["verdict"]["margin"]) = (false.into(), 0.25.into());
        (w["objective"], w["margin_s_per_request_hour"]) = ("rebase".into(), margin.into());
    };
    let costs = ["boot.base=60", "boot.candidate=60", "restore=30"];
    let lab = Lab::build_with("one-boot-per-arm", scenario, &costs, Some(coarse(12.0)), edit, &[]).pairs("4");
    lab.edit_plan(|p| p["decision"]["readiness"] = "decidable".into());
    paced(lab, 12.0, 0.8)
}

#[test]
fn a_pass_on_a_same_boot_run_reaches_score_decided() {
    let lab = deciding(json!({"same_boot": true}), &[]);
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 0, "{o}{e}");
    let (r, _) = lab.report();
    let st = &r["status"];
    assert_eq!(
        (&st["measurement"], &st["verdict"], &st["qualification"], &st["restoration"]),
        (&json!("complete"), &json!("PASS"), &json!("not_run"), &json!("restored"))
    );
    let score = &r["score"];
    assert_eq!((&score["decision"], &score["objective_met"]), (&json!("decided"), &json!(true)), "{score}");
    assert_eq!((&r["coverage"]["status"], &r["eligible"]), (&json!("complete"), &json!(true)));
    // Not asked to qualify: the next action, how on stderr.
    assert_eq!(r["next"], json!({"action": "qualify", "labels": ["candidate"]}));
    assert!(o.contains("next: qualify") && e.contains("--qualify"), "{o}{e}");
    let scored = first(&lab.journal(), "scored").clone();
    assert_eq!((&scored["decision"], &scored["objective_met"]), (&json!("decided"), &json!(true)));
    let (code, o, _) = lab.status();
    assert!(code == 0 && o.contains("next: qualify"), "{o}");
}

#[test]
fn more_measures_the_next_pair_in_verdicts_order() {
    // pairs_low 1: each pair after a MORE look passes the budget and hold check first (both fit here).
    let lab = deciding(json!({"same_boot": true}), &[]);
    lab.edit_plan(|p| p["estimate"]["pairs_low"] = 1.into());
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 0, "{o}{e}");
    let j = lab.journal();
    // A look after each pair, MORE until the last (PASS at the first look, 3 pairs, unless a pair was voided).
    let looks = all(&j, "look");
    let n = looks.len();
    let outcomes: Vec<(u64, &str)> =
        looks.iter().map(|l| (l["pairs"].as_u64().unwrap(), l["outcome"].as_str().unwrap())).collect();
    let want: Vec<(u64, &str)> = (1..=n as u64).map(|k| (k, if k as usize == n { "PASS" } else { "MORE" })).collect();
    assert!(n >= 3 && outcomes == want, "{outcomes:?}");
    for look in looks.iter().filter(|l| l["outcome"] == "MORE") {
        let later = |r: &&Value| r["kind"] == "block_started" && r["seq"].as_u64() > look["seq"].as_u64();
        let started: Vec<(&Value, &Value)> = j.iter().filter(later).take(2).map(|r| (&r["arm"], &r["block"])).collect();
        let next = &look["next"];
        let arms: Vec<(&Value, &Value)> =
            next["arms"].as_array().unwrap().iter().map(|a| (a, &next["block"])).collect();
        assert_eq!(started, arms, "{look}");
    }
    let stops: Vec<&Value> = all(&j, "pair_checked").iter().map(|c| &c["stop"]).collect();
    assert_eq!(stops, vec![&Value::Null; n - 1], "each later pair fits the budget and the hold");
    assert_eq!(lab.files("blocks").len(), 2 * n);
}

#[test]
fn budget_stops_with_more() {
    // pairs_low 1 and a 30 s budget: after the first pair, the next pair and the 30 s restore no longer fit.
    let lab = deciding(json!({"same_boot": true}), &[]);
    lab.edit_plan(|p| (p["estimate"]["pairs_low"], p["inputs"]["budget_minutes"]) = (1.into(), 0.5.into()));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 3, "{o}{e}");
    let j = lab.journal();
    let check = first(&j, "pair_checked");
    assert_eq!((&check["block"], &check["stop"]), (&json!(1), &json!("budget")));
    assert!(check["pair_s"].as_f64().unwrap() > 0.0, "the pair observed, never an unknown: {check}");
    assert_eq!((started_blocks(&j).len(), &first(&j, "attempt_closed")["outcome"]), (2, &json!("restored")));
    let (r, _) = lab.report();
    let st = &r["status"];
    assert_eq!(
        (&st["measurement"], &st["stopped_by"], &st["verdict"]),
        (&json!("stopped"), &json!("budget"), &json!("MORE"))
    );
    assert_eq!(r["next"]["action"], "new_run");
}

#[test]
fn report_states_arms_saved_seconds_coverage_guards_and_minutes() {
    let lab = deciding(json!({"same_boot": true}), &["--keep", "decode@c2"]);
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 0, "{o}{e}");
    let (r, md) = lab.report();
    let j = lab.journal();
    let ready = first(&j, "arm_ready");
    for (key, label) in [("baseline", "base"), ("candidate", "candidate")] {
        let arm = &r[key];
        assert_eq!((&arm["label"], &arm["boots"]), (&json!(label), &json!(1)), "one boot: {arm}");
        assert_eq!((&arm["image_digest"], &arm["argv_sha256"]), (&ready["image_digest"], &ready["argv_sha256"]));
    }
    let score = &r["score"];
    assert!(score["covered_saved_s_per_request_hour"].is_number() && score["lower_bound"].is_number(), "{score}");
    assert_eq!((&r["coverage"]["source"], &r["coverage"]["share"]), (&json!("score"), &json!(1.0)));
    let shape = &r["verdict"]["shapes"][0];
    assert_eq!(shape["id"], "decode@c2");
    assert!(shape.get("notes").is_none() && r["verdict"].get("base").is_none(), "{}", r["verdict"]);
    // A kept shape is a guard, joined to its shape's decision.
    assert_eq!(r["guards"], json!([{"shape": "decode@c2", "decision": shape["decision"]["decision"]}]));
    // Blocks from their own start and end, one boot, the switches and one restore, each beside the plan's price.
    let rows = r["minutes"]["rows"].as_array().unwrap();
    let row = |step: &str| rows.iter().find(|x| x["step"] == step).unwrap_or_else(|| panic!("{step}: {rows:?}"));
    let pairs = &r["verdict"]["pairs"];
    assert_eq!((&row("measurement.base")["count"], &row("measurement.candidate")["count"]), (pairs, pairs));
    assert_eq!((&row("boot.base")["count"], &row("boot.base")["estimate_s"]), (&json!(1), &json!(60.0)));
    assert_eq!((&row("restore")["count"], &row("restore")["estimate_s"]), (&json!(1), &json!(30.0)));
    let switches = all(&j, "arm_ready").len() - 1;
    assert_eq!(row("switch")["estimate_s"], json!(5.0 * switches as f64));
    assert!(md.starts_with("coverage: complete (score)") && md.contains("## Verdict: PASS"), "{md}");
    // A guard verdict has not decided (one pair) is `not_decided`, never dropped.
    let lab = Lab::build_with(
        "same-boot",
        json!({"same_boot": true}),
        &COSTS,
        Some(engine(2.0)),
        |_, _| {},
        &["--keep", "decode@c2"],
    );
    assert_eq!(lab.run(HOLD).0, 3);
    assert_eq!(lab.report().0["guards"], json!([{"shape": "decode@c2", "decision": "not_decided"}]));
}

#[test]
fn unknown_estimate_is_never_a_delta() {
    // The base boot priced from a boot audit (a lower bound), the restore declared, no block priced.
    let audit = format!("base={}", fixture("boot-base.log"));
    let costs = ["restore=30", "boot.candidate=60"];
    let lab =
        Lab::build_with("one-boot-per-arm", json!({}), &costs, Some(engine(2.0)), |_, _| {}, &["--boot-audit", &audit]);
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 3, "{o}{e}");
    let (r, md) = lab.report();
    let rows = r["minutes"]["rows"].as_array().unwrap();
    for row in rows {
        assert_eq!(row["delta_s"].is_null(), row["estimate_s"].is_null(), "{row}");
        if row["step"].as_str().unwrap().starts_with("measurement.") {
            assert!(row["estimate_s"].is_null() && row["label"] == "unknown", "{row}");
            assert!(row["actual_s"].as_f64().unwrap() > 0.0, "its actual is shown: {row}");
        }
    }
    let known: f64 = rows.iter().filter_map(|x| x["delta_s"].as_f64()).sum();
    assert!((r["minutes"]["delta_s"].as_f64().unwrap() - known).abs() < 1e-6, "only known estimates add up");
    assert_eq!(rows.iter().find(|x| x["step"] == "boot.base").unwrap()["label"], "lower_bound");
    assert!(md.contains("estimate unknown") && md.contains("| >= "), "{md}");
}

#[test]
fn report_carries_no_adapter_or_host_string() {
    // A deciding run whose base URL (the mock behind a path prefix), boot ids, boot log, route, holder name and
    // adapter stderr carry the sentinel; its restore defers to a named holder.
    // Its checks' ids and details carry it too.
    let checks = json!({"route": [format!("route-{SENTINEL}")], "arm": [format!("arm-{SENTINEL}")]});
    let lab =
        deciding(json!({"same_boot": true, "sentinel": SENTINEL, "defer_to": "next-holder", "checks": checks}), &[]);
    let prefixed = |url: &Value| url.as_str().unwrap().replace("/v1", &format!("/{SENTINEL}/v1"));
    lab.script(|sc| {
        (sc["base_url"], sc["base_urls"]["candidate"]) =
            (prefixed(&sc["base_url"]).into(), prefixed(&sc["base_urls"]["candidate"]).into())
    });
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 0, "{o}{e}");
    // A run whose model is the sentinel: the measure error's detail names it, and its restore is outstanding.
    let steps = json!([{"verb": "restore", "n": 1, "noop": true}]);
    let failing = Lab::measuring("one-boot-per-arm", json!({"sentinel": SENTINEL, "steps": steps}), engine(2.0));
    failing.script(|sc| sc["model"] = Value::Null);
    let (code, o, e) = failing.run(HOLD);
    assert_eq!(code, 5, "{o}{e}");
    assert_eq!(first(&failing.journal(), "failure")["failure"], "measure_error");
    for lab in [&lab, &failing] {
        let private = std::fs::read_to_string(lab.run_dir().join("journal.jsonl")).unwrap();
        assert!(private.contains(SENTINEL), "the sentinels were planted");
        let (r, md) = lab.report();
        for text in [r.to_string(), md] {
            assert!(!text.contains(SENTINEL) && !text.contains("127.0.0.1") && !text.contains("http"), "{text}");
        }
    }
}

#[test]
fn qualify_runs_only_for_an_adoptable_candidate() {
    // Not adoptable (one pair: MORE): --qualify runs nothing.
    let lab = Lab::measuring("same-boot", json!({"same_boot": true}), engine(2.0)).qualify();
    let (code, o, e) = lab.run(HOLD);
    assert!(code == 3 && e.contains("qualification not run"), "{o}{e}");
    assert!(all(&lab.journal(), "qualify_step").is_empty() && lab.started("boot") == 2, "a boot and a switch");
    assert_eq!(lab.report().0["status"]["qualification"], "not_run");
}

#[test]
fn qualification_passes_and_exits_0() {
    std::thread::scope(|s| {
        let handles: Vec<_> =
            [(deciding(json!({"same_boot": true}), &[]), 1), (deciding_per_arm(json!({}), 1000.0), 2)]
                .into_iter()
                .map(|(lab, boots)| {
                    s.spawn(move || {
                        let lab = lab.qualify();
                        let (code, o, e) = lab.run(HOLD);
                        assert_eq!(code, 0, "{o}{e}");
                        let (r, _) = lab.report();
                        assert_eq!(
                            (&r["status"]["qualification"], &r["qualification"]["publishable"]),
                            (&json!("passed"), &json!(true))
                        );
                        assert!(r["next"].is_null() && lab.status().1.contains("next: none"), "{}", r["next"]);
                        let j = lab.journal();
                        let q = first(&j, "qualified");
                        assert_eq!((&q["gate_exit"], &q["bench_exit"]), (&json!(0), &json!(0)));
                        // The children read the candidate as it served for them, and its dry-run argv as the launcher.
                        let mine = |r: &&Value| r["attempt"] == q["attempt"] && r["arm"] == "candidate";
                        let ready = all(&j, "arm_ready").into_iter().rfind(mine).unwrap();
                        let sc: Value =
                            serde_json::from_slice(&std::fs::read(lab.root.join("scenario.json")).unwrap()).unwrap();
                        let kids = lab.children();
                        assert_eq!(kids.iter().map(|a| a[0].as_str()).collect::<Vec<_>>(), ["gate", "bench"]);
                        for argv in &kids {
                            assert_eq!(
                                (flag(argv, "--base-url"), flag(argv, "--model")),
                                (sc["base_urls"]["candidate"].as_str().unwrap(), MODEL)
                            );
                        }
                        assert!(
                            kids[0].contains(&"--strict".to_string()) && flag(&kids[1], "--mode") == "qualify",
                            "{kids:?}"
                        );
                        assert_eq!(flag(&kids[1], "--image-digest"), ready["image_digest"].as_str().unwrap());
                        assert_eq!(flag(&kids[1], "--gate-report"), flag(&kids[0], "--json-out"));
                        let launcher: Value =
                            serde_json::from_slice(&std::fs::read(flag(&kids[0], "--launcher")).unwrap()).unwrap();
                        assert_eq!(launcher, json!(ARGV));
                        // Qualification's own boot and restore are on its line, never in the measurement's rows.
                        let rows = r["minutes"]["rows"].as_array().unwrap();
                        let count = |p: &str| {
                            rows.iter()
                                .filter(|x| x["step"].as_str().unwrap().starts_with(p))
                                .map(|x| x["count"].as_u64().unwrap())
                                .sum::<u64>()
                        };
                        assert_eq!((count("boot."), count("restore")), (boots, 1), "{rows:?}");
                        assert!(r["minutes"]["qualification_s"].as_f64().unwrap() > 0.0);
                    })
                })
                .collect();
        for h in handles {
            h.join().unwrap();
        }
    });
}

/// A failing judgement: its name, the scenario edit that makes it, and the gate exit, bench exit and publishable the
/// `qualified` record must show.
type Judgement = (&'static str, fn(&mut Value), Value);

/// The gate's exit, bench's exit, or a receipt bench wrote that is not publishable.
fn judgements() -> [Judgement; 3] {
    [
        ("gate", |sc| sc["qualify"]["gate"]["exit"] = 1.into(), json!([1, null, false])),
        ("bench", |sc| sc["qualify"]["bench"]["exit"] = 1.into(), json!([0, 1, false])),
        ("receipt", |sc| sc["qualify"]["bench"]["receipt"]["gates"] = json!([]), json!([0, 0, false])),
    ]
}

#[test]
fn failed_qualification_never_exits_0() {
    std::thread::scope(|s| {
        let handles: Vec<_> = judgements()
            .into_iter()
            .map(|(case, edit, exits)| {
                s.spawn(move || {
                    // Same boot: the candidate alone on its own lease, after the measuring attempt's restore.
                    let lab = deciding(json!({"same_boot": true}), &[]).qualify();
                    lab.script(edit);
                    let (code, o, e) = lab.run(HOLD);
                    assert_eq!(code, 6, "{case}: {o}{e}");
                    let j = lab.journal();
                    let q = first(&j, "qualified");
                    assert_eq!((&q["status"], &q["attempt"]), (&json!("failed"), &json!(2)), "{q}");
                    assert_eq!(json!([q["gate_exit"], q["bench_exit"], q["publishable"]]), exits, "{case}");
                    let opened = all(&j, "attempt_opened");
                    assert_eq!((opened.len(), &opened[1]["purpose"]), (2, &json!("qualify")));
                    assert!(seq(&j, "attempt_closed") < opened[1]["seq"].as_u64().unwrap(), "after the restore");
                    let booted: Vec<&Value> =
                        all(&j, "arm_ready").into_iter().filter(|r| r["attempt"] == 2).map(|r| &r["arm"]).collect();
                    assert_eq!(booted, [&json!("candidate")]);
                    let (r, _) = lab.report();
                    assert_eq!(
                        (&r["status"]["verdict"], &r["status"]["qualification"]),
                        (&json!("PASS"), &json!("failed"))
                    );
                    // Again: the failure stands; nothing is re-run into a pass.
                    let calls = lab.calls().len();
                    assert_eq!(lab.run(HOLD).0, 6);
                    assert_eq!(lab.calls().len(), calls);
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    });
}

#[test]
fn failed_qualification_on_the_live_boot_never_exits_0() {
    std::thread::scope(|s| {
        let handles: Vec<_> = judgements()
            .into_iter()
            .map(|(case, edit, exits)| {
                s.spawn(move || {
                    // One boot per arm: on the candidate's live boot, before the restore.
                    let lab = deciding_per_arm(json!({}), 1000.0).qualify();
                    lab.script(edit);
                    let (code, o, e) = lab.run(HOLD);
                    assert_eq!(code, 6, "{case}: {o}{e}");
                    let j = lab.journal();
                    let q = first(&j, "qualified");
                    assert_eq!((&q["status"], &q["attempt"]), (&json!("failed"), &json!(1)), "{q}");
                    assert_eq!(json!([q["gate_exit"], q["bench_exit"], q["publishable"]]), exits, "{case}");
                    assert!(q["seq"].as_u64() < Some(seq(&j, "restore_started")), "before the restore");
                    assert_eq!(all(&j, "attempt_opened").len(), 1);
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    });
}

#[test]
fn an_interrupted_qualification_is_not_run_and_a_later_run_retries_it() {
    // One boot per arm: SIGINT while the gate hangs, a child of its own in its group.
    let lab = deciding_per_arm(json!({}), 1000.0).qualify();
    lab.script(|sc| sc["qualify"]["gate"]["hang"] = true.into());
    let mut child = lab.command(HOLD).spawn().unwrap();
    lab.wait_log_while(&mut child, |e| e["phase"] == "hang");
    let grandchild = lab.calls().iter().find(|e| e["phase"] == "hang").unwrap()["child"].as_i64().unwrap();
    signal(&child, libc::SIGINT);
    let (code, o, e) = out(child.wait_with_output().unwrap());
    assert_eq!(code, 4, "{o}{e}");
    // The child's whole group was killed, its own child too.
    let t = Instant::now();
    while alive(grandchild) {
        assert!(t.elapsed() < Duration::from_secs(10), "the gate's child {grandchild} outlived it");
        std::thread::sleep(Duration::from_millis(50));
    }
    // Not a judgement: not run, why, and the next action to retry it.
    let j = lab.journal();
    assert!(all(&j, "qualified").is_empty() && first(&j, "attempt_closed")["outcome"] == "restored");
    let (r, md) = lab.report();
    assert_eq!((&r["status"]["measurement"], &r["status"]["qualification"]), (&json!("complete"), &json!("not_run")));
    assert_eq!(
        (&r["qualification"]["status"], &r["qualification"]["reason"]),
        (&json!("not_run"), &json!("interrupted"))
    );
    assert_eq!(r["next"], json!({"action": "qualify", "labels": ["candidate"]}));
    assert!(md.contains("qualification not_run (interrupted)") && lab.status().1.contains("next: qualify"), "{md}");
    // A later run qualifies the candidate on a boot of its own under a new lease.
    lab.script(|sc| sc["qualify"]["gate"]["hang"] = false.into());
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 0, "{o}{e}");
    let q = first(&lab.journal(), "qualified").clone();
    assert_eq!((&q["status"], &q["attempt"]), (&json!("passed"), &json!(2)));
}

#[test]
fn a_journaled_qualification_is_never_run_again() {
    // One boot per arm, its gate failing and its restore without effect; then the journal cut right after
    // `qualified`, as a crash before `restore_started` leaves it, with the candidate still serving.
    let lab = deciding_per_arm(json!({"steps": [{"verb": "restore", "n": 1, "noop": true}]}), 1000.0).qualify();
    lab.script(|sc| sc["qualify"]["gate"]["exit"] = 1.into());
    assert_eq!(lab.run(HOLD).0, 5);
    cut_after(&lab, "qualified");
    // A second gate would pass: the continued attempt keeps the first judgement.
    lab.script(|sc| sc["qualify"]["gate"]["exit"] = 0.into());
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 6, "{o}{e}");
    let j = lab.journal();
    assert_eq!(first(&j, "attempt_continued")["attempt"], 1);
    assert_eq!((all(&j, "qualified").len(), all(&j, "qualify_step").len(), lab.children().len()), (1, 1, 1));
    assert_eq!(lab.report().0["qualification"]["status"], "failed");
}

#[test]
fn a_pass_that_is_not_eligible_never_qualifies() {
    // Same boot with a modeled shape (continuous usage), the candidate 3 % slower: inside verdict's 10 % margin
    // (PASS), but against a zero margin no credible saving: score `covered`, its objective not met.
    let edit = |p: &mut Value, w: &mut Value| {
        p["bench"]["verdict"]["margin"] = 0.1.into();
        (w["objective"], w["margin_s_per_request_hour"]) = ("rebase".into(), 0.0.into());
    };
    let lab = Lab::build_with("same-boot", json!({"same_boot": true}), &COSTS, Some(coarse(10.0)), edit, &[]);
    let lab = paced(lab.pairs("6"), 10.0, 1.03).qualify();
    let (code, o, e) = lab.run(HOLD);
    let (r, _) = lab.report();
    assert_eq!((&r["status"]["verdict"], &r["score"]["decision"]), (&json!("PASS"), &json!("covered")), "{o}{e}");
    assert_eq!((&r["score"]["objective_met"], &r["eligible"]), (&json!(false), &json!(false)));
    assert!(code < 2 && e.contains("qualification not run: the candidate is not eligible"), "{code} {e}");
    assert!(all(&lab.journal(), "qualify_step").is_empty() && lab.children().is_empty() && r["next"].is_null());
}

#[test]
fn exit_codes_keep_measurement_verdict_and_restore_apart() {
    let row = |lab: &Lab, code: i32, status: Value| {
        let (got, o, e) = lab.run(HOLD);
        assert_eq!(got, code, "{o}{e}");
        let (r, _) = lab.report();
        for (k, v) in status.as_object().unwrap() {
            assert_eq!(&r["status"][k], v, "{k}: {}", r["status"]);
        }
        r
    };
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        // 5: a PASS whose restore fails is cleanup outstanding first; once a later reconcile restores it, it is not.
        handles.push(s.spawn(move || {
            let restore = json!([{"verb": "restore", "n": 1, "noop": true}]);
            let lab = deciding(json!({"same_boot": true, "steps": restore}), &[]);
            row(&lab, 5, json!({"verdict": "PASS", "restoration": "restore_failed", "outstanding": 1}));
            let r = row(&lab, 0, json!({"verdict": "PASS", "restoration": "restored", "outstanding": 0}));
            assert!(r["attempts"][0]["outstanding"].is_null(), "{}", r["attempts"]);
        }));
        // 4: a qualification stopped before its judgement (the candidate's dry run no longer matches its blocks).
        handles.push(s.spawn(move || {
            let other =
                json!([{"verb": "dry_run", "n": 3, "reply": {"image_digest": format!("sha256:{}", "0".repeat(64))}}]);
            let lab = deciding(json!({"same_boot": true, "steps": other}), &[]).qualify();
            let r = row(&lab, 4, json!({"verdict": "PASS", "qualification": "not_run", "restoration": "not_held"}));
            assert_eq!((&r["qualification"]["reason"], &r["next"]["action"]), (&json!("stale_arm"), &json!("new_run")));
        }));
        // 4: a boot that fails before any look.
        handles.push(s.spawn(move || {
            let boot = json!([{"verb": "boot", "n": 1, "exit": 3}]);
            let lab = Lab::measuring("same-boot", json!({"same_boot": true, "steps": boot}), engine(2.0));
            row(&lab, 4, json!({"measurement": "incomplete", "verdict": null, "restoration": "restored"}));
        }));
        // 2: blocks verdict cannot compare (one boot per arm, no boot floor), after a clean restore.
        handles.push(s.spawn(move || {
            let no_floor = |p: &mut Value, _: &mut Value| p["bench"]["verdict"] = json!({});
            let costs = ["boot.base=60", "boot.candidate=60", "restore=30"];
            let lab = Lab::build_with("one-boot-per-arm", json!({}), &costs, Some(engine(2.0)), no_floor, &[]);
            let r = row(&lab, 2, json!({"measurement": "refused", "restoration": "restored"}));
            assert_eq!(r["next"]["action"], "calibrate_floor");
        }));
        // 2: --pairs whose known cost exceeds the plan's budget, before the journal and any adapter call.
        handles.push(s.spawn(move || {
            let lab = deciding_per_arm(json!({}), 1000.0);
            lab.edit_plan(|p| p["inputs"]["budget_minutes"] = 0.5.into());
            let (code, o, e) = lab.run(HOLD);
            assert!(code == 2 && e.contains("exceeds the plan's budget"), "{o}{e}");
            assert!(!lab.run_dir().join("journal.jsonl").exists() && lab.calls().is_empty());
        }));
        // 6: a PASS whose qualification fails: its gate says so.
        handles.push(s.spawn(move || {
            let lab = deciding(json!({"same_boot": true}), &[]).qualify();
            lab.script(|sc| sc["qualify"]["gate"]["exit"] = 1.into());
            row(&lab, 6, json!({"verdict": "PASS", "qualification": "failed", "restoration": "restored"}));
        }));
        // 1: a FAIL (the candidate 25 % slower).
        handles.push(s.spawn(move || {
            let lab = paced(deciding(json!({"same_boot": true}), &[]), 10.0, 1.25).qualify();
            row(&lab, 1, json!({"measurement": "complete", "verdict": "FAIL", "qualification": "not_run"}));
        }));
        // 1: a PASS on a descriptive plan.
        handles.push(s.spawn(move || {
            let lab = deciding(json!({"same_boot": true}), &[]);
            lab.edit_plan(|p| p["decision"]["readiness"] = "descriptive".into());
            assert_eq!(row(&lab, 1, json!({"verdict": "PASS"}))["eligible"], false);
        }));
        // 3: MORE.
        handles.push(s.spawn(move || {
            let lab = Lab::measuring("same-boot", json!({"same_boot": true}), engine(2.0));
            row(&lab, 3, json!({"measurement": "complete", "verdict": "MORE"}));
        }));
        // 0: PASS on a decidable plan, measurement complete, qualification not run.
        handles.push(s.spawn(move || {
            let lab = deciding(json!({"same_boot": true}), &[]);
            row(&lab, 0, json!({"measurement": "complete", "verdict": "PASS", "qualification": "not_run"}));
        }));
        for h in handles {
            h.join().unwrap();
        }
    });
}

/// Checks the fake itemizes in every verify: the route's while it serves, the arms' while one does, null otherwise.
fn checks() -> Value {
    json!({"route": ["route-up", "power"], "arm": ["clocks", "flags", "memory"]})
}

/// A conformance run on one boot per arm calls verify before the lease (1), after each boot (2, 3) and after the
/// restore (4).
fn conformance(steps: Value) -> Lab {
    Lab::new("one-boot-per-arm", json!({"checks": checks(), "steps": steps}))
}

/// The first failure's phase, kind and failed checks.
fn failure(j: &[Value]) -> Value {
    let f = first(j, "failure");
    json!([f["phase"], f["failure"], f["checks"]])
}

/// Kills the runner during its verify `n`, which the scenario delays, and lets that orphaned verify end.
fn kill_during_verify(lab: &Lab, n: u64) {
    let mut child = lab.command(HOLD).spawn().unwrap();
    lab.wait_log(|e| e["phase"] == "start" && e["verb"] == "verify" && e["n"] == n);
    child.kill().unwrap();
    child.wait().unwrap();
    lab.wait_log(|e| e["phase"] == "end" && e["verb"] == "verify" && e["n"] == n);
}

#[test]
fn one_failing_check_among_passing_ones_is_named_by_its_id() {
    // After the base's boot, one arm check of three fails while the adapter exits 0 with a valid reply.
    let lab = conformance(json!([{"verb": "verify", "n": 2, "fail_checks": ["flags"]}]));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 2, "{o}{e}");
    let j = lab.journal();
    assert_eq!(failure(&j), json!(["verify", "check_failed", ["flags"]]));
    assert!(e.contains("flags (flags detail)") && !o.contains("flags"), "the id on stderr only: {o}{e}");
    assert_eq!(all(&j, "verify_finished")[1]["result"], "reply", "exit 0: judged by its items, not its exit");
    // The restore is judged by a verify after it, whose route checks pass; the candidate never booted.
    assert!(seq(&j, "restore_finished") < all(&j, "verify_started").last().unwrap()["seq"].as_u64().unwrap());
    assert_eq!((lab.started("boot"), &first(&j, "attempt_closed")["outcome"]), (1, &json!("restored")));
    // Before the lease, a failing route check refuses with zero boots.
    let lab = conformance(json!([{"verb": "verify", "n": 1, "fail_checks": ["power"]}]));
    assert_eq!(lab.run(HOLD).0, 2);
    assert_eq!((failure(&lab.journal()), lab.started("boot")), (json!(["verify", "check_failed", ["power"]]), 0));
    // An adapter without checks runs as today: no verify after its restore.
    let lab = Lab::new("one-boot-per-arm", json!({}));
    assert_eq!((lab.run(HOLD).0, lab.started("verify")), (0, 3));
    // A verify that exits 1 beside its reply stays unknown (4), and still names the failing check.
    let lab = conformance(json!([{"verb": "verify", "n": 2, "fail_checks": ["flags"], "exit": 1}]));
    let (code, o, e) = lab.run(HOLD);
    assert!(code == 4 && e.contains("flags (flags detail)") && !o.contains("flags"), "{o}{e}");
    assert_eq!(failure(&lab.journal()), json!(["verify", "adapter_unknown", ["flags"]]));
    // Beside the wrong arm, the failing check refuses and its record keeps the wrong arm.
    let other = json!({"kind": "arm", "id": "candidate", "boot_id": "elsewhere", "image_digest": format!("sha256:{}", "1".repeat(64))});
    let lab = conformance(json!([{"verb": "verify", "n": 2, "fail_checks": ["flags"], "reply": {"serving": other}}]));
    assert_eq!(lab.run(HOLD).0, 2);
    let j = lab.journal();
    assert_eq!(failure(&j), json!(["verify", "check_failed", ["flags"]]));
    let detail = first(&j, "failure")["detail"].as_str().unwrap().to_string();
    assert!(detail.contains("(flags detail); verify shows Arm Some(\"candidate\")"), "{detail}");
}

#[test]
fn an_aggregate_that_contradicts_its_items_fails() {
    let says_ok = json!([{"verb": "verify", "n": 3, "fail_checks": ["memory"], "reply": {"ok": true}}]);
    // Failed beside items that all pass: the failing line was never itemized.
    let says_failed = json!([{"verb": "verify", "n": 2, "reply": {"ok": false}}]);
    for (steps, failed) in [(says_ok, json!(["memory"])), (says_failed, Value::Null)] {
        let lab = Lab::new("one-boot-per-arm", json!({"checks": checks(), "aggregate": true, "steps": steps}));
        assert_eq!(lab.run(HOLD).0, 2);
        assert_eq!(failure(&lab.journal()), json!(["verify", "checks_contradict", failed]));
    }
    // Once the adapter itemizes, a verify without its checks fails.
    let lab = conformance(json!([{"verb": "verify", "n": 2, "reply": {"checks": null}}]));
    assert_eq!(lab.run(HOLD).0, 2);
    assert_eq!(failure(&lab.journal())[1], "checks_missing");
}

#[test]
fn a_failed_check_after_the_restore_is_outstanding_until_it_passes() {
    let lab = conformance(json!([{"verb": "verify", "n": 4, "fail_checks": ["power"]}]));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 5, "{o}{e}");
    let j = lab.journal();
    let out = first(&j, "attempt_outstanding");
    let got = json!([out["reason"], out["verify_failure"], out["checks"]]);
    assert_eq!(got, json!(["restore_check_failed", "check_failed", ["power"]]));
    assert!(all(&j, "failure").is_empty() && all(&j, "attempt_closed").is_empty(), "{j:#?}");
    let (code, o, _) = lab.status();
    assert!(code == 5 && o.contains("outstanding(restore_check_failed)"), "{o}");
    // The check fixed by hand: the next reconcile's verify after the idempotent restore passes, then the run goes on.
    assert_eq!(lab.run(HOLD).0, 0);
    let j = lab.journal();
    let closed: Vec<&Value> = all(&j, "attempt_closed").iter().map(|r| &r["attempt"]).collect();
    assert_eq!(closed, [&json!(1), &json!(2)]);
}

/// A restore that has no effect and says `failed`.
fn noop_restore() -> Value {
    json!([{"verb": "restore", "n": 1, "noop": true}])
}

/// A run whose restore says `failed` (exit 5), then the host fixed by hand: the lease released, with `held` as given,
/// and the route target's id served with `digest` (the target's own when None).
fn fixed_by_hand(lab: Lab, held: bool, digest: Option<&str>) -> Lab {
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 5, "{o}{e}");
    let j = lab.journal();
    assert_eq!(first(&j, "attempt_outstanding")["reason"], "restore_failed");
    let target = &first(&j, "restore_finished")["reply"]["route_target"];
    let digest = digest.map_or(target["image_digest"].clone(), Value::from);
    let mut host = lab.host();
    assert_eq!(host["leases"][&lab.lease(1)]["state"], "held");
    host["leases"][&lab.lease(1)]["state"] = "released".into();
    host["leases"][&lab.lease(1)]["held"] = held.into();
    host["serving"] = json!({"kind": "route", "id": target["id"], "boot_id": "by-hand", "image_digest": digest});
    std::fs::write(lab.root.join("host.json"), host.to_string()).unwrap();
    lab
}

#[test]
fn a_failed_restore_recovers_once_the_route_is_fixed_by_hand() {
    let lab = fixed_by_hand(conformance(noop_restore()), true, None);
    // The restore still says `failed` (idempotent); the envelope shows the route, and the verify after it passes.
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 0, "{o}{e}");
    let j = lab.journal();
    let restores = all(&j, "restore_finished");
    assert_eq!(
        (&restores[0]["reply"]["status"], &restores[1]["reply"]["status"]),
        (&json!("failed"), &json!("failed"))
    );
    assert_eq!(first(&j, "attempt_outstanding")["reason"], "restore_failed", "the first failure stays");
    let closed = first(&j, "attempt_closed");
    let got = json!([closed["attempt"], closed["outcome"], closed["route_verified"], closed["holder_name"]]);
    assert_eq!(got, json!([1, "recovered", true, null]));
    let (after, at) = (restores[1]["seq"].as_u64(), closed["seq"].as_u64());
    assert!(all(&j, "verify_finished").iter().any(|v| v["seq"].as_u64() > after && v["seq"].as_u64() < at));
    // The run goes on: the next attempt restores as usual.
    assert_eq!(all(&j, "attempt_closed")[1]["outcome"], "restored");
}

#[test]
fn a_recovered_restore_with_a_failing_check_stays_outstanding_until_it_passes() {
    let lab = fixed_by_hand(conformance(noop_restore()), true, None);
    // Run 2 verifies at reconcile, restores, then verifies after the restore: that one fails `power`.
    let n = lab.started("verify") + 2;
    lab.script(|sc| {
        sc["steps"].as_array_mut().unwrap().push(json!({"verb": "verify", "n": n, "fail_checks": ["power"]}))
    });
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 5, "{o}{e}");
    let j = lab.journal();
    let out = all(&j, "attempt_outstanding")[1];
    let got = json!([out["reason"], out["verify_failure"], out["checks"]]);
    assert_eq!(got, json!(["restore_check_failed", "check_failed", ["power"]]));
    assert!(all(&j, "attempt_closed").is_empty(), "{j:#?}");
    // The check fixed by hand: the next reconcile clears it.
    assert_eq!(lab.run(HOLD).0, 0);
    assert_eq!(first(&lab.journal(), "attempt_closed")["outcome"], "recovered");
}

#[test]
fn a_failed_restore_never_recovers_on_another_digest_or_a_lease_that_did_not_hold() {
    let other = format!("sha256:{}", "b".repeat(64));
    for lab in [
        fixed_by_hand(conformance(noop_restore()), true, Some(&other)),
        fixed_by_hand(conformance(noop_restore()), false, None),
    ] {
        let (code, o, e) = lab.run(HOLD);
        assert_eq!(code, 5, "{o}{e}");
        let j = lab.journal();
        assert!(all(&j, "attempt_closed").is_empty(), "{j:#?}");
        assert_eq!(all(&j, "attempt_outstanding")[1]["reason"], "restore_failed");
        assert_eq!(lab.started("boot"), 2, "no boot while it is outstanding");
    }
}

#[test]
fn a_failed_restore_never_recovers_without_itemized_checks() {
    // No verify after the restore can judge it: the adapter's `failed` stands.
    let lab = fixed_by_hand(Lab::new("one-boot-per-arm", json!({"steps": noop_restore()})), true, None);
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 5, "{o}{e}");
    let j = lab.journal();
    assert!(all(&j, "attempt_closed").is_empty(), "{j:#?}");
    assert_eq!(all(&j, "attempt_outstanding")[1]["reason"], "restore_failed");
}

#[test]
fn a_first_restore_that_says_failed_is_outstanding_even_beside_the_route() {
    // The restore takes effect (the lease released, the route target serving) but its reply says `failed`.
    let lab = conformance(json!([{"verb": "restore", "n": 1, "reply": {"status": "failed"}}]));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 5, "{o}{e}");
    let j = lab.journal();
    let reply = &first(&j, "restore_finished")["reply"];
    let shown = json!([reply["status"], reply["state"], reply["held"], reply["serving"]["kind"]]);
    assert_eq!(shown, json!(["failed", "released", true, "route"]));
    assert!(all(&j, "attempt_closed").is_empty(), "{j:#?}");
    assert_eq!(first(&j, "attempt_outstanding")["reason"], "restore_failed");
}

#[test]
fn a_failed_restore_check_stays_outstanding_while_a_reconcile_verify_cannot_be_read() {
    // Same boot, one pair: verify 6 judges the restore and fails a route check, which fails at every later verify;
    // run 2's reconcile verify (7) exits 1 besides.
    let fails = |n: u64, exit: i32| json!({"verb": "verify", "n": n, "fail_checks": ["power"], "exit": exit});
    let steps = json!([fails(6, 0), fails(7, 1), fails(8, 0)]);
    let lab = Lab::measuring("same-boot", json!({"same_boot": true, "checks": checks(), "steps": steps}), engine(2.0));
    assert_eq!(lab.run(HOLD).0, 5);
    let (code, o, e) = lab.run(HOLD);
    assert!(code == 5 && e.contains("power (power detail)"), "{o}{e}");
    let j = lab.journal();
    assert!(all(&j, "attempt_closed").is_empty(), "{j:#?}");
    // The journal says the attempt itemized: its restore is judged again, by a verify after it.
    let (restored, out) = (all(&j, "restore_finished")[1]["seq"].clone(), all(&j, "attempt_outstanding")[1].clone());
    assert!(out["seq"].as_u64() > restored.as_u64() && out["checks"] == json!(["power"]), "{out}");
    assert_eq!(lab.started("verify"), 8);
}

#[test]
fn a_failed_restore_check_never_clears_while_another_holder_has_the_host() {
    // Run 1: the lease expires as the restore arrives (call 8), the route back; the verify after it fails `power`.
    let steps = json!([{"verb": "verify", "n": 4, "fail_checks": ["power"]}]);
    let lab = Lab::new("one-boot-per-arm", json!({"checks": checks(), "expire_on_call": 8, "steps": steps}));
    assert_eq!(lab.run(HOLD).0, 5);
    // Run 2: another holder serves its arm, so every route check reads null.
    let other = json!({"kind": "arm", "id": "next", "boot_id": "next-boot", "image_digest": format!("sha256:{}", "a".repeat(64))});
    let nulls = json!(["route-up", "power", "clocks", "flags", "memory"].map(|i| json!({"id": i, "ok": null})));
    let verify = |n: u64| json!({"verb": "verify", "n": n, "reply": {"serving": other, "checks": nulls}});
    let held = json!({"holder": "other", "holder_name": "next-holder", "serving": other});
    lab.script(|sc| {
        sc["expire_on_call"] = Value::Null;
        sc["steps"] = json!([verify(5), {"verb": "restore", "n": 2, "reply": held}, verify(6)]);
    });
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 5, "{o}{e}");
    let j = lab.journal();
    assert!(all(&j, "attempt_closed").is_empty(), "{j:#?}");
    let out = all(&j, "attempt_outstanding").last().unwrap()["verify_failure"].clone();
    assert_eq!(out, "route_not_shown");
    // Run 3: the route is back and `power` passes; the cleanup clears.
    lab.script(|sc| sc["steps"] = json!([]));
    assert_eq!(lab.run(HOLD).0, 0);
    assert_eq!(first(&lab.journal(), "attempt_closed")["attempt"], 1);
}

#[test]
fn a_lost_lease_beside_a_failing_check_is_lease_lost_and_names_it() {
    // The lease expires as the verify after the base boot (call 5) arrives: the route is back, a check of it fails.
    let steps = json!([{"verb": "verify", "n": 2, "fail_checks": ["power"]}]);
    let lab = Lab::new("one-boot-per-arm", json!({"checks": checks(), "expire_on_call": 5, "steps": steps}));
    let (code, o, e) = lab.run(HOLD);
    assert!(code == 4 && e.contains("power (power detail)"), "{o}{e}");
    assert_eq!(failure(&lab.journal()), json!(["verify", "lease_lost", ["power"]]));
}

#[test]
fn a_lost_lease_comes_first_at_reconcile_and_at_a_continued_attempt() {
    // Killed after the last block; in run 2 the lease expires as the reconcile verify (6th) or the continued attempt's
    // pre-run verify (7th) arrives, and `power` fails there with the route back.
    let lost =
        [(6, 3, json!(["reconcile", "runner_lost", ["power"]])), (7, 4, json!(["verify", "lease_lost", ["power"]]))];
    for (n, exit, want) in lost {
        let lab = killed_after_the_last_block();
        let calls = lab.calls().iter().filter(|e| e["phase"] == "start").count() as u64;
        let steps = json!([{"verb": "verify", "n": n, "fail_checks": ["power"]}]);
        lab.script(|sc| (sc["checks"], sc["expire_on_call"], sc["steps"]) = (checks(), (calls + n - 5).into(), steps));
        let (code, o, e) = lab.run(HOLD);
        assert!(code == exit && e.contains("power (power detail)") && !o.contains("power"), "{o}{e}");
        assert_eq!(failure(&lab.journal()), want);
    }
}

#[test]
fn a_failing_check_in_a_qualify_attempt_refuses_as_in_a_measuring_one() {
    let lab = deciding_per_arm(json!({"checks": checks()}), 1000.0);
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 0, "{o}{e}");
    // The qualify attempt's pre-run verify, then the one after the candidate's boot, which fails an arm check.
    let n = lab.started("verify") + 2;
    let lab = lab.qualify();
    lab.script(|sc| sc["steps"] = json!([{"verb": "verify", "n": n, "fail_checks": ["clocks"]}]));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 2, "{o}{e}");
    let j = lab.journal();
    let f = j.iter().find(|r| r["kind"] == "failure" && r["attempt"] == 2).unwrap();
    assert_eq!(json!([f["failure"], f["checks"]]), json!(["check_failed", ["clocks"]]));
    assert_eq!(lab.report().0["qualification"]["reason"], "check_failed");
}

#[test]
fn a_verify_that_leaves_out_a_check_never_passes() {
    // The verify after the restore lists two of the five ids, the failing one left out; then none at all.
    let two = json!([{"id": "route-up", "ok": true}, {"id": "clocks", "ok": null}]);
    for listed in [two, json!([])] {
        let lab =
            conformance(json!([{"verb": "verify", "n": 4, "fail_checks": ["power"], "reply": {"checks": listed}}]));
        assert_eq!(lab.run(HOLD).0, 5);
        let out = first(&lab.journal(), "attempt_outstanding").clone();
        assert_eq!(out["verify_failure"], "checks_missing");
        assert!(out["checks"].as_array().unwrap().contains(&json!("power")), "{out}");
    }
}

#[test]
fn a_new_attempt_that_never_itemizes_is_held_to_the_runs_checks() {
    // Attempt 1 itemizes and is killed during the verify after the base boot; run 2 reconciles it (verifies 3 and 4),
    // then attempt 2's pre-run verify (5) sends no checks, or none at all, while `power` fails on the host.
    for listed in [Value::Null, json!([])] {
        let lab = conformance(json!([{"verb": "verify", "n": 2, "delay_s": 0.5}]));
        kill_during_verify(&lab, 2);
        let steps = json!([{"verb": "verify", "n": 5, "fail_checks": ["power"], "reply": {"checks": listed}}]);
        lab.script(|sc| sc["steps"] = steps);
        let (code, o, e) = lab.run(HOLD);
        assert_eq!((code, lab.started("boot")), (2, 1), "refused before attempt 2's lease: {o}{e}");
        let j = lab.journal();
        let f = j.iter().find(|r| r["kind"] == "failure" && r["attempt"] == 2).unwrap();
        let ids = json!(["route-up", "power", "clocks", "flags", "memory"]);
        assert_eq!(json!([f["phase"], f["failure"], f["checks"]]), json!(["verify", "checks_missing", ids]));
    }
}

#[test]
fn a_failing_check_at_a_reconcile_that_cannot_continue_is_named() {
    // A conformance run killed during the verify after the base boot; run 2's reconcile verify fails an arm check.
    let steps =
        json!([{"verb": "verify", "n": 2, "delay_s": 0.5}, {"verb": "verify", "n": 3, "fail_checks": ["clocks"]}]);
    let lab = conformance(steps);
    kill_during_verify(&lab, 2);
    let (code, o, e) = lab.run(HOLD);
    assert!(code == 0 && e.contains("clocks (clocks detail)") && !o.contains("clocks"), "{o}{e}");
    assert_eq!(failure(&lab.journal()), json!(["reconcile", "runner_lost", ["clocks"]]));
}

#[test]
fn check_ids_and_details_reach_stderr_escaped_and_capped() {
    let item = json!({"id": "\u{1b}[2J", "ok": false, "detail": format!("\u{1b}[31m{}", "x".repeat(500))});
    let lab = Lab::new("one-boot-per-arm", json!({"steps": [{"verb": "verify", "n": 1, "reply": {"checks": [item]}}]}));
    let (code, o, e) = lab.run(HOLD);
    assert!(code == 2 && !e.contains('\u{1b}') && e.contains(r"\u{1b}[2J (\u{1b}[31mxxx"), "{o}{e}");
    assert!(e.contains(&"x".repeat(195)) && !e.contains(&"x".repeat(196)), "the detail cut at 200 characters: {e}");
}

#[test]
fn a_failing_check_at_reconcile_ends_the_attempt_it_would_continue() {
    let lab = killed_after_the_last_block();
    // The candidate still serves on its boot, but its reconcile verify (the 6th) fails an arm check.
    let steps = json!([{"verb": "verify", "n": 6, "fail_checks": ["clocks"]}]);
    lab.script(|sc| (sc["checks"], sc["steps"]) = (checks(), steps));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 3, "{o}{e}");
    let j = lab.journal();
    assert!(all(&j, "attempt_continued").is_empty(), "{j:#?}");
    assert_eq!(failure(&j), json!(["reconcile", "check_failed", ["clocks"]]));
    assert_eq!((lab.started("verify"), &first(&j, "attempt_closed")["outcome"]), (7, &json!("restored")));
}

#[test]
fn a_restore_failing_after_a_measurement_failure_keeps_both() {
    // Unmeasured twice (verifies 1 to 3), then the verify after the restore (4) fails a route check.
    let steps = json!([{"verb": "verify", "n": 4, "fail_checks": ["route-up"]}]);
    let load = Load { fail_first: 1 << 20, ..engine(2.0) };
    let lab = Lab::measuring("same-boot", json!({"same_boot": true, "checks": checks(), "steps": steps}), load);
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 5, "{o}{e}");
    let j = lab.journal();
    assert_eq!((all(&j, "failure").len(), &first(&j, "failure")["failure"]), (1, &json!("unmeasured")));
    let out = first(&j, "attempt_outstanding");
    assert_eq!(json!([out["reason"], out["checks"]]), json!(["restore_check_failed", ["route-up"]]));
    assert!(
        seq(&j, "failure") < seq(&j, "restore_started") && seq(&j, "restore_started") < out["seq"].as_u64().unwrap()
    );
    let a = &lab.report().0["attempts"][0];
    assert_eq!(
        json!([a["failure"]["kind"], a["outstanding"]["reason"]]),
        json!(["unmeasured", "restore_check_failed"])
    );
}

#[test]
fn an_unsupported_forced_value_is_refused_at_the_dry_run() {
    let refused = json!({"param": "max_num_seqs", "value": 4, "supported": [1, 2, 3, 5]});
    let forced = json!({"verb": "dry_run", "n": 1, "reply": {"forced": {"max_num_seqs": 2}}});
    let steps = json!([forced, {"verb": "dry_run", "n": 2, "reply": {"refused": refused}}]);
    let lab = Lab::new("one-boot-per-arm", json!({"steps": steps}));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 2, "{o}{e}");
    assert!(o.contains("dry run base: 1 forced value(s)") && !o.contains("max_num_seqs"), "{o}");
    assert!(e.contains("max_num_seqs 4, outside the engine's supported [1,2,3,5]"), "{e}");
    let j = lab.journal();
    assert_eq!(failure(&j), json!(["dry_run", "forced_unsupported", null]));
    // Before the lease: no boot, nothing to restore, no request.
    assert_eq!((lab.started("boot"), &first(&j, "attempt_closed")["outcome"]), (0, &json!("not_held")));
    assert_eq!(lab.requests(), 0);
    // A refusal whose value its own list holds is no refusal: the reply is invalid, still before the lease.
    let bad = json!({"param": "max_num_seqs", "value": 2, "supported": [1, 2]});
    let lab = Lab::new("one-boot-per-arm", json!({"steps": [{"verb": "dry_run", "n": 1, "reply": {"refused": bad}}]}));
    assert_eq!((lab.run(HOLD).0, lab.started("boot")), (4, 0));
    assert_eq!(failure(&lab.journal())[1], "adapter_unknown");
}

#[test]
fn effective_unknown_at_boot_and_wrong_after_the_first_block_sets_it_aside() {
    // One boot per arm: the base forces 8; its boot cannot tell yet, the verify after it reads 8.0, the verify
    // after its first block reads 4.
    let effective = |v: Value| json!({"effective": {"max_num_seqs": v}});
    let forced = json!({"verb": "dry_run", "n": 1, "reply": {"forced": {"max_num_seqs": 8}}});
    let (boot, verify) = (
        |v| json!({"verb": "boot", "n": 1, "reply": effective(v)}),
        |n, v| json!({"verb": "verify", "n": n, "reply": effective(v)}),
    );
    let steps = json!([forced.clone(), boot(Value::Null), verify(2, json!(8.0)), verify(3, json!(4))]);
    let lab = Lab::measuring("one-boot-per-arm", json!({"steps": steps}), engine(2.0));
    let (code, o, e) = lab.run(HOLD);
    assert_eq!(code, 2, "{o}{e}");
    let j = lab.journal();
    assert_eq!(failure(&j), json!(["verify", "forced_not_effective", null]));
    assert!(e.contains("base forces max_num_seqs 8, the engine reports 4"), "{e}");
    let aside = first(&j, "block_set_aside");
    assert_eq!((started_blocks(&j), &aside["reason"]), (vec!["base-b0".to_string()], &json!("verify_failed")));
    assert_eq!((lab.files("blocks").len(), lab.started("boot")), (0, 1));
    // A known value that differs at the boot itself refuses before any request.
    let lab = Lab::new("one-boot-per-arm", json!({"steps": [forced, boot(json!(4))]}));
    assert_eq!((lab.run(HOLD).0, lab.requests()), (2, 0));
    assert_eq!(failure(&lab.journal())[0], "boot");
}

#[test]
fn a_forced_value_never_read_back_is_unconfirmed_not_a_blocker() {
    // Same boot, one pair: both arms force a value; only the verify after the candidate's block reads it back.
    let forced = |n: u64| json!({"verb": "dry_run", "n": n, "reply": {"forced": {"max_num_seqs": 8}}});
    let read = json!({"verb": "verify", "n": 5, "reply": {"effective": {"max_num_seqs": 8}}});
    let scenario = json!({"same_boot": true, "steps": [forced(1), forced(2), read]});
    let lab = Lab::measuring("same-boot", scenario, engine(2.0));
    let (code, o, e) = lab.run(HOLD);
    assert!(code == 3 && o.contains("base: 1 forced value(s) unconfirmed") && !o.contains("max_num_seqs"), "{o}{e}");
    let j = lab.journal();
    let open: Vec<Value> = all(&j, "forced_unconfirmed").iter().map(|r| json!([r["arm"], r["params"]])).collect();
    assert_eq!(open, [json!(["base", ["max_num_seqs"]])]);
    let (r, md) = lab.report();
    assert_eq!(
        (&r["baseline"]["forced_unconfirmed"], &r["candidate"]["forced_unconfirmed"]),
        (&json!(1), &Value::Null)
    );
    assert!(md.contains("\nforced values unconfirmed: baseline 1\n") && !md.contains("max_num_seqs"), "{md}");
}

#[test]
fn a_continued_attempt_counts_only_forced_values_no_reading_confirmed() {
    // One boot per arm, two pairs, both arms forcing 8, which only the base's boot reads back. The runner is killed
    // during the verify after base-b0 (the 3rd), and run 2 continues the attempt.
    let forced = |n: u64| json!({"verb": "dry_run", "n": n, "reply": {"forced": {"max_num_seqs": 8}}});
    let boot = json!({"verb": "boot", "n": 1, "reply": {"effective": {"max_num_seqs": 8}}});
    let steps = json!([forced(1), forced(2), boot, {"verb": "verify", "n": 3, "delay_s": 0.5}]);
    let lab = Lab::measuring("one-boot-per-arm", json!({"steps": steps}), engine(2.0)).pairs("2");
    kill_during_verify(&lab, 3);
    lab.script(|sc| sc["steps"] = json!([forced(3), forced(4)]));
    let (code, o, e) = lab.run(HOLD);
    let j = lab.journal();
    assert!(code == 3 && !all(&j, "attempt_continued").is_empty(), "{o}{e}");
    let open: Vec<&Value> = all(&j, "forced_unconfirmed").iter().map(|r| &r["arm"]).collect();
    assert_eq!(open, [&json!("candidate")]);
    let r = lab.report().0;
    assert_eq!(
        (&r["baseline"]["forced_unconfirmed"], &r["candidate"]["forced_unconfirmed"]),
        (&Value::Null, &json!(1))
    );
}

#[test]
fn interrupt_during_the_verify_after_the_restore_still_judges_it() {
    let lab = conformance(json!([{"verb": "verify", "n": 4, "delay_s": 0.5}]));
    let child = lab.command(HOLD).spawn().unwrap();
    lab.wait_log(|e| e["phase"] == "start" && e["verb"] == "verify" && e["n"] == 4);
    signal(&child, libc::SIGINT);
    let (code, o, e) = out(child.wait_with_output().unwrap());
    assert_eq!(code, 0, "nothing left to stop: {o}{e}");
    let j = lab.journal();
    let (ignored, verified) = (first(&j, "signal_ignored"), all(&j, "verify_finished").last().unwrap()["call"].clone());
    assert_eq!((&ignored["signal"], &ignored["call"]), (&json!("SIGINT"), &verified));
    assert_eq!(first(&j, "attempt_closed")["outcome"], "restored");
}

#[test]
fn a_relative_adapter_resolves_against_the_cwd() {
    // Each call runs from RUN/adapter/ (or --out): the path named from the cwd still finds the adapter.
    let mut lab = conformance(json!([]));
    std::os::unix::fs::symlink(env!("CARGO_BIN_EXE_sonde-fake-adapter"), lab.root.join("adapter")).unwrap();
    lab.adapter = "./adapter".into();
    let (code, o, e) = out(lab.command(HOLD).current_dir(&lab.root).output().unwrap());
    assert_eq!(code, 0, "{o}{e}");
    assert_eq!(first(&lab.journal(), "attempt_closed")["outcome"], "restored");
    let (code, o, e) = out(lab.adapter_test().current_dir(&lab.root).output().unwrap());
    assert_eq!(code, 0, "{o}{e}");
    // One that does not exist is refused as the arguments are read, naming its flag: no run directory.
    lab.adapter = "./missing".into();
    let run = lab.root.join("run-2");
    let (code, o, e) = out(lab.command_in(&run, HOLD).current_dir(&lab.root).output().unwrap());
    assert!(code == 2 && e.contains("--adapter") && !run.exists(), "{o}{e}");
}

/// `adapter-test` against the fake: its exit, stdout and stderr.
fn adapter_test(scenario: Value) -> (Lab, i32, String, String) {
    let lab = Lab::new("one-boot-per-arm", scenario);
    let (code, o, e) = out(lab.adapter_test().output().unwrap());
    (lab, code, o, e)
}

#[test]
fn adapter_test_injects_each_check_and_touches_nothing() {
    let (lab, code, o, e) = adapter_test(json!({"checks": checks(), "sentinel": SENTINEL}));
    assert_eq!(code, 0, "{o}{e}");
    assert!(o.contains("pass, 5 checks, 3 not applicable") && o.contains("adapter-test: 5/5 checks pass"), "{o}");
    assert!(!o.contains("route-up") && !o.contains(SENTINEL), "stdout keeps numbers and enums: {o}");
    assert!(e.contains("check 1 route-up: fails alone when injected"), "{e}");
    // Verify only: no boot, dry run or restore, the lease never held, the route untouched, no request.
    let verbs: BTreeSet<String> = lab.calls().iter().map(|c| c["verb"].as_str().unwrap().to_string()).collect();
    assert_eq!(verbs, BTreeSet::from(["verify".to_string()]));
    let host = lab.host();
    assert!(host["leases"].as_object().unwrap().values().all(|l| l["held"] != true), "{host}");
    assert_eq!((&host["serving"]["kind"], lab.requests()), (&json!("route"), 0));
    let sent = std::fs::read_to_string(lab.root.join("adapter-test/3-verify.in.json")).unwrap();
    assert!(sent.contains(r#""inject":"clocks""#), "{sent}");
}

#[test]
fn adapter_test_fails_masked_zero_failing_and_contradicting_checks() {
    // A masked aggregate fails every row but the last.
    let (_, code, o, e) = adapter_test(json!({"checks": {"route": ["a", "b", "c"]}, "mask": true}));
    assert_eq!(code, 1, "{o}{e}");
    for row in ["check 1/3: fail not_failed", "check 2/3: fail not_failed", "check 3/3: pass", "1/3 checks pass"] {
        assert!(o.contains(row), "{row}: {o}");
    }
    for scenario in [json!({}), json!({"checks": {}})] {
        let (_, code, o, e) = adapter_test(scenario);
        assert!(code == 1 && o.contains("clean verify: fail no_checks"), "{o}{e}");
    }
    // One failing check among passing ones in the clean call.
    let failing = json!({"checks": checks(), "steps": [{"verb": "verify", "n": 1, "fail_checks": ["power"]}]});
    let (_, code, o, e) = adapter_test(failing);
    assert!(code == 1 && o.contains("clean verify: fail check_failed") && e.contains("power (power detail)"), "{o}{e}");
    // An injected reply that says ok overall, and one that fails a second check too.
    let says_ok = json!({"verb": "verify", "n": 2, "reply": {"ok": true}});
    let steps = json!([says_ok, {"verb": "verify", "n": 3, "fail_checks": ["flags"]}]);
    let (_, code, o, e) = adapter_test(json!({"checks": checks(), "aggregate": true, "steps": steps}));
    assert_eq!(code, 1, "{o}{e}");
    for row in ["check 1/5: fail contradiction", "check 2/5: fail others_changed", "3/5 checks pass"] {
        assert!(o.contains(row), "{row}: {o}");
    }
}

#[test]
fn adapter_test_interrupted_kills_the_adapter_and_exits_4() {
    let lab =
        Lab::new("one-boot-per-arm", json!({"checks": checks(), "steps": [{"verb": "verify", "n": 2, "hang": true}]}));
    let child = lab.adapter_test().spawn().unwrap();
    lab.wait_log(|e| e["phase"] == "hang");
    signal(&child, libc::SIGINT);
    let (code, o, e) = out(child.wait_with_output().unwrap());
    assert_eq!(code, 4, "{o}{e}");
    let hung = lab.calls().into_iter().find(|e| e["phase"] == "hang").unwrap();
    let t = Instant::now();
    while [&hung["pid"], &hung["child"]].iter().any(|p| alive(p.as_i64().unwrap())) {
        assert!(t.elapsed() < Duration::from_secs(10), "the adapter's group outlived the interrupt: {hung}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn keep_down_skips_restore_on_clean_success_and_always_restores_on_failure_or_signal() {
    // 1. Clean conformance success with --keep-down: skips restore, records kept_down in journal & status.
    let lab = conformance(json!([]));
    let mut cmd = lab.command(HOLD);
    cmd.arg("--keep-down");
    let (code, o, e) = out(cmd.output().unwrap());
    assert_eq!(code, 0, "{o}{e}");
    assert_eq!(lab.started("restore"), 0, "clean --keep-down must skip restore");
    let j = lab.journal();
    let closed = first(&j, "attempt_closed");
    assert_eq!((&closed["outcome"], &closed["kept_down"]), (&json!("kept_down"), &json!(true)));
    let finished = first(&j, "run_finished");
    assert_eq!(finished["kept_down"], json!(true));
    let (scode, so, se) = lab.status();
    assert_eq!(scode, 0, "{so}{se}");
    assert!(so.contains("closed(kept_down)") && so.contains("kept_down: true"), "{so}");

    // 2. Clean measuring PASS with --keep-down: skips restore and records kept_down in report.json.
    let lab = deciding(json!({"same_boot": true}), &[]);
    let mut cmd = lab.command(HOLD);
    cmd.arg("--keep-down");
    let (code, o, e) = out(cmd.output().unwrap());
    assert_eq!(code, 0, "{o}{e}");
    assert_eq!(lab.started("restore"), 0, "clean passing run with --keep-down must skip restore");
    let r = lab.report().0;
    assert_eq!((&r["status"]["restoration"], &r["status"]["kept_down"]), (&json!("kept_down"), &json!(true)));

    // 3. Failure with --keep-down: ALWAYS restores daily as before.
    let lab = conformance(json!([{"verb": "verify", "n": 2, "fail_checks": ["power"]}]));
    let mut cmd = lab.command(HOLD);
    cmd.arg("--keep-down");
    let (code, o, e) = out(cmd.output().unwrap());
    assert_ne!(code, 0, "{o}{e}");
    assert_eq!(lab.started("restore"), 1, "failing run with --keep-down must still restore");
    assert_eq!(first(&lab.journal(), "attempt_closed")["outcome"], "restored");

    // 4. Signal (SIGINT) with --keep-down: ALWAYS restores daily as before.
    let lab = conformance(json!([{"verb": "verify", "n": 2, "delay_s": 0.5}]));
    let mut cmd = lab.command(HOLD);
    cmd.arg("--keep-down");
    let child = cmd.spawn().unwrap();
    lab.wait_log(|e| e["phase"] == "start" && e["verb"] == "verify" && e["n"] == 2);
    signal(&child, libc::SIGINT);
    let (code, o, e) = out(child.wait_with_output().unwrap());
    assert_eq!(code, 4, "{o}{e}");
    assert_eq!(lab.started("restore"), 1, "interrupted run with --keep-down must still restore");
    assert_eq!(first(&lab.journal(), "attempt_closed")["outcome"], "restored");
}

#[test]
fn slot_run_handles_keep_down_command_failure_and_hardware_checks() {
    let run_slot = |lab: &Lab, extra: &[&str], json_out: &std::path::Path, cmd: &[&str]| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_sonde-llm"));
        c.env("SONDE_LLM_CLIFF_TIME_SCALE", "0.1");
        c.args([
            "run",
            "--adapter",
            lab.adapter.to_str().unwrap(),
            "--hold",
            "600",
            "--json-out",
            json_out.to_str().unwrap(),
        ])
        .args(extra)
        .arg("--")
        .args(cmd)
        .env("SONDE_FAKE_SCENARIO", lab.root.join("scenario.json"))
        .env("SONDE_FAKE_STATE", lab.root.join("host.json"));
        out(c.output().unwrap())
    };

    // 1. Clean success with --keep-down: streams stdout, skips restore, records kept_down: true.
    let lab = Lab::new("one-boot-per-arm", json!({"checks": checks()}));
    let j1 = lab.root.join("slot1.json");
    let (code, o, e) = run_slot(&lab, &["--keep-down"], &j1, &["sh", "-c", "echo slot-ran-ok"]);
    assert_eq!(code, 0, "{o}{e}");
    assert!(o.contains("slot-ran-ok") && o.contains("kept_down"), "{o}");
    assert_eq!(lab.started("restore"), 0, "clean --keep-down must skip restore");
    let r1: Value = serde_json::from_str(&std::fs::read_to_string(&j1).unwrap()).unwrap();
    assert_eq!(
        (
            &r1["schema"],
            &r1["exit_code"],
            &r1["pre_check_ok"],
            &r1["post_check_ok"],
            &r1["kept_down"],
            &r1["restoration"]
        ),
        (&json!("sonde-llm/run/v1"), &json!(0), &json!(true), &json!(true), &json!(true), &json!("kept_down"))
    );

    // 2. Non-zero command exit with --keep-down: ALWAYS restores daily and propagates exit code.
    let lab = Lab::new("one-boot-per-arm", json!({"checks": checks()}));
    let j2 = lab.root.join("slot2.json");
    let (code, o, e) = run_slot(&lab, &["--keep-down"], &j2, &["sh", "-c", "exit 42"]);
    assert_eq!(code, 42, "{o}{e}");
    assert_eq!(lab.started("restore"), 1, "failed command must always restore");
    let r2: Value = serde_json::from_str(&std::fs::read_to_string(&j2).unwrap()).unwrap();
    assert_eq!(
        (&r2["exit_code"], &r2["kept_down"], &r2["restoration"]),
        (&json!(42), &json!(false), &json!("restored"))
    );

    // 3. Hardware pre-check failure: refuses (exit 2) before acquiring slot or running command.
    let lab = Lab::new(
        "one-boot-per-arm",
        json!({"checks": checks(), "steps": [{"verb": "verify", "n": 1, "fail_checks": ["power"]}]}),
    );
    let j3 = lab.root.join("slot3.json");
    let (code, o, e) = run_slot(&lab, &["--keep-down"], &j3, &["sh", "-c", "echo should-not-run"]);
    assert_eq!(code, 2, "{o}{e}");
    assert!(!o.contains("should-not-run"), "{o}");
    assert_eq!(lab.started("boot"), 0, "pre-check failure must not acquire slot");
    let r3: Value = serde_json::from_str(&std::fs::read_to_string(&j3).unwrap()).unwrap();
    assert_eq!((&r3["pre_check_ok"], &r3["failed_checks"]), (&json!(false), &json!(["power"])));

    // 4. Hardware post-check failure with --keep-down: exit 2 and ALWAYS restores daily.
    let lab = Lab::new(
        "one-boot-per-arm",
        json!({"checks": checks(), "steps": [{"verb": "verify", "n": 3, "fail_checks": ["clocks"]}]}),
    );
    let j4 = lab.root.join("slot4.json");
    let (code, o, e) = run_slot(&lab, &["--keep-down"], &j4, &["sh", "-c", "echo ran-before-post-check"]);
    assert_eq!(code, 2, "{o}{e}");
    assert!(o.contains("ran-before-post-check"), "{o}");
    assert_eq!(lab.started("restore"), 1, "post-check failure must always restore");
    let r4: Value = serde_json::from_str(&std::fs::read_to_string(&j4).unwrap()).unwrap();
    assert_eq!(
        (&r4["post_check_ok"], &r4["kept_down"], &r4["restoration"], &r4["failed_checks"]),
        (&json!(false), &json!(false), &json!("restored"), &json!(["clocks"]))
    );
}

#[test]
fn slot_run_pre_and_post_commands_restore_on_failure_and_surface_stderr_tail() {
    let run_slot = |lab: &Lab, extra: &[&str], json_out: &std::path::Path, cmd: &[&str]| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_sonde-llm"));
        c.env("SONDE_LLM_CLIFF_TIME_SCALE", "0.1");
        c.args([
            "run",
            "--adapter",
            lab.adapter.to_str().unwrap(),
            "--hold",
            "600",
            "--json-out",
            json_out.to_str().unwrap(),
        ])
        .args(extra)
        .arg("--")
        .args(cmd)
        .env("SONDE_FAKE_SCENARIO", lab.root.join("scenario.json"))
        .env("SONDE_FAKE_STATE", lab.root.join("host.json"));
        out(c.output().unwrap())
    };
    let q = |p: &std::path::Path| format!("'{}'", p.display());

    // 1. Pre writes a marker, the command sees it, post appends, and a clean run can stay down.
    let lab = Lab::new("one-boot-per-arm", json!({"checks": checks()}));
    let marker = lab.root.join("hook-marker.txt");
    let pre = format!("echo pre-ok > {}", q(&marker));
    let post = format!("echo post-ok >> {}", q(&marker));
    let grep = format!("grep -q pre-ok {}", q(&marker));
    let j1 = lab.root.join("slot-hooks.json");
    let (code, o, e) =
        run_slot(&lab, &["--keep-down", "--pre-cmd", &pre, "--post-cmd", &post], &j1, &["sh", "-c", &grep]);
    assert_eq!(code, 0, "{o}{e}");
    assert_eq!(std::fs::read_to_string(&marker).unwrap(), "pre-ok\npost-ok\n");
    assert_eq!(lab.started("restore"), 0, "clean hooks with --keep-down must skip restore");
    let r1: Value = serde_json::from_str(&std::fs::read_to_string(&j1).unwrap()).unwrap();
    assert_eq!(
        (&r1["pre_exit"], &r1["cmd_exit"], &r1["post_exit"], &r1["restored"], &r1["kept_down"]),
        (&json!(0), &json!(0), &json!(0), &json!(false), &json!(true))
    );
    assert!(r1["duration_s"].as_f64().is_some_and(|s| s >= 0.0), "{r1}");

    // 2. A failing pre-cmd aborts before the main command and still restores.
    let lab = Lab::new("one-boot-per-arm", json!({"checks": checks()}));
    let j2 = lab.root.join("slot-pre-fail.json");
    let (code, o, e) = run_slot(
        &lab,
        &["--keep-down", "--pre-cmd", "echo pre-boom-sentinel >&2; exit 7"],
        &j2,
        &["sh", "-c", "echo should-not-run"],
    );
    assert_eq!(code, 7, "{o}{e}");
    assert!(!o.contains("should-not-run"), "{o}");
    assert!(e.contains("pre-boom-sentinel") && e.contains("stderr tail"), "{e}");
    assert_eq!(lab.started("restore"), 1, "a failed pre-cmd must restore");
    let r2: Value = serde_json::from_str(&std::fs::read_to_string(&j2).unwrap()).unwrap();
    assert_eq!(
        (&r2["pre_exit"], &r2["cmd_exit"], &r2["post_exit"], &r2["restored"], &r2["exit_code"]),
        (&json!(7), &json!(null), &json!(null), &json!(true), &json!(null))
    );

    // 3. The main command failing still runs post-cmd, records both exits, and restores.
    let lab = Lab::new("one-boot-per-arm", json!({"checks": checks()}));
    let posted = lab.root.join("post-ran.txt");
    let post = format!("echo post-ran > {}", q(&posted));
    let j3 = lab.root.join("slot-cmd-fail.json");
    let (code, o, e) = run_slot(
        &lab,
        &["--keep-down", "--pre-cmd", ":", "--post-cmd", &post],
        &j3,
        &["sh", "-c", "echo cmd-fail-tail >&2; exit 3"],
    );
    assert_eq!(code, 3, "{o}{e}");
    assert_eq!(std::fs::read_to_string(&posted).unwrap(), "post-ran\n");
    assert!(e.contains("cmd-fail-tail") && e.contains("command stderr tail"), "{e}");
    assert_eq!(lab.started("restore"), 1);
    let r3: Value = serde_json::from_str(&std::fs::read_to_string(&j3).unwrap()).unwrap();
    assert_eq!(
        (&r3["pre_exit"], &r3["cmd_exit"], &r3["post_exit"], &r3["restored"], &r3["kept_down"]),
        (&json!(0), &json!(3), &json!(0), &json!(true), &json!(false))
    );

    // 4. A failing post-cmd after a successful command prevents --keep-down and surfaces its stderr tail.
    let lab = Lab::new("one-boot-per-arm", json!({"checks": checks()}));
    let j4 = lab.root.join("slot-post-fail.json");
    let (code, o, e) = run_slot(
        &lab,
        &["--keep-down", "--post-cmd", "echo post-boom >&2; exit 5"],
        &j4,
        &["sh", "-c", "echo main-ok"],
    );
    assert_eq!(code, 5, "{o}{e}");
    assert!(o.contains("main-ok"), "{o}");
    assert!(e.contains("post-boom") && e.contains("post-cmd stderr tail"), "{e}");
    assert_eq!(lab.started("restore"), 1, "a failed post-cmd must restore even with --keep-down");
    let r4: Value = serde_json::from_str(&std::fs::read_to_string(&j4).unwrap()).unwrap();
    assert_eq!(
        (&r4["cmd_exit"], &r4["post_exit"], &r4["restored"], &r4["kept_down"]),
        (&json!(0), &json!(5), &json!(true), &json!(false))
    );
}

#[test]
fn slot_run_embeds_result_file_and_flags_correctness_failure() {
    let run_with_result = |lab: &Lab, result_file: &std::path::Path, json_out: &std::path::Path, script: &str| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_sonde-llm"));
        c.env("SONDE_LLM_CLIFF_TIME_SCALE", "0.1");
        c.args([
            "run",
            "--adapter",
            lab.adapter.to_str().unwrap(),
            "--hold",
            "600",
            "--json-out",
            json_out.to_str().unwrap(),
            "--result-file",
            result_file.to_str().unwrap(),
            "--",
            "sh",
            "-c",
            script,
        ])
        .env("SONDE_FAKE_SCENARIO", lab.root.join("scenario.json"))
        .env("SONDE_FAKE_STATE", lab.root.join("host.json"));
        out(c.output().unwrap())
    };

    // 1. Valid result file with correctness=false embeds script_result and sets correctness_failed=true.
    let lab = Lab::new("one-boot-per-arm", json!({"checks": checks()}));
    let rf1 = lab.root.join("result1.json");
    let j1 = lab.root.join("slot-res1.json");
    let payload = serde_json::json!({
        "schema": "sonde-llm/script-result/v1",
        "candidate": "cand-a",
        "baseline": "base-a",
        "input_digest": "sha256:1234",
        "metrics": [
            {"name": "decode_tok_s", "value": 85.2, "unit": "tok/s", "direction": "higher", "n": 16, "correctness": false}
        ]
    });
    let cmd1 = format!("cat <<'EOF' > '{}'\n{}\nEOF", rf1.display(), serde_json::to_string(&payload).unwrap());
    let (code, o, e) = run_with_result(&lab, &rf1, &j1, &cmd1);
    assert_eq!(code, 0, "{o}{e}");
    assert!(e.contains("correctness=false") && e.contains("decode_tok_s"), "{e}");
    let r1: Value = serde_json::from_str(&std::fs::read_to_string(&j1).unwrap()).unwrap();
    assert_eq!(r1["correctness_failed"], json!(true));
    assert_eq!(r1["script_result"]["candidate"], json!("cand-a"));
    assert_eq!(r1["script_result"]["metrics"][0]["value"], json!(85.2));

    // 2. Invalid result file is refused (exit 2) and records an error.
    let lab = Lab::new("one-boot-per-arm", json!({"checks": checks()}));
    let rf2 = lab.root.join("result2.json");
    let j2 = lab.root.join("slot-res2.json");
    let cmd2 = format!("echo '{{bad' > '{}'", rf2.display());
    let (code, o, e) = run_with_result(&lab, &rf2, &j2, &cmd2);
    assert_eq!(code, 2, "{o}{e}");
    assert!(e.contains("invalid --result-file"), "{e}");
    let r2: Value = serde_json::from_str(&std::fs::read_to_string(&j2).unwrap()).unwrap();
    assert!(r2["error"].as_str().is_some_and(|s| s.contains("invalid --result-file")), "{r2}");
}
