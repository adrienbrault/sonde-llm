//! `boot-audit` on synthetic boot logs: phases, pool and flags of a vLLM and a TabbyAPI boot, regressions against a
//! warm-cache baseline, and the command's output and exit codes.

use std::path::{Path, PathBuf};
use std::process::Command;

use sonde_llm::bootaudit::{Audit, Thresholds, audit};
use sonde_llm::schema::Status;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/boot").join(name)
}

fn read(name: &str) -> String {
    std::fs::read_to_string(fixture(name)).unwrap()
}

fn flag<'a>(a: &'a Audit, id: &str) -> &'a sonde_llm::bootaudit::Flag {
    a.flags.iter().find(|f| f.id == id).unwrap_or_else(|| panic!("no {id} flag in {:?}", a.flags))
}

#[test]
fn a_vllm_boot_yields_its_phases_pool_and_flags() {
    let a = audit(&read("vllm-cold.log"));
    assert_eq!((a.engine.as_str(), a.version.as_deref(), a.ready, a.timestamps), ("vllm", Some("0.40.0"), true, true));
    let p = &a.phases;
    // The slowest worker's model loading, the engine's compilation figure, the autotune window from its two lines.
    assert_eq!(
        [p.weights_s, p.compile_s, p.warmup_s, p.autotune_s, p.cuda_graphs_s, p.engine_init_s, p.ready_s],
        [Some(8.05), Some(24.3), Some(5.1), Some(40.0), Some(7.0), Some(82.4), Some(105.0)]
    );
    assert_eq!((a.weights_gib, a.cuda_graphs_gib), (Some(8.1), Some(0.62)));
    assert_eq!(
        (a.kv.tokens, a.kv.pools, a.kv.memory_gib, a.kv.max_concurrency, a.kv.per_request_tokens, a.kv.max_seq_len),
        (Some(400_000), 1, Some(12.5), Some(3.05), Some(131_072), Some(131_072))
    );
    assert_eq!((a.compile.cache.as_str(), a.compile.graphs_compiled, a.compile.graphs_loaded), ("cold", 1, 0));
    let ids: Vec<&str> = a.flags.iter().map(|f| f.id.as_str()).collect();
    assert_eq!(ids, ["unknown-env", "oom", "kv-padding", "allreduce-fallback", "compile-cold"]);
    let env = flag(&a, "unknown-env");
    assert_eq!(
        (env.count, env.line, env.values.clone(), env.severity.as_str()),
        (2, Some(3), vec!["VLLM_EXAMPLE_FLAG".to_string()], "info")
    );
    let oom = flag(&a, "oom");
    assert_eq!((oom.need.as_str(), oom.severity.as_str(), oom.line), ("N16", "warn", Some(22)));
    assert_eq!(a.status, Status::Warn);
}

#[test]
fn kv_groups_are_read_and_a_changed_layout_is_only_a_note() {
    let a = audit(&read("vllm-hybrid.log"));
    assert_eq!((a.kv.tokens, a.kv.pools), (Some(400_000), 2));
    assert_eq!(a.kv.group_sizes.as_slice(), &[12, 24]);
    let json = serde_json::to_value(&a).unwrap();
    assert_eq!(json["kv"]["group_sizes"], serde_json::json!([12, 24]));
    // An audit written before the field still reads: it stays empty.
    let mut old = json.clone();
    old["kv"].as_object_mut().unwrap().remove("group_sizes");
    let old: Audit = serde_json::from_value(old).unwrap();
    assert!(old.kv.group_sizes.is_empty());

    // The dominant real form is a parenthesised tuple, also with two workers.
    let paren = audit(&read("vllm-hybrid-paren.log"));
    assert_eq!((paren.kv.group_sizes.as_slice(), paren.kv.pools), (&[12, 24, 8][..], 2));

    // A log without the lines claims nothing and raises no flag.
    let tabby = audit(&read("tabbyapi.log"));
    assert!(tabby.kv.group_sizes.is_empty(), "{:?}", tabby.kv);

    // A changed layout is printed in the comparison, with no flag row.
    let mut changed = a.clone();
    changed.kv.group_sizes = vec![10, 20];
    changed.against(&a, Thresholds::default());
    let out = changed.terminal();
    assert!(out.contains("kv groups      [12, 24] -> [10, 20] in the baseline (changed)"), "{out}");
    assert!(changed.flags.iter().all(|f| !f.id.contains("group")), "{:?}", changed.flags);
    // The same layout prints nothing.
    let mut same = a.clone();
    same.against(&a, Thresholds::default());
    assert!(!same.terminal().contains("kv groups"), "{}", same.terminal());
    // A new log that does not report groups is absent, not a changed layout.
    let mut absent = a.clone();
    absent.kv.group_sizes.clear();
    absent.against(&a, Thresholds::default());
    assert!(!absent.terminal().contains("kv groups"), "{}", absent.terminal());
}

#[test]
fn a_warm_baseline_turns_the_cold_boot_into_regressions() {
    let base = audit(&read("vllm-warm.log"));
    assert_eq!((base.compile.cache.as_str(), base.status), ("warm", Status::Pass));
    let mut a = audit(&read("vllm-cold.log"));
    a.against(&base, Thresholds::default());
    let grown: Vec<(String, String)> =
        a.flags.iter().filter(|f| f.id == "phase-regression").map(|f| (f.values[0].clone(), f.need.clone())).collect();
    let grown: Vec<(&str, &str)> = grown.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    assert_eq!(grown, [("compile_s", "N17"), ("autotune_s", "N17"), ("engine_init_s", "N10"), ("ready_s", "N10")]);
    assert!(flag(&a, "kv-pool-shrank").detail.contains("400000 tokens vs 420000"));
    let cold = flag(&a, "compile-cold");
    assert_eq!((cold.severity.as_str(), cold.new), ("warn", true));
    assert!(flag(&a, "oom").new && !flag(&a, "unknown-env").new);
    // Within the thresholds nothing regresses: the same boot against itself.
    let mut same = audit(&read("vllm-warm.log"));
    same.against(&base, Thresholds::default());
    assert_eq!(same.status, Status::Pass);
    assert!(same.flags.iter().all(|f| !f.new));
}

#[test]
fn a_tabbyapi_boot_reads_its_wrapped_lines() {
    let a = audit(&read("tabbyapi.log"));
    assert_eq!((a.engine.as_str(), a.version.as_deref()), ("tabbyapi", Some("exllamav3 0.0.9")));
    assert_eq!((a.phases.weights_s, a.phases.ready_s), (Some(11.5), Some(12.8)));
    assert_eq!((a.kv.tokens, a.kv.max_seq_len), (Some(131_072), Some(65_536)));
    assert_eq!((a.status, a.flags.len()), (Status::Pass, 0), "{:?}", a.flags);
}

#[test]
fn a_failed_or_foreign_log_warns() {
    let a = audit(
        "(APIServer pid=1) ERROR 01-15 10:00:00 [x.py:1] boom\nTraceback (most recent call last):\n  File \"x\"\n",
    );
    let ids: Vec<&str> = a.flags.iter().map(|f| f.id.as_str()).collect();
    assert_eq!(ids, ["error", "not-ready", "nothing-recognised"]);
    assert_eq!((flag(&a, "error").count, a.status), (2, Status::Warn));
    let b = audit(
        "ENFORCE: enforce_eager=True\nINFO: Pin memory is not available on this platform.\nrecompiling function f\n",
    );
    let ids: Vec<&str> = b.flags.iter().map(|f| f.id.as_str()).collect();
    assert_eq!(ids, ["pinned-memory", "recompile", "eager", "not-ready", "nothing-recognised"]);
}

#[test]
fn a_coloured_frontend_log_is_read_through_its_colour_codes() {
    // A frontend that colours its process, level and clock, and says it is ready in its own words.
    let c = |s: &str| format!("\x1b[90m{s}\x1b[0m");
    let log = [
        "(EngineCore pid=2) INFO 01-15 10:00:00 [core.py:1] Initializing a V1 LLM engine (v0.40.0) with config"
            .to_string(),
        "(EngineCore pid=2) INFO 01-15 10:00:20 [kv.py:1] GPU KV cache size: 100,000 tokens".to_string(),
        format!(
            "\x1b[0;36m(Frontend pid=3)\x1b[0m \x1b[31mERROR\x1b[0m {} {} bind retried",
            c("01-15 10:00:21"),
            c("[server.rs:1]")
        ),
        format!(
            "\x1b[0;36m(Frontend pid=3)\x1b[0m \x1b[32mINFO\x1b[0m {} {} OpenAI server is ready to accept requests",
            c("01-15 10:00:25"),
            c("[server.rs:2]")
        ),
    ]
    .join("\n");
    let a = audit(&log);
    assert_eq!((a.ready, a.phases.ready_s, a.kv.tokens), (true, Some(25.0), Some(100_000)));
    let ids: Vec<&str> = a.flags.iter().map(|f| f.id.as_str()).collect();
    assert_eq!(ids, ["error"], "{:?}", a.flags);
    assert_eq!(flag(&a, "error").line, Some(3));
}

#[test]
fn a_log_spanning_boots_audits_only_the_last() {
    let log = [
        "(APIServer pid=1) INFO 01-15 10:00:00 [api_server.py:1] non-default args: {'model_tag': '/model'}",
        "(EngineCore pid=2) INFO 01-15 10:00:01 [kv_cache_utils.py:1] GPU KV cache size: 100,000 tokens",
        "INFO:     Application startup complete.",
        "(APIServer pid=1) INFO 01-15 10:10:00 [api_server.py:1] non-default args: {'model_tag': '/model'}",
        "(EngineCore pid=3) INFO 01-15 10:10:01 [kv_cache_utils.py:1] GPU KV cache size: 200,000 tokens",
        "(EngineCore pid=3) ERROR 01-15 10:10:02 [core.py:1] boom",
    ]
    .join("\n");
    let a = audit(&log);
    // The last boot never became ready: the first boot's ready line is not evidence for it.
    assert_eq!((a.kv.tokens, a.ready, a.phases.ready_s), (Some(200_000), false, None));
    assert_eq!(flag(&a, "error").line, Some(6));
    let span = flag(&a, "multiple-boots");
    assert_eq!((span.severity.as_str(), span.detail.contains("2 boots")), ("warn", true), "{}", span.detail);
    assert_eq!(a.status, Status::Warn);
}

#[test]
fn compose_and_journald_prefixes_are_stripped() {
    // `docker compose logs` prefixes every line with the service name.
    let mut log: Vec<String> = read("vllm-cold.log").lines().map(|l| format!("vllm-1  | {l}")).collect();
    log.push("vllm-1  | (EngineCore pid=40) ERROR 01-15 10:01:50 [x.py:1] boom".into());
    let lines = log.len();
    let a = audit(&log.join("\n"));
    assert_eq!((a.engine.as_str(), a.timestamps, a.ready, a.kv.tokens), ("vllm", true, true, Some(400_000)));
    assert_eq!(flag(&a, "error").line, Some(lines));

    // journald: `Mon DD HH:MM:SS host message`; the host's clock is used.
    let j = "Dec  9 10:00:00 host (EngineCore pid=1) INFO 01-15 10:00:01 [kv.py:1] GPU KV cache size: 50,000 tokens\n\
             Dec  9 10:00:02 host INFO:     Application startup complete.\n";
    let a = audit(j);
    assert_eq!((a.timestamps, a.ready, a.kv.tokens, a.phases.ready_s), (true, true, Some(50_000), Some(2.0)));
}

#[test]
fn torch_compile_took_matches() {
    let a = audit("INFO 01-15 10:00:00 [monitor.py:1] torch.compile took 16.53 s in total\n");
    assert_eq!(a.phases.compile_s, Some(16.53));
}

fn run(args: &[&str]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).args(args).output().unwrap();
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
fn the_command_prints_a_table_writes_json_and_compares_with_a_saved_audit() {
    let dir = tempfile::tempdir().unwrap();
    let (cold, warm) = (fixture("vllm-cold.log"), fixture("vllm-warm.log"));
    let saved = dir.path().join("warm.json");
    let (code, out) = run(&["boot-audit", warm.to_str().unwrap(), "--json-out", saved.to_str().unwrap()]);
    assert_eq!(code, 0, "{out}");
    assert!(
        out.contains("compile_s           3.00  cache warm") && out.ends_with("PASS: 0 warn, 3 info flag(s)\n"),
        "{out}"
    );
    let (code, out) = run(&["boot-audit", cold.to_str().unwrap(), "--baseline", saved.to_str().unwrap(), "--strict"]);
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("WARN phase-regression [N17] x1 (new): compile_s 24.3 s vs 3.0 s in the baseline (8.10x)"),
        "{out}"
    );
    assert!(
        out.contains("kv pool        400000 tokens (1 pool(s)), 12.5 GiB, 3.05x at 131072 tokens per request"),
        "{out}"
    );
    // A log as the baseline gives the same verdict, and --json prints the audit itself.
    let (code, out) = run(&["boot-audit", cold.to_str().unwrap(), "--baseline", warm.to_str().unwrap(), "--json"]);
    assert_eq!(code, 0);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!((v["schema"].as_str(), v["status"].as_str()), (Some("sonde-llm/boot-audit/v1"), Some("WARN")));
    let (code, _) = run(&["boot-audit", dir.path().join("absent.log").to_str().unwrap()]);
    assert_eq!(code, 2);
}
