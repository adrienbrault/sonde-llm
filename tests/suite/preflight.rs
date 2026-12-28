//! Preflight over synthetic launchers (tests/fixtures/preflight): every row's status for the healthy shapes, each
//! failure, branch resolution through profile.env only, and the CLI's exit codes.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use serde_json::{Value, json};
use sonde_llm::preflight::{ClientSource, run_preflight, run_preflight_with};
use sonde_llm::schema::{Finding, Status, TargetProfile, client_entry};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/preflight").join(name)
}

fn healthy() -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture("profile.json")).unwrap()).unwrap()
}

/// The healthy profile with `patch`'s top-level keys replaced.
fn with(patch: Value) -> Value {
    let mut p = healthy();
    for (k, v) in patch.as_object().unwrap() {
        p[k] = v.clone();
    }
    p
}

fn profile(v: Value) -> TargetProfile {
    let mut p: TargetProfile = serde_json::from_value(v).unwrap();
    p.source = "profile.json".into();
    p.validate().unwrap();
    p
}

fn run(launcher: &Path, p: Value) -> Vec<Finding> {
    run_preflight(Some(launcher), &profile(p), None)
}

fn show(rows: &[Finding]) -> String {
    rows.iter()
        .map(|r| format!("{} {} {} {}: {}", r.status, r.id, r.need, r.location, r.detail))
        .collect::<Vec<_>>()
        .join("\n")
}

fn row<'a>(rows: &'a [Finding], id: &str) -> &'a Finding {
    rows.iter().find(|r| r.id == id).unwrap_or_else(|| panic!("no {id} row\n{}", show(rows)))
}

fn status(rows: &[Finding], id: &str) -> Status {
    row(rows, id).status
}

/// A copy of a fixture launcher with one edit, in a temporary directory.
fn edited(name: &str, from: &str, to: &str) -> (tempfile::TempDir, PathBuf) {
    let text = std::fs::read_to_string(fixture(name)).unwrap();
    assert!(text.contains(from), "{name} lacks {from:?}");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(name);
    std::fs::write(&path, text.replace(from, to)).unwrap();
    (dir, path)
}

/// Every row names a registered need whose preflight checks list the row (a `.branchN` row under its check).
fn assert_registered(rows: &[Finding]) {
    let r: Value = serde_json::from_str(include_str!("../../needs.json")).unwrap();
    for f in rows {
        let id = f.id.rsplit_once(".branch").map_or(f.id.as_str(), |(base, _)| base);
        for need in f.need.split(',') {
            let entry = r["needs"].as_array().unwrap().iter().find(|n| n["id"] == need);
            let entry = entry.unwrap_or_else(|| panic!("{} names unregistered need {need}", f.id));
            let checks = entry["checks"]["preflight"].as_array().map(Vec::as_slice).unwrap_or_default();
            let listed = checks.iter().any(|c| glob::Pattern::new(c.as_str().unwrap()).unwrap().matches(id));
            assert!(listed, "needs.json {need} does not list preflight check {id}");
        }
    }
}

const VLLM_ROWS: &[&str] = &[
    "vision-served",
    "image-history-cap",
    "prefix-caching",
    "cached-token-usage",
    "tool-call-parser",
    "reasoning-parser",
    "auto-tools",
    "context-margin",
    "agent-capacity",
    "serving-port",
];

#[test]
fn healthy_docker_launcher_passes_every_row() {
    let rows = run(&fixture("vllm-docker.sh"), healthy());
    for id in VLLM_ROWS {
        assert_eq!(status(&rows, id), Status::Pass, "{id}\n{}", show(&rows));
    }
    assert!(rows.iter().all(|r| r.status == Status::Pass), "{}", show(&rows));
    // Only the serving container counts, and locations are the launcher lines of the flags.
    assert_eq!(row(&rows, "prefix-caching").location, format!("{}:30", fixture("vllm-docker.sh").display()));
    assert_eq!(row(&rows, "agent-capacity").location, format!("{}:31", fixture("vllm-docker.sh").display()));
    assert_registered(&rows);
}

#[test]
fn json_argv_is_exact() {
    let rows = run(&fixture("argv.json"), healthy());
    for id in VLLM_ROWS {
        assert_eq!(status(&rows, id), Status::Pass, "{id}\n{}", show(&rows));
    }
    assert_registered(&rows);
}

#[test]
fn env_selected_failures() {
    let launcher = fixture("vllm-docker.sh");
    for (env, id, why) in [
        (json!({"PREFIX_CACHE": "0"}), "prefix-caching", "--no-enable-prefix-caching"),
        (json!({"VISION": "0"}), "vision-served", "--language-model-only while vision is expected"),
        (json!({"MAX_IMAGES": "5"}), "image-history-cap", "a cap equal to min_images"),
        (json!({"SEQS": "2"}), "agent-capacity", "fewer slots than agents"),
        (json!({"PORT": "9000"}), "serving-port", "another listener"),
        (json!({"MAXLEN": "65536"}), "context-margin", "window + margin above max-model-len"),
    ] {
        let rows = run(&launcher, with(json!({ "env": env })));
        assert_eq!(status(&rows, id), Status::Fail, "{why}\n{}", show(&rows));
        assert_eq!(rows.iter().filter(|r| r.status == Status::Fail).count(), 1, "{why}\n{}", show(&rows));
    }
}

#[test]
fn profile_selected_failures() {
    let launcher = fixture("vllm-docker.sh");
    for (patch, id) in [
        (json!({"min_images": 16}), "image-history-cap"),
        (json!({"tool_parser": "other_tools"}), "tool-call-parser"),
        (json!({"reasoning_parser": "other_think"}), "reasoning-parser"),
        (json!({"context_window": 131072}), "context-margin"),
        (json!({"concurrency": 9}), "agent-capacity"),
        (json!({"dashboard_port": 8080}), "dashboard-port"),
    ] {
        let rows = run(&launcher, with(patch));
        assert_eq!(status(&rows, id), Status::Fail, "{id}\n{}", show(&rows));
    }
}

#[test]
fn missing_flags_fail() {
    let (_d, no_cache) = edited("vllm-docker.sh", "\"${CACHE_ARGS[@]}\" ", "");
    let rows = run(&no_cache, healthy());
    assert_eq!(status(&rows, "prefix-caching"), Status::Fail, "{}", show(&rows));

    let (_d, no_parsers) = edited(
        "vllm-docker.sh",
        "PARSER_ARGS=(--enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think)",
        "PARSER_ARGS=()",
    );
    let rows = run(&no_parsers, healthy());
    for id in ["tool-call-parser", "reasoning-parser", "auto-tools"] {
        assert_eq!(status(&rows, id), Status::Fail, "{id}\n{}", show(&rows));
    }
    // Without an expected parser any explicit one passes; a missing one still fails.
    let rows = run(&no_parsers, with(json!({"tool_parser": null})));
    assert_eq!(status(&rows, "tool-call-parser"), Status::Fail, "{}", show(&rows));
}

#[test]
fn image_cap_without_the_flag_needs_a_stated_limit() {
    let (_d, unflagged) =
        edited("vllm-docker.sh", "MM_ARGS=(--limit-mm-per-prompt \"{\\\"image\\\":${MAX_IMAGES:-16}}\")", "MM_ARGS=()");
    for (limit, expected) in [(None, Status::Warn), (Some(5), Status::Warn), (Some(999), Status::Pass)] {
        let rows = run(&unflagged, with(json!({ "unflagged_image_limit": limit })));
        let r = row(&rows, "image-history-cap");
        assert_eq!(r.status, expected, "{limit:?}\n{}", show(&rows));
        assert!(r.detail.contains("no flag"), "{}", r.detail);
    }
    let (_d, counted) =
        edited("vllm-docker.sh", "{\\\"image\\\":${MAX_IMAGES:-16}}", "{\\\"image\\\":{\\\"count\\\":16}}");
    assert_eq!(status(&run(&counted, healthy()), "image-history-cap"), Status::Pass);
}

#[test]
fn branch_on_profile_env_resolves_and_unset_never_passes() {
    let text_only =
        |env: Value| with(json!({"vision": false, "text_only_reason": "synthetic text-only recipe", "env": env}));
    let launcher = fixture("branches.sh");
    let rows = run(&launcher, text_only(json!({"MODE": "fast"})));
    assert!(rows.iter().all(|r| r.status == Status::Pass), "{}", show(&rows));
    assert_registered(&rows);

    let rows = run(&launcher, text_only(json!({"MODE": "safe"})));
    assert_eq!(status(&rows, "prefix-caching"), Status::Fail, "{}", show(&rows));
    assert_eq!(status(&rows, "agent-capacity"), Status::Fail, "{}", show(&rows));

    // MODE unset: both branches are interpreted and merged, so CACHE and SEQS are unknown.
    let rows = run(&launcher, text_only(json!({})));
    for id in ["prefix-caching", "agent-capacity", "unresolved-arguments"] {
        let r = row(&rows, id);
        assert_eq!(r.status, Status::Warn, "{id}\n{}", show(&rows));
    }
    assert!(row(&rows, "agent-capacity").detail.starts_with("Unresolved branch/expansion"), "{}", show(&rows));
    assert_registered(&rows);
}

#[test]
fn process_environment_is_never_read() {
    // HOME is set in the test process (an absolute path), yet stays unknown here: both branches merge.
    let (_d, launcher) = edited("branches.sh", "if [[ $MODE == fast ]]; then", "if [[ $HOME == /* ]]; then");
    let p = with(json!({"vision": false, "text_only_reason": "synthetic text-only recipe"}));
    let rows = run(&launcher, p);
    assert_eq!(status(&rows, "prefix-caching"), Status::Warn, "{}", show(&rows));
    assert_eq!(status(&rows, "agent-capacity"), Status::Warn, "{}", show(&rows));
}

#[test]
fn case_selects_an_arm() {
    let launcher = fixture("case.sh");
    let text_only = |env: Value| with(json!({"vision": false, "text_only_reason": "synthetic", "env": env}));
    let rows = run(&launcher, text_only(json!({})));
    assert_eq!(status(&rows, "context-margin"), Status::Fail, "{}", show(&rows));
    assert_eq!(status(&rows, "agent-capacity"), Status::Fail, "{}", show(&rows));
    let rows = run(&launcher, text_only(json!({"BOOT": "xl"})));
    assert!(rows.iter().all(|r| r.status == Status::Pass), "{}", show(&rows));
    // An unknown boot exits before serving: no flag can be qualified.
    let rows = run(&launcher, text_only(json!({"BOOT": "bogus"})));
    let r = row(&rows, "launcher-boundary");
    assert_eq!(r.status, Status::Warn);
    assert!(r.detail.contains("exits by line 7"), "{}", show(&rows));
    assert_registered(&rows);
}

#[test]
fn tabby_heredoc_config() {
    let launcher = fixture("tabby.sh");
    let p = with(json!({"server_port": 5000}));
    let rows = run(&launcher, p.clone());
    for id in
        ["vision-served", "reasoning-parser", "tool-call-parser", "context-margin", "agent-capacity", "serving-port"]
    {
        assert_eq!(status(&rows, id), Status::Pass, "{id}\n{}", show(&rows));
    }
    // No launcher setting proves cache telemetry, prefix reuse or the image cap in TabbyAPI: SKIP (check covers
    // them), so a healthy TabbyAPI launcher can pass a strict preflight.
    for id in ["image-history-cap", "cached-token-usage", "prefix-caching"] {
        assert_eq!(status(&rows, id), Status::Skip, "{id}\n{}", show(&rows));
    }
    assert_eq!(row(&rows, "context-margin").location, format!("{}:10", launcher.display()));
    assert_registered(&rows);

    let rows = run(&launcher, with(json!({"server_port": 5000, "env": {"VISION": "false", "BATCH": "2"}})));
    assert_eq!(status(&rows, "vision-served"), Status::Fail, "{}", show(&rows));
    assert_eq!(status(&rows, "agent-capacity"), Status::Fail, "{}", show(&rows));

    // A quoted delimiter writes ${...} literally: the sizes are not numbers TabbyAPI would read.
    let (_d, quoted) = edited("tabby.sh", "<<YML", "<<'YML'");
    let rows = run(&quoted, p);
    assert_eq!(status(&rows, "context-margin"), Status::Warn, "{}", show(&rows));
}

#[test]
fn delegated_launcher_environment() {
    let launcher = fixture("delegating.sh");
    let mapping = json!({"LISTEN_PORT": "port", "CONTEXT": "max_seq_len", "SLOTS": "max_batch_size"});
    let rows = run(&launcher, with(json!({ "delegated_env": mapping })));
    let boundary = row(&rows, "launcher-boundary");
    assert_eq!(boundary.status, Status::Warn);
    assert!(boundary.detail.contains("./serve-inner.sh"), "{}", boundary.detail);
    for id in ["context-margin", "agent-capacity", "serving-port"] {
        assert_eq!(status(&rows, id), Status::Pass, "{id}\n{}", show(&rows));
    }
    assert_registered(&rows);

    // Without the mapping only the boundary remains, and it names the delegated script.
    let rows = run(&launcher, healthy());
    assert_eq!(rows.iter().filter(|r| r.id == "launcher-boundary").count(), 1, "{}", show(&rows));
    assert!(row(&rows, "launcher-boundary").detail.contains("delegated_env"), "{}", show(&rows));
    assert!(!rows.iter().any(|r| r.id == "agent-capacity"), "{}", show(&rows));
}

#[test]
fn fallback_patterns_fail_on_a_degraded_mode() {
    let launcher = fixture("fallback.sh");
    let p = with(json!({"fallback_patterns": [
        {"pattern": r"export\s+SERVE_VISION=0", "need": "N01", "detail": "Wrapper keeps serving after a text-only fallback", "when_vision": true},
        {"pattern": r"\bboot\s+0\b", "need": "N04", "detail": "Wrapper keeps serving with prefix caching off"},
    ]}));
    let rows = run(&launcher, p.clone());
    let fallback: Vec<&Finding> = rows.iter().filter(|r| r.id == "fallback").collect();
    assert_eq!(fallback.len(), 2, "{}", show(&rows));
    assert_eq!((fallback[0].status, fallback[0].need.as_str()), (Status::Fail, "N01"));
    assert_eq!(fallback[0].location, format!("{}:6", launcher.display()));
    assert_eq!((fallback[1].status, fallback[1].need.as_str()), (Status::Pass, "N04"));
    assert_eq!(status(&rows, "launcher-boundary"), Status::Warn);
    assert_registered(&rows);

    // A vision-only pattern does not apply to a text-only recipe.
    let mut text_only = p;
    text_only["vision"] = json!(false);
    text_only["text_only_reason"] = json!("synthetic");
    let rows = run(&launcher, text_only);
    assert_eq!(rows.iter().filter(|r| r.id == "fallback").count(), 1, "{}", show(&rows));
}

#[test]
fn client_rows_point_into_the_client_config() {
    let path = fixture("client.yaml");
    let entry = client_entry(&path, "local", "example-model").unwrap();
    let p = profile(with(json!({"thinking_budget": 512}))).with_client(entry);
    let src = ClientSource { path: &path, provider: "local", model: "example-model" };
    let rows = run_preflight_with(Some(&fixture("vllm-docker.sh")), &p, None, Some(src));
    for id in ["client-images", "client-stream-usage", "effort-template", "client-effort-compat"] {
        assert_eq!(status(&rows, id), Status::Pass, "{id}\n{}", show(&rows));
    }
    // The client does not declare a thinking budget.
    assert_eq!(status(&rows, "client-thinking-budget"), Status::Fail, "{}", show(&rows));
    assert_eq!(row(&rows, "client-images").location, format!("{}:8", path.display()));
    assert_eq!(row(&rows, "client-stream-usage").location, format!("{}:4", path.display()));
    assert_registered(&rows);

    let mut p = p;
    p.template_efforts = Some(vec!["low".into()]);
    p.client.as_mut().unwrap().input = vec!["text".into()];
    let rows = run_preflight(Some(&fixture("vllm-docker.sh")), &p, None);
    assert_eq!(status(&rows, "effort-template"), Status::Fail, "{}", show(&rows));
    assert_eq!(status(&rows, "client-images"), Status::Fail, "{}", show(&rows));
}

#[test]
fn checkpoint_vision_and_unknown_modality() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), r#"{"architectures": ["X"], "vision_config": {}}"#).unwrap();
    let mut p = profile(with(json!({"vision": null})));
    let rows = run_preflight(Some(&fixture("vllm-docker.sh")), &p, None);
    assert_eq!(status(&rows, "vision-expectation"), Status::Warn, "{}", show(&rows));
    assert_eq!(status(&rows, "vision-served"), Status::Warn, "{}", show(&rows));
    let rows = run_preflight(Some(&fixture("vllm-docker.sh")), &p, Some(dir.path()));
    assert!(!rows.iter().any(|r| r.id == "vision-expectation"), "{}", show(&rows));
    assert_eq!(status(&rows, "vision-served"), Status::Pass, "{}", show(&rows));
    // A deliberate text-only recipe keeps its expectation despite the checkpoint's vision tower.
    p.vision = Some(false);
    p.text_only_reason = Some("synthetic".into());
    let rows = run_preflight(Some(&fixture("vllm-docker.sh")), &p, Some(dir.path()));
    assert_eq!(status(&rows, "vision-served"), Status::Fail, "{}", show(&rows));
}

#[test]
fn unresolved_and_unparsable_launchers() {
    let (_d, path) = edited("vllm-docker.sh", "SEQS=${SEQS:-8}", "SEQS=$(nproc)");
    let rows = run(&path, healthy());
    let r = row(&rows, "unresolved-arguments");
    assert_eq!(r.status, Status::Warn);
    assert!(r.detail.contains("command-substitution"), "{}", r.detail);
    assert_eq!(status(&rows, "agent-capacity"), Status::Warn, "{}", show(&rows));

    let (_d, path) = edited("vllm-docker.sh", "then CACHE_ARGS", "then ( CACHE_ARGS");
    let rows = run(&path, healthy());
    assert_eq!(status(&rows, "launcher-boundary"), Status::Fail, "{}", show(&rows));
    assert!(row(&rows, "launcher-boundary").detail.contains("does not parse"));

    let rows = run_preflight(None, &profile(healthy()), None);
    assert_eq!(status(&rows, "launcher-boundary"), Status::Warn, "{}", show(&rows));
}

#[test]
fn a_substring_of_a_known_value_resolves() {
    let hex = "0123456789abcdef".repeat(4);
    let mount = |offset: &str| {
        let to = format!("SUMS={hex}\nMODEL_DIR=/models/example-${{SUMS:{offset}}}");
        edited("vllm-docker.sh", "MODEL_DIR=${MODEL_DIR:-/models/example}", &to)
    };
    let (_d, path) = mount("0:16");
    let rows = run(&path, healthy());
    assert!(rows.iter().all(|r| r.status == Status::Pass), "{}", show(&rows));
    let profile = fixture("profile.json");
    let (code, out) = cli(&["--launcher", path.to_str().unwrap(), "--profile", profile.to_str().unwrap(), "--strict"]);
    assert_eq!((code, out.lines().last()), (0, Some("PREFLIGHT_OK")), "{out}");
    // A negative offset is arithmetic this analysis does not evaluate.
    let (_d, path) = mount(" -16");
    assert_eq!(status(&run(&path, healthy()), "unresolved-arguments"), Status::Warn);
}

#[test]
fn an_escaped_literal_pattern_strips_and_resolves() {
    // Strip a JSON spec's closing brace, append a key, pass it to the server.
    let spec = |pattern: &str| {
        let to = format!(
            "SPEC='{{\"method\":\"example\",\"num_speculative_tokens\":2}}'\nSPEC=${{SPEC%{pattern}}}',\"backend\":\"EXAMPLE\"}}'\nPARSER_ARGS=(--speculative-config \"$SPEC\" --enable-auto-tool-choice"
        );
        edited("vllm-docker.sh", "PARSER_ARGS=(--enable-auto-tool-choice", &to)
    };
    let (_d, path) = spec(r"\}");
    let rows = run(&path, healthy());
    assert!(rows.iter().all(|r| r.status == Status::Pass), "{}", show(&rows));
    // An unescaped glob is not a literal pattern.
    let (_d, path) = spec(r"\}*");
    assert_eq!(status(&run(&path, healthy()), "unresolved-arguments"), Status::Warn);
}

#[test]
fn fixtures_tokenizer_and_template() {
    let p = TargetProfile::load(&fixture("fixtures-profile.json")).unwrap();
    let rows = run_preflight(None, &p, None);
    let source = fixture("fixtures-profile.json").display().to_string();
    assert_eq!(status(&rows, "fixture.1"), Status::Pass, "{}", show(&rows));
    let bad = row(&rows, "fixture.2");
    assert_eq!(bad.status, Status::Fail);
    assert!(bad.detail.contains("differs from the declared"), "{}", bad.detail);
    assert_eq!(status(&rows, "fixture.3"), Status::Fail, "{}", show(&rows));
    assert_eq!(row(&rows, "fixture.3").location, format!("{source}:5"));
    assert_eq!(status(&rows, "fixture.4"), Status::Pass, "{}", show(&rows));
    let tokenizer = if cfg!(feature = "tokenizer") { Status::Pass } else { Status::Warn };
    assert_eq!(status(&rows, "tokenizer"), tokenizer, "{}", show(&rows));
    assert_eq!(status(&rows, "chat-template"), Status::Pass, "{}", show(&rows));

    let mut q = p.clone();
    q.tokenizer = Some("files/data.jsonl".into());
    q.chat_template = Some("files/not-a-template.txt".into());
    let rows = run_preflight(None, &q, None);
    if cfg!(feature = "tokenizer") {
        assert_eq!(status(&rows, "tokenizer"), Status::Fail, "{}", show(&rows));
    }
    assert_eq!(status(&rows, "chat-template"), Status::Fail, "{}", show(&rows));
    // These rows name registered needs; their check IDs are preflight's own.
    let registry = include_str!("../../needs.json");
    assert!(rows.iter().all(|r| registry.contains(&format!("\"{}\"", r.need))), "{}", show(&rows));
}

fn text_only(env: Value) -> Value {
    with(json!({"vision": false, "text_only_reason": "synthetic", "env": env}))
}

fn located(path: &Path, line: usize) -> String {
    format!("{}:{line}", path.display())
}

#[test]
fn every_path_that_ends_without_a_followed_server_warns_where_it_ends() {
    let launcher = fixture("unfollowed.sh");
    let rows = run(&launcher, text_only(json!({"ROUTE": "fast"})));
    assert!(rows.iter().all(|r| r.status == Status::Pass), "{}", show(&rows));

    // Undecided route: both servers qualify (the function's body is followed), and no other route disappears.
    let rows = run(&launcher, text_only(json!({})));
    assert_eq!(status(&rows, "agent-capacity.branch1"), Status::Fail, "{}", show(&rows));
    assert_eq!(row(&rows, "agent-capacity.branch1").location, located(&launcher, 3));
    assert_eq!(status(&rows, "agent-capacity.branch2"), Status::Pass, "{}", show(&rows));
    let boundary: Vec<&Finding> = rows.iter().filter(|r| r.id == "launcher-boundary").collect();
    let seen: Vec<(Status, String)> = boundary.iter().map(|r| (r.status, r.location.clone())).collect();
    assert_eq!(
        seen,
        [(Status::Warn, located(&launcher, 9)), (Status::Warn, located(&launcher, 13))],
        "{}",
        show(&rows)
    );
    for why in ["./legacy-launcher.sh", "no serving command"] {
        assert!(boundary[1].detail.contains(why), "{why}: {}", boundary[1].detail);
    }
    assert_registered(&rows);

    let rows = run(&launcher, text_only(json!({"ROUTE": "small"})));
    assert_eq!(status(&rows, "agent-capacity"), Status::Fail, "{}", show(&rows));
    assert!(!rows.iter().any(|r| r.id == "launcher-boundary"), "{}", show(&rows));

    for (route, line, why) in [
        ("legacy", 13, "delegates to ./legacy-launcher.sh"),
        ("pinned", 9, "exec"),
        ("missing", 13, "without a serving command"),
    ] {
        let rows = run(&launcher, text_only(json!({ "ROUTE": route })));
        let r = row(&rows, "launcher-boundary");
        assert_eq!(
            (r.status, r.location.clone()),
            (Status::Warn, located(&launcher, line)),
            "{route}\n{}",
            show(&rows)
        );
        assert!(r.detail.contains(why), "{route}: {}", r.detail);
    }
}

#[test]
fn sourced_and_evaluated_code_makes_every_variable_unknown() {
    let launcher = fixture("sourced.sh");
    let rows = run(&launcher, text_only(json!({"SITE": "none"})));
    assert!(rows.iter().all(|r| r.status == Status::Pass), "{}", show(&rows));
    for (site, why) in
        [("source", "source@line5"), ("dot", "source@line6"), ("eval", "eval@line7"), ("export", "export@line8")]
    {
        let rows = run(&launcher, text_only(json!({ "SITE": site })));
        // SEQS was assigned before the site file; MAXLEN never was, so its default no longer applies either.
        for id in ["agent-capacity", "context-margin"] {
            let r = row(&rows, id);
            assert_eq!(r.status, Status::Warn, "{site} {id}\n{}", show(&rows));
            assert!(r.detail.contains(why), "{site} {id}: {}", r.detail);
        }
    }
    let rows = run(&launcher, text_only(json!({})));
    assert_eq!(status(&rows, "agent-capacity"), Status::Warn, "{}", show(&rows));
}

#[test]
fn case_fall_through_leaves_the_case_undecided() {
    let launcher = fixture("fallthrough.sh");
    // Bash ends a big boot with SEQS=2 (`;&` runs the capped arm too).
    let rows = run(&launcher, text_only(json!({"BOOT": "big"})));
    let r = row(&rows, "agent-capacity");
    assert_eq!(r.status, Status::Warn, "{}", show(&rows));
    assert!(r.detail.contains("case-fallthrough@line3"), "{}", r.detail);
    let (_d, continued) = edited("fallthrough.sh", ";&", ";;&");
    let rows = run(&continued, text_only(json!({"BOOT": "big"})));
    assert_eq!(status(&rows, "agent-capacity"), Status::Warn, "{}", show(&rows));
}

#[test]
fn unquoted_expansions_split_on_the_scripts_ifs() {
    // IFS=$'\n\t' keeps "$CACHE" one argv word, which vLLM rejects: the flags it seems to hold are missing.
    let launcher = fixture("ifs.sh");
    let rows = run(&launcher, text_only(json!({})));
    for id in ["prefix-caching", "cached-token-usage", "auto-tools", "tool-call-parser", "reasoning-parser"] {
        assert_eq!(status(&rows, id), Status::Fail, "{id}\n{}", show(&rows));
    }
    let (_d, unknown) = edited("ifs.sh", "IFS=$'\\n\\t'", "IFS=$(printf '\\n\\t')");
    let rows = run(&unknown, text_only(json!({})));
    assert_eq!(status(&rows, "prefix-caching"), Status::Warn, "{}", show(&rows));
    let (_d, default) = edited("ifs.sh", "IFS=$'\\n\\t'\n", "");
    let rows = run(&default, text_only(json!({})));
    assert!(rows.iter().all(|r| r.status == Status::Pass), "{}", show(&rows));
}

#[test]
fn a_boolean_flag_before_the_model_path_is_still_on() {
    // argparse: --language-model-only is store-true, so /models/example stays the positional model.
    let rows = run(&fixture("bool-before-model.sh"), healthy());
    assert_eq!(status(&rows, "vision-served"), Status::Fail, "{}", show(&rows));
}

#[test]
fn tabby_listener_comes_from_its_command_line_or_config() {
    let p = with(json!({"server_port": 5000}));
    // network.port in the generated config, no --port: $PORT is not TabbyAPI's listener.
    let launcher = fixture("tabby-port.sh");
    let rows = run(&launcher, p.clone());
    let r = row(&rows, "serving-port");
    assert_eq!(r.status, Status::Fail, "{}", show(&rows));
    assert_eq!(r.location, located(&launcher, 8));
    let (_d, cli) = edited("tabby.sh", "--port \"$PORT\"", "--port 5001");
    let rows = run(&cli, p.clone());
    assert_eq!(status(&rows, "serving-port"), Status::Fail, "{}", show(&rows));
    // Neither: unresolved, never PASS.
    let (_d, neither) = edited("tabby-port.sh", "  port: 5001\n", "");
    let rows = run(&neither, p);
    assert_eq!(status(&rows, "serving-port"), Status::Warn, "{}", show(&rows));
}

#[test]
fn vllm_underscore_and_dotted_spellings_are_checked() {
    let rows = run(&fixture("spellings.sh"), with(json!({"unflagged_image_limit": 999})));
    for id in ["agent-capacity", "prefix-caching", "image-history-cap"] {
        assert_eq!(status(&rows, id), Status::Fail, "{id}\n{}", show(&rows));
    }
    assert!(row(&rows, "image-history-cap").detail.contains("image cap=4"), "{}", show(&rows));
}

#[test]
fn runs_well_under_a_second() {
    let p = profile(healthy());
    let started = Instant::now();
    for name in ["vllm-docker.sh", "branches.sh", "case.sh", "tabby.sh", "delegating.sh", "fallback.sh", "argv.json"] {
        run_preflight(Some(&fixture(name)), &p, None);
    }
    assert!(started.elapsed().as_secs_f64() < 1.0, "{:?}", started.elapsed());
}

fn cli(args: &[&str]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_sonde-llm")).arg("preflight").args(args).output().unwrap();
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
fn cli_exit_codes_and_preflight_ok() {
    let profile = fixture("profile.json");
    let (p, json_argv, docker) = (profile.to_str().unwrap(), fixture("argv.json"), fixture("vllm-docker.sh"));
    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("out/preflight.json");

    let (code, out) =
        cli(&["--launcher", json_argv.to_str().unwrap(), "--profile", p, "--json-out", report.to_str().unwrap()]);
    assert_eq!(code, 0, "{out}");
    assert_eq!(out.lines().last(), Some("PREFLIGHT_OK"), "{out}");
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!((saved["command"].as_str(), saved["status"].as_str()), (Some("preflight"), Some("PASS")));

    // WARN passes without --strict and fails with it.
    let (code, out) = cli(&["--profile", p]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("PREFLIGHT_OK"), "{out}");
    let (code, out) = cli(&["--profile", p, "--strict"]);
    assert_eq!(code, 1, "{out}");
    assert!(!out.contains("PREFLIGHT_OK"), "{out}");

    let failing = dir.path().join("failing.json");
    std::fs::write(&failing, serde_json::to_string(&with(json!({"server_port": 9000}))).unwrap()).unwrap();
    let (code, out) = cli(&["--launcher", docker.to_str().unwrap(), "--profile", failing.to_str().unwrap()]);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("FAIL [preflight/serving-port]"), "{out}");
    assert!(!out.contains("PREFLIGHT_OK"), "{out}");

    let (code, _) = cli(&["--launcher", dir.path().join("absent.sh").to_str().unwrap(), "--profile", p]);
    assert_eq!(code, 2);
    let invalid = dir.path().join("invalid.json");
    std::fs::write(&invalid, r#"{"delegated_env": {"LISTEN": "listener"}}"#).unwrap();
    let (code, _) = cli(&["--profile", invalid.to_str().unwrap()]);
    assert_eq!(code, 2);

    let client = fixture("client.yaml");
    let (code, out) = cli(&[
        "--launcher",
        json_argv.to_str().unwrap(),
        "--profile",
        p,
        "--client-config",
        client.to_str().unwrap(),
        "--provider",
        "local",
    ]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains(&format!("PASS [preflight/client-images] N01 {}:8", client.display())), "{out}");
}

fn cli_stdin(args: &[&str], input: &str) -> (i32, String) {
    use std::io::Write as _;
    use std::process::Stdio;
    let mut child = Command::new(env!("CARGO_BIN_EXE_sonde-llm"))
        .arg("preflight")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
fn a_launcher_read_from_stdin_gives_the_file_rows() {
    let profile = fixture("profile.json");
    let p = profile.to_str().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let rows = |path: &Path| -> Vec<(String, String, String, String)> {
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        saved["findings"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| {
                (
                    f["id"].as_str().unwrap().into(),
                    f["status"].as_str().unwrap().into(),
                    f["need"].as_str().unwrap().into(),
                    f["detail"].as_str().unwrap().into(),
                )
            })
            .collect()
    };
    for (name, launcher) in [("argv.json", fixture("argv.json")), ("vllm-docker.sh", fixture("vllm-docker.sh"))] {
        let (from_file, from_stdin) =
            (dir.path().join(format!("{name}.file.json")), dir.path().join(format!("{name}.stdin.json")));
        let text = std::fs::read_to_string(&launcher).unwrap();
        let (code, out) =
            cli(&["--launcher", launcher.to_str().unwrap(), "--profile", p, "--json-out", from_file.to_str().unwrap()]);
        assert_eq!(code, 0, "{name}: {out}");
        let (code, out) =
            cli_stdin(&["--launcher", "-", "--profile", p, "--json-out", from_stdin.to_str().unwrap()], &text);
        assert_eq!(code, 0, "{name}: {out}");
        assert_eq!(rows(&from_file), rows(&from_stdin), "{name}");
        // The same rows, located in the stdin launcher.
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(&from_stdin).unwrap()).unwrap();
        let placed =
            saved["findings"].as_array().unwrap().iter().all(|f| f["location"].as_str().unwrap().starts_with("-:"));
        assert!(placed, "{name}: {saved}");
    }
}

#[test]
fn round_two_launchers_never_pass_what_they_hide() {
    // Each hides an 8-slot server's alternative (a function reached through a loop, a condition or another
    // function; a start before the followed server, before `exit 1` or inside a loop; `let`; a computed
    // `printf -v`; `builtin source`). Bash serves the alternative on some path, so none may end PREFLIGHT_OK under
    // --strict: each has a WARN, or FAILs the alternative it now follows exactly.
    for name in [
        "func-in-loop.sh",
        "func-calls-func.sh",
        "func-defined-in-func.sh",
        "func-via-cond.sh",
        "func-then-exit1.sh",
        "func-before-followed.sh",
        "loop-direct.sh",
        "loop-fn.sh",
        "delegate-before-followed.sh",
        "unknown-wrapper-noexec.sh",
        "let.sh",
        "while-read-env.sh",
        "builtin-source.sh",
    ] {
        let rows = run(&fixture(&format!("round2/{name}")), text_only(json!({})));
        assert!(rows.iter().any(|r| matches!(r.status, Status::Warn | Status::Fail)), "{name}\n{}", show(&rows));
    }
    // Followed exactly now: the 2-slot server is a configuration of its own, or the only one (`for i in 1` runs its
    // body once, and the exec there ends the script).
    for (name, id) in [
        ("func-defined-in-func.sh", "agent-capacity"),
        ("func-then-exit1.sh", "agent-capacity.branch1"),
        ("func-before-followed.sh", "agent-capacity.branch1"),
        ("loop-direct.sh", "agent-capacity"),
        ("loop-fn.sh", "agent-capacity"),
    ] {
        let rows = run(&fixture(&format!("round2/{name}")), text_only(json!({})));
        let r = row(&rows, id);
        assert_eq!(
            (r.status, r.detail.as_str()),
            (Status::Fail, "configured slots=2; need=4"),
            "{name}\n{}",
            show(&rows)
        );
    }
    // The control: a plain exec behind a log redirect still qualifies.
    let rows = run(&fixture("round2/log-redirect.sh"), text_only(json!({})));
    assert!(rows.iter().all(|r| r.status == Status::Pass), "{}", show(&rows));
}

#[test]
fn a_helper_function_in_loops_and_error_paths_is_followed() {
    // log() runs at the top level, inside a for and a while loop, and before `exit 1`: its body starts nothing, so
    // no path is left with an unknown start.
    let rows = run(&fixture("log-helper.sh"), text_only(json!({})));
    assert!(rows.iter().all(|r| r.status == Status::Pass), "{}", show(&rows));
    assert!(!rows.iter().any(|r| r.id == "launcher-boundary"), "{}", show(&rows));
    assert_registered(&rows);
}

/// `p` with `key` set at the top level.
fn plus(mut p: Value, key: &str, value: Value) -> Value {
    p[key] = value;
    p
}

#[test]
fn an_inert_helper_is_followed_past() {
    let launcher = fixture("power-helper.sh");
    let rows = run(&launcher, text_only(json!({})));
    let r = row(&rows, "launcher-boundary");
    assert_eq!(r.status, Status::Warn, "{}", show(&rows));
    assert!(r.detail.contains("delegates to /opt/serve/power.sh"), "{}", r.detail);

    let rows = run(&launcher, plus(text_only(json!({})), "launcher_commands", json!({"power.sh": "inert"})));
    assert!(rows.iter().all(|r| r.status == Status::Pass), "{}", show(&rows));
    let r = row(&rows, "launcher-boundary");
    assert!(
        r.detail.contains("line 4: /opt/serve/power.sh starts no server (profile launcher_commands power.sh: inert)"),
        "{}",
        r.detail
    );
    assert_eq!(r.location, located(&launcher, 4));
    assert_registered(&rows);
    // A path entry names that path only.
    let rows = run(&launcher, plus(text_only(json!({})), "launcher_commands", json!({"/usr/bin/power.sh": "inert"})));
    assert_eq!(status(&rows, "launcher-boundary"), Status::Warn, "{}", show(&rows));
}

#[test]
fn a_sourced_library_is_read_from_its_local_copy() {
    let launcher = fixture("sourced-helper.sh");
    let rows = run(&launcher, text_only(json!({})));
    assert_eq!(status(&rows, "agent-capacity"), Status::Warn, "{}", show(&rows));
    assert!(row(&rows, "launcher-boundary").detail.contains("source@line5 runs code that is not read"));

    let copy = fixture("files/serve-lib.sh");
    let p = plus(text_only(json!({})), "sourced_files", json!({ "/opt/serve/lib/serve-lib.sh": copy }));
    let rows = run(&launcher, p);
    assert!(rows.iter().all(|r| r.status == Status::Pass), "{}", show(&rows));
    let r = row(&rows, "launcher-boundary");
    assert!(r.detail.contains(&format!("line 5: /opt/serve/lib/serve-lib.sh is read from {}", copy.display())));
    assert!(r.detail.contains("profile sourced_files"), "{}", r.detail);
    assert_registered(&rows);

    // Through the CLI, the copy is found relative to the profile, and a strict preflight is OK.
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("lib")).unwrap();
    std::fs::copy(&copy, dir.path().join("lib/serve-lib.sh")).unwrap();
    let profile = dir.path().join("profile.json");
    let p = plus(text_only(json!({})), "sourced_files", json!({"serve-lib.sh": "lib/serve-lib.sh"}));
    std::fs::write(&profile, p.to_string()).unwrap();
    let args = ["--launcher", launcher.to_str().unwrap(), "--profile", profile.to_str().unwrap(), "--strict"];
    let (code, out) = cli(&args);
    assert_eq!((code, out.lines().last()), (0, Some("PREFLIGHT_OK")), "{out}");
    // A copy that cannot be read fails the boundary.
    std::fs::remove_file(dir.path().join("lib/serve-lib.sh")).unwrap();
    let (code, out) = cli(&args);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("FAIL [preflight/launcher-boundary]") && out.contains("sourced_files serve-lib.sh"), "{out}");
}

#[test]
fn a_tabby_wrapper_reads_the_config_its_container_mounts() {
    let launcher = fixture("tabby-wrapper.sh");
    let p = with(json!({"server_port": 5000}));
    let rows = run(&launcher, p.clone());
    assert_eq!(status(&rows, "serving-port"), Status::Warn, "{}", show(&rows));
    let r = row(&rows, "launcher-boundary");
    assert_eq!(r.status, Status::Warn, "{}", show(&rows));
    assert!(r.detail.contains("without a serving command"), "{}", r.detail);

    let declared = plus(p, "launcher_commands", json!({"audit_wrapper.py": "tabbyapi"}));
    let rows = run(&launcher, declared.clone());
    // The validation container that also mounts the config is not the server: one configuration.
    assert!(rows.iter().all(|r| matches!(r.status, Status::Pass | Status::Skip)), "{}", show(&rows));
    let r = row(&rows, "serving-port");
    assert_eq!(r.location, located(&launcher, 21));
    assert!(r.detail.contains("listener 5000 (TabbyAPI's --port on audit_wrapper.py, profile launcher_commands"));
    let r = row(&rows, "launcher-boundary");
    assert!(r.detail.contains("line 19: audit_wrapper.py runs TabbyAPI with its own command line"), "{}", r.detail);
    assert_registered(&rows);
    // The listener is read from the launcher, not taken from the profile.
    let rows = run(&launcher, plus(declared, "env", json!({"PORT": "6000"})));
    assert_eq!(status(&rows, "serving-port"), Status::Fail, "{}", show(&rows));
}

#[test]
fn a_multi_mode_launcher_serves_the_arm_its_arguments_select() {
    let launcher = fixture("multi-mode.sh");
    // Without its arguments every subcommand is possible: one sources unread code, one serves nothing.
    let rows = run(&launcher, text_only(json!({})));
    assert_eq!(status(&rows, "unresolved-arguments"), Status::Warn, "{}", show(&rows));
    assert!(rows.iter().any(|r| r.id == "launcher-boundary" && r.status == Status::Warn), "{}", show(&rows));

    let rows = run(&launcher, text_only(json!({"1": "managed-boot", "INVOCATION_ID": "unit"})));
    assert!(rows.iter().all(|r| r.status == Status::Pass), "{}", show(&rows));
    let r = row(&rows, "launcher-boundary");
    assert!(
        r.detail.contains(r#"the launcher runs with arguments ["managed-boot"] (profile env 1..1)"#),
        "{}",
        r.detail
    );
    assert_registered(&rows);
    // The managed arm needs the unit's environment; without it every path exits with an error.
    let rows = run(&launcher, text_only(json!({"1": "managed-boot"})));
    assert!(row(&rows, "launcher-boundary").detail.contains("Every path exits by line 28"), "{}", show(&rows));
    // Arguments are the whole list: a gap is refused.
    let mut p: TargetProfile = serde_json::from_value(text_only(json!({"2": "x"}))).unwrap();
    p.source = "profile.json".into();
    assert!(p.validate().is_err());
}

#[test]
fn tabby_command_line_overrides_are_not_read_as_the_config() {
    let dir = tempfile::tempdir().unwrap();
    let launcher = dir.path().join("tabby-override.sh");
    let text = std::fs::read_to_string(fixture("tabby.sh")).unwrap();
    let Some(at) = text.rfind("--config") else { panic!("tabby.sh reads its config with --config") };
    let end = text[at..].find('\n').map_or(text.len(), |n| at + n);
    std::fs::write(&launcher, format!("{} --max-batch-size 1{}", &text[..end], &text[end..])).unwrap();
    let rows = run(&launcher, healthy());
    assert!(rows.iter().any(|r| r.status == Status::Warn && r.detail.contains("--max-batch-size")), "{}", show(&rows));
}

#[test]
fn attached_short_docker_options_keep_the_image_boundary() {
    let rows = run(&fixture("vllm-attached.sh"), healthy());
    for id in VLLM_ROWS {
        assert_eq!(status(&rows, id), Status::Pass, "{id}\n{}", show(&rows));
    }
    assert_registered(&rows);

    // The false-clean direction: an attached -p before IMAGE must not push the engine's flags into the docker slice.
    let (_d, path) =
        edited("vllm-attached.sh", "--enable-prefix-caching", "--language-model-only --enable-prefix-caching");
    let rows = run(&path, healthy());
    assert_eq!(status(&rows, "vision-served"), Status::Fail, "{}", show(&rows));

    // The `--` terminator: the word after it is the image, not an option value.
    let (_d, term) = edited("vllm-attached.sh", "  \"$IMAGE\" /model \\", "  -- \"$IMAGE\" /model \\");
    let rows = run(&term, healthy());
    for id in VLLM_ROWS {
        assert_eq!(status(&rows, id), Status::Pass, "terminator {id}\n{}", show(&rows));
    }
}

#[test]
fn a_config_reader_that_is_not_the_tabby_entrypoint_serves_nothing() {
    let rows = run(&fixture("tabby-validator.sh"), with(json!({"server_port": 5000})));
    // No capability row may PASS on a script that never starts the server.
    assert!(
        !rows.iter().any(|r| {
            matches!(r.id.as_str(), "vision-served" | "prefix-caching" | "tool-call-parser" | "context-margin")
                && r.status == Status::Pass
        }),
        "{}",
        show(&rows)
    );
    let r = row(&rows, "launcher-boundary");
    assert_eq!(r.status, Status::Warn, "{}", show(&rows));
    assert!(r.detail.contains("not a TabbyAPI entrypoint"), "{}", r.detail);
    assert_registered(&rows);
}

#[test]
fn the_engine_default_port_is_read_before_the_published_one() {
    // No --port: the engine listens on 8000 and the host publishes 8020.
    let rows = run(&fixture("vllm-default-port.sh"), with(json!({"server_port": 8020})));
    assert_eq!(status(&rows, "serving-port"), Status::Pass, "{}", show(&rows));
    assert!(row(&rows, "serving-port").detail.contains("listener 8020"), "{}", show(&rows));
    // With no published mapping the container's own 8000 is the listener.
    let (_d, bare) = edited("vllm-default-port.sh", "-p 0.0.0.0:8020:8000 ", "");
    let rows = run(&bare, healthy());
    assert_eq!(status(&rows, "serving-port"), Status::Pass, "{}", show(&rows));
    assert!(row(&rows, "serving-port").detail.contains("listener 8000"), "{}", show(&rows));
}

#[test]
fn a_simple_bash_c_engine_argv_is_read() {
    let rows = run(&fixture("vllm-bash-c.sh"), healthy());
    for id in VLLM_ROWS {
        assert_eq!(status(&rows, id), Status::Pass, "{id}\n{}", show(&rows));
    }
    assert_registered(&rows);
}

#[test]
fn a_complex_bash_c_string_is_an_explicit_warning() {
    let rows = run(&fixture("vllm-bash-c-complex.sh"), healthy());
    assert!(!rows.iter().any(|r| VLLM_ROWS.contains(&r.id.as_str()) && r.status == Status::Pass), "{}", show(&rows));
    let r = row(&rows, "launcher-boundary");
    assert_eq!(r.status, Status::Warn, "{}", show(&rows));
    assert!(r.detail.contains("bash -c") || r.detail.contains("-c string"), "{}", r.detail);
    assert_registered(&rows);
}

#[test]
fn a_trailing_unresolved_argv_taints_the_flags_it_can_override() {
    let (_d, path) = edited("vllm-docker.sh", "  \"${PARSER_ARGS[@]}\"", "  \"${PARSER_ARGS[@]}\" $EXTRA_VLLM_ARGS");
    let rows = run(&path, healthy());
    assert_eq!(status(&rows, "unresolved-arguments"), Status::Warn, "{}", show(&rows));
    for id in ["prefix-caching", "tool-call-parser", "serving-port", "vision-served"] {
        let r = row(&rows, id);
        assert_eq!(r.status, Status::Warn, "{id}\n{}", show(&rows));
        assert!(r.detail.contains("Unresolved branch/expansion"), "{id}: {}", r.detail);
    }
}

#[test]
fn sglang_and_llama_server_launchers_are_analyzed_statically() {
    let dir = tempfile::tempdir().unwrap();

    // 1. Healthy bare SGLang launcher (python -m sglang.launch_server + --tp + narrow KV + parsers).
    let sglang_ok = dir.path().join("sglang-ok.sh");
    std::fs::write(
        &sglang_ok,
        "#!/usr/bin/env bash\n\
         exec python3 -m sglang.launch_server \\\n\
           --model-path /models/demo \\\n\
           --port 30000 \\\n\
           --tp 2 \\\n\
           --context-length 65536 \\\n\
           --max-running-requests 8 \\\n\
           --kv-cache-dtype fp8_e5m2 \\\n\
           --tool-call-parser qwen25 \\\n\
           --reasoning-parser deepseek-r1\n",
    )
    .unwrap();
    let rows = run(
        &sglang_ok,
        with(json!({
            "vision": false,
            "text_only_reason": "text-only demo",
            "server_port": 30000,
            "tool_parser": "qwen25",
            "reasoning_parser": "deepseek-r1",
            "concurrency": 4
        })),
    );
    assert_registered(&rows);
    for id in [
        "prefix-caching",
        "tool-call-parser",
        "reasoning-parser",
        "agent-capacity",
        "serving-port",
        "day0-kv-dtype",
        "day0-chunked-prefill",
        "day0-cuda-graphs",
        "day0-allreduce",
    ] {
        assert_eq!(status(&rows, id), Status::Pass, "{id}\n{}", show(&rows));
    }

    // 2. SGLang with disabled radix cache, eager mode, and no narrow KV flags failures/warnings.
    let sglang_bad = dir.path().join("sglang-bad.sh");
    std::fs::write(
        &sglang_bad,
        "#!/usr/bin/env bash\n\
         exec sglang serve --model-path /models/demo --disable-radix-cache --disable-cuda-graph --chunked-prefill-size -1\n",
    )
    .unwrap();
    let rows = run(
        &sglang_bad,
        with(json!({"vision": false, "text_only_reason": "text", "concurrency": 4, "day0_accept": {}})),
    );
    assert_registered(&rows);
    assert_eq!(status(&rows, "prefix-caching"), Status::Fail, "{}", show(&rows));
    assert_eq!(status(&rows, "tool-call-parser"), Status::Fail, "{}", show(&rows));
    assert_eq!(status(&rows, "agent-capacity"), Status::Warn, "{}", show(&rows));
    assert_eq!(status(&rows, "day0-kv-dtype"), Status::Warn, "{}", show(&rows));
    assert_eq!(status(&rows, "day0-chunked-prefill"), Status::Warn, "{}", show(&rows));
    assert_eq!(status(&rows, "day0-cuda-graphs"), Status::Warn, "{}", show(&rows));

    // 3. Healthy llama-server launcher using short flags (-c, -np, -ctk, -ctv, -kvu, --jinja, --mmproj).
    let llama_ok = dir.path().join("llama-ok.sh");
    std::fs::write(
        &llama_ok,
        "#!/usr/bin/env bash\n\
         exec llama-server -m /models/demo.gguf --mmproj /models/mmproj.gguf \\\n\
           -c 65536 -np 4 -kvu --jinja --reasoning-format deepseek \\\n\
           -ctk q8_0 -ctv q8_0 --port 8080\n",
    )
    .unwrap();
    let rows = run(
        &llama_ok,
        with(json!({
            "vision": true,
            "server_port": 8080,
            "reasoning_parser": "deepseek",
            "concurrency": 4
        })),
    );
    assert_registered(&rows);
    for id in [
        "vision-served",
        "prefix-caching",
        "tool-call-parser",
        "reasoning-parser",
        "agent-capacity",
        "serving-port",
        "day0-kv-dtype",
    ] {
        assert_eq!(status(&rows, id), Status::Pass, "{id}\n{}", show(&rows));
    }

    // 4. Dockerized llama-server missing --jinja, --mmproj (when vision expected), and quantized KV fails/warns.
    let llama_bad = dir.path().join("llama-bad.sh");
    std::fs::write(
        &llama_bad,
        "#!/usr/bin/env bash\n\
         exec docker run --rm -p 18080:8080 ghcr.io/ggml-org/llama.cpp:server \\\n\
           -m /models/demo.gguf -c 16384 -np 2 --no-cache-prompt\n",
    )
    .unwrap();
    let rows =
        run(&llama_bad, with(json!({"vision": true, "server_port": 18080, "concurrency": 4, "day0_accept": {}})));
    assert_registered(&rows);
    assert_eq!(status(&rows, "serving-port"), Status::Pass, "{}", show(&rows));
    assert_eq!(status(&rows, "vision-served"), Status::Fail, "{}", show(&rows));
    assert_eq!(status(&rows, "prefix-caching"), Status::Fail, "{}", show(&rows));
    assert_eq!(status(&rows, "tool-call-parser"), Status::Fail, "{}", show(&rows));
    assert_eq!(status(&rows, "agent-capacity"), Status::Fail, "{}", show(&rows));
    assert_eq!(status(&rows, "day0-kv-dtype"), Status::Warn, "{}", show(&rows));
}
