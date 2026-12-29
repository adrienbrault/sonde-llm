//! Fast CPU-only preflight, run before any serving daily is stopped: what the launcher will serve (inert analysis,
//! see [`launcher`]), what the client expects, and whether the profile's files are in place ([`fixtures`]). Nothing
//! is executed and no server is contacted.

mod day0;
pub mod fixtures;
pub mod launcher;

pub use day0::DAY0_ROWS;

use std::path::Path;

use regex::Regex;
use serde_json::Value;

use crate::schema::{Finding, Findings, Status, TargetProfile};
use launcher::{Analysis, Arg, Backend, Config, is_unresolved};

/// The client config a profile's client entry came from, so client rows point at the line to change.
#[derive(Debug, Clone, Copy)]
pub struct ClientSource<'a> {
    pub path: &'a Path,
    pub provider: &'a str,
    pub model: &'a str,
}

/// Every preflight row for `launcher` (a shell script or a JSON argv), the profile and an optional checkpoint
/// `config.json` (or its directory).
pub fn run_preflight(launcher: Option<&Path>, profile: &TargetProfile, checkpoint: Option<&Path>) -> Vec<Finding> {
    run_preflight_with(launcher, profile, checkpoint, None)
}

/// [`run_preflight`], with client rows located in the client config they came from.
pub fn run_preflight_with(
    launcher: Option<&Path>,
    profile: &TargetProfile,
    checkpoint: Option<&Path>,
    client: Option<ClientSource>,
) -> Vec<Finding> {
    let source = launcher.map(|path| {
        let name = path.display().to_string();
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string());
        (name, text)
    });
    run_preflight_source(source, profile, checkpoint, client)
}

/// [`run_preflight_with`] on a launcher read from standard input (`--launcher -`): the same rows, located at
/// `-:<line>`. The analyzer stays inert; it never runs the launcher whose argv was printed.
pub fn run_preflight_text_with(
    text: &str,
    profile: &TargetProfile,
    checkpoint: Option<&Path>,
    client: Option<ClientSource>,
) -> Vec<Finding> {
    run_preflight_source(Some(("-".to_string(), Ok(text.to_string()))), profile, checkpoint, client)
}

fn run_preflight_source(
    launcher: Option<(String, Result<String, String>)>,
    profile: &TargetProfile,
    checkpoint: Option<&Path>,
    client: Option<ClientSource>,
) -> Vec<Finding> {
    let mut f = Findings::new("preflight");
    let first_line = launcher.as_ref().map_or_else(|| format!("{}:1", profile.source), |(name, _)| format!("{name}:1"));
    let vision = expected_vision(&mut f, profile, checkpoint, &first_line);
    client_rows(&mut f, profile, vision, client);
    match launcher {
        Some((name, text)) => launcher_rows(&mut f, &name, text, profile, vision),
        None => {
            f.add("launcher-boundary", "N10", Status::Warn, "No launcher given: serving flags are not qualified")
                .at(first_line)
                .fix("Pass --launcher with the script or JSON argv that starts the server.");
        }
    }
    fixtures::run(&mut f, profile);
    f.items
}

/// The engine flags of the one configuration `launcher` (a shell script or a JSON argv) starts with the profile's
/// inputs, as written (`true` for a bare flag): what a release manifest records when no boot log names them. Err when
/// it does not parse, can start more than one configuration, delegates, or leaves any word unresolved.
pub fn served_flags(
    path: &Path,
    profile: &TargetProfile,
) -> Result<std::collections::BTreeMap<String, String>, String> {
    let name = path.display();
    let text = std::fs::read_to_string(path).map_err(|e| format!("launcher {name}: {e}"))?;
    let a = if text.trim_start().starts_with('[') {
        launcher::json_argv(&text).map(|c| Analysis { configs: vec![c], ..Analysis::default() })?
    } else {
        let inputs = launcher_inputs(profile)?;
        launcher::analyze(&text, &inputs).map_err(|e| format!("launcher {name}:{}: {}", e.line, e.message))?
    };
    if !a.unserved.is_empty() {
        let branches: Vec<String> = a.unserved.iter().map(|(line, why)| format!("line {line}: {why}")).collect();
        return Err(format!(
            "launcher {name} has unserved branch(es) ({}); pin the branch in profile.env before building a manifest",
            branches.join("; ")
        ));
    }
    let [cfg] = a.configs.as_slice() else {
        return Err(format!(
            "launcher {name} can start {} configurations with this profile; a manifest names one",
            a.configs.len()
        ));
    };
    if cfg.backend == Backend::Delegated {
        return Err(format!(
            "launcher {name} hands its settings to another launcher: build the manifest from that one"
        ));
    }
    if let Some((word, line)) = &cfg.unresolved {
        return Err(format!("launcher {name}:{line}: {word} is not known statically, so the flags are not either"));
    }
    if let Some((flag, (v, line))) = cfg.flags.iter().find(|(_, (v, _))| is_unresolved(v.text())) {
        return Err(format!("launcher {name}:{line}: {flag} {} is not known statically", v.text()));
    }
    Ok(cfg.flags.iter().map(|(k, (v, _))| (k.clone(), v.text().to_string())).collect())
}

fn checkpoint_config(path: &Path) -> Result<Value, String> {
    let file = if path.is_dir() { path.join("config.json") } else { path.to_path_buf() };
    let text = std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", file.display()))
}

/// The profile's (or client's) vision expectation, raised to true by a checkpoint that ships a vision tower unless the
/// profile is deliberately text-only.
fn expected_vision(f: &mut Findings, profile: &TargetProfile, checkpoint: Option<&Path>, at: &str) -> Option<bool> {
    let mut vision = profile.vision;
    if let Some(path) = checkpoint {
        match checkpoint_config(path) {
            Ok(cfg) => {
                let deliberate =
                    vision == Some(false) && profile.text_only_reason.as_deref().is_some_and(|r| !r.trim().is_empty());
                if cfg.get("vision_config").is_some() && !deliberate {
                    vision = Some(true);
                }
            }
            Err(e) => {
                f.add("vision-expectation", "N01", Status::Fail, format!("checkpoint config unreadable: {e}"))
                    .at(format!("{}:1", path.display()))
                    .fix("Pass the checkpoint's config.json or its directory.");
                return vision;
            }
        }
    }
    if vision.is_none() {
        f.add(
            "vision-expectation",
            "N01",
            Status::Warn,
            "Expected modality is unknown without a checkpoint config, a client entry or profile vision",
        )
        .at(at)
        .fix("Pass --checkpoint, a client config, or set profile vision.");
    }
    vision
}

fn tri(v: Option<bool>) -> &'static str {
    match v {
        Some(true) => "true",
        Some(false) => "false",
        None => "unknown",
    }
}

/// `path:line` of `key` in a YAML client config (the provider's block, then the model's entry for model keys).
fn client_location(profile: &TargetProfile, client: Option<ClientSource>, key: &str) -> String {
    let Some(src) = client else { return format!("{}:1", profile.source) };
    let path = src.path.display();
    let text = std::fs::read_to_string(src.path).unwrap_or_default();
    if text.trim_start().starts_with(['{', '[']) {
        return format!("{path}:1");
    }
    let lines: Vec<&str> = text.lines().collect();
    let header = format!("{}:", src.provider);
    let mut start = lines.iter().position(|l| l.trim() == header).unwrap_or(0);
    if matches!(key, "input" | "reasoningEfforts" | "contextWindow")
        && let Ok(id) = Regex::new(&format!(r"\bid:\s*{}\s*$", regex::escape(src.model)))
    {
        start = (start..lines.len()).find(|&i| id.is_match(lines[i])).unwrap_or(start);
    }
    let prefix = format!("{key}:");
    let line = (start..lines.len()).find(|&i| lines[i].trim_start().starts_with(&prefix)).map_or(start + 1, |i| i + 1);
    format!("{path}:{line}")
}

fn client_rows(f: &mut Findings, profile: &TargetProfile, vision: Option<bool>, src: Option<ClientSource>) {
    let Some(client) = &profile.client else { return };
    let at = |key: &str| client_location(profile, src, key);
    let images = client.input.iter().any(|x| x == "image");
    f.check(
        "client-images",
        "N01",
        images == (vision == Some(true)),
        format!("client images={images}; expected vision={}", tri(vision)),
    )
    .at(at("input"))
    .fix("Set the client input and the profile vision expectation to the intended modality.");
    f.check(
        "client-stream-usage",
        "N03",
        client.compat_true("supportsUsageInStreaming"),
        "client compat.supportsUsageInStreaming must be true",
    )
    .at(at("supportsUsageInStreaming"))
    .fix("Set the provider's compat.supportsUsageInStreaming: true; qualify with check.");
    let efforts = client.effort_values();
    match &profile.template_efforts {
        None => f
            .add("effort-template", "N05", Status::Warn, format!("Template support unverified for {efforts:?}"))
            .at(at("reasoningEfforts"))
            .fix("Declare template_efforts from the template and run check (it verifies them with /tokenize)."),
        Some(supported) => {
            let same = efforts.iter().collect::<std::collections::BTreeSet<_>>()
                == supported.iter().collect::<std::collections::BTreeSet<_>>();
            f.check(
                "effort-template",
                "N05",
                same,
                format!(
                    "client efforts={efforts:?}; template efforts={supported:?} (a declaration; check verifies it)"
                ),
            )
            .at(at("reasoningEfforts"))
            .fix("Align the client reasoningEfforts with the template's supported values.")
        }
    };
    if !efforts.is_empty() {
        f.check(
            "client-effort-compat",
            "N05",
            client.compat_true("supportsReasoningEffort"),
            "The client must forward reasoning_effort",
        )
        .at(at("supportsReasoningEffort"))
        .fix("Set compat.supportsReasoningEffort: true.");
    }
    if profile.thinking_budget.is_some() {
        f.check(
            "client-thinking-budget",
            "N06",
            client.compat_true("supportsThinkingTokenBudget"),
            "The profile sets a client thinking budget",
        )
        .at(at("supportsThinkingTokenBudget"))
        .fix("Align thinking_budget with the client's actual compatibility setting.");
    }
}

fn launcher_rows(
    f: &mut Findings,
    name: &str,
    text: Result<String, String>,
    profile: &TargetProfile,
    vision: Option<bool>,
) {
    let text = match text {
        Ok(t) => t,
        Err(e) => {
            f.add("launcher-boundary", "N10", Status::Fail, format!("launcher unreadable: {e}"))
                .at(format!("{name}:1"))
                .fix("Pass a readable launcher script or JSON argv.");
            return;
        }
    };
    let analysis = if text.trim_start().starts_with('[') {
        launcher::json_argv(&text).map(|c| Analysis { configs: vec![c], ..Analysis::default() }).map_err(|e| (1, e))
    } else {
        let inputs = match launcher_inputs(profile) {
            Ok(inputs) => inputs,
            Err(e) => {
                f.add("launcher-boundary", "N10", Status::Fail, e)
                    .at(format!("{}:1", profile.source))
                    .fix("Point the profile's sourced_files entry at a readable local copy of the sourced file.");
                fallback_rows(f, name, &text, profile, vision);
                return;
            }
        };
        launcher::analyze(&text, &inputs).map_err(|e| (e.line, e.message))
    };
    match analysis {
        Ok(a) => {
            let total = a.configs.len();
            for (i, cfg) in a.configs.iter().enumerate() {
                Branch { cfg, n: i + 1, total, launcher: name }.rows(f, profile, vision);
            }
            // What the profile answered for code that is not read, so a reader sees what the rows rest on.
            let answers: Vec<String> = a.assumed.iter().map(|(l, what)| format!("line {l}: {what}")).collect();
            let given = if answers.is_empty() {
                String::new()
            } else {
                format!(", given the profile's answers: {}", answers.join("; "))
            };
            // Every path that ends without a server this analysis follows, wherever it ends.
            for (line, why) in &a.unserved {
                f.add("launcher-boundary", "N10", Status::Warn, format!("{why}{given}")).at(format!("{name}:{line}")).fix(
                    "End every path in a serving command preflight follows, or exit non-zero; inline sourced files and functions or map them to local copies (sourced_files), declare helpers that start no server (launcher_commands), and run preflight on any delegated launcher.",
                );
            }
            if a.unserved.is_empty()
                && let Some((line, _)) = a.assumed.first()
            {
                f.add(
                    "launcher-boundary",
                    "N10",
                    Status::Pass,
                    format!("Every path ends in a serving command or an error exit{given}"),
                )
                .at(format!("{name}:{line}"))
                .fix("Correct the profile's launcher_commands or sourced_files if an answer above is wrong.");
            }
        }
        Err((line, e)) => {
            f.add("launcher-boundary", "N10", Status::Fail, format!("launcher does not parse: {e}"))
                .at(format!("{name}:{line}"))
                .fix("Fix the launcher syntax (bash -n) and rerun preflight.");
        }
    }
    fallback_rows(f, name, &text, profile, vision);
}

/// The profile's launcher inputs, with each `sourced_files` copy read (relative to the profile).
fn launcher_inputs(profile: &TargetProfile) -> Result<launcher::Inputs, String> {
    let mut sources = std::collections::BTreeMap::new();
    for (key, copy) in &profile.sourced_files {
        let path = profile.resolve(copy);
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("sourced_files {key}: {}: {e}", path.display()))?;
        sources.insert(key.clone(), (copy.display().to_string(), text));
    }
    Ok(launcher::Inputs {
        env: profile.env_strings(),
        delegated_env: profile.delegated_env.clone(),
        commands: profile.launcher_commands.clone(),
        sources,
    })
}

/// Profile-declared degraded modes (e.g. "fall back to text-only and keep serving"): a matching launcher line FAILs.
fn fallback_rows(f: &mut Findings, name: &str, text: &str, profile: &TargetProfile, vision: Option<bool>) {
    for p in profile.fallback_patterns.iter().filter(|p| !p.when_vision || vision == Some(true)) {
        let fix = "Fail closed: a degraded fallback must not report serving; qualify the final served state.";
        let re = match Regex::new(&p.pattern) {
            Ok(re) => re,
            Err(e) => {
                f.add("fallback", &p.need, Status::Fail, format!("fallback pattern is not a regex: {e}"))
                    .at(format!("{}:1", profile.source))
                    .fix("Fix the profile's fallback_patterns entry.");
                continue;
            }
        };
        let hit = text.lines().position(|l| !l.trim_start().starts_with('#') && re.is_match(l));
        match hit {
            Some(i) => f
                .add("fallback", &p.need, Status::Fail, format!("{} (matches /{}/)", p.detail, p.pattern))
                .at(format!("{name}:{}", i + 1)),
            None => f
                .add(
                    "fallback",
                    &p.need,
                    Status::Pass,
                    format!("No line matches the degraded-mode pattern /{}/", p.pattern),
                )
                .at(format!("{name}:1")),
        }
        .fix(fix);
    }
}

/// The rows of one captured configuration.
struct Branch<'a> {
    cfg: &'a Config,
    n: usize,
    total: usize,
    launcher: &'a str,
}

impl Branch<'_> {
    fn val(&self, key: &str) -> Option<&Arg> {
        self.cfg.flags.get(key).map(|(a, _)| a)
    }
    fn shown(&self, key: &str) -> String {
        self.val(key).map_or_else(|| "none".into(), |a| a.text().to_string())
    }
    fn enabled(&self, key: &str) -> bool {
        self.val(key).is_some_and(Arg::enabled)
    }
    /// An integer setting: -1 when absent (FAIL), None when present but not an integer (undecidable here).
    fn number(&self, key: &str) -> Option<i128> {
        match self.val(key) {
            None | Some(Arg::Bare) => Some(-1),
            Some(Arg::Value(v)) => v.trim().parse().ok(),
        }
    }
    fn location(&self, key: &str) -> String {
        let line = self
            .cfg
            .flags
            .get(key)
            .map_or_else(|| self.cfg.flags.values().map(|(_, l)| *l).min().unwrap_or(self.cfg.line), |(_, l)| *l);
        format!("{}:{line}", self.launcher)
    }
    fn id(&self, id: &str) -> String {
        if self.total == 1 { id.to_string() } else { format!("{id}.branch{}", self.n) }
    }

    /// One row over `keys`. A key with an unresolved value, or a missing key while some argv is unresolved, is WARN:
    /// the flag may hide in what could not be expanded. `verdict` None is WARN too.
    #[allow(clippy::too_many_arguments)]
    fn check(
        &self,
        f: &mut Findings,
        id: &str,
        need: &str,
        keys: &[&str],
        verdict: Option<Status>,
        detail: String,
        fix: &str,
    ) {
        // An unresolved trailing argv can carry a later, last-wins override for any flag the rows read.
        let unresolved = keys.iter().any(|k| self.val(k).is_some_and(|a| is_unresolved(a.text())))
            || (!keys.is_empty() && self.cfg.unresolved.is_some());
        let (status, detail) = if unresolved {
            (Status::Warn, format!("Unresolved branch/expansion; set profile.env: {detail}"))
        } else {
            (verdict.unwrap_or(Status::Warn), detail)
        };
        let key = keys.iter().find(|k| self.cfg.flags.contains_key(**k)).unwrap_or(&keys[0]);
        f.add(&self.id(id), need, status, detail).at(self.location(key)).fix(fix);
    }

    fn rows(&self, f: &mut Findings, profile: &TargetProfile, vision: Option<bool>) {
        if let Some((words, line)) = &self.cfg.unresolved {
            f.add(
                &self.id("unresolved-arguments"),
                "N10",
                Status::Warn,
                format!("Some serving argv expansions are unresolved: {words}"),
            )
            .at(format!("{}:{line}", self.launcher))
            .fix("Set the branch inputs in profile.env or simplify the launcher; no ambiguous flag qualifies.");
        }
        let (length, seqs, port) = match self.cfg.backend {
            Backend::Vllm => {
                self.vllm_rows(f, profile, vision);
                ("--max-model-len", "--max-num-seqs", "--port")
            }
            Backend::Sglang => {
                self.sglang_rows(f, profile, vision);
                ("--context-length", "--max-running-requests", "--port")
            }
            Backend::LlamaCpp => {
                self.llama_cpp_rows(f, profile, vision);
                ("--ctx-size", "--parallel", "--port")
            }
            Backend::Tabby => {
                self.tabby_rows(f, profile, vision);
                ("max_seq_len", "max_batch_size", "port")
            }
            Backend::Delegated => {
                let script = self.cfg.delegate.as_deref().unwrap_or("another launcher");
                f.add(
                    &self.id("launcher-boundary"),
                    "N10",
                    Status::Warn,
                    format!("Only the environment passed to the delegated launcher {script} is visible; its serving flags remain unqualified"),
                )
                .at(format!("{}:{}", self.launcher, self.cfg.line))
                .fix(
                    "Run preflight on the delegated launcher too: its own serving argv qualifies the flags. A \
                     launcher whose argv cannot be read statically implements --print-argv (print the final server \
                     argv as a JSON array and exit 0 without starting anything); pipe it: `<launcher> --print-argv | \
                     sonde-llm preflight --launcher - --profile <profile>`.",
                );
                ("max_seq_len", "max_batch_size", "port")
            }
        };
        if let Some(window) = profile.client_window() {
            let need = i128::from(window) + i128::from(profile.context_margin);
            let extra = if self.cfg.backend == Backend::LlamaCpp
                && self.number("--parallel").is_some_and(|p| p > 1)
                && !self.enabled("--kv-unified")
            {
                " (note: llama-server shares --ctx-size across --parallel slots unless --kv-unified is enabled)"
            } else {
                ""
            };
            self.check(
                f,
                "context-margin",
                "N09",
                &[length],
                self.number(length).map(|n| Status::from_ok(need <= n)),
                format!(
                    "client window {window} + margin {} <= server {}{extra}",
                    profile.context_margin,
                    self.shown(length)
                ),
                "Lower the client contextWindow or raise the qualified max model length; keep the prompt-estimate margin.",
            );
        }
        let seqs_verdict = if self.cfg.backend == Backend::Sglang && self.val(seqs).is_none() {
            // SGLang sizes running slots dynamically from KV memory when --max-running-requests is omitted.
            Some(Status::Warn)
        } else {
            self.number(seqs).map(|n| Status::from_ok(n >= i128::from(profile.concurrency)))
        };
        self.check(
            f,
            "agent-capacity",
            "N11",
            &[seqs],
            seqs_verdict,
            format!("configured slots={}; need={}", self.shown(seqs), profile.concurrency),
            "Set enough slots for the recipe's concurrent agents and qualify with check --replay.",
        );
        for (id, expected, what, fix) in [
            (
                "serving-port",
                profile.server_port,
                "expected port",
                "Align the listener with the profile's server_port.",
            ),
            (
                "dashboard-port",
                profile.dashboard_port,
                "declared dashboard port",
                "Point the dashboard at the actual backend listener (a gateway port may differ).",
            ),
        ] {
            if let Some(expected) = expected {
                // A listener read from a declared wrapper's command line names that declaration.
                let via = self.cfg.via.as_ref().map_or_else(String::new, |v| format!(" ({v})"));
                self.check(
                    f,
                    id,
                    "N10",
                    &[port],
                    self.number(port).map(|n| Status::from_ok(n == i128::from(expected))),
                    format!("listener {}{via}; {what} {expected}", self.shown(port)),
                    fix,
                );
            }
        }
    }

    fn vllm_rows(&self, f: &mut Findings, profile: &TargetProfile, vision: Option<bool>) {
        let text_only = self.enabled("--language-model-only");
        self.check(
            f,
            "vision-served",
            "N01",
            &["--language-model-only"],
            vision.map(|v| Status::from_ok(!text_only == v)),
            format!("vision served={}, expected={}", !text_only, tri(vision)),
            "Remove --language-model-only to serve the checkpoint's vision; a deliberate text-only recipe sets profile vision:false and text_only_reason.",
        );
        if vision == Some(true) {
            self.image_cap(f, profile);
        }
        let caching: Vec<&str> = ["--enable-prefix-caching", "--no-enable-prefix-caching"]
            .into_iter()
            .filter(|k| self.cfg.flags.contains_key(*k))
            .collect();
        self.check(
            f,
            "prefix-caching",
            "N04",
            if caching.is_empty() { &["--enable-prefix-caching"] } else { &caching },
            Some(Status::from_ok(
                self.enabled("--enable-prefix-caching") && self.val("--no-enable-prefix-caching").is_none(),
            )),
            "Explicit prefix caching required".into(),
            "Pass --enable-prefix-caching and remove --no-enable-prefix-caching.",
        );
        self.check(
            f,
            "cached-token-usage",
            "N03",
            &["--enable-prompt-tokens-details"],
            Some(Status::from_ok(self.enabled("--enable-prompt-tokens-details"))),
            "cached_tokens must reach the client".into(),
            "Pass --enable-prompt-tokens-details.",
        );
        for (id, key, expected, need) in [
            ("tool-call-parser", "--tool-call-parser", &profile.tool_parser, "N08"),
            ("reasoning-parser", "--reasoning-parser", &profile.reasoning_parser, "N07"),
        ] {
            let ok = self.val(key).is_some_and(|a| expected.as_deref().is_none_or(|e| a.text() == e));
            self.check(
                f,
                id,
                need,
                &[key],
                Some(Status::from_ok(ok)),
                format!(
                    "{key}={}; expected={}",
                    self.shown(key),
                    expected.as_deref().unwrap_or("an explicit declaration")
                ),
                &format!("Declare the template-matching {key}."),
            );
        }
        self.check(
            f,
            "auto-tools",
            "N08",
            &["--enable-auto-tool-choice"],
            Some(Status::from_ok(self.enabled("--enable-auto-tool-choice"))),
            "Automatic tool selection must be enabled".into(),
            "Pass --enable-auto-tool-choice.",
        );
        self.day0_vllm(f, profile);
    }

    /// The cap must exceed min_images: the live check sends min_images + 1 images.
    fn image_cap(&self, f: &mut Findings, profile: &TargetProfile) {
        let need = profile.min_images;
        let raw = self.val("--limit-mm-per-prompt");
        // None: no flag (or no image key), so the engine/processor default decides.
        let images: Option<Option<u64>> = match raw {
            None => None,
            Some(Arg::Bare) => Some(None),
            Some(Arg::Value(v)) => match serde_json::from_str::<Value>(v) {
                Ok(Value::Object(o)) => {
                    o.get("image").map(|x| x.as_u64().or_else(|| x.get("count").and_then(Value::as_u64)))
                }
                _ => Some(None),
            },
        };
        let (verdict, cap) = match images {
            // Without the flag only a stated limit above the need is evidence; anything else stays WARN.
            None => match profile.unflagged_image_limit {
                Some(l) if l > need => (Status::Pass, format!("no flag, stated effective limit {l}")),
                Some(l) => (Status::Warn, format!("no flag, stated effective limit {l}")),
                None => {
                    (Status::Warn, "no flag, effective engine/processor limit unknown (unflagged_image_limit)".into())
                }
            },
            Some(Some(n)) => (Status::from_ok(n > u64::from(need)), n.to_string()),
            Some(None) => (Status::Fail, format!("unreadable ({})", raw.map_or("", Arg::text))),
        };
        self.check(
            f,
            "image-history-cap",
            "N02",
            &["--limit-mm-per-prompt"],
            Some(verdict),
            format!("image cap={cap}; must exceed min_images={need}"),
            &format!(
                "Set --limit-mm-per-prompt '{{\"image\":{}}}' or higher; without the flag, state the verified engine/processor limit as profile unflagged_image_limit.",
                need + 1
            ),
        );
    }

    fn tabby_rows(&self, f: &mut Findings, profile: &TargetProfile, vision: Option<bool>) {
        let is_true = |k: &str| self.val(k).is_some_and(|a| a.text().eq_ignore_ascii_case("true"));
        self.check(
            f,
            "vision-served",
            "N01",
            &["vision"],
            vision.map(|v| Status::from_ok(is_true("vision") == v)),
            format!("TabbyAPI vision={}; expected={}", self.shown("vision"), tri(vision)),
            "Set model.vision: true when images are needed.",
        );
        self.check(
            f,
            "reasoning-parser",
            "N07",
            &["reasoning"],
            Some(Status::from_ok(is_true("reasoning"))),
            "TabbyAPI reasoning separation".into(),
            "Set model.reasoning: true.",
        );
        let format = self.val("tool_format").map(Arg::text).unwrap_or_default();
        self.check(
            f,
            "tool-call-parser",
            "N08",
            &["tool_format"],
            Some(Status::from_ok(!format.is_empty() && profile.tool_parser.as_deref().is_none_or(|p| p == format))),
            format!("TabbyAPI tool_format={}", self.shown("tool_format")),
            "Set the template-matching model.tool_format.",
        );
        // TabbyAPI has no launcher flags for these: only check and replay can show them.
        let runtime = [
            (vision == Some(true), "image-history-cap", "N02", "image cap"),
            (true, "cached-token-usage", "N03", "cached-token telemetry"),
            (true, "prefix-caching", "N04", "prefix reuse"),
        ];
        for (_, id, need, what) in runtime.into_iter().filter(|r| r.0) {
            f.add(
                &self.id(id),
                need,
                // Nothing in the launcher can show it: SKIP, so a strict preflight can pass; check covers it.
                Status::Skip,
                format!("TabbyAPI {what} is not a launcher setting; needs live/replay evidence"),
            )
            .at(self.location("vision"))
            .fix("Run `sonde-llm check --replay` against the listener.");
        }
        self.day0_tabby(f, profile);
    }

    fn sglang_rows(&self, f: &mut Findings, profile: &TargetProfile, vision: Option<bool>) {
        let text_only = self.enabled("--language-only");
        self.check(
            f,
            "vision-served",
            "N01",
            &["--language-only"],
            vision.map(|v| Status::from_ok(!text_only == v)),
            format!("SGLang vision served={}, expected={}", !text_only, tri(vision)),
            "Serve a multimodal checkpoint without --language-only; for a text-only recipe set profile vision:false and text_only_reason.",
        );
        let radix_disabled = self.enabled("--disable-radix-cache");
        self.check(
            f,
            "prefix-caching",
            "N04",
            &["--disable-radix-cache"],
            Some(Status::from_ok(!radix_disabled)),
            if radix_disabled {
                "SGLang RadixAttention prefix caching disabled (--disable-radix-cache)".into()
            } else {
                "SGLang RadixAttention prefix caching enabled (default)".into()
            },
            "Remove --disable-radix-cache so multi-turn agent prefixes stay cached.",
        );
        f.add(
            &self.id("cached-token-usage"),
            "N03",
            Status::Skip,
            "SGLang reports prompt_tokens_details.cached_tokens automatically when RadixAttention is active; verify with live check",
        )
        .at(self.location("--model-path"))
        .fix("Run `sonde-llm check --replay` against the listener.");
        for (id, key, expected, need) in [
            ("tool-call-parser", "--tool-call-parser", &profile.tool_parser, "N08"),
            ("reasoning-parser", "--reasoning-parser", &profile.reasoning_parser, "N07"),
        ] {
            let ok = self.val(key).is_some_and(|a| expected.as_deref().is_none_or(|e| a.text() == e));
            self.check(
                f,
                id,
                need,
                &[key],
                Some(Status::from_ok(ok)),
                format!(
                    "SGLang {key}={}; expected={}",
                    self.shown(key),
                    expected.as_deref().unwrap_or("an explicit declaration")
                ),
                &format!("Declare the template-matching {key}."),
            );
        }
        self.day0_sglang(f, profile);
    }

    fn llama_cpp_rows(&self, f: &mut Findings, profile: &TargetProfile, vision: Option<bool>) {
        let has_mmproj = self.val("--mmproj").is_some_and(Arg::enabled);
        self.check(
            f,
            "vision-served",
            "N01",
            &["--mmproj"],
            vision.map(|v| Status::from_ok(has_mmproj == v)),
            format!("llama-server --mmproj={}; expected vision={}", self.shown("--mmproj"), tri(vision)),
            "Pass --mmproj <mmproj.gguf> to serve vision, or set profile vision:false and text_only_reason for text-only.",
        );
        let cache_off =
            self.enabled("--no-cache-prompt") || self.val("--cache-reuse").is_some_and(|a| a.text().trim() == "0");
        self.check(
            f,
            "prefix-caching",
            "N04",
            &["--no-cache-prompt", "--cache-reuse"],
            Some(Status::from_ok(!cache_off)),
            if cache_off {
                "llama-server slot prompt caching disabled (--no-cache-prompt or --cache-reuse 0)".into()
            } else {
                "llama-server slot prompt caching enabled (default)".into()
            },
            "Remove --no-cache-prompt and keep --cache-reuse positive so follow-up turns reuse KV slots.",
        );
        f.add(
            &self.id("cached-token-usage"),
            "N03",
            Status::Skip,
            "llama-server cached_tokens telemetry is verified live by check",
        )
        .at(self.location("--model"))
        .fix("Run `sonde-llm check --replay` against the listener.");
        self.check(
            f,
            "tool-call-parser",
            "N08",
            &["--jinja"],
            Some(Status::from_ok(self.enabled("--jinja"))),
            format!("llama-server --jinja={}", self.shown("--jinja")),
            "Pass --jinja so llama-server uses the GGUF chat template for native OpenAI tool calling.",
        );
        let rf = self.val("--reasoning-format").map(Arg::text);
        let rf_ok = match (&profile.reasoning_parser, rf) {
            (Some(exp), Some(got)) => got == exp,
            (Some(_), None) => false,
            (None, Some(got)) => !got.eq_ignore_ascii_case("none"),
            (None, None) => false,
        };
        let rf_verdict =
            if profile.reasoning_parser.is_none() && rf.is_none() { Status::Warn } else { Status::from_ok(rf_ok) };
        self.check(
            f,
            "reasoning-parser",
            "N07",
            &["--reasoning-format"],
            Some(rf_verdict),
            format!(
                "llama-server --reasoning-format={}; expected={}",
                self.shown("--reasoning-format"),
                profile.reasoning_parser.as_deref().unwrap_or("explicit (e.g. deepseek or auto)")
            ),
            "Pass --reasoning-format (e.g. deepseek or auto) for models with reasoning separation.",
        );
        self.day0_llama_cpp(f, profile);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn served_flags_refuses_launcher_with_unserved_branch() {
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("serve.sh");
        // Undecided branch: one arm serves vllm, the other arm exits 0 without starting any server.
        std::fs::write(&script, "if [ -f /etc/unknown ]; then\n  vllm serve /m --port 8000\nelse\n  echo noop\nfi\n")
            .unwrap();
        let err = served_flags(&script, &TargetProfile::default()).unwrap_err();
        assert!(err.contains("unserved branch"), "{err}");
    }
}
