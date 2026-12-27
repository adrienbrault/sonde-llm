//! Typed contracts: findings, gate reports and the target profile.
//!
//! Everything a run produces is a [`Finding`] with a need ID (see `NEEDS.md`), a status, a location
//! and a fix. A report's overall status is never better than its worst finding: WARN is never printed
//! as PASS, and missing coverage is FAIL or WARN, never PASS.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub const TOOL_NAME: &str = "sonde-llm";
pub const TOOL_VERSION: &str = env!("CARGO_PKG_VERSION");
/// The exact build (`build.rs`): the short commit, `-dirty` with uncommitted changes to the binary's inputs, a
/// builder's `SONDE_LLM_BUILD`, or `unknown`.
pub const TOOL_BUILD: &str = env!("SONDE_LLM_BUILD");
/// `--version`: the crate version and the build.
pub const LONG_VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), " (", env!("SONDE_LLM_BUILD"), ")");

/// Generation ceiling when neither the profile nor a client config declares one: room for a thinking model's
/// reasoning plus a visible answer (probes cap themselves further, e.g. long_max_tokens).
pub const DEFAULT_MAX_TOKENS: u64 = 8192;

/// Outcome of one check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Status {
    Pass,
    Skip,
    Warn,
    Fail,
}

impl Status {
    pub fn from_ok(ok: bool) -> Self {
        if ok { Status::Pass } else { Status::Fail }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Pass => "PASS",
            Status::Skip => "SKIP",
            Status::Warn => "WARN",
            Status::Fail => "FAIL",
        }
    }
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One check result. `location` is `file:line` for static findings and `runtime` for API findings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Finding {
    pub layer: String,
    pub id: String,
    pub need: String,
    pub status: Status,
    pub location: String,
    pub detail: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub fix: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<Value>,
}

/// Collects findings for one layer.
#[derive(Debug, Clone, Default)]
pub struct Findings {
    pub layer: String,
    pub items: Vec<Finding>,
}

impl Findings {
    pub fn new(layer: &str) -> Self {
        Findings { layer: layer.to_string(), items: Vec::new() }
    }

    pub fn add(&mut self, id: &str, need: &str, status: Status, detail: impl Into<String>) -> &mut Finding {
        self.items.push(Finding {
            layer: self.layer.clone(),
            id: id.to_string(),
            need: need.to_string(),
            status,
            location: "runtime".to_string(),
            detail: detail.into(),
            fix: String::new(),
            metrics: None,
        });
        self.items.last_mut().expect("just pushed")
    }

    pub fn check(&mut self, id: &str, need: &str, ok: bool, detail: impl Into<String>) -> &mut Finding {
        self.add(id, need, Status::from_ok(ok), detail)
    }

    pub fn extend(&mut self, other: Vec<Finding>) {
        self.items.extend(other);
    }
}

impl Finding {
    pub fn fix(&mut self, fix: impl Into<String>) -> &mut Self {
        self.fix = fix.into();
        self
    }
    pub fn at(&mut self, location: impl Into<String>) -> &mut Self {
        self.location = location.into();
        self
    }
    pub fn metrics(&mut self, metrics: Value) -> &mut Self {
        if !metrics.is_null() {
            self.metrics = Some(metrics);
        }
        self
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counts {
    pub pass: usize,
    pub fail: usize,
    pub warn: usize,
    pub skip: usize,
}

impl Counts {
    pub fn of(findings: &[Finding]) -> Self {
        Self::of_iter(findings.iter())
    }
    fn of_iter<'a>(findings: impl Iterator<Item = &'a Finding>) -> Self {
        let mut c = Counts::default();
        for f in findings {
            match f.status {
                Status::Pass => c.pass += 1,
                Status::Fail => c.fail += 1,
                Status::Warn => c.warn += 1,
                Status::Skip => c.skip += 1,
            }
        }
        c
    }
    /// FAIL if any FAIL; WARN if any WARN; PASS only with at least one PASS and nothing worse.
    pub fn overall(&self) -> Status {
        if self.fail > 0 || (self.pass == 0 && self.warn == 0) {
            Status::Fail
        } else if self.warn > 0 {
            Status::Warn
        } else {
            Status::Pass
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolInfo {
    pub name: String,
    pub version: String,
}

impl Default for ToolInfo {
    fn default() -> Self {
        ToolInfo { name: TOOL_NAME.into(), version: TOOL_VERSION.into() }
    }
}

/// The `command` of a `gate --smoke` report: a broken-boot check, never the gate evidence a receipt needs.
pub const SMOKE_COMMAND: &str = "gate --smoke";

/// `gate.json` / `check --json-out`: the structured result of one or more layers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateReport {
    pub schema: String,
    pub tool: ToolInfo,
    pub command: String,
    pub status: Status,
    pub strict: bool,
    pub counts: Counts,
    /// The counts per need category (needs.json), in registry order; categories without rows are left out.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub by_category: Vec<CategoryCounts>,
    pub elapsed_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub findings: Vec<Finding>,
}

/// One need category's row counts in a [`GateReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoryCounts {
    pub category: String,
    #[serde(flatten)]
    pub counts: Counts,
}

impl CategoryCounts {
    /// Each category's counts, in registry order, for the categories that have rows.
    pub fn of(findings: &[Finding]) -> Vec<Self> {
        crate::needs::order()
            .filter_map(|cat| {
                let mut rows = findings.iter().filter(|f| crate::needs::category(&f.need) == cat).peekable();
                rows.peek().is_some().then(|| CategoryCounts { category: cat.into(), counts: Counts::of_iter(rows) })
            })
            .collect()
    }
}

impl GateReport {
    pub fn new(command: &str, findings: Vec<Finding>, elapsed_s: f64, strict: bool, model: Option<String>) -> Self {
        let counts = Counts::of(&findings);
        GateReport {
            schema: "sonde-llm/gate/v1".into(),
            tool: ToolInfo::default(),
            command: command.into(),
            status: counts.overall(),
            strict,
            counts,
            by_category: CategoryCounts::of(&findings),
            elapsed_s: (elapsed_s * 1000.0).round() / 1000.0,
            model,
            findings,
        }
    }

    /// 0 = PASS (or WARN without --strict), 1 = FAIL (or WARN under --strict).
    pub fn exit_code(&self) -> i32 {
        match self.status {
            Status::Fail => 1,
            Status::Warn if self.strict => 1,
            _ => 0,
        }
    }

    /// Replaces a finding matching `(layer, id)` (or appends it if absent) and recomputes `counts`, `by_category`,
    /// and `status`.
    pub fn replace_finding(&mut self, replacement: Finding) {
        if let Some(existing) =
            self.findings.iter_mut().find(|f| f.layer == replacement.layer && f.id == replacement.id)
        {
            *existing = replacement;
        } else {
            self.findings.push(replacement);
        }
        self.counts = Counts::of(&self.findings);
        self.status = self.counts.overall();
        self.by_category = CategoryCounts::of(&self.findings);
    }

    /// Terminal checklist: one line per finding, the fix under every non-PASS line.
    pub fn terminal(&self) -> String {
        let mut out = String::new();
        for x in &self.findings {
            out.push_str(&format!(
                "{:4} [{}/{}] {} {}: {}\n",
                x.status,
                x.layer,
                x.id,
                x.need,
                x.location,
                x.detail.replace('\n', "\n     ")
            ));
            if x.status != Status::Pass && !x.fix.is_empty() {
                out.push_str(&format!("     fix: {}\n", x.fix));
            }
            if let Some(m) = &x.metrics
                && x.layer != "preflight"
            {
                let s = serde_json::to_string(m).unwrap_or_default();
                let s: String = s.chars().take(600).collect();
                out.push_str(&format!("     {s}\n"));
            }
        }
        if !self.by_category.is_empty() {
            let groups: Vec<String> = self
                .by_category
                .iter()
                .map(|g| {
                    let c = &g.counts;
                    let parts: Vec<String> = [(c.pass, "pass"), (c.fail, "fail"), (c.warn, "warn"), (c.skip, "skip")]
                        .iter()
                        .filter(|(n, _)| *n > 0)
                        .map(|(n, s)| format!("{n} {s}"))
                        .collect();
                    format!("{} {}", g.category, parts.join(" "))
                })
                .collect();
            out.push_str(&format!("by category: {}\n", groups.join(" | ")));
        }
        let c = &self.counts;
        // A smoke run says so on the line people read: it is never the full gate.
        let smoke = if self.command == SMOKE_COMMAND { ", smoke: not the full gate" } else { "" };
        out.push_str(&format!(
            "{}: {} pass, {} fail, {} warn, {} skip ({}s{smoke})\n",
            self.status, c.pass, c.fail, c.warn, c.skip, self.elapsed_s
        ));
        out
    }
}

/// Error for invalid local input (exit code 2).
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct ConfigError(pub String);

pub fn config_err(msg: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(ConfigError(msg.into()))
}

// ---------------------------------------------------------------------------------------------
// Target profile
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum HistoryRule {
    All,
    #[default]
    AfterLastUser,
    ToolTurns,
    None,
}

impl HistoryRule {
    pub fn as_str(self) -> &'static str {
        match self {
            HistoryRule::All => "all",
            HistoryRule::AfterLastUser => "after_last_user",
            HistoryRule::ToolTurns => "tool_turns",
            HistoryRule::None => "none",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EffortTransport {
    #[default]
    TopLevel,
    ChatTemplateKwargs,
}

/// A client's model entry (the providers/models JSON shape used by OpenAI-compatible coding-agent clients).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClientEntry {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub input: Vec<String>,
    #[serde(default)]
    pub context_window: Option<u64>,
    #[serde(default)]
    pub max_tokens: Option<u64>,
    #[serde(default)]
    pub reasoning: Option<Value>,
    #[serde(default)]
    pub reasoning_efforts: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    pub compat: Map<String, Value>,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

impl ClientEntry {
    pub fn compat_true(&self, key: &str) -> bool {
        self.compat.get(key) == Some(&Value::Bool(true))
    }
    /// Wire effort values in declaration order.
    pub fn effort_values(&self) -> Vec<String> {
        self.reasoning_efforts.as_ref().map(|m| m.values().map(value_string).collect()).unwrap_or_default()
    }
}

/// The exact request shape of the client whose history N13 checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClientRequest {
    /// The client streams its chat requests (most coding agents do).
    #[serde(default = "yes")]
    pub stream: bool,
    /// Extra top-level fields the client sends on every chat request (e.g. reasoning_effort).
    #[serde(default)]
    pub extra: Map<String, Value>,
    /// The client itself sends `return_token_ids: true` (then IDs are part of the contract).
    #[serde(default)]
    pub return_token_ids: bool,
}

impl Default for ClientRequest {
    fn default() -> Self {
        ClientRequest { stream: true, extra: Map::new(), return_token_ids: false }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fixture {
    pub path: PathBuf,
    #[serde(default)]
    pub sha256: Option<String>,
}

/// A launcher text that means "serving continues in a degraded mode"; matching it is a FAIL.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FallbackPattern {
    pub pattern: String,
    pub need: String,
    pub detail: String,
    /// Only applies when the profile requires vision.
    #[serde(default)]
    pub when_vision: bool,
}

/// N14/N15 thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CliffConfig {
    /// Long-request prompt tokens. Default: max(262,144 + 4,096, 50 % of max_model_len), capped by the window.
    pub long_tokens: Option<u64>,
    /// Fraction of max_model_len used when long_tokens is not set.
    pub long_fraction: f64,
    /// Aggregate decode with one long stream must stay >= min_ratio x the short baseline.
    pub min_ratio: f64,
    /// Prompt tokens of each short request.
    pub short_tokens: u64,
    /// Tokens generated by every measured stream.
    pub decode_tokens: u64,
    /// Cold prefill injected during decode (N15).
    pub prefill_tokens: u64,
    /// N15: p99 gap between decode frames while the prefill runs.
    pub itl_p99_max_ms: f64,
    /// N15: any single gap above this is a stall.
    pub stall_s: f64,
    /// Extra request fields for cliff/bench requests (e.g. {"ignore_eos": true} on vLLM).
    pub request: Map<String, Value>,
    /// Seconds allowed for one long-context request (cold prefill).
    pub long_timeout_s: f64,
    /// Wall-clock budget of the whole cliff layer.
    pub budget_s: f64,
    /// N04 at depth: resending N14's long prompt must reach its first token within this fraction of the cold TTFT.
    pub deep_warm_ttft_ratio: f64,
    /// N04 at depth: and within this many seconds, when set.
    pub deep_warm_ttft_max_s: Option<f64>,
    /// N15 prefill-contention: the cold prefill's prompt tokens, capped by the window.
    pub contention_prefill_tokens: u64,
    /// N15 prefill-contention: the lowest accepted ratio of one decode stream's pace during that prefill to its pace
    /// before it. Declared, a lower ratio fails; absent, a ratio under 0.5 warns.
    pub prefill_contention_min: Option<f64>,
}

impl Default for CliffConfig {
    fn default() -> Self {
        CliffConfig {
            long_tokens: None,
            long_fraction: 0.5,
            min_ratio: 0.5,
            short_tokens: 1024,
            decode_tokens: 256,
            prefill_tokens: 32768,
            itl_p99_max_ms: 2000.0,
            stall_s: 10.0,
            request: Map::new(),
            long_timeout_s: 600.0,
            budget_s: 600.0,
            deep_warm_ttft_ratio: 0.5,
            deep_warm_ttft_max_s: None,
            contention_prefill_tokens: 61440,
            prefill_contention_min: None,
        }
    }
}

/// `--behaviour`: the opt-in concurrent behaviour probes, each run beside its concurrency-1 control. Sizes are small by
/// default so the layer stays short; an absent threshold reports instead of enforcing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct BehaviourConfig {
    /// Wall-clock budget of the behaviour layer.
    pub budget_s: f64,
    /// Extra fields on every behaviour chat request (e.g. reasoning turned off).
    pub request: Map<String, Value>,
    pub count: CountConfig,
    pub two_turn: TwoTurnConfig,
    pub decode_prefill: DecodePrefillConfig,
    pub repeat: RepeatConfig,
}

impl Default for BehaviourConfig {
    fn default() -> Self {
        BehaviourConfig {
            budget_s: 300.0,
            request: Map::new(),
            count: CountConfig::default(),
            two_turn: TwoTurnConfig::default(),
            decode_prefill: DecodePrefillConfig::default(),
            repeat: RepeatConfig::default(),
        }
    }
}

/// N20 `count-churn`: long exact counts while short requests start and end around them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CountConfig {
    /// Counting streams decoding at once.
    pub streams: u32,
    /// Each stream counts from 1 to this number, one per line.
    pub numbers: u32,
    /// Workers that keep sending short requests while the counts decode.
    pub churn: u32,
    /// The fewest streams that must count exactly, in the concurrent run and in its control; absent, any miss warns.
    pub min_exact: Option<u32>,
}

impl Default for CountConfig {
    fn default() -> Self {
        CountConfig { streams: 4, numbers: 200, churn: 2, min_exact: None }
    }
}

/// N21 `two-turn-replay`: a follow-up that resends turn 1's generated token IDs, from the cache and cold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct TwoTurnConfig {
    /// Conversations at once.
    pub streams: u32,
    /// Turn 1's token cap: its count runs past it, so the follow-up resends a count cut short. Raise it past the
    /// engine's cache block (a recurrent-state checkpoint interval can be thousands of tokens).
    pub turn1_tokens: u64,
    /// Tokens of the follow-up, sent from the cache and cold.
    pub turn2_tokens: u64,
    /// The fewest streams whose follow-up must be equal cached and cold, in each run; absent, any difference warns.
    pub min_equal: Option<u32>,
    /// The largest accepted |logprob| difference between the cached and cold follow-ups; absent, reported only.
    pub max_drift: Option<f64>,
}

impl Default for TwoTurnConfig {
    fn default() -> Self {
        TwoTurnConfig { streams: 4, turn1_tokens: 1024, turn2_tokens: 32, min_equal: None, max_drift: None }
    }
}

/// N22 `decode-prefill`: greedy generations scored teacher-forced by the same server.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct DecodePrefillConfig {
    /// Generations at once.
    pub requests: u32,
    /// Tokens each generation decodes at most.
    pub max_tokens: u64,
    /// The lowest accepted share of generated tokens that are the prefill's argmax; absent, under 0.9 warns.
    pub min_agreement: Option<f64>,
    /// The highest accepted mean |decode - prefill| logprob, in nats; absent, over 0.1 warns.
    pub max_mean_drift: Option<f64>,
    /// The highest accepted single |decode - prefill| logprob, in nats; absent, reported only.
    pub max_drift: Option<f64>,
}

impl Default for DecodePrefillConfig {
    fn default() -> Self {
        DecodePrefillConfig { requests: 4, max_tokens: 128, min_agreement: None, max_mean_drift: None, max_drift: None }
    }
}

/// N23 `greedy-repeat`: one greedy prompt repeated in sequence, then repeated beside other greedy streams.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct RepeatConfig {
    /// Sends of the fixed greedy prompt, in each run.
    pub rounds: u32,
    /// Streams decoding together in the loaded run: the prompt and its distractors.
    pub streams: u32,
    /// The fewest rounds whose digest equals the run's first, in either run; absent, a difference warns.
    pub min_identical: Option<u32>,
}

impl Default for RepeatConfig {
    fn default() -> Self {
        RepeatConfig { rounds: 3, streams: 4, min_identical: None }
    }
}

impl BehaviourConfig {
    fn validate(&self) -> Result<(), String> {
        if !(self.budget_s.is_finite() && self.budget_s > 0.0) {
            return Err("behaviour.budget_s must be a positive finite number".into());
        }
        let set = ["temperature", "logprobs", "top_logprobs", "prompt_logprobs", "cache_salt"];
        if let Some(k) = self.request.keys().find(|k| set.contains(&k.as_str())) {
            return Err(format!("behaviour.request must not set {k}: the probes set it themselves"));
        }
        // Fields that make greedy decode differ from the argmax, end an answer early or return several choices.
        let unfit = [
            "n",
            "best_of",
            "stop",
            "stop_token_ids",
            "min_tokens",
            "ignore_eos",
            "logit_bias",
            "repetition_penalty",
            "frequency_penalty",
            "presence_penalty",
        ];
        if let Some(k) = self.request.keys().find(|k| unfit.contains(&k.as_str())) {
            return Err(format!(
                "behaviour.request must not set {k}: the probes compare greedy, whole, single answers"
            ));
        }
        let c = &self.count;
        if !(2..=64).contains(&c.streams) || c.churn > 64 || c.numbers == 0 {
            return Err("behaviour.count needs streams in 2..64, churn in 0..64 and numbers above 0".into());
        }
        if c.min_exact.is_some_and(|m| m > c.streams) {
            return Err("behaviour.count.min_exact must not exceed behaviour.count.streams".into());
        }
        let t = &self.two_turn;
        if !(2..=64).contains(&t.streams) || t.turn1_tokens < 16 || t.turn2_tokens == 0 {
            return Err(
                "behaviour.two_turn needs streams in 2..64, turn1_tokens of 16 or more and turn2_tokens above 0".into(),
            );
        }
        if t.min_equal.is_some_and(|m| m > t.streams) {
            return Err("behaviour.two_turn.min_equal must not exceed behaviour.two_turn.streams".into());
        }
        if t.max_drift.is_some_and(|d| !(d.is_finite() && d >= 0.0)) {
            return Err("behaviour.two_turn.max_drift must be a finite number of nats, at least 0".into());
        }
        let d = &self.decode_prefill;
        if !(2..=64).contains(&d.requests) || d.max_tokens == 0 {
            return Err("behaviour.decode_prefill needs requests in 2..64 and max_tokens above 0".into());
        }
        if d.min_agreement.is_some_and(|a| !(0.0..=1.0).contains(&a)) {
            return Err("behaviour.decode_prefill.min_agreement must be a fraction in [0, 1]".into());
        }
        for (name, v) in [("max_mean_drift", d.max_mean_drift), ("max_drift", d.max_drift)] {
            if v.is_some_and(|v| !(v.is_finite() && v >= 0.0)) {
                return Err(format!("behaviour.decode_prefill.{name} must be a finite number of nats, at least 0"));
            }
        }
        let r = &self.repeat;
        if !(2..=64).contains(&r.rounds) || !(2..=64).contains(&r.streams) {
            return Err("behaviour.repeat needs rounds and streams in 2..64".into());
        }
        if r.min_identical.is_some_and(|m| !(2..=r.rounds).contains(&m)) {
            return Err("behaviour.repeat.min_identical must be between 2 and behaviour.repeat.rounds".into());
        }
        Ok(())
    }
}

/// N18: the Anthropic Messages route a Claude Code client would use.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct AnthropicConfig {
    /// The route under the server root.
    pub path: String,
    /// Sent as `anthropic-version`.
    pub version: String,
    /// The model reasons: `messages-thinking` requires a thinking block. False for a model without reasoning.
    pub thinking: bool,
    /// Tokens of the system prompt `messages-cache-read` sends twice.
    pub cache_tokens: u64,
}

impl Default for AnthropicConfig {
    fn default() -> Self {
        AnthropicConfig {
            path: "/v1/messages".into(),
            version: "2023-06-01".into(),
            thinking: true,
            cache_tokens: 4096,
        }
    }
}

/// Swap growth (MiB) `host-memory` allows when a profile omits `telemetry.swap_warn_mib`.
pub const DEFAULT_SWAP_WARN_MIB: u64 = 64;

/// N16 invariants.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct TelemetryConfig {
    /// Prometheus endpoint; default `<server root>/metrics`.
    pub metrics_url: Option<String>,
    /// The `model_name` label the server's metrics carry, when the tested name is an alias; default the model.
    pub metrics_model: Option<String>,
    pub max_preemptions: u64,
    /// Minimum prefix-cache hit rate over the probe window, when the server exports it.
    pub cache_hit_floor: Option<f64>,
    /// Query nvidia-smi on this machine.
    pub nvidia_smi: bool,
    pub min_free_mib: u64,
    /// Read the kernel log for NVIDIA Xid events since the run started.
    pub xid_check: bool,
    /// Prepended to nvidia-smi, journalctl and the /proc/meminfo read, e.g. ["ssh", "gpu-host"] for a server on
    /// another machine.
    pub command_prefix: Vec<String>,
    /// Read the host's /proc/meminfo before and after the cliff: available RAM and swap use (row `host-memory`).
    pub host_memory: bool,
    /// With host_memory: the least available RAM (MiB) the host may have after the cliff.
    pub min_host_available_mib: Option<u64>,
    /// Swap growth during the cliff, in MiB, above which `host-memory` warns. Absent means 64. `0` warns on any
    /// growth, which is what a little idle swap trips.
    pub swap_warn_mib: Option<u64>,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        TelemetryConfig {
            metrics_url: None,
            metrics_model: None,
            max_preemptions: 0,
            cache_hit_floor: None,
            nvidia_smi: false,
            min_free_mib: 1024,
            xid_check: false,
            command_prefix: Vec::new(),
            host_memory: false,
            min_host_available_mib: None,
            swap_warn_mib: None,
        }
    }
}

impl TelemetryConfig {
    /// MiB of swap growth `host-memory` allows. Absent means [`DEFAULT_SWAP_WARN_MIB`]; `0` warns on any growth.
    pub fn swap_warn_limit(&self) -> u64 {
        self.swap_warn_mib.unwrap_or(DEFAULT_SWAP_WARN_MIB)
    }
}

/// A KV tier that keeps cached prefixes across a server restart (a persistent cache tier). `check --tier-seed` and
/// `check --tier-verify` probe it around the restart the operator performs.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct KvTierConfig {
    /// Declared: a seeded prefix the tier did not keep across the restart fails `tier-persist`; absent, it warns.
    pub persist: bool,
}

/// Benchmark workload sizes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct BenchConfig {
    /// Spec-Bench-style JSONL (`{"category", "turns": [...]}` or `{"category", "prompt"}`); built-in prompts otherwise.
    pub dataset: Option<PathBuf>,
    /// The dataset's name in a receipt's `prompt_set.id`; default its path as written in the profile.
    pub dataset_id: Option<String>,
    /// Requests of the floor@c1 cell.
    pub floor_requests_c1: usize,
    /// Requests of every other floor cell, floor-long included.
    pub floor_requests: usize,
    pub floor_max_tokens: u64,
    /// Fresh (uncached) prefix tokens on every floor request.
    pub floor_prefix_tokens: u64,
    /// Cached deep-context tokens for `floor-deep@c1` (default 131,072 = 128K, capped inside the served window;
    /// `0` disables `floor-deep@c1`).
    pub floor_deep_tokens: u64,
    /// Requests of the `floor-deep@c1` cell (default 8).
    pub floor_deep_requests: usize,
    /// Prompt categories kept for floor cells (`None`: defaults to `["writing", "reasoning"]` when present in the
    /// dataset, avoiding high-acceptance code/extraction skew; `Some([])`: keep every category in the dataset).
    pub floor_categories: Option<Vec<String>>,
    /// Cached code prompt of the ceiling cells (capped by the window).
    pub code_ctx_tokens: u64,
    /// Tokens generated by each ceiling request.
    pub code_gen_tokens: u64,
    /// Ceiling passes per level: ceiling@c1 sends this many requests, ceiling@c{max} this many per slot.
    pub ceiling_rounds: usize,
    /// Cold prompt tokens of each prefill repetition (capped by the window); used as the ramp cap when the served
    /// window is unknown, or as the single cold prefill length when `prefill_ramp` is `[]`.
    pub prefill_tokens: u64,
    /// Target token depths for the chained prefill ramp (`None`: default 2× geometric ramp from 4K up to ~95 % of the
    /// served window; `Some([])`: legacy single-length cold prefill cell; `Some([...])`: explicit depths).
    pub prefill_ramp: Option<Vec<u64>>,
    /// Tokens decoded at each prefill-ramp rung to measure prose/reasoning decode speed at depth (default 256;
    /// `0` or `1` measures prefill only with `max_tokens = 1`).
    pub prefill_decode_tokens: u64,
    /// The floor-long stream's prompt; default as cliff.long_tokens (past 256K + 4K or cliff.long_fraction of
    /// the window, capped by it).
    pub long_ctx_tokens: Option<u64>,
    /// Extra request fields for every bench request, applied after cliff.request (e.g. reasoning_effort).
    pub request: Map<String, Value>,
    /// Greedy reference digest for the determinism check, naming its evidence: `token_ids:sha256:…` or
    /// `text:sha256:…` (as a receipt records it). A reference of another kind is reported as not comparable.
    pub reference_digest: Option<String>,
    /// Why greedy output may differ between identical requests on this engine (kernels that are not batch-invariant,
    /// say). Set, a repeat or reference that differs is WARN with this reason, not FAIL, and the receipt records it.
    pub determinism_advisory: Option<String>,
    /// Concurrency levels for floor and ceiling cells.
    pub concurrency: Vec<u32>,
    /// Optional concurrency levels for sampled floor cells (`sampled@c*`, empty by default).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sampled_concurrency: Vec<u32>,
    /// Extra request fields for `sampled@c*` cells (defaults to `temperature=1.0, top_p=0.95` when omitted).
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub sampled_request: Map<String, Value>,
    /// `bench --mode sweep`: the adaptive concurrency curve.
    pub sweep: SweepConfig,
    /// A request field set to each bench request's own `max_tokens` (e.g. `min_tokens`), for servers that ignore
    /// `ignore_eos`: a fixed value in `request` cannot follow each request's length. The cliff streams a row closes
    /// itself (N14's long stream, N15's decode streams) carry it too, so they cannot end before their window does.
    pub length_field: Option<String>,
    /// The paired rule that decides a comparison per shape.
    pub verdict: VerdictConfig,
    /// `sonde-llm measure`: the shapes one block measures, in this order.
    pub shapes: Vec<ShapeConfig>,
    /// A pass's steady window opens at the latest stream's `skip_steps`-th output frame, so every stream is past its
    /// start before a step counts.
    pub skip_steps: usize,
    /// Ask for usage on every streamed frame (vLLM's `stream_options.continuous_usage_stats`), which makes a pass's
    /// tokens per step exact over its steady window; a server that ignores it leaves the whole-request ratio.
    pub continuous_usage: bool,
    /// Opt-in built-in diverse real-world workloads (Python code, Rust code, stochastic prose, tool calling)
    /// appended to `bench` receipts and `compare` tables.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub run_workloads: bool,
    /// Custom diverse workloads for `bench --workloads`; non-empty implies running these instead of the built-in 4.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub workloads: Vec<WorkloadCaseConfig>,
    /// Optional measured DRAM / unified memory bandwidth (GB/s) for decode roofline annotation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dram_bandwidth_gbs: Option<f64>,
    /// Optional active weight bytes streamed per decode step (GB) for decode roofline annotation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_bytes_gb: Option<f64>,
}

fn d_workload_max_tokens() -> u64 {
    512
}

/// One diverse single-stream workload entry under `bench.workloads`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkloadCaseConfig {
    /// Stable slug, e.g. `python_code_greedy`, `prose_stochastic`, `tool_calling_greedy`.
    pub id: String,
    /// Optional category tag (`code`, `prose`, `tools`, `custom`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// User prompt text.
    pub prompt: String,
    #[serde(default = "d_workload_max_tokens")]
    pub max_tokens: u64,
    #[serde(default)]
    pub temperature: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    /// Optional OpenAI function-calling tool definitions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<Value>,
    /// Extra request fields for this workload.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub request: Map<String, Value>,
}

/// What fills a shape's context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentKind {
    /// Filler notes, then a dataset prompt (the floor cells' content).
    Prose,
    /// Synthetic code to continue (the ceiling cells' content, where speculative decoding accepts the most).
    Code,
}

/// Execution mode of a `bench.shapes` entry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShapeKind {
    /// Standard synchronized steady-state decode shape.
    #[default]
    Steady,
    /// Holds `concurrency` cached decode streams while injecting repeated warm-append prefill requests, measuring
    /// append TTFT, background decode pace (median across all observed reps), and first-token top-k logprob KL.
    WarmAppendContention,
}

impl ShapeKind {
    pub fn is_steady(&self) -> bool {
        *self == ShapeKind::Steady
    }
}

/// One shape of `sonde-llm measure`: c streams on c distinct prompts, each `context_tokens` of `content` long,
/// forced to `answer_tokens`; one untimed warm-up pass, then `passes` timed ones per block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShapeConfig {
    /// Stable key, e.g. `decode@c4`: blocks pair shapes by it.
    pub id: String,
    /// Shape execution kind (default `steady`); omitted when steady so existing `shapes_sha256` digests are unchanged.
    #[serde(default, skip_serializing_if = "ShapeKind::is_steady")]
    pub kind: ShapeKind,
    pub concurrency: u32,
    /// Context before the task, sized with the server's tokenizer.
    pub context_tokens: u64,
    pub content: ContentKind,
    /// `max_tokens` of every timed request, forced through `bench.length_field` or the request extras' ignore_eos.
    #[serde(default = "d_answer_tokens")]
    pub answer_tokens: u64,
    /// Timed passes per block; a shape whose passes vary more needs more of them.
    #[serde(default = "d_passes")]
    pub passes: usize,
    /// Extra request fields for this shape, applied after `bench.request`.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub request: Map<String, Value>,
    /// For `warm_append_contention`: new tokens appended on top of the cached prefix per injection (default 256).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub append_tokens: Option<u64>,
    /// For `warm_append_contention`: number of warm-append injections per pass (default 3, range 1..=32).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub append_reps: Option<usize>,
    /// For `warm_append_contention`: max allowed forward KL (nats) on the injected append's first-token top-k
    /// logprobs against the idle reference (default 0.05).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_kl: Option<f64>,
    /// For `warm_append_contention`: top-k logprobs requested on the injected append's first token (default 5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<u32>,
}

fn d_answer_tokens() -> u64 {
    1024
}
fn d_passes() -> usize {
    4
}

impl BenchConfig {
    fn validate_shapes(&self) -> Result<(), String> {
        if self.skip_steps == 0 {
            return Err("bench.skip_steps must be at least 1".into());
        }
        match (&self.dataset, &self.dataset_id) {
            (None, Some(_)) => return Err("bench.dataset_id names no dataset: set bench.dataset too".into()),
            (Some(_), Some(id)) if id.trim().is_empty() => {
                return Err("bench.dataset_id must be non-empty".into());
            }
            _ => {}
        }
        let mut ids = std::collections::BTreeSet::new();
        for s in &self.shapes {
            let id = &s.id;
            if id.trim().is_empty() || !ids.insert(id.as_str()) {
                return Err(format!("bench.shapes: shape id {id:?} is empty or repeated"));
            }
            if !(1..=256).contains(&s.concurrency) {
                return Err(format!("bench.shapes.{id}: concurrency must be in 1..256"));
            }
            if s.answer_tokens <= self.skip_steps as u64 {
                return Err(format!("bench.shapes.{id}: answer_tokens must exceed bench.skip_steps"));
            }
            if !(2..=64).contains(&s.passes) {
                return Err(format!("bench.shapes.{id}: passes must be in 2..64"));
            }
            if let Some(k) =
                s.request.keys().find(|k| RESERVED.contains(&k.as_str()) || k.as_str() == "return_token_ids")
            {
                return Err(format!("bench.shapes.{id}.request must not set the reserved field {k}"));
            }
            if s.append_tokens == Some(0) {
                return Err(format!("bench.shapes.{id}.append_tokens must be at least 1"));
            }
            if s.append_reps.is_some_and(|r| !(1..=32).contains(&r)) {
                return Err(format!("bench.shapes.{id}.append_reps must be in 1..=32"));
            }
            if s.max_kl.is_some_and(|k| !(k.is_finite() && k >= 0.0)) {
                return Err(format!("bench.shapes.{id}.max_kl must be a finite number >= 0"));
            }
            if s.top_logprobs.is_some_and(|k| !(2..=20).contains(&k)) {
                return Err(format!("bench.shapes.{id}.top_logprobs must be in 2..=20"));
            }
        }
        if self.dram_bandwidth_gbs.is_some_and(|v| !v.is_finite() || v <= 0.0) {
            return Err("bench.dram_bandwidth_gbs must be a positive finite number".into());
        }
        if self.active_bytes_gb.is_some_and(|v| !v.is_finite() || v <= 0.0) {
            return Err("bench.active_bytes_gb must be a positive finite number".into());
        }
        let mut wl_ids = std::collections::BTreeSet::new();
        for w in &self.workloads {
            if w.id.trim().is_empty() || !wl_ids.insert(w.id.as_str()) {
                return Err(format!("bench.workloads: workload id {:?} is empty or repeated", w.id));
            }
            if w.prompt.trim().is_empty() {
                return Err(format!("bench.workloads.{}: prompt must be non-empty", w.id));
            }
            if w.max_tokens == 0 {
                return Err(format!("bench.workloads.{}: max_tokens must be at least 1", w.id));
            }
            if !w.temperature.is_finite() || w.temperature < 0.0 {
                return Err(format!("bench.workloads.{}: temperature must be finite and >= 0", w.id));
            }
            if w.top_p.is_some_and(|p| !p.is_finite() || p <= 0.0 || p > 1.0) {
                return Err(format!("bench.workloads.{}: top_p must be in (0, 1]", w.id));
            }
            if let Some(k) =
                w.request.keys().find(|k| RESERVED.contains(&k.as_str()) || k.as_str() == "return_token_ids")
            {
                return Err(format!("bench.workloads.{}.request must not set the reserved field {k}", w.id));
            }
        }
        Ok(())
    }
}

/// The margin a regression guard reads at unless the rule names its own: end-to-end runs of a server with adaptive
/// speculative decoding resolve a few percent, not one.
pub const GUARD_MARGIN: f64 = 0.04;

/// The paired sequential rule (see `stats::rule`): after each block pair from `min_pairs` to `max_pairs`, a shape is
/// a gain, a regression, flat within its margin, or undecided. Every key names a shape of `bench.shapes`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "VerdictKeys")]
pub struct VerdictConfig {
    /// The largest slowdown still called flat, as a log ratio of the deciding statistic (0.01 ≈ 1 %; under `guard`,
    /// `GUARD_MARGIN` when absent).
    pub margin: f64,
    /// Each one-sided error (a gain called on no change, flat called at the margin) over all looks.
    pub alpha: f64,
    /// The first look, in block pairs.
    pub min_pairs: usize,
    /// The last look: a shape still undecided there is the owner's call.
    pub max_pairs: usize,
    /// Margin overrides by shape id.
    pub shape_margins: BTreeMap<String, f64>,
    /// By shape id, how much two boots of one build differ: its upper bound joins the half-width when the arms are
    /// different boots, and such a comparison needs one for every shape (a missing floor would claim zero).
    pub boot_floors: BTreeMap<String, BootFloor>,
    /// Shapes named before the data on which PASS needs a gain (on any one of them), not only no regression. Each
    /// keeps looking after a first flat (`stats::rule::Rule::seeking_gain`); every other shape freezes at its first
    /// decision.
    pub gain_shapes: Vec<String>,
    /// A regression guard rather than a flatness proof (see `bench::verdict`). Serialized only when set, so blocks
    /// measured before the key existed keep their rule hash.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub guard: bool,
}

/// `bench.verdict` as written, where an absent `margin` can still be told apart: the guard's default differs.
#[derive(Deserialize)]
#[serde(deny_unknown_fields, default)]
struct VerdictKeys {
    #[serde(deserialize_with = "present")]
    margin: Option<f64>,
    alpha: f64,
    min_pairs: usize,
    max_pairs: usize,
    shape_margins: BTreeMap<String, f64>,
    boot_floors: BTreeMap<String, BootFloor>,
    gain_shapes: Vec<String>,
    guard: bool,
}

/// A key that is present, so `null` is refused as before rather than read as absent.
fn present<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
    f64::deserialize(d).map(Some)
}

impl Default for VerdictKeys {
    fn default() -> Self {
        let d = VerdictConfig::default();
        VerdictKeys {
            margin: None,
            alpha: d.alpha,
            min_pairs: d.min_pairs,
            max_pairs: d.max_pairs,
            shape_margins: d.shape_margins,
            boot_floors: d.boot_floors,
            gain_shapes: d.gain_shapes,
            guard: d.guard,
        }
    }
}

impl From<VerdictKeys> for VerdictConfig {
    fn from(k: VerdictKeys) -> Self {
        let flat = VerdictConfig::default().margin;
        VerdictConfig {
            margin: k.margin.unwrap_or(if k.guard { GUARD_MARGIN } else { flat }),
            alpha: k.alpha,
            min_pairs: k.min_pairs,
            max_pairs: k.max_pairs,
            shape_margins: k.shape_margins,
            boot_floors: k.boot_floors,
            gain_shapes: k.gain_shapes,
            guard: k.guard,
        }
    }
}

/// A boot floor with the evidence behind it. The rule uses its one-sided 95 % upper confidence bound
/// (`stats::rule::floor_upper_bound`), never the estimate: three boots inflate it 4.4 ×.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BootFloor {
    /// Standard deviation of ln(boot j / boot i) between two boots of one build, as a log ratio: √2 × the standard
    /// deviation of the boots' mean log speeds, measured with the same seed and block layout as a comparison, pass
    /// noise kept in. Only that raw spread of boot means is a scaled χ² whose bound holds: subtracting the pass noise
    /// first leaves an estimate the bound understates, badly when the calibration boots ran few passes each.
    pub sd: f64,
    /// Boots it was estimated from (boots − 1 degrees of freedom), at least 2.
    pub boots: usize,
    /// What the floor was calibrated on. Serialized only when set, so profiles and blocks written before it existed
    /// keep their rule hash; both `plan` and cross-boot `verdict` enforce it when present, and `plan` reads a floor
    /// without it as unbound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<FloorCalibration>,
}

/// A boot floor's binding. `plan` matches the first five keys against the shape's required binding and only names the
/// rest when they differ, so a tool rebuild or another seed does not invalidate a floor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FloorCalibration {
    /// The statistic whose per-boot mean log the floor's `sd` was taken over.
    pub statistic: crate::bench::verdict::Statistic,
    pub class: crate::bench::receipt::ChangeClass,
    /// sha256 of this shape's definition with `skip_steps` and `continuous_usage` (a one-boot-per-arm `plan` prints
    /// the one each shape needs), so a profile listing a subset of the shapes keeps the floor.
    pub shape_sha256: String,
    /// The base build the boots ran: its served model and image digest.
    pub model: String,
    pub image_digest: String,
    /// Provenance: the build that measured the boots, their seed, blocks per boot, and the sha256 of the sorted
    /// sha256s of the calibrating block files.
    pub tool_build: String,
    pub seed: String,
    pub blocks: usize,
    pub blocks_sha256: String,
}

impl Default for VerdictConfig {
    fn default() -> Self {
        VerdictConfig {
            margin: 0.01,
            alpha: 0.05,
            min_pairs: 3,
            max_pairs: 12,
            shape_margins: BTreeMap::new(),
            boot_floors: BTreeMap::new(),
            gain_shapes: Vec::new(),
            guard: false,
        }
    }
}

impl VerdictConfig {
    /// The settings themselves, and every key against the shape ids: a mistyped id would silently fall back to the
    /// default margin, or to no floor and no gain.
    pub fn validate(&self, shapes: &[&str]) -> Result<(), String> {
        let fraction = |v: f64| v.is_finite() && v > 0.0 && v < 0.5;
        if !fraction(self.margin) {
            return Err("bench.verdict.margin must be a log ratio in (0, 0.5)".into());
        }
        if let Some((shape, v)) = self.shape_margins.iter().find(|(_, v)| !fraction(**v)) {
            return Err(format!("bench.verdict.shape_margins.{shape:?} must be in (0, 0.5), not {v}"));
        }
        if let Some((shape, f)) = self.boot_floors.iter().find(|(_, f)| !fraction(f.sd) || f.boots < 2) {
            return Err(format!(
                // The text the derived Debug printed before the floor could carry a binding.
                "bench.verdict.boot_floors.{shape:?} needs an sd in (0, 0.5) and at least 2 boots, not BootFloor {{ sd: \
                 {:?}, boots: {} }}",
                f.sd, f.boots
            ));
        }
        let bad = |c: &FloorCalibration| {
            c.blocks == 0
                || [&c.shape_sha256, &c.model, &c.image_digest, &c.tool_build, &c.seed, &c.blocks_sha256]
                    .iter()
                    .any(|v| v.trim().is_empty())
        };
        if let Some((shape, _)) = self.boot_floors.iter().find(|(_, f)| f.calibration.as_ref().is_some_and(bad)) {
            return Err(format!(
                "bench.verdict.boot_floors.{shape:?}.calibration needs every key non-empty and blocks >= 1"
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        if let Some(dup) = self.gain_shapes.iter().find(|s| !seen.insert(s.as_str())) {
            return Err(format!("bench.verdict.gain_shapes names {dup:?} twice"));
        }
        let keys = self.shape_margins.keys().map(|k| ("shape_margins", k));
        let keys = keys.chain(self.boot_floors.keys().map(|k| ("boot_floors", k)));
        if let Some((field, k)) =
            keys.chain(self.gain_shapes.iter().map(|k| ("gain_shapes", k))).find(|(_, k)| !shapes.contains(&k.as_str()))
        {
            return Err(format!(
                "bench.verdict.{field} names {k:?}, which is no shape of bench.shapes ({})",
                if shapes.is_empty() { "none listed".to_string() } else { shapes.join(", ") }
            ));
        }
        if crate::stats::rule::alpha_look(self.min_pairs, self.max_pairs, self.alpha).is_none() {
            let list = |f: fn((usize, usize, f64)) -> f64| {
                let mut v: Vec<f64> = crate::stats::rule::calibrated().map(f).collect();
                v.sort_by(f64::total_cmp);
                v.dedup();
                v.iter().map(f64::to_string).collect::<Vec<_>>().join(", ")
            };
            return Err(format!(
                "bench.verdict: no calibrated per-look level for min_pairs {}, max_pairs {}, alpha {}; calibrated: \
                 min_pairs {{{}}}, max_pairs {{{}}}, alpha {{{}}}",
                self.min_pairs,
                self.max_pairs,
                self.alpha,
                list(|c| c.0 as f64),
                list(|c| c.1 as f64),
                list(|c| c.2),
            ));
        }
        Ok(())
    }

    /// The rule for one shape: its margin, and across boots the upper bound of its boot floor.
    pub fn rule(&self, shape: &str, different_boots: bool) -> Result<crate::stats::rule::Rule, String> {
        let margin = self.shape_margins.get(shape).copied().unwrap_or(self.margin);
        let floor = match (different_boots, self.boot_floors.get(shape)) {
            (false, _) => 0.0,
            (true, Some(f)) => crate::stats::rule::floor_upper_bound(f.sd, f.boots)?,
            (true, None) => {
                return Err(format!("bench.verdict.boot_floors has no floor for shape {shape:?}, needed across boots"));
            }
        };
        crate::stats::rule::Rule::new(margin, self.alpha, self.min_pairs, self.max_pairs, floor)
    }

    /// One line per shape whose boot floor alone fills its margin: across boots, an unchanged build can never be
    /// called flat there, so the shape needs both arms in one boot (or a floor from more boots).
    pub fn never_flat(&self) -> Vec<String> {
        self.boot_floors
            .iter()
            .filter_map(|(shape, f)| {
                let rule = self.rule(shape, true).ok()?;
                rule.never_flat().then(|| {
                    format!(
                        "{shape}: its boot floor ({:.2} % from {} boots, {:.2} % as the 95 % bound) times z at the \
                         per-look level ({:.2}) reaches its {:.2} % margin: across boots an unchanged build can never \
                         be called flat there; compare it inside one boot",
                        f.sd * 100.0,
                        f.boots,
                        rule.boot_floor() * 100.0,
                        rule.floor_z(),
                        rule.margin() * 100.0
                    )
                })
            })
            .collect()
    }
}

/// One closed loop that adds streams level by level, measures each level until its throughput settles, and stops at
/// the first level that no longer pays (see README "Concurrency sweep").
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct SweepConfig {
    /// Concurrency levels, climbed in order (increasing); the last one is the cap.
    pub levels: Vec<u32>,
    /// `max_tokens` of every sweep request: short answers, so a request lasts seconds and a window holds several.
    pub max_tokens: u64,
    /// Seconds after every stream of a level produced output before its window opens.
    pub settle_s: f64,
    /// Shortest batch: a window is cut into equal batches, each at least this long and at least the level's median
    /// request duration, and settles once three or more of them agree.
    pub sub_window_s: f64,
    /// A level's window lasts at least this long...
    pub window_min_s: f64,
    /// ...and at most this long, settled or not.
    pub window_max_s: f64,
    /// Settled: the relative standard error of the window's batch throughputs is at most this.
    pub rse: f64,
    /// A level whose throughput gains less than this fraction over the previous one is saturated.
    pub min_gain: f64,
    /// Stop when the per-stream decode p50 falls below this (tok/s).
    pub min_stream_tok_s: Option<f64>,
    /// Stop when the TTFT p90 of a level's requests exceeds this (seconds).
    pub ttft_p90_max_s: Option<f64>,
}

impl Default for SweepConfig {
    fn default() -> Self {
        SweepConfig {
            levels: vec![1, 2, 4, 8, 12, 16, 24, 32, 48, 64],
            max_tokens: 256,
            settle_s: 3.0,
            sub_window_s: 2.0,
            window_min_s: 15.0,
            window_max_s: 60.0,
            rse: 0.03,
            min_gain: 0.05,
            min_stream_tok_s: None,
            ttft_p90_max_s: None,
        }
    }
}

impl SweepConfig {
    fn validate(&self) -> Result<(), String> {
        let l = &self.levels;
        if l.is_empty() || l.iter().any(|&c| c == 0 || c > 256) || l.windows(2).any(|w| w[0] >= w[1]) {
            return Err("bench.sweep.levels must list increasing levels in 1..256".into());
        }
        if self.max_tokens < 2 {
            return Err("bench.sweep.max_tokens must be at least 2 (a decode rate needs two output frames)".into());
        }
        for (name, v) in [
            ("sub_window_s", self.sub_window_s),
            ("window_min_s", self.window_min_s),
            ("window_max_s", self.window_max_s),
            ("min_stream_tok_s", self.min_stream_tok_s.unwrap_or(1.0)),
            ("ttft_p90_max_s", self.ttft_p90_max_s.unwrap_or(1.0)),
        ] {
            if !(v.is_finite() && v > 0.0) {
                return Err(format!("bench.sweep.{name} must be a positive finite number"));
            }
        }
        if !(self.settle_s.is_finite() && self.settle_s >= 0.0) {
            return Err("bench.sweep.settle_s must be a finite number >= 0".into());
        }
        if self.window_max_s < self.window_min_s || self.window_max_s < 3.0 * self.sub_window_s {
            return Err("bench.sweep.window_max_s must be at least window_min_s and three sub_window_s".into());
        }
        if !(self.rse > 0.0 && self.rse < 1.0) {
            return Err("bench.sweep.rse must be in (0, 1)".into());
        }
        if !(0.0..1.0).contains(&self.min_gain) {
            return Err("bench.sweep.min_gain must be in [0, 1)".into());
        }
        Ok(())
    }
}

impl Default for BenchConfig {
    fn default() -> Self {
        BenchConfig {
            dataset: None,
            dataset_id: None,
            floor_requests_c1: 36,
            floor_requests: 120,
            floor_max_tokens: 1024,
            floor_prefix_tokens: 2048,
            floor_deep_tokens: 131_072,
            floor_deep_requests: 8,
            floor_categories: None,
            code_ctx_tokens: 65536,
            code_gen_tokens: 8192,
            ceiling_rounds: 2,
            prefill_tokens: 65536,
            prefill_ramp: None,
            prefill_decode_tokens: 256,
            long_ctx_tokens: None,
            request: Map::new(),
            reference_digest: None,
            determinism_advisory: None,
            concurrency: vec![1, 4, 8],
            sampled_concurrency: Vec::new(),
            sampled_request: Map::new(),
            sweep: SweepConfig::default(),
            length_field: None,
            verdict: VerdictConfig::default(),
            shapes: Vec::new(),
            skip_steps: 16,
            continuous_usage: false,
            run_workloads: false,
            workloads: Vec::new(),
            dram_bandwidth_gbs: None,
            active_bytes_gb: None,
        }
    }
}

fn yes() -> bool {
    true
}
fn d_min_images() -> u32 {
    32
}
fn d_context_margin() -> u64 {
    16384
}
fn d_history_field() -> String {
    "reasoning_content".into()
}
fn d_history_budget() -> f64 {
    30.0
}
fn d_budget_field() -> String {
    "thinking_token_budget".into()
}
fn d_concurrency() -> u32 {
    4
}
fn d_replay_images() -> u32 {
    5
}
fn d_replay_context() -> u64 {
    102_400
}
fn d_cache_records() -> u32 {
    700
}
fn d_cache_ratio() -> f64 {
    0.7
}
fn d_effort_max() -> u64 {
    2048
}
fn d_long_max() -> u64 {
    4096
}
fn d_replay_max() -> u64 {
    1024
}
fn d_live_budget() -> f64 {
    120.0
}
fn d_replay_budget() -> f64 {
    300.0
}
fn d_deep_timeout() -> f64 {
    300.0
}
fn d_code_timeout() -> f64 {
    5.0
}
fn d_read_timeout() -> f64 {
    30.0
}

/// Per-recipe requirements. Every field is optional; see README "Target profiles".
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetProfile {
    #[serde(default, rename = "$schema", skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<Value>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub vision: Option<bool>,
    #[serde(default)]
    pub text_only_reason: Option<String>,
    #[serde(default = "d_min_images")]
    pub min_images: u32,
    #[serde(default)]
    pub unflagged_image_limit: Option<u32>,
    /// Exact launcher branch inputs; ambient process env is never read.
    #[serde(default)]
    pub env: BTreeMap<String, Value>,
    #[serde(default = "d_context_margin")]
    pub context_margin: u64,
    #[serde(default)]
    pub context_window: Option<u64>,
    #[serde(default)]
    pub client: Option<ClientEntry>,
    #[serde(default)]
    pub template_efforts: Option<Vec<String>>,
    #[serde(default)]
    pub tool_parser: Option<String>,
    #[serde(default)]
    pub reasoning_parser: Option<String>,
    #[serde(default)]
    pub reasoning_history: Option<HistoryRule>,
    #[serde(default)]
    pub reasoning_history_reason: Option<String>,
    #[serde(default = "d_history_field")]
    pub reasoning_history_field: String,
    #[serde(default = "d_history_budget")]
    pub reasoning_history_budget_s: f64,
    #[serde(default)]
    pub efforts: Vec<String>,
    #[serde(default)]
    pub effort_aliases: Vec<Vec<String>>,
    #[serde(default)]
    pub effort_transport: EffortTransport,
    #[serde(default)]
    pub thinking_budget: Option<u64>,
    #[serde(default = "d_budget_field")]
    pub thinking_budget_field: String,
    #[serde(default)]
    pub max_tokens: Option<u64>,
    #[serde(default = "d_concurrency")]
    pub concurrency: u32,
    #[serde(default)]
    pub server_port: Option<u16>,
    /// The listener's host when it is not loopback: a raw-tier session corpus is replayed only to a loopback host or
    /// this one, on `server_port`.
    #[serde(default)]
    pub server_host: Option<String>,
    #[serde(default)]
    pub dashboard_port: Option<u16>,
    #[serde(default = "d_replay_images")]
    pub replay_images: u32,
    #[serde(default = "d_replay_context")]
    pub replay_context_tokens: u64,
    #[serde(default = "d_cache_records")]
    pub cache_records: u32,
    #[serde(default = "d_cache_ratio")]
    pub cache_ttft_ratio: f64,
    /// N04: a short turn appended over a cached prefix must reach its first token within this fraction of the cold
    /// prefill's TTFT. Absent, `cache_ttft_ratio` applies.
    #[serde(default)]
    pub cache_append_ttft_ratio: Option<f64>,
    #[serde(default = "d_effort_max")]
    pub effort_max_tokens: u64,
    #[serde(default = "d_long_max")]
    pub long_max_tokens: u64,
    #[serde(default = "d_replay_max")]
    pub replay_max_tokens: u64,
    /// N04: the share of an agent's follow-up turns that must read the whole prefix (`cached_tokens` at least 0.9 x the
    /// previous prompt). Declared, fewer fail, and `unreported` counts as not full; absent, the classes are reported.
    #[serde(default)]
    pub replay_cache_full_floor: Option<f64>,
    #[serde(default)]
    pub cache_request: Map<String, Value>,
    /// N19: the prefix-cache probe's warm output must equal its cold output on token IDs (a row of its own).
    #[serde(default)]
    pub cache_identity_gate: bool,
    /// N19: the largest accepted |Δ logprob| over the positions the cold and warm sends share, in nats. Declaring
    /// it opts the identity row in and fails a larger gap or a pair without logprobs; absent, the gap is reported.
    #[serde(default)]
    pub cache_max_drift: Option<f64>,
    #[serde(default)]
    pub effort_request: Map<String, Value>,
    #[serde(default)]
    pub long_request: Map<String, Value>,
    #[serde(default)]
    pub replay_request: Map<String, Value>,
    #[serde(default)]
    pub client_request: ClientRequest,
    #[serde(default = "d_live_budget")]
    pub live_budget_s: f64,
    #[serde(default = "d_replay_budget")]
    pub replay_budget_s: f64,
    #[serde(default = "d_deep_timeout")]
    pub deep_context_timeout_s: f64,
    #[serde(default = "d_code_timeout")]
    pub code_timeout_s: f64,
    #[serde(default = "d_read_timeout")]
    pub read_timeout_s: f64,
    #[serde(default)]
    pub fixtures: Vec<Fixture>,
    #[serde(default)]
    pub tokenizer: Option<PathBuf>,
    #[serde(default)]
    pub chat_template: Option<PathBuf>,
    #[serde(default)]
    pub fallback_patterns: Vec<FallbackPattern>,
    /// Environment a launcher hands to a delegated launcher (`env NAME=V bash serve.sh`): NAME → the serving key it
    /// sets, one of [`DELEGATED_KEYS`].
    #[serde(default)]
    pub delegated_env: BTreeMap<String, String>,
    /// Commands a launcher runs whose code preflight does not read, by path or basename → what they do.
    #[serde(default)]
    pub launcher_commands: BTreeMap<String, CommandRole>,
    /// Files a launcher sources, by path or basename → a local copy (relative to the profile) read in their place.
    #[serde(default)]
    pub sourced_files: BTreeMap<String, PathBuf>,
    /// How the GPUs of a tensor-parallel launch are linked; words preflight's `day0-allreduce` row.
    #[serde(default)]
    pub interconnect: Option<Interconnect>,
    /// Day-0 row id → why the launcher deliberately deviates: the row PASSes with the reason echoed.
    #[serde(default)]
    pub day0_accept: BTreeMap<String, String>,
    /// The server also speaks Anthropic's Messages API (as Claude Code uses it): the N18 rows check it.
    #[serde(default)]
    pub anthropic: Option<AnthropicConfig>,
    /// Which configuration of the recipe this profile serves (e.g. `base`, or `lora` with an adapter mounted); absent
    /// means `base`. `bench` copies it into the receipt and `render --readme` refuses to mix variants in one README.
    #[serde(default)]
    pub variant: Option<String>,
    #[serde(default)]
    pub cliff: CliffConfig,
    /// The opt-in behaviour layer (`--behaviour`): sizes and thresholds.
    #[serde(default)]
    pub behaviour: BehaviourConfig,
    #[serde(default)]
    pub telemetry: TelemetryConfig,
    #[serde(default)]
    pub bench: BenchConfig,
    /// The KV tier's persistence across a restart (N24's `tier-persist`).
    #[serde(default)]
    pub kv_tier: KvTierConfig,
    /// Directory relative paths resolve against (the profile's own directory).
    #[serde(skip)]
    pub base_dir: PathBuf,
    /// Where the profile came from, for finding locations.
    #[serde(skip)]
    pub source: String,
}

impl Default for TargetProfile {
    fn default() -> Self {
        let mut p: TargetProfile = serde_json::from_value(Value::Object(Map::new())).expect("defaults deserialize");
        p.source = "<profile>".into();
        p.base_dir = PathBuf::from(".");
        p
    }
}

/// Serving keys a `delegated_env` entry can set.
pub const DELEGATED_KEYS: &[&str] = &["port", "max_seq_len", "max_batch_size"];

/// The link between the GPUs of a tensor-parallel launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Interconnect {
    Pcie,
    Nvlink,
}

impl Interconnect {
    pub fn as_str(self) -> &'static str {
        match self {
            Interconnect::Pcie => "PCIe",
            Interconnect::Nvlink => "NVLink",
        }
    }
}

/// What a `launcher_commands` entry does when the launcher runs it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CommandRole {
    /// Starts no server (a power, clock or lock helper): paths after it are followed.
    Inert,
    /// Runs TabbyAPI's own entry point with this command line (a wrapper around its main.py): it reads the generated
    /// config it names with `--config` or bind-mounts into its container, and its `--port` is the listener.
    Tabbyapi,
}

const RESERVED: &[&str] = &[
    "model",
    "messages",
    "stream",
    "stream_options",
    "cancel",
    "max_tokens",
    "max_completion_tokens",
    "tools",
    "tool_choice",
];

impl TargetProfile {
    /// Load JSON or YAML. YAML tags are kept as data and never evaluated.
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let value = load_data(path)?;
        let mut p: TargetProfile = serde_json::from_value(value)
            .map_err(|e| config_err(format!("{}: invalid profile: {e}", path.display())))?;
        p.base_dir = path.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
        if p.base_dir.as_os_str().is_empty() {
            p.base_dir = PathBuf::from(".");
        }
        p.source = path.display().to_string();
        Ok(p)
    }

    /// Merge a client model entry: it supplies vision and efforts when the profile does not.
    pub fn with_client(mut self, entry: ClientEntry) -> Self {
        if self.vision.is_none() {
            self.vision = Some(entry.input.iter().any(|x| x == "image"));
        }
        if self.efforts.is_empty() {
            self.efforts = entry.effort_values();
        }
        self.client = Some(entry);
        self
    }

    /// Client generation ceiling: profile max_tokens, else client maxTokens, else [`DEFAULT_MAX_TOKENS`].
    pub fn max_tokens(&self) -> u64 {
        self.max_tokens.or_else(|| self.client.as_ref().and_then(|c| c.max_tokens)).unwrap_or(DEFAULT_MAX_TOKENS)
    }

    pub fn client_window(&self) -> Option<u64> {
        self.client.as_ref().and_then(|c| c.context_window).or(self.context_window)
    }

    pub fn resolve(&self, p: &Path) -> PathBuf {
        if p.is_absolute() { p.to_path_buf() } else { self.base_dir.join(p) }
    }

    /// Launcher env with every value as the string Bash would see.
    pub fn env_strings(&self) -> BTreeMap<String, String> {
        self.env.iter().map(|(k, v)| (k.clone(), value_string(v))).collect()
    }

    /// Reasoning is declared by an explicit history rule, template efforts, client efforts or client reasoning.
    pub fn declares_reasoning(&self) -> bool {
        self.reasoning_history.is_some()
            || self.template_efforts.as_ref().is_some_and(|v| !v.is_empty())
            || !self.efforts.is_empty()
            || self.client.as_ref().and_then(|c| c.reasoning.as_ref()).is_some_and(truthy)
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        let bad = |m: &str| Err(config_err(format!("{}: {m}", self.source)));
        let bare = |h: &str| !h.is_empty() && h.bytes().all(|b| b.is_ascii_alphanumeric() || b".-:[]".contains(&b));
        if self.server_host.as_deref().is_some_and(|h| !bare(h)) {
            return bad("server_host must be a bare host name or address: no scheme, port, path or credentials");
        }
        if self.vision == Some(false) && self.text_only_reason.as_deref().is_none_or(|s| s.trim().is_empty()) {
            return bad("vision:false requires text_only_reason (intentional text-only recipe)");
        }
        if self.bench.determinism_advisory.as_deref().is_some_and(|s| s.trim().is_empty()) {
            return bad("bench.determinism_advisory must give the reason greedy output may differ on this engine");
        }
        if self.reasoning_history == Some(HistoryRule::None)
            && self.reasoning_history_reason.as_deref().is_none_or(|s| s.trim().is_empty())
        {
            return bad("reasoning_history:none requires reasoning_history_reason");
        }
        if !matches!(self.reasoning_history_field.as_str(), "reasoning_content" | "reasoning") {
            return bad("reasoning_history_field must be reasoning_content or reasoning");
        }
        for (name, v) in [
            ("reasoning_history_budget_s", self.reasoning_history_budget_s),
            ("live_budget_s", self.live_budget_s),
            ("replay_budget_s", self.replay_budget_s),
            ("deep_context_timeout_s", self.deep_context_timeout_s),
            ("code_timeout_s", self.code_timeout_s),
            ("read_timeout_s", self.read_timeout_s),
            ("cache_ttft_ratio", self.cache_ttft_ratio),
            ("cliff.long_timeout_s", self.cliff.long_timeout_s),
        ] {
            if !(v.is_finite() && v > 0.0) {
                return bad(&format!("{name} must be a positive finite number"));
            }
        }
        for (name, opts) in [
            ("cache_request", &self.cache_request),
            ("effort_request", &self.effort_request),
            ("long_request", &self.long_request),
            ("replay_request", &self.replay_request),
            ("client_request.extra", &self.client_request.extra),
            ("cliff.request", &self.cliff.request),
            ("behaviour.request", &self.behaviour.request),
            ("bench.request", &self.bench.request),
        ] {
            // cache_request may ask for token IDs: N04's pair compares its cold and warm outputs on them.
            let ids = |k: &str| k == "return_token_ids" && name != "cache_request";
            if let Some(k) = opts.keys().find(|k| RESERVED.contains(&k.as_str()) || ids(k)) {
                return bad(&format!("{name} must not set the reserved transport/tool/output field {k}"));
            }
        }
        if self.effort_request.contains_key("reasoning_effort") {
            return bad("effort_request must not replace the per-level reasoning_effort");
        }
        if self.cache_request.contains_key("temperature") {
            return bad("cache_request must preserve greedy temperature=0");
        }
        if self.cache_max_drift.is_some_and(|v| !(v.is_finite() && v >= 0.0)) {
            return bad("cache_max_drift must be a finite number of nats, zero or more");
        }
        if self.cache_append_ttft_ratio.is_some_and(|v| !(v.is_finite() && v > 0.0)) {
            return bad("cache_append_ttft_ratio must be a positive finite number");
        }
        if self.replay_cache_full_floor.is_some_and(|v| !(v > 0.0 && v <= 1.0)) {
            return bad("replay_cache_full_floor must be in (0, 1]");
        }
        if !(2..=64).contains(&self.concurrency) {
            return bad("concurrency must be 2..64");
        }
        if self.replay_images < 5 || self.replay_context_tokens <= 100_000 {
            return bad("replay must accumulate >=5 screenshots and grow past 100k tokens");
        }
        if let Some(b) = self.thinking_budget
            && (b < 1 || b >= self.max_tokens())
        {
            return bad("thinking_budget must be positive and below max_tokens");
        }
        if !(self.cliff.min_ratio > 0.0 && self.cliff.min_ratio <= 1.0) {
            return bad("cliff.min_ratio must be in (0, 1]");
        }
        if !(self.cliff.long_fraction > 0.0 && self.cliff.long_fraction < 1.0) {
            return bad("cliff.long_fraction must be in (0, 1)");
        }
        if !(self.cliff.deep_warm_ttft_ratio > 0.0 && self.cliff.deep_warm_ttft_ratio <= 1.0) {
            return bad("cliff.deep_warm_ttft_ratio must be in (0, 1]");
        }
        if self.cliff.prefill_contention_min.is_some_and(|v| !(v > 0.0 && v <= 1.0)) {
            return bad("cliff.prefill_contention_min must be in (0, 1]");
        }
        if self.cliff.deep_warm_ttft_max_s.is_some_and(|v| !(v.is_finite() && v > 0.0)) {
            return bad("cliff.deep_warm_ttft_max_s must be a positive finite number");
        }
        if let Err(e) = self.behaviour.validate() {
            return bad(&e);
        }
        for f in &self.fallback_patterns {
            if let Err(e) = regex::Regex::new(&f.pattern) {
                return bad(&format!("fallback pattern {:?} is not a valid regex: {e}", f.pattern));
            }
        }
        if let Some((name, key)) = self.delegated_env.iter().find(|(_, k)| !DELEGATED_KEYS.contains(&k.as_str())) {
            return bad(&format!("delegated_env.{name} must map to one of {DELEGATED_KEYS:?}, not {key:?}"));
        }
        let day0 = crate::preflight::DAY0_ROWS;
        if let Some(id) = self.day0_accept.keys().find(|id| !day0.contains(&id.as_str())) {
            return bad(&format!("day0_accept.{id} names no Day-0 row; the rows are {day0:?}"));
        }
        if let Some(id) = self.day0_accept.iter().find(|(_, why)| why.trim().is_empty()).map(|(id, _)| id) {
            return bad(&format!("day0_accept.{id} needs a non-empty reason"));
        }
        if let Some(v) = self.variant.as_deref().filter(|v| !crate::bench::receipt::valid_variant(v)) {
            return bad(&format!("variant {v:?} must be letters, digits, `.`, `_`, `+` or `-`"));
        }
        // Numeric env names are the launcher's arguments ($1, $2, ...): the whole list, so $# is known.
        let mut args: Vec<u64> = (self.env.keys())
            .filter(|k| k.bytes().all(|b| b.is_ascii_digit()))
            .map(|k| k.parse().ok().filter(|n: &u64| n.to_string() == *k).unwrap_or(0))
            .collect();
        args.sort_unstable();
        if args.iter().enumerate().any(|(i, &n)| n != i as u64 + 1) {
            return bad("env launcher arguments must be named 1, 2, ... without gaps (no 0, no leading zeros)");
        }
        if self.bench.concurrency.is_empty() || self.bench.concurrency.iter().any(|&c| c == 0 || c > 256) {
            return bad("bench.concurrency must list levels in 1..256");
        }
        if let Err(e) = self.bench.sweep.validate() {
            return bad(&e);
        }
        let shape_ids: Vec<&str> = self.bench.shapes.iter().map(|s| s.id.as_str()).collect();
        if let Err(e) = self.bench.verdict.validate(&shape_ids) {
            return bad(&e);
        }
        if let Err(e) = self.bench.validate_shapes() {
            return bad(&e);
        }
        if let Some(f) = &self.bench.length_field
            && (f.trim().is_empty() || RESERVED.contains(&f.as_str()) || f == "return_token_ids")
        {
            return bad(&format!("bench.length_field {f:?} must name a request field outside the reserved ones"));
        }
        Ok(())
    }
}

pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => !s.is_empty() && s != "none",
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// A scalar as the string a shell or wire field would carry.
pub fn value_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// JSON or YAML file to a JSON value. YAML tags become `{"!tag": value}` data, never code.
pub fn load_data(path: &Path) -> anyhow::Result<Value> {
    let text = std::fs::read_to_string(path).map_err(|e| config_err(format!("{}: {e}", path.display())))?;
    parse_data(&text).map_err(|e| config_err(format!("{}: {e}", path.display())))
}

pub fn parse_data(text: &str) -> Result<Value, String> {
    let trimmed = text.trim_start();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return serde_json::from_str(text).map_err(|e| format!("invalid JSON: {e}"));
    }
    let y: serde_yaml_ng::Value = serde_yaml_ng::from_str(text).map_err(|e| format!("invalid YAML: {e}"))?;
    yaml_to_json(y)
}

fn yaml_to_json(y: serde_yaml_ng::Value) -> Result<Value, String> {
    use serde_yaml_ng::Value as Y;
    Ok(match y {
        Y::Null => Value::Null,
        Y::Bool(b) => Value::Bool(b),
        Y::Number(n) => {
            if let Some(i) = n.as_i64() {
                Value::from(i)
            } else if let Some(u) = n.as_u64() {
                Value::from(u)
            } else {
                serde_json::Number::from_f64(n.as_f64().unwrap_or(f64::NAN))
                    .map(Value::Number)
                    .ok_or("non-finite number")?
            }
        }
        Y::String(s) => Value::String(s),
        Y::Sequence(s) => Value::Array(s.into_iter().map(yaml_to_json).collect::<Result<_, _>>()?),
        Y::Mapping(m) => {
            let mut out = Map::new();
            for (k, v) in m {
                let key = match k {
                    Y::String(s) => s,
                    Y::Number(n) => n.to_string(),
                    Y::Bool(b) => b.to_string(),
                    _ => return Err("unsupported YAML mapping key".into()),
                };
                if out.contains_key(&key) {
                    return Err(format!("duplicate key {key}"));
                }
                out.insert(key, yaml_to_json(v)?);
            }
            Value::Object(out)
        }
        Y::Tagged(t) => {
            let mut o = Map::new();
            o.insert(format!("{}", t.tag), yaml_to_json(t.value)?);
            Value::Object(o)
        }
    })
}

/// Select one model entry from a client config: `{"providers": {id: {"compat": {}, "models": [...]}}}`,
/// or a list of config entries holding exactly one `config.providers`.
pub fn client_entry(path: &Path, provider: &str, model: &str) -> anyhow::Result<ClientEntry> {
    let data = load_data(path)?;
    let providers = match &data {
        Value::Object(o) if o.contains_key("providers") => o["providers"].clone(),
        Value::Array(rows) => {
            let found: Vec<&Value> = rows.iter().filter(|r| r.pointer("/config/providers").is_some()).collect();
            if found.len() != 1 {
                return Err(config_err(format!(
                    "{}: client config needs {{providers: ...}} or exactly one entry with config.providers",
                    path.display()
                )));
            }
            found[0]["config"]["providers"].clone()
        }
        _ => {
            return Err(config_err(format!("{}: client config has no providers", path.display())));
        }
    };
    let p = providers
        .get(provider)
        .ok_or_else(|| config_err(format!("client provider/model not found: {provider}/{model}")))?;
    let rows: Vec<&Value> = p
        .get("models")
        .and_then(Value::as_array)
        .map(|m| m.iter().filter(|x| x.get("id").and_then(Value::as_str) == Some(model)).collect())
        .unwrap_or_default();
    if rows.len() != 1 {
        return Err(config_err(format!("client provider/model not found exactly once: {provider}/{model}")));
    }
    let mut entry: ClientEntry =
        serde_json::from_value(rows[0].clone()).map_err(|e| config_err(format!("client model entry: {e}")))?;
    if let Some(Value::Object(c)) = p.get("compat") {
        for (k, v) in c {
            entry.compat.entry(k.clone()).or_insert(v.clone());
        }
    }
    Ok(entry)
}

pub const SCRIPT_RESULT_SCHEMA: &str = "sonde-llm/script-result/v1";

/// Whether larger or smaller values of a [`ScriptMetric`] are better.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MetricDirection {
    Higher,
    Lower,
}

/// One measured metric emitted by a custom script in [`ScriptResult`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScriptMetric {
    pub name: String,
    pub value: f64,
    pub unit: String,
    pub direction: MetricDirection,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correctness: Option<bool>,
}

/// Structured result emitted by a custom script run inside `sonde-llm run --result-file`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScriptResult {
    pub schema: String,
    pub candidate: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_digest: Option<String>,
    pub metrics: Vec<ScriptMetric>,
}

impl ScriptResult {
    /// Parse JSON bytes and validate all [`ScriptResult`] invariants.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let res: Self = serde_json::from_slice(bytes).map_err(|e| format!("invalid script result JSON: {e}"))?;
        res.validate()?;
        Ok(res)
    }

    /// Validate schema tag, required fields, finite metric values, and unique metric names.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != SCRIPT_RESULT_SCHEMA {
            return Err(format!("script result schema {:?}, expected {SCRIPT_RESULT_SCHEMA:?}", self.schema));
        }
        if self.candidate.trim().is_empty() {
            return Err("script result candidate must be non-empty".into());
        }
        if self.baseline.as_deref().is_some_and(|s| s.trim().is_empty()) {
            return Err("script result baseline must be non-empty when present".into());
        }
        if self.input_digest.as_deref().is_some_and(|s| s.trim().is_empty()) {
            return Err("script result input_digest must be non-empty when present".into());
        }
        if self.metrics.is_empty() {
            return Err("script result metrics must not be empty".into());
        }
        let mut seen = std::collections::BTreeSet::new();
        for (i, m) in self.metrics.iter().enumerate() {
            if m.name.trim().is_empty() {
                return Err(format!("script result metrics[{i}].name must be non-empty"));
            }
            if !seen.insert(m.name.as_str()) {
                return Err(format!("script result duplicate metric name {:?}", m.name));
            }
            if !m.value.is_finite() {
                return Err(format!("script result metric {:?} value must be finite", m.name));
            }
            if m.unit.trim().is_empty() {
                return Err(format!("script result metric {:?} unit must be non-empty", m.name));
            }
        }
        Ok(())
    }

    /// True when any metric explicitly reports `correctness == Some(false)`.
    pub fn has_correctness_failure(&self) -> bool {
        self.metrics.iter().any(|m| m.correctness == Some(false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overall_never_pass_without_pass() {
        assert_eq!(Counts::default().overall(), Status::Fail);
        let c = Counts { pass: 1, warn: 1, ..Default::default() };
        assert_eq!(c.overall(), Status::Warn);
        let c = Counts { pass: 3, skip: 2, ..Default::default() };
        assert_eq!(c.overall(), Status::Pass);
    }

    #[test]
    fn a_report_groups_its_counts_by_need_category() {
        let mut f = Findings::new("check");
        f.add("a", "N08", Status::Pass, "");
        f.add("b", "N16,N04", Status::Warn, "");
        f.add("c", "N01", Status::Fail, "");
        f.add("d", "N99", Status::Skip, "");
        let r = GateReport::new("check", f.items, 1.0, false, None);
        let cats: Vec<(&str, Counts)> = r.by_category.iter().map(|g| (g.category.as_str(), g.counts)).collect();
        assert_eq!(
            cats,
            [
                ("agent", Counts { pass: 1, fail: 1, ..Default::default() }),
                ("hardware", Counts { warn: 1, ..Default::default() }),
                ("other", Counts { skip: 1, ..Default::default() }),
            ]
        );
        let lines: Vec<String> = r.terminal().lines().map(String::from).collect();
        assert_eq!(lines[lines.len() - 2], "by category: agent 1 pass 1 fail | hardware 1 warn | other 1 skip");
        assert!(lines[lines.len() - 1].starts_with("FAIL: 1 pass, 1 fail, 1 warn, 1 skip"));
        // The JSON carries the groups flat, and a report without them still parses.
        let v = serde_json::to_value(&r).unwrap();
        assert_eq!(
            v["by_category"][0],
            serde_json::json!({"category": "agent", "pass": 1, "fail": 1, "warn": 0, "skip": 0})
        );
        let mut old = v.clone();
        old.as_object_mut().unwrap().remove("by_category");
        assert!(serde_json::from_value::<GateReport>(old).unwrap().by_category.is_empty());
    }

    #[test]
    fn profile_defaults_and_validation() {
        let p = TargetProfile::default();
        assert_eq!(p.concurrency, 4);
        assert_eq!(p.min_images, 32);
        assert_eq!(p.telemetry.swap_warn_limit(), DEFAULT_SWAP_WARN_MIB);
        assert!(p.validate().is_ok());
        let strict: TargetProfile =
            serde_json::from_value(serde_json::json!({"telemetry": {"swap_warn_mib": 0}})).unwrap();
        assert_eq!(strict.telemetry.swap_warn_limit(), 0);
        let mut q = p.clone();
        q.vision = Some(false);
        assert!(q.validate().is_err());
        let mut q = p.clone();
        q.cache_request.insert("temperature".into(), Value::from(1));
        assert!(q.validate().is_err());
        // Token IDs may be asked for on N04's pair only: elsewhere the probes own that field.
        let mut q = p.clone();
        q.cache_request.insert("return_token_ids".into(), Value::Bool(true));
        assert!(q.validate().is_ok() && !q.cache_identity_gate);
        q.effort_request.insert("return_token_ids".into(), Value::Bool(true));
        assert!(q.validate().unwrap_err().to_string().contains("effort_request"));
        let mut q = p.clone();
        q.client_request.extra.insert("stream".into(), Value::Bool(false));
        assert!(q.validate().is_err());
        let mut q = p.clone();
        q.bench.determinism_advisory = Some(" ".into());
        assert!(q.validate().unwrap_err().to_string().contains("determinism_advisory"));
        q.bench.determinism_advisory = Some("kernels not batch-invariant".into());
        assert!(q.validate().is_ok());
        let mut q = p.clone();
        q.cliff.deep_warm_ttft_ratio = 0.0;
        assert!(q.validate().is_err());
        let mut q = p.clone();
        q.cliff.deep_warm_ttft_max_s = Some(-1.0);
        assert!(q.validate().is_err());
        let mut q = p.clone();
        q.delegated_env.insert("LISTEN".into(), "port".into());
        assert!(q.validate().is_ok());
        q.delegated_env.insert("SLOTS".into(), "slots".into());
        assert!(q.validate().is_err());
        // The cache probes' thresholds are positive (and the replay floor no more than one).
        let mut q = p.clone();
        q.cache_max_drift = Some(-0.1);
        assert!(q.validate().is_err());
        let mut q = p.clone();
        q.cache_append_ttft_ratio = Some(0.0);
        assert!(q.validate().is_err());
        let mut q = p.clone();
        q.replay_cache_full_floor = Some(1.5);
        assert!(q.validate().is_err());
        q.replay_cache_full_floor = Some(1.0);
        assert!(q.validate().is_ok());
    }

    #[test]
    fn yaml_tags_are_data() {
        let v = parse_data("a: 1\nb: !!js x\nc: [1, 2]\n").unwrap();
        assert_eq!(v["a"], 1);
        assert!(v["b"].is_object() || v["b"].is_string());
        assert!(parse_data("a: 1\na: 2\n").is_err());
    }

    #[test]
    fn sweep_settings_are_validated() {
        let ok = |v: Value| {
            let p: TargetProfile = serde_json::from_value(serde_json::json!({"bench": v})).unwrap();
            p.validate().map_err(|e| e.to_string())
        };
        ok(serde_json::json!({"sweep": {}})).unwrap();
        ok(serde_json::json!({"sweep": {"levels": [2, 4], "min_stream_tok_s": 20}, "length_field": "min_tokens"}))
            .unwrap();
        for (bad, needle) in [
            (serde_json::json!({"sweep": {"levels": [4, 2]}}), "increasing levels"),
            (serde_json::json!({"sweep": {"levels": []}}), "increasing levels"),
            (serde_json::json!({"sweep": {"levels": [0, 2]}}), "increasing levels"),
            (serde_json::json!({"sweep": {"max_tokens": 1}}), "max_tokens"),
            (serde_json::json!({"sweep": {"window_max_s": 10}}), "window_max_s"),
            (serde_json::json!({"sweep": {"sub_window_s": 30}}), "three sub_window_s"),
            (serde_json::json!({"sweep": {"rse": 0}}), "rse"),
            (serde_json::json!({"sweep": {"min_gain": 1.5}}), "min_gain"),
            (serde_json::json!({"sweep": {"ttft_p90_max_s": -1}}), "ttft_p90_max_s"),
            (serde_json::json!({"sweep": {"settle_s": -1}}), "settle_s"),
            (serde_json::json!({"length_field": "max_tokens"}), "bench.length_field"),
            (serde_json::json!({"length_field": ""}), "bench.length_field"),
        ] {
            let e = ok(bad.clone()).unwrap_err();
            assert!(e.contains(needle), "{bad}: {e}");
        }
        for typo in [serde_json::json!({"min_gian": 0.1}), serde_json::json!({"max_concurrency": 8})] {
            let p = serde_json::json!({"bench": {"sweep": typo}});
            assert!(serde_json::from_value::<TargetProfile>(p).is_err());
        }
    }

    #[test]
    fn behaviour_settings_are_validated() {
        let ok = |v: Value| {
            let p: TargetProfile =
                serde_json::from_value(serde_json::json!({"behaviour": v})).map_err(|e| e.to_string())?;
            p.validate().map(|_| p.behaviour).map_err(|e| e.to_string())
        };
        let b = ok(serde_json::json!({})).unwrap();
        assert_eq!((b.count.streams, b.count.numbers, b.count.churn, b.count.min_exact), (4, 200, 2, None));
        assert_eq!((b.two_turn.streams, b.two_turn.turn1_tokens, b.two_turn.turn2_tokens), (4, 1024, 32));
        assert_eq!((b.decode_prefill.requests, b.decode_prefill.max_tokens), (4, 128));
        assert_eq!((b.repeat.rounds, b.repeat.streams, b.repeat.min_identical), (3, 4, None));
        ok(serde_json::json!({"count": {"streams": 12, "min_exact": 11}, "request": {"reasoning_effort": "none"}}))
            .unwrap();
        ok(serde_json::json!({"repeat": {"rounds": 5, "streams": 3, "min_identical": 4}})).unwrap();
        for (bad, needle) in [
            (serde_json::json!({"budget_s": 0}), "behaviour.budget_s"),
            (serde_json::json!({"count": {"streams": 1}}), "behaviour.count"),
            (serde_json::json!({"count": {"numbers": 0}}), "behaviour.count"),
            (serde_json::json!({"count": {"streams": 4, "min_exact": 5}}), "min_exact"),
            (serde_json::json!({"two_turn": {"turn1_tokens": 8}}), "behaviour.two_turn"),
            (serde_json::json!({"two_turn": {"streams": 2, "min_equal": 3}}), "min_equal"),
            (serde_json::json!({"two_turn": {"max_drift": -0.1}}), "max_drift"),
            (serde_json::json!({"decode_prefill": {"requests": 1}}), "behaviour.decode_prefill"),
            (serde_json::json!({"decode_prefill": {"min_agreement": 95}}), "min_agreement"),
            (serde_json::json!({"decode_prefill": {"max_mean_drift": -1}}), "max_mean_drift"),
            (serde_json::json!({"repeat": {"rounds": 1}}), "behaviour.repeat"),
            (serde_json::json!({"repeat": {"streams": 1}}), "behaviour.repeat"),
            (serde_json::json!({"repeat": {"rounds": 3, "min_identical": 4}}), "min_identical"),
            (serde_json::json!({"repeat": {"min_identical": 1}}), "min_identical"),
            (serde_json::json!({"request": {"temperature": 1}}), "temperature"),
            (serde_json::json!({"request": {"n": 2}}), "must not set n"),
            (serde_json::json!({"request": {"stop": ["\n"]}}), "must not set stop"),
            (serde_json::json!({"request": {"repetition_penalty": 1.1}}), "repetition_penalty"),
            (serde_json::json!({"request": {"ignore_eos": true}}), "ignore_eos"),
            (serde_json::json!({"request": {"stream": false}}), "behaviour.request"),
            (serde_json::json!({"request": {"return_token_ids": true}}), "behaviour.request"),
            (serde_json::json!({"count": {"strems": 4}}), "unknown field"),
        ] {
            let e = ok(bad.clone()).unwrap_err();
            assert!(e.contains(needle), "{bad}: {e}");
        }
    }

    #[test]
    fn verdict_settings_are_validated() {
        let shapes = serde_json::json!([
            {"id": "decode@c4", "concurrency": 4, "context_tokens": 2000, "content": "prose"},
            {"id": "decode@c8", "concurrency": 8, "context_tokens": 2000, "content": "prose"}
        ]);
        let ok = |v: Value| {
            let p: TargetProfile =
                serde_json::from_value(serde_json::json!({"bench": {"shapes": shapes.clone(), "verdict": v}}))
                    .map_err(|e| e.to_string())?;
            p.validate().map(|_| p.bench.verdict).map_err(|e| e.to_string())
        };
        let v = ok(serde_json::json!({})).unwrap();
        assert_eq!((v.margin, v.alpha, v.min_pairs, v.max_pairs, v.guard), (0.01, 0.05, 3, 12, false));
        assert!(v.gain_shapes.is_empty() && v.boot_floors.is_empty());
        // The guard's margin defaults wider; a margin written in the profile still wins.
        let g = ok(serde_json::json!({"guard": true, "shape_margins": {"decode@c8": 0.06}})).unwrap();
        assert_eq!((g.guard, g.margin, g.rule("decode@c8", false).unwrap().margin()), (true, GUARD_MARGIN, 0.06));
        assert_eq!(ok(serde_json::json!({"guard": true, "margin": 0.02})).unwrap().margin, 0.02);
        assert_eq!(ok(serde_json::json!({"guard": false})).unwrap(), VerdictConfig::default());
        let v = ok(serde_json::json!({
            "max_pairs": 16, "alpha": 0.1, "gain_shapes": ["decode@c4"],
            "shape_margins": {"decode@c8": 0.02}, "boot_floors": {"decode@c4": {"sd": 0.0024, "boots": 3}}
        }))
        .unwrap();
        for (bad, needle) in [
            (serde_json::json!({"margin": 0}), "bench.verdict.margin"),
            (serde_json::json!({"margin": 0.6}), "bench.verdict.margin"),
            (serde_json::json!({"margin": null}), "expected f64"),
            (serde_json::json!({"shape_margins": {"decode@c8": -0.01}}), "shape_margins"),
            (serde_json::json!({"boot_floors": {"decode@c4": {"sd": 0, "boots": 3}}}), "boot_floors"),
            (serde_json::json!({"boot_floors": {"decode@c4": {"sd": 0.002, "boots": 1}}}), "at least 2 boots"),
            (serde_json::json!({"max_pairs": 10}), "max_pairs {8, 12, 16, 24}"),
            (serde_json::json!({"min_pairs": 2}), "min_pairs {3, 4}"),
            (serde_json::json!({"alpha": 0.07}), "alpha {0.025, 0.05, 0.1}"),
            // Keys that match no shape are refused rather than silently falling back.
            (serde_json::json!({"shape_margins": {"decode@c16": 0.02}}), "names \"decode@c16\", which is no shape"),
            (serde_json::json!({"boot_floors": {"decode@C4": {"sd": 0.002, "boots": 3}}}), "boot_floors names"),
            (serde_json::json!({"gain_shapes": ["decode@c2"]}), "gain_shapes names \"decode@c2\""),
            (serde_json::json!({"gain_shapes": ["decode@c4", "decode@c4"]}), "twice"),
            // Phase 1 settings: a bare floor without its boot count, and the boolean gain requirement.
            (serde_json::json!({"boot_floors": {"decode@c4": 0.0024}}), "expected struct BootFloor"),
            (serde_json::json!({"require_gain": true}), "unknown field `require_gain`"),
        ] {
            let e = ok(bad.clone()).unwrap_err();
            assert!(e.contains(needle), "{bad}: {e}");
        }
        assert!(
            serde_json::from_value::<TargetProfile>(serde_json::json!({"bench": {"verdict": {"marg": 1}}})).is_err()
        );

        // A shape's own margin, and its floor only across boots, inflated to its upper bound.
        let same = v.rule("decode@c8", false).unwrap();
        assert_eq!((same.margin(), same.boot_floor(), same.max_pairs()), (0.02, 0.0, 16));
        let across = v.rule("decode@c4", true).unwrap().boot_floor();
        assert!((across / 0.0024 - 4.415).abs() < 0.01, "{across}");
        assert_eq!(v.rule("decode@c4", false).unwrap().margin(), 0.01);
        assert!(v.rule("decode@c8", true).unwrap_err().contains("no floor for shape \"decode@c8\""));
        // 0.24 % from three boots bounds at 1.06 %, which alone fills a 1 % margin; from thirty boots it does not.
        let notes = v.never_flat();
        assert!(
            notes.len() == 1 && notes[0].starts_with("decode@c4: its boot floor (0.24 % from 3 boots"),
            "{notes:?}"
        );
        let mut many = v.clone();
        many.boot_floors.insert("decode@c4".into(), BootFloor { sd: 0.0024, boots: 30, calibration: None });
        assert!(many.never_flat().is_empty(), "{:?}", many.never_flat());
    }

    #[test]
    fn shape_settings_are_validated() {
        let ok = |v: Value| {
            let p: TargetProfile =
                serde_json::from_value(serde_json::json!({"bench": v})).map_err(|e| e.to_string())?;
            p.validate().map(|_| p.bench).map_err(|e| e.to_string())
        };
        let shape = |extra: Value| {
            let mut s =
                serde_json::json!({"id": "decode@c4", "concurrency": 4, "context_tokens": 2000, "content": "prose"});
            for (k, v) in extra.as_object().unwrap() {
                s[k] = v.clone();
            }
            s
        };
        let b = ok(serde_json::json!({"shapes": [shape(serde_json::json!({}))]})).unwrap();
        let s = &b.shapes[0];
        assert_eq!(
            (s.answer_tokens, s.passes, s.content, b.skip_steps, b.continuous_usage),
            (1024, 4, ContentKind::Prose, 16, false)
        );
        for (bad, needle) in [
            (
                serde_json::json!({"shapes": [shape(serde_json::json!({})), shape(serde_json::json!({}))]}),
                "empty or repeated",
            ),
            (serde_json::json!({"shapes": [shape(serde_json::json!({"id": " "}))]}), "empty or repeated"),
            (serde_json::json!({"shapes": [shape(serde_json::json!({"concurrency": 0}))]}), "concurrency"),
            (serde_json::json!({"shapes": [shape(serde_json::json!({"answer_tokens": 16}))]}), "answer_tokens"),
            (serde_json::json!({"shapes": [shape(serde_json::json!({"passes": 1}))]}), "passes"),
            (
                serde_json::json!({"shapes": [shape(serde_json::json!({"request": {"max_tokens": 8}}))]}),
                "reserved field max_tokens",
            ),
            (serde_json::json!({"skip_steps": 0}), "skip_steps"),
            (serde_json::json!({"shapes": [shape(serde_json::json!({"content": "tables"}))]}), "unknown variant"),
            (serde_json::json!({"shapes": [shape(serde_json::json!({"pases": 8}))]}), "unknown field"),
        ] {
            let e = ok(bad.clone()).unwrap_err();
            assert!(e.contains(needle), "{bad}: {e}");
        }
    }

    #[test]
    fn unknown_profile_field_is_refused() {
        let v = parse_data("{\"concurency\": 4}").unwrap();
        assert!(serde_json::from_value::<TargetProfile>(v).is_err());
    }

    #[test]
    fn script_result_round_trips_and_validates() {
        let raw = serde_json::json!({
            "schema": SCRIPT_RESULT_SCHEMA,
            "candidate": "cand-a",
            "baseline": "base-a",
            "input_digest": "sha256:abcd",
            "metrics": [
                {"name": "decode_tok_s", "value": 92.4, "unit": "tok/s", "direction": "higher", "n": 100, "correctness": true},
                {"name": "ttft_ms", "value": 41.2, "unit": "ms", "direction": "lower"}
            ]
        });
        let parsed = ScriptResult::parse(&serde_json::to_vec(&raw).unwrap()).unwrap();
        assert_eq!(parsed.candidate, "cand-a");
        assert_eq!(parsed.baseline.as_deref(), Some("base-a"));
        assert_eq!(parsed.metrics.len(), 2);
        assert_eq!(parsed.metrics[0].direction, MetricDirection::Higher);
        assert_eq!(parsed.metrics[1].direction, MetricDirection::Lower);
        assert!(!parsed.has_correctness_failure());

        let mut failing = parsed.clone();
        failing.metrics[1].correctness = Some(false);
        assert!(failing.has_correctness_failure());

        for (bad, needle) in [
            (
                serde_json::json!({"schema": "other/v1", "candidate": "a", "metrics": [{"name": "x", "value": 1.0, "unit": "u", "direction": "higher"}]}),
                "expected \"sonde-llm/script-result/v1\"",
            ),
            (
                serde_json::json!({"schema": SCRIPT_RESULT_SCHEMA, "candidate": " ", "metrics": [{"name": "x", "value": 1.0, "unit": "u", "direction": "higher"}]}),
                "candidate must be non-empty",
            ),
            (
                serde_json::json!({"schema": SCRIPT_RESULT_SCHEMA, "candidate": "a", "baseline": "", "metrics": [{"name": "x", "value": 1.0, "unit": "u", "direction": "higher"}]}),
                "baseline must be non-empty",
            ),
            (
                serde_json::json!({"schema": SCRIPT_RESULT_SCHEMA, "candidate": "a", "input_digest": " ", "metrics": [{"name": "x", "value": 1.0, "unit": "u", "direction": "higher"}]}),
                "input_digest must be non-empty",
            ),
            (serde_json::json!({"schema": SCRIPT_RESULT_SCHEMA, "candidate": "a", "metrics": []}), "must not be empty"),
            (
                serde_json::json!({"schema": SCRIPT_RESULT_SCHEMA, "candidate": "a", "metrics": [{"name": "", "value": 1.0, "unit": "u", "direction": "higher"}]}),
                "name must be non-empty",
            ),
            (
                serde_json::json!({"schema": SCRIPT_RESULT_SCHEMA, "candidate": "a", "metrics": [{"name": "x", "value": 1.0, "unit": " ", "direction": "higher"}]}),
                "unit must be non-empty",
            ),
            (
                serde_json::json!({"schema": SCRIPT_RESULT_SCHEMA, "candidate": "a", "metrics": [{"name": "x", "value": 1.0, "unit": "u", "direction": "higher"}, {"name": "x", "value": 2.0, "unit": "u", "direction": "lower"}]}),
                "duplicate metric name",
            ),
            (
                serde_json::json!({"schema": SCRIPT_RESULT_SCHEMA, "candidate": "a", "metrics": [{"name": "x", "value": 1.0, "unit": "u", "direction": "sideways"}]}),
                "unknown variant",
            ),
            (
                serde_json::json!({"schema": SCRIPT_RESULT_SCHEMA, "candidate": "a", "extra": 1, "metrics": [{"name": "x", "value": 1.0, "unit": "u", "direction": "higher"}]}),
                "unknown field",
            ),
        ] {
            let err = ScriptResult::parse(&serde_json::to_vec(&bad).unwrap()).unwrap_err();
            assert!(err.contains(needle), "{bad}: {err}");
        }

        let mut nan_res = parsed.clone();
        nan_res.metrics[0].value = f64::NAN;
        assert!(nan_res.validate().unwrap_err().contains("finite"));
    }
}
