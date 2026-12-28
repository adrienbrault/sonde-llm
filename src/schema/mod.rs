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
    /// Per-phase wall-clock breakdown in seconds (populated by `qualify` and `gate`), omitted when empty.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub phase_timings_s: BTreeMap<String, f64>,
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
            phase_timings_s: BTreeMap::new(),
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
        if !self.phase_timings_s.is_empty() {
            let parts: Vec<String> = self.phase_timings_s.iter().map(|(k, v)| format!("{k}={v:.1}s")).collect();
            out.push_str(&format!("phases: {}\n", parts.join(" ")));
        }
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

mod bench;
mod profile;
#[cfg(test)]
mod tests;

pub use bench::*;
pub use profile::*;
