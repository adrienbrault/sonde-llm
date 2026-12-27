//! Diverse real-world single-stream workloads for `bench --workloads` / `bench.workloads`.
//!
//! Synthetic floor cells alone can miss sampling bottlenecks (e.g. stochastic top-p / vocab sorting inside
//! speculative drafting) or tool-calling grammar/parser regressions. Built-in presets cover greedy Python code,
//! greedy Rust code, stochastic prose (`temperature=0.7, top_p=0.95`), and greedy multi-tool function calling.

use serde_json::{Map, Value, json};

use super::patient;
use super::receipt::WorkloadResult;
use crate::check::Ctx;
use crate::http::round3;
use crate::schema::WorkloadCaseConfig;

/// Default diverse workload suite covering code (Python & Rust), stochastic prose, and OpenAI tool calling.
pub fn builtin() -> Vec<WorkloadCaseConfig> {
    vec![
        WorkloadCaseConfig {
            id: "python_code_greedy".into(),
            kind: Some("code".into()),
            prompt: "Write a clean, well-typed, thread-safe LRU cache in Python 3.11 using \
                     collections.OrderedDict and threading.RLock with O(1) get/put, TTL expiration, \
                     and unit tests."
                .into(),
            max_tokens: 512,
            temperature: 0.0,
            top_p: None,
            tools: Vec::new(),
            request: Map::new(),
        },
        WorkloadCaseConfig {
            id: "rust_code_greedy".into(),
            kind: Some("code".into()),
            prompt: "Implement a lock-free single-producer single-consumer (SPSC) bounded ring buffer in \
                     Rust using std::sync::atomic::AtomicUsize with Acquire/Release ordering, CachePadded \
                     head/tail indices, and comprehensive unit tests."
                .into(),
            max_tokens: 512,
            temperature: 0.0,
            top_p: None,
            tools: Vec::new(),
            request: Map::new(),
        },
        WorkloadCaseConfig {
            id: "prose_stochastic".into(),
            kind: Some("prose".into()),
            prompt: "Explain in clear technical prose how unified memory bandwidth, KV-cache memory layout, \
                     and speculative decoding acceptance rates interact to determine real-world LLM \
                     decode throughput across batch sizes 1 to 16."
                .into(),
            max_tokens: 512,
            temperature: 0.7,
            top_p: Some(0.95),
            tools: Vec::new(),
            request: Map::new(),
        },
        WorkloadCaseConfig {
            id: "tool_calling_greedy".into(),
            kind: Some("tools".into()),
            prompt: "Check the current weather in Tokyo in Celsius, and search for nonstop flights from \
                     SFO to HND on 2026-05-14."
                .into(),
            max_tokens: 512,
            temperature: 0.0,
            top_p: None,
            tools: vec![
                json!({
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get current weather for a city.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                            },
                            "required": ["city", "unit"]
                        }
                    }
                }),
                json!({
                    "type": "function",
                    "function": {
                        "name": "search_flights",
                        "description": "Search for flights between two airports on a given date.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "origin": {"type": "string"},
                                "dest": {"type": "string"},
                                "date": {"type": "string"}
                            },
                            "required": ["origin", "dest", "date"]
                        }
                    }
                }),
            ],
            request: Map::new(),
        },
    ]
}

/// Resolve the active workload cases for a bench run: explicit `bench.workloads` from the profile if non-empty,
/// otherwise the built-in suite when `enabled` is true.
pub fn resolve(ctx: &Ctx, cli_enabled: bool) -> Vec<WorkloadCaseConfig> {
    if !ctx.profile.bench.workloads.is_empty() {
        ctx.profile.bench.workloads.clone()
    } else if cli_enabled || ctx.profile.bench.run_workloads {
        builtin()
    } else {
        Vec::new()
    }
}

/// Run each diverse workload sequentially against the listener, returning per-workload receipts and any notes.
pub async fn run(ctx: &Ctx, cases: &[WorkloadCaseConfig]) -> (Vec<WorkloadResult>, Vec<String>) {
    let mut results = Vec::with_capacity(cases.len());
    let mut notes = Vec::new();
    for case in cases {
        let kind = case.kind.clone().unwrap_or_else(|| {
            if !case.tools.is_empty() {
                "tools".into()
            } else if case.temperature > 0.0 {
                "prose".into()
            } else {
                "custom".into()
            }
        });
        if ctx.client.deadline.left().is_err() {
            let msg = "time budget exhausted before workload ran".to_string();
            notes.push(format!("workload {}: {msg}", case.id));
            results.push(WorkloadResult {
                id: case.id.clone(),
                kind,
                temperature: case.temperature,
                top_p: case.top_p,
                max_tokens: case.max_tokens,
                prompt_tokens: None,
                gen_tokens: None,
                ttft_s: None,
                wall_s: 0.0,
                decode_tok_s: None,
                finish: None,
                tool_calls: 0,
                error: Some(msg),
            });
            continue;
        }
        let messages = json!([{"role": "user", "content": case.prompt}]);
        // Start from profile bench.request extras so server-wide settings (chat_template_kwargs, reasoning_effort,
        // etc.) apply to diverse workloads too, while case-specific sampling/tool fields take precedence.
        let mut extra = ctx.profile.bench.request.clone();
        extra.insert("stream".into(), json!(true));
        extra.insert("max_tokens".into(), json!(case.max_tokens));
        extra.insert("temperature".into(), json!(case.temperature));
        if let Some(tp) = case.top_p {
            extra.insert("top_p".into(), json!(tp));
        }
        if !case.tools.is_empty() {
            extra.insert("tools".into(), Value::Array(case.tools.clone()));
            extra.insert("tool_choice".into(), json!("auto"));
        }
        for (k, v) in &case.request {
            extra.insert(k.clone(), v.clone());
        }
        match ctx.client.chat_opts(messages, extra, patient(ctx)).await {
            Ok(c) => {
                let err = (!c.terminal_ok()).then(|| format!("non-terminal finish ({:?})", c.finish));
                if let Some(ref e) = err {
                    notes.push(format!("workload {}: {e}", case.id));
                }
                let decode_tok_s = c.decode_tok_s().map(|v| (v * 10.0).round() / 10.0);
                results.push(WorkloadResult {
                    id: case.id.clone(),
                    kind,
                    temperature: case.temperature,
                    top_p: case.top_p,
                    max_tokens: case.max_tokens,
                    prompt_tokens: c.prompt_tokens(),
                    gen_tokens: c.gen_tokens(),
                    ttft_s: c.ttft_s.map(round3),
                    wall_s: round3(c.wall_s),
                    decode_tok_s,
                    finish: c.finish.clone(),
                    tool_calls: c.message.tool_calls.len(),
                    error: err,
                });
            }
            Err(e) => {
                let msg = e.to_string();
                notes.push(format!("workload {}: {msg}", case.id));
                results.push(WorkloadResult {
                    id: case.id.clone(),
                    kind,
                    temperature: case.temperature,
                    top_p: case.top_p,
                    max_tokens: case.max_tokens,
                    prompt_tokens: None,
                    gen_tokens: None,
                    ttft_s: None,
                    wall_s: 0.0,
                    decode_tok_s: None,
                    finish: None,
                    tool_calls: 0,
                    error: Some(msg),
                });
            }
        }
    }
    (results, notes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_suite_covers_code_stochastic_and_tools() {
        let cases = builtin();
        assert_eq!(cases.len(), 4);
        assert!(cases.iter().any(|c| c.id == "python_code_greedy" && c.temperature == 0.0));
        assert!(cases.iter().any(|c| c.id == "rust_code_greedy" && c.temperature == 0.0));
        assert!(cases.iter().any(|c| c.id == "prose_stochastic" && c.temperature > 0.0 && c.top_p.is_some()));
        assert!(cases.iter().any(|c| c.id == "tool_calling_greedy" && c.tools.len() == 2));
    }
}
