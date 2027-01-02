//! N08: tool calls come back as structured OpenAI calls, in JSON and in SSE, with automatic tool choice
//! (named/required choices can switch on constrained decoding and bypass the parser).

use serde_json::{Value, json};

use super::quality::user;
use super::{Ctx, Probe, run_probe};
use crate::http::{SendOpts, TOOL_CHOICE, opts, tools, valid_tools};
use crate::schema::{Findings, Status};

pub async fn run(ctx: &Ctx, f: &mut Findings) {
    let layer = f.layer.clone();
    let (f_modes, f_lit, f_rep) = tokio::join!(
        async {
            let mut local = Findings::new(&layer);
            run_modes(&ctx.isolated(), &mut local, &[false, true]).await;
            local.items
        },
        async {
            let mut local = Findings::new(&layer);
            run_literal_tags(&ctx.isolated(), &mut local).await;
            local.items
        },
        async {
            let mut local = Findings::new(&layer);
            run_repetitive_write(&ctx.isolated(), &mut local).await;
            local.items
        }
    );
    f.extend(f_modes);
    f.extend(f_lit);
    f.extend(f_rep);
}

/// Reasoning and tool-call delimiters written as plain text inside an argument. Parsers that scan the raw output
/// for them can cut the call short, never form it, or strip them from the argument.
pub const LITERAL_TAGS: &str = "a </think> b <tool_call> c";

fn write_tool() -> Value {
    json!([{"type": "function", "function": {"name": "write_file", "description": "Write text to a local file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                       "required": ["path", "content"], "additionalProperties": false}}}])
}

fn longctx_tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "run_shell", "description": "Run a shell command.",
            "parameters": {"type": "object", "properties": {
                "command": {"type": "string"},
                "description": {"type": "string"},
                "disable_sandbox": {"type": "boolean"}
            }, "required": ["command"]}}},
        {"type": "function", "function": {"name": "write_file", "description": "Write text to a local file.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"}
            }, "required": ["path", "content"], "additionalProperties": false}}}
    ])
}

/// `tools-longctx-write`: on models with `context_window >= 300_000`, builds a 100%-synthetic multi-turn
/// `run_shell` + `write_file` conversation past the 262,144-token wide-context boundary (~300K tokens) and runs
/// two streamed `write_file` calls at `temperature=1.0, top_p=0.95`. Catches silent wide-context sparse-indexer
/// corruption (e.g. unzeroed tail keys under `VLLM_DSV41_BSI_DEVICE_CLAMP=1`) that causes long tool-call writes
/// to lose track of their active schema and derail into `</think>`, raw DSML, or stray shell parameters.
pub async fn run_longctx_write(ctx: &Ctx, f: &mut Findings) {
    let c = ctx.clone();
    let fut = Box::pin(async move {
        let win = c.profile.context_window.unwrap_or(0);
        if win < 300_000 {
            return Ok(Probe::new(
                Status::Skip,
                format!("context_window {win} < 300000; wide-context write probe not applicable"),
                json!({"context_window": win}),
            ));
        }
        let mut filler = String::with_capacity(14_000);
        for i in 0..180usize {
            filler.push_str(&format!(
                "2027-01-01 12:00:{:02} INFO [worker] poll sensor_{} rssi={} connected=True state=Online tx={}\n",
                i % 60,
                i % 5,
                -60i32 - (i % 20) as i32,
                i * 13
            ));
        }
        let mut msgs: Vec<Value> = vec![json!({
            "role": "system",
            "content": "You are a coding assistant. Use write_file(path, content) to create files and run_shell(command, description) to run shell commands."
        })];
        // 46 synthetic turns ~= 300K tokens (strictly past the 262,144 wide-context boundary).
        for t in 0..46usize {
            msgs.push(json!({"role": "user", "content": format!("Check worker module {t} and inspect its logs.")}));
            msgs.push(json!({
                "role": "assistant",
                "content": Value::Null,
                "reasoning_content": format!("Let me inspect worker module {t} using run_shell."),
                "tool_calls": [{
                    "id": format!("call_lc_{t}"),
                    "type": "function",
                    "function": {
                        "name": "run_shell",
                        "arguments": json!({
                            "command": format!("cat <<'EOF' > /tmp/check_{t}.py\nprint('checking {t}')\nEOF\npython3 /tmp/check_{t}.py 2>&1; echo \"EXIT=$?\""),
                            "description": format!("Check worker module {t}"),
                            "disable_sandbox": true
                        }).to_string()
                    }
                }]
            }));
            msgs.push(json!({
                "role": "tool",
                "tool_call_id": format!("call_lc_{t}"),
                "content": format!("Output for worker module {t}:\n{filler}")
            }));
        }
        msgs.push(json!({
            "role": "user",
            "content": "Now use write_file to create `/tmp/worker_patch.py` — a complete ~120-line Python script \
                        that reads `/etc/worker/config.py`, validates 4 code anchors, applies a stale-link disconnect \
                        and exponential backoff patch, writes a timestamped backup, compiles with py_compile, and \
                        supports --dry-run. Call write_file ONLY (do not call run_shell)."
        }));

        let trials = 2usize;
        let mut passed = 0usize;
        let mut prompt_tokens = 0u64;
        let mut failures: Vec<String> = Vec::new();
        for trial in 1..=trials {
            let req = opts(&[
                ("stream", json!(true)),
                ("tools", longctx_tools()),
                ("tool_choice", json!(TOOL_CHOICE)),
                ("temperature", json!(1.0)),
                ("top_p", json!(0.95)),
                ("max_tokens", json!(c.profile.max_tokens().min(8192))),
            ]);
            let send_opts = SendOpts { idle: Some(std::time::Duration::from_secs(180)), ..Default::default() };
            let r = match c.client.chat_opts(Value::Array(msgs.clone()), req, send_opts).await {
                Err(e) if c.auto && matches!(e.status(), Some(400 | 422)) => {
                    return Ok(Probe::new(
                        Status::Skip,
                        format!("tool calling not enabled on this server ({e})"),
                        Value::Null,
                    ));
                }
                other => other?,
            };
            prompt_tokens = r.prompt_tokens().unwrap_or(prompt_tokens);
            let tcs = &r.message.tool_calls;
            let mut trial_ok = false;
            let mut reason = String::new();
            if r.finish.as_deref() == Some("tool_calls") && tcs.len() == 1 && tcs[0].name == "write_file" {
                match serde_json::from_str::<Value>(&tcs[0].arguments) {
                    Ok(Value::Object(map)) => {
                        let extra: Vec<&String> =
                            map.keys().filter(|k| k.as_str() != "path" && k.as_str() != "content").collect();
                        let content = map.get("content").and_then(Value::as_str).unwrap_or("");
                        let leaked = content.contains("</think>")
                            || content.contains("DSML")
                            || content.contains("EXIT=$?");
                        if extra.is_empty() && content.len() >= 500 && !leaked {
                            trial_ok = true;
                        } else {
                            reason = format!(
                                "trial {trial}: bad write_file args (extra={extra:?}, len={}, leaked={leaked})",
                                content.len()
                            );
                        }
                    }
                    _ => reason = format!("trial {trial}: write_file arguments not valid JSON object"),
                }
            } else {
                let names: Vec<&str> = tcs.iter().map(|t| t.name.as_str()).collect();
                reason = format!("trial {trial}: finish={:?} tool_calls={names:?}", r.finish);
            }
            if trial_ok {
                passed += 1;
            } else {
                failures.push(reason);
            }
        }
        let ok = passed == trials;
        let m = json!({
            "prompt_tokens": prompt_tokens,
            "trials": trials,
            "passed": passed,
            "failures": failures,
        });
        let detail = if ok {
            format!("write_file completed cleanly at {prompt_tokens} prompt tokens ({passed}/{trials} trials, no schema drift or delimiter leak)")
        } else {
            format!("long-context write_file failed at {prompt_tokens} prompt tokens ({passed}/{trials}): {}", failures.join("; "))
        };
        if !ok && c.auto {
            return Ok(Probe::new(c.soft(), detail, m));
        }
        Ok(Probe::ok(ok, detail, m))
    });
    run_probe(
        f,
        &ctx.client,
        "tools-longctx-write",
        "N08",
        "Wide-context (>256K) multi-turn tool calls must keep write_file JSON valid without losing track of the active \
         tool schema or leaking </think>/DSML/shell parameters.",
        fut,
    )
    .await;
}

/// `tools-literal-tags`: a streamed call whose `content` argument holds [`LITERAL_TAGS`] comes back structured, with
/// the argument byte for byte and no delimiter leaking into the visible answer.
pub async fn run_literal_tags(ctx: &Ctx, f: &mut Findings) {
    let c = ctx.clone();
    let fut = Box::pin(async move {
        let req = opts(&[
            ("stream", json!(true)),
            ("tools", write_tool()),
            ("tool_choice", json!(TOOL_CHOICE)),
            ("max_tokens", json!(c.profile.max_tokens().min(1024))),
        ]);
        let ask = format!(
            "Call write_file with path notes.txt and this exact content, copied character for character: \
             {LITERAL_TAGS}\nDo not answer in text."
        );
        let r = match c.client.chat(user(&ask), req).await {
            Err(e) if c.auto && matches!(e.status(), Some(400 | 422)) => {
                return Ok(Probe::new(
                    Status::Skip,
                    format!("tool calling not enabled on this server ({e})"),
                    Value::Null,
                ));
            }
            other => other?,
        };
        c.note_reasoning(&r);
        let call = r.message.tool_calls.iter().find(|t| t.name == "write_file");
        let args = call.and_then(|t| serde_json::from_str::<Value>(&t.arguments).ok());
        let got = args.as_ref().and_then(|a| a.get("content")).and_then(Value::as_str);
        let leak = ["</think>", "<tool_call>"].iter().any(|t| r.message.content.contains(t));
        let mut m = r.metrics();
        m["content_argument"] = json!(got.map(|g| g.chars().take(120).collect::<String>()));
        m["tag_in_answer"] = json!(leak);
        let ok = r.finish.as_deref() == Some("tool_calls") && got == Some(LITERAL_TAGS) && !leak;
        let detail = match (call, got) {
            _ if ok => format!("write_file content kept byte for byte: {LITERAL_TAGS:?}"),
            (None, _) => format!("no write_file call formed (finish {:?}, tag in answer: {leak})", r.finish),
            (Some(_), None) => "write_file called without a string content argument".to_string(),
            (Some(_), Some(g)) => format!(
                "content argument {:?} instead of {LITERAL_TAGS:?} (tag in answer: {leak})",
                g.chars().take(80).collect::<String>()
            ),
        };
        if !ok && c.auto {
            return Ok(Probe::new(c.soft(), detail, m));
        }
        Ok(Probe::ok(ok, detail, m))
    });
    run_probe(
        f,
        &ctx.client,
        "tools-literal-tags",
        "N08",
        "Use a tool parser that reads the call's structure rather than scanning for delimiter strings, and a reasoning \
         parser that ends thinking on the delimiter token, not on the same characters inside an argument.",
        fut,
    )
    .await;
}

/// True when `s` contains any verbatim byte block of length `min_len..=max_len` repeated at least `min_reps`
/// consecutive times. Catches degenerate runaway repetition loops inside a tool argument without flagging
/// legitimately structured payloads whose selectors/indices advance each line.
pub(crate) fn has_verbatim_loop(s: &str, min_len: usize, max_len: usize, min_reps: usize) -> bool {
    let b = s.as_bytes();
    if min_reps < 2 || min_len == 0 || b.len() < min_len * min_reps {
        return false;
    }
    let hi = max_len.min(b.len() / min_reps);
    for len in min_len..=hi {
        let span = len * min_reps;
        let mut i = 0;
        while i + span <= b.len() {
            let pat = &b[i..i + len];
            let mut reps = 1;
            while i + (reps + 1) * len <= b.len() && &b[i + reps * len..i + (reps + 1) * len] == pat {
                reps += 1;
                if reps >= min_reps {
                    return true;
                }
            }
            i += 1;
        }
    }
    false
}

/// `tools-repetitive-write`: a streamed `write_file` call with 24 similarly structured minified CSS rules completes
/// with `finish_reason == "tool_calls"`, valid JSON arguments, distinct indexed rules ending in `/* END */`, and no
/// degenerate verbatim loop. Catches both aggressive server-side repetition aborts that sever tool-call JSON mid-stream
/// and unmitigated repetition loops.
pub async fn run_repetitive_write(ctx: &Ctx, f: &mut Findings) {
    let c = ctx.clone();
    let fut = Box::pin(async move {
        let req = opts(&[
            ("stream", json!(true)),
            ("tools", write_tool()),
            ("tool_choice", json!(TOOL_CHOICE)),
            ("max_tokens", json!(c.profile.max_tokens().min(2048))),
        ]);
        let ask = "Call write_file with path styles.css and content containing exactly 24 minified CSS rules \
                   numbered .u01 through .u24 (one rule per line) followed by a final line `/* END */`. \
                   Format every rule identically to these first two:\n\
                   .u01{display:flex;gap:6px;border-radius:0;border-top:1px solid #333;padding:0 8px;margin-top:4px;font-size:11px;font-weight:500;}\n\
                   .u02{display:flex;gap:6px;border-radius:0;border-top:1px solid #333;padding:0 8px;margin-top:4px;font-size:11px;font-weight:500;}\n\
                   Do not answer in text.";
        let r = match c.client.chat(user(ask), req).await {
            Err(e) if c.auto && matches!(e.status(), Some(400 | 422)) => {
                return Ok(Probe::new(
                    Status::Skip,
                    format!("tool calling not enabled on this server ({e})"),
                    Value::Null,
                ));
            }
            other => other?,
        };
        c.note_reasoning(&r);
        let call = r.message.tool_calls.iter().find(|t| t.name == "write_file");
        let args = call.and_then(|t| serde_json::from_str::<Value>(&t.arguments).ok());
        let content = args.as_ref().and_then(|a| a.get("content")).and_then(Value::as_str);
        let rules_present =
            content.map(|s| (1..=24).filter(|i| s.contains(&format!(".u{i:02}{{"))).count()).unwrap_or(0);
        let has_end = content.is_some_and(|s| s.contains("/* END */"));
        let looped = content.is_some_and(|s| has_verbatim_loop(s, 24, 160, 8));
        let mut m = r.metrics();
        m["rules_present"] = json!(rules_present);
        m["has_end_marker"] = json!(has_end);
        m["verbatim_loop"] = json!(looped);
        let ok =
            r.finish.as_deref() == Some("tool_calls") && content.is_some() && rules_present >= 20 && has_end && !looped;
        let detail = match (call, content) {
            _ if ok => format!("write_file completed cleanly ({rules_present}/24 rules, valid JSON, no loop)"),
            (None, _) => {
                format!("no write_file call formed (finish {:?}; likely mid-JSON abort or parser break)", r.finish)
            }
            (Some(_), None) => {
                format!("write_file arguments are not valid JSON with a string content field (finish {:?})", r.finish)
            }
            (Some(_), Some(_)) if looped => {
                format!(
                    "write_file entered a verbatim repetition loop ({rules_present}/24 rules, finish {:?})",
                    r.finish
                )
            }
            (Some(_), Some(_)) => {
                format!("write_file incomplete ({rules_present}/24 rules, end_marker={has_end}, finish {:?})", r.finish)
            }
        };
        if !ok && c.auto {
            return Ok(Probe::new(c.soft(), detail, m));
        }
        Ok(Probe::ok(ok, detail, m))
    });
    run_probe(
        f,
        &ctx.client,
        "tools-repetitive-write",
        "N08",
        "Do not hard-abort streaming tool calls on benign repetitive structure (minified CSS/JSON); use a soft \
         per-step loop-breaker instead of severing tool-call JSON mid-stream.",
        fut,
    )
    .await;
}

/// `tools-json` (false) and `tools-stream` (true), as listed (`gate --smoke` runs the JSON one).
pub async fn run_modes(ctx: &Ctx, f: &mut Findings, modes: &[bool]) {
    let layer = f.layer.clone();
    let futs = modes.iter().map(|&streaming| {
        let c = ctx.isolated();
        let layer = layer.clone();
        async move {
            let mut local = Findings::new(&layer);
            let client = c.client.clone();
            let fut = Box::pin(async move {
                let mt = c.profile.max_tokens().min(1024);
                let req = opts(&[
                    ("stream", json!(streaming)),
                    ("tools", tools()),
                    ("tool_choice", json!(TOOL_CHOICE)),
                    ("max_tokens", json!(mt)),
                ]);
                let r = match c
                    .client
                    .chat(user("Call read_file with path README.md. Do not answer in text."), req)
                    .await
                {
                    Err(e) if c.auto && matches!(e.status(), Some(400 | 422)) => {
                        return Ok(Probe::new(
                            Status::Skip,
                            format!("tool calling not enabled on this server ({e})"),
                            Value::Null,
                        ));
                    }
                    other => other?,
                };
                c.note_reasoning(&r);
                let ok = valid_tools(&r);
                let detail = "Structured read_file arguments, id and tool_calls finish required";
                if !ok && c.auto {
                    return Ok(Probe::new(
                        c.soft(),
                        format!("{detail}: tools accepted but no valid structured call came back"),
                        r.metrics(),
                    ));
                }
                Ok(Probe::ok(ok, detail, r.metrics()))
            });
            let id = if streaming { "tools-stream" } else { "tools-json" };
            run_probe(
                &mut local,
                &client,
                id,
                "N08",
                "Use the checkpoint template's tool parser and enable automatic tool choice.",
                fut,
            )
            .await;
            local.items
        }
    });
    for items in futures_util::future::join_all(futs).await {
        f.extend(items);
    }
}
