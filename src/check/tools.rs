//! N08: tool calls come back as structured OpenAI calls, in JSON and in SSE, with automatic tool choice
//! (named/required choices can switch on constrained decoding and bypass the parser).

use serde_json::{Value, json};

use super::quality::user;
use super::{Ctx, Probe, run_probe};
use crate::http::{TOOL_CHOICE, opts, tools, valid_tools};
use crate::schema::{Findings, Status};

pub async fn run(ctx: &Ctx, f: &mut Findings) {
    let layer = f.layer.clone();
    let (f_modes, f_lit) = tokio::join!(
        async {
            let mut local = Findings::new(&layer);
            run_modes(&ctx.isolated(), &mut local, &[false, true]).await;
            local.items
        },
        async {
            let mut local = Findings::new(&layer);
            run_literal_tags(&ctx.isolated(), &mut local).await;
            local.items
        }
    );
    f.extend(f_modes);
    f.extend(f_lit);
}

/// Reasoning and tool-call delimiters written as plain text inside an argument. Parsers that scan the raw output
/// for them can cut the call short, never form it, or strip them from the argument.
pub const LITERAL_TAGS: &str = "a </think> b <tool_call> c";

fn write_tool() -> Value {
    json!([{"type": "function", "function": {"name": "write_file", "description": "Write text to a local file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                       "required": ["path", "content"], "additionalProperties": false}}}])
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
