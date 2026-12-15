//! N18: a server that also offers Anthropic's Messages API (declared by the profile's `anthropic`) serves it the way
//! Claude Code uses it: streamed, with reasoning in thinking blocks, tool calls as tool_use blocks, and prompt-cache
//! reads reported in usage. Every request streams, as that client does, and the server-sent events are rebuilt into
//! content blocks.

use serde_json::{Map, Value, json};

use super::{Ctx, Probe, run_probe};
use crate::http::ApiError;
use crate::schema::{AnthropicConfig, Findings, Status};
use crate::workload::{filler, nonce};

const NEED: &str = "N18";

/// One content block rebuilt from the stream.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Block {
    pub kind: String,
    /// Text of a text block, or the thinking of a thinking block.
    pub text: String,
    /// A tool_use block's name, id and input JSON as streamed.
    pub name: String,
    pub id: String,
    pub input_json: String,
}

/// A streamed Messages response, rebuilt.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Message {
    pub blocks: Vec<Block>,
    pub stop_reason: Option<String>,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub cache_read_input_tokens: Option<u64>,
    /// A `message_stop` event arrived.
    pub stopped: bool,
}

impl Message {
    fn of(&self, kind: &str) -> impl Iterator<Item = &Block> {
        self.blocks.iter().filter(move |b| b.kind == kind)
    }
    pub fn text(&self) -> String {
        self.of("text").map(|b| b.text.as_str()).collect()
    }
    pub fn thinking(&self) -> String {
        self.of("thinking").map(|b| b.text.as_str()).collect()
    }
    fn metrics(&self) -> Value {
        json!({
            "blocks": self.blocks.iter().map(|b| b.kind.as_str()).collect::<Vec<_>>(),
            "stop_reason": self.stop_reason, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens, "message_stop": self.stopped,
        })
    }
}

/// Rebuilds the content blocks and usage from a Messages event stream (`event:`/`data:` lines). Unknown events are
/// ignored, as the API asks of clients; a `data:` line that is not JSON, or an `error` event, is an error.
pub fn parse_stream(body: &str) -> Result<Message, String> {
    let mut m = Message::default();
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data:") else { continue };
        let v: Value = serde_json::from_str(data.trim()).map_err(|_| "a data line is not JSON".to_string())?;
        let usage = |m: &mut Message, u: &Value| {
            let n = |k: &str| u.get(k).and_then(Value::as_u64);
            m.input_tokens = n("input_tokens").or(m.input_tokens);
            m.output_tokens = n("output_tokens").or(m.output_tokens);
            m.cache_read_input_tokens = n("cache_read_input_tokens").or(m.cache_read_input_tokens);
        };
        match v["type"].as_str().unwrap_or("") {
            "message_start" => usage(&mut m, &v["message"]["usage"]),
            "content_block_start" => {
                let b = &v["content_block"];
                let s = |k: &str| b[k].as_str().unwrap_or("").to_string();
                let input = match &b["input"] {
                    Value::Object(o) if !o.is_empty() => Value::Object(o.clone()).to_string(),
                    _ => String::new(),
                };
                m.blocks.push(Block {
                    kind: s("type"),
                    text: s("text") + &s("thinking"),
                    name: s("name"),
                    id: s("id"),
                    input_json: input,
                });
            }
            "content_block_delta" => {
                let d = &v["delta"];
                let b = match v["index"].as_u64() {
                    Some(idx) => m.blocks.get_mut(idx as usize),
                    None => m.blocks.last_mut(),
                };
                let Some(b) = b else { return Err("a delta before any content block".into()) };
                match d["type"].as_str().unwrap_or("") {
                    "text_delta" => b.text.push_str(d["text"].as_str().unwrap_or("")),
                    "thinking_delta" => b.text.push_str(d["thinking"].as_str().unwrap_or("")),
                    "input_json_delta" => b.input_json.push_str(d["partial_json"].as_str().unwrap_or("")),
                    _ => {}
                }
            }
            "message_delta" => {
                if let Some(r) = v["delta"]["stop_reason"].as_str() {
                    m.stop_reason = Some(r.to_string());
                }
                usage(&mut m, &v["usage"]);
            }
            "message_stop" => m.stopped = true,
            "error" => return Err(format!("error event: {}", v["error"]["type"].as_str().unwrap_or("unknown"))),
            _ => {}
        }
    }
    Ok(m)
}

async fn send(c: &Ctx, cfg: &AnthropicConfig, extra: Map<String, Value>) -> Result<Message, ApiError> {
    let mut body = Map::new();
    body.insert("model".into(), json!(c.client.model));
    body.insert("max_tokens".into(), json!(1024));
    body.insert("stream".into(), json!(true));
    body.extend(extra);
    let text =
        c.client.post_root_text(&cfg.path, &Value::Object(body), &[("anthropic-version", &cfg.version)], None).await?;
    parse_stream(&text).map_err(|e| ApiError::Protocol(format!("{}: {e}", cfg.path)))
}

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

/// The N18 rows, when the profile declares `anthropic`; none otherwise.
pub async fn run(ctx: &Ctx, f: &mut Findings) {
    let Some(cfg) = ctx.profile.anthropic.clone() else { return };
    let fix = "Serve the Messages route with the reasoning and tool parsers of the chat route, and report prefix-cache \
               hits as usage.cache_read_input_tokens.";

    let (c, a) = (ctx.clone(), cfg.clone());
    let thinking = Box::pin(async move {
        let mut extra = Map::new();
        extra.insert("messages".into(), user("What is 17*23? Answer with the number only."));
        extra.insert("max_tokens".into(), json!(4096));
        if a.thinking {
            extra.insert("thinking".into(), json!({"type": "enabled", "budget_tokens": 2048}));
        }
        let m = send(&c, &a, extra).await?;
        let text = m.text();
        let answer = text.trim().trim_end_matches(['.', '!']) == "391";
        let leak = ["<think>", "</think>"].iter().any(|t| text.contains(t));
        let has_thinking = !m.thinking().trim().is_empty();
        let ok = m.stopped && answer && !leak && (has_thinking || !a.thinking);
        let detail = format!(
            "answer {:?}, thinking block {}, reasoning tags in text: {leak}{}",
            text.chars().take(40).collect::<String>(),
            if has_thinking {
                "present"
            } else if a.thinking {
                "missing"
            } else {
                "not required"
            },
            if m.stopped { "" } else { "; no message_stop" }
        );
        Ok(Probe::ok(ok, detail, m.metrics()))
    });
    run_probe(f, &ctx.client, "messages-thinking", NEED, fix, thinking).await;

    let (c, a) = (ctx.clone(), cfg.clone());
    let tool = Box::pin(async move {
        let mut extra = Map::new();
        extra.insert("messages".into(), user("Call read_file with path README.md. Do not answer in text."));
        extra.insert(
            "tools".into(),
            json!([{"name": "read_file", "description": "Read a local file.",
                    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}]),
        );
        let m = send(&c, &a, extra).await?;
        let call = m.of("tool_use").next().cloned();
        let input: Option<Value> = call.as_ref().and_then(|b| serde_json::from_str(&b.input_json).ok());
        let ok = m.stopped
            && m.stop_reason.as_deref() == Some("tool_use")
            && call.as_ref().is_some_and(|b| b.name == "read_file" && !b.id.is_empty())
            && input == Some(json!({"path": "README.md"}));
        let detail = match &call {
            None => format!("no tool_use block (stop_reason {:?})", m.stop_reason),
            Some(b) => format!("tool_use {} input {} (stop_reason {:?})", b.name, b.input_json, m.stop_reason),
        };
        Ok(Probe::ok(ok, detail, m.metrics()))
    });
    run_probe(f, &ctx.client, "messages-tool-use", NEED, fix, tool).await;

    let (c, a) = (ctx.clone(), cfg);
    let cache = Box::pin(async move {
        // About cache_tokens of system prompt (filler runs near 1.3 tokens a word), marked cacheable, sent twice.
        let words = ((a.cache_tokens as f64) / 1.3) as usize;
        let system = json!([{"type": "text", "text": filler(words.max(1), &nonce()),
                             "cache_control": {"type": "ephemeral"}}]);
        let mut extra = Map::new();
        extra.insert("system".into(), system);
        extra.insert("messages".into(), user("Reply with only READY."));
        extra.insert("max_tokens".into(), json!(64));
        let first = send(&c, &a, extra.clone()).await?;
        let second = send(&c, &a, extra).await?;
        let read = second.cache_read_input_tokens;
        let ok = first.stopped && second.stopped && read.is_some_and(|n| n > 0);
        let detail = match read {
            None => "no usage.cache_read_input_tokens on the resend".to_string(),
            Some(n) => format!(
                "resend of a {}-token cacheable system prompt: cache_read_input_tokens {n} (first send {})",
                second.input_tokens.map_or_else(|| "?".into(), |t| (t + n).to_string()),
                first.cache_read_input_tokens.map_or_else(|| "not reported".into(), |v| v.to_string())
            ),
        };
        Ok(Probe::new(Status::from_ok(ok), detail, second.metrics()))
    });
    run_probe(f, &ctx.client, "messages-cache-read", NEED, fix, cache).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_is_rebuilt_into_blocks_and_usage() {
        let body = r#"event: message_start
data: {"type":"message_start","message":{"usage":{"input_tokens":10,"cache_read_input_tokens":8,"output_tokens":1}}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}
data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me "}}
data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"think."}}
data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"x"}}
data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"t1","name":"read_file","input":{}}}
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"path\": "}}
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\"README.md\"}"}}
data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":20}}
data: {"type":"ping"}
data: {"type":"message_stop"}
"#;
        let m = parse_stream(body).unwrap();
        assert_eq!(m.thinking(), "Let me think.");
        assert_eq!(m.blocks[1].input_json, "{\"path\": \"README.md\"}");
        assert_eq!(
            (m.stop_reason.as_deref(), m.output_tokens, m.cache_read_input_tokens),
            (Some("tool_use"), Some(20), Some(8))
        );
        assert!(m.stopped);
        assert!(
            parse_stream("data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\"}}")
                .unwrap_err()
                .contains("overloaded")
        );
    }
}
