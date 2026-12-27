//! N12: fast decode must still give correct, nonrepetitive answers. Six known answers, two of them on the
//! raw completions route, one judged by running the completed function; and a stop sequence must end the answer
//! exactly where it starts, even when a speculative decoder accepts it inside a batch of drafted tokens.

use std::sync::OnceLock;

use serde_json::{Value, json};

use super::{Ctx, Probe, pyjudge, run_probe};
use crate::http::{ApiError, Completion, opts};
use crate::schema::{Findings, Status};
use crate::text::repeated;

const FIX: &str = "Repair decode correctness before serving; speed alone does not qualify a kernel.";
pub const FIB_PROMPT: &str = "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n";

fn re(p: &str) -> regex::Regex {
    regex::Regex::new(p).expect("static regex")
}

/// A one-word answer with trivial markdown emphasis and surrounding space or punctuation removed.
/// `**Canberra**.` is Canberra; a sentence is not surrounding punctuation, so it still fails the check.
fn plain_answer(text: &str) -> String {
    text.trim().trim_matches(|c: char| c.is_ascii_punctuation()).trim().to_string()
}

fn known(name: &str, text: &str) -> bool {
    static R: OnceLock<Vec<(&'static str, regex::Regex)>> = OnceLock::new();
    let rs = R.get_or_init(|| {
        vec![
            ("raw-paris", re(r"(?i)paris")),
            ("raw-apollo", re(r"(?i)armstrong|moon|lunar")),
            ("chat-mult", re(r"^\s*391[.!]?\s*$")),
            ("chat-canberra", re(r"(?i)^\s*Canberra[.!]?\s*$")),
            ("chat-reverse", re(r"(?i)^\s*TNAHPELE[.!]?\s*$")),
        ]
    });
    // Bold, italic and inline code are how a model writes a one-word or one-number chat answer, not a different answer.
    let normalized;
    let text = if matches!(name, "chat-canberra" | "chat-mult" | "chat-reverse") {
        normalized = plain_answer(text);
        normalized.as_str()
    } else {
        text
    };
    rs.iter().find(|(n, _)| *n == name).is_some_and(|(_, r)| r.is_match(text))
}

pub fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

/// Missing raw completions route: SKIP in auto mode (chat-only servers), FAIL against a profile.
fn route_absent(e: &ApiError) -> bool {
    matches!(e.status(), Some(404 | 405 | 501))
}

const CASES: [(&str, &str); 6] = [
    ("raw-paris", "The capital of France is"),
    ("raw-apollo", "In 1969, Apollo 11"),
    ("raw-fib", FIB_PROMPT),
    ("chat-mult", "What is 17*23? Answer with the number only."),
    ("chat-canberra", "Name the capital of Australia in one word."),
    ("chat-reverse", "Reverse the letters of the word ELEPHANT. Answer with the reversed word only."),
];

pub async fn run(ctx: &Ctx, f: &mut Findings) {
    run_cases(ctx, f, &case_names()).await;
}

/// The known-answer row IDs, in table order.
pub fn case_names() -> [&'static str; 6] {
    CASES.map(|(name, _)| name)
}

/// The known-answer cases named in `names`, in table order (`gate --smoke` runs two of them).
pub async fn run_cases(ctx: &Ctx, f: &mut Findings, names: &[&str]) {
    for (name, prompt) in CASES.into_iter().filter(|(name, _)| names.contains(name)) {
        let c = ctx.clone();
        let fut = Box::pin(async move {
            let max_tokens = c.profile.max_tokens().min(1024);
            if name.starts_with("raw-") {
                let r = match c.client.completions(prompt, opts(&[("max_tokens", json!(64))])).await {
                    Err(e) if route_absent(&e) && c.auto => {
                        return Ok(Probe::new(Status::Skip, "server has no /v1/completions route", Value::Null));
                    }
                    other => other?,
                };
                if name == "raw-fib" {
                    return fib_behaves(&c, prompt, r).await;
                }
                let text = &r.message.content;
                return Ok(Probe::ok(
                    known(name, text) && !repeated(text),
                    "Known answer and nondegenerate decode",
                    r.metrics(),
                ));
            }
            let r = c.client.chat(user(prompt), opts(&[("max_tokens", json!(max_tokens))])).await?;
            c.note_reasoning(&r);
            let text = &r.message.content;
            let mut detail = "Known answer and nondegenerate decode".to_string();
            if !r.terminal_ok() {
                detail.push_str(&format!("; non-terminal finish {:?}", r.finish));
            }
            Ok(Probe::ok(r.terminal_ok() && known(name, text) && !repeated(text), detail, r.metrics()))
        });
        run_probe(f, &ctx.client, name, "N12", FIX, fut).await;
    }
}

const STOP_ID: &str = "stop-sequence";
const STOP_FIX: &str = "Truncate the output at the first stop-sequence match, including when a speculative decoder \
                        accepted the match and the tokens after it in one step: an agent harness that ends a turn on a \
                        marker acts on whatever leaks past it.";
/// The stop sequence: a token sequence no tokenizer keeps in one piece, so the match spans tokens.
pub const STOP: &str = "STOP_HERE";
/// What the continuation must hold before the stop sequence, and words that only appear after it.
const STOP_BEFORE: &str = "brown fox";
const STOP_AFTER: [&str; 3] = ["jumps", "lazy", "dog"];

/// Six identical lines, then the seventh cut after "the quick": the continuation is " brown fox STOP_HERE jumps…",
/// predictable enough that a drafter proposes the stop sequence and what follows it in one batch.
pub fn stop_prompt() -> String {
    let mut p: String =
        (1..=6).map(|i| format!("Line {i}: the quick {STOP_BEFORE} {STOP} jumps over the lazy dog.\n")).collect();
    p.push_str("Line 7: the quick");
    p
}

/// `stop-sequence`: one streamed raw completion with `stop: [STOP_HERE]` must finish on `stop`, carry the text before
/// the stop sequence, and nothing at or after it (not even part of it).
pub async fn run_stop(ctx: &Ctx, f: &mut Findings) {
    let c = ctx.clone();
    let fut = Box::pin(async move {
        let extra = opts(&[("max_tokens", json!(48)), ("stop", json!([STOP])), ("stream", json!(true))]);
        let r = match c.client.completions(&stop_prompt(), extra).await {
            Err(e) if route_absent(&e) && c.auto => {
                return Ok(Probe::new(Status::Skip, "server has no /v1/completions route", Value::Null));
            }
            other => other?,
        };
        let text = r.message.content.clone();
        let mut m = r.metrics();
        m["text"] = json!(text.chars().take(120).collect::<String>());
        let shown = format!("{:?}", text.chars().take(60).collect::<String>());
        // A leak is the stop sequence, or any start of it the answer ends on. Words that only follow it, without it,
        // are a model that never wrote it (an end-of-sequence finish reads `stop` too): not the server's leak.
        let tail = text.trim_end();
        let partial = (2..STOP.len()).rev().find(|k| tail.ends_with(&STOP[..*k])).map(|k| tail.len() - k);
        let marker = [text.find(&STOP[..4]), partial].into_iter().flatten().min();
        if let Some(at) = marker {
            let past = text[at..].chars().count();
            return Ok(Probe::new(
                Status::Fail,
                format!("{past} characters at or after the stop sequence reached the client: {shown}"),
                m,
            ));
        }
        if STOP_AFTER.iter().any(|w| text.contains(w)) {
            return Ok(Probe::new(
                c.soft(),
                format!("the model ran past where the stop sequence belongs without writing it: {shown}"),
                m,
            ));
        }
        if r.finish.as_deref() != Some("stop") {
            return Ok(Probe::new(
                c.soft(),
                format!("finish {:?}, not stop: the stop sequence never ended the answer {shown}", r.finish),
                m,
            ));
        }
        if !text.contains(STOP_BEFORE) {
            return Ok(Probe::new(
                c.soft(),
                format!("finished on stop without the text before the stop sequence ({STOP_BEFORE:?}): {shown}"),
                m,
            ));
        }
        Ok(Probe::new(Status::Pass, format!("finished on stop right before {STOP}: {shown}"), m))
    });
    run_probe(f, &ctx.client, STOP_ID, "N12", STOP_FIX, fut).await;
}

/// Run the completed function on 0, 1, 2, 7 in the sandboxed judge. A body cut by max_tokens is judged on one
/// 256-token retry that stops at the next top-level statement.
async fn fib_behaves(c: &Ctx, prompt: &str, mut r: Completion) -> Result<Probe, ApiError> {
    let mut detail = "Known answer and nondegenerate decode".to_string();
    let (mut source, ended) = pyjudge::function_source(prompt, &r.message.content);
    if !ended && r.finish.as_deref() == Some("length") {
        r = c
            .client
            .completions(
                prompt,
                opts(&[("max_tokens", json!(256)), ("stop", json!(["\ndef ", "\nclass ", "\nif __name__"]))]),
            )
            .await?;
        source = pyjudge::function_source(prompt, &r.message.content).0;
        detail.push_str(" (body cut by max_tokens; judged on a retry that stops at the next top-level statement)");
    }
    let body = source[prompt.len().min(source.len())..].to_string();
    let values =
        pyjudge::judge(&source, "fibonacci", &[0, 1, 2, 7], c.profile.code_timeout_s, c.judge_exe.as_deref()).await;
    let metrics = r.metrics();
    match values {
        Err(category) => Ok(Probe::new(Status::Fail, format!("{detail}; fibonacci: {category}"), metrics)),
        Ok(v) if v != [0, 1, 1, 13].map(pyjudge::Outcome::Int) => {
            let shown: Vec<String> = v.iter().map(ToString::to_string).collect();
            Ok(Probe::new(
                Status::Fail,
                format!("{detail}; fibonacci(0, 1, 2, 7) = [{}], expected [0, 1, 1, 13]", shown.join(", ")),
                metrics,
            ))
        }
        Ok(_) if repeated(&body) => {
            Ok(Probe::new(Status::Fail, format!("{detail}; repeated text in the body"), metrics))
        }
        Ok(_) => Ok(Probe::new(Status::Pass, detail, metrics)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_canberra_strips_markdown_emphasis() {
        for answer in
            ["Canberra", "**Canberra**", "**Canberra**.", "*Canberra*", "`Canberra`", "__Canberra__", "  Canberra! "]
        {
            assert!(known("chat-canberra", answer), "{answer}");
        }
        assert!(!known("chat-canberra", "Sydney"));
        assert!(!known("chat-canberra", "**Sydney**"));
        assert!(!known("chat-canberra", "The capital is Canberra"));
    }
}
