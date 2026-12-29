//! `boot-audit`: reads an engine's boot log (vLLM or TabbyAPI, raw or from `docker logs --timestamps`) and reports
//! the boot's phases (weights, compile, warmup, autotune, CUDA graph capture, engine init, ready), its KV pool, and
//! the notable lines a boot should not have, each flag naming a need. Against a baseline (another boot's log or
//! audit), phases that grew, a pool that shrank, a compile cache that went cold and warnings new to this boot are
//! flagged too. The log is only read: nothing in it is executed or fetched.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::schema::{Status, ToolInfo};

pub const SCHEMA: &str = "sonde-llm/boot-audit/v1";

/// A phase is a regression when it grows by more than this share of the baseline and by at least `MIN_GROWTH_S`.
pub const DEFAULT_GROWTH_PCT: f64 = 25.0;
pub const DEFAULT_MIN_GROWTH_S: f64 = 5.0;

fn re(p: &str) -> Regex {
    Regex::new(p).expect("valid regex")
}

macro_rules! pattern {
    ($name:ident, $re:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| re($re));
    };
}

// Line prefixes. Colour codes (a frontend that colours its level and clock) are stripped first, then a wrapper's
// own prefix (`docker compose logs`: `service-1  | `; journald: `Dec  9 10:00:00 host `).
pattern!(ANSI, r"\x1b\[[0-9;]*[A-Za-z]");
pattern!(COMPOSE_PREFIX, r"^[A-Za-z0-9][A-Za-z0-9_.-]*\s*\|\s+");
pattern!(SYSLOG_PREFIX, r"^[A-Z][a-z]{2}\s+\d{1,2}\s+(\d{2}):(\d{2}):(\d{2})\s+\S+\s+");
pattern!(DOCKER_TS, r"^\d{4}-\d{2}-\d{2}T(\d{2}):(\d{2}):(\d{2})(\.\d+)?(?:Z|[+-]\d{2}:?\d{2}) ?");
pattern!(PROC, r"^\(([^)]*?)\s+pid=\d+\)\s+");
pattern!(
    VLLM,
    r"^(DEBUG|INFO|WARNING|ERROR|CRITICAL)\s+\d{2}-\d{2}\s+(\d{2}):(\d{2}):(\d{2})(\.\d+)?\s+(?:\[[^\]]*\]\s*|[\w./-]+:\d+\]\s*)?(.*)$"
);
pattern!(
    PYLOG,
    r"^\d{4}-\d{2}-\d{2}[ T](\d{2}):(\d{2}):(\d{2})([.,]\d+)?\s*(?:-\s*)?(?:(DEBUG|INFO|WARNING|ERROR|CRITICAL)\b:?\s*(?:-\s*)?)?(.*)$"
);
pattern!(CLOCK, r"^(\d{2}):(\d{2}):(\d{2})(\.\d+)?\s+(DEBUG|INFO|WARNING|ERROR|CRITICAL):?\s+(.*)$");
pattern!(LEVEL_ONLY, r"^(DEBUG|INFO|WARNING|ERROR|CRITICAL):\s*(.*)$");

// Phases and pool.
pattern!(MODEL_LOADING, r"Model loading took ([\d.]+) ?GiB(?: memory)? and ([\d.]+) ?s");
pattern!(LOADING_WEIGHTS, r"Loading weights took ([\d.]+) ?s");
pattern!(TABBY_LOADED, r"Model loaded in ([\d.]+) ?s");
pattern!(TABBY_LOADING, r"^Loading model\b");
pattern!(TABBY_DONE, r"Model successfully loaded");
pattern!(TORCH_COMPILE, r"torch\.compile (?:takes|take|taken|took) ([\d.]+) ?s in total");
pattern!(INIT_ENGINE, r"init engine \(.*?\) took ([\d.]+) ?s(?:econds)?(?: \(compilation: ([\d.]+) ?s\))?");
pattern!(WARMUP, r"Initial profiling/warmup run took ([\d.]+) ?s");
pattern!(GRAPHS, r"Graph capturing finished in ([\d.]+) ?secs?(?:, took ([\d.]+) ?GiB)?");
pattern!(AUTOTUNE_START, r"(?i)autotun\w*(?: process)? (?:starts|started|begin)");
pattern!(AUTOTUNE_END, r"(?i)autotun\w*(?: process)? (?:ends|ended|finished|done)");
pattern!(COMPILED, r"Compiling a graph for .*? takes? ([\d.]+) ?s");
pattern!(
    CACHE_LOADED,
    r"(?i)directly load(?:ed)? the compiled graph|\bload(?:ed|ing)? (?:the )?(?:AOT )?compiled (?:function|graph)s? from"
);
pattern!(KV_TOKENS, r"GPU KV cache size: ([\d,]+) tokens");
pattern!(KV_GROUPS, r"(?i)kv cache group sizes\s*:?\s*[\[(]([0-9,\s]+)[\])]");
pattern!(CONCURRENCY, r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x");
pattern!(KV_MEMORY, r"(?:Available KV cache memory: ([\d.]+) ?GiB|reserved ([\d.]+) ?GiB memory for KV [Cc]ache)");
pattern!(CACHE_SIZE, r"\bcache_size[:=]?\s*([\d,]+)");
pattern!(MAX_SEQ, r"\bmax_(?:seq|model)_len[:=]?\s*([\d,]+)");
pattern!(READY_FINAL, r"Application startup complete|server is ready to accept requests");
pattern!(READY, r"Uvicorn running on|Starting vLLM (?:API )?server(?: \d+)? on|Serving OAI API on");
pattern!(VLLM_VERSION, r"(?:LLM engine \(v|vLLM API server version )([\w.+-]+)");
pattern!(EXL_VERSION, r"(?i)(exllamav\d) version:? ([\w.+-]+)");
pattern!(UNKNOWN_ENV, r"Unknown vLLM environment variable detected: (\S+)");
pattern!(KV_PADDING, r"may waste at most ([\d.]+)% KV cache memory");
pattern!(NON_DEFAULT_ARGS, r"\bnon-default args: (\{.*\})\s*$");

// oMLX / MLX boot, optimization, and speculative decoding (MTP) runtime patterns.
pattern!(OMLX_VERSION, r"(?i)\boMLX\s+v?([\w.+-]+)|\bmlx[-_]lm\s+v?([\w.+-]+)");
pattern!(OMLX_MODEL_LOADED, r"(?i)(?:Loaded model\b.*? in|Model loaded in) ([\d.]+) ?s");
pattern!(OMLX_MODEL_SIZE, r"(?i)(?:Model size|Weights size|Loaded weights)[:=]\s*([\d.]+)\s*(GiB|GB)");
pattern!(
    OMLX_OPT_LINE,
    r"(?i)\b(?:FitQ|FITQ\d?|sparse[ _-]?mxfp4|mxfp4|w4a8|int8[ _-]act|a8[ _-]quant|paged[ _-]?cache|memory[ _-]?guard|mlx_memory_limit|turboquant)\b"
);
pattern!(OMLX_READY, r"(?i)oMLX server (?:ready|listening|started)|Listening on https?://");
pattern!(MTP_LINE, r"\bMTP(?:\[[^\]]*\]|\s+stats?:)");
pattern!(MTP_TOKENS, r"\btokens?=(\d+)");
pattern!(MTP_CYCLES, r"\bcycles?=(\d+)");
pattern!(MTP_TOK_PER_CYC, r"\btok(?:ens)?/cyc(?:le)?=([\d.]+)");
pattern!(MTP_ACCEPT_PCT, r"\baccept(?:_rate)?=([\d.]+)%");
pattern!(MTP_ACCEPT_FRAC, r"(?:\baccept(?:ed)?=[^(]*\(|\baccepted=)(\d+)/(\d+)");
pattern!(MTP_BACKBONE_MS, r"\bbackbone(?:_ms)?=([\d.]+)\s*(?:ms(?:/cyc)?)?");
pattern!(MTP_DRAFT_MS, r"\b(?:mtp|draft)(?:_ms)?=([\d.]+)\s*(?:ms(?:/cyc)?)?");
pattern!(MTP_SAMPLE_MS, r"\bsample(?:_ms)?=([\d.]+)\s*(?:ms(?:/cyc)?)?");
pattern!(MTP_CACHE_MS, r"\bcache(?:_ms)?=([\d.]+)\s*(?:ms(?:/cyc)?)?");

/// Words that mark an argument as able to hold a credential, matched anywhere in its name (case-insensitive): such an
/// argument is never copied out of a log or into a release manifest, whatever its value. A pattern, so a name not seen
/// before (`admin_api_key`, `otlp_headers`) stays out too.
pub const CREDENTIAL_WORDS: [&str; 9] =
    ["key", "token", "secret", "password", "passwd", "auth", "credential", "header", "cookie"];
/// Arguments without such a word whose value can carry credentials (a loader's storage configuration).
pub const CREDENTIAL_ARGS: [&str; 1] = ["model_loader_extra_config"];
/// Serving flags whose names hold one of those words but that count tokens or name the tokenizer: exact names, so
/// that every other name with such a word stays out. They bind the qualified configuration as much as any flag.
pub const NOT_CREDENTIALS: [&str; 12] = [
    "max_num_batched_tokens",
    "max_tokens",
    "stop_token_ids",
    "long_prefill_token_threshold",
    "num_speculative_tokens",
    "tokenizer",
    "tokenizer_mode",
    "tokenizer_revision",
    "skip_tokenizer_init",
    "return_tokens_as_token_ids",
    "enable_prompt_tokens_details",
    "enable_request_id_headers",
];

/// Whether an engine argument (`--admin-api-key`, `admin_api_key`, any case) may hold a credential; the one list the
/// boot audit and the release manifest both leave out.
pub fn is_credential(name: &str) -> bool {
    let n = name.trim_start_matches('-').replace('-', "_").to_ascii_lowercase();
    !NOT_CREDENTIALS.contains(&n.as_str())
        && (CREDENTIAL_ARGS.contains(&n.as_str()) || CREDENTIAL_WORDS.iter().any(|w| n.contains(w)))
}

/// An engine-args line: the arguments kept, and the names (never the values) of those withheld by [`is_credential`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EngineArgs {
    pub args: BTreeMap<String, String>,
    /// Sorted.
    pub withheld: Vec<String>,
}

/// vLLM prints its non-default arguments as a Python dict literal. It is parsed inertly as Python (never evaluated):
/// each top-level key a string literal, each value kept as printed except that a string literal is unquoted and nested
/// dicts/sequences have credential entries redacted. None when it does not parse.
pub fn engine_args(dict: &str) -> Option<EngineArgs> {
    let mut p = PyParser::new(dict);
    let PyExpr::Dict(items, _) = p.parse_expr(0)? else {
        return None;
    };
    p.skip_ws();
    if !p.eof() {
        return None;
    }
    let mut out = EngineArgs::default();
    for item in items {
        let Some(PyExpr::Str(key, _)) = item.key else {
            return None;
        };
        if is_credential(&key) {
            out.withheld.push(key);
            continue;
        }
        let value = match item.value {
            PyExpr::Str(v, _) => v,
            v => redact_expr(dict, &v, &key, &mut out.withheld)?,
        };
        out.args.insert(key, value);
    }
    out.withheld.sort();
    out.withheld.dedup();
    Some(out)
}

#[derive(Debug)]
struct PyDictItem {
    key: Option<PyExpr>,
    value: PyExpr,
}

#[derive(Debug)]
struct PyCallArg {
    stars: &'static str,
    keyword: Option<String>,
    value: PyExpr,
}

#[derive(Debug)]
enum PyExpr {
    Str(String, std::ops::Range<usize>),
    Dict(Vec<PyDictItem>, std::ops::Range<usize>),
    List(Vec<PyExpr>, std::ops::Range<usize>),
    Tuple(Vec<PyExpr>, std::ops::Range<usize>),
    Call { callee: std::ops::Range<usize>, args: Vec<PyCallArg>, span: std::ops::Range<usize> },
    Other(std::ops::Range<usize>),
}

impl PyExpr {
    fn span(&self) -> std::ops::Range<usize> {
        match self {
            PyExpr::Str(_, r)
            | PyExpr::Dict(_, r)
            | PyExpr::List(_, r)
            | PyExpr::Tuple(_, r)
            | PyExpr::Call { span: r, .. }
            | PyExpr::Other(r) => r.clone(),
        }
    }
}

/// Minimal inert recursive-descent parser for Python dict/literal/call expressions printed by vLLM `non-default args`.
struct PyParser<'a> {
    src: &'a str,
    b: &'a [u8],
    pos: usize,
}

impl<'a> PyParser<'a> {
    const MAX_DEPTH: usize = 64;

    fn new(src: &'a str) -> Self {
        Self { src, b: src.as_bytes(), pos: 0 }
    }

    fn eof(&self) -> bool {
        self.pos >= self.b.len()
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(c) = self.peek() {
            if c.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_expr(&mut self, depth: usize) -> Option<PyExpr> {
        if depth > Self::MAX_DEPTH {
            return None;
        }
        self.skip_ws();
        let start = self.pos;
        // Unary prefix operators (`+`, `-`, `~`, `not`).
        if matches!(self.peek(), Some(b'+' | b'-' | b'~')) {
            self.pos += 1;
            let inner = self.parse_expr(depth + 1)?;
            return Some(PyExpr::Other(start..inner.span().end));
        }
        let mut expr = self.parse_primary(depth)?;
        // Postfix `.attr`, `(...)`, `[...]`, and binary operators (e.g. `1 + 2`, `a | b`).
        loop {
            let save = self.pos;
            self.skip_ws();
            match self.peek() {
                Some(b'.') => {
                    self.pos += 1;
                    self.skip_ws();
                    self.eat_ident()?;
                    expr = PyExpr::Other(start..self.pos);
                }
                Some(b'(') => {
                    let callee = expr.span();
                    let args = self.parse_call_args(depth + 1)?;
                    expr = PyExpr::Call { callee, args, span: start..self.pos };
                }
                Some(b'[') => {
                    self.pos += 1;
                    self.skip_ws();
                    while self.peek() != Some(b']') {
                        if self.peek() == Some(b':') {
                            self.pos += 1;
                        } else {
                            self.parse_expr(depth + 1)?;
                        }
                        self.skip_ws();
                        if self.peek() == Some(b',') {
                            self.pos += 1;
                            self.skip_ws();
                        }
                    }
                    self.pos += 1;
                    expr = PyExpr::Other(start..self.pos);
                }
                _ => {
                    self.pos = save;
                    break;
                }
            }
        }
        Some(expr)
    }

    fn parse_call_args(&mut self, depth: usize) -> Option<Vec<PyCallArg>> {
        if self.peek() != Some(b'(') || depth > Self::MAX_DEPTH {
            return None;
        }
        self.pos += 1;
        let mut args = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(b')') {
                self.pos += 1;
                return Some(args);
            }
            // Optional `*` or `**` unpacking.
            let mut star_count = 0usize;
            while self.peek() == Some(b'*') && star_count < 2 {
                self.pos += 1;
                star_count += 1;
            }
            let stars = match star_count {
                0 => "",
                1 => "*",
                _ => "**",
            };
            self.skip_ws();
            // Optional keyword argument `name=expr`.
            let save = self.pos;
            let mut keyword = None;
            if star_count == 0
                && let Some(id) = self.eat_ident()
            {
                let kw = id.to_string();
                self.skip_ws();
                if self.peek() == Some(b'=') && self.b.get(self.pos + 1) != Some(&b'=') {
                    self.pos += 1;
                    keyword = Some(kw);
                } else {
                    self.pos = save;
                }
            }
            let value = self.parse_expr(depth + 1)?;
            args.push(PyCallArg { stars, keyword, value });
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b')') => {
                    self.pos += 1;
                    return Some(args);
                }
                _ => return None,
            }
        }
    }

    fn parse_primary(&mut self, depth: usize) -> Option<PyExpr> {
        self.skip_ws();
        let start = self.pos;
        match self.peek()? {
            b'\'' | b'"' => self.parse_string_chain(),
            b'{' => self.parse_brace(depth + 1),
            b'[' => {
                self.pos += 1;
                let mut elts = Vec::new();
                loop {
                    self.skip_ws();
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        return Some(PyExpr::List(elts, start..self.pos));
                    }
                    elts.push(self.parse_expr(depth + 1)?);
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Some(PyExpr::List(elts, start..self.pos));
                        }
                        _ => return None,
                    }
                }
            }
            b'(' => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b')') {
                    self.pos += 1;
                    return Some(PyExpr::Tuple(Vec::new(), start..self.pos));
                }
                let first = self.parse_expr(depth + 1)?;
                self.skip_ws();
                if self.peek() == Some(b')') {
                    self.pos += 1;
                    return Some(first);
                }
                if self.peek() != Some(b',') {
                    return None;
                }
                self.pos += 1;
                let mut elts = vec![first];
                loop {
                    self.skip_ws();
                    if self.peek() == Some(b')') {
                        self.pos += 1;
                        return Some(PyExpr::Tuple(elts, start..self.pos));
                    }
                    elts.push(self.parse_expr(depth + 1)?);
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b')') => {
                            self.pos += 1;
                            return Some(PyExpr::Tuple(elts, start..self.pos));
                        }
                        _ => return None,
                    }
                }
            }
            b'0'..=b'9' | b'.' => {
                self.eat_number()?;
                Some(PyExpr::Other(start..self.pos))
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                // String prefix (`r'...'`, `b'...'`, `u'...'`, `rb'...'`) before a quote.
                let save = self.pos;
                if let Some(s) = self.try_prefixed_string() {
                    return Some(s);
                }
                self.pos = save;
                let ident = self.eat_ident()?;
                if ident == "not" {
                    let inner = self.parse_expr(depth + 1)?;
                    return Some(PyExpr::Other(start..inner.span().end));
                }
                Some(PyExpr::Other(start..self.pos))
            }
            _ => None,
        }
    }

    fn parse_brace(&mut self, depth: usize) -> Option<PyExpr> {
        let start = self.pos;
        self.pos += 1; // '{'
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Some(PyExpr::Dict(Vec::new(), start..self.pos));
        }
        // Distinguish dict `{k: v}` / `{**x}` from set `{a, b}`.
        if self.b[self.pos..].starts_with(b"**") {
            return self.parse_dict_rest(start, Vec::new(), depth);
        }
        let first = self.parse_expr(depth + 1)?;
        self.skip_ws();
        if self.peek() == Some(b':') {
            self.pos += 1;
            let val = self.parse_expr(depth + 1)?;
            let items = vec![PyDictItem { key: Some(first), value: val }];
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.parse_dict_rest(start, items, depth)
                }
                Some(b'}') => {
                    self.pos += 1;
                    Some(PyExpr::Dict(items, start..self.pos))
                }
                _ => None,
            }
        } else {
            // Set literal `{a, b}`.
            loop {
                match self.peek() {
                    Some(b',') => {
                        self.pos += 1;
                        self.skip_ws();
                        if self.peek() == Some(b'}') {
                            self.pos += 1;
                            return Some(PyExpr::Other(start..self.pos));
                        }
                        self.parse_expr(depth + 1)?;
                        self.skip_ws();
                    }
                    Some(b'}') => {
                        self.pos += 1;
                        return Some(PyExpr::Other(start..self.pos));
                    }
                    _ => return None,
                }
            }
        }
    }

    fn parse_dict_rest(&mut self, start: usize, mut items: Vec<PyDictItem>, depth: usize) -> Option<PyExpr> {
        loop {
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Some(PyExpr::Dict(items, start..self.pos));
            }
            if self.b[self.pos..].starts_with(b"**") {
                self.pos += 2;
                let value = self.parse_expr(depth + 1)?;
                items.push(PyDictItem { key: None, value });
            } else {
                let key = self.parse_expr(depth + 1)?;
                self.skip_ws();
                if self.peek() != Some(b':') {
                    return None;
                }
                self.pos += 1;
                let value = self.parse_expr(depth + 1)?;
                items.push(PyDictItem { key: Some(key), value });
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Some(PyExpr::Dict(items, start..self.pos));
                }
                _ => return None,
            }
        }
    }

    fn try_prefixed_string(&mut self) -> Option<PyExpr> {
        let start = self.pos;
        let mut raw = false;
        let mut bytes = false;
        let mut count = 0usize;
        while let Some(c) = self.peek() {
            if matches!(c, b'r' | b'R') && !raw {
                raw = true;
            } else if matches!(c, b'b' | b'B') && !bytes {
                bytes = true;
            } else if matches!(c, b'u' | b'U') && count == 0 {
                // `u'...'` prefix
            } else {
                break;
            }
            self.pos += 1;
            count += 1;
            if count == 2 {
                break;
            }
        }
        if count == 0 || !matches!(self.peek(), Some(b'\'' | b'"')) {
            return None;
        }
        if bytes {
            self.parse_one_string(raw)?;
            return Some(PyExpr::Other(start..self.pos));
        }
        let mut s = self.parse_one_string(raw)?;
        let mut end = self.pos;
        loop {
            let save = self.pos;
            self.skip_ws();
            if matches!(self.peek(), Some(b'\'' | b'"')) {
                s.push_str(&self.parse_one_string(false)?);
                end = self.pos;
            } else {
                self.pos = save;
                break;
            }
        }
        Some(PyExpr::Str(s, start..end))
    }

    fn parse_string_chain(&mut self) -> Option<PyExpr> {
        let start = self.pos;
        let mut out = self.parse_one_string(false)?;
        let mut end = self.pos;
        loop {
            let save = self.pos;
            self.skip_ws();
            if matches!(self.peek(), Some(b'\'' | b'"')) {
                out.push_str(&self.parse_one_string(false)?);
                end = self.pos;
            } else {
                self.pos = save;
                break;
            }
        }
        Some(PyExpr::Str(out, start..end))
    }

    fn parse_one_string(&mut self, raw: bool) -> Option<String> {
        let q = self.peek()?;
        if q != b'\'' && q != b'"' {
            return None;
        }
        let triple = self.b[self.pos..].starts_with(&[q, q, q]);
        self.pos += if triple { 3 } else { 1 };
        let mut out = String::new();
        while !self.eof() {
            if triple && self.b[self.pos..].starts_with(&[q, q, q]) {
                self.pos += 3;
                return Some(out);
            }
            if !triple && self.b[self.pos] == q {
                self.pos += 1;
                return Some(out);
            }
            if !triple && matches!(self.b[self.pos], b'\n' | b'\r') {
                return None;
            }
            if self.b[self.pos] == b'\\' {
                self.pos += 1;
                if self.eof() {
                    return None;
                }
                if raw {
                    out.push('\\');
                    let ch = self.src[self.pos..].chars().next()?;
                    self.pos += ch.len_utf8();
                    out.push(ch);
                    continue;
                }
                let ch = self.src[self.pos..].chars().next()?;
                self.pos += ch.len_utf8();
                match ch {
                    '\\' => out.push('\\'),
                    '\'' => out.push('\''),
                    '"' => out.push('"'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'a' => out.push('\x07'),
                    'b' => out.push('\x08'),
                    'f' => out.push('\x0c'),
                    'v' => out.push('\x0b'),
                    '\n' => {}
                    'x' => {
                        let hex = self.src.get(self.pos..self.pos + 2)?;
                        let v = u32::from_str_radix(hex, 16).ok()?;
                        self.pos += 2;
                        out.push(char::from_u32(v)?);
                    }
                    'u' => {
                        let hex = self.src.get(self.pos..self.pos + 4)?;
                        let v = u32::from_str_radix(hex, 16).ok()?;
                        self.pos += 4;
                        out.push(char::from_u32(v)?);
                    }
                    'U' => {
                        let hex = self.src.get(self.pos..self.pos + 8)?;
                        let v = u32::from_str_radix(hex, 16).ok()?;
                        self.pos += 8;
                        out.push(char::from_u32(v)?);
                    }
                    other => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            } else {
                let ch = self.src[self.pos..].chars().next()?;
                self.pos += ch.len_utf8();
                out.push(ch);
            }
        }
        None
    }

    fn eat_ident(&mut self) -> Option<&'a str> {
        let start = self.pos;
        let first = self.peek()?;
        if !(first.is_ascii_alphabetic() || first == b'_') {
            return None;
        }
        self.pos += 1;
        while let Some(c) = self.peek() {
            if c.is_ascii_alphanumeric() || c == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        Some(&self.src[start..self.pos])
    }

    fn eat_number(&mut self) -> Option<()> {
        let start = self.pos;
        if self.b[self.pos..].starts_with(b"0x") || self.b[self.pos..].starts_with(b"0X") {
            self.pos += 2;
            let digits = self.pos;
            while self.peek().is_some_and(|c| c.is_ascii_hexdigit() || c == b'_') {
                self.pos += 1;
            }
            return (self.pos > digits).then_some(());
        }
        let mut saw_digit = false;
        while self.peek().is_some_and(|c| c.is_ascii_digit() || c == b'_') {
            saw_digit |= self.b[self.pos].is_ascii_digit();
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while self.peek().is_some_and(|c| c.is_ascii_digit() || c == b'_') {
                saw_digit |= self.b[self.pos].is_ascii_digit();
                self.pos += 1;
            }
        }
        if !saw_digit {
            self.pos = start;
            return None;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while self.peek().is_some_and(|c| c.is_ascii_digit() || c == b'_') {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return None;
            }
        }
        if matches!(self.peek(), Some(b'j' | b'J')) {
            self.pos += 1;
        }
        Some(())
    }
}

/// Renders a non-string Python literal while scrubbing any nested dict entries whose keys look like credentials.
fn redact_expr(src: &str, expr: &PyExpr, prefix: &str, withheld: &mut Vec<String>) -> Option<String> {
    match expr {
        PyExpr::Dict(items, span) => {
            let mut has_cred = false;
            let mut parts = Vec::with_capacity(items.len());
            for item in items {
                if let Some(PyExpr::Str(kstr, kspan)) = &item.key {
                    let full = format!("{prefix}.{kstr}");
                    if is_credential(kstr) {
                        withheld.push(full);
                        has_cred = true;
                        let k_raw = src.get(kspan.clone())?;
                        parts.push(format!("{k_raw}: '<withheld>'"));
                        continue;
                    }
                    let before = withheld.len();
                    let v_redacted = redact_expr(src, &item.value, &full, withheld)?;
                    if withheld.len() > before {
                        has_cred = true;
                    }
                    let k_raw = src.get(kspan.clone())?;
                    parts.push(format!("{k_raw}: {v_redacted}"));
                } else {
                    let before = withheld.len();
                    let v_redacted = redact_expr(src, &item.value, prefix, withheld)?;
                    if withheld.len() > before {
                        has_cred = true;
                    }
                    let k_raw = match &item.key {
                        Some(k) => src.get(k.span())?,
                        None => "**",
                    };
                    parts.push(if item.key.is_some() {
                        format!("{k_raw}: {v_redacted}")
                    } else {
                        format!("**{v_redacted}")
                    });
                }
            }
            if has_cred { Some(format!("{{{}}}", parts.join(", "))) } else { Some(src.get(span.clone())?.to_string()) }
        }
        PyExpr::List(elts, span) => {
            let before = withheld.len();
            let mut parts = Vec::with_capacity(elts.len());
            for e in elts {
                parts.push(redact_expr(src, e, prefix, withheld)?);
            }
            if withheld.len() > before {
                Some(format!("[{}]", parts.join(", ")))
            } else {
                Some(src.get(span.clone())?.to_string())
            }
        }
        PyExpr::Tuple(elts, span) => {
            let before = withheld.len();
            let mut parts = Vec::with_capacity(elts.len());
            for e in elts {
                parts.push(redact_expr(src, e, prefix, withheld)?);
            }
            if withheld.len() > before {
                let inner = if parts.len() == 1 { format!("{},", parts[0]) } else { parts.join(", ") };
                Some(format!("({inner})"))
            } else {
                Some(src.get(span.clone())?.to_string())
            }
        }
        PyExpr::Call { callee, args, span } => {
            let mut has_cred = false;
            let mut parts = Vec::with_capacity(args.len());
            for arg in args {
                if let Some(kw) = &arg.keyword {
                    let full = format!("{prefix}.{kw}");
                    if is_credential(kw) {
                        withheld.push(full);
                        has_cred = true;
                        parts.push(format!("{kw}='<withheld>'"));
                        continue;
                    }
                    let before = withheld.len();
                    let v_redacted = redact_expr(src, &arg.value, &full, withheld)?;
                    if withheld.len() > before {
                        has_cred = true;
                    }
                    parts.push(format!("{kw}={v_redacted}"));
                } else {
                    let before = withheld.len();
                    let v_redacted = redact_expr(src, &arg.value, prefix, withheld)?;
                    if withheld.len() > before {
                        has_cred = true;
                    }
                    parts.push(format!("{}{v_redacted}", arg.stars));
                }
            }
            if has_cred {
                let callee_raw = src.get(callee.clone())?;
                Some(format!("{callee_raw}({})", parts.join(", ")))
            } else {
                Some(src.get(span.clone())?.to_string())
            }
        }
        PyExpr::Str(_, span) | PyExpr::Other(span) => Some(src.get(span.clone())?.to_string()),
    }
}

/// The names whose values two engine-args lines disagree on (`unset` where one lacks the name, `withheld` for a
/// possible credential, whose value is never shown).
fn args_differ(a: Option<&EngineArgs>, b: Option<&EngineArgs>) -> String {
    let (Some(a), Some(b)) = (a, b) else {
        return "one of them does not parse".into();
    };
    let value = |e: &EngineArgs, k: &str| match e.args.get(k) {
        Some(v) => v.clone(),
        None if e.withheld.iter().any(|w| w == k) => "withheld".into(),
        None => "unset".into(),
    };
    let keys: std::collections::BTreeSet<&String> =
        a.args.keys().chain(b.args.keys()).chain(&a.withheld).chain(&b.withheld).collect();
    keys.into_iter()
        .map(|k| (k, value(a, k), value(b, k)))
        .filter(|(_, x, y)| x != y)
        .map(|(k, x, y)| format!("{k}: {x} vs {y}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The flags a boot log can raise, with the need each names: (id, need, severity, pattern or "" when the flag is
/// derived rather than matched, what it means).
pub const RULES: [(&str, &str, &str, &str, &str); 15] = [
    ("error", "N10", "warn", "", "an ERROR or CRITICAL line, or a traceback"),
    ("not-ready", "N10", "warn", "", "no line says the server is ready (startup complete, listening)"),
    ("nothing-recognised", "N10", "warn", "", "no phase or KV pool line was recognised: not a vLLM or TabbyAPI boot"),
    ("multiple-boots", "N10", "warn", "", "more than one boot in the log: only the last was audited"),
    ("unknown-env", "N10", "info", "", "environment variables the engine does not know (typos, or a patch's own)"),
    ("phase-regression", "N10", "warn", "", "a boot phase took longer than the baseline's"),
    (
        "pinned-memory",
        "N16",
        "warn",
        r"(?i)cudaHostRegister|pin(?:ned)?[ _]memory\W.*\b(?:fail|unavailable|not available|disabled)|pin_memory=False",
        "host memory could not be pinned: offload and transfers run slower",
    ),
    (
        "oom",
        "N16",
        "warn",
        // Events only: advice such as "if OOM'ed, lower ..." is not one.
        r"(?i)\bOOM detected|OutOfMemoryError|CUDA (?:error: )?out of memory|\boom[- ]kill",
        "an out-of-memory event, even one the engine recovered from",
    ),
    ("kv-padding", "N16", "info", "", "KV cache memory lost to layer padding"),
    ("kv-pool-shrank", "N16", "warn", "", "the KV pool is smaller than the baseline's"),
    ("compile-cold", "N17", "info", "", "graphs were compiled rather than loaded from the compile cache"),
    (
        "recompile",
        "N17",
        "warn",
        r"(?i)\brecompil(?:e|es|ed|ing|ation)\b",
        "a recompilation: a guard failed at runtime",
    ),
    (
        "triton-cache-miss",
        "N17",
        "warn",
        r"(?i)triton.*cache miss|cache miss.*triton",
        "Triton kernels compiled because the cache missed",
    ),
    (
        "eager",
        "N17",
        "warn",
        r#"(?i)enforce_eager['"]?\s*[=:]\s*True|cuda ?graphs? (?:is |are )?(?:disabled|not supported)"#,
        "CUDA graphs are off: decode runs eagerly",
    ),
    (
        "allreduce-fallback",
        "N17",
        "info",
        r"(?i)all[- ]?reduce is disabled|custom all-?reduce (?:is )?disabled",
        "a fast all-reduce path is off",
    ),
];

static MATCHED: LazyLock<Vec<(usize, Regex)>> =
    LazyLock::new(|| RULES.iter().enumerate().filter(|(_, r)| !r.3.is_empty()).map(|(i, r)| (i, re(r.3))).collect());

fn rule(id: &str) -> (&'static str, &'static str, &'static str, &'static str, &'static str) {
    *RULES.iter().find(|r| r.0 == id).expect("a declared flag")
}

/// One logical line: wrapped continuation lines joined, `\r` progress updates split.
#[derive(Debug, Clone, PartialEq)]
struct Line {
    /// 1-based physical line it starts on.
    no: usize,
    /// The writing process, from vLLM's `(Name pid=N)` prefix; empty without one.
    proc_: String,
    level: Option<String>,
    /// Seconds since midnight of the log's first day.
    t: Option<f64>,
    msg: String,
}

fn clock(h: &str, m: &str, s: &str, frac: Option<&str>) -> f64 {
    let n = |x: &str| x.parse::<f64>().unwrap_or(0.0);
    let frac = frac.map_or(0.0, |f| format!("0.{}", f.trim_start_matches(['.', ','])).parse().unwrap_or(0.0));
    n(h) * 3600.0 + n(m) * 60.0 + n(s) + frac
}

/// A wrapper's own prefix: compose's `service-1  | `, or journald's `Dec  9 10:00:00 host ` (whose clock becomes
/// the line's timestamp). Returns the remainder.
fn wrapper_prefix(segment: &str) -> (&str, Option<f64>) {
    if let Some(c) = COMPOSE_PREFIX.captures(segment) {
        return (&segment[c.get(0).expect("the whole prefix").end()..], None);
    }
    if let Some(c) = SYSLOG_PREFIX.captures(segment) {
        return (&segment[c.get(0).expect("the whole prefix").end()..], Some(clock(&c[1], &c[2], &c[3], None)));
    }
    (segment, None)
}

fn lines(text: &str) -> Vec<Line> {
    let mut out: Vec<Line> = Vec::new();
    let (mut last_raw, mut offset) = (None::<f64>, 0.0);
    for (i, physical) in text.lines().enumerate() {
        for segment in physical.split('\r') {
            let segment = ANSI.replace_all(segment, "");
            let (stripped, wrapper_t) = wrapper_prefix(segment.as_ref());
            let mut rest: &str = stripped;
            let mut t = wrapper_t;
            if t.is_none()
                && let Some(c) = DOCKER_TS.captures(rest)
            {
                t = Some(clock(&c[1], &c[2], &c[3], c.get(4).map(|m| m.as_str())));
                rest = &rest[c.get(0).unwrap().end()..];
            }
            if rest.trim().is_empty() {
                continue;
            }
            if rest.starts_with([' ', '\t'])
                && let Some(prev) = out.last_mut()
            {
                prev.msg.push(' ');
                prev.msg.push_str(rest.trim());
                continue;
            }
            let mut proc_ = String::new();
            if let Some(c) = PROC.captures(rest) {
                proc_ = c[1].to_string();
                rest = &rest[c.get(0).unwrap().end()..];
            }
            let (mut level, mut msg, mut inner) = (None, rest.to_string(), None);
            if let Some(c) = VLLM.captures(rest) {
                level = Some(c[1].to_string());
                inner = Some(clock(&c[2], &c[3], &c[4], c.get(5).map(|m| m.as_str())));
                msg = c[6].to_string();
            } else if let Some(c) = PYLOG.captures(rest) {
                level = c.get(5).map(|m| m.as_str().to_string());
                inner = Some(clock(&c[1], &c[2], &c[3], c.get(4).map(|m| m.as_str())));
                msg = c[6].to_string();
            } else if let Some(c) = CLOCK.captures(rest) {
                level = Some(c[5].to_string());
                inner = Some(clock(&c[1], &c[2], &c[3], c.get(4).map(|m| m.as_str())));
                msg = c[6].to_string();
            } else if let Some(c) = LEVEL_ONLY.captures(rest) {
                level = Some(c[1].to_string());
                msg = c[2].to_string();
            }
            // The container's own timestamp wins over the engine's: one clock for the whole log.
            let raw = t.or(inner);
            let t = raw.map(|r| {
                if last_raw.is_some_and(|l| r < l - 43_200.0) {
                    offset += 86_400.0;
                }
                last_raw = Some(r);
                r + offset
            });
            out.push(Line { no: i + 1, proc_, level, t, msg: msg.trim().to_string() });
        }
    }
    out
}

/// Boot phases, in seconds.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Phases {
    pub weights_s: Option<f64>,
    pub compile_s: Option<f64>,
    pub warmup_s: Option<f64>,
    pub autotune_s: Option<f64>,
    pub cuda_graphs_s: Option<f64>,
    pub engine_init_s: Option<f64>,
    /// From the first timestamped line to the ready line.
    pub ready_s: Option<f64>,
}

impl Phases {
    pub fn rows(&self) -> [(&'static str, Option<f64>); 7] {
        [
            ("weights_s", self.weights_s),
            ("compile_s", self.compile_s),
            ("warmup_s", self.warmup_s),
            ("autotune_s", self.autotune_s),
            ("cuda_graphs_s", self.cuda_graphs_s),
            ("engine_init_s", self.engine_init_s),
            ("ready_s", self.ready_s),
        ]
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Kv {
    /// The KV pool in tokens, summed over the engine processes that report one (data-parallel ranks).
    pub tokens: Option<u64>,
    pub pools: usize,
    pub memory_gib: Option<f64>,
    pub max_concurrency: Option<f64>,
    pub per_request_tokens: Option<u64>,
    pub max_seq_len: Option<u64>,
    /// The engine's `kv cache group sizes (...)` line (hybrid attention groups; older boots print `[...]`), in order;
    /// empty when it prints none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub group_sizes: Vec<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Compile {
    /// cold (graphs compiled), warm (loaded from the cache), mixed, or none (no compile lines).
    pub cache: String,
    pub graphs_compiled: usize,
    pub graphs_compile_s: f64,
    pub graphs_loaded: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Flag {
    pub id: String,
    pub need: String,
    /// warn or info.
    pub severity: String,
    pub count: usize,
    /// 1-based line of the first occurrence, for matched flags.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<usize>,
    pub detail: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub values: Vec<String>,
    /// Absent from the baseline's flags.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub new: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Audit {
    pub schema: String,
    pub tool: ToolInfo,
    /// `vllm`, `tabbyapi`, `omlx` or `unknown`.
    pub engine: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    pub lines: usize,
    pub timestamps: bool,
    pub ready: bool,
    pub phases: Phases,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_gib: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda_graphs_gib: Option<f64>,
    pub kv: Kv,
    pub compile: Compile,
    pub flags: Vec<Flag>,
    /// Recognized runtime optimizations logged by the engine (e.g. oMLX FitQ, A8, sparse MXFP4, paged cache, memory guard).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub optimizations: Vec<String>,
    /// Aggregated speculative-decoding cycle stats parsed from `MTP[...]` runtime lines.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculative: Option<crate::bench::receipt::SpeculativeStats>,
    /// The engine's own record of its non-default arguments (vLLM's `non-default args: {...}` line), name to value:
    /// string literals unquoted, other values as printed. Credentials are left out ([`is_credential`]). Absent when
    /// the log has no such line, it does not parse, or several such lines differ; and in audits written before it was
    /// read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_args: Option<BTreeMap<String, String>>,
    /// With `engine_args`: the names (never the values) of the arguments left out as possible credentials, sorted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub engine_args_withheld: Vec<String>,
    /// Why `engine_args` is absent although the log has such lines: they differ (a log spanning two boots), so which
    /// flags ran is unknown. Repeats of one line (data-parallel ranks) agree and leave this absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_args_conflict: Option<String>,
    /// PASS without warn flags; WARN with any (a regression against the baseline is one).
    pub status: Status,
    /// With [`Audit::against`]: the baseline's KV group layout, so a changed layout prints as a comparison note and
    /// raises no flag of its own. Not part of the audit file.
    #[serde(skip)]
    pub baseline_group_sizes: Option<Vec<u64>>,
}

fn num(s: &str) -> Option<f64> {
    s.replace(',', "").parse().ok()
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

/// Per-process sums and maxima: tensor-parallel workers log the same phase in parallel, so a phase is the slowest
/// worker's total, never the sum over workers.
#[derive(Default)]
struct PerProc(BTreeMap<String, f64>);

impl PerProc {
    fn add(&mut self, proc_: &str, v: f64) {
        *self.0.entry(proc_.to_string()).or_default() += v;
    }
    fn max(&self) -> Option<f64> {
        self.0.values().copied().reduce(f64::max).map(round2)
    }
}

fn max_opt(a: Option<f64>, b: f64) -> Option<f64> {
    Some(a.map_or(b, |a| a.max(b)))
}

/// The index the last boot starts at, and how many boots the log spans. Data-parallel ranks repeat one args line
/// before any ready line; a later args line after a ready line (or carrying different args) starts a new boot.
fn last_boot(lines: &[Line]) -> (usize, usize) {
    let mut starts = Vec::new();
    let mut ready = false;
    let mut first: Option<Option<EngineArgs>> = None;
    for (i, l) in lines.iter().enumerate() {
        let m = l.msg.as_str();
        if let Some(c) = NON_DEFAULT_ARGS.captures(m) {
            let these = engine_args(&c[1]);
            let differs = first.as_ref().is_some_and(|a| a != &these);
            if first.is_some() && (ready || differs) {
                starts.push(i);
                first = Some(these);
            } else if first.is_none() {
                first = Some(these);
            }
            ready = false;
        }
        if READY_FINAL.is_match(m) || READY.is_match(m) {
            ready = true;
        }
    }
    (starts.last().copied().unwrap_or(0), starts.len() + 1)
}

pub fn audit(text: &str) -> Audit {
    let lines = lines(text);
    let (from, boots) = last_boot(&lines);
    let (mut loading_weights, mut torch_compile, mut warmup) =
        (PerProc::default(), PerProc::default(), PerProc::default());
    let mut p = Phases::default();
    let (mut weights_gib, mut graphs_gib, mut model_loading) = (None, None, None);
    let mut kv = Kv::default();
    let mut pools: BTreeMap<String, u64> = BTreeMap::new();
    let mut compile = Compile::default();
    let (mut first_t, mut known_t) = (None::<f64>, None::<f64>);
    let (mut autotune_start, mut autotune_end) = (None::<f64>, None::<f64>);
    let (mut tabby_loading, mut tabby_done) = (None::<f64>, None::<f64>);
    let (mut ready_final, mut ready_other) = (None::<Option<f64>>, None::<Option<f64>>);
    let (mut vllm, mut tabby, mut omlx, mut version) = (false, false, false, None);
    let mut optimizations: Vec<String> = Vec::new();
    let mut mtp_requests = 0usize;
    let mut mtp_tokens = 0u64;
    let mut mtp_cycles = 0u64;
    let mut mtp_accepted = 0u64;
    let mut mtp_proposed = 0u64;
    let mut mtp_tpc_vals: Vec<f64> = Vec::new();
    let mut mtp_acc_vals: Vec<f64> = Vec::new();
    let mut mtp_backbone: Vec<(f64, f64)> = Vec::new();
    let mut mtp_draft: Vec<(f64, f64)> = Vec::new();
    let mut mtp_sample: Vec<(f64, f64)> = Vec::new();
    let mut mtp_cache: Vec<(f64, f64)> = Vec::new();
    let mut matched: BTreeMap<&str, (usize, usize, String, Vec<String>)> = BTreeMap::new();
    // The first engine-args line (its number and parse), and how a later one disagrees with it.
    let mut args: Option<(usize, Option<EngineArgs>)> = None;
    let mut args_conflict = None;
    let mut hit = |id: &'static str, no: usize, msg: &str, value: Option<String>| {
        let e = matched.entry(id).or_insert_with(|| (0, no, msg.chars().take(240).collect(), Vec::new()));
        e.0 += 1;
        if let Some(v) = value.filter(|v| !e.3.contains(v)) {
            e.3.push(v);
        }
    };
    for l in &lines[from..] {
        if let Some(t) = l.t {
            first_t.get_or_insert(t);
            known_t = Some(t);
        }
        let m = l.msg.as_str();
        vllm |= !l.proc_.is_empty() || m.contains("vLLM") || m.contains("LLM engine");
        tabby |= m.contains("TabbyAPI") || m.contains("Serving OAI API") || EXL_VERSION.is_match(m);
        omlx |= m.contains("oMLX")
            || m.contains("omlx")
            || m.contains("mlx-lm")
            || m.contains("mlx_lm")
            || m.contains("PagedCacheManager")
            || m.contains("Lightning MTP")
            || MTP_LINE.is_match(m);
        if version.is_none() {
            if let Some(c) = VLLM_VERSION.captures(m) {
                version = Some(c[1].to_string());
            } else if let Some(c) = EXL_VERSION.captures(m) {
                version = Some(format!("{} {}", c[1].to_lowercase(), &c[2]));
            } else if let Some(c) = OMLX_VERSION.captures(m) {
                version = c.get(1).or_else(|| c.get(2)).map(|g| g.as_str().to_string());
            }
        }
        let f = |c: &regex::Captures, i: usize| c.get(i).and_then(|g| num(g.as_str()));
        if let Some(v) = OMLX_MODEL_LOADED.captures(m).and_then(|c| f(&c, 1)) {
            p.weights_s = max_opt(p.weights_s, v);
        }
        if let Some(c) = OMLX_MODEL_SIZE.captures(m)
            && let Some(v) = f(&c, 1)
        {
            let gib = if c[2].eq_ignore_ascii_case("GB") { round2(v / 1.073_741_824) } else { v };
            weights_gib = max_opt(weights_gib, gib);
        }
        if OMLX_OPT_LINE.is_match(m) && !MTP_LINE.is_match(m) {
            let clean: String = m.chars().take(160).collect();
            if !optimizations.contains(&clean) && optimizations.len() < 16 {
                optimizations.push(clean);
            }
        }
        if MTP_LINE.is_match(m) {
            mtp_requests += 1;
            let cyc = MTP_CYCLES.captures(m).and_then(|c| c[1].parse::<u64>().ok()).unwrap_or(0);
            let toks = MTP_TOKENS.captures(m).and_then(|c| c[1].parse::<u64>().ok()).unwrap_or(0);
            mtp_tokens = mtp_tokens.saturating_add(toks);
            mtp_cycles = mtp_cycles.saturating_add(cyc);
            if let Some(v) = MTP_TOK_PER_CYC.captures(m).and_then(|c| f(&c, 1)) {
                mtp_tpc_vals.push(v);
            }
            if let Some(v) = MTP_ACCEPT_PCT.captures(m).and_then(|c| f(&c, 1)) {
                mtp_acc_vals.push(v);
            }
            if let Some(c) = MTP_ACCEPT_FRAC.captures(m)
                && let (Ok(a), Ok(pr)) = (c[1].parse::<u64>(), c[2].parse::<u64>())
            {
                mtp_accepted = mtp_accepted.saturating_add(a);
                mtp_proposed = mtp_proposed.saturating_add(pr);
            }
            let w = if cyc > 0 { cyc as f64 } else { 1.0 };
            if let Some(v) = MTP_BACKBONE_MS.captures(m).and_then(|c| f(&c, 1)) {
                mtp_backbone.push((v, w));
            }
            if let Some(v) = MTP_DRAFT_MS.captures(m).and_then(|c| f(&c, 1)) {
                mtp_draft.push((v, w));
            }
            if let Some(v) = MTP_SAMPLE_MS.captures(m).and_then(|c| f(&c, 1)) {
                mtp_sample.push((v, w));
            }
            if let Some(v) = MTP_CACHE_MS.captures(m).and_then(|c| f(&c, 1)) {
                mtp_cache.push((v, w));
            }
        }
        if let Some(c) = MODEL_LOADING.captures(m) {
            weights_gib = f(&c, 1).map_or(weights_gib, |v| max_opt(weights_gib, v));
            model_loading = f(&c, 2).map_or(model_loading, |v| max_opt(model_loading, v));
        }
        if let Some(v) = LOADING_WEIGHTS.captures(m).and_then(|c| f(&c, 1)) {
            loading_weights.add(&l.proc_, v);
        }
        if let Some(v) = TABBY_LOADED.captures(m).and_then(|c| f(&c, 1)) {
            p.weights_s = max_opt(p.weights_s, v);
        }
        if TABBY_LOADING.is_match(m) && tabby_loading.is_none() {
            tabby_loading = known_t;
        }
        if TABBY_DONE.is_match(m) {
            tabby_done = known_t;
        }
        if let Some(v) = TORCH_COMPILE.captures(m).and_then(|c| f(&c, 1)) {
            torch_compile.add(&l.proc_, v);
        }
        if let Some(c) = INIT_ENGINE.captures(m) {
            p.engine_init_s = f(&c, 1).map_or(p.engine_init_s, |v| max_opt(p.engine_init_s, v));
            p.compile_s = f(&c, 2).map_or(p.compile_s, |v| max_opt(p.compile_s, v));
        }
        if let Some(v) = WARMUP.captures(m).and_then(|c| f(&c, 1)) {
            warmup.add(&l.proc_, v);
        }
        if let Some(c) = GRAPHS.captures(m) {
            p.cuda_graphs_s = f(&c, 1).map_or(p.cuda_graphs_s, |v| max_opt(p.cuda_graphs_s, v));
            graphs_gib = f(&c, 2).map_or(graphs_gib, |v| max_opt(graphs_gib, v));
        }
        if AUTOTUNE_START.is_match(m) && autotune_start.is_none() {
            autotune_start = known_t;
        }
        if AUTOTUNE_END.is_match(m) {
            autotune_end = known_t;
        }
        if let Some(v) = COMPILED.captures(m).and_then(|c| f(&c, 1)) {
            compile.graphs_compiled += 1;
            compile.graphs_compile_s += v;
        }
        if CACHE_LOADED.is_match(m) {
            compile.graphs_loaded += 1;
        }
        if let Some(v) = KV_TOKENS.captures(m).and_then(|c| f(&c, 1)) {
            pools.insert(l.proc_.clone(), v as u64);
        }
        if let Some(c) = KV_GROUPS.captures(m)
            && kv.group_sizes.is_empty()
        {
            kv.group_sizes = c[1].split(',').filter_map(|s| s.trim().parse::<u64>().ok()).collect();
        }
        if let Some(c) = CONCURRENCY.captures(m) {
            kv.per_request_tokens = f(&c, 1).map(|v| v as u64);
            kv.max_concurrency = f(&c, 2);
        }
        if let Some(c) = KV_MEMORY.captures(m) {
            let v = f(&c, 1).or(f(&c, 2));
            kv.memory_gib = v.map_or(kv.memory_gib, |v| max_opt(kv.memory_gib, v));
        }
        if let Some(v) = CACHE_SIZE.captures(m).and_then(|c| f(&c, 1)) {
            pools.insert(format!("{}#cache_size", l.proc_), v as u64);
        }
        if let Some(v) = MAX_SEQ.captures(m).and_then(|c| f(&c, 1)) {
            kv.max_seq_len.get_or_insert(v as u64);
        }
        if READY_FINAL.is_match(m) && ready_final.is_none() {
            ready_final = Some(known_t);
        }
        if (READY.is_match(m) || OMLX_READY.is_match(m)) && ready_other.is_none() {
            ready_other = Some(known_t);
        }
        if matches!(l.level.as_deref(), Some("ERROR" | "CRITICAL"))
            || m.starts_with("Traceback (most recent call last)")
        {
            hit("error", l.no, m, None);
        }
        if let Some(c) = UNKNOWN_ENV.captures(m) {
            hit("unknown-env", l.no, m, Some(c[1].to_string()));
        }
        if let Some(c) = KV_PADDING.captures(m) {
            hit("kv-padding", l.no, m, Some(format!("{}%", &c[1])));
        }
        // Data-parallel ranks repeat the API server's line; a line that differs is another boot, and fails closed.
        if let Some(c) = NON_DEFAULT_ARGS.captures(m) {
            let these = engine_args(&c[1]);
            match &args {
                None => args = Some((l.no, these)),
                Some((first, kept)) if args_conflict.is_none() && *kept != these => {
                    let why = args_differ(kept.as_ref(), these.as_ref());
                    args_conflict = Some(format!("lines {first} and {} record different engine args ({why})", l.no));
                }
                Some(_) => {}
            }
        }
        for (i, r) in MATCHED.iter() {
            if r.is_match(m) {
                hit(RULES[*i].0, l.no, m, None);
            }
        }
    }
    p.weights_s =
        model_loading.map(round2).or(loading_weights.max()).or(p.weights_s).or(match (tabby_loading, tabby_done) {
            (Some(a), Some(b)) if b >= a => Some(round2(b - a)),
            _ => None,
        });
    p.compile_s = p.compile_s.or(torch_compile.max());
    p.warmup_s = warmup.max();
    p.autotune_s = match (autotune_start, autotune_end) {
        (Some(a), Some(b)) if b >= a => Some(round2(b - a)),
        _ => None,
    };
    let ready_at = ready_final.or(ready_other);
    p.ready_s = match (first_t, ready_at.flatten()) {
        (Some(a), Some(b)) => Some(round2(b - a)),
        _ => None,
    };
    if !pools.is_empty() {
        kv.pools = pools.len();
        kv.tokens = Some(pools.values().sum());
    }
    compile.graphs_compile_s = round2(compile.graphs_compile_s);
    compile.cache = match (compile.graphs_compiled, compile.graphs_loaded) {
        (0, 0) => "none",
        (0, _) => "warm",
        (_, 0) => "cold",
        _ => "mixed",
    }
    .into();
    let mut flags: Vec<Flag> = Vec::new();
    let mut push = |id: &str, count: usize, line: Option<usize>, detail: String, values: Vec<String>| {
        let (id, need, severity, _, _) = rule(id);
        flags.push(Flag {
            id: id.into(),
            need: need.into(),
            severity: severity.into(),
            count,
            line,
            detail,
            values,
            new: false,
        });
    };
    for (id, ..) in RULES {
        if let Some((count, line, text, values)) = matched.remove(id) {
            push(id, count, Some(line), text, values);
        }
    }
    if compile.graphs_compiled > 0 {
        push(
            "compile-cold",
            compile.graphs_compiled,
            None,
            format!(
                "{} graph(s) compiled in {:.1} s, {} loaded from the cache",
                compile.graphs_compiled, compile.graphs_compile_s, compile.graphs_loaded
            ),
            Vec::new(),
        );
    }
    if boots > 1 {
        let phys_line = lines.get(from).map_or(from + 1, |l| l.no);
        push(
            "multiple-boots",
            boots,
            Some(phys_line),
            format!("{boots} boots in one log; audited the last from line {phys_line}"),
            Vec::new(),
        );
    }
    let weighted_mean = |pairs: &[(f64, f64)]| -> Option<f64> {
        let wsum: f64 = pairs.iter().map(|(_, w)| *w).sum();
        (wsum > 0.0).then(|| round2(pairs.iter().map(|(v, w)| v * w).sum::<f64>() / wsum))
    };
    let speculative = (mtp_requests > 0).then(|| {
        let mean_tok_per_cycle = if mtp_cycles > 0 && mtp_tokens > 0 {
            Some(round2(mtp_tokens as f64 / mtp_cycles as f64))
        } else {
            crate::stats::mean(&mtp_tpc_vals).map(round2)
        };
        let accept_rate_pct = if mtp_proposed > 0 {
            Some(round2(mtp_accepted as f64 / mtp_proposed as f64 * 100.0))
        } else {
            crate::stats::mean(&mtp_acc_vals).map(round2)
        };
        crate::bench::receipt::SpeculativeStats {
            requests: mtp_requests,
            total_tokens: mtp_tokens,
            total_cycles: mtp_cycles,
            mean_tok_per_cycle,
            accepted_drafts: mtp_accepted,
            proposed_drafts: mtp_proposed,
            accept_rate_pct,
            backbone_ms_per_cycle: weighted_mean(&mtp_backbone),
            mtp_ms_per_cycle: weighted_mean(&mtp_draft),
            sample_ms_per_cycle: weighted_mean(&mtp_sample),
            cache_ms_per_cycle: weighted_mean(&mtp_cache),
            optimizations: optimizations.clone(),
        }
    });
    let ready = ready_at.is_some();
    if !ready {
        push("not-ready", 1, None, "no startup-complete or listening line".into(), Vec::new());
    }
    if p.rows().iter().all(|(_, v)| v.is_none())
        && kv.tokens.is_none()
        && speculative.is_none()
        && optimizations.is_empty()
    {
        push("nothing-recognised", 1, None, "no phase or KV pool line recognised".into(), Vec::new());
    }
    let kept = if args_conflict.is_some() { None } else { args.and_then(|(_, a)| a) };
    let mut a = Audit {
        schema: SCHEMA.into(),
        tool: ToolInfo::default(),
        engine: if vllm {
            "vllm"
        } else if tabby {
            "tabbyapi"
        } else if omlx {
            "omlx"
        } else {
            "unknown"
        }
        .into(),
        version,
        lines: text.lines().count(),
        timestamps: first_t.is_some(),
        ready,
        phases: p,
        weights_gib,
        cuda_graphs_gib: graphs_gib,
        kv,
        compile,
        flags,
        optimizations,
        speculative,
        engine_args: kept.as_ref().map(|e| e.args.clone()),
        engine_args_withheld: kept.map(|e| e.withheld).unwrap_or_default(),
        engine_args_conflict: args_conflict,
        status: Status::Pass,
        baseline_group_sizes: None,
    };
    a.status = a.overall();
    a
}

/// How much growth counts as a phase regression.
#[derive(Debug, Clone, Copy)]
pub struct Thresholds {
    pub growth_pct: f64,
    pub min_growth_s: f64,
}

impl Default for Thresholds {
    fn default() -> Self {
        Thresholds { growth_pct: DEFAULT_GROWTH_PCT, min_growth_s: DEFAULT_MIN_GROWTH_S }
    }
}

impl Audit {
    fn overall(&self) -> Status {
        if self.flags.iter().any(|f| f.severity == "warn") { Status::Warn } else { Status::Pass }
    }

    /// Flags what got worse than `base`: phases that grew past the thresholds, a smaller KV pool, a compile cache
    /// the baseline loaded but this boot compiled, and warn flags the baseline did not have.
    pub fn against(&mut self, base: &Audit, th: Thresholds) {
        let mut added = Vec::new();
        for ((name, new), (_, old)) in self.phases.rows().into_iter().zip(base.phases.rows()) {
            let (Some(new), Some(old)) = (new, old) else { continue };
            if new > old * (1.0 + th.growth_pct / 100.0) && new - old >= th.min_growth_s {
                let need = if matches!(name, "compile_s" | "autotune_s" | "cuda_graphs_s" | "warmup_s") {
                    "N17"
                } else {
                    "N10"
                };
                added.push(Flag {
                    id: "phase-regression".into(),
                    need: need.into(),
                    severity: "warn".into(),
                    count: 1,
                    line: None,
                    detail: format!("{name} {new:.1} s vs {old:.1} s in the baseline ({:.2}x)", new / old.max(1e-9)),
                    values: vec![name.into()],
                    new: true,
                });
            }
        }
        // A changed hybrid-attention group layout is a fact about the boot worth printing, not a judgment: no flag.
        if !base.kv.group_sizes.is_empty()
            && !self.kv.group_sizes.is_empty()
            && base.kv.group_sizes != self.kv.group_sizes
        {
            self.baseline_group_sizes = Some(base.kv.group_sizes.clone());
        }
        if let (Some(new), Some(old)) = (self.kv.tokens, base.kv.tokens)
            && new < old
        {
            added.push(Flag {
                id: "kv-pool-shrank".into(),
                need: "N16".into(),
                severity: "warn".into(),
                count: 1,
                line: None,
                detail: format!("KV pool {new} tokens vs {old} in the baseline"),
                values: Vec::new(),
                new: true,
            });
        }
        let base_ids: Vec<&str> = base.flags.iter().map(|f| f.id.as_str()).collect();
        for f in &mut self.flags {
            f.new = !base_ids.contains(&f.id.as_str());
            // A cold compile is expected on a first boot, not after a baseline that loaded the same graphs.
            if f.id == "compile-cold" && matches!(base.compile.cache.as_str(), "warm" | "mixed") {
                f.severity = "warn".into();
                f.detail.push_str("; the baseline loaded its graphs from the cache");
            }
        }
        self.flags.extend(added);
        self.status = self.overall();
    }

    pub fn terminal(&self) -> String {
        let mut out = format!(
            "boot-audit: {}{}, {} lines, {}\n",
            self.engine,
            self.version.as_ref().map(|v| format!(" {v}")).unwrap_or_default(),
            self.lines,
            if self.timestamps { "timestamped" } else { "no timestamps: ready_s unknown" }
        );
        for (name, v) in self.phases.rows() {
            let Some(v) = v else { continue };
            let extra = match name {
                "weights_s" => self.weights_gib.map(|g| format!("  {g} GiB")),
                "cuda_graphs_s" => self.cuda_graphs_gib.map(|g| format!("  {g} GiB")),
                "compile_s" if self.compile.cache != "none" => Some(format!("  cache {}", self.compile.cache)),
                _ => None,
            };
            out.push_str(&format!("{name:14} {v:>9.2}{}\n", extra.unwrap_or_default()));
        }
        let kv = &self.kv;
        if let Some(t) = kv.tokens {
            out.push_str(&format!("kv pool        {t} tokens ({} pool(s))", kv.pools));
            if let Some(g) = kv.memory_gib {
                out.push_str(&format!(", {g} GiB"));
            }
            if let (Some(c), Some(r)) = (kv.max_concurrency, kv.per_request_tokens) {
                out.push_str(&format!(", {c}x at {r} tokens per request"));
            }
            if !kv.group_sizes.is_empty() {
                out.push_str(&format!("; KV groups {:?}", kv.group_sizes));
            }
            out.push('\n');
        }
        if let Some(base) = &self.baseline_group_sizes {
            out.push_str(&format!(
                "kv groups      {:?} -> {:?} in the baseline (changed)\n",
                base, self.kv.group_sizes
            ));
        }
        if !self.optimizations.is_empty() {
            out.push_str(&format!("optimizations  {} detected\n", self.optimizations.len()));
            for opt in self.optimizations.iter().take(6) {
                out.push_str(&format!("  - {opt}\n"));
            }
        }
        if let Some(sp) = &self.speculative {
            let mut parts = vec![format!("{} req(s)", sp.requests)];
            if let Some(tpc) = sp.mean_tok_per_cycle {
                parts.push(format!("{tpc:.2} tok/cycle"));
            }
            if let Some(acc) = sp.accept_rate_pct {
                if sp.proposed_drafts > 0 {
                    parts.push(format!("accept {acc:.1}% ({}/{})", sp.accepted_drafts, sp.proposed_drafts));
                } else {
                    parts.push(format!("accept {acc:.1}%"));
                }
            }
            if let Some(b) = sp.backbone_ms_per_cycle {
                parts.push(format!("backbone {b:.2} ms/cyc"));
            }
            if let Some(m) = sp.mtp_ms_per_cycle {
                parts.push(format!("mtp {m:.2} ms/cyc"));
            }
            if let Some(s) = sp.sample_ms_per_cycle {
                parts.push(format!("sample {s:.2} ms/cyc"));
            }
            if let Some(c) = sp.cache_ms_per_cycle {
                parts.push(format!("cache {c:.2} ms/cyc"));
            }
            out.push_str(&format!("speculative    {}\n", parts.join(" · ")));
        }
        for f in &self.flags {
            let sev = if f.severity == "warn" { "WARN" } else { "info" };
            let at = f.line.map(|l| format!(" line {l}")).unwrap_or_default();
            let new = if f.new { " (new)" } else { "" };
            // A matched flag shows what it matched (its values, else its first line); a derived one its detail.
            let shown = if f.values.is_empty() || f.line.is_none() { f.detail.clone() } else { f.values.join(", ") };
            out.push_str(&format!("{sev} {} [{}] x{}{at}{new}: {shown}\n", f.id, f.need, f.count));
        }
        let warn = self.flags.iter().filter(|f| f.severity == "warn").count();
        out.push_str(&format!("{}: {warn} warn, {} info flag(s)\n", self.status, self.flags.len() - warn));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefixes_continuations_and_midnight_are_normalised() {
        let log = "(Worker_TP1 pid=7) INFO 01-02 23:59:58.500 [x.py:1] Loading weights took 2.00 seconds\n\
                   2026-01-02 23:59:59,250 - WARNING - autotuner.py:9 - Autotuning process starts\n\
                   00:00:01.000 INFO:     Context: max_seq_len 4,096 tokens,\n\
                   \u{20}                      cache_size 65,536 tokens\n\
                   WARNING:lib.mod:plain warning\n\
                   a\rb\n";
        let l = lines(log);
        assert_eq!(l.len(), 6, "{l:?}");
        assert_eq!((l[0].proc_.as_str(), l[0].level.as_deref(), l[0].t), ("Worker_TP1", Some("INFO"), Some(86_398.5)));
        assert_eq!(l[0].msg, "Loading weights took 2.00 seconds");
        assert_eq!(
            (l[1].level.as_deref(), l[1].t, l[1].msg.as_str()),
            (Some("WARNING"), Some(86_399.25), "autotuner.py:9 - Autotuning process starts")
        );
        // Past midnight: the next day, and the wrapped line joined to its head.
        assert_eq!(
            (l[2].t, l[2].msg.as_str()),
            (Some(86_401.0), "Context: max_seq_len 4,096 tokens, cache_size 65,536 tokens")
        );
        assert_eq!((l[3].level.as_deref(), l[3].msg.as_str()), (Some("WARNING"), "lib.mod:plain warning"));
        assert_eq!((l[4].msg.as_str(), l[5].msg.as_str(), l[5].no), ("a", "b", 6));
        // docker --timestamps: its clock wins over the engine's.
        let d = lines("2026-01-02T10:00:00.5Z INFO 01-02 09:00:00 [x.py:1] hi\n");
        assert_eq!((d[0].t, d[0].msg.as_str()), (Some(36_000.5), "hi"));
    }

    #[test]
    fn engine_args_are_parsed_never_evaluated_and_keep_no_credentials() {
        let line = "(APIServer pid=1) INFO 01-15 10:00:00 [utils.py:1] non-default args: {'model_tag': '/model', \
                    'tensor_parallel_size': 2, 'enable_prefix_caching': True, 'api_key': ['k'], 'max_num_seqs': -1, \
                    'speculative_config': {'method': 'mtp', 'num_speculative_tokens': 3}, 'served_model_name': ['m']}\n";
        let a = audit(line);
        let args = a.engine_args.expect("parsed");
        let want = [
            ("enable_prefix_caching", "True"),
            ("max_num_seqs", "-1"),
            ("model_tag", "/model"),
            ("served_model_name", "['m']"),
            ("speculative_config", "{'method': 'mtp', 'num_speculative_tokens': 3}"),
            ("tensor_parallel_size", "2"),
        ];
        assert_eq!(args.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect::<Vec<_>>(), want);
        // A call is printed, not run; a value that is not a literal is kept as text, a dict that is not one is refused.
        assert_eq!(a.engine_args_withheld, ["api_key"], "its name only");
        let called = engine_args("{'a': __import__('os').system('x')}").unwrap();
        assert_eq!(called.args["a"], "__import__('os').system('x')");
        assert_eq!(engine_args("{'a': <Mode.X: 3>}"), None);
        assert_eq!(engine_args("{1: 2}"), None);
        assert_eq!(audit("INFO 01-15 10:00:00 [x.py:1] hi\n").engine_args, None);
        // Credentials by pattern, not by name: unseen names and a loader config that can carry storage secrets.
        let args = engine_args(
            "{'admin_api_key': 'k', 'otlp_headers': 'authorization=Bearer z', 'model_loader_extra_config': \
             {'s3_secret_access_key': 'z'}, 'HF_TOKEN': 'z', 'max_num_batched_tokens': 8192, 'tokenizer': '/tok'}",
        )
        .unwrap();
        assert_eq!(args.args.keys().collect::<Vec<_>>(), ["max_num_batched_tokens", "tokenizer"]);
        assert_eq!(args.withheld, ["HF_TOKEN", "admin_api_key", "model_loader_extra_config", "otlp_headers"]);
        // Nested dicts also redact credential entries recursively instead of leaking secrets verbatim.
        let nested = engine_args(
            "{'kv_transfer_config': {'kv_connector': 'Nixl', 'api_key': 'supersecret', 'nested': {'token': 't1'}}, \
             'tensor_parallel_size': 2}",
        )
        .unwrap();
        assert!(!nested.args["kv_transfer_config"].contains("supersecret"), "{:?}", nested.args);
        assert!(!nested.args["kv_transfer_config"].contains("t1"), "{:?}", nested.args);
        assert!(nested.args["kv_transfer_config"].contains("Nixl"), "{:?}", nested.args);
        assert_eq!(nested.withheld, ["kv_transfer_config.api_key", "kv_transfer_config.nested.token"]);
        // Constructor call expressions redact credential kwargs and nested dicts; non-ASCII escapes never panic.
        let call_and_utf8 = engine_args(
            "{'kv_transfer_config': KVTransferConfig(kv_connector='LMCache', api_key='topsekrit', \
             extra={'auth_token': 'tok9'}), 'note': 'caf\\é'}",
        )
        .unwrap();
        assert!(!call_and_utf8.args["kv_transfer_config"].contains("topsekrit"), "{:?}", call_and_utf8.args);
        assert!(!call_and_utf8.args["kv_transfer_config"].contains("tok9"), "{:?}", call_and_utf8.args);
        assert!(
            call_and_utf8.args["kv_transfer_config"].contains("kv_connector='LMCache'"),
            "{:?}",
            call_and_utf8.args
        );
        assert_eq!(call_and_utf8.args["note"], "caf\\é");
        assert_eq!(call_and_utf8.withheld, ["kv_transfer_config.api_key", "kv_transfer_config.extra.auth_token"]);
    }

    #[test]
    fn engine_args_lines_that_differ_fail_closed() {
        let line = |pid: u32, len: u32| {
            format!(
                "(APIServer pid={pid}) INFO 01-15 10:00:00 [utils.py:1] non-default args: {{'max_model_len': {len}}}\n"
            )
        };
        // Data-parallel ranks repeat one line: kept.
        let a = audit(&(line(1, 1) + &line(2, 1)));
        assert_eq!((a.engine_args.unwrap()["max_model_len"].as_str(), a.engine_args_conflict), ("1", None));
        // A log spanning two boots: the last boot is what ran, and the span is named.
        let a = audit(&(line(1, 1) + "INFO 01-15 10:00:01 [x.py:1] hi\n" + &line(1, 2)));
        assert_eq!((a.engine_args.unwrap()["max_model_len"].as_str(), a.engine_args_conflict), ("2", None));
        assert!(a.flags.iter().any(|f| f.id == "multiple-boots"), "{:?}", a.flags);
        // Whether a withheld argument is set differs too: the last boot's withheld name is kept, never its value.
        let keyed = "INFO 01-15 10:00:00 [utils.py:1] non-default args: {'max_model_len': 1, 'admin_key': 'sekrit'}\n";
        let a = audit(&(line(1, 1) + keyed));
        assert_eq!(a.engine_args_conflict, None);
        assert_eq!(a.engine_args.unwrap()["max_model_len"].as_str(), "1");
        assert_eq!(a.engine_args_withheld, ["admin_key"]);
        assert!(a.flags.iter().any(|f| f.id == "multiple-boots"), "{:?}", a.flags);
    }

    #[test]
    fn every_flag_names_a_registered_need() {
        let r: serde_json::Value = serde_json::from_str(include_str!("../needs.json")).unwrap();
        for (id, need, severity, pattern, _) in RULES {
            assert!(matches!(severity, "warn" | "info"), "{id}");
            if !pattern.is_empty() {
                re(pattern);
            }
            let n = r["needs"].as_array().unwrap().iter().find(|n| n["id"] == need).unwrap();
            let boot: Vec<&str> =
                n["checks"]["boot"].as_array().map_or(vec![], |a| a.iter().filter_map(|v| v.as_str()).collect());
            assert!(boot.contains(&id), "{id} is not a boot check of {need} in needs.json");
        }
    }

    #[test]
    fn omlx_boot_and_mtp_speculative_stats_are_parsed() {
        let log = "\
2026-12-27 10:00:00 INFO oMLX v0.4.1 starting server
2026-12-27 10:00:01 INFO Model size: 24.6 GB
2026-12-27 10:00:03 INFO Enabled FitQ W4A8 sparse MXFP4 projection + PagedCacheManager + memory_guard
2026-12-27 10:00:05 INFO Loaded model demo-model in 4.32s
2026-12-27 10:00:06 INFO Uvicorn running on http://127.0.0.1:8000
2026-12-27 10:00:12 INFO MTP[req=1] tokens=300 cycles=100 tok/cycle=3.00 accept=66.7% (200/300) backbone=4.0ms/cyc mtp=1.0ms/cyc sample=0.3ms/cyc cache=0.2ms/cyc
2026-12-27 10:00:20 INFO MTP[req=2] tokens=360 cycles=100 tok/cycle=3.60 accept=86.7% (260/300) backbone=4.4ms/cyc mtp=1.2ms/cyc sample=0.3ms/cyc cache=0.2ms/cyc
";
        let a = audit(log);
        assert_eq!(a.engine, "omlx");
        assert_eq!(a.version.as_deref(), Some("0.4.1"));
        assert!(a.ready);
        assert_eq!(a.phases.weights_s, Some(4.32));
        assert!(a.weights_gib.unwrap() > 22.0 && a.weights_gib.unwrap() < 23.5);
        assert!(!a.optimizations.is_empty());
        assert!(!a.flags.iter().any(|f| f.id == "nothing-recognised"), "{:?}", a.flags);
        let sp = a.speculative.as_ref().expect("speculative parsed");
        assert_eq!((sp.requests, sp.total_tokens, sp.total_cycles), (2, 660, 200));
        assert_eq!(sp.mean_tok_per_cycle, Some(3.3));
        assert_eq!((sp.accepted_drafts, sp.proposed_drafts), (460, 600));
        assert_eq!(sp.accept_rate_pct, Some(76.67));
        assert_eq!(sp.backbone_ms_per_cycle, Some(4.2));
        assert_eq!(sp.mtp_ms_per_cycle, Some(1.1));
        assert_eq!(sp.sample_ms_per_cycle, Some(0.3));
        assert_eq!(sp.cache_ms_per_cycle, Some(0.2));
        let term = a.terminal();
        assert!(term.contains("speculative    2 req(s) · 3.30 tok/cycle · accept 76.7% (460/600)"), "{term}");
        assert!(term.contains("optimizations  1 detected"), "{term}");
    }
}
