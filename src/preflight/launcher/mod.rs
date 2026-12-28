//! Inert static analysis of a serving launcher.
//!
//! The launcher is parsed by brush-parser and interpreted over a Bash subset without running anything: no shell,
//! `source`, `eval` or subprocess, ever. Variables come from `profile.env` only, never from this process. What cannot be
//! known statically (command substitution, a bare `$X` the profile does not set, a test on a file) becomes an
//! unresolved marker. An undecidable `if`/`case`/`&&`/`||` interprets every possible path on a copy and merges them: a
//! variable that differs between paths becomes unresolved, never "the last branch". A function body is interpreted at
//! each call with its arguments as `$1`..., its `local` names restored on return. A `for` over a known word list without
//! `break`/`continue` runs once per word; any other loop body is interpreted once, from a state where whatever any
//! iteration may assign is already unresolved, and merged with the path that runs no iteration. A file the profile maps
//! to a local copy is interpreted where it is sourced; after any other `source`, `eval` or `export $(...)` every
//! variable is unresolved, and a `case` with `;&`/`;;&` is undecided as a whole. Every path must end having started a
//! server this analysis follows, or exit with an error status; any other path end is reported where it happens.
//! Whatever the profile answered for code that is not read (inert commands, a TabbyAPI wrapper, sourced copies) is
//! listed in [`Analysis::assumed`].

use std::collections::{BTreeMap, BTreeSet};
use std::io::BufReader;
use std::sync::LazyLock;

use brush_parser::ast::{
    AndOr, ArithmeticExpr, ArithmeticTarget, Assignment, AssignmentName, AssignmentValue, BinaryOperator,
    BinaryPredicate, CaseClauseCommand, CaseItemPostAction, Command, CommandPrefixOrSuffixItem, CompoundCommand,
    CompoundList, ExtendedTestExpr, ForClauseCommand, FunctionDefinition, IfClauseCommand, IoFileRedirectKind,
    IoFileRedirectTarget, IoHereDocument, IoRedirect, Pipeline, Program, SimpleCommand, SourceLocation, TestExpr,
    UnaryOperator, UnaryPredicate,
};
use brush_parser::word::{
    self, DoubleQuotedTextKind, Parameter, ParameterExpr, ParameterTestType, SpecialParameter, TildeExpr, WordPiece,
    WordPieceWithSource,
};
use brush_parser::{ParseError, Parser, ParserOptions};
use regex::Regex;
use serde_json::{Map, Value};

use crate::schema::CommandRole;

/// Every unresolved value contains this prefix; unresolved serving arguments never PASS.
pub const UNRESOLVED: &str = "<unresolved:";

pub fn is_unresolved(s: &str) -> bool {
    s.contains(UNRESOLVED)
}

pub(super) fn marker(what: &str) -> String {
    // No whitespace inside, so field splitting keeps a marker whole.
    format!("{UNRESOLVED}{}>", what.replace(char::is_whitespace, "_"))
}

/// A serving flag as written: `--flag value` / `--flag=value`, or a bare `--flag`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Arg {
    Bare,
    Value(String),
}

impl Arg {
    pub fn text(&self) -> &str {
        match self {
            Arg::Bare => "true",
            Arg::Value(v) => v,
        }
    }
    /// Present and not written as false/0.
    pub fn enabled(&self) -> bool {
        !matches!(self.text(), "false" | "0")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// `vllm serve`, `python -m vllm...` or a `docker run` of a vLLM image.
    Vllm,
    /// `python -m sglang.launch_server`, `sglang serve`, or a `docker run` of an SGLang image.
    Sglang,
    /// `llama-server` or a `docker run` of a llama.cpp server image.
    LlamaCpp,
    /// A TabbyAPI YAML config written by a heredoc.
    Tabby,
    /// `env K=V ... bash script`: only the environment handed to another launcher is visible.
    Delegated,
}

/// One serving configuration the launcher may start.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub backend: Backend,
    /// Flag → (value, 1-based line). vLLM keys keep their `--` in vLLM's own spelling (see [`flags`]); Tabby and
    /// delegated keys are canonical (`port`, `max_seq_len`, `max_batch_size`, `vision`, ...).
    pub flags: BTreeMap<String, (Arg, usize)>,
    /// Unresolved argv words and the first one's line: a flag that looks missing may hide in them.
    pub unresolved: Option<(String, usize)>,
    /// The script a delegated configuration hands its environment to.
    pub delegate: Option<String>,
    /// The profile answer that made this a server this analysis follows, when one did (a declared wrapper).
    pub via: Option<String>,
    /// Line of the command or heredoc that produced it.
    pub line: usize,
    /// What a `docker run` of the engine gives its container; None for a bare launch.
    pub container: Option<Container>,
}

/// A vLLM container's image, bind mounts and environment, expanded like the argv (words may be unresolved).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Container {
    /// The image reference and its line.
    pub image: (String, usize),
    /// (host path or volume name, container path, line) per `-v`/`--volume`/`--mount type=bind`.
    pub mounts: Vec<(String, String, usize)>,
    /// `-e`/`--env` NAME → (value, line); `-e NAME` passes the host's value, which is unresolved here.
    pub env: BTreeMap<String, (String, usize)>,
    /// An `--env-file` may set names the `-e` options do not.
    pub env_file: bool,
}

impl Container {
    /// The deepest mount holding container path `path` (nested mounts: the deepest wins).
    pub fn mount_of(&self, path: &str) -> Option<&(String, String, usize)> {
        let path = path.trim_end_matches('/');
        self.mounts
            .iter()
            .filter(|(_, target, _)| {
                let target = target.trim_end_matches('/');
                path == target || path.strip_prefix(target).is_some_and(|rest| rest.starts_with('/'))
            })
            .max_by_key(|(_, target, _)| target.trim_end_matches('/').len())
    }

    /// The deepest mount that holds `path` or sits below it. A cache root persists through a mount of the
    /// subdirectory the engine writes to, not only through a mount of the root itself.
    pub fn covers(&self, path: &str) -> Option<&(String, String, usize)> {
        let path = path.trim_end_matches('/');
        self.mounts
            .iter()
            .filter(|(_, target, _)| {
                let target = target.trim_end_matches('/');
                path == target
                    || path.strip_prefix(target).is_some_and(|rest| rest.starts_with('/'))
                    || target.strip_prefix(path).is_some_and(|rest| rest.starts_with('/'))
            })
            .max_by_key(|(_, target, _)| target.trim_end_matches('/').len())
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Analysis {
    pub configs: Vec<Config>,
    /// (line, why) for every path end that started no server this analysis follows, or, when every path exits with an
    /// error status first, the last such exit. Empty only when some path starts a server.
    pub unserved: Vec<(usize, String)>,
    /// (line, what) for every profile answer the analysis relied on, once each, in the order first used.
    pub assumed: Vec<(usize, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseFailure {
    pub line: usize,
    pub message: String,
}

/// What the profile states about the launcher: its inputs, and the code it runs or sources that is not in it.
#[derive(Debug, Clone, Default)]
pub struct Inputs {
    /// The complete launcher environment; names that are numbers are its arguments (`$1`, `$2`, ...).
    pub env: BTreeMap<String, String>,
    /// Environment names a delegated launcher reads → canonical keys.
    pub delegated_env: BTreeMap<String, String>,
    /// Commands by path or basename → what they do.
    pub commands: BTreeMap<String, CommandRole>,
    /// Sourced files by path or basename → (the local copy's name, its text).
    pub sources: BTreeMap<String, (String, String)>,
}

/// The entry for `word`: an entry with a `/` names that exact path, any other a basename.
pub(super) fn named<'m, T>(map: &'m BTreeMap<String, T>, word: &str) -> Option<(&'m String, &'m T)> {
    map.get_key_value(word).or_else(|| map.get_key_value(basename(word)))
}

/// Interpret `text` with `inputs.env` as the complete launcher environment.
pub fn analyze(text: &str, inputs: &Inputs) -> Result<Analysis, ParseFailure> {
    let program =
        Parser::new(BufReader::new(text.as_bytes()), &options()).parse_program().map_err(|e| failure(&e, text))?;
    let mut sources = BTreeMap::new();
    for (key, (local, text)) in &inputs.sources {
        let parsed = Parser::new(BufReader::new(text.as_bytes()), &options()).parse_program().map_err(|e| {
            let f = failure(&e, text);
            ParseFailure { line: 1, message: format!("sourced copy {local}:{}: {}", f.line, f.message) }
        })?;
        sources.insert(key.clone(), (local.clone(), parsed));
    }
    let (args, names): (Vec<_>, Vec<_>) =
        inputs.env.iter().partition(|(k, _)| !k.is_empty() && k.bytes().all(|b| b.is_ascii_digit()));
    let mut vars: Env = names.into_iter().map(|(k, v)| (k.clone(), Val::Str(v.clone()))).collect();
    let mut args: Vec<(u64, &String)> = args.into_iter().map(|(k, v)| (k.parse().unwrap_or(0), v)).collect();
    args.sort();
    let args: Vec<String> = args.into_iter().map(|(_, v)| v.clone()).collect();
    // Without numeric names the arguments are unknown: the real launcher may be given any.
    if !args.is_empty() {
        vars.insert(ARGS.into(), Val::Arr(args.clone()));
    }
    let mut it = Interp {
        inputs,
        sources: &sources,
        bodies: Vec::new(),
        frames: Vec::new(),
        generated: Vec::new(),
        depth: 0,
        branch_steps: 0,
        capture_depth: 0,
        served: false,
        failed: None,
        out: Analysis::default(),
    };
    if !args.is_empty() {
        it.assume(1, format!("the launcher runs with arguments {args:?} (profile env 1..{})", args.len()));
    }
    if program.complete_commands.iter().all(|list| !matches!(it.list(&mut vars, list), Flow::Exit(_))) {
        let last = program.complete_commands.last().and_then(|l| l.location()).map_or(1, |s| s.end.line);
        it.end(&vars, last, Some(format!("reaches the end of the script at line {last}")));
    }
    if it.out.unserved.is_empty() && !it.served {
        let l = it.failed.unwrap_or(1);
        it.out
            .unserved
            .push((l, format!("Every path exits by line {l} before a serving command, with this profile.env")));
    }
    // A generated config a non-entrypoint command read and no server ever did is not a serving configuration:
    // its rows would certify a server that nothing starts.
    let rejected: BTreeSet<usize> = it.generated.iter().filter(|g| g.rejected && !g.read).map(|g| g.index).collect();
    if !rejected.is_empty() {
        it.out.configs = std::mem::take(&mut it.out.configs)
            .into_iter()
            .enumerate()
            .filter_map(|(i, c)| (!rejected.contains(&i)).then_some(c))
            .collect();
    }
    Ok(it.out)
}

/// A launcher planned as a JSON argv: `["run", <docker options>, IMAGE, <engine args>]` (optionally led by
/// `docker`/`podman`) or a bare engine argv. Exact: there is no shell to interpret.
pub fn json_argv(text: &str) -> Result<Config, String> {
    let argv: Vec<String> = serde_json::from_str(text).map_err(|e| format!("JSON argv: {e}"))?;
    let args: Vec<(String, usize)> = argv.into_iter().map(|a| (a, 1)).collect();
    let mut start = usize::from(args.first().is_some_and(|a| matches!(basename(&a.0), "docker" | "podman")));
    let mut container = None;
    if args.get(start).is_some_and(|a| a.0 == "run") {
        start += 1;
        let run = start;
        start += after_image(&args[start..]);
        container = container_facts(&args[run..start]);
    }
    let engine_args = &args[start..];
    let (backend, parsed_flags) = if serves_sglang(engine_args)
        || container.as_ref().is_some_and(|c| c.image.0.to_ascii_lowercase().contains("sglang"))
    {
        (Backend::Sglang, sglang_flags(engine_args))
    } else if serves_llama_cpp(engine_args)
        || container.as_ref().is_some_and(|c| c.image.0.to_ascii_lowercase().contains("llama.cpp"))
    {
        (Backend::LlamaCpp, llama_cpp_flags(engine_args))
    } else {
        (Backend::Vllm, flags(engine_args))
    };
    Ok(Config { backend, flags: parsed_flags, unresolved: None, delegate: None, via: None, line: 1, container })
}

pub(super) fn failure(e: &ParseError, text: &str) -> ParseFailure {
    let line = match e {
        ParseError::ParsingNear(p) => p.line,
        ParseError::Tokenizing { position: Some(p), .. } => p.line,
        _ => text.lines().count().max(1),
    };
    ParseFailure { line, message: e.to_string() }
}

pub(super) fn options() -> ParserOptions {
    ParserOptions::default()
}

pub(super) fn line(node: &impl SourceLocation) -> Option<usize> {
    node.location().map(|s| s.start.line)
}

pub(super) fn basename(s: &str) -> &str {
    s.rsplit('/').next().unwrap_or(s)
}

// ---------------------------------------------------------------------------------------------
// Values and word expansion
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Val {
    Str(String),
    Arr(Vec<String>),
    /// Only as a saved outer value (`saved_key`): the name was unset before it became local.
    Unset,
}

pub(super) type Env = BTreeMap<String, Val>;

/// Reserved entries; the `?` keeps them out of every shell name. STARTED is YES once the path started a server, else
/// why that is unknown (absent: it started none). OPAQUE says why a name the script never assigned is unknown rather
/// than unset: code that was not read may have set it.
pub(super) const STARTED: &str = "started?";
pub(super) const OPAQUE: &str = "opaque?";
/// Among a block's assigned names: an assignment whose target is computed (`printf -v "$k"`): any name.
pub(super) const DYNAMIC: &str = "dynamic?";
/// The positional parameters (`$1`, `"$@"`, `$#`): an array when known, otherwise absent or a marker.
pub(super) const ARGS: &str = "@?";
pub(super) const YES: &str = "yes";
/// Calls nested deeper than this are not followed.
pub(super) const MAX_CALLS: usize = 16;
/// A `for` over more words than this runs as an unknown number of iterations.
pub(super) const MAX_ITERATIONS: usize = 64;

/// The entry holding `name`'s function definition on a path: an index into `Interp::bodies`. Paths that define it
/// differently, or only some of them, merge into an unresolved marker, and a call then runs code that is not followed.
pub(super) fn fn_key(name: &str) -> String {
    format!("{name}()?")
}

/// The entry holding `name`'s value from before it became local to the call at `depth`, restored when that call returns.
pub(super) fn saved_key(depth: usize, name: &str) -> String {
    format!("{name}@{depth}?")
}

/// `name`'s definition on this path: None when it is no function, Some(None) when it differs between paths.
pub(super) fn definition<'b>(
    env: &Env,
    bodies: &[&'b FunctionDefinition],
    name: &str,
) -> Option<Option<&'b FunctionDefinition>> {
    let Val::Str(i) = env.get(&fn_key(name))? else { return Some(None) };
    Some(i.parse().ok().and_then(|i: usize| bodies.get(i).copied()))
}

/// Unless the path already started a server, whether it did is unknown from here (the first reason is kept).
pub(super) fn may_start(env: &mut Env, why: String) {
    env.entry(STARTED.to_string()).or_insert(Val::Str(why));
}

/// Drop a `#` comment that starts a word outside quotes.
pub fn uncomment(line: &str) -> &str {
    let (mut quote, mut escaped, mut blank_before) = (None, false, true);
    for (i, c) in line.char_indices() {
        if escaped {
            escaped = false;
        } else if c == '\\' && quote != Some('\'') {
            escaped = true;
        } else if c == '"' || c == '\'' {
            if quote == Some(c) {
                quote = None;
            } else if quote.is_none() {
                quote = Some(c);
            }
        } else if c == '#' && quote.is_none() && blank_before {
            return &line[..i];
        }
        blank_before = c.is_whitespace();
    }
    line
}

pub(super) fn unquote_yaml(v: &str) -> &str {
    for q in ['"', '\''] {
        if let Some(inner) = v.strip_prefix(q).and_then(|s| s.strip_suffix(q)) {
            return inner;
        }
    }
    v
}

mod engine;
mod expand;
mod interp;
#[cfg(test)]
mod tests;

use engine::*;
use expand::*;
use interp::*;
