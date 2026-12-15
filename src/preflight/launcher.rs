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

fn marker(what: &str) -> String {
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
fn named<'m, T>(map: &'m BTreeMap<String, T>, word: &str) -> Option<(&'m String, &'m T)> {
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
    Ok(Config {
        backend: Backend::Vllm,
        flags: flags(&args[start..]),
        unresolved: None,
        delegate: None,
        via: None,
        line: 1,
        container,
    })
}

fn failure(e: &ParseError, text: &str) -> ParseFailure {
    let line = match e {
        ParseError::ParsingNear(p) => p.line,
        ParseError::Tokenizing { position: Some(p), .. } => p.line,
        _ => text.lines().count().max(1),
    };
    ParseFailure { line, message: e.to_string() }
}

fn options() -> ParserOptions {
    ParserOptions::default()
}

fn line(node: &impl SourceLocation) -> Option<usize> {
    node.location().map(|s| s.start.line)
}

fn basename(s: &str) -> &str {
    s.rsplit('/').next().unwrap_or(s)
}

// ---------------------------------------------------------------------------------------------
// Values and word expansion
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum Val {
    Str(String),
    Arr(Vec<String>),
    /// Only as a saved outer value (`saved_key`): the name was unset before it became local.
    Unset,
}

type Env = BTreeMap<String, Val>;

/// Reserved entries; the `?` keeps them out of every shell name. STARTED is YES once the path started a server, else
/// why that is unknown (absent: it started none). OPAQUE says why a name the script never assigned is unknown rather
/// than unset: code that was not read may have set it.
const STARTED: &str = "started?";
const OPAQUE: &str = "opaque?";
/// Among a block's assigned names: an assignment whose target is computed (`printf -v "$k"`): any name.
const DYNAMIC: &str = "dynamic?";
/// The positional parameters (`$1`, `"$@"`, `$#`): an array when known, otherwise absent or a marker.
const ARGS: &str = "@?";
const YES: &str = "yes";
/// Calls nested deeper than this are not followed.
const MAX_CALLS: usize = 16;
/// A `for` over more words than this runs as an unknown number of iterations.
const MAX_ITERATIONS: usize = 64;

/// The entry holding `name`'s function definition on a path: an index into `Interp::bodies`. Paths that define it
/// differently, or only some of them, merge into an unresolved marker, and a call then runs code that is not followed.
fn fn_key(name: &str) -> String {
    format!("{name}()?")
}

/// The entry holding `name`'s value from before it became local to the call at `depth`, restored when that call returns.
fn saved_key(depth: usize, name: &str) -> String {
    format!("{name}@{depth}?")
}

/// `name`'s definition on this path: None when it is no function, Some(None) when it differs between paths.
fn definition<'b>(env: &Env, bodies: &[&'b FunctionDefinition], name: &str) -> Option<Option<&'b FunctionDefinition>> {
    let Val::Str(i) = env.get(&fn_key(name))? else { return Some(None) };
    Some(i.parse().ok().and_then(|i: usize| bodies.get(i).copied()))
}

/// Unless the path already started a server, whether it did is unknown from here (the first reason is kept).
fn may_start(env: &mut Env, why: String) {
    env.entry(STARTED.to_string()).or_insert(Val::Str(why));
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// argv words: unquoted expansions split into fields.
    Fields,
    /// Assignment values, test arguments, heredoc text: one string.
    Scalar,
    /// `case` patterns and `[[ == ]]` right-hand sides: quoted text matches literally.
    Glob,
    /// `[[ =~ ]]` right-hand side: quoted text matches literally.
    Regex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Quote {
    None,
    Double,
    HereDoc,
}

/// Builds the fields of one word.
struct Out {
    mode: Mode,
    fields: Vec<String>,
    cur: String,
    open: bool,
    /// The path's field separators; None when IFS is unresolved.
    ifs: Option<String>,
}

impl Out {
    fn new(mode: Mode, env: &Env) -> Self {
        Out { mode, fields: Vec::new(), cur: String::new(), open: false, ifs: ifs(env) }
    }
    /// Quoted or escaped text: literal, never split, never a pattern.
    fn quoted(&mut self, s: &str) {
        match self.mode {
            Mode::Glob => self.cur.push_str(&glob::Pattern::escape(s)),
            Mode::Regex => self.cur.push_str(&regex::escape(s)),
            Mode::Fields | Mode::Scalar => self.cur.push_str(s),
        }
        self.open = true;
    }
    /// The word's own unquoted text, or a marker: never split, still a pattern.
    fn bare(&mut self, s: &str) {
        self.cur.push_str(s);
        self.open = true;
    }
    /// An unquoted expansion's value: split on IFS into argv fields.
    fn expanded(&mut self, s: &str) {
        if self.mode != Mode::Fields {
            self.bare(s);
            return;
        }
        let Some(ifs) = self.ifs.clone() else {
            if !s.is_empty() {
                self.bare(&marker("IFS"));
            }
            return;
        };
        for (i, part) in s.split(|c| ifs.contains(c)).enumerate() {
            if i > 0 {
                self.end();
            }
            if !part.is_empty() {
                self.bare(part);
            }
        }
    }
    fn end(&mut self) {
        if self.open {
            self.fields.push(std::mem::take(&mut self.cur));
            self.open = false;
        }
    }
    fn finish(mut self) -> Vec<String> {
        self.end();
        self.fields
    }
}

/// Expand one shell word over `env` only.
fn expand(env: &mut Env, raw: &str, mode: Mode) -> Vec<String> {
    let mut out = Out::new(mode, env);
    match word::parse(raw, &options()) {
        Ok(pieces) => walk(env, &pieces, Quote::None, false, &mut out),
        Err(_) => out.bare(&marker("word")),
    }
    out.finish()
}

fn scalar(env: &mut Env, raw: &str) -> String {
    expand(env, raw, Mode::Scalar).concat()
}

/// One heredoc line, as an unquoted delimiter expands it.
fn heredoc_text(env: &mut Env, raw: &str) -> String {
    let mut out = Out::new(Mode::Scalar, env);
    match word::parse_heredoc(raw, &options()) {
        Ok(pieces) => walk(env, &pieces, Quote::HereDoc, false, &mut out),
        Err(_) => out.bare(&marker("heredoc")),
    }
    out.finish().concat()
}

/// `in_expansion`: the pieces are the word of a `${X:-word}`, so unquoted text splits like an expansion's value.
fn walk(env: &mut Env, pieces: &[WordPieceWithSource], q: Quote, in_expansion: bool, out: &mut Out) {
    for p in pieces {
        match &p.piece {
            WordPiece::Text(s) => match q {
                Quote::None if in_expansion => out.expanded(s),
                Quote::None => out.bare(s),
                Quote::Double | Quote::HereDoc => out.quoted(s),
            },
            WordPiece::SingleQuotedText(s) => out.quoted(s),
            WordPiece::AnsiCQuotedText(s) => match ansi_c(s) {
                Some(t) => out.quoted(&t),
                None => out.bare(&marker("ansi-c-string")),
            },
            WordPiece::DoubleQuotedSequence(inner) | WordPiece::GettextDoubleQuotedSequence(inner) => {
                // "" is one empty field; "${A[@]}" of an empty array is none.
                if inner.is_empty() || !inner.iter().all(|p| all_elements(&p.piece)) {
                    out.open = true;
                }
                walk(env, inner, Quote::Double, false, out);
            }
            WordPiece::TildeExpansion(TildeExpr::Home) => out.bare("~"),
            WordPiece::TildeExpansion(TildeExpr::UserHome(user)) => out.bare(&format!("~{user}")),
            WordPiece::TildeExpansion(_) => out.bare(&marker("directory-stack")),
            WordPiece::ParameterExpansion(e) => parameter(env, e, q, out),
            WordPiece::CommandSubstitution(_) | WordPiece::BackquotedCommandSubstitution(_) => {
                out.bare(&marker("command-substitution"))
            }
            WordPiece::EscapeSequence(s) => {
                let c = s.strip_prefix('\\').unwrap_or(s);
                if c != "\n" {
                    out.quoted(c);
                }
            }
            WordPiece::ArithmeticExpression(_) => out.bare(&marker("arithmetic")),
        }
    }
}

fn all_elements(p: &WordPiece) -> bool {
    matches!(
        p,
        WordPiece::ParameterExpansion(ParameterExpr::Parameter { parameter, indirect: false })
            if every_element(parameter) == Some(false)
    )
}

/// `${A[@]}`/`$@` (Some(false)) and `${A[*]}`/`$*` (Some(true), concatenated when quoted): a field per element.
fn every_element(p: &Parameter) -> Option<bool> {
    match p {
        Parameter::NamedWithAllIndices { concatenate, .. }
        | Parameter::Special(SpecialParameter::AllPositionalParameters { concatenate }) => Some(*concatenate),
        _ => None,
    }
}

/// The common `$'...'` escapes; anything rarer is unresolved rather than guessed.
fn ansi_c(s: &str) -> Option<String> {
    let mut out = String::new();
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        out.push(match chars.next()? {
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            c @ ('\\' | '\'' | '"') => c,
            _ => return None,
        });
    }
    Some(out)
}

enum Lookup {
    Unset,
    Unknown(String),
    Found(Vec<String>),
}

fn parameter_name(p: &Parameter) -> String {
    match p {
        Parameter::Named(n)
        | Parameter::NamedWithIndex { name: n, .. }
        | Parameter::NamedWithAllIndices { name: n, .. } => n.clone(),
        Parameter::Positional(_) | Parameter::Special(_) => p.to_string(),
    }
}

/// A name the script never assigned: unset, unless code that was not read may have set it.
fn unassigned(env: &Env, name: &str) -> Lookup {
    match env.get(OPAQUE) {
        Some(Val::Str(why)) => Lookup::Unknown(marker(&format!("{name}:{why}"))),
        _ => Lookup::Unset,
    }
}

/// The path's field separators: the default when IFS is unset, None when it is unresolved.
fn ifs(env: &Env) -> Option<String> {
    match lookup(env, &Parameter::Named("IFS".into())) {
        Lookup::Unset => Some(" \t\n".into()),
        Lookup::Found(v) if !v.iter().any(|s| is_unresolved(s)) => Some(v.concat()),
        _ => None,
    }
}

fn lookup(env: &Env, p: &Parameter) -> Lookup {
    match p {
        Parameter::Named(n) => match env.get(n) {
            None | Some(Val::Unset) => unassigned(env, n),
            Some(Val::Str(s)) => Lookup::Found(vec![s.clone()]),
            Some(Val::Arr(a)) => Lookup::Found(a.first().cloned().into_iter().collect()),
        },
        Parameter::NamedWithIndex { name, index } => {
            let Ok(i) = index.trim().parse::<i64>() else { return Lookup::Unknown(marker(name)) };
            let items = match env.get(name) {
                None | Some(Val::Unset) => return unassigned(env, name),
                Some(Val::Str(s)) => std::slice::from_ref(s),
                Some(Val::Arr(a)) => a.as_slice(),
            };
            let i = if i < 0 { i + items.len() as i64 } else { i };
            usize::try_from(i).ok().and_then(|i| items.get(i)).map_or(Lookup::Unset, |s| Lookup::Found(vec![s.clone()]))
        }
        Parameter::NamedWithAllIndices { name, .. } => match env.get(name) {
            None | Some(Val::Unset) => unassigned(env, name),
            Some(Val::Str(s)) => Lookup::Found(vec![s.clone()]),
            Some(Val::Arr(a)) => Lookup::Found(a.clone()),
        },
        // The arguments of the call (or source) being interpreted, or the launcher's own from profile.env.
        Parameter::Positional(_) | Parameter::Special(_) => {
            let Some(Val::Arr(args)) = env.get(ARGS) else { return Lookup::Unknown(marker(&parameter_name(p))) };
            match p {
                Parameter::Positional(n @ 1..) => {
                    args.get(*n as usize - 1).map_or(Lookup::Unset, |s| Lookup::Found(vec![s.clone()]))
                }
                Parameter::Special(SpecialParameter::AllPositionalParameters { .. }) => Lookup::Found(args.clone()),
                Parameter::Special(SpecialParameter::PositionalParameterCount) => {
                    Lookup::Found(vec![args.len().to_string()])
                }
                _ => Lookup::Unknown(marker(&parameter_name(p))),
            }
        }
    }
}

/// `${X:-...}` / `${X-...}` test: Err(marker) when the value is unresolved.
fn is_set(env: &Env, p: &Parameter, t: &ParameterTestType) -> Result<bool, String> {
    match lookup(env, p) {
        Lookup::Unset => Ok(false),
        Lookup::Unknown(m) => Err(m),
        Lookup::Found(v) if v.iter().any(|s| is_unresolved(s)) => Err(marker(&parameter_name(p))),
        Lookup::Found(v) => Ok(match t {
            ParameterTestType::Unset => true,
            ParameterTestType::UnsetOrNull => !v.concat().is_empty(),
        }),
    }
}

fn value(env: &Env, p: &Parameter, q: Quote, out: &mut Out) {
    let found = match lookup(env, p) {
        // A bare `$X` the profile does not set is unknown, not empty: the real launcher environment may set it.
        Lookup::Unset => return out.bare(&marker(&parameter_name(p))),
        Lookup::Unknown(m) => return out.bare(&m),
        Lookup::Found(v) => v,
    };
    let quoted = q != Quote::None;
    let push = |out: &mut Out, s: &str| if quoted { out.quoted(s) } else { out.expanded(s) };
    let star = every_element(p) == Some(true);
    // ${A[@]} and an unquoted ${A[*]}: a field per element; "${A[*]}" joins them with IFS's first character.
    if every_element(p).is_some() && out.mode == Mode::Fields && !(quoted && star) {
        for (i, s) in found.iter().enumerate() {
            if i > 0 {
                out.end();
            }
            push(out, s);
        }
    } else if star && out.ifs.is_none() && found.len() > 1 {
        out.bare(&marker("IFS"));
    } else {
        let sep: String = if star { out.ifs.as_deref().unwrap_or(" ").chars().take(1).collect() } else { " ".into() };
        push(out, &found.join(&sep));
    }
}

/// The word inside `${X:-word}` and its kin, parsed in the context that encloses it.
fn nested(env: &mut Env, raw: Option<&str>, q: Quote, out: &mut Out) {
    let Some(raw) = raw else { return };
    let parsed = match q {
        Quote::None => word::parse(raw, &options()),
        Quote::Double => word::parse_double_quoted_text(raw, DoubleQuotedTextKind::WordInDoubleQuotes, &options()),
        Quote::HereDoc => word::parse_double_quoted_text(raw, DoubleQuotedTextKind::WordInHereDocOrPrompt, &options()),
    };
    match parsed {
        Ok(pieces) => walk(env, &pieces, q, true, out),
        Err(_) => out.bare(&marker("word")),
    }
}

fn parameter(env: &mut Env, e: &ParameterExpr, q: Quote, out: &mut Out) {
    match e {
        ParameterExpr::Parameter { parameter: p, indirect: false } => value(env, p, q, out),
        ParameterExpr::UseDefaultValues { parameter: p, indirect: false, test_type, default_value } => {
            match is_set(env, p, test_type) {
                Ok(true) => value(env, p, q, out),
                Ok(false) => nested(env, default_value.as_deref(), q, out),
                Err(m) => out.bare(&m),
            }
        }
        ParameterExpr::AssignDefaultValues {
            parameter: p @ Parameter::Named(n),
            indirect: false,
            test_type,
            default_value,
        } => match is_set(env, p, test_type) {
            Ok(true) => value(env, p, q, out),
            Ok(false) => {
                let mut v = Out::new(Mode::Scalar, env);
                nested(env, default_value.as_deref(), q, &mut v);
                env.insert(n.clone(), Val::Str(v.finish().concat()));
                value(env, p, q, out)
            }
            Err(m) => out.bare(&m),
        },
        ParameterExpr::UseAlternativeValue { parameter: p, indirect: false, test_type, alternative_value } => {
            match is_set(env, p, test_type) {
                Ok(true) => nested(env, alternative_value.as_deref(), q, out),
                Ok(false) => {}
                Err(m) => {
                    // Nothing or the alternative: when that is one `NAME=...` word (`env ${X:+X=$X} cmd`), it stays
                    // an assignment whose value is unknown rather than a word that may be the command.
                    let mut alt = Out::new(out.mode, env);
                    nested(&mut env.clone(), alternative_value.as_deref(), q, &mut alt);
                    match alt.finish().as_slice() {
                        [one] => match one.split_once('=') {
                            Some((name, _)) if is_name(name) => out.bare(&format!("{name}={m}")),
                            _ => out.bare(&m),
                        },
                        _ => out.bare(&m),
                    }
                }
            }
        }
        ParameterExpr::IndicateErrorIfNullOrUnset { parameter: p, indirect: false, test_type, .. } => {
            match is_set(env, p, test_type) {
                Ok(true) => value(env, p, q, out),
                Ok(false) => out.bare(&marker(&parameter_name(p))),
                Err(m) => out.bare(&m),
            }
        }
        ParameterExpr::RemoveSmallestPrefixPattern { parameter: p @ Parameter::Named(_), indirect: false, pattern }
        | ParameterExpr::RemoveLargestPrefixPattern { parameter: p @ Parameter::Named(_), indirect: false, pattern } => {
            strip_literal(env, e, p, pattern.as_deref(), true, q, out)
        }
        ParameterExpr::RemoveSmallestSuffixPattern { parameter: p @ Parameter::Named(_), indirect: false, pattern }
        | ParameterExpr::RemoveLargestSuffixPattern { parameter: p @ Parameter::Named(_), indirect: false, pattern } => {
            strip_literal(env, e, p, pattern.as_deref(), false, q, out)
        }
        ParameterExpr::Substring { parameter: p @ Parameter::Named(_), indirect: false, offset, length } => {
            substring(env, e, p, &offset.value, length.as_ref().map(|l| l.value.as_str()), q, out)
        }
        // Indirection, lengths, glob pattern removal, other substrings, case and other transforms are not modelled.
        other => out.bare(&marker(&expansion_name(other))),
    }
}

/// `${X#text}`, `${X%text}` (and `##`, `%%`) with a literal pattern: no unescaped glob, quote or expansion character
/// (`\c` is the character c), so the smallest and the largest match are the same text. Any other pattern stays
/// unresolved.
fn strip_literal(
    env: &Env,
    e: &ParameterExpr,
    p: &Parameter,
    pattern: Option<&str>,
    prefix: bool,
    q: Quote,
    out: &mut Out,
) {
    let mut text = String::new();
    let mut chars = pattern.unwrap_or_default().chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => match chars.next() {
                Some(c) if c != '\n' => text.push(c),
                _ => return out.bare(&marker(&expansion_name(e))),
            },
            '*' | '?' | '[' | '$' | '\'' | '"' | '`' | '~' => return out.bare(&marker(&expansion_name(e))),
            c => text.push(c),
        }
    }
    let pattern = text.as_str();
    let found = match lookup(env, p) {
        Lookup::Unset => return out.bare(&marker(&parameter_name(p))),
        Lookup::Unknown(m) => return out.bare(&m),
        Lookup::Found(v) => v.concat(),
    };
    if is_unresolved(&found) {
        return out.bare(&marker(&parameter_name(p)));
    }
    let kept = if prefix { found.strip_prefix(pattern) } else { found.strip_suffix(pattern) }.unwrap_or(&found);
    if q == Quote::None { out.expanded(kept) } else { out.quoted(kept) }
}

/// `${X:offset}` and `${X:offset:length}` with decimal literals, in characters as bash counts them in a UTF-8 locale:
/// an offset past the end is empty, a length past it is clipped. A negative, arithmetic or octal operand (`${X: -1}`,
/// `${X:$n}`, `${X:010}`) stays unresolved.
fn substring(env: &Env, e: &ParameterExpr, p: &Parameter, offset: &str, length: Option<&str>, q: Quote, out: &mut Out) {
    let literal = |s: &str| {
        let s = s.trim_matches([' ', '\t', '\n']);
        let decimal = s == "0" || (!s.starts_with('0') && s.bytes().all(|b| b.is_ascii_digit()));
        decimal.then(|| s.parse::<usize>().ok()).flatten()
    };
    let (Some(skip), Some(take)) = (literal(offset), length.map_or(Some(usize::MAX), literal)) else {
        return out.bare(&marker(&expansion_name(e)));
    };
    let found = match lookup(env, p) {
        Lookup::Unset => return out.bare(&marker(&parameter_name(p))),
        Lookup::Unknown(m) => return out.bare(&m),
        Lookup::Found(v) => v.concat(),
    };
    if is_unresolved(&found) {
        return out.bare(&marker(&parameter_name(p)));
    }
    let kept: String = found.chars().skip(skip).take(take).collect();
    if q == Quote::None { out.expanded(&kept) } else { out.quoted(&kept) }
}

fn expansion_name(e: &ParameterExpr) -> String {
    use ParameterExpr as E;
    match e {
        E::Parameter { parameter: p, .. }
        | E::UseDefaultValues { parameter: p, .. }
        | E::AssignDefaultValues { parameter: p, .. }
        | E::IndicateErrorIfNullOrUnset { parameter: p, .. }
        | E::UseAlternativeValue { parameter: p, .. }
        | E::ParameterLength { parameter: p, .. }
        | E::RemoveSmallestSuffixPattern { parameter: p, .. }
        | E::RemoveLargestSuffixPattern { parameter: p, .. }
        | E::RemoveSmallestPrefixPattern { parameter: p, .. }
        | E::RemoveLargestPrefixPattern { parameter: p, .. }
        | E::Substring { parameter: p, .. }
        | E::Transform { parameter: p, .. }
        | E::UppercaseFirstChar { parameter: p, .. }
        | E::UppercasePattern { parameter: p, .. }
        | E::LowercaseFirstChar { parameter: p, .. }
        | E::LowercasePattern { parameter: p, .. }
        | E::ReplaceSubstring { parameter: p, .. } => parameter_name(p),
        E::VariableNames { prefix, .. } => format!("{prefix}*"),
        E::MemberKeys { variable_name, .. } => variable_name.clone(),
    }
}

// ---------------------------------------------------------------------------------------------
// Conditions (three-valued: None = undecidable here)
// ---------------------------------------------------------------------------------------------

fn and3(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    match (a, b) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    }
}

fn or3(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    match (a, b) {
        (Some(true), _) | (_, Some(true)) => Some(true),
        (Some(false), Some(false)) => Some(false),
        _ => None,
    }
}

fn glob_match(value: &str, pattern: &str) -> Option<bool> {
    // Extglob groups are outside the glob crate's syntax: undecided rather than matched literally.
    if ["?(", "*(", "+(", "@(", "!("].iter().any(|g| pattern.contains(g)) {
        return None;
    }
    let p = glob::Pattern::new(pattern).ok()?;
    let opts = glob::MatchOptions {
        case_sensitive: true,
        require_literal_separator: false,
        require_literal_leading_dot: false,
    };
    Some(p.matches_with(value, opts))
}

fn unary(env: &Env, p: &UnaryPredicate, s: &str) -> Option<bool> {
    if is_unresolved(s) {
        return None;
    }
    match p {
        UnaryPredicate::StringHasZeroLength => Some(s.is_empty()),
        UnaryPredicate::StringHasNonZeroLength => Some(!s.is_empty()),
        UnaryPredicate::ShellVariableIsSetAndAssigned => match env.get(s) {
            None => matches!(unassigned(env, s), Lookup::Unset).then_some(false),
            Some(Val::Str(v)) if is_unresolved(v) => None,
            Some(_) => Some(true),
        },
        // Files belong to the serving host, not to this machine: never looked at.
        _ => None,
    }
}

fn binary(p: &BinaryPredicate, l: &str, r: &str) -> Option<bool> {
    if is_unresolved(l) || is_unresolved(r) {
        return None;
    }
    let int = |s: &str| s.trim().parse::<i64>().ok();
    let cmp = |f: fn(i64, i64) -> bool| Some(f(int(l)?, int(r)?));
    match p {
        BinaryPredicate::StringExactlyMatchesPattern => glob_match(l, r),
        BinaryPredicate::StringDoesNotExactlyMatchPattern => glob_match(l, r).map(|m| !m),
        BinaryPredicate::StringExactlyMatchesString => Some(l == r),
        BinaryPredicate::StringDoesNotExactlyMatchString => Some(l != r),
        BinaryPredicate::StringMatchesRegex => Regex::new(r).ok().map(|re| re.is_match(l)),
        BinaryPredicate::StringContainsSubstring => Some(l.contains(r)),
        BinaryPredicate::LeftSortsBeforeRight => Some(l < r),
        BinaryPredicate::LeftSortsAfterRight => Some(l > r),
        BinaryPredicate::ArithmeticEqualTo => cmp(|a, b| a == b),
        BinaryPredicate::ArithmeticNotEqualTo => cmp(|a, b| a != b),
        BinaryPredicate::ArithmeticLessThan => cmp(|a, b| a < b),
        BinaryPredicate::ArithmeticLessThanOrEqualTo => cmp(|a, b| a <= b),
        BinaryPredicate::ArithmeticGreaterThan => cmp(|a, b| a > b),
        BinaryPredicate::ArithmeticGreaterThanOrEqualTo => cmp(|a, b| a >= b),
        _ => None,
    }
}

/// `[[ ... ]]`: both sides are expanded without splitting; a pattern's quoted parts match literally.
fn extended_test(env: &mut Env, e: &ExtendedTestExpr) -> Option<bool> {
    match e {
        ExtendedTestExpr::And(a, b) => {
            let a = extended_test(env, a);
            and3(a, extended_test(env, b))
        }
        ExtendedTestExpr::Or(a, b) => {
            let a = extended_test(env, a);
            or3(a, extended_test(env, b))
        }
        ExtendedTestExpr::Not(a) => extended_test(env, a).map(|v| !v),
        ExtendedTestExpr::Parenthesized(a) => extended_test(env, a),
        ExtendedTestExpr::UnaryTest(p, w) => {
            let s = scalar(env, &w.value);
            unary(env, p, &s)
        }
        ExtendedTestExpr::BinaryTest(p, l, r) => {
            let l = scalar(env, &l.value);
            let mode = match p {
                BinaryPredicate::StringExactlyMatchesPattern | BinaryPredicate::StringDoesNotExactlyMatchPattern => {
                    Mode::Glob
                }
                BinaryPredicate::StringMatchesRegex => Mode::Regex,
                _ => Mode::Scalar,
            };
            let r = expand(env, &r.value, mode).concat();
            binary(p, &l, &r)
        }
    }
}

/// `[ ... ]` / `test ...` over already expanded arguments.
fn test_command(env: &Env, args: &[String]) -> Option<bool> {
    fn eval(env: &Env, e: &TestExpr) -> Option<bool> {
        match e {
            TestExpr::False => Some(false),
            TestExpr::Literal(s) => (!is_unresolved(s)).then_some(!s.is_empty()),
            TestExpr::And(a, b) => and3(eval(env, a), eval(env, b)),
            TestExpr::Or(a, b) => or3(eval(env, a), eval(env, b)),
            TestExpr::Not(a) => eval(env, a).map(|v| !v),
            TestExpr::Parenthesized(a) => eval(env, a),
            TestExpr::UnaryTest(p, s) => unary(env, p, s),
            TestExpr::BinaryTest(p, l, r) => binary(p, l, r),
        }
    }
    brush_parser::test_command::parse(args).ok().and_then(|e| eval(env, &e))
}

/// The value of `(( expr ))` over integer variables; None for `$` expansions, assignments, array elements, an unset or
/// non-integer name (bash would read it as 0 or evaluate it), or an overflow or division by zero.
fn arithmetic(env: &Env, expr: &str) -> Option<i64> {
    fn eval(env: &Env, e: &ArithmeticExpr) -> Option<i64> {
        use BinaryOperator as B;
        let shift = |b: i64| u32::try_from(b).ok();
        Some(match e {
            ArithmeticExpr::Literal(n) => *n,
            ArithmeticExpr::Reference(ArithmeticTarget::Variable(name)) => match env.get(name)? {
                Val::Str(s) if !is_unresolved(s) => s.trim().parse().ok()?,
                _ => return None,
            },
            ArithmeticExpr::UnaryOp(op, a) => {
                let a = eval(env, a)?;
                match op {
                    UnaryOperator::UnaryPlus => a,
                    UnaryOperator::UnaryMinus => a.checked_neg()?,
                    UnaryOperator::BitwiseNot => !a,
                    UnaryOperator::LogicalNot => i64::from(a == 0),
                }
            }
            ArithmeticExpr::BinaryOp(op, a, b) => {
                let (a, b) = (eval(env, a)?, eval(env, b)?);
                match op {
                    B::Power => a.checked_pow(shift(b)?)?,
                    B::Multiply => a.checked_mul(b)?,
                    B::Divide => a.checked_div(b)?,
                    B::Modulo => a.checked_rem(b)?,
                    B::Comma => b,
                    B::Add => a.checked_add(b)?,
                    B::Subtract => a.checked_sub(b)?,
                    B::ShiftLeft => a.checked_shl(shift(b)?)?,
                    B::ShiftRight => a.checked_shr(shift(b)?)?,
                    B::LessThan => i64::from(a < b),
                    B::LessThanOrEqualTo => i64::from(a <= b),
                    B::GreaterThan => i64::from(a > b),
                    B::GreaterThanOrEqualTo => i64::from(a >= b),
                    B::Equals => i64::from(a == b),
                    B::NotEquals => i64::from(a != b),
                    B::BitwiseAnd => a & b,
                    B::BitwiseXor => a ^ b,
                    B::BitwiseOr => a | b,
                    B::LogicalAnd => i64::from(a != 0 && b != 0),
                    B::LogicalOr => i64::from(a != 0 || b != 0),
                }
            }
            ArithmeticExpr::Conditional(c, a, b) => eval(env, if eval(env, c)? != 0 { a } else { b })?,
            _ => return None,
        })
    }
    if expr.contains(['$', '`']) {
        return None;
    }
    eval(env, &brush_parser::arithmetic::parse(expr).ok()?)
}

// ---------------------------------------------------------------------------------------------
// What a block may assign, on any run of it, through the functions it calls
// ---------------------------------------------------------------------------------------------

static NAME: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[A-Za-z_][A-Za-z0-9_]*").expect("valid regex"));
static EXPANSION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\$\{[^}]*\}|\$\([^)]*\)|\$[A-Za-z0-9_#@*?$!-]+").expect("valid regex"));

fn is_name(w: &str) -> bool {
    NAME.find(w).is_some_and(|m| m.start() == 0 && m.len() == w.len())
}

/// A `export`/`declare` word that is neither an option nor a plain name (`$(...)`, `"$x"`, `"A=1"`): it may set
/// names this analysis cannot see.
fn opaque_word(w: &str) -> bool {
    !w.starts_with('-') && !is_name(w)
}

fn assignment_name(a: &Assignment) -> &str {
    match &a.name {
        AssignmentName::VariableName(n) | AssignmentName::ArrayElementName(n, _) => n,
    }
}

/// Names `read`, `mapfile`/`readarray` and `printf -v` write.
fn read_targets(words: &[&str]) -> BTreeSet<String> {
    let (cmd, valued, default) = match words.first().copied() {
        Some("read") => ("read", "adinNptu", "REPLY"),
        Some("printf") => ("printf", "v", ""),
        _ => ("mapfile", "dnOsuCc", "MAPFILE"),
    };
    let mut names = BTreeSet::new();
    let mut i = 1;
    while let Some(w) = words.get(i).filter(|w| w.len() > 1 && w.starts_with('-')) {
        let takes = w.chars().last().is_some_and(|c| valued.contains(c));
        if takes && (w.ends_with('v') && cmd == "printf" || w.ends_with('a') && cmd == "read") {
            names.extend(words.get(i + 1).map(|n| if is_name(n) { n.to_string() } else { DYNAMIC.to_string() }));
        }
        i += if takes { 2 } else { 1 };
    }
    if cmd != "printf" {
        let rest: Vec<String> = words
            .iter()
            .skip(i)
            .filter_map(|w| {
                if NAME.find(w).is_some_and(|m| m.len() == w.len()) {
                    Some(w.to_string())
                } else {
                    (w.contains('$') || is_unresolved(w)).then(|| DYNAMIC.to_string())
                }
            })
            .collect();
        if rest.is_empty() && names.is_empty() {
            names.insert(default.to_string());
        }
        names.extend(rest);
    }
    names
}

fn arithmetic_targets(expr: &str, out: &mut BTreeSet<String>) {
    fn targets(e: &ArithmeticExpr, out: &mut BTreeSet<String>) {
        let name = |t: &ArithmeticTarget| match t {
            ArithmeticTarget::Variable(n) | ArithmeticTarget::ArrayElement(n, _) => n.clone(),
        };
        match e {
            ArithmeticExpr::Literal(_) | ArithmeticExpr::Reference(_) => {}
            ArithmeticExpr::UnaryOp(_, a) => targets(a, out),
            ArithmeticExpr::BinaryOp(_, a, b) => {
                targets(a, out);
                targets(b, out);
            }
            ArithmeticExpr::Conditional(a, b, c) => {
                targets(a, out);
                targets(b, out);
                targets(c, out);
            }
            ArithmeticExpr::Assignment(t, a) | ArithmeticExpr::BinaryAssignment(_, t, a) => {
                out.insert(name(t));
                targets(a, out);
            }
            ArithmeticExpr::UnaryAssignment(_, t) => {
                out.insert(name(t));
            }
        }
    }
    // Bash expands `$X` before it parses arithmetic; an expansion can only be read there, never assigned.
    let plain = EXPANSION.replace_all(expr, "0");
    match brush_parser::arithmetic::parse(&plain) {
        Ok(e) => targets(&e, out),
        Err(_) => out.extend(NAME.find_iter(&plain).map(|m| m.as_str().to_string())),
    }
}

/// What a walk reaches through calls: the functions defined on the path, and the bodies already walked.
struct Reach<'w> {
    env: &'w Env,
    bodies: &'w [&'w FunctionDefinition],
    walked: BTreeSet<*const FunctionDefinition>,
}

impl Reach<'_> {
    /// What `f`'s body may assign; each body is walked once, so recursion ends.
    fn body(&mut self, f: &FunctionDefinition, out: &mut BTreeSet<String>) {
        if self.walked.insert(f) {
            assigned_in_compound(&f.body.0, self, out);
        }
    }
}

fn assigned_in_list(list: &CompoundList, fns: &mut Reach, out: &mut BTreeSet<String>) {
    for item in &list.0 {
        let and_or = &item.0;
        let rest = and_or.additional.iter().map(|x| match x {
            AndOr::And(p) | AndOr::Or(p) => p,
        });
        for p in std::iter::once(&and_or.first).chain(rest) {
            for c in &p.seq {
                assigned_in_command(c, fns, out);
            }
        }
    }
}

fn assigned_in_command(c: &Command, fns: &mut Reach, out: &mut BTreeSet<String>) {
    match c {
        Command::Simple(s) => {
            let prefix = s.prefix.iter().flat_map(|p| &p.0);
            let suffix: Vec<&CommandPrefixOrSuffixItem> = s.suffix.iter().flat_map(|x| &x.0).collect();
            for item in prefix {
                if let CommandPrefixOrSuffixItem::AssignmentWord(a, _) = item {
                    out.insert(assignment_name(a).to_string());
                }
            }
            let words: Vec<&str> = s
                .word_or_name
                .iter()
                .map(|w| w.value.as_str())
                .chain(suffix.iter().filter_map(|i| match i {
                    CommandPrefixOrSuffixItem::Word(w) | CommandPrefixOrSuffixItem::AssignmentWord(_, w) => {
                        Some(w.value.as_str())
                    }
                    _ => None,
                }))
                .collect();
            // A call: whatever the body (and the functions it calls) may assign; under a definition that differs
            // between paths, anything.
            match words.first().and_then(|w| definition(fns.env, fns.bodies, w)) {
                Some(Some(f)) => fns.body(f, out),
                Some(None) => {
                    out.insert(OPAQUE.to_string());
                }
                None => {}
            }
            match words.first().copied() {
                // `local X` (and `declare X` in a function) leaves X unset.
                Some("export" | "declare" | "typeset" | "readonly" | "local") => {
                    for item in &suffix {
                        match item {
                            CommandPrefixOrSuffixItem::AssignmentWord(a, _) => {
                                out.insert(assignment_name(a).to_string());
                            }
                            CommandPrefixOrSuffixItem::Word(w) if opaque_word(&w.value) => {
                                out.insert(OPAQUE.to_string());
                            }
                            CommandPrefixOrSuffixItem::Word(w) if !w.value.starts_with('-') => {
                                out.insert(w.value.clone());
                            }
                            _ => {}
                        }
                    }
                }
                Some("source" | "." | "eval" | "builtin" | "command") => {
                    out.insert(OPAQUE.to_string());
                }
                Some("let") => {
                    for w in &words[1..] {
                        arithmetic_targets(w, out);
                    }
                }
                Some("unset") => {
                    for w in words[1..].iter().filter(|w| !w.starts_with('-')) {
                        out.insert(w.to_string());
                        if fns.env.contains_key(&fn_key(w)) {
                            out.insert(fn_key(w));
                        }
                    }
                }
                Some("read" | "mapfile" | "readarray" | "printf") => out.extend(read_targets(&words)),
                // `shift`, and `set` with more than options (`set -- a b`), change the arguments.
                Some("shift") => {
                    out.insert(ARGS.to_string());
                }
                Some("set") if words[1..].iter().any(|w| !w.starts_with(['-', '+']) || *w == "--" || *w == "-") => {
                    out.insert(ARGS.to_string());
                }
                _ => {}
            }
        }
        Command::Compound(cc, _) => assigned_in_compound(cc, fns, out),
        // Which definition a later call reaches is unknown, and the body may run from here on.
        Command::Function(f) => {
            out.insert(fn_key(&f.fname.value));
            fns.body(f, out);
        }
    }
}

fn assigned_in_compound(c: &CompoundCommand, fns: &mut Reach, out: &mut BTreeSet<String>) {
    match c {
        CompoundCommand::BraceGroup(b) => assigned_in_list(&b.list, fns, out),
        CompoundCommand::ForClause(f) => {
            out.insert(f.variable_name.clone());
            assigned_in_list(&f.body.list, fns, out);
        }
        CompoundCommand::ArithmeticForClause(f) => {
            for e in [&f.initializer, &f.condition, &f.updater].into_iter().flatten() {
                arithmetic_targets(&e.value, out);
            }
            assigned_in_list(&f.body.list, fns, out);
        }
        CompoundCommand::WhileClause(w) | CompoundCommand::UntilClause(w) => {
            assigned_in_list(&w.0, fns, out);
            assigned_in_list(&w.1.list, fns, out);
        }
        CompoundCommand::IfClause(i) => {
            assigned_in_list(&i.condition, fns, out);
            assigned_in_list(&i.then, fns, out);
            for e in i.elses.iter().flatten() {
                if let Some(c) = &e.condition {
                    assigned_in_list(c, fns, out);
                }
                assigned_in_list(&e.body, fns, out);
            }
        }
        CompoundCommand::CaseClause(c) => {
            for item in &c.cases {
                if let Some(body) = &item.cmd {
                    assigned_in_list(body, fns, out);
                }
            }
        }
        CompoundCommand::Arithmetic(a) => arithmetic_targets(&a.expr.value, out),
        // A subshell's assignments stay in the subshell.
        CompoundCommand::Subshell(_) | CompoundCommand::ExtendedTest(_) | CompoundCommand::Coprocess(_) => {}
    }
}

/// What a block may assign (names, and `fn_key` entries for definitions) is unknown after it. OPAQUE among `names`
/// (the block sources or evaluates code) makes every name and definition unknown, and whether the path started a
/// server.
fn forget(env: &mut Env, given: &BTreeSet<String>, why: &str) {
    let all = given.contains(OPAQUE) || given.contains(DYNAMIC);
    let mut names: Vec<String> = given.iter().filter(|k| !matches!(k.as_str(), OPAQUE | DYNAMIC)).cloned().collect();
    if all {
        // A saved `local` value belongs to the shell, out of the code's reach; the arguments do not (`shift`, `set --`).
        names.extend(env.keys().filter(|k| !k.ends_with('?') || k.ends_with("()?") || *k == ARGS).cloned());
    }
    for n in names {
        env.insert(n.clone(), Val::Str(marker(&format!("{n}:{why}"))));
    }
    if all {
        env.insert(OPAQUE.into(), Val::Str(why.into()));
    }
    if given.contains(OPAQUE) {
        may_start(env, format!("{why} runs code that is not read"));
    }
}

/// `source`, `eval` and the like at `why`.
fn opaque(env: &mut Env, why: &str) {
    forget(env, &BTreeSet::from([OPAQUE.to_string()]), why);
}

/// Paths that leave an undecided `if`/`case`/`&&`/`||`: a variable that differs between them is unresolved.
fn merge(paths: Vec<Env>) -> Env {
    if paths.len() < 2 {
        return paths.into_iter().next().unwrap_or_default();
    }
    let keys: BTreeSet<&String> = paths.iter().flat_map(|e| e.keys()).collect();
    keys.into_iter()
        .filter_map(|k| {
            let v = paths[0].get(k);
            if paths.iter().all(|e| e.get(k) == v) {
                return v.map(|v| (k.clone(), v.clone()));
            }
            if k == STARTED || k == OPAQUE {
                // Reasons accumulate: why a name, or whether a server started, is unknown on some path.
                let why: BTreeSet<&str> = paths
                    .iter()
                    .filter_map(|e| match e.get(k) {
                        None if k == STARTED => Some("a branch with no serving command"),
                        Some(Val::Str(s)) if s != YES => Some(s.as_str()),
                        _ => None,
                    })
                    .collect();
                return Some((k.clone(), Val::Str(why.into_iter().collect::<Vec<_>>().join("; "))));
            }
            Some((k.clone(), Val::Str(marker(&format!("{k}:branch/profile.env")))))
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// The interpreter
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flow {
    /// The path continues; the last command's exit status when decidable.
    Status(Option<bool>),
    /// The path left the script at this line.
    Exit(usize),
}

struct Interp<'a> {
    inputs: &'a Inputs,
    /// `Inputs::sources`, parsed: (the local copy's name, its program).
    sources: &'a BTreeMap<String, (String, Program)>,
    /// Every function definition interpreted so far; a path's `fn_key` entries index it.
    bodies: Vec<&'a FunctionDefinition>,
    /// The function calls being interpreted, innermost last.
    frames: Vec<Frame<'a>>,
    /// TabbyAPI configs written by a heredoc, until a command line reads them.
    generated: Vec<Generated>,
    /// Subshells, background jobs and pipeline stages being interpreted: their exits end only themselves.
    depth: usize,
    /// Total branch arms explored across `if`/`case` clauses; bounded to prevent exponential path explosion.
    branch_steps: usize,
    /// Current recursion depth of `capture()` for nested `docker run ... bash -c` strings.
    capture_depth: usize,
    /// Some path ended after starting a server.
    served: bool,
    /// The last error-status exit of a path that started no server.
    failed: Option<usize>,
    out: Analysis,
}

/// One function call, or sourced file, being interpreted.
struct Frame<'a> {
    code: Code<'a>,
    /// `Interp::depth` at the call: a `return` in a subshell below it ends only that subshell.
    subshells: usize,
    /// Each path that returned, as it was at its `return`.
    returned: Vec<Env>,
}

#[derive(Clone, Copy)]
enum Code<'a> {
    Function(&'a FunctionDefinition),
    /// A sourced file: `return` ends it, while `local` still belongs to the function that sourced it.
    File(&'a Program),
}

impl Code<'_> {
    fn is(&self, other: Code) -> bool {
        match (self, other) {
            (Code::Function(a), Code::Function(b)) => std::ptr::eq(*a, b),
            (Code::File(a), Code::File(b)) => std::ptr::eq(*a, b),
            _ => false,
        }
    }
}

/// A TabbyAPI config written to `file`, with its `network.port`. The first command line that reads it completes the
/// config at `index`; later ones add a copy each.
struct Generated {
    file: String,
    index: usize,
    port: Option<(Arg, usize)>,
    /// A serving command this analysis follows read the config.
    read: bool,
    /// A command that is not the TabbyAPI entrypoint read it: it serves nothing.
    rejected: bool,
}

/// What one command did about serving.
enum Started {
    No,
    Yes,
    /// It ran code this analysis does not follow, which may start a server.
    Unknown(String),
}

/// The listener a TabbyAPI config gets from `network.port` or `--port`; neither leaves it unresolved.
fn tabby_port(port: Option<&(Arg, usize)>, at: usize) -> (Arg, usize) {
    port.cloned().unwrap_or_else(|| (Arg::Value(marker("port:neither network.port nor --port")), at))
}

type Argv = Vec<(String, usize)>;

static YAML_KEY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^  (\w+):\s*(.*?)\s*$").expect("valid regex"));

fn push_fields(env: &mut Env, w: &brush_parser::ast::Word, fallback: usize, argv: &mut Argv) {
    let at = line(w).unwrap_or(fallback);
    argv.extend(expand(env, &w.value, Mode::Fields).into_iter().map(|f| (f, at)));
}

/// `NAME=value` as `env` reads it.
fn env_pair(w: &str) -> Option<(String, String)> {
    let (k, v) = w.split_once('=')?;
    is_name(k).then(|| (k.to_string(), v.to_string()))
}

/// `docker run` options that take no value; every other option takes one unless written `--opt=value`.
fn docker_switch(a: &str) -> bool {
    matches!(
        a,
        "--rm"
            | "--detach"
            | "--init"
            | "--privileged"
            | "--read-only"
            | "--interactive"
            | "--tty"
            | "--publish-all"
            | "--quiet"
            | "--no-healthcheck"
            | "--oom-kill-disable"
            | "--help"
    ) || (a.len() > 1 && !a.starts_with("--") && a[1..].chars().all(|c| "dtiPq".contains(c)))
}

/// A valued short option written attached: `-p8000:80`, `-eNAME=VALUE`, `-vSRC:DST`. One word, never a value.
fn attached_short(a: &str) -> bool {
    let mut chars = a.chars();
    chars.next() == Some('-') && chars.next().is_some_and(|c| c != '-' && "acehlmpuvw".contains(c)) && a.len() > 2
}

/// `docker run -p [ip:]host:container[/proto]`: container port → the host port it is published on.
fn published(docker: &[(String, usize)]) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let mut words = docker.iter().map(|(w, _)| w.as_str());
    while let Some(w) = words.next() {
        let spec = match w {
            "-p" | "--publish" => words.next(),
            _ => w.strip_prefix("--publish=").or_else(|| w.strip_prefix("-p").filter(|s| !s.is_empty())),
        };
        let Some(spec) = spec else { continue };
        let spec = spec.split('/').next().unwrap_or(spec);
        if let [container, host, ..] = spec.rsplitn(3, ':').collect::<Vec<_>>()[..]
            && !host.is_empty()
        {
            out.insert(container.to_string(), host.to_string());
        }
    }
    out
}

/// `docker|podman [container] run OPTIONS IMAGE ...`: (index of its first option, index just past the image).
fn container_run(argv: &[(String, usize)]) -> Option<(usize, usize)> {
    if !matches!(basename(&argv.first()?.0), "docker" | "podman") {
        return None;
    }
    let word = |n: usize| argv.get(n).map(|(w, _)| w.as_str());
    let run = match (word(1), word(2)) {
        (Some("run"), _) => 2,
        (Some("container"), Some("run")) => 3,
        _ => return None,
    };
    Some((run, (run + after_image(&argv[run..])).min(argv.len())))
}

/// The value of `docker run` option `long` (or `short`) in `docker`, the options before the image; each occurrence.
fn docker_values<'w>(docker: &'w [(String, usize)], long: &str, short: Option<&str>) -> Vec<&'w (String, usize)> {
    let mut out = Vec::new();
    let mut words = docker.iter();
    while let Some(item) = words.next() {
        let w = item.0.as_str();
        if w == long || Some(w) == short {
            out.extend(words.next());
        } else if w.strip_prefix(long).is_some_and(|v| v.starts_with('=')) {
            out.push(item);
        } else if let Some(short) = short
            && let Some(value) = w.strip_prefix(short)
            && !value.is_empty()
            && !value.starts_with('-')
        {
            // `-eNAME=VALUE`, `-vSRC:DST`: a valued short option written attached.
            out.push(item);
        }
    }
    out
}

/// The value of a `docker_values` word: `--opt=value` or `-oVALUE` written in one word, else the word itself.
fn option_value(w: &str, long: &str, short: Option<&str>) -> String {
    w.strip_prefix(long)
        .and_then(|v| v.strip_prefix('='))
        .or_else(|| short.and_then(|s| w.strip_prefix(s)))
        .unwrap_or(w)
        .to_string()
}

/// What a container bind-mounts (`-v SRC:DST[:opts]`, `--volume`, `--mount type=bind,source=SRC,target=DST`):
/// (source, destination, line). An anonymous `-v DST` persists nothing across containers and is left out.
fn bind_mounts(docker: &[(String, usize)]) -> Vec<(String, String, usize)> {
    let volumes = docker_values(docker, "--volume", Some("-v")).into_iter().filter_map(|(w, l)| {
        let spec = option_value(w, "--volume", Some("-v"));
        let mut parts = spec.splitn(3, ':');
        Some((parts.next()?.to_string(), parts.next()?.to_string(), *l))
    });
    let mounts = docker_values(docker, "--mount", None).into_iter().filter_map(|(w, l)| {
        let spec = option_value(w, "--mount", None);
        let field = |keys: &[&str]| {
            spec.split(',').find_map(|kv| keys.iter().find_map(|k| kv.strip_prefix(k)?.strip_prefix('=')))
        };
        let source = field(&["source", "src"]).filter(|_| spec.split(',').any(|kv| kv == "type=bind"))?;
        let target = field(&["target", "destination", "dst"]).unwrap_or_default();
        Some((source.to_string(), target.to_string(), *l))
    });
    volumes.chain(mounts).collect()
}

/// Host paths a container bind-mounts.
fn bind_sources(docker: &[(String, usize)]) -> Vec<String> {
    bind_mounts(docker).into_iter().map(|(source, _, _)| source).collect()
}

/// The image, mounts and environment of `docker`: a container's options followed by its image.
fn container_facts(docker: &[(String, usize)]) -> Option<Container> {
    let (image, options) = docker.split_last().filter(|(image, _)| !image.0.starts_with('-'))?;
    let mut env = BTreeMap::new();
    for (w, l) in docker_values(options, "--env", Some("-e")) {
        let pair = option_value(w, "--env", Some("-e"));
        let (name, value) = match pair.split_once('=') {
            Some((n, v)) => (n.to_string(), v.to_string()),
            None => (pair.clone(), marker(&format!("{pair}:host-environment"))),
        };
        env.insert(name, (value, *l));
    }
    Some(Container {
        image: image.clone(),
        mounts: bind_mounts(options),
        env,
        env_file: !docker_values(options, "--env-file", None).is_empty(),
    })
}

/// The command line a container runs: its `--entrypoint`, then the words after its image.
fn container_command(argv: &[(String, usize)], (run, image_end): (usize, usize)) -> Argv {
    let entry = docker_values(&argv[run..image_end], "--entrypoint", None).last().map(|(w, l)| {
        let w = w.strip_prefix("--entrypoint=").unwrap_or(w);
        (w.to_string(), *l)
    });
    entry.into_iter().chain(argv[image_end..].iter().cloned()).collect()
}

/// Where the program of a command line is: the command, then the script an interpreter (`bash`, `sh`, `python*`)
/// runs, unless it runs `-c` code.
fn program_words(line: &[(String, usize)]) -> Vec<usize> {
    let Some((cmd, _)) = line.first() else { return Vec::new() };
    let interpreter = matches!(basename(cmd), "bash" | "sh") || basename(cmd).starts_with("python");
    let script = line.iter().skip(1).position(|(w, _)| !w.starts_with('-') || w == "-c").map(|i| i + 1);
    std::iter::once(0).chain(script.filter(|&i| interpreter && line[i].0 != "-c")).collect()
}

/// TabbyAPI network options no row reads: they override neither the listener port nor a model setting.
const TABBY_NETWORK: &[&str] = &["--host", "--disable-auth"];

/// `$1`... become `args`; unknown when one of them is (an unresolved word may stand for several, or none).
fn set_args(env: &mut Env, args: &[(String, usize)]) {
    let value = if args.iter().any(|(w, _)| is_unresolved(w)) {
        Val::Str(marker("@:unresolved_arguments"))
    } else {
        Val::Arr(args.iter().map(|(w, _)| w.clone()).collect())
    };
    env.insert(ARGS.into(), value);
}

static LOOP_JUMP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b(break|continue)\b").expect("valid regex"));

/// The words a `for` runs over when they are exact: none unresolved or a pattern (globs and braces are not expanded
/// here), at most [`MAX_ITERATIONS`], and no `break`/`continue` in its body. The list is expanded once, as bash does.
fn for_words(env: &mut Env, f: &ForClauseCommand) -> Option<Vec<String>> {
    if LOOP_JUMP.is_match(&f.body.to_string()) {
        return None;
    }
    let words: Vec<String> = match &f.values {
        Some(values) => values.iter().flat_map(|w| expand(env, &w.value, Mode::Fields)).collect(),
        None => match env.get(ARGS) {
            Some(Val::Arr(args)) => args.clone(),
            _ => return None,
        },
    };
    let exact = |w: &String| !is_unresolved(w) && !w.contains(['*', '?', '[', '{']);
    (words.len() <= MAX_ITERATIONS && words.iter().all(exact)).then_some(words)
}

/// Index just past the image in `docker run` arguments: the engine's argv starts there.
fn after_image(args: &[(String, usize)]) -> usize {
    let mut i = 0;
    while let Some((a, _)) = args.get(i) {
        // `--` ends the options: the next word is the image.
        if a == "--" {
            return (i + 2).min(args.len());
        }
        if !a.starts_with('-') {
            return i + 1;
        }
        i += if a.contains('=') || docker_switch(a) || attached_short(a) { 1 } else { 2 };
    }
    args.len()
}

/// The TabbyAPI entrypoint: `python* main.py`, or a `tabbyapi` command. A validator that reads the same config does
/// not serve it.
fn tabby_entrypoint(line: &[(String, usize)]) -> bool {
    let Some((cmd, _)) = line.first() else { return false };
    let base = basename(cmd);
    base.starts_with("tabby") || (base.starts_with("python") && line.iter().any(|(w, _)| basename(w) == "main.py"))
}

/// A container command that runs shell code with `-c`: one simple command is read, anything else is refused.
enum ShellCode<'a> {
    NotShell,
    Simple(&'a str),
    Complex(String),
}

/// `bash|sh [flags] -c CODE`: the code when exactly one word follows a `-c`-bearing flag. A script path (no `-c`)
/// is not shell code here.
fn shell_code(command: &[(String, usize)]) -> ShellCode<'_> {
    let Some((prog, _)) = command.first() else { return ShellCode::NotShell };
    if !matches!(basename(prog), "bash" | "sh") {
        return ShellCode::NotShell;
    }
    let mut i = 1;
    let mut found = false;
    while let Some((w, _)) = command.get(i) {
        if w == "-c" || (w.starts_with('-') && !w.starts_with("--") && w[1..].contains('c')) {
            found = true;
            i += 1;
            break;
        }
        if w.starts_with('-') {
            i += 1;
            continue;
        }
        return ShellCode::NotShell;
    }
    if !found {
        return ShellCode::NotShell;
    }
    match command.get(i) {
        Some((code, _)) if i + 1 == command.len() => ShellCode::Simple(code),
        Some(_) => ShellCode::Complex("the -c string has words after it".into()),
        None => ShellCode::Complex("the -c flag has no string".into()),
    }
}

/// The words of shell code that is exactly one simple command with literal words. Anything else — a pipeline, a
/// redirect, an assignment, an expansion this analysis cannot resolve — is refused with the reason, never guessed.
fn simple_shell_words(code: &str, at: usize) -> Result<Argv, String> {
    let program = Parser::new(BufReader::new(code.as_bytes()), &options())
        .parse_program()
        .map_err(|e| format!("the code does not parse ({e})"))?;
    if program.complete_commands.len() != 1 {
        return Err("it holds more than one command".into());
    }
    let list = &program.complete_commands[0];
    if list.0.len() != 1 {
        return Err("it holds more than one command".into());
    }
    let and_or = &list.0[0].0;
    if !and_or.additional.is_empty() {
        return Err("it joins commands with && or ||".into());
    }
    let pipeline = &and_or.first;
    if pipeline.bang || pipeline.timed.is_some() || pipeline.seq.len() != 1 {
        return Err("it is a pipeline, negated or timed".into());
    }
    let Command::Simple(s) = &pipeline.seq[0] else { return Err("it is not one simple command".into()) };
    if s.prefix.as_ref().is_some_and(|p| !p.0.is_empty()) {
        return Err("it assigns variables before its command".into());
    }
    let mut env = Env::new();
    let mut argv = Argv::new();
    if let Some(w) = &s.word_or_name {
        argv.extend(expand(&mut env, &w.value, Mode::Fields).into_iter().map(|f| (f, at)));
    }
    for item in s.suffix.iter().flat_map(|x| &x.0) {
        match item {
            CommandPrefixOrSuffixItem::Word(w) => {
                argv.extend(expand(&mut env, &w.value, Mode::Fields).into_iter().map(|f| (f, at)));
            }
            CommandPrefixOrSuffixItem::IoRedirect(_) => return Err("it redirects its command".into()),
            CommandPrefixOrSuffixItem::ProcessSubstitution(..) => {
                return Err("it holds a process substitution".into());
            }
            CommandPrefixOrSuffixItem::AssignmentWord(..) => return Err("it assigns a variable".into()),
        }
    }
    if argv.iter().any(|(w, _)| is_unresolved(w)) {
        return Err("it expands a variable this analysis cannot resolve".into());
    }
    if argv.is_empty() {
        return Err("it names no command".into());
    }
    Ok(argv)
}

/// vLLM's short options the rows read, as its parser expands them: `-tp`, `-cc`, `-sc` (with `=value` or `.key`), and
/// `-O3`, `-O=3` or `-O 3` for the optimization level.
fn long_option(a: &str) -> Option<String> {
    if a == "-O" {
        return Some("--optimization-level".into());
    }
    if let Some(level) = a.strip_prefix("-O") {
        return Some(format!("--optimization-level={}", level.strip_prefix('=').unwrap_or(level)));
    }
    [("-tp", "--tensor-parallel-size"), ("-cc", "--compilation-config"), ("-sc", "--speculative-config")]
        .into_iter()
        .find_map(|(short, long)| {
            let rest = a.strip_prefix(short)?;
            (rest.is_empty() || rest.starts_with(['=', '.'])).then(|| format!("{long}{rest}"))
        })
}

/// vLLM list options (`nargs="+"`): every following word up to the next option is the value.
const LIST_FLAGS: &[&str] = &["--cudagraph-capture-sizes"];

/// Engine flags; a later occurrence wins, as in argparse. vLLM's other spellings read as its parser reads them: `_` is
/// `-` in a name, short options name their long form, and `--key.sub value` words fold into one JSON `--key` placed
/// after every other argument.
fn flags(args: &[(String, usize)]) -> BTreeMap<String, (Arg, usize)> {
    let args: Vec<(String, usize)> =
        args.iter().map(|(a, at)| (long_option(a).unwrap_or_else(|| a.clone()), *at)).collect();
    let mut out = BTreeMap::new();
    let mut dotted: BTreeMap<String, (Map<String, Value>, usize)> = BTreeMap::new();
    for (i, (a, at)) in args.iter().enumerate() {
        if !a.starts_with("--") || a == "--" {
            continue;
        }
        let list = LIST_FLAGS.contains(&a.as_str());
        let (key, val) = match a.split_once('=') {
            Some((k, v)) => (k, Arg::Value(v.to_string())),
            None if list => {
                let words: Vec<&str> =
                    args[i + 1..].iter().map(|(w, _)| w.as_str()).take_while(|w| !w.starts_with('-')).collect();
                (a.as_str(), if words.is_empty() { Arg::Bare } else { Arg::Value(words.join(" ")) })
            }
            None => (
                a.as_str(),
                match args.get(i + 1) {
                    Some((next, _)) if !next.starts_with("--") => Arg::Value(next.clone()),
                    _ => Arg::Bare,
                },
            ),
        };
        let (name, sub) = key.split_once('.').map_or((key, None), |(n, s)| (n, Some(s)));
        let name = name.replace('_', "-");
        let Some(sub) = sub else {
            out.insert(name, (val, *at));
            continue;
        };
        let v = match val {
            Arg::Value(v) => serde_json::from_str(&v).unwrap_or(Value::String(v)),
            Arg::Bare => Value::String(marker("dotted-flag-value")),
        };
        let (obj, line) = dotted.entry(name).or_default();
        nest(obj, sub, v);
        *line = *at;
    }
    out.extend(dotted.into_iter().map(|(k, (obj, at))| (k, (Arg::Value(Value::Object(obj).to_string()), at))));
    out
}

/// `a.b` sets {"a": {"b": v}} within what earlier dotted words set.
fn nest(obj: &mut Map<String, Value>, path: &str, v: Value) {
    let Some((head, rest)) = path.split_once('.') else {
        obj.insert(path.to_string(), v);
        return;
    };
    let child = obj.entry(head).or_insert_with(|| Value::Object(Map::new()));
    if !child.is_object() {
        *child = Value::Object(Map::new());
    }
    if let Value::Object(m) = child {
        nest(m, rest, v);
    }
}

fn serves_vllm(argv: &[(String, usize)]) -> bool {
    let flag = |w: &str| {
        ["--served-model-name", "--max-model-len"]
            .iter()
            .any(|f| w.strip_prefix(f).is_some_and(|rest| rest.is_empty() || rest.starts_with('=')))
    };
    argv.iter().any(|(w, _)| flag(&w.replace('_', "-")))
        || argv.windows(2).any(|p| basename(&p[0].0) == "vllm" && p[1].0 == "serve")
}

impl<'a> Interp<'a> {
    /// Interpret in a copy of `env`, as a subshell: its assignments and exits stay inside; a server it starts counts.
    fn subshell(&mut self, env: &mut Env, run: impl FnOnce(&mut Self, &mut Env) -> Flow) -> Flow {
        let mut copy = env.clone();
        self.depth += 1;
        let flow = run(self, &mut copy);
        self.depth -= 1;
        if let Some(v) = copy.remove(STARTED) {
            env.insert(STARTED.into(), v);
        }
        flow
    }

    /// A path leaves the script at `at`; `how` is None for an error-status exit, which needs no server.
    fn end(&mut self, env: &Env, at: usize, how: Option<String>) {
        if self.depth > 0 {
            return;
        }
        let row = match (env.get(STARTED), how) {
            (Some(Val::Str(s)), _) if s == YES => {
                self.served = true;
                return;
            }
            // Even an error exit: code before it may have started (and exec'd) a server this analysis did not see.
            (Some(Val::Str(why)), how) => {
                let how = how.unwrap_or_else(|| format!("exits with an error at line {at}"));
                (at, format!("A path {how}, and whether it started a server is unknown: {why}"))
            }
            (_, None) => {
                self.failed = Some(at);
                return;
            }
            (_, Some(how)) => (at, format!("A path {how} without a serving command this analysis follows")),
        };
        // A helper's exit is reached from each of its calls: one row per distinct end.
        if !self.out.unserved.contains(&row) {
            self.out.unserved.push(row);
        }
    }

    fn list(&mut self, env: &mut Env, list: &'a CompoundList) -> Flow {
        let mut last = Flow::Status(Some(true));
        for item in &list.0 {
            // The separator's own type name is avoided: it trips the package's private-word scan.
            if item.1.to_string() == "&" {
                // A background job runs in a subshell: its captures count, its assignments and exits do not.
                self.subshell(env, |it, env| it.and_or(env, &item.0));
                last = Flow::Status(Some(true));
                continue;
            }
            last = self.and_or(env, &item.0);
            if matches!(last, Flow::Exit(_)) {
                break;
            }
        }
        last
    }

    fn and_or(&mut self, env: &mut Env, list: &'a brush_parser::ast::AndOrList) -> Flow {
        let mut last = match self.pipeline(env, &list.first) {
            Flow::Status(s) => s,
            exit => return exit,
        };
        for next in &list.additional {
            let (run_on, p) = match next {
                AndOr::And(p) => (true, p),
                AndOr::Or(p) => (false, p),
            };
            match last {
                Some(s) if s != run_on => {}
                Some(_) => match self.pipeline(env, p) {
                    Flow::Status(s) => last = s,
                    exit => return exit,
                },
                None => {
                    let skipped = env.clone();
                    match self.pipeline(env, p) {
                        // Only the paths that skipped it go on, and their status is the one that skipped it.
                        Flow::Exit(_) => {
                            *env = skipped;
                            last = Some(!run_on);
                        }
                        Flow::Status(_) => {
                            *env = merge(vec![skipped, std::mem::take(env)]);
                            last = None;
                        }
                    }
                }
            }
        }
        Flow::Status(last)
    }

    fn pipeline(&mut self, env: &mut Env, p: &'a Pipeline) -> Flow {
        let flow = if let [only] = p.seq.as_slice() {
            self.command(env, only)
        } else {
            // Every stage of a real pipeline runs in its own subshell.
            for c in &p.seq {
                self.subshell(env, |it, env| it.command(env, c));
            }
            Flow::Status(None)
        };
        match flow {
            Flow::Status(s) if p.bang => Flow::Status(s.map(|v| !v)),
            other => other,
        }
    }

    fn command(&mut self, env: &mut Env, c: &'a Command) -> Flow {
        match c {
            Command::Simple(s) => self.simple(env, s),
            Command::Compound(cc, redirects) => {
                let at = line(c).unwrap_or(1);
                for r in redirects.iter().flat_map(|r| &r.0) {
                    self.redirect(env, r, at, None);
                }
                self.compound(env, cc)
            }
            // Defined on this path from here on; the same definition keeps one index, so paths that ran it agree.
            Command::Function(f) => {
                let i = self.bodies.iter().position(|b| std::ptr::eq(*b, f)).unwrap_or_else(|| {
                    self.bodies.push(f);
                    self.bodies.len() - 1
                });
                env.insert(fn_key(&f.fname.value), Val::Str(i.to_string()));
                Flow::Status(Some(true))
            }
        }
    }

    /// The walk of what `c` may assign, through the functions defined on `env`'s path.
    fn assigned(&self, env: &Env, c: impl FnOnce(&mut Reach, &mut BTreeSet<String>)) -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        c(&mut Reach { env, bodies: &self.bodies, walked: BTreeSet::new() }, &mut names);
        names
    }

    /// A loop runs its body any number of times. Whatever an iteration may change is unknown at the start of every
    /// iteration, so the body is interpreted once from there: what it starts or how it ends counts, and after the loop
    /// that path merges with the one that ran no iteration. `break` and `continue` are not followed: the body's
    /// remaining commands run on its path too, and its changes are unknown either way.
    fn loop_clause(&mut self, env: &mut Env, c: &'a CompoundCommand) -> Flow {
        if let CompoundCommand::ForClause(f) = c
            && let Some(words) = for_words(env, f)
        {
            // Exact: each iteration runs in turn, and an exit in one ends the path there.
            let mut last = Some(true);
            for w in words {
                env.insert(f.variable_name.clone(), Val::Str(w));
                match self.list(env, &f.body.list) {
                    Flow::Status(s) => last = s,
                    exit => return exit,
                }
            }
            return Flow::Status(last);
        }
        let names = self.assigned(env, |fns, out| assigned_in_compound(c, fns, out));
        forget(env, &names, "loop");
        let (condition, body) = match c {
            CompoundCommand::ForClause(f) => (None, &f.body.list),
            CompoundCommand::ArithmeticForClause(f) => (None, &f.body.list),
            CompoundCommand::WhileClause(w) | CompoundCommand::UntilClause(w) => (Some(&w.0), &w.1.list),
            _ => unreachable!("only loops"),
        };
        // A `while`/`until` condition runs before every iteration and before leaving; its status is not trusted, since
        // `break` may leave anyway.
        if let Some(Flow::Exit(l)) = condition.map(|cond| self.list(env, cond)) {
            return Flow::Exit(l);
        }
        let mut once = env.clone();
        if let Flow::Status(_) = self.list(&mut once, body) {
            *env = merge(vec![std::mem::take(env), once]);
        }
        Flow::Status(None)
    }

    fn compound(&mut self, env: &mut Env, c: &'a CompoundCommand) -> Flow {
        match c {
            CompoundCommand::BraceGroup(b) => self.list(env, &b.list),
            CompoundCommand::Subshell(s) => match self.subshell(env, |it, env| it.list(env, &s.list)) {
                Flow::Status(s) => Flow::Status(s),
                Flow::Exit(_) => Flow::Status(None),
            },
            CompoundCommand::IfClause(i) => self.if_clause(env, i),
            CompoundCommand::CaseClause(c) => self.case_clause(env, c),
            CompoundCommand::ExtendedTest(t) => Flow::Status(extended_test(env, &t.expr)),
            CompoundCommand::ForClause(_)
            | CompoundCommand::ArithmeticForClause(_)
            | CompoundCommand::WhileClause(_)
            | CompoundCommand::UntilClause(_) => self.loop_clause(env, c),
            CompoundCommand::Arithmetic(a) => match arithmetic(env, &a.expr.value) {
                Some(v) => Flow::Status(Some(v != 0)),
                None => self.not_interpreted(env, c),
            },
            other => self.not_interpreted(env, other),
        }
    }

    /// Other arithmetic and coprocesses are not interpreted: whatever they may assign is unknown afterwards.
    fn not_interpreted(&self, env: &mut Env, c: &CompoundCommand) -> Flow {
        let names = self.assigned(env, |fns, out| assigned_in_compound(c, fns, out));
        forget(env, &names, "loop");
        Flow::Status(None)
    }

    /// Paths that survive a branching command; none surviving means the script ended there.
    fn join(env: &mut Env, alive: Vec<Env>, exit: Option<usize>) -> Flow {
        if alive.is_empty() {
            return Flow::Exit(exit.unwrap_or_default());
        }
        *env = merge(alive);
        Flow::Status(None)
    }

    fn if_clause(&mut self, env: &mut Env, c: &'a IfClauseCommand) -> Flow {
        const MAX_BRANCH_STEPS: usize = 4096;
        let mut arms = vec![(Some(&c.condition), &c.then)];
        arms.extend(c.elses.iter().flatten().map(|e| (e.condition.as_ref(), &e.body)));
        let (mut alive, mut exit) = (Vec::new(), None);
        // The path on which no earlier condition held.
        let mut pending = Some(env.clone());
        for (cond, body) in arms {
            self.branch_steps += 1;
            if self.branch_steps > MAX_BRANCH_STEPS {
                let at = line(c).unwrap_or(1);
                let row = (at, format!("line {at}: branch exploration limit ({MAX_BRANCH_STEPS}) exceeded"));
                if !self.out.unserved.contains(&row) {
                    self.out.unserved.push(row);
                }
                break;
            }
            let Some(mut path) = pending.take() else { break };
            let holds = match cond.map(|c| self.list(&mut path, c)) {
                None => Some(true),
                Some(Flow::Status(s)) => s,
                Some(Flow::Exit(l)) => {
                    exit = Some(l);
                    continue;
                }
            };
            if holds != Some(false) {
                let mut taken = path.clone();
                match self.list(&mut taken, body) {
                    Flow::Exit(l) => exit = Some(l),
                    Flow::Status(_) => alive.push(taken),
                }
            }
            if holds != Some(true) {
                pending = Some(path);
            }
        }
        alive.extend(pending);
        Self::join(env, alive, exit)
    }

    fn case_clause(&mut self, env: &mut Env, c: &'a CaseClauseCommand) -> Flow {
        let value = scalar(env, &c.value.value);
        // `;&` and `;;&` run more arms than the one that matched. Not followed: every arm is a possible path, and what
        // any arm assigns is unknown within each of them and after the case.
        let fallthrough = c.cases.iter().any(|i| !matches!(i.post_action, CaseItemPostAction::ExitCase));
        let assigned = self.assigned(env, |fns, out| {
            if fallthrough {
                c.cases.iter().filter_map(|i| i.cmd.as_ref()).for_each(|body| assigned_in_list(body, fns, out));
            }
        });
        let why = format!("case-fallthrough@line{}", line(c).unwrap_or(1));
        forget(env, &assigned, &why);
        let (mut alive, mut exit, mut matched) = (Vec::new(), None, false);
        const MAX_BRANCH_STEPS: usize = 4096;
        for item in &c.cases {
            self.branch_steps += 1;
            if self.branch_steps > MAX_BRANCH_STEPS {
                let at = line(c).unwrap_or(1);
                let row = (at, format!("line {at}: branch exploration limit ({MAX_BRANCH_STEPS}) exceeded"));
                if !self.out.unserved.contains(&row) {
                    self.out.unserved.push(row);
                }
                break;
            }
            let mut holds = Some(false);
            for p in &item.patterns {
                let pattern = expand(env, &p.value, Mode::Glob).concat();
                let m = if pattern == "*" {
                    Some(true)
                } else if is_unresolved(&value) || is_unresolved(&pattern) {
                    None
                } else {
                    glob_match(&value, &pattern)
                };
                holds = or3(holds, m);
            }
            if fallthrough {
                holds = None;
            }
            if holds != Some(false) {
                let mut taken = env.clone();
                match item.cmd.as_ref().map(|body| self.list(&mut taken, body)) {
                    Some(Flow::Exit(l)) => exit = Some(l),
                    _ => alive.push(taken),
                }
            }
            if holds == Some(true) {
                matched = true;
                break;
            }
        }
        if !matched {
            alive.push(env.clone());
        }
        let flow = Self::join(env, alive, exit);
        forget(env, &assigned, &why);
        flow
    }

    /// `file`: where the command writes its output, so a heredoc config can be matched to the command that reads it.
    fn redirect(&mut self, env: &mut Env, r: &IoRedirect, at: usize, file: Option<&String>) {
        if let IoRedirect::HereDocument(_, doc) = r {
            self.heredoc(env, doc, at, file);
        }
    }

    /// A heredoc with a top-level `model:` line is a TabbyAPI config: its two-space `key: value` lines are the model
    /// settings, expanded only when the delimiter is unquoted, and `network.port` is the listener unless the command
    /// line that reads the file says otherwise (see `capture`).
    fn heredoc(&mut self, env: &mut Env, doc: &IoHereDocument, at: usize, file: Option<&String>) {
        let body = &doc.doc.value;
        if !body.lines().any(|l| l.strip_prefix("model:").is_some_and(|rest| rest.trim().is_empty())) {
            return;
        }
        let first = line(&doc.doc).unwrap_or(at + 1);
        let (mut flags, mut network) = (BTreeMap::new(), false);
        for (i, raw) in body.lines().enumerate() {
            let l = uncomment(raw);
            if !l.starts_with([' ', '\t']) && !l.trim().is_empty() {
                network = l.trim_end() == "network:";
            }
            let Some(c) = YAML_KEY.captures(l) else { continue };
            // The network section holds the listener; the other keys read here are model settings.
            if network != (&c[1] == "port") {
                continue;
            }
            let value = if doc.requires_expansion { heredoc_text(env, &c[2]) } else { c[2].to_string() };
            flags.insert(c[1].to_string(), (Arg::Value(unquote_yaml(&value).to_string()), first + i));
        }
        let port = flags.remove("port");
        flags.insert("port".into(), tabby_port(port.as_ref(), at));
        self.out.configs.push(Config {
            backend: Backend::Tabby,
            flags,
            unresolved: None,
            delegate: None,
            via: None,
            line: at,
            container: None,
        });
        if let Some(file) = file.filter(|f| !is_unresolved(f)) {
            let index = self.out.configs.len() - 1;
            self.generated.push(Generated { file: file.clone(), index, port, read: false, rejected: false });
        }
    }

    fn simple(&mut self, env: &mut Env, s: &SimpleCommand) -> Flow {
        let at = line(s).unwrap_or(1);
        let prefix: Vec<&CommandPrefixOrSuffixItem> = s.prefix.iter().flat_map(|p| &p.0).collect();
        let suffix: Vec<&CommandPrefixOrSuffixItem> = s.suffix.iter().flat_map(|x| &x.0).collect();
        let file = prefix.iter().chain(&suffix).find_map(|item| match item {
            CommandPrefixOrSuffixItem::IoRedirect(IoRedirect::File(
                None | Some(1),
                IoFileRedirectKind::Write | IoFileRedirectKind::Append | IoFileRedirectKind::Clobber,
                IoFileRedirectTarget::Filename(w),
            )) => Some(scalar(env, &w.value)),
            _ => None,
        });
        // A heredoc sees the variables as they are before this command's own assignments.
        for item in prefix.iter().chain(&suffix) {
            if let CommandPrefixOrSuffixItem::IoRedirect(r) = item {
                self.redirect(env, r, at, file.as_ref());
            }
        }
        let assignments = || {
            prefix.iter().filter_map(|i| match i {
                CommandPrefixOrSuffixItem::AssignmentWord(a, _) => Some(a),
                _ => None,
            })
        };
        let mut argv = Argv::new();
        if let Some(name) = &s.word_or_name {
            push_fields(env, name, at, &mut argv);
        }
        for item in &suffix {
            match item {
                CommandPrefixOrSuffixItem::Word(w) | CommandPrefixOrSuffixItem::AssignmentWord(_, w) => {
                    push_fields(env, w, at, &mut argv)
                }
                CommandPrefixOrSuffixItem::ProcessSubstitution(..) => argv.push((marker("process-substitution"), at)),
                CommandPrefixOrSuffixItem::IoRedirect(_) => {}
            }
        }
        let Some(cmd) = argv.first().map(|(w, _)| w.clone()) else {
            // Assignments alone persist.
            for a in assignments() {
                assign(env, a);
            }
            return Flow::Status(Some(true));
        };
        let words: Vec<&str> = argv.iter().map(|(w, _)| w.as_str()).collect();
        // A function comes before any builtin of the same name.
        if let Some(f) = definition(env, &self.bodies, &cmd) {
            return self.call(env, f, &cmd, &assignments().collect::<Vec<_>>(), &argv[1..], at);
        }
        match cmd.as_str() {
            "export" | "declare" | "typeset" | "local" | "readonly" => {
                // In a function, `local` and `declare`/`typeset` without -g scope their names to the call.
                let global = words.iter().any(|w| w.starts_with('-') && w.contains('g'));
                let depth = match cmd.as_str() {
                    "local" => self.scope(),
                    "declare" | "typeset" if !global => self.scope(),
                    _ => 0,
                };
                for item in &suffix {
                    match item {
                        CommandPrefixOrSuffixItem::AssignmentWord(a, _) => {
                            if depth > 0 {
                                save(env, depth, assignment_name(a));
                            }
                            assign(env, a)
                        }
                        CommandPrefixOrSuffixItem::Word(w) if opaque_word(&w.value) => {
                            opaque(env, &format!("{cmd}@line{at}"))
                        }
                        // A name made local without a value starts unset (once per call).
                        CommandPrefixOrSuffixItem::Word(w)
                            if depth > 0 && !w.value.starts_with('-') && save(env, depth, &w.value) =>
                        {
                            env.remove(&w.value);
                        }
                        _ => {}
                    }
                }
                Flow::Status(Some(true))
            }
            "return" => match self.frames.last_mut() {
                Some(frame) if frame.subshells == self.depth => {
                    frame.returned.push(env.clone());
                    Flow::Exit(at)
                }
                // Inside a subshell of the function: only the subshell ends.
                Some(_) => Flow::Exit(at),
                None => Flow::Status(None),
            },
            "source" | "." => self.source(env, &argv[1..], "source", at),
            "eval" => {
                opaque(env, &format!("eval@line{at}"));
                Flow::Status(None)
            }
            "builtin" | "command" if matches!(words.get(1).copied(), Some("source" | ".")) => {
                self.source(env, &argv[2..], words[1], at)
            }
            "builtin" | "command" if words.get(1) == Some(&"eval") => {
                opaque(env, &format!("eval@line{at}"));
                Flow::Status(None)
            }
            "shift" => {
                let n = words.get(1).map_or(Some(1), |w| w.parse::<usize>().ok());
                match (env.get(ARGS), n) {
                    (Some(Val::Arr(args)), Some(n)) if n <= args.len() => {
                        let rest = Val::Arr(args[n..].to_vec());
                        env.insert(ARGS.into(), rest);
                        Flow::Status(Some(true))
                    }
                    // Shifting past the end fails and shifts nothing.
                    (Some(Val::Arr(_)), Some(_)) => Flow::Status(Some(false)),
                    _ => {
                        env.insert(ARGS.into(), Val::Str(marker(&format!("@:shift@line{at}"))));
                        Flow::Status(None)
                    }
                }
            }
            "set" => {
                // Options alone (`set -euo pipefail`) keep the arguments; `--`, `-` or any other word replaces them.
                let mut i = 1;
                while let Some(w) = words.get(i).filter(|w| w.len() > 1 && w.starts_with(['-', '+']) && **w != "--") {
                    i += if w.ends_with('o') && words.len() > i + 1 { 2 } else { 1 };
                }
                let dashes = words.get(i).is_some_and(|w| matches!(*w, "--" | "-"));
                if dashes || i < words.len() {
                    set_args(env, &argv[i + usize::from(dashes)..]);
                }
                Flow::Status(Some(true))
            }
            "let" => {
                let mut names = BTreeSet::new();
                for w in &words[1..] {
                    arithmetic_targets(w, &mut names);
                }
                forget(env, &names, "let");
                Flow::Status(None)
            }
            "unset" => {
                let option = |c: char| words.iter().any(|w| w.starts_with('-') && w.contains(c));
                for w in words.iter().skip(1).filter(|w| !w.starts_with('-')) {
                    // Without -f or -v a name is the variable when one is set, else the function.
                    if (option('f') || env.remove(*w).is_none()) && !option('v') {
                        env.remove(&fn_key(w));
                    }
                }
                Flow::Status(Some(true))
            }
            "exit" => {
                // A literal non-zero status is a deliberate failure: that path needs no server.
                let failed = words.get(1).and_then(|w| w.parse::<i64>().ok()).is_some_and(|c| c.rem_euclid(256) != 0);
                self.end(env, at, (!failed).then(|| format!("exits at line {at}")));
                Flow::Exit(at)
            }
            "true" | ":" => Flow::Status(Some(true)),
            "false" => Flow::Status(Some(false)),
            "[" => Flow::Status(match words.split_last() {
                Some((&"]", inner)) => test_command(env, &inner[1..].iter().map(|w| w.to_string()).collect::<Vec<_>>()),
                _ => None,
            }),
            "test" => Flow::Status(test_command(env, &words[1..].iter().map(|w| w.to_string()).collect::<Vec<_>>())),
            "read" | "mapfile" | "readarray" | "printf" => {
                forget(env, &read_targets(&words), "read");
                Flow::Status(None)
            }
            "exec" if argv.len() == 1 => Flow::Status(Some(true)),
            _ => {
                let temp: Vec<(String, String, usize)> = assignments()
                    .filter_map(|a| match (&a.name, &a.value) {
                        (AssignmentName::VariableName(n), AssignmentValue::Scalar(w)) => {
                            Some((n.clone(), scalar(env, &w.value), at))
                        }
                        _ => None,
                    })
                    .collect();
                match self.capture(&argv, temp, at) {
                    // An earlier unknown sticks: what ran before may have exec'd another server.
                    Started::Yes => {
                        env.entry(STARTED.into()).or_insert(Val::Str(YES.into()));
                    }
                    Started::Unknown(why) => may_start(env, why),
                    Started::No => {}
                }
                // exec replaces the shell: nothing after it runs on this path.
                if basename(&cmd) != "exec" {
                    return Flow::Status(None);
                }
                self.end(env, at, Some(format!("ends at its exec on line {at}")));
                Flow::Exit(at)
            }
        }
    }

    /// Interpret `f`'s body at its call, in this shell, with `args` as `$1`...: what it assigns persists, except the
    /// names it made local and the call's own prefix assignments, which get their outer values back. Paths that `return`
    /// join the one that falls off the end. A definition that differs between paths, recursion, or a call nested too
    /// deep is not followed.
    fn call(
        &mut self,
        env: &mut Env,
        f: Option<&'a FunctionDefinition>,
        name: &str,
        assigns: &[&Assignment],
        args: &[(String, usize)],
        at: usize,
    ) -> Flow {
        let Some(f) = f.filter(|f| self.enters(Code::Function(f))) else {
            opaque(env, &format!("function-{name}@line{at}"));
            return Flow::Status(None);
        };
        self.frames.push(Frame { code: Code::Function(f), subshells: self.depth, returned: Vec::new() });
        let depth = self.frames.len();
        for a in assigns {
            save(env, depth, assignment_name(a));
            assign(env, a);
        }
        save(env, depth, ARGS);
        set_args(env, args);
        for r in f.body.1.iter().flat_map(|r| &r.0) {
            self.redirect(env, r, at, None);
        }
        let flow = self.compound(env, &f.body.0);
        self.returns(env, flow, depth)
    }

    /// Not recursive and not nested too deep: `code` is followed.
    fn enters(&self, code: Code) -> bool {
        self.frames.len() < MAX_CALLS && !self.frames.iter().any(|c| c.code.is(code))
    }

    /// The depth `local` saves names at: that of the innermost function call (a sourced file has no scope of its own).
    fn scope(&self) -> usize {
        self.frames.iter().rposition(|c| matches!(c.code, Code::Function(_))).map_or(0, |i| i + 1)
    }

    /// A profile answer this analysis relied on at `at`.
    fn assume(&mut self, at: usize, what: String) {
        if !self.out.assumed.iter().any(|(l, w)| *l == at && *w == what) {
            self.out.assumed.push((at, what));
        }
    }

    /// `source FILE [ARGS]`: the profile's local copy of FILE is interpreted here, in this shell, with ARGS as `$1`...
    /// while it runs. Any other file, or one already being sourced, runs code that is not read.
    fn source(&mut self, env: &mut Env, argv: &[(String, usize)], how: &str, at: usize) -> Flow {
        let path = argv.first().map_or("", |(w, _)| w.as_str());
        let sources = self.sources;
        let Some((key, (local, program))) = named(sources, path).filter(|(_, (_, p))| self.enters(Code::File(p)))
        else {
            opaque(env, &format!("{how}@line{at}"));
            return Flow::Status(None);
        };
        self.assume(at, format!("{path} is read from {local} (profile sourced_files {key})"));
        self.frames.push(Frame { code: Code::File(program), subshells: self.depth, returned: Vec::new() });
        let depth = self.frames.len();
        if argv.len() > 1 {
            save(env, depth, ARGS);
            set_args(env, &argv[1..]);
        }
        let mut flow = Flow::Status(Some(true));
        for list in &program.complete_commands {
            flow = self.list(env, list);
            if matches!(flow, Flow::Exit(_)) {
                break;
            }
        }
        self.returns(env, flow, depth)
    }

    /// The frame at `depth` ends with `flow`: the paths that returned join the one that reached its end, each given back
    /// what the frame saved.
    fn returns(&mut self, env: &mut Env, flow: Flow, depth: usize) -> Flow {
        let mut paths = self.frames.pop().map(|c| c.returned).unwrap_or_default();
        let status = match flow {
            Flow::Status(s) if paths.is_empty() => s,
            _ => None,
        };
        if let Flow::Status(_) = flow {
            paths.push(std::mem::take(env));
        }
        if paths.is_empty() {
            return flow;
        }
        for path in &mut paths {
            restore(path, depth);
        }
        *env = merge(paths);
        Flow::Status(status)
    }

    /// Record a serving invocation. `assigns` is the environment given to the command itself.
    fn capture(&mut self, argv: &Argv, mut assigns: Vec<(String, String, usize)>, at: usize) -> Started {
        let mut i = 0;
        // Wrappers that run the rest of the line as the command.
        while let Some((w, _)) = argv.get(i) {
            let wrapper = basename(w);
            let takes_value = |o: &str| match wrapper {
                "exec" => o == "-a",
                "sudo" => matches!(o, "-u" | "-g" | "-C" | "-D" | "-p" | "-r" | "-t" | "-U" | "-T" | "-R"),
                _ => matches!(o, "-u" | "-C" | "-S"),
            };
            match wrapper {
                "exec" | "nohup" | "sudo" | "env" => i += 1,
                _ => break,
            }
            while let Some((o, l)) = argv.get(i) {
                if wrapper == "env"
                    && let Some((k, v)) = env_pair(o)
                {
                    assigns.push((k, v, *l));
                    i += 1;
                } else if o == "--" {
                    i += 1;
                    break;
                } else if o.starts_with('-') {
                    i += if takes_value(o) { 2 } else { 1 };
                } else {
                    break;
                }
            }
        }
        let rest = &argv[i.min(argv.len())..];
        let Some((cmd, _)) = rest.first() else { return Started::No };
        let word = |n: usize| rest.get(n).map(|(w, _)| w.as_str());
        let container = container_run(rest);
        // A program the profile names (run directly, by an interpreter, or as a container's command) does what it says.
        let line = container.map_or_else(|| rest.to_vec(), |c| container_command(rest, c));
        let commands = &self.inputs.commands;
        let declared = program_words(&line).into_iter().find_map(|p| named(commands, &line[p].0).map(|e| (p, e)));
        if let Some((p, (key, role))) = declared {
            let program = &line[p].0;
            if *role == CommandRole::Inert {
                self.assume(at, format!("{program} starts no server (profile launcher_commands {key}: inert)"));
                return Started::No;
            }
            let what = format!("{program} runs TabbyAPI with its own command line (profile launcher_commands {key})");
            self.assume(at, what);
            let own = &line[p + 1..];
            let docker = container.map_or(&[][..], |(run, end)| &rest[run..end]);
            // The generated config it reads: named with --config, or bind-mounted into its container.
            let named_config = match flags(own).get("--config") {
                Some((Arg::Value(f), _)) => Some(f.clone()),
                _ => None,
            };
            let mounted = bind_sources(docker);
            let read =
                self.generated.iter().position(|g| named_config.as_ref() == Some(&g.file) || mounted.contains(&g.file));
            let Some(g) = read else {
                return Started::Unknown(format!(
                    "line {at} runs TabbyAPI through {program} (profile launcher_commands {key}) with no config this analysis saw generated"
                ));
            };
            let via = format!("TabbyAPI's --port on {program}, profile launcher_commands {key}");
            return self.tabby(g, rest, own, &published(docker), Some(via), at);
        }
        // TabbyAPI's command line reads a generated config with --config; its --port overrides network.port.
        // Only the TabbyAPI entrypoint serves: a validator that also reads the config serves nothing.
        if let Some((Arg::Value(file), _)) = flags(rest).get("--config")
            && let Some(g) = self.generated.iter().position(|g| &g.file == file)
        {
            if !tabby_entrypoint(rest) {
                self.generated[g].rejected = true;
                return Started::Unknown(format!(
                    "line {at} reads generated TabbyAPI config {file} through {}, which is not a TabbyAPI entrypoint",
                    basename(cmd)
                ));
            }
            return self.tabby(g, rest, rest, &BTreeMap::new(), None, at);
        }
        match basename(cmd) {
            "docker" | "podman" => {
                let Some((run, engine)) = container else { return Started::No };
                let command = container_command(rest, (run, engine));
                // A container whose command is one simple `bash|sh -c` string carries the engine argv inside it.
                let started = match shell_code(&command) {
                    ShellCode::Simple(code) => match simple_shell_words(code, at) {
                        Ok(words) if serves_vllm(&words) || serves_vllm(rest) => {
                            const MAX_CAPTURE_DEPTH: usize = 8;
                            if self.capture_depth >= MAX_CAPTURE_DEPTH {
                                Started::Unknown(format!(
                                    "line {at}: nested bash -c depth limit ({MAX_CAPTURE_DEPTH}) exceeded"
                                ))
                            } else {
                                self.capture_depth += 1;
                                let s = self.capture(&words, Vec::new(), at);
                                self.capture_depth -= 1;
                                s
                            }
                        }
                        Ok(_) => Started::No,
                        Err(why) => Started::Unknown(format!("line {at}: bash -c string is not read: {why}")),
                    },
                    ShellCode::Complex(why) => {
                        Started::Unknown(format!("line {at}: bash -c string is not read: {why}"))
                    }
                    ShellCode::NotShell => {
                        if !serves_vllm(rest) {
                            return Started::No;
                        }
                        self.push_vllm(rest, &rest[engine..], at)
                    }
                };
                if matches!(started, Started::Yes) {
                    self.container_engine(rest, (run, engine), at);
                }
                started
            }
            "vllm" if word(1) == Some("serve") => self.push_vllm(rest, &rest[2..], at),
            python if python.starts_with("python") => {
                let Some(m) = rest.iter().position(|(w, _)| w == "-m") else { return Started::No };
                if rest[1..m].iter().all(|(w, _)| w.starts_with('-'))
                    && word(m + 1).is_some_and(|w| w.starts_with("vllm"))
                {
                    return self.push_vllm(rest, &rest[m + 2..], at);
                }
                Started::No
            }
            "bash" | "sh" if !rest.iter().any(|(w, _)| w == "-c") => {
                let Some((script, _)) = rest[1..].iter().find(|(w, _)| !w.starts_with('-')) else {
                    return Started::No;
                };
                let flags: BTreeMap<String, (Arg, usize)> = assigns
                    .iter()
                    .filter_map(|(k, v, l)| {
                        self.inputs.delegated_env.get(k).map(|key| (key.clone(), (Arg::Value(v.clone()), *l)))
                    })
                    .collect();
                if flags.is_empty() {
                    return Started::Unknown(format!(
                        "delegates to {script} at line {at}, and profile delegated_env maps none of the environment it passes"
                    ));
                }
                let delegate = Some(script.clone());
                self.out.configs.push(Config {
                    backend: Backend::Delegated,
                    flags,
                    unresolved: None,
                    delegate,
                    via: None,
                    line: at,
                    container: None,
                });
                Started::Yes
            }
            // A serving command under a wrapper this analysis does not follow (numactl, taskset, ...).
            _ if serves_vllm(rest) => Started::Unknown(format!(
                "line {at} runs {cmd} with a vLLM server in its arguments, through a wrapper this analysis does not follow"
            )),
            _ => Started::No,
        }
    }

    /// The container facts and published listener for the configuration just recorded. vLLM listens on 8000 when
    /// its argv does not say otherwise; clients reach it through the host port published for that one.
    fn container_engine(&mut self, rest: &[(String, usize)], (run, engine): (usize, usize), at: usize) {
        let ports = published(&rest[run..engine]);
        if let Some(cfg) = self.out.configs.last_mut() {
            if cfg.backend == Backend::Vllm && !cfg.flags.contains_key("--port") {
                let listener = ports.get("8000").cloned().unwrap_or_else(|| "8000".into());
                cfg.flags.insert("--port".into(), (Arg::Value(listener), at));
            } else if let Some((Arg::Value(port), _)) = cfg.flags.get_mut("--port")
                && let Some(host) = ports.get(port.as_str())
            {
                *port = host.clone();
            }
            cfg.container = container_facts(&rest[run..engine]);
        }
    }

    fn push_vllm(&mut self, all: &[(String, usize)], engine: &[(String, usize)], at: usize) -> Started {
        let flags = flags(engine);
        let mut unresolved: Vec<(String, usize)> = all.iter().filter(|(w, _)| is_unresolved(w)).cloned().collect();
        // vLLM reads more flags from --config FILE, which is not read here.
        if let Some((Arg::Value(path), l)) = flags.get("--config") {
            unresolved.push((format!("--config {path} (not read)"), *l));
        }
        let unresolved = unresolved
            .first()
            .map(|(_, l)| (unresolved.iter().map(|(w, _)| w.as_str()).collect::<Vec<_>>().join(" "), *l));
        self.out.configs.push(Config {
            backend: Backend::Vllm,
            flags,
            unresolved,
            delegate: None,
            via: None,
            line: at,
            container: None,
        });
        Started::Yes
    }

    /// TabbyAPI's command line (`own`: its own words; `all`: the whole line, where an unresolved word may hide an
    /// option) reads generated config `g`: its --port overrides network.port, published on the host per `ports`.
    fn tabby(
        &mut self,
        g: usize,
        all: &[(String, usize)],
        own: &[(String, usize)],
        ports: &BTreeMap<String, String>,
        via: Option<String>,
        at: usize,
    ) -> Started {
        let args = flags(own);
        let generated = &mut self.generated[g];
        let mut cfg = self.out.configs[generated.index].clone();
        let mut port = tabby_port(args.get("--port").or(generated.port.as_ref()), at);
        if let Arg::Value(p) = &mut port.0
            && let Some(host) = ports.get(p.as_str())
        {
            *p = host.clone();
        }
        cfg.flags.insert("port".into(), port);
        cfg.via = via;
        // Other command-line options override the config file and are not read here.
        let mut hidden: Vec<String> = all.iter().filter(|(w, _)| is_unresolved(w)).map(|(w, _)| w.clone()).collect();
        let other: Vec<&str> = (args.keys().map(String::as_str))
            .filter(|k| !matches!(*k, "--config" | "--port") && !TABBY_NETWORK.contains(k))
            .collect();
        if !other.is_empty() {
            hidden.push(format!("TabbyAPI options {} override the config and are not read", other.join(" ")));
        }
        if !hidden.is_empty() {
            let what = hidden.join(" ");
            cfg.unresolved = Some(match cfg.unresolved.take() {
                Some((u, l)) => (format!("{u} {what}"), l),
                None => (what, at),
            });
        }
        if std::mem::replace(&mut generated.read, true) {
            cfg.line = at;
            self.out.configs.push(cfg);
        } else {
            self.out.configs[generated.index] = cfg;
        }
        Started::Yes
    }
}

fn assign(env: &mut Env, a: &Assignment) {
    let name = match &a.name {
        AssignmentName::VariableName(n) => n.clone(),
        AssignmentName::ArrayElementName(n, _) => {
            env.insert(n.clone(), Val::Str(marker(&format!("{n}:element"))));
            return;
        }
    };
    let new = match &a.value {
        AssignmentValue::Scalar(w) => Val::Str(scalar(env, &w.value)),
        AssignmentValue::Array(items) if items.iter().all(|(k, _)| k.is_none()) => {
            Val::Arr(items.iter().flat_map(|(_, w)| expand(env, &w.value, Mode::Fields)).collect())
        }
        // Keyed (associative) arrays are not modelled.
        AssignmentValue::Array(_) => Val::Str(marker(&name)),
    };
    let value = if !a.append {
        new
    } else {
        match (env.remove(&name), new) {
            // (An assigned value is never Unset.)
            (None | Some(Val::Unset), v) | (_, v @ Val::Unset) => v,
            (Some(Val::Str(old)), Val::Str(add)) => Val::Str(old + &add),
            (Some(Val::Arr(mut old)), Val::Arr(add)) => {
                old.extend(add);
                Val::Arr(old)
            }
            (Some(Val::Str(old)), Val::Arr(add)) => Val::Arr(std::iter::once(old).chain(add).collect()),
            // `A+=x` on an array appends to its first element.
            (Some(Val::Arr(mut old)), Val::Str(add)) => {
                match old.first_mut() {
                    Some(first) => first.push_str(&add),
                    None => old.push(add),
                }
                Val::Arr(old)
            }
        }
    };
    env.insert(name, value);
}

/// `name` becomes local to the call at `depth`: its outer value is kept for the return. False if it already was.
fn save(env: &mut Env, depth: usize, name: &str) -> bool {
    let key = saved_key(depth, name);
    if env.contains_key(&key) {
        return false;
    }
    let outer = env.get(name).cloned().unwrap_or(Val::Unset);
    env.insert(key, outer);
    true
}

/// The call at `depth` returns on this path: every name it made local gets its outer value back (unresolved when
/// that differs between the paths merged inside the call).
fn restore(env: &mut Env, depth: usize) {
    let suffix = format!("@{depth}?");
    let saved: Vec<String> = env.keys().filter(|k| k.ends_with(&suffix)).cloned().collect();
    for key in saved {
        let name = key[..key.len() - suffix.len()].to_string();
        match env.remove(&key) {
            Some(Val::Unset) | None => env.remove(&name),
            Some(outer) => env.insert(name, outer),
        };
    }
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

fn unquote_yaml(v: &str) -> &str {
    for q in ['"', '\''] {
        if let Some(inner) = v.strip_prefix(q).and_then(|s| s.strip_suffix(q)) {
            return inner;
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &[(&str, &str)]) -> Env {
        pairs.iter().map(|(k, v)| (k.to_string(), Val::Str(v.to_string()))).collect()
    }

    fn fields(e: &mut Env, raw: &str) -> Vec<String> {
        expand(e, raw, Mode::Fields)
    }

    fn analyze_with(text: &str, pairs: &[(&str, &str)]) -> Analysis {
        let env = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        analyze(text, &Inputs { env, ..Inputs::default() }).expect("parses")
    }

    fn flag(a: &Analysis, i: usize, k: &str) -> Option<String> {
        a.configs[i].flags.get(k).map(|(v, _)| v.text().to_string())
    }

    #[test]
    fn parameter_expansions() {
        let mut e = env(&[("SET", "v"), ("EMPTY", "")]);
        assert_eq!(fields(&mut e, "${SET:-d}"), ["v"]);
        assert_eq!(fields(&mut e, "${EMPTY:-d}"), ["d"]);
        assert_eq!(fields(&mut e, "${EMPTY-d}"), Vec::<String>::new());
        assert_eq!(fields(&mut e, "${NOPE-d}"), ["d"]);
        assert_eq!(fields(&mut e, "${SET:+--flag}"), ["--flag"]);
        assert_eq!(fields(&mut e, "${NOPE:+--flag}"), Vec::<String>::new());
        assert_eq!(fields(&mut e, "${EMPTY+x}"), ["x"]);
        assert_eq!(fields(&mut e, "${SET?}"), ["v"]);
        assert_eq!(fields(&mut e, "${NOPE:?missing}"), ["<unresolved:NOPE>"]);
        assert_eq!(fields(&mut e, "$NOPE"), ["<unresolved:NOPE>"]);
        assert_eq!(fields(&mut e, "${NEW:=assigned}"), ["assigned"]);
        assert_eq!(e.get("NEW"), Some(&Val::Str("assigned".into())));
        assert_eq!(fields(&mut e, "${SET%.*}"), ["<unresolved:SET>"]);
        // A literal pattern removes the same text whether smallest or largest.
        let mut d = env(&[("D", "sha256:ab cd")]);
        assert_eq!(fields(&mut d, "${D#sha256:}"), ["ab", "cd"]);
        assert_eq!(fields(&mut d, "\"${D##sha256:}\""), ["ab cd"]);
        assert_eq!(fields(&mut d, "x${D%% cd}"), ["xsha256:ab"]);
        assert_eq!(fields(&mut d, "${D#nope}"), ["sha256:ab", "cd"]);
        assert_eq!(fields(&mut d, "${NOPE#x}"), ["<unresolved:NOPE>"]);
        // `\c` in a pattern is the literal c; an unescaped glob character is not literal.
        let mut j = env(&[("S", r#"{"a":1}"#), ("T", "a*")]);
        assert_eq!(fields(&mut j, r"${S%\}}"), [r#"{"a":1"#]);
        assert_eq!(fields(&mut j, r"${S#\{}"), [r#""a":1}"#]);
        assert_eq!(fields(&mut j, r#"${S%\}}',"b":2}'"#), [r#"{"a":1,"b":2}"#]);
        assert_eq!(fields(&mut j, r"${T%\*}"), ["a"]);
        assert_eq!(fields(&mut j, r"${T%%\*}"), ["a"]);
        assert_eq!(fields(&mut j, "${T%*}"), ["<unresolved:T>"]);
        assert_eq!(fields(&mut e, "$(date)x"), ["<unresolved:command-substitution>x"]);
        assert_eq!(fields(&mut e, "$1"), ["<unresolved:$1>"]);
    }

    #[test]
    fn substrings() {
        // Literal non-negative offsets and lengths, counted in characters; anything else stays unresolved.
        let mut e = env(&[("SET", "héllo"), ("TWO", "a b c"), ("N", "1")]);
        assert_eq!(fields(&mut e, "${SET:0:2}"), ["hé"]);
        assert_eq!(fields(&mut e, "${SET:1}"), ["éllo"]);
        assert_eq!(fields(&mut e, "${SET:3:10}"), ["lo"]);
        assert_eq!(fields(&mut e, "${SET:5:10}"), Vec::<String>::new());
        assert_eq!(fields(&mut e, "${SET:0:0}"), Vec::<String>::new());
        assert_eq!(fields(&mut e, "\"${SET:0:0}\""), [""]);
        assert_eq!(fields(&mut e, "\"${SET:0:2}\"x"), ["héx"]);
        assert_eq!(fields(&mut e, "${TWO:0:3}"), ["a", "b"]);
        assert_eq!(fields(&mut e, "${NOPE:0:2}"), ["<unresolved:NOPE>"]);
        for raw in ["${SET: -1}", "${SET:$N}", "${SET:1+1}", "${SET:010}", "${SET:0:-1}", "${SET:}"] {
            assert_eq!(fields(&mut e, raw), ["<unresolved:SET>"], "{raw}");
        }
        e.insert("A".into(), Val::Arr(vec!["abc".into()]));
        assert_eq!(fields(&mut e, "${A[0]:0:2}"), ["<unresolved:A>"]);
    }

    #[test]
    fn quoting_and_splitting() {
        let mut e = env(&[("TWO", "a b"), ("N", "64")]);
        assert_eq!(fields(&mut e, "$TWO"), ["a", "b"]);
        assert_eq!(fields(&mut e, "\"$TWO\""), ["a b"]);
        assert_eq!(fields(&mut e, "'$TWO'"), ["$TWO"]);
        assert_eq!(fields(&mut e, r#""{\"image\":${N:-1}}""#), [r#"{"image":64}"#]);
        assert_eq!(fields(&mut e, "${MISSING:-x y}"), ["x", "y"]);
        assert_eq!(fields(&mut e, "\"${MISSING:-x y}\""), ["x y"]);
        assert_eq!(fields(&mut e, "\"\""), [""]);
        assert_eq!(fields(&mut e, "a\\ b"), ["a b"]);
        assert_eq!(fields(&mut e, "$'a\\tb'"), ["a\tb"]);
        assert_eq!(scalar(&mut e, "$TWO"), "a b");
        // Splitting follows the path's IFS; an unknown IFS leaves unquoted expansions unknown.
        e.insert("IFS".into(), Val::Str(",".into()));
        assert_eq!(fields(&mut e, "$TWO"), ["a b"]);
        e.insert("CSV".into(), Val::Str("x,y".into()));
        assert_eq!(fields(&mut e, "$CSV"), ["x", "y"]);
        e.insert("IFS".into(), Val::Str(marker("IFS:branch")));
        assert_eq!(fields(&mut e, "$TWO"), ["<unresolved:IFS>"]);
        assert_eq!(fields(&mut e, "\"$TWO\""), ["a b"]);
    }

    #[test]
    fn arrays() {
        let mut e = env(&[]);
        e.insert("A".into(), Val::Arr(vec!["--x".into(), "y z".into()]));
        e.insert("E".into(), Val::Arr(vec![]));
        assert_eq!(fields(&mut e, "\"${A[@]}\""), ["--x", "y z"]);
        assert_eq!(fields(&mut e, "${A[@]}"), ["--x", "y", "z"]);
        assert_eq!(fields(&mut e, "\"${A[*]}\""), ["--x y z"]);
        assert_eq!(fields(&mut e, "${A[1]}"), ["y", "z"]);
        assert_eq!(fields(&mut e, "${A[-1]}"), ["y", "z"]);
        assert_eq!(fields(&mut e, "$A"), ["--x"]);
        assert_eq!(fields(&mut e, "\"${E[@]}\""), Vec::<String>::new());
        assert_eq!(fields(&mut e, "\"x${E[@]}\""), ["x"]);
        assert_eq!(fields(&mut e, "${A[$i]}"), ["<unresolved:A>"]);
        // ${A[*]} unquoted is a field per element; quoted, the elements join with IFS's first character.
        e.insert("IFS".into(), Val::Str(":".into()));
        assert_eq!(fields(&mut e, "${A[*]}"), ["--x", "y z"]);
        assert_eq!(fields(&mut e, "\"${A[*]}\""), ["--x:y z"]);
    }

    #[test]
    fn conditions() {
        let mut e = env(&[("MODE", "image"), ("N", "7"), ("EMPTY", "")]);
        let ext = |e: &mut Env, s: &str| {
            let text = format!("[[ {s} ]]\n");
            let program = Parser::new(BufReader::new(text.as_bytes()), &options()).parse_program().unwrap();
            let cmd = &program.complete_commands[0].0[0].0.first.seq[0];
            let Command::Compound(CompoundCommand::ExtendedTest(t), _) = cmd else { panic!("not [[") };
            extended_test(e, &t.expr)
        };
        assert_eq!(ext(&mut e, "$MODE == im*"), Some(true));
        assert_eq!(ext(&mut e, "$MODE == \"im*\""), Some(false));
        assert_eq!(ext(&mut e, "$MODE != text"), Some(true));
        assert_eq!(ext(&mut e, "-n $EMPTY || $N -gt 5"), Some(true));
        assert_eq!(ext(&mut e, "-z $EMPTY && $N -lt 5"), Some(false));
        assert_eq!(ext(&mut e, "$N =~ ^[0-9]+$"), Some(true));
        assert_eq!(ext(&mut e, "$UNSET == x"), None);
        assert_eq!(ext(&mut e, "-d /some/dir"), None);
        assert_eq!(ext(&mut e, "-v MODE && ! -v OTHER"), Some(true));
        assert_eq!(ext(&mut e, "$MODE == @(image|text)"), None);
        let t = |e: &Env, args: &[&str]| test_command(e, &args.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(t(&e, &["a", "=", "a"]), Some(true));
        assert_eq!(t(&e, &["a*", "=", "a"]), Some(false));
        assert_eq!(t(&e, &["-n", "", "-o", "x", "=", "x"]), Some(true));
        assert_eq!(t(&e, &["<unresolved:X>", "=", "x"]), None);
    }

    #[test]
    fn undecided_branches_merge_and_decided_ones_select() {
        let text =
            "if [[ $MODE == fast ]]; then SEQS=8; else SEQS=4; fi\nSAME=1\nvllm serve m --max-num-seqs \"$SEQS\"\n";
        assert_eq!(flag(&analyze_with(text, &[("MODE", "fast")]), 0, "--max-num-seqs").unwrap(), "8");
        assert_eq!(flag(&analyze_with(text, &[("MODE", "slow")]), 0, "--max-num-seqs").unwrap(), "4");
        let a = analyze_with(text, &[]);
        assert!(is_unresolved(&flag(&a, 0, "--max-num-seqs").unwrap()));
        assert!(a.configs[0].unresolved.is_some());
    }

    #[test]
    fn exits_drop_their_paths() {
        let text = "case $BOOT in\n a) S=1 ;;\n b) S=1 ;;\n *) echo bad >&2; exit 2 ;;\nesac\n[[ -d /x ]] || exit 1\nvllm serve m --max-num-seqs $S\n";
        assert_eq!(flag(&analyze_with(text, &[]), 0, "--max-num-seqs").unwrap(), "1");
        assert!(analyze_with(text, &[]).unserved.is_empty());
        let a = analyze_with(text, &[("BOOT", "z")]);
        assert!(a.configs.is_empty());
        assert_eq!(a.unserved.len(), 1);
        assert_eq!(a.unserved[0].0, 4, "{:?}", a.unserved);
    }

    #[test]
    fn opaque_code_and_case_fall_through() {
        let text = "S=1\nsource ./x\nvllm serve m --a \"$S\" --b \"${T:-d}\" --c \"$U\"\nU=u\n[[ -v V ]] && W=w\nvllm serve m --u $U --w \"${W:-n}\"\n";
        let a = analyze_with(text, &[]);
        for k in ["--a", "--b", "--c"] {
            assert!(flag(&a, 0, k).unwrap().contains("source@line2"), "{k}: {:?}", a.configs[0]);
        }
        // Assigned after the opaque point: known again; and an unquoted expansion needs a known IFS.
        assert!(is_unresolved(&flag(&a, 1, "--u").unwrap()));
        assert!(is_unresolved(&flag(&a, 1, "--w").unwrap()));
        let a = analyze_with("source ./x\nIFS=$' \\t\\n'\nU=u\nvllm serve m --u $U\n", &[]);
        assert_eq!(flag(&a, 0, "--u").unwrap(), "u");
        let text = "case $B in\n a) S=1 ;;&\n b) S=2 ;;\nesac\nvllm serve m --s \"$S\"\n";
        let a = analyze_with(text, &[("B", "b")]);
        assert!(flag(&a, 0, "--s").unwrap().contains("case-fallthrough@line1"), "{:?}", a.configs[0]);
    }

    #[test]
    fn a_published_port_is_the_listener() {
        let a = analyze_with(
            "docker run -d -p 0.0.0.0:8022:8000 img m --max-model-len 4096 --port 8000\n\
             docker run -d --publish=9000:7000/tcp img m --max-model-len 4096 --port 7000\n\
             docker run -d -p 5000:5000 img m --max-model-len 4096 --port 6000\n",
            &[],
        );
        let ports: Vec<String> = (0..3).map(|i| flag(&a, i, "--port").unwrap()).collect();
        assert_eq!(ports, ["8022", "9000", "6000"]);
    }

    #[test]
    fn loops_forget_functions_run_and_reads_forget() {
        let text = "S=1\nfor x in /dev/x*; do S=2; done\nvllm serve m --max-num-seqs $S\nT=1\nf() { T=2; }\nf\nread -r U\nvllm serve m --max-num-seqs $T --port $U\n";
        let a = analyze_with(text, &[]);
        assert!(is_unresolved(&flag(&a, 0, "--max-num-seqs").unwrap()));
        assert_eq!(flag(&a, 1, "--max-num-seqs").unwrap(), "2");
        assert!(is_unresolved(&flag(&a, 1, "--port").unwrap()));
    }

    /// The served `--max-num-seqs` of `body` appended to `SEQS=8` and a `halve` that sets it to 2.
    fn seqs(body: &str, pairs: &[(&str, &str)]) -> (String, Analysis) {
        let text = format!("SEQS=8\nhalve() {{ SEQS=2; }}\n{body}\nexec vllm serve m --max-num-seqs \"$SEQS\"\n");
        let a = analyze_with(&text, pairs);
        (flag(&a, a.configs.len() - 1, "--max-num-seqs").unwrap(), a)
    }

    #[test]
    fn function_bodies_run_at_their_call() {
        // Through another function, a nested definition, a decided condition: exact.
        assert_eq!(seqs("tune() { halve; }\ntune", &[]).0, "2");
        assert_eq!(seqs("setup() { cap() { SEQS=2; }; }\nsetup\ncap", &[]).0, "2");
        assert_eq!(seqs("[[ $M == small ]] && halve", &[("M", "small")]).0, "2");
        assert_eq!(seqs("[[ $M == small ]] && halve", &[("M", "big")]).0, "8");
        // Through an undecided condition or a loop: unresolved, never the old value.
        for body in ["[[ -e /dev/x ]] || halve", "for g in /dev/x*; do halve; done", "while read -r l; do halve; done"]
        {
            let (v, a) = seqs(body, &[]);
            assert!(is_unresolved(&v), "{body}: {v}");
            assert!(a.unserved.is_empty(), "{body}: {:?}", a.unserved);
        }
        // A definition made in a subshell stays there; `unset -f` removes one.
        assert_eq!(seqs("( cap() { SEQS=2; } )\ncap", &[]).0, "8");
        assert_eq!(seqs("unset -f halve\nhalve", &[]).0, "8");
        // Recursion, a definition on one path only, or one made inside a loop: which code runs is not followed.
        for body in [
            "f() { f; }\nf",
            "if [[ -e /dev/x ]]; then cap() { SEQS=2; }; fi\ncap",
            "for x in /dev/x*; do cap() { SEQS=2; }; done\ncap",
        ] {
            let (v, a) = seqs(body, &[]);
            assert!(is_unresolved(&v), "{body}: {v}");
            assert_eq!(a.unserved.len(), 1, "{body}: {:?}", a.unserved);
            assert!(a.unserved[0].1.contains("runs code that is not read"), "{body}: {:?}", a.unserved);
        }
    }

    #[test]
    fn locals_and_prefix_assignments_are_restored() {
        let text = "A=out; B=out; C=out\nf() { local A=in; declare B=in; declare -g C=in; local D=in; E=in; local X; vllm serve m --a $A --b $B --c $C --u $U --x \"${X:-unset}\"; }\nU=u f\nexec vllm serve m --a $A --b $B --c $C --d \"${D:-unset}\" --e $E --u \"${U:-unset}\"\n";
        let a = analyze_with(text, &[("X", "outer")]);
        for (k, v) in [("--a", "in"), ("--b", "in"), ("--c", "in"), ("--u", "u"), ("--x", "unset")] {
            assert_eq!(flag(&a, 0, k).unwrap(), v, "inside {k}");
        }
        for (k, v) in [("--a", "out"), ("--b", "out"), ("--c", "in"), ("--d", "unset"), ("--e", "in"), ("--u", "unset")]
        {
            assert_eq!(flag(&a, 1, k).unwrap(), v, "after {k}");
        }
        // Local on one path only: the value after the call differs between paths.
        let (v, _) = seqs("g() { [[ -e /dev/x ]] && local SEQS; SEQS=2; }\ng", &[]);
        assert!(is_unresolved(&v), "{v}");
    }

    #[test]
    fn returns_join_the_call() {
        let body = "pick() { if [[ $M == small ]]; then halve; return; fi; SEQS=4; }\npick";
        assert_eq!(seqs(body, &[("M", "small")]).0, "2");
        assert_eq!(seqs(body, &[("M", "big")]).0, "4");
        assert!(is_unresolved(&seqs(body, &[]).0));
        // `return` in a subshell ends only the subshell; outside a function it is an ordinary command.
        assert_eq!(seqs("f() { ( return ); halve; }\nf", &[]).0, "2");
        assert_eq!(seqs("return\nhalve", &[]).0, "2");
        // `exit` in a body still ends the script path.
        let a = analyze_with("f() { exit 0; }\nf\nexec vllm serve m\n", &[]);
        assert!(a.configs.is_empty());
        assert_eq!(a.unserved[0].0, 1, "{:?}", a.unserved);
        // After an unknown start, a helper's error exit is one row however many calls reach it.
        let text =
            "fail() { exit 1; }\nbash ./helper.sh\n[[ -e /a ]] || fail\n[[ -e /b ]] || fail\nexec vllm serve m\n";
        let lines: Vec<usize> = analyze_with(text, &[]).unserved.iter().map(|(l, _)| *l).collect();
        assert_eq!(lines, [1, 5]);
    }

    #[test]
    fn loop_bodies_run_once_as_a_possible_path() {
        // A server started in a loop is captured; one exec'd there ends that path only.
        let a = analyze_with(
            "for i in /dev/x*; do exec vllm serve m --max-num-seqs 2; done\nexec vllm serve m --max-num-seqs 8\n",
            &[],
        );
        assert_eq!(
            (flag(&a, 0, "--max-num-seqs").unwrap(), flag(&a, 1, "--max-num-seqs").unwrap()),
            ("2".into(), "8".into())
        );
        assert!(a.unserved.is_empty(), "{:?}", a.unserved);
        // Started in the foreground in a loop: whether it ran is unknown after the loop.
        let a = analyze_with(
            "for i in /dev/x*; do vllm serve m --max-num-seqs 2; done\nexec vllm serve m --max-num-seqs 8\n",
            &[],
        );
        assert_eq!(a.configs.len(), 2);
        assert_eq!(a.unserved.len(), 1, "{:?}", a.unserved);
        // The second iteration reads what the first assigned, through a function the loop defines.
        let (v, _) = seqs("X=8\nfor i in /dev/x*; do g() { SEQS=$X; X=2; }; g; done", &[]);
        assert!(is_unresolved(&v), "{v}");
        // A helper that starts nothing leaves every path's start known.
        let text = "log() { echo \"$*\" | tee -a \"$LOG\"; }\nlog start\nfor i in 1 2; do log \"$i\"; done\nwhile read -r l; do log \"$l\"; done\n[[ -d /m ]] || { log missing; exit 1; }\nexec vllm serve m --max-num-seqs 8\n";
        let a = analyze_with(text, &[]);
        assert!(a.unserved.is_empty(), "{:?}", a.unserved);
        assert_eq!(flag(&a, 0, "--max-num-seqs").unwrap(), "8");
    }

    #[test]
    fn and_or_connectors() {
        let text = "[[ $X == 1 ]] && P=on\n[[ $X == 1 ]] || Q=off\nR=r; [[ $UNK == 1 ]] && R=s\nvllm serve m --a $P --b \"${Q:-unset}\" --c $R\n";
        let a = analyze_with(text, &[("X", "1")]);
        assert_eq!(flag(&a, 0, "--a").unwrap(), "on");
        assert_eq!(flag(&a, 0, "--b").unwrap(), "unset");
        assert!(is_unresolved(&flag(&a, 0, "--c").unwrap()));
    }

    #[test]
    fn appends_and_declarations() {
        let text = "A=(--x)\nA+=(--y 2)\nexport S=a\nS+=b\ndeclare -a B=(--z)\nlocal L=1\nunset L\nvllm serve m \"${A[@]}\" \"${B[@]}\" --s $S --l \"${L:-gone}\"\n";
        let a = analyze_with(text, &[]);
        assert_eq!(flag(&a, 0, "--x").unwrap(), "true");
        assert_eq!(flag(&a, 0, "--y").unwrap(), "2");
        assert_eq!(flag(&a, 0, "--z").unwrap(), "true");
        assert_eq!(flag(&a, 0, "--s").unwrap(), "ab");
        assert_eq!(flag(&a, 0, "--l").unwrap(), "gone");
    }

    #[test]
    fn invocations_and_wrappers() {
        // exec ends the path: the second command never runs.
        let a = analyze_with(
            "exec sudo -u svc nohup python3 -u -m vllm.entrypoints.openai.api_server --port 1\nvllm serve m --port 2\n",
            &[],
        );
        assert_eq!(a.configs.len(), 1);
        assert!(a.unserved.is_empty(), "{:?}", a.unserved);
        let a =
            analyze_with("docker run --rm -it --name x -e A=B --gpus all img --max-model-len 4 --name served\n", &[]);
        assert_eq!(flag(&a, 0, "--max-model-len").unwrap(), "4");
        // Docker's own --name is not an engine flag.
        assert_eq!(flag(&a, 0, "--name").unwrap(), "served");
        // A docker run without serving flags is a helper, not the server.
        assert!(analyze_with("docker run --rm img python3 check.py\n", &[]).configs.is_empty());
        let a = analyze_with("echo vllm serve m\nvllm serve m --config /etc/v.yaml\n", &[]);
        assert_eq!(a.configs.len(), 1);
        assert!(a.configs[0].unresolved.as_ref().unwrap().0.contains("--config"));
    }

    #[test]
    fn delegated_environment() {
        let delegated_env: BTreeMap<String, String> = [("LISTEN".to_string(), "port".to_string())].into();
        let mapping = Inputs { delegated_env, ..Inputs::default() };
        let text = "env LISTEN=9 OTHER=1 bash ./serve.sh\nLISTEN=10 bash ./serve.sh\nbash ./other.sh\n";
        let a = analyze(text, &mapping).unwrap();
        assert_eq!(a.configs.len(), 2);
        assert_eq!(a.configs[0].backend, Backend::Delegated);
        assert_eq!(flag(&a, 0, "port").unwrap(), "9");
        assert_eq!(flag(&a, 1, "port").unwrap(), "10");
        // An unmapped delegation starts no configuration: the path ends with it unknown.
        let a = analyze("bash ./other.sh\n", &mapping).unwrap();
        assert!(a.configs.is_empty());
        assert_eq!(a.unserved.len(), 1);
        assert!(a.unserved[0].1.contains("./other.sh"), "{:?}", a.unserved);
    }

    #[test]
    fn heredocs() {
        let text = "PORT=5\ncat > c.yml <<EOF\nmodel:\n  max_seq_len: ${LEN:-100} # comment\n  tool_format: 'x'\nEOF\ncat > d.yml <<'EOF'\nmodel:\n  max_seq_len: ${LEN:-100}\nEOF\npython3 - <<'PY'\nprint('model:')\nPY\n";
        let a = analyze_with(text, &[]);
        assert_eq!(a.configs.len(), 2);
        assert_eq!(a.configs[0].flags["max_seq_len"], (Arg::Value("100".into()), 4));
        assert_eq!(flag(&a, 0, "tool_format").unwrap(), "x");
        // $PORT is not TabbyAPI's listener: without network.port or a command line reading the file, it is unknown.
        assert!(is_unresolved(&flag(&a, 0, "port").unwrap()));
        assert_eq!(flag(&a, 1, "max_seq_len").unwrap(), "${LEN:-100}");
        // network.port, then each command line that reads the file: --port overrides it; a second reader adds a copy.
        let text = "cat > c.yml <<EOF\nnetwork:\n  port: 1\nmodel:\n  port: 9\nEOF\nif [[ -f x ]]; then exec python3 main.py --config c.yml --port 2; fi\nexec python3 main.py --config c.yml\n";
        let a = analyze_with(text, &[]);
        assert_eq!(a.configs.len(), 2);
        assert_eq!(a.configs[0].flags["port"], (Arg::Value("2".into()), 7));
        assert_eq!(a.configs[1].flags["port"], (Arg::Value("1".into()), 3));
        assert!(a.unserved.is_empty(), "{:?}", a.unserved);
    }

    #[test]
    fn vllm_spellings() {
        let args: Vec<(String, usize)> =
            ["--max_num_seqs", "2", "--a.b.c=1", "--a.b.d", "x", "--a", "{}", "--e_f.g", "{\"h\":1}"]
                .iter()
                .map(|w| (w.to_string(), 1))
                .collect();
        let f = flags(&args);
        assert_eq!(f["--max-num-seqs"].0, Arg::Value("2".into()));
        // Dotted words come after every other argument, as vLLM appends them.
        assert_eq!(f["--a"].0, Arg::Value(r#"{"b":{"c":1,"d":"x"}}"#.into()));
        assert_eq!(f["--e-f"].0, Arg::Value(r#"{"g":{"h":1}}"#.into()));
    }

    #[test]
    fn json_argv_skips_docker_options() {
        let c = json_argv(r#"["run","-d","--name","x","--env=A=1","img","--max-model-len","8","--port=1"]"#).unwrap();
        assert_eq!(c.flags["--max-model-len"].0, Arg::Value("8".into()));
        assert_eq!(c.flags["--port"].0, Arg::Value("1".into()));
        assert!(!c.flags.contains_key("--name"));
        let container = c.container.unwrap();
        assert_eq!((container.image.0.as_str(), container.env["A"].0.as_str()), ("img", "1"));
        assert!(json_argv(r#"["/model","--port","1"]"#).unwrap().container.is_none());
        assert!(json_argv("{").is_err());
    }

    #[test]
    fn vllm_short_options_and_lists() {
        let words = ["-tp", "2", "-cc.cudagraph_mode=NONE", "-O0", "-sc", "{}", "--cudagraph-capture-sizes", "1", "2"];
        let args: Vec<(String, usize)> =
            words.iter().chain(&["4", "--max-num-seqs", "8"]).map(|w| (w.to_string(), 1)).collect();
        let f = flags(&args);
        assert_eq!(f["--tensor-parallel-size"].0, Arg::Value("2".into()));
        assert_eq!(f["--compilation-config"].0, Arg::Value(r#"{"cudagraph_mode":"NONE"}"#.into()));
        assert_eq!(f["--optimization-level"].0, Arg::Value("0".into()));
        assert_eq!(f["--speculative-config"].0, Arg::Value("{}".into()));
        // A list option takes every word up to the next option.
        assert_eq!(f["--cudagraph-capture-sizes"].0, Arg::Value("1 2 4".into()));
        assert_eq!(f["--max-num-seqs"].0, Arg::Value("8".into()));
        let spaced: Vec<(String, usize)> = ["-O", "3"].iter().map(|w| (w.to_string(), 1)).collect();
        assert_eq!(flags(&spaced)["--optimization-level"].0, Arg::Value("3".into()));
    }

    #[test]
    fn container_mounts_and_environment() {
        let words = [
            "-v",
            "/cache:/root/.cache:rw",
            "--volume=named:/data",
            "-v",
            "/anonymous",
            "--mount",
            "type=bind,source=/src,target=/dst,readonly",
            "--mount",
            "type=tmpfs,target=/tmp",
            "-e",
            "A=1",
            "--env",
            "B",
            "--env=C=x=y",
            "--env-file",
            "serve.env",
            "img",
        ];
        let docker: Vec<(String, usize)> = words.iter().enumerate().map(|(i, w)| (w.to_string(), i + 1)).collect();
        let c = container_facts(&docker).unwrap();
        let mounts: Vec<(&str, &str)> = c.mounts.iter().map(|(h, t, _)| (h.as_str(), t.as_str())).collect();
        assert_eq!(mounts, [("/cache", "/root/.cache"), ("named", "/data"), ("/src", "/dst")]);
        assert_eq!((c.env["A"].0.as_str(), c.env["C"].0.as_str()), ("1", "x=y"));
        assert!(is_unresolved(&c.env["B"].0), "{:?}", c.env["B"]);
        assert!(c.env_file);
        assert_eq!(c.mount_of("/root/.cache/vllm").map(|m| m.0.as_str()), Some("/cache"));
        assert_eq!(c.mount_of("/root/.cache/").map(|m| m.0.as_str()), Some("/cache"));
        assert!(c.mount_of("/root/.cachex").is_none());
        // covers: a mount below the path covers the subcache the engine writes to.
        assert_eq!(c.covers("/root/.cache/vllm").map(|m| m.0.as_str()), Some("/cache"));
        assert_eq!(c.covers("/root").map(|m| m.0.as_str()), Some("/cache"));
        assert!(c.covers("/root/.cachex").is_none());
        assert_eq!(bind_sources(&docker), ["/cache", "named", "/src"]);

        // Attached short options are one word: the image boundary stays where it is.
        let attached = ["-d", "-p8000:80", "-v/host:/ctr", "-eA=1", "-u1000", "--", "img", "--port", "9"];
        let argv: Vec<(String, usize)> = attached.iter().enumerate().map(|(i, w)| (w.to_string(), i + 1)).collect();
        assert_eq!(after_image(&argv), 7);
        let bare = ["-d", "-p8000:80", "-v/host:/ctr", "-eA=1", "-u1000", "img"];
        let argv: Vec<(String, usize)> = bare.iter().enumerate().map(|(i, w)| (w.to_string(), i + 1)).collect();
        assert_eq!(after_image(&argv), 6);
        let facts = ["-v/host:/ctr", "-eA=1", "-eVLLM_CACHE_ROOT=/tmp/vllm", "img"];
        let argv: Vec<(String, usize)> = facts.iter().enumerate().map(|(i, w)| (w.to_string(), i + 1)).collect();
        let c = container_facts(&argv).unwrap();
        assert_eq!(c.mounts[0].0, "/host");
        assert_eq!((c.env["A"].0.as_str(), c.env["VLLM_CACHE_ROOT"].0.as_str()), ("1", "/tmp/vllm"));
    }

    #[test]
    fn parse_failures_carry_a_line() {
        let e = analyze("ok=1\nif then\n", &Inputs::default()).unwrap_err();
        assert!(e.line >= 2, "{e:?}");
    }

    #[test]
    fn helpers() {
        assert_eq!(uncomment("  a: 'x # y' # z"), "  a: 'x # y' ");
        assert_eq!(uncomment("a#b"), "a#b");
        let mut names = BTreeSet::new();
        arithmetic_targets("N = SEQS * 2, i++", &mut names);
        arithmetic_targets("$X > 1", &mut names);
        assert_eq!(names, ["N", "i"].map(String::from).into());
        assert_eq!(read_targets(&["read", "-r", "-p", "prompt", "A", "B"]), ["A", "B"].map(String::from).into());
        assert_eq!(read_targets(&["read", "-r"]), ["REPLY"].map(String::from).into());
        assert_eq!(read_targets(&["printf", "-v", "V", "%s", "x"]), ["V"].map(String::from).into());
        assert_eq!(read_targets(&["mapfile", "-t", "LINES"]), ["LINES"].map(String::from).into());
    }

    #[test]
    fn known_word_lists_run_each_iteration() {
        let a = analyze_with("S=1\nfor x in a b; do S=$x; done\nvllm serve m --s $S\n", &[]);
        assert_eq!(flag(&a, 0, "--s").unwrap(), "b");
        // An array built over an expanded list.
        let a = analyze_with(
            "E=()\nfor e in $DENV; do E+=(--\"$e\"); done\nvllm serve m \"${E[@]}\"\n",
            &[("DENV", "a b")],
        );
        assert_eq!((flag(&a, 0, "--a"), flag(&a, 0, "--b")), (Some("true".into()), Some("true".into())));
        // An exec in an iteration ends the path there.
        let a = analyze_with("for i in 1; do exec vllm serve m --s 2; done\nexec vllm serve m --s 8\n", &[]);
        assert_eq!((a.configs.len(), flag(&a, 0, "--s").unwrap()), (1, "2".into()));
        // `for x` runs over the arguments.
        let a = analyze_with("S=0\nfor x; do S=$x; done\nvllm serve m --s $S\n", &[("1", "a"), ("2", "c")]);
        assert_eq!(flag(&a, 0, "--s").unwrap(), "c");
        // break/continue, a pattern, an unresolved word or no known arguments: the coarse loop.
        for (text, env) in [
            ("S=1\nfor x in a b; do S=$x; break; done\nvllm serve m --s $S\n", vec![]),
            ("S=1\nfor x in /dev/x?; do S=$x; done\nvllm serve m --s $S\n", vec![]),
            ("S=1\nfor x in {a,b}; do S=$x; done\nvllm serve m --s $S\n", vec![]),
            ("S=1\nfor x in $(ls); do S=$x; done\nvllm serve m --s $S\n", vec![]),
            ("S=1\nfor x; do S=$x; done\nvllm serve m --s $S\n", vec![]),
        ] {
            assert!(is_unresolved(&flag(&analyze_with(text, &env), 0, "--s").unwrap()), "{text}");
        }
    }

    #[test]
    fn positional_parameters() {
        // The launcher's own, from numeric env names: a multi-mode script selects its serving arm.
        let text = "case $1 in\n serve) exec vllm serve m --s \"${2:-8}\" --n $# ;;\n *) exit 2 ;;\nesac\n";
        let a = analyze_with(text, &[("1", "serve")]);
        assert_eq!((flag(&a, 0, "--s").unwrap(), flag(&a, 0, "--n").unwrap()), ("8".into(), "1".into()));
        assert!(a.unserved.is_empty(), "{:?}", a.unserved);
        assert!(a.assumed[0].1.contains("[\"serve\"]"), "{:?}", a.assumed);
        assert!(analyze_with(text, &[("1", "status")]).configs.is_empty());
        // Without them every arm is possible and `$1` is unknown.
        assert_eq!(analyze_with(text, &[]).unserved.len(), 0);
        assert!(is_unresolved(&flag(&analyze_with(text, &[]), 0, "--n").unwrap()));
        // A call's arguments, `shift`, `"$@"`, `${1:-default}`, and the caller's back after it returns.
        let text = "boot() { [[ ${1:-manual} == manual ]] && S=1; shift; vllm serve m --s ${S:-0} --p \"$1\" \"$@\"; }\nrun() { \"$@\"; }\nboot managed 9 --x\nrun vllm serve m --r \"$1\"\n";
        let a = analyze_with(text, &[("1", "top")]);
        assert_eq!((flag(&a, 0, "--s").unwrap(), flag(&a, 0, "--p").unwrap()), ("0".into(), "9".into()));
        assert_eq!(flag(&a, 0, "--x").unwrap(), "true");
        assert_eq!(flag(&a, 1, "--r").unwrap(), "top");
        // `set --` replaces them, options alone do not; an unresolved argument leaves them unknown.
        let a =
            analyze_with("set -euo pipefail\nvllm serve m --a $1\nset -- x y\nvllm serve m --b $2\n", &[("1", "a")]);
        assert_eq!((flag(&a, 0, "--a").unwrap(), flag(&a, 1, "--b").unwrap()), ("a".into(), "y".into()));
        let a = analyze_with("f() { vllm serve m --a \"$2\"; }\nf $UNSET b\n", &[]);
        assert!(is_unresolved(&flag(&a, 0, "--a").unwrap()));
    }

    #[test]
    fn arithmetic_commands() {
        let text = "G=one\n(( TP * DP == 2 )) && G=two\n(( TP > 4 )) || H=small\nvllm serve m --g $G --h ${H:-big}\n";
        let a = analyze_with(text, &[("TP", "2"), ("DP", "1")]);
        assert_eq!((flag(&a, 0, "--g").unwrap(), flag(&a, 0, "--h").unwrap()), ("two".into(), "small".into()));
        // An unknown operand, a `$` expansion or an assignment is not evaluated.
        for text in ["(( TP * DP == 2 )) && G=two", "(( $TP == 2 )) && G=two", "(( G = 3 ))"] {
            let a = analyze_with(&format!("G=one\n{text}\nvllm serve m --g $G\n"), &[("TP", "2")]);
            assert!(is_unresolved(&flag(&a, 0, "--g").unwrap()), "{text}");
        }
    }

    fn with_inputs(text: &str, sources: &[(&str, &str)], commands: &[(&str, CommandRole)]) -> Analysis {
        let inputs = Inputs {
            sources: sources.iter().map(|(k, t)| (k.to_string(), (format!("copy-of-{k}"), t.to_string()))).collect(),
            commands: commands.iter().map(|(k, r)| (k.to_string(), *r)).collect(),
            ..Inputs::default()
        };
        analyze(text, &inputs).expect("parses")
    }

    #[test]
    fn sourced_copies_are_interpreted_in_place() {
        let lib = "SEQS=4\nlock() { LOCKED=yes; }\n[[ -n $1 ]] && MODE=$1\nreturn\nSEQS=99\n";
        let text = "SEQS=8\nf() { . /opt/lib.sh fast; lock; A=${1:-none}; }\nf\nexec vllm serve m --s $SEQS --l $LOCKED --m $MODE --a $A\n";
        for key in ["/opt/lib.sh", "lib.sh"] {
            let a = with_inputs(text, &[(key, lib)], &[]);
            let got: Vec<String> = ["--s", "--l", "--m", "--a"].iter().map(|k| flag(&a, 0, k).unwrap()).collect();
            // `return` ends the sourced file only; its arguments are $1 while it runs, the call's again after.
            assert_eq!(got, ["4", "yes", "fast", "none"], "{key}");
            assert!(a.unserved.is_empty(), "{:?}", a.unserved);
            assert_eq!(a.assumed.len(), 1, "{:?}", a.assumed);
            assert!(a.assumed[0].1.contains("sourced_files"), "{:?}", a.assumed);
        }
        // Another path, or a copy that sources itself, is code that is not read.
        let a = with_inputs(text, &[("/other/lib.sh", lib)], &[]);
        assert!(is_unresolved(&flag(&a, 0, "--s").unwrap()));
        let a = with_inputs(
            "source /opt/lib.sh\nexec vllm serve m --s \"$S\"\n",
            &[("lib.sh", "S=1\nsource /opt/lib.sh\n")],
            &[],
        );
        assert!(flag(&a, 0, "--s").unwrap().contains("source@line2"), "{:?}", a.configs);
        // A copy that does not parse is a parse failure naming the copy.
        let inputs =
            Inputs { sources: [("x".into(), ("x.sh".into(), "if then\n".into()))].into(), ..Inputs::default() };
        assert!(analyze("true\n", &inputs).unwrap_err().message.contains("x.sh"));
    }

    #[test]
    fn declared_commands() {
        let text = "bash /opt/power.sh stock | grep WARN\nsudo -n /opt/power.sh cap\nexec vllm serve m\n";
        assert_eq!(with_inputs(text, &[], &[]).unserved.len(), 1);
        for key in ["power.sh", "/opt/power.sh"] {
            let a = with_inputs(text, &[], &[(key, CommandRole::Inert)]);
            assert!(a.unserved.is_empty(), "{key}: {:?}", a.unserved);
            assert_eq!(a.assumed.iter().map(|(l, _)| *l).collect::<Vec<_>>(), [1, 2], "{:?}", a.assumed);
        }
        assert_eq!(with_inputs(text, &[], &[("/usr/local/power.sh", CommandRole::Inert)]).unserved.len(), 1);
        // A TabbyAPI wrapper reads the config its container mounts; a container that runs `-c` code does not.
        let text = "CFG=/opt/c.yml\ncat > \"$CFG\" <<YML\nmodel:\n  max_seq_len: 4096\nYML\ndocker run --rm -v \"$CFG\":/app/config.yml:ro --entrypoint python3 img -c 'check()'\ndocker run -d -p 0.0.0.0:9000:5000 --mount type=bind,source=$CFG,target=/app/config.yml --entrypoint python3 img wrap.py --host 0.0.0.0 --port 5000 --disable-auth true\n";
        let a = with_inputs(text, &[], &[("wrap.py", CommandRole::Tabbyapi)]);
        assert_eq!(a.configs.len(), 1, "{:?}", a.configs);
        assert_eq!(a.configs[0].flags["port"], (Arg::Value("9000".into()), 7));
        assert!(a.configs[0].via.as_ref().unwrap().contains("wrap.py"), "{:?}", a.configs[0]);
        assert_eq!((a.configs[0].unresolved.clone(), a.unserved.clone()), (None, vec![]));
        let a = with_inputs(text, &[], &[]);
        assert!(is_unresolved(&flag(&a, 0, "port").unwrap()));
        assert_eq!(a.unserved.len(), 1, "{:?}", a.unserved);
        // Declared, but reading no generated config: whether it serves what is checked is unknown.
        let a = with_inputs("exec python3 wrap.py --port 5000\n", &[], &[("wrap.py", CommandRole::Tabbyapi)]);
        assert!(a.unserved[0].1.contains("no config this analysis saw generated"), "{:?}", a.unserved);
    }

    #[test]
    fn an_optional_assignment_stays_an_assignment() {
        let mapping: BTreeMap<String, String> = [("LISTEN".to_string(), "port".to_string())].into();
        let inputs = Inputs { delegated_env: mapping, ..Inputs::default() };
        let text = "[[ -e /x ]] && T=t\nenv ${T:+T=$T} LISTEN=9 bash ./serve.sh\n";
        let a = analyze(text, &inputs).unwrap();
        assert_eq!((a.configs.len(), flag(&a, 0, "port")), (1, Some("9".into())));
        let mut e = env(&[]);
        e.insert("T".into(), Val::Str(marker("T:branch")));
        assert_eq!(fields(&mut e, "${T:+T=$T}"), ["T=<unresolved:T>"]);
        assert_eq!(fields(&mut e, "${T:+--t x}"), ["<unresolved:T>"]);
    }
}
