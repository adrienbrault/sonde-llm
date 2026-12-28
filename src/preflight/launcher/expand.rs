use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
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
pub(super) enum Quote {
    None,
    Double,
    HereDoc,
}

/// Builds the fields of one word.
pub(super) struct Out {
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
pub(super) fn expand(env: &mut Env, raw: &str, mode: Mode) -> Vec<String> {
    let mut out = Out::new(mode, env);
    match word::parse(raw, &options()) {
        Ok(pieces) => walk(env, &pieces, Quote::None, false, &mut out),
        Err(_) => out.bare(&marker("word")),
    }
    out.finish()
}

pub(super) fn scalar(env: &mut Env, raw: &str) -> String {
    expand(env, raw, Mode::Scalar).concat()
}

/// One heredoc line, as an unquoted delimiter expands it.
pub(super) fn heredoc_text(env: &mut Env, raw: &str) -> String {
    let mut out = Out::new(Mode::Scalar, env);
    match word::parse_heredoc(raw, &options()) {
        Ok(pieces) => walk(env, &pieces, Quote::HereDoc, false, &mut out),
        Err(_) => out.bare(&marker("heredoc")),
    }
    out.finish().concat()
}

/// `in_expansion`: the pieces are the word of a `${X:-word}`, so unquoted text splits like an expansion's value.
pub(super) fn walk(env: &mut Env, pieces: &[WordPieceWithSource], q: Quote, in_expansion: bool, out: &mut Out) {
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

pub(super) fn all_elements(p: &WordPiece) -> bool {
    matches!(
        p,
        WordPiece::ParameterExpansion(ParameterExpr::Parameter { parameter, indirect: false })
            if every_element(parameter) == Some(false)
    )
}

/// `${A[@]}`/`$@` (Some(false)) and `${A[*]}`/`$*` (Some(true), concatenated when quoted): a field per element.
pub(super) fn every_element(p: &Parameter) -> Option<bool> {
    match p {
        Parameter::NamedWithAllIndices { concatenate, .. }
        | Parameter::Special(SpecialParameter::AllPositionalParameters { concatenate }) => Some(*concatenate),
        _ => None,
    }
}

/// The common `$'...'` escapes; anything rarer is unresolved rather than guessed.
pub(super) fn ansi_c(s: &str) -> Option<String> {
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

pub(super) enum Lookup {
    Unset,
    Unknown(String),
    Found(Vec<String>),
}

pub(super) fn parameter_name(p: &Parameter) -> String {
    match p {
        Parameter::Named(n)
        | Parameter::NamedWithIndex { name: n, .. }
        | Parameter::NamedWithAllIndices { name: n, .. } => n.clone(),
        Parameter::Positional(_) | Parameter::Special(_) => p.to_string(),
    }
}

/// A name the script never assigned: unset, unless code that was not read may have set it.
pub(super) fn unassigned(env: &Env, name: &str) -> Lookup {
    match env.get(OPAQUE) {
        Some(Val::Str(why)) => Lookup::Unknown(marker(&format!("{name}:{why}"))),
        _ => Lookup::Unset,
    }
}

/// The path's field separators: the default when IFS is unset, None when it is unresolved.
pub(super) fn ifs(env: &Env) -> Option<String> {
    match lookup(env, &Parameter::Named("IFS".into())) {
        Lookup::Unset => Some(" \t\n".into()),
        Lookup::Found(v) if !v.iter().any(|s| is_unresolved(s)) => Some(v.concat()),
        _ => None,
    }
}

pub(super) fn lookup(env: &Env, p: &Parameter) -> Lookup {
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
pub(super) fn is_set(env: &Env, p: &Parameter, t: &ParameterTestType) -> Result<bool, String> {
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

pub(super) fn value(env: &Env, p: &Parameter, q: Quote, out: &mut Out) {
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
pub(super) fn nested(env: &mut Env, raw: Option<&str>, q: Quote, out: &mut Out) {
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

pub(super) fn parameter(env: &mut Env, e: &ParameterExpr, q: Quote, out: &mut Out) {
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
pub(super) fn strip_literal(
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
pub(super) fn substring(
    env: &Env,
    e: &ParameterExpr,
    p: &Parameter,
    offset: &str,
    length: Option<&str>,
    q: Quote,
    out: &mut Out,
) {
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

pub(super) fn expansion_name(e: &ParameterExpr) -> String {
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

pub(super) fn and3(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    match (a, b) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    }
}

pub(super) fn or3(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    match (a, b) {
        (Some(true), _) | (_, Some(true)) => Some(true),
        (Some(false), Some(false)) => Some(false),
        _ => None,
    }
}

pub(super) fn glob_match(value: &str, pattern: &str) -> Option<bool> {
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

pub(super) fn unary(env: &Env, p: &UnaryPredicate, s: &str) -> Option<bool> {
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

pub(super) fn binary(p: &BinaryPredicate, l: &str, r: &str) -> Option<bool> {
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
pub(super) fn extended_test(env: &mut Env, e: &ExtendedTestExpr) -> Option<bool> {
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
pub(super) fn test_command(env: &Env, args: &[String]) -> Option<bool> {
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
pub(super) fn arithmetic(env: &Env, expr: &str) -> Option<i64> {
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

pub(super) static NAME: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[A-Za-z_][A-Za-z0-9_]*").expect("valid regex"));
pub(super) static EXPANSION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\$\{[^}]*\}|\$\([^)]*\)|\$[A-Za-z0-9_#@*?$!-]+").expect("valid regex"));

pub(super) fn is_name(w: &str) -> bool {
    NAME.find(w).is_some_and(|m| m.start() == 0 && m.len() == w.len())
}

/// A `export`/`declare` word that is neither an option nor a plain name (`$(...)`, `"$x"`, `"A=1"`): it may set
/// names this analysis cannot see.
pub(super) fn opaque_word(w: &str) -> bool {
    !w.starts_with('-') && !is_name(w)
}

pub(super) fn assignment_name(a: &Assignment) -> &str {
    match &a.name {
        AssignmentName::VariableName(n) | AssignmentName::ArrayElementName(n, _) => n,
    }
}

/// Names `read`, `mapfile`/`readarray` and `printf -v` write.
pub(super) fn read_targets(words: &[&str]) -> BTreeSet<String> {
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

pub(super) fn arithmetic_targets(expr: &str, out: &mut BTreeSet<String>) {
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
pub(super) struct Reach<'w> {
    pub(super) env: &'w Env,
    pub(super) bodies: &'w [&'w FunctionDefinition],
    pub(super) walked: BTreeSet<*const FunctionDefinition>,
}

impl Reach<'_> {
    /// What `f`'s body may assign; each body is walked once, so recursion ends.
    fn body(&mut self, f: &FunctionDefinition, out: &mut BTreeSet<String>) {
        if self.walked.insert(f) {
            assigned_in_compound(&f.body.0, self, out);
        }
    }
}

pub(super) fn assigned_in_list(list: &CompoundList, fns: &mut Reach, out: &mut BTreeSet<String>) {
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

pub(super) fn assigned_in_command(c: &Command, fns: &mut Reach, out: &mut BTreeSet<String>) {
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

pub(super) fn assigned_in_compound(c: &CompoundCommand, fns: &mut Reach, out: &mut BTreeSet<String>) {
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
pub(super) fn forget(env: &mut Env, given: &BTreeSet<String>, why: &str) {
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
pub(super) fn opaque(env: &mut Env, why: &str) {
    forget(env, &BTreeSet::from([OPAQUE.to_string()]), why);
}

/// Paths that leave an undecided `if`/`case`/`&&`/`||`: a variable that differs between them is unresolved.
pub(super) fn merge(paths: Vec<Env>) -> Env {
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

pub(super) fn assign(env: &mut Env, a: &Assignment) {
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
pub(super) fn save(env: &mut Env, depth: usize, name: &str) -> bool {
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
pub(super) fn restore(env: &mut Env, depth: usize) {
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
