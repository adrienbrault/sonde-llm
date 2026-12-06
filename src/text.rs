//! Text judgements on model output: degeneration, loops, reasoning leaks and evidence redaction.
//!
//! `chained_repeat` is a port of the reviewed loop search of the Python serve-check (thirteen review rounds):
//! Markdown rules, table separators and fence markers, and the terms an arithmetic expression repeats (inside
//! a correct equality, or within a per-answer allowance), are read as opaque words that keep the weight of
//! their words; everything else is searched as written. See the comments on each step.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use fancy_regex::Regex as FRegex;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use sha2::{Digest, Sha256};

use crate::http::Completion;

fn fre(pattern: &str) -> FRegex {
    FRegex::new(pattern).expect("static regex")
}

macro_rules! lazy_re {
    ($name:ident, $pat:expr) => {
        fn $name() -> &'static FRegex {
            static R: OnceLock<FRegex> = OnceLock::new();
            R.get_or_init(|| fre(&$pat))
        }
    };
}

fn found(r: &FRegex, s: &str) -> bool {
    r.is_match(s).unwrap_or(false)
}

lazy_re!(punct_run, r"([^\w\s])\1{15,}");
lazy_re!(short_run, r"(\S{1,12}?)\1{19,}");

/// The words a looping tail is looked for in: a degenerate loop runs to the end of the answer.
const TAIL_WORDS: usize = 64;

/// Degenerate repetition: a long punctuation or short-unit run (`!!!!`), a span repeated back to back (three copies
/// over at least eight words), or four-word phrases seen four times or more covering half of the last 64 words (a loop
/// with a counter, `Step 7: …`, is not back to back). A phrase a coherent answer restates a few times among other words
/// ("The capital of France is Paris. … the capital of France is not London") is none of these.
pub fn repeated(text: &str) -> bool {
    if found(punct_run(), text) || found(short_run(), text) || chained_repeat_with(text, 3, 8).is_some() {
        return true;
    }
    let words: Vec<&str> = text.split_whitespace().collect();
    let tail = &words[words.len().saturating_sub(TAIL_WORDS)..];
    let mut grams: HashMap<[&str; 4], usize> = HashMap::new();
    for w in tail.windows(4) {
        *grams.entry([w[0], w[1], w[2], w[3]]).or_insert(0) += 1;
    }
    let mut covered = vec![false; tail.len()];
    for (i, w) in tail.windows(4).enumerate() {
        if grams[&[w[0], w[1], w[2], w[3]]] >= 4 {
            covered[i..i + 4].iter_mut().for_each(|c| *c = true);
        }
    }
    covered.iter().filter(|c| **c).count() * 2 >= tail.len().max(1) && tail.len() >= 8
}

lazy_re!(leak_re, r"(?i)</?(?:think|thinking|analysis)>|\[/?(?:THINK|ANALYSIS)\]|<\|(?:analysis|thinking)\|>");

/// Reasoning stays in its field: no reasoning tags in content, reasoning present when required, and (when
/// `repeats`) no degenerate repetition in either.
pub fn separated(r: &Completion, required: bool, repeats: bool) -> bool {
    let text = &r.message.content;
    let reasoning = &r.message.reasoning;
    !found(leak_re(), text)
        && (!required || !reasoning.trim().is_empty())
        && !(repeats && (repeated(text) || repeated(reasoning)))
}

fn redact_re() -> &'static regex::Regex {
    static R: OnceLock<regex::Regex> = OnceLock::new();
    R.get_or_init(|| {
        regex::Regex::new(concat!(
            r#"(?:/(?:srv|home|Users|private|var|Volumes|mnt|opt|root|data)/[^\s'"<>,;)\]}]*)"#,
            r#"|(?:\bBearer\s+[^\s'"<>,;]+)"#,
            r"|(?:\bsk-[A-Za-z0-9_-]{8,})",
            r"|(?:[A-Fa-f0-9]{32,})|(?:[A-Za-z0-9+/=_-]{32,})"
        ))
        .unwrap()
    })
}

/// Mask host paths and key-looking strings in anything kept as evidence.
pub fn redact(s: &str) -> String {
    redact_re().replace_all(s, "[redacted]").into_owned()
}

// ---------------------------------------------------------------------------------------------
// chained_repeat
// ---------------------------------------------------------------------------------------------

const NUMBER: &str = r"[$€£]?\d+(?:[.,]\d+)*";
const OPS: &str = r"+\-−*/×xX÷·^";
const TERM_WORDS: usize = 8;
const TERM_LONG: usize = 16;
const TERM_BUDGET: usize = 200;
const TERM_VERIFIED: usize = 200;
const RESULT_WORDS: usize = 8;

fn num_term() -> String {
    format!(r"(?:\(+[-−]\s*)?\(*{NUMBER}\)*")
}

lazy_re!(rule_full, r"^(?:([-*_=~])(?:\s*\1){2,})$");
lazy_re!(table_sep_full, r"^(?:\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?)$");
lazy_re!(fence_start, r"^\s*(?:`{3,8}|~{3,8})");
lazy_re!(
    expr_re,
    format!(
        r"(?:(?<!\S)[-−](?=[\d($€£]))?(?<![\d($€£])(?<!\d[.,]){op}(?:\s*[{OPS}=]\s*(?:[-−]\s*)?{op})+",
        op = num_term()
    )
);
lazy_re!(folded_full, "^⟦([0-9a-f]{12})\\.(\\d+)⟧$");
lazy_re!(open_end, r"[\d)]\s*[+\-−*/×÷·^=]\s*\(*$");
lazy_re!(closed_end, r"[\d)]$");
lazy_re!(goes_on, r"^\s*(?:\(+[-−]\s*)?[$€£(]*\d");
lazy_re!(leads_on, r"^\s*(?:[+=×÷·]\s*(?:\(*[-−]\s*)?|−\s+)[$€£(]*\d");
lazy_re!(tex_ops, r"\\(times|cdot|div)(?![A-Za-z])");
lazy_re!(tex_aligned_eq, r"(?<=[\d)]) ?& ?=");
lazy_re!(row_end, r"\\\\(?:\[[^\]\n]{0,12}\])?$");
lazy_re!(row_lead, r"^(?:(?:&|\\q?quad(?![A-Za-z])|\\[,;:!]|\{\})\s*)+");
lazy_re!(
    tex_rows_env,
    r"(?s)\\begin\{(aligned|alignedat|align\*?|alignat\*?|flalign\*?|split|gathered|gather\*?|multline\*?|eqnarray\*?|array)\}.*?\\end\{\1\}"
);
lazy_re!(tex_row_inline, r"(\\\\(?:\[[^\]\n]{0,12}\])?)[ \t]*(?=[^\s\[])");
lazy_re!(spaced_re, format!(r"([{OPS}=()])"));
lazy_re!(num_grouped, r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$");
lazy_re!(num_comma, r"^\d+,\d+$");
lazy_re!(num_plain, r"^\d+(?:\.\d+)?$");

fn is_op_word(word: &str) -> bool {
    matches!(word, "+" | "-" | "−" | "*" | "/" | "×" | "x" | "X" | "÷" | "·" | "^")
}

/// Replace every match of `re` in `s` with `f(captures)`.
fn replace_with(re: &FRegex, s: &str, mut f: impl FnMut(&fancy_regex::Captures<'_, str>) -> String) -> String {
    let mut out = String::with_capacity(s.len());
    let mut last = 0;
    for caps in re.captures_iter(s) {
        let Ok(caps) = caps else { break };
        let m = caps.get(0).expect("group 0");
        out.push_str(&s[last..m.start()]);
        out.push_str(&f(&caps));
        last = m.end();
    }
    out.push_str(&s[last..]);
    out
}

fn last_chars(s: &str, n: usize) -> &str {
    let count = s.chars().count();
    if count <= n {
        return s;
    }
    let skip = count - n;
    let idx = s.char_indices().nth(skip).map(|(i, _)| i).unwrap_or(0);
    &s[idx..]
}

/// Opaque words standing for exactly this text, one per word it had (`weight` when given).
fn fold(text: &str, shown: &mut HashMap<String, String>, weight: Option<usize>) -> String {
    let plain = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let key = hex::encode(Sha256::digest(plain.as_bytes()))[..12].to_string();
    let n = match weight {
        Some(w) if w > 0 => w,
        _ => plain.split_whitespace().count(),
    }
    .max(1);
    shown.insert(key.clone(), plain);
    let words: Vec<String> = (0..n).map(|i| format!("⟦{key}.{i}⟧")).collect();
    format!(" {} ", words.join(" "))
}

fn unfold(words: &[&str], shown: &HashMap<String, String>) -> String {
    let mut out: Vec<String> = Vec::new();
    for w in words {
        match folded_full().captures(*w).ok().flatten() {
            None => out.push(w.to_string()),
            Some(c) => {
                if &c[2] == "0" || out.is_empty() {
                    out.push(shown.get(&c[1]).cloned().unwrap_or_else(|| w.to_string()));
                }
            }
        }
    }
    out.join(" ")
}

fn markdown_line(line: &str) -> bool {
    let line = line.trim();
    if line.chars().count() > 200 {
        return false;
    }
    if found(rule_full(), line) {
        return line.chars().count() <= 120;
    }
    found(table_sep_full(), line) && line.contains('|')
}

/// Arithmetic wrapped over several lines (or LaTeX rows) back on one line.
fn joined(lines: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for line in lines {
        if let Some(prev) = out.last()
            && !markdown_line(&line)
            && !markdown_line(prev)
        {
            let mut before = prev.trim_end().to_string();
            if let Ok(Some(m)) = row_end().find(last_chars(&before, 20)) {
                let cut = before.len() - (m.end() - m.start());
                before = before[..cut].trim_end().to_string();
            }
            let mut after = line.trim_start();
            if let Ok(Some(m)) = row_lead().find(after) {
                after = &after[m.end()..];
            }
            let tail = last_chars(&before, 48);
            if (found(open_end(), tail) && found(goes_on(), after))
                || (found(closed_end(), tail) && found(leads_on(), after))
            {
                let joined_line = format!("{before} {after}");
                *out.last_mut().expect("nonempty") = joined_line;
                continue;
            }
        }
        out.push(line);
    }
    out
}

/// (start, period, copies) of the first span of `period` words repeated back to back >= `copies` times over
/// at least `min_words` words.
fn chain(words: &[&str], copies: usize, min_words: usize) -> Option<(usize, usize, usize)> {
    let mut vocab: HashMap<&str, usize> = HashMap::new();
    let ids: Vec<usize> = words
        .iter()
        .map(|w| {
            let n = vocab.len();
            *vocab.entry(w).or_insert(n)
        })
        .collect();
    let n = ids.len();
    for p in 1..=(n / copies) {
        let need = ((copies - 1) * p).max(min_words.saturating_sub(p));
        let mut run = 0usize;
        for i in 0..n - p {
            if ids[i] != ids[i + p] {
                run = 0;
                continue;
            }
            run += 1;
            if run >= need {
                let start = i + 1 - run;
                while start + run + p < n && ids[start + run] == ids[start + run + p] {
                    run += 1;
                }
                return Some((start, p, (run + p) / p));
            }
        }
    }
    None
}

fn spaced(text: &str) -> String {
    replace_with(spaced_re(), text, |c| format!(" {} ", &c[1]))
}

fn term(unit: &[&str]) -> bool {
    let last = unit[unit.len() - 1];
    if !is_op_word(last) || is_op_word(unit[0]) || unit.contains(&"=") {
        return false;
    }
    let mut depth: i64 = 0;
    for w in unit {
        depth += (*w == "(") as i64 - (*w == ")") as i64;
        if depth < 0 {
            return false;
        }
    }
    depth == 0
}

fn number(word: &str) -> Option<BigRational> {
    let w = word.trim_start_matches(['$', '€', '£']);
    if w.chars().count() > 30 {
        return None;
    }
    let w = if found(num_grouped(), w) {
        w.replace(',', "")
    } else if found(num_comma(), w) {
        w.replace(',', ".")
    } else if found(num_plain(), w) {
        w.to_string()
    } else {
        return None;
    };
    let (int, frac) = w.split_once('.').unwrap_or((&w, ""));
    let digits = format!("{int}{frac}");
    let n: BigInt = digits.parse().ok()?;
    let d = BigInt::from(10u32).pow(frac.len() as u32);
    Some(BigRational::new(n, d))
}

struct Eval<'a> {
    words: &'a [&'a str],
    pos: usize,
    depth: usize,
}

impl Eval<'_> {
    fn peek(&self) -> Option<&str> {
        self.words.get(self.pos).copied()
    }
    fn take(&mut self) -> Option<&str> {
        let w = self.words.get(self.pos).copied();
        self.pos += 1;
        w
    }
    fn deeper(&mut self) -> Option<()> {
        self.depth += 1;
        (self.depth <= 200).then_some(())
    }
    fn atom(&mut self) -> Option<BigRational> {
        self.deeper()?;
        let w = self.take()?;
        let v = if w != "(" {
            number(w)?
        } else {
            let v = self.total()?;
            if self.take()? != ")" {
                return None;
            }
            v
        };
        self.depth -= 1;
        Some(v)
    }
    fn power(&mut self) -> Option<BigRational> {
        self.deeper()?;
        let mut base = self.atom()?;
        if self.peek() == Some("^") {
            self.take();
            let e = self.power()?;
            if !e.is_integer() || e.is_negative() || e > BigRational::from_integer(64.into()) {
                return None;
            }
            if base.numer().bits() > 512 || base.denom().bits() > 512 {
                return None;
            }
            let exp: u32 = e.to_integer().try_into().ok()?;
            let mut acc = BigRational::one();
            for _ in 0..exp {
                acc *= &base;
            }
            base = acc;
        }
        self.depth -= 1;
        Some(base)
    }
    fn signed(&mut self) -> Option<BigRational> {
        self.deeper()?;
        let v = if matches!(self.peek(), Some("-" | "−")) {
            self.take();
            -self.signed()?
        } else {
            self.power()?
        };
        self.depth -= 1;
        Some(v)
    }
    fn product(&mut self) -> Option<BigRational> {
        let mut v = self.signed()?;
        while let Some(op @ ("*" | "×" | "x" | "X" | "·" | "/" | "÷")) = self.peek() {
            let div = matches!(op, "/" | "÷");
            self.take();
            let r = self.signed()?;
            if div {
                if r.is_zero() {
                    return None;
                }
                v /= r;
            } else {
                v *= r;
            }
        }
        Some(v)
    }
    fn total(&mut self) -> Option<BigRational> {
        self.deeper()?;
        let mut v = self.product()?;
        while let Some(op @ ("+" | "-" | "−")) = self.peek() {
            let add = op == "+";
            self.take();
            let r = self.product()?;
            if add { v += r } else { v -= r }
        }
        self.depth -= 1;
        Some(v)
    }
}

/// The exact value of an arithmetic expression given as words, or None. Nothing is executed.
fn value(words: &[&str]) -> Option<BigRational> {
    if words.is_empty() || words.len() > 400 {
        return None;
    }
    let mut e = Eval { words, pos: 0, depth: 0 };
    let v = e.total()?;
    (e.pos == words.len()).then_some(v)
}

/// words[start..end] is part of a completed, correct equality.
fn verified(words: &[&str], equals: &[usize], start: usize, end: usize) -> bool {
    let k = equals.partition_point(|&e| e < start);
    let lo = if k > 0 { equals[k - 1] + 1 } else { 0 };
    let hi = if k < equals.len() { equals[k] } else { words.len() };
    if hi < end {
        return false;
    }
    let Some(v) = value(&words[lo..hi]) else {
        return false;
    };
    let before: &[&str] = if k > 0 {
        let from = if k > 1 { equals[k - 2] + 1 } else { 0 };
        &words[from..lo - 1]
    } else {
        &[]
    };
    let after: &[&str] = if k < equals.len() {
        let to = if k + 1 < equals.len() { equals[k + 1] } else { words.len() };
        &words[(hi + 1).min(to)..to]
    } else {
        &[]
    };
    [before, after]
        .iter()
        .any(|side| !side.is_empty() && side.len() <= RESULT_WORDS && value(side).as_ref() == Some(&v))
}

fn terms(words: &[&str], budget: &mut usize, shown: &mut HashMap<String, String>, long: bool) -> Vec<String> {
    let equals: Vec<usize> = words.iter().enumerate().filter(|(_, w)| **w == "=").map(|(i, _)| i).collect();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    'outer: while i < words.len() {
        for p in 2..=TERM_LONG {
            if i + p > words.len() {
                break;
            }
            let unit = &words[i..i + p];
            if words.get(i + p..i + 2 * p) != Some(unit) || !term(unit) {
                continue;
            }
            let mut copies = 2;
            while words.get(i + copies * p..i + (copies + 1) * p) == Some(unit) {
                copies += 1;
            }
            let mut aside = (copies - 1) * p;
            if copies * p <= TERM_VERIFIED && verified(words, &equals, i, i + copies * p) {
                aside = 0;
            } else if p > TERM_WORDS && !long {
                continue;
            }
            if aside <= *budget {
                *budget -= aside;
                let label = format!("{} ... (x{copies})", unit.join(" "));
                out.extend(fold(&label, shown, Some(copies * p)).split_whitespace().map(str::to_string));
            } else {
                out.extend(words[i..i + copies * p].iter().map(|w| w.to_string()));
            }
            i += copies * p;
            continue 'outer;
        }
        out.push(words[i].to_string());
        i += 1;
    }
    out
}

fn view(lines: &[String], allowance: usize, long: bool, shown: &mut HashMap<String, String>) -> String {
    let mut budget = allowance;
    let mut arithmetic = |m: &str, shown: &mut HashMap<String, String>| -> String {
        let sp = spaced(m);
        let ws: Vec<&str> = sp.split_whitespace().collect();
        let body = terms(&ws, &mut budget, shown, long).join(" ");
        format!("{}{}{}", if sp.starts_with(' ') { " " } else { "" }, body, if sp.ends_with(' ') { " " } else { "" })
    };
    let mut rendered = Vec::with_capacity(lines.len());
    for line in lines {
        if markdown_line(line) {
            rendered.push(fold(line, shown, None));
            continue;
        }
        let (prefix, rest) = match fence_start().find(line).ok().flatten() {
            Some(m) => (fold(m.as_str(), shown, None), &line[m.end()..]),
            None => (String::new(), line.as_str()),
        };
        let body = replace_with(expr_re(), rest, |c| arithmetic(c.get(0).expect("g0").as_str(), shown));
        rendered.push(format!("{prefix}{body}"));
    }
    rendered.join("\n")
}

/// A loop in a long answer: (span, copies) for a span repeated back to back >= `copies` times over at least
/// `min_words` words, or a long character run; None when there is none.
pub fn chained_repeat_with(text: &str, copies: usize, min_words: usize) -> Option<(String, usize)> {
    let mut shown: HashMap<String, String> = HashMap::new();
    let text = replace_with(tex_ops(), text, |c| match &c[1] {
        "times" => "×".into(),
        "cdot" => "·".into(),
        _ => "÷".into(),
    });
    let text = replace_with(tex_aligned_eq(), &text, |_| " =".into());
    let text = replace_with(tex_rows_env(), &text, |env| {
        replace_with(tex_row_inline(), env.get(0).expect("g0").as_str(), |m| format!("{}\n", &m[1]))
    });
    let lines = joined(text.split('\n').map(str::to_string).collect());
    let bounded = view(&lines, TERM_BUDGET, false, &mut shown);
    for runs in [punct_run(), short_run()] {
        if let Ok(Some(c)) = runs.captures(&bounded) {
            let whole = c.get(0).expect("g0").as_str().chars().count();
            let unit = c.get(1).expect("g1").as_str();
            return Some((unit.to_string(), whole / unit.chars().count().max(1)));
        }
    }
    let even = view(&lines, usize::MAX, true, &mut shown);
    let searched: Vec<&String> = if even != bounded { vec![&bounded, &even] } else { vec![&bounded] };
    for s in searched {
        let words: Vec<&str> = s.split_whitespace().collect();
        if let Some((start, p, n)) = chain(&words, copies, min_words) {
            return Some((unfold(&words[start..start + p], &shown), n));
        }
    }
    None
}

pub fn chained_repeat(text: &str) -> Option<(String, usize)> {
    chained_repeat_with(text, 3, 16)
}

/// Distinct words, for quick vocabulary checks.
pub fn distinct_words(text: &str) -> usize {
    text.split_whitespace().collect::<HashSet<_>>().len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_basics() {
        assert!(repeated("!!!!!!!!!!!!!!!!!!!!!!!!"));
        assert!(repeated("a b c d a b c d a b c d a b c d"));
        assert!(!repeated("The capital of France is Paris."));
    }

    #[test]
    fn a_coherent_answer_that_restates_a_phrase_is_not_a_loop() {
        // A raw continuation of "The capital of France is" that restates the phrase four times in 64 tokens.
        let restated = " Paris. The capital of France is not London. Therefore, the capital of France is not London.\n\n\
                        This is a valid logical deduction. The premises are:\n\n1. The capital of France is Paris.  \n\
                        2. The capital of France is not London.\n\nFrom these, the conclusion \"the capital of France";
        assert!(!repeated(restated));
        // Long prose may use one phrase many times; spread out, it is no loop.
        let prose: String = (0..12)
            .map(|i| {
                format!(
                    "Then step {i} of the plan reads the input and writes a summary for the reviewer, which covers \
                     case {i} with its own numbers {} and {}. ",
                    i * 7,
                    i * 13
                )
            })
            .collect();
        assert!(!repeated(&prose));
    }

    #[test]
    fn true_loops_are_still_caught() {
        assert!(repeated(&"I will check the result again now. ".repeat(4)));
        assert!(repeated("the the the the the the the the"));
        assert!(repeated(&format!("Paris is the capital. {}", "Paris. ".repeat(30))));
        // A counter keeps the loop from repeating back to back; its phrases still fill the tail, short or long.
        let counted: String = (1..=12).map(|i| format!("Step {i}: I will verify the answer. ")).collect();
        assert!(repeated(&format!("Some honest opening words first. {counted}")));
        let long_unit: String =
            (1..=12).map(|i| format!("Step {i}: let me verify the vault code once more. ")).collect();
        assert!(repeated(&format!("Some honest opening words first. {long_unit}")));
        assert!(repeated(&"391 ".repeat(22)));
    }

    #[test]
    fn loops_and_not_loops() {
        let looped = "I will now check the result again. ".repeat(6);
        assert!(chained_repeat(&looped).is_some());
        let prose = "Multiplication is repeated addition. To compute 17 x 23 we can split 23 into 20 and 3. \
                     Then 17 x 20 = 340 and 17 x 3 = 51, so 17 x 23 = 391. This works for any pair of numbers \
                     because multiplication distributes over addition, which is the key property behind the \
                     long multiplication algorithm taught in school.";
        assert!(chained_repeat(prose).is_none());
        let sum = format!("{}23 = 391", "23 + ".repeat(16));
        assert!(chained_repeat(&sum).is_none(), "one correct long sum is not a loop");
        let same_sum = format!("{sum}\n{sum}\n{sum}\n");
        assert!(chained_repeat(&same_sum).is_some(), "the same sum three times is");
        assert!(chained_repeat(&".".repeat(400)).is_some());
        let rules = "Intro text here.\n---\nSection one says something.\n---\nSection two says other things.\n";
        assert!(chained_repeat(rules).is_none());
    }

    #[test]
    fn exact_arithmetic() {
        let w: Vec<&str> = "( 20 + 3 ) * 17".split(' ').collect();
        assert_eq!(value(&w), Some(BigRational::from_integer(391.into())));
        let w: Vec<&str> = "1 / 0".split(' ').collect();
        assert_eq!(value(&w), None);
        assert_eq!(number("1,000"), Some(BigRational::from_integer(1000.into())));
        assert_eq!(number("3,5"), Some(BigRational::new(7.into(), 2.into())));
    }

    #[test]
    fn redaction() {
        assert_eq!(redact("key sk-abcdefghijkl at /home/x/y"), "key [redacted] at [redacted]");
    }
}
