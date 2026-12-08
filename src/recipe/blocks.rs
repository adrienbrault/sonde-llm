//! Managed blocks of a recipe README: the lines between `<!-- sonde-llm:<name>:start [key=value ...] -->` and
//! `<!-- sonde-llm:<name>:end -->` belong to sonde-llm (`render --readme` rewrites them); every other line is the
//! author's and is kept byte for byte. A marker is a whole line outside code fences.

/// The block names, in README order.
pub const NAMES: [&str; 3] = ["card", "numbers", "progression"];

/// The `numbers` block's evidence declarations, kept by `render --readme` and checked by `recipe lint`:
/// `receipt=<path from the README>` names the receipt file its numbers come from, `kl=<name>[,<name>...]` the named
/// KL reports that receipt must carry.
pub const RECEIPT_ATTR: &str = "receipt";
pub const KL_ATTR: &str = "kl";

const PREFIX: &str = "<!-- sonde-llm:";
const SUFFIX: &str = "-->";

/// One managed block: its name, the start marker's attributes, and the 0-based line indexes of its two markers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    pub name: String,
    pub attrs: Vec<(String, String)>,
    pub start: usize,
    pub end: usize,
}

impl Block {
    pub fn attr(&self, key: &str) -> Option<&str> {
        self.attrs.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }
}

/// The new content of one block for [`replace`]: its name, the start marker's attributes and the body.
#[derive(Debug, Clone)]
pub struct Update<'a> {
    pub name: &'a str,
    pub attrs: Vec<(&'a str, &'a str)>,
    pub body: String,
}

/// A block whose end marker has not been seen yet.
struct Open {
    name: String,
    attrs: Vec<(String, String)>,
    line: usize,
}

/// A marker problem, at a 1-based line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarkerError {
    pub line: usize,
    pub message: String,
}

/// Whether `line` is a managed-block marker line (well-formed or not).
pub fn is_marker(line: &str) -> bool {
    line.trim().starts_with(PREFIX)
}

/// The start marker line for `name` with `attrs`.
pub fn start_marker(name: &str, attrs: &[(&str, &str)]) -> String {
    let attrs: String = attrs.iter().map(|(k, v)| format!(" {k}={v}")).collect();
    format!("{PREFIX}{name}:start{attrs} {SUFFIX}")
}

pub fn end_marker(name: &str) -> String {
    format!("{PREFIX}{name}:end {SUFFIX}")
}

/// Every block of `text`, in order, or every marker problem: an unknown name or kind, a malformed attribute, a
/// block opened inside another, an end without its start, a name used twice, a start never closed.
pub fn parse(text: &str) -> Result<Vec<Block>, Vec<MarkerError>> {
    let mut blocks = Vec::new();
    let mut errors = Vec::new();
    let mut open: Option<Open> = None;
    let mut fence = false;
    for (i, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.starts_with("```") {
            fence = !fence;
            continue;
        }
        if fence || !t.starts_with(PREFIX) {
            continue;
        }
        let err = |m: String| MarkerError { line: i + 1, message: m };
        let Some(body) = t.strip_prefix(PREFIX).and_then(|b| b.strip_suffix(SUFFIX)) else {
            errors.push(err(format!("a marker line must end with `{SUFFIX}`")));
            continue;
        };
        let mut words = body.split_whitespace();
        let head = words.next().unwrap_or("");
        let Some((name, kind)) = head.split_once(':') else {
            errors.push(err(format!("`{head}` is not `<name>:start` or `<name>:end`")));
            continue;
        };
        if !NAMES.contains(&name) {
            errors.push(err(format!("unknown block `{name}`; the blocks are {NAMES:?}")));
            continue;
        }
        let mut attrs = Vec::new();
        for w in words {
            match w.split_once('=') {
                Some((k, v)) if !k.is_empty() && !v.is_empty() => attrs.push((k.to_string(), v.to_string())),
                _ => errors.push(err(format!("attribute `{w}` is not key=value"))),
            }
        }
        match kind {
            "start" => {
                if let Some(o) = &open {
                    errors.push(err(format!("`{name}` starts inside `{}` (opened at line {})", o.name, o.line + 1)));
                } else if blocks.iter().any(|b: &Block| b.name == name) {
                    errors.push(err(format!("a second `{name}` block")));
                } else {
                    open = Some(Open { name: name.to_string(), attrs, line: i });
                }
            }
            "end" if !attrs.is_empty() => errors.push(err("an end marker takes no attributes".into())),
            "end" => match open.take() {
                Some(o) if o.name == name => blocks.push(Block { name: o.name, attrs: o.attrs, start: o.line, end: i }),
                Some(o) => {
                    errors.push(err(format!("`{name}` ends while `{}` (line {}) is open", o.name, o.line + 1)));
                    open = Some(o);
                }
                None => errors.push(err(format!("`{name}` ends without a start"))),
            },
            other => errors.push(err(format!("`{other}` is neither start nor end"))),
        }
    }
    if let Some(o) = open {
        errors.push(MarkerError { line: o.line + 1, message: format!("`{}` starts and never ends", o.name) });
    }
    if errors.is_empty() { Ok(blocks) } else { Err(errors) }
}

/// `text` with each named block's content replaced by its new body (a blank line on each side) and its start
/// marker rewritten with the given attributes. Lines outside the replaced blocks are unchanged, line endings
/// included; `blocks` must come from [`parse`] of this `text`.
pub fn replace(text: &str, blocks: &[Block], updates: &[Update]) -> String {
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < lines.len() {
        let update = blocks
            .iter()
            .find(|b| b.start == i)
            .and_then(|b| updates.iter().find(|u| u.name == b.name).map(|u| (b, u)));
        let Some((b, Update { name, attrs, body })) = update else {
            out.push_str(lines[i]);
            i += 1;
            continue;
        };
        let eol = if lines[i].ends_with("\r\n") { "\r\n" } else { "\n" };
        out.push_str(&start_marker(name, attrs));
        out.push_str(eol);
        out.push_str(eol);
        for l in body.trim_end_matches('\n').lines() {
            out.push_str(l);
            out.push_str(eol);
        }
        out.push_str(eol);
        // The end marker line keeps its own line ending (or none, at the end of the file).
        let end = lines[b.end];
        let tail = &end[end.trim_end_matches(['\r', '\n']).len()..];
        out.push_str(&end_marker(name));
        out.push_str(tail);
        i = b.end + 1;
    }
    out
}

/// The lines of block `b` between its markers.
pub fn body<'a>(text: &'a str, b: &Block) -> Vec<&'a str> {
    text.lines().skip(b.start + 1).take(b.end - b.start - 1).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const DOC: &str = "# T\n\n<!-- sonde-llm:card:start variant=base -->\nold\n<!-- sonde-llm:card:end -->\n\nprose\n\
                       ```\n<!-- sonde-llm:bogus:start -->\n```\n<!-- sonde-llm:numbers:start -->\n<!-- sonde-llm:numbers:end -->";

    #[test]
    fn blocks_are_found_outside_fences_and_replaced_in_place() {
        let blocks = parse(DOC).unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].attr("variant"), Some("base"));
        assert_eq!(body(DOC, &blocks[0]), ["old"]);
        let out = replace(
            DOC,
            &blocks,
            &[Update { name: "card", attrs: vec![("variant", "lora")], body: "new\nlines".into() }],
        );
        assert!(out.starts_with("# T\n\n<!-- sonde-llm:card:start variant=lora -->\n\nnew\nlines\n\n"));
        assert!(out.ends_with("<!-- sonde-llm:numbers:start -->\n<!-- sonde-llm:numbers:end -->"), "{out}");
        // Idempotent: replacing again with the same body gives the same bytes.
        let again = replace(
            &out,
            &parse(&out).unwrap(),
            &[Update { name: "card", attrs: vec![("variant", "lora")], body: "new\nlines".into() }],
        );
        assert_eq!(again, out);
    }

    #[test]
    fn marker_problems_are_reported_with_their_lines() {
        let bad = "<!-- sonde-llm:card:start -->\n<!-- sonde-llm:numbers:start -->\n<!-- sonde-llm:numbers:end -->\n\
                   <!-- sonde-llm:card:end x=1 -->\n<!-- sonde-llm:chart:start -->\n<!-- sonde-llm:card:start a -->\n";
        let errors = parse(bad).unwrap_err();
        let lines: Vec<usize> = errors.iter().map(|e| e.line).collect();
        assert_eq!(lines, [2, 3, 4, 5, 6, 6, 1], "{errors:?}");
    }
}
