//! Floor cells: Spec-Bench-style prompts, one category after another, each behind a fresh filler prefix so every
//! request pays its own prefill while other streams decode. floor-long adds one cached high-context stream to the
//! busiest mix, the load an agent with a long session puts beside everyone else.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;
use serde_json::{Value, json};

use super::receipt::{Cell, CellKind};
use super::{Plan, bench_request, patient, runner};
use crate::check::Ctx;
use crate::cliff::{self, long_concurrency::long_tokens};
use crate::schema::config_err;
use crate::workload::filler;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BenchPrompt {
    pub category: String,
    pub text: String,
}

impl BenchPrompt {
    fn new(category: &str, text: &str) -> Self {
        BenchPrompt { category: category.into(), text: text.into() }
    }
}

/// One dataset line: Spec-Bench / MT-Bench (`turns`, first turn used) or a single `prompt`. Other fields are ignored.
#[derive(Deserialize)]
struct Line {
    category: String,
    #[serde(default)]
    turns: Option<Vec<String>>,
    #[serde(default)]
    prompt: Option<String>,
}

/// JSONL prompts; blank lines are skipped and any other unusable line is refused with its 1-based number.
pub fn parse_dataset(text: &str) -> Result<Vec<BenchPrompt>, String> {
    let mut out = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        if raw.trim().is_empty() {
            continue;
        }
        let n = i + 1;
        let line: Line = serde_json::from_str(raw).map_err(|e| format!("line {n}: {e}"))?;
        let text = match (line.turns, line.prompt) {
            (Some(turns), _) => turns.into_iter().next(),
            (None, prompt) => prompt,
        };
        let text = text
            .filter(|t| !t.trim().is_empty())
            .ok_or_else(|| format!("line {n}: needs a non-empty \"turns\" list or \"prompt\""))?;
        if line.category.trim().is_empty() {
            return Err(format!("line {n}: empty \"category\""));
        }
        out.push(BenchPrompt { category: line.category, text });
    }
    if out.is_empty() {
        return Err("dataset holds no prompts".into());
    }
    Ok(out)
}

pub fn load_dataset(path: &Path) -> anyhow::Result<Vec<BenchPrompt>> {
    let text = std::fs::read_to_string(path).map_err(|e| config_err(format!("{}: {e}", path.display())))?;
    parse_dataset(&text).map_err(|e| config_err(format!("{}: {e}", path.display())))
}

/// The built-in set: eight categories in the spirit of Spec-Bench, written for sonde-llm.
pub fn builtin() -> Vec<BenchPrompt> {
    const SET: &[(&str, &str)] = &[
        (
            "writing",
            "Write a short welcome note for new members of a community garden, covering watering days and where the \
             tools are kept.",
        ),
        ("writing", "Draft a polite email asking a landlord to repair a leaking kitchen tap, saying when it started."),
        ("writing", "Write an eight-line poem about a lighthouse keeper's last night before the lamp was automated."),
        (
            "writing",
            "Write a candid post-mortem memo explaining why a small neighborhood bakery stopped offering next-day \
             delivery and what it will do instead.",
        ),
        (
            "writing",
            "Describe a quiet train station at dawn from the point of view of a night-shift mechanic heading home, \
             focusing on sound and light.",
        ),
        (
            "writing",
            "Draft a thoughtful letter to a city council arguing for shaded benches and drinking fountains along a \
             busy commuter bike path.",
        ),
        (
            "writing",
            "Write a short essay on why learning to repair everyday objects changes how people value the things they \
             own.",
        ),
        (
            "writing",
            "Write a travel journal entry about getting caught in an unexpected mountain rainstorm and waiting it out \
             in a wooden shelter.",
        ),
        (
            "reasoning",
            "Three friends each own one pet: a cat, a parrot or a tortoise. Ana does not own the cat. Ben owns the \
             tortoise. Who owns which pet? Explain each step.",
        ),
        (
            "reasoning",
            "A train leaves at 09:40 and arrives 2 hours 35 minutes later, after one 10-minute stop. When does it \
             arrive, and for how long is it moving?",
        ),
        (
            "reasoning",
            "Every blue box is heavy and some heavy boxes are fragile. Can we conclude that some blue boxes are \
             fragile? Explain why or why not.",
        ),
        (
            "reasoning",
            "A small ferry carries at most two vehicles per crossing. Five cars and one ambulance wait on the shore; \
             the ambulance must cross first and one car has a flat tire that takes ten minutes to change. Outline an \
             orderly boarding plan and explain the bottleneck.",
        ),
        (
            "reasoning",
            "Two colleagues disagree about whether to rewrite a reliable legacy billing service or wrap it behind a \
             new API. Lay out the strongest argument for each side and the concrete evidence that would settle it.",
        ),
        (
            "reasoning",
            "A town builds a wider bypass road to reduce downtown traffic, yet five years later congestion is just as \
             high. Walk through the causal mechanisms that could explain this outcome.",
        ),
        (
            "reasoning",
            "Four runners finish a race with no ties. Clara finishes ahead of Diego, Elena finishes behind Farouk, \
             and Diego finishes ahead of Farouk. What is the complete finishing order, and which comparison is \
             redundant if you also know Clara beat Elena?",
        ),
        (
            "reasoning",
            "A hospital notices that patients who take a new vitamin supplement recover faster, but the supplement \
             was offered only to patients who requested it. Explain the confounding factors and how to design a fair \
             comparison.",
        ),
        ("math", "Solve for x: 3(x - 4) + 7 = 2x + 9. Show each step."),
        ("math", "What is the sum of all integers from 1 to 250 that are divisible by 7? Show the method."),
        ("math", "A rectangle is three times as long as it is wide and its perimeter is 64 cm. Find its area."),
        (
            "coding",
            "Write a Python function that merges two sorted lists into one sorted list without calling sort(), with \
             a short docstring.",
        ),
        ("coding", "Explain what a race condition is and show a minimal example in Go together with the fix."),
        ("coding", "Write a SQL query that returns each customer's most recent order date and that order's total."),
        (
            "extraction",
            "List every date in this text and what happened on it, as JSON: The library opened on 4 March 2019. Its \
             reading room closed for repairs on 12 August 2021 and reopened on 30 January 2022, the day the new \
             archive wing was dedicated.",
        ),
        (
            "extraction",
            "Extract the product name, price and warranty length as key: value lines: The K2 travel kettle costs \
             49.90 euros and comes with a two-year warranty.",
        ),
        (
            "extraction",
            "Name every person in this paragraph and the organisation they work for: A planner from the city \
             transport office met an engineer from the regional rail company and the director of a cycling charity; \
             the planner, Dana, and the engineer, Omar, agreed to share passenger counts.",
        ),
        ("translation", "Translate into French: The meeting moved to Thursday afternoon because the projector broke."),
        (
            "translation",
            "Translate into Spanish, keeping the informal tone: Hey, can you pick up some bread on your way home? \
             Thanks!",
        ),
        ("translation", "Translate into German: Please keep your ticket until the end of the journey."),
        (
            "summarization",
            "Summarize in two sentences: A small town replaced its streetlights with LED fixtures last year. Energy \
             use for lighting fell by more than half and the savings will repay the project within four years. Some \
             residents found the new light harsh, so the council fitted warmer lamps on residential streets and kept \
             brighter ones on main roads.",
        ),
        (
            "summarization",
            "Give three bullet points summarizing: Remote work changed commuting in many cities. Weekday peak \
             traffic fell, but midday trips grew as people ran errands between calls. Transit companies answered \
             with more off-peak services and fewer rush-hour trains.",
        ),
        (
            "summarization",
            "State the main argument in one sentence: Backups only help if they can be restored. Teams should test \
             restores on a schedule, keep one copy offline, and write the steps down so that someone other than \
             their author can follow them during an outage.",
        ),
        ("qa", "Why does ice float on water?"),
        ("qa", "What is the difference between weather and climate?"),
        ("qa", "How does a vaccine train the immune system?"),
    ];
    SET.iter().map(|(c, t)| BenchPrompt::new(c, t)).collect()
}

/// Default floor categories: open-ended prose and reasoning (lowest draft acceptance, honest worst-case floor).
pub const DEFAULT_FLOOR_CATEGORIES: &[&str] = &["writing", "reasoning"];

/// Filters a prompt set by `bench.floor_categories`.
/// - `None`: keeps [`DEFAULT_FLOOR_CATEGORIES`] when the dataset has any of them, else keeps all prompts.
/// - `Some([])`: keeps all prompts (disables category filtering).
/// - `Some(cats)`: keeps only prompts whose category matches (case-insensitive); errors if none match.
pub fn filter_floor(prompts: Vec<BenchPrompt>, configured: Option<&[String]>) -> Result<Vec<BenchPrompt>, String> {
    match configured {
        Some([]) => Ok(prompts),
        Some(cats) => {
            let kept: Vec<BenchPrompt> =
                prompts.into_iter().filter(|p| cats.iter().any(|c| c.eq_ignore_ascii_case(&p.category))).collect();
            if kept.is_empty() {
                Err(format!("bench.floor_categories {cats:?} matched no prompt in the dataset"))
            } else {
                Ok(kept)
            }
        }
        None => {
            let kept: Vec<BenchPrompt> = prompts
                .iter()
                .filter(|p| DEFAULT_FLOOR_CATEGORIES.iter().any(|c| c.eq_ignore_ascii_case(&p.category)))
                .cloned()
                .collect();
            if kept.is_empty() { Ok(prompts) } else { Ok(kept) }
        }
    }
}

/// `n` prompts taking the categories in turn (sorted by name) and cycling within each, so every category gets an
/// equal share whatever the dataset's order or balance.
pub fn stratified(prompts: &[BenchPrompt], n: usize) -> Vec<&BenchPrompt> {
    let strata = Strata::new(prompts);
    (0..n).filter_map(|i| strata.nth(i)).collect()
}

/// Prompts grouped by category (sorted by name), indexed in [`stratified`] order without an end.
pub(crate) struct Strata<'a>(Vec<Vec<&'a BenchPrompt>>);

impl<'a> Strata<'a> {
    pub fn new(prompts: &'a [BenchPrompt]) -> Self {
        let mut by_cat: BTreeMap<&str, Vec<&BenchPrompt>> = BTreeMap::new();
        for p in prompts {
            by_cat.entry(&p.category).or_default().push(p);
        }
        Strata(by_cat.into_values().collect())
    }

    /// The `i`-th prompt of the stratified sequence; None only without prompts.
    pub fn nth(&self, i: usize) -> Option<&'a BenchPrompt> {
        let cat = self.0.get(i % self.0.len().max(1))?;
        Some(cat[(i / self.0.len()) % cat.len()])
    }
}

pub(crate) const PREFIX_LEAD: &str =
    "Background notes for this session (the request after them does not depend on them):";

/// A floor request: `words` filler words seeded by `seed` (so no other request shares the prefix), then the prompt.
pub(crate) fn floor_message(words: usize, seed: &str, prompt: &str) -> Value {
    let notes = filler(words, seed);
    json!([{"role": "user", "content": format!("{PREFIX_LEAD}\n{notes}\n\n{prompt}")}])
}

fn floor_jobs(ctx: &Ctx, plan: &Plan, n: usize, cell: &str) -> Vec<Value> {
    let words = cliff::words_for(ctx.profile.bench.floor_prefix_tokens, plan.tokens_per_word);
    stratified(&plan.prompts, n)
        .into_iter()
        .enumerate()
        .map(|(i, p)| floor_message(words, &format!("{}-{cell}-{i}", plan.seed), &p.text))
        .collect()
}

pub(crate) async fn floor_cell(ctx: &Ctx, plan: &Plan, c: u32, notes: &mut Vec<String>) -> Cell {
    let cfg = &ctx.profile.bench;
    let configured = if c == 1 { cfg.floor_requests_c1 } else { cfg.floor_requests };
    let id = format!("floor@c{c}");
    // At least one request per slot, so the cell reaches its level.
    let jobs = floor_jobs(ctx, plan, configured.max(c as usize), &id);
    let watch = plan.pressure.start(ctx, notes).await;
    let run = runner::closed_loop(ctx, c as usize, jobs, cfg.floor_max_tokens, None).await;
    let pressure = watch.stop(ctx, &id, notes).await;
    Cell { pressure, ..runner::finish(&id, CellKind::Floor, c, &run, notes) }
}

/// The floor-long stream's prompt tokens at top level `c`, or why the cell is skipped.
pub(crate) fn long_context(ctx: &Ctx, c: u32) -> Result<u64, String> {
    let cfg = &ctx.profile.bench;
    if c < 2 {
        return Err("floor-long: skipped, the top concurrency level leaves no slot beside the long stream".into());
    }
    let Some(win) = cliff::window(ctx) else {
        return Err("floor-long: skipped, served window unknown (no max_model_len from /v1/models); set \
                    context_window or bench.long_ctx_tokens"
            .into());
    };
    let long = long_tokens(cfg.long_ctx_tokens, ctx.profile.cliff.long_fraction, win, cfg.floor_max_tokens);
    if long <= cfg.floor_prefix_tokens * 4 {
        return Err(format!(
            "floor-long: skipped, window {win} leaves no high-context request distinct from the {}-token floor prefix",
            cfg.floor_prefix_tokens
        ));
    }
    Ok(long)
}

/// The top level with one slot always decoding a cached high-context request. Needs the served window to size it.
/// A cell whose long stream finished no request holds no high-context request: that request is one of its errors.
pub(crate) async fn floor_long_cell(ctx: &Ctx, plan: &Plan, notes: &mut Vec<String>) -> Option<Cell> {
    let cfg = &ctx.profile.bench;
    let c = plan.top;
    let long = match long_context(ctx, c) {
        Ok(long) => long,
        Err(skipped) => {
            notes.push(skipped);
            return None;
        }
    };
    let id = format!("floor-long@c{c}");
    let long_prompt = cliff::prompt(cliff::words_for(long, plan.tokens_per_word), &format!("{}-{id}-long", plan.seed));
    // Cold prefill once, outside the timed window, so the long stream decodes from cache like a resumed session.
    let warm = ctx.client.chat_opts(long_prompt.clone(), bench_request(ctx, 1), patient(ctx)).await;
    let jobs = floor_jobs(ctx, plan, cfg.floor_requests.max(c as usize), &id);
    let watch = plan.pressure.start(ctx, notes).await;
    let run = runner::closed_loop(ctx, c as usize - 1, jobs, cfg.floor_max_tokens, Some(long_prompt)).await;
    let pressure = watch.stop(ctx, &id, notes).await;
    let mut cell = Cell { pressure, ..runner::finish(&id, CellKind::FloorLong, c, &run, notes) };
    runner::note_cache_misses(&id, "long request(s)", &run.done[run.background_from..], notes);
    runner::count_warmup(&mut cell, warm, notes);
    Some(cell)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_line_shapes_load() {
        let text = "{\"question_id\": 1, \"category\": \"math\", \"turns\": [\"first\", \"second\"]}\n\n\
                    {\"category\": \"qa\", \"prompt\": \"why\"}\n";
        let p = parse_dataset(text).unwrap();
        assert_eq!(p, vec![BenchPrompt::new("math", "first"), BenchPrompt::new("qa", "why")]);
    }

    #[test]
    fn bad_lines_name_their_line_number() {
        for (text, needle) in [
            ("{\"category\": \"a\", \"prompt\": \"x\"}\nnot json\n", "line 2:"),
            ("\n{\"prompt\": \"x\"}\n", "line 2:"),
            ("{\"category\": \"a\", \"turns\": []}\n", "line 1: needs"),
            ("{\"category\": \"a\"}\n", "line 1: needs"),
            ("{\"category\": \"a\", \"turns\": [3]}\n", "line 1:"),
            ("{\"category\": \" \", \"prompt\": \"x\"}\n", "line 1: empty"),
        ] {
            let e = parse_dataset(text).unwrap_err();
            assert!(e.starts_with(needle), "{text:?}: {e}");
        }
        assert!(parse_dataset("\n\n").is_err());
    }

    #[test]
    fn stratification_alternates_categories() {
        let p = vec![
            BenchPrompt::new("b", "b1"),
            BenchPrompt::new("a", "a1"),
            BenchPrompt::new("a", "a2"),
            BenchPrompt::new("b", "b2"),
            BenchPrompt::new("a", "a3"),
        ];
        let got: Vec<&str> = stratified(&p, 7).iter().map(|p| p.text.as_str()).collect();
        assert_eq!(got, ["a1", "b1", "a2", "b2", "a3", "b1", "a1"]);
    }

    #[test]
    fn builtin_set_covers_eight_categories() {
        let cats: std::collections::BTreeSet<String> = builtin().into_iter().map(|p| p.category).collect();
        assert_eq!(cats.len(), 8);
    }
}
