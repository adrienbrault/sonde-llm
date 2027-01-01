//! Copy-pasteable Markdown: the card's headline numbers, every cell's numbers, the gates, determinism, provenance and,
//! given earlier receipts, the progression of the headline numbers. Tables render on GitHub; each paragraph is one
//! line.

use super::card_data::{FLOOR_LABEL, Numbers};
use super::{
    CAPACITY_BOUND, Headline, cell_label, failed_cells, fmt_num, fmt_rate, fmt_secs, hardware_line, measured_on,
    sorted_cells, streams,
};
use crate::bench::receipt::{Cell, CellKind, Credit, Determinism, Receipt, Sweep, fmt_depth};
use crate::release::waiver::{self, Waiver};
use crate::schema::Status;

/// Shown where a value was not measured.
pub(crate) const ABSENT: &str = "—";

/// What each rate means, under the numbers table (no digits, so every number on the page stays a receipt value).
const DEFINITIONS: &str = "Decode p50 and p10 are per-stream rates (tokens after the first over first-to-last frame \
                           time). Decode aggregate sums concurrent stream rates while all streams decode together. \
                           Burst is total generated tokens over cell wall time, including prefill and queueing. \
                           TTFT is time to the first output frame; request time is TTFT p50 plus median generated \
                           tokens over decode p50. Early stops are answers that ended before max tokens.";

/// What the cache-pressure columns mean, when a cell has them (no digits, as above).
const PRESSURE_DEFINITIONS: &str = "Peak KV is the highest KV-cache usage the server's metrics reported while the cell \
                                    ran; preemptions is the growth of its preemption counter from just before the \
                                    cell to just after it. A cell that preempted recomputed the evicted requests \
                                    inside its own time, so its rates read lower at the same step time.";

/// What the Headline rows are (no digits, as above).
const HEADLINE_DEFINITIONS: &str = "One-agent rates are per-stream decode p50 at one stream; the summed rate is the \
                                    decode aggregate of the floor cell with the most streams, and each is its \
                                    per-stream p50. First token is TTFT p50; request time is TTFT p50 plus median \
                                    generated tokens over decode p50.";

/// What a sweep's columns mean (no digits, as above).
const SWEEP_DEFINITIONS: &str = "Each level adds streams to one closed loop without draining it. A level's window \
                                 opens once each of its streams has produced output, plus a settling time, and closes \
                                 once the throughputs of at least three equal batches (each at least one request long) \
                                 settle, or at the maximum window. Throughput is every token emitted inside the window \
                                 over its length, prefill, queueing and resubmission included: what saturates. A \
                                 stream's decode rate is its tokens after each request's first frame over the time \
                                 between its first and last frames inside the window; per-stream p50 and p10 are over \
                                 the level's streams. The decode aggregate is, as in the cells, the sum of the rates of the \
                                 streams decoding together, over the instants when all of them did (none above a \
                                 server's concurrency limit). TTFT covers the requests submitted during the level, to \
                                 their first output frame; one still \
                                 waiting when the sweep stopped counts its wait so far. The knee is set only when the \
                                 curve bent: the highest level that still gained the minimum throughput over every \
                                 lower level without errors, preemptions or a broken floor. The peak is the highest \
                                 throughput. Flags: unsettled (the window closed before its batches settled), \
                                 inconclusive (the gain stayed inside the noise band, so the stop used the point \
                                 estimate), cut (errors, queueing or the budget ended the level early), errors, \
                                 preemptions, refined (measured between two climbed levels after the stop). A sweep \
                                 explores a server; it is not a qualification.";

struct Column {
    header: &'static str,
    value: fn(&Cell) -> Option<String>,
}

/// Every numeric field of a cell, in reading order; a column nobody measured is left out.
const COLUMNS: &[Column] = &[
    Column { header: "Depth", value: |c| c.depth_label() },
    Column { header: "Requests", value: |c| Some(c.requests.to_string()) },
    Column { header: "Errors", value: |c| Some(c.errors.to_string()) },
    Column { header: "Prompt tokens p50", value: |c| c.prompt_tokens_p50.map(|v| fmt_num(v, 0)) },
    Column { header: "Long prompt tokens", value: |c| c.long_prompt_tokens.map(|v| fmt_num(v, 0)) },
    Column { header: "Long stream decode p50 (tok/s)", value: |c| c.long_decode_tok_s_p50.map(fmt_rate) },
    Column { header: "Cached tokens p50", value: |c| c.cached_tokens_p50.map(|v| fmt_num(v, 0)) },
    Column { header: "Max tokens", value: |c| c.max_tokens.map(|v| fmt_num(v as f64, 0)) },
    Column { header: "Generated p50", value: |c| c.gen_tokens_p50.map(|v| fmt_num(v, 0)) },
    Column { header: "Early stops", value: |c| c.max_tokens.map(|_| c.early_stops.to_string()) },
    Column { header: "Decode p50 (tok/s)", value: |c| c.decode_tok_s_p50.map(fmt_rate) },
    Column { header: "Decode p10 (tok/s)", value: |c| c.decode_tok_s_p10.map(fmt_rate) },
    Column { header: "Thinking decode p50 (tok/s)", value: |c| c.thinking_decode_tok_s_p50.map(fmt_rate) },
    Column { header: "Thinking decode p10 (tok/s)", value: |c| c.thinking_decode_tok_s_p10.map(fmt_rate) },
    Column { header: "Decode aggregate (tok/s)", value: |c| c.decode_aggregate_tok_s.map(fmt_rate) },
    Column { header: "Burst, end to end (tok/s)", value: |c| c.burst_tok_s.map(fmt_rate) },
    Column { header: "TTFT p50 (s)", value: |c| c.ttft_s_p50.map(fmt_secs) },
    Column { header: "TTFT p99 (s)", value: |c| c.ttft_s_p99.map(fmt_secs) },
    Column { header: "Request time p50 (s)", value: |c| c.request_time_s_p50().map(fmt_secs) },
    Column { header: "Step p50 (ms)", value: |c| c.step_ms_p50.map(|v| fmt_num(v, 1)) },
    Column { header: "Tokens per step", value: |c| c.tokens_per_step.map(|v| fmt_num(v, 2)) },
    Column { header: "Prefill (tok/s)", value: |c| c.prefill_tok_s.map(fmt_rate) },
    Column { header: "Peak KV (%)", value: |c| c.pressure.as_ref()?.kv_peak_pct.map(|v| fmt_num(v, 1)) },
    Column { header: "Preemptions", value: |c| c.pressure.as_ref()?.preemptions.map(|v| fmt_num(v, 0)) },
];

/// The whole Markdown document for `r`; `history` (other receipts, any order) adds the progression table.
pub fn render(r: &Receipt, history: &[Receipt]) -> String {
    render_with(r, history, &[])
}

/// [`render`] with the waivers that apply to `r`: listed under the lead, their rows marked in the gate table, and the
/// reasons left without them.
pub fn render_with(r: &Receipt, history: &[Receipt], waivers: &[Waiver]) -> String {
    let mut out = vec![format!("## {}", md(&r.recipe.name)), String::new()];
    let screen = match r.mode.as_str() {
        "screen" => " (reduced counts: for comparisons, not for publication)",
        "quick" => " (compact zero-config benchmark, not a full qualification)",
        "sweep" => " (an exploration curve, not a qualification)",
        _ => "",
    };
    out.push(format!("Measured {} with {} in {} mode{screen}.", measured_on(r), md(&r.tool), md(&r.mode)));
    if !waivers.is_empty() {
        let labels: Vec<String> = waivers.iter().map(Waiver::label).collect();
        out.extend(["".into(), format!("**Waived:** {}.", md(&labels.join("; ")))]);
    }
    let why = r.unpublishable_waiving(&waiver::checks(waivers));
    if !why.is_empty() {
        out.extend(["".into(), format!("**Not publishable:** {}.", md(&why.join("; ")))]);
    }
    // The card's numbers, for a README's top; a receipt the card cannot be drawn from has none.
    if let Ok(Some(n)) = Numbers::of(r) {
        out.extend(["".into(), "### Headline".into(), "".into()]);
        out.extend(headline(&n, r));
        out.extend(["".into(), HEADLINE_DEFINITIONS.into()]);
    }
    if let Some(s) = &r.sweep {
        out.extend(["".into(), "### Concurrency sweep".into(), "".into()]);
        out.extend(sweep(s, &r.notes));
        out.extend(["".into(), SWEEP_DEFINITIONS.into()]);
    }
    // A sweep holds no cells: its curve replaces the numbers table.
    if r.sweep.is_none() || !r.cells.is_empty() {
        out.extend(["".into(), "### Numbers".into(), "".into()]);
        out.extend(numbers(r));
        out.extend(["".into(), DEFINITIONS.into()]);
        out.extend(pressure(r));
    }
    out.extend(["".into(), "### Gates".into(), "".into()]);
    out.extend(gates(r, waivers));
    out.extend(["".into(), "### Determinism".into(), "".into(), determinism(r.determinism.as_ref())]);
    let kls = r.named_kl();
    if !kls.is_empty() {
        out.extend(["".into(), "### Logprob divergence".into(), "".into()]);
        out.extend(kl_table(&kls));
        for (name, k) in &kls {
            out.extend(["".into(), format!("**{}.** {}", md(name), kl(k))]);
        }
    }
    out.extend(["".into(), "### Provenance".into(), "".into()]);
    out.extend(provenance(r));
    if !r.recipe.credits.is_empty() {
        out.extend(["".into(), "### Credits".into(), "".into()]);
        out.extend(r.recipe.credits.iter().map(credit_md));
    }
    if !history.is_empty() {
        out.extend(["".into(), "### Progression".into(), "".into()]);
        out.extend(progression(r, history));
    }
    out.push(String::new());
    out.join("\n")
}

/// A recipe README's numbers block: a concise provenance lead and clean collapsed `<details>` tables for
/// decode and prefill (keeping the charts above the fold scannable, with zero redundant vertical tables).
pub(crate) fn readme_numbers(r: &Receipt, receipt_sha8: &str) -> String {
    let date = measured_on(r);
    let mut lead = format!("Measured {date} with {} in {} mode", md(&r.tool), md(&r.mode));
    if let Some(d) = &r.recipe.image_digest {
        lead.push_str(&format!(" on {}", code(&pinned(r.recipe.image.as_deref(), d))));
    }
    lead.push_str(&format!(", variant {}, receipt sha256 {}.", code(r.recipe.variant()), code(receipt_sha8)));
    let mut out = vec![lead];
    let why = r.unpublishable();
    if !why.is_empty() {
        out.extend(["".into(), format!("**Not publishable:** {}.", md(&why.join("; ")))]);
    }
    let kls = r.named_kl();
    if !kls.is_empty() {
        out.push(String::new());
        out.extend(kl_table(&kls));
    }
    let cells = sorted_cells(r);
    let decode_cells: Vec<&&Cell> = cells.iter().filter(|c| c.kind != CellKind::Prefill).collect();
    let prefill_cells: Vec<&&Cell> = cells.iter().filter(|c| c.kind == CellKind::Prefill).collect();
    if !decode_cells.is_empty() {
        out.extend([
            "".into(),
            "<details>".into(),
            format!("<summary>Fresh prompts and cached code full table ({date} UTC)</summary>"),
            "".into(),
            table_row(
                &[
                    "Cell",
                    "Requests",
                    "Decode p50 (tok/s)",
                    "Decode p10 (tok/s)",
                    "Decode aggregate (tok/s)",
                    "Burst (tok/s)",
                    "TTFT p50 / p99 (s)",
                    "Step p50 (ms)",
                ]
                .map(String::from),
            ),
            table_row(&["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"].map(String::from)),
        ]);
        for c in &decode_cells {
            let ttft = match (c.ttft_s_p50, c.ttft_s_p99) {
                (Some(p50), Some(p99)) => format!("{} / {}", fmt_secs(p50), fmt_secs(p99)),
                (Some(p50), None) => fmt_secs(p50),
                _ => ABSENT.into(),
            };
            out.push(table_row(&[
                md(&cell_label(c)),
                c.requests.to_string(),
                c.decode_tok_s_p50.map_or_else(|| ABSENT.into(), fmt_rate),
                c.decode_tok_s_p10.map_or_else(|| ABSENT.into(), fmt_rate),
                c.decode_aggregate_tok_s.map_or_else(|| ABSENT.into(), fmt_rate),
                c.burst_tok_s.map_or_else(|| ABSENT.into(), fmt_rate),
                ttft,
                c.step_ms_p50.map_or_else(|| ABSENT.into(), |v| fmt_num(v, 1)),
            ]));
        }
        out.extend(["".into(), DEFINITIONS.into(), "".into(), "</details>".into()]);
    }
    if !prefill_cells.is_empty() {
        out.extend([
            "".into(),
            "<details>".into(),
            format!("<summary>Prefill and decode at depth full table ({date} UTC)</summary>"),
            "".into(),
            table_row(
                &["Depth", "Prompt tokens", "TTFT p50 (s)", "Prefill (tok/s)", "Decode p50 (tok/s)"].map(String::from),
            ),
            table_row(&["---", "---:", "---:", "---:", "---:"].map(String::from)),
        ]);
        for c in &prefill_cells {
            let depth = c.depth_label().unwrap_or_else(|| md(&cell_label(c)));
            out.push(table_row(&[
                depth,
                c.prompt_tokens_p50.map_or_else(|| ABSENT.into(), |v| fmt_num(v, 0)),
                c.ttft_s_p50.map_or_else(|| ABSENT.into(), fmt_secs),
                c.prefill_tok_s.map_or_else(|| ABSENT.into(), fmt_rate),
                c.decode_tok_s_p50.map_or_else(|| ABSENT.into(), fmt_rate),
            ]));
        }
        out.extend(["".into(), "</details>".into()]);
    }
    if decode_cells.is_empty() && prefill_cells.is_empty() {
        out.extend(["".into(), "<details>".into(), "<summary>Every cell</summary>".into(), "".into()]);
        out.extend(numbers(r));
        out.push(String::new());
        out.push(DEFINITIONS.into());
        out.extend(pressure(r));
        out.extend(["".into(), "</details>".into()]);
    }
    if !r.recipe.credits.is_empty() {
        out.extend(["".into(), "**Credits:**".into(), "".into()]);
        out.extend(r.recipe.credits.iter().map(credit_md));
    }
    out.join("\n")
}

fn table_row(cells: &[String]) -> String {
    format!("| {} |", cells.join(" | "))
}

/// One agent, many agents, prefill and first token, as on the card. A prefill row carries its cell's label: a ramp
/// step that appends to a cached prefix is an append prefill, not a cold one.
fn headline(n: &Numbers, r: &Receipt) -> Vec<String> {
    let agents = |k: u32| if k == 1 { "1 agent".to_string() } else { format!("{k} agents") };
    let tok_s = |v: f64| format!("{} tok/s", fmt_rate(v));
    let many = n.many();
    let bound = |b: bool| if b { CAPACITY_BOUND } else { "" };
    let sel = super::Selection::of(r);
    let mut rows: Vec<[String; 2]> =
        n.one.iter().map(|b| [format!("1 agent · {}{}", b.label, bound(b.bound)), tok_s(b.rate)]).collect();
    if let Some(deep) = sel.floor_deep
        && let Some(rate) = deep.decode_tok_s_p50
    {
        let depth = deep.depth_label().unwrap_or_else(|| "deep".into());
        rows.push([format!("1 agent · deep thinking ({depth}){}", bound(deep.capacity_bound())), tok_s(rate)]);
    }
    if let Some(deep_many) = sel.floor_deep_widest {
        let depth = deep_many.depth_label().unwrap_or_else(|| "deep".into());
        let who = agents(deep_many.concurrency);
        let b = bound(deep_many.capacity_bound());
        if let Some(sum) = deep_many.decode_aggregate_tok_s {
            rows.push([format!("{who} · deep thinking ({depth}), summed{b}"), tok_s(sum)]);
        }
        if let Some(each) = deep_many.decode_tok_s_p50 {
            rows.push([format!("{who} · deep thinking ({depth}), each{b}"), tok_s(each)]);
        }
    }
    rows.push(["1 agent · first token".into(), n.one_ttft.clone()]);
    if let Some(rt) = r
        .cells
        .iter()
        .find(|c| c.kind == CellKind::Floor && !c.id.starts_with("sampled@") && c.concurrency == 1)
        .and_then(Cell::request_time_s_p50)
    {
        rows.push(["1 agent · request time".into(), format!("{} s", fmt_secs(rt))]);
    }
    rows.push([format!("{} · {FLOOR_LABEL}, summed{}", agents(many.agents), bound(many.bound)), tok_s(many.sum)]);
    rows.push([format!("{} · {FLOOR_LABEL}, each{}", agents(many.agents), bound(many.bound)), tok_s(many.each)]);
    rows.push([format!("{} · first token", agents(many.agents)), n.many_ttft.clone()]);
    if let Some(rt) = r
        .cells
        .iter()
        .find(|c| c.kind == CellKind::Floor && !c.id.starts_with("sampled@") && c.concurrency == many.agents)
        .and_then(Cell::request_time_s_p50)
    {
        rows.push([format!("{} · request time", agents(many.agents)), format!("{} s", fmt_secs(rt))]);
    }
    let prefill_cell = |t: u64| {
        r.cells.iter().find(|c| c.kind == CellKind::Prefill && c.prompt_tokens_p50.map(f64::round) == Some(t as f64))
    };
    rows.extend(n.prefill.iter().map(|(t, v)| {
        let label = prefill_cell(*t).map_or_else(|| format!("Cold prefill · {}", fmt_depth(*t)), cell_label);
        [label, tok_s(*v)]
    }));
    let mut out =
        vec![table_row(&["Headline", "Value"].map(String::from)), table_row(&["---", "---:"].map(String::from))];
    out.extend(rows.iter().map(|r| table_row(r)));
    out
}

fn numbers(r: &Receipt) -> Vec<String> {
    let cells = sorted_cells(r);
    let columns: Vec<&Column> = COLUMNS.iter().filter(|col| cells.iter().any(|c| (col.value)(c).is_some())).collect();
    let mut header = vec!["Cell".to_string()];
    header.extend(columns.iter().map(|col| col.header.to_string()));
    let mut align = vec!["---".to_string()];
    align.extend(columns.iter().map(|_| "---:".to_string()));
    let mut out = vec![table_row(&header), table_row(&align)];
    for c in cells {
        let mut row = vec![md(&cell_label(c))];
        row.extend(columns.iter().map(|col| (col.value)(c).unwrap_or_else(|| ABSENT.into())));
        out.push(table_row(&row));
    }
    out
}

/// Under the numbers table, when a cell recorded cache pressure: what its columns mean, then one line per cell that
/// preempted.
fn pressure(r: &Receipt) -> Vec<String> {
    if !r.cells.iter().any(|c| c.pressure.is_some()) {
        return Vec::new();
    }
    let mut out = vec![String::new(), PRESSURE_DEFINITIONS.into()];
    let preempted: Vec<String> = sorted_cells(r)
        .into_iter()
        .filter_map(|c| {
            let p = c.pressure.as_ref()?;
            let n = p.preemptions.filter(|n| *n > 0.0)?;
            let kv = p.kv_peak_pct.map_or_else(String::new, |k| format!(" (KV cache peak {} %)", fmt_num(k, 1)));
            Some(format!(
                "- **{}**: {} preemptions: throughput includes recompute{kv}.",
                md(&cell_label(c)),
                fmt_num(n, 0)
            ))
        })
        .collect();
    if !preempted.is_empty() {
        out.push(String::new());
        out.extend(preempted);
    }
    out
}

/// One row per level by concurrency, then the knee, the peak and why the sweep stopped, then the run's notes.
fn sweep(s: &Sweep, notes: &[String]) -> Vec<String> {
    let header = [
        "Streams",
        "Window (s)",
        "Throughput (tok/s)",
        "Decode aggregate (tok/s)",
        "Per stream p50 (tok/s)",
        "Per stream p10 (tok/s)",
        "TTFT p50 (s)",
        "TTFT p90 (s)",
        "Requests",
        "Errors",
        "Preemptions",
        "Flags",
    ];
    let align = |i: usize| if i == 0 || i == header.len() - 1 { "---" } else { "---:" };
    let mut out = vec![
        table_row(&header.map(String::from)),
        table_row(&(0..header.len()).map(|i| align(i).to_string()).collect::<Vec<_>>()),
    ];
    let opt = |v: Option<f64>, f: fn(f64) -> String| v.map_or_else(|| ABSENT.to_string(), f);
    for l in s.sorted() {
        out.push(table_row(&[
            l.concurrency.to_string(),
            if l.window_s > 0.0 { fmt_num(l.window_s, 1) } else { ABSENT.into() },
            opt(l.throughput_tok_s, fmt_rate),
            opt(l.decode_aggregate_tok_s, fmt_rate),
            opt(l.decode_tok_s_p50, fmt_rate),
            opt(l.decode_tok_s_p10, fmt_rate),
            opt(l.ttft_s_p50, fmt_secs),
            opt(l.ttft_s_p90, fmt_secs),
            l.requests.to_string(),
            l.errors.to_string(),
            opt(l.preemptions, |v| fmt_num(v, 0)),
            s.flags(l).join(", "),
        ]));
    }
    let knee = match (s.knee, s.knee_not_reached_above) {
        (Some(c), _) => streams(c),
        (None, Some(c)) => format!("not reached at c{c}"),
        (None, None) => "none".into(),
    };
    let peak = match s.peak.and_then(|c| Some((c, s.level(c)?.throughput_tok_s?))) {
        Some((c, v)) => format!("{} tok/s throughput at {}", fmt_rate(v), streams(c)),
        None => "none".into(),
    };
    let unconfirmed = if s.stop_confirmed { "" } else { ", **not confirmed** on the final numbers" };
    out.push(String::new());
    out.push(format!("Knee: {knee}. Peak: {peak}. Stopped: {}{unconfirmed} ({}).", s.stop_reason, md(&s.stop_detail)));
    if !notes.is_empty() {
        out.extend(["".into(), "Notes:".into(), "".into()]);
        out.extend(notes.iter().map(|n| format!("- {}", md(n))));
    }
    out
}

fn gates(r: &Receipt, waivers: &[Waiver]) -> Vec<String> {
    if r.gates.is_empty() {
        return vec!["No gate report in this receipt.".into()];
    }
    let mut out: Vec<String> = r
        .gates
        .iter()
        .map(|g| {
            let n = &g.counts;
            format!(
                "- {}: **{}** ({} pass, {} fail, {} warn, {} skip)",
                md(&g.command),
                g.status,
                n.pass,
                n.fail,
                n.warn,
                n.skip
            )
        })
        .collect();
    out.push(String::new());
    let flagged: Vec<String> = r
        .gates
        .iter()
        .flat_map(|g| g.rows.iter().map(move |row| (g, row)))
        .filter(|(_, row)| row.status != Status::Pass)
        .map(|(g, row)| {
            let check = format!("{}/{}", row.layer, row.id);
            let status = match waivers.iter().find(|w| w.check == check && w.status() == row.status) {
                Some(w) if matches!(row.status, Status::Fail | Status::Warn) => {
                    format!("{}, waived: {}", row.status, md(&w.reason))
                }
                _ => row.status.to_string(),
            };
            table_row(&[md(&g.command), md(&row.layer), md(&row.id), md(&row.need), status])
        })
        .collect();
    if flagged.is_empty() {
        out.push("Every gate row passed.".into());
    } else {
        out.push(table_row(&["Gate", "Layer", "Check", "Need", "Status"].map(String::from)));
        out.push(table_row(&["---"; 5].map(String::from)));
        out.extend(flagged);
    }
    out
}

fn determinism(d: Option<&Determinism>) -> String {
    let Some(d) = d else {
        return "Not measured in this run.".into();
    };
    let repeat = if d.repeat_identical {
        "The same greedy request gave identical output twice in this run"
    } else {
        "The same greedy request gave **different** output on repeat in this run"
    };
    let evidence = match d.evidence.as_str() {
        "token_ids" => "token IDs".to_string(),
        other => md(other),
    };
    let reference = match (&d.reference, d.matches_reference) {
        (Some(_), Some(true)) => "It matches the reference digest.".to_string(),
        (Some(reference), Some(false)) => format!("It **differs** from the reference {}.", code(reference)),
        (Some(reference), None) => {
            format!("The reference {} names other evidence, so it was not compared.", code(reference))
        }
        (None, _) => "No reference digest was given.".to_string(),
    };
    let advisory = d.advisory.as_ref().map_or_else(String::new, |r| {
        format!(" The profile declares greedy determinism advisory on this engine: {}.", md(r))
    });
    format!("{repeat} (compared by {evidence}, digest {}). {reference}{advisory}", code(&d.digest))
}

fn provenance(r: &Receipt) -> Vec<String> {
    let mut out = vec![
        format!("- Tool: {}", md(&r.tool)),
        format!("- Created: {}", code(&r.created_utc)),
        format!("- Model: {}", md(&r.recipe.model)),
    ];
    out.extend(r.recipe.engine.as_ref().map(|e| format!("- Engine: {}", md(e))));
    out.extend(r.recipe.max_model_len.map(|n| format!("- Max context: {} tokens", fmt_num(n as f64, 0))));
    out.extend(r.recipe.image.as_ref().map(|i| format!("- Image: {}", code(i))));
    out.extend(
        r.recipe.image_digest.as_ref().map(|d| format!("- Digest: {}", code(&pinned(r.recipe.image.as_deref(), d)))),
    );
    let hardware = hardware_line(r);
    if !hardware.is_empty() {
        out.push(format!("- Hardware: {}", md(&hardware)));
    }
    if let Some(v) = &r.vision {
        let cached = v.cached_tokens.map(|c| format!(", {} cached tokens", fmt_num(c as f64, 0))).unwrap_or_default();
        out.push(format!(
            "- Vision ingestion ({} × {}×{}): cold {:.2} s TTFT ({:.0} ms/img), warm {:.2} s TTFT ({:.0} ms/img{cached})",
            v.images, v.width, v.height, v.cold_ttft_s, v.cold_ms_per_image, v.warm_ttft_s, v.warm_ms_per_image
        ));
    }
    out
}

/// Escaped Markdown bullet for one [`Credit`], keeping untrusted text inert.
fn credit_md(c: &Credit) -> String {
    let author = md(&c.author);
    let who = match &c.repo {
        Some(r) if r.starts_with("http://") || r.starts_with("https://") => {
            let url = r.replace([' ', '(', ')', '<', '>', '\n', '\r'], "");
            format!("[{author}]({url})")
        }
        Some(r) => format!("{author} ({})", code(r)),
        None => author,
    };
    let kind = c.kind.as_deref().map(|k| format!(" [{}]", md(k))).unwrap_or_default();
    let commit = c
        .commit
        .as_deref()
        .map(|s| {
            let short: String = s.chars().take(12).collect();
            format!(" @ {}", code(&short))
        })
        .unwrap_or_default();
    format!("- {who}{kind}{commit}: {}", md(&c.what))
}

/// `repo@sha256:…` for `docker pull`: the image reference with its tag swapped for the measured digest.
fn pinned(image: Option<&str>, digest: &str) -> String {
    let Some(image) = image else {
        return digest.to_string();
    };
    format!("{}@{digest}", split_tag(image).0)
}

/// An image reference without its digest, split into the repository and its tag, if it has one.
pub(crate) fn split_tag(image: &str) -> (&str, Option<&str>) {
    let repo = image.split_once('@').map_or(image, |(repo, _)| repo);
    // A colon after the last slash starts a tag; one before it belongs to a registry port.
    match (repo.rfind(':'), repo.rfind('/')) {
        (Some(colon), slash) if slash.is_none_or(|s| colon > s) => (&repo[..colon], Some(&repo[colon + 1..])),
        _ => (repo, None),
    }
}

fn progression(r: &Receipt, history: &[Receipt]) -> Vec<String> {
    let mut runs: Vec<(&Receipt, bool)> = history.iter().filter(|h| *h != r).map(|h| (h, false)).collect();
    runs.push((r, true));
    runs.sort_by_key(|(run, _)| chrono::DateTime::parse_from_rfc3339(&run.created_utc).ok());
    let mut out = vec![
        "Headline numbers per measurement; this run in bold.".to_string(),
        String::new(),
        table_row(
            &[
                "Measured",
                "Mode",
                "Ceiling · 1 stream (tok/s)",
                "Ceiling decode aggregate (tok/s)",
                "Floor decode aggregate (tok/s)",
                "Cold prefill (tok/s)",
                "Failed requests",
                "Gates",
            ]
            .map(String::from),
        ),
        table_row(&["---", "---", "---:", "---:", "---:", "---:", "---", "---"].map(String::from)),
    ];
    let bound = |b: bool| if b { " (capacity-bound)" } else { "" };
    let rate = |v: Option<f64>| v.map_or_else(|| ABSENT.to_string(), fmt_rate);
    let widest = |v: Option<(u32, f64)>| {
        v.map_or_else(|| ABSENT.to_string(), |(n, v)| format!("{} ({})", fmt_rate(v), streams(n)))
    };
    for (run, current) in runs {
        let h = Headline::of(run);
        let date = if current { format!("**{}**", md(measured_on(run))) } else { md(measured_on(run)) };
        let failed = failed_cells(run);
        out.push(table_row(&[
            date,
            md(&run.mode),
            format!("{}{}", rate(h.ceiling_decode_c1), bound(h.ceiling_decode_c1_bound)),
            format!("{}{}", widest(h.ceiling_decode_aggregate), bound(h.ceiling_decode_aggregate_bound)),
            format!("{}{}", widest(h.floor_decode_aggregate), bound(h.floor_decode_aggregate_bound)),
            format!("{}{}", rate(h.cold_prefill), bound(h.cold_prefill_bound)),
            if failed.is_empty() { "none".into() } else { md(&failed.join("; ")) },
            h.gate.map_or_else(|| ABSENT.to_string(), |s| s.to_string()),
        ]));
    }
    out
}

/// Receipt text as inert Markdown: HTML-significant characters become entities, Markdown punctuation is
/// backslash-escaped (including `|`, so a value never splits a table cell), and line breaks become spaces.
pub(crate) fn md(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '\n' | '\r' => out.push(' '),
            '\\' | '`' | '*' | '_' | '[' | ']' | '|' | '#' | '~' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

/// One row per named KL report (`bench --kl-report NAME=PATH`): the reference, mean KL, top-1 agreement and how it was
/// judged; a raw-tier report's row is lab-only, without its numbers.
fn kl_table(kls: &[(&str, &crate::kl::KlSummary)]) -> Vec<String> {
    let mut out = vec![
        table_row(&["KL report", "Reference", "Mean KL (nats)", "Top-1 agreement", "Status"].map(String::from)),
        table_row(&["---", "---", "---:", "---:", "---"].map(String::from)),
    ];
    for (name, k) in kls {
        let reference = match &k.reference_label {
            Some(l) => format!("{} ({})", md(&k.reference_model), md(l)),
            None => md(&k.reference_model),
        };
        if crate::session::is_raw(k.text_tier) {
            out.push(table_row(&[md(name), reference, "—".into(), "—".into(), RAW_KL.into()]));
            continue;
        }
        let judged = k.thresholds.is_judged();
        let status = match (judged, k.status) {
            (true, s) => s.to_string(),
            (false, Status::Pass) => "measured, not judged".into(),
            (false, s) => format!("{s}, not judged"),
        };
        out.push(table_row(&[
            md(name),
            reference,
            format!("{:.4}", k.mean_kl),
            format!("{:.2} %", k.top1_agreement * 100.0),
            status,
        ]));
    }
    out
}

/// How a raw-tier KL report reads on a rendered page: KL measured on a private corpus is never published.
const RAW_KL: &str = "lab-only (raw tier)";

/// `bench --kl-report`: the served model's teacher-forced divergence from its reference.
fn kl(k: &crate::kl::KlSummary) -> String {
    let side = |m: &str, l: &Option<String>| match l {
        Some(l) => format!("{} ({})", code(m), md(l)),
        None => code(m),
    };
    if crate::session::is_raw(k.text_tier) {
        return format!(
            "Teacher-forced against {} on a private corpus: {RAW_KL}, no number is rendered.",
            side(&k.reference_model, &k.reference_label)
        );
    }
    let tv_part = match (k.mean_tv, k.mean_tv_upper, k.cvar10_tv, k.cvar1_tv) {
        (Some(tv), Some(hi), Some(c10), Some(c1)) if (hi - tv) >= 0.0005 => format!(
            ", mean TV {:.2}–{:.2} % (CVaR 10% {:.2} %, CVaR 1% {:.2} %)",
            tv * 100.0,
            hi * 100.0,
            c10 * 100.0,
            c1 * 100.0
        ),
        (Some(tv), _, Some(c10), Some(c1)) => {
            format!(", mean TV {:.2} % (CVaR 10% {:.2} %, CVaR 1% {:.2} %)", tv * 100.0, c10 * 100.0, c1 * 100.0)
        }
        (Some(tv), Some(hi), _, _) if (hi - tv) >= 0.0005 => {
            format!(", mean TV {:.2}–{:.2} %", tv * 100.0, hi * 100.0)
        }
        (Some(tv), _, _, _) => format!(", mean TV {:.2} %", tv * 100.0),
        _ => String::new(),
    };
    let delta = k.mean_abs_delta_logprob.map_or_else(String::new, |d| format!(", mean |Δ logprob| {d:.4}"));
    let limits: Vec<String> = [
        k.thresholds.max_kl.map(|m| format!("mean KL at most {m}")),
        k.thresholds.min_top1.map(|m| format!("top-1 agreement at least {:.2} %", m * 100.0)),
        k.thresholds.max_tv.map(|m| format!("mean TV at most {:.2} %", m * 100.0)),
        k.thresholds.max_cvar1_tv.map(|m| format!("CVaR 1 % TV at most {:.2} %", m * 100.0)),
    ]
    .into_iter()
    .flatten()
    .collect();
    let judged = if limits.is_empty() {
        "measured, not judged (no thresholds)".to_string()
    } else {
        format!("**{}** against {}", k.status, limits.join(" and "))
    };
    let gaps =
        if k.uncovered > 0 { format!(" ({} more without logprobs on a side)", k.uncovered) } else { String::new() };
    format!(
        "Teacher-forced on {} corpus positions{gaps} against {}: mean KL {:.4} nats (p95 {:.4}), top-1 agreement \
         {:.2} %, top-5 {:.2} %{tv_part}{delta}; {judged}. Measured on {}, corpus {}.",
        k.positions,
        side(&k.reference_model, &k.reference_label),
        k.mean_kl,
        k.p95_kl,
        k.top1_agreement * 100.0,
        k.top5_agreement * 100.0,
        side(&k.candidate_model, &k.candidate_label),
        code(&k.corpus_sha256)
    )
}

/// Inline code that survives backticks in the value (CommonMark: a longer fence, padded with spaces).
fn code(s: &str) -> String {
    let s = s.replace(['\n', '\r'], " ");
    let longest = s.split(|c| c != '`').map(str::len).max().unwrap_or(0);
    let fence = "`".repeat(longest + 1);
    let pad = if s.starts_with('`') || s.ends_with('`') { " " } else { "" };
    format!("{fence}{pad}{s}{pad}{fence}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_advisory_fork_is_shown_with_its_reason() {
        let d = Determinism {
            digest: "token_ids:sha256:ab".into(),
            evidence: "token_ids".into(),
            repeat_identical: false,
            reference: None,
            matches_reference: None,
            advisory: Some("kernels not batch-invariant".into()),
            divergence: None,
        };
        let text = determinism(Some(&d));
        assert!(text.contains("**different**") && text.contains("advisory on this engine: kernels"), "{text}");
        assert!(!determinism(Some(&Determinism { advisory: None, ..d })).contains("advisory"));
    }

    #[test]
    fn a_kl_summary_reads_as_one_paragraph() {
        let k = crate::kl::KlSummary {
            status: crate::schema::Status::Pass,
            reference_model: "ref-bf16".into(),
            reference_label: None,
            candidate_model: "cand-q4".into(),
            candidate_label: Some("4-bit <weights>".into()),
            candidate_image_digest: None,
            corpus_sha256: "sha256:ab".into(),
            top_logprobs: 20,
            thresholds: crate::kl::Thresholds { max_kl: Some(0.05), ..Default::default() },
            positions: 1800,
            uncovered: 0,
            mean_kl: 0.0123,
            p95_kl: 0.05,
            mean_tv: None,
            mean_tv_upper: None,
            cvar10_tv: None,
            cvar10_tv_upper: None,
            cvar1_tv: None,
            cvar1_tv_upper: None,
            answer_nats: None,
            mean_retained_mass: None,
            mean_tv_tail_bound: None,
            top1_agreement: 0.971,
            top5_agreement: 0.93,
            mean_abs_delta_logprob: Some(0.04),
            high_conf_positions: None,
            high_conf_flips: None,
            margin_conf_positions: None,
            margin_conf_flips: None,
            scored_items: None,
            greedy_preserved_items: None,
            confidence_assessed_items: None,
            confidence_preserved_items: None,
            delta_nll: None,
            exact_vocab: None,
            text_tier: None,
        };
        let text = kl(&k);
        assert!(text.contains("mean KL 0.0123 nats (p95 0.0500), top-1 agreement 97.10 %"), "{text}");
        assert!(
            text.contains("**PASS** against mean KL at most 0.05") && text.contains("4-bit &lt;weights&gt;"),
            "{text}"
        );
        let unjudged = kl(&crate::kl::KlSummary { thresholds: crate::kl::Thresholds::default(), ..k.clone() });
        assert!(unjudged.contains("measured, not judged") && !unjudged.contains("PASS"), "{unjudged}");

        // A receipt with named reports renders one row each, in the README block and the receipt page alike.
        let mut r: Receipt = serde_json::from_str(include_str!("../../tests/fixtures/sample_receipt.json")).unwrap();
        let bf16 = crate::kl::NamedKl { name: "bf16".into(), summary: k.clone() };
        let kv = crate::kl::NamedKl {
            name: "bf16-kv".into(),
            summary: crate::kl::KlSummary {
                thresholds: crate::kl::Thresholds::default(),
                status: Status::Warn,
                mean_kl: 0.0456,
                ..k.clone()
            },
        };
        r.kl_reports = vec![bf16, kv];
        r.validate().unwrap();
        for text in [readme_numbers(&r, "0123abcd"), render(&r, &[])] {
            assert!(text.contains("| KL report | Reference | Mean KL (nats) | Top-1 agreement | Status |"), "{text}");
            assert!(text.contains("| bf16 | ref-bf16 | 0.0123 | 97.10 % | PASS |"), "{text}");
            assert!(text.contains("| bf16-kv | ref-bf16 | 0.0456 | 97.10 % | WARN, not judged |"), "{text}");
        }
        assert!(render(&r, &[]).contains("**bf16-kv.** Teacher-forced"));
        // An older receipt's single `kl` reads as one report named `kl`.
        let mut old = serde_json::to_value(&r).unwrap();
        old.as_object_mut().unwrap().remove("kl_reports");
        old["kl"] = serde_json::to_value(&k).unwrap();
        let old: Receipt = serde_json::from_value(old).unwrap();
        assert_eq!(old.named_kl(), [(crate::kl::DEFAULT_KL_NAME, &k)]);
        assert!(readme_numbers(&old, "0123abcd").contains("| kl | ref-bf16 | 0.0123 | 97.10 % | PASS |"));
        // Two reports under one name, or both forms at once, do not validate.
        let mut dup = r.clone();
        dup.kl_reports[1].name = "bf16".into();
        assert!(dup.validate().unwrap_err().contains("attached twice"));
        let mut both = r.clone();
        both.kl = Some(k);
        assert!(both.validate().unwrap_err().contains("not both"));
    }

    #[test]
    fn untrusted_text_stays_inert() {
        assert_eq!(md("a <b>&\"x\" | *y*"), "a &lt;b&gt;&amp;\"x\" \\| \\*y\\*");
        assert_eq!(code("plain"), "`plain`");
        assert_eq!(code("a`b"), "``a`b``");
        assert_eq!(code("`edge"), "`` `edge ``");
    }

    #[test]
    fn digest_replaces_the_tag() {
        let d = "sha256:ab";
        assert_eq!(pinned(Some("ghcr.io/org/r:2026-12-03"), d), "ghcr.io/org/r@sha256:ab");
        assert_eq!(pinned(Some("localhost:5000/r"), d), "localhost:5000/r@sha256:ab");
        assert_eq!(pinned(Some("r@sha256:old"), d), "r@sha256:ab");
        assert_eq!(pinned(None, d), "sha256:ab");
        assert_eq!(split_tag("localhost:5000/r:v1@sha256:ab"), ("localhost:5000/r", Some("v1")));
        assert_eq!(split_tag("localhost:5000/r"), ("localhost:5000/r", None));
    }

    #[test]
    fn credits_render_in_recipe_and_readme_only_when_present() {
        let mut r: Receipt = serde_json::from_str(include_str!("../../tests/fixtures/sample_receipt.json")).unwrap();
        assert!(!render(&r, &[]).contains("### Credits"));
        assert!(!readme_numbers(&r, "0123abcd").contains("**Credits:**"));
        r.recipe.credits.push(Credit {
            author: "@alice".into(),
            repo: Some("https://example.invalid/alice/trick".into()),
            commit: Some("0123456789abcdef".into()),
            kind: Some("adapted".into()),
            what: "fused warp dequant".into(),
        });
        let full = render(&r, &[]);
        let block = readme_numbers(&r, "0123abcd");
        assert!(
            full.contains("### Credits") && full.contains("[@alice](https://example.invalid/alice/trick)"),
            "{full}"
        );
        assert!(block.contains("**Credits:**") && block.contains("fused warp dequant"), "{block}");
    }
}
