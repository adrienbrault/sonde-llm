//! Receipts to publishable artefacts: SVG charts (light and dark), a PNG recipe card, Markdown tables, the data of
//! a recipe-cards card, and a multi-arm comparison report.
//!
//! Every artefact is a pure function of validated receipts. The same receipt gives the same bytes on every run (no
//! clock, no random ids, no map iteration order), and every number on a page is formatted from a receipt field.

pub mod card;
pub mod card_data;
pub mod charts;
pub mod compare;
pub mod history;
pub mod history_chart;
pub mod kl_card;
pub mod markdown;
pub mod qualify_report;
pub mod quant_card;
pub mod readme;

use std::path::{Path, PathBuf};

use anyhow::{Context, anyhow};
use skrifa::instance::{LocationRef, Size};
use skrifa::{FontRef, GlyphId, MetadataProvider};
use svg::Node;
use svg::node::element::Element;
use svg::node::{Text as TextNode, Value};

use crate::bench::receipt::{Cell, CellKind, Receipt};
use crate::schema::Status;

/// DejaVu Sans (Bitstream Vera licence, `assets/fonts/LICENSE-DejaVu.txt`). Embedded so the card renders the same
/// on a machine with no fonts installed, and used for every layout measurement.
pub const FONT: &[u8] = include_bytes!("../../assets/fonts/DejaVuSans.ttf");
pub const FONT_FAMILY: &str = "DejaVu Sans";
pub const MARKDOWN_FILE: &str = "recipe.md";

/// One rendered file: its name inside the output directory and its bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct Artefact {
    pub file_name: String,
    pub bytes: Vec<u8>,
}

/// Provenance every chart SVG's root carries: the tool build that drew it and the sha256 of the receipt file whose
/// bytes it drew. The attribute names and formats are the contract `recipe lint` reads; do not change them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stamp {
    pub build: String,
    /// `sha256:<64 hex>`, the receipt file's bytes.
    pub receipt_sha256: String,
}

impl Stamp {
    /// The stamp of `receipt_bytes` drawn by `build`.
    pub fn of(build: impl Into<String>, receipt_bytes: &[u8]) -> Self {
        use sha2::{Digest, Sha256};
        Stamp { build: build.into(), receipt_sha256: format!("sha256:{}", hex::encode(Sha256::digest(receipt_bytes))) }
    }
}

/// Every artefact for `receipt`, in a fixed order, without touching the disk. `history` adds a progression table to
/// the Markdown. Charts are dark slate by default and carry `stamp`. Refuses any receipt that fails validation.
pub fn artefacts(receipt: &Receipt, history: &[Receipt], stamp: &Stamp) -> anyhow::Result<Vec<Artefact>> {
    artefacts_with(receipt, history, &[], ThemeChoice::default(), stamp)
}

/// [`artefacts`] with the waivers that apply to `receipt` shown on the card and in the Markdown, and the theme the
/// canonical chart files use.
pub fn artefacts_with(
    receipt: &Receipt,
    history: &[Receipt],
    waivers: &[crate::release::waiver::Waiver],
    theme: ThemeChoice,
    stamp: &Stamp,
) -> anyhow::Result<Vec<Artefact>> {
    check(receipt).context("receipt")?;
    for (i, r) in history.iter().enumerate() {
        check(r).with_context(|| format!("history receipt {}", i + 1))?;
    }
    let mut out: Vec<Artefact> = charts::all(receipt, theme, stamp)
        .into_iter()
        .map(|(file_name, svg)| Artefact { file_name, bytes: svg.into_bytes() })
        .collect();
    // The card advertises a recipe's headline numbers; a sweep has none and is never published.
    if receipt.sweep.is_none() {
        let png = card::png_with_theme(receipt, waivers, theme)?;
        out.push(Artefact { file_name: card::file_name(&png), bytes: png });
    }
    let md = markdown::render_with(receipt, history, waivers);
    out.push(Artefact { file_name: MARKDOWN_FILE.into(), bytes: md.into_bytes() });
    Ok(out)
}

/// Writes every artefact into `out_dir` (created if missing) and returns their paths. Nothing is written when a
/// receipt is refused.
pub fn render_all(
    receipt: &Receipt,
    history: &[Receipt],
    stamp: &Stamp,
    out_dir: &Path,
) -> anyhow::Result<Vec<PathBuf>> {
    write_all(&artefacts(receipt, history, stamp)?, out_dir)
}

/// [`render_all`] with the chart theme chosen.
pub fn render_all_with(
    receipt: &Receipt,
    history: &[Receipt],
    theme: ThemeChoice,
    stamp: &Stamp,
    out_dir: &Path,
) -> anyhow::Result<Vec<PathBuf>> {
    write_all(&artefacts_with(receipt, history, &[], theme, stamp)?, out_dir)
}

/// Writes `artefacts` into `out_dir` (created if missing) and returns their paths.
pub fn write_all(artefacts: &[Artefact], out_dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
    std::fs::create_dir_all(out_dir).with_context(|| format!("creating {}", out_dir.display()))?;
    artefacts
        .iter()
        .map(|a| {
            let path = out_dir.join(&a.file_name);
            std::fs::write(&path, &a.bytes).with_context(|| format!("writing {}", path.display()))?;
            Ok(path)
        })
        .collect()
}

/// `Receipt::validate`, plus the timestamp every page prints as the measurement date.
fn check(r: &Receipt) -> anyhow::Result<()> {
    r.validate().map_err(|e| anyhow!(e))?;
    if r.measure.is_some() {
        return Err(anyhow!(
            "a measure block is read by `sonde-llm verdict <block receipts...>` (`--markdown-out` writes its table), \
             not rendered"
        ));
    }
    chrono::DateTime::parse_from_rfc3339(&r.created_utc)
        .with_context(|| format!("created_utc {:?} is not RFC 3339", r.created_utc))?;
    Ok(())
}

/// A cell whose KV cache preempted a request: its rate carries this label wherever it is a speed result.
pub(crate) const CAPACITY_BOUND: &str = " · capacity-bound";

/// The numbers a recipe leads with; each is absent when its cell was not measured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Headline {
    /// Per-stream decode p50 of the ceiling cell at one stream.
    pub ceiling_decode_c1: Option<f64>,
    /// The cell behind `ceiling_decode_c1` preempted inside the cell.
    pub ceiling_decode_c1_bound: bool,
    /// (streams, decode aggregate tok/s) of the ceiling cell with the most streams.
    pub ceiling_decode_aggregate: Option<(u32, f64)>,
    /// The cell behind `ceiling_decode_aggregate` preempted inside the cell.
    pub ceiling_decode_aggregate_bound: bool,
    /// (streams, decode aggregate tok/s) of the floor cell with the most streams.
    pub floor_decode_aggregate: Option<(u32, f64)>,
    /// The cell behind `floor_decode_aggregate` preempted inside the cell.
    pub floor_decode_aggregate_bound: bool,
    /// Fastest cold prefill cell, input tok/s.
    pub cold_prefill: Option<f64>,
    /// The cell behind `cold_prefill` preempted inside the cell.
    pub cold_prefill_bound: bool,
    /// Worst status over the gate summaries; absent when no gate ran.
    pub gate: Option<Status>,
}

/// The cells a recipe leads with, selected once: the card's tiles and the README's headline table both read this,
/// so a receipt cannot show two different numbers under one label.
pub(crate) struct Selection<'a> {
    pub floor_one: Option<&'a Cell>,
    pub floor_deep: Option<&'a Cell>,
    /// Widest multi-stream deep floor cell (`floor-deep@c{n}`, `n > 1`), when measured.
    pub floor_deep_widest: Option<&'a Cell>,
    pub ceiling_one: Option<&'a Cell>,
    /// The floor cell with the most streams.
    pub floor_widest: Option<&'a Cell>,
    /// (the ceiling cell with the most streams, its streams, decode aggregate).
    pub ceiling_widest_aggregate: Option<(&'a Cell, u32, f64)>,
    /// The fastest prefill cell measured cold and its rate: a ramp step that appends to a cached prefix is not one.
    pub cold_prefill: Option<(&'a Cell, f64)>,
}

impl<'a> Selection<'a> {
    pub(crate) fn of(r: &'a Receipt) -> Self {
        let cells = sorted_cells(r);
        let one = |kind: CellKind| cells.iter().copied().find(|c| c.kind == kind && c.concurrency == 1);
        let is_canonical_floor = |c: &&Cell| c.kind == CellKind::Floor && !c.id.starts_with("sampled@");
        Selection {
            floor_one: cells.iter().copied().find(|c| is_canonical_floor(c) && c.concurrency == 1),
            floor_deep: one(CellKind::FloorDeep),
            floor_deep_widest: cells
                .iter()
                .copied()
                .filter(|c| c.kind == CellKind::FloorDeep && c.concurrency > 1)
                .max_by_key(|c| c.concurrency),
            ceiling_one: one(CellKind::Ceiling),
            floor_widest: cells.iter().copied().filter(is_canonical_floor).max_by_key(|c| c.concurrency),
            ceiling_widest_aggregate: cells
                .iter()
                .filter(|c| c.kind == CellKind::Ceiling)
                .filter_map(|c| Some((*c, c.concurrency, c.decode_aggregate_tok_s?)))
                .max_by_key(|(_, n, _)| *n),
            cold_prefill: cells
                .iter()
                .filter(|c| c.kind == CellKind::Prefill && c.cached_tokens_p50.unwrap_or(0.0) == 0.0)
                .filter_map(|c| Some((*c, c.prefill_tok_s?)))
                .max_by(|a, b| a.1.total_cmp(&b.1)),
        }
    }
}

impl Headline {
    pub fn of(r: &Receipt) -> Self {
        let sel = Selection::of(r);
        Headline {
            ceiling_decode_c1: sel.ceiling_one.and_then(|c| c.decode_tok_s_p50),
            ceiling_decode_c1_bound: sel.ceiling_one.is_some_and(Cell::capacity_bound),
            ceiling_decode_aggregate: sel.ceiling_widest_aggregate.map(|(_, n, v)| (n, v)),
            ceiling_decode_aggregate_bound: sel.ceiling_widest_aggregate.is_some_and(|(c, _, _)| c.capacity_bound()),
            floor_decode_aggregate: sel.floor_widest.and_then(|c| Some((c.concurrency, c.decode_aggregate_tok_s?))),
            floor_decode_aggregate_bound: sel.floor_widest.is_some_and(Cell::capacity_bound),
            cold_prefill: sel.cold_prefill.map(|(_, v)| v),
            cold_prefill_bound: sel.cold_prefill.is_some_and(|(c, _)| c.capacity_bound()),
            gate: r.gates.iter().map(|g| g.status).max(),
        }
    }
}

/// Cells in reading order: floor, floor (deep), floor + long context, ceiling, prefill; then by streams and id.
pub(crate) fn sorted_cells(r: &Receipt) -> Vec<&Cell> {
    let rank = |k: CellKind| match k {
        CellKind::Floor => 0,
        CellKind::FloorDeep => 1,
        CellKind::FloorLong => 2,
        CellKind::Ceiling => 3,
        CellKind::Prefill => 4,
    };
    let mut cells: Vec<&Cell> = r.cells.iter().collect();
    cells.sort_by(|a, b| {
        let ord = (rank(a.kind), a.concurrency).cmp(&(rank(b.kind), b.concurrency));
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
        if a.kind == CellKind::Prefill {
            let pa = a.prompt_tokens_p50.unwrap_or(f64::INFINITY);
            let pb = b.prompt_tokens_p50.unwrap_or(f64::INFINITY);
            let pord = pa.total_cmp(&pb);
            if pord != std::cmp::Ordering::Equal {
                return pord;
            }
        }
        a.id.cmp(&b.id)
    });
    cells
}

pub(crate) fn kind_label(kind: CellKind) -> &'static str {
    match kind {
        CellKind::Floor => "Floor",
        CellKind::FloorDeep => "Floor (deep)",
        CellKind::FloorLong => "Floor + long context",
        CellKind::Ceiling => "Ceiling",
        CellKind::Prefill => "Cold prefill",
    }
}

pub(crate) fn streams(n: u32) -> String {
    if n == 1 { "1 stream".into() } else { format!("{n} streams") }
}

/// Human name of a cell; prefill cells are told apart by their depth (the rung target, not the measured prompt
/// median), which the numbers table prints beside the full-digit prompt tokens.
pub(crate) fn cell_label(c: &Cell) -> String {
    let mut label = match c.kind {
        CellKind::Prefill => {
            let append = c.cached_tokens_p50.is_some_and(|v| v > 0.0);
            let kind = if append { "Append prefill" } else { "Cold prefill" };
            match c.depth_label() {
                Some(depth) => format!("{kind} · {depth}"),
                None => kind.into(),
            }
        }
        CellKind::FloorDeep => match c.depth_label() {
            Some(depth) => format!("Floor (deep · {depth}) · {}", streams(c.concurrency)),
            None => format!("{} · {}", kind_label(CellKind::FloorDeep), streams(c.concurrency)),
        },
        kind => format!("{} · {}", kind_label(kind), streams(c.concurrency)),
    };
    if c.capacity_bound() {
        label.push_str(CAPACITY_BOUND);
    }
    label
}

/// `<n> failed in <cell>` for every cell with failed requests, in reading order; empty when there are none.
pub(crate) fn failed_cells(r: &Receipt) -> Vec<String> {
    sorted_cells(r)
        .into_iter()
        .filter(|c| c.errors > 0)
        .map(|c| format!("{} failed in {}", c.errors, cell_label(c)))
        .collect()
}

/// `YYYY-MM-DD` of `created_utc` (validated as RFC 3339 before anything renders).
pub(crate) fn measured_on(r: &Receipt) -> &str {
    r.created_utc.get(..10).unwrap_or(&r.created_utc)
}

/// GPUs (identical neighbours folded into `N ×`) followed by the profile's hardware notes.
pub(crate) fn hardware_line(r: &Receipt) -> String {
    let mut parts: Vec<String> = r
        .hardware
        .gpus
        .chunk_by(|a, b| a == b)
        .map(|group| {
            let g = &group[0];
            let mut facts = vec![format!("{} MiB", fmt_num(g.vram_mib as f64, 0))];
            facts.extend(g.power_limit_w.map(|w| format!("{} W", fmt_num(w, 0))));
            let count = if group.len() > 1 { format!("{} × ", group.len()) } else { String::new() };
            format!("{count}{} ({})", g.name, facts.join(", "))
        })
        .collect();
    parts.extend(r.hardware.notes.iter().cloned());
    if let Some(rl) = r.decode_roofline() {
        parts.push(format!(
            "{:.0}% DRAM roofline ({:.1}/{:.0} GB/s @ {:.2} GB active)",
            rl.roofline_pct, rl.effective_bw_gbs, rl.dram_bandwidth_gbs, rl.active_bytes_gb
        ));
    }
    parts.join(" · ")
}

/// Fixed decimals with thousands separators: `fmt_num(9090.2, 1)` is `9,090.2`.
pub(crate) fn fmt_num(x: f64, decimals: usize) -> String {
    // Adding 0.0 folds -0.0 (which passes validation) into 0.0.
    let s = format!("{:.decimals$}", x + 0.0);
    let (int, frac) = s.split_once('.').map_or((s.as_str(), None), |(i, f)| (i, Some(f)));
    let mut out = String::with_capacity(s.len() + int.len() / 3);
    for (i, ch) in int.chars().enumerate() {
        if i > 0 && (int.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    if let Some(f) = frac {
        out.push('.');
        out.push_str(f);
    }
    out
}

/// Seconds with three significant figures from 1 s up, so a 38 s outlier reads as plainly as a 0.41 s median.
pub fn fmt_secs(x: f64) -> String {
    fmt_num(
        x,
        if x < 10.0 {
            2
        } else if x < 100.0 {
            1
        } else {
            0
        },
    )
}

/// Rate in tok/s, one decimal.
pub(crate) fn fmt_rate(x: f64) -> String {
    fmt_num(x, 1)
}

/// Three significant digits with a k, M or G suffix: `950`, `31.3k`, `123k`, `2.46M`. The value is rounded before the
/// suffix is chosen, so 999,500 reads `1.00M` rather than `1000k`.
pub(crate) fn fmt_compact(x: f64) -> String {
    let x = x + 0.0;
    if x == 0.0 || !x.is_finite() {
        return format!("{x}");
    }
    // Rounded at a decimal scale: 9995 / 10 is exact, where 9.995 as a float would round down to 9.99.
    let shift = x.abs().log10().floor() as i32 - 2;
    let rounded = if shift >= 0 {
        (x / 10f64.powi(shift)).round() * 10f64.powi(shift)
    } else {
        (x * 10f64.powi(-shift)).round() / 10f64.powi(-shift)
    };
    let (scaled, suffix) = [(1e9, "G"), (1e6, "M"), (1e3, "k")]
        .into_iter()
        .find(|(unit, _)| rounded.abs() >= *unit)
        .map_or((rounded, ""), |(unit, suffix)| (rounded / unit, suffix));
    let digits = scaled.abs().log10().floor() as i32 + 1;
    let decimals = (3 - digits).max(0) as usize;
    format!("{scaled:.decimals$}{suffix}")
}

/// Which theme the canonical chart files (`decode.svg`, `prefill.svg`, ...) are drawn in. The dark slate is the
/// default so a recipe README's charts sit on the same canvas as a dark recipe card; `Light` keeps the light set.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ThemeChoice {
    #[default]
    Dark,
    Light,
}

/// Colours for one rendering surface, taken from a validated palette: the three decode series pass the
/// all-pairs colour-vision checks on their surface, and the TTFT pair is two steps of one ramp.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Theme {
    /// Appended to the non-canonical chart file stems: `-light` for the light set, `-dark` for the dark set.
    pub suffix: &'static str,
    pub surface: &'static str,
    /// The plane behind cards, also used for tiles set on a card.
    pub page: &'static str,
    pub ink: &'static str,
    pub ink2: &'static str,
    pub grid: &'static str,
    pub axis: &'static str,
    /// Hairline ring around cards, at [`Theme::border_opacity`].
    pub border: &'static str,
    /// The ring's opacity: subtle on the light surface, crisp on the dark slate.
    pub border_opacity: &'static str,
    /// Colours of [`charts::DECODE_KINDS`], fixed per kind so a colour always means the same bound.
    pub series: [&'static str; 3],
    pub p50: &'static str,
    pub p99: &'static str,
}

pub const LIGHT: Theme = Theme {
    suffix: "-light",
    surface: "#ffffff",
    page: "#f9f9f9",
    ink: "#191919",
    ink2: "#666666",
    grid: "#e7e7e7",
    axis: "#c2c2c2",
    border: "#0b0b0b",
    border_opacity: "0.1",
    series: ["#257de0", "#f47230", "#00b894"],
    p50: "#6aabf1",
    p99: "#1757ac",
};

/// The dark slate recipe-card palette: `#0d1117` canvas, `#141b26` card surface, crisp borders and bright labels.
pub const DARK: Theme = Theme {
    suffix: "-dark",
    surface: "#141b26",
    page: "#0d1117",
    ink: "#f0f3f6",
    ink2: "#b3bfcc",
    grid: "#2b3542",
    axis: "#566475",
    border: "#40516a",
    border_opacity: "0.4",
    series: ["#3d9bff", "#ff7a2f", "#00c79a"],
    p50: "#8cc4ff",
    p99: "#d6e9ff",
};

/// Advance width of `s` at `size` px in the embedded font (kerning ignored). DejaVu Sans is wider than the usual
/// system UI faces, so layouts measured with it also fit when a browser substitutes its own sans.
pub(crate) fn text_width(s: &str, size: f64) -> f64 {
    let font = FontRef::new(FONT).expect("the embedded font parses");
    let charmap = font.charmap();
    let metrics = font.glyph_metrics(Size::new(size as f32), LocationRef::default());
    s.chars().map(|c| f64::from(metrics.advance_width(charmap.map(c).unwrap_or(GlyphId::NOTDEF)).unwrap_or(0.0))).sum()
}

/// `s` cut with an ellipsis so it fits `max_w` at `size`.
pub(crate) fn ellipsize(s: &str, size: f64, max_w: f64) -> String {
    if text_width(s, size) <= max_w {
        return s.to_string();
    }
    let mut chars: Vec<char> = s.chars().collect();
    while chars.pop().is_some() {
        let cut = format!("{}…", chars.iter().collect::<String>().trim_end());
        if text_width(&cut, size) <= max_w {
            return cut;
        }
    }
    "…".into()
}

/// Largest whole font size in `[min, max]` at which `s` fits `max_w` (callers ellipsize below `min`).
pub(crate) fn fit_size(s: &str, max: f64, min: f64, max_w: f64) -> f64 {
    let w = text_width(s, max);
    if w <= max_w { max } else { (max * max_w / w).floor().max(min) }
}

/// SVG coordinates at 0.1 px, so float noise never reaches the output.
pub(crate) fn px(v: f64) -> f64 {
    (v * 10.0).round() / 10.0 + 0.0
}

/// Builder-style attributes on a plain element, as the svg crate offers on its typed elements.
pub(crate) trait Set {
    fn set(self, name: &str, value: impl Into<Value>) -> Self;
}

impl Set for Element {
    fn set(mut self, name: &str, value: impl Into<Value>) -> Self {
        self.assign(name, value);
        self
    }
}

/// A `<text>` element with its content inline (the crate's typed `Text` pads content with newlines, leaving the
/// result to each renderer's whitespace rules). The svg crate escapes the content.
pub(crate) fn text(x: f64, y: f64, size: f64, fill: &str, content: impl Into<String>) -> Element {
    let mut el = Element::new("text");
    el.append(TextNode::new(content));
    el.set("x", px(x)).set("y", px(y)).set("font-size", size).set("fill", fill)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_grouped_and_rounded() {
        assert_eq!(fmt_num(9090.2, 1), "9,090.2");
        assert_eq!(fmt_num(65611.0, 0), "65,611");
        assert_eq!(fmt_num(262144.0, 0), "262,144");
        assert_eq!(fmt_num(561.0, 1), "561.0");
        assert_eq!(fmt_num(-0.0, 1), "0.0");
        assert_eq!(fmt_secs(0.7), "0.70");
        assert_eq!(fmt_secs(38.2), "38.2");
        assert_eq!(fmt_secs(125.4), "125");
    }

    #[test]
    fn compact_numbers_keep_three_significant_digits_across_the_suffix_boundaries() {
        for (x, want) in [
            (950.0, "950"),
            (999.0, "999"),
            (1000.0, "1.00k"),
            (9995.0, "10.0k"),
            (31_250.0, "31.3k"),
            (123_456.0, "123k"),
            (999_500.0, "1.00M"),
            (1_000_000.0, "1.00M"),
            (2_456_789.0, "2.46M"),
            (1.5e9, "1.50G"),
            (31.27, "31.3"),
            (0.5, "0.500"),
            (0.0, "0"),
        ] {
            assert_eq!(fmt_compact(x), want, "{x}");
        }
    }

    #[test]
    fn text_fits_or_is_ellipsized() {
        let long = "A recipe name far too long to fit inside a narrow column of a chart";
        assert!(text_width("WWW", 12.0) > text_width("iii", 12.0));
        let cut = ellipsize(long, 12.0, 120.0);
        assert!(cut.ends_with('…') && text_width(&cut, 12.0) <= 120.0);
        assert_eq!(ellipsize("short", 12.0, 120.0), "short");
        assert!(fit_size(long, 64.0, 20.0, 400.0) < 64.0);
        assert_eq!(fit_size("x", 64.0, 20.0, 400.0), 64.0);
    }

    #[test]
    fn identical_gpus_fold_and_notes_follow() {
        let r: Receipt = serde_json::from_str(include_str!("../../tests/fixtures/sample_receipt.json")).unwrap();
        assert_eq!(hardware_line(&r), "2 × Example GPU 32GB (32,607 MiB, 575 W) · PCIe 5.0 x8/x8");
        let h = Headline::of(&r);
        assert_eq!(h.ceiling_decode_c1, Some(171.2));
        assert_eq!(h.ceiling_decode_aggregate, Some((8, 561.0)));
        assert_eq!(h.floor_decode_aggregate, Some((8, 331.7)));
        assert_eq!(h.cold_prefill, Some(9090.2));
        assert_eq!(h.gate, Some(Status::Pass));
    }
}
