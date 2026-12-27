//! Deterministic SVG charts from receipt cells, each on a rounded card, in light and dark.
//!
//! One y-scale per plot: per-stream decode and decode aggregate are two panels, never two axes on one plot. Colours are fixed
//! per cell kind, values are labelled at the marks (leader lines when neighbours would collide), grids are hairlines,
//! and every mark carries a `<title>` tooltip. The Markdown numbers table is the table view of every chart.

use std::collections::{BTreeMap, BTreeSet};

use svg::Document;
use svg::node::element::path::Data;
use svg::node::element::{Circle, Element, Group, Line, Path, Rectangle, Title};

use super::{
    DARK, LIGHT, Set, Stamp, Theme, ThemeChoice, cell_label, ellipsize, failed_cells, fit_size, fmt_num, fmt_rate,
    fmt_secs, kind_label, measured_on, px, sorted_cells, streams, text, text_width,
};
use crate::bench::receipt::{Cell, CellKind, Receipt, SweepLevel, fmt_depth};

/// Decode series in colour-slot order (see [`Theme::series`]).
pub const DECODE_KINDS: [CellKind; 3] = [CellKind::Floor, CellKind::Ceiling, CellKind::FloorLong];

const W: f64 = 800.0;
/// decode.svg and prefill.svg sit side by side at half width in recipe READMEs, as squares: drawn on a 625-unit
/// canvas and sized 800 px, their text, strokes and marks show 1.28 times larger than the wide charts'.
const PAIR_W: f64 = 625.0;
const PAIR_H: f64 = 625.0;
const PAIR_SCALE: f64 = 1.28;
const PAD: f64 = 24.0;
/// The reader's system sans first; DejaVu Sans, whose metrics drive the layout, as the fallback.
const FONTS: &str = "system-ui, -apple-system, 'Segoe UI', 'DejaVu Sans', sans-serif";
const LABEL: f64 = 11.5;
const SMALL: f64 = 11.0;

/// Optional symmetric run-to-run noise bands (percentage, e.g. `2.5` for `±2.5%`) drawn on single-receipt charts.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NoiseBands {
    pub decode_pct: Option<f64>,
    pub prefill_pct: Option<f64>,
}

fn fmt_band_pct(pct: f64) -> String {
    let s = format!("{pct:.2}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    format!("±{trimmed}%")
}

/// `(file name, SVG)` for every chart the receipt has data for. The chosen theme is written to the canonical name
/// (`decode.svg`); the other set keeps its theme suffix (`decode-light.svg` or `decode-dark.svg`). Every chart's root
/// carries `stamp`.
pub fn all(r: &Receipt, choice: ThemeChoice, stamp: &Stamp) -> Vec<(String, String)> {
    all_with_bands(r, choice, stamp, &NoiseBands::default())
}

/// Like [`all`], with optional run-to-run noise bands drawn on `decode.svg` and `prefill.svg`.
pub fn all_with_bands(r: &Receipt, choice: ThemeChoice, stamp: &Stamp, bands: &NoiseBands) -> Vec<(String, String)> {
    let (canonical, other) = match choice {
        ThemeChoice::Dark => (&DARK, &LIGHT),
        ThemeChoice::Light => (&LIGHT, &DARK),
    };
    let render_one = |stem: &str, t: &Theme| -> Option<String> {
        match stem {
            "decode" => decode_svg_with_band(r, t, stamp, bands.decode_pct),
            "ttft" => ttft_svg(r, t, stamp),
            "prefill" => prefill_svg_with_bands(r, t, stamp, bands),
            "sweep" => sweep_svg(r, t, stamp),
            _ => None,
        }
    };
    let mut out = Vec::new();
    for stem in ["decode", "ttft", "prefill", "sweep"] {
        if let Some(svg) = render_one(stem, canonical) {
            out.push((format!("{stem}.svg"), svg));
        }
        if let Some(svg) = render_one(stem, other) {
            out.push((format!("{stem}{}.svg", other.suffix), svg));
        }
    }
    out
}

/// The card a chart sits on: rounded surface, title, subtitle, and a provenance caption at the foot naming the mode,
/// with a line above it for cells with failed requests (the card grows to hold it).
/// `scale`: the rendered size over the drawing's units, so a smaller canvas shows everything larger.
#[allow(clippy::too_many_arguments)]
fn frame(r: &Receipt, t: &Theme, stamp: &Stamp, w: f64, h: f64, scale: f64, title: &str, subtitle: &str) -> Document {
    let caption = format!("{} · {} · {} mode · measured {}", r.recipe.name, r.recipe.model, r.mode, measured_on(r));
    let failed = failed_cells(r);
    let h = if failed.is_empty() { h } else { h + 18.0 };
    let doc = Document::new()
        .set("width", (w * scale).round())
        .set("height", (h * scale).round())
        .set("viewBox", (0, 0, w, h))
        .set("font-family", FONTS)
        .set("role", "img")
        .set("data-sonde-llm-build", stamp.build.as_str())
        .set("data-sonde-llm-receipt", stamp.receipt_sha256.as_str())
        .add(Title::new(format!("{title}: {}", r.recipe.name)))
        .add(
            Rectangle::new()
                .set("x", 0.5)
                .set("y", 0.5)
                .set("width", w - 1.0)
                .set("height", h - 1.0)
                .set("rx", 10)
                .set("ry", 10)
                .set("fill", t.surface)
                .set("stroke", t.border)
                .set("stroke-opacity", t.border_opacity),
        )
        .add(text(PAD, 34.0, 16.0, t.ink, title).set("font-weight", 600))
        .add(text(PAD, 54.0, 12.5, t.ink2, ellipsize(subtitle, 12.5, w - 2.0 * PAD)))
        .add(text(PAD, h - 16.0, SMALL, t.ink2, ellipsize(&caption, SMALL, w - 2.0 * PAD)));
    if failed.is_empty() {
        return doc;
    }
    let line = format!("Failed requests: {}", failed.join("; "));
    doc.add(text(PAD, h - 34.0, SMALL, t.ink, ellipsize(&line, SMALL, w - 2.0 * PAD)).set("font-weight", 600))
}

fn line(x1: f64, y1: f64, x2: f64, y2: f64, stroke: &str, width: f64) -> Line {
    Line::new()
        .set("x1", px(x1))
        .set("y1", px(y1))
        .set("x2", px(x2))
        .set("y2", px(y2))
        .set("stroke", stroke)
        .set("stroke-width", width)
}

/// Filled mark with a 2 px ring in the surface colour, so overlapping marks stay distinct.
fn dot(x: f64, y: f64, r: f64, fill: &str, t: &Theme) -> Circle {
    Circle::new()
        .set("cx", px(x))
        .set("cy", px(y))
        .set("r", r)
        .set("fill", fill)
        .set("stroke", t.surface)
        .set("stroke-width", 2)
}

/// Invisible hover target larger than the mark it explains.
fn hit(x: f64, y: f64) -> Circle {
    Circle::new().set("cx", px(x)).set("cy", px(y)).set("r", 12).set("fill", "#000000").set("fill-opacity", 0)
}

/// A value label haloed in the surface colour so gridlines never cut through it.
fn value_label(x: f64, y: f64, anchor: &str, content: String, t: &Theme) -> Element {
    text(x, y, LABEL, t.ink, content)
        .set("text-anchor", anchor)
        .set("stroke", t.surface)
        .set("stroke-width", 3)
        .set("stroke-linejoin", "round")
        .set("paint-order", "stroke")
}

fn path(points: &[(f64, f64)]) -> Data {
    let mut data = Data::new();
    for (i, (x, y)) in points.iter().enumerate() {
        let p = (px(*x) as f32, px(*y) as f32);
        data = if i == 0 { data.move_to(p) } else { data.line_to(p) };
    }
    data
}

enum Key {
    Line(&'static str),
    Dot(&'static str),
    Band,
    /// The dashed vertical rule that marks a sweep's knee.
    Rule,
    /// A hollow mark: a flagged sweep level.
    Hollow(&'static str),
}

/// One row of legend keys: a mark of each series' shape beside its name in text ink.
fn legend(mut doc: Document, t: &Theme, y: f64, items: &[(Key, String)]) -> Document {
    let mut x = PAD;
    for (key, name) in items {
        doc = match key {
            Key::Line(colour) => doc
                .add(line(x, y, x + 16.0, y, colour, 2.0).set("stroke-linecap", "round"))
                .add(Circle::new().set("cx", px(x + 8.0)).set("cy", px(y)).set("r", 3.5).set("fill", *colour)),
            Key::Dot(colour) => doc.add(dot(x + 8.0, y, 5.0, colour, t)),
            Key::Band => doc.add(
                Rectangle::new()
                    .set("x", px(x))
                    .set("y", px(y - 5.0))
                    .set("width", 16)
                    .set("height", 10)
                    .set("rx", 2)
                    .set("fill", t.ink2)
                    .set("fill-opacity", 0.18),
            ),
            Key::Rule => doc.add(knee_rule(x + 8.0, y - 6.0, y + 6.0, t)),
            Key::Hollow(colour) => doc.add(hollow(x + 8.0, y, 4.0, colour, t)),
        };
        doc = doc.add(text(x + 22.0, y + 4.0, 12.0, t.ink2, name.as_str()));
        x += 22.0 + text_width(name, 12.0) + 20.0;
    }
    doc
}

/// A ring in the series colour around the surface colour: the mark of a level to read with caution.
fn hollow(x: f64, y: f64, r: f64, colour: &str, t: &Theme) -> Circle {
    Circle::new()
        .set("cx", px(x))
        .set("cy", px(y))
        .set("r", r)
        .set("fill", t.surface)
        .set("stroke", colour)
        .set("stroke-width", 2)
}

fn knee_rule(x: f64, top: f64, bottom: f64, t: &Theme) -> Line {
    line(x, top, x, bottom, t.ink2, 1.0).set("stroke-dasharray", "4 3")
}

fn max_width(labels: impl IntoIterator<Item = String>, size: f64) -> f64 {
    labels.into_iter().map(|s| text_width(&s, size)).fold(0.0, f64::max)
}

/// Top and step of a zero-based axis with clean ticks (1, 2, 2.5 or 5 × 10^k).
fn nice_axis(max: f64) -> (f64, f64) {
    if max <= 0.0 {
        return (1.0, 0.25);
    }
    let raw = max / 4.0;
    let mag = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 2.5, 5.0, 10.0].iter().map(|m| m * mag).find(|s| *s >= raw).unwrap_or(10.0 * mag);
    ((max / step).ceil() * step, step)
}

/// Decimals needed to print every multiple of `step` exactly (at most 3).
fn decimals(step: f64) -> usize {
    (0..3).find(|d| ((step * 10f64.powi(*d as i32)).fract()).abs() < 1e-9).unwrap_or(3)
}

/// Axis tick text: in full under 10,000, compact (`12.5K`) on an axis that reaches it.
fn tick_label(v: f64, top: f64, step: f64) -> String {
    if top >= 10_000.0 {
        format!("{}K", fmt_num(v / 1000.0, decimals(step / 1000.0)))
    } else {
        fmt_num(v, decimals(step))
    }
}

/// Label centres at least `gap` apart inside `[top, bottom]`, in input order, as close as possible to `desired`.
fn spread(desired: &[f64], gap: f64, top: f64, bottom: f64) -> Vec<f64> {
    let mut order: Vec<usize> = (0..desired.len()).collect();
    order.sort_by(|&a, &b| desired[a].total_cmp(&desired[b]).then(a.cmp(&b)));
    let mut placed = desired.to_vec();
    let mut prev = f64::NEG_INFINITY;
    for &i in &order {
        placed[i] = desired[i].max(prev + gap).max(top);
        prev = placed[i];
    }
    let mut next = f64::INFINITY;
    for &i in order.iter().rev() {
        placed[i] = placed[i].min(next - gap).min(bottom);
        next = placed[i];
    }
    placed
}

/// One point of a decode trace: streams, the plotted value, optional `[low, high]` band bounds and its tooltip.
struct Point {
    n: u32,
    value: f64,
    low: Option<f64>,
    high: Option<f64>,
    tip: String,
    /// Drawn hollow: a sweep level whose numbers carry a caution flag.
    flagged: bool,
}

struct Trace {
    colour: &'static str,
    points: Vec<Point>,
}

const PANEL_TITLE_Y: f64 = 110.0;
const PLOT_TOP: f64 = 124.0;
const PLOT_BOTTOM: f64 = 344.0;
const DECODE_H: f64 = 412.0;
/// The pair's plots end as far above the foot as the wide charts' do (axis ticks, axis title, caption).
const PAIR_PLOT_BOTTOM: f64 = PAIR_H - (DECODE_H - PLOT_BOTTOM);

/// The mixed cell's high-context request, for a tooltip; empty for every other cell.
fn long_prompt(c: &Cell) -> String {
    let mut s = c.long_prompt_tokens.map(|t| format!(" · long prompt {} tokens", fmt_num(t, 0))).unwrap_or_default();
    if let Some(rate) = c.long_decode_tok_s_p50 {
        s.push_str(&format!(" ({} tok/s long stream)", fmt_rate(rate)));
    }
    s
}

/// Decode aggregate (sum of concurrent streams' rates) by concurrency: one full-width panel comparing Floor, Ceiling
/// (coding), and Floor + long context.
pub fn decode_svg(r: &Receipt, t: &Theme, stamp: &Stamp) -> Option<String> {
    decode_svg_with_band(r, t, stamp, None)
}

fn decode_svg_with_band(r: &Receipt, t: &Theme, stamp: &Stamp, band_pct: Option<f64>) -> Option<String> {
    let band_pct = band_pct.filter(|p| *p > 0.0);
    let cells = sorted_cells(r);
    let mut aggregate = Vec::new();
    let mut keys = Vec::new();
    for (kind, colour) in DECODE_KINDS.iter().zip(t.series) {
        let of_kind: Vec<&&Cell> = cells.iter().filter(|c| c.kind == *kind).collect();
        let agg: Vec<Point> = of_kind
            .iter()
            .filter_map(|c| {
                let v = c.decode_aggregate_tok_s.or_else(|| (c.concurrency == 1).then_some(c.decode_tok_s_p50?))?;
                let each =
                    c.decode_tok_s_p50.map(|p| format!(" ({} tok/s per stream)", fmt_rate(p))).unwrap_or_default();
                let long = long_prompt(c);
                let (low, high) = match band_pct {
                    Some(pct) => {
                        let d = v.abs() * pct / 100.0;
                        (Some((v - d).max(0.0)), Some(v + d))
                    }
                    None => (None, None),
                };
                let tip = format!("{}: {} tok/s decode aggregate{each}{long}", cell_label(c), fmt_rate(v));
                Some(Point { n: c.concurrency, value: v, low, high, tip, flagged: false })
            })
            .collect();
        if agg.is_empty() {
            continue;
        }
        keys.push((Key::Line(colour), kind_label(*kind).to_string()));
        aggregate.push(Trace { colour, points: agg });
    }
    if keys.is_empty() {
        return None;
    }
    if let Some(pct) = band_pct {
        keys.push((Key::Band, format!("{} noise band", fmt_band_pct(pct))));
    }
    let xs: BTreeSet<u32> = aggregate.iter().flat_map(|tr| tr.points.iter().map(|p| p.n)).collect();
    let xs: Vec<u32> = xs.into_iter().collect();

    let mut doc = frame(
        r,
        t,
        stamp,
        PAIR_W,
        PAIR_H,
        PAIR_SCALE,
        "Decode throughput",
        "Aggregate output tok/s by concurrent streams",
    );
    doc = legend(doc, t, 80.0, &keys);
    let (x0, w) = (PAD, PAIR_W - 2.0 * PAD);
    let panel_title = match band_pct {
        Some(pct) => format!("Decode aggregate · tok/s · band {}", fmt_band_pct(pct)),
        None => "Decode aggregate · tok/s".to_string(),
    };
    doc = panel(doc, t, x0, w, PAIR_PLOT_BOTTOM, &panel_title, &aggregate, &xs, None, XScale::Discrete);
    Some(doc.to_string())
}

/// A sweep's curve against concurrent streams: throughput (every token in the window, the saturation signal) and the
/// decode aggregate (the sum of the rates of streams decoding together) in one panel, per-stream decode p50 shaded down to p10 in
/// the other, the knee marked in both and flagged levels drawn hollow.
pub fn sweep_svg(r: &Receipt, t: &Theme, stamp: &Stamp) -> Option<String> {
    let s = r.sweep.as_ref()?;
    let levels: Vec<&SweepLevel> = s.sorted().into_iter().filter(|l| l.throughput_tok_s.is_some()).collect();
    if levels.is_empty() {
        return None;
    }
    let (thr_colour, decode_colour) = (t.series[0], t.series[1]);
    let point = |l: &SweepLevel, value: f64, low: Option<f64>, what: String| {
        let flags = s.quality_flags(l);
        let refined = if l.refinement { " (refinement)" } else { "" };
        let flagged = if flags.is_empty() { String::new() } else { format!(" · flagged: {}", flags.join(", ")) };
        let tip = format!("{}{refined}: {} tok/s {what}{flagged}", streams(l.concurrency), fmt_rate(value));
        Point { n: l.concurrency, value, low, high: None, tip, flagged: !flags.is_empty() }
    };
    let trace = |colour: &'static str, get: fn(&SweepLevel) -> Option<f64>, what: &str| Trace {
        colour,
        points: levels.iter().filter_map(|l| Some(point(l, get(l)?, None, what.to_string()))).collect(),
    };
    let throughput =
        trace(thr_colour, |l| l.throughput_tok_s, "throughput (every token in the window over its length)");
    let aggregate = trace(decode_colour, |l| l.decode_aggregate_tok_s, "decode aggregate (streams decoding together)");
    let per_stream = Trace {
        colour: decode_colour,
        points: levels
            .iter()
            .filter_map(|l| {
                let p50 = l.decode_tok_s_p50?;
                let p10 = l.decode_tok_s_p10.map(|v| format!(" (p10 {})", fmt_rate(v))).unwrap_or_default();
                Some(point(l, p50, l.decode_tok_s_p10, format!("per-stream decode p50{p10}")))
            })
            .collect(),
    };
    let xs: Vec<u32> = levels.iter().map(|l| l.concurrency).collect();
    let knee = match (s.knee, s.knee_not_reached_above) {
        (Some(k), _) => format!("Knee at {}", streams(k)),
        (None, Some(c)) => format!("Knee not reached at c{c}"),
        (None, None) => "No knee".into(),
    };
    let mut facts = vec![knee];
    if let Some((c, v)) = s.peak.and_then(|c| Some((c, s.level(c)?.throughput_tok_s?))) {
        facts.push(format!("peak {} tok/s throughput at {}", fmt_rate(v), streams(c)));
    }
    let unconfirmed = if s.stop_confirmed { "" } else { " (not confirmed)" };
    facts.push(format!("stopped: {}{unconfirmed}", s.stop_reason));
    let mut doc = frame(r, t, stamp, W, DECODE_H, 1.0, "Concurrency sweep", &facts.join(" · "));
    let mut keys = vec![
        (Key::Line(thr_colour), "Throughput".to_string()),
        (Key::Line(decode_colour), "Decode (aggregate, per stream)".to_string()),
    ];
    if per_stream.points.iter().any(|p| p.low.is_some()) {
        keys.push((Key::Band, "p10 to p50 range".into()));
    }
    if s.knee.is_some() {
        keys.push((Key::Rule, "Knee".into()));
    }
    if levels.iter().any(|l| !s.quality_flags(l).is_empty()) {
        keys.push((Key::Hollow(thr_colour), "Flagged level (see table)".into()));
    }
    doc = legend(doc, t, 80.0, &keys);
    let panel_w = (W - 2.0 * PAD - 40.0) / 2.0;
    let left: Vec<Trace> = [throughput, aggregate].into_iter().filter(|tr| !tr.points.is_empty()).collect();
    let right: Vec<Trace> = [per_stream].into_iter().filter(|tr| !tr.points.is_empty()).collect();
    let title = "Throughput and decode aggregate · tok/s";
    doc = panel(doc, t, PAD, panel_w, PLOT_BOTTOM, title, &left, &xs, s.knee, XScale::Log2);
    doc = panel(
        doc,
        t,
        PAD + panel_w + 40.0,
        panel_w,
        PLOT_BOTTOM,
        "Per-stream decode p50 · tok/s",
        &right,
        &xs,
        s.knee,
        XScale::Log2,
    );
    Some(doc.to_string())
}

#[derive(Clone, Copy)]
enum XScale {
    Log2,
    Discrete,
}

/// One small-multiple: its own zero-based y-scale, a log2 or evenly spaced discrete x-scale over `xs`, values labelled
/// at both line ends, and a dashed rule at `knee` streams when given.
#[allow(clippy::too_many_arguments)]
fn panel(
    mut doc: Document,
    t: &Theme,
    x0: f64,
    w: f64,
    bottom: f64,
    title: &str,
    traces: &[Trace],
    xs: &[u32],
    knee: Option<u32>,
    x_scale: XScale,
) -> Document {
    doc = doc.add(text(x0, PANEL_TITLE_Y, 12.5, t.ink, title));
    if traces.is_empty() {
        let mid = (PLOT_TOP + bottom) / 2.0;
        return doc.add(text(x0 + w / 2.0, mid, 12.0, t.ink2, "Not measured").set("text-anchor", "middle"));
    }
    let max = traces
        .iter()
        .flat_map(|tr| &tr.points)
        .flat_map(|p| [Some(p.value), p.low, p.high])
        .flatten()
        .fold(0.0, f64::max);
    let (top, step) = nice_axis(max);
    let ticks: Vec<f64> = (0..=(top / step).round() as usize).map(|i| step * i as f64).collect();
    let tick_w = max_width(ticks.iter().map(|v| tick_label(*v, top, step)), SMALL);
    let plot_left = x0 + tick_w + 8.0;
    let plot_right = x0 + w;

    // Start labels only on lines with somewhere to go; every line gets an end label.
    let starts: Vec<&Point> = traces.iter().filter(|tr| tr.points.len() > 1).map(|tr| &tr.points[0]).collect();
    let ends: Vec<&Point> = traces.iter().filter_map(|tr| tr.points.last()).collect();
    let gutter = |labels: &[&Point]| max_width(labels.iter().map(|p| fmt_rate(p.value)), LABEL) + 22.0;
    let xa = plot_left + gutter(&starts);
    let xb = plot_right - gutter(&ends);
    let (lo, hi) = (f64::from(xs[0].max(1)).log2(), f64::from(xs[xs.len() - 1].max(1)).log2());
    let x = |n: u32| match x_scale {
        XScale::Log2 => {
            if hi > lo {
                xa + (f64::from(n.max(1)).log2() - lo) / (hi - lo) * (xb - xa)
            } else {
                (xa + xb) / 2.0
            }
        }
        XScale::Discrete => {
            if xs.len() > 1 {
                let idx = xs.iter().position(|&v| v == n).unwrap_or(0);
                xa + idx as f64 / (xs.len() - 1) as f64 * (xb - xa)
            } else {
                (xa + xb) / 2.0
            }
        }
    };
    let y = |v: f64| bottom - v / top * (bottom - PLOT_TOP);

    for v in &ticks {
        let stroke = if *v == 0.0 { t.axis } else { t.grid };
        doc = doc.add(line(plot_left, y(*v), plot_right, y(*v), stroke, 1.0)).add(
            text(plot_left - 8.0, y(*v) + 4.0, SMALL, t.ink2, tick_label(*v, top, step)).set("text-anchor", "end"),
        );
    }
    // A tick label that would touch the previous one is left out (a refinement level between close neighbours).
    let mut drawn_to = f64::NEG_INFINITY;
    for n in xs {
        let half = text_width(&n.to_string(), SMALL) / 2.0;
        if x(*n) - half < drawn_to + 4.0 {
            continue;
        }
        drawn_to = x(*n) + half;
        doc = doc.add(text(x(*n), bottom + 16.0, SMALL, t.ink2, n.to_string()).set("text-anchor", "middle"));
    }
    doc =
        doc.add(text((xa + xb) / 2.0, bottom + 32.0, SMALL, t.ink2, "Concurrent streams").set("text-anchor", "middle"));
    if let Some(k) = knee {
        let kx = x(k);
        // The label sits on the side of the rule with more room, so it never leaves the panel.
        let (lx, anchor) = if kx > (xa + xb) / 2.0 { (kx - 5.0, "end") } else { (kx + 5.0, "start") };
        doc = doc.add(knee_rule(kx, PLOT_TOP, bottom, t)).add(value_label(
            lx,
            PLOT_TOP + 10.0,
            anchor,
            format!("Knee · {k}"),
            t,
        ));
    }

    for tr in traces {
        let ranged: Vec<(f64, f64, f64, bool)> = tr
            .points
            .iter()
            .filter_map(|p| {
                let lo = p.low?;
                let hi = p.high.unwrap_or(p.value);
                Some((x(p.n), y(lo), y(hi), p.high.is_some()))
            })
            .collect();
        let symmetric = ranged.iter().any(|(_, _, _, s)| *s);
        if ranged.len() > 1 {
            let outline: Vec<(f64, f64)> = ranged
                .iter()
                .map(|(bx, _, hi, _)| (*bx, *hi))
                .chain(ranged.iter().rev().map(|(bx, lo, _, _)| (*bx, *lo)))
                .collect();
            let fill_opacity = if symmetric { 0.22 } else { 0.1 };
            doc = doc.add(
                Path::new().set("d", path(&outline).close()).set("fill", tr.colour).set("fill-opacity", fill_opacity),
            );
            if symmetric {
                let hi_pts: Vec<(f64, f64)> = ranged.iter().map(|(bx, _, hi, _)| (*bx, *hi)).collect();
                let lo_pts: Vec<(f64, f64)> = ranged.iter().map(|(bx, lo, _, _)| (*bx, *lo)).collect();
                for edge in [&hi_pts, &lo_pts] {
                    doc = doc.add(
                        Path::new()
                            .set("d", path(edge))
                            .set("fill", "none")
                            .set("stroke", tr.colour)
                            .set("stroke-width", 0.8)
                            .set("stroke-opacity", 0.45),
                    );
                }
            }
        } else if let Some(&(bx, lo, hi, sym)) = ranged.first() {
            // A lone point has no band to draw, so its range becomes a whisker (with caps for symmetric noise bands).
            doc = doc.add(
                line(bx, lo, bx, hi, tr.colour, if sym { 1.6 } else { 2.0 })
                    .set("stroke-opacity", if sym { 0.65 } else { 0.5 })
                    .set("stroke-linecap", "round"),
            );
            if sym {
                doc = doc
                    .add(line(bx - 4.0, hi, bx + 4.0, hi, tr.colour, 1.2).set("stroke-opacity", 0.65))
                    .add(line(bx - 4.0, lo, bx + 4.0, lo, tr.colour, 1.2).set("stroke-opacity", 0.65));
            }
        }
    }
    for tr in traces.iter().filter(|tr| tr.points.len() > 1) {
        let pts: Vec<(f64, f64)> = tr.points.iter().map(|p| (x(p.n), y(p.value))).collect();
        doc = doc.add(
            Path::new()
                .set("d", path(&pts))
                .set("fill", "none")
                .set("stroke", tr.colour)
                .set("stroke-width", 2)
                .set("stroke-linejoin", "round")
                .set("stroke-linecap", "round"),
        );
    }
    for tr in traces {
        for p in &tr.points {
            let (cx, cy) = (x(p.n), y(p.value));
            let group = Group::new().add(Title::new(p.tip.as_str())).add(hit(cx, cy));
            doc = doc.add(if p.flagged {
                group.add(hollow(cx, cy, 4.0, tr.colour, t))
            } else {
                group.add(dot(cx, cy, 4.0, tr.colour, t))
            });
        }
    }

    // Labels that share a column are spread apart; a displaced label keeps a leader line to its mark.
    // Keyed by (end of line?, mark x in tenths of a pixel), so the iteration order is fixed.
    let mut columns: BTreeMap<(bool, i64), Vec<&Point>> = BTreeMap::new();
    for (is_end, labels) in [(false, &starts), (true, &ends)] {
        for p in labels.iter() {
            columns.entry((is_end, (x(p.n) * 10.0).round() as i64)).or_default().push(p);
        }
    }
    for ((is_end, _), labels) in columns {
        let desired: Vec<f64> = labels.iter().map(|p| y(p.value)).collect();
        let placed = spread(&desired, 14.0, PLOT_TOP, bottom + 4.0);
        let (dir, anchor) = if is_end { (1.0, "start") } else { (-1.0, "end") };
        let moved = |ly: f64, cy: f64| (ly - cy).abs() > 1.5;
        let offset = if placed.iter().zip(&desired).any(|(ly, cy)| moved(*ly, *cy)) { 17.0 } else { 9.0 };
        for ((p, cy), ly) in labels.into_iter().zip(desired).zip(placed) {
            let cx = x(p.n);
            if moved(ly, cy) {
                doc = doc.add(line(cx + dir * 6.0, cy, cx + dir * (offset - 3.0), ly, t.ink2, 1.0));
            }
            doc = doc.add(value_label(cx + dir * offset, ly + 4.0, anchor, fmt_rate(p.value), t));
        }
    }
    doc
}

const ROW_TOP: f64 = 100.0;
const ROW_H: f64 = 30.0;

/// Time to first token per cell as a p50–p99 dumbbell on a log-seconds axis, so a 38 s tail and a 0.4 s median
/// both stay readable.
pub fn ttft_svg(r: &Receipt, t: &Theme, stamp: &Stamp) -> Option<String> {
    let rows: Vec<&Cell> =
        sorted_cells(r).into_iter().filter(|c| c.ttft_s_p50.is_some() || c.ttft_s_p99.is_some()).collect();
    if rows.is_empty() {
        return None;
    }
    let values: Vec<f64> =
        rows.iter().flat_map(|c| [c.ttft_s_p50, c.ttft_s_p99]).flatten().filter(|v| *v > 0.0).collect();
    let lo_exp = values.iter().copied().reduce(f64::min).map_or(-1.0, |v| v.log10().floor());
    let hi_exp = values.iter().copied().reduce(f64::max).map_or(0.0, |v| v.log10().ceil()).max(lo_exp + 1.0);

    let names: Vec<String> = rows.iter().map(|c| cell_label(c)).collect();
    let name_w = max_width(names.iter().cloned(), 12.0);
    let p50_w = max_width(rows.iter().filter_map(|c| c.ttft_s_p50).map(secs_label), LABEL);
    let p99_w = max_width(rows.iter().filter_map(|c| c.ttft_s_p99).map(secs_label), LABEL);
    let xa = PAD + name_w + 24.0 + p50_w + 12.0;
    let xb = W - PAD - p99_w - 12.0;
    let x = |v: f64| xa + (v.max(10f64.powf(lo_exp)).log10() - lo_exp) / (hi_exp - lo_exp) * (xb - xa);
    let bottom = ROW_TOP + rows.len() as f64 * ROW_H;
    let h = bottom + 58.0;

    let mut doc = frame(
        r,
        t,
        stamp,
        W,
        h,
        1.0,
        "Time to first token",
        "Median (p50) and 99th percentile (p99) per cell, seconds on a log scale",
    );
    doc = legend(doc, t, 80.0, &[(Key::Dot(t.p50), "p50".into()), (Key::Dot(t.p99), "p99".into())]);
    for e in lo_exp as i32..=hi_exp as i32 {
        let v = 10f64.powi(e);
        doc = doc.add(line(x(v), ROW_TOP - 4.0, x(v), bottom, t.grid, 1.0)).add(
            text(x(v), bottom + 16.0, SMALL, t.ink2, format!("{} s", fmt_num(v, (-e).max(0) as usize)))
                .set("text-anchor", "middle"),
        );
    }
    for (i, (c, name)) in rows.iter().zip(names).enumerate() {
        let cy = ROW_TOP + (i as f64 + 0.5) * ROW_H;
        let tip: Vec<String> = [("p50", c.ttft_s_p50), ("p99", c.ttft_s_p99)]
            .into_iter()
            .filter_map(|(q, v)| v.map(|v| format!("{q} {}", secs_label(v))))
            .collect();
        let mut row = Group::new()
            .add(Title::new(format!("{name}: time to first token {}{}", tip.join(", "), long_prompt(c))))
            .add(
                Rectangle::new()
                    .set("x", PAD)
                    .set("y", px(cy - ROW_H / 2.0))
                    .set("width", W - 2.0 * PAD)
                    .set("height", ROW_H)
                    .set("fill", "#000000")
                    .set("fill-opacity", 0),
            )
            .add(text(PAD, cy + 4.0, 12.0, t.ink, name));
        if let (Some(a), Some(b)) = (c.ttft_s_p50, c.ttft_s_p99) {
            row = row.add(line(x(a), cy, x(b), cy, t.axis, 2.0).set("stroke-linecap", "round"));
        }
        if let Some(v) = c.ttft_s_p50 {
            row =
                row.add(dot(x(v), cy, 5.0, t.p50, t)).add(value_label(x(v) - 10.0, cy + 4.0, "end", secs_label(v), t));
        }
        if let Some(v) = c.ttft_s_p99 {
            row = row.add(dot(x(v), cy, 5.0, t.p99, t)).add(value_label(
                x(v) + 10.0,
                cy + 4.0,
                "start",
                secs_label(v),
                t,
            ));
        }
        doc = doc.add(row);
    }
    Some(doc.to_string())
}

fn secs_label(v: f64) -> String {
    format!("{} s", fmt_secs(v))
}

const TILE_W: f64 = (PAIR_W - 2.0 * PAD - (TILES_PER_ROW as f64 - 1.0) * TILE_GAP) / TILES_PER_ROW as f64;
const TILE_H: f64 = 104.0;
const TILE_GAP: f64 = 16.0;
const TILES_PER_ROW: usize = 2;

/// Prefill input rate: a line chart across context depths when multiple rungs were measured, or a single stat tile
/// when only one prompt length was measured.
pub fn prefill_svg(r: &Receipt, t: &Theme, stamp: &Stamp) -> Option<String> {
    prefill_svg_with_bands(r, t, stamp, &NoiseBands::default())
}

fn prefill_svg_with_bands(r: &Receipt, t: &Theme, stamp: &Stamp, bands: &NoiseBands) -> Option<String> {
    let cells: Vec<(&Cell, f64)> = sorted_cells(r)
        .into_iter()
        .filter(|c| c.kind == CellKind::Prefill)
        .filter_map(|c| Some((c, c.prefill_tok_s?)))
        .collect();
    if cells.is_empty() {
        return None;
    }
    if cells.len() >= 2 && cells.iter().all(|(c, _)| c.prompt_tokens_p50.is_some_and(|n| n > 0.0)) {
        return Some(prefill_curve_svg(r, t, stamp, &cells, bands));
    }
    let tile_rows = cells.len().div_ceil(TILES_PER_ROW);
    let tiles_h = tile_rows as f64 * (TILE_H + TILE_GAP) - TILE_GAP;
    // Square like decode.svg beside it, the tiles centred below the subtitle; more rows grow the card.
    let h = (76.0 + tiles_h + 52.0).max(PAIR_H);
    let top = 76.0 + ((h - 52.0 - 76.0 - tiles_h) / 2.0).max(0.0);
    let has_append = cells.iter().any(|(c, _)| c.cached_tokens_p50.is_some_and(|v| v > 0.0));
    let (title, subtitle) = if has_append {
        ("Prefill curve", "New input tok/s to first token, by context depth")
    } else {
        ("Cold prefill", "Input tok/s to first token, no cached prefix")
    };
    let mut doc = frame(r, t, stamp, PAIR_W, h, PAIR_SCALE, title, subtitle);
    let n = cells.len();
    for (i, (c, rate)) in cells.into_iter().enumerate() {
        // A row with fewer tiles than fit is centred, so a lone tile doesn't hug the left edge.
        let in_row = (n - i / TILES_PER_ROW * TILES_PER_ROW).min(TILES_PER_ROW) as f64;
        let indent = (PAIR_W - 2.0 * PAD - in_row * TILE_W - (in_row - 1.0) * TILE_GAP) / 2.0;
        let tx = PAD + indent + (i % TILES_PER_ROW) as f64 * (TILE_W + TILE_GAP);
        let ty = top + (i / TILES_PER_ROW) as f64 * (TILE_H + TILE_GAP);
        let rate = fmt_rate(rate);
        let prompt = match (c.prompt_tokens_p50, c.cached_tokens_p50.filter(|v| *v > 0.0)) {
            (Some(n), Some(cached)) => {
                format!("{} tok (+{} new)", fmt_num(n, 0), fmt_num((n - cached).max(0.0), 0))
            }
            (Some(n), None) => format!("{}-token prompt", fmt_num(n, 0)),
            (None, _) => c.id.clone(),
        };
        let ttft = c.ttft_s_p50.map(|v| format!(" · TTFT p50 {}", secs_label(v))).unwrap_or_default();
        let size = fit_size(&rate, 30.0, 18.0, TILE_W - 32.0);
        doc = doc.add(
            Group::new()
                .add(Title::new(format!("{}: {rate} tok/s input{ttft}", cell_label(c))))
                .add(
                    Rectangle::new()
                        .set("x", px(tx))
                        .set("y", px(ty))
                        .set("width", TILE_W)
                        .set("height", TILE_H)
                        .set("rx", 8)
                        .set("ry", 8)
                        .set("fill", t.page),
                )
                .add(text(tx + 16.0, ty + 26.0, 12.0, t.ink2, ellipsize(&prompt, 12.0, TILE_W - 32.0)))
                .add(text(tx + 16.0, ty + 66.0, size, t.ink, rate.as_str()))
                .add(text(
                    tx + 16.0,
                    ty + 90.0,
                    12.0,
                    t.ink2,
                    ellipsize(&format!("tok/s input{ttft}"), 12.0, TILE_W - 32.0),
                )),
        );
    }
    Some(doc.to_string())
}

pub(crate) fn fmt_depth_tick(tokens: f64) -> String {
    fmt_depth(tokens.max(0.0).round() as u64)
}

fn prefill_curve_svg(r: &Receipt, t: &Theme, stamp: &Stamp, cells: &[(&Cell, f64)], bands: &NoiseBands) -> String {
    let has_append = cells.iter().any(|(c, _)| c.cached_tokens_p50.is_some_and(|v| v > 0.0));
    let decode_pts: Vec<(usize, &Cell, f64)> =
        cells.iter().enumerate().filter_map(|(i, (c, _))| Some((i, *c, c.decode_tok_s_p50?))).collect();
    let has_decode = decode_pts.len() >= 2;
    let p_band = bands.prefill_pct.filter(|p| *p > 0.0);
    let d_band = bands.decode_pct.filter(|p| *p > 0.0);

    let (title, subtitle) = match (has_append, has_decode) {
        (true, true) => {
            ("Prefill & decode by context depth", "Appended prefill (top) and one-stream decode (bottom), tok/s")
        }
        (false, true) => {
            ("Cold prefill & decode by context depth", "Cold prefill (top) and one-stream decode (bottom), tok/s")
        }
        (true, false) => ("Prefill curve", "New input tok/s by context depth"),
        (false, false) => ("Cold prefill curve", "Cold input tok/s by context depth"),
    };
    let h = PAIR_H;
    let left = 72.0;
    let right = PAIR_W - PAD - 24.0;
    let plot_w = right - left;

    let prompts: Vec<f64> = cells.iter().map(|(c, _)| c.prompt_tokens_p50.unwrap()).collect();
    // Ticks name the rung's depth, not the measured prompt median; x positions stay on the measured value.
    let depth_labels: Vec<String> = cells
        .iter()
        .map(|(c, _)| c.depth_label().unwrap_or_else(|| fmt_depth_tick(c.prompt_tokens_p50.unwrap_or(0.0))))
        .collect();
    let min_log = prompts.first().copied().unwrap_or(1.0).log2();
    let max_log = prompts.last().copied().unwrap_or(2.0).log2();
    let x_of = |i: usize, p: f64| {
        let frac = if (max_log - min_log).abs() > 1e-6 {
            (p.log2() - min_log) / (max_log - min_log)
        } else {
            i as f64 / (cells.len().saturating_sub(1).max(1)) as f64
        };
        left + frac * plot_w
    };

    let mut doc = frame(r, t, stamp, PAIR_W, h, PAIR_SCALE, title, subtitle);
    let p_color = t.series[0];
    let d_color = t.series[1];

    #[allow(clippy::too_many_arguments)]
    let draw_subpanel = |mut d: Document,
                         panel_top: f64,
                         panel_bottom: f64,
                         heading: &str,
                         color: &str,
                         y_max: f64,
                         y_step: f64,
                         coords: &[(f64, f64)],
                         band_coords: Option<&[(f64, f64, f64)]>,
                         marks: &[(String, String)],
                         show_x_labels: bool| {
        let ph = panel_bottom - panel_top;
        let y_of = |v: f64| panel_bottom - (v / y_max).clamp(0.0, 1.0) * ph;
        d = d.add(text(left, panel_top - 10.0, SMALL, color, heading).set("font-weight", 600));
        let mut tick = 0.0;
        while tick <= y_max + y_step * 1e-6 {
            let y = y_of(tick);
            let opacity = if tick == 0.0 { 0.22 } else { 0.08 };
            d = d.add(line(left, y, right, y, t.grid, 1.0).set("stroke-opacity", opacity)).add(
                text(left - 10.0, y + 4.0, SMALL, t.ink2, tick_label(tick, y_max, y_step)).set("text-anchor", "end"),
            );
            tick += y_step;
        }
        for (i, (&p, label)) in prompts.iter().zip(&depth_labels).enumerate() {
            let x = x_of(i, p);
            d = d.add(line(x, panel_top, x, panel_bottom, t.grid, 1.0).set("stroke-opacity", 0.06));
            if show_x_labels {
                d = d.add(text(x, panel_bottom + 18.0, SMALL, t.ink2, label.clone()).set("text-anchor", "middle"));
            }
        }
        if let Some(bc) = band_coords.filter(|b| b.len() >= 2) {
            let outline: Vec<(f64, f64)> =
                bc.iter().map(|&(bx, _, hi)| (bx, hi)).chain(bc.iter().rev().map(|&(bx, lo, _)| (bx, lo))).collect();
            let hi_pts: Vec<(f64, f64)> = bc.iter().map(|&(bx, _, hi)| (bx, hi)).collect();
            let lo_pts: Vec<(f64, f64)> = bc.iter().map(|&(bx, lo, _)| (bx, lo)).collect();
            d = d.add(Path::new().set("d", path(&outline).close()).set("fill", color).set("fill-opacity", 0.24));
            for edge in [&hi_pts, &lo_pts] {
                d = d.add(
                    Path::new()
                        .set("d", path(edge))
                        .set("fill", "none")
                        .set("stroke", color)
                        .set("stroke-width", 0.8)
                        .set("stroke-opacity", 0.48),
                );
            }
        } else {
            let mut area = path(coords);
            if let (Some(&(fx, _)), Some(&(lx, _))) = (coords.first(), coords.last()) {
                area = area
                    .line_to((px(lx) as f32, px(panel_bottom) as f32))
                    .line_to((px(fx) as f32, px(panel_bottom) as f32))
                    .close();
            }
            d = d.add(Path::new().set("d", area).set("fill", color).set("fill-opacity", 0.08));
        }
        d = d.add(
            Path::new()
                .set("d", path(coords))
                .set("fill", "none")
                .set("stroke", color)
                .set("stroke-width", 2.5)
                .set("stroke-linejoin", "round")
                .set("stroke-linecap", "round"),
        );
        let mut prev_right = f64::NEG_INFINITY;
        let mut prev_ly = f64::NEG_INFINITY;
        for (i, (&(x, y), (label, tip))) in coords.iter().zip(marks).enumerate() {
            let anchor = if i == 0 {
                "start"
            } else if i + 1 == coords.len() {
                "end"
            } else {
                "middle"
            };
            let est_w = label.len() as f64 * 6.8;
            let lx_left = match anchor {
                "start" => x,
                "end" => x - est_w,
                _ => x - est_w / 2.0,
            };
            let lx_right = lx_left + est_w;
            let (top_edge, bot_edge) =
                band_coords.and_then(|b| b.get(i)).map(|&(_, lo, hi)| (hi.min(y), lo.max(y))).unwrap_or((y, y));
            let mut ly = (top_edge - 8.0).max(panel_top + 10.0);
            if lx_left < prev_right + 4.0 && (ly - prev_ly).abs() < 14.0 {
                let below = bot_edge + 15.0;
                ly = if below <= panel_bottom - 4.0 { below } else { (prev_ly - 14.0).max(panel_top + 10.0) };
            }
            prev_right = lx_right;
            prev_ly = ly;
            d = d.add(
                Group::new()
                    .add(Title::new(tip.as_str()))
                    .add(dot(x, y, 4.0, color, t))
                    .add(value_label(x, ly, anchor, label.clone(), t))
                    .add(hit(x, y)),
            );
        }
        d
    };

    let max_prefill = cells.iter().map(|(_, v)| *v * (1.0 + p_band.unwrap_or(0.0) / 100.0)).fold(0.0_f64, f64::max);
    let (y_max_p, y_step_p) = nice_axis(max_prefill * 1.22);
    let compact_step = |ym: f64, ys: f64| if ym / ys > 3.5 { ys * 2.0 } else { ys };

    let p_heading = match p_band {
        Some(pct) => format!("Prefill · tok/s · band {}", fmt_band_pct(pct)),
        None => "Prefill · tok/s".to_string(),
    };
    let d_heading = match d_band {
        Some(pct) => format!("Decode · tok/s · band {}", fmt_band_pct(pct)),
        None => "Decode · tok/s".to_string(),
    };

    let p_marks: Vec<(String, String)> = cells
        .iter()
        .map(|(c, rate)| {
            let ttft = c.ttft_s_p50.map(|v| format!(" · TTFT p50 {}", secs_label(v))).unwrap_or_default();
            (
                format!("{}K", fmt_num(*rate / 1000.0, 1)),
                format!("{}: {} tok/s input{ttft}", cell_label(c), fmt_rate(*rate)),
            )
        })
        .collect();

    if has_decode {
        // Two equal sub-panels 38 px apart (room for the lower heading) between the legend and the axis.
        let bot1 = (96.0 + PAIR_PLOT_BOTTOM - 38.0) / 2.0;
        let (top1, top2, bot2) = (96.0, bot1 + 38.0, PAIR_PLOT_BOTTOM);
        let ph1 = bot1 - top1;
        let p_coords: Vec<(f64, f64)> = cells
            .iter()
            .enumerate()
            .map(|(i, (c, rate))| {
                (x_of(i, c.prompt_tokens_p50.unwrap()), bot1 - (*rate / y_max_p).clamp(0.0, 1.0) * ph1)
            })
            .collect();
        let p_band_coords: Option<Vec<(f64, f64, f64)>> = p_band.map(|pct| {
            cells
                .iter()
                .enumerate()
                .map(|(i, (c, rate))| {
                    let cx = x_of(i, c.prompt_tokens_p50.unwrap());
                    let d = rate.abs() * pct / 100.0;
                    let lo_y = bot1 - ((rate - d).max(0.0) / y_max_p).clamp(0.0, 1.0) * ph1;
                    let hi_y = bot1 - ((rate + d) / y_max_p).clamp(0.0, 1.0) * ph1;
                    (cx, lo_y, hi_y)
                })
                .collect()
        });
        doc = draw_subpanel(
            doc,
            top1,
            bot1,
            &p_heading,
            p_color,
            y_max_p,
            compact_step(y_max_p, y_step_p),
            &p_coords,
            p_band_coords.as_deref(),
            &p_marks,
            false,
        );

        let max_decode =
            decode_pts.iter().map(|(_, _, v)| *v * (1.0 + d_band.unwrap_or(0.0) / 100.0)).fold(0.0_f64, f64::max);
        let (y_max_d, y_step_d) = nice_axis(max_decode * 1.22);
        let ph2 = bot2 - top2;
        let d_coords: Vec<(f64, f64)> = decode_pts
            .iter()
            .map(|&(i, c, rate)| (x_of(i, c.prompt_tokens_p50.unwrap()), bot2 - (rate / y_max_d).clamp(0.0, 1.0) * ph2))
            .collect();
        let d_band_coords: Option<Vec<(f64, f64, f64)>> = d_band.map(|pct| {
            decode_pts
                .iter()
                .map(|&(i, c, rate)| {
                    let cx = x_of(i, c.prompt_tokens_p50.unwrap());
                    let d = rate.abs() * pct / 100.0;
                    let lo_y = bot2 - ((rate - d).max(0.0) / y_max_d).clamp(0.0, 1.0) * ph2;
                    let hi_y = bot2 - ((rate + d) / y_max_d).clamp(0.0, 1.0) * ph2;
                    (cx, lo_y, hi_y)
                })
                .collect()
        });
        let d_marks: Vec<(String, String)> = decode_pts
            .iter()
            .map(|&(_, c, rate)| {
                let label = fmt_rate(rate);
                let step = c.step_ms_p50.map(|ms| format!(" · step {} ms", fmt_num(ms, 1))).unwrap_or_default();
                (label.clone(), format!("{}: {label} tok/s decode{step}", cell_label(c)))
            })
            .collect();
        doc = draw_subpanel(
            doc,
            top2,
            bot2,
            &d_heading,
            d_color,
            y_max_d,
            compact_step(y_max_d, y_step_d),
            &d_coords,
            d_band_coords.as_deref(),
            &d_marks,
            true,
        );
    } else {
        let (top1, bot1) = (PLOT_TOP, PAIR_PLOT_BOTTOM);
        let ph1 = bot1 - top1;
        let p_coords: Vec<(f64, f64)> = cells
            .iter()
            .enumerate()
            .map(|(i, (c, rate))| {
                (x_of(i, c.prompt_tokens_p50.unwrap()), bot1 - (*rate / y_max_p).clamp(0.0, 1.0) * ph1)
            })
            .collect();
        let p_band_coords: Option<Vec<(f64, f64, f64)>> = p_band.map(|pct| {
            cells
                .iter()
                .enumerate()
                .map(|(i, (c, rate))| {
                    let cx = x_of(i, c.prompt_tokens_p50.unwrap());
                    let d = rate.abs() * pct / 100.0;
                    let lo_y = bot1 - ((rate - d).max(0.0) / y_max_p).clamp(0.0, 1.0) * ph1;
                    let hi_y = bot1 - ((rate + d) / y_max_p).clamp(0.0, 1.0) * ph1;
                    (cx, lo_y, hi_y)
                })
                .collect()
        });
        doc = draw_subpanel(
            doc,
            top1,
            bot1,
            &p_heading,
            p_color,
            y_max_p,
            y_step_p,
            &p_coords,
            p_band_coords.as_deref(),
            &p_marks,
            true,
        );
    }

    doc = doc.add(
        text((left + right) / 2.0, PAIR_PLOT_BOTTOM + 38.0, SMALL, t.ink2, "Context depth (tokens)")
            .set("text-anchor", "middle"),
    );
    doc.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axes_get_clean_ticks() {
        assert_eq!(nice_axis(171.2), (200.0, 50.0));
        assert_eq!(nice_axis(561.0), (600.0, 200.0));
        assert_eq!(nice_axis(0.0), (1.0, 0.25));
        assert_eq!(decimals(0.25), 2);
        assert_eq!(decimals(50.0), 0);
        assert_eq!(tick_label(15_000.0, 20_000.0, 5_000.0), "15K");
        assert_eq!(tick_label(1_000.0, 2_000.0, 500.0), "1,000");
    }

    #[test]
    fn crowded_labels_spread_without_leaving_the_plot() {
        let placed = spread(&[100.0, 104.0, 300.0], 14.0, 0.0, 400.0);
        assert_eq!(placed, vec![100.0, 114.0, 300.0]);
        let placed = spread(&[395.0, 398.0], 14.0, 0.0, 400.0);
        assert_eq!(placed, vec![386.0, 400.0]);
    }
}
