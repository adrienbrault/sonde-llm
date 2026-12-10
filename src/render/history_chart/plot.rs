use std::collections::BTreeSet;

use svg::node::element::{Circle, Description, Group, Line, Rectangle, Title};
use svg::{Document, Node};

use super::Row;
use crate::render::Set;
use crate::render::{FONT_FAMILY, ellipsize, fmt_compact, px, text, text_width};

const BG: &str = "#141b26";
const INK: &str = "#f0f3f6";
const MUTED: &str = "#afc0d3";
const GRID: &str = "#344355";
const CHANGE: &str = "#f2c487";
const COLORS: [&str; 8] = ["#65dfc5", "#8db7ff", "#ffbd77", "#d5a5f5", "#f292ac", "#c0dc79", "#9abfda", "#ffc8b6"];

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Floor,
    Prefill,
    Capacity,
    Kl,
    Score,
}
struct Series {
    label: String,
    values: Vec<Option<f64>>,
}
pub(super) struct Panel {
    title: &'static str,
    unit: String,
    kind: Kind,
    series: Vec<Series>,
}

pub(super) fn panels(rows: &[Row], levels: &BTreeSet<u32>, aggregate: u32, ttft: u32) -> Vec<Panel> {
    let series =
        |name: String, f: &dyn Fn(&Row) -> Option<f64>| Series { label: name, values: rows.iter().map(f).collect() };
    let floor = levels.iter().map(|n| series(format!("c{n}"), &|r| r.floor.get(n)?.decode)).collect();
    let mut panels = vec![
        Panel { title: "Per-stream decode", unit: "Median output tokens/s".into(), kind: Kind::Floor, series: floor },
        Panel {
            title: "Aggregate decode",
            unit: format!("Measured output tokens/s · c{aggregate}"),
            kind: Kind::Floor,
            series: vec![series(String::new(), &|r| r.floor.get(&aggregate)?.aggregate)],
        },
        Panel {
            title: "Time to first token",
            unit: format!("Milliseconds · c{ttft}"),
            kind: Kind::Floor,
            series: vec![
                series("p50".into(), &|r| r.floor.get(&ttft)?.ttft),
                series("p99".into(), &|r| r.floor.get(&ttft)?.tail),
            ],
        },
        Panel {
            title: "Prefill throughput",
            unit: "Mean input tokens/s · cached appends when measured".into(),
            kind: Kind::Prefill,
            series: vec![series(String::new(), &|r| r.prefill)],
        },
        Panel {
            title: "KV capacity",
            unit: "Million GPU KV tokens".into(),
            kind: Kind::Capacity,
            series: vec![series(String::new(), &|r| r.pool)],
        },
        Panel {
            title: "Divergence from reference",
            unit: "Mean KL · nats · lower is better".into(),
            kind: Kind::Kl,
            series: vec![series(String::new(), &|r| r.kl)],
        },
        Panel {
            title: "Workload score",
            unit: "Covered seconds saved per baseline request-hour".into(),
            kind: Kind::Score,
            series: vec![series(String::new(), &|r| Some(r.score.as_ref()?.value))],
        },
    ];
    for p in &mut panels {
        p.series.retain(|s| s.values.iter().any(Option::is_some));
    }
    panels.retain(|p| !p.series.is_empty());
    let measured = |r: &Row| r.floor.values().any(|v| v.decode.is_some());
    if rows.iter().filter(|r| measured(r)).count() < 2
        && panels.first().is_some_and(|p| p.title == "Per-stream decode")
        && panels.get(1).is_some_and(|p| p.title == "Aggregate decode")
    {
        panels.swap(0, 1);
    }
    panels
}

// Some old measurements predate workload fingerprints. Continuity then needs an explicit method in the spec.
fn edge(a: &Row, b: &Row, kind: Kind) -> (bool, Option<String>) {
    if kind == Kind::Score {
        return (false, None);
    }
    if matches!(kind, Kind::Capacity | Kind::Kl) {
        return (!a.legacy && !b.legacy, None);
    }
    let (old, new) =
        if kind == Kind::Prefill { (&a.prefill_method, &b.prefill_method) } else { (&a.floor_method, &b.floor_method) };
    if old != new
        && let Some(s) = new
    {
        return (false, Some(s.clone()));
    }
    if a.legacy != b.legacy {
        return (false, Some("Qualification receipt begins".into()));
    }
    if a.fingerprint.as_ref().zip(b.fingerprint.as_ref()).is_some_and(|(x, y)| x != y) {
        return (false, Some("Recorded benchmark workload changed".into()));
    }
    if kind == Kind::Prefill && a.cold.zip(b.cold).is_some_and(|(x, y)| x != y) {
        return (false, Some(if b.cold == Some(true) { "Cold prefill" } else { "Cached append ramp" }.into()));
    }
    (!a.legacy && (new.is_some() || a.fingerprint.is_some() && a.fingerprint == b.fingerprint), None)
}

fn rule(x1: f64, y1: f64, x2: f64, y2: f64, color: &str, width: f64) -> Line {
    Line::new()
        .set("x1", px(x1))
        .set("y1", px(y1))
        .set("x2", px(x2))
        .set("y2", px(y2))
        .set("stroke", color)
        .set("stroke-width", width)
}

fn number(n: f64) -> String {
    if n == 0.0 {
        return "0".into();
    }
    if n.abs() >= 1000.0 {
        return fmt_compact(n);
    }
    if n.abs() < 0.1 {
        return format!("{n:.3}");
    }
    if n.abs() < 10.0 {
        return format!("{n:.2}");
    }
    format!("{n:.0}")
}

#[derive(Clone, Copy)]
struct Rect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

fn panel_plot(box_: Rect, p: &Panel, rows: &[Row], notes: &[(usize, String)]) -> Group {
    let Rect { x, y, w, h } = box_;
    let mut g = Group::new();
    let color_at = |i: usize| {
        let slot = match p.title {
            "Time to first token" => [2, 1][i],
            "Prefill throughput" | "KV capacity" => 1,
            "Divergence from reference" => 3,
            "Workload score" => 2,
            _ => i,
        };
        COLORS[slot % COLORS.len()]
    };
    let font = if w > 650.0 { 23.0 } else { 18.0 };
    g.append(text(x, y + font, font, INK, p.title).set("font-weight", 700));
    g.append(text(x, y + font + 21.0, 13.0, MUTED, ellipsize(&p.unit, 13.0, w)));
    let (mut lx, mut ly) = (x, y + font + 43.0);
    for (i, s) in p.series.iter().enumerate().filter(|(_, s)| !s.label.is_empty()) {
        let span = text_width(&s.label, 13.0) + 33.0;
        if lx + span > x + w {
            lx = x;
            ly += 17.0;
        }
        g.append(rule(lx, ly - 4.0, lx + 12.0, ly - 4.0, color_at(i), 3.0));
        g.append(text(lx + 17.0, ly, 13.0, INK, &s.label));
        lx += span;
    }
    let top = if p.series.iter().any(|s| !s.label.is_empty()) { ly + 12.0 } else { ly - 10.0 };
    let (left, right, bottom) = (x + 47.0, x + w - 16.0, y + h - 25.0);
    let at = |i: usize| {
        if rows.len() == 1 { (left + right) / 2.0 } else { left + (right - left) * i as f64 / (rows.len() - 1) as f64 }
    };
    let mut low = 0f64;
    let mut high = 0f64;
    for v in p.series.iter().flat_map(|s| s.values.iter().flatten()) {
        high = high.max(*v);
        low = low.min(*v);
    }
    if p.kind == Kind::Score {
        for s in rows.iter().filter_map(|r| r.score.as_ref()) {
            low = low.min(s.low.unwrap_or(s.value));
            high = high.max(s.high.unwrap_or(s.value));
        }
    }
    if high == low {
        high = low + 1.0;
    }
    let ay = |v: f64| bottom - (bottom - top) * (v - low) / (high - low);
    for ratio in [0.0, 0.5, 1.0] {
        let v = low + (high - low) * ratio;
        let y = ay(v);
        g.append(rule(left, y, right, y, GRID, 1.0));
        g.append(text(left - 6.0, y + 4.0, 12.0, MUTED, number(v)).set("text-anchor", "end"));
    }
    if low < 0.0 && high > 0.0 {
        g.append(rule(left, ay(0.0), right, ay(0.0), MUTED, 1.0));
    }
    let tick_count = (((right - left) / 68.0) as usize).max(2).min(rows.len());
    for k in 0..tick_count {
        let i = if tick_count > 1 { (k * (rows.len() - 1) + (tick_count - 1) / 2) / (tick_count - 1) } else { 0 };
        let align = "middle";
        let space = ((right - left) / (tick_count.max(2) - 1) as f64 - 4.0).clamp(35.0, 145.0);
        g.append(
            text(at(i), bottom + 18.0, 12.0, MUTED, ellipsize(&rows[i].label, 12.0, space)).set("text-anchor", align),
        );
    }
    for i in 1..rows.len() {
        if let (_, Some(reason)) = edge(&rows[i - 1], &rows[i], p.kind) {
            let at = (at(i - 1) + at(i)) / 2.0;
            let n = notes.iter().position(|v| v == &(i, reason.clone())).unwrap() + 1;
            g.append(rule(at, top, at, bottom, CHANGE, 1.0).set("stroke-dasharray", "4 4").add(Title::new(&reason)));
            g.append(text(at + 3.0, top + 12.0, 12.0, CHANGE, n.to_string()).set("font-weight", 700));
        }
    }
    for (j, s) in p.series.iter().enumerate() {
        let color = color_at(j);
        for (i, v) in s.values.iter().enumerate() {
            let Some(v) = v else {
                continue;
            };
            let (cx, cy) = (at(i), ay(*v));
            if i > 0
                && let Some(old) = s.values[i - 1]
                && edge(&rows[i - 1], &rows[i], p.kind).0
            {
                g.append(rule(at(i - 1), ay(old), cx, cy, color, 2.4));
            }
            let mut hollow = rows[i].legacy;
            let mut desc = format!("{} · {} UTC · {} {}: {v}", rows[i].label, rows[i].date, p.title, s.label);
            if p.kind == Kind::Score
                && let Some(score) = &rows[i].score
            {
                hollow = score.speed_only || score.insufficient || score.decision != "decided";
                desc += &format!(" · {}", score.decision.as_str());
                if let Some(share) = score.modeled {
                    desc += &format!(" · {:.2}% modeled", share * 100.0);
                }
                desc += &format!(
                    " · vs {} · {:.2}% coverage · {} pairs · speed only: {}",
                    rows[score.base].label,
                    score.coverage * 100.0,
                    score.pairs,
                    score.speed_only
                );
                if let Some((lo, hi)) = score.low.zip(score.high) {
                    g.append(rule(cx, ay(lo), cx, ay(hi), color, 1.4));
                    for cap in [lo, hi] {
                        g.append(rule(cx - 3.0, ay(cap), cx + 3.0, ay(cap), color, 1.4));
                    }
                }
            }
            g.append(
                Circle::new()
                    .set("cx", px(cx))
                    .set("cy", px(cy))
                    .set("r", 3.9)
                    .set("stroke", color)
                    .set("stroke-width", 1.3)
                    .set("fill", if hollow { BG } else { color })
                    .add(Title::new(desc)),
            );
        }
    }
    g
}

pub(super) fn draw(title: &str, rows: &[Row], panels: &[Panel], hashes: &[String], wide: bool) -> String {
    let mut notes = Vec::new();
    for i in 1..rows.len() {
        for p in panels {
            if let (_, Some(reason)) = edge(&rows[i - 1], &rows[i], p.kind)
                && !notes.contains(&(i, reason.clone()))
            {
                notes.push((i, reason));
            }
        }
    }
    let width = if wide { 1600.0 } else { 920.0 };
    let pad = if wide { 48.0 } else { 32.0 };
    let mut footer = Vec::new();
    let visible_notes = if wide { notes.len().min(7) } else { notes.len() };
    for (n, (i, reason)) in notes.iter().take(visible_notes).enumerate() {
        footer.push(format!("{}   {} · {reason}", n + 1, rows[*i].label));
    }
    if visible_notes < notes.len() {
        footer.push(format!("{} further method changes labelled in the compact SVG.", notes.len() - visible_notes));
    }
    if rows.iter().any(|r| r.legacy) {
        footer
            .push("Hollow historical points are legacy summaries. Their benchmark is identified in the recipe.".into());
    }
    let excluded: usize = rows.iter().map(|r| r.excluded).sum();
    if excluded > 0 {
        footer.push(format!("{excluded} incomplete or preempted cells excluded."));
    }
    let scores: Vec<_> = rows.iter().filter_map(|r| r.score.as_ref()).collect();
    if !scores.is_empty() {
        let lo = scores.iter().map(|s| s.coverage).fold(f64::INFINITY, f64::min) * 100.0;
        let hi = scores.iter().map(|s| s.coverage).fold(0.0, f64::max) * 100.0;
        footer.push(format!(
            "Score coverage {lo:.2}–{hi:.2}% · whiskers are paired-only intervals · hollow scores lack a decided gain."
        ));
    }
    if let Some(method) = &rows[0].floor_method {
        footer.push(format!("First decode benchmark · {method}"));
    }
    if footer.is_empty() {
        footer
            .push("Gaps indicate unavailable values. Lines join measurements with a documented common method.".into());
    }
    let head = 108.0;
    let footer_h = footer.len() as f64 * 20.0 + 25.0;
    let small = panels.len() - 1;
    let height = if wide { 900.0 } else { head + 290.0 + small.div_ceil(2) as f64 * 192.0 + footer_h };
    let plot_h = height - head - footer_h;
    let content = width - 2.0 * pad;
    let mut boxes = Vec::new();
    if wide && small > 0 {
        let side = small.min(2);
        let rest = small - side;
        let upper = if rest == 0 { plot_h } else { plot_h * 0.60 };
        boxes.push(Rect { x: pad, y: head, w: content * 0.61 - 32.0, h: upper - 12.0 });
        for j in 0..side {
            boxes.push(Rect {
                x: pad + content * 0.61,
                y: head + j as f64 * upper / side as f64,
                w: content * 0.39,
                h: upper / side as f64 - 12.0,
            });
        }
        for j in 0..rest {
            let slot = content / rest as f64;
            boxes.push(Rect {
                x: pad + j as f64 * slot,
                y: head + upper + 6.0,
                w: slot - 20.0,
                h: plot_h - upper - 12.0,
            });
        }
    } else {
        let hero = if wide { plot_h } else { 290.0 };
        boxes.push(Rect { x: pad, y: head, w: content, h: hero - 10.0 });
        for j in 0..small {
            let slot = if j + 1 == small && j % 2 == 0 { content } else { content / 2.0 };
            boxes.push(Rect {
                x: pad + (j % 2) as f64 * content / 2.0,
                y: head + hero + (j / 2) as f64 * 192.0,
                w: slot - 14.0,
                h: 184.0,
            });
        }
    }
    let mut d = Document::new()
        .set("width", width)
        .set("height", height)
        .set("viewBox", (0, 0, width, height))
        .set("role", "img")
        .set("font-family", format!("{FONT_FAMILY}, Arial, sans-serif"))
        .set("data-source-sha256", hashes.join(" "))
        .add(Title::new(title))
        .add(Description::new().add(svg::node::Text::new(
            "Release measurements in chronological order. Each data point has an exact-value tooltip.",
        )))
        .add(Rectangle::new().set("width", "100%").set("height", "100%").set("fill", BG))
        .add(text(pad, 49.0, 35.0, INK, ellipsize(title, 35.0, content)).set("font-weight", 700))
        .add(text(
            pad,
            78.0,
            16.0,
            MUTED,
            format!("{} measurements   /   {} – {} UTC", rows.len(), rows[0].date, rows.last().unwrap().date),
        ));
    for (b, p) in boxes.into_iter().zip(panels) {
        d.append(panel_plot(b, p, rows, &notes));
    }
    for (i, f) in footer.iter().enumerate() {
        d.append(text(
            pad,
            height - footer_h + 17.0 + 20.0 * i as f64,
            13.0,
            if i < visible_notes { CHANGE } else { MUTED },
            ellipsize(f, 13.0, content),
        ));
    }
    d.to_string()
}
