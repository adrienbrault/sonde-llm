use std::collections::BTreeSet;

use svg::node::element::{Circle, Description, Group, Line, Polygon, Rectangle, Title};
use svg::{Document, Node};

use super::Row;
use crate::render::Set;
use crate::render::{FONT_FAMILY, ellipsize, fmt_compact, fmt_num, px, text, text_width};

const BG: &str = "#0e151f";
const PANEL: &str = "#151f2c";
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
    Projection,
}
struct Series {
    label: String,
    values: Vec<Option<f64>>,
    bands: Vec<Option<(f64, f64)>>,
}
pub(super) struct Panel {
    title: &'static str,
    unit: String,
    kind: Kind,
    series: Vec<Series>,
}

fn rel_band(v: Option<f64>, pct: Option<f64>) -> Option<(f64, f64)> {
    let (v, pct) = v.zip(pct)?;
    let d = v.abs() * pct / 100.0;
    Some(((v - d).max(0.0), v + d))
}

fn abs_band(v: Option<f64>, half: Option<f64>) -> Option<(f64, f64)> {
    let (v, half) = v.zip(half)?;
    Some(((v - half).max(0.0), v + half))
}

fn fmt_band_pct(pct: f64) -> String {
    let s = format!("{pct:.2}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    format!("±{trimmed}%")
}

fn fmt_band_nats(half: f64) -> String {
    let s = format!("{half:.4}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    format!("±{trimmed}")
}

type BandFn = dyn Fn(&Row, Option<f64>) -> Option<(f64, f64)>;

pub(super) fn panels(rows: &[Row], levels: &BTreeSet<u32>, aggregate: u32, ttft: u32) -> Vec<Panel> {
    let series = |name: String, f: &dyn Fn(&Row) -> Option<f64>| Series {
        label: name,
        values: rows.iter().map(f).collect(),
        bands: vec![None; rows.len()],
    };
    let banded = |name: String, f: &dyn Fn(&Row) -> Option<f64>, b: &BandFn| {
        let values: Vec<Option<f64>> = rows.iter().map(f).collect();
        let bands = rows.iter().zip(&values).map(|(r, &v)| b(r, v)).collect();
        Series { label: name, values, bands }
    };
    let latest_floor_band = rows.iter().rev().find_map(|r| r.floor_band_pct);
    let latest_prefill_band = rows.iter().rev().find_map(|r| r.prefill_band_pct);
    let latest_kl_band = rows.iter().rev().find_map(|r| r.kl_band);
    let with_band = |base: String, tag: Option<String>| match tag {
        Some(t) => format!("{base} · band {t}"),
        None => base,
    };
    let floor = levels
        .iter()
        .map(|n| banded(format!("c{n}"), &|r| r.floor.get(n)?.decode, &|r, v| rel_band(v, r.floor_band_pct)))
        .collect();
    let mut panels = vec![
        Panel {
            title: "Per-stream decode",
            unit: with_band(
                if rows.iter().any(|r| r.mean_decode) {
                    "Output tokens/s per stream · statistic by benchmark"
                } else {
                    "Median output tokens/s per stream"
                }
                .into(),
                latest_floor_band.map(fmt_band_pct),
            ),
            kind: Kind::Floor,
            series: floor,
        },
        Panel {
            title: "Aggregate decode",
            unit: with_band(
                format!("Measured output tokens/s · {}", streams(aggregate)),
                latest_floor_band.map(fmt_band_pct),
            ),
            kind: Kind::Floor,
            series: vec![banded(String::new(), &|r| r.floor.get(&aggregate)?.aggregate, &|r, v| {
                rel_band(v, r.floor_band_pct)
            })],
        },
        Panel {
            title: "Time to first token",
            unit: format!("Milliseconds · {}", streams(ttft)),
            kind: Kind::Floor,
            series: vec![
                series("p50".into(), &|r| r.floor.get(&ttft)?.ttft),
                series("p99".into(), &|r| r.floor.get(&ttft)?.tail),
            ],
        },
        Panel {
            title: "Prefill throughput",
            unit: with_band(
                if rows.iter().any(|r| r.legacy && r.prefill.is_some()) {
                    "Input tokens/s · method by benchmark"
                } else {
                    "Mean input tokens/s · cached appends when measured"
                }
                .into(),
                latest_prefill_band.map(fmt_band_pct),
            ),
            kind: Kind::Prefill,
            series: vec![banded(String::new(), &|r| r.prefill, &|r, v| rel_band(v, r.prefill_band_pct))],
        },
        Panel {
            title: "KV capacity",
            unit: "Million GPU KV tokens".into(),
            kind: Kind::Capacity,
            series: vec![series(String::new(), &|r| r.pool)],
        },
        Panel {
            title: "Divergence from reference",
            unit: with_band("Mean KL · nats · lower is better".into(), latest_kl_band.map(fmt_band_nats)),
            kind: Kind::Kl,
            series: vec![banded(String::new(), &|r| r.kl, &|r, v| abs_band(v, r.kl_band))],
        },
        Panel {
            title: "Workload score",
            unit: "Covered seconds saved per baseline request-hour".into(),
            kind: Kind::Score,
            series: vec![series(String::new(), &|r| Some(r.score.as_ref()?.value))],
        },
        Panel {
            title: "Modeled workload score",
            unit: "Seconds saved per baseline request-hour".into(),
            kind: Kind::Projection,
            series: vec![series(String::new(), &|r| Some(r.projection.as_ref()?.saved_s_per_request_hour))],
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
    if matches!(kind, Kind::Score | Kind::Projection) {
        return (false, None);
    }
    if kind == Kind::Capacity {
        return (true, None);
    }
    if kind == Kind::Kl {
        if a.kl_method != b.kl_method
            && let Some(s) = &b.kl_method
        {
            return (false, Some(s.clone()));
        }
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
    if kind == Kind::Floor && a.mean_decode != b.mean_decode {
        return (false, Some("Per-stream statistic changed".into()));
    }
    (new.is_some() || !a.legacy && a.fingerprint.is_some() && a.fingerprint == b.fingerprint, None)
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
    let formatted = fmt_compact(n);
    let digits = formatted.trim_end_matches(char::is_alphabetic);
    if digits.contains('.') {
        format!("{}{}", digits.trim_end_matches('0').trim_end_matches('.'), &formatted[digits.len()..])
    } else {
        formatted
    }
}

fn streams(n: u32) -> String {
    format!("{n} {}", if n == 1 { "stream" } else { "streams" })
}

#[derive(Clone, Copy)]
struct Rect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

// Use a labelled, rounded range for trends. Scores retain zero and their confidence bounds.
fn scale(p: &Panel, rows: &[Row]) -> (f64, f64, f64) {
    let mut range = p
        .series
        .iter()
        .flat_map(|s| s.values.iter().flatten().copied().chain(s.bands.iter().flatten().flat_map(|&(lo, hi)| [lo, hi])))
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
    if p.kind == Kind::Score {
        for s in rows.iter().filter_map(|r| r.score.as_ref()) {
            range.0 = range.0.min(s.low.unwrap_or(s.value)).min(0.0);
            range.1 = range.1.max(s.high.unwrap_or(s.value)).max(0.0);
        }
    }
    if p.kind == Kind::Projection {
        for estimate in rows.iter().filter_map(|r| r.projection.as_ref()) {
            range.0 = range.0.min(estimate.sensitivity_low).min(0.0);
            range.1 = range.1.max(estimate.sensitivity_high).max(0.0);
        }
    }
    let (lo, hi) = range;
    let span = (hi - lo).max(hi.abs() * 0.06).max(if hi == 0.0 { 1.0 } else { 0.0 });
    let target = span / 3.0;
    let power = 10f64.powf(target.log10().floor());
    let step = [1.0, 2.0, 2.5, 5.0, 10.0].into_iter().map(|n| n * power).find(|&n| n >= target).unwrap_or(target);
    let mut low = ((lo - span * 0.025) / step).floor() * step;
    if lo >= 0.0 {
        low = low.max(0.0);
    }
    let high = ((hi + span * 0.025) / step).ceil() * step;
    (low, high.max(low + step), step)
}

fn surface(b: Rect) -> Rectangle {
    Rectangle::new()
        .set("x", b.x)
        .set("y", b.y)
        .set("width", b.w)
        .set("height", b.h)
        .set("rx", 12)
        .set("fill", PANEL)
        .set("stroke", "#293649")
}

fn last_value(v: f64, kind: Kind) -> String {
    if kind == Kind::Kl {
        format!("{v:.4}")
    } else if kind == Kind::Capacity {
        format!("{v:.2}M")
    } else if v.abs() >= 10.0 {
        fmt_num(v, 0)
    } else {
        number(v)
    }
}

fn panel_plot(b: Rect, p: &Panel, rows: &[Row], notes: &[(usize, String)], hero: bool) -> Group {
    let mut g = Group::new().add(surface(b));
    let Rect { x, y, w, h } = b;
    let color_at = |i: usize| {
        let slot = match p.title {
            "Time to first token" => {
                if p.series[i].label == "p99" {
                    1
                } else {
                    2
                }
            }
            "Prefill throughput" | "KV capacity" => 1,
            "Divergence from reference" => 3,
            "Workload score" | "Modeled workload score" => 2,
            _ => i,
        };
        COLORS[slot % COLORS.len()]
    };
    let inset = if hero { 20.0 } else { 16.0 };
    let title_size = if hero { 24.0 } else { 18.0 };
    g.append(text(x + inset, y + 29.0, title_size, INK, p.title).set("font-weight", 700));
    let latest = rows.len() - 1;
    let direct = hero
        && !p.series.is_empty()
        && p.series.len() <= 6
        && p.series.iter().all(|s| !s.label.is_empty() && s.values[latest].is_some());
    let values = p
        .series
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let v = s.values[latest].map_or_else(|| "—".into(), |v| last_value(v, p.kind));
            let label = if s.label.is_empty() {
                v
            } else if let Some(n) = s.label.strip_prefix('c').and_then(|n| n.parse().ok()) {
                format!("{} · {v}", streams(n))
            } else {
                format!("{}  {v}", s.label)
            };
            (color_at(i), label)
        })
        .collect::<Vec<_>>();
    g.append(text(x + inset, y + 49.0, 13.0, MUTED, ellipsize(&p.unit, 13.0, w - inset * 2.0)));
    let mut label_baseline = y + 72.0;
    if !direct {
        let max_w = w - inset * 2.0;
        let item_gap = 16.0;
        let mut rows_out: Vec<Vec<(&str, &str, f64)>> = vec![Vec::new()];
        let mut row_w = 0.0;
        for (color, label) in &values {
            let item_w = 13.0 + text_width(label, 15.0);
            let add_w = if rows_out.last().is_some_and(|r| !r.is_empty()) { item_gap + item_w } else { item_w };
            if !rows_out.last().is_some_and(Vec::is_empty) && row_w + add_w > max_w {
                rows_out.push(Vec::new());
                row_w = 0.0;
            }
            if !rows_out.last().is_some_and(Vec::is_empty) {
                row_w += item_gap;
            }
            row_w += item_w;
            rows_out.last_mut().unwrap().push((*color, label.as_str(), item_w));
        }
        for (ri, r) in rows_out.iter().enumerate() {
            if ri > 0 {
                label_baseline += 18.0;
            }
            let total_w: f64 =
                r.iter().map(|(_, _, iw)| *iw).sum::<f64>() + item_gap * r.len().saturating_sub(1) as f64;
            let mut lx = (x + w - inset - total_w).max(x + inset);
            for (color, label, item_w) in r {
                g.append(
                    Circle::new().set("cx", lx + 3.5).set("cy", label_baseline - 5.0).set("r", 3.5).set("fill", *color),
                );
                g.append(text(lx + 13.0, label_baseline, 15.0, color, *label).set("font-weight", 700));
                lx += item_w + item_gap;
            }
        }
    }
    let named_methods = direct && p.kind == Kind::Floor;
    let top = if direct { y + 77.0 } else { label_baseline + 13.0 };
    let label_room =
        if direct { values.iter().map(|(_, label)| text_width(label, 15.0)).fold(0.0, f64::max) + 24.0 } else { 0.0 };
    let (left, right, bottom) = (x + 55.0, x + w - inset - label_room, y + h - 26.0);
    let at = |i: usize| {
        if rows.len() == 1 { (left + right) / 2.0 } else { left + (right - left) * i as f64 / (rows.len() - 1) as f64 }
    };
    let (low, high, step) = scale(p, rows);
    let ay = |v: f64| bottom - (bottom - top) * (v - low) / (high - low);
    for tick in 0..=((high - low) / step).round() as usize {
        let v = low + step * tick as f64;
        let y = ay(v);
        g.append(rule(left, y, right, y, GRID, 0.8));
        g.append(text(left - 7.0, y + 3.5, 11.0, MUTED, number(v)).set("text-anchor", "end"));
    }
    if low < 0.0 && high > 0.0 {
        g.append(rule(left, ay(0.0), right, ay(0.0), MUTED, 1.0));
    }
    let tick_count = (((right - left) / 96.0) as usize).max(2).min(rows.len());
    let space = ((right - left) / (tick_count.max(2) - 1) as f64 - 10.0).clamp(40.0, 140.0);
    let mut chosen: Vec<usize> = (0..tick_count)
        .map(|k| if tick_count > 1 { (k * (rows.len() - 1) + (tick_count - 1) / 2) / (tick_count - 1) } else { 0 })
        .collect();
    chosen.dedup();
    let last_idx = rows.len() - 1;
    let last_label = ellipsize(&rows[last_idx].label, 12.0, space);
    let last_left = at(last_idx) - text_width(&last_label, 12.0) / 2.0;
    let mut prev_right = f64::NEG_INFINITY;
    for &i in &chosen {
        let lbl = ellipsize(&rows[i].label, 12.0, space);
        let lw = text_width(&lbl, 12.0);
        let cx = at(i);
        let x_left = cx - lw / 2.0;
        let x_right = cx + lw / 2.0;
        if i != 0 && i != last_idx && (x_left < prev_right + 10.0 || x_right > last_left - 10.0) {
            continue;
        }
        g.append(text(cx, bottom + 18.0, 12.0, MUTED, lbl).set("text-anchor", "middle"));
        prev_right = x_right;
    }
    // Put the method name on the hero where the segment is long enough to read it.
    if named_methods {
        let mut begin = 0;
        for end in (1..=rows.len()).filter(|&i| i == rows.len() || edge(&rows[i - 1], &rows[i], p.kind).1.is_some()) {
            let method = rows[begin].floor_method.as_deref();
            let start_x = if begin == 0 { left } else { (at(begin - 1) + at(begin)) / 2.0 + 8.0 };
            let end_x = if end == rows.len() { right } else { (at(end - 1) + at(end)) / 2.0 - 8.0 };
            if let Some(method) = method
                && text_width(method, 12.0) <= end_x - start_x
            {
                g.append(text(start_x, top - 8.0, 12.0, CHANGE, method));
            }
            begin = end;
        }
    }
    for i in 1..rows.len() {
        if let (_, Some(reason)) = edge(&rows[i - 1], &rows[i], p.kind) {
            let at = (at(i - 1) + at(i)) / 2.0;
            let n = notes.iter().position(|v| v == &(i, reason.clone())).unwrap() + 1;
            g.append(rule(at, top, at, bottom, CHANGE, 1.0).set("stroke-dasharray", "3 5").add(Title::new(&reason)));
            g.append(
                Rectangle::new()
                    .set("x", at - 7.5)
                    .set("y", top)
                    .set("width", 15)
                    .set("height", 15)
                    .set("rx", 4)
                    .set("fill", "#443a2b"),
            );
            g.append(
                text(at, top + 11.5, 10.5, CHANGE, n.to_string()).set("font-weight", 700).set("text-anchor", "middle"),
            );
        }
    }
    // Draw translucent noise ribbons (with crisp hairline bounds) behind the data lines, breaking at every regime edge.
    let has_bands = p.series.iter().any(|s| s.bands.iter().any(Option::is_some));
    let band_opacity = if p.series.len() > 1 { 0.18 } else { 0.26 };
    for (j, s) in p.series.iter().enumerate() {
        let color = color_at(j);
        let mut seg: Vec<(f64, f64, f64)> = Vec::new();
        let flush = |g: &mut Group, seg: &mut Vec<(f64, f64, f64)>| {
            if seg.len() >= 2 {
                let mut pts = Vec::with_capacity(seg.len() * 2);
                for &(cx, _, hi) in seg.iter() {
                    pts.push(format!("{},{}", px(cx), px(ay(hi))));
                }
                for &(cx, lo, _) in seg.iter().rev() {
                    pts.push(format!("{},{}", px(cx), px(ay(lo))));
                }
                g.append(
                    Polygon::new()
                        .set("points", pts.join(" "))
                        .set("fill", color)
                        .set("fill-opacity", band_opacity)
                        .set("stroke", "none"),
                );
                for k in 1..seg.len() {
                    let (x0, lo0, hi0) = seg[k - 1];
                    let (x1, lo1, hi1) = seg[k];
                    g.append(rule(x0, ay(hi0), x1, ay(hi1), color, 0.8).set("stroke-opacity", 0.45));
                    g.append(rule(x0, ay(lo0), x1, ay(lo1), color, 0.8).set("stroke-opacity", 0.45));
                }
            } else if let Some(&(cx, lo, hi)) = seg.first() {
                g.append(rule(cx, ay(lo), cx, ay(hi), color, 1.6).set("stroke-opacity", 0.6));
                for cap in [lo, hi] {
                    g.append(rule(cx - 2.5, ay(cap), cx + 2.5, ay(cap), color, 1.0).set("stroke-opacity", 0.6));
                }
            }
            seg.clear();
        };
        for (i, band) in s.bands.iter().enumerate() {
            let connected = i > 0 && !seg.is_empty() && edge(&rows[i - 1], &rows[i], p.kind).0;
            if !connected {
                flush(&mut g, &mut seg);
            }
            if let Some((lo, hi)) = band {
                seg.push((at(i), *lo, *hi));
            } else {
                flush(&mut g, &mut seg);
            }
        }
        flush(&mut g, &mut seg);
    }
    let stroke_w = if hero {
        if has_bands { 2.2 } else { 2.8 }
    } else if has_bands {
        1.6
    } else {
        2.1
    };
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
                let line = rule(at(i - 1), ay(old), cx, cy, color, stroke_w);
                g.append(if rows[i].legacy { line.set("stroke-dasharray", "5 3") } else { line });
            }
            let mut hollow = rows[i].legacy;
            let mut desc = format!("{} · {} UTC · {} {}: {v}", rows[i].label, rows[i].date, p.title, s.label);
            if let Some((lo, hi)) = s.bands[i] {
                desc += &format!(" (band {lo:.4}–{hi:.4})");
            }
            let method = match p.kind {
                Kind::Floor => rows[i].floor_method.as_deref(),
                Kind::Prefill => rows[i].prefill_method.as_deref(),
                Kind::Kl => rows[i].kl_method.as_deref(),
                _ => None,
            };
            if let Some(method) = method {
                desc += &format!(" · {method}");
            }
            if p.kind == Kind::Projection
                && let Some(e) = &rows[i].projection
            {
                hollow = true;
                desc += &format!(
                    " · {} vs {} · sensitivity {}–{} s per baseline request-hour",
                    e.profile,
                    rows[i - 1].label,
                    e.sensitivity_low,
                    e.sensitivity_high
                );
                g.append(rule(cx, ay(e.sensitivity_low), cx, ay(e.sensitivity_high), color, 1.4));
                for cap in [e.sensitivity_low, e.sensitivity_high] {
                    g.append(rule(cx - 3.0, ay(cap), cx + 3.0, ay(cap), color, 1.4));
                }
            }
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
                    .set(
                        "r",
                        if i == latest {
                            4.0
                        } else if hero {
                            2.6
                        } else {
                            2.1
                        },
                    )
                    .set("stroke", color)
                    .set("stroke-width", 1.3)
                    .set("fill", if hollow { PANEL } else { color })
                    .add(Title::new(desc)),
            );
        }
    }
    if direct {
        // Keep close series legible while preserving the endpoint's actual position.
        let mut ends: Vec<_> = p.series.iter().enumerate().map(|(i, s)| (ay(s.values[latest].unwrap()), i)).collect();
        ends.sort_by(|a, b| a.0.total_cmp(&b.0));
        let gap = 17.0;
        let mut last_y = top - gap;
        let count = ends.len();
        for (k, (cy, i)) in ends.into_iter().enumerate() {
            let ly = cy.max(last_y + gap).min(bottom - (count - 1 - k) as f64 * gap);
            let (color, label) = &values[i];
            g.append(rule(right + 4.0, cy, right + 13.0, ly, color, 1.2));
            g.append(text(right + 17.0, ly + 5.0, 15.0, color, label).set("font-weight", 700));
            last_y = ly;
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
    let width = if wide { 1280.0 } else { 1000.0 };
    let pad = 18.0;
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
    if let Some((i, estimate)) = rows.iter().enumerate().rev().find_map(|(i, r)| Some((i, r.projection.as_ref()?))) {
        footer.push(format!(
            "{} vs {} · {} · model sensitivity {}–{} s per baseline request-hour.",
            rows[i].label,
            rows[i - 1].label,
            estimate.profile,
            number(estimate.sensitivity_low),
            number(estimate.sensitivity_high)
        ));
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
    if let Some(method) = &rows[0].floor_method
        && (notes.is_empty() || panels.first().is_none_or(|p| p.title != "Per-stream decode"))
    {
        footer.push(format!("First decode benchmark · {method}"));
    }
    if footer.is_empty() {
        footer
            .push("Gaps indicate unavailable values. Lines join measurements with a documented common method.".into());
    }
    let gap = 12.0;
    let content = width - 2.0 * pad;
    let columns = if wide { 3 } else { 2 };
    let small = panels.len() - 1;
    let slot = (content - (columns - 1) as f64 * gap) / columns as f64;
    let head = 78.0;
    let note_tile = !small.is_multiple_of(columns)
        && footer.len() <= 5
        && footer.iter().all(|f| text_width(f, 12.0) < (slot - 32.0) * 1.8);
    let note_width = if note_tile { slot } else { content };
    let mut lines = Vec::new();
    for (i, note) in footer.iter().enumerate() {
        let color = if i < visible_notes { CHANGE } else { MUTED };
        let badge = (note_tile && i < visible_notes).then_some(i + 1);
        let note = if badge.is_some() { note.split_once(' ').unwrap().1.trim_start() } else { note };
        let font = if badge.is_some() { 13.0 } else { 12.0 };
        let avail = note_width - if badge.is_some() { 56.0 } else { 36.0 };
        let mut first = true;
        let mut line = String::new();
        for word in note.split_whitespace() {
            if !line.is_empty() && text_width(&format!("{line} {word}"), font) > avail {
                lines.push((color, line, badge, first));
                first = false;
                line = String::new();
            }
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(word);
        }
        lines.push((color, line, badge, first));
    }
    if wide && lines.len() > 6 {
        lines.truncate(5);
        lines.push((MUTED, "Additional notes appear in the README chart.".into(), None, true));
    }
    let footer_h = if note_tile { 0.0 } else { 45.0 + lines.len() as f64 * 17.0 + gap };
    let tile_rows = small.div_ceil(columns);
    let standard_tile = 184.0_f64.max(if note_tile { 46.0 + lines.len() as f64 * 17.0 } else { 0.0 });
    let height = if wide { 720.0 } else { head + 244.0 + tile_rows as f64 * (standard_tile + gap) + footer_h + pad };
    let available = height - head - pad - footer_h;
    let hero_h = if small == 0 {
        available
    } else if wide {
        (available * 0.43).min(available - tile_rows as f64 * (140.0 + gap))
    } else {
        244.0
    };
    let tile_h = if tile_rows > 0 { (available - hero_h) / tile_rows as f64 - gap } else { 0.0 };
    let hero = Rect { x: pad, y: head, w: content, h: hero_h };
    let tile = |i: usize| Rect {
        x: pad + (i % columns) as f64 * (slot + gap),
        y: head + hero_h + gap + (i / columns) as f64 * (tile_h + gap),
        w: slot,
        h: tile_h,
    };
    let note_box = if note_tile {
        tile(small)
    } else {
        Rect { x: pad, y: height - pad - footer_h + gap, w: content, h: footer_h - gap }
    };
    let mut d = Document::new()
        .set("width", if wide { 1600.0 } else { width })
        .set("height", if wide { 900.0 } else { height })
        .set("viewBox", (0, 0, width, height))
        .set("role", "img")
        .set("font-family", format!("{FONT_FAMILY}, Arial, sans-serif"))
        .set("data-source-sha256", hashes.join(" "))
        .add(Title::new(title))
        .add(Description::new().add(svg::node::Text::new(
            "Release measurements in chronological order. Each data point has an exact-value tooltip.",
        )))
        .add(Rectangle::new().set("width", "100%").set("height", "100%").set("fill", BG))
        .add(
            text(pad, 37.0, if wide { 31.0 } else { 27.0 }, INK, ellipsize(title, 31.0, content))
                .set("font-weight", 700),
        )
        .add(text(
            pad,
            62.0,
            14.0,
            MUTED,
            format!("{} measurements  ·  {} – {} UTC", rows.len(), rows[0].date, rows.last().unwrap().date),
        ));
    let last = &rows.last().unwrap().label;
    d.append(
        text(width - pad, 62.0, 14.0, INK, format!("Latest values · {}", ellipsize(last, 14.0, content / 3.0)))
            .set("text-anchor", "end")
            .set("font-weight", 700),
    );
    d.append(panel_plot(hero, &panels[0], rows, &notes, true));
    for (i, p) in panels[1..].iter().enumerate() {
        d.append(panel_plot(tile(i), p, rows, &notes, false));
    }
    d.append(surface(note_box));
    let nx = note_box.x + 16.0;
    d.append(
        text(
            nx,
            note_box.y + 26.0,
            16.0,
            INK,
            if notes.is_empty() { "Reading the chart" } else { "Benchmark changes" },
        )
        .set("font-weight", 700),
    );
    let mut y = note_box.y + 48.0;
    for (i, (color, line, badge, first)) in lines.iter().enumerate() {
        if i > 0 {
            y += if note_tile && lines.len() <= 5 && *first { 24.0 } else { 17.0 };
        }
        if let Some(n) = badge {
            if *first {
                d.append(
                    Rectangle::new()
                        .set("x", nx)
                        .set("y", y - 12.0)
                        .set("width", 17)
                        .set("height", 17)
                        .set("rx", 4)
                        .set("fill", "#443a2b"),
                );
                d.append(
                    text(nx + 8.5, y + 0.5, 11.5, CHANGE, n.to_string())
                        .set("text-anchor", "middle")
                        .set("font-weight", 700),
                );
            }
            d.append(text(nx + 23.0, y, 13.0, INK, ellipsize(line, 13.0, note_box.w - 51.0)));
        } else {
            d.append(text(nx, y, 12.0, color, ellipsize(line, 12.0, note_box.w - 32.0)));
        }
    }
    d.to_string()
}
