//! Multi-arm comparison of qualify receipts as one self-contained dark HTML report.
//!
//! Charts are built as `charming::Chart` ECharts options serialized deterministically into the HTML alongside a
//! pure-HTML/CSS dark-mode comparison table so the report remains readable offline and without JavaScript. The same
//! inputs always produce the same bytes.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use charming::Chart;
use charming::component::{Axis, Grid, Legend, LegendType, Title};
use charming::element::{
    AxisLabel, AxisLine, AxisPointer, AxisPointerType, AxisType, Color, ItemStyle, Label, LabelPosition, LineStyle,
    NameLocation, SplitLine, TextStyle, Tooltip, Trigger,
};
use charming::series::{Bar, Line, Scatter};
use serde::Serialize;
use serde_json::{Map, Value};

use super::{DARK, fmt_rate, kind_label};
use crate::bench::receipt::{Cell, CellKind, Receipt, fmt_depth};

pub const SCHEMA: &str = "sonde-llm/compare/v1";

const COLOURS: [&str; 8] = ["#3d9bff", "#ff7a2f", "#00c79a", "#c792ea", "#ffd166", "#ff6b8a", "#7ee0ff", "#e6edf3"];
const FONTS: &str = "system-ui, -apple-system, 'Segoe UI', 'DejaVu Sans', sans-serif";
const ECHARTS_CDN: &str = "https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js";

/// One arm of a comparison: its qualify or receipt file, plus KL and external-eval numbers when supplied.
#[derive(Debug, Clone)]
pub struct Arm {
    pub label: String,
    pub receipt: Receipt,
    pub kl: Option<KlMetrics>,
    pub eval: BTreeMap<String, f64>,
}

/// Mean KL, top-1 agreement and decode agreement pulled out of a KL report of any nearby shape.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KlMetrics {
    pub mean_kl: Option<f64>,
    pub top1_agreement: Option<f64>,
    pub decode_agreement: Option<f64>,
}

impl KlMetrics {
    fn is_empty(&self) -> bool {
        self.mean_kl.is_none() && self.top1_agreement.is_none() && self.decode_agreement.is_none()
    }
}

/// Files a `compare` invocation reads. The first arm is the baseline.
#[derive(Debug, Clone)]
pub struct Sources {
    pub title: Option<String>,
    pub arms: Vec<(String, std::path::PathBuf)>,
    pub kl: Vec<(String, std::path::PathBuf)>,
    pub eval: Vec<(String, std::path::PathBuf)>,
}

/// In-memory inputs. [`build`] does not touch the disk.
#[derive(Debug, Clone)]
pub struct Input {
    pub title: Option<String>,
    pub arms: Vec<Arm>,
}

/// One cell of the comparison table.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CellValue {
    pub arm: String,
    pub value: Option<f64>,
    pub delta_pct: Option<f64>,
    pub best: bool,
}

/// One metric, with a cell per arm in arm order.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Row {
    pub id: String,
    pub label: String,
    pub unit: String,
    /// `true` when a larger number is the better one (rates, agreement, eval scores). Mean KL is `false`.
    pub higher_better: bool,
    pub cells: Vec<CellValue>,
}

/// The rendered comparison. [`Report::to_json`] is the `--json-out` document; it omits the HTML and Markdown.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    pub schema: &'static str,
    pub title: String,
    pub baseline: String,
    pub arms: Vec<String>,
    pub rows: Vec<Row>,
    pub html: String,
    pub markdown: String,
}

#[derive(Serialize)]
struct JsonOut<'a> {
    schema: &'a str,
    title: &'a str,
    baseline: &'a str,
    arms: &'a [String],
    rows: &'a [Row],
}

impl Report {
    pub fn to_json(&self) -> Value {
        serde_json::to_value(JsonOut {
            schema: self.schema,
            title: &self.title,
            baseline: &self.baseline,
            arms: &self.arms,
            rows: &self.rows,
        })
        .expect("compare report is json")
    }
}

/// Percent change of `value` against `baseline`. `None` when the baseline is zero or either side is not finite,
/// so a missing baseline never becomes an infinite delta.
pub fn delta_pct(value: f64, baseline: f64) -> Option<f64> {
    if !value.is_finite() || !baseline.is_finite() || baseline == 0.0 {
        return None;
    }
    let d = (value - baseline) / baseline * 100.0;
    d.is_finite().then_some(d)
}

/// Reads the arm receipts and the optional KL and eval files and builds the report.
pub fn load(sources: &Sources) -> Result<Report, String> {
    if sources.arms.len() < 2 {
        return Err("compare needs at least two --arm receipts".into());
    }
    let mut seen = BTreeSet::new();
    let mut arms = Vec::with_capacity(sources.arms.len());
    for (label, path) in &sources.arms {
        if !seen.insert(label.as_str()) {
            return Err(format!("arm {label} given twice"));
        }
        arms.push(Arm { label: label.clone(), receipt: read_receipt(path)?, kl: None, eval: BTreeMap::new() });
    }
    attach_kl(&mut arms, &sources.kl)?;
    attach_eval(&mut arms, &sources.eval)?;
    build(&Input { title: sources.title.clone(), arms })
}

/// Builds the report from receipts already in memory.
pub fn build(input: &Input) -> Result<Report, String> {
    if input.arms.len() < 2 {
        return Err("compare needs at least two arms".into());
    }
    let mut seen = BTreeSet::new();
    for arm in &input.arms {
        check_label(&arm.label)?;
        if !seen.insert(arm.label.as_str()) {
            return Err(format!("arm {} given twice", arm.label));
        }
    }
    let title = title_of(input)?;
    let arms: Vec<String> = input.arms.iter().map(|a| a.label.clone()).collect();
    let rows = metric_rows(&input.arms);
    let charts = charts_echarts(&input.arms, &rows);
    let html = page(&title, &arms, &rows, &charts);
    let markdown = markdown(&title, &arms[0], &arms, &rows);
    Ok(Report { schema: SCHEMA, title, baseline: arms[0].clone(), arms, rows, html, markdown })
}

/// Mean KL, top-1 agreement and decode agreement, from the first matching number in key-priority then shallowest
/// order. Agreement numbers in `(1, 100]` are read as percents.
pub fn extract_kl(value: &Value) -> KlMetrics {
    KlMetrics {
        mean_kl: pick(value, MEAN_KEYS),
        top1_agreement: pick(value, TOP1_KEYS),
        decode_agreement: pick(value, DECODE_KEYS),
    }
}

/// External eval scores. A `metrics` object wins; otherwise the numeric fields of the top-level object. Names such
/// as `schema` and `status` are not scores.
pub fn extract_eval(value: &Value) -> BTreeMap<String, f64> {
    let Some(obj) = value.as_object() else { return BTreeMap::new() };
    match obj.get("metrics").and_then(Value::as_object) {
        Some(metrics) => numeric_fields(metrics),
        None => numeric_fields(obj),
    }
}

const MEAN_KEYS: &[(&str, u8, bool)] =
    &[("meankl", 0, false), ("klmean", 1, false), ("meanklnats", 2, false), ("kl", 3, false)];
const TOP1_KEYS: &[(&str, u8, bool)] = &[("top1agreement", 0, true), ("top1", 1, true)];
const DECODE_KEYS: &[(&str, u8, bool)] = &[("decodeagreement", 0, true), ("greedyagreement", 1, true)];

fn attach_kl(arms: &mut [Arm], files: &[(String, std::path::PathBuf)]) -> Result<(), String> {
    for (label, path) in files {
        let arm = arms.iter_mut().find(|a| a.label == *label).ok_or_else(|| format!("--kl {label} is not an arm"))?;
        if arm.kl.is_some() {
            return Err(format!("--kl {label} given twice"));
        }
        let metrics = extract_kl(&read_value(path)?);
        if metrics.is_empty() {
            return Err(format!("{}: no mean KL, top-1 agreement or decode agreement", path.display()));
        }
        arm.kl = Some(metrics);
    }
    Ok(())
}

fn attach_eval(arms: &mut [Arm], files: &[(String, std::path::PathBuf)]) -> Result<(), String> {
    for (label, path) in files {
        let arm = arms.iter_mut().find(|a| a.label == *label).ok_or_else(|| format!("--eval {label} is not an arm"))?;
        if !arm.eval.is_empty() {
            return Err(format!("--eval {label} given twice"));
        }
        let metrics = extract_eval(&read_value(path)?);
        if metrics.is_empty() {
            return Err(format!("{}: no numeric eval metrics", path.display()));
        }
        arm.eval = metrics;
    }
    Ok(())
}

fn read_receipt(path: &Path) -> Result<Receipt, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let receipt: Receipt = serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    receipt.validate().map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(receipt)
}

fn read_value(path: &Path) -> Result<Value, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn check_label(label: &str) -> Result<(), String> {
    if label.is_empty() || label.chars().any(|c| c.is_control() || c == '|') {
        return Err(format!("arm label {label:?} must be a single non-empty line without '|'"));
    }
    Ok(())
}

fn title_of(input: &Input) -> Result<String, String> {
    match &input.title {
        Some(title) => {
            let title = title.trim();
            if title.is_empty() || title.chars().any(char::is_control) {
                return Err("title must be a non-empty single line".into());
            }
            Ok(title.to_string())
        }
        None => Ok(input.arms.iter().map(|a| a.label.as_str()).collect::<Vec<_>>().join(" vs ")),
    }
}

fn metric_rows(arms: &[Arm]) -> Vec<Row> {
    let mut rows = Vec::new();
    for kind in [CellKind::Floor, CellKind::Ceiling, CellKind::FloorLong] {
        for n in concurrencies(arms, kind) {
            let values = arms.iter().map(|a| decode_at(a, kind, n)).collect();
            push_row(
                &mut rows,
                format!("decode.{}.c{n}", kind_id(kind)),
                format!("{} decode · c{n}", kind_label(kind)),
                "tok/s",
                true,
                arms,
                values,
            );
        }
    }
    for (id, label) in prefill_slots(arms) {
        let values = arms.iter().map(|a| prefill_at(a, &id)).collect();
        push_row(&mut rows, id, label, "tok/s", true, arms, values);
    }
    push_row(&mut rows, "kl.mean".into(), "Mean KL".into(), "nats", false, arms, kl_values(arms, |k| k.mean_kl));
    push_row(
        &mut rows,
        "kl.top1".into(),
        "Top-1 agreement".into(),
        "agreement",
        true,
        arms,
        kl_values(arms, |k| k.top1_agreement),
    );
    push_row(
        &mut rows,
        "kl.decode_agreement".into(),
        "Decode agreement".into(),
        "agreement",
        true,
        arms,
        kl_values(arms, |k| k.decode_agreement),
    );
    let mut eval_names: BTreeSet<&str> = BTreeSet::new();
    for arm in arms {
        eval_names.extend(arm.eval.keys().map(String::as_str));
    }
    for name in eval_names {
        let values = arms.iter().map(|a| a.eval.get(name).copied()).collect();
        push_row(&mut rows, format!("eval.{name}"), name.into(), "score", true, arms, values);
    }
    rows
}

fn push_row(
    rows: &mut Vec<Row>,
    id: String,
    label: String,
    unit: &str,
    higher_better: bool,
    arms: &[Arm],
    values: Vec<Option<f64>>,
) {
    if values.iter().all(Option::is_none) {
        return;
    }
    let flags = best_flags(&values, higher_better);
    let base = values.first().copied().flatten();
    let cells = arms
        .iter()
        .zip(values)
        .zip(flags)
        .enumerate()
        .map(|(i, ((arm, value), best))| CellValue {
            arm: arm.label.clone(),
            delta_pct: if i == 0 { None } else { value.zip(base).and_then(|(v, b)| delta_pct(v, b)) },
            value,
            best,
        })
        .collect();
    rows.push(Row { id, label, unit: unit.into(), higher_better, cells });
}

fn best_flags(values: &[Option<f64>], higher_better: bool) -> Vec<bool> {
    let best = values.iter().copied().flatten().reduce(|a, b| match (higher_better, a.total_cmp(&b)) {
        (true, std::cmp::Ordering::Less) => b,
        (false, std::cmp::Ordering::Greater) => b,
        _ => a,
    });
    values.iter().map(|v| v.is_some_and(|n| best.is_some_and(|b| n == b))).collect()
}

fn kind_id(kind: CellKind) -> &'static str {
    match kind {
        CellKind::Floor => "floor",
        CellKind::Ceiling => "ceiling",
        CellKind::FloorLong => "floor-long",
        CellKind::Prefill => "prefill",
    }
}

fn decode_rate(c: &Cell) -> Option<f64> {
    c.decode_aggregate_tok_s
        .filter(|v| v.is_finite())
        .or_else(|| if c.concurrency == 1 { c.decode_tok_s_p50.filter(|v| v.is_finite()) } else { None })
}

fn decode_at(arm: &Arm, kind: CellKind, concurrency: u32) -> Option<f64> {
    arm.receipt.cells.iter().find(|c| c.kind == kind && c.concurrency == concurrency).and_then(decode_rate)
}

fn concurrencies(arms: &[Arm], kind: CellKind) -> Vec<u32> {
    let mut found = BTreeSet::new();
    for arm in arms {
        for c in &arm.receipt.cells {
            if c.kind == kind && decode_rate(c).is_some() {
                found.insert(c.concurrency);
            }
        }
    }
    found.into_iter().collect()
}

fn prefill_id(c: &Cell) -> String {
    match c.depth_tokens() {
        Some(n) => format!("prefill.{n}"),
        None => format!("prefill.id.{}", c.id),
    }
}

fn prefill_label(c: &Cell) -> String {
    match c.depth_label() {
        Some(depth) => format!("Prefill · {depth}"),
        None => format!("Prefill · {}", c.id),
    }
}

fn prefill_slots(arms: &[Arm]) -> Vec<(String, String)> {
    let mut labels: BTreeMap<String, String> = BTreeMap::new();
    for arm in arms {
        for c in arm.receipt.cells.iter().filter(|c| c.kind == CellKind::Prefill && c.prefill_tok_s.is_some()) {
            labels.entry(prefill_id(c)).or_insert_with(|| prefill_label(c));
        }
    }
    let mut slots: Vec<(String, String)> = labels.into_iter().collect();
    slots.sort_by(|a, b| prefill_key(&a.0).cmp(&prefill_key(&b.0)).then(a.0.cmp(&b.0)));
    slots
}

fn prefill_key(id: &str) -> (u8, u64) {
    id.strip_prefix("prefill.").and_then(|s| s.parse().ok()).map_or((1, 0), |n| (0, n))
}

fn prefill_at(arm: &Arm, id: &str) -> Option<f64> {
    arm.receipt
        .cells
        .iter()
        .find(|c| c.kind == CellKind::Prefill && prefill_id(c) == id)
        .and_then(|c| c.prefill_tok_s.filter(|v| v.is_finite()))
}

fn prefill_tick(id: &str) -> String {
    id.strip_prefix("prefill.")
        .and_then(|s| s.parse().ok())
        .map(fmt_depth)
        .unwrap_or_else(|| id.rsplit('.').next().unwrap_or(id).to_string())
}

fn kl_values(arms: &[Arm], get: impl Fn(&KlMetrics) -> Option<f64>) -> Vec<Option<f64>> {
    arms.iter().map(|a| a.kl.as_ref().and_then(&get)).collect()
}

fn norm_key(key: &str) -> String {
    key.chars().filter(|c| c.is_ascii_alphanumeric()).flat_map(|c| c.to_lowercase()).collect()
}

fn finite(value: &Value) -> Option<f64> {
    let n = match value {
        Value::Number(n) => n.as_f64()?,
        Value::String(s) => s.trim().parse().ok()?,
        _ => return None,
    };
    n.is_finite().then_some(n)
}

struct Hit {
    rank: u8,
    depth: u16,
    order: u32,
    value: f64,
}

fn pick(value: &Value, keys: &[(&str, u8, bool)]) -> Option<f64> {
    let mut hits = Vec::new();
    walk(value, 0, &mut 0, keys, &mut hits);
    hits.sort_by(|a, b| a.rank.cmp(&b.rank).then(a.depth.cmp(&b.depth)).then(a.order.cmp(&b.order)));
    hits.first().map(|h| h.value)
}

fn walk(value: &Value, depth: u16, order: &mut u32, keys: &[(&str, u8, bool)], hits: &mut Vec<Hit>) {
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                note_hit(key, child, depth, order, keys, hits);
                walk(child, depth.saturating_add(1), order, keys, hits);
            }
        }
        Value::Array(items) => {
            for item in items {
                walk(item, depth.saturating_add(1), order, keys, hits);
            }
        }
        _ => {}
    }
}

fn note_hit(key: &str, child: &Value, depth: u16, order: &mut u32, keys: &[(&str, u8, bool)], hits: &mut Vec<Hit>) {
    let name = norm_key(key);
    let Some((_, rank, agreement)) = keys.iter().find(|(candidate, _, _)| *candidate == name) else { return };
    let Some(n) = finite(child) else { return };
    let value = if *agreement && n > 1.0 && n <= 100.0 { n / 100.0 } else { n };
    hits.push(Hit { rank: *rank, depth, order: *order, value });
    *order += 1;
}

fn numeric_fields(map: &Map<String, Value>) -> BTreeMap<String, f64> {
    map.iter().filter(|(k, _)| !skip_eval_key(k)).filter_map(|(k, v)| finite(v).map(|n| (k.clone(), n))).collect()
}

fn skip_eval_key(key: &str) -> bool {
    matches!(
        norm_key(key).as_str(),
        "schema" | "name" | "label" | "model" | "status" | "title" | "arm" | "version" | "tool" | "need" | "id"
    )
}

fn colour(index: usize) -> &'static str {
    COLOURS[index % COLOURS.len()]
}

enum Quality {
    Kl,
    Eval(String),
}

fn quality_axis(arms: &[Arm]) -> Option<Quality> {
    if arms.iter().any(|a| a.kl.as_ref().and_then(|k| k.mean_kl).is_some()) {
        return Some(Quality::Kl);
    }
    let mut names: Vec<&str> = arms.iter().flat_map(|a| a.eval.keys().map(String::as_str)).collect();
    names.sort_unstable();
    names.dedup();
    for prefer in ["score", "primary", "overall"] {
        if let Some(name) = names.iter().copied().find(|n| n.eq_ignore_ascii_case(prefer)) {
            return Some(Quality::Eval(name.to_string()));
        }
    }
    names.first().map(|name| Quality::Eval((*name).to_string()))
}

fn quality_value(arm: &Arm, quality: &Quality) -> Option<f64> {
    match quality {
        Quality::Kl => arm.kl.as_ref().and_then(|k| k.mean_kl),
        Quality::Eval(name) => arm.eval.get(name).copied(),
    }
}

fn quality_title(quality: &Quality) -> String {
    match quality {
        Quality::Kl => "mean KL (nats, lower is better)".into(),
        Quality::Eval(name) => format!("{name} (higher is better)"),
    }
}

/// Widest floor decode aggregate, else ceiling, else floor-plus-long-context. The Pareto's x is this speed.
fn decode_speed(arm: &Arm) -> Option<(String, f64)> {
    for kind in [CellKind::Floor, CellKind::Ceiling, CellKind::FloorLong] {
        let mut best: Option<(u32, f64)> = None;
        for c in &arm.receipt.cells {
            if c.kind != kind {
                continue;
            }
            let Some(rate) = decode_rate(c) else { continue };
            if best.is_none_or(|(n, _)| c.concurrency >= n) {
                best = Some((c.concurrency, rate));
            }
        }
        if let Some((n, rate)) = best {
            return Some((format!("{} c{n}", kind_label(kind)), rate));
        }
    }
    None
}

struct ChartSpec {
    id: &'static str,
    title: &'static str,
    option_json: String,
}

fn charts_echarts(arms: &[Arm], rows: &[Row]) -> Vec<ChartSpec> {
    let mut out = Vec::new();
    if let Some(chart) = decode_chart(arms, rows) {
        out.push(chart);
    }
    if let Some(chart) = prefill_chart(arms, rows) {
        out.push(chart);
    }
    if let Some(chart) = pareto_chart(arms) {
        out.push(chart);
    }
    out
}

fn rows_with<'a>(rows: &'a [Row], prefix: &str) -> Vec<&'a Row> {
    rows.iter().filter(|r| r.id.starts_with(prefix)).collect()
}

fn base_chart(title: &str, subtitle: &str, legend_items: Vec<String>) -> Chart {
    let palette: Vec<Color> = COLOURS.iter().map(|c| Color::Value((*c).into())).collect();
    Chart::new()
        .background_color(DARK.surface)
        .color(palette)
        .title(
            Title::new()
                .text(title)
                .subtext(subtitle)
                .left(16)
                .top(14)
                .text_style(TextStyle::new().color(DARK.ink).font_size(16))
                .subtext_style(TextStyle::new().color(DARK.ink2).font_size(12)),
        )
        .legend(
            Legend::new()
                .type_(LegendType::Scroll)
                .top(62)
                .left(16)
                .text_style(TextStyle::new().color(DARK.ink2).font_size(12))
                .data(legend_items),
        )
        .grid(Grid::new().left("64").right("28").top("108").bottom("44").contain_label(true))
}

fn axis_tooltip(pointer: AxisPointerType) -> Tooltip {
    Tooltip::new()
        .trigger(Trigger::Axis)
        .background_color(DARK.page)
        .border_color(DARK.border)
        .axis_pointer(AxisPointer::new().type_(pointer))
}

fn category_axis(data: Vec<String>) -> Axis {
    Axis::new()
        .type_(AxisType::Category)
        .data(data)
        .axis_line(AxisLine::new().line_style((1.0, DARK.axis)))
        .axis_label(AxisLabel::new().color(DARK.ink2))
}

fn value_axis(name: &str) -> Axis {
    Axis::new()
        .type_(AxisType::Value)
        .name(name)
        .name_text_style(TextStyle::new().color(DARK.ink2).font_size(11))
        .axis_line(AxisLine::new().line_style((1.0, DARK.axis)))
        .axis_label(AxisLabel::new().color(DARK.ink2))
        .split_line(SplitLine::new().line_style(LineStyle::new().color(DARK.grid)))
}

fn serialize_chart(id: &'static str, title: &'static str, chart: &Chart) -> ChartSpec {
    let raw = serde_json::to_string(chart).expect("echarts option serializes to json");
    // Escape HTML-significant characters as JSON unicode escapes so raw tags never appear inside <script>.
    let option_json = raw.replace('&', "\\u0026").replace('<', "\\u003c").replace('>', "\\u003e");
    ChartSpec { id, title, option_json }
}

fn decode_chart(arms: &[Arm], rows: &[Row]) -> Option<ChartSpec> {
    let (prefix, subtitle) = [
        ("decode.floor.", "Floor decode aggregate, tok/s"),
        ("decode.ceiling.", "Ceiling decode aggregate, tok/s"),
        ("decode.floor-long.", "Floor + long context decode aggregate, tok/s"),
    ]
    .into_iter()
    .find(|(prefix, _)| rows.iter().any(|r| r.id.starts_with(prefix)))?;
    let series_rows = rows_with(rows, prefix);
    let categories: Vec<String> =
        series_rows.iter().map(|r| r.id.rsplit('.').next().unwrap_or(r.label.as_str()).to_string()).collect();
    let arm_names: Vec<String> = arms.iter().map(|a| a.label.clone()).collect();
    let mut chart = base_chart("Decode throughput", subtitle, arm_names)
        .tooltip(axis_tooltip(AxisPointerType::Shadow))
        .x_axis(category_axis(categories))
        .y_axis(value_axis("tok/s"));
    for (ai, arm) in arms.iter().enumerate() {
        let data: Vec<Option<f64>> =
            series_rows.iter().map(|r| r.cells.get(ai).and_then(|c| c.value).filter(|v| *v > 0.0)).collect();
        chart =
            chart.series(Bar::new().name(arm.label.clone()).item_style(ItemStyle::new().color(colour(ai))).data(data));
    }
    Some(serialize_chart("compare-decode", "Decode throughput", &chart))
}

fn prefill_chart(arms: &[Arm], rows: &[Row]) -> Option<ChartSpec> {
    let series_rows = rows_with(rows, "prefill.");
    if series_rows.is_empty() {
        return None;
    }
    let categories: Vec<String> = series_rows.iter().map(|r| prefill_tick(&r.id)).collect();
    let arm_names: Vec<String> = arms.iter().map(|a| a.label.clone()).collect();
    let mut chart = base_chart("Prefill ramp", "Prefill tok/s by context depth", arm_names)
        .tooltip(axis_tooltip(AxisPointerType::Line))
        .x_axis(category_axis(categories))
        .y_axis(value_axis("tok/s"));
    for (ai, arm) in arms.iter().enumerate() {
        let data: Vec<Option<f64>> = series_rows.iter().map(|r| r.cells.get(ai).and_then(|c| c.value)).collect();
        chart = chart.series(
            Line::new()
                .name(arm.label.clone())
                .symbol_size(7)
                .line_style(LineStyle::new().width(2))
                .item_style(ItemStyle::new().color(colour(ai)))
                .data(data),
        );
    }
    Some(serialize_chart("compare-prefill", "Prefill ramp", &chart))
}

struct ParetoPoint {
    arm: String,
    colour: &'static str,
    x: f64,
    y: f64,
}

fn pareto_chart(arms: &[Arm]) -> Option<ChartSpec> {
    let quality = quality_axis(arms)?;
    let points: Vec<ParetoPoint> = arms
        .iter()
        .enumerate()
        .filter_map(|(i, arm)| {
            let (_, x) = decode_speed(arm)?;
            let y = quality_value(arm, &quality)?;
            Some(ParetoPoint { arm: arm.label.clone(), colour: colour(i), x, y })
        })
        .collect();
    if points.is_empty() {
        return None;
    }
    let subtitle = format!("Decode tok/s versus {}", quality_title(&quality));
    let legend_names: Vec<String> = points.iter().map(|p| p.arm.clone()).collect();
    let mut chart = base_chart("Decode speed and quality", &subtitle, legend_names)
        .tooltip(Tooltip::new().trigger(Trigger::Item).background_color(DARK.page).border_color(DARK.border))
        .x_axis(
            value_axis("Decode tok/s")
                .name_location(NameLocation::Middle)
                .name_gap(28)
                .split_line(SplitLine::new().line_style(LineStyle::new().color(DARK.grid))),
        )
        .y_axis(value_axis(quality_unit(&quality)));
    for point in points {
        chart = chart.series(
            Scatter::new()
                .name(point.arm.clone())
                .symbol_size(12)
                .item_style(ItemStyle::new().color(point.colour))
                .label(Label::new().show(true).position(LabelPosition::Top).color(DARK.ink).formatter("{a}"))
                .data(vec![vec![point.x, point.y]]),
        );
    }
    Some(serialize_chart("compare-pareto", "Decode speed and quality", &chart))
}

fn quality_unit(quality: &Quality) -> &'static str {
    match quality {
        Quality::Kl => "nats",
        Quality::Eval(_) => "score",
    }
}

fn page(title: &str, arms: &[String], rows: &[Row], charts: &[ChartSpec]) -> String {
    let mut out = String::new();
    out.push_str("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n");
    out.push_str("<meta name=\"color-scheme\" content=\"dark\">\n<title>");
    out.push_str(&esc(title));
    out.push_str("</title>\n<style>\n");
    out.push_str(&css());
    out.push_str("\n</style>\n</head>\n<body>\n<main>\n<h1>");
    out.push_str(&esc(title));
    out.push_str("</h1>\n<p class=\"meta\">Baseline ");
    out.push_str(&esc(&arms[0]));
    out.push_str(". Deltas are versus the baseline. Highlighted cells are the best value on that row.</p>\n");
    out.push_str("<section class=\"charts\">\n");
    if charts.is_empty() {
        out.push_str("<p class=\"meta\">No chartable measurements.</p>\n");
    }
    for chart in charts {
        out.push_str("<div class=\"chart-card\">\n<div id=\"");
        out.push_str(chart.id);
        out.push_str("\" class=\"chart-canvas\" role=\"img\" aria-label=\"");
        out.push_str(chart.title);
        out.push_str("\"></div>\n<script type=\"application/json\" id=\"");
        out.push_str(chart.id);
        out.push_str("-spec\">");
        out.push_str(&chart.option_json);
        out.push_str("</script>\n</div>\n");
    }
    out.push_str("</section>\n<table>\n<thead>\n<tr><th>Metric</th>");
    for arm in arms {
        out.push_str("<th>");
        out.push_str(&esc(arm));
        out.push_str("</th>");
    }
    out.push_str("</tr>\n</thead>\n<tbody>\n");
    for row in rows {
        out.push_str("<tr data-metric=\"");
        out.push_str(&esc(&row.id));
        out.push_str("\"><th scope=\"row\">");
        out.push_str(&esc(&row.label));
        out.push_str("</th>");
        for cell in &row.cells {
            out.push_str(&html_cell(cell, &row.unit));
        }
        out.push_str("</tr>\n");
    }
    out.push_str("</tbody>\n</table>\n</main>\n");
    if !charts.is_empty() {
        out.push_str("<script src=\"");
        out.push_str(ECHARTS_CDN);
        out.push_str("\"></script>\n<script>\n");
        out.push_str(
            "(function () {\n\
             if (typeof echarts === \"undefined\") {\n\
               document.querySelectorAll(\".chart-canvas\").forEach(function (el) {\n\
                 el.classList.add(\"chart-offline\");\n\
                 el.textContent = \"Interactive chart requires ECharts (offline table below).\";\n\
               });\n\
               return;\n\
             }\n\
             var charts = [];\n\
             document.querySelectorAll(\".chart-canvas\").forEach(function (el) {\n\
               var spec = document.getElementById(el.id + \"-spec\");\n\
               if (!spec) return;\n\
               var chart = echarts.init(el);\n\
               chart.setOption(JSON.parse(spec.textContent));\n\
               charts.push(chart);\n\
             });\n\
             window.addEventListener(\"resize\", function () {\n\
               charts.forEach(function (c) { c.resize(); });\n\
             });\n\
             })();\n",
        );
        out.push_str("</script>\n");
    }
    out.push_str("</body>\n</html>\n");
    out
}

fn css() -> String {
    format!(
        "body{{margin:0;background:{page};color:{ink};font:15px/1.45 {fonts}}}\
         main{{max-width:1100px;margin:0 auto;padding:32px 24px 64px}}\
         h1{{font-size:28px;font-weight:600;margin:0 0 8px}}\
         .meta{{color:{ink2};margin:0 0 24px}}\
         .charts{{display:flex;flex-direction:column;gap:16px;margin:0 0 28px}}\
         .chart-card{{background:{surface};border:1px solid {grid};border-radius:8px;overflow:hidden}}\
         .chart-canvas{{width:100%;height:360px}}\
         .chart-offline{{height:auto;padding:14px 16px;color:{ink2};font-size:13px}}\
         table{{width:100%;border-collapse:collapse}}\
         th,td{{text-align:right;padding:8px 12px;border-bottom:1px solid {grid};font-variant-numeric:tabular-nums}}\
         th:first-child,td:first-child{{text-align:left}}\
         thead th{{color:{ink2};font-weight:600;font-size:13px}}\
         .best{{color:{best};font-weight:600}}\
         .delta{{color:{ink2};font-size:12px;margin-left:6px}}\
         .best .delta{{color:{best}}}",
        page = DARK.page,
        surface = DARK.surface,
        ink = DARK.ink,
        ink2 = DARK.ink2,
        grid = DARK.grid,
        best = DARK.series[2],
        fonts = FONTS,
    )
}

fn html_cell(cell: &CellValue, unit: &str) -> String {
    let mut attrs = format!(" data-arm=\"{}\" data-best=\"{}\"", esc(&cell.arm), u8::from(cell.best));
    if let Some(value) = cell.value {
        attrs.push_str(&format!(" data-value=\"{}\"", esc(&ryu_num(value))));
    }
    if let Some(delta) = cell.delta_pct {
        attrs.push_str(&format!(" data-delta-pct=\"{}\"", esc(&ryu_num(delta))));
    }
    let class = if cell.best { " class=\"best\"" } else { "" };
    let body = match cell.value {
        None => "—".into(),
        Some(value) => {
            let mut body = esc(&fmt_metric(value, unit));
            if let Some(delta) = cell.delta_pct {
                body.push_str(&format!(" <span class=\"delta\">{}</span>", esc(&fmt_delta(delta))));
            }
            body
        }
    };
    format!("<td{class}{attrs}>{body}</td>")
}

fn markdown(title: &str, baseline: &str, arms: &[String], rows: &[Row]) -> String {
    let mut lines = vec![
        format!("# {title}"),
        String::new(),
        format!("Baseline: **{baseline}**. Deltas are versus the baseline. **Bold** marks the best value on the row."),
        String::new(),
    ];
    let mut header = vec!["Metric".to_string()];
    header.extend(arms.iter().cloned());
    lines.push(md_row(&header));
    let mut sep = vec!["---".to_string()];
    sep.extend(std::iter::repeat_n("---:".to_string(), arms.len()));
    lines.push(md_row(&sep));
    for row in rows {
        let mut cells = vec![format!("{} ({})", row.label, unit_label(&row.unit))];
        for cell in &row.cells {
            cells.push(md_cell(cell, &row.unit));
        }
        lines.push(md_row(&cells));
    }
    lines.push(String::new());
    lines.join("\n")
}

fn unit_label(unit: &str) -> &str {
    match unit {
        "agreement" => "%",
        other => other,
    }
}

fn md_row(cells: &[String]) -> String {
    format!("| {} |", cells.join(" | "))
}

fn md_cell(cell: &CellValue, unit: &str) -> String {
    let Some(value) = cell.value else { return "—".into() };
    let mut text = fmt_metric(value, unit);
    if let Some(delta) = cell.delta_pct {
        text.push_str(&format!(" ({})", fmt_delta(delta)));
    }
    if cell.best { format!("**{text}**") } else { text }
}

fn fmt_metric(value: f64, unit: &str) -> String {
    match unit {
        "tok/s" => fmt_rate(value),
        "nats" => format!("{value:.4}"),
        "agreement" => format!("{:.2}%", value * 100.0),
        _ => fmt_score(value),
    }
}

fn fmt_score(value: f64) -> String {
    let rendered = format!("{value:.4}");
    let Some((whole, frac)) = rendered.split_once('.') else { return rendered };
    let frac = frac.trim_end_matches('0');
    if frac.is_empty() { whole.to_string() } else { format!("{whole}.{frac}") }
}

fn fmt_delta(pct: f64) -> String {
    let pct = (pct * 10.0).round() / 10.0 + 0.0;
    if pct == 0.0 {
        "0.0%".into()
    } else if pct > 0.0 {
        format!("+{pct:.1}%")
    } else {
        format!("{pct:.1}%")
    }
}

fn ryu_num(value: f64) -> String {
    if !value.is_finite() {
        return "—".into();
    }
    let mut buf = ryu::Buffer::new();
    buf.format_finite(value).to_string()
}

fn esc(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample() -> Receipt {
        serde_json::from_str(include_str!("../../tests/fixtures/sample_receipt.json")).unwrap()
    }

    fn arm(label: &str, floor_c1: f64) -> Arm {
        let mut receipt = sample();
        let cell = receipt.cells.iter_mut().find(|c| c.id == "floor@c1").unwrap();
        cell.decode_aggregate_tok_s = Some(floor_c1);
        Arm { label: label.into(), receipt, kl: None, eval: BTreeMap::new() }
    }

    fn report(arms: Vec<Arm>) -> Report {
        build(&Input { title: Some("Example comparison".into()), arms }).unwrap()
    }

    fn cell<'a>(report: &'a Report, metric: &str, label: &str) -> &'a CellValue {
        report.rows.iter().find(|r| r.id == metric).unwrap().cells.iter().find(|c| c.arm == label).unwrap()
    }

    #[test]
    fn deltas_are_percent_of_the_baseline_and_zero_is_not_a_baseline() {
        assert_eq!(delta_pct(150.0, 100.0), Some(50.0));
        assert_eq!(delta_pct(80.0, 100.0), Some(-20.0));
        assert_eq!(delta_pct(100.0, 100.0), Some(0.0));
        assert_eq!(delta_pct(1.0, 0.0), None);
        assert_eq!(fmt_delta(50.0), "+50.0%");
        assert_eq!(fmt_delta(-20.0), "-20.0%");
        assert_eq!(fmt_delta(0.0), "0.0%");
    }

    #[test]
    fn kl_extraction_prefers_mean_kl_and_reads_agreement_percents() {
        let nested = json!({"summary": {"mean_kl": 0.02, "top1_agreement": 0.97}, "decode_agreement": 0.99});
        assert_eq!(
            extract_kl(&nested),
            KlMetrics { mean_kl: Some(0.02), top1_agreement: Some(0.97), decode_agreement: Some(0.99) }
        );
        let flexible = json!({"meanKl": 0.03, "top1": 97.5, "greedy_agreement": 99});
        assert_eq!(
            extract_kl(&flexible),
            KlMetrics { mean_kl: Some(0.03), top1_agreement: Some(0.975), decode_agreement: Some(0.99) }
        );
        // A specific key beats a shallower generic one.
        let ranked = json!({"kl": 0.5, "runs": [{"mean_kl": 0.02}]});
        assert_eq!(extract_kl(&ranked).mean_kl, Some(0.02));
        assert!(extract_kl(&json!({"status": "PASS"})).is_empty());
    }

    #[test]
    fn eval_extraction_reads_a_metrics_object_or_a_flat_map() {
        let wrapped = json!({"metrics": {"benchmark_name": 0.85, "note": "kept out"}, "other": 0.1});
        assert_eq!(extract_eval(&wrapped), BTreeMap::from([("benchmark_name".into(), 0.85)]));
        let flat = json!({"benchmark_name": 0.85, "schema": "x", "status": "PASS"});
        assert_eq!(extract_eval(&flat), BTreeMap::from([("benchmark_name".into(), 0.85)]));
        assert!(extract_eval(&json!({"schema": "only"})).is_empty());
    }

    #[test]
    fn table_deltas_best_values_and_dark_echarts_report() {
        let mut faster = arm("cand", 150.0);
        // Dyadic rates so the percent is exact in f64, not a rounded decimal.
        faster.kl =
            Some(KlMetrics { mean_kl: Some(0.0625), top1_agreement: Some(0.75), decode_agreement: Some(0.875) });
        faster.eval.insert("mmlu".into(), 1.0);
        let mut base = arm("base", 100.0);
        base.kl = Some(KlMetrics { mean_kl: Some(0.125), top1_agreement: Some(0.5), decode_agreement: None });
        base.eval.insert("mmlu".into(), 0.5);
        let mut base_receipt = base.receipt.clone();
        let extra = base_receipt.cells.iter().find(|c| c.kind == CellKind::Prefill).unwrap().clone();
        let mut shallow = extra.clone();
        shallow.id = "prefill@4k".into();
        shallow.target_tokens = Some(4096);
        shallow.prompt_tokens_p50 = Some(4096.0);
        shallow.prefill_tok_s = Some(12_000.0);
        base_receipt.cells.push(shallow.clone());
        base.receipt = base_receipt;
        let mut deep = shallow;
        deep.prefill_tok_s = Some(20_000.0);
        faster.receipt.cells.push(deep);

        let report = report(vec![base, faster]);
        let floor = cell(&report, "decode.floor.c1", "cand");
        assert_eq!(floor.value, Some(150.0));
        assert_eq!(floor.delta_pct, Some(50.0));
        assert!(floor.best);
        assert!(!cell(&report, "decode.floor.c1", "base").best);
        assert!(cell(&report, "decode.floor.c1", "base").delta_pct.is_none());
        let kl = cell(&report, "kl.mean", "cand");
        assert_eq!(kl.delta_pct, Some(-50.0));
        assert!(kl.best);
        assert!(!cell(&report, "kl.mean", "base").best);
        assert_eq!(cell(&report, "eval.mmlu", "cand").delta_pct, Some(100.0));

        let html = &report.html;
        assert!(html.contains(DARK.page) && DARK.page == "#0d1117", "{html}");
        assert!(html.contains(DARK.surface) && DARK.surface == "#141b26", "{html}");
        assert!(html.contains("id=\"compare-decode\"") && html.contains("id=\"compare-prefill\""));
        assert!(html.contains("id=\"compare-pareto\"") && html.contains("echarts.min.js"));

        let decode_spec = chart_spec(html, "compare-decode");
        assert_eq!(decode_spec["backgroundColor"], json!(DARK.surface));
        assert_eq!(decode_spec["xAxis"]["data"], json!(["c1", "c4", "c8"]));
        assert_eq!(decode_spec["legend"]["data"], json!([{"name": "base"}, {"name": "cand"}]));
        assert_eq!(decode_spec["series"][0]["type"], json!("bar"));
        assert_eq!(decode_spec["series"][0]["name"], json!("base"));
        assert_eq!(decode_spec["series"][0]["data"][0], json!(100.0));
        assert_eq!(decode_spec["series"][1]["name"], json!("cand"));
        assert_eq!(decode_spec["series"][1]["data"][0], json!(150.0));

        let prefill_spec = chart_spec(html, "compare-prefill");
        assert_eq!(prefill_spec["xAxis"]["data"], json!(["4K", "64K"]));
        assert_eq!(prefill_spec["series"][0]["type"], json!("line"));
        assert_eq!(prefill_spec["series"][0]["data"][0], json!(12_000.0));
        assert_eq!(prefill_spec["series"][1]["data"][0], json!(20_000.0));

        let pareto_spec = chart_spec(html, "compare-pareto");
        assert_eq!(pareto_spec["series"][0]["type"], json!("scatter"));
        assert_eq!(pareto_spec["series"][0]["name"], json!("base"));
        assert_eq!(pareto_spec["series"][1]["name"], json!("cand"));
        assert_eq!(pareto_spec["series"][1]["data"][0][1], json!(0.0625));

        assert!(html.contains("base") && html.contains("cand"));
        assert!(html.contains("+50.0%") && html.contains("-50.0%"));
        assert!(html.contains("class=\"best\""));
        assert!(html.contains("data-metric=\"decode.floor.c1\""));
        assert!(html.contains("data-arm=\"cand\" data-best=\"1\" data-value=\"150.0\" data-delta-pct=\"50.0\""));
        assert!(html.contains("data-metric=\"kl.mean\""));
        assert!(report.markdown.contains("**150.0 (+50.0%)**"));
        assert!(report.markdown.contains("0.0625 (-50.0%)"));
        assert_eq!(report.to_json()["schema"], json!(SCHEMA));
        assert_eq!(report.to_json()["baseline"], json!("base"));
        let floor =
            report.to_json()["rows"].as_array().unwrap().iter().find(|r| r["id"] == "decode.floor.c1").unwrap().clone();
        assert_eq!(floor["cells"][1]["delta_pct"], json!(50.0));
        assert_eq!(floor["cells"][1]["best"], json!(true));
        assert_eq!(floor["higher_better"], json!(true));
    }

    fn chart_spec(html: &str, id: &str) -> Value {
        let open = format!("<script type=\"application/json\" id=\"{id}-spec\">");
        let start = html.find(&open).unwrap_or_else(|| panic!("missing spec {id}")) + open.len();
        let end = start + html[start..].find("</script>").expect("spec script closes");
        serde_json::from_str(&html[start..end]).unwrap()
    }

    #[test]
    fn the_same_inputs_render_the_same_page_and_a_label_is_escaped() {
        let input = Input { title: None, arms: vec![arm("base", 100.0), arm("a<b>&", 80.0)] };
        let once = build(&input).unwrap();
        let twice = build(&input).unwrap();
        assert_eq!(once.html, twice.html);
        assert_eq!(once.title, "base vs a<b>&");
        assert!(once.html.contains("a&lt;b&gt;&amp;") && !once.html.contains("<b>"));
        assert!(once.html.contains("id=\"compare-decode\""));
        assert!(!once.html.contains("id=\"compare-pareto\""));
        assert!(once.html.contains("-20.0%"));
        assert!(cell(&once, "decode.floor.c1", "base").best);
    }

    #[test]
    fn pareto_uses_the_primary_eval_score_when_there_is_no_kl() {
        let mut base = arm("base", 100.0);
        base.eval.insert("score".into(), 0.5);
        base.eval.insert("mmlu".into(), 0.9);
        let mut cand = arm("cand", 120.0);
        cand.eval.insert("score".into(), 0.7);
        cand.eval.insert("mmlu".into(), 0.4);
        let report = report(vec![base, cand]);
        assert!(report.html.contains("id=\"compare-pareto\""));
        assert!(report.html.contains("score (higher is better)"));
        assert!(cell(&report, "eval.score", "cand").best);
        assert!(cell(&report, "eval.mmlu", "base").best);
    }

    #[test]
    fn a_receipt_without_prefill_cells_omits_the_ramp() {
        let mut base = arm("base", 100.0);
        let mut cand = arm("cand", 110.0);
        base.receipt.cells.retain(|c| c.kind != CellKind::Prefill);
        cand.receipt.cells.retain(|c| c.kind != CellKind::Prefill);
        let report = report(vec![base, cand]);
        assert!(report.html.contains("id=\"compare-decode\""));
        assert!(!report.html.contains("id=\"compare-prefill\""));
        assert!(!report.rows.iter().any(|r| r.id.starts_with("prefill.")));
    }

    #[test]
    fn ties_are_all_best_and_one_arm_is_refused() {
        let report = report(vec![arm("base", 100.0), arm("b", 100.0), arm("c", 100.0)]);
        let row = report.rows.iter().find(|r| r.id == "decode.floor.c1").unwrap();
        assert!(row.cells.iter().all(|c| c.best));
        assert_eq!(row.cells[1].delta_pct, Some(0.0));
        assert_eq!(row.cells[2].delta_pct, Some(0.0));
        let err = build(&Input { title: None, arms: vec![arm("only", 1.0)] }).unwrap_err();
        assert!(err.contains("at least two"), "{err}");
    }

    #[test]
    fn load_reads_receipts_kl_and_eval_and_refuses_a_stray_label() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base.json");
        let cand = dir.path().join("cand.json");
        let kl = dir.path().join("kl.json");
        let eval = dir.path().join("eval.json");
        let receipt = include_str!("../../tests/fixtures/sample_receipt.json");
        std::fs::write(&base, receipt).unwrap();
        std::fs::write(&cand, receipt).unwrap();
        std::fs::write(&kl, r#"{"mean_kl": 0.02, "top1_agreement": 0.97, "decode_agreement": 0.98}"#).unwrap();
        std::fs::write(&eval, r#"{"metrics": {"benchmark_name": 0.85}}"#).unwrap();
        let missing = load(&Sources {
            title: None,
            arms: vec![("base".into(), base.clone()), ("cand".into(), cand.clone())],
            kl: vec![("other".into(), kl.clone())],
            eval: vec![],
        })
        .unwrap_err();
        assert!(missing.contains("not an arm"), "{missing}");
        let report = load(&Sources {
            title: Some("Loaded".into()),
            arms: vec![("base".into(), base), ("cand".into(), cand)],
            kl: vec![("cand".into(), kl)],
            eval: vec![("base".into(), eval)],
        })
        .unwrap();
        assert_eq!(report.title, "Loaded");
        assert_eq!(cell(&report, "kl.mean", "cand").value, Some(0.02));
        assert!(cell(&report, "kl.mean", "base").value.is_none());
        assert_eq!(cell(&report, "eval.benchmark_name", "base").value, Some(0.85));
        assert!(report.html.contains("id=\"compare-pareto\""));
    }
}
