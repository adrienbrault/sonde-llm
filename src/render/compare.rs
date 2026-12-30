//! Multi-arm comparison of qualify receipts as a dark HTML report (interactive ECharts via CDN with offline fallback),
//! dark PNG/SVG card, Markdown table, and JSON.
//!
//! Charts are built as ECharts option JSON serialized deterministically into the HTML alongside a
//! pure-HTML/CSS dark-mode comparison table so the report remains readable offline and without JavaScript. The same
//! inputs always produce the same bytes.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::Serialize;
use serde_json::{Map, Value, json};

use super::{DARK, fmt_rate, kind_label};
use crate::bench::receipt::{Cell, CellKind, Credit, Receipt, fmt_depth};

pub const SCHEMA: &str = "sonde-llm/compare/v1";

const COLOURS: [&str; 8] = ["#3d9bff", "#ff7a2f", "#00c79a", "#c792ea", "#ffd166", "#ff6b8a", "#7ee0ff", "#e6edf3"];
const FONTS: &str = "system-ui, -apple-system, 'Segoe UI', 'DejaVu Sans', sans-serif";
const ECHARTS_CDN: &str = "https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js";
const ECHARTS_SRI: &str = "sha384-Mx5lkUEQPM1pOJCwFtUICyX45KNojXbkWdYhkKUKsbv391mavbfoAmONbzkgYPzR";

/// One arm of a comparison: its qualify or receipt file, plus KL and external-eval numbers when supplied.
#[derive(Debug, Clone)]
pub struct Arm {
    pub label: String,
    pub receipt: Receipt,
    pub kl: Option<KlMetrics>,
    pub eval: BTreeMap<String, f64>,
}

/// Mean KL, p95 KL, top-1/decode agreement, high-confidence flips, and ΔNLL pulled out of a KL report of any nearby shape.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KlMetrics {
    pub mean_kl: Option<f64>,
    pub p95_kl: Option<f64>,
    pub top1_agreement: Option<f64>,
    pub decode_agreement: Option<f64>,
    pub hiconf_flips: Option<u64>,
    pub hiconf_total: Option<u64>,
    pub delta_nll: Option<f64>,
}

impl KlMetrics {
    fn is_empty(&self) -> bool {
        self.mean_kl.is_none()
            && self.p95_kl.is_none()
            && self.top1_agreement.is_none()
            && self.decode_agreement.is_none()
            && self.hiconf_flips.is_none()
            && self.delta_nll.is_none()
    }

    fn from_summary(s: &crate::kl::KlSummary) -> Self {
        let exact_vocab = s.exact_vocab == Some(true);
        let external_has_positions = exact_vocab && s.high_conf_positions.is_some_and(|n| n > 0);
        if s.uncovered > 0
            || (!exact_vocab && s.top_logprobs == 0)
            || (s.positions == 0 && !external_has_positions)
            || !s.mean_kl.is_finite()
            || s.mean_kl < 0.0
        {
            return KlMetrics::default();
        }
        KlMetrics {
            mean_kl: Some(s.mean_kl),
            p95_kl: (s.p95_kl.is_finite() && (s.p95_kl > 0.0 || s.positions > 0 || s.mean_kl == 0.0))
                .then_some(s.p95_kl),
            top1_agreement: (s.top1_agreement.is_finite() && (s.top1_agreement > 0.0 || s.positions > 0))
                .then_some(s.top1_agreement),
            decode_agreement: None,
            hiconf_flips: s.high_conf_flips.map(|v| v as u64),
            hiconf_total: s.high_conf_positions.map(|v| v as u64),
            delta_nll: s.delta_nll.filter(|v| v.is_finite()),
        }
    }
}

/// Compact per-arm fidelity summary displayed in the Fidelity badge/strip on compare cards and HTML.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FidelitySummary {
    pub arm: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_kl: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p95_kl: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top1_agreement: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hiconf_flips: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hiconf_total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_nll: Option<f64>,
}

impl FidelitySummary {
    fn badge_text(&self) -> String {
        let mut parts = Vec::new();
        if let Some(kl) = self.mean_kl {
            if let Some(p95) = self.p95_kl {
                parts.push(format!("KL {kl:.4} (p95 {p95:.4})"));
            } else {
                parts.push(format!("KL {kl:.4} nats"));
            }
        }
        if let Some(t1) = self.top1_agreement {
            parts.push(format!("top-1 {:.2}%", t1 * 100.0));
        }
        if let Some(flips) = self.hiconf_flips {
            if let Some(tot) = self.hiconf_total {
                parts.push(format!("hc-flips {flips}/{tot}"));
            } else {
                parts.push(format!("hc-flips {flips}"));
            }
        }
        if let Some(dnll) = self.delta_nll {
            parts.push(format!("ΔNLL {dnll:+.4}"));
        }
        format!("{}: {}", self.arm, parts.join(" · "))
    }

    fn dot_colour(&self) -> &'static str {
        match self.mean_kl {
            Some(kl) if kl <= 0.02 => "#4ade80",
            Some(kl) if kl <= 0.05 => "#facc15",
            Some(_) => "#fb7185",
            None => "#3d9bff",
        }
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
    pub fidelity: Vec<FidelitySummary>,
    pub reliability: Option<crate::stats::gtheory::GStudy>,
    pub credits: Vec<Credit>,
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
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    fidelity: &'a [FidelitySummary],
    #[serde(skip_serializing_if = "Option::is_none")]
    reliability: Option<&'a crate::stats::gtheory::GStudy>,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    credits: &'a [Credit],
}

impl Report {
    pub fn to_json(&self) -> Value {
        serde_json::to_value(JsonOut {
            schema: self.schema,
            title: &self.title,
            baseline: &self.baseline,
            arms: &self.arms,
            rows: &self.rows,
            fidelity: &self.fidelity,
            reliability: self.reliability.as_ref(),
            credits: &self.credits,
        })
        .expect("compare report is json")
    }

    /// Render a deterministic 1600×900 dark-mode PNG comparison card summarizing wins and trade-offs vs baseline.
    pub fn png(&self) -> anyhow::Result<Vec<u8>> {
        super::card::rasterize(&self.svg())
    }

    /// Render the comparison as a 1600×900 dark-mode SVG card.
    pub fn svg(&self) -> String {
        use super::{FONT_FAMILY, Set, ellipsize, fit_size, text};
        use crate::schema::{TOOL_NAME, TOOL_VERSION};
        use svg::Document;
        use svg::node::element::{Circle, Line, Rectangle};

        let t = &DARK;
        let (w, h) = (1600.0_f64, 900.0_f64);
        let (left, right) = (96.0_f64, 1504.0_f64);
        let mut doc = Document::new()
            .set("width", 1600)
            .set("height", 900)
            .set("viewBox", (0, 0, 1600, 900))
            .set("font-family", FONT_FAMILY)
            .add(Rectangle::new().set("width", w).set("height", h).set("fill", t.page))
            .add(
                Rectangle::new()
                    .set("x", 36)
                    .set("y", 36)
                    .set("width", w - 72.0)
                    .set("height", h - 72.0)
                    .set("rx", 20)
                    .set("ry", 20)
                    .set("fill", t.surface)
                    .set("stroke", t.border)
                    .set("stroke-opacity", t.border_opacity)
                    .set("stroke-width", 2),
            );

        let title_size = fit_size(&self.title, 44.0, 26.0, right - left);
        doc = doc.add(text(left, 114.0, title_size, t.ink, ellipsize(&self.title, title_size, right - left)));
        let sub =
            format!("Baseline: {}  ·  Comparing {} arm(s): {}", self.baseline, self.arms.len(), self.arms.join(" vs "));
        doc = doc.add(text(left, 154.0, 21.0, t.ink2, ellipsize(&sub, 21.0, right - left))).add(
            Line::new()
                .set("x1", left)
                .set("y1", 178.0)
                .set("x2", right)
                .set("y2", 178.0)
                .set("stroke", t.grid)
                .set("stroke-width", 2),
        );

        // Prominent fidelity strip so exact-KL / top-1 / high-conf flip quality is never hidden below row truncation.
        let has_fidelity = !self.fidelity.is_empty();
        let (y_head, y_rows_start, max_rows) = if has_fidelity {
            let lead = self.fidelity.last().expect("non-empty fidelity");
            let dot = lead.dot_colour();
            let strip_txt = format!(
                "Fidelity  ·  {}",
                self.fidelity.iter().map(FidelitySummary::badge_text).collect::<Vec<_>>().join("   |   ")
            );
            doc = doc
                .add(
                    Rectangle::new()
                        .set("x", left - 12.0)
                        .set("y", 190.0)
                        .set("width", right - left + 24.0)
                        .set("height", 42.0)
                        .set("rx", 10)
                        .set("fill", dot)
                        .set("fill-opacity", 0.12)
                        .set("stroke", dot)
                        .set("stroke-opacity", 0.45)
                        .set("stroke-width", 1.5),
                )
                .add(Circle::new().set("cx", left + 8.0).set("cy", 211.0).set("r", 6.0).set("fill", dot))
                .add(text(left + 26.0, 218.0, 18.0, t.ink, ellipsize(&strip_txt, 18.0, right - left - 24.0)));
            (268.0, 314.0, 10usize)
        } else {
            (226.0, 276.0, 11usize)
        };

        // Show up to 4 arms side by side and up to max_rows metric rows.
        let shown_arms = self.arms.len().min(4);
        let metric_w = 480.0_f64;
        let col_w = (right - left - metric_w) / shown_arms.max(1) as f64;
        doc = doc.add(text(left, y_head, 20.0, t.ink2, "Metric"));
        for (j, arm) in self.arms.iter().take(shown_arms).enumerate() {
            let x = left + metric_w + (j as f64 + 1.0) * col_w;
            let hdr = if j == 0 { format!("{arm} (base)") } else { arm.clone() };
            doc = doc.add(
                text(x, y_head, 20.0, COLOURS[j % COLOURS.len()], ellipsize(&hdr, 20.0, col_w - 16.0))
                    .set("text-anchor", "end"),
            );
        }

        let (mut wins, mut regressions) = (0usize, 0usize);
        let row_h = 46.0;
        let shown_rows = self.rows.len().min(max_rows);
        for (i, row) in self.rows.iter().take(shown_rows).enumerate() {
            let y = y_rows_start + i as f64 * row_h;
            if i % 2 == 1 {
                doc = doc.add(
                    Rectangle::new()
                        .set("x", left - 12.0)
                        .set("y", y - 30.0)
                        .set("width", right - left + 24.0)
                        .set("height", row_h)
                        .set("rx", 6)
                        .set("fill", t.grid)
                        .set("fill-opacity", 0.25),
                );
            }
            let unit_lbl = unit_label(&row.unit);
            let lbl = if unit_lbl.is_empty() { row.label.clone() } else { format!("{} ({unit_lbl})", row.label) };
            doc = doc.add(text(left, y, 20.0, t.ink, ellipsize(&lbl, 20.0, metric_w - 20.0)));
            for (j, cell) in row.cells.iter().take(shown_arms).enumerate() {
                let x = left + metric_w + (j as f64 + 1.0) * col_w;
                let (cell_txt, fill) = match (cell.value, cell.delta_pct) {
                    (None, _) => ("—".to_string(), t.ink2),
                    (Some(v), None) => (fmt_card_val(v, &row.unit), t.ink),
                    (Some(v), Some(d)) => {
                        let improved = if row.higher_better { d > 0.5 } else { d < -0.5 };
                        let regressed = if row.higher_better { d < -0.5 } else { d > 0.5 };
                        if j == 1 {
                            if improved {
                                wins += 1;
                            } else if regressed {
                                regressions += 1;
                            }
                        }
                        let col = if improved {
                            "#4ade80"
                        } else if regressed {
                            "#fb7185"
                        } else {
                            t.ink
                        };
                        (format!("{} ({d:+.1}%)", fmt_card_val(v, &row.unit)), col)
                    }
                };
                doc =
                    doc.add(text(x, y, 20.0, fill, ellipsize(&cell_txt, 20.0, col_w - 16.0)).set("text-anchor", "end"));
            }
        }

        let summary = format!(
            "Honest trade-off summary ({} vs {}): {wins} improved · {regressions} regressed across {shown_rows} shown row(s)",
            self.arms.get(1).map_or("candidate", String::as_str),
            self.baseline,
        );
        let footer_y = if self.credits.is_empty() { 826.0 } else { 816.0 };
        doc = doc
            .add(
                Line::new()
                    .set("x1", left)
                    .set("y1", 792.0)
                    .set("x2", right)
                    .set("y2", 792.0)
                    .set("stroke", t.grid)
                    .set("stroke-width", 2),
            )
            .add(text(left, footer_y, 19.0, t.ink2, ellipsize(&summary, 19.0, 1020.0)))
            .add(
                text(right, footer_y, 19.0, t.ink2, format!("{TOOL_NAME} {TOOL_VERSION} · compare"))
                    .set("text-anchor", "end"),
            );
        if !self.credits.is_empty() {
            let credit_line =
                format!("Credits: {}", self.credits.iter().map(Credit::short_label).collect::<Vec<_>>().join(" · "));
            doc = doc.add(text(left, 846.0, 18.0, t.ink2, ellipsize(&credit_line, 18.0, right - left)));
        }
        doc.to_string()
    }
}

fn fmt_card_val(v: f64, unit: &str) -> String {
    if unit == "nats" {
        format!("{v:.4}")
    } else if unit == "agreement" {
        format!("{:.2}%", v * 100.0)
    } else if unit == "%" {
        format!("{v:.1}%")
    } else if unit == "count" {
        format!("{}", v.round() as u64)
    } else if matches!(unit, "GB" | "ms/cyc" | "tok/cyc" | "s") {
        format!("{v:.2}")
    } else if v >= 1000.0 {
        super::fmt_num(v, 0)
    } else {
        fmt_rate(v)
    }
}

/// Percent change of `value` against `baseline`. `None` when the baseline is zero, negative, or either side is not
/// finite, so missing or signed baselines (such as negative ΔNLL) never produce infinite or sign-inverted deltas.
pub fn delta_pct(value: f64, baseline: f64) -> Option<f64> {
    if !value.is_finite() || !baseline.is_finite() || baseline <= 0.0 {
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
    let arms_resolved: Vec<Arm> = input
        .arms
        .iter()
        .map(|a| {
            let mut copy = a.clone();
            if copy.kl.is_none()
                && let Some((_, summary)) = copy.receipt.named_kl().first()
            {
                let m = KlMetrics::from_summary(summary);
                if !m.is_empty() {
                    copy.kl = Some(m);
                }
            }
            copy
        })
        .collect();
    let arms: Vec<String> = arms_resolved.iter().map(|a| a.label.clone()).collect();
    let mut credits: Vec<Credit> = Vec::new();
    for c in arms_resolved.iter().flat_map(|a| &a.receipt.recipe.credits) {
        if !credits.contains(c) {
            credits.push(c.clone());
        }
    }
    let fidelity: Vec<FidelitySummary> = arms_resolved
        .iter()
        .filter_map(|a| {
            let k = a.kl.as_ref()?;
            (!k.is_empty()).then(|| FidelitySummary {
                arm: a.label.clone(),
                mean_kl: k.mean_kl,
                p95_kl: k.p95_kl,
                top1_agreement: k.top1_agreement,
                hiconf_flips: k.hiconf_flips,
                hiconf_total: k.hiconf_total,
                delta_nll: k.delta_nll,
            })
        })
        .collect();
    let rows = metric_rows(&arms_resolved);
    let reliability = compare_reliability(&arms, &rows);
    let charts = charts_echarts(&arms_resolved, &rows);
    let html = page(&title, &arms, &rows, &charts, &fidelity, &credits);
    let markdown = markdown(&title, &arms[0], &arms, &rows, reliability.as_ref(), &credits);
    Ok(Report {
        schema: SCHEMA,
        title,
        baseline: arms[0].clone(),
        arms,
        rows,
        fidelity,
        reliability,
        credits,
        html,
        markdown,
    })
}

/// Two-way crossed G-theory reliability over shared positive log decode-throughput (`decode.*` `tok/s`) cells across
/// all arms. Prefill and mixed workload rows are excluded because compute-bound prefill vs bandwidth-bound decode
/// hardware trade-offs are real regime differences rather than additive measurement error.
fn compare_reliability(arms: &[String], rows: &[Row]) -> Option<crate::stats::gtheory::GStudy> {
    if arms.len() < 2 {
        return None;
    }
    let usable: Vec<&Row> = rows
        .iter()
        .filter(|r| {
            r.id.starts_with("decode.")
                && r.unit == "tok/s"
                && r.cells.len() == arms.len()
                && r.cells.iter().all(|c| c.value.is_some_and(|v| v.is_finite() && v > 0.0))
        })
        .collect();
    if usable.len() < 2 {
        return None;
    }
    let matrix: Vec<Vec<f64>> = (0..arms.len())
        .map(|a| usable.iter().map(|r| r.cells[a].value.expect("checked positive").ln()).collect())
        .collect();
    crate::stats::gtheory::g_study(&matrix)
}

/// Mean KL, p95 KL, top-1/decode agreement, high-confidence flips and ΔNLL from the first matching number in
/// key-priority then shallowest order. Agreement numbers in `(1, 100]` are read as percents.
pub fn extract_kl(value: &Value) -> KlMetrics {
    KlMetrics {
        mean_kl: pick(value, MEAN_KEYS),
        p95_kl: pick(value, P95_KEYS),
        top1_agreement: pick(value, TOP1_KEYS),
        decode_agreement: pick(value, DECODE_KEYS),
        hiconf_flips: pick(value, HICONF_FLIPS_KEYS).filter(|v| *v >= 0.0).map(|v| v.round() as u64),
        hiconf_total: pick(value, HICONF_TOTAL_KEYS).filter(|v| *v >= 0.0).map(|v| v.round() as u64),
        delta_nll: pick(value, DELTA_NLL_KEYS),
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
const P95_KEYS: &[(&str, u8, bool)] =
    &[("p95kl", 0, false), ("p95klnats", 1, false), ("klp95nats", 2, false), ("klp95", 3, false)];
const TOP1_KEYS: &[(&str, u8, bool)] =
    &[("top1agreement", 0, true), ("top1agreepct", 1, true), ("top1agree", 2, true), ("top1", 3, true)];
const DECODE_KEYS: &[(&str, u8, bool)] = &[("decodeagreement", 0, true), ("greedyagreement", 1, true)];
const HICONF_FLIPS_KEYS: &[(&str, u8, bool)] = &[("hiconfflips", 0, false), ("highconfflips", 1, false)];
const HICONF_TOTAL_KEYS: &[(&str, u8, bool)] =
    &[("hiconftotal", 0, false), ("highconfpositions", 1, false), ("highconftotal", 2, false)];
const DELTA_NLL_KEYS: &[(&str, u8, bool)] =
    &[("deltanll", 0, false), ("deltanllnats", 1, false), ("meandeltanll", 2, false)];

fn attach_kl(arms: &mut [Arm], files: &[(String, std::path::PathBuf)]) -> Result<(), String> {
    for (label, path) in files {
        let arm = arms.iter_mut().find(|a| a.label == *label).ok_or_else(|| format!("--kl {label} is not an arm"))?;
        if arm.kl.is_some() {
            return Err(format!("--kl {label} given twice"));
        }
        let value = read_value(path)?;
        let is_native_schema = value
            .get("schema")
            .and_then(Value::as_str)
            .is_some_and(|s| s.starts_with("sonde-llm/") || s.starts_with("serve-kit/"));
        if is_native_schema {
            let cmp = crate::kl::io::read_comparison(path)?;
            if cmp.top_logprobs == 0 || cmp.positions == 0 || cmp.uncovered > 0 {
                return Err(format!(
                    "{}: KL report has incomplete coverage (top_logprobs {}, {} positions, {} uncovered)",
                    path.display(),
                    cmp.top_logprobs,
                    cmp.positions,
                    cmp.uncovered
                ));
            }
            if let (Some(scored), Some(served)) =
                (cmp.candidate_image_digest.as_deref(), arm.receipt.recipe.image_digest.as_deref())
                && scored != served
            {
                return Err(format!(
                    "{}: KL report scored image {scored}, contradicting arm {:?} receipt image {served}",
                    path.display(),
                    arm.label
                ));
            }
            let summary = crate::kl::KlSummary::from(&cmp);
            let metrics = KlMetrics::from_summary(&summary);
            if metrics.is_empty() {
                return Err(format!("{}: no valid KL metrics", path.display()));
            }
            arm.kl = Some(metrics);
            continue;
        }
        let kl_digest = value
            .get("candidate_image_digest")
            .or_else(|| value.get("image_digest"))
            .or_else(|| value.get("summary").and_then(|s| s.get("candidate_image_digest")))
            .or_else(|| value.get("summary").and_then(|s| s.get("image_digest")))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let (Some(scored), Some(served)) = (kl_digest, arm.receipt.recipe.image_digest.as_deref())
            && scored != served
        {
            return Err(format!(
                "{}: KL report scored image {scored}, contradicting arm {:?} receipt image {served}",
                path.display(),
                arm.label
            ));
        }
        let explicit_uncovered = value.get("uncovered").and_then(Value::as_u64).unwrap_or(0);
        if explicit_uncovered > 0 {
            return Err(format!("{}: KL report has {explicit_uncovered} uncovered position(s)", path.display()));
        }
        let exact_vocab = value.get("exact_vocab").and_then(Value::as_bool);
        let has_hiconf_total = value
            .get("hiconf_total")
            .or_else(|| value.get("high_conf_positions"))
            .and_then(Value::as_u64)
            .is_some_and(|n| n > 0);
        if value.get("positions").and_then(Value::as_u64) == Some(0) && !(exact_vocab == Some(true) && has_hiconf_total)
        {
            return Err(format!("{}: KL report has zero scored positions", path.display()));
        }
        let metrics = extract_kl(&value);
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
    let bytes = crate::kl::io::read_bytes(path)?;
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
    for kind in [CellKind::Floor, CellKind::FloorDeep, CellKind::Ceiling, CellKind::FloorLong] {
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
    let mut workload_ids: Vec<String> = Vec::new();
    for arm in arms {
        for w in &arm.receipt.workloads {
            if !workload_ids.contains(&w.id) {
                workload_ids.push(w.id.clone());
            }
        }
    }
    for wid in &workload_ids {
        let values = arms
            .iter()
            .map(|a| {
                a.receipt.workloads.iter().find(|w| &w.id == wid).and_then(|w| w.decode_tok_s.filter(|v| v.is_finite()))
            })
            .collect();
        push_row(&mut rows, format!("workload.{wid}"), format!("Workload · {wid}"), "tok/s", true, arms, values);
    }
    push_row(&mut rows, "kl.mean".into(), "Mean KL".into(), "nats", false, arms, kl_values(arms, |k| k.mean_kl));
    push_row(&mut rows, "kl.p95".into(), "p95 KL".into(), "nats", false, arms, kl_values(arms, |k| k.p95_kl));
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
    push_row(
        &mut rows,
        "kl.hiconf_flips".into(),
        "High-conf flips (p ≥ 0.9)".into(),
        "count",
        false,
        arms,
        kl_values(arms, |k| k.hiconf_flips.map(|v| v as f64)),
    );
    push_row(
        &mut rows,
        "kl.delta_nll".into(),
        "ΔNLL vs ref".into(),
        "nats",
        false,
        arms,
        kl_values(arms, |k| k.delta_nll),
    );
    push_row(
        &mut rows,
        "spec.tok_per_cycle".into(),
        "Speculative tok/cycle".into(),
        "tok/cyc",
        true,
        arms,
        arms.iter().map(|a| a.receipt.speculative.as_ref().and_then(|s| s.mean_tok_per_cycle)).collect(),
    );
    push_row(
        &mut rows,
        "spec.accept_pct".into(),
        "Speculative accept rate".into(),
        "%",
        true,
        arms,
        arms.iter().map(|a| a.receipt.speculative.as_ref().and_then(|s| s.accept_rate_pct)).collect(),
    );
    push_row(
        &mut rows,
        "spec.backbone_ms".into(),
        "Speculative backbone".into(),
        "ms/cyc",
        false,
        arms,
        arms.iter().map(|a| a.receipt.speculative.as_ref().and_then(|s| s.backbone_ms_per_cycle)).collect(),
    );
    push_row(
        &mut rows,
        "spec.mtp_ms".into(),
        "Speculative MTP draft".into(),
        "ms/cyc",
        false,
        arms,
        arms.iter().map(|a| a.receipt.speculative.as_ref().and_then(|s| s.mtp_ms_per_cycle)).collect(),
    );
    push_row(
        &mut rows,
        "hardware.peak_memory_gb".into(),
        "Peak memory".into(),
        "GB",
        false,
        arms,
        arms.iter()
            .map(|a| a.receipt.hardware.memory.as_ref().and_then(|m| m.peak_used_mib).map(|mib| mib as f64 / 1024.0))
            .collect(),
    );
    push_row(
        &mut rows,
        "hardware.roofline_pct".into(),
        "DRAM roofline (c1)".into(),
        "%",
        true,
        arms,
        arms.iter().map(|a| a.receipt.decode_roofline().map(|r| r.roofline_pct)).collect(),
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
        CellKind::FloorDeep => "floor-deep",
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
    for kind in [CellKind::Floor, CellKind::FloorDeep, CellKind::Ceiling, CellKind::FloorLong] {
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

fn base_chart(title: &str, subtitle: &str, legend_items: Vec<String>) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("backgroundColor".into(), json!(DARK.surface));
    m.insert("color".into(), json!(COLOURS));
    m.insert(
        "title".into(),
        json!({
            "text": title,
            "subtext": subtitle,
            "left": 16,
            "top": 14,
            "textStyle": {"color": DARK.ink, "fontSize": 16},
            "subtextStyle": {"color": DARK.ink2, "fontSize": 12},
        }),
    );
    let legend_data: Vec<Value> = legend_items.into_iter().map(|name| json!({"name": name})).collect();
    m.insert(
        "legend".into(),
        json!({
            "type": "scroll",
            "top": 62,
            "left": 16,
            "textStyle": {"color": DARK.ink2, "fontSize": 12},
            "data": legend_data,
        }),
    );
    m.insert("grid".into(), json!({"left": "64", "right": "28", "top": "108", "bottom": "44", "containLabel": true}));
    m
}

fn axis_tooltip(pointer: &str) -> Value {
    json!({
        "trigger": "axis",
        "backgroundColor": DARK.page,
        "borderColor": DARK.border,
        "axisPointer": {"type": pointer},
    })
}

fn category_axis(data: Vec<String>) -> Value {
    json!({
        "type": "category",
        "data": data,
        "axisLine": {"lineStyle": {"width": 1.0, "color": DARK.axis}},
        "axisLabel": {"color": DARK.ink2},
    })
}

fn value_axis(name: &str) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("type".into(), json!("value"));
    m.insert("name".into(), json!(name));
    m.insert("nameTextStyle".into(), json!({"color": DARK.ink2, "fontSize": 11}));
    m.insert("axisLine".into(), json!({"lineStyle": {"width": 1.0, "color": DARK.axis}}));
    m.insert("axisLabel".into(), json!({"color": DARK.ink2}));
    m.insert("splitLine".into(), json!({"lineStyle": {"color": DARK.grid}}));
    m
}

fn serialize_chart(id: &'static str, title: &'static str, chart: Map<String, Value>) -> ChartSpec {
    let raw = serde_json::to_string(&Value::Object(chart)).expect("echarts option serializes to json");
    // Escape HTML-significant characters as JSON unicode escapes so raw tags never appear inside <script>.
    let option_json = raw.replace('&', "\\u0026").replace('<', "\\u003c").replace('>', "\\u003e");
    ChartSpec { id, title, option_json }
}

fn decode_chart(arms: &[Arm], rows: &[Row]) -> Option<ChartSpec> {
    let (prefix, subtitle) = [
        ("decode.floor.", "Floor decode aggregate, tok/s"),
        ("decode.floor-deep.", "Deep floor decode, tok/s"),
        ("decode.ceiling.", "Ceiling decode aggregate, tok/s"),
        ("decode.floor-long.", "Floor + long context decode aggregate, tok/s"),
    ]
    .into_iter()
    .find(|(prefix, _)| rows.iter().any(|r| r.id.starts_with(prefix)))?;
    let series_rows = rows_with(rows, prefix);
    let categories: Vec<String> =
        series_rows.iter().map(|r| r.id.rsplit('.').next().unwrap_or(r.label.as_str()).to_string()).collect();
    let arm_names: Vec<String> = arms.iter().map(|a| a.label.clone()).collect();
    let mut chart = base_chart("Decode throughput", subtitle, arm_names);
    chart.insert("tooltip".into(), axis_tooltip("shadow"));
    chart.insert("xAxis".into(), category_axis(categories));
    chart.insert("yAxis".into(), Value::Object(value_axis("tok/s")));
    let series: Vec<Value> = arms
        .iter()
        .enumerate()
        .map(|(ai, arm)| {
            let data: Vec<Option<f64>> =
                series_rows.iter().map(|r| r.cells.get(ai).and_then(|c| c.value).filter(|v| *v > 0.0)).collect();
            json!({
                "type": "bar",
                "name": arm.label,
                "itemStyle": {"color": colour(ai)},
                "data": data,
            })
        })
        .collect();
    chart.insert("series".into(), Value::Array(series));
    Some(serialize_chart("compare-decode", "Decode throughput", chart))
}

fn prefill_chart(arms: &[Arm], rows: &[Row]) -> Option<ChartSpec> {
    let series_rows = rows_with(rows, "prefill.");
    if series_rows.is_empty() {
        return None;
    }
    let categories: Vec<String> = series_rows.iter().map(|r| prefill_tick(&r.id)).collect();
    let arm_names: Vec<String> = arms.iter().map(|a| a.label.clone()).collect();
    let mut chart = base_chart("Prefill ramp", "Prefill tok/s by context depth", arm_names);
    chart.insert("tooltip".into(), axis_tooltip("line"));
    chart.insert("xAxis".into(), category_axis(categories));
    chart.insert("yAxis".into(), Value::Object(value_axis("tok/s")));
    let series: Vec<Value> = arms
        .iter()
        .enumerate()
        .map(|(ai, arm)| {
            let data: Vec<Option<f64>> = series_rows.iter().map(|r| r.cells.get(ai).and_then(|c| c.value)).collect();
            json!({
                "type": "line",
                "name": arm.label,
                "symbolSize": 7,
                "lineStyle": {"width": 2},
                "itemStyle": {"color": colour(ai)},
                "data": data,
            })
        })
        .collect();
    chart.insert("series".into(), Value::Array(series));
    Some(serialize_chart("compare-prefill", "Prefill ramp", chart))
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
    let mut chart = base_chart("Decode speed and quality", &subtitle, legend_names);
    chart
        .insert("tooltip".into(), json!({"trigger": "item", "backgroundColor": DARK.page, "borderColor": DARK.border}));
    let mut x_axis = value_axis("Decode tok/s");
    x_axis.insert("nameLocation".into(), json!("middle"));
    x_axis.insert("nameGap".into(), json!(28));
    chart.insert("xAxis".into(), Value::Object(x_axis));
    chart.insert("yAxis".into(), Value::Object(value_axis(quality_unit(&quality))));
    let series: Vec<Value> = points
        .into_iter()
        .map(|point| {
            json!({
                "type": "scatter",
                "name": point.arm,
                "symbolSize": 12,
                "itemStyle": {"color": point.colour},
                "label": {"show": true, "position": "top", "color": DARK.ink, "formatter": "{a}"},
                "data": [[point.x, point.y]],
            })
        })
        .collect();
    chart.insert("series".into(), Value::Array(series));
    Some(serialize_chart("compare-pareto", "Decode speed and quality", chart))
}

fn quality_unit(quality: &Quality) -> &'static str {
    match quality {
        Quality::Kl => "nats",
        Quality::Eval(_) => "score",
    }
}

fn page(
    title: &str,
    arms: &[String],
    rows: &[Row],
    charts: &[ChartSpec],
    fidelity: &[FidelitySummary],
    credits: &[Credit],
) -> String {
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
    if !fidelity.is_empty() {
        out.push_str("<div class=\"fidelity-strip\">");
        for f in fidelity {
            out.push_str("<span class=\"fidelity-pill\"><span class=\"dot\" style=\"background:");
            out.push_str(f.dot_colour());
            out.push_str("\"></span>");
            out.push_str(&esc(&f.badge_text()));
            out.push_str("</span>");
        }
        out.push_str("</div>\n");
    }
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
    out.push_str("</tbody>\n</table>\n");
    if !credits.is_empty() {
        out.push_str("<p class=\"meta\" style=\"margin-top:24px\">Credits: ");
        out.push_str(&esc(&credits.iter().map(Credit::short_label).collect::<Vec<_>>().join(" · ")));
        out.push_str("</p>\n");
    }
    out.push_str("</main>\n");
    if !charts.is_empty() {
        out.push_str("<script src=\"");
        out.push_str(ECHARTS_CDN);
        out.push_str("\" integrity=\"");
        out.push_str(ECHARTS_SRI);
        out.push_str("\" crossorigin=\"anonymous\"></script>\n<script>\n");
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
         .fidelity-strip{{display:flex;flex-wrap:wrap;gap:10px;margin:0 0 20px}}\
         .fidelity-pill{{display:inline-flex;align-items:center;gap:8px;padding:6px 12px;border-radius:999px;background:{surface};border:1px solid {grid};font-size:13px;font-variant-numeric:tabular-nums}}\
         .fidelity-pill .dot{{width:8px;height:8px;border-radius:50%;display:inline-block}}\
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

fn markdown(
    title: &str,
    baseline: &str,
    arms: &[String],
    rows: &[Row],
    reliability: Option<&crate::stats::gtheory::GStudy>,
    credits: &[Credit],
) -> String {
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
    if let Some(rel) = reliability {
        lines.push(String::new());
        lines.push(format!(
            "Reliability (G-theory across {} arms × {} throughput cells): {}.",
            rel.arms,
            rel.items,
            rel.summary()
        ));
    }
    if !credits.is_empty() {
        lines.push(String::new());
        lines.push("## Credits".into());
        lines.push(String::new());
        for c in credits {
            lines.push(c.markdown_line());
        }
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
        "%" => format!("{value:.1}%"),
        "count" => format!("{}", value.round() as u64),
        "GB" | "tok/cyc" | "ms/cyc" => format!("{value:.2}"),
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
            KlMetrics {
                mean_kl: Some(0.02),
                top1_agreement: Some(0.97),
                decode_agreement: Some(0.99),
                ..Default::default()
            }
        );
        let flexible = json!({"meanKl": 0.03, "top1": 97.5, "greedy_agreement": 99});
        assert_eq!(
            extract_kl(&flexible),
            KlMetrics {
                mean_kl: Some(0.03),
                top1_agreement: Some(0.975),
                decode_agreement: Some(0.99),
                ..Default::default()
            }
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
        faster.kl = Some(KlMetrics {
            mean_kl: Some(0.0625),
            top1_agreement: Some(0.75),
            decode_agreement: Some(0.875),
            ..Default::default()
        });
        faster.eval.insert("mmlu".into(), 1.0);
        let mut base = arm("base", 100.0);
        base.kl = Some(KlMetrics { mean_kl: Some(0.125), top1_agreement: Some(0.5), ..Default::default() });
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

    #[test]
    fn compare_png_card_is_deterministic_and_shows_credits() {
        let mut base = arm("base", 100.0);
        let mut cand = arm("cand", 130.0);
        cand.receipt.recipe.credits.push(Credit {
            author: "@kernel-dev".into(),
            repo: Some("https://example.invalid/kernel".into()),
            commit: None,
            kind: Some("adapted".into()),
            what: "fused dequant epilogue".into(),
        });
        base.kl = Some(KlMetrics { mean_kl: Some(0.01), top1_agreement: Some(0.99), ..Default::default() });
        cand.kl = Some(KlMetrics { mean_kl: Some(0.012), top1_agreement: Some(0.985), ..Default::default() });
        let r = build(&Input { title: Some("Base vs Cand".into()), arms: vec![base, cand] }).unwrap();
        let s = r.svg();
        assert!(s.contains("Base vs Cand") && s.contains("+30.0%"), "{s}");
        assert!(s.contains("98.50%") && s.contains("Credits: @kernel-dev (fused dequant epilogue)"), "{s}");
        assert!(r.markdown.contains("## Credits") && r.html.contains("Credits: @kernel-dev"), "{}", r.markdown);
        let p1 = r.png().unwrap();
        let p2 = r.png().unwrap();
        assert!(p1.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_eq!(p1, p2);
    }

    #[test]
    fn compare_surfaces_fidelity_strip_workloads_memory_speculative_and_roofline() {
        let mut base = arm("base", 100.0);
        let mut cand = arm("cand", 145.0);
        base.receipt.hardware.dram_bandwidth_gbs = Some(600.0);
        base.receipt.hardware.active_bytes_gb = Some(3.6);
        cand.receipt.hardware.dram_bandwidth_gbs = Some(600.0);
        cand.receipt.hardware.active_bytes_gb = Some(3.6);
        base.receipt.hardware.memory = Some(crate::bench::receipt::MemoryTelemetry {
            unified: true,
            total_mib: 131_072,
            peak_used_mib: Some(49_152),
            min_free_mib: Some(81_920),
            samples: 10,
            ..Default::default()
        });
        cand.receipt.hardware.memory = Some(crate::bench::receipt::MemoryTelemetry {
            unified: true,
            total_mib: 131_072,
            peak_used_mib: Some(40_960),
            min_free_mib: Some(90_112),
            samples: 10,
            ..Default::default()
        });
        cand.receipt.speculative = Some(crate::bench::receipt::SpeculativeStats {
            requests: 4,
            total_tokens: 1024,
            total_cycles: 320,
            mean_tok_per_cycle: Some(3.2),
            accepted_drafts: 704,
            proposed_drafts: 960,
            accept_rate_pct: Some(73.3),
            backbone_ms_per_cycle: Some(4.5),
            mtp_ms_per_cycle: Some(1.1),
            ..Default::default()
        });
        cand.receipt.workloads.push(crate::bench::receipt::WorkloadResult {
            id: "prose_stochastic".into(),
            kind: "prose".into(),
            temperature: 0.7,
            top_p: Some(0.95),
            max_tokens: 512,
            prompt_tokens: Some(48),
            gen_tokens: Some(400),
            ttft_s: Some(0.12),
            wall_s: 2.5,
            decode_tok_s: Some(168.0),
            finish: Some("stop".into()),
            tool_calls: 0,
            error: None,
        });
        // Attach KL directly onto candidate receipt (auto-read without --kl).
        cand.receipt.kl_reports.push(crate::kl::NamedKl {
            name: "exact".into(),
            summary: crate::kl::KlSummary {
                status: crate::schema::Status::Pass,
                reference_model: "ref".into(),
                reference_label: None,
                candidate_model: "cand".into(),
                candidate_label: None,
                candidate_image_digest: None,
                corpus_sha256: "external".into(),
                top_logprobs: 0,
                thresholds: crate::kl::Thresholds::default(),
                positions: 512,
                uncovered: 0,
                mean_kl: 0.0085,
                p95_kl: 0.0294,
                mean_tv: None,
                mean_tv_upper: None,
                cvar10_tv: None,
                cvar10_tv_upper: None,
                cvar1_tv: None,
                cvar1_tv_upper: None,
                answer_nats: None,
                mean_retained_mass: None,
                mean_tv_tail_bound: None,
                top1_agreement: 0.987,
                top5_agreement: 0.0,
                mean_abs_delta_logprob: None,
                high_conf_positions: Some(412),
                high_conf_flips: Some(0),
                margin_conf_positions: None,
                margin_conf_flips: None,
                scored_items: None,
                greedy_preserved_items: None,
                confidence_assessed_items: None,
                confidence_preserved_items: None,
                delta_nll: Some(0.0012),
                exact_vocab: Some(true),
                text_tier: None,
            },
        });
        let r = build(&Input { title: Some("Base vs Cand".into()), arms: vec![base, cand] }).unwrap();
        assert_eq!(cell(&r, "kl.mean", "cand").value, Some(0.0085));
        assert_eq!(cell(&r, "kl.p95", "cand").value, Some(0.0294));
        assert_eq!(cell(&r, "kl.hiconf_flips", "cand").value, Some(0.0));
        assert_eq!(cell(&r, "kl.delta_nll", "cand").value, Some(0.0012));
        assert_eq!(cell(&r, "workload.prose_stochastic", "cand").value, Some(168.0));
        assert_eq!(cell(&r, "spec.tok_per_cycle", "cand").value, Some(3.2));
        assert_eq!(cell(&r, "hardware.peak_memory_gb", "cand").value, Some(40.0));
        assert!(cell(&r, "hardware.roofline_pct", "cand").value.is_some());
        let svg = r.svg();
        assert!(svg.contains("Fidelity"), "{svg}");
        assert!(svg.contains("0.0085") && svg.contains("hc-flips 0/412"), "{svg}");
        // Negative baseline never emits a sign-inverted percentage delta.
        assert_eq!(delta_pct(-0.001, -0.002), None);
        // Lossless p95_kl = 0.0 and catastrophic top1_agreement = 0.0 are preserved when positions > 0.
        let zero_summary = crate::kl::KlSummary {
            status: crate::schema::Status::Fail,
            reference_model: "ref".into(),
            reference_label: None,
            candidate_model: "cand".into(),
            candidate_label: None,
            candidate_image_digest: None,
            corpus_sha256: "x".into(),
            top_logprobs: 5,
            thresholds: crate::kl::Thresholds::default(),
            positions: 100,
            uncovered: 0,
            mean_kl: 0.0,
            p95_kl: 0.0,
            mean_tv: None,
            mean_tv_upper: None,
            cvar10_tv: None,
            cvar10_tv_upper: None,
            cvar1_tv: None,
            cvar1_tv_upper: None,
            answer_nats: None,
            mean_retained_mass: None,
            mean_tv_tail_bound: None,
            top1_agreement: 0.0,
            top5_agreement: 0.0,
            mean_abs_delta_logprob: None,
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
        let km = KlMetrics::from_summary(&zero_summary);
        assert_eq!((km.p95_kl, km.top1_agreement), (Some(0.0), Some(0.0)));
        assert!(r.html.contains("fidelity-strip") && r.html.contains("hc-flips 0/412"));
    }

    #[test]
    fn compare_computes_g_theory_reliability_across_throughput_cells() {
        let base = arm("base", 100.0);
        let mut mid = arm("mid", 120.0);
        let mut fast = arm("fast", 150.0);
        for (a, scale) in [(&mut mid, 1.2_f64), (&mut fast, 1.5_f64)] {
            for c in &mut a.receipt.cells {
                if let Some(v) = c.decode_aggregate_tok_s.as_mut() {
                    *v *= scale;
                }
                if let Some(v) = c.prefill_tok_s.as_mut() {
                    *v *= scale;
                }
            }
        }
        let r = build(&Input { title: Some("Speed scaling".into()), arms: vec![base, mid, fast] }).unwrap();
        let rel = r.reliability.as_ref().expect("reliability over >=2 shared throughput cells");
        assert_eq!(rel.arms, 3);
        assert!(rel.items >= 2);
        assert!(rel.g_relative > 0.90, "{rel:?}");
        assert!(r.markdown.contains("Reliability (G-theory across 3 arms"), "{}", r.markdown);
        assert!(r.to_json()["reliability"]["g_relative"].as_f64().unwrap() > 0.90);
        // ECharts script tag carries verified SRI hash and crossorigin="anonymous".
        assert!(r.html.contains(ECHARTS_SRI) && r.html.contains("crossorigin=\"anonymous\""), "missing SRI on ECharts");

        // Opposite prefill trade-offs must not contaminate decode-cell G-theory reliability.
        let mut trade_a = arm("base", 100.0);
        let mut trade_b = arm("fast-decode-slow-prefill", 100.0);
        for c in &mut trade_b.receipt.cells {
            if let Some(v) = c.decode_aggregate_tok_s.as_mut() {
                *v *= 1.5;
            }
            if let Some(v) = c.prefill_tok_s.as_mut() {
                *v *= 0.3;
            }
        }
        trade_a.receipt.cells.iter_mut().for_each(|c| {
            if let Some(v) = c.prefill_tok_s.as_mut() {
                *v *= 1.0;
            }
        });
        let r_trade = build(&Input { title: None, arms: vec![trade_a, trade_b] }).unwrap();
        assert!(r_trade.reliability.as_ref().unwrap().g_relative > 0.99, "{:?}", r_trade.reliability);
    }

    #[test]
    fn attach_kl_rejects_contradicting_candidate_image_digest() {
        let dir = tempfile::tempdir().unwrap();
        let kl_path = dir.path().join("kl.json");
        std::fs::write(
            &kl_path,
            serde_json::to_vec(&json!({
                "candidate_image_digest": format!("sha256:{}", "b".repeat(64)),
                "mean_kl": 0.004,
                "top1_agreement": 0.99
            }))
            .unwrap(),
        )
        .unwrap();

        let mut a = arm("cand", 120.0);
        a.receipt.recipe.image_digest = Some(format!("sha256:{}", "a".repeat(64)));
        let err = attach_kl(std::slice::from_mut(&mut a), &[("cand".into(), kl_path.clone())]).unwrap_err();
        assert!(err.contains("contradicting arm"), "{err}");

        // Matching digest succeeds.
        a.receipt.recipe.image_digest = Some(format!("sha256:{}", "b".repeat(64)));
        attach_kl(std::slice::from_mut(&mut a), &[("cand".into(), kl_path)]).unwrap();
        assert_eq!(a.kl.as_ref().unwrap().mean_kl, Some(0.004));

        // 0-position or uncovered KL report must be rejected instead of rendering as lossless KL 0.0000.
        let empty_kl = dir.path().join("empty.json");
        std::fs::write(&empty_kl, serde_json::to_vec(&json!({"mean_kl": 0.0, "positions": 0})).unwrap()).unwrap();
        let mut b = arm("cand", 120.0);
        let err = attach_kl(std::slice::from_mut(&mut b), &[("cand".into(), empty_kl)]).unwrap_err();
        assert!(err.contains("zero scored positions"), "{err}");
    }
}
