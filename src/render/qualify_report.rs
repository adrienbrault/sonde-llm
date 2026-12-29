//! Self-contained dark-mode HTML summary report for a single `sonde-llm qualify` run.
//!
//! Works offline with zero external assets: embeds dark-slate SVG charts directly from [`super::charts`],
//! KPI tiles (with optional deltas vs `--baseline`), the full benchmark cell table, hardware/KL notes,
//! boot-audit phase timings, screen-first results, and the complete gate checklist (surfacing any FAIL/WARN
//! rows at the top). Also renders cleanly on early aborts (preflight, live, behaviour, screen-first, or gate)
//! when no full receipt was written yet.

use std::fmt::Write as _;
use std::path::Path;

use crate::bench::ScreenFirstReport;
use crate::bench::receipt::{Cell, CellKind, Receipt};
use crate::bootaudit::Audit;
use crate::schema::{GateReport, Status};

use super::{Stamp, ThemeChoice, charts, fmt_rate};

/// Inputs to [`render`]. Every field is optional so early-abort runs still produce a useful HTML summary.
#[derive(Debug, Clone, Default)]
pub struct Input<'a> {
    pub receipt: Option<&'a Receipt>,
    pub baseline: Option<&'a Receipt>,
    pub gate: Option<&'a GateReport>,
    pub boot_audit: Option<&'a Audit>,
    pub screen: Option<&'a ScreenFirstReport>,
    /// Optional private `sonde-llm/workload-score/v1` JSON (`score.json`) to surface in local HTML reports.
    pub score: Option<&'a serde_json::Value>,
    /// Short phase label when `qualify` stopped early (e.g. `"preflight"`, `"live checks"`, `"screen-first"`).
    pub stopped_at: Option<&'a str>,
    pub elapsed_s: Option<f64>,
    pub tool_build: &'a str,
}

/// Format a path as a clickable `file://` URL (best-effort absolute path).
pub fn file_url(path: &Path) -> String {
    let abs = std::fs::canonicalize(path).unwrap_or_else(|_| {
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir().map(|cwd| cwd.join(path)).unwrap_or_else(|_| path.to_path_buf())
        }
    });
    let s = abs.to_string_lossy().replace('\\', "/");
    let encoded = s.replace('%', "%25").replace(' ', "%20").replace('#', "%23").replace('?', "%3F");
    if encoded.starts_with('/') { format!("file://{encoded}") } else { format!("file:///{encoded}") }
}

fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn status_badge(status: Status) -> (&'static str, &'static str) {
    match status {
        Status::Pass => ("pass", "PASS"),
        Status::Fail => ("fail", "FAIL"),
        Status::Warn => ("warn", "WARN"),
        Status::Skip => ("skip", "SKIP"),
    }
}

fn fmt_opt_f1(v: Option<f64>) -> String {
    v.map_or_else(|| "—".into(), |x| format!("{x:.1}"))
}

fn fmt_opt_s(v: Option<f64>) -> String {
    v.map_or_else(|| "—".into(), |x| format!("{x:.2}s"))
}

/// True when `n` observations cannot statistically support the `pct` tail (`n * min(pct, 1 - pct) < 5`, e.g. `n < 500`
/// for p99). Matches BetterBench's sample-size honesty threshold so thin tails are flagged with `†` rather than hidden.
fn thin_percentile(n: u32, pct: f64) -> bool {
    let tail = pct.min(1.0 - pct);
    (n as f64) * tail < 5.0
}

fn thin_dagger(n: u32, pct: f64) -> String {
    if !thin_percentile(n, pct) {
        return String::new();
    }
    let min_n = (5.0 / pct.min(1.0 - pct)).ceil() as u32;
    let label = format!("p{}", (pct * 100.0).round() as u32);
    format!(
        "<sup class=\"thin\" title=\"Thin tail sample (n={n} &lt; {min_n} for {label}): treat as worst observed, not a true percentile\">†</sup>"
    )
}

/// Inline dark-mode SVG strip plot showing individual per-request decode throughput samples, IQR bar, and median marker
/// for every decode cell that recorded >= 2 samples.
fn render_decode_strip_svg(cells: &[Cell]) -> Option<String> {
    let rows: Vec<&Cell> =
        cells.iter().filter(|c| c.kind != CellKind::Prefill && c.decode_tok_s_samples.len() >= 2).collect();
    if rows.is_empty() {
        return None;
    }
    let max_v = rows
        .iter()
        .flat_map(|c| c.decode_tok_s_samples.iter().copied())
        .filter(|v| v.is_finite() && *v > 0.0)
        .fold(0.0_f64, f64::max);
    if max_v <= 0.0 {
        return None;
    }
    let x_max = (max_v * 1.08).max(10.0);
    let left = 128.0_f64;
    let right = 72.0_f64;
    let top = 36.0_f64;
    let bottom = 28.0_f64;
    let row_h = 30.0_f64;
    let plot_w = 460.0_f64;
    let w = left + plot_w + right;
    let h = top + (rows.len() as f64) * row_h + bottom;

    let mut svg = String::with_capacity(4096);
    let _ = writeln!(
        svg,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0} {h:.0}" role="img" aria-label="Per-request decode throughput distribution">"##
    );
    let _ = writeln!(svg, r##"<rect width="{w:.0}" height="{h:.0}" fill="none"/>"##);
    let _ = writeln!(
        svg,
        r##"<text x="12" y="20" fill="#e6edf3" font-size="13" font-weight="600" font-family="system-ui,sans-serif">Per-Request Decode Spread (tok/s · strip dots + IQR + p50)</text>"##
    );
    // Vertical gridlines (5 ticks)
    for i in 0..=4 {
        let frac = i as f64 / 4.0;
        let x = left + frac * plot_w;
        let tick = frac * x_max;
        let _ = writeln!(
            svg,
            r##"<line x1="{x:.1}" y1="{top:.1}" x2="{x:.1}" y2="{:.1}" stroke="#30363d" stroke-width="1" stroke-dasharray="2,3"/>"##,
            h - bottom
        );
        let _ = writeln!(
            svg,
            r##"<text x="{x:.1}" y="{:.1}" fill="#8b949e" font-size="10.5" text-anchor="middle" font-family="ui-monospace,monospace">{tick:.0}</text>"##,
            h - 9.0
        );
    }

    for (idx, c) in rows.iter().enumerate() {
        let cy = top + (idx as f64 + 0.5) * row_h;
        let mut sorted: Vec<f64> = c.decode_tok_s_samples.iter().copied().filter(|v| v.is_finite()).collect();
        sorted.sort_by(f64::total_cmp);
        if sorted.is_empty() {
            continue;
        }
        let x_of = |v: f64| left + (v / x_max).clamp(0.0, 1.0) * plot_w;
        let min_x = x_of(sorted[0]);
        let max_x = x_of(*sorted.last().unwrap());
        let q1 = crate::stats::percentile(&sorted, 0.25).unwrap_or(sorted[0]);
        let med = c.decode_tok_s_p50.or_else(|| crate::stats::median(&sorted)).unwrap_or(sorted[0]);
        let q3 = crate::stats::percentile(&sorted, 0.75).unwrap_or(*sorted.last().unwrap());
        let q1_x = x_of(q1);
        let q3_x = x_of(q3);
        let med_x = x_of(med);

        // Row label
        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{:.1}" fill="#c9d1d9" font-size="11.5" text-anchor="end" font-family="ui-monospace,monospace">{}</text>"##,
            left - 10.0,
            cy + 4.0,
            esc(&c.id)
        );
        // Min-max whisker
        let _ = writeln!(
            svg,
            r##"<line x1="{min_x:.1}" y1="{cy:.1}" x2="{max_x:.1}" y2="{cy:.1}" stroke="#484f58" stroke-width="1.5"/>"##
        );
        // IQR band
        let iqr_w = (q3_x - q1_x).max(2.0);
        let _ = writeln!(
            svg,
            r##"<rect x="{q1_x:.1}" y="{:.1}" width="{iqr_w:.1}" height="12" rx="2" fill="rgba(88,166,255,0.22)" stroke="rgba(88,166,255,0.55)" stroke-width="1"/>"##,
            cy - 6.0
        );
        // Individual per-request strip dots with deterministic vertical jitter
        for (j, &val) in c.decode_tok_s_samples.iter().enumerate() {
            if !val.is_finite() {
                continue;
            }
            let dx = x_of(val);
            let jitter = (((j * 7 + idx * 3) % 9) as f64 - 4.0) * 1.4;
            let dy = cy + jitter;
            let _ = writeln!(
                svg,
                r##"<circle cx="{dx:.1}" cy="{dy:.1}" r="2.6" fill="#58a6ff" fill-opacity="0.72"><title>{}: {val:.1} tok/s (req #{})</title></circle>"##,
                esc(&c.id),
                j + 1
            );
        }
        // Median marker
        let _ = writeln!(
            svg,
            r##"<line x1="{med_x:.1}" y1="{:.1}" x2="{med_x:.1}" y2="{:.1}" stroke="#f0f6fc" stroke-width="2.2"><title>{} p50: {med:.1} tok/s (n={})</title></line>"##,
            cy - 8.5,
            cy + 8.5,
            esc(&c.id),
            sorted.len()
        );
        // Right-hand p50 value
        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{:.1}" fill="#e6edf3" font-size="11.5" font-weight="600" font-family="ui-monospace,monospace">{med:.1}</text>"##,
            left + plot_w + 10.0,
            cy + 4.0
        );
    }

    svg.push_str("</svg>\n");
    Some(svg)
}

fn fmt_u64_commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn delta_span(cand: Option<f64>, base: Option<f64>, higher_better: bool) -> String {
    let (Some(c), Some(b)) = (cand, base) else {
        return String::new();
    };
    if b.abs() < 1e-9 || !c.is_finite() || !b.is_finite() {
        return String::new();
    }
    let pct = (c - b) / b * 100.0;
    let cls = if pct.abs() < 0.5 {
        "delta neutral"
    } else if (pct > 0.0) == higher_better {
        "delta good"
    } else {
        "delta bad"
    };
    format!(r#"<span class="{cls}">{pct:+.1}%</span>"#)
}

fn find_cell<'a>(receipt: Option<&'a Receipt>, id: &str) -> Option<&'a Cell> {
    receipt?.cells.iter().find(|c| c.id == id)
}

fn overall_badge(input: &Input<'_>) -> (&'static str, String) {
    if let Some(phase) = input.stopped_at {
        return ("fail", format!("STOPPED ({})", phase.to_uppercase()));
    }
    if let Some(gate) = input.gate
        && gate.exit_code() != 0
    {
        return ("fail", "GATE FAIL".into());
    }
    if let Some(r) = input.receipt {
        if r.cells.iter().any(|c| c.errors > 0) {
            return ("fail", "CELL ERRORS".into());
        }
        let why = r.unpublishable();
        if !why.is_empty() {
            return ("warn", "NOT PUBLISHABLE".into());
        }
        return ("pass", "QUALIFIED".into());
    }
    ("warn", "INCOMPLETE".into())
}

/// Render a deterministic, self-contained dark-mode HTML summary of a `qualify` run.
pub fn render(input: &Input<'_>) -> String {
    let title = input
        .receipt
        .map(|r| {
            let mut t = r.recipe.name.clone();
            if let Some(rel) = r.recipe.release.as_deref().filter(|s| !s.is_empty()) {
                t.push(' ');
                t.push_str(rel);
            }
            t
        })
        .or_else(|| input.gate.and_then(|g| g.model.clone()))
        .unwrap_or_else(|| "sonde-llm qualify".into());

    let (badge_cls, badge_text) = overall_badge(input);
    let mut html = String::with_capacity(32 * 1024);

    let _ = writeln!(
        html,
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title_esc} — sonde-llm qualify</title>
<style>
:root {{
  --bg: #0d1117;
  --panel: #161b22;
  --panel-alt: #1b222c;
  --border: #30363d;
  --text: #e6edf3;
  --muted: #8b949e;
  --pass: #2ea043;
  --pass-bg: rgba(46, 160, 67, 0.16);
  --warn: #d29922;
  --warn-bg: rgba(210, 153, 34, 0.16);
  --fail: #f85149;
  --fail-bg: rgba(248, 81, 73, 0.18);
  --skip: #8b949e;
  --skip-bg: rgba(139, 148, 158, 0.16);
  --accent: #58a6ff;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  padding: 24px 28px 48px;
  background: var(--bg);
  color: var(--text);
  font-family: system-ui, -apple-system, 'Segoe UI', 'DejaVu Sans', sans-serif;
  font-size: 14px;
  line-height: 1.5;
}}
.wrap {{ max-width: 1320px; margin: 0 auto; }}
header {{
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px;
  border-bottom: 1px solid var(--border);
  padding-bottom: 14px;
  margin-bottom: 20px;
}}
h1 {{ margin: 0; font-size: 22px; font-weight: 650; letter-spacing: -0.01em; }}
h2 {{ margin: 26px 0 10px; font-size: 16px; font-weight: 600; color: var(--text); }}
.meta {{ color: var(--muted); font-size: 12.5px; display: flex; flex-wrap: wrap; gap: 14px; margin-top: 6px; }}
.mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.5px; }}
.badge {{
  display: inline-block;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 650;
  letter-spacing: 0.03em;
  vertical-align: middle;
}}
.badge.pass {{ color: #56d364; background: var(--pass-bg); border: 1px solid rgba(46,160,67,0.45); }}
.badge.warn {{ color: #e3b341; background: var(--warn-bg); border: 1px solid rgba(210,153,34,0.45); }}
.badge.fail {{ color: #ff7b72; background: var(--fail-bg); border: 1px solid rgba(248,81,73,0.45); }}
.badge.skip {{ color: var(--muted); background: var(--skip-bg); border: 1px solid var(--border); }}
.kpis {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 12px;
  margin-bottom: 20px;
}}
.kpi {{
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 14px;
}}
.kpi .label {{ font-size: 11.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
.kpi .val {{ font-size: 20px; font-weight: 650; margin-top: 4px; }}
.kpi .sub {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
.delta {{ font-size: 12px; font-weight: 600; margin-left: 6px; }}
.delta.good {{ color: #56d364; }}
.delta.bad {{ color: #ff7b72; }}
.delta.neutral {{ color: var(--muted); }}
.banner {{
  padding: 10px 14px;
  border-radius: 8px;
  margin-bottom: 16px;
  font-size: 13px;
}}
.banner.warn {{ background: var(--warn-bg); border: 1px solid rgba(210,153,34,0.45); color: #f2cc60; }}
.banner.fail {{ background: var(--fail-bg); border: 1px solid rgba(248,81,73,0.45); color: #ffa198; }}
.charts {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
  gap: 14px;
  margin: 14px 0 20px;
}}
.chart-card {{
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px;
  overflow: hidden;
}}
.chart-card svg {{ width: 100%; height: auto; display: block; }}
table {{
  width: 100%;
  border-collapse: collapse;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
  font-size: 13px;
}}
th, td {{
  padding: 7px 10px;
  border-bottom: 1px solid var(--border);
  text-align: left;
  vertical-align: top;
}}
th {{
  background: var(--panel-alt);
  color: var(--muted);
  font-weight: 600;
  font-size: 11.5px;
  text-transform: uppercase;
  letter-spacing: 0.03em;
}}
tr:last-child td {{ border-bottom: none; }}
td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 14px; margin-top: 14px; }}
.card {{
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 14px 16px;
}}
.card h3 {{ margin: 0 0 10px; font-size: 14px; color: var(--text); }}
.kv-list {{ margin: 0; padding: 0; list-style: none; font-size: 13px; }}
.kv-list li {{ padding: 3px 0; border-bottom: 1px solid rgba(48,54,61,0.5); display: flex; justify-content: space-between; gap: 12px; }}
.kv-list li:last-child {{ border-bottom: none; }}
details {{ margin-top: 12px; }}
summary {{ cursor: pointer; color: var(--accent); font-weight: 600; padding: 6px 0; user-select: none; }}
.fix {{ color: #e3b341; font-size: 12px; margin-top: 3px; }}
.muted {{ color: var(--muted); }}
.thin {{ color: var(--warn); font-weight: 700; margin-left: 2px; cursor: help; }}
.warn-text {{ color: #e3b341; font-weight: 600; }}
.footnote {{ color: var(--muted); font-size: 12px; margin: 6px 0 0; }}
</style>
</head>
<body>
<div class="wrap">
<header>
  <div>
    <h1>{title_esc} <span class="badge {badge_cls}">{badge_text_esc}</span></h1>
    <div class="meta">"#,
        title_esc = esc(&title),
        badge_cls = badge_cls,
        badge_text_esc = esc(&badge_text),
    );

    if let Some(r) = input.receipt {
        let _ =
            write!(html, "<span><strong>Model:</strong> <span class=\"mono\">{}</span></span>", esc(&r.recipe.model));
        if let Some(ref dig) = r.recipe.image_digest {
            let short: String = dig.strip_prefix("sha256:").unwrap_or(dig).chars().take(12).collect();
            let _ = write!(
                html,
                "<span title=\"{}\"><strong>Image:</strong> <span class=\"mono\">sha256:{}</span></span>",
                esc(dig),
                esc(&short)
            );
        }
        let _ = write!(html, "<span><strong>Measured (UTC):</strong> {}</span>", esc(&r.created_utc));
        if let Some(kv) = r.kv_pool_tokens {
            let _ = write!(html, "<span><strong>KV pool:</strong> {} tok</span>", fmt_u64_commas(kv));
        }
    }
    if let Some(s) = input.elapsed_s.or_else(|| input.gate.map(|g| g.elapsed_s)) {
        let _ = write!(html, "<span><strong>Elapsed:</strong> {s:.1}s</span>");
    }
    if !input.tool_build.is_empty() {
        let _ = write!(
            html,
            "<span><strong>sonde-llm:</strong> <span class=\"mono\">{}</span></span>",
            esc(input.tool_build)
        );
    }
    html.push_str("</div></div></header>\n");

    if let Some(r) = input.receipt {
        if let Some(desc) = r.recipe.description.as_deref().filter(|s| !s.is_empty()) {
            let _ = writeln!(html, "<p class=\"muted\" style=\"margin-top:0\">{}</p>", esc(desc));
        }
        let why = r.unpublishable();
        if !why.is_empty() {
            let _ = writeln!(
                html,
                "<div class=\"banner warn\"><strong>Not publishable:</strong> {}</div>",
                esc(&why.join("; "))
            );
        }
    }
    if let Some(phase) = input.stopped_at {
        let _ = writeln!(
            html,
            "<div class=\"banner fail\"><strong>Qualify stopped early at {}.</strong> Inspect the failing rows below before rerunning.</div>",
            esc(phase)
        );
    }

    // KPI strip
    html.push_str("<section class=\"kpis\">\n");
    if let Some(r) = input.receipt {
        let widest_deep: Option<(String, String)> = r
            .cells
            .iter()
            .filter(|c| c.kind == CellKind::FloorDeep && c.concurrency > 1)
            .max_by_key(|c| c.concurrency)
            .map(|c| (c.id.clone(), format!("Floor deep c{}", c.concurrency)));
        let mut kpi_slots: Vec<(String, String)> =
            vec![("floor@c1".into(), "Floor c1".into()), ("floor-deep@c1".into(), "Floor deep".into())];
        if let Some(slot) = widest_deep {
            kpi_slots.push(slot);
        }
        kpi_slots.extend([
            ("floor@c4".into(), "Floor c4".into()),
            ("floor@c8".into(), "Floor c8".into()),
            ("floor@c16".into(), "Floor c16".into()),
            ("ceiling@c16".into(), "Ceiling c16".into()),
        ]);
        for (id, label) in kpi_slots {
            if let Some(c) = find_cell(Some(r), &id) {
                let base_c = find_cell(input.baseline, &id);
                let title = if c.kind == CellKind::FloorDeep {
                    c.depth_label().map_or_else(|| label.clone(), |d| format!("{label} ({d})"))
                } else {
                    label
                };
                let (val_str, sub_str, d) = if c.concurrency <= 1 {
                    let rate = c.decode_tok_s_p50.or(c.decode_aggregate_tok_s);
                    let base_rate = base_c.and_then(|b| b.decode_tok_s_p50.or(b.decode_aggregate_tok_s));
                    let p10 = c.decode_tok_s_p10.map(|v| format!("p10 {} · ", fmt_rate(v))).unwrap_or_default();
                    let rt = c.request_time_s_p50().map(|v| format!(" · req {v:.2}s")).unwrap_or_default();
                    (
                        rate.map(fmt_rate).unwrap_or_else(|| "—".into()),
                        format!("{p10}TTFT {}{rt}", fmt_opt_s(c.ttft_s_p50)),
                        delta_span(rate, base_rate, true),
                    )
                } else {
                    let agg = c.decode_aggregate_tok_s;
                    let base_agg = base_c.and_then(|b| b.decode_aggregate_tok_s);
                    let stream = c.decode_tok_s_p50.map(fmt_rate).unwrap_or_else(|| "—".into());
                    let rt = c.request_time_s_p50().map(|v| format!(" · req {v:.2}s")).unwrap_or_default();
                    (
                        agg.map(fmt_rate).unwrap_or_else(|| "—".into()),
                        format!("{stream} /stream{rt}"),
                        delta_span(agg, base_agg, true),
                    )
                };
                let _ = writeln!(
                    html,
                    "<div class=\"kpi\"><div class=\"label\">{title}</div><div class=\"val\">{val_str} <span class=\"muted\" style=\"font-size:12px\">tok/s</span>{d}</div><div class=\"sub\">{sub_str}</div></div>"
                );
            }
        }
        // Best prefill cell
        if let Some(pref) = r
            .cells
            .iter()
            .filter(|c| c.kind == CellKind::Prefill && c.prefill_tok_s.is_some())
            .max_by(|a, b| a.prompt_tokens_p50.unwrap_or(0.0).total_cmp(&b.prompt_tokens_p50.unwrap_or(0.0)))
        {
            let base_pref = find_cell(input.baseline, &pref.id);
            let d = delta_span(pref.prefill_tok_s, base_pref.and_then(|b| b.prefill_tok_s), true);
            let _ = writeln!(
                html,
                "<div class=\"kpi\"><div class=\"label\">Prefill ({})</div><div class=\"val\">{} <span class=\"muted\" style=\"font-size:12px\">tok/s</span>{d}</div><div class=\"sub\">TTFT p50 {}</div></div>",
                esc(&pref.id),
                pref.prefill_tok_s.map(fmt_rate).unwrap_or_else(|| "—".into()),
                fmt_opt_s(pref.ttft_s_p50)
            );
        }
        // Thinking summary KPI (shown only when thinking metrics were observed)
        let has_thinking = r.cells.iter().any(|c| c.ttfa_s_p50.is_some() || c.thinking_truncated > 0);
        if has_thinking {
            let c1 = find_cell(Some(r), "floor@c1")
                .filter(|c| c.ttfa_s_p50.is_some() || c.thinking_truncated > 0)
                .or_else(|| r.cells.iter().find(|c| c.ttfa_s_p50.is_some()));
            let ttfa_val = c1.and_then(|c| c.ttfa_s_p50).map_or_else(|| "—".into(), |s| format!("{s:.2}s"));
            let total_trunc: u32 =
                r.cells.iter().filter(|c| c.kind != CellKind::Prefill).map(|c| c.thinking_truncated).sum();
            let total_req: u32 = r.cells.iter().filter(|c| c.kind != CellKind::Prefill).map(|c| c.requests).sum();
            let trunc_pct = if total_req > 0 { 100.0 * total_trunc as f64 / total_req as f64 } else { 0.0 };
            let trunc_cls = if total_trunc > 0 { "warn-text" } else { "muted" };
            let _ = writeln!(
                html,
                "<div class=\"kpi\"><div class=\"label\">Thinking (TTFA p50)</div><div class=\"val\">{ttfa_val}</div><div class=\"sub\"><span class=\"{trunc_cls}\">mid-thought trunc {total_trunc}/{total_req} ({trunc_pct:.0}%)</span></div></div>"
            );
        }
    }
    if let Some(gate) = input.gate {
        let total = gate.findings.len();
        let (cls, st) = status_badge(gate.status);
        let _ = writeln!(
            html,
            "<div class=\"kpi\"><div class=\"label\">Gate ({})</div><div class=\"val\"><span class=\"badge {cls}\">{st}</span> {}/{total}</div><div class=\"sub\">{} fail · {} warn · {} skip</div></div>",
            if gate.strict { "strict" } else { "non-strict" },
            gate.counts.pass,
            gate.counts.fail,
            gate.counts.warn,
            gate.counts.skip
        );
    }
    if let Some(sc) =
        input.score.filter(|v| v.get("schema").and_then(|s| s.as_str()) == Some("sonde-llm/workload-score/v1"))
    {
        let decision = sc.get("decision").and_then(|v| v.as_str()).unwrap_or("unknown");
        let saved = sc.pointer("/score/covered_saved_s_per_request_hour").and_then(|v| v.as_f64());
        let lo = sc.pointer("/score/lower_bound").and_then(|v| v.as_f64());
        let hi = sc.pointer("/score/upper_bound").and_then(|v| v.as_f64());
        let prof = sc.pointer("/profile/name").and_then(|v| v.as_str()).unwrap_or("workload");
        let dcls = match decision {
            "decided" => "pass",
            "blocked" | "not_met" => "fail",
            _ => "warn",
        };
        let val_str = saved.map_or_else(|| "—".into(), |s| format!("{s:+.1} s/req-h"));
        let ci_str = match (lo, hi) {
            (Some(a), Some(b)) => format!("[{a:+.1}, {b:+.1}] · {}", esc(prof)),
            _ => esc(prof),
        };
        let _ = writeln!(
            html,
            "<div class=\"kpi\"><div class=\"label\">Workload Score <span class=\"badge {dcls}\">{}</span></div><div class=\"val\">{val_str}</div><div class=\"sub\">{ci_str}</div></div>",
            esc(decision)
        );
    }
    html.push_str("</section>\n");

    // Screen-first comparison table (when present, especially on exit-3 abort)
    if let Some(scr) = input.screen {
        let _ =
            writeln!(html, "<h2>Screen-First Check ({} · min delta {:+.1}%)</h2>", esc(&scr.status), scr.min_delta_pct);
        if !scr.reasons.is_empty() {
            let _ = writeln!(html, "<div class=\"banner fail\">{}</div>", esc(&scr.reasons.join("; ")));
        }
        html.push_str("<table><thead><tr><th>Cell</th><th class=\"num\">Base agg</th><th class=\"num\">Cand agg</th><th class=\"num\">Delta</th><th class=\"num\">Base p50</th><th class=\"num\">Cand p50</th><th class=\"num\">Delta</th><th class=\"num\">Err</th><th>Status</th></tr></thead><tbody>\n");
        for c in &scr.cells {
            let (cls, lbl) = if c.passed { ("pass", "PASS") } else { ("fail", "FAIL") };
            let reason =
                c.reason.as_deref().map(|r| format!(" <span class=\"muted\">({})</span>", esc(r))).unwrap_or_default();
            let _ = writeln!(
                html,
                "<tr><td class=\"mono\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td><span class=\"badge {cls}\">{lbl}</span>{reason}</td></tr>",
                esc(&c.id),
                fmt_opt_f1(c.baseline_decode_agg_tok_s),
                fmt_opt_f1(c.candidate_decode_agg_tok_s),
                c.decode_agg_delta_pct.map_or_else(|| "—".into(), |v| format!("{v:+.1}%")),
                fmt_opt_f1(c.baseline_decode_p50_tok_s),
                fmt_opt_f1(c.candidate_decode_p50_tok_s),
                c.decode_p50_delta_pct.map_or_else(|| "—".into(), |v| format!("{v:+.1}%")),
                c.errors
            );
        }
        html.push_str("</tbody></table>\n");
    }

    // Embedded SVG charts from sonde-llm's own dark chart renderer
    if let Some(r) = input.receipt {
        let stamp = Stamp { build: input.tool_build.into(), receipt_sha256: "inline".into() };
        let svgs: Vec<(String, String)> = charts::all(r, ThemeChoice::Dark, &stamp)
            .into_iter()
            .filter(|(name, _)| matches!(name.as_str(), "decode.svg" | "prefill.svg" | "ttft.svg"))
            .collect();
        let strip_svg = render_decode_strip_svg(&r.cells);
        if !svgs.is_empty() || strip_svg.is_some() {
            html.push_str("<h2>Charts</h2><section class=\"charts\">\n");
            for (_, svg) in svgs {
                let _ = writeln!(html, "<div class=\"chart-card\">{svg}</div>");
            }
            if let Some(strip) = strip_svg {
                let _ = writeln!(html, "<div class=\"chart-card\">{strip}</div>");
            }
            html.push_str("</section>\n");
        }

        // Benchmark cells table
        if !r.cells.is_empty() {
            let show_thinking = r
                .cells
                .iter()
                .any(|c| c.ttfa_s_p50.is_some() || c.thinking_truncated > 0 || c.thinking_decode_tok_s_p50.is_some());
            let mut any_thin = false;
            html.push_str("<h2>Benchmark Cells</h2>\n<table><thead><tr><th>Cell</th><th class=\"num\">Req</th><th class=\"num\">Err</th><th class=\"num\">Early</th><th class=\"num\">Decode p50</th><th class=\"num\">Decode p10</th><th class=\"num\">Decode agg</th><th class=\"num\">Burst</th><th class=\"num\">Prefill</th><th class=\"num\">TTFT p50</th><th class=\"num\">TTFT p99</th>");
            if show_thinking {
                html.push_str("<th class=\"num\">Think tok/s</th><th class=\"num\">TTFA p50</th><th class=\"num\">Mid-thought trunc</th>");
            }
            html.push_str("<th class=\"num\">Req time p50</th><th class=\"num\">Step p50 (ms)</th><th class=\"num\">Tok/step</th></tr></thead><tbody>\n");
            for c in &r.cells {
                let base_c = find_cell(input.baseline, &c.id);
                let d_p50 = delta_span(c.decode_tok_s_p50, base_c.and_then(|b| b.decode_tok_s_p50), true);
                let d_p10 = delta_span(c.decode_tok_s_p10, base_c.and_then(|b| b.decode_tok_s_p10), true);
                let d_agg = delta_span(c.decode_aggregate_tok_s, base_c.and_then(|b| b.decode_aggregate_tok_s), true);
                let d_pref = delta_span(c.prefill_tok_s, base_c.and_then(|b| b.prefill_tok_s), true);
                let rt = c.request_time_s_p50();
                let d_rt = delta_span(rt, base_c.and_then(Cell::request_time_s_p50), false);
                let d_step = delta_span(c.step_ms_p50, base_c.and_then(|b| b.step_ms_p50), false);
                let d_tps = delta_span(c.tokens_per_step, base_c.and_then(|b| b.tokens_per_step), true);
                let tps_str = c.tokens_per_step.map_or_else(|| "—".into(), |v| format!("{v:.2}"));
                let ttft99_badge = if c.ttft_s_p99.is_some() && thin_percentile(c.requests, 0.99) {
                    any_thin = true;
                    thin_dagger(c.requests, 0.99)
                } else {
                    String::new()
                };
                let thinking_cols = if show_thinking {
                    let think_rate = fmt_opt_f1(c.thinking_decode_tok_s_p50);
                    let ttfa_cell = match c.ttfa_s_p50 {
                        Some(v) => format!("{v:.2}s <span class=\"muted\">({}/{})</span>", c.ttfa_samples, c.requests),
                        None => "—".into(),
                    };
                    let trunc_cell = if c.thinking_truncated > 0 {
                        format!("<span class=\"warn-text\">{}/{}</span>", c.thinking_truncated, c.requests)
                    } else {
                        "0".into()
                    };
                    format!(
                        "<td class=\"num\">{think_rate}</td><td class=\"num\">{ttfa_cell}</td><td class=\"num\">{trunc_cell}</td>"
                    )
                } else {
                    String::new()
                };
                let _ = writeln!(
                    html,
                    "<tr><td class=\"mono\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}{d_p50}</td><td class=\"num\">{}{d_p10}</td><td class=\"num\">{}{d_agg}</td><td class=\"num\">{}</td><td class=\"num\">{}{d_pref}</td><td class=\"num\">{}</td><td class=\"num\">{}{ttft99_badge}</td>{thinking_cols}<td class=\"num\">{}{d_rt}</td><td class=\"num\">{}{d_step}</td><td class=\"num\">{tps_str}{d_tps}</td></tr>",
                    esc(&c.id),
                    c.requests,
                    c.errors,
                    c.early_stops,
                    fmt_opt_f1(c.decode_tok_s_p50),
                    fmt_opt_f1(c.decode_tok_s_p10),
                    fmt_opt_f1(c.decode_aggregate_tok_s),
                    fmt_opt_f1(c.burst_tok_s),
                    fmt_opt_f1(c.prefill_tok_s),
                    fmt_opt_s(c.ttft_s_p50),
                    fmt_opt_s(c.ttft_s_p99),
                    fmt_opt_s(rt),
                    fmt_opt_f1(c.step_ms_p50),
                );
            }
            html.push_str("</tbody></table>\n");
            if any_thin {
                html.push_str("<p class=\"footnote\"><span class=\"thin\">†</span> Statistically thin tail sample (<code>n · tail &lt; 5</code>, e.g. <code>n &lt; 500</code> for p99): read as roughly the worst observed, not a true percentile.</p>\n");
            }
        }
    }

    // Boot audit + Hardware / KL notes side-by-side
    let has_notes =
        input.receipt.is_some_and(|r| !r.hardware.notes.is_empty() || !r.notes.is_empty() || !r.kl_reports.is_empty());
    if input.boot_audit.is_some() || has_notes {
        html.push_str("<div class=\"grid2\">\n");
        if let Some(ba) = input.boot_audit {
            let (cls, st) = status_badge(ba.status);
            let _ = writeln!(
                html,
                "<div class=\"card\"><h3>Boot Audit <span class=\"badge {cls}\">{st}</span></h3><ul class=\"kv-list\">"
            );
            let _ = writeln!(
                html,
                "<li><span class=\"muted\">Engine</span><span class=\"mono\">{} {}</span></li>",
                esc(&ba.engine),
                esc(ba.version.as_deref().unwrap_or(""))
            );
            if let Some(t) = ba.kv.tokens {
                let _ = writeln!(
                    html,
                    "<li><span class=\"muted\">KV pool</span><span class=\"mono\">{} tok ({:.2} GiB)</span></li>",
                    fmt_u64_commas(t),
                    ba.kv.memory_gib.unwrap_or(0.0)
                );
            }
            let _ = writeln!(
                html,
                "<li><span class=\"muted\">Compile cache</span><span class=\"mono\">{} (compiled {}, loaded {})</span></li>",
                esc(&ba.compile.cache),
                ba.compile.graphs_compiled,
                ba.compile.graphs_loaded
            );
            for (phase, val) in ba.phases.rows() {
                if let Some(s) = val {
                    let _ = writeln!(
                        html,
                        "<li><span class=\"muted\">{phase}</span><span class=\"mono\">{s:.2}s</span></li>"
                    );
                }
            }
            for f in &ba.flags {
                let fcls = if f.severity == "warn" { "warn" } else { "skip" };
                let _ = writeln!(
                    html,
                    "<li><span><span class=\"badge {fcls}\">{}</span> <span class=\"mono\">{}</span></span><span>{}</span></li>",
                    esc(&f.severity),
                    esc(&f.id),
                    esc(&f.detail)
                );
            }
            html.push_str("</ul></div>\n");
        }
        if let Some(r) = input.receipt
            && has_notes
        {
            html.push_str("<div class=\"card\"><h3>Hardware, KL &amp; Notes</h3><ul class=\"kv-list\">");
            for k in &r.kl_reports {
                let _ = writeln!(
                    html,
                    "<li><span><strong>KL ({})</strong></span><span class=\"mono\">mean {:.5} nats · top1 {:.1}%</span></li>",
                    esc(&k.name),
                    k.summary.mean_kl,
                    k.summary.top1_agreement * 100.0
                );
            }
            for h in &r.hardware.notes {
                let _ = writeln!(html, "<li><span>{}</span></li>", esc(h));
            }
            for n in &r.notes {
                let _ = writeln!(html, "<li class=\"muted\"><span>note: {}</span></li>", esc(n));
            }
            html.push_str("</ul></div>\n");
        }
        html.push_str("</div>\n");
    }

    // Gate checklist: show non-PASS rows immediately, fold PASS rows in <details> (open if few)
    if let Some(gate) = input.gate {
        let non_pass: Vec<_> = gate.findings.iter().filter(|f| f.status != Status::Pass).collect();
        let pass: Vec<_> = gate.findings.iter().filter(|f| f.status == Status::Pass).collect();
        let _ = writeln!(html, "<h2>Gate Checklist ({}/{} PASS)</h2>", gate.counts.pass, gate.findings.len());
        if !non_pass.is_empty() {
            render_findings_table(&mut html, &non_pass);
        }
        if !pass.is_empty() {
            let open = if non_pass.is_empty() && pass.len() <= 20 { " open" } else { "" };
            let _ = writeln!(html, "<details{open}><summary>Show {} passing gate checks</summary>", pass.len());
            render_findings_table(&mut html, &pass);
            html.push_str("</details>\n");
        }
    }

    html.push_str("</div>\n</body>\n</html>\n");
    html
}

fn render_findings_table(html: &mut String, rows: &[&crate::schema::Finding]) {
    html.push_str("<table><thead><tr><th>Need</th><th>Layer</th><th>Check</th><th>Status</th><th>Detail</th></tr></thead><tbody>\n");
    for f in rows {
        let (cls, lbl) = status_badge(f.status);
        let fix_html =
            if f.fix.is_empty() { String::new() } else { format!("<div class=\"fix\">fix: {}</div>", esc(&f.fix)) };
        let _ = writeln!(
            html,
            "<tr><td class=\"mono\">{}</td><td class=\"mono muted\">{}</td><td class=\"mono\">{}</td><td><span class=\"badge {cls}\">{lbl}</span></td><td>{}{fix_html}</td></tr>",
            esc(&f.need),
            esc(&f.layer),
            esc(&f.id),
            esc(&f.detail),
        );
    }
    html.push_str("</tbody></table>\n");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::Findings;

    #[test]
    fn renders_early_abort_without_receipt() {
        let mut f = Findings::new("live");
        f.add("chat-hello", "N01", Status::Pass, "ok");
        f.add("tool-call", "N05", Status::Fail, "missing tool_calls").fix("enable --tool-call-parser");
        let gate = GateReport::new("gate", f.items, 12.3, true, Some("demo-model".into()));
        let html = render(&Input {
            gate: Some(&gate),
            stopped_at: Some("live checks"),
            elapsed_s: Some(12.3),
            tool_build: "test-build",
            ..Default::default()
        });
        assert!(html.contains("STOPPED (LIVE CHECKS)"));
        assert!(html.contains("tool-call"));
        assert!(html.contains("enable --tool-call-parser"));
        assert!(html.contains("Show 1 passing gate checks"));
    }

    #[test]
    fn file_url_escapes_spaces() {
        let url = file_url(Path::new("/tmp/my report/report.html"));
        assert_eq!(url, "file:///tmp/my%20report/report.html");
    }

    #[test]
    fn renders_thin_dagger_thinking_columns_and_strip_dots() {
        use crate::bench::receipt::{Hardware, RECEIPT_SCHEMA, Recipe};
        let cell = Cell {
            id: "floor@c4".into(),
            kind: CellKind::Floor,
            concurrency: 4,
            requests: 20,
            errors: 0,
            wall_s: 12.0,
            max_tokens: Some(512),
            gen_tokens_p50: Some(512.0),
            early_stops: 0,
            prompt_tokens_p50: Some(256.0),
            target_tokens: None,
            long_prompt_tokens: None,
            long_decode_tok_s_p50: None,
            cached_tokens_p50: None,
            decode_tok_s_p50: Some(102.0),
            decode_tok_s_p10: Some(96.0),
            thinking_decode_tok_s_p50: None,
            thinking_decode_tok_s_p10: None,
            decode_aggregate_tok_s: Some(408.0),
            burst_tok_s: Some(390.0),
            ttft_s_p50: Some(0.12),
            ttft_s_p99: Some(0.35),
            ttfa_s_p50: Some(1.85),
            ttfa_samples: 18,
            thinking_truncated: 2,
            decode_tok_s_samples: vec![96.2, 100.4, 102.0, 104.5, 106.1],
            step_ms_p50: Some(24.5),
            tokens_per_step: Some(2.5),
            prefill_tok_s: None,
            pressure: None,
        };
        let receipt = Receipt {
            schema: RECEIPT_SCHEMA.into(),
            tool: "sonde-llm test".into(),
            tool_build: Some("test".into()),
            created_utc: "2026-12-14T12:00:00Z".into(),
            recipe: Recipe { name: "demo".into(), model: "demo-think".into(), ..Default::default() },
            hardware: Hardware::default(),
            mode: "qualify".into(),
            gates: Vec::new(),
            cells: vec![cell],
            determinism: None,
            notes: Vec::new(),
            sweep: None,
            measure: None,
            kl: None,
            kl_reports: Vec::new(),
            kv_pool_tokens: None,
            vision: None,
            workload: None,
            prompt_set: None,
            workloads: Vec::new(),
            speculative: None,
        };
        let html = render(&Input { receipt: Some(&receipt), tool_build: "test", ..Default::default() });
        assert!(html.contains("†"), "p99 on n=20 must carry thin-tail dagger");
        assert!(html.contains("Statistically thin tail sample"));
        assert!(html.contains("Thinking (TTFA p50)"));
        assert!(html.contains("1.85s"));
        assert!(html.contains("18/20"));
        assert!(html.contains("2/20"));
        assert!(html.contains("Per-Request Decode Spread"));
        assert!(html.contains("<circle cx="));
        assert!(!thin_percentile(500, 0.99));
        assert!(thin_percentile(499, 0.99));
        let score = serde_json::json!({
            "schema": "sonde-llm/workload-score/v1",
            "decision": "decided",
            "profile": { "name": "coding" },
            "score": { "covered_saved_s_per_request_hour": 12.3, "lower_bound": 4.0, "upper_bound": 20.0 }
        });
        let with_score =
            render(&Input { receipt: Some(&receipt), score: Some(&score), tool_build: "test", ..Default::default() });
        assert_eq!(with_score.matches("Workload Score").count(), 1, "Workload Score KPI must render once");
    }
}
