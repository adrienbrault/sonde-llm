//! Standalone dark-mode 1600×900 PNG fidelity card for a `sonde-llm kl` comparison.
//!
//! Renders Mean KL, Top-1 / Top-5 agreement, High-Confidence Flips (`p >= 0.90`), Perplexity / ΔPPL, and per-domain
//! breakdown directly from a [`crate::kl::Comparison`] using the embedded font and `resvg` (no browser, deterministic
//! bytes).

use svg::Document;
use svg::node::element::path::Data;
use svg::node::element::{Circle, Group, Line, Path, Rectangle};

use super::{DARK, FONT_FAMILY, Set, Theme, ellipsize, fit_size, fmt_num, px, text, text_width};
use crate::bench::receipt::Credit;
use crate::kl::{Comparison, HIGH_CONF_THRESHOLD};
use crate::schema::{Status, TOOL_NAME, TOOL_VERSION};

pub const WIDTH: u32 = 1600;
pub const HEIGHT: u32 = 900;

const LEFT: f64 = 96.0;
const RIGHT: f64 = 1504.0;
const GOOD: &str = "#0aac23";
const WARNING: &str = "#fbb315";
const CRITICAL: &str = "#dc3c3d";
const ACCENT: &str = "#3d9bff";
const BAR_WARN: &str = "#ff9f43";

/// Render `cmp` as deterministic 1600×900 dark-mode PNG bytes.
pub fn png(cmp: &Comparison) -> anyhow::Result<Vec<u8>> {
    png_with_credits(cmp, &[])
}

/// Render `cmp` as deterministic 1600×900 dark-mode PNG bytes, showing `credits` in the footer when non-empty.
pub fn png_with_credits(cmp: &Comparison, credits: &[Credit]) -> anyhow::Result<Vec<u8>> {
    super::card::rasterize(&svg_with_credits(cmp, credits))
}

/// Render `cmp` as a 1600×900 dark-mode SVG document.
pub fn svg(cmp: &Comparison) -> String {
    svg_with_credits(cmp, &[])
}

/// Render `cmp` as a 1600×900 dark-mode SVG document, showing `credits` in the footer when non-empty.
pub fn svg_with_credits(cmp: &Comparison, credits: &[Credit]) -> String {
    let t: &Theme = &DARK;
    let (w, h) = (f64::from(WIDTH), f64::from(HEIGHT));
    let mut doc = Document::new()
        .set("width", WIDTH)
        .set("height", HEIGHT)
        .set("viewBox", (0, 0, WIDTH, HEIGHT))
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

    let judged = cmp.thresholds.is_judged();
    let (badge_status, badge_label) = if !cmp.breaches.is_empty() {
        (Status::Fail, "KL FAIL".to_string())
    } else if cmp.status == Status::Warn {
        (Status::Warn, "KL WARN".to_string())
    } else if judged {
        (Status::Pass, "KL PASS".to_string())
    } else {
        (Status::Skip, "KL MEASURED".to_string())
    };
    let (badge, badge_left) = status_badge(badge_status, badge_label, RIGHT, 112.0, t);
    doc = doc.add(badge);

    let side = |m: &str, l: &Option<String>| match l {
        Some(l) if !l.is_empty() => format!("{l} ({m})"),
        _ => m.to_string(),
    };
    let title = format!(
        "{}  vs  {}",
        side(&cmp.candidate_model, &cmp.candidate_label),
        side(&cmp.reference_model, &cmp.reference_label)
    );
    let title_w = badge_left - 32.0 - LEFT;
    let title_size = fit_size(&title, 44.0, 26.0, title_w);
    doc = doc.add(text(LEFT, 124.0, title_size, t.ink, ellipsize(&title, title_size, title_w)));

    let corpus_tag = if crate::session::is_raw(cmp.text_tier) {
        "raw-tier corpus".to_string()
    } else {
        let short = cmp.corpus_sha256.strip_prefix("sha256:").unwrap_or(&cmp.corpus_sha256);
        format!("corpus {}", &short[..short.len().min(8)])
    };
    let tail_info = match (cmp.mean_retained_mass, cmp.mean_tv_tail_bound) {
        (Some(rm), Some(tb)) => format!(" · retained {:.1}% (tail ≤{:.2}%)", rm * 100.0, tb * 100.0),
        _ => String::new(),
    };
    let subtitle = format!(
        "{} positions · top-{} ({}) · {corpus_tag}{tail_info}",
        fmt_num(cmp.positions as f64, 0),
        cmp.top_logprobs,
        cmp.matched_by
    );
    doc = doc
        .add(text(LEFT, 166.0, 22.0, t.ink2, ellipsize(&subtitle, 22.0, RIGHT - LEFT)))
        .add(rule(LEFT, 194.0, RIGHT, 194.0, t.grid));

    // Four headline KPI tiles: Forward KL, TV (mean + CVaR 10%/1%), High-conf & Margin flips, Perplexity (ΔPPL).
    let tv_tile = match cmp.mean_tv {
        Some(tv) => {
            let val = match cmp.mean_tv_upper {
                Some(hi) if (hi - tv) >= 0.0005 => format!("{:.2}–{:.2}%", tv * 100.0, hi * 100.0),
                _ => format!("{:.2}%", tv * 100.0),
            };
            let cvar_sub = match (cmp.cvar10_tv, cmp.cvar1_tv) {
                (Some(c10), Some(c1)) => format!("CVaR10 {:.1}% · CVaR1 {:.1}%", c10 * 100.0, c1 * 100.0),
                _ => format!("top-1 {:.2}% · top-5 {:.2}%", cmp.top1_agreement * 100.0, cmp.top5_agreement * 100.0),
            };
            ("Total Variation (TV)".into(), val, cvar_sub)
        }
        None => (
            "Top-1 / Top-5 match".into(),
            format!("{:.2}%", cmp.top1_agreement * 100.0),
            format!("top-5 {:.2}%", cmp.top5_agreement * 100.0),
        ),
    };
    let flips_tile = match (cmp.margin_conf_positions, cmp.margin_conf_flips) {
        (Some(mp), Some(mf)) if mp > 0 => {
            let rate = cmp.margin_conf_flip_rate.unwrap_or(mf as f64 / mp as f64) * 100.0;
            let sub = match (cmp.confidence_preserved_items, cmp.confidence_assessed_items) {
                (Some(pres), Some(assessed)) if assessed > 0 => format!("{mf}/{mp} · conf-pres {pres}/{assessed}"),
                _ => format!(
                    "{mf} / {} (p≥{:.2}: {})",
                    fmt_num(mp as f64, 0),
                    HIGH_CONF_THRESHOLD,
                    cmp.high_conf_flips.unwrap_or(0)
                ),
            };
            ("High-conf flips (≥1 nat)".into(), format!("{rate:.3}%"), sub)
        }
        _ => match (cmp.high_conf_positions, cmp.high_conf_flips) {
            (Some(p), Some(f)) if p > 0 => {
                let rate = cmp.high_conf_flip_rate.unwrap_or(f as f64 / p as f64) * 100.0;
                (
                    format!("High-conf flips (p ≥ {:.2})", HIGH_CONF_THRESHOLD),
                    format!("{rate:.3}%"),
                    format!("{f} / {} positions", fmt_num(p as f64, 0)),
                )
            }
            _ => ("High-conf flips".into(), "—".into(), "no confident positions".into()),
        },
    };
    let ppl_tile = match (cmp.candidate_ppl, cmp.reference_ppl, cmp.delta_ppl_pct) {
        (Some(cp), Some(rp), Some(dp)) => (
            "Perplexity (ΔPPL)".into(),
            format!("{dp:+.2}%"),
            format!("{cp:.3} vs {rp:.3} · top-1 {:.2}%", cmp.top1_agreement * 100.0),
        ),
        _ => match cmp.mean_abs_delta_logprob {
            Some(d) => ("Mean |Δ logprob|".into(), format!("{d:.4}"), format!("{} corpus tokens", cmp.delta_positions)),
            None => ("Perplexity".into(), "—".into(), "no token logprobs".into()),
        },
    };
    let tiles = [
        (
            "Mean forward KL".into(),
            format!("{:.5}", cmp.mean_kl),
            format!("nats · p95 {:.4} · max {:.3}", cmp.p95_kl, cmp.max_kl),
        ),
        tv_tile,
        flips_tile,
        ppl_tile,
    ];
    let tile_w = (RIGHT - LEFT) / tiles.len() as f64;
    for (i, (label, val, sub)) in tiles.iter().enumerate() {
        let x0 = LEFT + i as f64 * tile_w;
        let x = if i == 0 { x0 } else { x0 + 28.0 };
        let room = x0 + tile_w - 20.0 - x;
        if i > 0 {
            doc = doc.add(rule(x0, 218.0, x0, 356.0, t.grid));
        }
        let val_size = fit_size(val, 62.0, 36.0, room);
        doc = doc
            .add(text(x, 246.0, 20.0, t.ink2, ellipsize(label, 20.0, room)))
            .add(text(x, 316.0, val_size, t.ink, ellipsize(val, val_size, room)))
            .add(text(x, 350.0, 19.0, t.ink2, ellipsize(sub, 19.0, room)));
    }
    doc = doc.add(rule(LEFT, 384.0, RIGHT, 384.0, t.grid));

    // Per-domain breakdown table + KL bar chart (up to 8 rows).
    let y_head = 422.0;
    let col_dom = LEFT;
    let col_pos = LEFT + 240.0;
    let col_bar = LEFT + 360.0;
    let bar_w = 540.0;
    let col_kl = LEFT + 940.0;
    let col_top1 = LEFT + 1140.0;
    let col_flips = RIGHT;
    let use_margin_col = cmp.margin_conf_positions.is_some();
    let flips_header = if use_margin_col { "Flips (≥1 nat)" } else { "Flips (p≥0.9)" };
    doc = doc
        .add(text(col_dom, y_head, 19.0, t.ink2, "Domain"))
        .add(text(col_pos, y_head, 19.0, t.ink2, "Tokens").set("text-anchor", "end"))
        .add(text(col_bar, y_head, 19.0, t.ink2, "Forward KL (nats)"))
        .add(text(col_kl, y_head, 19.0, t.ink2, "Mean KL"))
        .add(text(col_top1, y_head, 19.0, t.ink2, "Top-1"))
        .add(text(col_flips, y_head, 19.0, t.ink2, flips_header).set("text-anchor", "end"));

    let mut cats = cmp.categories.clone();
    cats.sort_by(|a, b| a.mean_kl.total_cmp(&b.mean_kl).then_with(|| a.category.cmp(&b.category)));
    let max_kl = cats.iter().map(|c| c.mean_kl).fold(0.001_f64, f64::max);
    let max_rows = 8usize;
    let row_h = 40.0;
    for (idx, c) in cats.iter().take(max_rows).enumerate() {
        let y = 462.0 + idx as f64 * row_h;
        let fill_w = ((c.mean_kl / max_kl).clamp(0.0, 1.0) * bar_w).max(if c.mean_kl > 0.0 { 4.0 } else { 0.0 });
        let bar_color = if c.mean_kl >= 0.05 {
            CRITICAL
        } else if c.mean_kl >= 0.015 {
            BAR_WARN
        } else {
            ACCENT
        };
        let flips_pair = if use_margin_col {
            (c.margin_conf_positions, c.margin_conf_flips)
        } else {
            (c.high_conf_positions, c.high_conf_flips)
        };
        let flips_str = match flips_pair {
            (Some(p), Some(f)) if p > 0 => format!("{f} / {p}"),
            _ => "—".into(),
        };
        doc = doc
            .add(text(col_dom, y, 21.0, t.ink, ellipsize(&c.category, 21.0, 180.0)))
            .add(text(col_pos, y, 20.0, t.ink2, fmt_num(c.positions as f64, 0)).set("text-anchor", "end"))
            .add(
                Rectangle::new()
                    .set("x", col_bar)
                    .set("y", y - 16.0)
                    .set("width", bar_w)
                    .set("height", 16)
                    .set("rx", 4)
                    .set("fill", t.grid)
                    .set("fill-opacity", 0.55),
            )
            .add(
                Rectangle::new()
                    .set("x", col_bar)
                    .set("y", y - 16.0)
                    .set("width", px(fill_w))
                    .set("height", 16)
                    .set("rx", 4)
                    .set("fill", bar_color),
            )
            .add(text(col_kl, y, 20.0, t.ink, format!("{:.5}", c.mean_kl)))
            .add(text(col_top1, y, 20.0, t.ink, format!("{:.2}%", c.top1_agreement * 100.0)))
            .add(text(col_flips, y, 20.0, t.ink2, flips_str).set("text-anchor", "end"));
    }

    // Footer: honest caveats + provenance + optional credits.
    let caveat = cmp
        .breaches
        .first()
        .cloned()
        .or_else(|| cmp.notes.iter().find(|n| !n.contains("measured, not judged")).cloned())
        .unwrap_or_else(|| format!("Methods: {} vs {}", cmp.methods[0], cmp.methods[1]));
    let footer_y = if credits.is_empty() { 826.0 } else { 816.0 };
    doc = doc
        .add(rule(LEFT, 792.0, RIGHT, 792.0, t.grid))
        .add(text(LEFT, footer_y, 19.0, t.ink2, ellipsize(&caveat, 19.0, 1020.0)))
        .add(
            text(RIGHT, footer_y, 19.0, t.ink2, format!("{TOOL_NAME} {TOOL_VERSION} · teacher-forced KL"))
                .set("text-anchor", "end"),
        );
    if !credits.is_empty() {
        let credit_line =
            format!("Credits: {}", credits.iter().map(Credit::short_label).collect::<Vec<_>>().join(" · "));
        doc = doc.add(text(LEFT, 846.0, 18.0, t.ink2, ellipsize(&credit_line, 18.0, RIGHT - LEFT)));
    }

    doc.to_string()
}

fn rule(x1: f64, y1: f64, x2: f64, y2: f64, stroke: &str) -> Line {
    Line::new().set("x1", x1).set("y1", y1).set("x2", x2).set("y2", y2).set("stroke", stroke).set("stroke-width", 2)
}

fn status_badge(status: Status, label: String, right: f64, cy: f64, t: &Theme) -> (Group, f64) {
    let (colour, mark) = match status {
        Status::Pass => (GOOD, "#ffffff"),
        Status::Warn => (WARNING, "#0b0b0b"),
        Status::Fail => (CRITICAL, "#ffffff"),
        Status::Skip => (ACCENT, "#ffffff"),
    };
    let width = px(52.0 + text_width(&label, 22.0) + 24.0);
    let left = px(right - width);
    let (ix, iy) = (left + 26.0, cy);
    let glyph = match status {
        Status::Pass => Data::new().move_to((ix - 6.0, iy)).line_to((ix - 1.5, iy + 4.5)).line_to((ix + 6.0, iy - 4.5)),
        Status::Warn => Data::new().move_to((ix, iy - 7.0)).line_to((ix, iy + 2.0)),
        Status::Fail => Data::new()
            .move_to((ix - 5.0, iy - 5.0))
            .line_to((ix + 5.0, iy + 5.0))
            .move_to((ix + 5.0, iy - 5.0))
            .line_to((ix - 5.0, iy + 5.0)),
        Status::Skip => Data::new().move_to((ix - 5.0, iy)).line_to((ix + 5.0, iy)),
    };
    let badge = Group::new()
        .add(
            Rectangle::new()
                .set("x", left)
                .set("y", cy - 24.0)
                .set("width", width)
                .set("height", 48)
                .set("rx", 24)
                .set("ry", 24)
                .set("fill", colour)
                .set("fill-opacity", 0.14),
        )
        .add(Circle::new().set("cx", ix).set("cy", iy).set("r", 14).set("fill", colour))
        .add(
            Path::new()
                .set("d", glyph)
                .set("fill", "none")
                .set("stroke", mark)
                .set("stroke-width", 3.0)
                .set("stroke-linecap", "round")
                .set("stroke-linejoin", "round"),
        )
        .add(text(left + 50.0, cy + 8.0, 22.0, t.ink, label));
    (badge, left)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kl::{Alt, Item, PROMPT_LOGPROBS, Position, Record, SCHEMA, Thresholds, compare};
    use crate::schema::ToolInfo;

    #[test]
    fn kl_card_renders_deterministic_dark_png_with_flips_and_ppl() {
        let mk_pos = |id: u64, lp: f64, top_id: u64, alt_id: u64, p1: f64| Position {
            id: Some(id),
            text: Some(format!("t{id}")),
            logprob: Some(lp),
            top: vec![
                Alt { id: Some(top_id), text: Some(format!("t{top_id}")), logprob: p1.ln() },
                Alt { id: Some(alt_id), text: Some(format!("t{alt_id}")), logprob: (1.0 - p1).ln() },
            ],
        };
        let mk_rec = |label: &str, items: Vec<Item>| Record {
            schema: SCHEMA.into(),
            tool: ToolInfo::default(),
            created_utc: "2026-12-27T00:00:00Z".into(),
            model: "demo-70b".into(),
            label: Some(label.into()),
            image_digest: None,
            method: PROMPT_LOGPROBS.into(),
            corpus_sha256: "sha256:abcdef0123456789".into(),
            top_logprobs: 20,
            items,
            producer: None,
            text_tier: None,
            unknown_fields: Vec::new(),
        };
        let r = mk_rec(
            "BF16",
            vec![
                Item { id: "c1".into(), category: "code".into(), positions: vec![mk_pos(1, -0.4, 1, 2, 0.95)] },
                Item { id: "a1".into(), category: "agentic".into(), positions: vec![mk_pos(2, -0.5, 2, 3, 0.96)] },
            ],
        );
        let c = mk_rec(
            "FITQ2-3.25bpw",
            vec![
                Item { id: "c1".into(), category: "code".into(), positions: vec![mk_pos(1, -0.42, 1, 2, 0.94)] },
                Item { id: "a1".into(), category: "agentic".into(), positions: vec![mk_pos(2, -0.55, 3, 2, 0.55)] },
            ],
        );
        let cmp = compare(&r, &c, Thresholds::default()).unwrap();
        let src = svg(&cmp);
        assert!(src.contains("FITQ2-3.25bpw") && src.contains("BF16"), "{src}");
        assert!(src.contains("Total Variation (TV)") && src.contains("CVaR10") && src.contains("CVaR1"), "{src}");
        assert!(
            src.contains("High-conf flips") && src.contains("conf-pres 1/2") && src.contains("Perplexity"),
            "{src}"
        );
        assert!(src.contains("agentic") && src.contains("code"), "{src}");
        let bytes1 = png(&cmp).unwrap();
        let bytes2 = png(&cmp).unwrap();
        assert!(bytes1.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_eq!(bytes1, bytes2, "kl card PNG must be deterministic");

        let credit = Credit::parse_cli("Morrowmake (https://example.invalid/fitq): FITQ2 quant").unwrap();
        let credited_svg = svg_with_credits(&cmp, &[credit]);
        assert!(credited_svg.contains("Credits: Morrowmake (FITQ2 quant)"), "{credited_svg}");
    }
}
