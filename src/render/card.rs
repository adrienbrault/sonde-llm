//! The recipe header card: a 1600×900 PNG rasterised from SVG by resvg with the embedded font, so it renders the
//! same bytes with no browser and no system fonts.

use anyhow::Context;
use resvg::{tiny_skia, usvg};
use sha2::{Digest, Sha256};
use svg::Document;
use svg::node::element::path::Data;
use svg::node::element::{Circle, Group, Line, Path, Rectangle};

use super::{
    DARK, FONT, FONT_FAMILY, Headline, LIGHT, Set, Theme, ThemeChoice, ellipsize, fit_size, fmt_num, hardware_line,
    measured_on, px, streams, text, text_width,
};
use crate::bench::receipt::Receipt;
use crate::release::waiver::{self, Waiver};
use crate::schema::Status;

pub const WIDTH: u32 = 1600;
pub const HEIGHT: u32 = 900;

/// Content column inside the card.
const LEFT: f64 = 104.0;
const RIGHT: f64 = 1496.0;

/// Reserved status colours: never used for a series, always paired with an icon and a label.
const GOOD: &str = "#0aac23";
const WARNING: &str = "#fbb315";
const CRITICAL: &str = "#dc3c3d";

/// `recipe-card-<first 8 hex of sha256>.png`: content-addressed, so a README never shows a stale cached card.
pub fn file_name(png: &[u8]) -> String {
    format!("recipe-card-{}.png", &hex::encode(Sha256::digest(png))[..8])
}

/// The card as PNG bytes; deterministic for a given receipt.
pub fn png(r: &Receipt) -> anyhow::Result<Vec<u8>> {
    png_with(r, &[])
}

/// [`png`] with the waivers that apply to the receipt (see [`svg_with`]).
pub fn png_with(r: &Receipt, waivers: &[Waiver]) -> anyhow::Result<Vec<u8>> {
    png_with_theme(r, waivers, ThemeChoice::Light)
}

/// [`png_with`] rendered in `theme` ([`DARK`] or [`LIGHT`]).
pub fn png_with_theme(r: &Receipt, waivers: &[Waiver], theme: ThemeChoice) -> anyhow::Result<Vec<u8>> {
    rasterize(&svg_with_theme(r, waivers, theme))
}

pub(super) fn rasterize(source: &str) -> anyhow::Result<Vec<u8>> {
    let mut opt = usvg::Options { font_family: FONT_FAMILY.into(), ..usvg::Options::default() };
    opt.fontdb_mut().load_font_data(FONT.to_vec());
    let tree = usvg::Tree::from_str(source, &opt).context("parsing the card SVG")?;
    let mut pixmap = tiny_skia::Pixmap::new(tree.size().to_int_size().width(), tree.size().to_int_size().height())
        .context("allocating the card pixmap")?;
    resvg::render(&tree, tiny_skia::Transform::default(), &mut pixmap.as_mut());
    pixmap.encode_png().context("encoding the card PNG")
}

/// Headline values on the card: whole numbers from 1,000 up, one decimal below.
fn headline_value(x: f64) -> String {
    fmt_num(x, if x >= 1000.0 { 0 } else { 1 })
}

/// The card's SVG source: name, model and engine, up to four headline tiles, a badge that is green only for a
/// publishable receipt, hardware, why the receipt is not publishable (if so), measurement date and mode.
pub fn svg(r: &Receipt) -> String {
    svg_with(r, &[])
}

/// [`svg`] with the waivers that apply to the receipt: each waived row is shown FAIL with its reason, the badge reads
/// `Gates FAIL, waived` (never green) when only waived rows failed, and the reasons left are listed as before.
pub fn svg_with(r: &Receipt, waivers: &[Waiver]) -> String {
    svg_with_theme(r, waivers, ThemeChoice::Light)
}

/// [`svg_with`] rendered in `theme` ([`DARK`] or [`LIGHT`]).
pub fn svg_with_theme(r: &Receipt, waivers: &[Waiver], theme: ThemeChoice) -> String {
    let t = match theme {
        ThemeChoice::Dark => &DARK,
        ThemeChoice::Light => &LIGHT,
    };
    let (w, h) = (f64::from(WIDTH), f64::from(HEIGHT));
    let mut doc = Document::new()
        .set("width", WIDTH)
        .set("height", HEIGHT)
        .set("viewBox", (0, 0, WIDTH, HEIGHT))
        .set("font-family", FONT_FAMILY)
        .add(Rectangle::new().set("width", w).set("height", h).set("fill", t.page))
        .add(
            Rectangle::new()
                .set("x", 40)
                .set("y", 40)
                .set("width", w - 80.0)
                .set("height", h - 80.0)
                .set("rx", 20)
                .set("ry", 20)
                .set("fill", t.surface)
                .set("stroke", t.border)
                .set("stroke-opacity", t.border_opacity)
                .set("stroke-width", 2),
        );

    let headline = Headline::of(r);
    // Green means publishable: gates that pass beside any other reason to withhold read as a warning.
    let waived = waiver::checks(waivers);
    let why = r.unpublishable_waiving(&waived);
    let left = r.gates.iter().map(|g| g.status_waiving(&waived)).max();
    let (badge, badge_left) = match headline.gate {
        Some(Status::Fail) if left.is_some_and(|s| s < Status::Fail) => {
            gate_badge(Some(Status::Warn), "Gates FAIL, waived".into(), RIGHT, 120.0, t)
        }
        Some(Status::Pass) if !why.is_empty() => {
            gate_badge(Some(Status::Warn), "Not publishable".into(), RIGHT, 120.0, t)
        }
        gate => {
            gate_badge(gate, gate.map_or_else(|| "No gate report".into(), |s| format!("Gates {s}")), RIGHT, 120.0, t)
        }
    };
    doc = doc.add(badge);
    let name_w = badge_left - 40.0 - LEFT;
    let name_size = fit_size(&r.recipe.name, 60.0, 36.0, name_w);
    doc = doc.add(text(LEFT, 140.0, name_size, t.ink, ellipsize(&r.recipe.name, name_size, name_w)));
    let model = match &r.recipe.engine {
        Some(engine) => format!("{} · {engine}", r.recipe.model),
        None => r.recipe.model.clone(),
    };
    doc = doc.add(text(LEFT, 196.0, 30.0, t.ink2, ellipsize(&model, 30.0, RIGHT - LEFT)));
    doc = doc.add(rule(LEFT, 244.0, RIGHT, 244.0, t.grid));

    let mut tiles: Vec<(String, String, &str)> = Vec::new();
    if let Some(v) = headline.ceiling_decode_c1 {
        tiles.push((format!("Ceiling · {}", streams(1)), headline_value(v), "tok/s per stream"));
    }
    if let Some((n, v)) = headline.ceiling_decode_aggregate {
        tiles.push((format!("Ceiling · {}", streams(n)), headline_value(v), "tok/s decode aggregate"));
    }
    if let Some((n, v)) = headline.floor_decode_aggregate {
        tiles.push((format!("Floor · {}", streams(n)), headline_value(v), "tok/s decode aggregate"));
    }
    if let Some(v) = headline.cold_prefill {
        tiles.push(("Cold prefill".into(), headline_value(v), "tok/s input"));
    }
    // A preempted cell's tile still shows its number, but the card says which ones were capacity-bound.
    let mut bounded: Vec<String> = Vec::new();
    if headline.ceiling_decode_c1_bound {
        bounded.push(format!("ceiling at {}", streams(1)));
    }
    if headline.ceiling_decode_aggregate_bound
        && let Some((n, _)) = headline.ceiling_decode_aggregate
    {
        bounded.push(format!("ceiling at {}", streams(n)));
    }
    if headline.floor_decode_aggregate_bound
        && let Some((n, _)) = headline.floor_decode_aggregate
    {
        bounded.push(format!("floor at {}", streams(n)));
    }
    if headline.cold_prefill_bound {
        bounded.push("cold prefill".into());
    }
    if !bounded.is_empty() {
        let note = format!("Capacity-bound (measured preemptions): {}", bounded.join(", "));
        doc = doc.add(text(LEFT, 580.0, 22.0, t.ink2, ellipsize(&note, 22.0, RIGHT - LEFT)));
    }
    let tile_w = (RIGHT - LEFT) / tiles.len().max(1) as f64;
    for (i, (label, value, unit)) in tiles.iter().enumerate() {
        let x0 = LEFT + i as f64 * tile_w;
        let x = if i == 0 { x0 } else { x0 + 40.0 };
        let room = x0 + tile_w - 24.0 - x;
        if i > 0 {
            doc = doc.add(rule(x0, 284.0, x0, 496.0, t.grid));
        }
        let size = fit_size(value, 104.0, 56.0, room);
        let unit_size = fit_size(unit, 26.0, 20.0, room);
        doc = doc
            .add(text(x, 316.0, 26.0, t.ink2, ellipsize(label, 26.0, room)))
            .add(text(x, 426.0, size, t.ink, ellipsize(value, size, room)))
            .add(text(x, 476.0, unit_size, t.ink2, ellipsize(unit, unit_size, room)));
    }

    doc = doc.add(rule(LEFT, 548.0, RIGHT, 548.0, t.grid));
    let hardware = hardware_line(r);
    if !hardware.is_empty() {
        doc = doc.add(text(LEFT, 604.0, 22.0, t.ink2, "Hardware")).add(text(
            LEFT,
            650.0,
            30.0,
            t.ink,
            ellipsize(&hardware, 30.0, RIGHT - LEFT),
        ));
    }
    // The waived rows first, on one line; then why the badge is not green, over what is left of two lines (the last
    // cut with an ellipsis if reasons remain).
    let mut lines: Vec<String> = Vec::new();
    if !waivers.is_empty() {
        lines.push(waivers.iter().map(Waiver::label).collect::<Vec<_>>().join("; "));
    }
    if let Some((first, rest)) = why.split_first() {
        lines.push(format!("Not publishable: {first}"));
        for reason in rest {
            let last = lines.len() - 1;
            let joined = format!("{}; {reason}", lines[last]);
            if lines.len() == 2 || text_width(&joined, 24.0) <= RIGHT - LEFT {
                lines[last] = joined;
            } else {
                lines[last].push(';');
                lines.push(reason.clone());
            }
        }
    }
    for (i, line) in lines.iter().enumerate() {
        doc = doc.add(text(LEFT, 706.0 + 34.0 * i as f64, 24.0, t.ink, ellipsize(line, 24.0, RIGHT - LEFT)));
    }
    if !r.recipe.credits.is_empty() {
        let credit_line = format!(
            "Credits: {}",
            r.recipe.credits.iter().map(crate::bench::receipt::Credit::short_label).collect::<Vec<_>>().join(" · ")
        );
        doc = doc.add(text(LEFT, 768.0, 19.0, t.ink2, ellipsize(&credit_line, 19.0, RIGHT - LEFT)));
    }
    doc = doc.add(text(LEFT, 800.0, 26.0, t.ink2, format!("Measured {}", measured_on(r)))).add(
        text(RIGHT, 800.0, 26.0, t.ink2, ellipsize(&format!("{} · {} run", r.tool, r.mode), 26.0, 640.0))
            .set("text-anchor", "end"),
    );
    doc.to_string()
}

fn rule(x1: f64, y1: f64, x2: f64, y2: f64, stroke: &str) -> Line {
    Line::new().set("x1", x1).set("y1", y1).set("x2", x2).set("y2", y2).set("stroke", stroke).set("stroke-width", 2)
}

/// Status pill ending at `right`: icon plus label, never colour alone. Returns the group and its left edge.
fn gate_badge(status: Option<Status>, label: String, right: f64, cy: f64, t: &Theme) -> (Group, f64) {
    let (colour, mark) = match status {
        Some(Status::Pass) => (GOOD, "#ffffff"),
        Some(Status::Warn) => (WARNING, "#0b0b0b"),
        Some(Status::Fail) => (CRITICAL, "#ffffff"),
        Some(Status::Skip) | None => (t.ink2, "#ffffff"),
    };
    let width = px(56.0 + text_width(&label, 26.0) + 26.0);
    let left = px(right - width);
    let (ix, iy) = (left + 30.0, cy);
    let glyph = match status {
        Some(Status::Pass) => {
            Data::new().move_to((ix - 7.0, iy)).line_to((ix - 2.0, iy + 5.0)).line_to((ix + 7.0, iy - 5.0))
        }
        Some(Status::Warn) => Data::new().move_to((ix, iy - 8.0)).line_to((ix, iy + 2.0)),
        Some(Status::Fail) => Data::new()
            .move_to((ix - 6.0, iy - 6.0))
            .line_to((ix + 6.0, iy + 6.0))
            .move_to((ix + 6.0, iy - 6.0))
            .line_to((ix - 6.0, iy + 6.0)),
        Some(Status::Skip) | None => Data::new().move_to((ix - 6.0, iy)).line_to((ix + 6.0, iy)),
    };
    let mut badge = Group::new()
        .add(
            Rectangle::new()
                .set("x", left)
                .set("y", cy - 28.0)
                .set("width", width)
                .set("height", 56)
                .set("rx", 28)
                .set("ry", 28)
                .set("fill", colour)
                .set("fill-opacity", 0.12),
        )
        .add(Circle::new().set("cx", ix).set("cy", iy).set("r", 16).set("fill", colour))
        .add(
            Path::new()
                .set("d", glyph)
                .set("fill", "none")
                .set("stroke", mark)
                .set("stroke-width", 3.5)
                .set("stroke-linecap", "round")
                .set("stroke-linejoin", "round"),
        );
    if status == Some(Status::Warn) {
        badge = badge.add(Circle::new().set("cx", ix).set("cy", iy + 7.0).set("r", 2.2).set("fill", mark));
    }
    (badge.add(text(left + 56.0, cy + 9.0, 26.0, t.ink, label)), left)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Receipt {
        serde_json::from_str(include_str!("../../tests/fixtures/sample_receipt.json")).unwrap()
    }

    #[test]
    fn dark_theme_card_uses_dark_palette_and_rasterizes_to_png() {
        let r = sample();
        let dark_svg = svg_with_theme(&r, &[], ThemeChoice::Dark);
        let light_svg = svg_with_theme(&r, &[], ThemeChoice::Light);
        assert_eq!(light_svg, svg(&r));
        assert!(
            dark_svg.contains(&format!(r#"fill="{}""#, DARK.page)),
            "dark SVG missing page background {}",
            DARK.page
        );
        assert!(dark_svg.contains(&format!(r#"fill="{}""#, DARK.surface)), "dark SVG missing surface {}", DARK.surface);
        assert!(dark_svg.contains(DARK.ink), "dark SVG missing ink {}", DARK.ink);
        assert!(!dark_svg.contains(&format!(r#"fill="{}""#, LIGHT.surface)), "dark SVG leaked light surface");
        assert!(!dark_svg.contains(LIGHT.page), "dark SVG leaked light page");
        assert!(light_svg.contains(LIGHT.page) && light_svg.contains(LIGHT.surface));
        assert_ne!(dark_svg, light_svg);

        let dark_png = png_with_theme(&r, &[], ThemeChoice::Dark).unwrap();
        let light_png = png(&r).unwrap();
        assert!(dark_png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_ne!(dark_png, light_png);
        assert_ne!(file_name(&dark_png), file_name(&light_png));

        let mut credited = sample();
        credited.recipe.credits.push(crate::bench::receipt::Credit::parse_cli("Morrowmake: FITQ2 kernel").unwrap());
        let credited_svg = svg_with_theme(&credited, &[], ThemeChoice::Dark);
        assert!(credited_svg.contains("Credits: Morrowmake (FITQ2 kernel)"), "{credited_svg}");
    }
}
