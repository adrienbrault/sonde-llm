//! Native Hugging Face quantization charts (dark-mode opaque SVG + optional PNG) and model card (`README.md`)
//! generator from a `sonde-llm/quant-card/v1` JSON spec and optional `sonde-llm kl` JSON reports.
//!
//! Every artefact is a pure, deterministic function of the spec and referenced KL files.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, anyhow, bail};
use serde::{Deserialize, Serialize};
use svg::Document;
use svg::node::element::{Circle, Group, Line, Path as SvgPath, Rectangle, Title, path::Data};

use super::{DARK, Set, Theme, card, ellipsize, fmt_num, px, text, text_width};
use crate::bench::receipt::Credit;
use crate::kl::CategoryStats;

pub const SCHEMA: &str = "sonde-llm/quant-card/v1";

const PARETO_W: f64 = 860.0;
const PARETO_H: f64 = 520.0;
const CAT_W: f64 = 860.0;
const PAD: f64 = 24.0;
const FONTS: &str = "system-ui, -apple-system, 'Segoe UI', 'DejaVu Sans', sans-serif";

/// Extra dark-mode series colours beyond [`Theme::series`] when more than 3 checkpoints have categories.
const EXTRA_SERIES: [&str; 3] = ["#8cc4ff", "#a371f7", "#f778ba"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointStatus {
    Measured,
    Pending,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoryMetric {
    pub name: String,
    pub mean_kl: f64,
    #[serde(default)]
    pub top1_pct: f64,
    #[serde(default)]
    pub scored: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalMetric {
    pub name: String,
    pub score: f64,
    #[serde(default)]
    pub unit: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointSpec {
    pub label: String,
    pub format: String,
    pub gpu_gib: f64,
    #[serde(default)]
    pub host_gib: Option<f64>,
    #[serde(default)]
    pub disk_gib: Option<f64>,
    #[serde(default)]
    pub kv_pool_tokens: Option<u64>,
    #[serde(default)]
    pub kl_frozen_json: Option<PathBuf>,
    #[serde(default)]
    pub kl_sampled_json: Option<PathBuf>,
    #[serde(default)]
    pub mean_kl: Option<f64>,
    #[serde(default)]
    pub top1_pct: Option<f64>,
    #[serde(default)]
    pub categories: Option<Vec<CategoryMetric>>,
    #[serde(default)]
    pub evals: Option<Vec<EvalMetric>>,
    #[serde(default)]
    pub status: Option<CheckpointStatus>,
    /// Optional short qualifier shown beside the checkpoint in the README (e.g. `"Option A"` vs full checkpoint).
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantCardSpec {
    pub schema: String,
    pub model: String,
    pub parent: String,
    pub license: String,
    pub served_label: String,
    pub checkpoints: Vec<CheckpointSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub credits: Vec<Credit>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedCheckpoint {
    pub label: String,
    pub format: String,
    pub is_served: bool,
    pub gpu_gib: f64,
    pub host_gib: Option<f64>,
    pub disk_gib: Option<f64>,
    pub kv_pool_tokens: Option<u64>,
    pub status: CheckpointStatus,
    pub mean_kl: Option<f64>,
    pub top1_pct: Option<f64>,
    pub categories: Vec<CategoryMetric>,
    pub evals: Vec<EvalMetric>,
    pub note: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedQuantCard {
    pub model: String,
    pub parent: String,
    pub license: String,
    pub served_label: String,
    pub checkpoints: Vec<ResolvedCheckpoint>,
    pub credits: Vec<Credit>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GeneratedFiles {
    pub written: Vec<PathBuf>,
    pub has_categories: bool,
}

/// Load and resolve a quant-card spec JSON from disk, resolving any relative KL report paths against `spec_path`'s
/// parent directory.
pub fn load_spec(spec_path: &Path) -> anyhow::Result<ResolvedQuantCard> {
    let raw = std::fs::read_to_string(spec_path).with_context(|| format!("reading {}", spec_path.display()))?;
    let spec: QuantCardSpec =
        serde_json::from_str(&raw).with_context(|| format!("parsing {} as quant-card spec", spec_path.display()))?;
    let base_dir = spec_path.parent().unwrap_or_else(|| Path::new(""));
    resolve_spec(&spec, base_dir)
}

/// Validate `spec` and resolve any referenced `sonde-llm kl` JSON reports relative to `base_dir`.
pub fn resolve_spec(spec: &QuantCardSpec, base_dir: &Path) -> anyhow::Result<ResolvedQuantCard> {
    if spec.schema != SCHEMA {
        bail!("unsupported quant-card schema {:?} (expected {SCHEMA:?})", spec.schema);
    }
    if spec.model.trim().is_empty() {
        bail!("quant-card `model` must not be empty");
    }
    if spec.parent.trim().is_empty() {
        bail!("quant-card `parent` must not be empty");
    }
    if spec.license.trim().is_empty() {
        bail!("quant-card `license` must not be empty");
    }
    if spec.checkpoints.is_empty() {
        bail!("quant-card `checkpoints` must not be empty");
    }
    if !spec.checkpoints.iter().any(|c| c.label == spec.served_label) {
        bail!("served_label {:?} does not match any checkpoint label", spec.served_label);
    }

    let mut seen_labels = BTreeSet::new();
    let mut resolved = Vec::with_capacity(spec.checkpoints.len());

    for c in &spec.checkpoints {
        if c.label.trim().is_empty() {
            bail!("checkpoint `label` must not be empty");
        }
        if !seen_labels.insert(c.label.clone()) {
            bail!("duplicate checkpoint label {:?}", c.label);
        }
        if !c.gpu_gib.is_finite() || c.gpu_gib < 0.0 {
            bail!("checkpoint {:?} has invalid gpu_gib {}", c.label, c.gpu_gib);
        }
        if let Some(h) = c.host_gib
            && (!h.is_finite() || h < 0.0)
        {
            bail!("checkpoint {:?} has invalid host_gib {h}", c.label);
        }
        if let Some(d) = c.disk_gib
            && (!d.is_finite() || d < 0.0)
        {
            bail!("checkpoint {:?} has invalid disk_gib {d}", c.label);
        }

        let frozen = c
            .kl_frozen_json
            .as_ref()
            .map(|p| load_kl_report(&resolve_rel_path(base_dir, p)))
            .transpose()
            .with_context(|| format!("checkpoint {:?} kl_frozen_json", c.label))?;
        let sampled = c
            .kl_sampled_json
            .as_ref()
            .map(|p| load_kl_report(&resolve_rel_path(base_dir, p)))
            .transpose()
            .with_context(|| format!("checkpoint {:?} kl_sampled_json", c.label))?;

        let primary_kl = frozen.as_ref().or(sampled.as_ref());

        let (status, mean_kl, top1_pct, categories) = if c.status == Some(CheckpointStatus::Pending) {
            (CheckpointStatus::Pending, None, None, Vec::new())
        } else {
            let mean_kl = primary_kl.map(|k| k.mean_kl).or(c.mean_kl);
            let top1_pct = primary_kl.map(|k| k.top1_agreement * 100.0).or(c.top1_pct);
            let categories = if let Some(k) = primary_kl {
                if !k.categories.is_empty() {
                    map_kl_categories(&k.categories)
                } else {
                    c.categories.clone().unwrap_or_default()
                }
            } else {
                c.categories.clone().unwrap_or_default()
            };

            match mean_kl {
                Some(kl) => {
                    if !kl.is_finite() || kl < 0.0 {
                        bail!("checkpoint {:?} has invalid mean_kl {kl}", c.label);
                    }
                    (CheckpointStatus::Measured, Some(kl), top1_pct, categories)
                }
                None => {
                    if c.status == Some(CheckpointStatus::Measured) {
                        bail!(
                            "checkpoint {:?} has status \"measured\" but no KL data (provide mean_kl or kl_*_json)",
                            c.label
                        );
                    }
                    (CheckpointStatus::Pending, None, None, Vec::new())
                }
            }
        };

        resolved.push(ResolvedCheckpoint {
            label: c.label.clone(),
            format: c.format.clone(),
            is_served: c.label == spec.served_label,
            gpu_gib: c.gpu_gib,
            host_gib: c.host_gib,
            disk_gib: c.disk_gib,
            kv_pool_tokens: c.kv_pool_tokens,
            status,
            mean_kl,
            top1_pct,
            categories,
            evals: c.evals.clone().unwrap_or_default(),
            note: c.note.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string),
        });
    }

    Ok(ResolvedQuantCard {
        model: spec.model.clone(),
        parent: spec.parent.clone(),
        license: spec.license.clone(),
        served_label: spec.served_label.clone(),
        checkpoints: resolved,
        credits: spec.credits.clone(),
    })
}

fn resolve_rel_path(base_dir: &Path, path: &Path) -> PathBuf {
    if path.is_relative() && !base_dir.as_os_str().is_empty() {
        let candidate = base_dir.join(path);
        if candidate.exists() {
            return candidate;
        }
    }
    path.to_path_buf()
}

fn load_kl_report(path: &Path) -> anyhow::Result<crate::kl::Comparison> {
    crate::kl::io::read_comparison(path).map_err(|e| anyhow!("{e}"))
}

fn map_kl_categories(cats: &[CategoryStats]) -> Vec<CategoryMetric> {
    cats.iter()
        .map(|c| CategoryMetric {
            name: c.category.clone(),
            mean_kl: c.mean_kl,
            top1_pct: c.top1_agreement * 100.0,
            scored: c.positions as u64,
        })
        .collect()
}

pub const BLOCK_START: &str = "<!-- sonde-llm:quant-table:start -->";
pub const BLOCK_END: &str = "<!-- sonde-llm:quant-table:end -->";

/// Generate `pareto.svg`, optional `categories.svg`, optional PNGs (`--png`), and optional HF `README.md`.
///
/// When `readme_out` already exists:
/// - If it contains `<!-- sonde-llm:quant-table:start -->` and `<!-- sonde-llm:quant-table:end -->`, only that
///   managed block is updated in place (preserving all surrounding editorial documentation).
/// - Otherwise, refuses to overwrite an existing unmanaged README unless `force` is true.
pub fn generate(
    card_data: &ResolvedQuantCard,
    out_dir: &Path,
    readme_out: Option<&Path>,
    emit_png: bool,
    force: bool,
) -> anyhow::Result<GeneratedFiles> {
    std::fs::create_dir_all(out_dir).with_context(|| format!("creating {}", out_dir.display()))?;
    let mut written = Vec::new();

    let pareto_svg_str = pareto_svg(card_data);
    let pareto_svg_path = out_dir.join("pareto.svg");
    std::fs::write(&pareto_svg_path, pareto_svg_str.as_bytes())
        .with_context(|| format!("writing {}", pareto_svg_path.display()))?;
    written.push(pareto_svg_path);

    if emit_png {
        let png_bytes = card::rasterize(&pareto_svg_str).context("rasterizing pareto.svg")?;
        let pareto_png_path = out_dir.join("pareto.png");
        std::fs::write(&pareto_png_path, &png_bytes)
            .with_context(|| format!("writing {}", pareto_png_path.display()))?;
        written.push(pareto_png_path);
    }

    let cats_svg_opt = categories_svg(card_data);
    let has_categories = cats_svg_opt.is_some();
    if let Some(cats_svg_str) = cats_svg_opt {
        let cats_svg_path = out_dir.join("categories.svg");
        std::fs::write(&cats_svg_path, cats_svg_str.as_bytes())
            .with_context(|| format!("writing {}", cats_svg_path.display()))?;
        written.push(cats_svg_path);

        if emit_png {
            let png_bytes = card::rasterize(&cats_svg_str).context("rasterizing categories.svg")?;
            let cats_png_path = out_dir.join("categories.png");
            std::fs::write(&cats_png_path, &png_bytes)
                .with_context(|| format!("writing {}", cats_png_path.display()))?;
            written.push(cats_png_path);
        }
    }

    if let Some(readme_path) = readme_out {
        if let Some(parent) = readme_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
        let asset_prefix = relative_asset_prefix(readme_path, out_dir);
        let md = if readme_path.exists() {
            let existing =
                std::fs::read_to_string(readme_path).with_context(|| format!("reading {}", readme_path.display()))?;
            if let Some(patched) = patch_managed_block(&existing, card_data, &asset_prefix, has_categories) {
                patched
            } else if force {
                render_readme(card_data, &asset_prefix, has_categories)
            } else {
                bail!(
                    "{} already exists without `{BLOCK_START}` / `{BLOCK_END}` markers; \
                     refusing to overwrite existing documentation (add markers to patch in place, \
                     omit --readme-out for charts only, or pass --force to replace)",
                    readme_path.display()
                );
            }
        } else {
            render_readme(card_data, &asset_prefix, has_categories)
        };
        std::fs::write(readme_path, md.as_bytes()).with_context(|| format!("writing {}", readme_path.display()))?;
        written.push(readme_path.to_path_buf());
    }

    Ok(GeneratedFiles { written, has_categories })
}

fn relative_asset_prefix(readme_path: &Path, out_dir: &Path) -> String {
    let readme_dir = readme_path.parent().unwrap_or_else(|| Path::new(""));
    if readme_dir == out_dir || (readme_dir.as_os_str().is_empty() && out_dir == Path::new(".")) {
        return String::new();
    }
    if let Ok(rel) = out_dir.strip_prefix(readme_dir) {
        let s = rel.to_string_lossy().replace('\\', "/");
        let trimmed = s.trim_matches('/');
        if trimmed.is_empty() {
            return String::new();
        }
        return format!("{trimmed}/");
    }
    // Fall back to basename of out_dir when paths don't share a prefix (e.g. both relative from different roots).
    let s = out_dir.to_string_lossy().replace('\\', "/");
    let trimmed = s.trim_end_matches('/');
    if trimmed.is_empty() || trimmed == "." { String::new() } else { format!("{trimmed}/") }
}

/// Indices of measured checkpoints on the Pareto frontier (minimizing both `gpu_gib` and `mean_kl`), sorted by
/// `gpu_gib` ascending.
fn pareto_frontier_indices(measured: &[&ResolvedCheckpoint]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..measured.len()).collect();
    order.sort_by(|&a, &b| {
        measured[a]
            .gpu_gib
            .total_cmp(&measured[b].gpu_gib)
            .then_with(|| measured[a].mean_kl.unwrap_or(0.0).total_cmp(&measured[b].mean_kl.unwrap_or(0.0)))
    });

    let mut frontier = Vec::new();
    let mut best_kl = f64::INFINITY;
    for idx in order {
        let kl = measured[idx].mean_kl.unwrap_or(f64::INFINITY);
        let dominated = measured.iter().enumerate().any(|(j, other)| {
            if j == idx {
                return false;
            }
            let o_kl = other.mean_kl.unwrap_or(f64::INFINITY);
            other.gpu_gib <= measured[idx].gpu_gib && o_kl <= kl && (other.gpu_gib < measured[idx].gpu_gib || o_kl < kl)
        });
        if !dominated && kl <= best_kl + 1e-12 {
            best_kl = kl;
            frontier.push(idx);
        }
    }
    frontier
}

fn dark_frame(w: f64, h: f64, title: &str, subtitle: &str, footer: &str) -> Document {
    let t: &Theme = &DARK;
    Document::new()
        .set("width", w.round() as u32)
        .set("height", h.round() as u32)
        .set("viewBox", (0, 0, w, h))
        .set("font-family", FONTS)
        .set("role", "img")
        .add(Title::new(title))
        // Full-bleed opaque dark background so SVG and PNG never depend on host page background.
        .add(Rectangle::new().set("width", w).set("height", h).set("fill", t.page))
        .add(
            Rectangle::new()
                .set("x", 12.0)
                .set("y", 12.0)
                .set("width", w - 24.0)
                .set("height", h - 24.0)
                .set("rx", 10)
                .set("ry", 10)
                .set("fill", t.surface)
                .set("stroke", t.border)
                .set("stroke-opacity", t.border_opacity)
                .set("stroke-width", 1.5),
        )
        .add(text(PAD + 8.0, 42.0, 16.0, t.ink, ellipsize(title, 16.0, w - 2.0 * (PAD + 8.0))).set("font-weight", 600))
        .add(text(PAD + 8.0, 62.0, 12.0, t.ink2, ellipsize(subtitle, 12.0, w - 2.0 * (PAD + 8.0))))
        .add(text(PAD + 8.0, h - 22.0, 11.0, t.ink2, ellipsize(footer, 11.0, w - 2.0 * (PAD + 8.0))))
}

/// Dark-mode opaque Pareto SVG: GPU-resident weight footprint (GiB, x-axis) vs mean forward KL (nats, y-axis, lower is
/// better), connecting the measured Pareto frontier with non-overlapping labels.
pub fn pareto_svg(card_data: &ResolvedQuantCard) -> String {
    let t = &DARK;
    let title = format!("{} · Quality vs. GPU Footprint", card_data.model);
    let subtitle = format!(
        "Mean forward KL (nats, lower is better) vs. GPU-resident weights (GiB) · parent: {}",
        card_data.parent
    );
    let pending_labels: Vec<&str> = card_data
        .checkpoints
        .iter()
        .filter(|c| c.status == CheckpointStatus::Pending)
        .map(|c| c.label.as_str())
        .collect();
    let mut footer = if pending_labels.is_empty() {
        format!("Candidate: {} · license: {}", card_data.served_label, card_data.license)
    } else {
        format!(
            "Candidate: {} · Pending KL: {} · license: {}",
            card_data.served_label,
            pending_labels.join(", "),
            card_data.license
        )
    };
    if !card_data.credits.is_empty() {
        let cs = card_data.credits.iter().map(Credit::short_label).collect::<Vec<_>>().join(" · ");
        footer.push_str(&format!(" · credits: {cs}"));
    }

    let mut doc = dark_frame(PARETO_W, PARETO_H, &title, &subtitle, &footer);

    let measured: Vec<&ResolvedCheckpoint> = card_data
        .checkpoints
        .iter()
        .filter(|c| c.status == CheckpointStatus::Measured && c.mean_kl.is_some())
        .collect();

    let plot_x0 = 96.0;
    let plot_x1 = PARETO_W - 44.0;
    let plot_y0 = 104.0;
    let plot_y1 = PARETO_H - 76.0;
    let plot_w = plot_x1 - plot_x0;
    let plot_h = plot_y1 - plot_y0;

    if measured.is_empty() {
        doc = doc.add(
            text(
                plot_x0 + plot_w / 2.0,
                plot_y0 + plot_h / 2.0,
                14.0,
                t.ink2,
                "No measured KL checkpoints yet (all pending)",
            )
            .set("text-anchor", "middle"),
        );
        return doc.to_string();
    }

    let min_gpu = measured.iter().map(|c| c.gpu_gib).fold(f64::INFINITY, f64::min);
    let max_gpu = measured.iter().map(|c| c.gpu_gib).fold(f64::NEG_INFINITY, f64::max);
    let gpu_span = (max_gpu - min_gpu).max(1.0);
    let x_lo_raw = (min_gpu - gpu_span * 0.12).max(0.0);
    let x_hi_raw = max_gpu + gpu_span * 0.14;
    let (x_min, x_max, x_ticks) = nice_ticks(x_lo_raw, x_hi_raw, 6);

    let max_kl = measured.iter().filter_map(|c| c.mean_kl).fold(0.0_f64, f64::max);
    let y_hi_raw = if max_kl <= 0.0 { 0.01 } else { max_kl * 1.18 };
    let (y_min, y_max, y_ticks) = nice_ticks(0.0, y_hi_raw, 5);

    let map_x = |g: f64| -> f64 { plot_x0 + ((g - x_min) / (x_max - x_min).max(1e-9)) * plot_w };
    let map_y = |kl: f64| -> f64 { plot_y1 - ((kl - y_min) / (y_max - y_min).max(1e-9)) * plot_h };

    // Gridlines & tick labels.
    let mut grid_group = Group::new();
    for &xt in &x_ticks {
        let x = map_x(xt);
        grid_group = grid_group
            .add(
                Line::new()
                    .set("x1", px(x))
                    .set("y1", px(plot_y0))
                    .set("x2", px(x))
                    .set("y2", px(plot_y1))
                    .set("stroke", t.grid)
                    .set("stroke-width", 1),
            )
            .add(text(x, plot_y1 + 18.0, 11.0, t.ink2, fmt_axis_num(xt)).set("text-anchor", "middle"));
    }
    for &yt in &y_ticks {
        let y = map_y(yt);
        grid_group = grid_group
            .add(
                Line::new()
                    .set("x1", px(plot_x0))
                    .set("y1", px(y))
                    .set("x2", px(plot_x1))
                    .set("y2", px(y))
                    .set("stroke", t.grid)
                    .set("stroke-width", 1),
            )
            .add(text(plot_x0 - 10.0, y + 4.0, 11.0, t.ink2, fmt_kl_tick(yt, y_max)).set("text-anchor", "end"));
    }

    // Axes.
    grid_group = grid_group
        .add(
            Line::new()
                .set("x1", px(plot_x0))
                .set("y1", px(plot_y1))
                .set("x2", px(plot_x1))
                .set("y2", px(plot_y1))
                .set("stroke", t.axis)
                .set("stroke-width", 1.5),
        )
        .add(
            Line::new()
                .set("x1", px(plot_x0))
                .set("y1", px(plot_y0))
                .set("x2", px(plot_x0))
                .set("y2", px(plot_y1))
                .set("stroke", t.axis)
                .set("stroke-width", 1.5),
        )
        .add(
            text(plot_x0 + plot_w / 2.0, plot_y1 + 38.0, 12.0, t.ink, "GPU-resident weights (GiB)")
                .set("text-anchor", "middle")
                .set("font-weight", 500),
        )
        .add(
            text(0.0, 0.0, 12.0, t.ink, "Mean forward KL (nats, lower is better)")
                .set("text-anchor", "middle")
                .set("font-weight", 500)
                .set("transform", format!("translate({}, {}) rotate(-90)", px(28.0), px(plot_y0 + plot_h / 2.0))),
        );
    doc = doc.add(grid_group);

    // Legend in top-right of header.
    let legend_y = 84.0;
    let mut lx = plot_x1;
    for (label, color) in
        [("Other measured", t.series[0]), ("Pareto frontier", t.series[2]), ("Candidate (served)", t.series[1])]
    {
        let tw = text_width(label, 11.0);
        lx -= tw;
        doc = doc
            .add(text(lx, legend_y, 11.0, t.ink2, label))
            .add(Circle::new().set("cx", px(lx - 10.0)).set("cy", px(legend_y - 4.0)).set("r", 4.5).set("fill", color));
        lx -= 28.0;
    }

    // Pareto frontier polyline + segments for label collision avoidance.
    let frontier = pareto_frontier_indices(&measured);
    let mut frontier_segments: Vec<(f64, f64, f64, f64)> = Vec::new();
    if frontier.len() >= 2 {
        let mut data = Data::new();
        let mut prev: Option<(f64, f64)> = None;
        for (i, &idx) in frontier.iter().enumerate() {
            let pt = measured[idx];
            let x = map_x(pt.gpu_gib);
            let y = map_y(pt.mean_kl.unwrap_or(0.0));
            if let Some((px0, py0)) = prev {
                frontier_segments.push((px0, py0, x, y));
            }
            prev = Some((x, y));
            data = if i == 0 { data.move_to((px(x), px(y))) } else { data.line_to((px(x), px(y))) };
        }
        doc = doc.add(
            SvgPath::new()
                .set("d", data)
                .set("fill", "none")
                .set("stroke", t.series[2])
                .set("stroke-width", 2)
                .set("stroke-dasharray", "6,4"),
        );
    }

    // Points & collision-avoiding direct labels.
    let frontier_set: BTreeSet<usize> = frontier.into_iter().collect();
    let mut placed_boxes: Vec<RectBox> = Vec::new();
    let dot_boxes: Vec<RectBox> = measured
        .iter()
        .map(|c| {
            let cx = map_x(c.gpu_gib);
            let cy = map_y(c.mean_kl.unwrap_or(0.0));
            let r = if c.is_served { 9.0 } else { 7.0 };
            RectBox { x0: cx - r, y0: cy - r, x1: cx + r, y1: cy + r }
        })
        .collect();

    let mut marks = Group::new();
    let mut labels = Group::new();

    for (idx, c) in measured.iter().enumerate() {
        let kl = c.mean_kl.unwrap_or(0.0);
        let cx = map_x(c.gpu_gib);
        let cy = map_y(kl);
        let on_frontier = frontier_set.contains(&idx);
        let fill = if c.is_served {
            t.series[1]
        } else if on_frontier {
            t.series[2]
        } else {
            t.series[0]
        };
        let radius = if c.is_served { 6.5 } else { 5.0 };

        let mut dot_group = Group::new().add(Title::new(format!(
            "{} ({}) · {:.2} GiB · {:.4} nats{}",
            c.label,
            c.format,
            c.gpu_gib,
            kl,
            c.top1_pct.map(|p| format!(" · top-1 {p:.2}%")).unwrap_or_default()
        )));
        if c.is_served {
            dot_group = dot_group.add(
                Circle::new()
                    .set("cx", px(cx))
                    .set("cy", px(cy))
                    .set("r", 10.5)
                    .set("fill", "none")
                    .set("stroke", fill)
                    .set("stroke-opacity", 0.45)
                    .set("stroke-width", 2),
            );
        }
        dot_group = dot_group.add(
            Circle::new()
                .set("cx", px(cx))
                .set("cy", px(cy))
                .set("r", radius)
                .set("fill", fill)
                .set("stroke", t.surface)
                .set("stroke-width", 2),
        );
        marks = marks.add(dot_group);

        let label_text = format!("{} ({:.4})", c.label, kl);
        let font_size = if c.is_served { 11.5 } else { 11.0 };
        let lw = text_width(&label_text, font_size);
        let lh = font_size + 2.0;

        let (lx, ly, anchor, leader) = place_label(
            cx,
            cy,
            lw,
            lh,
            &RectBox { x0: plot_x0 + 4.0, y0: plot_y0 + 4.0, x1: plot_x1 - 4.0, y1: plot_y1 - 8.0 },
            &dot_boxes,
            &frontier_segments,
            &mut placed_boxes,
        );

        if leader {
            let anchor_x = match anchor {
                "end" => lx + 2.0,
                "middle" => lx,
                _ => lx - 2.0,
            };
            labels = labels.add(
                Line::new()
                    .set("x1", px(cx))
                    .set("y1", px(cy))
                    .set("x2", px(anchor_x))
                    .set("y2", px(ly - lh * 0.35))
                    .set("stroke", t.axis)
                    .set("stroke-width", 1)
                    .set("stroke-opacity", 0.7),
            );
        }

        let mut lbl =
            text(lx, ly, font_size, if c.is_served { t.ink } else { t.ink2 }, label_text).set("text-anchor", anchor);
        if c.is_served {
            lbl = lbl.set("font-weight", 600);
        }
        labels = labels.add(lbl);
    }

    doc.add(marks).add(labels).to_string()
}

/// Dark-mode opaque grouped horizontal bar chart comparing per-category `mean_kl` across measured checkpoints.
/// Returns `None` when no measured checkpoint has category data.
pub fn categories_svg(card_data: &ResolvedQuantCard) -> Option<String> {
    let t = &DARK;

    // Collect measured checkpoints with categories, putting the served candidate first.
    let mut ckpts: Vec<&ResolvedCheckpoint> = card_data
        .checkpoints
        .iter()
        .filter(|c| c.status == CheckpointStatus::Measured && !c.categories.is_empty())
        .collect();
    if ckpts.is_empty() {
        return None;
    }
    ckpts.sort_by_key(|c| !c.is_served);

    // Collect category names in deterministic first-seen order.
    let mut cat_names: Vec<String> = Vec::new();
    let mut seen_cats = BTreeSet::new();
    for c in &ckpts {
        for cat in &c.categories {
            if seen_cats.insert(cat.name.clone()) {
                cat_names.push(cat.name.clone());
            }
        }
    }
    if cat_names.is_empty() {
        return None;
    }

    let max_kl = ckpts.iter().flat_map(|c| c.categories.iter().map(|m| m.mean_kl)).fold(0.0_f64, f64::max);
    let x_hi_raw = if max_kl <= 0.0 { 0.01 } else { max_kl * 1.18 };
    let (x_min, x_max, x_ticks) = nice_ticks(0.0, x_hi_raw, 5);

    let bar_h = 16.0;
    let bar_gap = 4.0;
    let group_gap = 18.0;
    let n_ckpts = ckpts.len() as f64;
    let group_h = n_ckpts * bar_h + (n_ckpts - 1.0).max(0.0) * bar_gap;

    let max_cat_w = cat_names.iter().map(|n| text_width(n, 12.0)).fold(60.0_f64, f64::max);
    let plot_x0 = (max_cat_w + 44.0).clamp(110.0, 220.0);
    let plot_x1 = CAT_W - 82.0;
    let plot_w = plot_x1 - plot_x0;

    let legend_rows = ((ckpts.len() as f64) / 4.0).ceil().max(1.0);
    let plot_y0 = 86.0 + legend_rows * 22.0;
    let plot_h = (cat_names.len() as f64) * group_h + ((cat_names.len().saturating_sub(1)) as f64) * group_gap;
    let plot_y1 = plot_y0 + plot_h;
    let total_h = (plot_y1 + 74.0).max(320.0);

    let title = format!("{} · Per-Category Mean Forward KL", card_data.model);
    let subtitle = format!("Mean forward KL (nats, lower is better) across categories · parent: {}", card_data.parent);
    let mut footer = format!("Candidate: {} · license: {}", card_data.served_label, card_data.license);
    if !card_data.credits.is_empty() {
        let cs = card_data.credits.iter().map(Credit::short_label).collect::<Vec<_>>().join(" · ");
        footer.push_str(&format!(" · credits: {cs}"));
    }

    let mut doc = dark_frame(CAT_W, total_h, &title, &subtitle, &footer);

    // Checkpoint colour assignment: served gets series[1] (orange), others cycle series[0], series[2], EXTRA_SERIES.
    let ckpt_color = |i: usize, is_served: bool| -> &'static str {
        if is_served {
            t.series[1]
        } else {
            let palette = [t.series[0], t.series[2], EXTRA_SERIES[0], EXTRA_SERIES[1], EXTRA_SERIES[2]];
            palette[i % palette.len()]
        }
    };

    // Legend.
    let mut lx = PAD + 8.0;
    let mut ly = 84.0;
    let mut other_idx = 0usize;
    let mut ckpt_colors = Vec::with_capacity(ckpts.len());
    for c in &ckpts {
        let color = if c.is_served {
            ckpt_color(0, true)
        } else {
            let col = ckpt_color(other_idx, false);
            other_idx += 1;
            col
        };
        ckpt_colors.push(color);
        let label = if c.is_served { format!("{} (served)", c.label) } else { c.label.clone() };
        let item_w = 18.0 + text_width(&label, 11.5) + 18.0;
        if lx + item_w > CAT_W - PAD {
            lx = PAD + 8.0;
            ly += 20.0;
        }
        doc = doc
            .add(
                Rectangle::new()
                    .set("x", px(lx))
                    .set("y", px(ly - 10.0))
                    .set("width", 11)
                    .set("height", 11)
                    .set("rx", 2)
                    .set("fill", color),
            )
            .add(text(lx + 16.0, ly, 11.5, if c.is_served { t.ink } else { t.ink2 }, label));
        lx += item_w;
    }

    let map_x = |kl: f64| -> f64 { plot_x0 + ((kl - x_min) / (x_max - x_min).max(1e-9)) * plot_w };

    // Gridlines and x-axis.
    let mut grid = Group::new();
    for &xt in &x_ticks {
        let x = map_x(xt);
        grid = grid
            .add(
                Line::new()
                    .set("x1", px(x))
                    .set("y1", px(plot_y0))
                    .set("x2", px(x))
                    .set("y2", px(plot_y1))
                    .set("stroke", t.grid)
                    .set("stroke-width", 1),
            )
            .add(text(x, plot_y1 + 18.0, 11.0, t.ink2, fmt_kl_tick(xt, x_max)).set("text-anchor", "middle"));
    }
    grid = grid
        .add(
            Line::new()
                .set("x1", px(plot_x0))
                .set("y1", px(plot_y0))
                .set("x2", px(plot_x0))
                .set("y2", px(plot_y1))
                .set("stroke", t.axis)
                .set("stroke-width", 1.5),
        )
        .add(
            Line::new()
                .set("x1", px(plot_x0))
                .set("y1", px(plot_y1))
                .set("x2", px(plot_x1))
                .set("y2", px(plot_y1))
                .set("stroke", t.axis)
                .set("stroke-width", 1.5),
        )
        .add(
            text(plot_x0 + plot_w / 2.0, plot_y1 + 38.0, 12.0, t.ink, "Mean forward KL (nats, lower is better)")
                .set("text-anchor", "middle")
                .set("font-weight", 500),
        );
    doc = doc.add(grid);

    // Bars.
    let mut bars = Group::new();
    for (ci, cat_name) in cat_names.iter().enumerate() {
        let gy = plot_y0 + (ci as f64) * (group_h + group_gap);
        let cat_mid_y = gy + group_h / 2.0 + 4.0;
        bars = bars.add(
            text(plot_x0 - 12.0, cat_mid_y, 12.0, t.ink, ellipsize(cat_name, 12.0, plot_x0 - 36.0))
                .set("text-anchor", "end")
                .set("font-weight", 500),
        );

        for (ki, ckpt) in ckpts.iter().enumerate() {
            let by = gy + (ki as f64) * (bar_h + bar_gap);
            if let Some(m) = ckpt.categories.iter().find(|m| &m.name == cat_name) {
                let bx1 = map_x(m.mean_kl);
                let bw = (bx1 - plot_x0).max(2.0);
                let color = ckpt_colors[ki];
                let mut bar_g = Group::new().add(Title::new(format!(
                    "{} · {}: {:.4} nats (top-1 {:.2}%, {} pos)",
                    ckpt.label, cat_name, m.mean_kl, m.top1_pct, m.scored
                )));
                bar_g = bar_g.add(
                    Rectangle::new()
                        .set("x", px(plot_x0))
                        .set("y", px(by))
                        .set("width", px(bw))
                        .set("height", px(bar_h))
                        .set("rx", 2.5)
                        .set("fill", color),
                );
                bar_g = bar_g.add(text(
                    plot_x0 + bw + 6.0,
                    by + bar_h - 3.5,
                    10.5,
                    if ckpt.is_served { t.ink } else { t.ink2 },
                    format!("{:.4}", m.mean_kl),
                ));
                bars = bars.add(bar_g);
            }
        }
    }

    Some(doc.add(bars).to_string())
}

/// Render a Hugging Face `README.md` with valid YAML frontmatter, headline summary, embedded charts, and full Markdown
/// tables matching the chart values (`Pending` where KL is unmeasured).
pub fn render_readme(card_data: &ResolvedQuantCard, asset_prefix: &str, has_categories: bool) -> String {
    let base_model = card_data.parent.split('@').next().unwrap_or(&card_data.parent).trim();
    let served = card_data.checkpoints.iter().find(|c| c.is_served).unwrap_or(&card_data.checkpoints[0]);

    let mut out = String::new();
    // YAML frontmatter.
    out.push_str("---\n");
    out.push_str(&format!("license: {}\n", yaml_scalar(&card_data.license)));
    out.push_str("base_model:\n");
    out.push_str(&format!("  - {}\n", yaml_scalar(base_model)));
    out.push_str("tags:\n");
    out.push_str("  - quantized\n");
    out.push_str("  - sonde-llm\n");
    out.push_str("---\n\n");

    // Headline.
    out.push_str(&format!("# {} ({})\n\n", card_data.model, served.format));
    out.push_str(&format!("Quantized checkpoint derived from `{}`.\n\n", card_data.parent));

    let kl_summary = match (served.status, served.mean_kl, served.top1_pct) {
        (CheckpointStatus::Measured, Some(kl), Some(t1)) => {
            format!("mean forward KL **{kl:.4} nats**, top-1 agreement **{t1:.2}%**")
        }
        (CheckpointStatus::Measured, Some(kl), None) => format!("mean forward KL **{kl:.4} nats**"),
        _ => "**Pending** KL evaluation".to_string(),
    };
    let served_note = served.note.as_deref().map(|n| format!(" · {n}")).unwrap_or_default();
    out.push_str(&format!(
        "- **Candidate (`{}`):** {}{} · **{:.1} GiB** GPU weights · {}\n",
        served.label, served.format, served_note, served.gpu_gib, kl_summary
    ));
    if let Some(kv) = served.kv_pool_tokens {
        out.push_str(&format!("- **KV pool capacity:** {} tokens\n", fmt_num(kv as f64, 0)));
    }
    out.push('\n');

    // Managed charts & tables block.
    out.push_str(BLOCK_START);
    out.push('\n');
    out.push_str(&render_tables(card_data, asset_prefix, has_categories));
    out.push_str(BLOCK_END);
    out.push('\n');

    // Credits section (when declared on the spec).
    if !card_data.credits.is_empty() {
        out.push_str("## Credits\n\n");
        for c in &card_data.credits {
            out.push_str(&c.markdown_line());
            out.push('\n');
        }
        out.push('\n');
    }

    out
}

/// Render only the charts + checkpoint/category/eval Markdown tables (the managed block body).
pub fn render_tables(card_data: &ResolvedQuantCard, asset_prefix: &str, has_categories: bool) -> String {
    let mut out = String::new();
    let esc_cell = |s: &str| s.replace('|', "\\|").replace(['\r', '\n'], " ");
    let img_prefix = asset_prefix.replace(' ', "%20").replace('(', "%28").replace(')', "%29");
    // Charts.
    out.push_str("## Quality vs. Footprint\n\n");
    out.push_str(&format!("![Pareto frontier: GPU footprint vs. mean forward KL]({}pareto.svg)\n\n", img_prefix));
    if has_categories {
        out.push_str(&format!("![Per-category mean forward KL]({}categories.svg)\n\n", img_prefix));
    }

    // Checkpoints table.
    out.push_str("## Checkpoints\n\n");
    out.push_str(
        "| Checkpoint | Format | GPU Weights (GiB) | Host (GiB) | Disk (GiB) | KV Pool (tokens) | Mean KL (nats) | Top-1 (%) | Status |\n",
    );
    out.push_str("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n");
    for c in &card_data.checkpoints {
        let clabel = esc_cell(&c.label);
        let note_part = c.note.as_deref().map(esc_cell);
        let label = match (c.is_served, note_part) {
            (true, Some(n)) => format!("**{clabel}** (served; {n})"),
            (true, None) => format!("**{clabel}** (served)"),
            (false, Some(n)) => format!("{clabel} ({n})"),
            (false, None) => clabel,
        };
        let host = c.host_gib.map_or_else(|| "—".into(), |v| format!("{v:.1}"));
        let disk = c.disk_gib.map_or_else(|| "—".into(), |v| format!("{v:.1}"));
        let kv = c.kv_pool_tokens.map_or_else(|| "—".into(), |v| fmt_num(v as f64, 0));
        let (kl_cell, top1_cell, status_cell) = match c.status {
            CheckpointStatus::Measured => (
                c.mean_kl.map_or_else(|| "—".into(), |v| format!("{v:.4}")),
                c.top1_pct.map_or_else(|| "—".into(), |v| format!("{v:.2}%")),
                "Measured",
            ),
            CheckpointStatus::Pending => ("Pending".into(), "Pending".into(), "Pending"),
        };
        out.push_str(&format!(
            "| {label} | {} | {:.1} | {host} | {disk} | {kv} | {kl_cell} | {top1_cell} | {status_cell} |\n",
            esc_cell(&c.format),
            c.gpu_gib
        ));
    }
    out.push('\n');

    // Per-category breakdown table.
    let mut cat_names = Vec::new();
    let mut seen_cats = BTreeSet::new();
    for c in &card_data.checkpoints {
        for m in &c.categories {
            if seen_cats.insert(m.name.clone()) {
                cat_names.push(m.name.clone());
            }
        }
    }
    if !cat_names.is_empty() {
        out.push_str("## Per-Category KL Breakdown\n\n");
        out.push_str("| Checkpoint | Category | Scored | Mean KL (nats) | Top-1 (%) |\n");
        out.push_str("| --- | --- | ---: | ---: | ---: |\n");
        for c in &card_data.checkpoints {
            let clabel = esc_cell(&c.label);
            let label = if c.is_served { format!("**{clabel}**") } else { clabel };
            if c.status == CheckpointStatus::Pending {
                out.push_str(&format!("| {label} | — | — | Pending | Pending |\n"));
                continue;
            }
            for cat_name in &cat_names {
                if let Some(m) = c.categories.iter().find(|m| &m.name == cat_name) {
                    out.push_str(&format!(
                        "| {label} | {} | {} | {:.4} | {:.2}% |\n",
                        esc_cell(&m.name),
                        fmt_num(m.scored as f64, 0),
                        m.mean_kl,
                        m.top1_pct
                    ));
                }
            }
        }
        out.push('\n');
    }

    // Evals table.
    let has_evals = card_data.checkpoints.iter().any(|c| !c.evals.is_empty());
    if has_evals {
        out.push_str("## Evaluations\n\n");
        out.push_str("| Checkpoint | Benchmark | Score | Unit |\n");
        out.push_str("| --- | --- | ---: | --- |\n");
        for c in &card_data.checkpoints {
            let clabel = esc_cell(&c.label);
            let label = if c.is_served { format!("**{clabel}**") } else { clabel };
            for ev in &c.evals {
                out.push_str(&format!(
                    "| {label} | {} | {:.2} | {} |\n",
                    esc_cell(&ev.name),
                    ev.score,
                    ev.unit.as_deref().map(esc_cell).unwrap_or_else(|| "—".into())
                ));
            }
        }
        out.push('\n');
    }

    // Credits section (when declared on the spec).
    if !card_data.credits.is_empty() {
        out.push_str("## Credits\n\n");
        for c in &card_data.credits {
            out.push_str(&c.markdown_line());
            out.push('\n');
        }
        out.push('\n');
    }

    out
}

/// Replace the region between `BLOCK_START` and `BLOCK_END` in `existing`, preserving all surrounding prose.
fn patch_managed_block(
    existing: &str,
    card_data: &ResolvedQuantCard,
    asset_prefix: &str,
    has_categories: bool,
) -> Option<String> {
    let start = existing.find(BLOCK_START)?;
    let after_start = start + BLOCK_START.len();
    let rel_end = existing[after_start..].find(BLOCK_END)?;
    let end = after_start + rel_end + BLOCK_END.len();
    let mut out = String::with_capacity(existing.len());
    out.push_str(&existing[..start]);
    out.push_str(BLOCK_START);
    out.push('\n');
    out.push_str(&render_tables(card_data, asset_prefix, has_categories));
    out.push_str(BLOCK_END);
    out.push_str(&existing[end..]);
    Some(out)
}

fn yaml_scalar(s: &str) -> String {
    let lower = s.to_ascii_lowercase();
    let special_word = matches!(lower.as_str(), "" | "true" | "false" | "null" | "~" | "yes" | "no" | "on" | "off");
    let bad_lead = s.starts_with(['-', '?', '%', '@', '`']);
    let needs_quote = special_word
        || bad_lead
        || s.trim() != s
        || s.chars().any(|c| {
            c.is_control()
                || matches!(c, ':' | '#' | '"' | '\'' | '{' | '}' | '[' | ']' | '&' | '*' | '!' | '|' | '>' | ',')
        });
    if needs_quote {
        let mut escaped = String::with_capacity(s.len() + 2);
        escaped.push('"');
        for c in s.chars() {
            match c {
                '\\' => escaped.push_str("\\\\"),
                '"' => escaped.push_str("\\\""),
                '\n' => escaped.push_str("\\n"),
                '\r' => escaped.push_str("\\r"),
                '\t' => escaped.push_str("\\t"),
                c if c.is_control() => escaped.push_str(&format!("\\u{:04x}", c as u32)),
                c => escaped.push(c),
            }
        }
        escaped.push('"');
        escaped
    } else {
        s.to_string()
    }
}

#[derive(Debug, Clone, Copy)]
struct RectBox {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
}

impl RectBox {
    fn overlaps(&self, other: &RectBox) -> bool {
        self.x0 < other.x1 && self.x1 > other.x0 && self.y0 < other.y1 && self.y1 > other.y0
    }

    fn overlap_area(&self, other: &RectBox) -> f64 {
        let dx = (self.x1.min(other.x1) - self.x0.max(other.x0)).max(0.0);
        let dy = (self.y1.min(other.y1) - self.y0.max(other.y0)).max(0.0);
        dx * dy
    }

    fn inside(&self, bounds: &RectBox) -> bool {
        self.x0 >= bounds.x0 && self.x1 <= bounds.x1 && self.y0 >= bounds.y0 && self.y1 <= bounds.y1
    }

    fn padded(&self, pad: f64) -> RectBox {
        RectBox { x0: self.x0 - pad, y0: self.y0 - pad, x1: self.x1 + pad, y1: self.y1 + pad }
    }

    /// Liang-Barsky segment-vs-AABB intersection check.
    fn intersects_segment(&self, x1: f64, y1: f64, x2: f64, y2: f64) -> bool {
        let (dx, dy) = (x2 - x1, y2 - y1);
        let mut t0 = 0.0_f64;
        let mut t1 = 1.0_f64;
        for (p, q) in [(-dx, x1 - self.x0), (dx, self.x1 - x1), (-dy, y1 - self.y0), (dy, self.y1 - y1)] {
            if p.abs() < 1e-12 {
                if q < 0.0 {
                    return false;
                }
            } else {
                let r = q / p;
                if p < 0.0 {
                    if r > t1 {
                        return false;
                    }
                    t0 = t0.max(r);
                } else {
                    if r < t0 {
                        return false;
                    }
                    t1 = t1.min(r);
                }
            }
        }
        t0 <= t1
    }
}

#[allow(clippy::too_many_arguments)]
fn place_label(
    cx: f64,
    cy: f64,
    lw: f64,
    lh: f64,
    bounds: &RectBox,
    dots: &[RectBox],
    frontier: &[(f64, f64, f64, f64)],
    placed: &mut Vec<RectBox>,
) -> (f64, f64, &'static str, bool) {
    // Candidate positions: (dx, dy_baseline, text_anchor, needs_leader). Upward candidates come first so points on
    // the X-axis (kl = 0.0) or along the Pareto frontier lift cleanly clear of the curve and axis.
    let candidates: [(f64, f64, &str, bool); 15] = [
        (10.0, -10.0, "start", false),
        (-10.0, -10.0, "end", false),
        (0.0, -16.0, "middle", false),
        (10.0, 14.0, "start", false),
        (-10.0, 14.0, "end", false),
        (0.0, 20.0, "middle", false),
        (18.0, -24.0, "start", true),
        (-18.0, -24.0, "end", true),
        (0.0, -28.0, "middle", true),
        (-12.0, -34.0, "end", true),
        (12.0, -34.0, "start", true),
        (18.0, 26.0, "start", true),
        (-18.0, 26.0, "end", true),
        (-24.0, -44.0, "end", true),
        (24.0, -44.0, "start", true),
    ];

    let make_box = |lx: f64, ly: f64, anchor: &str| -> RectBox {
        let x0 = match anchor {
            "end" => lx - lw,
            "middle" => lx - lw / 2.0,
            _ => lx,
        };
        RectBox { x0: x0 - 2.0, y0: ly - lh, x1: x0 + lw + 2.0, y1: ly + 2.0 }
    };

    let mut best: Option<(f64, f64, f64, &str, bool, RectBox)> = None;

    for (dx, dy, anchor, leader) in candidates {
        let lx = cx + dx;
        let ly = cy + dy;
        let b = make_box(lx, ly, anchor);
        if !b.inside(bounds) {
            continue;
        }
        let dot_hit = dots.iter().any(|d| b.overlaps(d));
        let lbl_hit = placed.iter().any(|e| b.overlaps(e));
        let line_hit = frontier.iter().any(|&(x1, y1, x2, y2)| b.padded(3.0).intersects_segment(x1, y1, x2, y2));
        if !dot_hit && !lbl_hit && !line_hit {
            placed.push(b);
            return (lx, ly, anchor, leader);
        }
        let line_penalty = if line_hit { 400.0 } else { 0.0 };
        let penalty = dots.iter().map(|d| b.overlap_area(d)).sum::<f64>()
            + placed.iter().map(|e| b.overlap_area(e)).sum::<f64>()
            + line_penalty;
        if best.as_ref().is_none_or(|(bp, ..)| penalty < *bp) {
            best = Some((penalty, lx, ly, anchor, true, b));
        }
    }

    if let Some((_, lx, ly, anchor, leader, b)) = best {
        placed.push(b);
        return (lx, ly, anchor, leader);
    }

    // Clamp inside bounds if near the edge.
    let lx = cx.clamp(bounds.x0 + 4.0, (bounds.x1 - lw - 4.0).max(bounds.x0 + 4.0));
    let ly = (cy - 10.0).clamp(bounds.y0 + lh, bounds.y1 - 4.0);
    placed.push(make_box(lx, ly, "start"));
    (lx, ly, "start", false)
}

fn nice_ticks(min: f64, max: f64, target_count: usize) -> (f64, f64, Vec<f64>) {
    let span = (max - min).max(1e-9);
    let raw_step = span / (target_count.max(2) as f64);
    let mag = 10_f64.powf(raw_step.log10().floor());
    let norm = raw_step / mag;
    let step = if norm <= 1.0 {
        1.0 * mag
    } else if norm <= 2.0 {
        2.0 * mag
    } else if norm <= 5.0 {
        5.0 * mag
    } else {
        10.0 * mag
    };

    let lo = (min / step).floor() * step;
    let hi = (max / step).ceil() * step;
    let mut ticks = Vec::new();
    let mut v = lo;
    for _ in 0..32 {
        if v > hi + step * 0.25 {
            break;
        }
        ticks.push(if v.abs() < step * 1e-9 { 0.0 } else { v });
        v += step;
    }
    (lo, hi, ticks)
}

fn fmt_axis_num(v: f64) -> String {
    if (v - v.round()).abs() < 1e-6 {
        format!("{:.0}", v.round() + 0.0)
    } else if (v * 10.0 - (v * 10.0).round()).abs() < 1e-5 {
        format!("{:.1}", v + 0.0)
    } else {
        format!("{:.2}", v + 0.0)
    }
}

fn fmt_kl_tick(v: f64, max_v: f64) -> String {
    if v == 0.0 {
        "0".into()
    } else if max_v < 0.05 {
        format!("{v:.4}")
    } else if max_v < 0.5 {
        format!("{v:.3}")
    } else {
        format!("{v:.2}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_inline_spec() -> QuantCardSpec {
        QuantCardSpec {
            schema: SCHEMA.into(),
            model: "Example-70B".into(),
            parent: "example-org/Example-70B@main".into(),
            license: "apache-2.0".into(),
            served_label: "NVFP4".into(),
            checkpoints: vec![
                CheckpointSpec {
                    label: "BF16".into(),
                    format: "BF16".into(),
                    gpu_gib: 131.5,
                    host_gib: None,
                    disk_gib: Some(132.0),
                    kv_pool_tokens: Some(32768),
                    kl_frozen_json: None,
                    kl_sampled_json: None,
                    mean_kl: Some(0.0),
                    top1_pct: Some(100.0),
                    categories: Some(vec![
                        CategoryMetric { name: "code".into(), mean_kl: 0.0, top1_pct: 100.0, scored: 500 },
                        CategoryMetric { name: "math".into(), mean_kl: 0.0, top1_pct: 100.0, scored: 500 },
                    ]),
                    evals: None,
                    status: Some(CheckpointStatus::Measured),
                    note: None,
                },
                CheckpointSpec {
                    label: "FP8".into(),
                    format: "FP8".into(),
                    gpu_gib: 66.2,
                    host_gib: None,
                    disk_gib: Some(67.0),
                    kv_pool_tokens: Some(65536),
                    kl_frozen_json: None,
                    kl_sampled_json: None,
                    mean_kl: Some(0.0125),
                    top1_pct: Some(98.4),
                    categories: Some(vec![
                        CategoryMetric { name: "code".into(), mean_kl: 0.0101, top1_pct: 98.8, scored: 500 },
                        CategoryMetric { name: "math".into(), mean_kl: 0.0149, top1_pct: 98.0, scored: 500 },
                    ]),
                    evals: Some(vec![EvalMetric { name: "MMLU".into(), score: 84.2, unit: Some("%".into()) }]),
                    status: Some(CheckpointStatus::Measured),
                    note: None,
                },
                CheckpointSpec {
                    label: "NVFP4".into(),
                    format: "NVFP4".into(),
                    gpu_gib: 36.8,
                    host_gib: Some(4.0),
                    disk_gib: Some(37.5),
                    kv_pool_tokens: Some(131072),
                    kl_frozen_json: None,
                    kl_sampled_json: None,
                    mean_kl: None,
                    top1_pct: None,
                    categories: None,
                    evals: None,
                    status: Some(CheckpointStatus::Pending),
                    note: None,
                },
            ],
            credits: Vec::new(),
        }
    }

    #[test]
    fn quant_card_renders_credits_in_readme_and_svg_footer() {
        let mut spec = sample_inline_spec();
        spec.credits.push(Credit {
            author: "@quant-author".into(),
            repo: Some("https://example.invalid/quant".into()),
            commit: Some("deadbeef12345678".into()),
            kind: Some("adapted".into()),
            what: "importance-weighted hessian calibration".into(),
        });
        let resolved = resolve_spec(&spec, Path::new("")).unwrap();
        let md = render_readme(&resolved, "", true);
        assert!(md.contains("## Credits") && md.contains("[@quant-author](https://example.invalid/quant)"), "{md}");
        let p = pareto_svg(&resolved);
        assert!(p.contains("credits: @quant-author (importance-weighted hessian calibration)"), "{p}");
    }

    #[test]
    fn resolves_pending_checkpoint_and_renders_pending_row() {
        let resolved = resolve_spec(&sample_inline_spec(), Path::new("")).unwrap();
        assert_eq!(resolved.checkpoints[2].status, CheckpointStatus::Pending);
        let md = render_readme(&resolved, "", true);
        assert!(md.starts_with("---\nlicense: apache-2.0\nbase_model:\n  - example-org/Example-70B\n"));
        assert!(
            md.contains("| **NVFP4** (served) | NVFP4 | 36.8 | 4.0 | 37.5 | 131,072 | Pending | Pending | Pending |")
        );
        assert!(md.contains("![Pareto frontier: GPU footprint vs. mean forward KL](pareto.svg)"));
        assert!(md.contains("![Per-category mean forward KL](categories.svg)"));
    }

    #[test]
    fn pareto_and_categories_svgs_are_dark_opaque_and_deterministic() {
        let resolved = resolve_spec(&sample_inline_spec(), Path::new("")).unwrap();
        let p1 = pareto_svg(&resolved);
        let p2 = pareto_svg(&resolved);
        assert_eq!(p1, p2);
        assert!(p1.contains(&format!("fill=\"{}\"", DARK.page)));
        assert!(p1.contains(&format!("fill=\"{}\"", DARK.surface)));
        assert!(p1.contains("Pending KL: NVFP4"));

        let c1 = categories_svg(&resolved).unwrap();
        let c2 = categories_svg(&resolved).unwrap();
        assert_eq!(c1, c2);
        assert!(c1.contains("code"));
        assert!(c1.contains("math"));
    }

    #[test]
    fn pareto_frontier_excludes_dominated_points() {
        let a = ResolvedCheckpoint {
            label: "A".into(),
            format: "BF16".into(),
            is_served: false,
            gpu_gib: 100.0,
            host_gib: None,
            disk_gib: None,
            kv_pool_tokens: None,
            status: CheckpointStatus::Measured,
            mean_kl: Some(0.01),
            top1_pct: None,
            categories: vec![],
            evals: vec![],
            note: None,
        };
        let b_dom = ResolvedCheckpoint {
            label: "B".into(),
            format: "FP8".into(),
            is_served: false,
            gpu_gib: 80.0,
            host_gib: None,
            disk_gib: None,
            kv_pool_tokens: None,
            status: CheckpointStatus::Measured,
            mean_kl: Some(0.05),
            top1_pct: None,
            categories: vec![],
            evals: vec![],
            note: None,
        };
        let c = ResolvedCheckpoint {
            label: "C".into(),
            format: "INT4".into(),
            is_served: true,
            gpu_gib: 40.0,
            host_gib: None,
            disk_gib: None,
            kv_pool_tokens: None,
            status: CheckpointStatus::Measured,
            mean_kl: Some(0.03),
            top1_pct: None,
            categories: vec![],
            evals: vec![],
            note: None,
        };
        // B (80 GiB, 0.05) is dominated by C (40 GiB, 0.03).
        let frontier = pareto_frontier_indices(&[&a, &b_dom, &c]);
        assert_eq!(frontier, vec![2, 0]);
    }

    #[test]
    fn place_label_avoids_frontier_segments_and_readme_renders_checkpoint_note() {
        let bounds = RectBox { x0: 100.0, y0: 108.0, x1: 812.0, y1: 420.0 };
        let dots = vec![RectBox { x0: 745.0, y0: 421.0, x1: 759.0, y1: 435.0 }];
        // Frontier sloping from left-up down into the bottom-right ref point at (752, 428).
        let frontier = vec![(450.0, 390.0, 752.0, 428.0)];
        let mut placed = Vec::new();
        let (_lx, ly, _anchor, _leader) =
            place_label(752.0, 428.0, 180.0, 13.0, &bounds, &dots, &frontier, &mut placed);
        assert!(ly <= bounds.y1, "label baseline {ly} must stay above bottom axis clearance {}", bounds.y1);
        assert!(
            !placed[0].padded(2.0).intersects_segment(450.0, 390.0, 752.0, 428.0),
            "label hit frontier: {:?}",
            placed[0]
        );

        let mut spec = sample_inline_spec();
        spec.checkpoints[2].note = Some("Option A".into());
        let resolved = resolve_spec(&spec, Path::new("")).unwrap();
        let md = render_readme(&resolved, "", true);
        assert!(md.contains("**NVFP4** (served; Option A)"), "{md}");
        assert!(md.contains("NVFP4 · Option A ·"), "{md}");
    }
}
