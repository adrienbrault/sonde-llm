//! `release ship`: one deterministic pass over a recipe repository.
//!
//! Charts, the README numbers block and the history chart are planned before the first write, so a receipt that
//! does not match the declared `receipt=` path leaves the tree untouched. The history renderer only signals
//! success by writing files, so that step is drawn into a temporary directory first and copied across only when
//! the real run commits.

use std::path::{Path, PathBuf};
use std::process::Command;

use regex::Regex;
use sha2::{Digest, Sha256};

use crate::bench::receipt::Receipt;
use crate::recipe::{blocks, lint};
use crate::release::waiver::{self, Waiver};
use crate::render::history::{self};
use crate::render::{self, ThemeChoice, card, card_data, charts, kl_card, readme};
use crate::schema::TOOL_BUILD;

const HISTORY_CHARTS: [&str; 3] = ["release-history.svg", "release-history-wide.svg", "release-history-wide.png"];

static CARD_PNG_REF: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| Regex::new(r"recipe-card-[0-9a-f]{8}\.png").expect("pattern"));
static CARD_ALT_DATE: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
    Regex::new(r"(!\[Recipe card:[^\]]*, measured )\d{4}-\d{2}-\d{2}(\])").expect("pattern")
});
static DOCKER_PULL_DIGEST: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| Regex::new(r"(docker pull [^\s@]+)@sha256:[0-9a-f]{64}").expect("pattern"));
static LAUNCHER_PATH_RE: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
    Regex::new(r"[A-Za-z0-9_./-]+/(?:launcher\.json|(?:[A-Za-z0-9_.-]+-)?serve\.sh)").expect("pattern")
});
static BOOT_LOG_PATH_RE: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| Regex::new(r"[A-Za-z0-9_./-]+/boot\.log").expect("pattern"));

/// A file staged for `--chart-out`: its name in that directory, and the bytes to write.
type ChartFile = (String, Vec<u8>);

/// Chart theme selection for `release ship`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ShipTheme {
    /// Only the dark canonical charts (`decode.svg`, `prefill.svg`).
    Dark,
    /// Only the light canonical charts (`decode.svg`, `prefill.svg`).
    Light,
    /// Dark canonical charts plus `-light.svg` counterparts (the historical default).
    #[default]
    Both,
}

/// Optional repo-local defaults loaded from `<repo>/bench/ship.json` (or `--config <PATH>`).
/// Relative paths are resolved against `--repo`; CLI flags always take precedence.
#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShipConfig {
    pub history_spec: Option<PathBuf>,
    pub readme: Option<PathBuf>,
    pub chart_out: Option<PathBuf>,
    pub results_dir: Option<PathBuf>,
    pub card_recipe: Option<PathBuf>,
    pub card_cmd: Option<String>,
    pub card_out_src: Option<PathBuf>,
    pub theme: Option<ShipTheme>,
}

/// Arguments of `sonde-llm release ship`.
#[derive(Debug, Clone)]
pub struct Options {
    pub repo: PathBuf,
    pub receipt: PathBuf,
    /// Overrides `<repo>/bench/ship.json`. `None` reads that file when it exists.
    pub config: Option<PathBuf>,
    /// Overrides `<repo>/bench/history-chart.json`. `None` uses that file when it exists and skips history otherwise.
    pub history_spec: Option<PathBuf>,
    /// Overrides `<repo>/README.md`.
    pub readme: Option<PathBuf>,
    /// Overrides `<repo>/docs/img`.
    pub chart_out: Option<PathBuf>,
    /// Overrides `<repo>/bench/results`, the directory the history chart reads.
    pub results_dir: Option<PathBuf>,
    /// External recipe-cards JSON to sync measured fields into before running `card_cmd`.
    pub card_recipe: Option<PathBuf>,
    /// Shell command (`sh -c`) to render an external recipe card PNG.
    pub card_cmd: Option<String>,
    /// Opt in to executing `card_cmd` declared in `<repo>/bench/ship.json` (never executed implicitly).
    pub allow_config_cmd: bool,
    /// File path written by `card_cmd` (alternative to `{card_out}` in `card_cmd`).
    pub card_out_src: Option<PathBuf>,
    /// Decode/prefill chart theme (`dark`, `light`, or `both`).
    pub theme: Option<ShipTheme>,
    /// Stage and sanitize the receipt (plus sibling `gate.json`, `--kl`, `--publish-record`) into this repo-relative
    /// directory (e.g. `bench/results/2026-12-21-r2`) and upsert it into `bench/history-chart.json`.
    pub stage_dir: Option<PathBuf>,
    /// Optional `sonde-llm kl` JSON report to stage as `kl.json`, feed into `history-chart.json`, and sync into
    /// `--card-recipe` `evals`.
    pub kl_report: Option<PathBuf>,
    /// Optional `sonde-llm release publish` JSON record to copy into `--stage-dir` as `publish.json`.
    pub publish_record: Option<PathBuf>,
    /// Optional waivers JSON (`sonde-llm/waivers/v1`) matching the source receipt; when `--stage-dir` sanitizes the
    /// receipt, valid waivers are staged as `qualify.waivers.json` re-bound to the sanitized receipt's sha256.
    pub waivers: Option<PathBuf>,
    /// Chart label for `bench/history-chart.json` upsert (defaults to `--release-label` or `receipt.recipe.release`).
    pub chart_label: Option<String>,
    /// Override `recipe.image` in the staged `qualify.json` (e.g. `ghcr.io/org/recipe:2026-12-21-r2`).
    pub image_ref: Option<String>,
    /// Override `recipe.release` in the staged `qualify.json` (e.g. `r2`).
    pub release_label: Option<String>,
    /// Override `recipe.description` in the staged `qualify.json`.
    pub release_desc: Option<String>,
    /// Extra literal `OLD=NEW` sanitization replacements applied to staged JSON files.
    pub sanitize: Vec<(String, String)>,
    pub dry_run: bool,
    /// Verify that all generated artifacts on disk match what `ship` would write, without modifying any files.
    pub check: bool,
}

/// The step log. `code` is 0 when lint is clean (or skipped by `--dry-run`) and 1 when lint reports a finding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Summary {
    pub lines: Vec<String>,
    pub code: i32,
}

/// Plans the repository update, writes it unless `dry_run`, then lints. A bad receipt, README or history spec is
/// `Err` and writes nothing.
pub fn ship(opts: &Options) -> Result<Summary, String> {
    if !opts.repo.is_dir() {
        return Err(format!("{}: not a directory", opts.repo.display()));
    }
    let cfg = load_config(opts)?;
    let readme_path = match &opts.readme {
        Some(p) => p.clone(),
        None => match cfg.readme {
            Some(p) => resolve_config_path(&opts.repo, p, "readme")?,
            None => opts.repo.join("README.md"),
        },
    };
    let chart_out = match &opts.chart_out {
        Some(p) => p.clone(),
        None => match cfg.chart_out {
            Some(p) => resolve_config_path(&opts.repo, p, "chart_out")?,
            None => opts.repo.join("docs/img"),
        },
    };
    let results = match &opts.results_dir {
        Some(p) => p.clone(),
        None => match cfg.results_dir {
            Some(p) => resolve_config_path(&opts.repo, p, "results_dir")?,
            None => opts.repo.join("bench/results"),
        },
    };
    let spec_override = match &opts.history_spec {
        Some(p) => Some(p.clone()),
        None => cfg.history_spec.map(|p| resolve_config_path(&opts.repo, p, "history_spec")).transpose()?,
    };
    let spec = resolve_spec(&opts.repo, spec_override.as_deref())?;
    let card_recipe_path = match &opts.card_recipe {
        Some(p) => Some(p.clone()),
        None => cfg.card_recipe.map(|p| resolve_config_path(&opts.repo, p, "card_recipe")).transpose()?,
    };
    let card_cmd = match (&opts.card_cmd, cfg.card_cmd) {
        (Some(cli), _) => Some(cli.clone()),
        (None, Some(from_cfg)) => {
            if !opts.allow_config_cmd {
                return Err(
                    "bench/ship.json sets card_cmd, which runs a shell command: pass --allow-config-cmd (or pass \
                     --card-cmd on the CLI) to execute it"
                        .into(),
                );
            }
            Some(from_cfg)
        }
        (None, None) => None,
    };
    let card_out_src = match &opts.card_out_src {
        Some(p) => Some(p.clone()),
        None => cfg.card_out_src.map(|p| resolve_config_path(&opts.repo, p, "card_out_src")).transpose()?,
    };
    let theme = opts.theme.or(cfg.theme).unwrap_or_default();

    if let Some(cmd) = &card_cmd
        && !cmd.contains("{card_out}")
        && card_out_src.is_none()
    {
        return Err(
            "--card-cmd requires either a {card_out} placeholder in the command or --card-out-src <PATH>".into()
        );
    }

    let mut stage_lines: Vec<String> = Vec::new();
    let (stage_plan, active_receipt_path, bytes, staged_kl_value) = if let Some(rel_stage) = &opts.stage_dir {
        let stage_abs = resolve_config_path(&opts.repo, rel_stage.clone(), "stage_dir")?;
        let planned = plan_stage(opts, &stage_abs, spec.as_deref(), &results)?;
        let verb = if opts.dry_run { "would write" } else { "wrote" };
        for (p, _) in &planned.files {
            stage_lines.push(format!("[stage] {verb} {}", p.display()));
        }
        if let Some((hc_path, _)) = &planned.history_spec {
            let hc_verb = if opts.dry_run { "would update" } else { "updated" };
            stage_lines.push(format!("[stage] {hc_verb} {}", hc_path.display()));
        }
        let q_bytes = planned.qualify_bytes.clone();
        let kl_val = planned.kl_value.clone();
        (Some(planned), stage_abs.join("qualify.json"), q_bytes, kl_val)
    } else {
        let raw = std::fs::read(&opts.receipt).map_err(|e| format!("{}: {e}", opts.receipt.display()))?;
        let kl_val = load_kl_value(opts.kl_report.as_deref(), &opts.receipt)?;
        (None, opts.receipt.clone(), raw, kl_val)
    };

    let receipt: Receipt =
        serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", active_receipt_path.display()))?;
    receipt.validate().map_err(|e| format!("{}: {e}", active_receipt_path.display()))?;
    let receipt_sha = hex::encode(Sha256::digest(&bytes));
    let waivers = match &stage_plan {
        Some(planned) if !planned.waivers.is_empty() => planned.waivers.clone(),
        _ => load_waivers(&active_receipt_path, opts.waivers.as_deref(), &receipt, &receipt_sha)?,
    };

    let results_rel = active_receipt_path
        .parent()
        .and_then(|p| p.strip_prefix(&opts.repo).ok())
        .map(|p| p.to_string_lossy().replace('\\', "/"));

    let card_recipe_plan = match &card_recipe_path {
        Some(path) => Some(plan_card_recipe(path, &receipt, &bytes, staged_kl_value.as_ref(), results_rel.as_deref())?),
        None => None,
    };

    // Build an in-memory/tempdir view of staged files so history scanning, noise bands, README planning and
    // history-chart rendering all see the post-stage state before anything is written to the repository.
    let (_overlay_tmp, effective_results, effective_spec) =
        build_stage_overlay(&results, spec.as_deref(), stage_plan.as_ref())?;

    let noise_bands = load_noise_bands(effective_spec.as_deref());
    let mut charts = decode_prefill(&receipt, &bytes, theme, &noise_bands);
    if let Some(kl_val) = staged_kl_value.as_ref()
        && let Ok(cmp) = serde_json::from_value::<crate::kl::Comparison>(kl_val.clone())
    {
        let png = kl_card::png(&cmp).map_err(|e| format!("kl card: {e}"))?;
        charts.push(("kl.png".into(), png));
    }
    let current = std::fs::read_to_string(&readme_path).map_err(|e| format!("{}: {e}", readme_path.display()))?;
    let (has_numbers, has_progression) = check_managed_blocks(&current)?;
    let scanned_history = if has_progression && effective_results.is_dir() {
        Some(history::scan(&effective_results).map_err(|e| format!("history: {e}"))?)
    } else {
        None
    };
    let mut only_blocks: Vec<String> = Vec::new();
    if has_numbers {
        only_blocks.push("numbers".into());
    }
    if has_progression && scanned_history.is_some() {
        only_blocks.push("progression".into());
    }
    let staged_files: &[(PathBuf, Vec<u8>)] = stage_plan.as_ref().map_or(&[], |s| s.files.as_slice());
    let mut plan = if !only_blocks.is_empty() {
        readme::plan(
            &readme_path,
            &current,
            &readme::Options {
                receipt: &receipt,
                receipt_bytes: &bytes,
                history: scanned_history.as_ref(),
                card: None,
                force: false,
                allow_unpublishable: false,
                waivers: &waivers,
                only: &only_blocks,
                staged: staged_files,
            },
        )?
    } else {
        readme::Plan {
            readme: current.clone(),
            write: Vec::new(),
            remove: Vec::new(),
            report: vec!["no managed numbers/progression block; skipped".into()],
        }
    };
    if let Some(digest) = receipt.recipe.image_digest.as_deref().filter(|d| super::is_digest(d)) {
        let updated = DOCKER_PULL_DIGEST.replace_all(&plan.readme, format!("$1@{digest}"));
        if updated != plan.readme {
            plan.readme = updated.into_owned();
            plan.report.push(format!("updated docker pull digest to {}", &digest[..15.min(digest.len())]));
        }
    }
    // Drawn aside so a spec the history chart refuses does not leave charts or a README half-updated.
    let history_files = stage_history(effective_spec.as_deref(), &effective_results)?;

    if opts.check {
        return check_up_to_date(
            opts,
            &receipt,
            &chart_out,
            &readme_path,
            &current,
            &mut plan,
            stage_plan.as_ref(),
            card_recipe_plan.as_ref(),
            card_cmd.as_deref(),
            card_out_src.as_deref(),
            &charts,
            history_files.as_deref(),
        );
    }

    let verb = if opts.dry_run { "would write" } else { "wrote" };
    let mut lines = stage_lines;
    if let Some((path, _, changed)) = &card_recipe_plan {
        let status = match (opts.dry_run, *changed) {
            (_, false) => "unchanged",
            (true, true) => "would update",
            (false, true) => "updated",
        };
        lines.push(format!("[card-recipe] {status} {}", path.display()));
    }
    if let Some(cmd) = &card_cmd
        && opts.dry_run
    {
        lines.push(format!("[card] would run {cmd}"));
    }
    if charts.is_empty() {
        lines.push("[charts] no decode or prefill chart in this receipt".into());
    }
    for (name, _) in &charts {
        lines.push(format!("[charts] {verb} {}", chart_out.join(name).display()));
    }
    let readme_verb = if opts.dry_run { "would update" } else { "updated" };
    lines.push(format!("[readme] {readme_verb} {}", readme_path.display()));
    for line in &plan.report {
        lines.push(format!("[readme] {line}"));
    }
    match &history_files {
        None => lines.push("[history] skipped (no bench/history-chart.json)".into()),
        Some(files) => {
            for (name, _) in files {
                lines.push(format!("[history] {verb} {}", chart_out.join(name).display()));
            }
        }
    }

    if opts.dry_run {
        lines.push(format!("[lint] would run recipe lint on {}", opts.repo.display()));
        lines.push("[ship] dry-run".into());
        return Ok(Summary { lines, code: 0 });
    }

    // Sync card_recipe before running card_cmd (which reads it); restore on card_cmd failure so the tree stays clean.
    let mut prev_card_recipe: Option<(&PathBuf, Vec<u8>)> = None;
    if let Some((path, merged_bytes, changed)) = &card_recipe_plan
        && *changed
    {
        if card_cmd.is_some()
            && let Ok(orig) = std::fs::read(path)
        {
            prev_card_recipe = Some((path, orig));
        }
        std::fs::write(path, merged_bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    }

    let card_png = match &card_cmd {
        Some(cmd) => match run_card_cmd(&opts.repo, cmd, card_out_src.as_deref()) {
            Ok(bytes) => Some(bytes),
            Err(e) => {
                if let Some((path, orig)) = prev_card_recipe {
                    let _ = std::fs::write(path, orig);
                }
                return Err(e);
            }
        },
        None => None,
    };

    if let Some(planned) = &stage_plan {
        for (p, data) in &planned.files {
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
            }
            std::fs::write(p, data).map_err(|e| format!("{}: {e}", p.display()))?;
        }
        if let Some((hc_path, hc_bytes)) = &planned.history_spec {
            if let Some(parent) = hc_path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
            }
            std::fs::write(hc_path, hc_bytes).map_err(|e| format!("{}: {e}", hc_path.display()))?;
        }
    }

    if let Some(png_bytes) = card_png {
        let card_name = card::file_name(&png_bytes);
        std::fs::create_dir_all(&chart_out).map_err(|e| format!("{}: {e}", chart_out.display()))?;
        let card_dest = chart_out.join(&card_name);
        std::fs::write(&card_dest, &png_bytes).map_err(|e| format!("{}: {e}", card_dest.display()))?;
        lines.push(format!("[card] wrote {}", card_dest.display()));
        for old in remove_stale_cards(&chart_out, &card_name)? {
            lines.push(format!("[card] removed {}", old.display()));
        }
        let updated = CARD_PNG_REF.replace_all(&plan.readme, card_name.as_str());
        let date = render::measured_on(&receipt);
        let updated = CARD_ALT_DATE.replace_all(&updated, format!("${{1}}{date}${{2}}"));
        if updated != plan.readme {
            plan.readme = updated.into_owned();
            lines.push(format!("[card] updated README card reference to {card_name} (measured {date})"));
        }
    }

    let chart_refs: Vec<(&str, &[u8])> =
        charts.iter().chain(history_files.iter().flatten()).map(|(n, b)| (n.as_str(), b.as_slice())).collect();
    let stamped = readme::stamp_chart_cache_busters(&plan.readme, &readme_path, &chart_out, &chart_refs);
    if stamped != plan.readme {
        plan.readme = stamped;
        lines.push("[charts] updated README chart cache-busters".into());
    }

    if !charts.is_empty() || history_files.is_some() {
        std::fs::create_dir_all(&chart_out).map_err(|e| format!("{}: {e}", chart_out.display()))?;
    }
    for (name, bytes) in &charts {
        let path = chart_out.join(name);
        std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    readme::apply(&readme_path, &plan)?;
    if let Some(files) = &history_files {
        for (name, bytes) in files {
            let path = chart_out.join(name);
            std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        }
    }

    let (findings, files, checked) = lint::lint(&opts.repo, &[], &[])?;
    let evidence = match checked {
        Some(s) => format!("evidence: {s}"),
        None => "evidence checks did not run".into(),
    };
    let code = if findings.is_empty() {
        lines.push(format!("[lint] RECIPE_LINT_OK ({files} prose file(s); {evidence})"));
        lines.push("[ship] ok".into());
        0
    } else {
        for finding in &findings {
            lines.push(format!("[lint] {finding}"));
        }
        lines.push(format!("[lint] recipe lint: {} finding(s); {evidence}", findings.len()));
        lines.push("[ship] lint failed".into());
        1
    };
    Ok(Summary { lines, code })
}

fn load_waivers(
    receipt_path: &Path,
    explicit: Option<&Path>,
    receipt: &Receipt,
    receipt_sha256: &str,
) -> Result<Vec<Waiver>, String> {
    let mut out = match explicit {
        Some(path) => {
            if !path.is_file() {
                return Err(format!("--waivers {}: file not found", path.display()));
            }
            waiver::applying_file(path, receipt, receipt_sha256)?
        }
        None => Vec::new(),
    };
    for w in waiver::applying(receipt_path, receipt, receipt_sha256)? {
        if !out.iter().any(|existing| existing.check == w.check) {
            out.push(w);
        }
    }
    let qualify_probe = receipt_path.with_file_name("qualify.json");
    if waiver::sidecar_path(receipt_path) != waiver::sidecar_path(&qualify_probe) {
        for w in waiver::applying(&qualify_probe, receipt, receipt_sha256)? {
            if !out.iter().any(|existing| existing.check == w.check) {
                out.push(w);
            }
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn check_up_to_date(
    opts: &Options,
    receipt: &Receipt,
    chart_out: &Path,
    readme_path: &Path,
    current_readme: &str,
    plan: &mut readme::Plan,
    stage_plan: Option<&StagePlan>,
    card_recipe_plan: Option<&(PathBuf, Vec<u8>, bool)>,
    card_cmd: Option<&str>,
    card_out_src: Option<&Path>,
    charts: &[ChartFile],
    history_files: Option<&[ChartFile]>,
) -> Result<Summary, String> {
    let mut lines = Vec::new();
    let mut stale: Vec<PathBuf> = Vec::new();

    if let Some(planned) = stage_plan {
        for (path, expected) in &planned.files {
            if !bytes_match(path, expected)? {
                stale.push(path.clone());
            }
        }
        if let Some((hc_path, expected)) = &planned.history_spec
            && !bytes_match(hc_path, expected)?
        {
            stale.push(hc_path.clone());
        }
    }

    if let Some((path, _, changed)) = card_recipe_plan
        && *changed
    {
        stale.push(path.clone());
    }

    if let Some(cmd) = card_cmd {
        let png_bytes = run_card_cmd(&opts.repo, cmd, card_out_src)?;
        let card_name = card::file_name(&png_bytes);
        let card_dest = chart_out.join(&card_name);
        if !bytes_match(&card_dest, &png_bytes)? {
            stale.push(card_dest);
        }
        if chart_out.is_dir() {
            for old in stale_card_paths(chart_out, &card_name)? {
                stale.push(old);
            }
        }
        let updated = CARD_PNG_REF.replace_all(&plan.readme, card_name.as_str());
        let date = render::measured_on(receipt);
        let updated = CARD_ALT_DATE.replace_all(&updated, format!("${{1}}{date}${{2}}"));
        if updated != plan.readme {
            plan.readme = updated.into_owned();
        }
    }

    for (name, expected) in charts {
        let path = chart_out.join(name);
        if !bytes_match(&path, expected)? {
            stale.push(path);
        }
    }

    let chart_refs: Vec<(&str, &[u8])> =
        charts.iter().chain(history_files.iter().copied().flatten()).map(|(n, b)| (n.as_str(), b.as_slice())).collect();
    let stamped = readme::stamp_chart_cache_busters(&plan.readme, readme_path, chart_out, &chart_refs);
    if stamped != plan.readme {
        plan.readme = stamped;
    }

    if current_readme.as_bytes() != plan.readme.as_bytes() {
        stale.push(readme_path.to_path_buf());
    }

    if let Some(files) = history_files {
        for (name, expected) in files {
            let path = chart_out.join(name);
            if !bytes_match(&path, expected)? {
                stale.push(path);
            }
        }
    }

    for path in &stale {
        lines.push(format!("[check] stale {}", path.display()));
    }

    let (findings, files, checked) = lint::lint(&opts.repo, &[], &[])?;
    let evidence = match checked {
        Some(s) => format!("evidence: {s}"),
        None => "evidence checks did not run".into(),
    };
    if findings.is_empty() {
        lines.push(format!("[lint] RECIPE_LINT_OK ({files} prose file(s); {evidence})"));
    } else {
        for finding in &findings {
            lines.push(format!("[lint] {finding}"));
        }
        lines.push(format!("[lint] recipe lint: {} finding(s); {evidence}", findings.len()));
    }

    if stale.is_empty() && findings.is_empty() {
        lines.push("[ship] check ok".into());
        Ok(Summary { lines, code: 0 })
    } else {
        lines.push("[ship] check failed".into());
        Ok(Summary { lines, code: 1 })
    }
}

fn bytes_match(path: &Path, expected: &[u8]) -> Result<bool, String> {
    match std::fs::read(path) {
        Ok(actual) => Ok(actual == expected),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn resolve_config_path(repo: &Path, path: PathBuf, field: &str) -> Result<PathBuf, String> {
    if path.is_absolute()
        || path.components().any(|c| {
            matches!(
                c,
                std::path::Component::ParentDir | std::path::Component::RootDir | std::path::Component::Prefix(_)
            )
        })
    {
        return Err(format!("ship.json `{field}` ({}) must be a relative path inside the repository", path.display()));
    }
    let mut walk = repo.to_path_buf();
    for comp in path.components() {
        walk.push(comp);
        if let Ok(meta) = std::fs::symlink_metadata(&walk)
            && meta.file_type().is_symlink()
        {
            return Err(format!("ship.json `{field}` ({}) traverses a symlink at {}", path.display(), walk.display()));
        }
    }
    Ok(repo.join(path))
}

fn load_config(opts: &Options) -> Result<ShipConfig, String> {
    let path = match &opts.config {
        Some(p) => {
            if !p.is_file() {
                return Err(format!("{}: ship config not found", p.display()));
            }
            p.clone()
        }
        None => {
            let default = opts.repo.join("bench/ship.json");
            if !default.is_file() {
                return Ok(ShipConfig::default());
            }
            default
        }
    };
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

struct StagePlan {
    files: Vec<(PathBuf, Vec<u8>)>,
    qualify_bytes: Vec<u8>,
    kl_value: Option<serde_json::Value>,
    history_spec: Option<(PathBuf, Vec<u8>)>,
    waivers: Vec<Waiver>,
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dst).map_err(|e| format!("{}: {e}", dst.display()))?;
    for entry in std::fs::read_dir(src).map_err(|e| format!("{}: {e}", src.display()))? {
        let entry = entry.map_err(|e| format!("{}: {e}", src.display()))?;
        let path = entry.path();
        let target = dst.join(entry.file_name());
        let ty = entry.file_type().map_err(|e| format!("{}: {e}", path.display()))?;
        if ty.is_dir() {
            copy_dir_recursive(&path, &target)?;
        } else if ty.is_file() {
            std::fs::copy(&path, &target).map_err(|e| format!("{}: {e}", path.display()))?;
        }
    }
    Ok(())
}

/// Mirror `results` and apply any staged files and updated history spec inside a temporary directory so planning,
/// `--dry-run`, and `--check` see the post-stage tree without mutating the repository.
fn build_stage_overlay(
    results: &Path,
    spec: Option<&Path>,
    stage_plan: Option<&StagePlan>,
) -> Result<(Option<tempfile::TempDir>, PathBuf, Option<PathBuf>), String> {
    let Some(planned) = stage_plan else {
        return Ok((None, results.to_path_buf(), spec.map(Path::to_path_buf)));
    };
    let tmp = tempfile::tempdir().map_err(|e| format!("stage overlay: {e}"))?;
    let overlay_results = tmp.path().join("results");
    if results.is_dir() {
        copy_dir_recursive(results, &overlay_results)?;
    } else {
        std::fs::create_dir_all(&overlay_results).map_err(|e| format!("{}: {e}", overlay_results.display()))?;
    }
    for (p, data) in &planned.files {
        if let Ok(rel) = p.strip_prefix(results) {
            let dest = overlay_results.join(rel);
            if let Some(parent) = dest.parent() {
                std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
            }
            std::fs::write(&dest, data).map_err(|e| format!("{}: {e}", dest.display()))?;
        }
    }
    let overlay_spec = match (&planned.history_spec, spec) {
        (Some((_, hc_bytes)), _) => {
            let p = tmp.path().join("history-chart.json");
            std::fs::write(&p, hc_bytes).map_err(|e| format!("{}: {e}", p.display()))?;
            Some(p)
        }
        (None, Some(s)) => Some(s.to_path_buf()),
        (None, None) => None,
    };
    Ok((Some(tmp), overlay_results, overlay_spec))
}

fn sanitize_string(mut s: String, extra: &[(String, String)]) -> String {
    s = LAUNCHER_PATH_RE.replace_all(&s, "scripts/serve.sh").into_owned();
    s = BOOT_LOG_PATH_RE.replace_all(&s, "boot.log").into_owned();
    for (from, to) in extra {
        if !from.is_empty() {
            s = s.replace(from.as_str(), to.as_str());
        }
    }
    s
}

fn sanitize_json_value(v: serde_json::Value, extra: &[(String, String)]) -> serde_json::Value {
    match v {
        serde_json::Value::String(s) => serde_json::Value::String(sanitize_string(s, extra)),
        serde_json::Value::Array(arr) => {
            serde_json::Value::Array(arr.into_iter().map(|x| sanitize_json_value(x, extra)).collect())
        }
        serde_json::Value::Object(map) => {
            serde_json::Value::Object(map.into_iter().map(|(k, val)| (k, sanitize_json_value(val, extra))).collect())
        }
        other => other,
    }
}

fn load_kl_value(kl_opt: Option<&Path>, receipt_path: &Path) -> Result<Option<serde_json::Value>, String> {
    let candidate = match kl_opt {
        Some(p) => Some(p.to_path_buf()),
        None => {
            let sibling = receipt_path.with_file_name("kl.json");
            if sibling.is_file() { Some(sibling) } else { None }
        }
    };
    let Some(path) = candidate else { return Ok(None) };
    let raw = std::fs::read(&path).map_err(|e| format!("--kl {}: {e}", path.display()))?;
    let val: serde_json::Value = serde_json::from_slice(&raw).map_err(|e| format!("--kl {}: {e}", path.display()))?;
    Ok(Some(val))
}

fn plan_stage(
    opts: &Options,
    stage_abs: &Path,
    spec_path: Option<&Path>,
    results_dir: &Path,
) -> Result<StagePlan, String> {
    let raw_q = std::fs::read(&opts.receipt).map_err(|e| format!("{}: {e}", opts.receipt.display()))?;
    let source_sha = hex::encode(Sha256::digest(&raw_q));
    let source_receipt: Receipt =
        serde_json::from_slice(&raw_q).map_err(|e| format!("{}: {e}", opts.receipt.display()))?;
    let source_waivers = load_waivers(&opts.receipt, opts.waivers.as_deref(), &source_receipt, &source_sha)?;

    let mut q_val: serde_json::Value =
        serde_json::from_slice(&raw_q).map_err(|e| format!("{}: {e}", opts.receipt.display()))?;
    q_val = sanitize_json_value(q_val, &opts.sanitize);
    if let Some(rec) = q_val.get_mut("recipe").and_then(serde_json::Value::as_object_mut) {
        if let Some(img) = &opts.image_ref {
            rec.insert("image".into(), serde_json::Value::String(img.clone()));
        }
        if let Some(rel) = &opts.release_label {
            rec.insert("release".into(), serde_json::Value::String(rel.clone()));
        }
        if let Some(desc) = &opts.release_desc {
            rec.insert("description".into(), serde_json::Value::String(desc.clone()));
        }
    }
    let mut qualify_bytes = serde_json::to_vec_pretty(&q_val).map_err(|e| format!("stage qualify: {e}"))?;
    qualify_bytes.push(b'\n');
    let qualify_sha = hex::encode(Sha256::digest(&qualify_bytes));

    let mut files = vec![(stage_abs.join("qualify.json"), qualify_bytes.clone())];

    let staged_waivers: Vec<Waiver> = source_waivers
        .into_iter()
        .map(|mut w| {
            w.receipt_sha256 = qualify_sha.clone();
            w.reason = sanitize_string(w.reason, &opts.sanitize);
            w
        })
        .collect();
    if !staged_waivers.is_empty() {
        let wf = waiver::WaiverFile { schema: waiver::WAIVERS_SCHEMA.into(), waivers: staged_waivers.clone() };
        let mut w_bytes = serde_json::to_vec_pretty(&wf).map_err(|e| format!("stage waivers: {e}"))?;
        w_bytes.push(b'\n');
        files.push((stage_abs.join("qualify.waivers.json"), w_bytes));
    }

    let src_gate = opts.receipt.with_file_name("gate.json");
    if src_gate.is_file() {
        let raw_g = std::fs::read(&src_gate).map_err(|e| format!("{}: {e}", src_gate.display()))?;
        let g_val: serde_json::Value =
            serde_json::from_slice(&raw_g).map_err(|e| format!("{}: {e}", src_gate.display()))?;
        let g_clean = sanitize_json_value(g_val, &opts.sanitize);
        let mut g_bytes = serde_json::to_vec_pretty(&g_clean).map_err(|e| format!("stage gate: {e}"))?;
        g_bytes.push(b'\n');
        files.push((stage_abs.join("gate.json"), g_bytes));
    }

    let kl_value = match load_kl_value(opts.kl_report.as_deref(), &opts.receipt)? {
        Some(v) => {
            let clean = sanitize_json_value(v, &opts.sanitize);
            let mut k_bytes = serde_json::to_vec_pretty(&clean).map_err(|e| format!("stage kl: {e}"))?;
            k_bytes.push(b'\n');
            files.push((stage_abs.join("kl.json"), k_bytes));
            Some(clean)
        }
        None => None,
    };

    if let Some(pub_path) = &opts.publish_record {
        let raw_p = std::fs::read(pub_path).map_err(|e| format!("--publish-record {}: {e}", pub_path.display()))?;
        let p_val: serde_json::Value =
            serde_json::from_slice(&raw_p).map_err(|e| format!("--publish-record {}: {e}", pub_path.display()))?;
        let p_clean = sanitize_json_value(p_val, &opts.sanitize);
        let mut p_bytes = serde_json::to_vec_pretty(&p_clean).map_err(|e| format!("stage publish: {e}"))?;
        p_bytes.push(b'\n');
        files.push((stage_abs.join("publish.json"), p_bytes));
    }

    let history_spec = if let Some(hc_path) = spec_path
        && let Ok(rel_from_results) = stage_abs.strip_prefix(results_dir)
    {
        let raw_hc = std::fs::read(hc_path).map_err(|e| format!("{}: {e}", hc_path.display()))?;
        let mut hc: serde_json::Value =
            serde_json::from_slice(&raw_hc).map_err(|e| format!("{}: {e}", hc_path.display()))?;
        let src_key = format!("{}/qualify.json", rel_from_results.to_string_lossy().replace('\\', "/"));
        let label = opts
            .chart_label
            .clone()
            .or_else(|| opts.release_label.clone())
            .or_else(|| q_val.pointer("/recipe/release").and_then(serde_json::Value::as_str).map(str::to_string))
            .unwrap_or_else(|| rel_from_results.to_string_lossy().into_owned());
        let mut entry = serde_json::json!({
            "source": src_key,
            "label": label,
            "sha256": format!("sha256:{qualify_sha}"),
        });
        if let Some(kl_mean) = kl_value.as_ref().and_then(|k| k.get("mean_kl")).and_then(serde_json::Value::as_f64) {
            let rounded = (kl_mean * 10000.0).round() / 10000.0;
            entry["kl_nats"] = serde_json::json!(rounded);
        }
        if let Some(arr) = hc.get_mut("releases").and_then(serde_json::Value::as_array_mut) {
            if let Some(slot) =
                arr.iter_mut().find(|r| r.get("source").and_then(serde_json::Value::as_str) == Some(&src_key))
            {
                *slot = entry;
            } else {
                arr.push(entry);
            }
        }
        let mut hc_bytes = serde_json::to_vec_pretty(&hc).map_err(|e| format!("stage history-chart: {e}"))?;
        hc_bytes.push(b'\n');
        Some((hc_path.to_path_buf(), hc_bytes))
    } else {
        None
    };

    Ok(StagePlan { files, qualify_bytes, kl_value, history_spec, waivers: staged_waivers })
}

fn plan_card_recipe(
    path: &Path,
    receipt: &Receipt,
    receipt_bytes: &[u8],
    kl_value: Option<&serde_json::Value>,
    results_rel: Option<&str>,
) -> Result<(PathBuf, Vec<u8>, bool), String> {
    let existing_bytes = std::fs::read(path).map_err(|e| format!("--card-recipe {}: {e}", path.display()))?;
    let existing: serde_json::Value =
        serde_json::from_slice(&existing_bytes).map_err(|e| format!("--card-recipe {}: {e}", path.display()))?;
    let card = card_data::data(receipt, receipt_bytes)
        .map_err(|e| format!("--card-recipe {}: {e}", path.display()))?
        .ok_or_else(|| {
        format!("--card-recipe {}: card data comes from a qualify receipt, not mode {}", path.display(), receipt.mode)
    })?;
    let ctx = card_data::CardContext { kl: kl_value, results_rel };
    let merged = card_data::merge_with_context(existing, &card, receipt, &ctx)
        .map_err(|e| format!("--card-recipe {}: {e}", path.display()))?;
    let mut merged_bytes = serde_json::to_vec_pretty(&merged).map_err(|e| format!("--card-recipe: {e}"))?;
    merged_bytes.push(b'\n');
    let changed = merged_bytes != existing_bytes;
    Ok((path.to_path_buf(), merged_bytes, changed))
}

/// Wall-clock limit for an external `--card-cmd` shell renderer.
const CARD_CMD_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

/// Substitutes `{card_out}` placeholders with `"$SONDE_CARD_OUT"` (or `${SONDE_CARD_OUT}` when already inside double
/// quotes) so paths with spaces or shell metacharacters stay safely quoted.
fn expand_card_cmd(cmd: &str) -> String {
    let mut out = String::with_capacity(cmd.len() + 16);
    let bytes = cmd.as_bytes();
    let mut i = 0;
    let mut in_double = false;
    let mut in_single = false;
    while i < bytes.len() {
        let rest = &cmd[i..];
        if !in_double && !in_single && (rest.starts_with("\"{card_out}\"") || rest.starts_with("'{card_out}'")) {
            out.push_str("\"$SONDE_CARD_OUT\"");
            i += 12;
            continue;
        }
        if !in_single && rest.starts_with("{card_out}") {
            if in_double {
                out.push_str("${SONDE_CARD_OUT}");
            } else {
                out.push_str("\"$SONDE_CARD_OUT\"");
            }
            i += 10;
            continue;
        }
        let ch = rest.chars().next().expect("non-empty");
        if ch == '\\' && !in_single && i + 1 < bytes.len() {
            let next = cmd[i + 1..].chars().next().expect("next char");
            out.push(ch);
            out.push(next);
            i += 1 + next.len_utf8();
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
        } else if ch == '\'' && !in_double {
            in_single = !in_single;
        }
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn run_card_cmd(repo: &Path, cmd: &str, out_src: Option<&Path>) -> Result<Vec<u8>, String> {
    run_card_cmd_with_timeout(repo, cmd, out_src, CARD_CMD_TIMEOUT)
}

fn run_card_cmd_with_timeout(
    repo: &Path,
    cmd: &str,
    out_src: Option<&Path>,
    timeout: std::time::Duration,
) -> Result<Vec<u8>, String> {
    let _tmp = match out_src {
        Some(_) => None,
        None => Some(tempfile::tempdir().map_err(|e| format!("card-cmd tempdir: {e}"))?),
    };
    let src_path = match out_src {
        Some(p) => p.to_path_buf(),
        None => _tmp.as_ref().expect("created above").path().join("card.png"),
    };
    let raw_out = src_path.to_string_lossy();
    let expanded = expand_card_cmd(cmd);
    let mut cmd_builder = Command::new("sh");
    cmd_builder
        .arg("-c")
        .arg(&expanded)
        .env("SONDE_CARD_OUT", raw_out.as_ref())
        .current_dir(repo)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        // Isolate in its own process group so timeout cleanup terminates grandchildren too (e.g. headless browsers).
        cmd_builder.process_group(0);
    }
    let mut child = cmd_builder.spawn().map_err(|e| format!("--card-cmd: {e}"))?;
    // Drain stderr concurrently so noisy commands (>64 KiB) never deadlock on a full OS pipe buffer.
    let stderr_handle = child.stderr.take().map(|mut err| {
        std::thread::spawn(move || {
            use std::io::Read as _;
            let mut kept = Vec::new();
            let _ = (&mut err).take(64 * 1024).read_to_end(&mut kept);
            let _ = std::io::copy(&mut err, &mut std::io::sink());
            String::from_utf8_lossy(&kept).into_owned()
        })
    });
    let deadline = std::time::Instant::now() + timeout;
    let status = loop {
        match child.try_wait().map_err(|e| format!("--card-cmd: {e}"))? {
            Some(status) => break status,
            None if std::time::Instant::now() >= deadline => {
                #[cfg(unix)]
                {
                    let pgid = child.id() as libc::pid_t;
                    // SAFETY: `child` was spawned with `process_group(0)` and has not been reaped yet; guarding
                    // `pgid > 1 && pgid != own` guarantees we never signal init or our own process group.
                    unsafe {
                        let own = libc::getpgrp();
                        if pgid > 1 && pgid != own {
                            libc::kill(-pgid, libc::SIGKILL);
                        }
                    }
                }
                let _ = child.kill();
                let _ = child.wait();
                if let Some(h) = stderr_handle {
                    let _ = h.join();
                }
                return Err(format!("--card-cmd timed out after {} s", timeout.as_secs_f64()));
            }
            None => std::thread::sleep(std::time::Duration::from_millis(20)),
        }
    };
    let stderr = stderr_handle.and_then(|h| h.join().ok()).unwrap_or_default();
    if !status.success() {
        return Err(format!("--card-cmd exited with {status}: {}", stderr.trim()));
    }
    let png = std::fs::read(&src_path).map_err(|e| format!("--card-cmd output {}: {e}", src_path.display()))?;
    if !png.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Err(format!("--card-cmd output {} is not a PNG file", src_path.display()));
    }
    Ok(png)
}

fn stale_card_paths(chart_out: &Path, keep: &str) -> Result<Vec<PathBuf>, String> {
    let mut stale = Vec::new();
    let entries = std::fs::read_dir(chart_out).map_err(|e| format!("{}: {e}", chart_out.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("{}: {e}", chart_out.display()))?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if name.starts_with("recipe-card-") && name.ends_with(".png") && name != keep {
            let path = entry.path();
            if path.is_file() {
                stale.push(path);
            }
        }
    }
    stale.sort();
    Ok(stale)
}

fn remove_stale_cards(chart_out: &Path, keep: &str) -> Result<Vec<PathBuf>, String> {
    let removed = stale_card_paths(chart_out, keep)?;
    for path in &removed {
        std::fs::remove_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(removed)
}

fn resolve_spec(repo: &Path, spec_override: Option<&Path>) -> Result<Option<PathBuf>, String> {
    if let Some(path) = spec_override {
        if !path.is_file() {
            return Err(format!("{}: history spec not found", path.display()));
        }
        return Ok(Some(path.to_path_buf()));
    }
    let default = repo.join("bench/history-chart.json");
    if default.is_file() { Ok(Some(default)) } else { Ok(None) }
}

fn check_managed_blocks(readme: &str) -> Result<(bool, bool), String> {
    let found = blocks::parse(readme).map_err(|errs| {
        errs.iter().map(|e| format!("line {}: {}", e.line, e.message)).collect::<Vec<_>>().join("; ")
    })?;
    let has_numbers = match found.iter().find(|b| b.name == "numbers") {
        Some(numbers) => {
            if numbers.attr(blocks::RECEIPT_ATTR).is_none() {
                return Err("the numbers block has no receipt= path, so its hash cannot be verified".into());
            }
            true
        }
        None => false,
    };
    let has_progression = found.iter().any(|b| b.name == "progression");
    Ok((has_numbers, has_progression))
}

fn load_noise_bands(spec: Option<&Path>) -> charts::NoiseBands {
    let Some(path) = spec else { return charts::NoiseBands::default() };
    let Ok(bytes) = std::fs::read(path) else { return charts::NoiseBands::default() };
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes) else { return charts::NoiseBands::default() };
    charts::NoiseBands {
        decode_pct: val.get("floor_noise_pct").and_then(serde_json::Value::as_f64).filter(|v| *v > 0.0),
        prefill_pct: val.get("prefill_noise_pct").and_then(serde_json::Value::as_f64).filter(|v| *v > 0.0),
    }
}

fn decode_prefill(receipt: &Receipt, bytes: &[u8], theme: ShipTheme, bands: &charts::NoiseBands) -> Vec<ChartFile> {
    let stamp = render::Stamp::of(TOOL_BUILD, bytes);
    let choice = match theme {
        ShipTheme::Light => ThemeChoice::Light,
        ShipTheme::Dark | ShipTheme::Both => ThemeChoice::Dark,
    };
    charts::all_with_bands(receipt, choice, &stamp, bands)
        .into_iter()
        .filter(|(name, _)| match theme {
            ShipTheme::Both => is_decode_or_prefill(name),
            ShipTheme::Dark | ShipTheme::Light => name == "decode.svg" || name == "prefill.svg",
        })
        .map(|(name, svg)| (name, svg.into_bytes()))
        .collect()
}

fn is_decode_or_prefill(name: &str) -> bool {
    let stem = name.strip_suffix(".svg").unwrap_or(name);
    let stem = stem.strip_suffix("-light").or_else(|| stem.strip_suffix("-dark")).unwrap_or(stem);
    stem == "decode" || stem == "prefill"
}

fn stage_history(spec: Option<&Path>, results: &Path) -> Result<Option<Vec<ChartFile>>, String> {
    let Some(spec) = spec else { return Ok(None) };
    if !results.is_dir() {
        return Err(format!("{}: results directory not found", results.display()));
    }
    let scanned = history::scan(results).map_err(|e| format!("history: {e}"))?;
    let tmp = tempfile::tempdir().map_err(|e| format!("history chart: {e}"))?;
    render::history_chart::write(results, &scanned, Some(spec), tmp.path())
        .map_err(|e| format!("history chart: {e:#}"))?;
    let mut files = Vec::with_capacity(HISTORY_CHARTS.len());
    for name in HISTORY_CHARTS {
        let bytes = std::fs::read(tmp.path().join(name)).map_err(|e| format!("history chart: {name}: {e}"))?;
        files.push((name.to_string(), bytes));
    }
    Ok(Some(files))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use sha2::{Digest, Sha256};

    const RECEIPT: &str = include_str!("../../tests/fixtures/sample_receipt.json");

    fn fixture(history: bool) -> (tempfile::TempDir, Options) {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp.path().to_path_buf();
        std::fs::create_dir_all(repo.join("bench/results")).unwrap();
        std::fs::write(repo.join("bench/receipt.json"), RECEIPT).unwrap();
        std::fs::write(repo.join("bench/results/qualify.json"), RECEIPT).unwrap();
        std::fs::write(repo.join("README.md"), readme()).unwrap();
        if history {
            let spec = r#"{"title":"Serving history","releases":[{"source":"qualify.json","label":"Example"}]}"#;
            std::fs::write(repo.join("bench/history-chart.json"), spec).unwrap();
        }
        let opts = Options {
            repo: repo.clone(),
            receipt: repo.join("bench/receipt.json"),
            config: None,
            history_spec: None,
            readme: None,
            chart_out: None,
            results_dir: None,
            card_recipe: None,
            card_cmd: None,
            allow_config_cmd: false,
            card_out_src: None,
            theme: None,
            stage_dir: None,
            kl_report: None,
            publish_record: None,
            waivers: None,
            chart_label: None,
            image_ref: None,
            release_label: None,
            release_desc: None,
            sanitize: Vec::new(),
            dry_run: false,
            check: false,
        };
        (tmp, opts)
    }

    fn readme() -> &'static str {
        "# Example recipe\n\
         \n\
         The decode chart for this image.\n\
         \n\
         ![Decode throughput](docs/img/decode.svg)\n\
         \n\
         <!-- sonde-llm:numbers:start receipt=bench/receipt.json -->\n\
         Kept until ship rewrites this block.\n\
         <!-- sonde-llm:numbers:end -->\n"
    }

    fn joined(summary: &Summary) -> String {
        summary.lines.join("\n")
    }

    #[test]
    fn dry_run_reports_the_writes_and_leaves_the_tree_alone() {
        let (_tmp, mut opts) = fixture(true);
        opts.dry_run = true;
        let before = std::fs::read_to_string(opts.repo.join("README.md")).unwrap();
        let summary = ship(&opts).unwrap();
        assert_eq!(summary.code, 0, "{}", joined(&summary));
        let text = joined(&summary);
        assert!(text.contains("[charts] would write") && text.contains("decode.svg"), "{text}");
        assert!(text.contains("prefill.svg") && text.contains("release-history.svg"), "{text}");
        assert!(text.contains("[readme] would update") && text.contains("numbers: receipt"), "{text}");
        assert!(text.contains("[lint] would run recipe lint"));
        assert!(text.ends_with("[ship] dry-run"), "{text}");
        assert!(!text.contains("ttft.svg"), "{text}");
        assert_eq!(std::fs::read_to_string(opts.repo.join("README.md")).unwrap(), before);
        assert!(!opts.repo.join("docs/img").exists());
    }

    #[test]
    fn ship_writes_charts_numbers_and_history_then_lints_clean() {
        let (_tmp, opts) = fixture(true);
        let summary = ship(&opts).unwrap();
        assert_eq!(summary.code, 0, "{}", joined(&summary));
        let text = joined(&summary);
        assert!(text.contains("[charts] wrote") && text.contains("[ship] ok"), "{text}");
        assert!(text.contains("RECIPE_LINT_OK"), "{text}");
        let img = opts.repo.join("docs/img");
        assert!(img.join("decode.svg").is_file());
        assert!(img.join("decode-light.svg").is_file());
        assert!(img.join("prefill.svg").is_file());
        assert!(img.join("release-history.svg").is_file());
        assert!(img.join("release-history-wide.svg").is_file());
        assert!(img.join("release-history-wide.png").is_file());
        assert!(!img.join("ttft.svg").exists());
        let sha = hex::encode(Sha256::digest(RECEIPT.as_bytes()));
        let svg = std::fs::read_to_string(img.join("decode.svg")).unwrap();
        assert!(svg.contains(&format!("sha256:{sha}")), "chart stamp does not name the receipt");
        let readme = std::fs::read_to_string(opts.repo.join("README.md")).unwrap();
        assert!(readme.contains("variant=base"));
        assert!(readme.contains("receipt=bench/receipt.json"));
        assert!(readme.contains(&format!("receipt sha256 `{}`", &sha[..8])), "{readme}");
        let decode_sha8 = &hex::encode(Sha256::digest(svg.as_bytes()))[..8];
        assert!(readme.contains(&format!("docs/img/decode.svg?v={decode_sha8})")), "{readme}");
        assert!(!readme.contains("Kept until ship"));
        let again = ship(&opts).unwrap();
        assert_eq!(again.code, 0, "{}", joined(&again));
        assert_eq!(std::fs::read(img.join("decode.svg")).unwrap(), svg.into_bytes());
        assert_eq!(std::fs::read_to_string(opts.repo.join("README.md")).unwrap(), readme);

        // --check passes when cache-busters match, and flags README.md as stale when ?v= drifts.
        let mut check_opts = opts.clone();
        check_opts.check = true;
        let ok = ship(&check_opts).unwrap();
        assert_eq!(ok.code, 0, "{}", joined(&ok));
        let stale_readme = readme.replace(&format!("?v={decode_sha8}"), "?v=00000000");
        std::fs::write(opts.repo.join("README.md"), stale_readme).unwrap();
        let bad = ship(&check_opts).unwrap();
        assert_eq!(bad.code, 1, "{}", joined(&bad));
        assert!(joined(&bad).contains("[check] stale") && joined(&bad).contains("README.md"), "{}", joined(&bad));
    }

    #[test]
    fn a_missing_history_spec_skips_the_chart_and_lint_failure_still_publishes() {
        let (_tmp, opts) = fixture(false);
        let summary = ship(&opts).unwrap();
        assert_eq!(summary.code, 0, "{}", joined(&summary));
        assert!(joined(&summary).contains("[history] skipped"), "{}", joined(&summary));
        assert!(!opts.repo.join("docs/img/release-history.svg").exists());

        let readme = opts.repo.join("README.md");
        let mut text = std::fs::read_to_string(&readme).unwrap();
        text.push_str("\nA robust line.\n");
        std::fs::write(&readme, text).unwrap();
        let summary = ship(&opts).unwrap();
        assert_eq!(summary.code, 1, "{}", joined(&summary));
        let text = joined(&summary);
        assert!(text.contains("mannered word") && text.contains("[ship] lint failed"), "{text}");
        assert!(opts.repo.join("docs/img/decode.svg").is_file());
        assert!(std::fs::read_to_string(&readme).unwrap().contains("receipt sha256"));
    }

    #[test]
    fn a_receipt_that_is_not_the_declared_file_writes_nothing() {
        let (_tmp, mut opts) = fixture(false);
        let mut value: serde_json::Value = serde_json::from_str(RECEIPT).unwrap();
        value["created_utc"] = json!("2026-12-04T09:00:00Z");
        let other = opts.repo.join("bench/other.json");
        std::fs::write(&other, serde_json::to_vec_pretty(&value).unwrap()).unwrap();
        opts.receipt = other;
        let err = ship(&opts).unwrap_err();
        assert!(err.contains("is not the receipt given"), "{err}");
        assert!(!opts.repo.join("docs/img").exists());
        assert!(std::fs::read_to_string(opts.repo.join("README.md")).unwrap().contains("Kept until ship"));
    }

    #[test]
    fn an_explicit_missing_spec_is_an_error() {
        let (_tmp, mut opts) = fixture(false);
        opts.history_spec = Some(opts.repo.join("bench/missing.json"));
        let err = ship(&opts).unwrap_err();
        assert!(err.contains("history spec not found"), "{err}");
        assert!(!opts.repo.join("docs/img").exists());
    }

    const CARD_RECIPE: &str = include_str!("../../tests/fixtures/render/card_recipe.json");

    /// Minimal valid 1x1 PNG bytes for testing external card commands.
    fn tiny_png() -> Vec<u8> {
        let mut pixmap = resvg::tiny_skia::Pixmap::new(1, 1).unwrap();
        pixmap.fill(resvg::tiny_skia::Color::from_rgba8(20, 27, 38, 255));
        pixmap.encode_png().unwrap()
    }

    #[test]
    fn card_recipe_syncs_measured_fields_and_dry_run_leaves_it_untouched() {
        let (_tmp, mut opts) = fixture(false);
        let recipe_path = opts.repo.join("card-recipe.json");
        std::fs::write(&recipe_path, CARD_RECIPE).unwrap();
        opts.card_recipe = Some(recipe_path.clone());

        opts.dry_run = true;
        let summary = ship(&opts).unwrap();
        assert_eq!(summary.code, 0, "{}", joined(&summary));
        assert!(joined(&summary).contains("[card-recipe] would update"), "{}", joined(&summary));
        assert_eq!(std::fs::read_to_string(&recipe_path).unwrap(), CARD_RECIPE);

        opts.dry_run = false;
        let summary = ship(&opts).unwrap();
        assert_eq!(summary.code, 0, "{}", joined(&summary));
        assert!(joined(&summary).contains("[card-recipe] updated"), "{}", joined(&summary));
        let updated: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&recipe_path).unwrap()).unwrap();
        let sha = hex::encode(Sha256::digest(RECEIPT.as_bytes()));
        assert_eq!(updated["provenance"]["receiptSha256"], json!(sha));
        assert_eq!(updated["many"]["agents"], json!(8));
        assert_eq!(updated["many"]["sum"], json!(331.7));
        assert_eq!(updated["one"]["rate"], json!(88.4));
        // Non-measured keys are preserved.
        assert_eq!(updated["provenance"]["sourceRun"], json!("kept run"));
    }

    #[test]
    fn card_cmd_hashes_png_removes_stale_card_and_updates_readme() {
        let (_tmp, mut opts) = fixture(false);
        let png = tiny_png();
        let expected_name = card::file_name(&png);
        let src_png = opts.repo.join("out/rendered.png");
        std::fs::create_dir_all(src_png.parent().unwrap()).unwrap();
        std::fs::write(&src_png, &png).unwrap();

        let img_dir = opts.repo.join("docs/img");
        std::fs::create_dir_all(&img_dir).unwrap();
        let old_card = img_dir.join("recipe-card-00000000.png");
        std::fs::write(&old_card, b"stale").unwrap();

        let readme_path = opts.repo.join("README.md");
        let with_card = format!(
            "![Recipe card](docs/img/recipe-card-00000000.png)\n\n{}",
            std::fs::read_to_string(&readme_path).unwrap()
        );
        std::fs::write(&readme_path, with_card).unwrap();

        opts.card_cmd = Some("true".into());
        opts.card_out_src = Some(src_png);

        let summary = ship(&opts).unwrap();
        assert_eq!(summary.code, 0, "{}", joined(&summary));
        let text = joined(&summary);
        assert!(text.contains(&expected_name), "{text}");
        assert!(text.contains("RECIPE_LINT_OK"), "{text}");
        assert!(img_dir.join(&expected_name).is_file());
        assert!(!old_card.exists());
        let readme = std::fs::read_to_string(&readme_path).unwrap();
        assert!(readme.contains(&format!("docs/img/{expected_name}")), "{readme}");
        assert!(!readme.contains("recipe-card-00000000.png"), "{readme}");
    }

    #[test]
    fn ship_json_provides_defaults_and_cli_flags_override() {
        let (_tmp, mut opts) = fixture(false);
        let recipe_path = opts.repo.join("card-recipe.json");
        std::fs::write(&recipe_path, CARD_RECIPE).unwrap();
        std::fs::write(opts.repo.join("bench/ship.json"), r#"{"card_recipe":"card-recipe.json","theme":"dark"}"#)
            .unwrap();

        let summary = ship(&opts).unwrap();
        assert_eq!(summary.code, 0, "{}", joined(&summary));
        assert!(joined(&summary).contains("[card-recipe] updated"), "{}", joined(&summary));
        let img = opts.repo.join("docs/img");
        assert!(img.join("decode.svg").is_file());
        assert!(!img.join("decode-light.svg").exists(), "theme=dark should not emit decode-light.svg");
        assert!(std::fs::read_to_string(img.join("decode.svg")).unwrap().contains(render::DARK.surface));

        // CLI --theme light overrides ship.json's theme=dark.
        opts.theme = Some(ShipTheme::Light);
        let summary = ship(&opts).unwrap();
        assert_eq!(summary.code, 0, "{}", joined(&summary));
        let decode_svg = std::fs::read_to_string(img.join("decode.svg")).unwrap();
        assert!(decode_svg.contains(render::LIGHT.surface), "CLI --theme light must override ship.json");
    }

    #[test]
    fn check_passes_when_up_to_date_and_fails_on_stale_artifacts() {
        let (_tmp, mut opts) = fixture(true);
        let recipe_path = opts.repo.join("card-recipe.json");
        std::fs::write(&recipe_path, CARD_RECIPE).unwrap();
        opts.card_recipe = Some(recipe_path.clone());

        // Before ship: --check fails and writes nothing.
        opts.check = true;
        let summary = ship(&opts).unwrap();
        assert_eq!(summary.code, 1, "{}", joined(&summary));
        assert!(joined(&summary).contains("[check] stale"), "{}", joined(&summary));
        assert!(!opts.repo.join("docs/img").exists());
        assert_eq!(std::fs::read_to_string(&recipe_path).unwrap(), CARD_RECIPE);

        // Ship everything.
        opts.check = false;
        let summary = ship(&opts).unwrap();
        assert_eq!(summary.code, 0, "{}", joined(&summary));

        // Now --check passes.
        opts.check = true;
        let summary = ship(&opts).unwrap();
        assert_eq!(summary.code, 0, "{}", joined(&summary));
        assert!(joined(&summary).contains("[ship] check ok"), "{}", joined(&summary));

        // Modify README.md numbers block -> --check fails and does not overwrite README.md.
        let readme_path = opts.repo.join("README.md");
        let saved_readme = std::fs::read_to_string(&readme_path).unwrap();
        let dirty_readme = saved_readme.replace("receipt sha256", "receipt stale-sha256");
        assert_ne!(dirty_readme, saved_readme);
        std::fs::write(&readme_path, &dirty_readme).unwrap();
        let summary = ship(&opts).unwrap();
        assert_eq!(summary.code, 1, "{}", joined(&summary));
        assert!(joined(&summary).contains("[check] stale") && joined(&summary).contains("README.md"));
        assert_eq!(std::fs::read_to_string(&readme_path).unwrap(), dirty_readme);
        std::fs::write(&readme_path, &saved_readme).unwrap();

        // Stale card-recipe.json -> --check fails and does not overwrite card-recipe.json.
        std::fs::write(&recipe_path, CARD_RECIPE).unwrap();
        let summary = ship(&opts).unwrap();
        assert_eq!(summary.code, 1, "{}", joined(&summary));
        assert!(joined(&summary).contains("card-recipe.json"), "{}", joined(&summary));
        assert_eq!(std::fs::read_to_string(&recipe_path).unwrap(), CARD_RECIPE);
    }

    #[test]
    fn ship_loads_sidecar_waivers_from_qualify_waivers_json() {
        let (_tmp, opts) = fixture(false);
        let mut r: Receipt = serde_json::from_str(RECEIPT).unwrap();
        r.gates[0].status = crate::schema::Status::Fail;
        r.gates[0].counts.fail = 1;
        r.gates[0].rows.push(crate::bench::receipt::RowSummary {
            layer: "live".into(),
            id: "chat-canberra".into(),
            need: "N01".into(),
            status: crate::schema::Status::Fail,
        });
        let receipt_bytes = serde_json::to_vec_pretty(&r).unwrap();
        std::fs::write(&opts.receipt, &receipt_bytes).unwrap();
        let sha = hex::encode(Sha256::digest(&receipt_bytes));

        // No sidecar -> empty waivers.
        assert!(load_waivers(&opts.receipt, None, &r, &sha).unwrap().is_empty());

        // Record a sidecar waiver in qualify.waivers.json next to bench/receipt.json.
        let waivers = crate::release::waiver::WaiverFile {
            schema: crate::release::waiver::WAIVERS_SCHEMA.into(),
            waivers: vec![Waiver {
                receipt_sha256: sha.clone(),
                check: "live/chat-canberra".into(),
                status: None,
                reason: "known fixture check".into(),
                waived_utc: "2026-12-12T00:00:00Z".into(),
                command: "qualify".into(),
            }],
        };
        let sidecar = opts.repo.join("bench/qualify.waivers.json");
        std::fs::write(&sidecar, serde_json::to_string_pretty(&waivers).unwrap()).unwrap();
        let loaded = load_waivers(&opts.receipt, None, &r, &sha).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].check, "live/chat-canberra");

        // Malformed sidecar is surfaced as an error by ship().
        std::fs::write(&sidecar, b"{not json").unwrap();
        let err = ship(&opts).unwrap_err();
        assert!(err.contains("qualify.waivers.json"), "{err}");
    }

    #[test]
    fn ship_stage_dir_rebinds_waivers_and_sanitizes_serve_sh_paths() {
        let (_tmp, mut opts) = fixture(false);
        let src_dir = tempfile::tempdir().unwrap();
        let mut r: Receipt = serde_json::from_str(RECEIPT).unwrap();
        r.gates[0].status = crate::schema::Status::Fail;
        r.gates[0].counts.fail = 1;
        r.gates[0].rows.push(crate::bench::receipt::RowSummary {
            layer: "live".into(),
            id: "chat-canberra".into(),
            need: "N12".into(),
            status: crate::schema::Status::Fail,
        });
        let raw_q = serde_json::to_vec_pretty(&r).unwrap();
        let src_sha = hex::encode(Sha256::digest(&raw_q));
        std::fs::write(src_dir.path().join("qualify.json"), &raw_q).unwrap();
        let wf = crate::release::waiver::WaiverFile {
            schema: crate::release::waiver::WAIVERS_SCHEMA.into(),
            waivers: vec![Waiver {
                receipt_sha256: src_sha,
                check: "live/chat-canberra".into(),
                status: None,
                reason: "waived against /tmp/private/candidate-serve.sh".into(),
                waived_utc: "2026-12-27T00:00:00Z".into(),
                command: "release ship".into(),
            }],
        };
        std::fs::write(src_dir.path().join("qualify.waivers.json"), serde_json::to_vec_pretty(&wf).unwrap()).unwrap();
        let srv_path = ["/", "srv", "/box/serve.sh"].concat();
        std::fs::write(
            src_dir.path().join("gate.json"),
            format!(r#"{{"location":"/tmp/private/results/candidate-serve.sh:12","alt":"{srv_path}"}}"#),
        )
        .unwrap();
        std::fs::write(opts.repo.join("bench/history-chart.json"), br#"{"title":"Test","releases":[]}"#).unwrap();
        std::fs::write(
            opts.repo.join("README.md"),
            "# Test\n\n<!-- sonde-llm:progression:start variant=base -->\nold\n<!-- sonde-llm:progression:end -->\n",
        )
        .unwrap();

        opts.receipt = src_dir.path().join("qualify.json");
        opts.stage_dir = Some(PathBuf::from("bench/results/2026-12-27-r13"));
        opts.release_label = Some("r13".into());

        let summary = ship(&opts).unwrap();
        assert!(joined(&summary).contains("qualify.waivers.json"), "{}", joined(&summary));

        let staged_dir = opts.repo.join("bench/results/2026-12-27-r13");
        let staged_q_bytes = std::fs::read(staged_dir.join("qualify.json")).unwrap();
        let staged_sha = hex::encode(Sha256::digest(&staged_q_bytes));
        let staged_wf: crate::release::waiver::WaiverFile =
            serde_json::from_slice(&std::fs::read(staged_dir.join("qualify.waivers.json")).unwrap()).unwrap();
        assert_eq!(staged_wf.waivers.len(), 1);
        assert_eq!(staged_wf.waivers[0].receipt_sha256, staged_sha);
        assert!(staged_wf.waivers[0].reason.contains("scripts/serve.sh"));
        assert!(!staged_wf.waivers[0].reason.contains("/tmp/private"));

        let staged_gate = std::fs::read_to_string(staged_dir.join("gate.json")).unwrap();
        assert!(!staged_gate.contains("/tmp/private") && !staged_gate.contains(&srv_path), "{staged_gate}");
        assert_eq!(staged_gate.matches("scripts/serve.sh").count(), 2, "{staged_gate}");
    }

    #[test]
    fn ship_stage_dir_sanitizes_upserts_history_and_updates_docker_pull_digest() {
        let (_tmp, mut opts) = fixture(false);
        let src_dir = tempfile::tempdir().unwrap();
        let mut r: serde_json::Value = serde_json::from_str(RECEIPT).unwrap();
        let new_digest = format!("sha256:{}", "a".repeat(64));
        r["recipe"]["image_digest"] = json!(new_digest);
        r["gates"][0]["location"] = json!("lab/model-a/release/results/raw/launcher.json:1");
        std::fs::write(src_dir.path().join("qualify.json"), serde_json::to_vec_pretty(&r).unwrap()).unwrap();
        std::fs::write(
            src_dir.path().join("gate.json"),
            br#"{"location":"lab/model-a/release/results/raw/launcher.json:1","note":"lab_true_ring"}"#,
        )
        .unwrap();
        std::fs::write(src_dir.path().join("kl.json"), br#"{"mean_kl":0.02483,"top1_agreement":0.9454}"#).unwrap();

        let hc_path = opts.repo.join("bench/history-chart.json");
        std::fs::write(&hc_path, br#"{"title":"Test","releases":[]}"#).unwrap();
        let old_digest = format!("sha256:{}", "0".repeat(64));
        std::fs::write(
            opts.repo.join("README.md"),
            format!(
                "# Test\n\n```sh\ndocker pull ghcr.io/org/recipe@{old_digest}\n```\n\n\
                 <!-- sonde-llm:progression:start variant=base -->\nold\n<!-- sonde-llm:progression:end -->\n"
            ),
        )
        .unwrap();

        opts.receipt = src_dir.path().join("qualify.json");
        opts.stage_dir = Some(PathBuf::from("bench/results/2026-12-21-r2"));
        opts.kl_report = Some(src_dir.path().join("kl.json"));
        opts.chart_label = Some("Release 2".into());
        opts.release_label = Some("r2".into());
        opts.image_ref = Some("ghcr.io/org/recipe:2026-12-21-r2".into());
        opts.sanitize = vec![("lab_true_ring".into(), "model_true_ring".into())];

        let summary = ship(&opts).unwrap();
        let out_q = std::fs::read_to_string(opts.repo.join("bench/results/2026-12-21-r2/qualify.json")).unwrap();
        assert!(!out_q.contains("lab/model-a"));
        assert!(out_q.contains("scripts/serve.sh"));
        assert!(out_q.contains("\"r2\""));

        let out_g = std::fs::read_to_string(opts.repo.join("bench/results/2026-12-21-r2/gate.json")).unwrap();
        assert!(out_g.contains("scripts/serve.sh") && out_g.contains("model_true_ring"));

        let hc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&hc_path).unwrap()).unwrap();
        assert_eq!(hc["releases"].as_array().unwrap().len(), 1);
        assert_eq!(hc["releases"][0]["label"], json!("Release 2"));
        assert_eq!(hc["releases"][0]["kl_nats"], json!(0.0248));

        let readme = std::fs::read_to_string(opts.repo.join("README.md")).unwrap();
        assert!(readme.contains(&format!("docker pull ghcr.io/org/recipe@{new_digest}")), "{readme}");
        assert!(readme.contains("r2"), "{readme}");
        assert!(joined(&summary).contains("[stage] wrote"), "{}", joined(&summary));
    }

    #[test]
    fn stage_dir_error_leaves_repo_untouched() {
        let (_tmp, mut opts) = fixture(false);
        let src_dir = tempfile::tempdir().unwrap();
        // A receipt that does not match README's declared `receipt=bench/receipt.json` fails readme::plan.
        let mut r: serde_json::Value = serde_json::from_str(RECEIPT).unwrap();
        r["created_utc"] = json!("2026-12-22T00:00:00Z");
        std::fs::write(src_dir.path().join("qualify.json"), serde_json::to_vec_pretty(&r).unwrap()).unwrap();
        let hc_path = opts.repo.join("bench/history-chart.json");
        let hc_before = r#"{"title":"Test","releases":[]}"#;
        std::fs::write(&hc_path, hc_before).unwrap();

        opts.receipt = src_dir.path().join("qualify.json");
        opts.stage_dir = Some(PathBuf::from("bench/results/2026-12-22-fail"));

        let err = ship(&opts).unwrap_err();
        assert!(err.contains("is not the receipt given"), "{err}");
        assert!(!opts.repo.join("bench/results/2026-12-22-fail").exists(), "stage dir must not be created on error");
        assert_eq!(std::fs::read_to_string(&hc_path).unwrap(), hc_before, "history-chart.json must stay untouched");
        assert!(!opts.repo.join("docs/img").exists());
    }

    #[test]
    fn check_detects_stale_card_alt_date_and_stage_dir_drift() {
        // 1. Card alt-text date drift is caught by --check and cleared by ship.
        let (_tmp, mut opts) = fixture(false);
        let png = tiny_png();
        let expected_name = card::file_name(&png);
        let src_png = opts.repo.join("out/rendered.png");
        std::fs::create_dir_all(src_png.parent().unwrap()).unwrap();
        std::fs::write(&src_png, &png).unwrap();
        let readme_path = opts.repo.join("README.md");
        let with_card = format!(
            "![Recipe card: Demo, measured 2020-01-01](docs/img/{expected_name})\n\n{}",
            std::fs::read_to_string(&readme_path).unwrap()
        );
        std::fs::write(&readme_path, with_card).unwrap();
        opts.card_cmd = Some("true".into());
        opts.card_out_src = Some(src_png);

        let shipped = ship(&opts).unwrap();
        assert_eq!(shipped.code, 0, "{}", joined(&shipped));
        let updated_readme = std::fs::read_to_string(&readme_path).unwrap();
        assert!(!updated_readme.contains("measured 2020-01-01"), "{updated_readme}");

        // Freshly shipped -> --check passes (including matching alt date).
        opts.check = true;
        let fresh = ship(&opts).unwrap();
        assert_eq!(fresh.code, 0, "{}", joined(&fresh));

        // Corrupt only the card alt-text date -> --check detects stale README.
        let stale_date = CARD_ALT_DATE.replace(&updated_readme, "${1}2020-01-01${2}").into_owned();
        assert_ne!(stale_date, updated_readme);
        std::fs::write(&readme_path, &stale_date).unwrap();
        let drift = ship(&opts).unwrap();
        assert_eq!(drift.code, 1, "{}", joined(&drift));
        assert!(joined(&drift).contains("README.md"), "{}", joined(&drift));

        // 2. --check with --stage-dir detects missing staged files without writing, then passes after ship.
        let (_tmp2, mut opts2) = fixture(false);
        let src_dir = tempfile::tempdir().unwrap();
        std::fs::write(src_dir.path().join("qualify.json"), RECEIPT).unwrap();
        let hc_path = opts2.repo.join("bench/history-chart.json");
        std::fs::write(&hc_path, r#"{"title":"Test","releases":[]}"#).unwrap();
        std::fs::write(
            opts2.repo.join("README.md"),
            "# Test\n\n<!-- sonde-llm:numbers:start receipt=bench/results/2026-12-22-stage/qualify.json -->\nold\n<!-- sonde-llm:numbers:end -->\n",
        )
        .unwrap();
        opts2.receipt = src_dir.path().join("qualify.json");
        opts2.stage_dir = Some(PathBuf::from("bench/results/2026-12-22-stage"));
        opts2.check = true;

        let before_ship = ship(&opts2).unwrap();
        assert_eq!(before_ship.code, 1, "{}", joined(&before_ship));
        assert!(joined(&before_ship).contains("2026-12-22-stage/qualify.json"), "{}", joined(&before_ship));
        assert!(!opts2.repo.join("bench/results/2026-12-22-stage").exists());

        opts2.check = false;
        let wrote = ship(&opts2).unwrap();
        assert_eq!(wrote.code, 0, "{}", joined(&wrote));

        opts2.check = true;
        let after_ship = ship(&opts2).unwrap();
        assert_eq!(after_ship.code, 0, "{}", joined(&after_ship));
    }

    #[test]
    fn ship_json_card_cmd_requires_explicit_opt_in_and_card_cmd_quotes_and_times_out() {
        let (_tmp, mut opts) = fixture(false);
        let marker = opts.repo.join("should-not-run");
        std::fs::write(
            opts.repo.join("bench/ship.json"),
            serde_json::json!({
                "card_cmd": format!("touch {} && cp {{card_out}} {{card_out}}", marker.display())
            })
            .to_string(),
        )
        .unwrap();

        // Refused by default, including under --check, without executing the shell command.
        opts.check = true;
        let err = ship(&opts).unwrap_err();
        assert!(err.contains("--allow-config-cmd"), "{err}");
        assert!(!marker.exists(), "ship.json card_cmd must not execute without opt-in");
        opts.check = false;
        let err = ship(&opts).unwrap_err();
        assert!(err.contains("--allow-config-cmd"), "{err}");
        assert!(!marker.exists());

        // Quote expansion keeps embedded double-quoted args intact.
        assert_eq!(
            expand_card_cmd(r#"tool "--out={card_out}" {card_out}"#),
            r#"tool "--out=${SONDE_CARD_OUT}" "$SONDE_CARD_OUT""#
        );
        assert_eq!(expand_card_cmd("tool '{card_out}' \"{card_out}\""), "tool \"$SONDE_CARD_OUT\" \"$SONDE_CARD_OUT\"");

        // Timeout terminates hung card commands cleanly.
        let err = run_card_cmd_with_timeout(
            &opts.repo,
            "sleep 10",
            Some(&opts.repo.join("unused.png")),
            std::time::Duration::from_millis(80),
        )
        .unwrap_err();
        assert!(err.contains("timed out"), "{err}");

        // Commands emitting >128 KiB on stderr must not deadlock on a full OS pipe buffer.
        let out_png = opts.repo.join("noisy.png");
        let cmd = "python3 -c 'import sys; sys.stderr.write(\"x\" * 200000)' && printf '\\211PNG\\r\\n\\032\\nfake' > \"$SONDE_CARD_OUT\"";
        let png =
            run_card_cmd_with_timeout(&opts.repo, cmd, Some(&out_png), std::time::Duration::from_secs(5)).unwrap();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    #[test]
    fn ship_renders_and_cache_busts_kl_png_from_comparison_report() {
        let (_tmp, mut opts) = fixture(false);
        let readme_path = opts.repo.join("README.md");
        let existing = std::fs::read_to_string(&readme_path).unwrap();
        std::fs::write(&readme_path, format!("{existing}\n![KL card](docs/img/kl.png)\n")).unwrap();

        let kl_path = opts.receipt.with_file_name("kl.json");
        let cmp = crate::kl::Comparison {
            schema: "sonde-llm/kl-compare/v1".into(),
            need: "N12".into(),
            status: crate::schema::Status::Pass,
            reference_model: "org/ref".into(),
            reference_label: Some("ref".into()),
            reference_image_digest: None,
            reference_record_sha256: None,
            candidate_model: "org/cand".into(),
            candidate_label: Some("cand".into()),
            candidate_image_digest: None,
            reference_producer: None,
            candidate_producer: None,
            corpus_sha256: "sha256:0123456789abcdef".into(),
            text_tier: None,
            methods: ["prompt_logprobs".into(), "prompt_logprobs".into()],
            top_logprobs: 20,
            matched_by: "token_id".into(),
            positions: 100,
            uncovered: 0,
            mean_kl: 0.015,
            p95_kl: 0.045,
            max_kl: 0.25,
            mean_tv: None,
            mean_tv_upper: None,
            cvar10_tv: None,
            cvar10_tv_upper: None,
            cvar1_tv: None,
            cvar1_tv_upper: None,
            answer_nats: None,
            mean_retained_mass: None,
            mean_tv_tail_bound: None,
            top1_agreement: 0.96,
            top5_agreement: 0.99,
            high_conf_positions: Some(60),
            high_conf_flips: Some(0),
            high_conf_flip_rate: Some(0.0),
            margin_conf_positions: None,
            margin_conf_flips: None,
            margin_conf_flip_rate: None,
            scored_items: None,
            greedy_preserved_items: None,
            confidence_assessed_items: None,
            confidence_preserved_items: None,
            bootstrap_se: None,
            reference_ppl: Some(2.0),
            candidate_ppl: Some(2.01),
            delta_ppl_pct: Some(0.5),
            mean_abs_delta_logprob: Some(0.05),
            delta_positions: 100,
            categories: vec![crate::kl::CategoryStats {
                category: "code".into(),
                positions: 100,
                mean_kl: 0.015,
                top1_agreement: 0.96,
                mean_tv: None,
                cvar10_tv: None,
                cvar1_tv: None,
                high_conf_positions: Some(60),
                high_conf_flips: Some(0),
                margin_conf_positions: None,
                margin_conf_flips: None,
            }],
            length_buckets: Vec::new(),
            position_buckets: Vec::new(),
            hesitation: None,
            worst: Vec::new(),
            thresholds: crate::kl::Thresholds::default(),
            breaches: Vec::new(),
            notes: Vec::new(),
        };
        std::fs::write(&kl_path, serde_json::to_vec_pretty(&cmp).unwrap()).unwrap();
        opts.kl_report = Some(kl_path);

        let res = ship(&opts).unwrap();
        assert_eq!(res.code, 0, "{}", joined(&res));
        let kl_png = opts.repo.join("docs/img/kl.png");
        assert!(kl_png.is_file(), "expected docs/img/kl.png to be rendered");
        let kl_sha = &hex::encode(Sha256::digest(std::fs::read(&kl_png).unwrap()))[..8];
        let readme = std::fs::read_to_string(&readme_path).unwrap();
        assert!(readme.contains(&format!("docs/img/kl.png?v={kl_sha}")), "{readme}");

        opts.check = true;
        let check = ship(&opts).unwrap();
        assert_eq!(check.code, 0, "{}", joined(&check));
    }
}
