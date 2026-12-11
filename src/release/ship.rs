//! `release ship`: one deterministic pass over a recipe repository.
//!
//! Charts, the README numbers block and the history chart are planned before the first write, so a receipt that
//! does not match the declared `receipt=` path leaves the tree untouched. The history renderer only signals
//! success by writing files, so that step is drawn into a temporary directory first and copied across only when
//! the real run commits.

use std::path::{Path, PathBuf};

use crate::bench::receipt::Receipt;
use crate::recipe::{blocks, lint};
use crate::render::history::{self};
use crate::render::{self, ThemeChoice, charts, readme};
use crate::schema::TOOL_BUILD;

const HISTORY_CHARTS: [&str; 3] = ["release-history.svg", "release-history-wide.svg", "release-history-wide.png"];

/// A file staged for `--chart-out`: its name in that directory, and the bytes to write.
type ChartFile = (String, Vec<u8>);

/// Arguments of `sonde-llm release ship`.
#[derive(Debug, Clone)]
pub struct Options {
    pub repo: PathBuf,
    pub receipt: PathBuf,
    /// Overrides `<repo>/bench/history-chart.json`. `None` uses that file when it exists and skips history otherwise.
    pub history_spec: Option<PathBuf>,
    /// Overrides `<repo>/README.md`.
    pub readme: Option<PathBuf>,
    /// Overrides `<repo>/docs/img`.
    pub chart_out: Option<PathBuf>,
    /// Overrides `<repo>/bench/results`, the directory the history chart reads.
    pub results_dir: Option<PathBuf>,
    pub dry_run: bool,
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
    let readme_path = opts.readme.clone().unwrap_or_else(|| opts.repo.join("README.md"));
    let chart_out = opts.chart_out.clone().unwrap_or_else(|| opts.repo.join("docs/img"));
    let results = opts.results_dir.clone().unwrap_or_else(|| opts.repo.join("bench/results"));
    let spec = resolve_spec(opts)?;

    let bytes = std::fs::read(&opts.receipt).map_err(|e| format!("{}: {e}", opts.receipt.display()))?;
    let receipt: Receipt = serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", opts.receipt.display()))?;
    receipt.validate().map_err(|e| format!("{}: {e}", opts.receipt.display()))?;

    let charts = decode_prefill(&receipt, &bytes);
    let current = std::fs::read_to_string(&readme_path).map_err(|e| format!("{}: {e}", readme_path.display()))?;
    require_receipt_attr(&current)?;
    let only = vec!["numbers".to_string()];
    let plan = readme::plan(
        &readme_path,
        &current,
        &readme::Options {
            receipt: &receipt,
            receipt_bytes: &bytes,
            history: None,
            card: None,
            force: false,
            allow_unpublishable: false,
            waivers: &[],
            only: &only,
        },
    )?;
    // Drawn aside so a spec the history chart refuses does not leave charts or a README half-updated.
    let history_files = stage_history(spec.as_deref(), &results)?;

    let verb = if opts.dry_run { "would write" } else { "wrote" };
    let mut lines = Vec::new();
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

fn resolve_spec(opts: &Options) -> Result<Option<PathBuf>, String> {
    if let Some(path) = &opts.history_spec {
        if !path.is_file() {
            return Err(format!("{}: history spec not found", path.display()));
        }
        return Ok(Some(path.clone()));
    }
    let default = opts.repo.join("bench/history-chart.json");
    if default.is_file() { Ok(Some(default)) } else { Ok(None) }
}

fn require_receipt_attr(readme: &str) -> Result<(), String> {
    let found = blocks::parse(readme).map_err(|errs| {
        errs.iter().map(|e| format!("line {}: {}", e.line, e.message)).collect::<Vec<_>>().join("; ")
    })?;
    let numbers = found.iter().find(|b| b.name == "numbers").ok_or("the README has no numbers block")?;
    if numbers.attr(blocks::RECEIPT_ATTR).is_none() {
        return Err("the numbers block has no receipt= path, so its hash cannot be verified".into());
    }
    Ok(())
}

fn decode_prefill(receipt: &Receipt, bytes: &[u8]) -> Vec<ChartFile> {
    let stamp = render::Stamp::of(TOOL_BUILD, bytes);
    charts::all(receipt, ThemeChoice::Dark, &stamp)
        .into_iter()
        .filter(|(name, _)| is_decode_or_prefill(name))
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
            history_spec: None,
            readme: None,
            chart_out: None,
            results_dir: None,
            dry_run: false,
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
        assert!(!readme.contains("Kept until ship"));
        let again = ship(&opts).unwrap();
        assert_eq!(again.code, 0, "{}", joined(&again));
        assert_eq!(std::fs::read(img.join("decode.svg")).unwrap(), svg.into_bytes());
        assert_eq!(std::fs::read_to_string(opts.repo.join("README.md")).unwrap(), readme);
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
}
