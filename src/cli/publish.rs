//! Render, compare, quant-card, history, recipe, and release CLI handlers.

#[cfg(feature = "render")]
use std::path::Path;
use std::path::PathBuf;
use std::time::Instant;

use clap::{Args, Subcommand};
use sonde_llm::bench::receipt::Receipt;
use sonde_llm::check;
use sonde_llm::http::{Client, Deadline};
use sonde_llm::release::bake::BakeOptions;
use sonde_llm::release::promote::PromoteOptions;
use sonde_llm::release::publish::PublishOptions;
use sonde_llm::release::{Docker, Process};
use sonde_llm::schema::GateReport;

use super::{ManifestArgs, ProfileArgs, Target, build_manifest, context, load_profile, pair, write_json};
#[cfg(feature = "render")]
use super::{read_boot_audit, read_json, read_receipt, write_rendered};

#[derive(Args, Clone, Default)]
pub(crate) struct DockerArgs {
    /// Docker context to run against.
    #[arg(long, conflicts_with_all = ["docker_host", "ssh_host"])]
    pub(super) docker_context: Option<String>,
    /// Docker engine to run against, e.g. ssh://user@builder.
    #[arg(long, conflicts_with = "ssh_host")]
    pub(super) docker_host: Option<String>,
    /// Run docker on a remote SSH host (`ssh <HOST> docker ...`), using that host's daemon and registry credentials.
    #[arg(long)]
    pub(super) ssh_host: Option<String>,
}

impl DockerArgs {
    fn target(&self) -> Vec<String> {
        match (&self.docker_context, &self.docker_host) {
            (Some(c), _) => vec!["--context".into(), c.clone()],
            (_, Some(h)) => vec!["-H".into(), h.clone()],
            _ => Vec::new(),
        }
    }

    fn docker<'a>(&self, runner: &'a dyn sonde_llm::release::Runner) -> Docker<'a> {
        Docker { runner, target: self.target(), ssh_host: self.ssh_host.clone() }
    }
}

#[derive(Args, Clone)]
pub(crate) struct Qualified {
    /// receipt.json of the qualification run of this exact image.
    #[arg(long, required_unless_present = "allow_unqualified")]
    pub(super) receipt: Option<PathBuf>,
    /// The release manifest being released (`release manifest`, or a receipt's `recipe.manifest`): the receipt's
    /// manifest must match it in image, checkpoint and flags, and its image must be the one released. Required when
    /// the receipt records a manifest.
    #[arg(long)]
    pub(super) manifest: Option<PathBuf>,
    /// Proceed without a publishable receipt, or one that does not qualify this manifest (the reasons are printed).
    #[arg(long)]
    pub(super) allow_unqualified: bool,
    /// Waive one FAIL or WARN row of the --receipt: `<sha256 of the receipt file>:<check>`, the row as `id` or
    /// `layer/id`. Only that row leaves the refusal reasons; the original status stays in the receipt, and the waiver
    /// is recorded beside it (`<receipt stem>.waivers.json`) and in the record. Repeatable, each with its own --reason
    /// in the same order; a sha that is not the receipt's, a row it does not record as FAIL/WARN or a missing reason
    /// exits 2.
    #[arg(long = "waive", value_name = "SHA256:CHECK", requires = "receipt")]
    pub(super) waive: Vec<String>,
    /// Why the waived row is accepted: one per --waive, in order.
    #[arg(long = "reason", requires = "waive")]
    pub(super) reason: Vec<String>,
}

/// What a qualified release carries: the manifest being released and the waivers used.
pub(crate) struct Cleared {
    manifest: Option<sonde_llm::release::manifest::Manifest>,
    waivers: Vec<sonde_llm::release::waiver::Waiver>,
    receipt: Option<PathBuf>,
}

impl Cleared {
    /// Records the waivers beside the receipt, just before the release changes anything: a failure stops it there.
    fn record_waivers(&self) -> anyhow::Result<()> {
        if let (Some(path), false) = (&self.receipt, self.waivers.is_empty()) {
            let sidecar = sonde_llm::release::waiver::record(path, &self.waivers)?;
            println!("waivers recorded in {}", sidecar.display());
        }
        Ok(())
    }
}

#[derive(Subcommand)]
pub(crate) enum RecipeCmd {
    /// Scaffold a new public recipe repository in DIR: README.md in the fixed section order (card, one line, Goal with
    /// its Model, Engine, Window and KV pool, and Enabled features bullets; Numbers with the decode and prefill
    /// charts from docs/img, Quality against BF16, Serving checks and probes; Quick start; Changes, configs, and
    /// patches applied; the newest-first progression; Hardware; Method, caveats and repository map, ending with the
    /// licence line) with the managed blocks `render --readme` fills, docs/CHECKPOINT.md and docs/CONFIGURATION.md
    /// (served flags with their reasons, and how the model, KV pool and slots fit), CLAUDE.md and its AGENTS.md
    /// symlink, a Dockerfile with one stage per release, the MIT LICENSE, THIRD_PARTY.md, an empty
    /// SOURCE-INVENTORY.json, patches/README.md, scripts/host.env.example and .gitignore; the Dockerfile, host
    /// settings template and patches/README.md start with an MIT SPDX-License-Identifier header. Text to write is
    /// marked `_To write`, which `recipe lint` reports. Exits 2 without writing when a file exists (see --force).
    Init {
        dir: PathBuf,
        /// The README title, e.g. "<model> on <hardware>".
        #[arg(long)]
        name: String,
        /// The copyright holder in LICENSE.
        #[arg(long)]
        author: String,
        /// vllm or tabby: the Dockerfile's base image and build-time engine check.
        #[arg(long, default_value = "vllm")]
        engine: String,
        /// The engine image repository, without tag or digest (default: the engine's public image).
        #[arg(long)]
        image: Option<String>,
        /// The copyright year (default: the current UTC year).
        #[arg(long)]
        year: Option<i32>,
        /// Overwrite the scaffold's files where they exist.
        #[arg(long)]
        force: bool,
    },
    /// Lint a recipe repository before a commit: prose in README.md, THIRD_PARTY.md and docs/*.md (evaluative or
    /// promotional words, exclamation marks, questions in running text; fenced code, reference link definitions and
    /// lines carrying `prose-ok: <reason>` are not read), recipe card images named by the first eight hex digits of
    /// their sha256, card images the README no longer shows, managed-block markers, `_To write` scaffold text
    /// (CLAUDE.md included), README.md's editorial budgets (body size, words per paragraph or bullet, top-level bullets
    /// per section, percentages per table cell, internal jargon) and its links whose text holds a backtick, which
    /// render as code pills (rule `code in link text`), and licences: every file under patches/ and docker/ carries a
    /// valid SPDX-License-Identifier header in its first 10 lines or is listed by path with its SPDX expression in
    /// SOURCE-INVENTORY.json or a THIRD_PARTY.md row, plus its upstream and full commit when taken from elsewhere; an
    /// inventory entry with neither is one original file (rules spdx, spdx-id, inventory). Evidence: the README numbers
    /// block's `receipt=<path>`, given from README.md, must stay in the repository (an absolute path, or one that
    /// leaves it through `..` or a symlink, is a finding), exist, be a receipt, match the sha256 the block quotes, and
    /// carry every KL report its `kl=<name>,...` names (rule evidence). In the prose files every link to a .json or
    /// .json.gz file (inline or reference-style, percent-decoded, from its file or, starting with `/`, from the
    /// repository root; code spans and code blocks are not read) must resolve inside the repository (rule link), and
    /// such a link whose text quotes a hash (`sha256 <hex>`, `sha256:<hex>`, `SHA-256 <hex>`, 8 to 64 hex digits, any
    /// case) must point at a file with that hash (rule hash); links to other files are not checked. An SVG the README
    /// shows from docs/img/ (Markdown image or `<img src>`) must carry `data-sonde-llm-receipt` equal to the declared
    /// receipt's sha256, and its `data-sonde-llm-build` is reported and never compared (rule chart); without
    /// `receipt=` charts are not checked. When `receipt=` is declared, every serving number in a top-level (unordered
    /// or ordered) bullet above the numbers block (`tok/s`, `t/s`, TTFT `s`/`ms`, or a `K` depth on a line naming
    /// tokens, context, window, length or depth) must be a value the declared receipt renders at the printed
    /// precision, unless the bullet links an in-repo `.json`/`.json.gz` file (inline or reference-style) or carries
    /// `prose-ok:` (rule number); without `receipt=` numbers are not traced. Not caught: a code
    /// fence inside a blockquote or indented four spaces or more in a list item is read as text, and a git-ignored
    /// evidence file passes. With --file only prose, scaffold text and code in link text are checked in the named
    /// files, and the last line says the evidence was not.
    /// Prints RECIPE_LINT_OK and exits 0 when clean, else one line per finding and exits 1; the last line sums up
    /// the evidence checked.
    Lint {
        #[arg(default_value = ".")]
        dir: PathBuf,
        /// Lint only these files for prose and scaffold text (relative to the current directory); repeatable.
        #[arg(long)]
        file: Vec<PathBuf>,
        /// The owner's private patterns (the `hygiene --deny-file` format, kept outside the recipe): a README line
        /// matching one is internal jargon, reported by pattern number. `--patterns` is the same flag.
        #[arg(long, alias = "patterns")]
        deny_file: Option<PathBuf>,
    },
    /// Record attribution in `<dir>/SOURCE-INVENTORY.json` for an adapted kernel, patch, quant format, calibration
    /// set, or serving trick. Automatically picked up by `bench`, `qualify`, and `kl --card-out` so credits travel
    /// onto receipts, dark PNG cards, and rendered READMEs.
    Credit {
        /// Recipe repository directory containing (or to hold) `SOURCE-INVENTORY.json`.
        #[arg(default_value = ".")]
        dir: PathBuf,
        /// Author, handle, or project credited (e.g. `@handle`, `ProjectName`).
        #[arg(long)]
        author: String,
        /// Short summary of what was adapted or leveraged.
        #[arg(long)]
        what: String,
        /// Upstream repository URL or reference.
        #[arg(long, alias = "source")]
        repo: Option<String>,
        /// Upstream commit SHA, PR, or release tag.
        #[arg(long)]
        commit: Option<String>,
        /// Relationship kind (e.g. `adapted`, `inspired`, `ported`, `calibration`, `kernel`, `patch`).
        #[arg(long)]
        kind: Option<String>,
    },
}

#[derive(Subcommand)]
pub(crate) enum Release {
    /// Write a release manifest: the image digest, the checkpoint's identity and the resolved serving flags (from the
    /// boot audit's engine-args line, else the launcher) under one canonical sha256, for `promote --manifest` and
    /// `publish --manifest`. Exits 2 when a part is missing or the flags are not known statically.
    Manifest {
        /// The image (`sha256:...`). `--image-id` is the same flag.
        #[arg(long, alias = "image-id")]
        image_digest: String,
        #[command(flatten)]
        parts: ManifestArgs,
        /// A `boot-audit --json-out` file or raw boot log whose engine-args line gives the flags (lines that differ,
        /// two boots in one log, exit 2).
        #[arg(long)]
        boot_audit: Option<PathBuf>,
        #[command(flatten)]
        profile: ProfileArgs,
        #[arg(long, default_value = "manifest.json")]
        out: PathBuf,
    },
    /// Stage files into the recipe's build context and build it once; records the image ID.
    Bake {
        #[arg(long)]
        context: PathBuf,
        #[arg(long)]
        dockerfile: Option<PathBuf>,
        #[arg(long)]
        tag: String,
        #[arg(long)]
        platform: Option<String>,
        /// KEY=VALUE; repeatable.
        #[arg(long, value_parser = pair)]
        build_arg: Vec<(String, String)>,
        /// SRC=DEST (DEST relative to the context); repeatable.
        #[arg(long, value_parser = pair)]
        stage: Vec<(String, String)>,
        #[command(flatten)]
        docker: DockerArgs,
        #[arg(long, default_value = "bake.json")]
        record_out: PathBuf,
    },
    /// Point the serving unit at a qualified digest (and, with --manifest-pin, its checkpoint and flags); restart, wait
    /// for health, run check, roll back both pins on failure.
    Promote {
        /// File the serving unit reads its image reference from.
        #[arg(long)]
        pin_file: PathBuf,
        /// Digest-pinned reference: repo@sha256:... or an image ID.
        #[arg(long)]
        image: String,
        /// Container whose running image must match after the restart.
        #[arg(long)]
        container: Option<String>,
        /// File the serving unit (or its host wrapper) reads the checkpoint and flags from: the --manifest is written
        /// there with the image pin, atomically, and the previous one restored with it on any failure.
        #[arg(long, requires = "manifest")]
        manifest_pin: Option<PathBuf>,
        #[arg(long, default_value_t = 600.0)]
        restart_timeout_s: f64,
        #[arg(long, default_value_t = 900.0)]
        health_timeout_s: f64,
        /// On failure, restore the previous pin file(s) without restarting the serving unit (useful during maintenance
        /// or sprint windows when the old image should not boot back up).
        #[arg(long)]
        no_rollback: bool,
        #[command(flatten)]
        qualified: Box<Qualified>,
        #[command(flatten)]
        target: Target,
        #[command(flatten)]
        docker: DockerArgs,
        #[arg(long, default_value = "promote.json")]
        record_out: PathBuf,
        /// Restart command (no shell), after `--`.
        #[arg(last = true, required = true)]
        restart: Vec<String>,
    },
    /// Tag the qualified image ID with a date and `latest`, push both, record the registry digest.
    Publish {
        /// The image ID. `--image` and `--image-digest` are the same flag.
        #[arg(long, aliases = ["image", "image-digest"])]
        image_id: String,
        /// Repository without a tag, e.g. registry.example/org/recipe.
        #[arg(long)]
        repo: String,
        /// Dated tag; default today's UTC date.
        #[arg(long)]
        date_tag: Option<String>,
        #[arg(long)]
        no_latest: bool,
        #[arg(long)]
        dry_run: bool,
        #[command(flatten)]
        qualified: Box<Qualified>,
        #[command(flatten)]
        docker: DockerArgs,
        #[arg(long, default_value = "publish.json")]
        record_out: PathBuf,
    },
    /// Render charts, refresh the README numbers block, extend the history chart and lint, in one step.
    ///
    /// Writes the receipt's decode and prefill charts into `--chart-out` (default `<repo>/docs/img`) and rewrites the
    /// README numbers block (default `<repo>/README.md`) through the same path as `render --readme`, so a declared
    /// `receipt=` is checked against the receipt file before anything is written. When `--history-spec` or
    /// `<repo>/bench/history-chart.json` exists, renders that history chart from `--results-dir` (default
    /// `<repo>/bench/results`) into `--chart-out`. Then runs `recipe lint` and exits 1 when it finds anything.
    /// `--dry-run` prints each step and does not touch the repository. Exits 2 when the receipt, README or history
    /// spec cannot be used, writing nothing.
    #[cfg(feature = "render")]
    Ship {
        /// Recipe repository root.
        #[arg(long)]
        repo: PathBuf,
        /// The qualify receipt the charts and the numbers block are rendered from.
        #[arg(long)]
        receipt: PathBuf,
        /// Ship config JSON. Default: `<repo>/bench/ship.json` when that file exists.
        #[arg(long)]
        config: Option<PathBuf>,
        /// History chart spec. Default: `<repo>/bench/history-chart.json` when that file exists.
        #[arg(long)]
        history_spec: Option<PathBuf>,
        /// README whose numbers block is updated. Default: `<repo>/README.md`.
        #[arg(long)]
        readme: Option<PathBuf>,
        /// Directory for the decode, prefill and history charts. Default: `<repo>/docs/img`.
        #[arg(long)]
        chart_out: Option<PathBuf>,
        /// Results directory the history chart reads. Default: `<repo>/bench/results`.
        #[arg(long)]
        results_dir: Option<PathBuf>,
        /// External recipe-cards JSON to sync measured fields into from the receipt.
        #[arg(long)]
        card_recipe: Option<PathBuf>,
        /// Shell command (`sh -c`) to render an external recipe card PNG (supports `{card_out}` or `--card-out-src`).
        #[arg(long)]
        card_cmd: Option<String>,
        /// Allow executing `card_cmd` defined in `<repo>/bench/ship.json` (refused by default).
        #[arg(long)]
        allow_config_cmd: bool,
        /// File path written by `--card-cmd` (hashed into `docs/img/recipe-card-<sha8>.png`).
        #[arg(long)]
        card_out_src: Option<PathBuf>,
        /// Decode/prefill chart theme (`dark`, `light`, or `both`; default `both` unless set in `bench/ship.json`).
        #[arg(long, value_enum)]
        theme: Option<ShipThemeArg>,
        /// Stage and sanitize the receipt (+ sibling `gate.json`, `--kl`, `--publish-record`) into this repo-relative
        /// directory (e.g. `bench/results/2026-12-21-r2`) and upsert it into `bench/history-chart.json`.
        #[arg(long)]
        stage_dir: Option<PathBuf>,
        /// Optional `sonde-llm kl` JSON report to stage as `kl.json`, feed into `history-chart.json`, and sync into
        /// `--card-recipe` `evals`.
        #[arg(long)]
        kl: Option<PathBuf>,
        /// Optional `sonde-llm release publish` JSON record to stage alongside the receipt as `publish.json`.
        #[arg(long)]
        publish_record: Option<PathBuf>,
        /// Optional waivers JSON (`sonde-llm/waivers/v1`) matching the source receipt; staged and re-bound to the
        /// sanitized receipt's sha256 when `--stage-dir` is used.
        #[arg(long)]
        waivers: Option<PathBuf>,
        /// Label for the upserted `bench/history-chart.json` entry (defaults to `--release-label`).
        #[arg(long)]
        chart_label: Option<String>,
        /// Override `recipe.image` in the staged `qualify.json`.
        #[arg(long)]
        image_ref: Option<String>,
        /// Override `recipe.release` in the staged `qualify.json`.
        #[arg(long)]
        release_label: Option<String>,
        /// Override `recipe.description` in the staged `qualify.json`.
        #[arg(long)]
        release_desc: Option<String>,
        /// Extra literal `OLD=NEW` sanitization replacement applied to staged JSON files (repeatable).
        #[arg(long, value_parser = pair)]
        sanitize: Vec<(String, String)>,
        /// Print the steps without writing files.
        #[arg(long)]
        dry_run: bool,
        /// Verify that all generated artifacts on disk match what `ship` would write, without modifying any files.
        #[arg(long)]
        check: bool,
    },
}

#[cfg(feature = "render")]
#[derive(Debug, Clone, Copy, Default, clap::ValueEnum)]
pub(crate) enum RenderTheme {
    /// The dark slate palette of the published recipe cards.
    #[default]
    Dark,
    /// White surfaces, for a light README or a print page.
    Light,
}

#[cfg(feature = "render")]
impl From<RenderTheme> for sonde_llm::render::ThemeChoice {
    fn from(t: RenderTheme) -> Self {
        match t {
            RenderTheme::Dark => Self::Dark,
            RenderTheme::Light => Self::Light,
        }
    }
}

#[cfg(feature = "render")]
#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub(crate) enum ShipThemeArg {
    Dark,
    Light,
    Both,
}

#[cfg(feature = "render")]
impl From<ShipThemeArg> for sonde_llm::release::ship::ShipTheme {
    fn from(t: ShipThemeArg) -> Self {
        match t {
            ShipThemeArg::Dark => Self::Dark,
            ShipThemeArg::Light => Self::Light,
            ShipThemeArg::Both => Self::Both,
        }
    }
}

#[cfg(feature = "render")]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_compare(
    arm: Vec<(String, String)>,
    kl: Vec<(String, String)>,
    eval: Vec<(String, String)>,
    html: Option<PathBuf>,
    card_out: Option<PathBuf>,
    markdown_out: Option<PathBuf>,
    json_out: Option<PathBuf>,
    title: Option<String>,
) -> anyhow::Result<i32> {
    use sonde_llm::render::compare::{self, Sources};
    use sonde_llm::schema::config_err;
    if html.is_none() && card_out.is_none() && markdown_out.is_none() && json_out.is_none() {
        return Err(config_err("compare needs at least one of --html, --card-out, --markdown-out, or --json-out"));
    }
    let files =
        |pairs: Vec<(String, String)>| pairs.into_iter().map(|(label, file)| (label, PathBuf::from(file))).collect();
    let report =
        compare::load(&Sources { title, arms: files(arm), kl: files(kl), eval: files(eval) }).map_err(config_err)?;
    let mut outputs = Vec::new();
    if let Some(path) = &html {
        write_rendered(path, report.html.as_bytes())?;
        outputs.push(path.display().to_string());
    }
    if let Some(path) = &card_out {
        let png = report.png()?;
        write_rendered(path, &png)?;
        outputs.push(path.display().to_string());
    }
    if let Some(path) = &markdown_out {
        write_rendered(path, report.markdown.as_bytes())?;
        outputs.push(path.display().to_string());
    }
    if let Some(path) = &json_out {
        write_json(path, &report.to_json())?;
        outputs.push(path.display().to_string());
    }
    println!("compared {} arms (baseline {}): {}", report.arms.len(), report.baseline, outputs.join(", "));
    Ok(0)
}

#[cfg(feature = "render")]
pub(super) fn run_quant_card(
    spec: PathBuf,
    out_dir: PathBuf,
    readme_out: Option<PathBuf>,
    png: bool,
    force: bool,
) -> anyhow::Result<i32> {
    use sonde_llm::render::quant_card;
    use sonde_llm::schema::config_err;
    let resolved = quant_card::load_spec(&spec).map_err(|e| config_err(format!("{e:#}")))?;
    let generated = quant_card::generate(&resolved, &out_dir, readme_out.as_deref(), png, force)?;
    for path in &generated.written {
        println!("{}", path.display());
    }
    Ok(0)
}

#[cfg(feature = "render")]
pub(crate) struct RenderArgs {
    pub(super) receipt: PathBuf,
    pub(super) history: Vec<PathBuf>,
    pub(super) out: Option<PathBuf>,
    pub(super) card_recipe: Option<PathBuf>,
    pub(super) readme: Option<PathBuf>,
    pub(super) history_dir: Option<PathBuf>,
    pub(super) card: Option<PathBuf>,
    pub(super) force: bool,
    pub(super) allow_unpublishable: bool,
    pub(super) only: Vec<String>,
    pub(super) theme: RenderTheme,
    pub(super) html: Option<PathBuf>,
}

#[cfg(feature = "render")]
pub(super) fn run_render(a: RenderArgs) -> anyhow::Result<i32> {
    use sonde_llm::render::{self, card_data, history as hist, readme};
    use sonde_llm::schema::config_err;
    let RenderArgs { receipt, history, out, card_recipe, html, .. } = a;
    if out.is_none() && a.readme.is_none() && html.is_none() {
        return Err(config_err("render needs --out, --readme, --html or a combination"));
    }
    // The bytes as read, so the card data's provenance hashes the file its numbers came from.
    let bytes = std::fs::read(&receipt).map_err(|e| config_err(format!("{}: {e}", receipt.display())))?;
    let r: Receipt = serde_json::from_slice(&bytes).map_err(|e| config_err(format!("{}: {e}", receipt.display())))?;
    r.validate().map_err(|e| config_err(format!("{}: {e}", receipt.display())))?;
    let sha = {
        use sha2::Digest;
        hex::encode(sha2::Sha256::digest(&bytes))
    };
    let waivers = sonde_llm::release::waiver::applying(&receipt, &r, &sha).map_err(config_err)?;
    for w in &waivers {
        eprintln!("note: {} (recorded beside the receipt)", w.label());
    }
    if r.measure.is_some() {
        return Err(sonde_llm::schema::config_err(format!(
            "{}: a measure block is read by `sonde-llm verdict <block receipts...>` (`--markdown-out` writes its \
             table), not rendered",
            receipt.display()
        )));
    }
    // The README plan is computed (and refused) before anything is written anywhere.
    let readme_plan = match &a.readme {
        None => None,
        Some(path) => {
            let current = std::fs::read_to_string(path).map_err(|e| config_err(format!("{}: {e}", path.display())))?;
            let scanned = a.history_dir.as_deref().map(hist::scan).transpose().map_err(config_err)?;
            let card = match a.card.as_deref() {
                Some(p) => Some(std::fs::read(p)?),
                None if r.sweep.is_none() => Some(render::card::png_with_theme(&r, &waivers, a.theme.into())?),
                None => None,
            };
            let opts = readme::Options {
                receipt: &r,
                receipt_bytes: &bytes,
                history: scanned.as_ref(),
                card,
                force: a.force,
                allow_unpublishable: a.allow_unpublishable,
                waivers: &waivers,
                only: &a.only,
                staged: &[],
            };
            Some((path, readme::plan(path, &current, &opts).map_err(config_err)?))
        }
    };
    if let Some(ref html_path) = html {
        let sibling_dir = receipt.parent().unwrap_or(Path::new("."));
        let gate = read_json::<GateReport>(&sibling_dir.join("gate.json")).ok();
        let boot_audit = read_boot_audit(&sibling_dir.join("boot-audit.json")).ok();
        let score = read_json::<serde_json::Value>(&sibling_dir.join("score.json")).ok();
        let baseline = history.last().and_then(|p| read_receipt(p).ok());
        let doc = render::qualify_report::render(&render::qualify_report::Input {
            receipt: Some(&r),
            baseline: baseline.as_ref(),
            gate: gate.as_ref(),
            boot_audit: boot_audit.as_ref(),
            screen: None,
            score: score.as_ref(),
            stopped_at: None,
            elapsed_s: gate.as_ref().map(|g| g.elapsed_s),
            tool_build: sonde_llm::schema::TOOL_BUILD,
        });
        write_rendered(html_path, doc.as_bytes())?;
        println!("report: {}", render::qualify_report::file_url(html_path));
    }
    let Some(out) = out else {
        return match readme_plan {
            Some((path, plan)) => apply_readme(path, &plan),
            None => Ok(0),
        };
    };
    let h = history.iter().map(|p| read_receipt(p)).collect::<anyhow::Result<Vec<_>>>()?;
    let stamp = render::Stamp { build: sonde_llm::schema::TOOL_BUILD.into(), receipt_sha256: format!("sha256:{sha}") };
    let mut artefacts = render::artefacts_with(&r, &h, &waivers, a.theme.into(), &stamp)?;
    let recipe = card_recipe.as_deref().map(read_json::<serde_json::Value>).transpose()?;
    // Every check runs before the first write: a refused recipe leaves the output directory untouched.
    let (card, note) = card_data::files(&r, &bytes, recipe).map_err(|e| match &card_recipe {
        Some(path) => config_err(format!("--card-recipe {}: {e}", path.display())),
        None => config_err(e),
    })?;
    if let Some(note) = note {
        eprintln!("note: {note}");
    }
    artefacts.extend(card);
    for path in render::write_all(&artefacts, &out)? {
        println!("{}", path.display());
    }
    match readme_plan {
        Some((path, mut plan)) => {
            let chart_refs: Vec<(&str, &[u8])> =
                artefacts.iter().map(|a| (a.file_name.as_str(), a.bytes.as_slice())).collect();
            let stamped = render::readme::stamp_chart_cache_busters(&plan.readme, path, &out, &chart_refs);
            if stamped != plan.readme {
                plan.readme = stamped;
                plan.report.push("charts: updated README chart cache-busters".into());
            }
            apply_readme(path, &plan)
        }
        None => Ok(0),
    }
}

#[cfg(feature = "render")]
fn apply_readme(path: &std::path::Path, plan: &sonde_llm::render::readme::Plan) -> anyhow::Result<i32> {
    sonde_llm::render::readme::apply(path, plan).map_err(anyhow::Error::msg)?;
    for line in &plan.report {
        println!("{}: {line}", path.display());
    }
    for old in &plan.remove {
        println!("removed {}", old.display());
    }
    Ok(0)
}

pub(super) fn run_recipe(cmd: RecipeCmd) -> anyhow::Result<i32> {
    use sonde_llm::recipe::{lint, scaffold};
    use sonde_llm::schema::config_err;
    match cmd {
        RecipeCmd::Init { dir, name, author, engine, image, year, force } => {
            let engine = engine.parse().map_err(config_err)?;
            let year = year.unwrap_or_else(|| chrono::Datelike::year(&chrono::Utc::now()));
            let o = scaffold::Options { name, author, year, engine, image, force };
            for path in scaffold::write(&dir, &o).map_err(config_err)? {
                println!("wrote {}", path.display());
            }
            println!(
                "next: replace each `_To write` line, then `sonde-llm recipe lint {d}` before the first commit and \
                 `sonde-llm render --receipt <receipt.json> --out {d}/docs/img --readme {d}/README.md` after the \
                 first qualify",
                d = dir.display()
            );
            Ok(0)
        }
        RecipeCmd::Lint { dir, file, deny_file } => {
            let deny = match &deny_file {
                Some(p) => std::fs::read_to_string(p).map_err(|e| config_err(format!("{}: {e}", p.display())))?,
                None => String::new(),
            };
            let private = sonde_llm::hygiene::deny_rules(&deny).map_err(|e| config_err(format!("deny file: {e}")))?;
            let (findings, files, checked) = lint::lint(&dir, &file, &private).map_err(config_err)?;
            for f in &findings {
                println!("{f}");
            }
            let evidence = match checked {
                Some(s) => format!("evidence: {s}"),
                None => "evidence checks did not run (--file lints prose only)".into(),
            };
            if findings.is_empty() {
                println!("RECIPE_LINT_OK ({files} prose file(s); {evidence})");
                Ok(0)
            } else {
                println!("recipe lint: {} finding(s); {evidence}", findings.len());
                Ok(1)
            }
        }
        RecipeCmd::Credit { dir, author, what, repo, commit, kind } => {
            let credit = sonde_llm::bench::receipt::Credit { author, repo, commit, kind, what };
            let line = credit.markdown_line();
            let path = sonde_llm::recipe::spdx::append_credit(&dir, credit).map_err(config_err)?;
            println!("recorded credit in {}:\n{line}", path.display());
            Ok(0)
        }
    }
}

#[cfg(feature = "render")]
pub(crate) fn run_history(
    dir: PathBuf,
    markdown_out: Option<PathBuf>,
    json_out: Option<PathBuf>,
    chart_out: Option<PathBuf>,
    chart_spec: Option<PathBuf>,
) -> anyhow::Result<i32> {
    use sonde_llm::render::history;
    let h = history::scan(&dir).map_err(sonde_llm::schema::config_err)?;
    if let Some(out) = chart_out {
        let ext = out.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase());
        if matches!(ext.as_deref(), Some("svg" | "png")) || out.is_file() {
            return Err(sonde_llm::schema::config_err(format!(
                "--chart-out expects an output directory (e.g. docs/img), not a file path: {}",
                out.display()
            )));
        }
        sonde_llm::render::history_chart::write(&dir, &h, chart_spec.as_deref(), &out)?;
    }
    let text = history::to_markdown(&h);
    print!("{text}");
    if let Some(path) = markdown_out {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, &text)?;
    }
    if let Some(path) = json_out {
        write_json(&path, &h)?;
    }
    Ok(0)
}

/// Promote and publish act only on an image (and the checkpoint and flags, which --manifest names and a receipt that
/// records a manifest requires) that a publishable receipt measured, save for the rows waived for it. A manifest that
/// is not this image's, or not intact, and a waiver that does not match the receipt are input errors that
/// --allow-unqualified does not override.
fn check_qualified(q: &Qualified, image_ids: &[&str], command: &str) -> anyhow::Result<Cleared> {
    use sha2::Digest;
    use sonde_llm::release::waiver;
    use sonde_llm::schema::config_err;
    let requests = waiver::requests(&q.waive, &q.reason).map_err(config_err)?;
    let manifest = q.manifest.as_deref().map(sonde_llm::release::manifest::Manifest::read).transpose();
    let manifest = manifest.map_err(config_err)?;
    if let Some(m) = manifest.as_ref().filter(|m| !image_ids.contains(&m.image_digest.as_str())) {
        return Err(config_err(format!(
            "the manifest is for image {}, not the image released ({})",
            m.image_digest,
            image_ids.join(" = ")
        )));
    }
    let (why, waivers) = match &q.receipt {
        Some(path) => {
            // The bytes as read: the waiver names the file by their sha256.
            let bytes = std::fs::read(path).map_err(|e| config_err(format!("{}: {e}", path.display())))?;
            let r: Receipt =
                serde_json::from_slice(&bytes).map_err(|e| config_err(format!("{}: {e}", path.display())))?;
            r.validate().map_err(|e| config_err(format!("{}: {e}", path.display())))?;
            let sha = hex::encode(sha2::Sha256::digest(&bytes));
            let now = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
            let waivers = waiver::resolve(&r, &sha, &requests, command, &now).map_err(config_err)?;
            let rows = waiver::checks(&waivers);
            (sonde_llm::release::qualify::reasons(&r, image_ids, manifest.as_ref(), &rows), waivers)
        }
        None => (vec!["no receipt given".into()], Vec::new()),
    };
    for w in &waivers {
        eprintln!("waived {} (the receipt keeps its {}): {}", w.check, w.status(), w.reason);
    }
    let cleared = Cleared { manifest, waivers, receipt: q.receipt.clone() };
    if why.is_empty() {
        return Ok(cleared);
    }
    if q.allow_unqualified {
        eprintln!("WARNING: proceeding unqualified: {}", why.join("; "));
        return Ok(cleared);
    }
    anyhow::bail!("refusing an unqualified image: {}", why.join("; "))
}

pub(super) async fn run_release(cmd: Release) -> anyhow::Result<i32> {
    let process = Process;
    match cmd {
        Release::Manifest { image_digest, parts, boot_audit, profile, out } => {
            let profile = load_profile(&profile, None)?;
            let m = build_manifest(Some(&image_digest), &parts, boot_audit.as_deref(), profile.as_ref())?.ok_or_else(
                || sonde_llm::schema::config_err("a release manifest needs --checkpoint-revision or --checkpoint-dir"),
            )?;
            write_json(&out, &m)?;
            let withheld = match m.flags.withheld.as_slice() {
                [] => String::new(),
                w => format!("; withheld as possible credentials, by name only: {}", w.join(", ")),
            };
            println!(
                "manifest {} ({} flags from the {}{withheld}): {}",
                m.sha256,
                m.flags.args.len(),
                m.flags.source,
                out.display()
            );
            Ok(0)
        }
        Release::Bake { context, dockerfile, tag, platform, build_arg, stage, docker, record_out } => {
            let d = docker.docker(&process);
            let o = BakeOptions {
                context,
                dockerfile,
                tag,
                platform,
                build_args: build_arg,
                stage: stage.into_iter().map(|(a, b)| (a.into(), b.into())).collect(),
            };
            let rec = sonde_llm::release::bake::bake(&d, &o).await?;
            write_json(&record_out, &rec)?;
            println!("baked {} as {}", rec.tag, rec.image_id);
            Ok(0)
        }
        Release::Promote {
            pin_file,
            image,
            container,
            manifest_pin,
            restart_timeout_s,
            health_timeout_s,
            no_rollback,
            qualified,
            target,
            docker,
            record_out,
            restart,
        } => {
            let d = docker.docker(&process);
            let digest = image.rsplit_once('@').map_or(image.as_str(), |(_, d)| d);
            let resolved = d.image_id(&image).await.ok();
            let ids: Vec<&str> = std::iter::once(digest).chain(resolved.as_deref()).collect();
            let cleared = check_qualified(&qualified, &ids, "release promote")?;
            // Loaded before the cutover: a profile that cannot load must not cost the service two restarts.
            let profile = load_profile(&target.profile, target.model.as_deref())?.ok_or_else(|| {
                sonde_llm::schema::config_err("promote verifies against a profile: pass --profile or --client-config")
            })?;
            let restart_timeout = sonde_llm::http::checked_duration(restart_timeout_s, "--restart-timeout")
                .map_err(|e| sonde_llm::schema::config_err(e.to_string()))?;
            let health_timeout = sonde_llm::http::checked_duration(health_timeout_s, "--health-timeout")
                .map_err(|e| sonde_llm::schema::config_err(e.to_string()))?;
            let health = Client::new(
                &target.base_url,
                "",
                target.api_key_env.as_deref(),
                30.0,
                Deadline::after(health_timeout_s * 2.0 + restart_timeout_s),
            )?;
            let o = PromoteOptions {
                pin_file,
                image,
                restart,
                restart_timeout,
                health_timeout,
                container,
                manifest: cleared.manifest.clone(),
                manifest_pin,
                waivers: cleared.waivers.clone(),
                no_rollback,
            };
            let verify = async || -> anyhow::Result<GateReport> {
                let started = Instant::now();
                let deadline = Deadline::after(profile.live_budget_s);
                let (ctx, discovery) = context(&target, Some(profile.clone()), deadline).await?;
                let model = ctx.as_ref().map(|c| c.client.model.clone());
                let mut fs = vec![discovery];
                if let Some(ctx) = ctx {
                    fs.extend(check::run_check(&ctx, false, None, deadline).await);
                }
                let r = GateReport::new("check", fs, started.elapsed().as_secs_f64(), true, model);
                print!("{}", r.terminal());
                Ok(r)
            };
            cleared.record_waivers()?;
            let rec = sonde_llm::release::promote::promote(&d, &health, &o, verify).await?;
            write_json(&record_out, &rec)?;
            println!("{}: {}", rec.outcome, rec.detail);
            Ok(if rec.outcome == "promoted" { 0 } else { 1 })
        }
        Release::Publish { image_id, repo, date_tag, no_latest, dry_run, qualified, docker, record_out } => {
            let cleared = check_qualified(&qualified, &[image_id.as_str()], "release publish")?;
            let d = docker.docker(&process);
            let o = PublishOptions {
                image_id,
                repo,
                date_tag: date_tag.unwrap_or_else(sonde_llm::release::publish::today_utc),
                latest: !no_latest,
                dry_run,
                manifest: cleared.manifest.clone(),
                waivers: cleared.waivers.clone(),
            };
            cleared.record_waivers()?;
            let rec = sonde_llm::release::publish::publish(&d, &o).await?;
            write_json(&record_out, &rec)?;
            println!(
                "tags {}; registry digest {}",
                rec.tags.join(", "),
                rec.repo_digest.as_deref().unwrap_or("(dry run)")
            );
            Ok(0)
        }
        #[cfg(feature = "render")]
        Release::Ship {
            repo,
            receipt,
            config,
            history_spec,
            readme,
            chart_out,
            results_dir,
            card_recipe,
            card_cmd,
            allow_config_cmd,
            card_out_src,
            theme,
            stage_dir,
            kl,
            publish_record,
            waivers,
            chart_label,
            image_ref,
            release_label,
            release_desc,
            sanitize,
            dry_run,
            check,
        } => {
            let summary = sonde_llm::release::ship::ship(&sonde_llm::release::ship::Options {
                repo,
                receipt,
                config,
                history_spec,
                readme,
                chart_out,
                results_dir,
                card_recipe,
                card_cmd,
                allow_config_cmd,
                card_out_src,
                theme: theme.map(Into::into),
                stage_dir,
                kl_report: kl,
                publish_record,
                waivers,
                chart_label,
                image_ref,
                release_label,
                release_desc,
                sanitize,
                dry_run,
                check,
            })
            .map_err(sonde_llm::schema::config_err)?;
            for line in &summary.lines {
                println!("{line}");
            }
            Ok(summary.code)
        }
    }
}
