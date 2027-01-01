//! Bench, qualify, and receipt diff CLI handlers.

use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::Args;
use sonde_llm::bench::receipt::{GateSummary, Receipt, Recipe};
use sonde_llm::check;
use sonde_llm::http::Deadline;
use sonde_llm::schema::{GateReport, Status};

use super::gate::preflight_rows;
#[cfg(feature = "render")]
use super::write_rendered;
use super::{
    ManifestArgs, Target, build_manifest, context, key_raw_attachment, kl_report_arg, load_credits, load_profile,
    read_boot_audit, read_gate_report, read_receipt, resolve_profile_path, write_json,
};

#[derive(Args)]
pub(crate) struct BenchCmdArgs {
    #[command(flatten)]
    pub(super) target: Target,
    /// `qualify` (the profile's full counts, publishable), `quick` (compact zero-config run, never publishable), or
    /// `sweep` (an adaptive concurrency curve with its knee; an exploration tool, never publishable). Comparisons
    /// between builds use `measure`.
    #[arg(long, default_value = "qualify", conflicts_with = "quick")]
    pub(super) mode: sonde_llm::bench::Mode,
    /// Zero-profile compact benchmark (`c1`/`c4`, shorter prompts, 4K–32K prefill ramp, auto local hardware detect;
    /// alias for `--mode quick`).
    #[arg(long)]
    pub(super) quick: bool,
    /// Recipe name shown on charts and cards.
    #[arg(long)]
    pub(super) recipe_name: Option<String>,
    /// The release this run measures (e.g. r3), the label a README progression shows for it (`render --readme
    /// --history-dir`) instead of the image tag, which can serve several releases: letters, digits, `.`, `_`, `+`
    /// and `-`. A `<stem>.release.json` beside the receipt overrides it later.
    #[arg(long)]
    pub(super) release: Option<String>,
    /// What the release changed, one line of Markdown (links and code allowed; no line break and no `|`), shown in
    /// the README progression's Description column.
    #[arg(long)]
    pub(super) description: Option<String>,
    /// Image reference as served (e.g. registry/repo:tag).
    #[arg(long)]
    pub(super) image: Option<String>,
    /// The exact image measured (`sha256:...`); required for a publishable receipt. `--image-id` is the same flag.
    #[arg(long, alias = "image-id")]
    pub(super) image_digest: Option<String>,
    /// Gate or check report (JSON) from the same image, attached to the receipt; repeatable.
    #[arg(long)]
    pub(super) gate_report: Vec<PathBuf>,
    /// A `kl compare` or `kl score` report (--json-out) of the same image, attached to the receipt so its
    /// divergence from a reference travels with its speed; repeatable. `NAME=PATH` names it (letters, digits,
    /// `.`, `_`, `+`, `-`; e.g. `bf16=kl-bf16.json`), a bare PATH is named `kl`. An invalid name or one given twice
    /// exits 2. A raw-tier report is read only from a directory holding `.sonde-private` (else exit 2), keeps its
    /// tier, and attaches its corpus hash keyed by HMAC-SHA256 under a salt kept beside it.
    #[arg(long, value_name = "[NAME=]PATH")]
    pub(super) kl_report: Vec<String>,
    /// Served GPU KV pool size in tokens (recorded in the receipt and shown in `history`).
    #[arg(long, conflicts_with = "boot_audit")]
    pub(super) kv_pool: Option<u64>,
    /// A `boot-audit --json-out` file or raw boot log to read the served KV pool size from, and, with a
    /// checkpoint, the serving flags its engine-args line records (lines that differ, two boots, exit 2).
    #[arg(long, conflicts_with = "kv_pool")]
    pub(super) boot_audit: Option<PathBuf>,
    /// Optional server log file (or `boot-audit --json-out`) to parse speculative-decoding stats (`MTP[...]`) and
    /// engine optimizations (e.g. oMLX FitQ/A8/MXFP4) into the receipt.
    #[arg(long, value_name = "PATH")]
    pub(super) server_log: Option<PathBuf>,
    #[command(flatten)]
    pub(super) manifest: ManifestArgs,
    /// Hardware fact for the receipt (CPU, interconnect, power policy); repeatable.
    #[arg(long)]
    pub(super) hardware_note: Vec<String>,
    /// Attribution for an adapted kernel, patch, quant format, or trick (`"Author [(repo)]: what"`); repeatable.
    /// Merged with any `credits` declared in `SOURCE-INVENTORY.json`.
    #[arg(long = "credit", value_name = "AUTHOR [(REPO)]: WHAT")]
    pub(super) credit: Vec<String>,
    /// Explicit `SOURCE-INVENTORY.json` (or recipe directory) to load `credits` from.
    #[arg(long, value_name = "PATH")]
    pub(super) credits_from: Option<PathBuf>,
    /// Where the receipt is written. `--out` and `--json-out` are the same flag.
    #[arg(long, aliases = ["out", "json-out"], default_value = "receipt.json")]
    pub(crate) receipt_out: PathBuf,
    /// Also write a shareable 1600×900 dark-mode PNG benchmark card here (qualify/quick runs). `--card` is the same flag.
    #[cfg(feature = "render")]
    #[arg(long, alias = "card", value_name = "PNG")]
    pub(super) card_out: Option<PathBuf>,
    /// Read no Prometheus metrics (a server behind a shared gateway, or no scrapes beside the timed requests):
    /// qualify cells carry no cache pressure and a sweep does not use its preemptions stop rule; the receipt
    /// says so.
    #[arg(long)]
    pub(super) no_telemetry: bool,
    /// Atomically rewrite this JSON file after each qualify cell or sweep level.
    #[arg(long, value_name = "PATH")]
    pub(super) status_file: Option<PathBuf>,
    /// Always send two dedicated greedy determinism requests instead of reusing compatible ceiling@c1 completions.
    #[arg(long)]
    pub(super) no_reuse_determinism: bool,
    /// Sample GPU VRAM (nvidia-smi) or Apple Silicon unified memory (vm_stat / memory_pressure) around the prefill
    /// ramp, recording peak memory in `hardware.memory` and updating any deferred rows in `--gate-report`.
    #[arg(long)]
    pub(super) sample_vram: bool,
    /// Run built-in diverse single-stream workloads (Python code, Rust code, stochastic prose, tool calling) or
    /// custom `bench.workloads` from the profile and record them in the receipt.
    #[arg(long)]
    pub(super) workloads: bool,
    /// Measured DRAM / unified memory bandwidth in GB/s (e.g. 614.0) for single-stream decode roofline annotation.
    #[arg(long, value_name = "GBS")]
    pub(super) dram_bw_gbs: Option<f64>,
    /// Active weight bytes read per decode step in GB (e.g. 3.6) for single-stream decode roofline annotation.
    #[arg(long, value_name = "GB")]
    pub(super) active_bytes_gb: Option<f64>,
    /// Override bench.prefill_ramp with explicit token depths (comma-separated, e.g. 32k,64k,128k,256k,500k;
    /// pass "legacy" or "" for the legacy single-length cold prefill cell).
    #[arg(long, value_name = "DEPTHS")]
    pub(super) prefill_ramp: Option<String>,
    /// Concurrency levels for `floor-deep@c*` (comma-separated, e.g. `1,8` or `1,16`), measuring realistic concurrent
    /// agent decode at depth by reusing the prefill ramp's cached prefix.
    #[arg(long, value_name = "LEVELS")]
    pub(super) floor_deep_concurrency: Option<String>,
    /// Target relative standard error (e.g. `0.005` for 0.5%) for adaptive early stopping on `floor@c*`, `sampled@c*`,
    /// `floor-deep@c*`, `floor-long@c*`, and multi-round `ceiling@c*` cells: stops once clean samples meet `RSE <= FRAC`.
    #[arg(long, value_name = "FRAC")]
    pub(super) target_rse: Option<f64>,
    /// Override `bench.floor_max_tokens`: output token budget per request on `floor@c*`, `sampled@c*`, `floor-long@c*`,
    /// and `floor-deep@c*` unless `--floor-deep-max-tokens` is set (minimum 2).
    #[arg(long, value_name = "N")]
    pub(super) floor_max_tokens: Option<u64>,
    /// Override `bench.floor_deep_max_tokens`: output token budget per request on `floor-deep@c*` (defaults to
    /// `floor_max_tokens` when omitted; minimum 2).
    #[arg(long, value_name = "N")]
    pub(super) floor_deep_max_tokens: Option<u64>,
    /// Override `bench.floor_cycles`: balanced full cycles of the floor prompt set (`c1` runs `max(1, k/2)` cycles,
    /// `c > 1` and `floor-long` run at least `k` cycles and `>= 2 * c` requests rounded up to a full cycle; minimum 1).
    #[arg(long, value_name = "N")]
    pub(super) floor_cycles: Option<usize>,
    /// Override `bench.prefill_decode_min_depth`: minimum prefill ramp depth that also runs decode-at-depth (e.g.
    /// `128k`; shallower rungs send `max_tokens=1` for pure TTFT; deepest rung always decodes; `0` decodes every rung).
    #[arg(long, value_name = "DEPTH")]
    pub(super) prefill_decode_min_depth: Option<String>,
    /// Warm ceiling prompts with a shared 75 % code prefix + distinct 25 % per-stream tails (~4× faster warm-up on
    /// `ceiling@c{max}` while keeping full KV depth and distinct speculative trajectories; note: shared KV blocks can
    /// hit GPU L2/SLC across streams, reflecting shared-prefix multi-agent ceiling rather than unshared KV-bandwidth
    /// ceiling).
    #[arg(long)]
    pub(super) ceiling_shared_prefix: bool,
    /// Hard wall-clock seconds; default 2 h for qualify, 15 min for sweep.
    #[arg(long)]
    pub(super) budget: Option<f64>,
}

pub(crate) struct BenchArgs {
    pub(super) target: Target,
    pub(super) mode: sonde_llm::bench::Mode,
    pub(super) recipe_name: Option<String>,
    pub(super) release: Option<String>,
    pub(super) description: Option<String>,
    pub(super) image: Option<String>,
    pub(super) image_digest: Option<String>,
    pub(super) gate_report: Vec<PathBuf>,
    pub(super) kl_report: Vec<String>,
    pub(super) kv_pool: Option<u64>,
    pub(super) boot_audit: Option<PathBuf>,
    pub(super) server_log: Option<PathBuf>,
    pub(super) manifest: ManifestArgs,
    pub(super) hardware_note: Vec<String>,
    pub(super) credit: Vec<String>,
    pub(super) credits_from: Option<PathBuf>,
    pub(super) receipt_out: PathBuf,
    #[cfg(feature = "render")]
    pub(super) card_out: Option<PathBuf>,
    pub(super) no_telemetry: bool,
    pub(super) status_file: Option<PathBuf>,
    pub(super) no_reuse_determinism: bool,
    pub(super) sample_vram: bool,
    pub(super) workloads: bool,
    pub(super) dram_bw_gbs: Option<f64>,
    pub(super) active_bytes_gb: Option<f64>,
    pub(super) prefill_ramp: Option<String>,
    pub(super) floor_deep_concurrency: Option<String>,
    pub(super) target_rse: Option<f64>,
    pub(super) floor_max_tokens: Option<u64>,
    pub(super) floor_deep_max_tokens: Option<u64>,
    pub(super) floor_cycles: Option<usize>,
    pub(super) prefill_decode_min_depth: Option<String>,
    pub(super) ceiling_shared_prefix: bool,
    pub(super) budget: Option<f64>,
}

pub(super) async fn run_bench(a: BenchArgs) -> anyhow::Result<i32> {
    let BenchArgs {
        target,
        mode,
        recipe_name,
        release,
        description,
        image,
        image_digest,
        gate_report,
        kl_report,
        kv_pool,
        boot_audit,
        server_log,
        manifest,
        hardware_note,
        credit,
        credits_from,
        receipt_out,
        #[cfg(feature = "render")]
        card_out,
        no_telemetry,
        status_file,
        no_reuse_determinism,
        sample_vram,
        workloads,
        dram_bw_gbs,
        active_bytes_gb,
        prefill_ramp,
        floor_deep_concurrency,
        target_rse,
        floor_max_tokens,
        floor_deep_max_tokens,
        floor_cycles,
        prefill_decode_min_depth,
        ceiling_shared_prefix,
        budget,
    } = a;
    if target_rse.is_some_and(|v| !v.is_finite() || v <= 0.0 || v > 0.25) {
        return Err(sonde_llm::schema::config_err("--target-rse must be in (0, 0.25] (e.g. 0.005 for 0.5%)"));
    }
    if floor_max_tokens.is_some_and(|v| v < 2) {
        return Err(sonde_llm::schema::config_err("--floor-max-tokens must be >= 2"));
    }
    if floor_deep_max_tokens.is_some_and(|v| v < 2) {
        return Err(sonde_llm::schema::config_err("--floor-deep-max-tokens must be >= 2"));
    }
    if floor_cycles.is_some_and(|v| v == 0 || v > 10_000) {
        return Err(sonde_llm::schema::config_err("--floor-cycles must be in 1..=10000"));
    }
    let decode_min_depth_override = prefill_decode_min_depth
        .as_deref()
        .map(|raw| {
            sonde_llm::bench::parse_token_count(raw)
                .map(|v| (v > 0).then_some(v))
                .map_err(|e| sonde_llm::schema::config_err(format!("--prefill-decode-min-depth: {e}")))
        })
        .transpose()?;
    let started = Instant::now();
    if let Some(d) = image_digest.as_deref().filter(|d| !sonde_llm::release::is_digest(d)) {
        return Err(sonde_llm::schema::config_err(format!("--image-digest {d} is not sha256:<64 hex>")));
    }
    if dram_bw_gbs.is_some_and(|v| !v.is_finite() || v <= 0.0) {
        return Err(sonde_llm::schema::config_err("--dram-bw-gbs must be a positive finite number"));
    }
    if active_bytes_gb.is_some_and(|v| !v.is_finite() || v <= 0.0) {
        return Err(sonde_llm::schema::config_err("--active-bytes-gb must be a positive finite number"));
    }
    sonde_llm::bench::receipt::check_release_note(release.as_deref(), description.as_deref())
        .map_err(|e| sonde_llm::schema::config_err(format!("--{e}")))?;
    #[cfg(feature = "render")]
    if card_out.is_some() && mode == sonde_llm::bench::Mode::Sweep {
        return Err(sonde_llm::schema::config_err(
            "--card-out is supported for qualify/quick bench runs, not --mode sweep",
        ));
    }
    let profile_path = resolve_profile_path(&target.profile).map(|(p, _)| p);
    let credits = load_credits(&credit, credits_from.as_deref(), profile_path.as_deref())?;
    let ramp_override = prefill_ramp
        .as_deref()
        .map(|raw| sonde_llm::bench::parse_prefill_ramp(raw).map_err(sonde_llm::schema::config_err))
        .transpose()?;
    let deep_conc_override = floor_deep_concurrency
        .as_deref()
        .map(|raw| sonde_llm::bench::parse_concurrency_list(raw).map_err(sonde_llm::schema::config_err))
        .transpose()?;
    let mut loaded_gates: Vec<(PathBuf, GateReport)> =
        gate_report.iter().map(|p| read_gate_report(p).map(|r| (p.clone(), r))).collect::<anyhow::Result<Vec<_>>>()?;
    let named = kl_report.iter().map(|a| kl_report_arg(a)).collect::<anyhow::Result<Vec<_>>>()?;
    for (i, (name, _)) in named.iter().enumerate() {
        if named[..i].iter().any(|(n, _)| n == name) {
            return Err(sonde_llm::schema::config_err(format!(
                "--kl-report {name} is given twice: name each report (NAME=PATH)"
            )));
        }
    }
    let mut kl_reports = Vec::with_capacity(named.len());
    for (name, p) in named {
        let mut summary = sonde_llm::kl::io::read_summary_or_comparison(&p).map_err(sonde_llm::schema::config_err)?;
        // The report must be about this image: a digest that differs is another build's divergence.
        if let (Some(scored), Some(served)) = (&summary.candidate_image_digest, &image_digest)
            && scored != served
        {
            return Err(sonde_llm::schema::config_err(format!(
                "{}: the KL report {name} scored image {scored}, not --image-digest {served}",
                p.display()
            )));
        }
        if sonde_llm::session::is_raw(summary.text_tier) {
            summary.corpus_sha256 = key_raw_attachment(&name, &p, &summary.corpus_sha256)?;
        }
        kl_reports.push(sonde_llm::kl::NamedKl { name, summary });
    }
    let boot_audit_parsed = boot_audit.as_deref().map(read_boot_audit).transpose()?;
    let kv_pool_tokens = match (kv_pool, &boot_audit, &boot_audit_parsed) {
        (Some(n), _, _) => Some(n),
        (None, Some(p), Some(audit)) => audit
            .kv
            .tokens
            .ok_or_else(|| {
                sonde_llm::schema::config_err(format!("{}: boot audit contains no KV pool token count", p.display()))
            })?
            .into(),
        _ => None,
    };
    let speculative_from_log = match (&server_log, &boot_audit_parsed) {
        (Some(p), _) => read_boot_audit(p)?.speculative,
        (None, Some(a)) => a.speculative.clone(),
        (None, None) => None,
    };
    let profile = load_profile(&target.profile, target.model.as_deref())?;
    // Built before the server is touched: a manifest that cannot be built must not cost a two-hour run.
    let manifest = build_manifest(image_digest.as_deref(), &manifest, boot_audit.as_deref(), profile.as_ref())?;
    let default_budget = match mode {
        sonde_llm::bench::Mode::Qualify => 7200.0,
        sonde_llm::bench::Mode::Quick => 600.0,
        sonde_llm::bench::Mode::Sweep => 900.0,
    };
    let (ctx, discovery) = context(&target, profile, Deadline::after(budget.unwrap_or(default_budget))).await?;
    let Some(mut ctx) = ctx else {
        let report = GateReport::new("bench", vec![discovery], started.elapsed().as_secs_f64(), false, None);
        print!("{}", report.terminal());
        return Ok(1);
    };
    if mode == sonde_llm::bench::Mode::Quick {
        sonde_llm::bench::apply_quick_defaults(std::sync::Arc::make_mut(&mut ctx.profile), ramp_override.is_some());
    }
    if let Some(rungs) = ramp_override {
        std::sync::Arc::make_mut(&mut ctx.profile).bench.prefill_ramp = Some(rungs);
    }
    if let Some(levels) = deep_conc_override {
        std::sync::Arc::make_mut(&mut ctx.profile).bench.floor_deep_concurrency = levels;
    }
    if let Some(n) = floor_max_tokens {
        std::sync::Arc::make_mut(&mut ctx.profile).bench.floor_max_tokens = n;
    }
    if let Some(n) = floor_deep_max_tokens {
        std::sync::Arc::make_mut(&mut ctx.profile).bench.floor_deep_max_tokens = Some(n);
    }
    if let Some(n) = floor_cycles {
        std::sync::Arc::make_mut(&mut ctx.profile).bench.floor_cycles = Some(n);
    }
    if let Some(d) = decode_min_depth_override {
        std::sync::Arc::make_mut(&mut ctx.profile).bench.prefill_decode_min_depth = d;
    }
    if ceiling_shared_prefix {
        std::sync::Arc::make_mut(&mut ctx.profile).bench.ceiling_shared_prefix = true;
    }
    let recipe = Recipe {
        name: recipe_name.unwrap_or_else(|| ctx.client.model.clone()),
        image,
        image_digest,
        variant: ctx.profile.variant.clone(),
        manifest,
        release,
        description,
        credits,
        ..Default::default()
    };
    let vram_context = if sample_vram && mode != sonde_llm::bench::Mode::Sweep && !no_telemetry {
        let before = sonde_llm::cliff::telemetry::snapshot_vram(&ctx).await;
        let sampler = sonde_llm::cliff::telemetry::Sampler::forced();
        Some((before, sampler))
    } else {
        None
    };
    let opts = sonde_llm::bench::BenchOptions {
        mode,
        recipe,
        hardware_notes: hardware_note,
        no_telemetry,
        status_file,
        reuse_determinism: !no_reuse_determinism,
        vram_sampler: vram_context.as_ref().map(|(_, s)| s.clone()),
        run_workloads: workloads,
        dram_bandwidth_gbs: dram_bw_gbs,
        active_bytes_gb,
        target_rse,
        ..Default::default()
    };
    let run = sonde_llm::bench::run_bench(&ctx, &opts).await?;
    let mut receipt = run.receipt;
    if let Some((before, sampler)) = vram_context {
        receipt.hardware.memory = sonde_llm::cliff::telemetry::memory_telemetry(&ctx, &before, &sampler).await;
        let (gpu_row, host_row) = sonde_llm::cliff::telemetry::finish_gpu_and_host(&ctx, &before, &sampler).await;
        for (path, report) in &mut loaded_gates {
            if report.findings.iter().any(sonde_llm::cliff::telemetry::is_deferred) {
                report.replace_finding(gpu_row.clone());
                report.replace_finding(host_row.clone());
                write_json(path, report)?;
            }
        }
    }
    let gates: Vec<GateSummary> = loaded_gates.iter().map(|(_, r)| GateSummary::from(r)).collect();
    receipt.gates = gates;
    for k in &mut kl_reports {
        if k.summary.candidate_model.is_empty() {
            k.summary.candidate_model = ctx.client.model.clone();
        }
        let (name, s) = (&k.name, &k.summary);
        if s.candidate_model != ctx.client.model {
            receipt.notes.push(format!(
                "the KL report {name} scored model {}, not the served {}",
                s.candidate_model, ctx.client.model
            ));
        }
        if s.candidate_image_digest.is_none() {
            receipt.notes.push(format!(
                "the KL report {name} names no image digest (kl record --image-digest): not tied to this image"
            ));
        }
    }
    receipt.kl_reports = kl_reports;
    receipt.kv_pool_tokens = kv_pool_tokens;
    // Re-read server log after bench finishes so MTP lines emitted during the bench run itself are captured.
    receipt.speculative = match &server_log {
        Some(p) => read_boot_audit(p)?.speculative.or(speculative_from_log),
        None => speculative_from_log,
    };
    receipt.validate().map_err(|e| anyhow::anyhow!("bench produced an invalid receipt: {e}"))?;
    write_json(&receipt_out, &receipt)?;
    if let Some(sweep) = &receipt.sweep {
        print!("{}", sonde_llm::bench::sweep::terminal(sweep));
        for n in &receipt.notes {
            println!("note: {n}");
        }
        println!("receipt: {}", receipt_out.display());
        // A curve that bent or ran out of levels is a result; one that broke off (errors, preemptions, queueing,
        // budget) or measured nothing is incomplete, never a pass.
        let measured = sweep.levels.iter().any(|l| l.throughput_tok_s.is_some());
        return Ok(if measured && !sweep.stop_reason.incomplete() { 0 } else { 1 });
    }
    // Rates in tok/s: per-stream decode p50, decode aggregate (sum of concurrent streams' rates), end-to-end burst
    // (tokens over wall time), cold prefill input.
    print_cells_table(&receipt.cells, None);
    print_extras(&receipt);
    for n in &receipt.notes {
        println!("note: {n}");
    }
    let report =
        GateReport::new("bench", run.findings, started.elapsed().as_secs_f64(), false, Some(ctx.client.model.clone()));
    print!("{}", report.terminal());
    let why = receipt.unpublishable();
    if !why.is_empty() {
        println!("not publishable: {}", why.join("; "));
    }
    println!("receipt: {}", receipt_out.display());
    #[cfg(feature = "render")]
    if let Some(path) = &card_out {
        let png = sonde_llm::render::card::png_with_theme(&receipt, &[], sonde_llm::render::ThemeChoice::Dark)?;
        write_rendered(path, &png)?;
        println!("card: {}", path.display());
    }
    let errors = receipt.cells.iter().any(|c| c.errors > 0);
    Ok(if report.exit_code() != 0 || errors { 1 } else { 0 })
}

#[derive(clap::Args)]
pub(crate) struct QualifyArgs {
    #[command(flatten)]
    pub(super) target: Target,
    /// Directory for boot-audit.json (when --boot-log is passed), gate.json, and qualify.json.
    #[arg(long, value_name = "DIR")]
    pub(super) out_dir: Option<PathBuf>,
    /// Override path for boot-audit.json (default <out-dir>/boot-audit.json when --boot-log is passed).
    #[arg(long, value_name = "PATH")]
    pub(super) boot_audit_out: Option<PathBuf>,
    /// Override path for gate.json (default <out-dir>/gate.json).
    #[arg(long, value_name = "PATH")]
    pub(super) gate_out: Option<PathBuf>,
    /// Override path for the qualify receipt (default <out-dir>/qualify.json). `--out` is the same flag.
    #[arg(long, alias = "out", value_name = "PATH")]
    pub(super) receipt_out: Option<PathBuf>,
    /// Raw boot log to audit into boot-audit.json and read KV pool / engine flags from.
    #[arg(long, conflicts_with = "boot_audit")]
    pub(super) boot_log: Option<PathBuf>,
    /// Pre-existing `boot-audit --json-out` file or boot log (same as `bench --boot-audit`).
    #[arg(long, conflicts_with_all = ["boot_log", "kv_pool"])]
    pub(super) boot_audit: Option<PathBuf>,
    /// Served GPU KV pool size in tokens (recorded in the receipt and shown in `history`).
    #[arg(long, conflicts_with_all = ["boot_log", "boot_audit"])]
    pub(super) kv_pool: Option<u64>,
    /// Checkpoint config.json (or its directory) for the preflight vision expectation.
    #[arg(long)]
    pub(super) checkpoint: Option<PathBuf>,
    /// Skip the growing multi-agent replay in the gate phase (replay is on by default in qualify).
    #[arg(long)]
    pub(super) no_replay: bool,
    /// Private local JSONL replayed after the synthetic replay.
    #[arg(long, conflicts_with = "no_replay")]
    pub(super) recorded: Option<PathBuf>,
    /// Also run the opt-in concurrent behaviour probes (N20–N23) in the gate phase.
    #[arg(long)]
    pub(super) behaviour: bool,
    /// Do not treat gate WARN rows as failures (strict is on by default in qualify).
    #[arg(long)]
    pub(super) no_strict: bool,
    /// Run cliff's own cold deep prefill (N14) instead of deferring VRAM/host-memory sampling to bench's ramp.
    #[arg(long)]
    pub(super) no_defer_deep_prefill: bool,
    /// Skip N16 Prometheus / GPU telemetry and per-cell pressure scrapes.
    #[arg(long)]
    pub(super) no_telemetry: bool,
    /// Recipe name shown on charts and cards.
    #[arg(long)]
    pub(super) recipe_name: Option<String>,
    /// Release label (e.g. r3) shown in README progression tables.
    #[arg(long)]
    pub(super) release: Option<String>,
    /// One-line Markdown description of what the release changed.
    #[arg(long)]
    pub(super) description: Option<String>,
    /// Image reference as served (e.g. registry/repo:tag).
    #[arg(long)]
    pub(super) image: Option<String>,
    /// Exact image digest (`sha256:...`); required for a publishable receipt. `--image-id` is the same flag.
    #[arg(long, alias = "image-id")]
    pub(super) image_digest: Option<String>,
    /// A `kl compare` or `kl score` report (--json-out) attached to the receipt; repeatable.
    #[arg(long, value_name = "[NAME=]PATH")]
    pub(super) kl_report: Vec<String>,
    #[command(flatten)]
    pub(super) manifest: ManifestArgs,
    /// Hardware fact for the receipt (CPU, interconnect, power policy); repeatable.
    #[arg(long)]
    pub(super) hardware_note: Vec<String>,
    /// Attribution for an adapted kernel, patch, quant format, or trick (`"Author [(repo)]: what"`); repeatable.
    /// Merged with any `credits` declared in `SOURCE-INVENTORY.json`.
    #[arg(long = "credit", value_name = "AUTHOR [(REPO)]: WHAT")]
    pub(super) credit: Vec<String>,
    /// Explicit `SOURCE-INVENTORY.json` (or recipe directory) to load `credits` from.
    #[arg(long, value_name = "PATH")]
    pub(super) credits_from: Option<PathBuf>,
    /// Also write a shareable 1600×900 dark-mode PNG benchmark card here (`--card` is the same flag).
    #[cfg(feature = "render")]
    #[arg(long, alias = "card", value_name = "PNG")]
    pub(super) card_out: Option<PathBuf>,
    /// Always send two dedicated greedy determinism requests instead of reusing compatible ceiling@c1 completions.
    #[arg(long)]
    pub(super) no_reuse_determinism: bool,
    /// Run built-in diverse single-stream workloads (Python code, Rust code, stochastic prose, tool calling) or
    /// custom `bench.workloads` from the profile and record them in the receipt.
    #[arg(long)]
    pub(super) workloads: bool,
    /// Optional server log file to parse speculative-decoding stats (`MTP[...]`) and engine optimizations into the receipt.
    #[arg(long, value_name = "PATH")]
    pub(super) server_log: Option<PathBuf>,
    /// Measured DRAM / unified memory bandwidth in GB/s for single-stream decode roofline annotation.
    #[arg(long, value_name = "GBS")]
    pub(super) dram_bw_gbs: Option<f64>,
    /// Active weight bytes read per decode step in GB for single-stream decode roofline annotation.
    #[arg(long, value_name = "GB")]
    pub(super) active_bytes_gb: Option<f64>,
    /// Override bench.prefill_ramp with explicit token depths (comma-separated, e.g. 32k,64k,128k,256k,500k).
    #[arg(long, value_name = "DEPTHS")]
    pub(super) prefill_ramp: Option<String>,
    /// Concurrency levels for `floor-deep@c*` (comma-separated, e.g. `1,8` or `1,16`), measuring realistic concurrent
    /// agent decode at depth by reusing the prefill ramp's cached prefix.
    #[arg(long, value_name = "LEVELS")]
    pub(super) floor_deep_concurrency: Option<String>,
    /// Target relative standard error (e.g. `0.005` = 0.5%) for adaptive early stopping on `floor@c*`, `sampled@c*`,
    /// `floor-deep@c*`, `floor-long@c*`, and multi-round `ceiling@c*` cells: stops once clean samples meet `RSE <= FRAC`.
    #[arg(long, value_name = "FRAC")]
    pub(super) target_rse: Option<f64>,
    /// Override `bench.floor_max_tokens`: output token budget per request on `floor@c*`, `sampled@c*`, `floor-long@c*`,
    /// and `floor-deep@c*` unless `--floor-deep-max-tokens` is set (minimum 2).
    #[arg(long, value_name = "N")]
    pub(super) floor_max_tokens: Option<u64>,
    /// Override `bench.floor_deep_max_tokens`: output token budget per request on `floor-deep@c*` (defaults to
    /// `floor_max_tokens` when omitted; minimum 2).
    #[arg(long, value_name = "N")]
    pub(super) floor_deep_max_tokens: Option<u64>,
    /// Override `bench.floor_cycles`: balanced full cycles of the floor prompt set (`c1` runs `max(1, k/2)` cycles,
    /// `c > 1` and `floor-long` run at least `k` cycles and `>= 2 * c` requests rounded up to a full cycle; minimum 1).
    #[arg(long, value_name = "N")]
    pub(super) floor_cycles: Option<usize>,
    /// Override `bench.prefill_decode_min_depth`: minimum prefill ramp depth that also runs decode-at-depth (e.g.
    /// `128k`; shallower rungs send `max_tokens=1` for pure TTFT; deepest rung always decodes; `0` decodes every rung).
    #[arg(long, value_name = "DEPTH")]
    pub(super) prefill_decode_min_depth: Option<String>,
    /// Warm ceiling prompts with a shared 75 % code prefix + distinct 25 % per-stream tails (~4× faster warm-up on
    /// `ceiling@c{max}` while keeping full KV depth and distinct speculative trajectories; note: shared KV blocks can
    /// hit GPU L2/SLC across streams, reflecting shared-prefix multi-agent ceiling rather than unshared KV-bandwidth
    /// ceiling).
    #[arg(long)]
    pub(super) ceiling_shared_prefix: bool,
    /// Fused single-boot KL check: score the live server against this reference `kl record` (with empirical-Bernstein
    /// `--early-stop`) right after `--screen-first` and before `cliff`/full `bench`, writing `<out-dir>/kl.json` and
    /// attaching it automatically to `qualify.json`.
    #[arg(long, value_name = "REF_RECORD")]
    pub(super) kl_ref: Option<PathBuf>,
    /// Optional sampled corpus JSON (plain or gzip) for `--kl-ref` (required when `--kl-ref` scored a sampled corpus).
    #[arg(long, value_name = "CORPUS", requires = "kl_ref")]
    pub(super) kl_corpus: Option<PathBuf>,
    /// Maximum allowed mean KL in nats for `--kl-ref` (default: 0.05 when no `--kl-max-*` / `--kl-min-top1` limit is set).
    #[arg(long, value_name = "NATS", requires = "kl_ref")]
    pub(super) kl_max_kl: Option<f64>,
    /// Minimum allowed top-1 agreement in `[0, 1]` for `--kl-ref`.
    #[arg(long, value_name = "FRAC", requires = "kl_ref")]
    pub(super) kl_min_top1: Option<f64>,
    /// Maximum allowed mean Total Variation distance in `[0, 1]` for `--kl-ref` (e.g. `0.05` for 5 %).
    #[arg(long, value_name = "FRAC", requires = "kl_ref")]
    pub(super) kl_max_tv: Option<f64>,
    /// Maximum allowed CVaR 1 % Total Variation distance in `[0, 1]` for `--kl-ref` (e.g. `0.40` for 40 %).
    #[arg(long, value_name = "FRAC", requires = "kl_ref")]
    pub(super) kl_max_cvar1_tv: Option<f64>,
    /// Fused single-boot multi-stream decode-path KL numerics gate (repeatable: `--numerics-ref A1.json --numerics-ref A2.json`).
    /// Runs right after `--kl-ref` and before `cliff`/full `bench` (matching the first ref's stream count, batch size,
    /// depth, generation length, top-k, and seed unless overridden), writes `<out-dir>/numerics.json` and
    /// `<out-dir>/numerics-capture.json` (for zero-boot offline `--cand` re-comparisons), and stops early on `SHIFT`.
    #[arg(long = "numerics-ref", value_name = "REF_JSON")]
    pub(super) numerics_ref: Vec<PathBuf>,
    /// Reuse a previously saved candidate capture (`numerics-capture.json`) against `--numerics-ref` without
    /// re-capturing on GPU (refused if the capture's `image_digest` contradicts `--image-digest`).
    #[arg(long, value_name = "CAPTURE_JSON", requires = "numerics_ref")]
    pub(super) numerics_cand: Option<PathBuf>,
    /// Override stream count for `--numerics-ref` (default: first ref's stream count).
    #[arg(long, value_name = "N", requires = "numerics_ref")]
    pub(super) numerics_streams: Option<usize>,
    /// Override decode batch size for `--numerics-ref` (default: first ref's batch size).
    #[arg(long, value_name = "N", requires = "numerics_ref")]
    pub(super) numerics_batch_size: Option<usize>,
    /// Override prompt context depth in tokens for `--numerics-ref` (default: first ref's depth).
    #[arg(long, value_name = "TOKENS", requires = "numerics_ref")]
    pub(super) numerics_depth_tokens: Option<usize>,
    /// Override generated tokens per stream for `--numerics-ref` (default: first ref's length).
    #[arg(long, value_name = "TOKENS", requires = "numerics_ref")]
    pub(super) numerics_gen_tokens: Option<usize>,
    /// Override deterministic prompt/salt seed for `--numerics-ref` (default: first ref's seed).
    #[arg(long, value_name = "SEED", requires = "numerics_ref")]
    pub(super) numerics_seed: Option<String>,
    /// POST `/reset_prefix_cache` before priming `--numerics-ref` streams.
    #[arg(long, requires = "numerics_ref")]
    pub(super) numerics_reset_prefix_cache: bool,
    /// Override max allowed mean KL (nats) for `--numerics-ref`.
    #[arg(long, value_name = "NATS", requires = "numerics_ref")]
    pub(super) numerics_max_kl: Option<f64>,
    /// Override min allowed top-1 agreement (%) for `--numerics-ref`.
    #[arg(long, value_name = "PCT", requires = "numerics_ref")]
    pub(super) numerics_min_top1_pct: Option<f64>,
    /// Override min allowed median first-fork token position for `--numerics-ref`.
    #[arg(long, value_name = "N", requires = "numerics_ref")]
    pub(super) numerics_min_median_fork: Option<f64>,
    /// Disable batch-by-batch early stopping on `--numerics-ref` (early stop is on by default in qualify).
    #[arg(long, requires = "numerics_ref")]
    pub(super) numerics_no_early_stop: bool,
    /// Atomically rewrite this JSON file after each qualify cell.
    #[arg(long, value_name = "PATH")]
    pub(super) status_file: Option<PathBuf>,
    /// Hard wall-clock seconds for the combined run.
    #[arg(long)]
    pub(super) budget: Option<f64>,
    /// Screen selected floor/prefill cells against `--baseline` after live checks and before `cliff`/full `bench`.
    /// Aborts with exit code 3 and `<out-dir>/screen-abort.json` on regression or errors; otherwise continues in the
    /// same boot and reuses the screened cells.
    #[arg(long, requires = "baseline")]
    pub(super) screen_first: bool,
    /// Baseline `qualify.json` receipt for live per-cell `% delta` reporting (stderr, `--status-file`, `report.html`),
    /// `--screen-first`, and `--fail-fast-delta`.
    #[arg(long, value_name = "QUALIFY_JSON")]
    pub(super) baseline: Option<PathBuf>,
    /// Comma-separated cell IDs to screen: `floor@c*`, `sampled@c*`, `floor-deep@c*`, and/or `prefill@*`
    /// (default: all `floor@c*` with concurrency > 1, plus the lowest `>= 32k` `prefill@*` rung present in `--baseline`).
    #[arg(long, value_name = "IDS", requires = "screen_first")]
    pub(super) screen_cells: Option<String>,
    /// Minimum allowed throughput delta (%) vs `--baseline` before `--screen-first` aborts.
    #[arg(long, value_name = "PCT", default_value_t = -2.0, allow_hyphen_values = true, requires = "screen_first")]
    pub(super) screen_min_delta_pct: f64,
    /// Abort `qualify` immediately (exit code 3, writing `<out-dir>/fail-fast-abort.json`) as soon as ANY bench cell
    /// regresses past `PCT`% vs `--baseline` (e.g. `-3.0`) or incurs errors, without waiting for the remaining cells.
    #[arg(long, value_name = "PCT", allow_hyphen_values = true, requires = "baseline")]
    pub(super) fail_fast_delta: Option<f64>,
    /// Override path for the dark-mode HTML summary report (default <out-dir>/report.html).
    #[arg(long, value_name = "PATH", conflicts_with = "no_html")]
    pub(super) html_out: Option<PathBuf>,
    /// Do not write the HTML summary report (`report.html`).
    #[arg(long)]
    pub(super) no_html: bool,
    /// Continue running cliff and bench even when preflight, live, behaviour, or cliff gate rows fail, so `gate.json`
    /// and `qualify.json` are still produced in one pass (every FAIL stays in `gate.json`, the receipt remains
    /// unpublishable unless explicitly waived, and the command still exits 1).
    #[arg(long)]
    pub(super) continue_on_gate_fail: bool,
}

pub(super) async fn run_qualify(a: QualifyArgs) -> anyhow::Result<i32> {
    let QualifyArgs {
        target,
        out_dir,
        boot_audit_out,
        gate_out,
        receipt_out,
        boot_log,
        boot_audit,
        kv_pool,
        checkpoint,
        no_replay,
        recorded,
        behaviour,
        no_strict,
        no_defer_deep_prefill,
        no_telemetry,
        recipe_name,
        release,
        description,
        image,
        image_digest,
        kl_report,
        manifest,
        hardware_note,
        credit,
        credits_from,
        #[cfg(feature = "render")]
        card_out,
        no_reuse_determinism,
        workloads,
        server_log,
        dram_bw_gbs,
        active_bytes_gb,
        prefill_ramp,
        floor_deep_concurrency,
        target_rse,
        floor_max_tokens,
        floor_deep_max_tokens,
        floor_cycles,
        prefill_decode_min_depth,
        ceiling_shared_prefix,
        kl_ref,
        kl_corpus,
        kl_max_kl,
        kl_min_top1,
        kl_max_tv,
        kl_max_cvar1_tv,
        numerics_ref,
        numerics_cand,
        numerics_streams,
        numerics_batch_size,
        numerics_depth_tokens,
        numerics_gen_tokens,
        numerics_seed,
        numerics_reset_prefix_cache,
        numerics_max_kl,
        numerics_min_top1_pct,
        numerics_min_median_fork,
        numerics_no_early_stop,
        status_file,
        budget,
        screen_first,
        baseline,
        screen_cells,
        screen_min_delta_pct,
        fail_fast_delta,
        html_out,
        no_html,
        continue_on_gate_fail,
    } = a;
    let started = Instant::now();
    let strict = !no_strict;
    let replay = !no_replay;
    let defer_deep_prefill = !no_defer_deep_prefill;
    if let Some(d) = image_digest.as_deref().filter(|d| !sonde_llm::release::is_digest(d)) {
        return Err(sonde_llm::schema::config_err(format!("--image-digest {d} is not sha256:<64 hex>")));
    }
    if dram_bw_gbs.is_some_and(|v| !v.is_finite() || v <= 0.0) {
        return Err(sonde_llm::schema::config_err("--dram-bw-gbs must be a positive finite number"));
    }
    if active_bytes_gb.is_some_and(|v| !v.is_finite() || v <= 0.0) {
        return Err(sonde_llm::schema::config_err("--active-bytes-gb must be a positive finite number"));
    }
    if target_rse.is_some_and(|v| !v.is_finite() || v <= 0.0 || v > 0.25) {
        return Err(sonde_llm::schema::config_err("--target-rse must be in (0, 0.25] (e.g. 0.005 for 0.5%)"));
    }
    if floor_max_tokens.is_some_and(|v| v < 2) {
        return Err(sonde_llm::schema::config_err("--floor-max-tokens must be >= 2"));
    }
    if floor_deep_max_tokens.is_some_and(|v| v < 2) {
        return Err(sonde_llm::schema::config_err("--floor-deep-max-tokens must be >= 2"));
    }
    if floor_cycles.is_some_and(|v| v == 0 || v > 10_000) {
        return Err(sonde_llm::schema::config_err("--floor-cycles must be in 1..=10000"));
    }
    let decode_min_depth_override = prefill_decode_min_depth
        .as_deref()
        .map(|raw| {
            sonde_llm::bench::parse_token_count(raw)
                .map(|v| (v > 0).then_some(v))
                .map_err(|e| sonde_llm::schema::config_err(format!("--prefill-decode-min-depth: {e}")))
        })
        .transpose()?;
    let base_dir = out_dir.as_deref().unwrap_or(Path::new("."));
    let fused_kl = if let Some(ref ref_path) = kl_ref {
        let r = sonde_llm::kl::io::read_record(ref_path).map_err(sonde_llm::schema::config_err)?;
        let loaded_c = kl_corpus
            .as_deref()
            .map(sonde_llm::kl::sampled::load_corpus)
            .transpose()
            .map_err(sonde_llm::schema::config_err)?;
        let detected_preset = match loaded_c.as_ref() {
            None => sonde_llm::kl::preset_for_sha256(&r.corpus_sha256),
            Some(_) => None,
        };
        let expected_sha = match loaded_c.as_ref() {
            Some(c) => c.corpus_sha256.clone(),
            None => detected_preset.map_or_else(
                || sonde_llm::kl::preset_sha256(sonde_llm::kl::CorpusPreset::default()),
                sonde_llm::kl::preset_sha256,
            ),
        };
        let tier = sonde_llm::kl::same_tier(
            r.text_tier,
            loaded_c.as_ref().and_then(|c| c.text_tier),
            "--kl-ref and --kl-corpus",
        )
        .map_err(sonde_llm::schema::config_err)?;
        if r.corpus_sha256 != expected_sha {
            return Err(sonde_llm::schema::config_err(format!(
                "{}: corpus {} does not match {}",
                ref_path.display(),
                r.corpus_sha256,
                expected_sha
            )));
        }
        let kl_out_path = base_dir.join("kl.json");
        if sonde_llm::session::is_raw(tier) && !sonde_llm::hygiene::marked(&kl_out_path) {
            return Err(sonde_llm::schema::config_err(format!(
                "--out-dir is outside a directory holding {}: a raw-tier --kl-ref is private",
                sonde_llm::hygiene::PRIVATE_MARKER
            )));
        }
        let any_kl_limit =
            kl_max_kl.is_some() || kl_min_top1.is_some() || kl_max_tv.is_some() || kl_max_cvar1_tv.is_some();
        let thresholds = sonde_llm::kl::Thresholds {
            max_kl: if !any_kl_limit { Some(0.05) } else { kl_max_kl },
            min_top1: kl_min_top1,
            max_tv: kl_max_tv,
            max_cvar1_tv: kl_max_cvar1_tv,
        };
        thresholds.validate().map_err(sonde_llm::schema::config_err)?;
        Some((r, loaded_c, detected_preset.unwrap_or_default(), thresholds, kl_out_path))
    } else {
        None
    };
    let fused_numerics = if !numerics_ref.is_empty() {
        let mut refs = Vec::with_capacity(numerics_ref.len());
        for p in &numerics_ref {
            refs.push(sonde_llm::numerics::read_record(p).map_err(sonde_llm::schema::config_err)?);
        }
        sonde_llm::numerics::validate_refs_compatible(&refs).map_err(sonde_llm::schema::config_err)?;
        let overrides = sonde_llm::numerics::BoundsOverride {
            max_mean_kl: numerics_max_kl,
            min_top1_pct: numerics_min_top1_pct,
            min_median_fork: numerics_min_median_fork,
        };
        overrides.validate().map_err(sonde_llm::schema::config_err)?;
        // Resolve floor bounds upfront (offline) before spending GPU time, and warn loudly if 2+ refs are identical.
        let (pre_bounds, _) =
            sonde_llm::numerics::resolve_bounds(&refs, &overrides).map_err(sonde_llm::schema::config_err)?;
        eprintln!(
            "numerics bounds ({}): max_kl <= {:.5}, min_top1 >= {:.2}%, min_fork >= {:.1}",
            pre_bounds.source, pre_bounds.max_mean_kl, pre_bounds.min_top1_pct, pre_bounds.min_median_fork
        );
        if pre_bounds.source == "default_floor_identical_refs" {
            eprintln!(
                "warning: the {} --numerics-ref captures are token-identical (0.000000 KL); falling back to \
                 default_floor_identical_refs instead of an empirical floor — pass two distinct baseline captures \
                 or override --numerics-min-top1-pct / --numerics-max-kl",
                refs.len()
            );
        }
        let preloaded_cand = if let Some(ref cand_path) = numerics_cand {
            let rec = sonde_llm::numerics::read_record(cand_path).map_err(sonde_llm::schema::config_err)?;
            if let (Some(want), Some(got)) = (image_digest.as_deref(), rec.image_digest.as_deref())
                && want != got
            {
                return Err(sonde_llm::schema::config_err(format!(
                    "--numerics-cand {} was captured on image {got}, which contradicts --image-digest {want}",
                    cand_path.display()
                )));
            }
            Some((cand_path.clone(), rec))
        } else {
            None
        };
        let shape = sonde_llm::numerics::resolve_capture_shape(
            &refs,
            numerics_streams,
            numerics_batch_size,
            numerics_depth_tokens,
            numerics_gen_tokens,
            None,
            numerics_seed,
        );
        Some((
            refs,
            preloaded_cand,
            overrides,
            shape,
            numerics_reset_prefix_cache,
            !numerics_no_early_stop,
            base_dir.join("numerics.json"),
            base_dir.join("numerics-capture.json"),
        ))
    } else {
        None
    };
    sonde_llm::bench::receipt::check_release_note(release.as_deref(), description.as_deref())
        .map_err(|e| sonde_llm::schema::config_err(format!("--{e}")))?;
    let profile_path = resolve_profile_path(&target.profile).map(|(p, _)| p);
    let credits = load_credits(&credit, credits_from.as_deref(), profile_path.as_deref())?;
    let ramp_override = prefill_ramp
        .as_deref()
        .map(|raw| sonde_llm::bench::parse_prefill_ramp(raw).map_err(sonde_llm::schema::config_err))
        .transpose()?;
    let deep_conc_override = floor_deep_concurrency
        .as_deref()
        .map(|raw| sonde_llm::bench::parse_concurrency_list(raw).map_err(sonde_llm::schema::config_err))
        .transpose()?;
    let boot_audit_out = boot_audit_out.or_else(|| boot_log.as_ref().map(|_| base_dir.join("boot-audit.json")));
    let gate_out = gate_out.unwrap_or_else(|| base_dir.join("gate.json"));
    let receipt_out = receipt_out.unwrap_or_else(|| base_dir.join("qualify.json"));
    #[cfg(not(feature = "render"))]
    if html_out.is_some() && !no_html {
        return Err(sonde_llm::schema::config_err("--html-out requires sonde-llm built with the `render` feature"));
    }
    let html_out = if no_html { None } else { Some(html_out.unwrap_or_else(|| base_dir.join("report.html"))) };

    let mut profile = load_profile(&target.profile, target.model.as_deref())?.ok_or_else(|| {
        sonde_llm::schema::config_err(
            "qualify enforces a profile: pass --profile or --client-config (check describes a server)",
        )
    })?;
    if let Some(rungs) = ramp_override {
        profile.bench.prefill_ramp = Some(rungs);
    }
    if let Some(levels) = deep_conc_override {
        profile.bench.floor_deep_concurrency = levels;
    }
    if let Some(n) = floor_max_tokens {
        profile.bench.floor_max_tokens = n;
    }
    if let Some(n) = floor_deep_max_tokens {
        profile.bench.floor_deep_max_tokens = Some(n);
    }
    if let Some(n) = floor_cycles {
        profile.bench.floor_cycles = Some(n);
    }
    if let Some(d) = decode_min_depth_override {
        profile.bench.prefill_decode_min_depth = d;
    }
    if ceiling_shared_prefix {
        profile.bench.ceiling_shared_prefix = true;
    }
    if let Some(d) = fail_fast_delta
        && !d.is_finite()
    {
        return Err(sonde_llm::schema::config_err("--fail-fast-delta must be a finite number"));
    }
    let loaded_baseline = if let Some(ref baseline_path) = baseline {
        let baseline_receipt = read_receipt(baseline_path)?;
        baseline_receipt
            .validate()
            .map_err(|e| sonde_llm::schema::config_err(format!("{}: {e}", baseline_path.display())))?;
        Some((baseline_path.clone(), baseline_receipt))
    } else {
        None
    };
    let screen_targets = if screen_first {
        if !screen_min_delta_pct.is_finite() {
            return Err(sonde_llm::schema::config_err("--screen-min-delta-pct must be finite"));
        }
        let (baseline_path, baseline_receipt) = loaded_baseline
            .as_ref()
            .ok_or_else(|| sonde_llm::schema::config_err("--screen-first requires --baseline <QUALIFY_JSON>"))?;
        let targets =
            sonde_llm::bench::resolve_screen_targets(&profile, Some(baseline_receipt), screen_cells.as_deref())?;
        sonde_llm::bench::validate_screen_baseline(baseline_receipt, &targets, baseline_path)?;
        Some(targets)
    } else {
        None
    };

    // Optional boot-audit phase: write boot-audit.json and feed KV pool / engine args into the receipt.
    let mut parsed_boot_audit: Option<sonde_llm::bootaudit::Audit> = None;
    let effective_boot_audit = if let Some(ref log_path) = boot_log {
        let text = std::fs::read_to_string(log_path)
            .map_err(|e| sonde_llm::schema::config_err(format!("{}: {e}", log_path.display())))?;
        let audit = sonde_llm::bootaudit::audit(&text);
        let out_path = boot_audit_out.as_ref().expect("boot_audit_out set when boot_log is Some");
        write_json(out_path, &audit)?;
        println!("boot-audit: {}", out_path.display());
        parsed_boot_audit = Some(audit);
        Some(out_path.clone())
    } else {
        if let Some(ref p) = boot_audit {
            parsed_boot_audit = read_boot_audit(p).ok();
        }
        boot_audit
    };

    #[cfg(feature = "render")]
    let emit_html = |receipt: Option<&Receipt>,
                     gate: Option<&GateReport>,
                     screen: Option<&sonde_llm::bench::ScreenFirstReport>,
                     stopped_at: Option<&str>| {
        let Some(ref path) = html_out else { return };
        let html = sonde_llm::render::qualify_report::render(&sonde_llm::render::qualify_report::Input {
            receipt,
            baseline: loaded_baseline.as_ref().map(|(_, b)| b),
            gate,
            boot_audit: parsed_boot_audit.as_ref(),
            screen,
            score: None,
            stopped_at,
            elapsed_s: Some(started.elapsed().as_secs_f64()),
            tool_build: sonde_llm::schema::TOOL_BUILD,
        });
        if let Err(e) = write_rendered(path, html.as_bytes()) {
            eprintln!("warning: could not write HTML report {}: {e}", path.display());
        } else {
            println!("report: {}", sonde_llm::render::qualify_report::file_url(path));
        }
    };
    #[cfg(not(feature = "render"))]
    let emit_html = |_receipt: Option<&Receipt>,
                     _gate: Option<&GateReport>,
                     _screen: Option<&sonde_llm::bench::ScreenFirstReport>,
                     _stopped_at: Option<&str>| {
        let _ = (&html_out, &parsed_boot_audit);
    };

    let named = kl_report.iter().map(|a| kl_report_arg(a)).collect::<anyhow::Result<Vec<_>>>()?;
    if fused_kl.is_some() && named.iter().any(|(n, _)| n == sonde_llm::kl::DEFAULT_KL_NAME) {
        return Err(sonde_llm::schema::config_err(
            "--kl-ref already attaches its report as `kl`: name any extra --kl-report (NAME=PATH)",
        ));
    }
    for (i, (name, _)) in named.iter().enumerate() {
        if named[..i].iter().any(|(n, _)| n == name) {
            return Err(sonde_llm::schema::config_err(format!(
                "--kl-report {name} is given twice: name each report (NAME=PATH)"
            )));
        }
    }
    let mut kl_reports = Vec::with_capacity(named.len());
    for (name, p) in named {
        let mut summary = sonde_llm::kl::io::read_summary_or_comparison(&p).map_err(sonde_llm::schema::config_err)?;
        if let (Some(scored), Some(served)) = (&summary.candidate_image_digest, &image_digest)
            && scored != served
        {
            return Err(sonde_llm::schema::config_err(format!(
                "{}: the KL report {name} scored image {scored}, not --image-digest {served}",
                p.display()
            )));
        }
        if sonde_llm::session::is_raw(summary.text_tier) {
            summary.corpus_sha256 = key_raw_attachment(&name, &p, &summary.corpus_sha256)?;
        }
        kl_reports.push(sonde_llm::kl::NamedKl { name, summary });
    }
    let kv_pool_tokens = match (kv_pool, &effective_boot_audit) {
        (Some(n), _) => Some(n),
        (None, Some(p)) => {
            let audit = read_boot_audit(p)?;
            audit.kv.tokens
        }
        (None, None) => None,
    };
    // Only build a release manifest when a checkpoint is specified; --launcher alone is used by gate preflight.
    let manifest_built = if manifest.checkpoint_revision.is_some() || manifest.checkpoint_dir.is_some() {
        build_manifest(image_digest.as_deref(), &manifest, effective_boot_audit.as_deref(), Some(&profile))?
    } else {
        None
    };

    let mut phase_timings_s: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
    let record_phase = |timings: &mut std::collections::BTreeMap<String, f64>, name: &str, t0: Instant| {
        timings.insert(name.into(), sonde_llm::http::round3(t0.elapsed().as_secs_f64()));
    };

    // Gate phase: preflight, discovery, live, replay, optional behaviour, and cliff (with optional deferred deep prefill).
    let t_phase = Instant::now();
    let mut findings = preflight_rows(
        &target.profile,
        &profile,
        manifest.launcher.as_deref(),
        checkpoint.as_deref().or(manifest.checkpoint_dir.as_deref()),
    )?;
    record_phase(&mut phase_timings_s, "preflight", t_phase);
    let model = target.model.clone().or(profile.model.clone());
    if findings.iter().any(|f| f.status == Status::Fail) {
        if continue_on_gate_fail {
            println!(
                "warning: continuing past preflight failure (--continue-on-gate-fail); gate.json keeps every FAIL"
            );
        } else {
            let mut report = GateReport::new("gate", findings, started.elapsed().as_secs_f64(), strict, model);
            report.phase_timings_s = phase_timings_s;
            write_json(&gate_out, &report)?;
            print!("{}", report.terminal());
            println!("qualify stopped after preflight: fix the FAIL rows before qualifying the server");
            emit_html(None, Some(&report), None, Some("preflight"));
            return Ok(report.exit_code());
        }
    }

    let gate_budget = profile.live_budget_s
        + if replay { profile.replay_budget_s } else { 0.0 }
        + if behaviour { profile.behaviour.budget_s } else { 0.0 }
        + profile.cliff.budget_s;
    let total_budget = budget.unwrap_or(gate_budget + 7200.0);
    let deadline = Deadline::after(total_budget);
    let t_phase = Instant::now();
    let (ctx, discovery) = context(&target, Some(profile), deadline).await?;
    record_phase(&mut phase_timings_s, "discovery", t_phase);
    findings.push(discovery);
    let Some(ctx) = ctx else {
        let mut report = GateReport::new("gate", findings, started.elapsed().as_secs_f64(), strict, model);
        report.phase_timings_s = phase_timings_s;
        write_json(&gate_out, &report)?;
        print!("{}", report.terminal());
        emit_html(None, Some(&report), None, Some("discovery"));
        return Ok(report.exit_code());
    };
    let served_model = ctx.client.model.clone();

    let has_gate_failure = |rows: &[sonde_llm::schema::Finding]| {
        rows.iter().any(|f| {
            !sonde_llm::cliff::telemetry::is_deferred(f)
                && (f.status == Status::Fail || (strict && f.status == Status::Warn))
        })
    };

    let t_phase = Instant::now();
    let live_deadline = ctx.client.deadline.min(deadline).capped(ctx.profile.live_budget_s);
    let live_ctx = sonde_llm::check::Ctx { client: ctx.client.scoped(live_deadline), ..ctx.clone() };
    findings.extend(check::run_live(&live_ctx).await);
    record_phase(&mut phase_timings_s, "live", t_phase);
    let pre_measured_vision = if ctx.vision_expected() {
        let expected_images = sonde_llm::check::vision::INGEST_IMAGES.min(ctx.profile.min_images.max(1));
        sonde_llm::check::vision::bench_from_finding(&findings, expected_images)
    } else {
        None
    };
    if replay {
        let t_phase = Instant::now();
        if deadline.left().is_err() {
            findings.push(check::row(
                "replay",
                "budget",
                "N11",
                Status::Fail,
                "Total budget exhausted; replay not run",
                "Increase --budget.",
            ));
        } else {
            let d = deadline.capped(ctx.profile.replay_budget_s);
            let replay_ctx = sonde_llm::check::Ctx { client: ctx.client.scoped(d), ..ctx.clone() };
            findings.extend(check::context_replay::run(&replay_ctx, recorded.as_deref()).await);
        }
        record_phase(&mut phase_timings_s, "replay", t_phase);
    }
    if has_gate_failure(&findings) {
        if continue_on_gate_fail {
            println!(
                "warning: continuing past live-check failure (--continue-on-gate-fail); gate.json keeps every FAIL"
            );
        } else {
            let mut report =
                GateReport::new("gate", findings, started.elapsed().as_secs_f64(), strict, Some(served_model));
            report.phase_timings_s = phase_timings_s;
            write_json(&gate_out, &report)?;
            print!("{}", report.terminal());
            println!("qualify stopped after live checks: fix the failing rows before running cliff or bench");
            emit_html(None, Some(&report), None, Some("live checks"));
            return Ok(report.exit_code());
        }
    }
    if behaviour {
        let t_phase = Instant::now();
        findings.extend(check::run_behaviour(&ctx, deadline).await);
        record_phase(&mut phase_timings_s, "behaviour", t_phase);
        if has_gate_failure(&findings) {
            if continue_on_gate_fail {
                println!(
                    "warning: continuing past behaviour-check failure (--continue-on-gate-fail); gate.json keeps every FAIL"
                );
            } else {
                let mut report =
                    GateReport::new("gate", findings, started.elapsed().as_secs_f64(), strict, Some(served_model));
                report.phase_timings_s = phase_timings_s;
                write_json(&gate_out, &report)?;
                print!("{}", report.terminal());
                println!("qualify stopped after behaviour checks: fix the failing rows before running cliff or bench");
                emit_html(None, Some(&report), None, Some("behaviour checks"));
                return Ok(report.exit_code());
            }
        }
    }

    let mut screen_pass_report: Option<sonde_llm::bench::ScreenFirstReport> = None;
    let screen_session =
        if let (Some((baseline_path, baseline_receipt)), Some(targets)) = (&loaded_baseline, &screen_targets) {
            let t_phase = Instant::now();
            let screen_opts = sonde_llm::bench::ScreenFirstOptions {
                baseline: baseline_receipt,
                baseline_path,
                targets,
                min_delta_pct: screen_min_delta_pct,
                hardware_notes: &hardware_note,
                no_telemetry,
                status_file: status_file.clone(),
                target_rse,
            };
            let outcome = sonde_llm::bench::run_screen_first(&ctx, &screen_opts).await?;
            record_phase(&mut phase_timings_s, "screen_first", t_phase);
            match outcome {
                sonde_llm::bench::ScreenFirstOutcome::Abort(abort_report) => {
                    let mut gate_report =
                        GateReport::new("gate", findings, started.elapsed().as_secs_f64(), strict, Some(served_model));
                    gate_report.phase_timings_s = phase_timings_s;
                    write_json(&gate_out, &gate_report)?;
                    let abort_out = base_dir.join("screen-abort.json");
                    write_json(&abort_out, &abort_report)?;
                    print!("{}", abort_report.terminal());
                    println!("qualify stopped at screen-first ({})", abort_out.display());
                    emit_html(None, Some(&gate_report), Some(&abort_report), Some("screen-first"));
                    return Ok(3);
                }
                sonde_llm::bench::ScreenFirstOutcome::Pass { report, session } => {
                    print!("{}", report.terminal());
                    screen_pass_report = Some(report);
                    Some(*session)
                }
            }
        } else {
            None
        };

    // Optional fused KL check (`--kl-ref`): runs with empirical-Bernstein early stopping right after `--screen-first`
    // and before `cliff`/full `bench` so broken quant/kernel logits fail in seconds on the same live boot.
    let mut fused_kl_failed = false;
    if let Some((kl_ref_rec, kl_loaded_corpus, kl_preset, kl_thresholds, kl_out_path)) = fused_kl {
        let t_phase = Instant::now();
        let outcome = sonde_llm::kl::score_early_stop(
            &ctx,
            &kl_ref_rec,
            kl_loaded_corpus.as_ref(),
            kl_preset,
            release.clone(),
            image_digest.clone(),
            kl_thresholds,
            sonde_llm::kl::EarlyStopConfig::default(),
        )
        .await?;
        record_phase(&mut phase_timings_s, "kl", t_phase);
        match outcome {
            Ok(o) => {
                print!("{}", o.comparison.terminal());
                sonde_llm::kl::io::write(&kl_out_path, &o.comparison)?;
                println!("kl: {}", kl_out_path.display());
                let mut summary = sonde_llm::kl::KlSummary::from(&o.comparison);
                if sonde_llm::session::is_raw(summary.text_tier) {
                    summary.corpus_sha256 = key_raw_attachment("kl", &kl_out_path, &summary.corpus_sha256)?;
                }
                kl_reports.push(sonde_llm::kl::NamedKl { name: "kl".into(), summary });
                if o.comparison.status != Status::Pass {
                    findings.push(check::row(
                        "kl",
                        "kl",
                        "N12",
                        o.comparison.status,
                        format!(
                            "fused --kl-ref {}: mean KL {:.4} nats, top-1 {:.2}%, {} positions ({} uncovered)",
                            o.comparison.status,
                            o.comparison.mean_kl,
                            o.comparison.top1_agreement * 100.0,
                            o.comparison.positions,
                            o.comparison.uncovered
                        ),
                        "Inspect kl.json and fix the logit divergence or uncovered positions before promoting.",
                    ));
                }
                let kl_failed = o.comparison.status == Status::Fail || (strict && o.comparison.status == Status::Warn);
                if kl_failed {
                    fused_kl_failed = true;
                    if continue_on_gate_fail {
                        println!(
                            "warning: continuing past --kl-ref {} (--continue-on-gate-fail); kl.json and gate.json keep {}",
                            o.comparison.status, o.comparison.status
                        );
                    } else {
                        let mut report = GateReport::new(
                            "gate",
                            findings,
                            started.elapsed().as_secs_f64(),
                            strict,
                            Some(served_model),
                        );
                        report.phase_timings_s = phase_timings_s;
                        write_json(&gate_out, &report)?;
                        println!("qualify stopped at --kl-ref: KL fidelity failed before cliff/bench");
                        emit_html(None, Some(&report), screen_pass_report.as_ref(), Some("kl"));
                        return Ok(1);
                    }
                }
            }
            Err(reason) => {
                fused_kl_failed = true;
                eprintln!("FAIL: qualify --kl-ref: {reason}");
                findings.push(check::row(
                    "kl",
                    "kl",
                    "N12",
                    Status::Fail,
                    format!("fused --kl-ref failed: {reason}"),
                    "Ensure the server exposes prompt_logprobs or echo logprobs matching --kl-ref.",
                ));
                if continue_on_gate_fail {
                    println!("warning: continuing past --kl-ref error (--continue-on-gate-fail); gate.json keeps FAIL");
                } else {
                    let mut report =
                        GateReport::new("gate", findings, started.elapsed().as_secs_f64(), strict, Some(served_model));
                    report.phase_timings_s = phase_timings_s;
                    write_json(&gate_out, &report)?;
                    emit_html(None, Some(&report), screen_pass_report.as_ref(), Some("kl"));
                    return Ok(1);
                }
            }
        }
    }

    // Optional fused decode-path numerics check (`--numerics-ref`): runs right after `--kl-ref` and before
    // `cliff`/full `bench` on the same live boot, auto-saving `numerics-capture.json` for zero-boot offline reuse.
    let mut fused_numerics_failed = false;
    let mut fused_numerics_note: Option<String> = None;
    let mut fused_numerics_paths: Option<(PathBuf, Option<PathBuf>)> = None;
    if let Some((mut num_refs, preloaded_cand, mut num_overrides, num_shape, num_reset, num_early, num_out, cap_out)) =
        fused_numerics
    {
        let t_phase = Instant::now();
        let mut early_stopped: Option<String> = None;
        let (rec, saved_cap) = if let Some((cand_path, rec)) = preloaded_cand {
            println!("numerics: reusing saved candidate capture {}", cand_path.display());
            (rec, Some(cand_path))
        } else {
            let remaining_s = deadline.left().map_err(|_| anyhow::anyhow!("budget exhausted before --numerics-ref"))?;
            let label = release.clone().or_else(|| recipe_name.clone()).unwrap_or_else(|| "candidate".into());
            let opts = sonde_llm::numerics::CaptureOpts {
                base_url: target.base_url.clone(),
                model: Some(served_model.clone()),
                api_key_env: target.api_key_env.clone(),
                label,
                streams: num_shape.streams,
                batch_size: num_shape.batch_size,
                prime_concurrency: sonde_llm::numerics::DEFAULT_PRIME_CONCURRENCY,
                depth_tokens: num_shape.depth_tokens,
                gen_tokens: num_shape.gen_tokens,
                top_logprobs: num_shape.top_logprobs,
                seed: num_shape.seed,
                budget_s: remaining_s.as_secs_f64().max(1.0),
                reset_prefix_cache: num_reset,
            };
            let mut rec = if num_early {
                let (rec, why, resolved) = sonde_llm::numerics::capture_early_stop(&opts, &num_refs, &num_overrides)
                    .await
                    .map_err(|e| anyhow::anyhow!("qualify --numerics-ref: {e}"))?;
                if why.is_some() {
                    let kept = rec.streams.len();
                    for r in &mut num_refs {
                        r.streams.truncate(kept);
                    }
                    num_overrides = resolved;
                    early_stopped = why;
                }
                rec
            } else {
                sonde_llm::numerics::capture(&opts).await.map_err(|e| anyhow::anyhow!("qualify --numerics-ref: {e}"))?
            };
            rec.image_digest = image_digest.clone();
            let saved_cap = if early_stopped.is_none() {
                if let Some(dir) = cap_out.parent().filter(|d| !d.as_os_str().is_empty()) {
                    std::fs::create_dir_all(dir)?;
                }
                let compact = serde_json::to_string(&rec)?;
                std::fs::write(&cap_out, format!("{compact}\n"))?;
                Some(cap_out)
            } else {
                None
            };
            (rec, saved_cap)
        };
        let num_report =
            sonde_llm::numerics::evaluate(&num_refs, &rec, &num_overrides).map_err(sonde_llm::schema::config_err)?;
        record_phase(&mut phase_timings_s, "numerics", t_phase);
        print!("{}", num_report.format_summary());
        if let Some(why) = &early_stopped {
            println!("note: {why}");
        }
        write_json(&num_out, &num_report)?;
        println!("numerics: {}", num_out.display());
        if let Some(ref p) = saved_cap {
            println!("numerics-capture: {}", p.display());
        }
        let pairs_brief: Vec<String> = num_report
            .candidate_pairs
            .iter()
            .map(|c| format!("{}->{} KL {:.5} top1 {:.2}%", c.r#ref, c.cand, c.mean_kl, c.top1_pct))
            .collect();
        fused_numerics_note = Some(format!(
            "fused numerics {}: {} ({})",
            num_report.verdict.as_str(),
            pairs_brief.join("; "),
            num_out.file_name().and_then(|n| n.to_str()).unwrap_or("numerics.json")
        ));
        fused_numerics_paths = Some((num_out, saved_cap));
        if num_report.verdict == sonde_llm::numerics::Verdict::Shift {
            fused_numerics_failed = true;
            findings.push(check::row(
                "numerics",
                "numerics",
                "N12",
                Status::Fail,
                format!("fused --numerics-ref SHIFT: {}", pairs_brief.join("; ")),
                "Inspect numerics.json and fix the decode-path divergence before promoting.",
            ));
            if continue_on_gate_fail {
                println!(
                    "warning: continuing past --numerics-ref SHIFT (--continue-on-gate-fail); numerics.json and gate.json keep FAIL"
                );
            } else {
                let mut report =
                    GateReport::new("gate", findings, started.elapsed().as_secs_f64(), strict, Some(served_model));
                report.phase_timings_s = phase_timings_s;
                write_json(&gate_out, &report)?;
                println!("qualify stopped at --numerics-ref: decode-path numerics SHIFT before cliff/bench");
                emit_html(None, Some(&report), screen_pass_report.as_ref(), Some("numerics"));
                return Ok(1);
            }
        }
    }

    let t_phase = Instant::now();
    let deferred_before = if defer_deep_prefill {
        let d = sonde_llm::cliff::run_cliff_deferred(&ctx, false, no_telemetry).await;
        findings.extend(d.findings);
        d.before
    } else {
        findings.extend(sonde_llm::cliff::run_cliff_opts(&ctx, false, no_telemetry).await);
        None
    };
    record_phase(&mut phase_timings_s, "cliff", t_phase);

    // Stop early if any non-deferred gate row already failed (or warned under --strict).
    if has_gate_failure(&findings) {
        if continue_on_gate_fail {
            println!("warning: continuing past gate failure (--continue-on-gate-fail); gate.json keeps every FAIL");
        } else {
            let mut report =
                GateReport::new("gate", findings, started.elapsed().as_secs_f64(), strict, Some(served_model));
            report.phase_timings_s = phase_timings_s;
            write_json(&gate_out, &report)?;
            print!("{}", report.terminal());
            println!("qualify stopped after gate: fix the failing rows before running bench");
            emit_html(None, Some(&report), screen_pass_report.as_ref(), Some("gate"));
            return Ok(report.exit_code());
        }
    }

    // Bench phase: attach the VRAM sampler around the deep prefill ramp when cliff deferred its deep prefill.
    let vram_sampler =
        if deferred_before.is_some() { Some(sonde_llm::cliff::telemetry::Sampler::default()) } else { None };
    let recipe = Recipe {
        name: recipe_name.unwrap_or_else(|| served_model.clone()),
        image,
        image_digest,
        variant: ctx.profile.variant.clone(),
        manifest: manifest_built,
        release,
        description,
        credits,
        ..Default::default()
    };
    let bench_opts = sonde_llm::bench::BenchOptions {
        mode: sonde_llm::bench::Mode::Qualify,
        recipe,
        hardware_notes: hardware_note,
        no_telemetry,
        status_file,
        reuse_determinism: !no_reuse_determinism,
        vram_sampler: vram_sampler.clone(),
        run_workloads: workloads,
        dram_bandwidth_gbs: dram_bw_gbs,
        active_bytes_gb,
        baseline: loaded_baseline.as_ref().map(|(_, b)| b.clone()),
        baseline_path: loaded_baseline.as_ref().map(|(p, _)| p.clone()),
        fail_fast_delta_pct: fail_fast_delta,
        target_rse,
        pre_measured_vision,
    };
    let t_bench = Instant::now();
    let run = sonde_llm::bench::run_bench_with_session(&ctx, &bench_opts, screen_session).await?;
    record_phase(&mut phase_timings_s, "bench", t_bench);
    if let Some(warm_s) = run.ceiling_warmup_s.filter(|&s| s >= 0.5) {
        phase_timings_s.insert("ceiling_warmup".into(), warm_s);
    }

    if let Some(abort_report) = run.fail_fast_abort {
        let mut gate_report =
            GateReport::new("gate", findings, started.elapsed().as_secs_f64(), strict, Some(served_model));
        gate_report.phase_timings_s = phase_timings_s;
        write_json(&gate_out, &gate_report)?;
        let abort_out = base_dir.join("fail-fast-abort.json");
        write_json(&abort_out, &abort_report)?;
        print!("{}", abort_report.terminal());
        println!("qualify stopped early by --fail-fast-delta ({})", abort_out.display());
        emit_html(None, Some(&gate_report), Some(&abort_report), Some("fail-fast-delta"));
        return Ok(3);
    }

    // Finalize deferred N16 gpu-health and host-memory rows using bench's deeper prefill VRAM watermark.
    let mut gate_report =
        GateReport::new("gate", findings, started.elapsed().as_secs_f64(), strict, Some(served_model.clone()));
    gate_report.phase_timings_s = phase_timings_s;
    let mut receipt = run.receipt;
    if let (Some(before), Some(sampler)) = (deferred_before, vram_sampler) {
        receipt.hardware.memory = sonde_llm::cliff::telemetry::memory_telemetry(&ctx, &before, &sampler).await;
        let (gpu_row, host_row) = sonde_llm::cliff::telemetry::finish_gpu_and_host(&ctx, &before, &sampler).await;
        gate_report.replace_finding(gpu_row);
        gate_report.replace_finding(host_row);
    }
    write_json(&gate_out, &gate_report)?;
    print!("{}", gate_report.terminal());

    receipt.gates = vec![GateSummary::from(&gate_report)];
    for k in &mut kl_reports {
        if k.summary.candidate_model.is_empty() {
            k.summary.candidate_model = served_model.clone();
        }
        let (name, s) = (&k.name, &k.summary);
        if s.candidate_model != served_model {
            receipt.notes.push(format!(
                "the KL report {name} scored model {}, not the served {}",
                s.candidate_model, served_model
            ));
        }
        if s.candidate_image_digest.is_none() {
            receipt.notes.push(format!(
                "the KL report {name} names no image digest (kl record --image-digest): not tied to this image"
            ));
        }
    }
    receipt.kl_reports = kl_reports;
    if let Some(note) = fused_numerics_note {
        receipt.notes.push(note);
    }
    receipt.kv_pool_tokens = kv_pool_tokens;
    receipt.speculative = match &server_log {
        Some(p) => read_boot_audit(p)?.speculative,
        None => parsed_boot_audit.as_ref().and_then(|a| a.speculative.clone()),
    };
    receipt.validate().map_err(|e| anyhow::anyhow!("qualify produced an invalid receipt: {e}"))?;
    write_json(&receipt_out, &receipt)?;

    print_cells_table(&receipt.cells, loaded_baseline.as_ref().map(|(_, b)| b));
    print_extras(&receipt);
    for n in &receipt.notes {
        println!("note: {n}");
    }
    let bench_report =
        GateReport::new("bench", run.findings, started.elapsed().as_secs_f64(), false, Some(served_model));
    print!("{}", bench_report.terminal());
    let why = receipt.unpublishable();
    if !why.is_empty() {
        println!("not publishable: {}", why.join("; "));
    }
    println!("gate: {}", gate_out.display());
    if let Some((num_out, cap_out)) = fused_numerics_paths {
        println!("numerics: {}", num_out.display());
        if let Some(p) = cap_out {
            println!("numerics-capture: {}", p.display());
        }
    }
    println!("receipt: {}", receipt_out.display());
    #[cfg(feature = "render")]
    if let Some(path) = &card_out {
        let png = sonde_llm::render::card::png_with_theme(&receipt, &[], sonde_llm::render::ThemeChoice::Dark)?;
        write_rendered(path, &png)?;
        println!("card: {}", path.display());
    }
    emit_html(Some(&receipt), Some(&gate_report), screen_pass_report.as_ref(), None);
    let cell_errors = receipt.cells.iter().any(|c| c.errors > 0);
    Ok(
        if gate_report.exit_code() != 0
            || bench_report.exit_code() != 0
            || cell_errors
            || fused_kl_failed
            || fused_numerics_failed
        {
            1
        } else {
            0
        },
    )
}

pub(super) fn run_diff(
    base: PathBuf,
    new: PathBuf,
    threshold_pct: f64,
    markdown_out: Option<PathBuf>,
) -> anyhow::Result<i32> {
    if !threshold_pct.is_finite() {
        return Err(sonde_llm::schema::config_err("--threshold-pct must be a finite number"));
    }
    let (base, new) = (read_receipt(&base)?, read_receipt(&new)?);
    sonde_llm::bench::diff::comparable(&base, &new).map_err(sonde_llm::schema::config_err)?;
    let d = sonde_llm::bench::diff::diff(&base, &new, threshold_pct);
    print!("{}", d.terminal());
    if let Some(path) = markdown_out {
        std::fs::write(path, sonde_llm::bench::diff::to_markdown(&d))?;
    }
    Ok(if d.has_regressions() { 1 } else { 0 })
}

fn print_cells_table(cells: &[sonde_llm::bench::receipt::Cell], baseline: Option<&Receipt>) {
    let base_map = baseline.map(sonde_llm::bench::baseline_metric_map);
    if base_map.is_some() {
        println!(
            "{:<16} {:>4} {:>4} {:>5} {:>10} {:>10} {:>9} {:>9} {:>9} {:>9} {:>8}",
            "cell",
            "ok",
            "err",
            "early",
            "decode p50",
            "decode agg",
            "burst",
            "prefill",
            "ttft p50",
            "ttft p99",
            "vs base"
        );
    } else {
        println!(
            "{:<16} {:>4} {:>4} {:>5} {:>10} {:>10} {:>9} {:>9} {:>9} {:>9}",
            "cell", "ok", "err", "early", "decode p50", "decode agg", "burst", "prefill", "ttft p50", "ttft p99"
        );
    }
    let num = |x: Option<f64>| x.map_or_else(|| "—".to_string(), |v| format!("{v:.1}"));
    for c in cells {
        if let Some(ref bm) = base_map {
            let delta = match (sonde_llm::bench::cell_primary_metric(c), bm.get(&c.id).copied()) {
                (Some(m), Some(b)) if b > 0.0 => format!("{:+.1}%", (m - b) * 100.0 / b),
                _ => "—".to_string(),
            };
            println!(
                "{:<16} {:>4} {:>4} {:>5} {:>10} {:>10} {:>9} {:>9} {:>9} {:>9} {:>8}",
                c.id,
                c.requests,
                c.errors,
                c.early_stops,
                num(c.decode_tok_s_p50),
                num(c.decode_aggregate_tok_s),
                num(c.burst_tok_s),
                num(c.prefill_tok_s),
                num(c.ttft_s_p50),
                num(c.ttft_s_p99),
                delta
            );
        } else {
            println!(
                "{:<16} {:>4} {:>4} {:>5} {:>10} {:>10} {:>9} {:>9} {:>9} {:>9}",
                c.id,
                c.requests,
                c.errors,
                c.early_stops,
                num(c.decode_tok_s_p50),
                num(c.decode_aggregate_tok_s),
                num(c.burst_tok_s),
                num(c.prefill_tok_s),
                num(c.ttft_s_p50),
                num(c.ttft_s_p99)
            );
        }
    }
}

fn print_extras(receipt: &Receipt) {
    if !receipt.workloads.is_empty() {
        println!(
            "\n{:<22} {:<8} {:>5} {:>6} {:>8} {:>8} {:>10} {:>5}",
            "workload", "kind", "temp", "status", "gen", "ttft s", "decode", "tools"
        );
        for w in &receipt.workloads {
            let status = if w.error.is_some() { "err" } else { "ok" };
            let toks = w.gen_tokens.map_or_else(|| "—".into(), |v| v.to_string());
            let ttft = w.ttft_s.map_or_else(|| "—".into(), |v| format!("{v:.2}"));
            let dec = w.decode_tok_s.map_or_else(|| "—".into(), |v| format!("{v:.1}"));
            println!(
                "{:<22} {:<8} {:>5.2} {:>6} {:>8} {:>8} {:>10} {:>5}",
                w.id, w.kind, w.temperature, status, toks, ttft, dec, w.tool_calls
            );
        }
    }
    if let Some(m) = &receipt.hardware.memory {
        let kind = if m.unified { "unified" } else { "VRAM" };
        let total_gb = m.total_mib as f64 / 1024.0;
        let peak_gb = m.peak_used_mib.map_or_else(|| "—".into(), |v| format!("{:.1} GB", v as f64 / 1024.0));
        let free_gb = m.min_free_mib.map_or_else(|| "—".into(), |v| format!("{:.1} GB", v as f64 / 1024.0));
        let pressure = m.min_free_pressure_pct.map_or_else(String::new, |p| format!(", min pressure {p}% free"));
        println!(
            "memory: peak {peak_gb} / {total_gb:.1} GB {kind} (min free {free_gb}{pressure}, {} sample(s))",
            m.samples
        );
    }
    if let Some(sp) = &receipt.speculative {
        let tpc = sp.mean_tok_per_cycle.map_or_else(|| "—".into(), |v| format!("{v:.2} tok/cycle"));
        let acc = sp.accept_rate_pct.map_or_else(|| "—".into(), |v| format!("{v:.1}% accept"));
        let timing = match (sp.backbone_ms_per_cycle, sp.mtp_ms_per_cycle) {
            (Some(b), Some(m)) => format!(", backbone {b:.2} ms/cyc, mtp {m:.2} ms/cyc"),
            (Some(b), None) => format!(", backbone {b:.2} ms/cyc"),
            _ => String::new(),
        };
        println!("speculative: {} req(s), {tpc}, {acc}{timing}", sp.requests);
    }
    if let Some(rl) = receipt.decode_roofline() {
        println!(
            "roofline: c1 {:.1} tok/s · {:.1} / {:.0} GB/s DRAM ({:.1}% roofline, 1-tok ceiling {:.1} tok/s @ {:.2} GB active)",
            rl.c1_decode_tok_s,
            rl.effective_bw_gbs,
            rl.dram_bandwidth_gbs,
            rl.roofline_pct,
            rl.single_tok_ceiling_tok_s,
            rl.active_bytes_gb,
        );
    }
}
