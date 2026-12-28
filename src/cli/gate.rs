//! Gate, preflight, check, cliff, init, boot-audit, and hygiene CLI handlers.

use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::Args;
use sonde_llm::check;
use sonde_llm::http::Deadline;
use sonde_llm::hygiene;
use sonde_llm::schema::{Finding, GateReport, Status, TargetProfile};

use super::{
    Output, ProfileArgs, RowReplayArgs, Target, TierArgs, context, load_profile, read_text, write_json, write_report,
};

#[derive(Args)]
pub(crate) struct GateCmdArgs {
    #[command(flatten)]
    pub(super) target: Target,
    /// Launcher shell script or JSON argv for the preflight layer; `-` reads either from stdin.
    #[arg(long)]
    pub(super) launcher: Option<PathBuf>,
    /// Checkpoint config.json (or its directory) for the preflight vision expectation.
    #[arg(long)]
    pub(super) checkpoint: Option<PathBuf>,
    /// Also run the growing multi-agent replay (N09, N11).
    #[arg(long)]
    pub(super) replay: bool,
    /// Private local JSONL replayed after the synthetic replay.
    #[arg(long, requires = "replay")]
    pub(super) recorded: Option<PathBuf>,
    /// Also run the opt-in concurrent behaviour probes (N20 count-churn, N21 two-turn-replay, N22
    /// decode-prefill, N23 greedy-repeat), each beside its concurrency-1 control; sizes and thresholds come from
    /// the profile's `behaviour` section.
    #[arg(long, conflicts_with = "smoke")]
    pub(super) behaviour: bool,
    /// Skip the cliff layer (N14–N16).
    #[arg(long)]
    pub(super) no_cliff: bool,
    /// Skip N16 Prometheus and GPU telemetry (useful when testing through a shared gateway).
    #[arg(long, conflicts_with = "no_cliff")]
    pub(super) no_telemetry: bool,
    /// Skip cliff's redundant cold deep prefill (N14) and defer N16 gpu-health / host-memory to a subsequent
    /// `bench --mode qualify --sample-vram --gate-report <gate.json>` run.
    #[arg(long, conflicts_with = "no_cliff")]
    pub(super) defer_deep_prefill: bool,
    /// Broken-boot check after a boot, about a minute where cold prefill is fast (the deep cold prefill
    /// dominates): preflight only with --launcher or --checkpoint, discovery, the six known answers of N12,
    /// image-read, prefix-cache, effort-and-reasoning, tools-json and reasoning-history, no replay, and the cliff
    /// layer (N14 with deep prefix reuse and the deep needle, N15's mixed-prefill, N16 with VRAM sampled during
    /// the deep prefill). The rest of N01–N13, prefill-contention and the replay stay with the full gate. Its report's command is `gate --smoke`: never gate
    /// evidence for a publishable receipt.
    #[arg(long, conflicts_with_all = ["replay", "recorded", "no_cliff"])]
    pub(super) smoke: bool,
    /// Hard wall-clock seconds; default the sum of the layers' budgets (180 with --smoke; with --only, the
    /// profile's live_budget_s per wave of --concurrency repeats).
    #[arg(long)]
    pub(super) budget: Option<f64>,
    #[command(flatten)]
    pub(super) row: RowReplayArgs,
    #[command(flatten)]
    pub(super) out: Output,
}

#[derive(Args, Clone)]
pub(crate) struct InitArgs {
    /// Write only a standalone, annotated `sonde-llm.yaml` target profile (no Docker `serve.sh`) for bare-metal
    /// llama.cpp, MLX, SGLang, vLLM, or custom `/v1` servers. Defaults `--out` to `./sonde-llm.yaml`.
    #[arg(long)]
    pub(super) profile_only: bool,
    /// `vllm` or `tabby` (TabbyAPI); required unless `--profile-only` is set.
    #[arg(long, required_unless_present = "profile_only")]
    pub(super) engine: Option<sonde_llm::init::Engine>,
    /// The checkpoint (Docker starter) or served model ID (optional with `--profile-only`).
    #[arg(long, required_unless_present = "profile_only")]
    pub(super) model: Option<String>,
    /// The model name clients use (the profile's model); required unless `--profile-only` is set.
    #[arg(long, required_unless_present = "profile_only")]
    pub(super) served_name: Option<String>,
    /// Output directory (`serve.sh` + `profile.json`), or file/directory path with `--profile-only` (default
    /// `./sonde-llm.yaml`).
    #[arg(long, required_unless_present = "profile_only")]
    pub(super) out: Option<PathBuf>,
    /// Tensor-parallel size: the GPUs the container gets.
    #[arg(long, default_value_t = 1)]
    pub(super) tp: u32,
    /// How the GPUs are linked; required with --tp 2 or more.
    #[arg(long, value_parser = ["pcie", "nvlink"])]
    pub(super) interconnect: Option<String>,
    /// Listener port, published on 127.0.0.1 only.
    #[arg(long, default_value_t = 8000)]
    pub(super) port: u16,
    /// Server context length; the profile's client window is this minus its context margin.
    #[arg(long, default_value_t = 131_072)]
    pub(super) max_model_len: u64,
    /// Concurrent sequences (TabbyAPI: max_batch_size); the profile's concurrency, at most 64.
    #[arg(long, default_value_t = 8)]
    pub(super) max_num_seqs: u32,
    /// Image repository; default the engine's official public image.
    #[arg(long)]
    pub(super) image: Option<String>,
    /// The image's digest (`sha256:...`); without it serve.sh carries a placeholder that cannot be pulled.
    /// `--image-id` is the same flag.
    #[arg(long, alias = "image-id")]
    pub(super) image_digest: Option<String>,
    /// The chat template's reasoning parser (vLLM --reasoning-parser; TabbyAPI's own parser is always on and the name
    /// is recorded in the profile). Also declares reasoning_history.
    #[arg(long)]
    pub(super) reasoning_parser: Option<String>,
    /// The chat template's tool-call parser (vLLM --tool-call-parser; TabbyAPI tool_format, default auto).
    #[arg(long)]
    pub(super) tool_parser: Option<String>,
    /// Serve images; otherwise the recipe is text-only (vLLM --language-model-only).
    #[arg(long)]
    pub(super) vision: bool,
    /// Overwrite an existing serve.sh, profile.json, or sonde-llm.yaml.
    #[arg(long)]
    pub(super) force: bool,
}

pub(super) fn run_init(a: InitArgs) -> anyhow::Result<i32> {
    if a.profile_only {
        let out = a.out.unwrap_or_else(|| PathBuf::from("sonde-llm.yaml"));
        let opts = sonde_llm::init::ProfileOnlyOptions {
            model: a.served_name.or(a.model),
            port: a.port,
            max_model_len: a.max_model_len,
            max_num_seqs: a.max_num_seqs,
            reasoning_parser: a.reasoning_parser,
            tool_parser: a.tool_parser,
            vision: a.vision,
            out,
            force: a.force,
        };
        let path = sonde_llm::init::write_profile_only(&opts)?;
        println!("wrote {}", path.display());
        println!(
            "next: edit thresholds in {p}, then run:\n  sonde-llm check --base-url http://127.0.0.1:{port}/v1\n  sonde-llm bench --quick --base-url http://127.0.0.1:{port}/v1 --card-out bench.png\n(auto-discovered when named ./sonde-llm.yaml; pass --no-profile to run zero-config)",
            p = path.display(),
            port = opts.port,
        );
        return Ok(0);
    }
    let out = a.out.expect("clap requires --out without --profile-only");
    let opts = sonde_llm::init::Options {
        engine: a.engine.expect("clap requires --engine without --profile-only"),
        model: a.model.expect("clap requires --model without --profile-only"),
        served_name: a.served_name.expect("clap requires --served-name without --profile-only"),
        out: out.clone(),
        tp: a.tp,
        interconnect: a.interconnect,
        port: a.port,
        max_model_len: a.max_model_len,
        max_num_seqs: a.max_num_seqs,
        image: a.image,
        image_digest: a.image_digest,
        reasoning_parser: a.reasoning_parser,
        tool_parser: a.tool_parser,
        vision: a.vision,
        force: a.force,
    };
    let starter = sonde_llm::init::write(&opts)?;
    let (sh, profile) = (out.join("serve.sh"), out.join("profile.json"));
    println!("wrote {}\nwrote {}", sh.display(), profile.display());
    for note in &starter.notes {
        println!("note: {note}");
    }
    println!(
        "next, before the first boot:\n  sonde-llm preflight --launcher {sh} --profile {p} --strict\nthen boot it (serve.sh, or the host wrapper that calls it) and, once /v1/models answers:\n  sonde-llm gate --smoke --base-url http://127.0.0.1:{port}/v1 --profile {p} --launcher {sh}",
        sh = sh.display(),
        p = profile.display(),
        port = opts.port,
    );
    Ok(0)
}

pub(super) async fn run_check(
    target: Target,
    replay: bool,
    recorded: Option<PathBuf>,
    behaviour: bool,
    tier: TierArgs,
    budget: Option<f64>,
    out: Output,
) -> anyhow::Result<i32> {
    let started = Instant::now();
    let profile = load_profile(&target.profile, target.model.as_deref())?;
    // A wrong or edited seed file is invalid input: refuse it (exit 2) before contacting the server.
    let seed = tier
        .tier_verify
        .as_deref()
        .map(sonde_llm::check::tier::Seed::read)
        .transpose()
        .map_err(sonde_llm::schema::config_err)?;
    let budget = budget.unwrap_or_else(|| {
        let p = profile.clone().unwrap_or_default();
        p.live_budget_s
            + if replay { p.replay_budget_s } else { 0.0 }
            + if behaviour { p.behaviour.budget_s } else { 0.0 }
    });
    let deadline = Deadline::after(budget);
    let (ctx, discovery) = context(&target, profile, deadline).await?;
    let mut findings = vec![discovery];
    let model = ctx.as_ref().map(|c| c.client.model.clone());
    if let Some(ctx) = ctx {
        if let Some(path) = tier.tier_seed {
            findings.extend(sonde_llm::check::tier::run_seed(&ctx, &path).await);
        } else if let Some(seed) = seed {
            if seed.model != ctx.client.model {
                return Err(sonde_llm::schema::config_err(format!(
                    "the tier seed was written for model {} and this server serves {}",
                    seed.model, ctx.client.model
                )));
            }
            findings.extend(sonde_llm::check::tier::run_verify(&ctx, &seed).await);
        } else {
            findings.extend(check::run_check(&ctx, replay, recorded.as_deref(), deadline).await);
            if behaviour {
                findings.extend(check::run_behaviour(&ctx, deadline).await);
            }
        }
    }
    let report = GateReport::new("check", findings, started.elapsed().as_secs_f64(), out.strict, model);
    write_report(&report, &out)?;
    Ok(report.exit_code())
}

/// Preflight rows for a loaded profile; client-config rows point at the client file's lines.
pub(super) fn preflight_rows(
    args: &ProfileArgs,
    profile: &TargetProfile,
    launcher: Option<&Path>,
    checkpoint: Option<&Path>,
) -> anyhow::Result<Vec<Finding>> {
    for path in checkpoint.iter() {
        if !path.exists() {
            return Err(sonde_llm::schema::config_err(format!("{}: no such file", path.display())));
        }
    }
    let client_model = profile.client.as_ref().and_then(|c| c.id.clone()).unwrap_or_default();
    let client = args.client_config.as_deref().map(|path| sonde_llm::preflight::ClientSource {
        path,
        provider: args.provider.as_deref().unwrap_or_default(),
        model: &client_model,
    });
    // `--launcher -` is the JSON argv a launcher's own --print-argv prints; nothing is executed here.
    if launcher.is_some_and(|path| path == Path::new("-")) {
        use std::io::Read as _;
        let mut text = String::new();
        std::io::stdin()
            .read_to_string(&mut text)
            .map_err(|e| sonde_llm::schema::config_err(format!("--launcher -: {e}")))?;
        return Ok(sonde_llm::preflight::run_preflight_text_with(&text, profile, checkpoint, client));
    }
    for path in launcher.iter() {
        if !path.exists() {
            return Err(sonde_llm::schema::config_err(format!("{}: no such file", path.display())));
        }
    }
    Ok(sonde_llm::preflight::run_preflight_with(launcher, profile, checkpoint, client))
}

pub(super) fn run_preflight(
    launcher: Option<PathBuf>,
    args: ProfileArgs,
    model: Option<String>,
    checkpoint: Option<PathBuf>,
    out: Output,
) -> anyhow::Result<i32> {
    let started = Instant::now();
    let profile = load_profile(&args, model.as_deref())?.unwrap_or_default();
    let findings = preflight_rows(&args, &profile, launcher.as_deref(), checkpoint.as_deref())?;
    let report =
        GateReport::new("preflight", findings, started.elapsed().as_secs_f64(), out.strict, model.or(profile.model));
    write_report(&report, &out)?;
    let code = report.exit_code();
    if code == 0 {
        println!("PREFLIGHT_OK");
    }
    Ok(code)
}

pub(super) async fn run_cliff(
    target: Target,
    no_telemetry: bool,
    budget: Option<f64>,
    out: Output,
) -> anyhow::Result<i32> {
    let started = Instant::now();
    let profile = load_profile(&target.profile, target.model.as_deref())?;
    let budget = budget.unwrap_or_else(|| profile.clone().unwrap_or_default().cliff.budget_s);
    let (ctx, discovery) = context(&target, profile, Deadline::after(budget)).await?;
    let mut findings = vec![discovery];
    let model = ctx.as_ref().map(|c| c.client.model.clone());
    if let Some(ctx) = ctx {
        findings.extend(sonde_llm::cliff::run_cliff_opts(&ctx, false, no_telemetry).await);
    }
    let report = GateReport::new("cliff", findings, started.elapsed().as_secs_f64(), out.strict, model);
    write_report(&report, &out)?;
    Ok(report.exit_code())
}

/// `gate --smoke`'s hard cap: three times its one-minute target, room for a slower prefill.
const SMOKE_BUDGET_S: f64 = 180.0;

#[allow(clippy::too_many_arguments)]
pub(super) async fn run_gate(
    target: Target,
    launcher: Option<PathBuf>,
    checkpoint: Option<PathBuf>,
    replay: bool,
    recorded: Option<PathBuf>,
    behaviour: bool,
    no_cliff: bool,
    no_telemetry: bool,
    defer_deep_prefill: bool,
    smoke: bool,
    budget: Option<f64>,
    out: Output,
) -> anyhow::Result<i32> {
    let started = Instant::now();
    let command = if smoke { sonde_llm::schema::SMOKE_COMMAND } else { "gate" };
    let profile = load_profile(&target.profile, target.model.as_deref())?.ok_or_else(|| {
        sonde_llm::schema::config_err(
            "gate enforces a profile: pass --profile or --client-config (check describes a server)",
        )
    })?;
    let mut findings = if smoke && launcher.is_none() && checkpoint.is_none() {
        Vec::new()
    } else {
        preflight_rows(&target.profile, &profile, launcher.as_deref(), checkpoint.as_deref())?
    };
    let model = target.model.clone().or(profile.model.clone());
    // A launcher that cannot serve the contract is fixed before anyone touches the server.
    if findings.iter().any(|f| f.status == Status::Fail) {
        let report = GateReport::new(command, findings, started.elapsed().as_secs_f64(), out.strict, model);
        write_report(&report, &out)?;
        println!("gate stopped after preflight: fix the FAIL rows before qualifying the server");
        return Ok(report.exit_code());
    }
    let budget = budget.unwrap_or(if smoke {
        SMOKE_BUDGET_S
    } else {
        profile.live_budget_s
            + if replay { profile.replay_budget_s } else { 0.0 }
            + if behaviour { profile.behaviour.budget_s } else { 0.0 }
            + if no_cliff { 0.0 } else { profile.cliff.budget_s }
    });
    let deadline = Deadline::after(budget);
    let (ctx, discovery) = context(&target, Some(profile), deadline).await?;
    findings.push(discovery);
    let model = ctx.as_ref().map(|c| c.client.model.clone()).or(model);
    if let Some(ctx) = ctx {
        if smoke {
            findings.extend(check::run_smoke_live(&ctx, deadline).await);
        } else {
            findings.extend(check::run_check(&ctx, replay, recorded.as_deref(), deadline).await);
            if behaviour {
                findings.extend(check::run_behaviour(&ctx, deadline).await);
            }
        }
        // The smoke keeps the whole cliff layer: at the defaults N15 costs about 8 s (a 1 s settle, a 32K-token cold
        // prefill of ~2.5 s at 13K tok/s, a 4 s recovery wait), under the ~10 s it can spare.
        if !no_cliff {
            if defer_deep_prefill {
                findings.extend(sonde_llm::cliff::run_cliff_deferred(&ctx, smoke, no_telemetry).await.findings);
            } else {
                findings.extend(sonde_llm::cliff::run_cliff_opts(&ctx, smoke, no_telemetry).await);
            }
        }
    }
    let report = GateReport::new(command, findings, started.elapsed().as_secs_f64(), out.strict, model);
    write_report(&report, &out)?;
    Ok(report.exit_code())
}

/// `gate --only`: one row's probe, repeated (see [`RowReplayArgs`]).
pub(super) async fn run_row_replay(
    target: Target,
    a: RowReplayArgs,
    budget: Option<f64>,
    out: Output,
) -> anyhow::Result<i32> {
    use sonde_llm::check::row_replay;
    use sonde_llm::schema::config_err;
    let started = Instant::now();
    let profile = load_profile(&target.profile, target.model.as_deref())?.ok_or_else(|| {
        config_err("gate --only replays a gate row under its profile: pass --profile or --client-config")
    })?;
    let id = a.only.unwrap_or_default();
    if let Some(why) = row_replay::refusal(&profile, &id) {
        return Err(config_err(why));
    }
    let opts = row_replay::Options {
        id,
        repeats: a.repeats.unwrap_or(row_replay::DEFAULT_REPEATS),
        concurrency: a.concurrency.unwrap_or(1),
        max_tokens: a.max_tokens,
        margin: a.margin,
    };
    // The counted repeats in waves of --concurrency, plus --margin's uncounted repeats (with the fields, then without).
    let waves = opts.repeats.div_ceil(opts.concurrency) + if opts.margin { 2 } else { 0 };
    let budget = budget.unwrap_or(profile.live_budget_s * f64::from(waves));
    let model = target.model.clone().or(profile.model.clone());
    let (ctx, discovery) = context(&target, Some(profile), Deadline::after(budget)).await?;
    let Some(ctx) = ctx else {
        let elapsed = started.elapsed().as_secs_f64();
        let why = format!("discovery failed: {}", discovery.detail);
        print!("{}", GateReport::new(row_replay::COMMAND, vec![discovery], elapsed, false, None).terminal());
        if let Some(path) = &out.json_out {
            write_json(path, &row_replay::Report::unreached(&opts, model, why))?;
        }
        return Ok(1);
    };
    let report = row_replay::run(&ctx, &opts).await.map_err(config_err)?;
    print!("{}", report.terminal());
    if let Some(path) = &out.json_out {
        write_json(path, &report)?;
    }
    Ok(report.exit_code())
}

pub(crate) struct BootAuditArgs {
    pub(super) log: PathBuf,
    pub(super) baseline: Option<PathBuf>,
    pub(super) thresholds: sonde_llm::bootaudit::Thresholds,
    pub(super) json_out: Option<PathBuf>,
    pub(super) json: bool,
    pub(super) strict: bool,
    pub(super) profile: Option<PathBuf>,
}

/// A boot log has no swap counter. `telemetry.swap_warn_mib` is the allowance `gate` and `cliff` apply to
/// `host-memory`; loading the profile here rejects a file those commands would reject, and reads that allowance.
fn boot_swap_warn_mib(path: &Path) -> anyhow::Result<u64> {
    let profile = TargetProfile::load(path)?;
    profile.validate()?;
    Ok(profile.telemetry.swap_warn_limit())
}

pub(super) fn run_boot_audit(a: BootAuditArgs) -> anyhow::Result<i32> {
    use sonde_llm::bootaudit::{Audit, SCHEMA, audit};
    if let Some(path) = &a.profile {
        let _swap_warn_mib = boot_swap_warn_mib(path)?;
    }
    let mut report = audit(&read_text(&a.log)?);
    if let Some(path) = &a.baseline {
        let text = read_text(path)?;
        // An audit saved with --json-out, else a log.
        let base = match serde_json::from_str::<Audit>(&text) {
            Ok(b) if b.schema == SCHEMA => b,
            _ => audit(&text),
        };
        report.against(&base, a.thresholds);
    }
    if a.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", report.terminal());
    }
    if let Some(path) = &a.json_out {
        write_json(path, &report)?;
    }
    Ok(if a.strict && report.status != Status::Pass { 1 } else { 0 })
}

pub(super) fn run_hygiene(paths: Vec<PathBuf>, deny_file: Option<PathBuf>, git_history: bool) -> anyhow::Result<i32> {
    let deny = match &deny_file {
        Some(p) => Some(
            std::fs::read_to_string(p).map_err(|e| sonde_llm::schema::config_err(format!("{}: {e}", p.display())))?,
        ),
        None => None,
    };
    // An empty deny file would print "private patterns included" while scanning for none.
    if deny
        .as_deref()
        .is_some_and(|d| d.lines().map(str::trim).all(|l| l.is_empty() || l.starts_with('#') || l.starts_with('@')))
    {
        return Err(sonde_llm::schema::config_err("the deny file has no patterns"));
    }
    let rules =
        hygiene::rules(deny.as_deref()).map_err(|e| sonde_llm::schema::config_err(format!("deny file: {e}")))?;
    let acknowledged = hygiene::acknowledged_commits(deny.as_deref())
        .map_err(|e| sonde_llm::schema::config_err(format!("deny file: {e}")))?;
    let roots = if paths.is_empty() { vec![PathBuf::from(".")] } else { paths };
    let mut hits = Vec::new();
    for root in &roots {
        hits.extend(hygiene::scan(root, &rules)?);
        if git_history {
            let history = hygiene::scan_history(root, &rules, &acknowledged)?;
            for h in &history.acknowledged {
                println!(
                    "acknowledged: {}:{}: {} (reword before the history is published)",
                    h.path.display(),
                    h.line,
                    h.label
                );
            }
            hits.extend(history.hits);
        }
    }
    for h in &hits {
        println!("{}:{}: {}", h.path.display(), h.line, h.label);
    }
    if hits.is_empty() {
        println!(
            "HYGIENE_OK ({} rules{}{})",
            rules.len(),
            if deny_file.is_some() { ", private patterns included" } else { ", generic secrets only" },
            if git_history { ", commit messages included" } else { "" }
        );
        Ok(0)
    } else {
        Ok(1)
    }
}
