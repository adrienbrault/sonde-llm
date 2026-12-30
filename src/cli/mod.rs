//! CLI grammar, shared argument types, common I/O helpers, and command dispatch.

pub(crate) mod bench;
pub(crate) mod compare;
#[cfg(unix)]
pub(crate) mod experiment;
pub(crate) mod fidelity;
pub(crate) mod gate;
pub(crate) mod publish;
pub(crate) mod session;

use std::path::{Path, PathBuf};

use clap::{Args, Parser, Subcommand};
use serde_json::json;
use sonde_llm::bench::receipt::Receipt;
use sonde_llm::check::{self, Ctx};
use sonde_llm::http::{ApiError, Client, Deadline};
use sonde_llm::hygiene;
use sonde_llm::schema::{ConfigError, Finding, GateReport, Status, TargetProfile, client_entry};

use bench::{BenchArgs, BenchCmdArgs, QualifyArgs, run_bench, run_diff, run_qualify};
use compare::{
    MeasureArgs, MeasureCmdArgs, PlanArgs, ProfileCmd, ScoreArgs, ScoreCmdArgs, ScreenArgs, VerdictCmdArgs,
    run_measure, run_plan, run_profile, run_score, run_screen, run_verdict,
};
#[cfg(unix)]
use experiment::{ExperimentCmd, run_experiment};
use fidelity::{IdentityCmd, KlCmd, NumericsArgs, run_identity, run_kl, run_numerics};
use gate::{
    BootAuditArgs, GateCmdArgs, InitArgs, run_boot_audit, run_check, run_cliff, run_gate, run_hygiene, run_init,
    run_preflight, run_row_replay,
};
pub(crate) use publish::Release;
use publish::{RecipeCmd, run_recipe, run_release};
#[cfg(feature = "render")]
use publish::{RenderArgs, RenderTheme, run_compare, run_history, run_quant_card, run_render};
use session::{ReplayCmd, SessionCmd, run_replay, run_replay_pair, run_session};

const COMMAND_GROUPS_HELP: &str = "\
Command groups:
  Core (start here — zero-config or profile):
    check, bench, kl, compare, qualify, preflight, gate, cliff, init
  Fidelity, paired A/B & profiling:
    identity, numerics, measure, verdict, screen, score, diff, boot-audit, profile
  Lab orchestration, replay, recipes & releases:
    plan, experiment, run, session, replay, render, quant-card, history, recipe, release, hygiene";

#[derive(Parser)]
#[command(
    name = "sonde-llm",
    version = sonde_llm::schema::LONG_VERSION,
    about = "Qualify, gate, benchmark and release OpenAI-compatible LLM servers",
    after_help = COMMAND_GROUPS_HELP
)]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) command: Command,
}

#[derive(Args, Clone, Default)]
pub(crate) struct Target {
    /// Server base URL including /v1 (e.g. http://127.0.0.1:8000/v1).
    #[arg(long, alias = "url")]
    pub(super) base_url: String,
    /// Model ID; default: the profile's model, else the first model /v1/models lists.
    #[arg(long)]
    pub(super) model: Option<String>,
    /// Name of an environment variable that holds the API key (never the key itself).
    #[arg(long)]
    pub(super) api_key_env: Option<String>,
    #[command(flatten)]
    pub(super) profile: ProfileArgs,
}

/// Project-local target profile names auto-discovered in the current working directory.
pub(crate) const AUTO_PROFILE_NAMES: [&str; 3] = ["sonde-llm.yaml", "sonde-llm.yml", "sonde-llm.json"];
/// Environment variable naming a default target profile path.
pub(crate) const ENV_PROFILE: &str = "SONDE_PROFILE";

#[derive(Args, Clone, Default)]
pub(crate) struct ProfileArgs {
    /// Target profile (JSON or YAML). If omitted, checks `$SONDE_PROFILE` and `./sonde-llm.{yaml,yml,json}`;
    /// without any, `check` and `bench --quick` run in zero-config discovery mode.
    #[arg(long)]
    pub(super) profile: Option<PathBuf>,
    /// Ignore `$SONDE_PROFILE` and any `./sonde-llm.{yaml,yml,json}` in the current directory (force zero-config).
    #[arg(long, conflicts_with_all = ["profile", "client_config"])]
    pub(super) no_profile: bool,
    /// Client config with a providers/models map; selects --provider/--model.
    #[arg(long, requires = "provider")]
    pub(super) client_config: Option<PathBuf>,
    #[arg(long)]
    pub(super) provider: Option<String>,
}

#[derive(Args, Clone)]
pub(crate) struct Output {
    /// Write the full structured report here (`--out` is the same flag).
    #[arg(long, alias = "out")]
    pub(super) json_out: Option<PathBuf>,
    /// Exit nonzero on WARN (incomplete coverage) too.
    #[arg(long)]
    pub(super) strict: bool,
}

/// `gate --only`: one gate row replayed alone.
#[derive(Args, Clone, Default)]
pub(crate) struct RowReplayArgs {
    /// Replay one gate row instead of running the gate: that row's own probe (prompt, matcher, request settings),
    /// `--repeats` times with up to `--concurrency` in flight. Prints per repeat PASS/FAIL with the matcher's detail,
    /// and per request the finish reason, completion tokens, effective max_tokens and the answer; then the pass count,
    /// finish reasons, completion tokens p50/p90/max and how many requests hit the cap. Rows that cannot run alone
    /// (multi-row probes, or rows whose repeats would find the earlier repeat's prefix or image cached; image rows
    /// without `vision: true`) are refused with the replayable IDs. A request that gets no response fails its repeat.
    /// Its report (`--json-out`, schema sonde-llm/gate-row-replay/v1, command `gate --only`, also written when
    /// discovery fails) is never gate evidence. Exits 0 when every repeat passes, 1 when one does not or discovery
    /// fails, 2 on an unknown or unreplayable ID or bad options.
    #[arg(
        long,
        value_name = "CHECK_ID",
        conflicts_with_all = [
            "launcher", "checkpoint", "replay", "recorded", "no_cliff", "no_telemetry", "smoke", "strict"
        ]
    )]
    pub(super) only: Option<String>,
    /// With --only: repeats (default 10).
    #[arg(long, requires = "only", value_parser = clap::value_parser!(u32).range(1..))]
    pub(super) repeats: Option<u32>,
    /// With --only: repeats in flight at once (default 1, as the gate sends them); more stresses batching.
    #[arg(long, requires = "only", value_parser = clap::value_parser!(u32).range(1..))]
    pub(super) concurrency: Option<u32>,
    /// With --only: send every request of the probe at this max_tokens instead of its own; the report states both.
    #[arg(long, requires = "only", value_parser = clap::value_parser!(u64).range(1..))]
    pub(super) max_tokens: Option<u64>,
    /// With --only: ask for top logprobs on the same requests and report the first answer token's top-1 minus top-2
    /// logprob, and the sampled token when it is not the top-1. A server that returns none, or refuses the fields on
    /// one uncounted repeat of the row sent first (an HTTP 400/422 that goes away without them), reports the margin as
    /// unavailable; the counted repeats then go without the fields.
    #[arg(long, requires = "only")]
    pub(super) margin: bool,
}

/// `check --tier-seed` / `--tier-verify`: the KV-tier restart row, around a restart the operator performs.
#[derive(Args)]
pub(crate) struct TierArgs {
    /// Write a KV-tier persistence seed: K nonce-unique prefixes, each proven a hit on a resend, with their digests,
    /// prompt sizes, cold TTFTs and the server's start time. Runs the `tier-persist` row beside the usual `models`
    /// discovery row.
    #[arg(long, value_name = "FILE", conflicts_with_all = ["tier_verify", "replay", "behaviour"])]
    pub(super) tier_seed: Option<PathBuf>,
    /// Resend a seed's prefixes once after a restart, for one token, and report whether the KV tier kept them and
    /// whether the restart is shown by the server's start time. Runs the `tier-persist` row beside the usual `models`
    /// discovery row.
    #[arg(long, value_name = "FILE", conflicts_with_all = ["tier_seed", "replay", "behaviour"])]
    pub(super) tier_verify: Option<PathBuf>,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum Command {
    /// Capability and contract checklist (N01–N13) against a running server.
    ///
    /// `--tier-seed FILE` and `--tier-verify FILE` run the KV-tier restart row (N24) beside the usual `models`
    /// discovery row: the first caches a set of nonce-unique prefixes and writes their evidence and the server's start
    /// time, the second resends them after the restart.
    #[command(display_order = 1)]
    Check {
        #[command(flatten)]
        target: Target,
        /// Also run the growing multi-agent replay (N09, N11).
        #[arg(long)]
        replay: bool,
        /// Private local JSONL replayed after the synthetic replay (never copied into output).
        #[arg(long, requires = "replay")]
        recorded: Option<PathBuf>,
        /// Also run the opt-in concurrent behaviour probes (N20 count-churn, N21 two-turn-replay, N22
        /// decode-prefill, N23 greedy-repeat), each beside its concurrency-1 control; sizes and thresholds come from
        /// the profile's `behaviour` section.
        #[arg(long)]
        behaviour: bool,
        #[command(flatten)]
        tier: TierArgs,
        /// Hard wall-clock seconds for the whole command.
        #[arg(long)]
        budget: Option<f64>,
        #[command(flatten)]
        out: Output,
    },
    /// Write a starter target profile (`--profile-only`, annotated `sonde-llm.yaml` for any `/v1` server) or a
    /// Day-0 Docker launcher (`serve.sh`) and `profile.json` for vLLM / TabbyAPI.
    ///
    /// With `--profile-only`, writes a standalone `sonde-llm.yaml` (auto-discovered from the current directory by all
    /// commands unless `--no-profile` is passed) so bare-metal llama.cpp, MLX, SGLang, vLLM, or custom `/v1` users can
    /// customize checks and thresholds without Docker. Otherwise writes `<out>/serve.sh` and `<out>/profile.json`
    /// passing `preflight --strict`. Exits 2 without writing on invalid options or existing files (see `--force`).
    #[command(display_order = 9)]
    Init(Box<InitArgs>),
    /// Static offline checks for launcher flags (never executed), client config, and profile fixtures.
    ///
    /// Prints PREFLIGHT_OK last when the exit code is 0.
    #[command(display_order = 6)]
    Preflight {
        /// Launcher shell script, a JSON argv file (`["run", ..., IMAGE, <engine args>]`), or `-` to read either
        /// from stdin (e.g. `<launcher> --print-argv | sonde-llm preflight --launcher - ...`).
        #[arg(long, conflicts_with = "launcher_pos")]
        launcher: Option<PathBuf>,
        /// Optional positional launcher path (same as `--launcher <PATH>`).
        #[arg(value_name = "LAUNCHER", conflicts_with = "launcher")]
        launcher_pos: Option<PathBuf>,
        #[command(flatten)]
        profile: ProfileArgs,
        /// Model ID selecting the client config entry; default: the profile's model.
        #[arg(long)]
        model: Option<String>,
        /// Checkpoint config.json (or its directory): a vision_config means the checkpoint can serve images.
        #[arg(long)]
        checkpoint: Option<PathBuf>,
        #[command(flatten)]
        out: Output,
    },
    /// Performance cliffs and hardware health under load (N14–N16).
    ///
    /// Tests long-context concurrency, prefill-during-decode contention, Prometheus metrics, and GPU telemetry. Loads
    /// the server for several minutes.
    #[command(display_order = 8)]
    Cliff {
        #[command(flatten)]
        target: Target,
        /// Skip N16 Prometheus and GPU telemetry (useful when testing through a shared gateway).
        #[arg(long)]
        no_telemetry: bool,
        /// Hard wall-clock seconds; default the profile's cliff.budget_s.
        #[arg(long)]
        budget: Option<f64>,
        #[command(flatten)]
        out: Output,
    },
    /// Run preflight, check (with optional replay), and cliff under one budget (`--smoke` for a ~1 min boot check,
    /// `--only <row>` to replay one row).
    ///
    /// Stops before contacting the server if preflight fails.
    #[command(display_order = 7)]
    Gate(Box<GateCmdArgs>),
    /// Fixed-work floor/ceiling measurements and a determinism digest, written to receipt.json; `--mode sweep`
    /// instead climbs concurrency in one closed loop to the knee.
    ///
    /// Each qualify cell also records the server's cache pressure from its Prometheus metrics (telemetry.metrics_url,
    /// default `<server root>/metrics`), scraped just before, every half second during, and just after the cell: the
    /// peak KV-cache usage and the preemption counter's growth. A cell that preempted is noted (its throughput
    /// includes recompute); without metrics the cells carry neither and the receipt says so once. `--no-telemetry`
    /// turns the scrapes off.
    #[command(display_order = 2)]
    Bench(Box<BenchCmdArgs>),
    /// Combined qualification run: optional boot-audit + `gate --replay --strict` + `bench --mode qualify` in one
    /// invocation, deferring cliff's redundant cold deep prefill so N16 VRAM and host-memory watermarks are measured
    /// directly during bench's deeper max-context prefill ramp.
    #[command(display_order = 5)]
    Qualify(Box<QualifyArgs>),
    /// Collect one synchronized steady-state block for an A/B speed comparison.
    ///
    /// Measures every shape of the profile's `bench.shapes` in steady passes on prompts fixed by `--seed` and
    /// `--block`, written as a receipt (never publishable). Exits 1 when a shape could not be measured.
    #[command(display_order = 12)]
    Measure(Box<MeasureCmdArgs>),
    /// Fast workload-weighted screen over the top-weight shapes of a private workload profile.
    ///
    /// Runs only the top `--top-cells` highest-weight shapes (default 3) using interleaved in-boot pairs (with
    /// optional `--toggle-file`/`--toggle-cmd` and `--telemetry`), plus an optional fast teacher-forced KL canary
    /// (`--kl-canary <positions>` against `--kl-ref`), scores the result directly against the workload weights, and
    /// prints one decision line (`KEEP` / `KILL` / `ESCALATE`). Exits 0 KEEP, 1 KILL, 2 invalid input, 3 ESCALATE.
    #[command(display_order = 14)]
    Screen(Box<ScreenArgs>),
    /// Decide a paired sequential A/B speed comparison offline from `measure` blocks.
    ///
    /// Pairs blocks of two arms by block index, shape by shape. Reads receipts only. A pair whose cell either arm's
    /// `measure` voided is dropped for that shape; a candidate-heavy void refuses a PASS. Exits 0 PASS, 1 FAIL or
    /// VOID, 2 not comparable, 3 MORE (measure the printed block in the printed arm order, then run verdict again).
    #[command(display_order = 13)]
    Verdict(Box<VerdictCmdArgs>),
    /// Score completed paired measure blocks against a private workload profile.
    ///
    /// Runs the same verdict gate once (PASS/FAIL/VOID/MORE) over the blocks, then weighs every covered shape's
    /// measured request time (`ttft_s_p50 + answer_tokens / decode_tok_s`) by the exact shape-ID weights of
    /// `--workload`. It is not a promotion gate. Exits 0 `decided`; 1 `not_met`, `covered`, `blocked` or
    /// `insufficient`; 2 invalid input, incomparable blocks or `not_decidable` (old qualify receipts). `verdict`'s own
    /// 0/1/2/3 map is unchanged.
    #[command(display_order = 15)]
    Score(Box<ScoreCmdArgs>),
    /// Plan a paired comparison offline: which cells a run can decide, its cost, its faults and the one next action.
    ///
    /// Reads the profile, a private workload profile, declared costs and optional evidence (measure blocks, declared
    /// `sonde-llm/legacy-pair/v1` summaries) and writes DIR/plan.json (`sonde-llm/experiment-plan/v1`) and DIR/plan.md.
    /// Readiness is verdict-level, never a measurement decision; an unknown cost stays unknown. Opens no socket; with
    /// `--created-utc` the same inputs give byte-identical output. Exits 0 decidable, 1 descriptive or blocked, 2
    /// invalid input.
    #[command(display_order = 20)]
    Plan(Box<PlanArgs>),
    /// Run a saved plan against a host through its adapter, resumably, or read a run directory's state.
    ///
    /// The host adapter (`sonde-llm/host-adapter/v1`, docs/experiment-runner.md) is an executable run once per verb
    /// (`boot`, `verify`, `restore`): request JSON on stdin, one reply JSON on stdout. Every step is journaled in
    /// RUN/journal.jsonl before it happens, so a later invocation reconciles the host first.
    #[cfg(unix)]
    #[command(subcommand, display_order = 21)]
    Experiment(Box<ExperimentCmd>),
    /// Run an arbitrary command inside an exclusive GPU slot managed by a host adapter (`sonde-llm/host-adapter/v1`).
    ///
    /// Pre-checks hardware, acquires the slot / stops the daily, runs optional `--pre-cmd`, executes `<CMD...>` with
    /// stdout/stderr streamed live, runs optional `--post-cmd`, runs a post-check verify, and either leaves the daily
    /// down (`--keep-down` on clean exit 0) or restores the daily on any error, failure, or signal.
    #[cfg(unix)]
    #[command(display_order = 22)]
    Run {
        /// The host adapter executable; a relative path resolves against the cwd.
        #[arg(long, value_parser = existing_path)]
        adapter: PathBuf,
        /// Arm label passed to the adapter's `boot` verb when acquiring the slot.
        #[arg(long, default_value = "base")]
        arm: String,
        /// Seconds the lease holds the host, enforced host-side.
        #[arg(long, value_name = "S", default_value_t = 3600.0)]
        hold: f64,
        /// Seconds acquiring the slot may wait in the host's queue.
        #[arg(long, value_name = "S", default_value_t = 600.0)]
        acquire_timeout: f64,
        /// Seconds slot acquisition/boot may take once the host is acquired.
        #[arg(long, value_name = "S", default_value_t = 1800.0)]
        boot_timeout: f64,
        /// Seconds each hardware verify call may take.
        #[arg(long, value_name = "S", default_value_t = 60.0)]
        verify_timeout: f64,
        /// Seconds the daily restore may take.
        #[arg(long, value_name = "S", default_value_t = 600.0)]
        restore_timeout: f64,
        /// On clean exit 0 with passing pre/post checks, skip the final daily-restore step (`kept_down: true`).
        /// On any error, non-zero exit, failed check, timeout, or signal, always restore as before.
        #[arg(long)]
        keep_down: bool,
        /// Shell command (`sh -c`) run inside the slot before the main command. Non-zero aborts it and restores.
        #[arg(long, value_name = "CMD")]
        pre_cmd: Option<String>,
        /// Shell command (`sh -c`) run after the main command, before release. Also runs when the main command
        /// exits non-zero, so a runtime toggle can be reset; skipped on timeout or signal.
        #[arg(long, value_name = "CMD")]
        post_cmd: Option<String>,
        /// Write the structured run record (`sonde-llm/run/v1`) as JSON, including `pre_exit`, `cmd_exit`,
        /// `post_exit`, `duration_s`, and `restored`.
        #[arg(long, value_name = "FILE")]
        json_out: Option<PathBuf>,
        /// Optional path to a structured script result JSON (`sonde-llm/script-result/v1`). When present after the
        /// main command finishes, it is validated and embedded into `--json-out`.
        #[arg(long, value_name = "PATH")]
        result_file: Option<PathBuf>,
        /// Command and arguments to execute inside the acquired GPU slot (after `--`).
        #[arg(last = true, required = true)]
        cmd: Vec<String>,
    },
    /// Compare two receipts cell by cell; exits 1 on a regression beyond the threshold.
    ///
    /// Under the header, a note when the receipts measured different workloads (naming each differing component with
    /// both values) or when either records none (written before workloads were recorded), and the two builds when
    /// they differ. Neither changes the exit code.
    #[command(display_order = 16)]
    Diff {
        /// The receipt to compare against.
        base: PathBuf,
        /// The candidate receipt.
        new: PathBuf,
        /// Percent drop in decode, aggregate or prefill rate counted as a regression.
        #[arg(long, default_value_t = sonde_llm::bench::diff::DEFAULT_THRESHOLD_PCT)]
        threshold_pct: f64,
        /// Also write the comparison as Markdown (`--markdown` is the same flag).
        #[arg(long, alias = "markdown")]
        markdown_out: Option<PathBuf>,
    },
    /// Compare two or more qualify receipts in a dark-mode HTML report, Markdown table, JSON, or PNG card.
    ///
    /// The first `--arm` is the baseline. Each arm is `LABEL=PATH` to a qualify or receipt JSON file. `--kl
    /// LABEL=PATH` and `--eval LABEL=PATH` attach a KL report and an external benchmark file for that arm. The HTML
    /// embeds its CSS and full comparison table, and loads ECharts from CDN (with SRI verification and an offline
    /// fallback) for interactive decode, prefill, and Pareto charts. The same inputs always produce the same files.
    #[cfg(feature = "render")]
    #[command(display_order = 4)]
    Compare {
        /// Arm label and its qualify or receipt JSON (`LABEL=PATH`). Repeat for each arm; the first is the baseline.
        #[arg(long, value_name = "LABEL=RECEIPT_JSON", value_parser = pair, required = true)]
        arm: Vec<(String, String)>,
        /// KL report JSON for an arm (`LABEL=PATH`). Mean KL, top-1 agreement and decode agreement are read when present.
        #[arg(long, value_name = "LABEL=KL_JSON", value_parser = pair)]
        kl: Vec<(String, String)>,
        /// External eval JSON for an arm (`LABEL=PATH`): `{"metrics": {"name": 0.85}}` or a flat numeric object.
        #[arg(long, value_name = "LABEL=EVAL_JSON", value_parser = pair)]
        eval: Vec<(String, String)>,
        /// Write the dark-mode HTML report here (interactive ECharts via CDN with offline fallback table).
        #[arg(long)]
        html: Option<PathBuf>,
        /// Also (or instead) write a shareable 1600×900 dark-mode PNG comparison card here (`--card` is the same flag).
        #[arg(long, alias = "card")]
        card_out: Option<PathBuf>,
        /// Also write the comparison table as Markdown (`--markdown` is the same flag).
        #[arg(long, alias = "markdown")]
        markdown_out: Option<PathBuf>,
        /// Also write the comparison table as JSON (`sonde-llm/compare/v1`).
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Report title. Default: the arm labels joined with " vs ".
        #[arg(long)]
        title: Option<String>,
    },
    /// Token-level identity of greedy output (N12): record a frozen prompt set, then compare two records.
    #[command(subcommand, display_order = 10)]
    Identity(Box<IdentityCmd>),
    /// Teacher-forced logprob divergence (N12): score a frozen corpus's prompt logprobs, then measure a candidate's
    /// next-token distributions against a reference's.
    #[command(subcommand, display_order = 3)]
    Kl(Box<KlCmd>),
    /// Multi-stream decode-path KL numerics gate: capture greedy top-k logprob trajectories (`--save-ref`) and/or
    /// compare against one or more baseline references (`--ref`) for a `WITHIN_FLOOR` / `SHIFT` verdict.
    #[command(display_order = 11)]
    Numerics(Box<NumericsArgs>),
    /// Audit a vLLM or TabbyAPI boot log offline for phase timings, KV pool layout, and warning flags.
    ///
    /// Reads raw logs or `docker logs --timestamps`: phase timings (weights, compile, warmup, autotune, CUDA graphs,
    /// engine init, ready), the KV pool (tokens and group sizes), and flags naming a need (errors, OOM,
    /// unpinned host memory, recompiles, Triton cache misses, eager mode, cold compile cache). With `--baseline`, also
    /// flags phases that grew, a pool that shrank, a compile cache that went cold, and warnings the baseline lacked;
    /// a changed KV group layout is printed, not flagged. Exits 1 on a warn flag under `--strict`, 2 on unreadable
    /// input.
    #[command(display_order = 17)]
    BootAudit {
        /// The boot log (positional, or pass `--log <PATH>`).
        #[arg(required_unless_present = "log_flag", conflicts_with = "log_flag")]
        log: Option<PathBuf>,
        /// The boot log (alias for positional `<LOG>`).
        #[arg(long = "log", value_name = "PATH", required_unless_present = "log", conflicts_with = "log")]
        log_flag: Option<PathBuf>,
        /// Another boot's log, or its audit JSON (--json-out), to compare against.
        #[arg(long)]
        baseline: Option<PathBuf>,
        /// With --baseline: a phase this many percent longer (and --min-growth-s longer) is a regression.
        #[arg(long, default_value_t = sonde_llm::bootaudit::DEFAULT_GROWTH_PCT)]
        growth_pct: f64,
        #[arg(long, default_value_t = sonde_llm::bootaudit::DEFAULT_MIN_GROWTH_S)]
        min_growth_s: f64,
        /// Also write the audit as JSON.
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Print the audit as JSON instead of the table.
        #[arg(long)]
        json: bool,
        /// Exit 1 on any warn flag.
        #[arg(long)]
        strict: bool,
        /// Target profile (JSON or YAML). Optional. When set, its settings are read (`telemetry.swap_warn_mib` is
        /// the cliff's host-memory swap allowance). Omitted, the audit is unchanged.
        #[arg(long, value_name = "PATH")]
        profile: Option<PathBuf>,
    },
    /// Generate dark-mode opaque Pareto/category charts and a Hugging Face README.md from a quant-card spec.
    #[cfg(feature = "render")]
    #[command(display_order = 26)]
    QuantCard {
        /// Path to the quant-card JSON spec (`sonde-llm/quant-card/v1`).
        #[arg(long)]
        spec: PathBuf,
        /// Directory to write `pareto.svg`, optional `categories.svg`, and optional PNGs.
        #[arg(long)]
        out_dir: PathBuf,
        /// Also write a Hugging Face `README.md` with YAML frontmatter, embedded charts, and Markdown tables.
        #[arg(long)]
        readme_out: Option<PathBuf>,
        /// Also rasterize SVGs to PNG (`pareto.png`, and `categories.png` when categories exist) via resvg.
        #[arg(long)]
        png: bool,
        /// Overwrite an existing `--readme-out` file even if it has no `sonde-llm:quant-table` markers.
        #[arg(long)]
        force: bool,
    },
    /// Render SVG charts, a 1600x900 recipe card PNG, Markdown tables, `card-data.json`, and README managed blocks.
    #[cfg(feature = "render")]
    #[command(display_order = 25)]
    Render {
        /// The receipt. Rows waived for it (`<stem>.waivers.json` beside it, matching its sha256) show on the card
        /// and in recipe.md as `FAIL, waived: <reason>`; --readme still needs --allow-unpublishable for it.
        #[arg(long)]
        receipt: PathBuf,
        /// Earlier receipts for the progression table; repeatable.
        #[arg(long)]
        history: Vec<PathBuf>,
        /// Write the charts, card, Markdown and card-data.json here (needed unless --readme is given).
        #[arg(long)]
        out: Option<PathBuf>,
        /// An existing recipe-cards recipe: also writes <out>/<id>.json with the card-data.json fields replaced and
        /// every other field kept in order; exits 2 and writes nothing when the result fails the card's checks.
        #[arg(long, requires = "out")]
        card_recipe: Option<PathBuf>,
        /// Rewrite this recipe README's managed blocks (`<!-- sonde-llm:card|numbers|progression:start -->` to its
        /// `:end`) and nothing else: the card goes to docs/img/recipe-card-<sha8>.png beside the README (the card it
        /// replaces is deleted), the numbers come from the receipt, the progression from --history-dir. Refuses,
        /// writing nothing, a receipt of another variant than the README's blocks record, an unpublishable receipt,
        /// and malformed markers. The numbers block keeps its evidence declarations (`receipt=<path>`, `kl=<name>,...`)
        /// and refuses a receipt that is not the declared file, a declared path that is absolute or resolves outside
        /// the repository, and a receipt that lacks a declared KL report.
        #[arg(long)]
        readme: Option<PathBuf>,
        /// With --readme: the results directory whose qualify receipts of the same variant fill the progression
        /// block, newest first: Release (the label of `bench --release` or a `<stem>.release.json` beside the
        /// receipt, else the image tag, over the date measured), the floor columns, TTFT p50 at one stream and at the
        /// highest floor concurrency, Prefill (mean appended prefill, else mean cold marked `cold`), KV pool, Receipt
        /// (sha256 prefix) and Description; the five newest rows show and the rest fold into a collapsible table, with
        /// a marker row where the workload changed. Without it that block is kept.
        #[arg(long, requires = "readme")]
        history_dir: Option<PathBuf>,
        /// With --readme: a card PNG rendered elsewhere (e.g. a themed recipe card) instead of sonde-llm's own.
        #[arg(long, requires = "readme")]
        card: Option<PathBuf>,
        /// With --readme: render a receipt of another variant than the README records (every block re-renders).
        #[arg(long, requires = "readme")]
        force: bool,
        /// With --readme: render an unpublishable receipt; its numbers block says why it is not publishable.
        #[arg(long, requires = "readme")]
        allow_unpublishable: bool,
        /// With --readme: re-render only these managed blocks (`card`, `numbers`, `progression`; repeatable or
        /// comma-separated) and keep every other block and every line outside them byte for byte. A named block the
        /// README lacks, a variant switch, or `progression` without --history-dir is refused.
        #[arg(long, requires = "readme", value_delimiter = ',')]
        only: Vec<String>,
        /// Theme of the canonical chart files (decode.svg, prefill.svg, ...): dark (the slate recipe-card palette) or
        /// light. The other set is still written with a -dark/-light suffix.
        #[arg(long, value_enum, default_value = "dark")]
        theme: RenderTheme,
        /// Write a self-contained dark-mode HTML summary report for this receipt (automatically reads sibling
        /// `gate.json` and `boot-audit.json` when present).
        #[arg(long, value_name = "PATH")]
        html: Option<PathBuf>,
    },
    /// Every receipt under a results directory as one Markdown table, newest first: a recipe's progression table.
    ///
    /// Each `*.json` under DIR whose top-level `schema` is the receipt schema is one row (ties by path); files of
    /// `sonde-llm/legacy-summary/v1` (hand-written pre-qualification measurements) are listed in a second table, never
    /// as progression rows; other JSON files and measure blocks (read by `verdict`) are counted and skipped, and a
    /// receipt or summary that fails to parse or validate is listed as unreadable with its path. Columns: when it was
    /// measured (`created_utc`, UTC, to the
    /// minute); its mode (`qualify`, `sweep` or the legacy `screen`); the model; the image (its tag, else the first 12
    /// hex digits of its digest); when any receipt has one, its release label (`bench --release`, overridden by the
    /// `release` of a `<stem>.release.json` beside it, schema `sonde-llm/release-note/v1`); one column per floor
    /// concurrency any listed receipt measured, with the floor cell's
    /// decode aggregate and its per-stream decode p50 in parentheses (tok/s), or on a sweep row the level's
    /// throughput; TTFT p50 at one stream and at the highest floor concurrency (a sweep's at its levels); the status
    /// of the attached full `gate` report (live and cliff rows), or none, followed by `; <row> FAIL, waived: <reason>`
    /// for each row a `<stem>.waivers.json` beside the receipt waives while it still matches the file's sha256 (the
    /// row's FAIL stays, whichever attached report holds it); publishable (yes, `with waiver` when the waived rows were
    /// all that withheld it, or the first reason it is not); when any receipt has one, its description (`bench
    /// --description` or the release note's, as written); and the file's path relative to DIR. When any receipt
    /// records them: the sonde-llm build that wrote it (Build, marked `(changed)` when it differs from the previous
    /// receipt of the same progression), and its workload (the first 8 hex digits of its sha256, `unknown` without one,
    /// and at a boundary the components that changed since the previous receipt of the same mode, model and variant; a
    /// receipt without a workload claims no boundary, and a new build alone is none). —
    /// marks a value the receipt does not hold. A release note that cannot be read is listed as unreadable and its
    /// receipt keeps its own label. The JSON index holds the same fields per receipt, unrounded, with the image
    /// reference and digest in full, the sha256 of the file, `build_changed`, `workload_sha256`, `workload_changed`,
    /// `release`, `description`, and `prefill_tok_s` (the mean appended-prefill rate, else the mean cold one with
    /// `prefill_cold`); `legacy_summaries` lists the declared legacy summaries with their file hash, numbers and
    /// labels.
    #[cfg(feature = "render")]
    #[command(display_order = 27)]
    History {
        /// The results directory, scanned recursively.
        dir: PathBuf,
        /// Also write the Markdown here (`--markdown` is the same flag).
        #[arg(long, alias = "markdown")]
        markdown_out: Option<PathBuf>,
        /// Also write the JSON index here.
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Output directory for `release-history.svg` and the 1600×900 `release-history-wide.{svg,png}` pair.
        #[arg(long, value_name = "OUT_DIR")]
        chart_out: Option<PathBuf>,
        /// Select and label chart inputs in chronological order (paths relative to DIR).
        #[arg(long, requires = "chart_out")]
        chart_spec: Option<PathBuf>,
    },
    /// A public recipe repository: scaffold one, or lint one before a commit.
    #[command(subcommand, display_order = 28)]
    Recipe(Box<RecipeCmd>),
    /// Zero-drift release: bake one image, promote it by digest, publish that digest.
    #[command(subcommand, display_order = 29)]
    Release(Box<Release>),
    /// Session corpora (`sonde-llm/session-replay-corpus/v1`), offline: no session command opens a socket.
    #[command(subcommand, display_order = 23)]
    Session(Box<SessionCmd>),
    /// Replay a session corpus against one serving arm into a private run record, and pair two records offline
    /// (docs/replay.md).
    #[command(subcommand, display_order = 24)]
    Replay(Box<ReplayCmd>),
    /// Offline GPU profile reduction (Kineto / Chrome traces).
    #[command(subcommand, display_order = 18)]
    Profile(Box<ProfileCmd>),
    /// Scan one or more files or directory trees (and the commit messages that touched them) for credentials and
    /// private patterns.
    #[command(display_order = 30)]
    Hygiene {
        /// Files or directory trees to scan (default: `.`).
        #[arg(default_value = ".")]
        paths: Vec<PathBuf>,
        /// Private patterns, one regex per line; keep this file outside the scanned tree. A line
        /// `@acknowledged-commit <sha> [why]` lists an already pushed commit whose message is to be reworded when the
        /// history is published: its hits are printed as acknowledged instead of failing the scan. `--patterns` is the
        /// same flag.
        #[arg(long, alias = "patterns")]
        deny_file: Option<PathBuf>,
        /// Also scan the commit messages of every commit that touched the tree.
        #[arg(long)]
        git_history: bool,
    },
    /// Internal: run the sandboxed Python judge (stdin: source; stdout: JSON).
    #[command(name = "__judge-python", hide = true)]
    JudgePython {
        #[arg(long)]
        function: String,
        #[arg(long, value_delimiter = ',')]
        inputs: Vec<i64>,
        #[arg(long, default_value_t = 5.0)]
        timeout_s: f64,
    },
}

/// The parts of a release manifest besides the image digest and the boot audit.
#[derive(Args, Clone, Default)]
pub(crate) struct ManifestArgs {
    /// The checkpoint served, as the operator names it (a hub commit, a producer's digest): the only part that
    /// identifies the weights' bytes. Given (or --checkpoint-dir), bench records a release manifest in the receipt.
    #[arg(long)]
    pub(super) checkpoint_revision: Option<String>,
    /// The checkpoint directory: files up to 64 MiB (configs, tokenizer, index) are hashed, larger ones (weights)
    /// listed by path and size, never read.
    #[arg(long)]
    pub(super) checkpoint_dir: Option<PathBuf>,
    /// Launcher script or JSON argv whose resolved engine flags the manifest records when no boot audit holds the
    /// engine's args line (with the profile's env).
    #[arg(long)]
    pub(super) launcher: Option<PathBuf>,
}

pub(super) fn pair(s: &str) -> Result<(String, String), String> {
    s.split_once('=')
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .ok_or_else(|| format!("expected KEY=VALUE, got {s:?}"))
}

pub(crate) fn is_config(e: &anyhow::Error) -> bool {
    e.downcast_ref::<ConfigError>().is_some() || matches!(e.downcast_ref::<ApiError>(), Some(ApiError::Config(_)))
}

/// Where a loaded target profile came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ProfileSource {
    /// Passed explicitly on the command line (`--profile`).
    Explicit,
    /// Configured explicitly via `$SONDE_PROFILE`.
    Env,
    /// Auto-discovered from `./sonde-llm.{yaml,yml,json}` in the current working directory.
    CwdAuto,
}

/// Resolve the effective profile path (`--profile`, else `$SONDE_PROFILE`, else `./sonde-llm.{yaml,yml,json}`),
/// returning `(path, source)`. Returns `None` when `--no-profile` is set, when `--client-config` is used
/// without `--profile`, or when no default profile exists.
pub(super) fn resolve_profile_path(args: &ProfileArgs) -> Option<(PathBuf, ProfileSource)> {
    if args.no_profile {
        return None;
    }
    if let Some(p) = &args.profile {
        return Some((p.clone(), ProfileSource::Explicit));
    }
    if args.client_config.is_some() {
        return None;
    }
    if let Some(env_p) = std::env::var_os(ENV_PROFILE).filter(|s| !s.is_empty()) {
        return Some((PathBuf::from(env_p), ProfileSource::Env));
    }
    for name in AUTO_PROFILE_NAMES {
        let candidate = PathBuf::from(name);
        if candidate.is_file() {
            return Some((candidate, ProfileSource::CwdAuto));
        }
    }
    None
}

/// Load, merge and validate the profile. None = zero-config discovery.
pub(super) fn load_profile(args: &ProfileArgs, model: Option<&str>) -> anyhow::Result<Option<TargetProfile>> {
    let mut cwd_auto = false;
    let mut p = match resolve_profile_path(args) {
        Some((path, source)) => {
            if source != ProfileSource::Explicit {
                eprintln!("using profile: {}", path.display());
            }
            cwd_auto = source == ProfileSource::CwdAuto;
            Some(TargetProfile::load(&path)?)
        }
        None => None,
    };
    if let Some(cfg) = &args.client_config {
        let provider = args.provider.as_deref().unwrap_or_default();
        let model = model
            .or(p.as_ref().and_then(|p| p.model.as_deref()))
            .ok_or_else(|| sonde_llm::schema::config_err("--client-config needs --model or a profile model"))?;
        let entry = client_entry(cfg, provider, model)?;
        p = Some(p.unwrap_or_default().with_client(entry));
    }
    if let Some(p) = &p {
        p.validate()?;
        // Never execute arbitrary commands or probe arbitrary URLs declared in an implicitly auto-discovered CWD profile.
        if cwd_auto && !p.telemetry.command_prefix.is_empty() {
            return Err(sonde_llm::schema::config_err(format!(
                "{}: telemetry.command_prefix is refused in auto-discovered profiles; pass --profile {} explicitly",
                p.source, p.source
            )));
        }
        if cwd_auto && p.telemetry.metrics_url.is_some() {
            return Err(sonde_llm::schema::config_err(format!(
                "{}: telemetry.metrics_url is refused in auto-discovered profiles; pass --profile {} explicitly",
                p.source, p.source
            )));
        }
        if cwd_auto {
            let escapes = |path: &std::path::Path| {
                path.is_absolute() || path.components().any(|c| matches!(c, std::path::Component::ParentDir))
            };
            let check_path = |field: &str, path: &std::path::Path| -> anyhow::Result<()> {
                if escapes(path) {
                    return Err(sonde_llm::schema::config_err(format!(
                        "{}: {field} path {} escapes the working directory in an auto-discovered profile; pass \
                         --profile {} explicitly",
                        p.source,
                        path.display(),
                        p.source
                    )));
                }
                Ok(())
            };
            for f in &p.fixtures {
                check_path("fixtures", &f.path)?;
            }
            if let Some(tok) = &p.tokenizer {
                check_path("tokenizer", tok)?;
            }
            if let Some(tpl) = &p.chat_template {
                check_path("chat_template", tpl)?;
            }
            for src in p.sourced_files.values() {
                check_path("sourced_files", src)?;
            }
        }
    }
    Ok(p)
}

pub(super) fn write_report(report: &GateReport, out: &Output) -> anyhow::Result<()> {
    print!("{}", report.terminal());
    if let Some(path) = &out.json_out {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(report)? + "\n")?;
    }
    Ok(())
}

pub(super) fn discovery_row(id: &str, status: Status, detail: String, metrics: serde_json::Value) -> Finding {
    let mut f = check::row(
        "discovery",
        id,
        "N10",
        status,
        detail,
        "Check --base-url and --model against the listener's /v1/models.",
    );
    f.metrics = Some(metrics);
    f
}

/// Resolve the model and build the run context; a discovery failure is a FAIL finding, not a crash.
pub(super) async fn context(
    target: &Target,
    profile: Option<TargetProfile>,
    deadline: Deadline,
) -> anyhow::Result<(Option<Ctx>, Finding)> {
    let auto = profile.is_none();
    let profile = profile.unwrap_or_default();
    let wanted = target.model.clone().or(profile.model.clone());
    let client = Client::new(
        &target.base_url,
        wanted.as_deref().unwrap_or(""),
        target.api_key_env.as_deref(),
        profile.read_timeout_s,
        deadline,
    )?;
    match check::discover(&client, wanted.as_deref()).await {
        Ok(d) => {
            let row = discovery_row(
                "models",
                Status::Pass,
                format!("model {} listed; max_model_len {:?}", d.model, d.max_model_len),
                json!({"model": d.model, "max_model_len": d.max_model_len, "models_listed": d.models.len(), "mode": if auto { "auto" } else { "profile" }}),
            );
            let mut ctx = Ctx::new(client.with_model(&d.model), profile, auto, d.max_model_len);
            ctx.judge_exe = std::env::current_exe().ok();
            Ok((Some(ctx), row))
        }
        Err(ApiError::Config(m)) => Err(sonde_llm::schema::config_err(m)),
        Err(e) => Ok((None, discovery_row("models", Status::Fail, format!("discovery failed: {e}"), json!(null)))),
    }
}

pub(super) fn write_json<T: serde::Serialize>(path: &Path, value: &T) -> anyhow::Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, serde_json::to_string_pretty(value)? + "\n")?;
    Ok(())
}

pub(super) fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> anyhow::Result<T> {
    let text =
        std::fs::read_to_string(path).map_err(|e| sonde_llm::schema::config_err(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| sonde_llm::schema::config_err(format!("{}: {e}", path.display())))
}

/// A gate or check report; a `gate --only` row replay is refused by its schema, never read as gate evidence.
pub(super) fn read_gate_report(path: &Path) -> anyhow::Result<GateReport> {
    let v: serde_json::Value = read_json(path)?;
    if v["schema"] == sonde_llm::check::row_replay::SCHEMA {
        return Err(sonde_llm::schema::config_err(format!(
            "{}: a `gate --only` row replay, never gate evidence: attach the full gate's --json-out",
            path.display()
        )));
    }
    serde_json::from_value(v).map_err(|e| sonde_llm::schema::config_err(format!("{}: {e}", path.display())))
}

pub(super) fn read_receipt(path: &Path) -> anyhow::Result<Receipt> {
    let r: Receipt = read_json(path)?;
    r.validate().map_err(|e| sonde_llm::schema::config_err(format!("{}: {e}", path.display())))?;
    Ok(r)
}

/// A boot audit's JSON (`boot-audit --json-out`), or the raw boot log audited here.
pub(super) fn read_boot_audit(p: &Path) -> anyhow::Result<sonde_llm::bootaudit::Audit> {
    let text =
        std::fs::read_to_string(p).map_err(|e| sonde_llm::schema::config_err(format!("{}: {e}", p.display())))?;
    Ok(serde_json::from_str(&text).unwrap_or_else(|_| sonde_llm::bootaudit::audit(&text)))
}

/// The release manifest the parts give; None when no checkpoint part is given. The flags come from the boot audit's
/// engine-args line when it has one (evidence of what ran), else from the launcher analyzer.
pub(super) fn build_manifest(
    image_digest: Option<&str>,
    parts: &ManifestArgs,
    boot_audit: Option<&Path>,
    profile: Option<&TargetProfile>,
) -> anyhow::Result<Option<sonde_llm::release::manifest::Manifest>> {
    use sonde_llm::release::manifest::{Checkpoint, FROM_BOOT_AUDIT, FROM_LAUNCHER, Flags, Manifest};
    use sonde_llm::schema::config_err;
    if parts.checkpoint_revision.is_none() && parts.checkpoint_dir.is_none() {
        if parts.launcher.is_some() {
            return Err(config_err(
                "--launcher gives a release manifest its flags: also pass --checkpoint-revision or --checkpoint-dir",
            ));
        }
        return Ok(None);
    }
    let digest = image_digest.ok_or_else(|| config_err("a release manifest needs --image-digest"))?;
    let checkpoint =
        Checkpoint::new(parts.checkpoint_revision.clone(), parts.checkpoint_dir.as_deref()).map_err(config_err)?;
    let audit = boot_audit.map(read_boot_audit).transpose()?;
    if let (Some(path), Some(audit)) = (boot_audit, audit.as_ref()) {
        // Which boot's flags were qualified is unknown: no fallback to the launcher hides that.
        if let Some(conflict) = &audit.engine_args_conflict {
            return Err(config_err(format!("{}: {conflict}; pass the log of one boot", path.display())));
        }
        if let Some(span) = audit.flags.iter().find(|f| f.id == "multiple-boots") {
            return Err(config_err(format!("{}: {}; pass the log of one boot", path.display(), span.detail)));
        }
    }
    let audited = audit.and_then(|a| a.engine_args.map(|args| (args, a.engine_args_withheld)));
    let flags = match (audited, &parts.launcher) {
        (Some((args, withheld)), _) => Flags::new(FROM_BOOT_AUDIT, args).withholding(withheld),
        (None, Some(launcher)) => {
            let profile = profile.cloned().unwrap_or_default();
            Flags::new(FROM_LAUNCHER, sonde_llm::preflight::served_flags(launcher, &profile).map_err(config_err)?)
        }
        (None, None) => {
            return Err(config_err(match boot_audit {
                Some(p) => format!(
                    "{}: no engine-args line (vLLM's `non-default args`) to take the serving flags from; pass --launcher",
                    p.display()
                ),
                None => "a release manifest needs the serving flags: --boot-audit (a boot log with the engine's args \
                         line) or --launcher"
                    .into(),
            }));
        }
    };
    Manifest::new(digest, checkpoint, flags).map(Some).map_err(config_err)
}

/// A raw-tier report's corpus hash as a receipt carries it: HMAC-SHA256 under a salt drawn now and kept, with the hash
/// it keys, beside the report in its marked directory (`kl-attach-<keyed prefix>.json`). Refused outside one.
pub(super) fn key_raw_attachment(name: &str, report: &Path, corpus_sha256: &str) -> anyhow::Result<String> {
    use sonde_llm::schema::config_err;
    if !hygiene::marked(report) {
        return Err(config_err(format!(
            "--kl-report {name}: a raw-tier report is read only from a directory holding {}",
            hygiene::PRIVATE_MARKER
        )));
    }
    let salt = hygiene::fresh_salt()?;
    let keyed = hygiene::keyed(&salt, corpus_sha256.as_bytes());
    let kept = json!({"schema": "sonde-llm/kl-attach-salt/v1", "text_tier": sonde_llm::session::Tier::Raw,
        "salt": hex::encode(salt), "corpus_sha256": corpus_sha256, "keyed_corpus_sha256": format!("hmac-sha256:{keyed}")});
    let path = report.with_file_name(format!("kl-attach-{}.json", &keyed[..16]));
    hygiene::write_private(&path, (serde_json::to_string_pretty(&kept)? + "\n").as_bytes())
        .map_err(|e| anyhow::anyhow!("--kl-report {name}: cannot keep the attachment salt ({})", e.kind()))?;
    Ok(format!("hmac-sha256:{keyed}"))
}

/// `bench --kl-report [NAME=]PATH`: an argument naming an existing file, or without `=`, is a bare path named
/// [`sonde_llm::kl::DEFAULT_KL_NAME`]; any other argument must start with a valid name.
pub(super) fn kl_report_arg(arg: &str) -> anyhow::Result<(String, PathBuf)> {
    if Path::new(arg).is_file() {
        return Ok((sonde_llm::kl::DEFAULT_KL_NAME.into(), arg.into()));
    }
    match arg.split_once('=') {
        Some((name, path)) if !path.is_empty() && sonde_llm::bench::receipt::valid_variant(name) => {
            Ok((name.into(), path.into()))
        }
        Some((name, _)) => Err(sonde_llm::schema::config_err(format!(
            "--kl-report {arg}: {name:?} is not a report name (letters, digits, `.`, `_`, `+`, `-`, then =PATH) and \
             no file has that path"
        ))),
        None => Ok((sonde_llm::kl::DEFAULT_KL_NAME.into(), arg.into())),
    }
}

/// Load attribution credits from `--credits-from` (or auto-discovered `SOURCE-INVENTORY.json` in cwd / profile repo)
/// merged with explicit `--credit` CLI flags (deduplicated, preserving order).
pub(super) fn load_credits(
    cli_credits: &[String],
    credits_from: Option<&Path>,
    profile_path: Option<&Path>,
) -> anyhow::Result<Vec<sonde_llm::bench::receipt::Credit>> {
    use sonde_llm::bench::receipt::Credit;
    use sonde_llm::recipe::spdx;
    use sonde_llm::schema::config_err;
    let mut out = Vec::new();
    let mut push_unique = |items: Vec<Credit>| {
        for c in items {
            if !out.contains(&c) {
                out.push(c);
            }
        }
    };
    if let Some(path) = credits_from {
        push_unique(spdx::read_credits_required(path).map_err(config_err)?);
    } else {
        let mut roots: Vec<PathBuf> = vec![PathBuf::from(".")];
        if let Some(p) = profile_path
            && let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty())
        {
            roots.push(parent.to_path_buf());
            if let Some(grand) = parent.parent().filter(|d| !d.as_os_str().is_empty()) {
                roots.push(grand.to_path_buf());
            }
        }
        let mut seen_files: Vec<PathBuf> = Vec::new();
        for root in roots {
            let inv = root.join(spdx::INVENTORY);
            let canon = std::fs::canonicalize(&inv).unwrap_or_else(|_| inv.clone());
            if inv.is_file() && !seen_files.contains(&canon) {
                seen_files.push(canon);
                if let Ok(found) = spdx::read_credits(&inv) {
                    push_unique(found);
                }
            }
        }
    }
    for raw in cli_credits {
        let c = Credit::parse_cli(raw).map_err(config_err)?;
        if !out.contains(&c) {
            out.push(c);
        }
    }
    Ok(out)
}

pub(super) fn read_text(path: &Path) -> anyhow::Result<String> {
    let bytes = std::fs::read(path).map_err(|e| sonde_llm::schema::config_err(format!("{}: {e}", path.display())))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

#[cfg(feature = "render")]
pub(super) fn write_rendered(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, bytes)?;
    Ok(())
}

/// A path made absolute against the invocation's cwd once, as the arguments are read: an adapter runs from its own
/// working directory. Symlinks are kept as named. One that does not exist is refused (exit 2).
pub(super) fn existing_path(s: &str) -> Result<PathBuf, String> {
    let p = std::path::absolute(s).map_err(|e| e.to_string())?;
    p.exists().then_some(p).ok_or_else(|| "no such file".into())
}

pub(crate) async fn dispatch(command: Command) -> anyhow::Result<i32> {
    match command {
        Command::Check { target, replay, recorded, behaviour, tier, budget, out } => {
            run_check(target, replay, recorded, behaviour, tier, budget, out).await
        }
        Command::Init(args) => run_init(*args),
        Command::Preflight { launcher, launcher_pos, profile, model, checkpoint, out } => {
            run_preflight(launcher.or(launcher_pos), profile, model, checkpoint, out)
        }
        Command::Cliff { target, no_telemetry, budget, out } => run_cliff(target, no_telemetry, budget, out).await,
        Command::Gate(cmd) => {
            let GateCmdArgs {
                target,
                launcher,
                checkpoint,
                replay,
                recorded,
                behaviour,
                no_cliff,
                no_telemetry,
                defer_deep_prefill,
                row,
                smoke,
                budget,
                out,
            } = *cmd;
            match row.only {
                Some(_) => run_row_replay(target, row, budget, out).await,
                None => {
                    run_gate(
                        target,
                        launcher,
                        checkpoint,
                        replay,
                        recorded,
                        behaviour,
                        no_cliff,
                        no_telemetry,
                        defer_deep_prefill,
                        smoke,
                        budget,
                        out,
                    )
                    .await
                }
            }
        }
        Command::Bench(cmd) => {
            let BenchCmdArgs {
                target,
                mode,
                quick,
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
            } = *cmd;
            {
                run_bench(BenchArgs {
                    target,
                    mode: if quick { sonde_llm::bench::Mode::Quick } else { mode },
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
                })
                .await
            }
        }
        Command::Qualify(args) => run_qualify(*args).await,
        Command::Measure(cmd) => {
            let MeasureCmdArgs {
                target,
                seed,
                block,
                arm,
                inboot_pairs,
                base_arm,
                candidate_arm,
                toggle_file,
                toggle_cmd,
                off_val,
                on_val,
                reuse_prefix,
                no_reuse_prefix,
                toggle_matrix,
                toggle_arm,
                toggle_base,
                min_overlap_s,
                status_file,
                telemetry,
                metrics_url,
                profile_hook,
                pre_shape_cmd,
                post_shape_cmd,
                profile_trace_dir,
                profile_reduce_preset,
                profile_reduce_out,
                class,
                boot_id,
                recipe_name,
                image,
                image_digest,
                hardware_note,
                receipt_out,
                run_dir,
                run,
                force,
                raw_out,
                target_rse,
                budget,
            } = *cmd;
            {
                let args = MeasureArgs {
                    seed,
                    block,
                    arm,
                    inboot_pairs,
                    base_arm,
                    candidate_arm,
                    toggle_file,
                    toggle_cmd,
                    off_val,
                    on_val,
                    reuse_prefix,
                    no_reuse_prefix,
                    toggle_matrix,
                    toggle_arm,
                    toggle_base,
                    min_overlap_s,
                    status_file,
                    telemetry,
                    metrics_url,
                    profile_hook,
                    pre_shape_cmd,
                    post_shape_cmd,
                    profile_trace_dir,
                    profile_reduce_preset,
                    profile_reduce_out,
                    class,
                    boot_id,
                    recipe_name,
                    image,
                    image_digest,
                    hardware_note,
                    receipt_out,
                    run_dir,
                    run,
                    force,
                    raw_out,
                    target_rse,
                    budget,
                };
                run_measure(target, args).await
            }
        }
        Command::Screen(args) => run_screen(*args).await,
        Command::Verdict(cmd) => {
            let VerdictCmdArgs {
                blocks,
                seed,
                run_dir,
                base,
                candidate,
                allow_request_diff,
                waive_gpu_state,
                assume_same_boot,
                assume_different_boots,
                inboot,
                metric,
                guard,
                kl_report,
                markdown_out,
                json_out,
            } = *cmd;
            {
                use sonde_llm::bench::verdict::{BootAssumption, Options};
                let assume = match (assume_same_boot, assume_different_boots) {
                    (true, _) => Some(BootAssumption::SameBoot),
                    (_, true) => Some(BootAssumption::DifferentBoots),
                    _ => None,
                };
                let opts = Options {
                    base,
                    candidate,
                    allow_request_diff,
                    waive_gpu_state,
                    assume,
                    guard,
                    fidelity: None,
                    inboot,
                    metric,
                };
                run_verdict(blocks, run_dir, seed, opts, kl_report, markdown_out, json_out)
            }
        }
        Command::Score(cmd) => {
            let ScoreCmdArgs {
                blocks,
                run_dir,
                base,
                candidate,
                workload,
                allow_request_diff,
                waive_gpu_state,
                assume_same_boot,
                assume_different_boots,
                guard,
                kl_report,
                qualify_base,
                qualify_candidate,
                markdown_out,
                json_out,
                out,
                force,
            } = *cmd;
            {
                use sonde_llm::bench::verdict::BootAssumption;
                let assume = match (assume_same_boot, assume_different_boots) {
                    (true, _) => Some(BootAssumption::SameBoot),
                    (_, true) => Some(BootAssumption::DifferentBoots),
                    _ => None,
                };
                run_score(ScoreArgs {
                    blocks,
                    run_dir,
                    base,
                    candidate,
                    workload,
                    allow_request_diff,
                    waive_gpu_state,
                    assume,
                    guard,
                    kl_report,
                    qualify_base,
                    qualify_candidate,
                    json_out,
                    markdown_out,
                    out,
                    force,
                })
            }
        }
        Command::Plan(args) => run_plan(*args),
        #[cfg(unix)]
        Command::Experiment(cmd) => Ok(run_experiment(*cmd).await),
        #[cfg(unix)]
        Command::Run {
            adapter,
            arm,
            hold,
            acquire_timeout,
            boot_timeout,
            verify_timeout,
            restore_timeout,
            keep_down,
            pre_cmd,
            post_cmd,
            json_out,
            result_file,
            cmd,
        } => Ok(sonde_llm::experiment::slot::run(sonde_llm::experiment::slot::SlotArgs {
            adapter,
            arm,
            hold_s: hold,
            timeouts: sonde_llm::experiment::Timeouts {
                acquire_s: acquire_timeout,
                boot_s: boot_timeout,
                verify_s: verify_timeout,
                restore_s: restore_timeout,
            },
            keep_down,
            pre_cmd,
            post_cmd,
            json_out,
            result_file,
            cmd,
        })
        .await),
        Command::Diff { base, new, threshold_pct, markdown_out } => run_diff(base, new, threshold_pct, markdown_out),
        #[cfg(feature = "render")]
        Command::Compare { arm, kl, eval, html, card_out, markdown_out, json_out, title } => {
            run_compare(arm, kl, eval, html, card_out, markdown_out, json_out, title)
        }
        #[cfg(feature = "render")]
        Command::QuantCard { spec, out_dir, readme_out, png, force } => {
            run_quant_card(spec, out_dir, readme_out, png, force)
        }
        #[cfg(feature = "render")]
        Command::Render {
            receipt,
            history,
            out,
            card_recipe,
            readme,
            history_dir,
            card,
            force,
            allow_unpublishable,
            only,
            theme,
            html,
        } => run_render(RenderArgs {
            receipt,
            history,
            out,
            card_recipe,
            readme,
            history_dir,
            card,
            force,
            allow_unpublishable,
            only,
            theme,
            html,
        }),
        Command::Recipe(cmd) => run_recipe(*cmd),
        #[cfg(feature = "render")]
        Command::History { dir, markdown_out, json_out, chart_out, chart_spec } => {
            run_history(dir, markdown_out, json_out, chart_out, chart_spec)
        }
        Command::Release(cmd) => run_release(*cmd).await,
        Command::Identity(cmd) => run_identity(*cmd).await,
        Command::Kl(cmd) => run_kl(*cmd).await,
        Command::Numerics(args) => run_numerics(*args).await,
        Command::BootAudit { log, log_flag, baseline, growth_pct, min_growth_s, json_out, json, strict, profile } => {
            run_boot_audit(BootAuditArgs {
                log: log.or(log_flag).expect("clap requires <LOG> or --log"),
                baseline,
                thresholds: sonde_llm::bootaudit::Thresholds { growth_pct, min_growth_s },
                json_out,
                json,
                strict,
                profile,
            })
        }
        Command::Session(cmd) => run_session(*cmd),
        Command::Replay(cmd) => match *cmd {
            cmd @ ReplayCmd::Pair { .. } => run_replay_pair(cmd),
            cmd => run_replay(cmd).await,
        },
        Command::Profile(cmd) => run_profile(*cmd),
        Command::Hygiene { paths, deny_file, git_history } => run_hygiene(paths, deny_file, git_history),
        Command::JudgePython { .. } => unreachable!("handled above"),
    }
}
