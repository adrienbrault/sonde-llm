//! `sonde-llm` command line. Exit codes: 0 = PASS (or WARN without --strict), 1 = FAIL (or WARN under
//! --strict), 2 = invalid input or configuration, 3 = `verdict` needs another block pair.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use serde_json::json;
use sonde_llm::bench::receipt::{GateSummary, Receipt, Recipe};
use sonde_llm::check::{self, Ctx};
use sonde_llm::http::{ApiError, Client, Deadline};
use sonde_llm::hygiene;
use sonde_llm::release::bake::BakeOptions;
use sonde_llm::release::promote::PromoteOptions;
use sonde_llm::release::publish::PublishOptions;
use sonde_llm::release::{Docker, Process};
use sonde_llm::schema::{ConfigError, Finding, GateReport, Status, TargetProfile, client_entry};

#[derive(Parser)]
#[command(
    name = "sonde-llm",
    version = sonde_llm::schema::LONG_VERSION,
    about = "Qualify, gate, benchmark and release OpenAI-compatible LLM servers"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Args, Clone, Default)]
struct Target {
    /// Server base URL including /v1 (e.g. http://127.0.0.1:8000/v1).
    #[arg(long, alias = "url")]
    base_url: String,
    /// Model ID; default: the profile's model, else the first model /v1/models lists.
    #[arg(long)]
    model: Option<String>,
    /// Name of an environment variable that holds the API key (never the key itself).
    #[arg(long)]
    api_key_env: Option<String>,
    #[command(flatten)]
    profile: ProfileArgs,
}

#[derive(Args, Clone, Default)]
struct ProfileArgs {
    /// Target profile (JSON or YAML). Without one, `check` runs in zero-config discovery mode.
    #[arg(long)]
    profile: Option<PathBuf>,
    /// Client config with a providers/models map; selects --provider/--model.
    #[arg(long, requires = "provider")]
    client_config: Option<PathBuf>,
    #[arg(long)]
    provider: Option<String>,
}

#[derive(Args, Clone)]
struct Output {
    /// Write the full structured report here.
    #[arg(long)]
    json_out: Option<PathBuf>,
    /// Exit nonzero on WARN (incomplete coverage) too.
    #[arg(long)]
    strict: bool,
}

/// `gate --only`: one gate row replayed alone.
#[derive(Args, Clone, Default)]
struct RowReplayArgs {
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
    only: Option<String>,
    /// With --only: repeats (default 10).
    #[arg(long, requires = "only", value_parser = clap::value_parser!(u32).range(1..))]
    repeats: Option<u32>,
    /// With --only: repeats in flight at once (default 1, as the gate sends them); more stresses batching.
    #[arg(long, requires = "only", value_parser = clap::value_parser!(u32).range(1..))]
    concurrency: Option<u32>,
    /// With --only: send every request of the probe at this max_tokens instead of its own; the report states both.
    #[arg(long, requires = "only", value_parser = clap::value_parser!(u64).range(1..))]
    max_tokens: Option<u64>,
    /// With --only: ask for top logprobs on the same requests and report the first answer token's top-1 minus top-2
    /// logprob, and the sampled token when it is not the top-1. A server that returns none, or refuses the fields on
    /// one uncounted repeat of the row sent first (an HTTP 400/422 that goes away without them), reports the margin as
    /// unavailable; the counted repeats then go without the fields.
    #[arg(long, requires = "only")]
    margin: bool,
}

/// `check --tier-seed` / `--tier-verify`: the KV-tier restart row, around a restart the operator performs.
#[derive(Args)]
struct TierArgs {
    /// Write a KV-tier persistence seed: K nonce-unique prefixes, each proven a hit on a resend, with their digests,
    /// prompt sizes, cold TTFTs and the server's start time. Runs the `tier-persist` row beside the usual `models`
    /// discovery row.
    #[arg(long, value_name = "FILE", conflicts_with_all = ["tier_verify", "replay", "behaviour"])]
    tier_seed: Option<PathBuf>,
    /// Resend a seed's prefixes once after a restart, for one token, and report whether the KV tier kept them and
    /// whether the restart is shown by the server's start time. Runs the `tier-persist` row beside the usual `models`
    /// discovery row.
    #[arg(long, value_name = "FILE", conflicts_with_all = ["tier_seed", "replay", "behaviour"])]
    tier_verify: Option<PathBuf>,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Command {
    /// Capability and contract checklist (N01–N13) against a running server.
    ///
    /// `--tier-seed FILE` and `--tier-verify FILE` run the KV-tier restart row (N24) beside the usual `models`
    /// discovery row: the first caches a set of nonce-unique prefixes and writes their evidence and the server's start
    /// time, the second resends them after the restart.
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
    /// Write a Day-0 starter launcher (`serve.sh`) and target profile (`profile.json`).
    ///
    /// Writes `<out>/serve.sh` (one detached docker run with the Day-0 serving settings, each with why it is on, the
    /// image pinned by digest and its cache keyed by it) and `<out>/profile.json`, so the first boot starts from what
    /// `preflight --strict` accepts. Host glue (GPU locks, gateways, private paths) wraps the starter rather than
    /// editing it. Exits 2 without writing on invalid options or existing files (see `--force`).
    Init(Box<InitArgs>),
    /// Static offline checks for launcher flags (never executed), client config, and profile fixtures.
    ///
    /// Prints PREFLIGHT_OK last when the exit code is 0.
    Preflight {
        /// Launcher shell script, a JSON argv file (`["run", ..., IMAGE, <engine args>]`), or `-` to read either
        /// from stdin (e.g. `<launcher> --print-argv | sonde-llm preflight --launcher - ...`).
        #[arg(long)]
        launcher: Option<PathBuf>,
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
    Gate(Box<GateCmdArgs>),
    /// Fixed-work floor/ceiling measurements and a determinism digest, written to receipt.json; `--mode sweep`
    /// instead climbs concurrency in one closed loop to the knee.
    ///
    /// Each qualify cell also records the server's cache pressure from its Prometheus metrics (telemetry.metrics_url,
    /// default `<server root>/metrics`), scraped just before, every half second during, and just after the cell: the
    /// peak KV-cache usage and the preemption counter's growth. A cell that preempted is noted (its throughput
    /// includes recompute); without metrics the cells carry neither and the receipt says so once. `--no-telemetry`
    /// turns the scrapes off.
    Bench(Box<BenchCmdArgs>),
    /// Combined qualification run: optional boot-audit + `gate --replay --strict` + `bench --mode qualify` in one
    /// invocation, deferring cliff's redundant cold deep prefill so N16 VRAM and host-memory watermarks are measured
    /// directly during bench's deeper max-context prefill ramp.
    Qualify(Box<QualifyArgs>),
    /// Collect one synchronized steady-state block for an A/B speed comparison.
    ///
    /// Measures every shape of the profile's `bench.shapes` in steady passes on prompts fixed by `--seed` and
    /// `--block`, written as a receipt (never publishable). Exits 1 when a shape could not be measured.
    Measure(Box<MeasureCmdArgs>),
    /// Fast workload-weighted screen over the top-weight shapes of a private workload profile.
    ///
    /// Runs only the top `--top-cells` highest-weight shapes (default 3) using interleaved in-boot pairs (with
    /// optional `--toggle-file`/`--toggle-cmd` and `--telemetry`), plus an optional fast teacher-forced KL canary
    /// (`--kl-canary <positions>` against `--kl-ref`), scores the result directly against the workload weights, and
    /// prints one decision line (`KEEP` / `KILL` / `ESCALATE`). Exits 0 KEEP, 1 KILL, 2 invalid input, 3 ESCALATE.
    Screen(Box<ScreenArgs>),
    /// Decide a paired sequential A/B speed comparison offline from `measure` blocks.
    ///
    /// Pairs blocks of two arms by block index, shape by shape. Reads receipts only. A pair whose cell either arm's
    /// `measure` voided is dropped for that shape; a candidate-heavy void refuses a PASS. Exits 0 PASS, 1 FAIL or
    /// VOID, 2 not comparable, 3 MORE (measure the printed block in the printed arm order, then run verdict again).
    Verdict(Box<VerdictCmdArgs>),
    /// Score completed paired measure blocks against a private workload profile.
    ///
    /// Runs the same verdict gate once (PASS/FAIL/VOID/MORE) over the blocks, then weighs every covered shape's
    /// measured request time (`ttft_s_p50 + answer_tokens / decode_tok_s`) by the exact shape-ID weights of
    /// `--workload`. It is not a promotion gate. Exits 0 `decided`; 1 `not_met`, `covered`, `blocked` or
    /// `insufficient`; 2 invalid input, incomparable blocks or `not_decidable` (old qualify receipts). `verdict`'s own
    /// 0/1/2/3 map is unchanged.
    Score(Box<ScoreCmdArgs>),
    /// Plan a paired comparison offline: which cells a run can decide, its cost, its faults and the one next action.
    ///
    /// Reads the profile, a private workload profile, declared costs and optional evidence (measure blocks, declared
    /// `sonde-llm/legacy-pair/v1` summaries) and writes DIR/plan.json (`sonde-llm/experiment-plan/v1`) and DIR/plan.md.
    /// Readiness is verdict-level, never a measurement decision; an unknown cost stays unknown. Opens no socket; with
    /// `--created-utc` the same inputs give byte-identical output. Exits 0 decidable, 1 descriptive or blocked, 2
    /// invalid input.
    Plan(Box<PlanArgs>),
    /// Run a saved plan against a host through its adapter, resumably, or read a run directory's state.
    ///
    /// The host adapter (`sonde-llm/host-adapter/v1`, docs/experiment-runner.md) is an executable run once per verb
    /// (`boot`, `verify`, `restore`): request JSON on stdin, one reply JSON on stdout. Every step is journaled in
    /// RUN/journal.jsonl before it happens, so a later invocation reconciles the host first.
    #[cfg(unix)]
    #[command(subcommand)]
    Experiment(Box<ExperimentCmd>),
    /// Run an arbitrary command inside an exclusive GPU slot managed by a host adapter (`sonde-llm/host-adapter/v1`).
    ///
    /// Pre-checks hardware, acquires the slot / stops the daily, runs optional `--pre-cmd`, executes `<CMD...>` with
    /// stdout/stderr streamed live, runs optional `--post-cmd`, runs a post-check verify, and either leaves the daily
    /// down (`--keep-down` on clean exit 0) or restores the daily on any error, failure, or signal.
    #[cfg(unix)]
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
    Diff {
        /// The receipt to compare against.
        base: PathBuf,
        /// The candidate receipt.
        new: PathBuf,
        /// Percent drop in decode, aggregate or prefill rate counted as a regression.
        #[arg(long, default_value_t = sonde_llm::bench::diff::DEFAULT_THRESHOLD_PCT)]
        threshold_pct: f64,
        /// Also write the comparison as Markdown.
        #[arg(long)]
        markdown_out: Option<PathBuf>,
    },
    /// Compare two or more qualify receipts in one self-contained dark-mode HTML report.
    ///
    /// The first `--arm` is the baseline. Each arm is `LABEL=PATH` to a qualify or receipt JSON file. `--kl
    /// LABEL=PATH` and `--eval LABEL=PATH` attach a KL report and an external benchmark file for that arm. The HTML
    /// embeds its CSS and SVG (decode throughput by concurrency, the prefill ramp, and a Pareto of decode speed
    /// against mean KL or the primary eval score) and a table of absolute values and percent deltas versus the
    /// baseline. The same inputs always produce the same files.
    #[cfg(feature = "render")]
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
        /// Write the self-contained HTML report here.
        #[arg(long)]
        html: PathBuf,
        /// Also write the comparison table as Markdown.
        #[arg(long)]
        markdown_out: Option<PathBuf>,
        /// Also write the comparison table as JSON (`sonde-llm/compare/v1`).
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Report title. Default: the arm labels joined with " vs ".
        #[arg(long)]
        title: Option<String>,
    },
    /// Token-level identity of greedy output (N12): record a frozen prompt set, then compare two records.
    #[command(subcommand)]
    Identity(Box<IdentityCmd>),
    /// Teacher-forced logprob divergence (N12): score a frozen corpus's prompt logprobs, then measure a candidate's
    /// next-token distributions against a reference's.
    #[command(subcommand)]
    Kl(Box<KlCmd>),
    /// Multi-stream decode-path KL numerics gate: capture greedy top-k logprob trajectories (`--save-ref`) and/or
    /// compare against one or more baseline references (`--ref`) for a `WITHIN_FLOOR` / `SHIFT` verdict.
    Numerics(Box<NumericsArgs>),
    /// Audit a vLLM or TabbyAPI boot log offline for phase timings, KV pool layout, and warning flags.
    ///
    /// Reads raw logs or `docker logs --timestamps`: phase timings (weights, compile, warmup, autotune, CUDA graphs,
    /// engine init, ready), the KV pool (tokens and group sizes), and flags naming a need (errors, OOM,
    /// unpinned host memory, recompiles, Triton cache misses, eager mode, cold compile cache). With `--baseline`, also
    /// flags phases that grew, a pool that shrank, a compile cache that went cold, and warnings the baseline lacked;
    /// a changed KV group layout is printed, not flagged. Exits 1 on a warn flag under `--strict`, 2 on unreadable
    /// input.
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
    History {
        /// The results directory, scanned recursively.
        dir: PathBuf,
        /// Also write the Markdown here.
        #[arg(long)]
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
    #[command(subcommand)]
    Recipe(Box<RecipeCmd>),
    /// Zero-drift release: bake one image, promote it by digest, publish that digest.
    #[command(subcommand)]
    Release(Box<Release>),
    /// Session corpora (`sonde-llm/session-replay-corpus/v1`), offline: no session command opens a socket.
    #[command(subcommand)]
    Session(Box<SessionCmd>),
    /// Replay a session corpus against one serving arm into a private run record, and pair two records offline
    /// (docs/replay.md).
    #[command(subcommand)]
    Replay(Box<ReplayCmd>),
    /// Offline GPU profile reduction (Kineto / Chrome traces).
    #[command(subcommand)]
    Profile(Box<ProfileCmd>),
    /// Scan a tree (and the commit messages that touched it) for credentials and private patterns.
    Hygiene {
        #[arg(default_value = ".")]
        root: PathBuf,
        /// Private patterns, one regex per line; keep this file outside the scanned tree. A line
        /// `@acknowledged-commit <sha> [why]` lists an already pushed commit whose message is to be reworded when the
        /// history is published: its hits are printed as acknowledged instead of failing the scan.
        #[arg(long)]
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

#[derive(Args)]
struct GateCmdArgs {
    #[command(flatten)]
    target: Target,
    /// Launcher shell script or JSON argv for the preflight layer; `-` reads either from stdin.
    #[arg(long)]
    launcher: Option<PathBuf>,
    /// Checkpoint config.json (or its directory) for the preflight vision expectation.
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    /// Also run the growing multi-agent replay (N09, N11).
    #[arg(long)]
    replay: bool,
    /// Private local JSONL replayed after the synthetic replay.
    #[arg(long, requires = "replay")]
    recorded: Option<PathBuf>,
    /// Also run the opt-in concurrent behaviour probes (N20 count-churn, N21 two-turn-replay, N22
    /// decode-prefill, N23 greedy-repeat), each beside its concurrency-1 control; sizes and thresholds come from
    /// the profile's `behaviour` section.
    #[arg(long, conflicts_with = "smoke")]
    behaviour: bool,
    /// Skip the cliff layer (N14–N16).
    #[arg(long)]
    no_cliff: bool,
    /// Skip N16 Prometheus and GPU telemetry (useful when testing through a shared gateway).
    #[arg(long, conflicts_with = "no_cliff")]
    no_telemetry: bool,
    /// Skip cliff's redundant cold deep prefill (N14) and defer N16 gpu-health / host-memory to a subsequent
    /// `bench --mode qualify --sample-vram --gate-report <gate.json>` run.
    #[arg(long, conflicts_with = "no_cliff")]
    defer_deep_prefill: bool,
    /// Broken-boot check after a boot, about a minute where cold prefill is fast (the deep cold prefill
    /// dominates): preflight only with --launcher or --checkpoint, discovery, the six known answers of N12,
    /// image-read, prefix-cache, effort-and-reasoning, tools-json and reasoning-history, no replay, and the cliff
    /// layer (N14 with deep prefix reuse and the deep needle, N15's mixed-prefill, N16 with VRAM sampled during
    /// the deep prefill). The rest of N01–N13, prefill-contention and the replay stay with the full gate. Its report's command is `gate --smoke`: never gate
    /// evidence for a publishable receipt.
    #[arg(long, conflicts_with_all = ["replay", "recorded", "no_cliff"])]
    smoke: bool,
    /// Hard wall-clock seconds; default the sum of the layers' budgets (180 with --smoke; with --only, the
    /// profile's live_budget_s per wave of --concurrency repeats).
    #[arg(long)]
    budget: Option<f64>,
    #[command(flatten)]
    row: RowReplayArgs,
    #[command(flatten)]
    out: Output,
}

#[derive(Args)]
struct BenchCmdArgs {
    #[command(flatten)]
    target: Target,
    /// `qualify` (the profile's full counts, publishable) or `sweep` (an adaptive concurrency curve with its
    /// knee; an exploration tool, never publishable). Comparisons between builds use `measure`.
    #[arg(long, default_value = "qualify")]
    mode: sonde_llm::bench::Mode,
    /// Recipe name shown on charts and cards.
    #[arg(long)]
    recipe_name: Option<String>,
    /// The release this run measures (e.g. r3), the label a README progression shows for it (`render --readme
    /// --history-dir`) instead of the image tag, which can serve several releases: letters, digits, `.`, `_`, `+`
    /// and `-`. A `<stem>.release.json` beside the receipt overrides it later.
    #[arg(long)]
    release: Option<String>,
    /// What the release changed, one line of Markdown (links and code allowed; no line break and no `|`), shown in
    /// the README progression's Description column.
    #[arg(long)]
    description: Option<String>,
    /// Image reference as served (e.g. registry/repo:tag).
    #[arg(long)]
    image: Option<String>,
    /// The exact image measured (`sha256:...`); required for a publishable receipt.
    #[arg(long)]
    image_digest: Option<String>,
    /// Gate or check report (JSON) from the same image, attached to the receipt; repeatable.
    #[arg(long)]
    gate_report: Vec<PathBuf>,
    /// A `kl compare` or `kl score` report (--json-out) of the same image, attached to the receipt so its
    /// divergence from a reference travels with its speed; repeatable. `NAME=PATH` names it (letters, digits,
    /// `.`, `_`, `+`, `-`; e.g. `bf16=kl-bf16.json`), a bare PATH is named `kl`. An invalid name or one given twice
    /// exits 2. A raw-tier report is read only from a directory holding `.sonde-private` (else exit 2), keeps its
    /// tier, and attaches its corpus hash keyed by HMAC-SHA256 under a salt kept beside it.
    #[arg(long, value_name = "[NAME=]PATH")]
    kl_report: Vec<String>,
    /// Served GPU KV pool size in tokens (recorded in the receipt and shown in `history`).
    #[arg(long, conflicts_with = "boot_audit")]
    kv_pool: Option<u64>,
    /// A `boot-audit --json-out` file or raw boot log to read the served KV pool size from, and, with a
    /// checkpoint, the serving flags its engine-args line records (lines that differ, two boots, exit 2).
    #[arg(long, conflicts_with = "kv_pool")]
    boot_audit: Option<PathBuf>,
    #[command(flatten)]
    manifest: ManifestArgs,
    /// Hardware fact for the receipt (CPU, interconnect, power policy); repeatable.
    #[arg(long)]
    hardware_note: Vec<String>,
    /// Where the receipt is written. `--out` is the same flag.
    #[arg(long, alias = "out", default_value = "receipt.json")]
    receipt_out: PathBuf,
    /// Read no Prometheus metrics (a server behind a shared gateway, or no scrapes beside the timed requests):
    /// qualify cells carry no cache pressure and a sweep does not use its preemptions stop rule; the receipt
    /// says so.
    #[arg(long)]
    no_telemetry: bool,
    /// Atomically rewrite this JSON file after each qualify cell or sweep level.
    #[arg(long, value_name = "PATH")]
    status_file: Option<PathBuf>,
    /// Always send two dedicated greedy determinism requests instead of reusing compatible ceiling@c1 completions.
    #[arg(long)]
    no_reuse_determinism: bool,
    /// Sample GPU VRAM (nvidia-smi) and host memory around the deep prefill ramp, updating any deferred
    /// cliff/gpu-health and cliff/host-memory rows in --gate-report.
    #[arg(long)]
    sample_vram: bool,
    /// Override bench.prefill_ramp with explicit token depths (comma-separated, e.g. 32k,64k,128k,256k,500k;
    /// pass "legacy" or "" for the legacy single-length cold prefill cell).
    #[arg(long, value_name = "DEPTHS")]
    prefill_ramp: Option<String>,
    /// Hard wall-clock seconds; default 2 h for qualify, 15 min for sweep.
    #[arg(long)]
    budget: Option<f64>,
}

#[derive(Args)]
struct MeasureCmdArgs {
    #[command(flatten)]
    target: Target,
    /// With --block, fixes every prompt: the same seed and block send byte-identical prompts in both arms.
    #[arg(long)]
    seed: String,
    /// The block's index; blocks with different indexes share no prompt prefix. With --inboot-pairs, the first
    /// pair's index (default 0).
    #[arg(long, required_unless_present = "inboot_pairs")]
    block: Option<u32>,
    /// The arm's label, e.g. base or candidate. Not used with --inboot-pairs (use --base-arm / --candidate-arm).
    #[arg(long, required_unless_present = "inboot_pairs", conflicts_with = "inboot_pairs")]
    arm: Option<String>,
    /// Run N interleaved OFF/ON pairs against one already-running server without restarting or re-priming,
    /// stamping every block with one shared boot_id and `inboot: true`. Writes <base>-b<k>.json and
    /// <candidate>-b<k>.json into --run-dir in the seed's randomized pair order.
    #[arg(long, value_name = "N", requires = "run_dir", conflicts_with = "receipt_out")]
    inboot_pairs: Option<usize>,
    /// Base (OFF) arm label for --inboot-pairs.
    #[arg(long, default_value = "base")]
    base_arm: String,
    /// Candidate (ON) arm label for --inboot-pairs.
    #[arg(long, default_value = "candidate")]
    candidate_arm: String,
    /// Write --off-val / --on-val to this file before each arm's block in --inboot-pairs.
    #[arg(long, requires = "inboot_pairs", conflicts_with = "toggle_cmd")]
    toggle_file: Option<PathBuf>,
    /// Run `sh -c CMD` (with SONDE_ARM, SONDE_VAL, SONDE_BLOCK) before each arm's block in --inboot-pairs.
    #[arg(long, requires = "inboot_pairs", conflicts_with = "toggle_file")]
    toggle_cmd: Option<String>,
    /// Value written or passed in SONDE_VAL for the base (OFF) arm in --inboot-pairs.
    #[arg(long, default_value = "0")]
    off_val: String,
    /// Value written or passed in SONDE_VAL for the candidate (ON) arm in --inboot-pairs.
    #[arg(long, default_value = "1")]
    on_val: String,
    /// Reuse the first pair's prompt prefix across --inboot-pairs (the default), so a deep-context KV cache stays
    /// warm across OFF/ON toggles. Block numbers on disk still advance.
    #[arg(long, action = clap::ArgAction::SetTrue, requires = "inboot_pairs", conflicts_with = "no_reuse_prefix")]
    reuse_prefix: bool,
    /// Give each --inboot-pairs pair its own prompt prefix (the block index), which drops a deep-context KV cache
    /// between pairs.
    #[arg(long, action = clap::ArgAction::SetTrue, requires = "inboot_pairs")]
    no_reuse_prefix: bool,
    /// Candidate levers for one boot, comma-separated `NAME=VAL`. Each lever is interleaved with the base arm.
    #[arg(long, value_name = "NAME=VAL[,NAME=VAL...]", requires = "inboot_pairs")]
    toggle_matrix: Option<String>,
    /// One candidate lever `NAME=VAL` for --inboot-pairs. Repeatable. Combined with --toggle-matrix.
    #[arg(long, value_name = "NAME=VAL", requires = "inboot_pairs")]
    toggle_arm: Vec<String>,
    /// Toggle value for the base arm when --toggle-matrix or --toggle-arm is set. Default: --off-val.
    #[arg(long, requires = "inboot_pairs")]
    toggle_base: Option<String>,
    /// Warn when a concurrent shape's steady decode overlap is shorter than this many seconds (`0` disables).
    #[arg(long, default_value_t = 5.0)]
    min_overlap_s: f64,
    /// Atomically rewrite this JSON file after each shape, or after each in-boot pair.
    #[arg(long, value_name = "PATH")]
    status_file: Option<PathBuf>,
    /// Scrape Prometheus /metrics before and after each block to record step_ms, accepted_per_step,
    /// kv_cache_usage and preemptions in the block receipt.
    #[arg(long)]
    telemetry: bool,
    /// Explicit Prometheus /metrics URL (implies --telemetry); default <server root>/metrics.
    #[arg(long)]
    metrics_url: Option<String>,
    /// Optional white-box profile hook invoked before/after each measured shape (`SONDE_PHASE=before|after`,
    /// `SONDE_SHAPE`, `SONDE_ARM`, `SONDE_BLOCK`, `SONDE_OUT_DIR`); attaches `$SONDE_OUT_DIR/profile-summary.json`
    /// to the shape receipt when written.
    #[arg(long, value_name = "CMD")]
    profile_hook: Option<String>,
    /// Run `sh -c CMD` before each measured shape (`SONDE_SHAPE_ID`, `SONDE_CONCURRENCY`,
    /// `SONDE_CONTEXT_TOKENS`, `SONDE_ARM`, `SONDE_BLOCK`, `SONDE_PHASE=pre`).
    #[arg(long, value_name = "CMD")]
    pre_shape_cmd: Option<String>,
    /// Run `sh -c CMD` after each measured shape (`SONDE_PHASE=post`, even on shape request errors).
    #[arg(long, value_name = "CMD")]
    post_shape_cmd: Option<String>,
    /// Scan this directory for `.json` / `.json.gz` Chrome-trace files after measurement and reduce them.
    #[arg(long, value_name = "DIR")]
    profile_trace_dir: Option<PathBuf>,
    /// Kernel classification preset for --profile-trace-dir (`default`, `moe-sm80`, `moe-sm120`, `dense-cuda`).
    #[arg(long, value_name = "NAME", default_value = "default")]
    profile_reduce_preset: String,
    /// Write the reduced GPU profile JSON (`sonde-llm/profile-reduce/v1`) here when --profile-trace-dir is set.
    #[arg(long, value_name = "FILE")]
    profile_reduce_out: Option<PathBuf>,
    /// What the change may move, named before the data: `identical` (one prompt set per block; decided on step
    /// time), `numerics` (new prompts per pass; decided on decode rate), or `kernel` (a kernel or graph change: one
    /// prompt set per block, step time decides, tokens per step reported apart, and verdict --kl-report gates PASS).
    #[arg(long)]
    class: sonde_llm::bench::receipt::ChangeClass,
    /// The serving boot's identity; default the server's process_start_time_seconds when it exports one.
    #[arg(long)]
    boot_id: Option<String>,
    /// Recipe name recorded in the receipt.
    #[arg(long)]
    recipe_name: Option<String>,
    /// Image reference as served.
    #[arg(long)]
    image: Option<String>,
    /// The exact image measured (`sha256:...`), part of the block's comparability key.
    #[arg(long)]
    image_digest: Option<String>,
    /// Hardware fact for the receipt; repeatable.
    #[arg(long)]
    hardware_note: Vec<String>,
    /// Write the block receipt here, overwriting any file; one of --receipt-out or --run-dir.
    #[arg(long, conflicts_with = "run_dir", required_unless_present = "run_dir")]
    receipt_out: Option<PathBuf>,
    /// Write the block to DIR/<arm>-b<N>.json and refuse, before any request, a block of another tool build, seed,
    /// class, shapes/verdict/request hash or prompt set already in DIR (and an existing file without --force);
    /// one of --run-dir or --receipt-out.
    #[arg(long, value_name = "DIR", conflicts_with = "receipt_out", required_unless_present = "receipt_out")]
    run_dir: Option<PathBuf>,
    /// The run id recorded in the block (letters, digits, `.`, `_`, `+`, `-`); default the run directory's name.
    #[arg(long, value_name = "ID")]
    run: Option<String>,
    /// Overwrite this block's file in --run-dir (the other blocks are still compared).
    #[arg(long, requires = "run_dir")]
    force: bool,
    /// Also write every timed output frame as JSONL (one line per request).
    #[arg(long)]
    raw_out: Option<PathBuf>,
    /// Hard wall-clock seconds; default 15 min.
    #[arg(long)]
    budget: Option<f64>,
}

#[derive(Args)]
struct VerdictCmdArgs {
    /// Block receipts of both arms, in any order.
    #[arg(required_unless_present_any = ["seed", "run_dir"], conflicts_with = "run_dir")]
    blocks: Vec<PathBuf>,
    /// Before any block: print the first pair's arm order for this seed (exit 3).
    #[arg(long, conflicts_with = "blocks")]
    seed: Option<String>,
    /// Read DIR/<base>-b<N>.json and DIR/<candidate>-b<N>.json instead of naming files (labels from --base and
    /// --candidate; default base and candidate).
    #[arg(long, value_name = "DIR", conflicts_with_all = ["blocks", "seed"], required_unless_present_any = ["blocks", "seed"])]
    run_dir: Option<PathBuf>,
    /// The base arm's label; the blocks' other label is the candidate.
    #[arg(long, alias = "baseline", default_value = "base")]
    base: String,
    /// The candidate arm's label: named in the first pair's order (default `candidate`); with blocks, theirs must
    /// match it.
    #[arg(long)]
    candidate: Option<String>,
    /// The arms' shared request extras may differ: the arm switch is a request field.
    #[arg(long)]
    allow_request_diff: bool,
    /// Accept blocks without GPU state; the arms' power caps and clock throttling then go unchecked.
    #[arg(long)]
    waive_gpu_state: bool,
    /// Blocks that carry no boot id ran on the boot of the others: both arms in one process.
    #[arg(long, conflicts_with = "assume_different_boots")]
    assume_same_boot: bool,
    /// Blocks that carry no boot id ran one boot per arm.
    #[arg(long)]
    assume_different_boots: bool,
    /// Use the tighter in-boot sequential noise model (min_pairs = 2, no cross-boot floor); auto-detected when
    /// all blocks carry `inboot: true`.
    #[arg(long, conflicts_with = "assume_different_boots")]
    inboot: bool,
    /// Override the deciding metric (e.g. `step-ms` or `engine-step-ms` to decide directly on step time without
    /// speculative acceptance variance masking wins).
    #[arg(long, value_enum, conflicts_with = "seed")]
    metric: Option<sonde_llm::bench::verdict::MetricOverride>,
    /// Read the blocks as a regression guard even under a flatness rule: every margin at least 4 %; under `class
    /// identical`, step time decides and tokens per step / decode rate refuse a PASS only on a credible loss; under
    /// `class numerics`, per-stream decode rate decides directly; under `class kernel`, step time decides, tokens
    /// per step is reported apart, and decode rate refuses a PASS only on a credible loss.
    #[arg(long, conflicts_with = "seed")]
    guard: bool,
    /// A judged KL comparison (`kl compare` / `kl score --json-out`) to show beside the outcome; class `kernel`
    /// needs one re-judged from its metrics against declared thresholds (status labels are not evidence) and whose
    /// candidate image digest is on every paired candidate block.
    #[arg(long, conflicts_with = "seed")]
    kl_report: Option<PathBuf>,
    /// Also write the verdict as Markdown.
    #[arg(long)]
    markdown_out: Option<PathBuf>,
    /// Also write the verdict as JSON.
    #[arg(long)]
    json_out: Option<PathBuf>,
}

#[derive(Args)]
struct ScoreCmdArgs {
    /// Block receipts of both arms, in any order.
    #[arg(required_unless_present_any = ["run_dir", "qualify_base"], conflicts_with_all = ["run_dir", "qualify_base"])]
    blocks: Vec<PathBuf>,
    /// Read DIR/<base>-b<N>.json and DIR/<candidate>-b<N>.json instead of naming files.
    #[arg(long, value_name = "DIR", conflicts_with_all = ["blocks", "qualify_base"], required_unless_present_any = ["blocks", "qualify_base"])]
    run_dir: Option<PathBuf>,
    /// The base arm's label; the blocks' other label is the candidate.
    #[arg(long, alias = "baseline", default_value = "base")]
    base: String,
    /// The candidate arm's label: named in `next` (default `candidate`); with blocks, theirs must match it.
    #[arg(long)]
    candidate: Option<String>,
    /// Private workload profile (`sonde-llm/workload/v1`): exact shape IDs to baseline request-seconds per
    /// baseline request-hour.
    #[arg(long, value_name = "PATH")]
    workload: PathBuf,
    /// The arms' shared request extras may differ: the arm switch is a request field.
    #[arg(long)]
    allow_request_diff: bool,
    /// Accept blocks without GPU state; the arms' power caps and clock throttling then go unchecked.
    #[arg(long)]
    waive_gpu_state: bool,
    /// Blocks that carry no boot id ran on the boot of the others: both arms in one process.
    #[arg(long, conflicts_with = "assume_different_boots")]
    assume_same_boot: bool,
    /// Blocks that carry no boot id ran one boot per arm.
    #[arg(long)]
    assume_different_boots: bool,
    /// Read the blocks as a regression guard even under a flatness rule (same forward as `verdict --guard`).
    #[arg(long)]
    guard: bool,
    /// A judged KL comparison to show beside the outcome, and to gate a class `kernel` PASS (as `verdict`).
    #[arg(long)]
    kl_report: Option<PathBuf>,
    /// Two non-measure receipts for the old-receipt path: the result is `not_decidable` (exit 2), never a score.
    #[arg(long, value_name = "PATH", requires = "qualify_candidate", conflicts_with_all = ["blocks", "run_dir"])]
    qualify_base: Option<PathBuf>,
    /// The candidate's non-measure receipt, with --qualify-base.
    #[arg(long, value_name = "PATH", requires = "qualify_base", conflicts_with_all = ["blocks", "run_dir"])]
    qualify_candidate: Option<PathBuf>,
    /// Also write the workload score as Markdown.
    #[arg(long)]
    markdown_out: Option<PathBuf>,
    /// Also write the workload score as JSON.
    #[arg(long)]
    json_out: Option<PathBuf>,
    /// Write workload-score.json, workload-score.md and the exact workload bytes to DIR; refuses an existing score
    /// receipt of another profile sha256 unless --force, which records reweighted_from.
    #[arg(long, value_name = "DIR")]
    out: Option<PathBuf>,
    /// Overwrite a score receipt of another profile, recording `reweighted_from`.
    #[arg(long, requires = "out")]
    force: bool,
}

#[derive(Args, Clone)]
struct InitArgs {
    /// `vllm` or `tabby` (TabbyAPI).
    #[arg(long)]
    engine: sonde_llm::init::Engine,
    /// The checkpoint: an absolute directory, mounted read-only, or (vLLM) a hub id downloaded at the first boot.
    #[arg(long)]
    model: String,
    /// The model name clients use (the profile's model).
    #[arg(long)]
    served_name: String,
    /// Directory that receives serve.sh and profile.json.
    #[arg(long)]
    out: PathBuf,
    /// Tensor-parallel size: the GPUs the container gets.
    #[arg(long, default_value_t = 1)]
    tp: u32,
    /// How the GPUs are linked; required with --tp 2 or more.
    #[arg(long, value_parser = ["pcie", "nvlink"])]
    interconnect: Option<String>,
    /// Listener port, published on 127.0.0.1 only.
    #[arg(long, default_value_t = 8000)]
    port: u16,
    /// Server context length; the profile's client window is this minus its context margin.
    #[arg(long, default_value_t = 131_072)]
    max_model_len: u64,
    /// Concurrent sequences (TabbyAPI: max_batch_size); the profile's concurrency, at most 64.
    #[arg(long, default_value_t = 8)]
    max_num_seqs: u32,
    /// Image repository; default the engine's official public image.
    #[arg(long)]
    image: Option<String>,
    /// The image's digest (`sha256:...`); without it serve.sh carries a placeholder that cannot be pulled.
    #[arg(long)]
    image_digest: Option<String>,
    /// The chat template's reasoning parser (vLLM --reasoning-parser; TabbyAPI's own parser is always on and the name
    /// is recorded in the profile). Also declares reasoning_history.
    #[arg(long)]
    reasoning_parser: Option<String>,
    /// The chat template's tool-call parser (vLLM --tool-call-parser; TabbyAPI tool_format, default auto).
    #[arg(long)]
    tool_parser: Option<String>,
    /// Serve images; otherwise the recipe is text-only (vLLM --language-model-only).
    #[arg(long)]
    vision: bool,
    /// Overwrite an existing serve.sh or profile.json.
    #[arg(long)]
    force: bool,
}

fn run_init(a: InitArgs) -> anyhow::Result<i32> {
    let out = a.out.clone();
    let opts = sonde_llm::init::Options {
        engine: a.engine,
        model: a.model,
        served_name: a.served_name,
        out: a.out,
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

#[derive(Args, Clone, Default)]
struct DockerArgs {
    /// Docker context to run against.
    #[arg(long, conflicts_with_all = ["docker_host", "ssh_host"])]
    docker_context: Option<String>,
    /// Docker engine to run against, e.g. ssh://user@builder.
    #[arg(long, conflicts_with = "ssh_host")]
    docker_host: Option<String>,
    /// Run docker on a remote SSH host (`ssh <HOST> docker ...`), using that host's daemon and registry credentials.
    #[arg(long)]
    ssh_host: Option<String>,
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
struct Qualified {
    /// receipt.json of the qualification run of this exact image.
    #[arg(long, required_unless_present = "allow_unqualified")]
    receipt: Option<PathBuf>,
    /// The release manifest being released (`release manifest`, or a receipt's `recipe.manifest`): the receipt's
    /// manifest must match it in image, checkpoint and flags, and its image must be the one released. Required when
    /// the receipt records a manifest.
    #[arg(long)]
    manifest: Option<PathBuf>,
    /// Proceed without a publishable receipt, or one that does not qualify this manifest (the reasons are printed).
    #[arg(long)]
    allow_unqualified: bool,
    /// Waive one FAIL row of the --receipt: `<sha256 of the receipt file>:<check>`, the row as `id` or `layer/id`.
    /// Only that row leaves the refusal reasons; the FAIL stays in the receipt, and the waiver is recorded beside it
    /// (`<receipt stem>.waivers.json`) and in the record. Repeatable, each with its own --reason in the same order; a
    /// sha that is not the receipt's, a row it does not record as FAIL or a missing reason exits 2.
    #[arg(long = "waive", value_name = "SHA256:CHECK", requires = "receipt")]
    waive: Vec<String>,
    /// Why the waived row is accepted: one per --waive, in order.
    #[arg(long = "reason", requires = "waive")]
    reason: Vec<String>,
}

/// What a qualified release carries: the manifest being released and the waivers used.
struct Cleared {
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

/// The parts of a release manifest besides the image digest and the boot audit.
#[derive(Args, Clone, Default)]
struct ManifestArgs {
    /// The checkpoint served, as the operator names it (a hub commit, a producer's digest): the only part that
    /// identifies the weights' bytes. Given (or --checkpoint-dir), bench records a release manifest in the receipt.
    #[arg(long)]
    checkpoint_revision: Option<String>,
    /// The checkpoint directory: files up to 64 MiB (configs, tokenizer, index) are hashed, larger ones (weights)
    /// listed by path and size, never read.
    #[arg(long)]
    checkpoint_dir: Option<PathBuf>,
    /// Launcher script or JSON argv whose resolved engine flags the manifest records when no boot audit holds the
    /// engine's args line (with the profile's env).
    #[arg(long)]
    launcher: Option<PathBuf>,
}

#[cfg(unix)]
#[derive(Subcommand)]
enum ExperimentCmd {
    /// Run a plan through a host adapter: reconcile any attempt the journal leaves open, then one attempt.
    ///
    /// `--pairs 0` is the adapter conformance run: take a lease for the hold, boot each arm (its argv byte for byte its
    /// dry run's, without preflight), verify it serves, restore and check the route; zero requests. `--pairs N`
    /// measures up to N pairs of blocks into RUN/blocks (same boot: in the seed's arm order; one boot per arm: base,
    /// then candidate), after each arm's dry run passes staleness and preflight, each block on its verified arm inside
    /// the hold, with a verdict look after each pair: PASS, FAIL or VOID stop; same boot, MORE measures verdict's next
    /// pair while the budget past pairs_low and the hold cover the largest pair seen. A PASS is scored; an eligible
    /// candidate (PASS, decidable plan, complete measurement, score decided or covered with its objective met and no
    /// regression) is qualified with --qualify. RUN/report.json and report.md are shareable. A crash inside the hold
    /// resumes; any restore ends a same-boot run (`next: new_run`). Restore runs on every path, SIGINT, SIGTERM and
    /// SIGHUP included; a signal during reconcile ends the run before a new lease. A verify reply may itemize the
    /// host's checks, each judged on its own wherever verify is called, a restore's by a verify after it; a dry run
    /// states the arm's forced values or refuses one the engine does not support, before the lease. Exits, first
    /// matching: 5 restoration failed or unknown, a check failed after the restore, or cleanup outstanding (no boot
    /// until a later run clears it); 4 incomplete (a boot or measure error, panic or timeout, an interrupt, the host
    /// not acquired, the lease lost even beside a failing check, the hold exhausted before any look, a block unmeasured
    /// twice, or a qualification stopped before its judgement other than by a check or a forced value: `next:
    /// qualify`); 2 refused (inputs, pins, an unusable plan, an unknown hold, an argv, identity, image or layout
    /// mismatch, a wrong arm, a failed, contradicted or missing check, a forced value unsupported or not effective, a
    /// stale arm, a run that cannot be completed, a preflight FAIL, a block that cannot be set aside, blocks verdict
    /// cannot compare); 6 qualification failed (gate or bench exited non-zero, or an unpublishable receipt); 1 verdict
    /// FAIL or VOID, or PASS on a descriptive plan; 3 MORE (a stop on budget or hold included); 0 PASS, conformance
    /// passed. Exit 2 means the host or the inputs are wrong and an operator must fix them before any retry, so a
    /// failed check or forced value is 2 before or after the lease, in a qualify attempt too.
    Run {
        /// The plan (`sonde-llm plan`'s plan.json): copied to RUN/plan.json and pinned by sha256.
        #[arg(long)]
        plan: PathBuf,
        /// The profile the plan was made from (pinned by sha256).
        #[arg(long)]
        profile: PathBuf,
        /// The workload profile the plan was made from (pinned by sha256).
        #[arg(long)]
        workload: PathBuf,
        /// The host adapter executable; a relative path resolves against the cwd.
        #[arg(long, value_parser = existing_path)]
        adapter: PathBuf,
        /// The run directory; its name is the run id, and with the journal's nonce prefixes every lease key
        /// (`<run>.<nonce>.<attempt>`).
        #[arg(long, value_name = "RUN")]
        run_dir: PathBuf,
        /// Pairs to measure, at most the plan's pairs_high; 0 is the adapter conformance run.
        #[arg(long)]
        pairs: Option<usize>,
        /// Seconds the lease holds the host, enforced host-side. Default: measuring, the requested pairs priced from
        /// the plan +25 % when fully known; the conformance run, its own steps (both boots or a boot and a switch, two
        /// verifies at --verify-timeout, the restore) +25 %, when the plan prices each; else required. No step (boot,
        /// switch, block) starts that the remaining hold and the restore cannot cover.
        #[arg(long, value_name = "S")]
        hold: Option<f64>,
        /// Seconds a boot may wait in the host's queue before it starts.
        #[arg(long, value_name = "S", default_value_t = 600.0)]
        acquire_timeout: f64,
        /// Seconds a boot may take once the host is acquired.
        #[arg(long, value_name = "S", default_value_t = 1800.0)]
        boot_timeout: f64,
        /// Seconds a verify or a dry run may take.
        #[arg(long, value_name = "S", default_value_t = 60.0)]
        verify_timeout: f64,
        /// Seconds a restore may take; past it the restore is unknown and the cleanup outstanding.
        #[arg(long, value_name = "S", default_value_t = 600.0)]
        restore_timeout: f64,
        /// Qualify an eligible candidate: this build's `gate --strict`, then `bench --mode qualify` with that report
        /// and the boot's image digest, on the candidate's live boot (one boot per arm) or on a candidate-only boot
        /// under a new lease (same boot).
        #[arg(long)]
        qualify: bool,
        /// On clean success, skip the final daily-restore step so a chained next experiment can start immediately;
        /// on any error, failure, or signal/abort, always restore as before.
        #[arg(long)]
        keep_down: bool,
    },
    /// Make each of a host adapter's itemized checks fail on its own, before any downtime: `verify` once clean, then
    /// once per check it lists with `inject: <id>`. Only `verify`, on a lease key no run uses: no lease, no boot, no
    /// restore. Passes when the clean call lists at least one check and none failed, and each injected call fails
    /// exactly its check, keeps every other check's clean value and does not say ok overall. Rows on stdout, ids and
    /// details on stderr. Exits 0 every row passed; 1 a row failed, or no checks; 2 invalid input; 4 interrupted.
    AdapterTest {
        /// The host adapter executable; a relative path resolves against the cwd.
        #[arg(long, value_parser = existing_path)]
        adapter: PathBuf,
        /// The adapter's working directory, where each call leaves its request, reply and stderr (private).
        #[arg(long, value_name = "DIR")]
        out: PathBuf,
        /// Seconds each verify may take; past it the adapter's process group is killed and the row fails.
        #[arg(long, value_name = "S", default_value_t = 60.0)]
        verify_timeout: f64,
    },
    /// Offline and read-only: each attempt's state, outstanding cleanup and the next action. Exits 0; 5 with cleanup
    /// outstanding, or an attempt left open by a runner that is gone (reconcile needed); 2 when the journal cannot be
    /// read.
    Status {
        /// The run directory.
        #[arg(long, value_name = "RUN")]
        run_dir: PathBuf,
    },
}

#[derive(Subcommand)]
enum IdentityCmd {
    /// Send the frozen greedy prompt set (temperature 0, one request at a time, the profile's request fields) and
    /// write each output's generated token IDs, else its logprob tokens, else its text, with a digest. The first
    /// prompt decides which evidence field the server accepts; the record names it. Exits 1 when discovery fails.
    Record {
        #[command(flatten)]
        target: Target,
        /// Write the record here.
        #[arg(long)]
        out: PathBuf,
        /// Tokens per prompt; records of another budget do not compare.
        #[arg(long, default_value_t = sonde_llm::identity::DEFAULT_MAX_TOKENS)]
        max_tokens: u64,
        /// A label stored in the record (e.g. the arm or image).
        #[arg(long)]
        label: Option<String>,
        /// Hard wall-clock seconds for the whole command.
        #[arg(long)]
        budget: Option<f64>,
    },
    /// Before a long A/A: whether output repeats at each level the comparison will run.
    ///
    /// One level per `bench.shapes` entry (at each --concurrency asked for, default every shape's; a concurrency no
    /// shape uses gets one level with the bench request alone). A level sends what `measure` sends for its shape (the
    /// bench request, then the shape's fields, sampling included), on c streams of short frozen prompts that stand in
    /// for the shape's context, each warmed first with the level's own request as `measure` prefills with its own;
    /// the same requests run --repeats rounds together, with the evidence `record` negotiates (token IDs, else logprob
    /// tokens, else text, which the report names). Per level: identical across rounds, or the first divergence
    /// (round, stream, index, both values), and the verdict reading it supports with why: `identical` where output
    /// repeats; `numerics` or `--guard` where it forks, or where the shape samples without a fixed seed (not sent).
    /// Under class identical, tokens per step that follows the text keeps the verdict at MORE until it settles, and
    /// FAIL if it is still undecided at max_pairs; it settles flat only when the fork noise is small. `identical`
    /// for the comparison needs every shape's level measured and repeating. Short prompts sent whole (not streamed)
    /// can miss a fork that appears only at the shape's long context or only when streaming. Advice only: exits 0
    /// when every level ran to the end, 1 when discovery or a request failed (a fork seen before the failure still
    /// stands), 2 on invalid options.
    Repeat {
        #[command(flatten)]
        target: Target,
        /// Concurrencies, comma-separated (e.g. 1,4,8); default the distinct concurrencies of the profile's
        /// bench.shapes. Shapes at a concurrency left out are named as not checked.
        #[arg(long, value_delimiter = ',', value_parser = clap::value_parser!(u32).range(1..=256))]
        concurrency: Vec<u32>,
        /// Rounds per level; round 1 is the reference the others are compared with.
        #[arg(long, default_value_t = sonde_llm::identity::repeat::DEFAULT_ROUNDS,
              value_parser = clap::value_parser!(u32).range(2..))]
        repeats: u32,
        /// Tokens per request; a fork past it is not seen.
        #[arg(long, default_value_t = sonde_llm::identity::repeat::DEFAULT_MAX_TOKENS,
              value_parser = clap::value_parser!(u64).range(1..))]
        max_tokens: u64,
        /// Also write the report as JSON.
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Hard wall-clock seconds for the whole command.
        #[arg(long)]
        budget: Option<f64>,
    },
    /// Diff a candidate record against a baseline: per prompt, identical or its first divergence (index in the
    /// common evidence, baseline vs candidate value there, and the text around it). Exits 1 on a divergence or a
    /// missing prompt (and on text-only identity under --strict), 2 when the records are not comparable.
    Compare {
        /// The baseline record.
        base: PathBuf,
        /// The candidate record.
        cand: PathBuf,
        /// Also write the comparison as JSON.
        #[arg(long)]
        json_out: Option<PathBuf>,
        #[arg(long)]
        strict: bool,
    },
}

#[derive(Subcommand)]
enum SessionCmd {
    /// Validate a session corpus (one turn per JSONL line, docs/session-corpus.md) offline and summarize it.
    ///
    /// Refuses, naming the line and the field but never a value: a malformed or unknown field, a null `request` or
    /// `expect`, a credential shape on either tier, a `--deny-file` pattern on the synthetic tier, two tiers in one
    /// corpus, a turn index not above its session's previous one, lineage that varies within a session, links a
    /// session not in the corpus, names two origins or closes a cycle, `budget.frozen` above `budget.cap` or unequal
    /// to `output_tokens`, class tokens above `output_tokens`, cached input tokens above
    /// `input_tokens`, a value labelled `missing` (missing is null) and a stale `corpus_request_sha256`. Counted, not
    /// refused: rewritten history, retries and unrelated (helper) requests inside a session, reconstructed messages or
    /// requests, rendered-size mismatches (canonical JSON bytes / 4 outside 0.5-2x `input_tokens`), replay-only
    /// requests, streamed copies, usage-less, sub-agent and interrupted turns. Writes `sonde-llm/session-summary/v1`:
    /// the corpus tier, totals, counts and token sums by kind, and counts only by serving key (`serving_<n>`) and
    /// provenance, with no ID or text. A cell under 5 turns or 3 lineage groups folds into `other`, and named cells follow until `other` passes
    /// too; a corpus under the floor writes its turn count without totals or cells. Its strings, keys and lines are
    /// scanned with the credential rules, the raw-tier line rule and the deny file before it is written or printed.
    /// Exits 0 when the corpus is valid, 1 when the summary would match a rule (nothing written) or cannot be
    /// written, 2 on an invalid corpus or deny file.
    Check {
        /// The corpus (JSONL).
        corpus: PathBuf,
        /// Private patterns, one regex per line: a hard gate on a synthetic-tier corpus, and on the summary.
        #[arg(long)]
        deny_file: Option<PathBuf>,
        /// Also write the summary JSON here.
        #[arg(long)]
        json_out: Option<PathBuf>,
    },
    /// Derive workload weights from a session corpus offline (docs/session-weights.md): baseline request-seconds per
    /// baseline busy hour, per prefill cell (depth, concurrency, cold or append) and decode cell (generation class,
    /// depth, concurrency), mapped onto the baseline receipts' measure shapes.
    ///
    /// A turn's seconds are measured (on --baseline-serving with its three times), `modeled_seconds` (fresh prompt
    /// tokens over the prefill rung at or above its depth, class tokens over its shape's decode rate) or uncovered (a
    /// reason, never 0 s; measured seconds without a cell are reported, outside the weights). Intervals follow the
    /// causal shift (`causal_shift/v1`): a turn starts after every turn it waited on, at that turn's shifted end plus
    /// the recorded gap. Levels only rise until none does, with one restart when that leaves a turn above its
    /// interval's level (`monotone_ascent_restart/v1`), and busy time sums each pool's union
    /// (`sum_of_pool_unions/v1`). Each kind is normalized by its own busy time, then blended. Writes the floored,
    /// shareable `sonde-llm/session-weights/v1` to --out/session-weights.json, then the private, unfloored
    /// `sonde-llm/workload/v1` that `score` reads to --private-dir/workload.json (with --strata, also the private
    /// `sonde-llm/workload-strata/v1` that `session coverage` reads, to --private-dir/workload-strata.json): all or
    /// none, removing an earlier workload.json and workload-strata.json first. Exits 0 when all are written; 1 when
    /// the shareable file would match a hygiene rule (nothing written) or a write fails (no file left); 2 on an
    /// invalid corpus, deny file, map, receipt or blend, a receipt of another build, an ambiguous shape, a blend kind
    /// without busy time, a corpus kind missing from --blend, a derived workload `score` would refuse, or a private
    /// directory without its `.sonde-private` marker.
    Weights {
        /// The corpus (JSONL).
        corpus: PathBuf,
        /// `kind=share,…` summing to 1 (every corpus kind named), or `pooled` (shares of the summed busy time).
        #[arg(long)]
        blend: String,
        /// The serving key whose recorded turns are measured; the map's `baseline.serving_key`.
        #[arg(long)]
        baseline_serving: String,
        /// Receipts of the baseline build: measure blocks for decode shapes, bench receipts for the prefill ramp.
        #[arg(long, required = true, num_args = 1..)]
        baseline_receipt: Vec<PathBuf>,
        /// `sonde-llm/session-weights-map/v1`: the baseline build, bucket edges, and the workload's name, objective
        /// and min_coverage.
        #[arg(long)]
        map: PathBuf,
        /// A directory holding a `.sonde-private` marker: workload.json is written there.
        #[arg(long)]
        private_dir: PathBuf,
        /// Where session-weights.json is written.
        #[arg(long)]
        out: PathBuf,
        /// Also write workload-strata.json into --private-dir: decode seconds per stratum for `session coverage`.
        #[arg(long)]
        strata: bool,
        /// Private patterns, one regex per line: a hard gate on a synthetic-tier corpus, and on session-weights.json.
        #[arg(long)]
        deny_file: Option<PathBuf>,
    },
    /// Account a set of patches' savings over a workload's decode seconds offline (docs/session-coverage.md).
    ///
    /// Reads three private files: strata (`sonde-llm/workload-strata/v1`, from `session weights --strata` or a
    /// private converter), the engine's step rows per stratum (`sonde-llm/engine-coverage/v1`) and the patches'
    /// classes and per-step savings (`sonde-llm/coverage-patches/v1`). Each stratum's seconds split over the first
    /// listed sample whose selected rows reach min_samples observed engine steps (request-steps ÷ b; for a non-proxy
    /// stratum an engine-step equivalent) by time share; each row goes to the one class listing its attribute value,
    /// `unchanged`, or an uncovered reason. Removes an earlier --private-dir/coverage-report.json, then writes the
    /// private `sonde-llm/coverage-report/v1` there only on success: denominators first, the partition of decode
    /// seconds, savings per class, per patch subset and in total, measured and modeled, and the seconds under each
    /// label. Exits 0 when everything is measured; 1 when anything is modeled, labelled or uncovered (the report is
    /// written), or the partition misses decode seconds or the earlier report cannot be removed (nothing written); 2
    /// on an invalid input (a b below 1, a saving above its step time), a value in two lists, inputs bound to another
    /// workload, map or image, or a directory without its marker. Messages name inputs by position, never by ID.
    Coverage {
        /// `sonde-llm/workload-strata/v1`.
        #[arg(long)]
        strata: PathBuf,
        /// `sonde-llm/engine-coverage/v1`.
        #[arg(long)]
        coverage: PathBuf,
        /// `sonde-llm/coverage-patches/v1`.
        #[arg(long)]
        patches: PathBuf,
        /// A directory holding a `.sonde-private` marker: coverage-report.json is written there.
        #[arg(long)]
        private_dir: PathBuf,
    },
    /// Split a session corpus offline into a calibration and an evaluation side by lineage group (docs/session-split.md).
    ///
    /// Within each kind, groups go in sha256(seed, group) order, the first round(holdout × groups) (at least one, and
    /// one short of all) to evaluation. Writes the private `split.json` into --private-dir, recording the system
    /// prompts and tool definitions both sides share, and prints (and with --json-out writes) a shareable, floored
    /// summary: counts per side and kind, no ID. Exits 0 when written; 1 when the summary would match a rule (nothing
    /// written) or a write fails; 2 on an invalid corpus or deny file, a private directory without its marker, a kind
    /// with one lineage group and no --single-group, or a request hash or a non-system message of 64+ estimated tokens
    /// on both sides.
    Split {
        /// The corpus (JSONL).
        corpus: PathBuf,
        /// Orders the lineage groups of each kind: sha256(seed, group).
        #[arg(long)]
        seed: String,
        /// The share of each kind's lineage groups held out for evaluation, in (0, 1).
        #[arg(long)]
        holdout: f64,
        /// The side a kind with a single lineage group goes to.
        #[arg(long, value_parser = ["calibration", "evaluation"])]
        single_group: Option<String>,
        /// A directory holding a `.sonde-private` marker: split.json is written there.
        #[arg(long)]
        private_dir: PathBuf,
        /// Also write the shareable split summary here.
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Private patterns, one regex per line: a hard gate on a synthetic-tier corpus, and on the summary.
        #[arg(long)]
        deny_file: Option<PathBuf>,
    },
    /// Export KL prompts and calibration text from a split corpus offline (docs/session-split.md).
    ///
    /// Up to --per-class turns per side and category (`reasoning`, `code`, `prose`, `tool-syntax`: the recorded turn's
    /// dominant class), in sha256(seed, turn) order, one per request hash; turns with images or no class tokens are
    /// left out. Writes into --private-dir, all private: `kl-prompts.json` (`sonde-llm/kl-prompts/v1`, the corpus's
    /// text tier, evaluation side only; reserved keys stripped from `extra_body` and counted), `calibration.jsonl`
    /// (calibration side only) and `id-map.json`, from each entry's opaque ID (HMAC-SHA256 under a salt drawn for this
    /// export) back to its turn. Exits 0 when all three are written; 1 when a write fails (none is left); 2 on an
    /// invalid corpus, deny file or split, a split of another corpus, or a private directory without its marker.
    Export {
        /// The corpus (JSONL) the split was made from.
        corpus: PathBuf,
        /// `split.json` from `session split`.
        #[arg(long)]
        split: PathBuf,
        /// Entries per side and category.
        #[arg(long)]
        per_class: usize,
        /// Orders the turns of each side and category: sha256(seed, turn).
        #[arg(long)]
        seed: String,
        /// A directory holding a `.sonde-private` marker: the three files are written there.
        #[arg(long)]
        private_dir: PathBuf,
        /// Private patterns, one regex per line: a hard gate on a synthetic-tier corpus.
        #[arg(long)]
        deny_file: Option<PathBuf>,
    },
    /// Per category, the KL of an exported corpus offline: entries, lineage groups, positions, mean KL, top-1, and the
    /// entries whose recorded class disagrees with the sampled completion's finish (docs/session-split.md).
    ///
    /// Reads a `kl compare` report of the `kl sample` corpus drawn from `session export`'s kl-prompts.json, that
    /// corpus, and the export's id-map.json. Writes the lab file `kl-coverage.json` into --out, which must hold a
    /// `.sonde-private` marker: KL from a session corpus never goes on a public card. A category under 5 entries or 3
    /// lineage groups folds into `other`. Exits 0 when written, 1 when a write fails, 2 on inputs of another tier or
    /// corpus, an item the id map does not hold, or a directory without its marker.
    KlCoverage {
        /// The `kl compare` report (--json-out).
        report: PathBuf,
        /// The `kl sample` corpus the report scored.
        #[arg(long)]
        sampled: PathBuf,
        /// The export's id-map.json.
        #[arg(long)]
        id_map: PathBuf,
        /// A directory holding a `.sonde-private` marker: kl-coverage.json is written there.
        #[arg(long)]
        out: PathBuf,
    },
}

// Parsed once per process: boxing the run's flattened target would buy nothing.
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum ReplayCmd {
    /// Replay a session corpus as fixed work against one arm, one request at a time (docs/replay.md).
    ///
    /// Each turn is sent from its recorded history, never from this arm's replies, with only its closed list of
    /// forwarded fields (sampler, thinking settings, tools, tool_choice, parallel_tool_calls, response_format): the
    /// corpus sampler, never a profile extra. Recorded `stop` strings are dropped (`stop_dropped`); other keys are
    /// counted as not forwarded. The runner sets model, stream, max_tokens and the length field to `budget.frozen`, a
    /// seed and a leading tag from (seed, block, turn), and the forcing key. One probe per run establishes the forcing
    /// (`length_field:<name>` or `ignore_eos`, the only key read from cliff.request); none, or a server that reports
    /// no cached tokens, refuses frozen mode. Input is token IDs on /completions when the server proves it (else text,
    /// with a template identity), and an image turn needs a hash-checked `private_ref` under --private-dir and a text
    /// arm. A cold turn reads nothing past its tag's position (found with /tokenize; a tag past one page is
    /// `untaggable`); `--cache append` prepares an extending turn by sending its previous turn's prompt under its own
    /// tag, then reads at most that prompt and misses no more than `measure` allows. A cache holding an earlier run of
    /// the seed and block reads warm, and only records of one seed and block pair: replay each arm on a fresh server
    /// process, any disk cache tier cleared or off. A turn that stops short, fails its cache check, lacks an image or
    /// holds a content part other than text and images (`unsupported_part`, never forwarded) is a gap, never fixed
    /// work. Writes `sonde-llm/session-replay-run/v1` to --private-dir/replay-<arm>-b<block>.json: counts, timings,
    /// finish reasons, hashes and error categories, never model output. A raw-tier corpus is sent only to the profile's
    /// `server_port` at a loopback host or its `server_host`. Exits 0 when every turn completed, 1 with gaps (or when
    /// the server cannot be reached), 2 on an invalid corpus or profile, an unmarked --private-dir, an existing record,
    /// no forcing mechanism, no cached-token report, or a text fallback under `--force-input-tokens require`.
    ///
    /// `--mode live` instead runs each session as a chain on this arm's own replies: the first turn from the corpus,
    /// each later one appending the corpus's next user and tool messages to the arm's previous request and reply, as
    /// chat requests at `budget.cap` with the recorded `stop` and no forcing. A reply whose tool calls (names and
    /// arguments) are not the recorded ones ends its session's chain as `diverged`; no tool result is attached to
    /// another call. Replies stay in memory: the record (--private-dir/replay-<arm>-b<block>.live.json) holds counts,
    /// timings, finish reasons, per-call tool validity and divergence labels, every turn `not_fixed_work`, under its
    /// own schema `sonde-llm/session-replay-live/v1`, and `replay pair` refuses it. Exits 0 when no request failed and
    /// no turn lacked what it needed, 1 otherwise, 2 on an invalid corpus, profile or flag (--cache,
    /// `--force-input-tokens require`), an unmarked --private-dir, an existing record, or a raw-tier corpus off the
    /// profile's endpoint.
    ///
    /// `--cache warm` replays a steady cohort, one block per run (`session-replay-run/v2`): --concurrency recorded
    /// turns of --class, one per lineage group, the same in every block, each forced to --cohort-tokens (a recorded
    /// deviation, `budget_cohort`). Each stream's timed body is warmed at one token and probed twice right after; the
    /// probes' equal cached tokens are the hit every timed request must read (`prefix_miss` under it; no report is
    /// `no_cached_tokens`). --repetitions start behind a barrier, each recording every stream's decode rate inside the
    /// all-stream window, from usage on every frame, and the preemptions read from the profile's metrics on its own
    /// endpoint host. Exits 0 only when the block can pair `ok`, 1 otherwise, 2 as above, with fewer eligible turns
    /// than --concurrency, or on a server without usage on every frame, before any timed request.
    Run {
        #[command(flatten)]
        target: Target,
        /// The corpus (JSONL), checked as `session check` does.
        corpus: PathBuf,
        /// `frozen`: fixed work from the recorded history; `live`: each turn follows this arm's own replies.
        #[arg(long, value_parser = ["frozen", "live"])]
        mode: String,
        /// The arm's label, e.g. base or candidate: letters, digits, `.`, `_` and `-`.
        #[arg(long)]
        arm: String,
        /// With --block, fixes every tag and seed: two arms with the same seed and block send identical requests.
        #[arg(long)]
        seed: String,
        /// The block's index; blocks with different indexes share no prompt prefix.
        #[arg(long)]
        block: u32,
        /// `cold`: every turn unprepared, nothing read past its tag; `append`: an extending turn's previous prompt
        /// prefilled first under its tag, then read from the cache; `warm`: a steady cohort. Frozen mode only.
        #[arg(long, value_parser = ["cold", "append", "warm"], required_if_eq("mode", "frozen"))]
        cache: Option<String>,
        /// `--cache warm`: the cohort's streams, sent together (2 or more).
        #[arg(long)]
        concurrency: Option<u32>,
        /// `--cache warm`: timed repetitions in this block, each behind a barrier.
        #[arg(long)]
        repetitions: Option<u32>,
        /// `--cache warm`: the blocks each arm runs; `--block` is one of them.
        #[arg(long)]
        blocks: Option<u32>,
        /// `--cache warm`: `thinking` (thinking tokens at least half the recorded output) or `tool` (a recorded call).
        #[arg(long, value_parser = ["thinking", "tool"])]
        class: Option<String>,
        /// `--cache warm`: the one output length every stream is forced to, in place of its recorded budget.
        #[arg(long)]
        cohort_tokens: Option<u64>,
        /// `--cache warm`: only turns recorded with at least this many input tokens.
        #[arg(long)]
        min_input_tokens: Option<u64>,
        /// A directory holding a `.sonde-private` marker: the run record is written there and image references
        /// resolve under it.
        #[arg(long)]
        private_dir: PathBuf,
        /// `auto`: token IDs when the server proves them, else text; `require`: refuse text; `never`: text.
        #[arg(long, value_parser = ["auto", "require", "never"], default_value = "auto")]
        force_input_tokens: String,
        /// This arm's serving key: recorded class splits describe the replayed tokens only on turns it served.
        #[arg(long)]
        serving_key: Option<String>,
        /// Hard wall-clock seconds for the whole run (default 6 h); later turns past it are errors.
        #[arg(long)]
        budget: Option<f64>,
    },
    /// Join two frozen run records offline into paired request-time ratios with coverage (docs/replay.md).
    ///
    /// Opens no socket. A turn pairs only when both records completed it as fixed work with the same sent request
    /// hash, input evidence and identity (token IDs, or a known template on a text arm), budget, forcing, deviation
    /// set and cache preparation; every other turn is a gap counted by reason. Per cache preparation (`cold`,
    /// `append`): coverage, and ln(candidate / base) of wall and TTFT seconds over the paired turns (mean, sd,
    /// one-sided 95 % bounds over lineage-group means; one run per arm, so no boot floor), with cells under 5 paired
    /// turns or 3 lineage groups folded into `other`; a cell with no pair keeps its coverage.
    /// Descriptive: no verdict. Prints aggregates only; --json-out writes `sonde-llm/replay-pair/v1`, private (into a
    /// `.sonde-private` directory) on the raw tier, hygiene-scanned and shareable on the synthetic tier. Exits 0 with
    /// at least one pair, 1 with none or when the report would match a hygiene rule (nothing written or printed) or
    /// cannot be written, 2 when a record does not parse or is not frozen (`not_fixed_work`), the two differ in tier,
    /// corpus, seed, block or turns, a raw-tier report would leave a marked directory, or the deny file is unreadable,
    /// empty or invalid.
    ///
    /// Steady-cohort records (`--cache warm`, `session-replay-run/v2`) pair as every declared block of each arm,
    /// --base and --candidate repeated once per block, each side's records of one arm. The pair gets one status:
    /// `broken` (a prefix miss, preemption, early stop, error, join gap or short count on either arm), `unproven` (no
    /// cached tokens, no preemption counter, no timing, a window under 32 tokens, a read above the probes', fewer
    /// than 3 blocks) or `ok`, the only one with ratios: candidate / base in-window decode rate (higher is better),
    /// wall and TTFT (lower is better), with an interval over block means. Exits 0 only on `ok`. A c1 record never
    /// joins a cohort's.
    Pair {
        /// The base arm's run record; once per block for a steady cohort.
        #[arg(long, required = true)]
        base: Vec<PathBuf>,
        /// The candidate arm's run record; once per block for a steady cohort.
        #[arg(long, required = true)]
        candidate: Vec<PathBuf>,
        /// Join arms that force differently on the request hash without the forcing key; the report says so.
        #[arg(long)]
        allow_forcing_diff: bool,
        /// Private patterns, one regex per line: the console and a synthetic-tier report are scanned with them and
        /// the credential rules before either is printed or written.
        #[arg(long)]
        deny_file: Option<PathBuf>,
        /// Also write the report here: into a `.sonde-private` directory on the raw tier.
        #[arg(long)]
        json_out: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum KlCmd {
    /// Sample a reusable on-policy corpus from a reference server (BF16 weights or BF16 KV) at one or more context
    /// depths (e.g. 16K, 64K) to test KV-cache quantization and sparse attention at depth, or from a `--prompts`
    /// manifest (chat messages, OpenAI tools, request extras such as thinking on/off). Saves exact prompt and
    /// completion token IDs with a canonical `corpus_sha256` (covering each prompt as sent) for `kl record --corpus`
    /// and `kl score --corpus`. A malformed manifest exits 2 naming the entry. The manifest's `text_tier`, which each
    /// entry repeats, goes into the corpus and its hash; on the raw tier --out must be in a directory holding
    /// `.sonde-private`, else exit 2 before any request.
    Sample {
        #[command(flatten)]
        target: Target,
        /// Write the sampled corpus JSON here (gzip when the path ends in `.gz`).
        #[arg(long)]
        out: PathBuf,
        /// A prompt manifest (`sonde-llm/kl-prompts/v1`): entries with id, category, chat `messages`, optional
        /// `tools`, `extra_body` (merged into /tokenize and the chat request, e.g. `{"chat_template_kwargs":
        /// {"enable_thinking": false}}`) and `max_tokens`, rendered by the server's chat template and sampled in order
        /// instead of the built-in depth prompts.
        #[arg(long, conflicts_with_all = ["depths", "per", "thinking", "code_files", "prose_files"])]
        prompts: Option<PathBuf>,
        /// Comma-separated target prompt depths in tokens (default: 16000,64000; pass 0 for short prompts).
        #[arg(long, value_delimiter = ',', default_values_t = vec![16_000u64, 64_000u64])]
        depths: Vec<u64>,
        /// Items per (kind, depth) pair (code + prose).
        #[arg(long, default_value_t = 2)]
        per: usize,
        /// Completion tokens sampled per item (with --prompts: per entry without its own `max_tokens`).
        #[arg(long, default_value_t = 512)]
        max_tokens: u64,
        /// Enable thinking mode (`chat_template_kwargs.enable_thinking`).
        #[arg(long)]
        thinking: bool,
        /// Optional code source files for long-context excerpts (built-in synthetic code if omitted).
        #[arg(long = "code")]
        code_files: Vec<PathBuf>,
        /// Optional prose source files for long-context excerpts (built-in synthetic ops notebook if omitted).
        #[arg(long = "prose")]
        prose_files: Vec<PathBuf>,
        /// Hard wall-clock seconds for the whole command (default: 1800 s).
        #[arg(long)]
        budget: Option<f64>,
    },
    /// Score the frozen corpus (or a `--corpus` from `kl sample`) on /v1/completions with teacher-forced prompt
    /// logprobs (vLLM's prompt_logprobs, else echo with logprobs), one item at a time, and write every scored token,
    /// its logprob and the top-k next tokens there. Exits 1 when the server offers no prompt logprobs. The corpus's text
    /// tier goes into the record; on the raw tier --out must be in a directory holding `.sonde-private` (exit 2).
    Record {
        #[command(flatten)]
        target: Target,
        /// Write the record here (gzip when the path ends in `.gz`).
        #[arg(long)]
        out: PathBuf,
        /// Optional sampled corpus JSON from `kl sample`, plain or gzip (scores completion tokens only at each item's
        /// context depth).
        #[arg(long)]
        corpus: Option<PathBuf>,
        /// Alternatives per position, at least 5 (vLLM refuses more than its --max-logprobs, 20 by default).
        #[arg(long, default_value_t = sonde_llm::kl::DEFAULT_TOP_LOGPROBS)]
        top_logprobs: u32,
        #[command(flatten)]
        tags: KlTags,
        /// Hard wall-clock seconds for the whole command.
        #[arg(long)]
        budget: Option<f64>,
    },
    /// Measure a candidate record against a reference: mean and p95 forward KL(P_ref || P_cand) over each position's
    /// top-k (the rest of each distribution as one bucket), top-1 and top-5 agreement, the mean |Δ logprob| of the
    /// corpus tokens, and the five positions diverging most with the text before them. Exits 1 on a breached
    /// threshold (and on WARN under --strict), 2 when the records are not comparable (another corpus, tokenization or
    /// text tier). A raw-tier comparison names tokens by ID without the text before them, and its --json-out goes only
    /// into a directory holding `.sonde-private`.
    Compare {
        /// The reference record (plain or gzip, current or pre-rename schema).
        reference: PathBuf,
        /// The candidate record (plain or gzip).
        candidate: PathBuf,
        #[command(flatten)]
        limits: KlLimits,
        /// Also write the comparison as JSON (what `bench --kl-report` attaches; gzip when the path ends in `.gz`).
        #[arg(long)]
        json_out: Option<PathBuf>,
        #[arg(long)]
        strict: bool,
    },
    /// Write a reference record and its corpus as one versioned bundle (`sonde-llm/kl-export/v1`) for a scorer
    /// outside sonde-llm: per item the prompt as given and its sha256, the token IDs to teacher-force, where the
    /// scored positions start, and the reference's token, logprob and top-k there, plus the corpus sha256 and a
    /// `bundle_sha256` over the whole bundle. Exits 2 when the record is of another corpus, misses an item, or names
    /// no token IDs (an `echo` record), and when the record and its corpus differ in text tier; a raw-tier bundle goes
    /// only into a directory holding `.sonde-private`.
    Export {
        /// The reference record.
        #[arg(long = "ref")]
        reference: PathBuf,
        /// The sampled corpus the reference scored (absent: the built-in frozen corpus).
        #[arg(long)]
        corpus: Option<PathBuf>,
        /// Write the bundle here.
        #[arg(long)]
        out: PathBuf,
    },
    /// Record the server at --base-url as the reference was recorded (its top-k and method) and compare at once.
    Score {
        /// The reference record (plain or gzip, current or pre-rename schema), read and checked against the corpus
        /// before the server is contacted.
        #[arg(long = "ref")]
        reference: PathBuf,
        #[command(flatten)]
        target: Target,
        /// Optional sampled corpus JSON, plain or gzip (required when the reference was recorded with `--corpus`).
        #[arg(long)]
        corpus: Option<PathBuf>,
        /// Also keep the candidate record (gzip when the path ends in `.gz`).
        #[arg(long)]
        out: Option<PathBuf>,
        #[command(flatten)]
        tags: KlTags,
        #[command(flatten)]
        limits: KlLimits,
        /// Also write the comparison as JSON (what `bench --kl-report` attaches; gzip when the path ends in `.gz`).
        #[arg(long)]
        json_out: Option<PathBuf>,
        #[arg(long)]
        strict: bool,
        /// Hard wall-clock seconds for the whole command.
        #[arg(long)]
        budget: Option<f64>,
    },
    /// Offline: join `kl compare` / `kl score` reports (--json-out) across checkpoints, corpora and boots into one
    /// table per reference, corpus and k: every run of every arm (mean KL, p95, top-1), its boot spread,
    /// per-category min-max and run count, single runs marked, reference repeats as controls (the floor), whether
    /// each arm's order against the next is resolved, and the arms missing on a corpus. A file reached twice is read
    /// once. Prints Markdown; the rules are in its legend. Exits 2 when a file named is not a report, none is found or
    /// two text tiers mix. Raw-tier reports give a lab-only table: written only into a directory holding
    /// `.sonde-private`, its corpus hashes keyed, and not printed.
    Table {
        /// Comparison reports (plain or gzip), or directories searched for `*.json` and `*.json.gz`.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// `NAME=LABEL[,LABEL...]`: runs with these labels are one arm, for boots recorded without --checkpoint-id
        /// (a checkpoint a record names wins over the mapping); a candidate mapped to the reference's identity is a
        /// reference repeat. A name none of whose labels occurs in any report is listed as missing. Repeatable.
        #[arg(long = "arm", value_name = "NAME=LABELS")]
        arms: Vec<String>,
        /// Also write the Markdown here.
        #[arg(long)]
        markdown_out: Option<PathBuf>,
        /// Also write the table as JSON (`sonde-llm/kl-table/v1`; gzip when the path ends in `.gz`).
        #[arg(long)]
        json_out: Option<PathBuf>,
    },
    /// Offline: paired diff of two `kl compare` / `kl score` JSON reports (`candidate - base`), flagging whether
    /// `|Δ mean KL|` falls inside the BF16/FP32 rounding noise floor (`--noise-nats`, default 0.002 nats) or
    /// represents a genuine regression/improvement, with per-category, length-bucket and worst-position deltas.
    /// Exits 1 when `Δ mean KL > --noise-nats` (regressed), 2 when the two reports are not comparable.
    Diff {
        /// Baseline `kl compare` / `kl score` JSON report (plain or gzip).
        base: PathBuf,
        /// Candidate `kl compare` / `kl score` JSON report (plain or gzip).
        candidate: PathBuf,
        /// Symmetric noise floor in nats (`|Δ mean KL| <= noise_nats` is flagged as `within_noise`).
        #[arg(long, default_value_t = sonde_llm::kl::diff::DEFAULT_NOISE_NATS)]
        noise_nats: f64,
        /// Also write the diff as JSON (`sonde-llm/kl-diff/v1`; gzip when the path ends in `.gz`).
        #[arg(long)]
        json_out: Option<PathBuf>,
    },
}

/// What `kl record` and `kl score` store about the side they score.
#[derive(Args, Clone)]
struct KlTags {
    /// A label stored in the record (e.g. the arm or quantization).
    #[arg(long)]
    label: Option<String>,
    /// The exact image scored (`sha256:...`), stored in the record.
    #[arg(long)]
    image_digest: Option<String>,
    /// The checkpoint scored (`org/repo@revision`, a file's `sha256:...`), stored as the record's
    /// `producer.checkpoint`; `kl table` groups boots of one checkpoint by it.
    #[arg(long)]
    checkpoint_id: Option<String>,
}

#[derive(Args, Clone, Copy)]
struct KlLimits {
    /// The highest accepted mean KL, in nats.
    #[arg(long)]
    max_kl: Option<f64>,
    /// The lowest accepted top-1 agreement, a fraction (0.95 for 95 %).
    #[arg(long)]
    min_top1: Option<f64>,
}

impl From<KlLimits> for sonde_llm::kl::Thresholds {
    fn from(l: KlLimits) -> Self {
        sonde_llm::kl::Thresholds { max_kl: l.max_kl, min_top1: l.min_top1 }
    }
}

#[derive(Subcommand)]
enum RecipeCmd {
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
        /// matching one is internal jargon, reported by pattern number.
        #[arg(long)]
        deny_file: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum Release {
    /// Write a release manifest: the image digest, the checkpoint's identity and the resolved serving flags (from the
    /// boot audit's engine-args line, else the launcher) under one canonical sha256, for `promote --manifest` and
    /// `publish --manifest`. Exits 2 when a part is missing or the flags are not known statically.
    Manifest {
        /// The image (`sha256:...`).
        #[arg(long)]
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
        /// The image ID. `--image` is the same flag.
        #[arg(long, alias = "image")]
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
        /// File path written by `--card-cmd` (hashed into `docs/img/recipe-card-<sha8>.png`).
        #[arg(long)]
        card_out_src: Option<PathBuf>,
        /// Decode/prefill chart theme (`dark`, `light`, or `both`; default `both` unless set in `bench/ship.json`).
        #[arg(long, value_enum)]
        theme: Option<ShipThemeArg>,
        /// Stage and sanitize the receipt (+ sibling `gate.json`, `--kl`, `--publish-record`) into this repo-relative
        /// directory (e.g. `bench/results/2026-12-21-wave8d`) and upsert it into `bench/history-chart.json`.
        #[arg(long)]
        stage_dir: Option<PathBuf>,
        /// Optional `sonde-llm kl` JSON report to stage as `kl.json`, feed into `history-chart.json`, and sync into
        /// `--card-recipe` `evals`.
        #[arg(long)]
        kl: Option<PathBuf>,
        /// Optional `sonde-llm release publish` JSON record to stage alongside the receipt as `publish.json`.
        #[arg(long)]
        publish_record: Option<PathBuf>,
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

fn pair(s: &str) -> Result<(String, String), String> {
    s.split_once('=')
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .ok_or_else(|| format!("expected KEY=VALUE, got {s:?}"))
}

fn is_config(e: &anyhow::Error) -> bool {
    e.downcast_ref::<ConfigError>().is_some() || matches!(e.downcast_ref::<ApiError>(), Some(ApiError::Config(_)))
}

/// Load, merge and validate the profile. None = zero-config discovery.
fn load_profile(args: &ProfileArgs, model: Option<&str>) -> anyhow::Result<Option<TargetProfile>> {
    let mut p = match &args.profile {
        Some(path) => Some(TargetProfile::load(path)?),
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
    }
    Ok(p)
}

fn write_report(report: &GateReport, out: &Output) -> anyhow::Result<()> {
    print!("{}", report.terminal());
    if let Some(path) = &out.json_out {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(report)? + "\n")?;
    }
    Ok(())
}

fn discovery_row(id: &str, status: Status, detail: String, metrics: serde_json::Value) -> Finding {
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
async fn context(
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

async fn run_check(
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
fn preflight_rows(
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

fn run_preflight(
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

fn write_json<T: serde::Serialize>(path: &Path, value: &T) -> anyhow::Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, serde_json::to_string_pretty(value)? + "\n")?;
    Ok(())
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> anyhow::Result<T> {
    let text =
        std::fs::read_to_string(path).map_err(|e| sonde_llm::schema::config_err(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| sonde_llm::schema::config_err(format!("{}: {e}", path.display())))
}

/// A gate or check report; a `gate --only` row replay is refused by its schema, never read as gate evidence.
fn read_gate_report(path: &Path) -> anyhow::Result<GateReport> {
    let v: serde_json::Value = read_json(path)?;
    if v["schema"] == sonde_llm::check::row_replay::SCHEMA {
        return Err(sonde_llm::schema::config_err(format!(
            "{}: a `gate --only` row replay, never gate evidence: attach the full gate's --json-out",
            path.display()
        )));
    }
    serde_json::from_value(v).map_err(|e| sonde_llm::schema::config_err(format!("{}: {e}", path.display())))
}

fn read_receipt(path: &Path) -> anyhow::Result<Receipt> {
    let r: Receipt = read_json(path)?;
    r.validate().map_err(|e| sonde_llm::schema::config_err(format!("{}: {e}", path.display())))?;
    Ok(r)
}

async fn run_cliff(target: Target, no_telemetry: bool, budget: Option<f64>, out: Output) -> anyhow::Result<i32> {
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
async fn run_gate(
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
async fn run_row_replay(target: Target, a: RowReplayArgs, budget: Option<f64>, out: Output) -> anyhow::Result<i32> {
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

struct BenchArgs {
    target: Target,
    mode: sonde_llm::bench::Mode,
    recipe_name: Option<String>,
    release: Option<String>,
    description: Option<String>,
    image: Option<String>,
    image_digest: Option<String>,
    gate_report: Vec<PathBuf>,
    kl_report: Vec<String>,
    kv_pool: Option<u64>,
    boot_audit: Option<PathBuf>,
    manifest: ManifestArgs,
    hardware_note: Vec<String>,
    receipt_out: PathBuf,
    no_telemetry: bool,
    status_file: Option<PathBuf>,
    no_reuse_determinism: bool,
    sample_vram: bool,
    prefill_ramp: Option<String>,
    budget: Option<f64>,
}

/// A boot audit's JSON (`boot-audit --json-out`), or the raw boot log audited here.
fn read_boot_audit(p: &Path) -> anyhow::Result<sonde_llm::bootaudit::Audit> {
    let text =
        std::fs::read_to_string(p).map_err(|e| sonde_llm::schema::config_err(format!("{}: {e}", p.display())))?;
    Ok(serde_json::from_str(&text).unwrap_or_else(|_| sonde_llm::bootaudit::audit(&text)))
}

/// The release manifest the parts give; None when no checkpoint part is given. The flags come from the boot audit's
/// engine-args line when it has one (evidence of what ran), else from the launcher analyzer.
fn build_manifest(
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
fn key_raw_attachment(name: &str, report: &Path, corpus_sha256: &str) -> anyhow::Result<String> {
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
fn kl_report_arg(arg: &str) -> anyhow::Result<(String, PathBuf)> {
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

async fn run_bench(a: BenchArgs) -> anyhow::Result<i32> {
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
        manifest,
        hardware_note,
        receipt_out,
        no_telemetry,
        status_file,
        no_reuse_determinism,
        sample_vram,
        prefill_ramp,
        budget,
    } = a;
    let started = Instant::now();
    if let Some(d) = image_digest.as_deref().filter(|d| !sonde_llm::release::is_digest(d)) {
        return Err(sonde_llm::schema::config_err(format!("--image-digest {d} is not sha256:<64 hex>")));
    }
    sonde_llm::bench::receipt::check_release_note(release.as_deref(), description.as_deref())
        .map_err(|e| sonde_llm::schema::config_err(format!("--{e}")))?;
    let ramp_override = prefill_ramp
        .as_deref()
        .map(|raw| sonde_llm::bench::parse_prefill_ramp(raw).map_err(sonde_llm::schema::config_err))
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
        let c = sonde_llm::kl::io::read_comparison(&p).map_err(sonde_llm::schema::config_err)?;
        // The report must be about this image: a digest that differs is another build's divergence.
        if let (Some(scored), Some(served)) = (&c.candidate_image_digest, &image_digest)
            && scored != served
        {
            return Err(sonde_llm::schema::config_err(format!(
                "{}: the KL report {name} scored image {scored}, not --image-digest {served}",
                p.display()
            )));
        }
        let mut summary = sonde_llm::kl::KlSummary::from(&c);
        if sonde_llm::session::is_raw(c.text_tier) {
            summary.corpus_sha256 = key_raw_attachment(&name, &p, &c.corpus_sha256)?;
        }
        kl_reports.push(sonde_llm::kl::NamedKl { name, summary });
    }
    let kv_pool_tokens = match (kv_pool, &boot_audit) {
        (Some(n), _) => Some(n),
        (None, Some(p)) => {
            let audit = read_boot_audit(p)?;
            audit
                .kv
                .tokens
                .ok_or_else(|| {
                    sonde_llm::schema::config_err(format!(
                        "{}: boot audit contains no KV pool token count",
                        p.display()
                    ))
                })?
                .into()
        }
        (None, None) => None,
    };
    let mut profile = load_profile(&target.profile, target.model.as_deref())?;
    if let Some(rungs) = ramp_override {
        profile.get_or_insert_with(TargetProfile::default).bench.prefill_ramp = Some(rungs);
    }
    // Built before the server is touched: a manifest that cannot be built must not cost a two-hour run.
    let manifest = build_manifest(image_digest.as_deref(), &manifest, boot_audit.as_deref(), profile.as_ref())?;
    let default_budget = match mode {
        sonde_llm::bench::Mode::Qualify => 7200.0,
        sonde_llm::bench::Mode::Sweep => 900.0,
    };
    let (ctx, discovery) = context(&target, profile, Deadline::after(budget.unwrap_or(default_budget))).await?;
    let Some(ctx) = ctx else {
        let report = GateReport::new("bench", vec![discovery], started.elapsed().as_secs_f64(), false, None);
        print!("{}", report.terminal());
        return Ok(1);
    };
    let recipe = Recipe {
        name: recipe_name.unwrap_or_else(|| ctx.client.model.clone()),
        image,
        image_digest,
        variant: ctx.profile.variant.clone(),
        manifest,
        release,
        description,
        ..Default::default()
    };
    let vram_context = if sample_vram && mode == sonde_llm::bench::Mode::Qualify && !no_telemetry {
        let before = sonde_llm::cliff::telemetry::snapshot(&ctx).await;
        let sampler = sonde_llm::cliff::telemetry::Sampler::default();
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
    };
    let run = sonde_llm::bench::run_bench(&ctx, &opts).await?;
    if let Some((before, sampler)) = vram_context {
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
    let mut receipt = run.receipt;
    receipt.gates = gates;
    for k in &kl_reports {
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
    println!(
        "{:<16} {:>4} {:>4} {:>5} {:>10} {:>10} {:>9} {:>9} {:>9} {:>9}",
        "cell", "ok", "err", "early", "decode p50", "decode agg", "burst", "prefill", "ttft p50", "ttft p99"
    );
    let num = |x: Option<f64>| x.map_or_else(|| "—".to_string(), |v| format!("{v:.1}"));
    for c in &receipt.cells {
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
    let errors = receipt.cells.iter().any(|c| c.errors > 0);
    Ok(if report.exit_code() != 0 || errors { 1 } else { 0 })
}

#[derive(clap::Args)]
struct QualifyArgs {
    #[command(flatten)]
    target: Target,
    /// Directory for boot-audit.json (when --boot-log is passed), gate.json, and qualify.json.
    #[arg(long, value_name = "DIR")]
    out_dir: Option<PathBuf>,
    /// Override path for boot-audit.json (default <out-dir>/boot-audit.json when --boot-log is passed).
    #[arg(long, value_name = "PATH")]
    boot_audit_out: Option<PathBuf>,
    /// Override path for gate.json (default <out-dir>/gate.json).
    #[arg(long, value_name = "PATH")]
    gate_out: Option<PathBuf>,
    /// Override path for the qualify receipt (default <out-dir>/qualify.json). `--out` is the same flag.
    #[arg(long, alias = "out", value_name = "PATH")]
    receipt_out: Option<PathBuf>,
    /// Raw boot log to audit into boot-audit.json and read KV pool / engine flags from.
    #[arg(long, conflicts_with = "boot_audit")]
    boot_log: Option<PathBuf>,
    /// Pre-existing `boot-audit --json-out` file or boot log (same as `bench --boot-audit`).
    #[arg(long, conflicts_with_all = ["boot_log", "kv_pool"])]
    boot_audit: Option<PathBuf>,
    /// Served GPU KV pool size in tokens (recorded in the receipt and shown in `history`).
    #[arg(long, conflicts_with_all = ["boot_log", "boot_audit"])]
    kv_pool: Option<u64>,
    /// Checkpoint config.json (or its directory) for the preflight vision expectation.
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    /// Skip the growing multi-agent replay in the gate phase (replay is on by default in qualify).
    #[arg(long)]
    no_replay: bool,
    /// Private local JSONL replayed after the synthetic replay.
    #[arg(long, conflicts_with = "no_replay")]
    recorded: Option<PathBuf>,
    /// Also run the opt-in concurrent behaviour probes (N20–N23) in the gate phase.
    #[arg(long)]
    behaviour: bool,
    /// Do not treat gate WARN rows as failures (strict is on by default in qualify).
    #[arg(long)]
    no_strict: bool,
    /// Run cliff's own cold deep prefill (N14) instead of deferring VRAM/host-memory sampling to bench's ramp.
    #[arg(long)]
    no_defer_deep_prefill: bool,
    /// Skip N16 Prometheus / GPU telemetry and per-cell pressure scrapes.
    #[arg(long)]
    no_telemetry: bool,
    /// Recipe name shown on charts and cards.
    #[arg(long)]
    recipe_name: Option<String>,
    /// Release label (e.g. r3) shown in README progression tables.
    #[arg(long)]
    release: Option<String>,
    /// One-line Markdown description of what the release changed.
    #[arg(long)]
    description: Option<String>,
    /// Image reference as served (e.g. registry/repo:tag).
    #[arg(long)]
    image: Option<String>,
    /// Exact image digest (`sha256:...`); required for a publishable receipt.
    #[arg(long)]
    image_digest: Option<String>,
    /// A `kl compare` or `kl score` report (--json-out) attached to the receipt; repeatable.
    #[arg(long, value_name = "[NAME=]PATH")]
    kl_report: Vec<String>,
    #[command(flatten)]
    manifest: ManifestArgs,
    /// Hardware fact for the receipt (CPU, interconnect, power policy); repeatable.
    #[arg(long)]
    hardware_note: Vec<String>,
    /// Always send two dedicated greedy determinism requests instead of reusing compatible ceiling@c1 completions.
    #[arg(long)]
    no_reuse_determinism: bool,
    /// Override bench.prefill_ramp with explicit token depths (comma-separated, e.g. 32k,64k,128k,256k,500k).
    #[arg(long, value_name = "DEPTHS")]
    prefill_ramp: Option<String>,
    /// Atomically rewrite this JSON file after each qualify cell.
    #[arg(long, value_name = "PATH")]
    status_file: Option<PathBuf>,
    /// Hard wall-clock seconds for the combined run.
    #[arg(long)]
    budget: Option<f64>,
    /// Screen selected concurrent floor cells against `--baseline` after live checks and before `cliff`/full `bench`.
    /// Aborts with exit code 3 and `<out-dir>/screen-abort.json` on regression or errors; otherwise continues in the
    /// same boot and reuses the screened cells.
    #[arg(long, requires = "baseline")]
    screen_first: bool,
    /// Baseline `qualify.json` receipt compared against when `--screen-first` is set.
    #[arg(long, value_name = "QUALIFY_JSON", requires = "screen_first")]
    baseline: Option<PathBuf>,
    /// Comma-separated cell IDs to screen: `floor@c*` and/or `prefill@*` (default: all `floor@c*` with concurrency > 1).
    #[arg(long, value_name = "IDS", requires = "screen_first")]
    screen_cells: Option<String>,
    /// Minimum allowed decode throughput delta (%) vs `--baseline` before `--screen-first` aborts.
    #[arg(long, value_name = "PCT", default_value_t = -2.0, allow_hyphen_values = true, requires = "screen_first")]
    screen_min_delta_pct: f64,
    /// Override path for the self-contained dark-mode HTML summary report (default <out-dir>/report.html).
    #[arg(long, value_name = "PATH", conflicts_with = "no_html")]
    html_out: Option<PathBuf>,
    /// Do not write the HTML summary report (`report.html`).
    #[arg(long)]
    no_html: bool,
}

async fn run_qualify(a: QualifyArgs) -> anyhow::Result<i32> {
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
        no_reuse_determinism,
        prefill_ramp,
        status_file,
        budget,
        screen_first,
        baseline,
        screen_cells,
        screen_min_delta_pct,
        html_out,
        no_html,
    } = a;
    let started = Instant::now();
    let strict = !no_strict;
    let replay = !no_replay;
    let defer_deep_prefill = !no_defer_deep_prefill;
    if let Some(d) = image_digest.as_deref().filter(|d| !sonde_llm::release::is_digest(d)) {
        return Err(sonde_llm::schema::config_err(format!("--image-digest {d} is not sha256:<64 hex>")));
    }
    sonde_llm::bench::receipt::check_release_note(release.as_deref(), description.as_deref())
        .map_err(|e| sonde_llm::schema::config_err(format!("--{e}")))?;
    let ramp_override = prefill_ramp
        .as_deref()
        .map(|raw| sonde_llm::bench::parse_prefill_ramp(raw).map_err(sonde_llm::schema::config_err))
        .transpose()?;
    let base_dir = out_dir.as_deref().unwrap_or(Path::new("."));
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
    let screen_guard = if screen_first {
        if !screen_min_delta_pct.is_finite() {
            return Err(sonde_llm::schema::config_err("--screen-min-delta-pct must be finite"));
        }
        let baseline_path = baseline
            .as_ref()
            .ok_or_else(|| sonde_llm::schema::config_err("--screen-first requires --baseline <QUALIFY_JSON>"))?;
        let baseline_receipt = read_receipt(baseline_path)?;
        baseline_receipt
            .validate()
            .map_err(|e| sonde_llm::schema::config_err(format!("{}: {e}", baseline_path.display())))?;
        let screen_targets =
            sonde_llm::bench::resolve_screen_targets(&profile, Some(&baseline_receipt), screen_cells.as_deref())?;
        sonde_llm::bench::validate_screen_baseline(&baseline_receipt, &screen_targets, baseline_path)?;
        Some((baseline_path.clone(), baseline_receipt, screen_targets))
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
            baseline: screen_guard.as_ref().map(|(_, b, _)| b),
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
    for (i, (name, _)) in named.iter().enumerate() {
        if named[..i].iter().any(|(n, _)| n == name) {
            return Err(sonde_llm::schema::config_err(format!(
                "--kl-report {name} is given twice: name each report (NAME=PATH)"
            )));
        }
    }
    let mut kl_reports = Vec::with_capacity(named.len());
    for (name, p) in named {
        let c = sonde_llm::kl::io::read_comparison(&p).map_err(sonde_llm::schema::config_err)?;
        if let (Some(scored), Some(served)) = (&c.candidate_image_digest, &image_digest)
            && scored != served
        {
            return Err(sonde_llm::schema::config_err(format!(
                "{}: the KL report {name} scored image {scored}, not --image-digest {served}",
                p.display()
            )));
        }
        let mut summary = sonde_llm::kl::KlSummary::from(&c);
        if sonde_llm::session::is_raw(c.text_tier) {
            summary.corpus_sha256 = key_raw_attachment(&name, &p, &c.corpus_sha256)?;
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

    // Gate phase: preflight, discovery, live, replay, optional behaviour, and cliff (with optional deferred deep prefill).
    let mut findings = preflight_rows(
        &target.profile,
        &profile,
        manifest.launcher.as_deref(),
        checkpoint.as_deref().or(manifest.checkpoint_dir.as_deref()),
    )?;
    let model = target.model.clone().or(profile.model.clone());
    if findings.iter().any(|f| f.status == Status::Fail) {
        let report = GateReport::new("gate", findings, started.elapsed().as_secs_f64(), strict, model);
        write_json(&gate_out, &report)?;
        print!("{}", report.terminal());
        println!("qualify stopped after preflight: fix the FAIL rows before qualifying the server");
        emit_html(None, Some(&report), None, Some("preflight"));
        return Ok(report.exit_code());
    }

    let gate_budget = profile.live_budget_s
        + if replay { profile.replay_budget_s } else { 0.0 }
        + if behaviour { profile.behaviour.budget_s } else { 0.0 }
        + profile.cliff.budget_s;
    let total_budget = budget.unwrap_or(gate_budget + 7200.0);
    let deadline = Deadline::after(total_budget);
    let (ctx, discovery) = context(&target, Some(profile), deadline).await?;
    findings.push(discovery);
    let Some(ctx) = ctx else {
        let report = GateReport::new("gate", findings, started.elapsed().as_secs_f64(), strict, model);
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

    findings.extend(check::run_check(&ctx, replay, recorded.as_deref(), deadline).await);
    if has_gate_failure(&findings) {
        let report = GateReport::new("gate", findings, started.elapsed().as_secs_f64(), strict, Some(served_model));
        write_json(&gate_out, &report)?;
        print!("{}", report.terminal());
        println!("qualify stopped after live checks: fix the failing rows before running cliff or bench");
        emit_html(None, Some(&report), None, Some("live checks"));
        return Ok(report.exit_code());
    }
    if behaviour {
        findings.extend(check::run_behaviour(&ctx, deadline).await);
        if has_gate_failure(&findings) {
            let report = GateReport::new("gate", findings, started.elapsed().as_secs_f64(), strict, Some(served_model));
            write_json(&gate_out, &report)?;
            print!("{}", report.terminal());
            println!("qualify stopped after behaviour checks: fix the failing rows before running cliff or bench");
            emit_html(None, Some(&report), None, Some("behaviour checks"));
            return Ok(report.exit_code());
        }
    }

    let mut screen_pass_report: Option<sonde_llm::bench::ScreenFirstReport> = None;
    let screen_session = if let Some((ref baseline_path, ref baseline_receipt, ref screen_targets)) = screen_guard {
        let screen_opts = sonde_llm::bench::ScreenFirstOptions {
            baseline: baseline_receipt,
            baseline_path,
            targets: screen_targets,
            min_delta_pct: screen_min_delta_pct,
            hardware_notes: &hardware_note,
            no_telemetry,
            status_file: status_file.clone(),
        };
        match sonde_llm::bench::run_screen_first(&ctx, &screen_opts).await? {
            sonde_llm::bench::ScreenFirstOutcome::Abort(abort_report) => {
                let gate_report =
                    GateReport::new("gate", findings, started.elapsed().as_secs_f64(), strict, Some(served_model));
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

    let deferred_before = if defer_deep_prefill {
        let d = sonde_llm::cliff::run_cliff_deferred(&ctx, false, no_telemetry).await;
        findings.extend(d.findings);
        d.before
    } else {
        findings.extend(sonde_llm::cliff::run_cliff_opts(&ctx, false, no_telemetry).await);
        None
    };

    // Stop early if any non-deferred gate row already failed (or warned under --strict).
    if has_gate_failure(&findings) {
        let report = GateReport::new("gate", findings, started.elapsed().as_secs_f64(), strict, Some(served_model));
        write_json(&gate_out, &report)?;
        print!("{}", report.terminal());
        println!("qualify stopped after gate: fix the failing rows before running bench");
        emit_html(None, Some(&report), screen_pass_report.as_ref(), Some("gate"));
        return Ok(report.exit_code());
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
    };
    let run = sonde_llm::bench::run_bench_with_session(&ctx, &bench_opts, screen_session).await?;

    // Finalize deferred N16 gpu-health and host-memory rows using bench's deeper prefill VRAM watermark.
    let mut gate_report =
        GateReport::new("gate", findings, started.elapsed().as_secs_f64(), strict, Some(served_model.clone()));
    if let (Some(before), Some(sampler)) = (deferred_before, vram_sampler) {
        let (gpu_row, host_row) = sonde_llm::cliff::telemetry::finish_gpu_and_host(&ctx, &before, &sampler).await;
        gate_report.replace_finding(gpu_row);
        gate_report.replace_finding(host_row);
    }
    write_json(&gate_out, &gate_report)?;
    print!("{}", gate_report.terminal());

    let mut receipt = run.receipt;
    receipt.gates = vec![GateSummary::from(&gate_report)];
    for k in &kl_reports {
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
    receipt.kv_pool_tokens = kv_pool_tokens;
    receipt.validate().map_err(|e| anyhow::anyhow!("qualify produced an invalid receipt: {e}"))?;
    write_json(&receipt_out, &receipt)?;

    println!(
        "{:<16} {:>4} {:>4} {:>5} {:>10} {:>10} {:>9} {:>9} {:>9} {:>9}",
        "cell", "ok", "err", "early", "decode p50", "decode agg", "burst", "prefill", "ttft p50", "ttft p99"
    );
    let num = |x: Option<f64>| x.map_or_else(|| "—".to_string(), |v| format!("{v:.1}"));
    for c in &receipt.cells {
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
    println!("receipt: {}", receipt_out.display());
    emit_html(Some(&receipt), Some(&gate_report), screen_pass_report.as_ref(), None);
    let cell_errors = receipt.cells.iter().any(|c| c.errors > 0);
    Ok(if gate_report.exit_code() != 0 || bench_report.exit_code() != 0 || cell_errors { 1 } else { 0 })
}

#[derive(Args)]
struct PlanArgs {
    /// The profile the run will measure under: its bench.shapes, bench.verdict (boot floors) and request extras.
    #[arg(long)]
    profile: PathBuf,
    /// Private workload profile (`sonde-llm/workload/v1`): exact shape-ID weights, objective and margin.
    #[arg(long, value_name = "PATH")]
    workload: PathBuf,
    /// The base arm's label, as `measure --arm` will write it.
    #[arg(long)]
    base: String,
    /// The candidate arm's label.
    #[arg(long)]
    candidate: String,
    /// `improvement` or `rebase`: must be the workload profile's, which score reads.
    #[arg(long, value_parser = parse_objective)]
    objective: sonde_llm::bench::score::Objective,
    /// The rebase margin; when given, it must equal the workload profile's.
    #[arg(long, value_name = "S")]
    margin_s_per_request_hour: Option<f64>,
    /// `same-boot` (a runtime switch, no floor) or `one-boot-per-arm` (a floor bound to each shape).
    #[arg(long)]
    boot_layout: sonde_llm::bench::plan::Layout,
    /// The time the first look may take; its known part past this is `over_budget`.
    #[arg(long)]
    budget_minutes: f64,
    /// The run's `measure --seed`: it fixes the arm order of every block.
    #[arg(long)]
    seed: String,
    /// A cell's three independent axes: prompts fixed|fresh|frozen, cache warm|cold|append, statistic
    /// step_ms_ex_stalls|decode_tok_s|ttft_s_p50|prefill_tok_s. Repeatable, one per shape.
    #[arg(long = "cell", value_name = "SHAPE=PROMPTS,CACHE,STATISTIC", required = true)]
    cells: Vec<sonde_llm::bench::plan::CellRequest>,
    /// The class of fixed-prompt cells: identical or kernel (fresh prompts are numerics).
    #[arg(long)]
    fixed_class: Option<sonde_llm::bench::receipt::ChangeClass>,
    /// The base build's image (`sha256:...`), which a floor's binding must name; else the base evidence's.
    #[arg(long)]
    base_image_digest: Option<String>,
    /// A boot log or `boot-audit --json-out` of an arm: only its ready_s (a lower bound) is read. Repeatable.
    #[arg(long = "boot-audit", value_name = "ARM=FILE")]
    boot_audits: Vec<String>,
    /// A declared cost in seconds: boot.ARM, switch or restore. Repeatable; unnamed costs stay unknown.
    #[arg(long = "cost", value_name = "NAME=SECONDS")]
    costs: Vec<String>,
    /// Measure block receipts or legacy pairs, read-only: a file, or a directory's *.json (at least one). Repeatable.
    #[arg(long = "evidence", value_name = "DIR|FILE")]
    evidence: Vec<PathBuf>,
    /// The plausible effect on a shape, as ln(candidate / base) speed (positive: faster), for ranking. Repeatable.
    #[arg(long = "assume", value_name = "SHAPE=LOG_RATIO")]
    assume: Vec<String>,
    /// A shape kept in the plan whatever its weight or cost (`guard: true` in plan.json; not `verdict --guard`).
    /// Repeatable.
    #[arg(long = "keep", value_name = "SHAPE")]
    keep: Vec<String>,
    /// The plan's timestamp (RFC 3339); default now. The only clock the plan reads: give it for byte-identical output.
    #[arg(long, value_name = "RFC3339")]
    created_utc: Option<String>,
    /// Writes DIR/plan.json and DIR/plan.md.
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
}

fn parse_objective(s: &str) -> Result<sonde_llm::bench::score::Objective, String> {
    use sonde_llm::bench::score::Objective;
    match s {
        "improvement" => Ok(Objective::Improvement),
        "rebase" => Ok(Objective::Rebase),
        _ => Err(format!("{s:?} is neither improvement nor rebase")),
    }
}

/// `NAME=VALUE` pairs of a repeatable flag; the name ends at the first `=`, so a file path may hold one.
fn pairs<T: std::str::FromStr>(flag: &str, raw: &[String]) -> anyhow::Result<Vec<(String, T)>> {
    let bad = |r: &String| sonde_llm::schema::config_err(format!("--{flag} {r:?}: expected NAME=VALUE"));
    raw.iter()
        .map(|r| {
            let (k, v) = r.split_once('=').ok_or_else(|| bad(r))?;
            Ok((k.to_string(), v.parse().map_err(|_| bad(r))?))
        })
        .collect()
}

fn run_plan(a: PlanArgs) -> anyhow::Result<i32> {
    use sonde_llm::bench::plan;
    use sonde_llm::schema::config_err;
    let read = |p: &Path| std::fs::read(p).map_err(|e| config_err(format!("{}: {e}", p.display())));
    let profile_bytes = read(&a.profile)?;
    let profile = load_profile(&ProfileArgs { profile: Some(a.profile.clone()), ..Default::default() }, None)?
        .expect("a profile path was given");
    let (workload, workload_bytes, _) = sonde_llm::bench::score::Profile::read(&a.workload).map_err(config_err)?;
    let mut evidence = Vec::new();
    for path in &a.evidence {
        let mut files = vec![path.clone()];
        if path.is_dir() {
            files = std::fs::read_dir(path)?.filter_map(|e| e.ok().map(|e| e.path())).collect();
            files.retain(|f| f.is_file() && f.extension().is_some_and(|x| x == "json"));
            files.sort();
            if files.is_empty() {
                return Err(config_err(format!("--evidence {}: the directory holds no .json file", path.display())));
            }
        }
        for f in files {
            evidence.push((f.display().to_string(), read(&f)?));
        }
    }
    let mut boot_audits = Vec::new();
    for (arm, file) in pairs::<PathBuf>("boot-audit", &a.boot_audits)? {
        boot_audits.push((arm, read(&file)?));
    }
    let created_utc = match a.created_utc {
        Some(t) => chrono::DateTime::parse_from_rfc3339(&t)
            .map_err(|e| config_err(format!("--created-utc {t:?}: {e}")))?
            .with_timezone(&chrono::Utc),
        None => chrono::Utc::now(),
    };
    let inputs = plan::PlanInputs {
        profile,
        profile_bytes,
        workload,
        workload_bytes,
        base: a.base,
        candidate: a.candidate,
        objective: a.objective,
        margin_s_per_request_hour: a.margin_s_per_request_hour,
        layout: a.boot_layout,
        budget_minutes: a.budget_minutes,
        seed: a.seed,
        cells: a.cells,
        fixed_class: a.fixed_class,
        base_image_digest: a.base_image_digest,
        boot_audits,
        costs: pairs("cost", &a.costs)?,
        evidence,
        assume: pairs("assume", &a.assume)?,
        keep: a.keep,
        created_utc: created_utc.to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
    };
    let (json, readiness) = plan::plan(&inputs).map_err(config_err)?;
    let markdown = plan::to_markdown(&json);
    write_json(&a.out.join("plan.json"), &json)?;
    std::fs::write(a.out.join("plan.md"), &markdown)?;
    print!("{markdown}");
    println!("plan: {}", a.out.join("plan.json").display());
    Ok(readiness.exit_code())
}

struct ScoreArgs {
    blocks: Vec<PathBuf>,
    run_dir: Option<PathBuf>,
    base: String,
    candidate: Option<String>,
    workload: PathBuf,
    allow_request_diff: bool,
    waive_gpu_state: bool,
    assume: Option<sonde_llm::bench::verdict::BootAssumption>,
    guard: bool,
    kl_report: Option<PathBuf>,
    qualify_base: Option<PathBuf>,
    qualify_candidate: Option<PathBuf>,
    json_out: Option<PathBuf>,
    markdown_out: Option<PathBuf>,
    out: Option<PathBuf>,
    force: bool,
}

#[derive(Args)]
struct NumericsArgs {
    /// Server base URL including /v1 (e.g. http://127.0.0.1:8001/v1); defaults to $SONDE_BASE_URL when capturing live.
    #[arg(long)]
    base_url: Option<String>,
    /// Model ID; default: first model listed by /v1/models.
    #[arg(long)]
    model: Option<String>,
    /// Name of an environment variable holding the API key.
    #[arg(long)]
    api_key_env: Option<String>,
    /// Label stored in the capture record (e.g. D1, D2, S).
    #[arg(long, default_value = "run")]
    label: String,
    /// Number of deterministic decode streams.
    #[arg(long, default_value_t = sonde_llm::numerics::DEFAULT_STREAMS)]
    streams: usize,
    /// Concurrent streams decoded per batch after priming.
    #[arg(long, default_value_t = sonde_llm::numerics::DEFAULT_BATCH_SIZE)]
    batch_size: usize,
    /// Concurrent streams primed in flight.
    #[arg(long, default_value_t = sonde_llm::numerics::DEFAULT_PRIME_CONCURRENCY)]
    prime_concurrency: usize,
    /// Target prompt context depth in tokens per stream.
    #[arg(long, default_value_t = sonde_llm::numerics::DEFAULT_DEPTH_TOKENS)]
    depth_tokens: usize,
    /// Generated tokens per stream (greedy, temperature=0, ignore_eos=true).
    #[arg(long, default_value_t = sonde_llm::numerics::DEFAULT_GEN_TOKENS)]
    gen_tokens: usize,
    /// Number of top logprobs requested at each generated position.
    #[arg(long, default_value_t = sonde_llm::numerics::DEFAULT_TOP_LOGPROBS)]
    top_logprobs: u32,
    /// Deterministic prompt/salt seed.
    #[arg(long, default_value = sonde_llm::numerics::DEFAULT_SEED)]
    seed: String,
    /// Wall-clock budget in seconds for live capture.
    #[arg(long, value_name = "S", default_value_t = 3600.0)]
    budget: f64,
    /// Save the captured compact JSON reference record here.
    #[arg(long, value_name = "FILE")]
    save_ref: Option<PathBuf>,
    /// Baseline reference JSON file(s) to compare against (repeatable: --ref A1.json --ref A2.json).
    #[arg(long = "ref", value_name = "FILE")]
    refs: Vec<PathBuf>,
    /// Compare an already-captured candidate JSON file offline instead of capturing live from --base-url.
    #[arg(long, value_name = "FILE")]
    cand: Option<PathBuf>,
    /// Override max allowed mean KL (nats).
    #[arg(long)]
    max_mean_kl: Option<f64>,
    /// Override min allowed top-1 agreement (%).
    #[arg(long)]
    min_top1_pct: Option<f64>,
    /// Override min allowed median first-fork token position.
    #[arg(long)]
    min_median_fork: Option<f64>,
    /// Write the structured comparison & verdict report (`sonde-llm/numerics-verdict/v1`) as JSON.
    #[arg(long, value_name = "FILE")]
    json_out: Option<PathBuf>,
}

async fn run_numerics(a: NumericsArgs) -> anyhow::Result<i32> {
    if a.save_ref.is_none() && a.refs.is_empty() {
        return Err(sonde_llm::schema::config_err(
            "numerics requires --save-ref <FILE> and/or at least one --ref <FILE>",
        ));
    }
    if a.cand.is_some() && a.save_ref.is_some() {
        return Err(sonde_llm::schema::config_err("--cand (offline compare) cannot be combined with --save-ref"));
    }
    let record = if let Some(cand_path) = &a.cand {
        sonde_llm::numerics::read_record(cand_path).map_err(sonde_llm::schema::config_err)?
    } else {
        let base_url =
            a.base_url.or_else(|| std::env::var("SONDE_BASE_URL").ok().filter(|s| !s.trim().is_empty())).ok_or_else(
                || sonde_llm::schema::config_err("--base-url (or $SONDE_BASE_URL) is required when capturing live"),
            )?;
        let opts = sonde_llm::numerics::CaptureOpts {
            base_url,
            model: a.model,
            api_key_env: a.api_key_env,
            label: a.label,
            streams: a.streams,
            batch_size: a.batch_size,
            prime_concurrency: a.prime_concurrency,
            depth_tokens: a.depth_tokens,
            gen_tokens: a.gen_tokens,
            top_logprobs: a.top_logprobs,
            seed: a.seed,
            budget_s: a.budget,
        };
        let rec = sonde_llm::numerics::capture(&opts).await.map_err(|e| anyhow::anyhow!("{e}"))?;
        if let Some(save_path) = &a.save_ref {
            if let Some(dir) = save_path.parent().filter(|d| !d.as_os_str().is_empty()) {
                std::fs::create_dir_all(dir)?;
            }
            let compact = serde_json::to_string(&rec)?;
            std::fs::write(save_path, format!("{compact}\n"))?;
            println!(
                "NUMERICS_SAVED {}: {} x {} positions -> {}",
                rec.label,
                rec.streams.len(),
                rec.max_tokens,
                save_path.display()
            );
        }
        rec
    };

    if a.refs.is_empty() {
        return Ok(0);
    }

    let mut refs = Vec::with_capacity(a.refs.len());
    for p in &a.refs {
        refs.push(sonde_llm::numerics::read_record(p).map_err(sonde_llm::schema::config_err)?);
    }
    let overrides = sonde_llm::numerics::BoundsOverride {
        max_mean_kl: a.max_mean_kl,
        min_top1_pct: a.min_top1_pct,
        min_median_fork: a.min_median_fork,
    };
    let report = sonde_llm::numerics::evaluate(&refs, &record, &overrides).map_err(sonde_llm::schema::config_err)?;
    print!("{}", report.format_summary());
    if let Some(out) = &a.json_out {
        write_json(out, &report)?;
    }
    Ok(match report.verdict {
        sonde_llm::numerics::Verdict::WithinFloor => 0,
        sonde_llm::numerics::Verdict::Shift => 1,
    })
}

#[derive(Subcommand)]
enum ProfileCmd {
    /// Reduce one or more Kineto / Chrome-trace JSON (or `.json.gz`) files into GPU kernel bucket and top-kernel tables.
    ///
    /// `--preset` selects `default`, `moe-sm80`, `moe-sm120`, or `dense-cuda`. `--buckets` reads a custom JSON array.
    /// Without either, the legacy generic rules are used. `--json-out` includes per-bucket `us`, `pct`, `count`, and
    /// `top_kernels` (the three longest kernels in that bucket).
    Reduce {
        /// Chrome-trace `.json` or `.json.gz` files to aggregate.
        #[arg(required = true)]
        traces: Vec<PathBuf>,
        /// Built-in architecture map: `default`, `moe-sm80`, `moe-sm120`, or `dense-cuda`.
        #[arg(
            long,
            value_name = "NAME",
            conflicts_with_all = ["rules", "buckets"],
            value_parser = ["default", "moe-sm80", "moe-sm120", "dense-cuda"]
        )]
        preset: Option<String>,
        /// Custom buckets JSON: `[{"bucket": name, "patterns": [regex, ...]}]` in priority order (first match wins).
        #[arg(long, value_name = "FILE", conflicts_with_all = ["rules", "preset"])]
        buckets: Option<PathBuf>,
        /// Legacy regex rules JSON (`[{"bucket": "...", "pattern": "..."}]` or `{"rules": [...]}`).
        #[arg(long, value_name = "FILE")]
        rules: Option<PathBuf>,
        /// Override step count for ms/step normalization (default: auto-detected from ProfilerStep events).
        #[arg(long)]
        steps: Option<u64>,
        /// Also write the structured profile summary (`sonde-llm/profile-reduce/v1`) as JSON.
        #[arg(long, value_name = "FILE")]
        json_out: Option<PathBuf>,
    },
}

fn run_profile(cmd: ProfileCmd) -> anyhow::Result<i32> {
    match cmd {
        ProfileCmd::Reduce { traces, preset, buckets, rules, steps, json_out } => {
            let specs = if let Some(path) = buckets {
                sonde_llm::profile::read_buckets(&path).map_err(sonde_llm::schema::config_err)?
            } else if let Some(name) = preset {
                sonde_llm::profile::preset_rules(&name).map_err(sonde_llm::schema::config_err)?
            } else if let Some(path) = rules {
                sonde_llm::profile::read_rules(&path).map_err(sonde_llm::schema::config_err)?
            } else {
                sonde_llm::profile::default_rules()
            };
            let report =
                sonde_llm::profile::reduce_files(&traces, &specs, steps).map_err(sonde_llm::schema::config_err)?;
            print!("{}", report.markdown());
            if let Some(out) = json_out {
                write_json(&out, &report)?;
            }
            Ok(0)
        }
    }
}

struct MeasureArgs {
    seed: String,
    block: Option<u32>,
    arm: Option<String>,
    inboot_pairs: Option<usize>,
    base_arm: String,
    candidate_arm: String,
    toggle_file: Option<PathBuf>,
    toggle_cmd: Option<String>,
    off_val: String,
    on_val: String,
    reuse_prefix: bool,
    no_reuse_prefix: bool,
    toggle_matrix: Option<String>,
    toggle_arm: Vec<String>,
    toggle_base: Option<String>,
    min_overlap_s: f64,
    status_file: Option<PathBuf>,
    telemetry: bool,
    metrics_url: Option<String>,
    profile_hook: Option<String>,
    pre_shape_cmd: Option<String>,
    post_shape_cmd: Option<String>,
    profile_trace_dir: Option<PathBuf>,
    profile_reduce_preset: String,
    profile_reduce_out: Option<PathBuf>,
    class: sonde_llm::bench::receipt::ChangeClass,
    boot_id: Option<String>,
    recipe_name: Option<String>,
    image: Option<String>,
    image_digest: Option<String>,
    hardware_note: Vec<String>,
    receipt_out: Option<PathBuf>,
    run_dir: Option<PathBuf>,
    run: Option<String>,
    force: bool,
    raw_out: Option<PathBuf>,
    budget: Option<f64>,
}

async fn run_measure(target: Target, a: MeasureArgs) -> anyhow::Result<i32> {
    let started = Instant::now();
    if let Some(d) = a.image_digest.as_deref().filter(|d| !sonde_llm::release::is_digest(d)) {
        return Err(sonde_llm::schema::config_err(format!("--image-digest {d} is not sha256:<64 hex>")));
    }
    if a.profile_trace_dir.is_some() {
        sonde_llm::profile::preset_rules(&a.profile_reduce_preset).map_err(sonde_llm::schema::config_err)?;
    }
    let profile = load_profile(&target.profile, target.model.as_deref())?
        .ok_or_else(|| sonde_llm::schema::config_err("measure reads its shapes from a profile: pass --profile"))?;
    // Said before any load: such a shape cannot pass a one-boot-per-arm comparison whatever the blocks show.
    for n in profile.bench.verdict.never_flat() {
        eprintln!("note: {n}");
    }
    if let Some(pairs) = a.inboot_pairs {
        let run_dir =
            a.run_dir.clone().ok_or_else(|| sonde_llm::schema::config_err("--inboot-pairs requires --run-dir"))?;
        let toggle = match (a.toggle_file, a.toggle_cmd) {
            (Some(path), _) => {
                sonde_llm::bench::measure::InbootToggle::File { path, off_val: a.off_val, on_val: a.on_val }
            }
            (_, Some(cmd)) => {
                sonde_llm::bench::measure::InbootToggle::Cmd { cmd, off_val: a.off_val, on_val: a.on_val }
            }
            (None, None) => sonde_llm::bench::measure::InbootToggle::None,
        };
        let mut specs = Vec::new();
        if let Some(m) = a.toggle_matrix.clone() {
            specs.push(m);
        }
        specs.extend(a.toggle_arm.iter().cloned());
        let matrix = sonde_llm::bench::measure::parse_toggle_arms(&specs).map_err(sonde_llm::schema::config_err)?;
        if matrix.iter().any(|(n, _)| n == &a.base_arm) {
            return Err(sonde_llm::schema::config_err(
                "--toggle-arm names the base arm; set its value with --toggle-base",
            ));
        }
        // `--reuse-prefix` is the default whenever `--inboot-pairs` is set; `--no-reuse-prefix` opts out.
        let reuse_prefix = a.reuse_prefix || !a.no_reuse_prefix;
        let pre_opts = sonde_llm::bench::measure::InbootOptions {
            seed: a.seed.clone(),
            start_block: a.block.unwrap_or(0),
            pairs,
            base_arm: a.base_arm.clone(),
            candidate_arm: a.candidate_arm.clone(),
            class: a.class,
            recipe: Recipe::default(),
            hardware_notes: a.hardware_note.clone(),
            boot_id: a.boot_id.clone(),
            run_dir: run_dir.clone(),
            run: a.run.clone(),
            force: a.force,
            toggle: toggle.clone(),
            telemetry: a.telemetry,
            metrics_url: a.metrics_url.clone(),
            profile_hook: a.profile_hook.clone(),
            pre_shape_cmd: a.pre_shape_cmd.clone(),
            post_shape_cmd: a.post_shape_cmd.clone(),
            reuse_prefix,
            matrix,
            toggle_base: a.toggle_base.clone(),
            min_overlap_s: a.min_overlap_s,
            status_file: a.status_file.clone(),
            status_phase: "inboot".into(),
        };
        sonde_llm::bench::measure::precheck_inboot(&profile, &pre_opts)?;
        let default_budget = (pairs as f64) * 2.0 * 900.0;
        let (ctx, discovery) =
            context(&target, Some(profile), Deadline::after(a.budget.unwrap_or(default_budget))).await?;
        let Some(ctx) = ctx else {
            let report = GateReport::new("measure", vec![discovery], started.elapsed().as_secs_f64(), false, None);
            print!("{}", report.terminal());
            return Ok(1);
        };
        let opts = sonde_llm::bench::measure::InbootOptions {
            recipe: Recipe {
                name: a.recipe_name.unwrap_or_else(|| ctx.client.model.clone()),
                image: a.image,
                image_digest: a.image_digest,
                variant: ctx.profile.variant.clone(),
                ..Default::default()
            },
            ..pre_opts
        };
        let runs = sonde_llm::bench::measure::run_inboot(&ctx, &opts).await?;
        let mut ok = true;
        for (path, run) in &runs {
            let block = run.block();
            println!("=== {} block {} ===", block.arm, block.block);
            print!("{}", sonde_llm::bench::measure::terminal(block));
            for n in &run.receipt.notes {
                println!("note: {n}");
            }
            println!("receipt: {}", path.display());
            if !block.shapes.iter().all(|s| s.summary.is_some() && s.void.is_none()) {
                ok = false;
            }
        }
        maybe_reduce_profile_traces(
            a.profile_trace_dir.as_deref(),
            &a.profile_reduce_preset,
            a.profile_reduce_out.as_deref(),
        )?;
        return Ok(if ok { 0 } else { 1 });
    }
    let block_idx = a.block.ok_or_else(|| sonde_llm::schema::config_err("measure needs --block"))?;
    let arm = a.arm.ok_or_else(|| sonde_llm::schema::config_err("measure needs --arm"))?;
    // A run directory is checked against the blocks already in it before discovery: a refusal costs no GPU time.
    let pre = sonde_llm::bench::measure::MeasureOptions {
        seed: a.seed.clone(),
        block: block_idx,
        arm: arm.clone(),
        class: a.class,
        run_dir: a.run_dir.clone(),
        run: a.run.clone(),
        force: a.force,
        ..Default::default()
    };
    sonde_llm::bench::measure::precheck(&profile, &pre)?;
    let (ctx, discovery) = context(&target, Some(profile), Deadline::after(a.budget.unwrap_or(900.0))).await?;
    let Some(ctx) = ctx else {
        let report = GateReport::new("measure", vec![discovery], started.elapsed().as_secs_f64(), false, None);
        print!("{}", report.terminal());
        return Ok(1);
    };
    let opts = sonde_llm::bench::measure::MeasureOptions {
        seed: a.seed,
        block: block_idx,
        arm,
        class: a.class,
        recipe: Recipe {
            name: a.recipe_name.unwrap_or_else(|| ctx.client.model.clone()),
            image: a.image,
            image_digest: a.image_digest,
            variant: ctx.profile.variant.clone(),
            ..Default::default()
        },
        hardware_notes: a.hardware_note,
        boot_id: a.boot_id,
        run_dir: a.run_dir,
        run: a.run,
        force: a.force,
        failures: None,
        inboot: false,
        telemetry: a.telemetry,
        metrics_url: a.metrics_url,
        profile_hook: a.profile_hook,
        pre_shape_cmd: a.pre_shape_cmd,
        post_shape_cmd: a.post_shape_cmd,
        prefix_block: None,
        min_overlap_s: a.min_overlap_s,
        status_file: a.status_file,
    };
    let run = sonde_llm::bench::measure::run(&ctx, &opts).await?;
    run.receipt.validate().map_err(|e| anyhow::anyhow!("measure produced an invalid receipt: {e}"))?;
    let block_ref = run.block();
    let out = match &opts.run_dir {
        Some(dir) => sonde_llm::bench::measure::block_path(dir, &block_ref.arm, block_ref.block),
        None => {
            a.receipt_out.ok_or_else(|| sonde_llm::schema::config_err("measure needs --receipt-out or --run-dir"))?
        }
    };
    write_json(&out, &run.receipt)?;
    if let Some(path) = &a.raw_out {
        let mut text = String::new();
        for row in &run.raw {
            text.push_str(&serde_json::to_string(row)?);
            text.push('\n');
        }
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, text)?;
    }
    let block = run.block();
    print!("{}", sonde_llm::bench::measure::terminal(block));
    for n in &run.receipt.notes {
        println!("note: {n}");
    }
    println!("receipt: {}", out.display());
    maybe_reduce_profile_traces(
        a.profile_trace_dir.as_deref(),
        &a.profile_reduce_preset,
        a.profile_reduce_out.as_deref(),
    )?;
    // A block with a shape left unmeasured, or void after its retry, cannot be paired shape by shape: incomplete,
    // never a pass.
    Ok(if block.shapes.iter().all(|s| s.summary.is_some() && s.void.is_none()) { 0 } else { 1 })
}

fn maybe_reduce_profile_traces(trace_dir: Option<&Path>, preset: &str, out_path: Option<&Path>) -> anyhow::Result<()> {
    let Some(dir) = trace_dir else {
        return Ok(());
    };
    match sonde_llm::profile::reduce_dir(dir, preset, out_path).map_err(sonde_llm::schema::config_err)? {
        Some(report) => {
            print!("{}", report.markdown());
            if let Some(out) = out_path {
                write_json(out, &report)?;
            }
        }
        None => {
            eprintln!("note: no .json or .json.gz trace files found in {}", dir.display());
        }
    }
    Ok(())
}

#[derive(Args)]
struct ScreenArgs {
    #[command(flatten)]
    target: Target,
    /// Private workload profile (`sonde-llm/workload/v1`): exact shape IDs to baseline request-seconds per hour.
    #[arg(long, alias = "workload", value_name = "PATH")]
    workload_profile: PathBuf,
    /// Run only the top N highest-weight shapes from the workload profile.
    #[arg(long, default_value_t = sonde_llm::bench::screen::DEFAULT_TOP_CELLS)]
    top_cells: usize,
    /// Prompt seed for deterministic paired prompts.
    #[arg(long, default_value = "screen")]
    seed: String,
    /// Change class for the screen blocks (`identical`, `numerics`, or `kernel`).
    #[arg(long, default_value = "identical")]
    class: sonde_llm::bench::receipt::ChangeClass,
    /// Interleaved in-boot pairs to measure (at least 2).
    #[arg(long, default_value_t = 2)]
    inboot_pairs: usize,
    /// Base (OFF) arm label.
    #[arg(long, default_value = "base")]
    base_arm: String,
    /// Candidate (ON) arm label.
    #[arg(long, default_value = "candidate")]
    candidate_arm: String,
    /// Write --off-val / --on-val to this file before each arm's block.
    #[arg(long, conflicts_with = "toggle_cmd")]
    toggle_file: Option<PathBuf>,
    /// Run `sh -c CMD` (with SONDE_ARM, SONDE_VAL, SONDE_BLOCK) before each arm's block.
    #[arg(long, conflicts_with = "toggle_file")]
    toggle_cmd: Option<String>,
    /// Value written or passed in SONDE_VAL for the base (OFF) arm.
    #[arg(long, default_value = "0")]
    off_val: String,
    /// Value written or passed in SONDE_VAL for the candidate (ON) arm.
    #[arg(long, default_value = "1")]
    on_val: String,
    /// Reuse one prompt prefix across the screen's in-boot pairs (the default).
    #[arg(long, action = clap::ArgAction::SetTrue, conflicts_with = "no_reuse_prefix")]
    reuse_prefix: bool,
    /// Give each screen pair its own prompt prefix.
    #[arg(long, action = clap::ArgAction::SetTrue)]
    no_reuse_prefix: bool,
    /// Warn when a concurrent shape's steady decode overlap is shorter than this many seconds (`0` disables).
    #[arg(long, default_value_t = 5.0)]
    min_overlap_s: f64,
    /// Atomically rewrite this JSON file after each screen pair.
    #[arg(long, value_name = "PATH")]
    status_file: Option<PathBuf>,
    /// Scrape Prometheus /metrics before and after each block.
    #[arg(long)]
    telemetry: bool,
    /// Explicit Prometheus /metrics URL (implies --telemetry).
    #[arg(long)]
    metrics_url: Option<String>,
    /// Optional white-box profile hook invoked before/after each measured shape.
    #[arg(long, value_name = "CMD")]
    profile_hook: Option<String>,
    /// Override the deciding metric (`step-ms`, `engine-step-ms`, `decode-tok-s`, or `ttft`).
    #[arg(long, value_enum)]
    metric: Option<sonde_llm::bench::verdict::MetricOverride>,
    /// Explicit shared boot ID; default process_start_time_seconds or a synthetic in-boot ID.
    #[arg(long)]
    boot_id: Option<String>,
    /// Keep block receipts in this directory (default: temporary directory).
    #[arg(long, value_name = "DIR")]
    run_dir: Option<PathBuf>,
    /// Overwrite existing block files in --run-dir.
    #[arg(long, requires = "run_dir")]
    force: bool,
    /// Fast teacher-forced KL canary: score up to N positions against --kl-ref (e.g. 64).
    #[arg(long, value_name = "POSITIONS", requires = "kl_ref")]
    kl_canary: Option<usize>,
    /// Reference KL record (`sonde-llm/kl/v1`) for --kl-canary.
    #[arg(long, value_name = "PATH")]
    kl_ref: Option<PathBuf>,
    /// Mean KL tolerance in nats for --kl-canary.
    #[arg(long, default_value_t = sonde_llm::bench::screen::DEFAULT_CANARY_MAX_KL)]
    max_kl: f64,
    /// Optional per-position max KL tolerance in nats for --kl-canary.
    #[arg(long)]
    max_pos_kl: Option<f64>,
    /// Write the structured screen report (`sonde-llm/screen/v1`) as JSON.
    #[arg(long)]
    json_out: Option<PathBuf>,
    /// Hard wall-clock seconds; default 30 min.
    #[arg(long)]
    budget: Option<f64>,
}

async fn run_screen(a: ScreenArgs) -> anyhow::Result<i32> {
    let started = Instant::now();
    let profile = load_profile(&a.target.profile, a.target.model.as_deref())?
        .ok_or_else(|| sonde_llm::schema::config_err("screen reads its shapes from a profile: pass --profile"))?;
    let toggle = match (a.toggle_file, a.toggle_cmd) {
        (Some(path), _) => sonde_llm::bench::measure::InbootToggle::File { path, off_val: a.off_val, on_val: a.on_val },
        (_, Some(cmd)) => sonde_llm::bench::measure::InbootToggle::Cmd { cmd, off_val: a.off_val, on_val: a.on_val },
        (None, None) => sonde_llm::bench::measure::InbootToggle::None,
    };
    let (ctx, discovery) = context(&a.target, Some(profile), Deadline::after(a.budget.unwrap_or(1800.0))).await?;
    let Some(ctx) = ctx else {
        let report = GateReport::new("screen", vec![discovery], started.elapsed().as_secs_f64(), false, None);
        print!("{}", report.terminal());
        return Ok(1);
    };
    let opts = sonde_llm::bench::screen::ScreenOptions {
        workload_path: a.workload_profile,
        top_cells: a.top_cells,
        seed: a.seed,
        class: a.class,
        inboot_pairs: a.inboot_pairs,
        base_arm: a.base_arm,
        candidate_arm: a.candidate_arm,
        toggle,
        telemetry: a.telemetry,
        metrics_url: a.metrics_url,
        profile_hook: a.profile_hook,
        metric: a.metric,
        boot_id: a.boot_id,
        run_dir: a.run_dir,
        force: a.force,
        min_overlap_s: a.min_overlap_s,
        reuse_prefix: a.reuse_prefix || !a.no_reuse_prefix,
        status_file: a.status_file,
        kl_canary: a.kl_canary,
        kl_ref: a.kl_ref,
        max_kl: a.max_kl,
        max_pos_kl: a.max_pos_kl,
        recipe: Recipe { name: ctx.client.model.clone(), variant: ctx.profile.variant.clone(), ..Default::default() },
        hardware_notes: Vec::new(),
    };
    let report = sonde_llm::bench::screen::run(&ctx, &opts).await?;
    print!("{}", report.terminal());
    if let Some(path) = &a.json_out {
        write_json(path, &report)?;
    }
    Ok(report.decision.exit_code())
}

fn run_verdict(
    paths: Vec<PathBuf>,
    run_dir: Option<PathBuf>,
    seed: Option<String>,
    mut opts: sonde_llm::bench::verdict::Options,
    kl_report: Option<PathBuf>,
    markdown_out: Option<PathBuf>,
    json_out: Option<PathBuf>,
) -> anyhow::Result<i32> {
    use sonde_llm::bench::verdict;
    if let Some(seed) = seed {
        let next = verdict::first_pair(&seed, &opts.base, opts.candidate.as_deref().unwrap_or("candidate"));
        println!(
            "verdict: no blocks yet, seed {seed}
next: block 0: measure {}",
            next.arms.join(", then ")
        );
        if let Some(path) = json_out {
            write_json(&path, &json!({"outcome": "more", "seed": seed, "pairs": 0, "next": next}))?;
        }
        return Ok(verdict::Outcome::More.exit_code());
    }
    if let Some(path) = kl_report {
        let comparison = sonde_llm::kl::io::read_comparison(&path).map_err(sonde_llm::schema::config_err)?;
        opts.fidelity = Some(verdict::FidelityEvidence { path: path.display().to_string(), comparison });
    }
    let paths = match run_dir {
        Some(dir) => {
            let candidate = opts.candidate.clone().unwrap_or_else(|| "candidate".into());
            verdict::run_dir_blocks(&dir, &[opts.base.as_str(), candidate.as_str()])
                .map_err(sonde_llm::schema::config_err)?
        }
        None => paths,
    };
    let mut inputs = Vec::new();
    for path in &paths {
        let r = read_receipt(path)?;
        let name = path.display().to_string();
        let mut block = r.measure.ok_or_else(|| {
            sonde_llm::schema::config_err(format!("{name}: a {} receipt, not a measure block", r.mode))
        })?;
        verdict::read_legacy_misses(&mut block, &r.notes);
        let tool_build = r.tool_build;
        inputs.push(verdict::Input { name, block, gpus: r.hardware.gpus, notes: r.notes, tool_build });
    }
    let v = verdict::verdict(&inputs, &opts).map_err(sonde_llm::schema::config_err)?;
    print!("{}", verdict::terminal(&v));
    if let Some(path) = markdown_out {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, verdict::to_markdown(&v))?;
    }
    if let Some(path) = json_out {
        write_json(&path, &v)?;
    }
    Ok(v.outcome.exit_code())
}

fn run_score(a: ScoreArgs) -> anyhow::Result<i32> {
    use sonde_llm::bench::score;
    use sonde_llm::bench::verdict::{self, FidelityEvidence, Input, Options};
    use sonde_llm::schema::config_err;

    let (profile, profile_bytes, profile_sha256) = score::Profile::read(&a.workload).map_err(config_err)?;
    let mut opts = Options {
        base: a.base.clone(),
        candidate: a.candidate.clone(),
        allow_request_diff: a.allow_request_diff,
        waive_gpu_state: a.waive_gpu_state,
        assume: a.assume,
        guard: a.guard,
        fidelity: None,
        ..Default::default()
    };
    if let Some(path) = &a.kl_report {
        let comparison = sonde_llm::kl::io::read_comparison(path).map_err(config_err)?;
        opts.fidelity = Some(FidelityEvidence { path: path.display().to_string(), comparison });
    }
    let mode = if a.qualify_base.is_some() {
        "qualify"
    } else if a.run_dir.is_some() {
        "run-dir"
    } else {
        "blocks"
    };
    let base_label = opts.base.clone();
    let candidate_label = opts.candidate.clone().unwrap_or_else(|| "candidate".into());
    let qualify = a.qualify_base.is_some();
    let paths: Vec<PathBuf> = if let (Some(base), Some(candidate)) = (&a.qualify_base, &a.qualify_candidate) {
        vec![base.clone(), candidate.clone()]
    } else if let Some(dir) = &a.run_dir {
        verdict::run_dir_blocks(dir, &[base_label.as_str(), candidate_label.as_str()]).map_err(config_err)?
    } else {
        a.blocks.clone()
    };
    if paths.is_empty() {
        return Err(config_err("score needs block receipts: name files or pass --run-dir"));
    }

    // Read each receipt once, keeping its exact bytes for the audit hash.
    let mut receipts = Vec::new();
    for path in &paths {
        let bytes = std::fs::read(path).map_err(|e| config_err(format!("{}: {e}", path.display())))?;
        receipts.push((path.clone(), bytes, read_receipt(path)?));
    }
    let mut meta = score::Meta {
        mode: mode.into(),
        files: Vec::new(),
        profile_source: a.workload.display().to_string(),
        profile_sha256: profile_sha256.clone(),
    };
    for (path, bytes, receipt) in &receipts {
        meta.files.push(score::BlockFile {
            path: path.display().to_string(),
            sha256: score::sha256_bytes(bytes),
            workload_sha256: receipt.workload.as_ref().map(|w| w.sha256.clone()),
            prompt_set_sha256: receipt.prompt_set.as_ref().map(|p| p.sha256.clone()),
        });
    }
    let created_utc = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let any_measure = receipts.iter().any(|(_, _, r)| r.measure.is_some());
    let mut out = if receipts.iter().any(|(_, _, r)| r.measure.is_none()) {
        if qualify && any_measure {
            return Err(config_err(
                "--qualify-base/--qualify-candidate read non-measure receipts; pass measure blocks positionally or \
                 with --run-dir",
            ));
        }
        let files: Vec<score::ReceiptFile> = receipts
            .iter()
            .enumerate()
            .map(|(i, (path, bytes, receipt))| score::ReceiptFile {
                path: path.display().to_string(),
                sha256: score::sha256_bytes(bytes),
                arm: if qualify {
                    Some(if i == 0 { base_label.clone() } else { candidate_label.clone() })
                } else {
                    receipt.measure.as_ref().map(|b| b.arm.clone())
                },
                receipt: receipt.clone(),
            })
            .collect();
        score::not_decidable(&files, &base_label, &candidate_label, &profile, &meta, &created_utc)
    } else {
        let mut inputs = Vec::new();
        for (path, _, receipt) in receipts {
            let mut block = receipt.measure.clone().expect("checked above");
            verdict::read_legacy_misses(&mut block, &receipt.notes);
            inputs.push(Input {
                name: path.display().to_string(),
                block,
                gpus: receipt.hardware.gpus,
                notes: receipt.notes,
                tool_build: receipt.tool_build,
            });
        }
        score::score(&inputs, &opts, &profile, &meta, &created_utc).map_err(config_err)?
    };

    if let Some(dir) = &a.out {
        std::fs::create_dir_all(dir)?;
        let score_path = dir.join("workload-score.json");
        if score_path.is_file() {
            let previous = match existing_profile_sha(&score_path) {
                Ok(Some(sha)) => Some(sha),
                Ok(None) => {
                    if !a.force {
                        return Err(config_err(format!(
                            "{}: an existing file is not a workload score receipt; pass --force to overwrite",
                            score_path.display()
                        )));
                    }
                    None
                }
                Err(e) if a.force => {
                    eprintln!("warning: overwriting {e:#}");
                    None
                }
                Err(e) => return Err(e),
            };
            if let Some(previous) = previous
                && previous != profile_sha256
            {
                if !a.force {
                    return Err(config_err(format!(
                        "{}: an existing score receipt freezes profile {}; this profile is {}: pass --force to \
                         overwrite and record reweighted_from",
                        score_path.display(),
                        previous,
                        profile_sha256
                    )));
                }
                out.reweighted_from = Some(previous);
            }
        }
        let copied = dir.join("workload-profile.json");
        std::fs::write(&copied, &profile_bytes)?;
        out.profile.bytes_file = copied.display().to_string();
        write_json(&score_path, &out)?;
        std::fs::write(dir.join("workload-score.md"), score::to_markdown(&out))?;
    }
    if let Some(path) = a.json_out {
        write_json(&path, &out)?;
    }
    if let Some(path) = a.markdown_out {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, score::to_markdown(&out))?;
    }
    print!("{}", score::terminal(&out));
    Ok(out.decision.exit_code())
}

fn existing_profile_sha(path: &Path) -> anyhow::Result<Option<String>> {
    let v: serde_json::Value = read_json(path).map_err(|e| {
        sonde_llm::schema::config_err(format!("{}: not a workload score receipt ({e:#})", path.display()))
    })?;
    Ok(v.get("profile").and_then(|p| p.get("sha256")).and_then(|s| s.as_str()).map(str::to_string))
}

async fn run_identity(cmd: IdentityCmd) -> anyhow::Result<i32> {
    use sonde_llm::identity::{Record, compare};
    match cmd {
        IdentityCmd::Record { target, out, max_tokens, label, budget } => {
            if max_tokens == 0 {
                return Err(sonde_llm::schema::config_err("--max-tokens must be at least 1"));
            }
            let started = Instant::now();
            let profile = load_profile(&target.profile, target.model.as_deref())?;
            let (ctx, discovery) = context(&target, profile, Deadline::after(budget.unwrap_or(600.0))).await?;
            let Some(ctx) = ctx else {
                let report =
                    GateReport::new("identity record", vec![discovery], started.elapsed().as_secs_f64(), false, None);
                print!("{}", report.terminal());
                return Ok(1);
            };
            let r = sonde_llm::identity::record(&ctx, max_tokens, label).await?;
            write_json(&out, &r)?;
            for e in &r.entries {
                println!(
                    "{:10} {:9} {:>5} {}",
                    e.name,
                    e.evidence,
                    e.completion_tokens.map_or("?".into(), |n| n.to_string()),
                    e.digest
                );
            }
            println!("record: {}", out.display());
            Ok(0)
        }
        IdentityCmd::Repeat { target, concurrency, repeats, max_tokens, json_out, budget } => {
            use sonde_llm::identity::repeat;
            let started = Instant::now();
            let profile = load_profile(&target.profile, target.model.as_deref())?;
            let mut levels: Vec<u32> = match concurrency.is_empty() {
                true => profile.iter().flat_map(|p| p.bench.shapes.iter().map(|s| s.concurrency)).collect(),
                false => concurrency,
            };
            levels.sort_unstable();
            levels.dedup();
            if levels.is_empty() {
                return Err(sonde_llm::schema::config_err(
                    "identity repeat needs --concurrency, or a profile whose bench.shapes name the levels",
                ));
            }
            let opts = repeat::Options { concurrency: levels, rounds: repeats, max_tokens };
            let model = target.model.clone().or(profile.as_ref().and_then(|p| p.model.clone()));
            let (ctx, discovery) = context(&target, profile, Deadline::after(budget.unwrap_or(600.0))).await?;
            let Some(ctx) = ctx else {
                let why = format!("discovery failed: {}", discovery.detail);
                let report =
                    GateReport::new("identity repeat", vec![discovery], started.elapsed().as_secs_f64(), false, None);
                print!("{}", report.terminal());
                if let Some(path) = json_out {
                    write_json(&path, &repeat::Report::unreached(model, &opts, why))?;
                }
                return Ok(1);
            };
            let r = repeat::run(&ctx, &opts).await?;
            print!("{}", r.terminal());
            if let Some(path) = json_out {
                write_json(&path, &r)?;
            }
            Ok(r.exit_code())
        }
        IdentityCmd::Compare { base, cand, json_out, strict } => {
            let (b, c): (Record, Record) = (read_json(&base)?, read_json(&cand)?);
            let cmp = compare(&b, &c).map_err(sonde_llm::schema::config_err)?;
            print!("{}", cmp.terminal());
            if let Some(path) = json_out {
                write_json(&path, &cmp)?;
            }
            Ok(match cmp.status {
                Status::Fail => 1,
                Status::Warn if strict => 1,
                _ => 0,
            })
        }
    }
}

/// Records the frozen corpus (or `sampled` when `--corpus` was given) at `target`; `Err(exit code)` when it could not.
async fn kl_record(
    target: &Target,
    corpus: Option<&sonde_llm::kl::sampled::SampledCorpus>,
    top_logprobs: u32,
    tags: KlTags,
    budget: Option<f64>,
    prefer: Option<&str>,
) -> anyhow::Result<Result<sonde_llm::kl::Record, i32>> {
    let KlTags { label, image_digest, checkpoint_id } = tags;
    use sonde_llm::schema::config_err;
    if top_logprobs < sonde_llm::kl::MIN_TOP_LOGPROBS {
        return Err(config_err(format!("--top-logprobs must be at least {}", sonde_llm::kl::MIN_TOP_LOGPROBS)));
    }
    if let Some(d) = image_digest.as_deref().filter(|d| !sonde_llm::release::is_digest(d)) {
        return Err(config_err(format!("--image-digest {d} is not sha256:<64 hex>")));
    }
    let started = Instant::now();
    let profile = load_profile(&target.profile, target.model.as_deref())?;
    let default_budget = if corpus.is_some() { 1800.0 } else { 600.0 };
    let (ctx, discovery) = context(target, profile, Deadline::after(budget.unwrap_or(default_budget))).await?;
    let Some(ctx) = ctx else {
        let report = GateReport::new("kl record", vec![discovery], started.elapsed().as_secs_f64(), false, None);
        print!("{}", report.terminal());
        return Ok(Err(1));
    };
    let res = match corpus {
        Some(c) => sonde_llm::kl::record_sampled(&ctx, c, top_logprobs, label, image_digest).await?,
        None => sonde_llm::kl::record(&ctx, top_logprobs, label, image_digest, prefer).await?,
    };
    match res {
        Ok(mut r) => {
            if checkpoint_id.is_some() {
                r.producer.get_or_insert_default().checkpoint = checkpoint_id;
            }
            Ok(Ok(r))
        }
        Err(reason) => {
            eprintln!("FAIL: kl record: {reason}");
            Ok(Err(1))
        }
    }
}

/// A raw-tier `kl` output goes only into a directory holding the private marker: checked before any request is sent.
/// The error names the flag, not the path.
fn kl_private_outputs(tier: Option<sonde_llm::session::Tier>, outputs: &[(&str, Option<&Path>)]) -> anyhow::Result<()> {
    if !sonde_llm::session::is_raw(tier) {
        return Ok(());
    }
    match outputs.iter().find(|(_, p)| p.is_some_and(|p| !hygiene::marked(p))) {
        Some((flag, _)) => Err(sonde_llm::schema::config_err(format!(
            "{flag} is outside a directory holding {}: a raw-tier kl file is private",
            hygiene::PRIVATE_MARKER
        ))),
        None => Ok(()),
    }
}

/// A raw-tier KL workload may only be sent to loopback (when no profile is given) or to the profile's declared endpoint
/// (`replay::endpoint_allowed`), matching `replay run`.
fn kl_raw_endpoint_allowed(
    tier: Option<sonde_llm::session::Tier>,
    profile: Option<&TargetProfile>,
    base_url: &str,
) -> anyhow::Result<()> {
    if !sonde_llm::session::is_raw(tier) {
        return Ok(());
    }
    if let Some(p) = profile {
        return sonde_llm::replay::endpoint_allowed(sonde_llm::session::Tier::Raw, p, base_url)
            .map_err(sonde_llm::schema::config_err);
    }
    let url = sonde_llm::http::check_base_url(base_url).map_err(|e| sonde_llm::schema::config_err(e.to_string()))?;
    let host = url.host_str().unwrap_or_default().trim_matches(['[', ']']).to_ascii_lowercase();
    let loopback = host == "localhost" || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback());
    if loopback {
        Ok(())
    } else {
        Err(sonde_llm::schema::config_err(
            "a raw-tier kl corpus may only be sent to loopback or the profile's server_host:server_port",
        ))
    }
}

/// How a `kl` console line names the file it wrote and its corpus hash: on the raw tier by the flag alone, without the
/// hash, so a captured log holds neither a private directory's name nor a hash of private text.
fn kl_shown(tier: Option<sonde_llm::session::Tier>, flag: &str, path: &Path, corpus: &str) -> (String, String) {
    match sonde_llm::session::is_raw(tier) {
        true => (format!("the {flag} file"), "not shown (raw tier)".into()),
        false => (path.display().to_string(), corpus.into()),
    }
}

fn kl_finish(cmp: &sonde_llm::kl::Comparison, json_out: Option<PathBuf>, strict: bool) -> anyhow::Result<i32> {
    print!("{}", cmp.terminal());
    if let Some(path) = json_out {
        sonde_llm::kl::io::write(&path, cmp)?;
    }
    Ok(match cmp.status {
        Status::Fail => 1,
        Status::Warn if strict => 1,
        _ => 0,
    })
}

async fn run_kl(cmd: KlCmd) -> anyhow::Result<i32> {
    use sonde_llm::kl::io::{read_record, write};
    use sonde_llm::kl::{Thresholds, compare, sampled};
    use sonde_llm::schema::config_err;
    match cmd {
        KlCmd::Sample { target, out, prompts, depths, per, max_tokens, thinking, code_files, prose_files, budget } => {
            let (tier, prompts) = match prompts.as_deref().map(sampled::load_prompts).transpose().map_err(config_err)? {
                Some((tier, prompts)) => (tier, prompts),
                None => (None, Vec::new()),
            };
            kl_private_outputs(tier, &[("--out", Some(&out))])?;
            let started = Instant::now();
            let profile = load_profile(&target.profile, target.model.as_deref())?;
            kl_raw_endpoint_allowed(tier, profile.as_ref(), &target.base_url)?;
            let (ctx, discovery) = context(&target, profile, Deadline::after(budget.unwrap_or(1800.0))).await?;
            let Some(ctx) = ctx else {
                let report =
                    GateReport::new("kl sample", vec![discovery], started.elapsed().as_secs_f64(), false, None);
                print!("{}", report.terminal());
                return Ok(1);
            };
            let opts =
                sampled::SampleOptions { depths, per, max_tokens, thinking, code_files, prose_files, prompts, tier };
            match sampled::sample(&ctx, &opts).await? {
                Ok(c) => {
                    write(&out, &c)?;
                    let total_comp: usize = c.items.iter().map(|i| i.completion_token_ids.len()).sum();
                    for item in &c.items {
                        println!(
                            "{:16} {:10} {:>6} prompt  {:>4} completion",
                            item.id,
                            item.category,
                            item.prompt_token_ids.len(),
                            item.completion_token_ids.len()
                        );
                    }
                    let (file, corpus) = kl_shown(c.text_tier, "--out", &out, &c.corpus_sha256);
                    println!("sampled {} items, {total_comp} completion tokens, corpus {corpus}", c.items.len());
                    println!("corpus: {file}");
                    Ok(0)
                }
                Err(reason) => {
                    eprintln!("FAIL: kl sample: {reason}");
                    Ok(1)
                }
            }
        }
        KlCmd::Record { target, out, corpus, top_logprobs, tags, budget } => {
            let loaded = corpus.as_deref().map(sampled::load_corpus).transpose().map_err(config_err)?;
            let tier = loaded.as_ref().and_then(|c| c.text_tier);
            kl_private_outputs(tier, &[("--out", Some(&out))])?;
            let profile = load_profile(&target.profile, target.model.as_deref())?;
            kl_raw_endpoint_allowed(tier, profile.as_ref(), &target.base_url)?;
            let r = match kl_record(&target, loaded.as_ref(), top_logprobs, tags, budget, None).await? {
                Ok(r) => r,
                Err(code) => return Ok(code),
            };
            write(&out, &r)?;
            for item in &r.items {
                println!("{:16} {:10} {:>5} tokens", item.id, item.category, item.positions.len());
            }
            let (file, corpus) = kl_shown(r.text_tier, "--out", &out, &r.corpus_sha256);
            println!("method {}, top-{}, corpus {corpus}", r.method, r.top_logprobs);
            println!("record: {file}");
            Ok(0)
        }
        KlCmd::Export { reference, corpus, out } => {
            let r = read_record(&reference).map_err(config_err)?;
            let loaded = corpus.as_deref().map(sampled::load_corpus).transpose().map_err(config_err)?;
            let b = sonde_llm::kl::export::export(&r, loaded.as_ref())
                .map_err(|e| config_err(format!("{}: {e}", reference.display())))?;
            kl_private_outputs(b.text_tier, &[("--out", Some(&out))])?;
            write_json(&out, &b)?;
            for it in &b.items {
                println!(
                    "{:16} {:12} {:>6} tokens, {:>5} scored",
                    it.id,
                    it.category,
                    it.token_ids.len(),
                    it.positions.len()
                );
            }
            let (file, corpus) = kl_shown(b.text_tier, "--out", &out, &b.corpus_sha256);
            println!("{} items, corpus {corpus} ({}), {}", b.items.len(), b.corpus_hash, b.schema);
            println!("bundle: {file}");
            Ok(0)
        }
        KlCmd::Compare { reference, candidate, limits, json_out, strict } => {
            let (r, c) = (read_record(&reference).map_err(config_err)?, read_record(&candidate).map_err(config_err)?);
            let cmp = compare(&r, &c, limits.into()).map_err(config_err)?;
            kl_private_outputs(cmp.text_tier, &[("--json-out", json_out.as_deref())])?;
            kl_finish(&cmp, json_out, strict)
        }
        KlCmd::Score { reference, target, corpus, out, tags, limits, json_out, strict, budget } => {
            let r = read_record(&reference).map_err(config_err)?;
            let loaded = corpus.as_deref().map(sampled::load_corpus).transpose().map_err(config_err)?;
            let expected_sha = loaded.as_ref().map_or_else(sonde_llm::kl::corpus_sha256, |c| c.corpus_sha256.clone());
            let tier = sonde_llm::kl::same_tier(
                r.text_tier,
                loaded.as_ref().and_then(|c| c.text_tier),
                "--ref and its corpus",
            )
            .map_err(config_err)?;
            // Before recording: a reference of another corpus could never compare.
            if r.corpus_sha256 != expected_sha {
                return Err(config_err(match sonde_llm::session::is_raw(tier) {
                    true => "--ref scored another corpus than --corpus".to_string(),
                    false => {
                        format!("{}: corpus {} does not match {}", reference.display(), r.corpus_sha256, expected_sha)
                    }
                }));
            }
            kl_private_outputs(tier, &[("--out", out.as_deref()), ("--json-out", json_out.as_deref())])?;
            let profile = load_profile(&target.profile, target.model.as_deref())?;
            kl_raw_endpoint_allowed(tier, profile.as_ref(), &target.base_url)?;
            let t: Thresholds = limits.into();
            t.validate().map_err(config_err)?;
            let c = match kl_record(&target, loaded.as_ref(), r.top_logprobs, tags, budget, Some(&r.method)).await? {
                Ok(c) => c,
                Err(code) => return Ok(code),
            };
            if let Some(path) = out {
                write(&path, &c)?;
            }
            let cmp = compare(&r, &c, t).map_err(config_err)?;
            kl_finish(&cmp, json_out, strict)
        }
        KlCmd::Table { inputs, arms, markdown_out, json_out } => {
            use sonde_llm::kl::table;
            let arms = table::Arms::parse(&arms).map_err(config_err)?;
            let loaded = table::load(&inputs).map_err(config_err)?;
            let tier = loaded.text_tier;
            kl_private_outputs(
                tier,
                &[("--markdown-out", markdown_out.as_deref()), ("--json-out", json_out.as_deref())],
            )?;
            let t = table::build(loaded, &arms);
            let text = table::to_markdown(&t);
            match sonde_llm::session::is_raw(tier) {
                // The table names report paths and figures of a private corpus: on the raw tier, only its files do.
                true => println!("kl table: {} reports, raw tier: the table goes only to its output files", t.reports),
                false => print!("{text}"),
            }
            if let Some(path) = markdown_out {
                if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
                    std::fs::create_dir_all(dir)?;
                }
                std::fs::write(path, &text)?;
            }
            if let Some(path) = json_out {
                write(&path, &t)?;
            }
            Ok(0)
        }
        KlCmd::Diff { base, candidate, noise_nats, json_out } => {
            let b = sonde_llm::kl::io::read_comparison(&base).map_err(config_err)?;
            let c = sonde_llm::kl::io::read_comparison(&candidate).map_err(config_err)?;
            let d = sonde_llm::kl::diff::diff_reports(&b, &c, noise_nats).map_err(config_err)?;
            kl_private_outputs(d.text_tier, &[("--json-out", json_out.as_deref())])?;
            print!("{}", d.terminal());
            if let Some(path) = json_out {
                write(&path, &d)?;
            }
            Ok(i32::from(d.status == Status::Fail))
        }
    }
}

struct BootAuditArgs {
    log: PathBuf,
    baseline: Option<PathBuf>,
    thresholds: sonde_llm::bootaudit::Thresholds,
    json_out: Option<PathBuf>,
    json: bool,
    strict: bool,
    profile: Option<PathBuf>,
}

/// A boot log has no swap counter. `telemetry.swap_warn_mib` is the allowance `gate` and `cliff` apply to
/// `host-memory`; loading the profile here rejects a file those commands would reject, and reads that allowance.
fn boot_swap_warn_mib(path: &Path) -> anyhow::Result<u64> {
    let profile = TargetProfile::load(path)?;
    profile.validate()?;
    Ok(profile.telemetry.swap_warn_limit())
}

fn read_text(path: &Path) -> anyhow::Result<String> {
    let bytes = std::fs::read(path).map_err(|e| sonde_llm::schema::config_err(format!("{}: {e}", path.display())))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn run_boot_audit(a: BootAuditArgs) -> anyhow::Result<i32> {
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

fn run_diff(base: PathBuf, new: PathBuf, threshold_pct: f64, markdown_out: Option<PathBuf>) -> anyhow::Result<i32> {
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

#[cfg(feature = "render")]
#[derive(Debug, Clone, Copy, Default, clap::ValueEnum)]
enum RenderTheme {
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
enum ShipThemeArg {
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
fn run_compare(
    arm: Vec<(String, String)>,
    kl: Vec<(String, String)>,
    eval: Vec<(String, String)>,
    html: PathBuf,
    markdown_out: Option<PathBuf>,
    json_out: Option<PathBuf>,
    title: Option<String>,
) -> anyhow::Result<i32> {
    use sonde_llm::render::compare::{self, Sources};
    use sonde_llm::schema::config_err;
    let files =
        |pairs: Vec<(String, String)>| pairs.into_iter().map(|(label, file)| (label, PathBuf::from(file))).collect();
    let report =
        compare::load(&Sources { title, arms: files(arm), kl: files(kl), eval: files(eval) }).map_err(config_err)?;
    write_rendered(&html, report.html.as_bytes())?;
    if let Some(path) = &markdown_out {
        write_rendered(path, report.markdown.as_bytes())?;
    }
    if let Some(path) = &json_out {
        write_json(path, &report.to_json())?;
    }
    println!("compared {} arms (baseline {}): {}", report.arms.len(), report.baseline, html.display());
    Ok(0)
}

#[cfg(feature = "render")]
fn run_quant_card(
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
fn write_rendered(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, bytes)?;
    Ok(())
}

#[cfg(feature = "render")]
struct RenderArgs {
    receipt: PathBuf,
    history: Vec<PathBuf>,
    out: Option<PathBuf>,
    card_recipe: Option<PathBuf>,
    readme: Option<PathBuf>,
    history_dir: Option<PathBuf>,
    card: Option<PathBuf>,
    force: bool,
    allow_unpublishable: bool,
    only: Vec<String>,
    theme: RenderTheme,
    html: Option<PathBuf>,
}

#[cfg(feature = "render")]
fn run_render(a: RenderArgs) -> anyhow::Result<i32> {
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
        Some((path, plan)) => apply_readme(path, &plan),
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

fn run_recipe(cmd: RecipeCmd) -> anyhow::Result<i32> {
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
    }
}

#[cfg(feature = "render")]
fn run_history(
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
        eprintln!("waived {} (the receipt keeps its FAIL): {}", w.check, w.reason);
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

async fn run_release(cmd: Release) -> anyhow::Result<i32> {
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
            card_out_src,
            theme,
            stage_dir,
            kl,
            publish_record,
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
                card_out_src,
                theme: theme.map(Into::into),
                stage_dir,
                kl_report: kl,
                publish_record,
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

/// `session kl-coverage`: offline, its inputs and its output all in the lab.
fn run_kl_coverage(report: &Path, sampled: &Path, id_map: &Path, out: &Path) -> anyhow::Result<i32> {
    use sonde_llm::schema::config_err;
    use sonde_llm::session::split;
    let cmp = sonde_llm::kl::io::read_comparison(report).map_err(config_err)?;
    let sampled = sonde_llm::kl::sampled::load_corpus(sampled).map_err(config_err)?;
    let map = std::fs::read(id_map).map_err(|e| config_err(format!("cannot read the id map ({})", e.kind())))?;
    let map: split::IdMap = serde_json::from_slice(&map).map_err(|_| config_err("the id map is not an id-map.json"))?;
    let coverage = split::coverage(&cmp, &sampled, &map).map_err(config_err)?;
    let bytes = match hygiene::shareable_json(&coverage, &hygiene::credential_rules()) {
        Ok(b) => b,
        Err(label) => {
            eprintln!("FAIL: session kl-coverage: kl-coverage.json matches the {label} rule; nothing written");
            return Ok(1);
        }
    };
    hygiene::write_private(&out.join("kl-coverage.json"), &bytes)
        .map_err(|e| anyhow::anyhow!("cannot write kl-coverage.json ({})", e.kind()))?;
    print!("{}", coverage.terminal());
    Ok(0)
}

/// `session coverage`: offline; its inputs and its report are all private.
fn run_session_coverage(strata: &Path, coverage: &Path, patches: &Path, private_dir: &Path) -> anyhow::Result<i32> {
    use sonde_llm::schema::config_err;
    if !private_dir.join(hygiene::PRIVATE_MARKER).is_file() {
        let marker = hygiene::PRIVATE_MARKER;
        return Err(config_err(format!("--private-dir holds no {marker} marker: the coverage report is private")));
    }
    let read = |p: &Path, what: &str| {
        std::fs::read(p).map_err(|e| config_err(format!("cannot read the {what} file ({})", e.kind())))
    };
    // Only this run's report is ever left: an earlier one goes first (if it cannot, nothing changes).
    let path = private_dir.join("coverage-report.json");
    match std::fs::remove_file(&path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            anyhow::bail!("cannot replace coverage-report.json ({}); nothing written", e.kind())
        }
        _ => {}
    }
    let (s, c, p) = (read(strata, "strata")?, read(coverage, "coverage")?, read(patches, "patches")?);
    let report = sonde_llm::session::coverage::account(&s, &c, &p).map_err(config_err)?;
    if let Some(gap) = &report.identity_gap {
        eprintln!("FAIL: session coverage: {gap}; nothing written");
        return Ok(1);
    }
    let mut bytes = serde_json::to_vec_pretty(&report.json)?;
    bytes.push(b'\n');
    if let Err(e) = hygiene::write_private(&path, &bytes) {
        let _ = std::fs::remove_file(&path);
        anyhow::bail!("cannot write coverage-report.json ({}); no report is left", e.kind());
    }
    print!("{}", report.terminal());
    Ok(if report.status == "measured" { 0 } else { 1 })
}

/// `session check`, `weights`, `split`, `export`, `kl-coverage` and `coverage`: no message names an input path or a value from
/// one, and `coverage` names an input's entries by position, never by ID; all may be private.
fn run_session(cmd: SessionCmd) -> anyhow::Result<i32> {
    use sha2::Digest as _;
    use sonde_llm::schema::config_err;
    use sonde_llm::session;
    let bytes =
        |p: &Path, what: &str| std::fs::read(p).map_err(|e| config_err(format!("cannot read {what} ({})", e.kind())));
    let read = |p: &Path, what: &str| {
        String::from_utf8(bytes(p, what)?).map_err(|_| config_err(format!("{what} is not UTF-8")))
    };
    let (corpus, deny_file, private_dir) = match &cmd {
        SessionCmd::Check { corpus, deny_file, .. } => (corpus.clone(), deny_file.clone(), None),
        SessionCmd::Weights { corpus, deny_file, private_dir, .. }
        | SessionCmd::Split { corpus, deny_file, private_dir, .. }
        | SessionCmd::Export { corpus, deny_file, private_dir, .. } => {
            (corpus.clone(), deny_file.clone(), Some(private_dir.clone()))
        }
        SessionCmd::KlCoverage { report, sampled, id_map, out } => {
            if !out.join(hygiene::PRIVATE_MARKER).is_file() {
                return Err(config_err(format!(
                    "--out holds no {} marker: kl-coverage.json is a lab file",
                    hygiene::PRIVATE_MARKER
                )));
            }
            return run_kl_coverage(report, sampled, id_map, out);
        }
        SessionCmd::Coverage { strata, coverage, patches, private_dir } => {
            return run_session_coverage(strata, coverage, patches, private_dir);
        }
    };
    let deny = deny_file.as_deref().map(|p| read(p, "the deny file")).transpose()?;
    let invalid = |_| config_err("the deny file has an invalid pattern");
    let deny_rules = hygiene::deny_rules(deny.as_deref().unwrap_or_default()).map_err(invalid)?;
    if deny.is_some() && deny_rules.is_empty() {
        return Err(config_err("the deny file has no patterns"));
    }
    let rules = hygiene::rules(deny.as_deref()).map_err(invalid)?;
    if private_dir.is_some_and(|d| !d.join(hygiene::PRIVATE_MARKER).is_file()) {
        return Err(config_err(format!(
            "--private-dir holds no {} marker: its files are private",
            hygiene::PRIVATE_MARKER
        )));
    }
    let text = read(&corpus, "the corpus")?;
    let corpus = session::read_corpus(&text, &deny_rules).map_err(|problems| {
        let lines: Vec<String> = problems.iter().map(ToString::to_string).collect();
        config_err(format!("session corpus refused:\n{}", lines.join("\n")))
    })?;
    let write = |path: &Path, bytes: &[u8]| {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, bytes)
    };
    match cmd {
        SessionCmd::Check { json_out, .. } => {
            let summary = session::summarize(&corpus);
            let bytes = match hygiene::shareable_json(&summary, &rules) {
                Ok(b) => b,
                Err(label) => {
                    eprintln!("FAIL: session check: the summary matches the {label} rule; nothing written");
                    return Ok(1);
                }
            };
            if let Some(path) = json_out {
                write(&path, &bytes).map_err(|e| anyhow::anyhow!("cannot write the summary JSON ({})", e.kind()))?;
            }
            print!("{}", summary.terminal());
        }
        SessionCmd::Weights { blend, baseline_serving, baseline_receipt, map, private_dir, out, strata, .. } => {
            let map = bytes(&map, "the map")?;
            let receipts = baseline_receipt.iter().enumerate();
            let receipts = receipts.map(|(n, p)| bytes(p, &format!("--baseline-receipt {}", n + 1)));
            let receipts = receipts.collect::<anyhow::Result<Vec<_>>>()?;
            let inputs = session::weights::Inputs {
                map: &map,
                receipts: &receipts,
                blend: &blend,
                baseline_serving: &baseline_serving,
            };
            let mut derived = session::weights::derive(&corpus, &inputs).map_err(config_err)?;
            derived.strata.workload_sha256 = format!("sha256:{}", hex::encode(sha2::Sha256::digest(text.as_bytes())));
            let strata = strata.then(|| serde_json::to_vec_pretty(&derived.strata)).transpose()?;
            let shareable = match hygiene::shareable_json(&derived.weights, &rules) {
                Ok(b) => b,
                Err(label) => {
                    eprintln!("FAIL: session weights: session-weights.json matches the {label} rule; nothing written");
                    return Ok(1);
                }
            };
            let mut workload = serde_json::to_vec_pretty(&derived.workload)?;
            workload.push(b'\n');
            // All files or none, across runs too: earlier private files go first (if one cannot, nothing changes),
            // then the shareable file is written, then the private ones; a failure removes what was written.
            let (shared, private) = (out.join("session-weights.json"), private_dir.join("workload.json"));
            let strata_path = private_dir.join("workload-strata.json");
            // The strata file first: if workload.json then cannot go, no strata file outlives it.
            for (path, name) in [(&strata_path, "workload-strata.json"), (&private, "workload.json")] {
                match std::fs::remove_file(path) {
                    Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                        anyhow::bail!("cannot replace {name} ({}); nothing written", e.kind())
                    }
                    _ => {}
                }
            }
            let written = write(&shared, &shareable)
                .map_err(|e| format!("cannot write session-weights.json ({})", e.kind()))
                .and_then(|()| {
                    hygiene::write_private(&private, &workload)
                        .map_err(|e| format!("cannot write workload.json ({})", e.kind()))
                })
                .and_then(|()| match &strata {
                    Some(bytes) => hygiene::write_private(&strata_path, &[bytes.as_slice(), b"\n"].concat())
                        .map_err(|e| format!("cannot write workload-strata.json ({})", e.kind())),
                    None => Ok(()),
                });
            if let Err(why) = written {
                let _ =
                    (std::fs::remove_file(&shared), std::fs::remove_file(&private), std::fs::remove_file(&strata_path));
                anyhow::bail!("{why}; {} file is left", if strata.is_some() { "no" } else { "neither" });
            }
            print!("{}", derived.terminal);
        }
        SessionCmd::Split { seed, holdout, single_group, private_dir, json_out, .. } => {
            use session::split::{self, Side};
            let single = single_group.map(|s| if s == "evaluation" { Side::Evaluation } else { Side::Calibration });
            let digest = format!("sha256:{}", hex::encode(sha2::Sha256::digest(text.as_bytes())));
            let split = split::split(&corpus, &digest, &seed, holdout, single).map_err(config_err)?;
            let summary = split::summarize(&corpus, &split);
            let bytes = match hygiene::shareable_json(&summary, &rules) {
                Ok(b) => b,
                Err(label) => {
                    eprintln!("FAIL: session split: the summary matches the {label} rule; nothing written");
                    return Ok(1);
                }
            };
            let private = serde_json::to_string_pretty(&split)? + "\n";
            hygiene::write_private(&private_dir.join("split.json"), private.as_bytes())
                .map_err(|e| anyhow::anyhow!("cannot write split.json ({})", e.kind()))?;
            if let Some(path) = json_out {
                write(&path, &bytes).map_err(|e| anyhow::anyhow!("cannot write the summary JSON ({})", e.kind()))?;
            }
            print!("{}", summary.terminal());
        }
        SessionCmd::Export { split, per_class, seed, private_dir, .. } => {
            use session::split;
            let split: split::Split = serde_json::from_slice(&bytes(&split, "the split")?)
                .map_err(|_| config_err(format!("the split is not a {}", split::SPLIT_SCHEMA)))?;
            let digest = format!("sha256:{}", hex::encode(sha2::Sha256::digest(text.as_bytes())));
            if split.corpus_sha256 != digest {
                return Err(config_err("the split was made from another corpus"));
            }
            let exported =
                split::export(&corpus, &split, per_class, &seed, &hygiene::fresh_salt()?).map_err(config_err)?;
            let files = [
                ("kl-prompts.json", serde_json::to_string_pretty(&exported.prompts)? + "\n"),
                ("calibration.jsonl", exported.calibration.clone()),
                ("id-map.json", serde_json::to_string_pretty(&exported.id_map)? + "\n"),
            ];
            // All three or none: IDs in one file are keyed under the salt the others were.
            let paths = files.map(|(name, text)| (private_dir.join(name), text));
            if let Err(e) = paths.iter().try_for_each(|(p, text)| hygiene::write_private(p, text.as_bytes())) {
                paths.iter().for_each(|(p, _)| drop(std::fs::remove_file(p)));
                anyhow::bail!("cannot write the export ({}); none of its files is left", e.kind());
            }
            print!("{}", exported.terminal());
        }
        SessionCmd::KlCoverage { .. } | SessionCmd::Coverage { .. } => {
            unreachable!("handled before the corpus is read")
        }
    }
    Ok(0)
}

/// `replay pair`: offline. No message names an input path or a value from a record.
fn run_replay_pair(cmd: ReplayCmd) -> anyhow::Result<i32> {
    use sonde_llm::replay::pair;
    use sonde_llm::schema::config_err;
    let ReplayCmd::Pair { base, candidate, allow_forcing_diff, deny_file, json_out } = cmd else {
        unreachable!("replay run is handled by run_replay")
    };
    let deny = deny_file.map(std::fs::read_to_string).transpose();
    let deny = deny.map_err(|e| config_err(format!("cannot read the deny file ({})", e.kind())))?;
    let invalid = |_| config_err("the deny file has an invalid pattern");
    if deny.is_some() && hygiene::deny_rules(deny.as_deref().unwrap_or_default()).map_err(invalid)?.is_empty() {
        return Err(config_err("the deny file has no patterns"));
    }
    let rules = hygiene::rules(deny.as_deref()).map_err(invalid)?;
    let read = |p: &PathBuf, arm: &str| {
        let bytes = std::fs::read(p).map_err(|e| config_err(format!("cannot read the {arm} record ({})", e.kind())))?;
        pair::parse(&bytes).map_err(|why| config_err(format!("the {arm} record {why}")))
    };
    let base = base.iter().map(|p| read(p, "base")).collect::<anyhow::Result<Vec<_>>>()?;
    let candidate = candidate.iter().map(|p| read(p, "candidate")).collect::<anyhow::Result<Vec<_>>>()?;
    // One c1 record per arm pairs as before; anything else is a steady cohort's blocks, or refused.
    let (report, terminal, tier, failed) = match (&base[..], &candidate[..]) {
        ([pair::Parsed::Frozen(b)], [pair::Parsed::Frozen(c)]) => {
            let r = pair::pair(b, c, allow_forcing_diff).map_err(config_err)?;
            (serde_json::to_value(&r)?, r.terminal(), r.text_tier, r.coverage.paired == 0)
        }
        _ => {
            let r = pair::cohort::pair(&base, &candidate, allow_forcing_diff).map_err(config_err)?;
            (serde_json::to_value(&r)?, r.terminal(), r.text_tier, r.status != "ok")
        }
    };
    let raw = tier == sonde_llm::session::Tier::Raw;
    if raw && json_out.as_deref().is_some_and(|p| !hygiene::marked(p)) {
        return Err(config_err(format!(
            "a raw-tier pair report is private: --json-out must name a file in a directory holding {}",
            hygiene::PRIVATE_MARKER
        )));
    }
    // Scanned before anything is written or printed, as `session check` scans its summary: the console on both tiers,
    // the JSON as a shareable file on the synthetic tier (a raw-tier report is private and carries its tier line).
    let hit = terminal.lines().find_map(|l| rules.iter().find(|r| r.re.is_match(l))).map(|r| r.label.clone());
    let bytes = match (hit, raw) {
        (Some(label), _) => Err(label),
        (None, true) => Ok(serde_json::to_vec_pretty(&report)?.into_iter().chain(*b"\n").collect()),
        (None, false) => hygiene::shareable_json(&report, &rules),
    };
    let bytes = match bytes {
        Ok(b) => b,
        Err(label) => {
            eprintln!("FAIL: replay pair: the report matches the {label} rule; nothing written or printed");
            return Ok(1);
        }
    };
    if let Some(path) = &json_out {
        let written = if raw { hygiene::write_private(path, &bytes) } else { std::fs::write(path, &bytes) };
        written.map_err(|e| anyhow::anyhow!("cannot write the pair report ({})", e.kind()))?;
    }
    print!("{terminal}");
    Ok(if failed { 1 } else { 0 })
}

/// `replay run`: every refusal before discovery sends nothing; a refusal after it (no forcing, `require`) sends only
/// the probes.
async fn run_replay(cmd: ReplayCmd) -> anyhow::Result<i32> {
    use sonde_llm::replay::{self, Cache, ForceInput, cohort};
    use sonde_llm::schema::config_err;
    let ReplayCmd::Run {
        target,
        corpus,
        mode,
        arm,
        seed,
        block,
        cache,
        concurrency,
        repetitions,
        blocks,
        class,
        cohort_tokens,
        min_input_tokens,
        private_dir,
        force_input_tokens,
        serving_key,
        budget,
    } = cmd
    else {
        unreachable!("replay pair is offline, handled before the runtime is needed")
    };
    let warm = cache.as_deref() == Some("warm");
    let plan = match (concurrency, repetitions, blocks, class.as_deref(), cohort_tokens) {
        (None, None, None, None, None) if !warm && min_input_tokens.is_none() => None,
        (Some(c), Some(r), Some(b), Some(class), Some(t)) if warm && c >= 2 && r >= 1 && block < b && t >= 2 => {
            Some(cohort::Plan {
                concurrency: c,
                declared: cohort::Declared { blocks: b, repetitions: r, cohort_tokens: t },
                class: if class == "tool" { cohort::Class::Tool } else { cohort::Class::Thinking },
                min_input_tokens: min_input_tokens.unwrap_or(0),
            })
        }
        _ => {
            return Err(config_err(
                "--cache warm (a steady cohort) needs --concurrency (2 or more), --repetitions, --blocks (above \
                 --block), --class and --cohort-tokens (2 or more); with cold or append they and --min-input-tokens \
                 are refused: sessions at concurrency are a later slice",
            ));
        }
    };
    if !private_dir.join(hygiene::PRIVATE_MARKER).is_file() {
        return Err(config_err(format!(
            "--private-dir holds no {} marker: the run record is private",
            hygiene::PRIVATE_MARKER
        )));
    }
    if arm.is_empty() || arm.len() > 64 || !arm.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)) {
        return Err(config_err("--arm takes letters, digits, '.', '_' and '-' (64 at most): it names the record"));
    }
    let live = mode == "live";
    if live && (cache.is_some() || force_input_tokens == "require") {
        return Err(config_err(
            "live mode prepares no cache and sends chat requests, where replies are parsed to build the next turn: \
             drop --cache and --force-input-tokens require",
        ));
    }
    let out = private_dir.join(format!("replay-{arm}-b{block}{}.json", if live { ".live" } else { "" }));
    if out.exists() && live {
        return Err(config_err(
            "--private-dir already holds this arm and block's live record: remove it to replace it",
        ));
    }
    if out.exists() {
        return Err(config_err(
            "--private-dir already holds this arm and block's run record: remove it only to replace it, replayed on a \
             fresh server process with any disk cache tier cleared or off. A new --block would not pair with the other \
             arm's record",
        ));
    }
    let profile = load_profile(&target.profile, target.model.as_deref())?
        .ok_or_else(|| config_err("replay reads its forcing mechanism from a profile: pass --profile"))?;
    let bytes = std::fs::read(&corpus).map_err(|e| config_err(format!("cannot read the corpus ({})", e.kind())))?;
    let text = String::from_utf8(bytes).map_err(|_| config_err("the corpus is not UTF-8"))?;
    let corpus = sonde_llm::session::read_corpus(&text, &[]).map_err(|problems| {
        let lines: Vec<String> = problems.iter().map(ToString::to_string).collect();
        config_err(format!("session corpus refused:\n{}", lines.join("\n")))
    })?;
    replay::endpoint_allowed(corpus.tier, &profile, &target.base_url).map_err(config_err)?;
    let selection = match &plan {
        Some(p) => Some(cohort::select(&corpus, p, &seed).map_err(config_err)?),
        None => None,
    };
    let (ctx, discovery) = context(&target, Some(profile), Deadline::after(budget.unwrap_or(21_600.0))).await?;
    let Some(ctx) = ctx else {
        eprintln!("FAIL: replay: {}", discovery.detail);
        return Ok(1);
    };
    let opts = replay::Options {
        arm,
        seed,
        block,
        cache: match cache.as_deref() {
            Some("append") => Cache::Append,
            Some("warm") => Cache::Warm,
            _ => Cache::Cold,
        },
        force_input: match force_input_tokens.as_str() {
            "require" => ForceInput::Require,
            "never" => ForceInput::Never,
            _ => ForceInput::Auto,
        },
        serving_key,
        corpus_sha256: format!("sha256:{}", hex::encode(<sha2::Sha256 as sha2::Digest>::digest(text.as_bytes()))),
        private_dir,
    };
    let (record, terminal, clean) = if live {
        let run = replay::live::run(&ctx, &corpus, &opts).await?;
        (serde_json::to_string_pretty(&run)?, run.terminal(), run.gaps() == 0)
    } else {
        let run = match (&plan, selection) {
            (Some(p), Some(s)) => cohort::run(&ctx, &corpus, &opts, p, s).await?,
            _ => replay::run(&ctx, &corpus, &opts).await?,
        };
        (serde_json::to_string_pretty(&run)?, run.terminal(), run.clean())
    };
    hygiene::create_private(&out, (record + "\n").as_bytes())
        .map_err(|e| anyhow::anyhow!("cannot write the run record ({})", e.kind()))?;
    print!("{terminal}");
    println!("run record written into --private-dir");
    Ok(if clean { 0 } else { 1 })
}

fn run_hygiene(root: PathBuf, deny_file: Option<PathBuf>, git_history: bool) -> anyhow::Result<i32> {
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
    let mut hits = hygiene::scan(&root, &rules)?;
    if git_history {
        let history = hygiene::scan_history(&root, &rules, &acknowledged)?;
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

/// A path made absolute against the invocation's cwd once, as the arguments are read: an adapter runs from its own
/// working directory. Symlinks are kept as named. One that does not exist is refused (exit 2).
fn existing_path(s: &str) -> Result<PathBuf, String> {
    let p = std::path::absolute(s).map_err(|e| e.to_string())?;
    p.exists().then_some(p).ok_or_else(|| "no such file".into())
}

/// The runner maps every error to its own exit code: none reaches `main`'s generic 1.
#[cfg(unix)]
async fn run_experiment(cmd: ExperimentCmd) -> i32 {
    use sonde_llm::experiment;
    match cmd {
        ExperimentCmd::Run {
            plan,
            profile,
            workload,
            adapter,
            run_dir,
            pairs,
            hold,
            acquire_timeout,
            boot_timeout,
            verify_timeout,
            restore_timeout,
            qualify,
            keep_down,
        } => {
            let timeouts = experiment::Timeouts {
                acquire_s: acquire_timeout,
                boot_s: boot_timeout,
                verify_s: verify_timeout,
                restore_s: restore_timeout,
            };
            let args = experiment::RunArgs {
                plan,
                profile,
                workload,
                adapter,
                run_dir,
                pairs,
                hold_s: hold,
                timeouts,
                qualify,
                keep_down,
            };
            experiment::run(args).await
        }
        ExperimentCmd::AdapterTest { adapter, out, verify_timeout } => {
            experiment::adapter_test::adapter_test(&adapter, &out, verify_timeout).await
        }
        ExperimentCmd::Status { run_dir } => experiment::status(&run_dir),
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Command::JudgePython { function, inputs, timeout_s } = &cli.command {
        return ExitCode::from(sonde_llm::check::pyjudge::worker_main(function, inputs, *timeout_s) as u8);
    }
    let rt = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("FAIL: cannot start the runtime: {e}");
            return ExitCode::from(2);
        }
    };
    let result = rt.block_on(async move {
        match cli.command {
            Command::Check { target, replay, recorded, behaviour, tier, budget, out } => {
                run_check(target, replay, recorded, behaviour, tier, budget, out).await
            }
            Command::Init(args) => run_init(*args),
            Command::Preflight { launcher, profile, model, checkpoint, out } => {
                run_preflight(launcher, profile, model, checkpoint, out)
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
                    recipe_name,
                    release,
                    description,
                    image,
                    image_digest,
                    gate_report,
                    kl_report,
                    kv_pool,
                    boot_audit,
                    manifest,
                    hardware_note,
                    receipt_out,
                    no_telemetry,
                    status_file,
                    no_reuse_determinism,
                    sample_vram,
                    prefill_ramp,
                    budget,
                } = *cmd;
                {
                    run_bench(BenchArgs {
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
                        manifest,
                        hardware_note,
                        receipt_out,
                        no_telemetry,
                        status_file,
                        no_reuse_determinism,
                        sample_vram,
                        prefill_ramp,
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
            Command::Diff { base, new, threshold_pct, markdown_out } => {
                run_diff(base, new, threshold_pct, markdown_out)
            }
            #[cfg(feature = "render")]
            Command::Compare { arm, kl, eval, html, markdown_out, json_out, title } => {
                run_compare(arm, kl, eval, html, markdown_out, json_out, title)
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
            Command::BootAudit {
                log,
                log_flag,
                baseline,
                growth_pct,
                min_growth_s,
                json_out,
                json,
                strict,
                profile,
            } => run_boot_audit(BootAuditArgs {
                log: log.or(log_flag).expect("clap requires <LOG> or --log"),
                baseline,
                thresholds: sonde_llm::bootaudit::Thresholds { growth_pct, min_growth_s },
                json_out,
                json,
                strict,
                profile,
            }),
            Command::Session(cmd) => run_session(*cmd),
            Command::Replay(cmd) => match *cmd {
                cmd @ ReplayCmd::Pair { .. } => run_replay_pair(cmd),
                cmd => run_replay(cmd).await,
            },
            Command::Profile(cmd) => run_profile(*cmd),
            Command::Hygiene { root, deny_file, git_history } => run_hygiene(root, deny_file, git_history),
            Command::JudgePython { .. } => unreachable!("handled above"),
        }
    });
    match result {
        Ok(code) => ExitCode::from(code as u8),
        Err(e) => {
            eprintln!("{}: {e:#}", if is_config(&e) { "invalid input" } else { "FAIL" });
            ExitCode::from(if is_config(&e) { 2 } else { 1 })
        }
    }
}

#[cfg(test)]
mod cli_parse_tests {
    use super::*;

    fn parse(args: &[&str]) -> Cli {
        Cli::try_parse_from(args).unwrap_or_else(|e| panic!("{args:?}: {e}"))
    }

    #[test]
    fn release_publish_accepts_image_as_image_id() {
        for flag in ["--image-id", "--image"] {
            let cli = parse(&[
                "sonde-llm",
                "release",
                "publish",
                flag,
                "sha256:abc",
                "--repo",
                "registry.example/org/recipe",
                "--allow-unqualified",
                "--dry-run",
            ]);
            let Command::Release(release) = cli.command else {
                panic!("parsed a different command");
            };
            let Release::Publish { image_id, repo, dry_run, .. } = *release else {
                panic!("parsed a different release subcommand");
            };
            assert_eq!(
                (image_id.as_str(), repo.as_str(), dry_run),
                ("sha256:abc", "registry.example/org/recipe", true)
            );
        }
    }

    #[test]
    fn bench_accepts_out_as_receipt_out() {
        for flag in ["--receipt-out", "--out"] {
            let cli = parse(&["sonde-llm", "bench", "--base-url", "http://127.0.0.1:9/v1", flag, "block.json"]);
            let Command::Bench(bench) = cli.command else {
                panic!("parsed a different command");
            };
            assert_eq!(bench.receipt_out, PathBuf::from("block.json"));
        }
    }

    #[test]
    fn boot_audit_profile_is_optional() {
        let bare = parse(&["sonde-llm", "boot-audit", "boot.log"]);
        let Command::BootAudit { profile, log, log_flag, .. } = bare.command else {
            panic!("parsed a different command");
        };
        assert!(profile.is_none());
        assert_eq!(log, Some(PathBuf::from("boot.log")));
        assert!(log_flag.is_none());
        let with = parse(&["sonde-llm", "boot-audit", "boot.log", "--profile", "profile.json"]);
        let Command::BootAudit { profile, .. } = with.command else {
            panic!("parsed a different command");
        };
        assert_eq!(profile, Some(PathBuf::from("profile.json")));
        let flagged = parse(&["sonde-llm", "boot-audit", "--log", "boot.log"]);
        let Command::BootAudit { log, log_flag, .. } = flagged.command else {
            panic!("parsed a different command");
        };
        assert!(log.is_none());
        assert_eq!(log_flag, Some(PathBuf::from("boot.log")));
    }

    #[test]
    fn verdict_accepts_baseline_alias() {
        let cli = parse(&["sonde-llm", "verdict", "--guard", "--baseline", "r20", "a.json", "b.json"]);
        let Command::Verdict(verdict) = cli.command else {
            panic!("parsed a different command");
        };
        assert_eq!(verdict.base, "r20");
        assert!(verdict.guard);
    }

    #[cfg(feature = "render")]
    #[test]
    fn history_rejects_svg_file_as_chart_out() {
        let tmp = tempfile::tempdir().unwrap();
        let err = run_history(tmp.path().to_path_buf(), None, None, Some(tmp.path().join("release-history.svg")), None)
            .unwrap_err();
        assert!(err.to_string().contains("--chart-out expects an output directory"), "{err}");
    }
}
