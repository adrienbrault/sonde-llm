//! Identity, teacher-forced KL, and multi-stream decode numerics CLI handlers.

use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Args, Subcommand};
use sonde_llm::http::Deadline;
use sonde_llm::hygiene;
use sonde_llm::schema::{GateReport, Status, TargetProfile};

#[cfg(feature = "render")]
use super::write_rendered;
use super::{Target, context, load_credits, load_profile, read_json, resolve_profile_path, write_json};

#[derive(Subcommand)]
pub(crate) enum IdentityCmd {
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
pub(crate) enum KlCmd {
    /// Sample a reusable on-policy `sampled/v2` corpus from a reference server (BF16 weights or BF16 KV).
    ///
    /// With no `--prompts` and no `--depths`/`--code`/`--prose`, samples the built-in 14-item chat-templated suite
    /// (`code`, `code-think`, `code-long`, `math-think`, `tools`, `structured`, `prose`) through the server's real
    /// chat template (eliminating missing-BOS startup artifacts and scoring completion tokens only). Pass `--depths`
    /// (e.g. `16000,64000`) for long-context KV/sparse-attention depth sampling, `--prompts` for a custom manifest, or
    /// `--dump-prompts <FILE>` to inspect/edit the built-in suite offline without contacting a server.
    Sample {
        /// Server base URL including /v1 (e.g. http://127.0.0.1:8000/v1); omitted only with `--dump-prompts`.
        #[arg(long, alias = "url", required_unless_present = "dump_prompts")]
        base_url: Option<String>,
        /// Model ID; default: the profile's model, else the first model /v1/models lists.
        #[arg(long)]
        model: Option<String>,
        /// Name of an environment variable that holds the API key (never the key itself).
        #[arg(long)]
        api_key_env: Option<String>,
        #[command(flatten)]
        profile: super::ProfileArgs,
        /// Write the sampled corpus JSON here (gzip when the path ends in `.gz`).
        #[arg(long, required_unless_present = "dump_prompts")]
        out: Option<PathBuf>,
        /// Write the built-in 14-item `sonde-llm/kl-prompts/v1` prompt manifest here and exit without contacting a
        /// server (respects `--thinking` and `--no-thinking`).
        #[arg(long, value_name = "FILE", conflicts_with_all = ["prompts", "depths", "per", "code_files", "prose_files"])]
        dump_prompts: Option<PathBuf>,
        /// A prompt manifest (`sonde-llm/kl-prompts/v1`): entries with id, category, chat `messages`, optional
        /// `tools`, `extra_body` (merged into /tokenize and the chat request, e.g. `{"chat_template_kwargs":
        /// {"enable_thinking": false}}`) and `max_tokens`, rendered by the server's chat template and sampled in order
        /// instead of the built-in suite or depth prompts.
        #[arg(long, conflicts_with_all = ["depths", "per", "thinking", "no_thinking", "code_files", "prose_files", "dump_prompts"])]
        prompts: Option<PathBuf>,
        /// Comma-separated target prompt depths in tokens (e.g. `16000,64000`; pass `0` for short prompts). Passing
        /// `--depths`, `--per`, `--code`, or `--prose` selects the depth-fitting generator instead of the built-in
        /// 14-item chat suite.
        #[arg(long, value_delimiter = ',')]
        depths: Vec<u64>,
        /// Items per (kind, depth) pair when using the depth-fitting generator (default: 2).
        #[arg(long)]
        per: Option<usize>,
        /// Completion tokens sampled per item (with --prompts: per entry without its own `max_tokens`).
        #[arg(long, default_value_t = 512)]
        max_tokens: u64,
        /// Force thinking mode ON (`chat_template_kwargs.enable_thinking = true`) on all built-in suite or depth items.
        #[arg(long, conflicts_with = "no_thinking")]
        thinking: bool,
        /// Force thinking mode OFF (`chat_template_kwargs.enable_thinking = false`) on all built-in suite items.
        #[arg(long, conflicts_with = "thinking")]
        no_thinking: bool,
        /// Optional code source files for long-context depth excerpts (built-in synthetic code if omitted).
        #[arg(long = "code")]
        code_files: Vec<PathBuf>,
        /// Optional prose source files for long-context depth excerpts (built-in synthetic ops notebook if omitted).
        #[arg(long = "prose")]
        prose_files: Vec<PathBuf>,
        /// Concurrent sampling streams in flight (default: 4 for short/suite corpora, 1 when any `--depths` >= 16000).
        /// Order and per-item seeds are always preserved deterministically.
        #[arg(long)]
        concurrency: Option<usize>,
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
        #[arg(long, conflicts_with = "corpus_preset")]
        corpus: Option<PathBuf>,
        /// Built-in frozen corpus preset (`extended` [default]: 16 items / 8 domains with ~2.8K-tok medium-depth
        /// `long_context` excerpts — use `kl sample --depths 16000,64000` for true 16K–64K KV/RoPE drift; `standard`:
        /// legacy 8 items / 4 categories).
        #[arg(long, value_enum, default_value_t = sonde_llm::kl::CorpusPreset::Extended)]
        corpus_preset: sonde_llm::kl::CorpusPreset,
        /// Alternatives per position, at least 5 (vLLM refuses more than its --max-logprobs, 20 by default).
        #[arg(long, default_value_t = sonde_llm::kl::DEFAULT_TOP_LOGPROBS)]
        top_logprobs: u32,
        #[command(flatten)]
        tags: KlTags,
        /// In-flight `/v1/completions` requests for short/medium items (default: 1 for strict batch-invariant capture;
        /// auto-clamped to 1 for corpora with >=16K-token items).
        #[arg(long, default_value_t = 1)]
        concurrency: usize,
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
        /// Also write a shareable 1600×900 dark-mode PNG fidelity card here (`--card` is the same flag).
        #[cfg(feature = "render")]
        #[arg(long, alias = "card", value_name = "PNG")]
        card_out: Option<PathBuf>,
        /// Attribution shown on `--card-out` (`"Author [(repo)]: what"`); repeatable. Merged with `SOURCE-INVENTORY.json`.
        #[arg(long = "credit", value_name = "AUTHOR [(REPO)]: WHAT")]
        credit: Vec<String>,
        #[arg(long)]
        strict: bool,
    },
    /// Write a reference record and its corpus as one versioned bundle (`sonde-llm/kl-export/v1`), or export a
    /// sampled corpus alone (`--corpus` without `--ref`, `sonde-llm/kl-corpus-export/v1`), for an offline scorer
    /// outside sonde-llm (e.g. PyTorch / layer-stream): per item the prompt as given and its sha256, the full token
    /// IDs to teacher-force, where the scored positions start (`scored_from`), and (when `--ref` is given) the
    /// reference's token, logprob and top-k there, plus `corpus_sha256` and `bundle_sha256`. Exits 2 on mismatched
    /// corpora/tiers or `echo` records without token IDs; a raw-tier export goes only into a directory holding
    /// `.sonde-private`.
    Export {
        /// The reference record (omit with `--corpus` to export token IDs and metadata for an offline reference scorer).
        #[arg(long = "ref", required_unless_present = "corpus")]
        reference: Option<PathBuf>,
        /// The sampled corpus (with `--ref`: the corpus the reference scored; without `--ref`: exports the corpus for
        /// offline scoring into `sonde-llm/kl/v1`).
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
        /// Also write a shareable 1600×900 dark-mode PNG fidelity card here (`--card` is the same flag).
        #[cfg(feature = "render")]
        #[arg(long, alias = "card", value_name = "PNG")]
        card_out: Option<PathBuf>,
        /// Attribution shown on `--card-out` (`"Author [(repo)]: what"`); repeatable. Merged with `SOURCE-INVENTORY.json`.
        #[arg(long = "credit", value_name = "AUTHOR [(REPO)]: WHAT")]
        credit: Vec<String>,
        #[arg(long)]
        strict: bool,
        /// Abort scoring early as `FAIL` once either a deterministic full-corpus bound is breached or an
        /// anytime-valid empirical-Bernstein e-process rejects at `--early-stop-alpha` (requires `--max-kl` or
        /// `--min-top1`). Healthy candidates still score the full corpus.
        #[arg(long)]
        early_stop: bool,
        /// Anytime-valid Type-I error budget alpha in `(0, 0.5]` for `--early-stop` (default: 0.05).
        #[arg(long, default_value_t = sonde_llm::stats::eprocess::DEFAULT_ALPHA)]
        early_stop_alpha: f64,
        /// In-flight `/v1/completions` requests when scoring without `--early-stop` (default: 1; auto-clamped to 1
        /// for corpora with >=16K-token items).
        #[arg(long, default_value_t = 1)]
        concurrency: usize,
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
        /// Also write the Markdown here (`--markdown` is the same flag).
        #[arg(long, alias = "markdown")]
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
    /// Offline: G-theory reliability decomposition and signal-informed corpus pruning across a reference and 2+
    /// candidate `kl record`s on the same corpus. Ranks items by leave-one-out arm signal vs noise, compares
    /// selected-subset $G$ against random subsampling at the same budget, and optionally writes a SHA-verified pruned
    /// `SampledCorpus` (`--corpus` + `--corpus-out`) for fast inner-loop KL screening.
    Select {
        /// Reference `kl record` JSON (plain or gzip).
        #[arg(long = "ref")]
        reference: PathBuf,
        /// Two or more candidate `kl record` JSON files (plain or gzip) scored on the same corpus as `--ref`.
        #[arg(required = true, num_args = 2..)]
        candidates: Vec<PathBuf>,
        /// Exact number of items to select (at least 2; conflicts with `--fraction`).
        #[arg(long, conflicts_with = "fraction")]
        top: Option<usize>,
        /// Fraction of items to select in `(0, 1]` (default: 0.25, clamped to >= 2 items).
        #[arg(long, conflicts_with = "top")]
        fraction: Option<f64>,
        /// Cover at least one highest-signal item per category before filling remaining slots globally.
        #[arg(long)]
        stratified: bool,
        /// Optional sampled corpus JSON (plain or gzip) to prune down to the selected items.
        #[arg(long, requires = "corpus_out")]
        corpus: Option<PathBuf>,
        /// Write the pruned, SHA-verified `SampledCorpus` JSON here (gzip when ending in `.gz`).
        #[arg(long, requires = "corpus")]
        corpus_out: Option<PathBuf>,
        /// Also write the structured report (`sonde-llm/kl-select/v1`) as JSON (`--out` is the same flag).
        #[arg(long, alias = "out")]
        json_out: Option<PathBuf>,
        /// Also write the Markdown summary here (`--markdown` is the same flag).
        #[arg(long, alias = "markdown")]
        markdown_out: Option<PathBuf>,
    },
}

/// What `kl record` and `kl score` store about the side they score.
#[derive(Args, Clone)]
pub(crate) struct KlTags {
    /// A label stored in the record (e.g. the arm or quantization).
    #[arg(long)]
    pub(super) label: Option<String>,
    /// The exact image scored (`sha256:...`), stored in the record. `--image-id` is the same flag.
    #[arg(long, alias = "image-id")]
    pub(super) image_digest: Option<String>,
    /// The checkpoint scored (`org/repo@revision`, a file's `sha256:...`), stored as the record's
    /// `producer.checkpoint`; `kl table` groups boots of one checkpoint by it.
    #[arg(long)]
    pub(super) checkpoint_id: Option<String>,
}

#[derive(Args, Clone, Copy)]
pub(crate) struct KlLimits {
    /// The highest accepted mean KL, in nats.
    #[arg(long)]
    pub(super) max_kl: Option<f64>,
    /// The lowest accepted top-1 agreement, a fraction (0.95 for 95 %).
    #[arg(long)]
    pub(super) min_top1: Option<f64>,
    /// The highest accepted mean Total Variation distance, a fraction in [0, 1] (0.05 for 5 %).
    #[arg(long)]
    pub(super) max_tv: Option<f64>,
    /// The highest accepted CVaR 1 % Total Variation distance, a fraction in [0, 1] (0.40 for 40 %).
    #[arg(long)]
    pub(super) max_cvar1_tv: Option<f64>,
}

impl From<KlLimits> for sonde_llm::kl::Thresholds {
    fn from(l: KlLimits) -> Self {
        sonde_llm::kl::Thresholds {
            max_kl: l.max_kl,
            min_top1: l.min_top1,
            max_tv: l.max_tv,
            max_cvar1_tv: l.max_cvar1_tv,
        }
    }
}

#[derive(Args)]
pub(crate) struct NumericsArgs {
    /// Server base URL including /v1 (e.g. http://127.0.0.1:8001/v1); defaults to $SONDE_BASE_URL when capturing live.
    #[arg(long, alias = "url")]
    pub(super) base_url: Option<String>,
    /// Model ID; default: first model listed by /v1/models.
    #[arg(long)]
    pub(super) model: Option<String>,
    /// Name of an environment variable holding the API key.
    #[arg(long)]
    pub(super) api_key_env: Option<String>,
    /// Label stored in the capture record (e.g. D1, D2, S).
    #[arg(long, default_value = "run")]
    pub(super) label: String,
    /// Number of deterministic decode streams (defaults to the first `--ref`'s stream count, else 16).
    #[arg(long)]
    pub(super) streams: Option<usize>,
    /// Concurrent streams decoded per batch after priming (defaults to the first `--ref`'s batch size, else 4).
    #[arg(long)]
    pub(super) batch_size: Option<usize>,
    /// Concurrent streams primed in flight.
    #[arg(long, default_value_t = sonde_llm::numerics::DEFAULT_PRIME_CONCURRENCY)]
    pub(super) prime_concurrency: usize,
    /// Target prompt context depth in tokens per stream (defaults to the first `--ref`'s depth, else 128000).
    #[arg(long)]
    pub(super) depth_tokens: Option<usize>,
    /// Generated tokens per stream (greedy, temperature=0, ignore_eos=true; defaults to the first `--ref`'s length, else 512).
    #[arg(long)]
    pub(super) gen_tokens: Option<usize>,
    /// Number of top logprobs requested at each generated position (defaults to the first `--ref`'s top-k, else 20).
    #[arg(long)]
    pub(super) top_logprobs: Option<u32>,
    /// Deterministic prompt/salt seed (defaults to the first `--ref`'s seed, else `numerics-v1`).
    #[arg(long)]
    pub(super) seed: Option<String>,
    /// Wall-clock budget in seconds for live capture.
    #[arg(long, value_name = "S", default_value_t = 3600.0)]
    pub(super) budget: f64,
    /// POST `/reset_prefix_cache` on the server root before priming so cross-boot comparisons start from an empty KV cache.
    #[arg(long)]
    pub(super) reset_prefix_cache: bool,
    /// Save the captured compact JSON reference record here.
    #[arg(long, value_name = "FILE")]
    pub(super) save_ref: Option<PathBuf>,
    /// Baseline reference JSON file(s) to compare against (repeatable: --ref A1.json --ref A2.json).
    #[arg(long = "ref", value_name = "FILE")]
    pub(super) refs: Vec<PathBuf>,
    /// Compare an already-captured candidate JSON file offline instead of capturing live from --base-url.
    #[arg(long, value_name = "FILE")]
    pub(super) cand: Option<PathBuf>,
    /// Override max allowed mean KL (nats).
    #[arg(long)]
    pub(super) max_mean_kl: Option<f64>,
    /// Override min allowed top-1 agreement (%).
    #[arg(long)]
    pub(super) min_top1_pct: Option<f64>,
    /// Override min allowed median first-fork token position.
    #[arg(long)]
    pub(super) min_median_fork: Option<f64>,
    /// Prime and decode batch-by-batch, aborting early as `SHIFT` if completed batches already breach the reference
    /// floor (requires `--ref`, live capture only).
    #[arg(long)]
    pub(super) early_stop: bool,
    /// Write the structured comparison & verdict report (`sonde-llm/numerics-verdict/v1`) as JSON. `--out` is the same flag.
    #[arg(long, alias = "out", value_name = "FILE")]
    pub(super) json_out: Option<PathBuf>,
}

pub(super) async fn run_numerics(a: NumericsArgs) -> anyhow::Result<i32> {
    if a.save_ref.is_none() && a.refs.is_empty() {
        return Err(sonde_llm::schema::config_err(
            "numerics requires --save-ref <FILE> and/or at least one --ref <FILE>",
        ));
    }
    if a.cand.is_some() && a.save_ref.is_some() {
        return Err(sonde_llm::schema::config_err("--cand (offline compare) cannot be combined with --save-ref"));
    }
    if a.early_stop && (a.refs.is_empty() || a.cand.is_some()) {
        return Err(sonde_llm::schema::config_err("--early-stop requires live capture with at least one --ref"));
    }
    let mut refs = Vec::with_capacity(a.refs.len());
    for p in &a.refs {
        refs.push(sonde_llm::numerics::read_record(p).map_err(sonde_llm::schema::config_err)?);
    }
    sonde_llm::numerics::validate_refs_compatible(&refs).map_err(sonde_llm::schema::config_err)?;
    let mut overrides = sonde_llm::numerics::BoundsOverride {
        max_mean_kl: a.max_mean_kl,
        min_top1_pct: a.min_top1_pct,
        min_median_fork: a.min_median_fork,
    };
    overrides.validate().map_err(sonde_llm::schema::config_err)?;
    if !refs.is_empty() {
        let (pre_bounds, _) =
            sonde_llm::numerics::resolve_bounds(&refs, &overrides).map_err(sonde_llm::schema::config_err)?;
        if pre_bounds.source == "default_floor_identical_refs" {
            eprintln!(
                "warning: the {} --ref captures are token-identical (0.000000 KL); falling back to \
                 default_floor_identical_refs instead of an empirical floor — pass two distinct baseline captures \
                 or override --min-top1-pct / --max-kl",
                refs.len()
            );
        }
    }
    let mut early_stopped: Option<String> = None;
    let record = if let Some(cand_path) = &a.cand {
        sonde_llm::numerics::read_record(cand_path).map_err(sonde_llm::schema::config_err)?
    } else {
        let base_url =
            a.base_url.or_else(|| std::env::var("SONDE_BASE_URL").ok().filter(|s| !s.trim().is_empty())).ok_or_else(
                || sonde_llm::schema::config_err("--base-url (or $SONDE_BASE_URL) is required when capturing live"),
            )?;
        let shape = sonde_llm::numerics::resolve_capture_shape(
            &refs,
            a.streams,
            a.batch_size,
            a.depth_tokens,
            a.gen_tokens,
            a.top_logprobs,
            a.seed,
        );
        let opts = sonde_llm::numerics::CaptureOpts {
            base_url,
            model: a.model,
            api_key_env: a.api_key_env,
            label: a.label,
            streams: shape.streams,
            batch_size: shape.batch_size,
            prime_concurrency: a.prime_concurrency,
            depth_tokens: shape.depth_tokens,
            gen_tokens: shape.gen_tokens,
            top_logprobs: shape.top_logprobs,
            seed: shape.seed,
            budget_s: a.budget,
            reset_prefix_cache: a.reset_prefix_cache,
        };
        let rec = if a.early_stop {
            let (rec, why, resolved) = sonde_llm::numerics::capture_early_stop(&opts, &refs, &overrides)
                .await
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            if why.is_some() {
                let kept = rec.streams.len();
                for r in &mut refs {
                    r.streams.truncate(kept);
                }
                overrides = resolved;
                early_stopped = why;
            }
            rec
        } else {
            sonde_llm::numerics::capture(&opts).await.map_err(|e| anyhow::anyhow!("{e}"))?
        };
        if let Some(save_path) = &a.save_ref {
            if early_stopped.is_some() {
                eprintln!("note: early-stopped after {} streams; omitting partial --save-ref", rec.streams.len());
            } else {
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
        }
        rec
    };

    if refs.is_empty() {
        return Ok(0);
    }

    let report = sonde_llm::numerics::evaluate(&refs, &record, &overrides).map_err(sonde_llm::schema::config_err)?;
    print!("{}", report.format_summary());
    if let Some(why) = &early_stopped {
        println!("note: {why}");
    }
    if let Some(out) = &a.json_out {
        write_json(out, &report)?;
    }
    Ok(match report.verdict {
        sonde_llm::numerics::Verdict::WithinFloor => 0,
        sonde_llm::numerics::Verdict::Shift => 1,
    })
}

pub(super) async fn run_identity(cmd: IdentityCmd) -> anyhow::Result<i32> {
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
#[allow(clippy::too_many_arguments)]
async fn kl_record(
    target: &Target,
    corpus: Option<&sonde_llm::kl::sampled::SampledCorpus>,
    preset: sonde_llm::kl::CorpusPreset,
    top_logprobs: u32,
    tags: KlTags,
    budget: Option<f64>,
    prefer: Option<&str>,
    concurrency: usize,
) -> anyhow::Result<Result<sonde_llm::kl::Record, i32>> {
    let KlTags { label, image_digest, checkpoint_id } = tags;
    use sonde_llm::schema::config_err;
    if top_logprobs < sonde_llm::kl::MIN_TOP_LOGPROBS {
        return Err(config_err(format!("--top-logprobs must be at least {}", sonde_llm::kl::MIN_TOP_LOGPROBS)));
    }
    if concurrency == 0 {
        return Err(config_err("--concurrency must be at least 1"));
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
        Some(c) => {
            sonde_llm::kl::record_sampled_concurrent(&ctx, c, top_logprobs, label, image_digest, concurrency).await?
        }
        None => {
            sonde_llm::kl::record_preset_concurrent(
                &ctx,
                preset,
                top_logprobs,
                label,
                image_digest,
                prefer,
                concurrency,
            )
            .await?
        }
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

fn kl_finish(
    cmp: &sonde_llm::kl::Comparison,
    json_out: Option<PathBuf>,
    #[cfg(feature = "render")] card_out: Option<PathBuf>,
    #[cfg(feature = "render")] credits: &[sonde_llm::bench::receipt::Credit],
    strict: bool,
) -> anyhow::Result<i32> {
    print!("{}", cmp.terminal());
    if let Some(path) = json_out {
        sonde_llm::kl::io::write(&path, cmp)?;
    }
    #[cfg(feature = "render")]
    if let Some(path) = card_out {
        let png = sonde_llm::render::kl_card::png_with_credits(cmp, credits)?;
        if sonde_llm::session::is_raw(cmp.text_tier) {
            hygiene::write_private(&path, &png)?;
            println!("card: the --card-out file");
        } else {
            write_rendered(&path, &png)?;
            println!("card: {}", path.display());
        }
    }
    Ok(match cmp.status {
        Status::Fail => 1,
        Status::Warn if strict => 1,
        _ => 0,
    })
}

pub(super) async fn run_kl(cmd: KlCmd) -> anyhow::Result<i32> {
    use sonde_llm::kl::io::{read_record, write};
    use sonde_llm::kl::{Thresholds, compare, sampled};
    use sonde_llm::schema::config_err;
    match cmd {
        KlCmd::Sample {
            base_url,
            model,
            api_key_env,
            profile,
            out,
            dump_prompts,
            prompts,
            depths,
            per,
            max_tokens,
            thinking,
            no_thinking,
            code_files,
            prose_files,
            concurrency,
            budget,
        } => {
            let thinking_mode = match (thinking, no_thinking) {
                (true, _) => Some(true),
                (_, true) => Some(false),
                _ => None,
            };
            if let Some(dump_path) = dump_prompts {
                let manifest = sampled::builtin_suite_manifest(thinking_mode);
                write_json(&dump_path, &manifest)?;
                let count = manifest["prompts"].as_array().map_or(0, Vec::len);
                println!("wrote {count} built-in chat-templated prompts to {}", dump_path.display());
                return Ok(0);
            }
            let target = Target {
                base_url: base_url.ok_or_else(|| config_err("--base-url is required unless --dump-prompts is set"))?,
                model,
                api_key_env,
                profile,
            };
            let out = out.ok_or_else(|| config_err("--out is required unless --dump-prompts is set"))?;
            let use_depth_plan =
                !depths.is_empty() || per.is_some() || !code_files.is_empty() || !prose_files.is_empty();
            let (tier, prompts, effective_depths, effective_per) =
                match prompts.as_deref().map(sampled::load_prompts).transpose().map_err(config_err)? {
                    Some((tier, prompts)) => (tier, prompts, Vec::new(), 2),
                    None if use_depth_plan => (
                        None,
                        Vec::new(),
                        if depths.is_empty() { vec![16_000, 64_000] } else { depths },
                        per.unwrap_or(2),
                    ),
                    None => (None, sampled::builtin_suite(thinking_mode), Vec::new(), 2),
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
            let default_conc = if effective_depths.iter().any(|&d| d >= 16_000) { 1 } else { 4 };
            let eff_conc = concurrency.unwrap_or(default_conc);
            if eff_conc == 0 {
                return Err(config_err("--concurrency must be at least 1"));
            }
            let opts = sampled::SampleOptions {
                depths: effective_depths,
                per: effective_per,
                max_tokens,
                thinking,
                code_files,
                prose_files,
                prompts,
                tier,
                concurrency: eff_conc,
            };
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
        KlCmd::Record { target, out, corpus, corpus_preset, top_logprobs, tags, concurrency, budget } => {
            let loaded = corpus.as_deref().map(sampled::load_corpus).transpose().map_err(config_err)?;
            let tier = loaded.as_ref().and_then(|c| c.text_tier);
            kl_private_outputs(tier, &[("--out", Some(&out))])?;
            let profile = load_profile(&target.profile, target.model.as_deref())?;
            kl_raw_endpoint_allowed(tier, profile.as_ref(), &target.base_url)?;
            let r =
                match kl_record(&target, loaded.as_ref(), corpus_preset, top_logprobs, tags, budget, None, concurrency)
                    .await?
                {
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
            let loaded = corpus.as_deref().map(sampled::load_corpus).transpose().map_err(config_err)?;
            match reference {
                Some(ref_path) => {
                    let r = read_record(&ref_path).map_err(config_err)?;
                    let b = sonde_llm::kl::export::export(&r, loaded.as_ref())
                        .map_err(|e| config_err(format!("{}: {e}", ref_path.display())))?;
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
                None => {
                    let c = loaded.ok_or_else(|| config_err("pass --ref or --corpus"))?;
                    let b = sonde_llm::kl::export::export_corpus(&c).map_err(config_err)?;
                    kl_private_outputs(b.text_tier, &[("--out", Some(&out))])?;
                    write_json(&out, &b)?;
                    for it in &b.items {
                        println!(
                            "{:16} {:12} {:>6} tokens, {:>5} scored (from {})",
                            it.id,
                            it.category,
                            it.token_ids.len(),
                            it.scored_len,
                            it.scored_from
                        );
                    }
                    let (file, corpus) = kl_shown(b.text_tier, "--out", &out, &b.corpus_sha256);
                    println!(
                        "{} items, corpus {corpus} ({}), {} -> {}",
                        b.items.len(),
                        b.corpus_hash,
                        b.schema,
                        b.record_schema
                    );
                    println!("bundle: {file}");
                    Ok(0)
                }
            }
        }
        KlCmd::Compare {
            reference,
            candidate,
            limits,
            json_out,
            #[cfg(feature = "render")]
            card_out,
            credit,
            strict,
        } => {
            let credits = load_credits(&credit, None, None)?;
            let _ = &credits;
            let (r, c) = (read_record(&reference).map_err(config_err)?, read_record(&candidate).map_err(config_err)?);
            let cmp = compare(&r, &c, limits.into()).map_err(config_err)?;
            #[cfg(feature = "render")]
            kl_private_outputs(
                cmp.text_tier,
                &[("--json-out", json_out.as_deref()), ("--card-out", card_out.as_deref())],
            )?;
            #[cfg(not(feature = "render"))]
            kl_private_outputs(cmp.text_tier, &[("--json-out", json_out.as_deref())])?;
            kl_finish(
                &cmp,
                json_out,
                #[cfg(feature = "render")]
                card_out,
                #[cfg(feature = "render")]
                &credits,
                strict,
            )
        }
        KlCmd::Score {
            reference,
            target,
            corpus,
            out,
            tags,
            limits,
            json_out,
            #[cfg(feature = "render")]
            card_out,
            credit,
            strict,
            early_stop,
            early_stop_alpha,
            concurrency,
            budget,
        } => {
            let profile_path = resolve_profile_path(&target.profile).map(|(p, _)| p);
            let credits = load_credits(&credit, None, profile_path.as_deref())?;
            let _ = &credits;
            let r = read_record(&reference).map_err(config_err)?;
            let loaded = corpus.as_deref().map(sampled::load_corpus).transpose().map_err(config_err)?;
            // Auto-detect built-in corpus preset (`standard` or `extended`) from the reference record when --corpus is absent.
            let detected_preset = match loaded.as_ref() {
                None => sonde_llm::kl::preset_for_sha256(&r.corpus_sha256),
                Some(_) => None,
            };
            let expected_sha = match loaded.as_ref() {
                Some(c) => c.corpus_sha256.clone(),
                None => detected_preset.map_or_else(
                    || sonde_llm::kl::preset_sha256(sonde_llm::kl::CorpusPreset::default()),
                    sonde_llm::kl::preset_sha256,
                ),
            };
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
            #[cfg(feature = "render")]
            kl_private_outputs(
                tier,
                &[("--out", out.as_deref()), ("--json-out", json_out.as_deref()), ("--card-out", card_out.as_deref())],
            )?;
            #[cfg(not(feature = "render"))]
            kl_private_outputs(tier, &[("--out", out.as_deref()), ("--json-out", json_out.as_deref())])?;
            let profile = load_profile(&target.profile, target.model.as_deref())?;
            kl_raw_endpoint_allowed(tier, profile.as_ref(), &target.base_url)?;
            let t: Thresholds = limits.into();
            t.validate().map_err(config_err)?;
            let preset = detected_preset.unwrap_or_default();
            if early_stop {
                if !t.is_judged() {
                    return Err(config_err("--early-stop requires --max-kl, --min-top1, --max-tv, or --max-cvar1-tv"));
                }
                if !(early_stop_alpha.is_finite() && early_stop_alpha > 0.0 && early_stop_alpha <= 0.5) {
                    return Err(config_err(format!("--early-stop-alpha must be in (0, 0.5], got {early_stop_alpha}")));
                }
                let KlTags { label, image_digest, checkpoint_id } = tags;
                if let Some(d) = image_digest.as_deref().filter(|d| !sonde_llm::release::is_digest(d)) {
                    return Err(config_err(format!("--image-digest {d} is not sha256:<64 hex>")));
                }
                let started = Instant::now();
                let default_budget = if loaded.is_some() { 1800.0 } else { 600.0 };
                let (ctx, discovery) =
                    context(&target, profile, Deadline::after(budget.unwrap_or(default_budget))).await?;
                let Some(ctx) = ctx else {
                    let report =
                        GateReport::new("kl score", vec![discovery], started.elapsed().as_secs_f64(), false, None);
                    print!("{}", report.terminal());
                    return Ok(1);
                };
                let cfg = sonde_llm::kl::EarlyStopConfig { alpha: early_stop_alpha, ..Default::default() };
                let mut outcome = match sonde_llm::kl::score_early_stop(
                    &ctx,
                    &r,
                    loaded.as_ref(),
                    preset,
                    label,
                    image_digest,
                    t,
                    cfg,
                )
                .await?
                {
                    Ok(o) => o,
                    Err(reason) => {
                        eprintln!("FAIL: kl score: {reason}");
                        return Ok(1);
                    }
                };
                if checkpoint_id.is_some() {
                    outcome.record.producer.get_or_insert_default().checkpoint = checkpoint_id.clone();
                    outcome.comparison.candidate_producer = outcome.record.producer.clone();
                }
                if let Some(path) = out {
                    if outcome.stopped_early {
                        eprintln!(
                            "note: early-stopped after {}/{} items; omitting partial --out record",
                            outcome.items_scored, outcome.total_items
                        );
                    } else {
                        write(&path, &outcome.record)?;
                    }
                }
                return kl_finish(
                    &outcome.comparison,
                    json_out,
                    #[cfg(feature = "render")]
                    card_out,
                    #[cfg(feature = "render")]
                    &credits,
                    strict,
                );
            }
            let c = match kl_record(
                &target,
                loaded.as_ref(),
                preset,
                r.top_logprobs,
                tags,
                budget,
                Some(&r.method),
                concurrency,
            )
            .await?
            {
                Ok(c) => c,
                Err(code) => return Ok(code),
            };
            if let Some(path) = out {
                write(&path, &c)?;
            }
            let cmp = compare(&r, &c, t).map_err(config_err)?;
            kl_finish(
                &cmp,
                json_out,
                #[cfg(feature = "render")]
                card_out,
                #[cfg(feature = "render")]
                &credits,
                strict,
            )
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
        KlCmd::Select {
            reference,
            candidates,
            top,
            fraction,
            stratified,
            corpus,
            corpus_out,
            json_out,
            markdown_out,
        } => {
            let r = read_record(&reference).map_err(config_err)?;
            let mut cands = Vec::with_capacity(candidates.len());
            for path in &candidates {
                let rec = read_record(path).map_err(config_err)?;
                let label = path.file_stem().and_then(|s| s.to_str()).unwrap_or("cand").to_string();
                cands.push((label, rec));
            }
            let report = sonde_llm::kl::select::select_from_records(&r, &cands, top, fraction, stratified)
                .map_err(config_err)?;
            kl_private_outputs(
                report.text_tier,
                &[
                    ("--corpus-out", corpus_out.as_deref()),
                    ("--json-out", json_out.as_deref()),
                    ("--markdown-out", markdown_out.as_deref()),
                ],
            )?;
            let pruned = if let Some(ref cpath) = corpus {
                let loaded = sampled::load_corpus(cpath).map_err(config_err)?;
                let _ = sonde_llm::kl::same_tier(report.text_tier, loaded.text_tier, "--corpus").map_err(config_err)?;
                if loaded.corpus_sha256 != r.corpus_sha256 {
                    return Err(config_err(format!(
                        "{}: corpus {} does not match reference {}",
                        cpath.display(),
                        loaded.corpus_sha256,
                        r.corpus_sha256
                    )));
                }
                Some(sonde_llm::kl::select::prune_corpus(&loaded, &report.selected_ids).map_err(config_err)?)
            } else {
                None
            };
            let md = report.markdown();
            if sonde_llm::session::is_raw(report.text_tier) {
                println!(
                    "kl select: {}/{} items selected (G={:.3} vs random {:.3}), raw tier: report goes only to output files",
                    report.selected_items, report.total_items, report.selected.g_relative, report.random_g_at_k
                );
            } else {
                print!("{md}");
            }
            if let (Some(pruned), Some(path)) = (pruned, corpus_out) {
                write(&path, &pruned)?;
                println!("pruned corpus: {} ({})", path.display(), pruned.corpus_sha256);
            }
            if let Some(path) = markdown_out {
                if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
                    std::fs::create_dir_all(dir)?;
                }
                std::fs::write(path, &md)?;
            }
            if let Some(path) = json_out {
                write(&path, &report)?;
            }
            Ok(0)
        }
    }
}
