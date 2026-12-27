//! Session corpus and replay CLI handlers.

use std::path::{Path, PathBuf};

use clap::Subcommand;
use sonde_llm::http::Deadline;
use sonde_llm::hygiene;

use super::{Target, context, load_profile};

#[derive(Subcommand)]
pub(crate) enum SessionCmd {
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
pub(crate) enum ReplayCmd {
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
pub(super) fn run_session(cmd: SessionCmd) -> anyhow::Result<i32> {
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
pub(super) fn run_replay_pair(cmd: ReplayCmd) -> anyhow::Result<i32> {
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
pub(super) async fn run_replay(cmd: ReplayCmd) -> anyhow::Result<i32> {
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
