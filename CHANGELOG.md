# Changelog

All notable changes to `sonde-llm` are documented in this file.
Each release section is extracted automatically by `.github/workflows/release.yml` when publishing a `v*` tag.

## [v0.1.13]

### Added
- **Mid-JSON abort & repetition loop probe (`tools-repetitive-write`, `N08`):** Prompts for a multi-section JSON tool call and fails on mid-JSON truncation, finish-reason anomalies, or verbatim repetition loops inside tool arguments.
- **`WARN` gate waivers (`--waive`):** Extends `--waive <sha256>:<check> --reason "..."` to accept both `FAIL` and `WARN` rows with status-bound sidecar entries (`status: "warn"` vs legacy `"fail"`, so a `WARN` waiver can never swallow a `FAIL`). Cards render `Gates WARN, waived`; Markdown and history tables render `WARN, waived: <reason>`.
- **Zero-GPU `qualify --numerics-cand <CAPTURE_JSON>` reuse:** Stamps `image_digest` on `CaptureRecord` and lets `qualify` re-evaluate an existing candidate capture offline in ~50 ms instead of rebooting or re-capturing, refusing digest mismatches against `--image-digest`.

### Fixed
- **Swap-in & headroom-aware `cliff/host-memory`:** Reads `/proc/vmstat` `pswpin` alongside `/proc/meminfo` in one round-trip. Under default `swap_warn_mib`, idle post-reboot cold-page reclaim (`<= 512 MiB` swap growth, `pswpin_delta == 0`, free RAM `>= max(4 GiB, 2 * min_host_available_mib)`) passes while recording exact `swap_grew_mib` and `pswpin_delta`; active swap-ins, thrashing (`pswpin_delta >= 1024`), tight RAM, `> 512 MiB` swap growth, or explicit `swap_warn_mib` still warn/fail.
- **Upfront `numerics` bounds & integer-flip ceiling:** Resolves and prints active `numerics` bounds at `t = 0s` before GPU work in both `qualify` and `numerics`, warning loudly when multiple `--numerics-ref` files are token-identical (`default_floor_identical_refs`). Uses an exact integer-flip ceiling (`flips <= ceil((1 - min_top1_pct/100) * positions)`) in `numerics::evaluate` so sub-1-token rounding on shorter captures does not false-`SHIFT`.

**Full Changelog**: https://github.com/adrienbrault/sonde-llm/compare/v0.1.12...v0.1.13

## [v0.1.12]

### Fixed
- **Mathematically sound top-k Total Variation bounds (`[tv_lower, tv_upper]`):** Replaces the `v0.1.11` union-support TV formula (which could overestimate TV when top-k membership turned over) with exact tight `[tv_lower, tv_upper]` bounds over `S = P_k ∩ Q_k`, `A = P_k \ Q_k`, and `B = Q_k \ P_k` using `k`-th-probability tail caps (`O_max = O_S + min(p_rest + min(C_A, q_rest), q_rest + min(C_B, p_rest))`, `tv_upper = 1 - O_S`). Exposes `mean_tv_upper`, `cvar10_tv_upper`, and `cvar1_tv_upper` alongside `mean_tv`, `cvar10_tv`, `cvar1_tv`, and interval width `mean_tv_tail_bound = mean_tv_upper - mean_tv`, verified by randomized full-vocabulary property tests across `k ∈ {5, 10, 20, 50, 100, 200}`.
- **Uncertainty-aware `--max-tv` / `--max-cvar1-tv` gating:** `kl compare` / `kl score` now distinguish certified `PASS` (`upper <= limit`), proven `FAIL` (`lower > limit`, also the sole condition for `--early-stop`), and inconclusive `WARN` (`lower <= limit < upper`, blocking `--strict`, `Receipt::unpublishable_waiving`, and `verdict` `class kernel` `PASS`). Terminal output, Markdown tables, and dark PNG fidelity cards display the `[lower..upper]` interval whenever truncation uncertainty is >= 0.05 pp.
- **Reference identity pinning in `kl diff`:** Persists a canonical `reference_record_sha256` fingerprint of the reference distributions (`Record::distributions_sha256`) on every `Comparison`, and hard-refuses `kl diff` when `reference_record_sha256`, `reference_model`, or `reference_image_digest` differ between reports.
- **KL logprob validation:** Rejects non-finite, materially positive (`> 1e-4`), or super-unit (`sum > 1.02`) logprobs in `kl compare` and `distribution()` instead of normalizing corrupt records.
- **Preserved-continuation semantics:** Splits `preserved_items` into `greedy_preserved_items` (zero top-1 flips across `scored_items`) and `confidence_preserved_items` / `confidence_assessed_items` (only items with at least one `>= 1 nat` margin-confident position; items with zero eligible positions report as unassessed rather than preserved).
- **Clippy & README quickstart:** Fixes Rust 1.101 `clippy::unnecessary_lazy_evaluations` in `src/kl/mod.rs` and updates the `README.md` 60-second quickstart so `base.json` / `cand.json` are created before `sonde-llm compare`.

**Full Changelog**: https://github.com/adrienbrault/sonde-llm/compare/v0.1.11...v0.1.12

## [v0.1.11]

### Added
- **Bounded & tail-aware fidelity metrics in `kl compare` / `kl score` (zero extra GPU work):**
  - `mean_tv`, `cvar10_tv`, `cvar1_tv` (exact `O(n)` worst 10 % / 1 % tail Total Variation), and `answer_nats` (`mean_item sum_t -ln max(1 - TV_t, 1e-6)`), computed directly from existing `kl record` JSONs alongside KL.
  - Explicit top-k `mean_retained_mass` and tight truncation bound `mean_tv_tail_bound` (`mean min(p_rest, q_rest)`, guaranteeing `TV_lower <= TV_exact <= TV_lower + tail_bound`), free of KL's `FLOOR = 1e-10` spike.
  - **Margin-confident flips & preserved continuations:** `margin_conf_positions`, `margin_conf_flips`, and `margin_conf_flip_rate` at `ln(p1 / p2) >= 1.0 nat` (`p1 / p2 >= e`) alongside `p >= 0.90` flips, plus `preserved_items / scored_items` (sequences with zero `>= 1 nat` flips).
  - **Deterministic item-level bootstrap SE:** 200 SplitMix64 item resamples (`bootstrap_se`) on `mean_kl`, `mean_tv`, `cvar10_tv`, and `cvar1_tv`, shown inline as `±` in `kl` terminal output.
- **TV/CVaR gates & early stopping:**
  - `--max-tv` and `--max-cvar1-tv` on `kl compare` / `kl score` (and `--kl-max-tv` / `--kl-max-cvar1-tv` on `qualify --kl-ref`).
  - `kl score --early-stop` supports anytime-valid `BettingEProcess::upper_rate` on `mean_tv` plus exact deterministic cumulative-TV and worst-`k_full` CVaR 1 % early aborts, with Bonferroni `alpha` splitting across active e-processes.
  - Enforced in `Receipt::unpublishable_waiving` and `verdict` (`fidelity_blocker`), rejecting missing or out-of-range TV/CVaR values when thresholds are declared.
- **Diffs, fidelity cards & docs:** `kl diff` reports TV / CVaR 10 % / CVaR 1 % percentage-point deltas and validates TV ranges; 1600×900 dark PNG fidelity cards render `Total Variation (TV)` (`CVaR10` · `CVaR1`), `High-conf flips (≥1 nat)` + `preserved X/Y`, matching `Flips (≥1 nat)` domain rows, and `retained % (tail ≤ %)` in the subtitle; updated `skills/quant-card/SKILL.md` and `skills/serve-verify/SKILL.md`.

**Full Changelog**: https://github.com/adrienbrault/sonde-llm/compare/v0.1.10...v0.1.11

## [v0.1.10]

### Added
- **Fused single-boot `qualify --numerics-ref`:** Runs multi-stream decode-path KL checks right after `--kl-ref` and before `cliff`/full `bench`, automatically matching the first reference's stream count, batch size, depth, generation length, top-k, and seed unless overridden (`--numerics-streams`, `--numerics-batch-size`, `--numerics-depth-tokens`, `--numerics-gen-tokens`, `--numerics-seed`, `--numerics-reset-prefix-cache`, `--numerics-max-kl`, `--numerics-min-top1-pct`, `--numerics-min-median-fork`, `--numerics-no-early-stop`), saving `numerics.json` and `numerics-capture.json` for zero-boot offline `--cand` re-comparisons, and aborting early on `SHIFT`.
- **Opt-in `qualify` / `bench` compactness knobs (zero `workload.sha256` change when omitted):**
  - `--floor-max-tokens <N>` and independent `--floor-deep-max-tokens <N>` (`bench.floor_deep_max_tokens`), with `deep_context` reserving `floor_deep_max_tokens` and `floor-deep`/`floor-long` prefix reuse keyed on `CachedRampPrefix::max_words`.
  - `--floor-cycles <N>` (`bench.floor_cycles`, `1..=10000`) for balanced full prompt-set cycles on `floor@c*`, `sampled@c*`, and `floor-long@c*`.
  - `--prefill-decode-min-depth <DEPTH>` (`bench.prefill_decode_min_depth`, clamped to the deepest rung so max depth always decodes; `0` decodes every rung) to run shallow prefill rungs with `max_tokens=1` for pure TTFT.
- **Output flag aliases & engine telemetry parity:** Accepts `--json-out` / `--out` consistently across `measure`, `bench`, `qualify`, and `numerics`; adds `sglang:*` and `llamacpp:*` Prometheus metric aliases plus an engine capability matrix in `README.md`.

### Changed
- **Faster `qualify` with zero baseline break (Tier 1):**
  - Reuses `gate`'s validated `PASS` `live/image-ingest` result in `bench` for `receipt.vision` instead of sending a second cold+warm screenshot pair.
  - Switches `cliff/mixed-prefill` post-prefill recovery to event-driven frame notifications (`SendOpts::frames`), exiting as soon as all decode streams emit a post-prefill frame while frozen streams still wait out the full timeout.
  - Runs `live/stream-usage` concurrently inside Wave 3's `tokio::join!` while preserving canonical row order.
  - Reworks floor `--target-rse` to use exact per-prompt slot tracking (`Strata::nth_with_slot`), prompt-blocked within-prompt ANOVA RSE on Cycle 2+ maxed with matched-prompt cycle-mean RSE across every depth `2..=max_depth` (catching mid-cycle coherent drift), and cycle-aligned queue truncation on `K * lcm(L_c)` boundaries.
- **Faster dev & CI loops:** Tunes `[profile.dev]`, wires `cargo-nextest` in `scripts/qc.sh` and CI, consolidates live integration binaries into `tests/live.rs`, adds `justfile` workflows, and adds BuildKit cache mounts to `Dockerfile`.

### Fixed
- **Evidence integrity (5 false-positive loopholes closed):**
  - **`numerics`:** Rejects mismatched stream lengths (`ids`/`top`), stream index mismatches, empty `top_logprobs`, non-finite or positive (`> 1e-6`) raw logits, `top == 0`, mismatched `seed`/`depth_tokens`, merges duplicate colliding `Token::Text` entries without double-counting, and propagates batch-0 errors in `capture_early_stop`; fixes 0-fork short-generation false `SHIFT`.
  - **`kl diff` & `kl score --early-stop`:** Rejects `top_logprobs == 0`, `positions == 0`, `uncovered > 0`, mismatched total or per-category `positions`, and out-of-range metrics; draws a fresh per-run permutation seed via `getrandom` and stamps `partial:...` on early-stopped `comparison.corpus_sha256`.
  - **`kl compare`:** Rejects `top_logprobs == 0` and returns `None` from `distribution` on `k == 0` or empty distributions.
  - **`qualify --continue-on-gate-fail` & `Receipt::unpublishable_waiving`:** Never exits `0` or yields a publishable receipt after fused `--kl-ref` or `--numerics-ref` failures; records `kl/kl` and `numerics/numerics` (`N12`) rows in `gate.json`; rejects `--kl-ref` + bare `--kl-report` name collisions upfront; preserves valid external exact-KL (`exact_vocab: true`) reports while recomputing KL bounds and thresholds rather than trusting a `"PASS"` label.
  - **`compare --kl`:** Supports `.json.gz`, validates native `sonde-llm/*` reports via `read_comparison`, rejects contradicting `candidate_image_digest` / `image_digest`, and refuses 0-position or uncovered reports instead of rendering lossless `KL 0.0000`.
- **Security & adaptive floors:** Rejects `..` path segments in `anthropic.path`, contains auto-discovered CWD profile paths within `base_dir`, and raises `ceiling@c*` `--target-rse` minimum rounds from 2 to 3.

**Full Changelog**: https://github.com/adrienbrault/sonde-llm/compare/v0.1.9...v0.1.10

## [v0.1.9]

### Fixed
- **Autoregressive `numerics` math:** Preserves candidate-only top-k probability mass on the `(ref_top + tail)` simplex in `position_kl`, and right-censors non-forking streams at `max_tokens` in `median_fork` so 15/16 exact streams + 1 early fork no longer fail as `SHIFT`.
- **Paired `verdict` guards:** Keeps `auto_step` (automatic `telemetry.step_ms`) distinct from explicit `--metric step-ms` so `class identical` acceptance regressions past the shape margin and unsettled acceptance checks still block `PASS`; passes observed pass `clocks` instead of raw `concurrency` to `count_excess` so batched high-concurrency stalls (`c16+`) are not masked.
- **Benchmark `measure` accuracy:** Stops overcounting background decode steps across warm-append reps, voids `kl_ok` when contention logprobs are unverified (`kl_checked == 0`), disables `--target-rse` under `class numerics`, and raises adaptive `--target-rse` minimum samples from 2 to 3.
- **Anytime-valid `kl score --early-stop`:** Applies a deterministic corpus-seeded Fisher-Yates shuffle with centered Hájek token weights and finite-population without-replacement boundary updates (`BettingEProcess::with_population_size` + `observe_weighted`), splits `alpha / 2` across simultaneous `--max-kl` and `--min-top1` thresholds, and prefixes truncated record hashes with `partial:<scored>/<total>:`.
- **G-theory & `compare`:** Removes `1e-6` rounding on ANOVA variance components so sub-`1e-6` KL variances no longer truncate to `0.0`, fixes OLS residual degrees of freedom (`m - 2`, falling back to `snr = beta` at `m == 2`), adds a `<5` arm in-sample overfitting warning, restricts `compare` G-theory reliability to `decode.*` rows, and pins a verified SHA-384 SRI hash (`crossorigin="anonymous"`) on the ECharts CDN script.
- **Security & parsers:** Refuses non-relative or cross-origin `anthropic.path` values in `TargetProfile::validate` and `Client::open_with`; refuses `telemetry.metrics_url` in implicitly auto-discovered `./sonde-llm.yaml` profiles; fixes a UTF-8 char-boundary panic on `\<non-ASCII>` escapes in `boot-audit` and structurally redacts credentials inside Python constructor call arguments; refuses `preflight::served_flags` when a launcher has unserved branches; requires non-empty `target` on Docker `--mount type=bind`.
- **CLI, profiler & cards:** Rejects `release bake --ssh-host` with guidance to use `--docker-host ssh://<host>` or `--docker-context`; guards non-finite timeouts and passes `--inputs=<val>` in `pyjudge` so negative inputs are not parsed as flags; rebases epoch-microsecond timestamps in `profile reduce` before interval math; removes a duplicate `## Credits` block in `quant-card` READMEs.

### Changed
- **Release notes & skills:** Adds `CHANGELOG.md` and wires `.github/workflows/release.yml` to publish each tag's changelog section automatically; updates all 5 skill playbooks (`serve-optimize`, `serve-qualify`, `quant-card`, `serve-verify`, `serve-release`) with `v0.1.8`–`v0.1.9` flags and a CPU-only pre-GPU gate before kernel/patch GPU runs.

**Full Changelog**: https://github.com/adrienbrault/sonde-llm/compare/v0.1.8...v0.1.9

## [v0.1.8]

Includes all changes since `v0.1.6` (including `v0.1.7`).

### Added
- **Multi-stream `floor-deep@c*` (`--floor-deep-concurrency` / `bench.floor_deep_concurrency`):** Measures concurrent decode at depth (e.g. `1,8` or `1,16`) by reusing the prefill ramp's cached prefix with zero extra cold prefill. Preserves the default single-stream `[1]` workload hash bit-for-bit, and wires `floor-deep@c*` into `--screen-first --screen-cells`, Markdown headline tables, `compare`, and `report.html` KPIs.
- **Adaptive `--target-rse` on floor & sampled cells:** Stops dispatching redundant requests on `floor@c*`, `sampled@c*`, `floor-deep@c*`, and `floor-long@c*` once clean requests meet `RSE <= target` (with category coverage, slot saturation, and zero-error guards).
- **Lazy & shared-prefix ceiling warm-up:** Warms prompt 0 before `ceiling@c1` and prompts `1..max` only before `ceiling@c{max}` so `--fail-fast-delta` aborts skip unused warm-up. Adds opt-in `--ceiling-shared-prefix` (`bench.ceiling_shared_prefix`) using a 75% shared code prefix + 25% distinct per-stream tails (~4x faster `ceiling@c{max}` warm-up while keeping full KV depth).

### Fixed
- **Release CI:** Builds `aarch64-apple-darwin` and `x86_64-apple-darwin` in parallel on `macos-15-intel` runners to prevent `macos-15` arm64 runner timeouts.
- **Test stability:** Replaces 30k-bucket mock `cache_salt` modulo hashing with 64-bit FNV-1a (eliminating ~14% birthday collisions in `check_live`), anchors the `?v=1#` cache-buster assertion in `ship` tests, and raises mock prefill delay in fused `qualify --kl-ref` tests.

**Full Changelog**: https://github.com/adrienbrault/sonde-llm/compare/v0.1.6...v0.1.8

## [v0.1.6]

### Added
- **Concurrent KL sampling & scoring:** Adds `--concurrency` to `kl sample` (default `4` on short/suite corpora, auto-`1` on `>=16K` depths, preserving item order and `corpus_sha256`) and `kl record` / `kl score`.
- **Adaptive noise-driven pass stopping (`--target-rse <FRAC>`):** Wired into `bench`, `qualify`, and `measure` to stop redundant passes once clean passes reach `RSE <= target` while keeping full pass counts on high-variance cells.
- **Fused single-boot `qualify --kl-ref`:** Runs `kl score --early-stop` immediately after `--screen-first`, writes `kl.json`, attaches KL summary fields into `qualify.json`, and aborts before long benchmark phases if KL thresholds fail (`--kl-corpus`, `--kl-max-kl`, `--kl-min-top1`).
- **`numerics --early-stop`:** Batch-by-batch priming and autoregressive decoding with deterministic and severe-shift early abort.

### Changed
- **Faster builds & local QC:** Switches release profile to thin LTO with `codegen-units = 4` and runs `scripts/qc.sh` hygiene on the debug binary.

**Full Changelog**: https://github.com/adrienbrault/sonde-llm/compare/v0.1.5...v0.1.6

## [v0.1.5]

Includes all changes since `v0.1.2` (including `v0.1.3` and `v0.1.4`).

### Added
- **Generalizability Theory (`kl select`, `kl table`, `compare`):** Two-way crossed random-effects ANOVA (`var_arm`, `var_item`, `var_residual`, relative $G$, absolute $\Phi$, D-study $n(G \ge 0.90)$) and greedy signal-informed item selection with SHA-verified `SampledCorpus` pruning.
- **Anytime-valid KL early stopping (`kl score --early-stop [--early-stop-alpha]`):** Empirical-Bernstein betting e-process combined with deterministic cumulative fail-fast bounds so failing candidates abort early while passing candidates still score the full corpus.
- **KL & reasoning diagnostics:** Default 14-item chat-templated `sampled/v2` suite (`--dump-prompts`, `--no-thinking`/`--thinking`), upgraded non-self-referential `extended` default corpus, `pos 1..5` startup buckets (isolating missing-BOS regressions), hesitation-marker KL drift (`HesitationStats`), CoT length/hesitation inflation (`ReasoningDrift`), and ragged mixed-length/mixed-entropy distractors in `N23` `greedy-repeat`.
- **Kineto multi-stream simulator (`profile what-if`):** Separates exposed critical-path kernel time from overlapped multi-stream execution, tracks explicit `cudaEventRecord` → `cudaStreamWaitEvent` causal edges, detects cross-stream launch-queue / SM starvation, models `--scale`/`--delta` perturbations, and emits ranked Amdahl optimization targets (`--targets-out`).
- **Qualify ergonomics:** Live `%` deltas against `--baseline`, `--fail-fast-delta <PCT>` early abort (exit 3), default `>=32k` prefill rung in `--screen-first`, `--continue-on-gate-fail`, per-phase timing breakdown (`phase_timings_s`), and parallel independent live probes.
- **Static preflight & cards:** Adds SGLang and `llama-server` (`llama.cpp`) launcher analysis alongside vLLM and TabbyAPI; adds a provenance disclosure strip on recipe PNG cards (sampling regime, depth, speculative tok/step, reasoning, vision, KL) and cache-buster query hashes on shipped SVGs.

### Fixed & Changed
- **Binary size (−47%):** Drops `charming` and `ruff_python_*` in favor of pure-Rust parsers and ECharts JSON builders, subsets embedded `DejaVuSans`, and shrinks release binaries from ~30 MB to ~16 MB.
- **`profile`:** Rebases Unix-epoch microsecond timestamps to `0` before sweep-line arithmetic (preventing sub-0.25 µs float ULP loss) and scales `--steps` by trace count for multi-rank traces.
- **Sandbox & process isolation:** Adds `ResourceLimits::max_memory` (64 MiB) and Unix `RLIMIT_DATA` / Linux `RLIMIT_AS` (512 MiB) plus tiered thread stacks in `pyjudge`; drains `release ship --card-cmd` stderr concurrently in a dedicated Unix process group.
- **Parsers & KL:** Returns `Option<f64>` from `kl_divergence` (counting non-finite positions as uncovered rather than `0.0`); unifies Markdown code-fence parsers behind one CommonMark `FenceState`; keeps `stop_token_ids` and `max_tokens` out of credential redaction.
- **Release CI:** Runs macOS builds on `macos-15-intel` with host-arch-aware verification to avoid arm64 runner queue timeouts.

**Full Changelog**: https://github.com/adrienbrault/sonde-llm/compare/v0.1.2...v0.1.5

## [v0.1.2]

Includes all changes since `v0.1.0` (including `v0.1.1`).

### Added
- **`check` (`N12` `sampling-sanity`):** Verifies greedy (`temperature=0`) repeatability, non-degenerate diversity at `temperature=1.0, top_p=0.95`, and `seed=42` behavior.
- **`numerics`:** Splits `pos 0` (prefill logit parity) from `pos 1..N` (decode rollout) in terminal and JSON output; adds `--reset-prefix-cache` (`POST /reset_prefix_cache` before priming).
- **`profile reduce` / `profile diff`:** Adds interval-union GPU wall span, active time, GPU utilization %, idle gaps (ms and ms/step), DtoH memcpy sync counts, multi-rank skew, stdin (`-`) and directory inputs, and `--out` / `--markdown` aliases.
- **`release promote --no-rollback`:** Restores image and manifest pins byte-for-byte on failure without restarting the serving unit (`rolled-back-no-restart`).
- **`bench diff`:** Surfaces a banner when compared receipts used different sampling regimes.

### Fixed & Hardened
- **Security:** Refuses `telemetry.command_prefix` in implicitly auto-discovered `./sonde-llm.yaml` profiles unless `--profile` is passed explicitly; skips `--card-cmd` execution under `release ship --check`; redacts nested credential keys in `boot-audit` dicts; adds `sanitize_json_value` on staged `publish.json`; widens `hygiene` secret matching.
- **Benchmarking & stats:** Fixes warm-append contention pre-caching its own timed suffixes; fixes `auto_step` frame-flag fallback and rejects multi-shape `--metric engine-step-ms`; fixes `verdict` Markdown table column count and `run` honoring `correctness_failed`; calibrates `Rule::inboot` alpha-look tables; preserves `0.0` KL/agreement values in `compare`; aligns `scripts/kl_score.py` rescaling with Rust `kl_divergence`.
- **Publishing & rendering:** Ships waived receipts cleanly; fixes `reasoning` prefix-append check; improves `quant-card` label clearance; hardens Markdown escaping.
- **CI & builds:** Shards CI tests across 6 parallel jobs with `mold` and build caching, enables `TCP_NODELAY` on mock SSE listeners, and gates `release.yml` to `v*` tags.

**Full Changelog**: https://github.com/adrienbrault/sonde-llm/compare/v0.1.0...v0.1.2

## [v0.1.0]

Initial public release of `sonde-llm`: a static Rust verification, fidelity, paired A/B benchmarking, and zero-drift release CLI for OpenAI-compatible `/v1` LLM servers.

### Highlights
- **Zero-config `/v1` verification (`check`, `cliff`, `gate`):** Contract probes mapped to `N01`–`N24` (`NEEDS.md`) covering vision, multi-turn prefix caching, tool calling (including literal `</think>` / `<tool_call>` delimiters), reasoning round-tripping, speculative stop sequences, `/v1/messages` compatibility, and concurrent prefill/decode contention.
- **Benchmarking & visual reports (`bench`, `qualify`, `compare`, `render`, `quant-card`):** Quick and full qualification sweeps with dark/light SVG and 1600×900 PNG cards (`resvg`), interactive dark-mode ECharts HTML comparison reports, DRAM roofline ratios, attribution credits (`recipe credit` / `--credit`), and Hugging Face quant model cards.
- **Logit & autoregressive fidelity (`kl`, `identity`, `numerics`):** Teacher-forced top-k forward KL, high-confidence flip rates (`p >= 0.90`), greedy token-by-token divergence, and multi-stream autoregressive decode-path KL.
- **Paired A/B statistics & lab orchestration (`measure`, `verdict`, `score`, `plan`, `experiment`, `session`, `replay`):** Group-sequential paired-t testing on log speed ratios, in-boot prefix reuse and arm toggling, static Bash AST launcher analysis (`preflight`), hardware telemetry (NVIDIA, ROCm, Apple Silicon), `boot-audit` (vLLM, TabbyAPI, oMLX), and digest-pinned Docker releases (`release bake`/`promote`/`publish`/`ship`).

**Full Changelog**: https://github.com/adrienbrault/sonde-llm/commits/v0.1.0
