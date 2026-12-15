# sonde-llm

![sonde-llm — deterministic serving loop for remote coding agents](docs/img/hero-card.png)

Qualify, gate, benchmark, and release self-hosted OpenAI-compatible LLM servers — built for optimizing multiple models across multiple remote GPU boxes, mostly driven by coding agents like Claude Code.

Works against **vLLM**, **SGLang**, **TabbyAPI**, **llama.cpp**, or any OpenAI-compatible `/v1` endpoint (plus optional Anthropic `/v1/messages` checks).

## Why it exists

When you tune several self-hosted models across remote machines with coding agents in the loop, the same failure modes keep burning hours:

- **Synthetic benchmarks miss what breaks real agents** — a server can pass `200 OK` and print great `tok/s` while silently missing prefix cache on turn 2, ignoring `reasoning_effort`, leaking literal `<tool_call>` / `</think>` tokens, truncating stop sequences under speculative decoding, choking on >16 screenshots, or freezing 8 active coding streams during one cold prefill.
- **Ad-hoc agent scripts drift across models and boxes** — left to themselves, coding agents rewrite slightly different Python probes and benchmark loops per model, call a `+3%` win off one noisy boot, or ship a kernel/quant tweak that quietly degraded output quality.
- **Remote releases and public recipes are easy to corrupt** — unpinned image tags, undocumented flag changes, hand-copied README numbers, and accidentally leaked hostnames or private paths.

`sonde-llm` gives both humans and coding agents one deterministic CLI (and [agent skills](#documentation)) for the whole loop: static `preflight` → live contract `gate` → paired `measure`/`verdict` and teacher-forced `kl` → fixed-work `bench` → digest-pinned `release` → receipt-driven `render` and `recipe lint`.

## What it checks

Every check maps to a documented serving failure mode in [NEEDS.md](NEEDS.md):

- **Agent contract (`N01–N13`, `N18`)**
  - Multi-turn screenshot history (`>32` images, cold and warm ingestion), prefix-cache reuse (`cached_tokens`), a short appended-turn TTFT over a cached prefix, and a KV tier that keeps prefixes across a restart (`--tier-seed`/`--tier-verify`)
  - `reasoning_effort` wiring, `reasoning_content` separation/round-trip, tool-call parsing (including literal `</think>` / `<tool_call>` delimiters), and Anthropic `/v1/messages` streaming
- **Correctness at speed and depth (`N12`, `N19`–`N23`)**
  - Stop-sequence truncation under speculative decoding and deep-context needle recall over cached prefixes
  - Greedy token-level `identity` diffs, cached-vs-cold output equivalence, and teacher-forced `kl` divergence (frozen or on-policy long-context corpora)
  - Opt-in concurrent behaviour probes (`--behaviour`): long exact counts beside churning requests, cached vs. cold follow-ups that resend generated token IDs, decode against the same server's teacher-forced prefill, and greedy output repeated alone then beside other streams, each beside its concurrency-1 control
- **Load cliffs and hardware health (`N14–N16`)**
  - Concurrent long-context throughput and cold-prefill contention beside active decode streams
  - Peak KV use, preemptions, VRAM headroom, host RAM, and ECC/Xid errors
- **Benchmarks and releases**
  - Floor/ceiling qualification receipts, prefix-cached prefill and decode-at-depth curves (`4K → full context`), and closed-loop concurrency sweeps
  - Paired sequential `measure`/`verdict` A/B tests, digest-pinned Docker releases with manifest binding, and receipt-driven SVG/PNG/Markdown rendering

## How it compares

Most LLM benchmark tools focus on load generation and latency/throughput reporting. `sonde-llm` is a **serving qualification, A/B verdict, and release harness** — it trades some load-testing flexibility for strict contract, correctness, and reproducibility gates.

| Tool | Primary job | Strengths | Gaps vs. `sonde-llm` |
|---|---|---|---|
| **`vllm bench serve`** / **`sglang.bench_serving`** | Engine-native load & throughput sweeps | Zero extra install; open-loop Poisson/burst arrival rates; direct engine integration. | Engine-specific; no agent-contract probes, KL/identity gates, hardware health checks, or release/recipe workflow. |
| **[GuideLLM](https://github.com/vllm-project/guidellm)** | Production SLA / SLO load testing | Rich traffic profiles (constant, Poisson, sweep, throughput), polished dashboards, broad ecosystem adoption. | Load generator first — no static launcher preflight, tool/thinking/cache contract gating, teacher-forced KL, or group-sequential A/B verdicts. |
| **[AIPerf](https://github.com/ai-dynamo/aiperf)** / **GenAI-Perf** | Enterprise / NIM & TRT-LLM benchmarking | Deep NVIDIA/DCGM telemetry, multimodal & multi-turn load profiles, Triton/Dynamo integration. | Heavier runtime; no agent-contract gate (`N01–N23`), greedy token-ID identity diffs, or digest-pinned recipe publishing. |
| **[BetterBench](https://github.com/GGZ14/BetterBench)** | Lightweight OpenAI-compatible speed reporter | Tiny Python install (stdlib + `numpy`), polished offline HTML report + local comparison gallery, honest speculative update-gap reporting, TTFA, and cold-body prefill sweeps. | Single-stream (`c=1`) A/B only (requires two live endpoints, fixed-horizon CI on sequential peeking); concurrency sweep mixes ramp/drain without a steady overlap window; no KL/identity/contract gates or remote GPU telemetry. |
| **`llama-bench`** | Offline `llama.cpp` kernel/quant microbenchmark | Fast, zero-HTTP `pp`/`tg` numbers directly on GGUF files. | `llama.cpp` only; bypasses HTTP, tokenizer/template, prefix cache, scheduler, and concurrent serving entirely. |
| **`sonde-llm`** | End-to-end serving qualification, A/B & release | Single static Rust binary; agent-contract gate (`N01–N23`), steady-overlap concurrent decode, group-sequential paired A/B with boot-floor variance & in-boot switch hooks, teacher-forced KL, Kineto trace reduction, digest-pinned releases, and receipt-driven recipe cards. | Closed-loop fixed-concurrency shapes rather than open-loop Poisson SLO simulation; opinionated profile/recipe schema is heavier than a one-liner if you only want a quick `tok/s` printout. |

**Rule of thumb:** use `GuideLLM` or `AIPerf` when modeling open-loop production traffic and SLOs, `llama-bench` for offline GGUF kernel checks, and `BetterBench` for a fast zero-config Python speed report. Use `sonde-llm` when you are tuning, gating, A/B-testing, and shipping self-hosted serving recipes where silent contract, cache, or quality regressions matter as much as `tok/s`.

## Install

With Homebrew (macOS or Linux):

```sh
brew install adrienbrault/tap/sonde-llm
```

Prebuilt binaries for Linux (static musl, `x86_64`/`aarch64`) and macOS (`aarch64`/`x86_64`) come with each [release](https://github.com/adrienbrault/sonde-llm/releases), with `SHA256SUMS` and GitHub build provenance:

```sh
target=aarch64-apple-darwin   # or x86_64-apple-darwin, x86_64-unknown-linux-musl, aarch64-unknown-linux-musl
curl -fsSL "https://github.com/adrienbrault/sonde-llm/releases/latest/download/sonde-llm-$target.tar.gz" | tar -xz
install -m 755 "sonde-llm-$target/sonde-llm" ~/.local/bin/sonde-llm
```

From source, with **Rust 1.98+** (or Docker):

```sh
cargo install --path .
```

<details>
<summary>Docker image and lean build</summary>

```sh
# Non-root distroless image with build commit stamped in
docker build -t sonde-llm \
  --build-arg SONDE_LLM_BUILD=$(git describe --always --dirty --abbrev=7 --exclude='*') .

# Lean binary without render (SVG/PNG) or local tokenizer sizing
cargo build --release --no-default-features
```

</details>

- **Build provenance:** `sonde-llm --version` prints the crate version and git commit (`-dirty` if uncommitted, or `SONDE_LLM_BUILD` in Docker); every receipt records the same build string and workload fingerprint.
- **Releases:** CI builds all four binaries on every push to `main`; pushing a `vX.Y.Z` tag that matches `Cargo.toml`'s version publishes them (refusing a dirty build); the [tap](https://github.com/adrienbrault/homebrew-tap) picks up each release within the hour with `scripts/homebrew-formula.sh`.
- **Default features:** `render` (SVG charts, 1600×900 PNG cards, Markdown tables) and `tokenizer` (local `tokenizer.json` sizing).

## Quick start

### 1. Probe a running server (zero config)

```sh
sonde-llm check --base-url http://127.0.0.1:8000/v1
sonde-llm check --base-url http://127.0.0.1:8000/v1 --replay
```

Without a profile, `check` runs in discovery mode (`SKIP` for absent capabilities, `WARN` for surprises). `--replay` adds growing multi-agent sessions with tool/screenshot history, >100K context, and mid-stream cancellation.

### 2. Enforce a recipe profile

```sh
# Offline static check of launcher and profile (<1 s, never executes serve.sh)
sonde-llm preflight --launcher serve.sh --profile profile.yaml --strict

# Fast post-boot smoke check (~1 min)
sonde-llm gate --base-url http://127.0.0.1:8000/v1 --profile profile.yaml --smoke

# Full promotion gate: preflight + check + replay + cliff + telemetry
sonde-llm gate --base-url http://127.0.0.1:8000/v1 \
  --profile profile.yaml --launcher serve.sh --replay --strict --json-out gate.json
```

With a profile, every declared requirement is enforced (`FAIL` on any miss).

### 3. Qualify and ship

```sh
sonde-llm qualify --base-url http://127.0.0.1:8000/v1 \
  --profile profile.yaml --launcher serve.sh --out-dir out \
  --image-digest sha256:... --boot-log boot.log \
  --release r2 --description "Faster decode kernel"

sonde-llm release ship --repo . --receipt out/qualify.json
```

### 4. Scaffold a new recipe repository

```sh
sonde-llm recipe init my-model-recipe --name "Model on 2x GPU" --author "Your Name"
sonde-llm init --engine vllm --model org/model-id --served-name my-model \
  --out my-model-recipe/scripts --tp 2 --interconnect pcie \
  --reasoning-parser deepseek_r1 --tool-parser deepseek_v3
```

Creates a public recipe repo: a README in the fixed section order (Goal bullets, Numbers with the `docs/img` decode and prefill charts, Quick start, Changes, Progression, Hardware, Method) with its managed blocks, `docs/CHECKPOINT.md` and `docs/CONFIGURATION.md`, a staged Dockerfile, `LICENSE`, `THIRD_PARTY.md` and SPDX headers. `recipe lint` reports only its `_To write` placeholders until you replace them, and `hygiene` passes.

## Release history

Each plotted point comes from a selected measurement. Receipts supply decode, TTFT percentiles, prefill and KV capacity. Optional comparisons add KL and a workload-weighted score.

![Synthetic serving history showing the effect of a benchmark change](docs/img/release-history-wide.svg)

Generate a compact README chart and a 1600 × 900 SVG and PNG for sharing.

```sh
sonde-llm history bench/results --chart-out docs/img
```

Recipe authors can select the exact release runs and name benchmark changes. [Chart inputs and examples](docs/benchmarking.md#release-history-charts)

## Typical workflow

| When | Command | Time |
|---|---|---|
| Before stopping a live server | `preflight --launcher serve.sh --profile p.yaml --strict` | < 1 s |
| Right after boot | `gate --smoke --profile p.yaml --base-url ...` | ~1 min |
| Re-checking one failed row | `gate --only <row> --repeats 20 --margin ...` | seconds–min |
| Finding the concurrency knee | `bench --mode sweep --profile p.yaml --base-url ...` | ~3–5 min |
| Before a long A/A | `identity repeat --profile p.yaml --base-url ...` (picks `--class` or `--guard`) | 1–3 min |
| A/B comparing builds, flags or kernels | `measure ...` → `verdict out/*.json --guard [--kl-report kl.json]` | ~2 min / block |
| Checking quant or kernel KL | `kl record` (once) → `kl score --ref ref.json` | ~1–2 min |
| Joining KL across runs | `kl table results/ --markdown-out kl-table.md` | seconds |
| Full promotion and charts | `qualify --out-dir out` → `release ship --receipt out/qualify.json` | ~6–8 min |

## Commands

### Qualify and gate

| Command | Server | What it does |
|---|---|---|
| `preflight` | No | Statically parses launcher scripts or JSON argv (`brush-parser`, never executed) for flags, Day-0 settings (`N17`), parsers, and context margin; `--launcher -` reads it from stdin (a launcher's `--print-argv`) |
| `check` | Yes | Agent contract probes (`N01–N13`, `N18` `/v1/messages`, `N19` cache identity, vision ingest); `--replay` adds multi-agent sessions (`N04` per-turn cache classes); `--behaviour` adds concurrent behaviour probes (`N20`–`N23`) beside c1 controls; `--tier-seed`/`--tier-verify` prove a cached prefix survives a restart (`N24`) |
| `cliff` | Load | Concurrent long-context throughput (`N14`), cold-prefill contention (`N15`), and GPU/host telemetry (`N16`) |
| `gate` | Load | Runs `preflight → check (+ --replay, --behaviour) → cliff` under one budget; `--smoke` for fast boot checks, `--only <row>` for targeted repeats/margins |
| `qualify` | Load | Combined single-invocation qualification: optional `boot-audit` + `gate --replay --strict` + `bench --mode qualify` + dark `report.html`; `--screen-first` aborts early (exit 3) when baseline cells regress |
| `identity` | `record`/`repeat` | Records greedy token IDs on six frozen prompts (`record`), reports first-token divergence (`compare`), and checks greedy repeatability per concurrency before an A/A (`repeat`) |
| `kl` | `record`/`score`/`sample` | Next-token KL divergence, top-1/top-5 agreement, and `\|Δ logprob\|` (`.json`/`.json.gz`); `--prompts` manifests (chat, tools, thinking); `kl export` bundles for outside scorers; offline `kl table` joins runs across checkpoints and corpora |
| `numerics` | Yes | Multi-stream decode-path KL numerics gate: captures greedy top-k logprob trajectories (`--save-ref`) and compares against references (`--ref`) for `WITHIN_FLOOR` / `SHIFT` |
| `boot-audit` | No | Parses vLLM or TabbyAPI boot logs into phase timings, KV pool size, KV group sizes, and `--baseline` regressions |

### Benchmark and compare

| Command | Server | What it does |
|---|---|---|
| `bench` | Load | Fixed-work floor/ceiling qualification (`--mode qualify`, with peak KV use and preemptions) or concurrency sweep (`--mode sweep`); `--kl-report [NAME=]PATH` (repeatable) attaches named KL comparisons; `--release`/`--description` label the README progression row |
| `plan` | No | Offline experiment plan before any GPU time (`sonde-llm/experiment-plan/v1` JSON and Markdown): maps each `--cell SHAPE=PROMPTS,CACHE,STATISTIC` to a decidable, descriptive or unsupported runner, checks boot floors and their `calibration` binding, prices the run with unknown costs kept unknown, and names one next action; exit `0` decidable, `1` descriptive or blocked, `2` invalid |
| `experiment` | Adapter | Runs a saved plan through a host adapter (`sonde-llm/host-adapter/v1`: an executable called once per verb, `boot`, `verify` or `restore`), journaled so a later invocation reconciles the host first; `--pairs 0` is the adapter conformance run (lease, boot each arm without preflight, verify, restore, check the route, zero requests); `--pairs N` measures up to N pairs of blocks under the lease (preflight, staleness and pins checked first, a crash inside the hold resumed, a key never measured twice) with a `verdict` look after each pair, scores a PASS, qualifies an eligible candidate with `--qualify`, and writes a shareable `report.json` and `report.md`; `experiment adapter-test` makes each of an adapter's itemized checks fail on its own through `verify` alone (no lease, no boot, no downtime); `experiment status` reads a run offline; exit `5` restoration failed or cleanup outstanding, `4` incomplete (a qualification stopped before its judgement included), `2` refused, `6` qualification failed, `1` FAIL/VOID or a descriptive PASS, `3` MORE, `0` PASS or conformance passed |
| `run` | Adapter | Runs an arbitrary command inside an exclusive GPU slot managed by a host adapter (`--pre-cmd`, `<CMD...>`, `--post-cmd`, `--result-file`), restoring the daily on exit or signal unless `--keep-down` |
| `measure` | Load | Collects one synchronized steady-state block for paired A/B testing (`--seed`, `--block`, `--arm`, `--class identical\|numerics\|kernel`); supports `--inboot-pairs`, `--pre-shape-cmd`/`--post-shape-cmd`, and `--profile-trace-dir`; `--run-dir DIR` writes `<arm>-b<N>.json` and refuses, before any load, a block that could not be compared with the run's others; records each shape's prefix check (`prefix: {timed, missed, unreported}`, with `cache_off` when every one reported 0 cached tokens); re-measures once a shape some of whose timed requests missed their prefilled prefix, whose frames bunch or whose stalls pass its margin, and marks it void if the retry is still disturbed |
| `screen` | Load | Fast workload-weighted in-boot screen over the top-weight shapes of a private workload profile plus optional KL canary (`KEEP` / `KILL` / `ESCALATE`) |
| `verdict` | No | Offline paired sequential test over `measure` blocks (files, or `--run-dir DIR` by arm and block): `PASS`, `FAIL`, `VOID`, or `MORE` (`--guard` for 4% regression guard); refuses two runs or two tool builds; drops a pair whose cell is void from the reported read, but a `PASS` must also survive the read with the dropped summaries counted (and is refused when the candidate voided more); `VOID` when a pair's cells differ in `prefix.cache_off`; `--kl-report PATH` shows a judged KL report and gates a kernel `PASS` on its re-judged metrics and every paired candidate block's digest |
| `score` | No | Weighs completed paired `measure` blocks by exact shape IDs from a private `--workload` profile (`sonde-llm/workload/v1`): saved request-seconds per baseline request-hour over the covered weight, with a paired one-sided interval; `decided` (0) only for verdict `PASS`, full coverage, no modeled decode, same boot, every pair usable and no covered regression; otherwise `not_met`/`covered`/`blocked`/`insufficient` (1), or `not_decidable`/invalid (2). Not a promotion gate |
| `diff` | No | Cell-by-cell receipt diff (or sweep knee/peak diff) failing past `--threshold-pct`; flags workload-fingerprint changes |
| `compare` | No | Multi-arm comparison of receipts, KL reports, and eval scores into interactive dark-mode ECharts HTML (`--html`), Markdown, or JSON |
| `profile` | No | Offline GPU profile reduction (`profile reduce`) turning Kineto / Chrome `.json`/`.json.gz` traces into bucketed kernel summaries |
| `session` | No | `session check` validates a private session corpus (`sonde-llm/session-replay-corpus/v1`, one recorded turn per line) offline, naming a line and a field but never a value, and writes a floored summary with no IDs or text (`sonde-llm/session-summary/v1`); `0` valid, `1` summary refused by its hygiene scan or not written, `2` invalid corpus. `session weights` derives `score`'s private `workload.json` from a corpus and baseline receipts (measured, modeled or uncovered seconds per cell, on causally shifted intervals, blended per kind) and a floored, shareable `session-weights.json`; `0` written, `1` refused by its hygiene scan or not written, `2` invalid input. `session split` assigns lineage groups to a calibration and an evaluation side (exit 2 when text would appear on both), `session export` writes private KL prompts from evaluation and calibration text from calibration under fresh opaque IDs, and `session kl-coverage` floors the resulting KL per category into a lab file |
| `session coverage` | No | Accounts a set of patches over a workload's decode seconds offline: private strata (`session weights --strata` or a converter), the engine's step rows per stratum and per-step savings by class (`requires` patch sets, a disjoint value partition checked at load), into a private `coverage-report.json`: denominators first (request, decode, busy and clock-span hours), every decode second once in a class, `unchanged` or an uncovered reason, savings per class, patch subset and in total split measured/modeled, and the seconds under each proxy or model label; `0` measured, `1` modeled or partial, `2` invalid, a value in two classes, another workload, map or image, or an unmarked directory |
| `replay` | Yes | `replay run --mode frozen` replays a session corpus as fixed work against one arm, one request at a time: each turn from its recorded history with the corpus's sampler, its recorded output count forced through the mechanism a probe found (`bench.length_field` or `ignore_eos`), a tag and seed fixed by `--seed`/`--block`, cold or append cache preparation, and token IDs on `/completions` when the server proves them; writes a private run record (`sonde-llm/session-replay-run/v1`) of counts, timings, hashes and gaps, never output text; `0` every turn completed, `1` gaps, `2` refused (no forcing, no cached-token report, a raw-tier corpus off the profile's endpoint, an unmarked private directory, `require` without token IDs). `replay run --mode live` runs each session as a chain on the arm's own replies (chat requests at `budget.cap` with the recorded `stop`, no forcing); a reply whose tool calls are not the recorded ones ends its chain as `diverged`, never answered with another call's result, and the private record (`sonde-llm/session-replay-live/v1`) holds per-call tool validity, divergence labels, counts and timings, never output, every turn `not_fixed_work`; `0` no gap, `1` gaps, `2` refused. `replay run --cache warm` replays a steady cohort, one block per run: N recorded thinking or tool turns of distinct lineage groups, the same in every block, forced to one `--cohort-tokens` length; each stream's prefix is warmed and probed at once, and every timed request must read the probe's hit (`prefix_miss` otherwise); `--repetitions` start behind a barrier, each comparing in-window decode rates where every stream decodes, recording the overlap and the preemptions read from the profile's metrics on its own host (`sonde-llm/session-replay-run/v2`); `0` the block can pair `ok`, `1` otherwise, `2` refused or fewer eligible turns than N. `replay pair` joins two frozen records (each arm on a fresh server process, same seed and block) offline into paired ln(candidate / base) wall and TTFT ratios per cache preparation, with an interval over lineage groups (one run per arm, so no boot floor), coverage and gap reasons, floored, descriptive only; `0` paired, `1` no pair, a hygiene hit or not written, `2` refused (a malformed, live or older record, another tier, corpus, seed, block or turn list, a raw-tier report outside a marked directory, a bad deny file). Given every block of both arms of a steady cohort, it gives the pair one status, `broken` (a prefix miss, preemption, early stop, error, join gap or short count on either arm), `unproven` (no cached tokens, no per-frame usage, no preemption counter, no timing, an unstable expected hit, a short window, or fewer than 3 blocks) or `ok`, and only `ok` writes candidate / base ratios (decode rate higher is better, wall and TTFT lower) with an interval over block means; `0` only on `ok`, `2` on records of two regimes |

### Publish and maintain

| Command | Server | What it does |
|---|---|---|
| `init` | No | Generates a Day-0 `serve.sh` and `profile.json` starter for vLLM or TabbyAPI with digest-pinned images and caches |
| `render` | No | Deterministically renders SVG charts (decode concurrency, prefill + decode-at-depth), 1600×900 PNG cards, Markdown tables, and README blocks (progression: five newest releases, older ones folded; declared legacy summaries fold separately; `--only` re-renders the named blocks) |
| `quant-card` | No | Generates dark-mode Hugging Face quantization Pareto/category SVG/PNG charts and updates managed `README.md` tables from a `sonde-llm/quant-card/v1` spec |
| `history` | No | Turns a results directory into a newest-first Markdown progression table (plus JSON index) with release labels, descriptions, build and workload boundary tracking, and declared pre-qualification summaries in a second table |
| `recipe` | No | `init` scaffolds a public recipe repo; `lint` enforces editorial budgets, plain link text (no code in a README link), prose hygiene, `--deny-file` patterns, SHA-named cards, managed blocks, SPDX headers, and declared evidence (`receipt=`/`kl=` on the numbers block, in-repo links, quoted hashes, chart stamps, traced numbers) |
| `release` | Unit | Digest-pinned Docker workflow: `bake` image, `manifest` bind (image + checkpoint + flags), `promote` with rollback, `publish`, and scoped `--waive` |
| `hygiene` | No | Scans a working tree (and optional git history) for credentials and private deny-list patterns |

Run `sonde-llm <command> --help` for full options.

## Exit codes and security

- **Exit codes:** `0` PASS (or WARN without `--strict`), `1` FAIL (or WARN with `--strict`), `2` invalid input / config / incomparable blocks, `3` `verdict` needs another pair (`MORE`). `score` has its own map and never reuses verdict's: `0` decided, `1` not_met / covered / blocked / insufficient, `2` invalid / incomparable / not_decidable. `experiment run` has its own too, first match wins: `5` restoration failed or cleanup outstanding, `4` incomplete (or a qualification stopped before its judgement), `2` refused, `6` qualification failed (gate, bench or an unpublishable receipt), `1` FAIL/VOID or a PASS on a descriptive plan, `3` MORE (a budget or hold stop included), `0` PASS on a decidable plan with qualification not run or passed, or conformance passed.
- **Machine output:** `--json-out <file>` writes the structured JSON report.
- **Security defaults:**
  - API keys are passed by env-var name (`--api-key-env OPENAI_API_KEY`), never raw values.
  - HTTP redirects are refused and proxies are bypassed so credentials cannot leak.
  - `preflight` parses shell scripts statically without executing them.
  - Model-generated code checks run inside a sandboxed Python subprocess (`monty`).

## Documentation

- [Needs registry](NEEDS.md) — every check (`N01–N24`), motivating incident, and probe
- [Target profiles](docs/profiles.md) — profile schema, annotated example, and Day-0 acceptances
- [Benchmarking and sweeps](docs/benchmarking.md) — qualification cells, decode aggregates, sweep knees, rendering, and history
- [Comparing builds](docs/comparing.md) — paired sequential `measure` & `verdict`, change classes, `--guard`, and teacher-forced `kl`
- [Experiment runner](docs/experiment-runner.md) — the host-adapter contract for lab adapter authors, measuring blocks under a lease with a verdict look per pair, qualification, the shareable report, the attempt journal, reconcile and `experiment status`
- [KL records](docs/kl-records.md) — external KL record schema, units, `producer` block, and minimal example
- [Session corpus](docs/session-corpus.md) — recorded-session schema for adapters, tiers, what `session check` refuses and counts, and the shareable summary
- [Session weights](docs/session-weights.md) — workload weights from a corpus: the map, cells, measured and modeled seconds, the causal shift, levels, busy time, the blend and the shape match
- [Session coverage](docs/session-coverage.md) — what a set of patches would save of a workload: strata, engine coverage, the class partition, measured and modeled seconds, labels and denominators
- [Session split and export](docs/session-split.md) — calibration and evaluation sides by lineage group, KL prompts and calibration text, the text tier through the `kl` chain, and per-category KL coverage
- [Session replay](docs/replay.md) — `replay run --mode frozen`: forwarded fields, the forcing probe, input evidence, cache preparation, images, the private run record; `--mode live`: chains on an arm's own replies, divergence and tool validity; `--cache warm`: a steady cohort's warm-up, two probes, in-window rates and pair statuses; and `replay pair`'s paired ratios and coverage
- [Recipe images and release](RECIPES.md) — staged recipe Dockerfiles from bind-mounted experiments to digest-pinned releases
- **Agent skills:** [serve-optimize](skills/serve-optimize/SKILL.md), [serve-qualify](skills/serve-qualify/SKILL.md), [serve-release](skills/serve-release/SKILL.md), [quant-card](skills/quant-card/SKILL.md)

## Development

`scripts/qc.sh` runs formatting, `clippy -D warnings`, lean and full feature builds, integration tests (mock servers on `127.0.0.1`), and `sonde-llm hygiene` (set `QC_DOCKER=1` to also verify the distroless image). Contributor guidelines live in [CLAUDE.md](CLAUDE.md).

## License

MIT — see [LICENSE](LICENSE).
