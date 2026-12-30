# sonde-llm

![sonde-llm — contract, speed, and logit fidelity for any /v1 LLM server](docs/img/hero-card.png)

Verify, benchmark, fidelity-gate, and release any OpenAI-compatible LLM server — single static Rust binary, zero Python dependencies, built for both bare-metal quant/kernel hackers and multi-box serving labs (with coding agents in the loop).

Works against **vLLM**, **SGLang**, **TabbyAPI**, **llama.cpp**, **oMLX / MLX**, or any custom CUDA / ROCm / Metal `/v1` endpoint (plus optional Anthropic `/v1/messages` checks). Auto-detects local **NVIDIA**, **AMD ROCm** (`amd-smi` / `rocm-smi`), and **Apple Silicon** (`sysctl` / `vm_stat` / `memory_pressure` / `ioreg`) hardware on localhost.

## 60-second zero-config start

Point `sonde-llm` at any running `/v1` endpoint — no profile YAML, no Docker, no host adapter needed:

```sh
# 1. Does it break coding agents? (tools, thinking, prefix cache, streaming)
sonde-llm check --base-url http://127.0.0.1:8000/v1

# 2. Fast speed benchmark + shareable 1600×900 dark PNG card (~1–2 min, zero profile)
sonde-llm bench --quick --url http://127.0.0.1:8000/v1 --workloads --sample-vram --out base.json --card bench.png
# Run again against your candidate build/quant:
sonde-llm bench --quick --url http://127.0.0.1:8001/v1 --workloads --sample-vram --out cand.json

# 3. Did the quant or kernel break logits? (8-domain KL + bounded TV/CVaR + confident flips + dark PNG card)
sonde-llm kl record --url http://127.0.0.1:8000/v1 --label BF16 --out ref-kl.json
sonde-llm kl score --ref ref-kl.json --url http://127.0.0.1:8001/v1 --label MyQuant --card kl.png --json-out kl.json
# Or sample a chat-templated sampled/v2 corpus (default 14-item suite; --depths 16000,64000 for deep KV/RoPE)
sonde-llm kl sample --url http://127.0.0.1:8000/v1 --out corpus.json.gz

# 4. Honest side-by-side comparison PNG card (speed + Fidelity strip + KL + eval deltas vs baseline)
sonde-llm compare --arm base=base.json --arm cand=cand.json --kl cand=kl.json --card compare.png
```

**Want to customize checks or thresholds for your model/hardware?** Generate a standalone annotated `sonde-llm.yaml` (no Docker required) — `sonde-llm` auto-discovers `./sonde-llm.yaml` (or `$SONDE_PROFILE`; pass `--no-profile` to force zero-config):

```sh
sonde-llm init --profile-only --max-model-len 65536 --max-num-seqs 4
```

**Built on someone else's kernel, patch, quant, or trick?** Record attribution once and it travels automatically onto `receipt.json`, dark PNG cards, comparison cards, and rendered READMEs:

```sh
sonde-llm recipe credit . --author "@handle" --repo https://github.com/org/repo --kind adapted --what "warp shuffle dequant"
# Or one-off on any run: --credit "@handle (https://github.com/org/repo): warp shuffle dequant"
```

**Driving a coding agent?** Hand it [`skills/serve-verify/SKILL.md`](skills/serve-verify/SKILL.md) for bare-metal engines & quant verification (or the full lab skills below).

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
- **Default features:** `render` (SVG charts, 1600×900 dark/light PNG cards, Markdown tables) and `tokenizer` (local `tokenizer.json` sizing).

## Why it exists

When you tune custom engines, quant formats, or multi-GPU recipes with coding agents in the loop, the same failure modes keep burning hours:

- **Synthetic `tok/s` misses what breaks real agents** — a server can pass `200 OK` while silently missing prefix cache on turn 2, ignoring `reasoning_effort`, leaking literal `<tool_call>` / `</think>` tokens, truncating stop sequences under speculative decoding, choking on >16 screenshots, or freezing 8 active streams during one cold prefill.
- **Perplexity alone hides quant/kernel cliffs** — a quant can look fine on prose PPL while flipping 15% of high-confidence (`p ≥ 0.90`) tokens on tool calls, structured JSON, or code. Teacher-forced KL + high-confidence flip rate + ΔPPL across 8 domains catches that in ~1 minute.
- **Ad-hoc agent scripts drift across boxes** — left to themselves, coding agents rewrite slightly different Python probes per model, call a `+3%` win off one noisy boot, forget to credit upstream tricks they adapted, or publish unpinned images and hand-copied numbers.

`sonde-llm` scales cleanly from **zero-config verification** (`check`, `bench --quick`, `kl`, `compare`, `identity`) all the way to **full lab & recipe publishing ops** (`preflight`, `qualify`, paired `measure`/`verdict`, `plan`/`experiment`, `session`/`replay`, `release ship`, `recipe lint`).

## What it checks

Every check maps to a documented serving failure mode in [NEEDS.md](NEEDS.md):

- **Agent contract (`N01–N13`, `N18`)**
  - Multi-turn screenshot history (`>32` images, cold and warm ingestion), prefix-cache reuse (`cached_tokens`), short appended-turn TTFT over a cached prefix, and KV-tier restart persistence (`--tier-seed`/`--tier-verify`)
  - `reasoning_effort` wiring, `reasoning_content` separation/round-trip, tool-call parsing (including literal `</think>` / `<tool_call>` delimiters), and Anthropic `/v1/messages` streaming
- **Fidelity & correctness at speed and depth (`N12`, `N19`–`N23`)**
  - Teacher-forced `kl` divergence with Mean/p95 KL, Top-1/Top-5 agreement, **high-confidence flip rate (`p ≥ 0.90`)**, **Perplexity / ΔPPL**, and position buckets (`pos 1..5`, `6..15`, `16..50`, `51+` with missing-BOS startup detection), on the default `extended` (16-item / 8-domain, ~2.8K-tok medium-depth `long_context`), legacy `standard` (4-category), or chat-templated `kl sample` corpora (default 14-item `sampled/v2` suite; pass `--depths 16000,64000` for true 16K–64K KV-cache/RoPE drift)
  - Greedy token-level `identity` diffs, cached-vs-cold output equivalence, multi-stream decode-path `numerics` gates, and stop-sequence truncation under speculative decoding
  - Opt-in concurrent behaviour probes (`--behaviour`): long exact counts beside churning requests, cached vs. cold follow-ups resending generated token IDs, decode against teacher-forced prefill, and batched greedy repeatability
- **Load cliffs and hardware health (`N14–N16`)**
  - Concurrent long-context throughput and cold-prefill contention beside active decode streams
  - Peak KV use, preemptions, VRAM headroom, host RAM, and ECC/Xid errors
- **Benchmarks, provenance, and releases**
  - Zero-profile `bench --quick` and full `bench --mode qualify` receipts, prefix-cached prefill/decode-at-depth curves (`4K → full context`), closed-loop concurrency sweeps, and instant 1600×900 dark PNG cards (`--card-out`)
  - Attribution provenance (`recipe credit` / `--credit`) flowing from `SOURCE-INVENTORY.json` into receipts, PNG cards, comparison reports, and rendered READMEs
  - Paired sequential `measure`/`verdict` A/B tests, digest-pinned Docker releases with manifest binding, and receipt-driven SVG/PNG/Markdown rendering

## How it compares

Most LLM benchmark tools focus on load generation and latency/throughput reporting. `sonde-llm` is a **verification, fidelity-gating, A/B verdict, and release harness** — it trades open-loop Poisson load-testing flexibility for strict contract, correctness, and reproducibility gates.

| Tool | Primary job | Strengths | Gaps vs. `sonde-llm` |
|---|---|---|---|
| **`vllm bench serve`** / **`sglang.bench_serving`** | Engine-native load & throughput sweeps | Zero extra install; open-loop Poisson/burst arrival rates; direct engine integration. | Engine-specific; no agent-contract probes, KL/identity gates, hardware health checks, or release/recipe workflow. |
| **[GuideLLM](https://github.com/vllm-project/guidellm)** | Production SLA / SLO load testing | Rich traffic profiles (constant, Poisson, sweep, throughput), polished dashboards, broad ecosystem adoption. | Load generator first — no static launcher preflight, tool/thinking/cache contract gating, teacher-forced KL, or group-sequential A/B verdicts. |
| **[AIPerf](https://github.com/ai-dynamo/aiperf)** / **GenAI-Perf** | Enterprise / NIM & TRT-LLM benchmarking | Deep NVIDIA/DCGM telemetry, multimodal & multi-turn load profiles, Triton/Dynamo integration. | Heavier runtime; no agent-contract gate (`N01–N23`), greedy token-ID identity diffs, or digest-pinned recipe publishing. |
| **[BetterBench](https://github.com/GGZ14/BetterBench)** | Lightweight OpenAI-compatible speed reporter | Tiny Python install (stdlib + `numpy`), polished offline HTML report + local comparison gallery, honest speculative update-gap reporting, TTFA, and cold-body prefill sweeps. | Single-stream (`c=1`) A/B only (requires two live endpoints, fixed-horizon CI on sequential peeking); concurrency sweep mixes ramp/drain without a steady overlap window; no KL/identity/contract gates or remote GPU telemetry. |
| **`llama-bench`** | Offline `llama.cpp` kernel/quant microbenchmark | Fast, zero-HTTP `pp`/`tg` numbers directly on GGUF files. | `llama.cpp` only; bypasses HTTP, tokenizer/template, prefix cache, scheduler, and concurrent serving entirely. |
| **`sonde-llm`** | End-to-end verification, fidelity, A/B & release | Single static Rust binary; zero-config `check`/`bench --quick`/`kl`/`compare` with dark PNG cards and NVIDIA/AMD/Apple Silicon auto-detect; agent-contract gate (`N01–N24`), steady-overlap concurrent decode, group-sequential paired A/B with boot-floor variance & in-boot switches, 8-domain teacher-forced KL (flips + ΔPPL), Kineto trace reduction, attribution provenance, and digest-pinned releases. | Closed-loop fixed-concurrency shapes rather than open-loop Poisson SLO simulation. |

**Rule of thumb:** use `GuideLLM` or `AIPerf` for open-loop production SLO modeling and `llama-bench` for offline GGUF microbenchmarks. Use `sonde-llm` whenever you are verifying a `/v1` server, gating a quant or kernel, A/B-testing speed, or shipping reproducible recipes.

## Full lab & recipe publishing ops

When moving beyond zero-config verification into strict promotion gates, multi-boot A/B runs, or public recipe repositories:

### 1. Enforce a recipe profile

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

### 2. Qualify and ship

```sh
sonde-llm qualify --base-url http://127.0.0.1:8000/v1 \
  --profile profile.yaml --launcher serve.sh --out-dir out \
  --image-digest sha256:... --boot-log boot.log \
  --release r2 --description "Faster decode kernel"

sonde-llm release ship --repo . --receipt out/qualify.json
```

### 3. Scaffold a new recipe repository

```sh
sonde-llm recipe init my-model-recipe --name "Model on 2x GPU" --author "Your Name"
sonde-llm init --engine vllm --model org/model-id --served-name my-model \
  --out my-model-recipe/scripts --tp 2 --interconnect pcie \
  --reasoning-parser deepseek_r1 --tool-parser deepseek_v3
```

Creates a public recipe repo with managed README blocks, `docs/CHECKPOINT.md`, `docs/CONFIGURATION.md`, a staged Dockerfile, `LICENSE`, `THIRD_PARTY.md`, `SOURCE-INVENTORY.json`, and SPDX headers. `recipe lint` reports only `_To write` placeholders until replaced, and `hygiene` passes.

## Release history

Each plotted point comes from a selected measurement. Receipts supply decode, TTFT percentiles, prefill and KV capacity. Optional comparisons add KL and a workload-weighted score.

![Synthetic serving history showing the effect of a benchmark change](docs/img/release-history-wide.svg)

Generate a compact README chart and a 1600 × 900 SVG and PNG for sharing:

```sh
sonde-llm history bench/results --chart-out docs/img
```

Recipe authors can select the exact release runs and name benchmark changes. [Chart inputs and examples](docs/benchmarking.md#release-history-charts)

## Typical workflow

| When | Command | Time |
|---|---|---|
| Zero-config sanity check | `check --base-url http://127.0.0.1:8000/v1 [--replay]` | ~15–45 s |
| Quick speed + dark PNG card | `bench --quick --base-url ... --card-out bench.png` | ~1–2 min |
| Checking quant or kernel KL | `kl record` (or `kl sample` chat-templated) → `kl score --ref ref.json --card kl.png` | ~1–2 min |
| Before stopping a live server | `preflight --launcher serve.sh --profile p.yaml --strict` | < 1 s |
| Right after boot | `gate --smoke --profile p.yaml --base-url ...` | ~1 min |
| Re-checking one failed row | `gate --only <row> --repeats 20 --margin ...` | seconds–min |
| Finding the concurrency knee | `bench --mode sweep --profile p.yaml --base-url ...` | ~3–5 min |
| Before a long A/A | `identity repeat --profile p.yaml --base-url ...` (picks `--class` or `--guard`) | 1–3 min |
| A/B comparing builds, flags or kernels | `measure ...` → `verdict out/*.json --guard [--kl-report kl.json]` | ~2 min / block |
| Joining KL across runs | `kl table results/ --markdown-out kl-table.md` | seconds |
| Full promotion and charts | `qualify --out-dir out` → `release ship --receipt out/qualify.json` | ~6–8 min |

## Commands

### Verify, gate, and fidelity

| Command | Server | What it does |
|---|---|---|
| `check` | Yes | Zero-config or profile-enforced agent contract probes (`N01–N13`, `N18` `/v1/messages`, `N19` cache identity, vision ingest); `--replay` adds multi-agent sessions (`N04`); `--behaviour` adds concurrent behaviour probes (`N20`–`N23`); `--tier-seed`/`--tier-verify` prove a cached prefix survives a restart (`N24`) |
| `kl` | `record`/`score`/`sample` | Teacher-forced next-token KL divergence, Top-1/Top-5 agreement, high-confidence flips (`p ≥ 0.90`), Perplexity / ΔPPL, position buckets (`pos 1..5`..`51+`), hesitation-marker drift (`arXiv:2606.00206`), and `\|Δ logprob\|` (`.json`/`.json.gz`); `kl record` defaults to `extended` (8 domains, ~2.8K-tok medium-depth `long_context`; `--corpus-preset standard` for legacy 8-item; `--concurrency N` pipelines short/medium items); `kl score --early-stop` aborts failing runs early via deterministic bounds + empirical-Bernstein e-processes; `kl sample` defaults to a 14-item chat-templated `sampled/v2` suite sampled concurrently (`--concurrency 4` default for short/suite prompts, deterministic order/seeds; `--depths 16000,64000` for 16K–64K KV/RoPE, `--dump-prompts` offline); `--card` renders a 1600×900 dark card; `kl export` bundles ref+corpus or corpus-only (`--corpus`) for outside scorers; offline `kl table` (with G-theory reliability), `kl diff`, and `kl select` (G-theory reliability study + signal-informed `SampledCorpus` pruning) |
| `identity` | `record`/`repeat` | Records greedy token IDs on six frozen prompts (`record`), reports first-token divergence plus reasoning-length / hesitation inflation (`compare`), and checks greedy repeatability per concurrency before an A/A (`repeat`) |
| `numerics` | Yes | Multi-stream decode-path KL numerics gate: captures greedy top-k logprob trajectories (`--save-ref`) and compares against references (`--ref`) for `WITHIN_FLOOR` / `SHIFT`; `--early-stop` primes and decodes batch-by-batch, aborting early on proven shifts |
| `preflight` | No | Statically parses **vLLM**, **SGLang**, **llama-server**, and **TabbyAPI** launcher scripts or JSON argv (`brush-parser`, never executed) for flags, Day-0 settings (`N17`), parsers, and context margin; `--launcher -` reads from stdin |
| `cliff` | Load | Concurrent long-context throughput (`N14`), cold-prefill contention (`N15`), and GPU/host telemetry (`N16`) |
| `gate` | Load | Runs `preflight → check (+ --replay, --behaviour) → cliff` under one budget; `--smoke` for fast boot checks, `--only <row>` for targeted repeats/margins |
| `qualify` | Load | Combined single-invocation qualification: optional `boot-audit` + `gate --replay --strict` (with parallelized independent live probes and `phase_timings_s`) + optional fused `--kl-ref` (running `kl score --early-stop` right after `--screen-first` and before `cliff`/full `bench`) + `bench --mode qualify` (supporting `--floor-deep-concurrency 1,8,16` for concurrent agent decode at depth reusing the prefill ramp's cached prefix, adaptive `--target-rse` on floor and ceiling cells, lazy per-level ceiling warm-up, and opt-in `--ceiling-shared-prefix`) + dark `report.html` + optional `--card-out` / `--credit`; `--baseline` adds live per-cell `% vs base` deltas to stderr, `status.json`, and `report.html`; `--screen-first` (defaulting to concurrent `floor@c*` + lowest `>= 32k` prefill rung) and `--fail-fast-delta` abort early (exit 3) on regressions |
| `boot-audit` | No | Parses vLLM, TabbyAPI, or oMLX / MLX boot and runtime logs into phase timings, KV pool size, optimizations (FitQ / A8 / MXFP4 / paged cache), speculative `MTP[...]` cycle stats, and `--baseline` regressions |

### Benchmark, compare, and lab experiments

| Command | Server | What it does |
|---|---|---|
| `bench` | Load | Fixed-work floor/ceiling qualification (`--mode qualify`), zero-profile compact run (`--quick` / `--mode quick` with local NVIDIA/AMD/Apple Silicon auto-detect), or concurrency sweep (`--mode sweep`); `--floor-deep-concurrency 1,8,16` (or `bench.floor_deep_concurrency`) measures concurrent coding-agent decode at depth (`floor-deep@c*`) reusing the prefill ramp's cached prefix; `--target-rse` adaptively stops `floor@c*`, `sampled@c*`, `floor-deep@c*`, `floor-long@c*`, and multi-round `ceiling@c*` cells once clean samples meet the precision target (high-variance spec-decode cells naturally run all requests); `--ceiling-shared-prefix` shares a 75 % code prefix across ceiling streams (~4× faster warm-up with distinct 25 % tails); `--workloads` adds built-in Python/Rust/stochastic prose/tool-calling workloads; `--sample-vram` tracks peak VRAM or Apple Silicon unified memory; `--server-log` attaches oMLX `MTP[...]` speculative stats; `--dram-bw-gbs` / `--active-bytes-gb` annotate DRAM decode roofline; `--card-out` (`--card`) writes a 1600×900 dark card; `--kl-report [NAME=]PATH` attaches `kl compare` or compact external exact-KL JSON |
| `compare` | No | Multi-arm comparison of receipts (auto-reading attached KL, workloads, peak memory, speculative stats, and DRAM roofline), `--kl` reports, and `--eval` scores into a 1600×900 dark PNG card (`--card-out`/`--card`, with prominent Fidelity strip), interactive dark-mode ECharts HTML (`--html`), Markdown, or JSON (with G-theory reliability across shared throughput cells) |
| `diff` | No | Cell-by-cell receipt diff (or sweep knee/peak diff) failing past `--threshold-pct`; flags workload-fingerprint changes |
| `measure` | Load | Collects one synchronized steady-state block for paired A/B testing (`--seed`, `--block`, `--arm`, `--class identical\|numerics\|kernel`); supports `--inboot-pairs`, `--target-rse` adaptive pass stopping on quiet shapes, `--pre-shape-cmd`/`--post-shape-cmd`, and `--profile-trace-dir`; checks prefix hits, frame bunching, and stalls |
| `verdict` | No | Offline paired sequential test over `measure` blocks (`PASS`, `FAIL`, `VOID`, or `MORE`; `--guard` for 4% regression guard); enforces boot-floor calibration binding and `--kl-report` gating on kernel changes |
| `screen` | Load | Fast workload-weighted in-boot screen over the top-weight shapes of a private workload profile plus optional KL canary (`KEEP` / `KILL` / `ESCALATE`) |
| `score` | No | Weighs completed paired `measure` blocks by exact shape IDs from a private `--workload` profile (`sonde-llm/workload/v1`) into saved request-seconds per baseline request-hour |
| `plan` | No | Offline experiment plan before any GPU time (`sonde-llm/experiment-plan/v1`): maps cells to runners, verifies boot-floor calibration binding, estimates cost, and names one next action |
| `experiment` | Adapter | Runs a saved plan through a host adapter (`sonde-llm/host-adapter/v1`), journaled and reconciled (`adapter-test`, `--pairs 0` conformance, `--pairs N` lease runs, optional `--qualify`, `status`) |
| `run` | Adapter | Runs an arbitrary command inside an exclusive GPU slot managed by a host adapter (`--pre-cmd`, `<CMD...>`, `--post-cmd`, `--result-file`), restoring the daily on exit or signal unless `--keep-down` |
| `profile` | No | Offline GPU trace analysis: `profile reduce` aggregates Kineto / Chrome `.json`/`.json.gz` traces into bucketed kernel & timeline summaries; `profile diff` compares two reports; `profile what-if` separates exposed critical-path vs overlapped multi-stream time, tracks explicit `cudaEventRecord`→`cudaStreamWaitEvent` causal edges, flags cross-stream launch-queue / SM starvation, exports an Amdahl + Kineto occupancy optimization priority queue (`--targets-out`), and replays `--scale`/`--delta` perturbations |
| `session` | No | Offline session-corpus pipeline: `session check`, `session weights`, `session split`, `session export`, `session kl-coverage`, and `session coverage` |
| `replay` | Yes | Replays a recorded session corpus (`replay run --mode frozen\|live`, `--cache warm` steady cohorts) and pairs records offline (`replay pair`) |

### Publish, credit, and maintain

| Command | Server | What it does |
|---|---|---|
| `init` | No | Generates an annotated standalone `sonde-llm.yaml` (`--profile-only`, auto-discovered from cwd or `$SONDE_PROFILE`) or a Day-0 Docker `serve.sh` + `profile.json` starter for vLLM / TabbyAPI |
| `recipe` | No | `init` scaffolds a public recipe repo; `credit` records upstream/adapted trick attribution in `SOURCE-INVENTORY.json`; `lint` enforces editorial budgets, prose/SPDX/inventory hygiene, SHA-named cards, managed blocks, and traced evidence |
| `render` | No | Deterministically renders SVG charts (decode concurrency, prefill + decode-at-depth), 1600×900 PNG cards, Markdown tables, and README managed blocks |
| `quant-card` | No | Generates dark-mode Hugging Face quantization Pareto/category SVG/PNG charts and updates managed `README.md` tables (including `credits`) from a `sonde-llm/quant-card/v1` spec |
| `history` | No | Turns a results directory into a newest-first Markdown progression table (plus JSON index and `--chart-out` history charts) with build and workload boundary tracking |
| `release` | Unit | Digest-pinned Docker workflow: `bake` image, `manifest` bind (image + checkpoint + flags), `promote` with rollback, `publish`, `ship` (stage, render, lint), and scoped `--waive` |
| `hygiene` | No | Scans a working tree (and optional `--git-history`) for credentials and private deny-list patterns |

Run `sonde-llm <command> --help` for full options.

## Exit codes and security

- **Exit codes:** `0` PASS (or WARN without `--strict`), `1` FAIL (or WARN with `--strict`), `2` invalid input / config / incomparable blocks, `3` `verdict` needs another pair (`MORE`) or `qualify --screen-first` / `--fail-fast-delta` aborted early. `score` uses `0` decided, `1` not_met / covered / blocked / insufficient, `2` invalid / incomparable / not_decidable. `experiment run` uses `5` restoration failed / cleanup outstanding, `4` incomplete, `2` refused, `6` qualification failed, `1` FAIL/VOID or descriptive PASS, `3` MORE, `0` PASS or conformance passed.
- **Machine output & flag aliases:** `--json-out` (`--out` on `check`/`preflight`/`cliff`/`gate`/`bench`/`qualify`) writes the structured JSON report; `--url` aliases `--base-url` on every live command; `--card` aliases `--card-out` on `bench`, `qualify`, `compare`, `kl compare`, and `kl score`.
- **Security defaults:**
  - API keys are passed by env-var name (`--api-key-env OPENAI_API_KEY`), never raw values.
  - HTTP redirects are refused and proxies are bypassed so credentials cannot leak.
  - `preflight` parses shell scripts statically without executing them.
  - Model-generated code checks run inside a sandboxed Python subprocess (`monty`).

## Engine support matrix

| Engine | Live `check` / `bench` / `compare` | Teacher-forced `kl` | Static `preflight` | `boot-audit` | Prometheus `/metrics` |
|---|---|---|---|---|---|
| **vLLM** | Full (incl. `N19`–`N24` via `return_token_ids` + `cache_salt`) | Yes (`prompt_logprobs`) | Yes | Yes | Full (`vllm:*`) |
| **SGLang** | Full (auto-degrades optional extensions) | Yes (`echo` / `logprobs`) | Yes | Basic | Core (`sglang:*`: KV, retractions, tokens, TPOT) |
| **llama.cpp (`llama-server`)** | Full (auto-degrades optional extensions) | Yes (`prompt_logprobs` / `echo`) | Yes | Basic | Core (`llamacpp:*`: KV ratio, prompt/gen tokens) |
| **TabbyAPI** | Full | Yes (`echo` / `logprobs`) | Yes | Yes | — |
| **oMLX / MLX** | Full (Apple Silicon unified memory auto-detect) | Where `/v1/completions` exposes prompt logprobs | — | Yes (incl. `MTP[...]`) | — |
| **Any OpenAI `/v1` server** | Full (`SKIP`/`WARN` in auto mode for absent extensions) | Requires `/v1/completions` prompt logprobs (refuses cleanly if absent) | — | — | — |

## Documentation

- [Needs registry](NEEDS.md) — every check (`N01–N24`), motivating incident, and probe
- [Target profiles](docs/profiles.md) — profile schema, annotated example, and Day-0 acceptances
- [Benchmarking and sweeps](docs/benchmarking.md) — qualification cells, decode aggregates, sweep knees, rendering, and history
- [Comparing builds](docs/comparing.md) — paired sequential `measure` & `verdict`, change classes, `--guard`, and teacher-forced `kl`
- [Experiment runner](docs/experiment-runner.md) — host-adapter contract, journaled lease runs, reconciliation, and `experiment status`
- [KL records](docs/kl-records.md) — external KL record schema, units, `producer` block, and minimal example
- [Session corpus](docs/session-corpus.md), [weights](docs/session-weights.md), [coverage](docs/session-coverage.md), [split & export](docs/session-split.md), and [replay](docs/replay.md)
- [Recipe images and release](RECIPES.md) — staged recipe Dockerfiles from bind-mounted experiments to digest-pinned releases
- **Agent skills:** [serve-verify](skills/serve-verify/SKILL.md) (zero-config / bare-metal / quant verification), [serve-optimize](skills/serve-optimize/SKILL.md), [serve-qualify](skills/serve-qualify/SKILL.md), [serve-release](skills/serve-release/SKILL.md), [quant-card](skills/quant-card/SKILL.md)

## Development

`scripts/qc.sh` runs formatting, `clippy -D warnings`, lean and full feature builds, integration tests (mock servers on `127.0.0.1`), and `sonde-llm hygiene` (set `QC_DOCKER=1` to also verify the distroless image). Contributor guidelines live in [CLAUDE.md](CLAUDE.md).

## License

MIT — see [LICENSE](LICENSE).
