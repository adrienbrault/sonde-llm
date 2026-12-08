# sonde-llm

Qualify, gate, benchmark, and release self-hosted OpenAI-compatible LLM servers for coding-agent workloads.

Works against **vLLM**, **SGLang**, **TabbyAPI**, **llama.cpp**, or any OpenAI-compatible `/v1` endpoint (with optional Anthropic `/v1/messages` checks).

## What it checks

Every check maps to a documented serving failure mode in [NEEDS.md](NEEDS.md):

- **Agent contract (`N01–N13`, `N18`)** — multi-turn screenshot history (`>32` images, cold and warm ingestion), prefix-cache reuse and `cached_tokens` reporting, `reasoning_effort` wiring, `reasoning_content` separation and round-trip, tool-call parsing (including literal `</think>` / `<tool_call>` delimiters), and Anthropic `/v1/messages` streaming.
- **Correctness at speed and depth (`N12`, `N19`)** — stop-sequence truncation under speculative decoding, deep-context needle recall over cached prefixes, greedy token-level `identity` diffs, prefix-cache vs. cold output equivalence, and teacher-forced `kl` divergence (frozen or on-policy long-context corpora).
- **Load cliffs and hardware health (`N14–N16`)** — concurrent long-context throughput, cold prefill contention beside active decode streams, VRAM headroom, ECC/Xid errors, preemptions, and host RAM.
- **Benchmarks and releases** — floor/ceiling qualification receipts, prefix-cached prefill and decode curves across context depths (`4K → full context`), closed-loop concurrency sweeps, paired sequential `measure`/`verdict` A/B tests, digest-pinned Docker releases, and receipt-driven SVG/PNG/Markdown rendering.

## Install

Requires Rust 1.98+ (or Docker):

```sh
cargo install --path .          # install from source
docker build -t sonde-llm --build-arg SONDE_LLM_BUILD=$(git describe --always --dirty --abbrev=7 --exclude='*') .   # or a non-root distroless image
```

`sonde-llm --version` prints the crate version and the exact build: the short commit of this repository (`-dirty` when the sources had uncommitted changes), `SONDE_LLM_BUILD` when set at build time (the image has no `.git`), else `unknown`. Every receipt records the same string.

Default features enable `render` (SVG charts, 1600×900 PNG cards, Markdown tables) and `tokenizer` (local `tokenizer.json` sizing). Build the lean binary without them via `cargo build --no-default-features`.

## Quick start

### 1. Probe a running server (zero config)

```sh
sonde-llm check --base-url http://127.0.0.1:8000/v1
sonde-llm check --base-url http://127.0.0.1:8000/v1 --replay
```

Without a profile, `check` runs in discovery mode: missing capabilities report `SKIP` and unexpected behavior reports `WARN`. Adding `--replay` runs multi-agent sessions with growing tool/screenshot history, >100K context, and mid-stream cancellation.

### 2. Enforce a recipe profile

```sh
# Offline static check of launcher script and profile (<1 s, never executes the script)
sonde-llm preflight --launcher serve.sh --profile profile.yaml --strict

# Post-boot smoke check (~1 min)
sonde-llm gate --base-url http://127.0.0.1:8000/v1 --profile profile.yaml --smoke

# Full promotion gate: preflight + check + replay + cliff + hardware telemetry
sonde-llm gate --base-url http://127.0.0.1:8000/v1 \
  --profile profile.yaml --launcher serve.sh --replay --strict --json-out gate.json
```

With a profile, every declared requirement is enforced and any miss is `FAIL`.

### 3. Benchmark and render

```sh
sonde-llm bench --base-url http://127.0.0.1:8000/v1 \
  --profile profile.yaml --mode qualify --gate-report gate.json --receipt-out receipt.json

sonde-llm render --receipt receipt.json --out docs/ --readme README.md --history-dir results/
```

### 4. Scaffold a new recipe repository

```sh
sonde-llm recipe init my-model-recipe --name "Model on 2x GPU" --author "Your Name"
sonde-llm init --engine vllm --model org/model-id --served-name my-model \
  --out my-model-recipe/scripts --tp 2 --interconnect pcie \
  --reasoning-parser deepseek_r1 --tool-parser deepseek_v3
```

`recipe init` creates a public recipe repository (README with managed blocks, staged Dockerfile, `LICENSE`, `THIRD_PARTY.md`, SPDX headers) that passes `recipe lint` and `hygiene` out of the box.

## Workflow

| Stage | Command | Typical time |
|---|---|---|
| Before stopping a live server | `sonde-llm preflight --launcher serve.sh --profile p.yaml --strict` | < 1 s |
| Right after boot | `sonde-llm gate --smoke --profile p.yaml --base-url ...` | ~1 min |
| A gate row failed | `sonde-llm gate --only <row> --repeats 20 --margin --profile p.yaml --base-url ...` | 20 × the row's own time (seconds to minutes) |
| Find concurrency knee | `sonde-llm bench --mode sweep --profile p.yaml --base-url ...` | ~3–5 min |
| Compare two builds or flags | `sonde-llm measure ...` + `sonde-llm verdict out/*.json --guard` | ~2 min / block |
| Quantization or kernel KL vs. reference | `sonde-llm kl record` (once) → `sonde-llm kl score --ref ref.json` | ~1–2 min |
| KL across checkpoints, corpora and boots | `sonde-llm kl table results/ --markdown-out kl-table.md` | seconds |
| Full promotion and charts | `gate --replay --strict` → `bench --mode qualify` → `render` | ~8 min |

## Commands

### Qualify and gate

| Command | Touches server | Description |
|---|---|---|
| `preflight` | No | Statically parses launcher scripts (`brush-parser`, never executed) and checks flags, Day-0 settings (`N17`), parsers, context margin, and client config. |
| `check` | Yes | Runs capability and contract probes (`N01–N13`, optional `N18` `/v1/messages`, `N19` cache identity, `image-ingest`); `--replay` adds growing multi-agent sessions. |
| `cliff` | Yes (loads) | Tests long-context concurrency (`N14`), cold prefill contention beside decode (`N15`), and GPU/host telemetry (`N16`). |
| `gate` | Yes | Runs `preflight` → `check` (+ `--replay`) → `cliff` under one wall-clock budget; aborts before hitting the server if `preflight` fails. `--smoke` runs a fast boot check. `--only <row>` replays one row's own probe (`--repeats`, `--concurrency`, `--max-tokens`, `--margin` for the first answer token's logprob margin); its report is never gate evidence. |
| `identity` | `record` only | Records greedy token IDs for six frozen prompts (`record`) and reports the first token divergence between two runs (`compare`). |
| `kl` | `record`, `score`, `sample` | Measures next-token KL divergence, top-1/top-5 agreement, and `\|Δ logprob\|` against a reference using either the built-in frozen corpus or a custom `--corpus` (`kl sample` generates deterministic long-context corpora at 16K/64K+). Records and reports read and write plain or `.json.gz`. `kl table` joins comparison reports across checkpoints, corpora and boots offline: every run, boot spread, per-category ranges, controls, missing arms, and which orders the runs resolve. |
| `boot-audit` | No | Parses vLLM or TabbyAPI boot logs into phase timings, KV pool size, and warnings; `--baseline` flags regressions. |

### Benchmark and compare

| Command | Touches server | Description |
|---|---|---|
| `bench` | Yes (loads) | Fixed-work floor/ceiling qualification (`--mode qualify`, each cell with the server's peak KV use and preemptions when it exports metrics; `--no-telemetry` reads none) or closed-loop concurrency sweep (`--mode sweep`); `--kl-report` attaches a `kl` comparison to the receipt. |
| `measure` | Yes (loads) | Collects one synchronized steady-state block for paired A/B testing (`--seed`, `--block`, `--arm`, `--class identical\|numerics`). |
| `verdict` | No | Offline paired sequential test over `measure` blocks: outputs `PASS`, `FAIL`, `VOID`, or `MORE` (`--guard` for 4% regression-guard mode). |
| `diff` | No | Compares two receipts cell by cell (or two sweeps by knee and peak) and fails past `--threshold-pct`; notes when their workloads differ (naming the components) or one is unknown. |

### Publish and maintain

| Command | Touches server | Description |
|---|---|---|
| `init` | No | Generates a Day-0 `serve.sh` and `profile.json` starter for vLLM or TabbyAPI with digest-pinned images and caches. |
| `render` | No | Deterministically renders SVG charts (discrete decode concurrency, stacked prefill + decode-at-depth), a 1600×900 PNG card, Markdown tables, and README managed blocks. |
| `history` | No | Scans a results directory into a deterministic, newest-first Markdown progression table (plus optional JSON index), with each receipt's build and workload and the components that changed at a workload boundary. |
| `recipe` | No | `init` scaffolds a public recipe repo; `lint` enforces prose rules, README editorial budgets (size, paragraph length, bullet caps, dense cells, leaked lab jargon, plus the owner's private patterns with `--deny-file`), SHA-named cards, managed blocks, and SPDX headers. |
| `release` | Serving unit | Digest-pinned Docker workflow: `bake` one image ID, `manifest` binds it to a checkpoint and resolved serving flags, `promote` it (image and manifest pins) with automatic rollback, `publish` the exact promoted digest; `--waive` accepts one named FAIL row of one receipt, with its reason, without changing the receipt. |
| `hygiene` | No | Scans a working tree (and optionally git history) for credentials and private deny-list patterns. |

Run `sonde-llm <command> --help` for full options.

## Exit codes and security

- **Exit codes:** `0` PASS (or WARN without `--strict`), `1` FAIL (or WARN with `--strict`), `2` invalid input / config / incomparable blocks, `3` `verdict` needs another block pair (`MORE`).
- **Machine output:** `--json-out <file>` writes the structured report.
- **Security defaults:**
  - API keys are passed by environment variable name (`--api-key-env OPENAI_API_KEY`), never as raw values.
  - HTTP redirects are refused and proxies are bypassed so credentials cannot leak to another host.
  - `preflight` parses shell scripts statically without executing them.
  - Model-generated code checks execute in a sandboxed Python subprocess (`monty`).

## Documentation

- [Needs registry](NEEDS.md) — every check (`N01–N19`), motivating incident, and probe.
- [Target profiles](docs/profiles.md) — profile schema, annotated example, and Day-0 acceptances.
- [Benchmarking and sweeps](docs/benchmarking.md) — qualification cells, decode aggregates, sweep knee detection, rendering, and history.
- [Comparing builds](docs/comparing.md) — paired sequential `measure` & `verdict`, change classes, `--guard`, and teacher-forced `kl`.
- [KL records](docs/kl-records.md) — the record schema for external KL producers: fields, units, positions and alternatives, the `producer` block, a minimal example.
- [Recipe images and release](RECIPES.md) — staged recipe Dockerfiles from bind-mounted experiments to digest-pinned releases.
- **Agent skills:** [serve-optimize](skills/serve-optimize/SKILL.md), [serve-qualify](skills/serve-qualify/SKILL.md), [serve-release](skills/serve-release/SKILL.md).

## Development

`scripts/qc.sh` runs formatting, clippy (`-D warnings`), lean and full feature builds, integration tests (mock servers on `127.0.0.1`), and `sonde-llm hygiene` (set `QC_DOCKER=1` to also verify the distroless image). Contributor guidelines live in [CLAUDE.md](CLAUDE.md).

## License

MIT — see [LICENSE](LICENSE).
