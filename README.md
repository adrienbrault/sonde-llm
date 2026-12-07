# sonde-llm

**Qualify, gate, benchmark, and release self-hosted OpenAI-compatible LLM servers for real coding-agent workloads.**

Works with **vLLM**, **SGLang**, **TabbyAPI**, **llama.cpp**, or any OpenAI-compatible gateway (plus optional Anthropic `/v1/messages` compatibility routes).

---

## Why `sonde-llm`?

A single short chat request proving `"2 + 2 = 4"` tells you almost nothing about whether a server survives real coding agents. Coding agents resend growing 100K+ token histories with screenshots, tool calls, cancellations, and prior reasoning — several sessions at a time.

`sonde-llm` tests what agents actually depend on, with every check tied to a real serving failure mode in [NEEDS.md](NEEDS.md):

- **Agent contract (N01–N13, N18)** — screenshots survive the entire resent history, prefix caches actually reuse and report usage, reasoning efforts reach the chat template, reasoning stays separated and round-trips in history, tool calls parse cleanly (including literal `</think>` / `<tool_call>` delimiters), and Anthropic `/v1/messages` streams real thinking and `tool_use` blocks.
- **Correctness at speed & depth (N12, N19)** — fast decode stays coherent and accurate, a stop sequence ends the answer exactly where it starts (even when a speculative decoder accepts it mid-batch), deep-context needles are retrieved over cached prefixes, greedy token-level identity catches silent regressions, and prefix-cache hits match cold output.
- **Performance cliffs & hardware health (N14–N16)** — concurrent long-context sessions do not collapse, a cold 60K prefill does not freeze active decode streams, and GPU VRAM headroom, ECC errors, Xids, preemptions, and host RAM stay healthy under load.
- **Honest benchmarks & paired A/B verdicts** — floor vs. ceiling receipts, chained prefix-cached prefill curves across context depths (`4K → full context`), closed-loop concurrency sweeps to the knee, sequential paired `measure`/`verdict` comparisons, teacher-forced `kl` divergence, and zero-drift Docker releases where every published chart and README table is rendered directly from JSON receipts.

## Install

Requires Rust 1.98+ (or Docker):

```sh
# Install from source
cargo install --path .

# Or build a static non-root distroless container
docker build -t sonde-llm .
```

Default Cargo features are `render` (SVG charts, 1600×900 PNG recipe cards, Markdown tables) and `tokenizer` (local `tokenizer.json` sizing). Build the lean core without them via `cargo build --no-default-features`.

## Quick start

### 1. Probe any running server (zero config)

```sh
# Discover the served model and report what capabilities work
sonde-llm check --base-url http://127.0.0.1:8000/v1

# Add the growing multi-agent replay (screenshots, >100K context, cancellation, concurrency)
sonde-llm check --base-url http://127.0.0.1:8000/v1 --replay
```

Without a profile, `sonde-llm` runs in **discovery mode**: absent capabilities report `SKIP` and surprising behavior reports `WARN`.

### 2. Enforce a recipe's full contract

```sh
# Static offline check of your launcher and profile (<1 s, never executes the script)
sonde-llm preflight --launcher serve.sh --profile profile.yaml --strict

# Fast post-boot smoke check (~1 min)
sonde-llm gate --base-url http://127.0.0.1:8000/v1 --profile profile.yaml --smoke

# Full promotion gate: preflight + check + multi-agent replay + cliff + telemetry
sonde-llm gate --base-url http://127.0.0.1:8000/v1 \
  --profile profile.yaml --launcher serve.sh --replay --strict --json-out gate.json
```

With a profile, every declared requirement is enforced and any miss is `FAIL`.

### 3. Benchmark, render, and release

```sh
# Qualify and write a publishable receipt.json
sonde-llm bench --base-url http://127.0.0.1:8000/v1 \
  --profile profile.yaml --mode qualify --gate-report gate.json --receipt-out receipt.json

# Render SVG charts, recipe card PNG, Markdown tables, and update README managed blocks
sonde-llm render --receipt receipt.json --out docs/ --readme README.md --history-dir results/
```

### 4. Start a new model recipe from Day 1

```sh
sonde-llm recipe init my-model-recipe --name "Model on 2x GPU" --author "Your Name"
sonde-llm init --engine vllm --model org/model-id --served-name my-model \
  --out my-model-recipe/scripts --tp 2 --interconnect pcie \
  --reasoning-parser deepseek_r1 --tool-parser deepseek_v3
```

`recipe init` scaffolds a clean public recipe repository (README with managed blocks, staged Dockerfile, LICENSE, `THIRD_PARTY.md`, SPDX headers) that passes `recipe lint` and `hygiene` on its first commit. Host-specific glue (GPU locks, private paths, gateways) stays in your private repo and wraps the starter.

## Typical workflow

```mermaid
flowchart LR
    A["1. preflight\nStatic check (<1 s)"] --> B["2. gate --smoke\nPost-boot sanity (~1 min)"]
    B --> C["3. Tune & Compare\nsweep · measure + verdict · kl"]
    C --> D["4. Qualify\ngate --replay --strict\nbench --mode qualify"]
    D --> E["5. Ship\nrelease bake/promote/publish\nrender charts & README"]
```

| Stage | Command | Typical time |
|---|---|---|
| Before stopping a live server | `sonde-llm preflight --launcher serve.sh --profile p.yaml --strict` | < 1 s |
| Right after every boot | `sonde-llm gate --smoke --profile p.yaml --base-url ...` | ~1 min |
| Explore concurrency knee | `sonde-llm bench --mode sweep --profile p.yaml --base-url ...` | ~3–5 min |
| Compare two builds / flags | `sonde-llm measure ...` + `sonde-llm verdict out/*.json --guard` | ~2 min / block |
| Quantization or kernel numerics vs. a reference | `sonde-llm kl record` once on the reference, `sonde-llm kl score --ref ref.json` per candidate | < 1 min |
| Promotion & public numbers | `gate --replay --strict` → `bench --mode qualify` → `render` | ~8 min |

*Times reflect a dual-GPU host with a 262K window prefilling ~12.7K tok/s; deep cold prefill dominates smoke and cliff duration.*

## Commands

### Qualify & Gate

```mermaid
flowchart TD
    P["preflight (offline, inert shell parse)\nDay-0 settings N17 · parsers · context margin"] -->|FAIL| STOP["Stop before touching server"]
    P -->|PASS| L["check (live listener)\nN01-N13 · N18 /v1/messages · N19 cache identity"]
    L --> R["--replay (multi-agent session)\ngrowing tools + screenshots · deep context · mid-stream cancel"]
    R --> C["cliff (load & hardware health)\nN14 long-concurrency · N15 prefill contention · N16 VRAM/ECC/Xid"]
    C --> G["gate.json (PASS / WARN / FAIL)"]
```

| Command | Touches server | Description |
|---|---|---|
| `preflight` | No | Inertly parses launcher scripts (never executed) and checks flags, Day-0 settings (N17), parsers, context margin, and client config. |
| `check` | Yes | Runs capability and contract probes (N01–N13, optional N18 `/v1/messages`, N19 cache identity); `--replay` adds growing multi-agent sessions. |
| `cliff` | Yes (loads) | Stress-tests long-context concurrency (N14), prefill-during-decode contention (N15), and Prometheus/GPU health (N16). |
| `gate` | Yes | Runs `preflight` → `check` (+ `--replay`) → `cliff` under one wall-clock budget; stops before the server if preflight fails. `--smoke` runs a ~1 min broken-boot check. |
| `identity` | `record` only | Records token-level greedy outputs for six frozen prompts (`record`) and locates the exact first divergence between two runs (`compare`). |
| `kl` | `record`, `score` | Scores a frozen corpus (code, math, JSON/tool syntax, prose) teacher-forced on `/v1/completions` and measures a candidate's next-token distributions against a reference's: mean/p95 KL, top-1/top-5 agreement, \|Δ logprob\|, the worst positions (`--max-kl`, `--min-top1`). |
| `boot-audit` | No | Parses vLLM or TabbyAPI boot logs into phase timings, KV pool size, and warning flags; `--baseline` highlights regressions. |

### Benchmark & Compare

| Command | Touches server | Description |
|---|---|---|
| `bench` | Yes (loads) | Fixed-work floor/ceiling qualification (`--mode qualify`, publishable) or adaptive closed-loop concurrency sweep (`--mode sweep`, exploration); `--kl-report` attaches a `kl` comparison so speed and divergence travel together. |
| `measure` | Yes (loads) | Collects one synchronized steady-state block for A/B testing (`--seed`, `--block`, `--arm`, `--class identical\|numerics`). |
| `verdict` | No | Offline paired sequential statistical test over `measure` blocks: decides `PASS`, `FAIL`, `VOID`, or `MORE` (`--guard` for 4% regression-guard mode). |
| `diff` | No | Compares two receipts cell by cell (or two sweeps by knee and peak) and fails on regressions past `--threshold-pct`. |

### Publish & Maintain

| Command | Touches server | Description |
|---|---|---|
| `init` | No | Generates a Day-0 `serve.sh` and `profile.json` starter for vLLM or TabbyAPI with digest-pinned images and caches. |
| `render` | No | Deterministically generates SVG charts, a 1600×900 PNG recipe card, Markdown tables, `card-data.json`, and updates README managed blocks. |
| `history` | No | Scans a results directory into one deterministic, newest-first Markdown progression table (plus optional JSON index). |
| `recipe` | No | `init` scaffolds a public recipe repo; `lint` validates prose, SHA-named cards, managed blocks, and SPDX provenance before commits. |
| `release` | Serving unit | Zero-drift Docker workflow: `bake` one image ID, `promote` by digest with automatic rollback, `publish` that exact digest. |
| `hygiene` | No | Scans a repository (and optionally git commit history) for credentials and private deny-list patterns. |

Run `sonde-llm <command> --help` for full flags and options.

## Exit codes & security

- **Exit codes**: `0` PASS (or WARN without `--strict`), `1` FAIL (or WARN under `--strict`), `2` invalid input / config / incomparable blocks, `3` `verdict` needs another block pair (`MORE`).
- **Structured output**: `--json-out <file>` writes the complete machine-readable report.
- **Safe by default**:
  - API keys are passed only by environment variable name (`--api-key-env OPENAI_API_KEY`), never as raw values.
  - HTTP redirects are refused and proxies are bypassed so credentials never leak to another host.
  - `preflight` parses shell launchers statically (`brush-parser`) and never executes them.
  - Model-written code checks run inside a sandboxed Python subprocess (`monty`).

## Documentation

- [Needs registry](NEEDS.md) — Every check (`N01`–`N19`), its motivating incident, and the exact probes that enforce it.
- [Target profiles](docs/profiles.md) — Profile schema, annotated example, static launcher boundaries, and Day-0 acceptances.
- [Benchmarking & sweeps](docs/benchmarking.md) — Floor/ceiling qualification, honest decode aggregates, sweep knee detection, rendering, and history.
- [Comparing builds](docs/comparing.md) — Paired sequential `measure` & `verdict`, change classes, boot floors, `--guard` regression mode, and teacher-forced logprob divergence (`kl`).
- [Recipe images & release](RECIPES.md) — Laying out a staged recipe Dockerfile from bind-mounted experiments to digest-pinned releases.
- **Agent skills**: [serve-optimize](skills/serve-optimize/SKILL.md), [serve-qualify](skills/serve-qualify/SKILL.md), [serve-release](skills/serve-release/SKILL.md).

## Development

`scripts/qc.sh` runs the full verification bar (`cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`, lean & full feature checks, integration tests, and `sonde-llm hygiene`; set `QC_DOCKER=1` to also verify the distroless image). Integration tests bind mock servers to `127.0.0.1`.

Contributor and agent guidelines live in [CLAUDE.md](CLAUDE.md).

## License

MIT — see [LICENSE](LICENSE).
