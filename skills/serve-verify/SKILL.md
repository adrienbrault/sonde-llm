---
name: serve-verify
description: Verify any OpenAI-compatible `/v1` LLM server (llama.cpp, MLX, vLLM, SGLang, TabbyAPI, or bare-metal custom CUDA/ROCm/Metal engines) with zero profile config: capability check, quick dark-PNG benchmark card, 8-domain teacher-forced KL (high-confidence flips + ΔPPL), side-by-side comparison cards, and attribution provenance (`recipe credit` / `--credit`). Use when testing a custom engine, evaluating a quant or kernel tweak, or producing verifiable speed/fidelity screenshots.
---

# Verify any `/v1` server (zero config)

Engine-agnostic verification loop for bare-metal engines, custom quantizers, and kernel experiments—no Docker, profile YAML, or host adapter required. `sonde-llm <command> --help` is the full flag reference.

| Goal | Command | Output |
|---|---|---|
| Contract & streaming sanity | `check` | N01–N13 checklist (tools, thinking, prefix cache, streaming) |
| Fast speed + dark card (~1–2 min) | `bench --quick --card-out bench.png` | `receipt.json` + 1600×900 dark PNG (auto-detects NVIDIA/AMD/Apple Silicon on localhost) |
| Quant / kernel fidelity + dark card | `kl record --corpus-preset extended` → `kl score --card-out kl.png` | Mean/p95 KL, Top-1/Top-5, High-Conf Flips (`p ≥ 0.90`), ΔPPL, 8-domain breakdown |
| Honest before/after comparison | `compare --arm base=... --arm cand=... --card-out compare.png` | Color-coded Δ% PNG card + optional `--html` / `--markdown-out` |
| Kernel exactness | `identity record` → `identity compare` | First diverging token ID + surrounding text |

## 1. Record attribution before benchmarking

Whenever you adapt, port, or build on another repo's kernel, patch, quant format, calibration set, or serving trick, record credit immediately so it travels automatically onto receipts, dark PNG cards, and READMEs:

```sh
# Persistent (stored in SOURCE-INVENTORY.json, auto-loaded by bench, qualify, and kl --card-out):
sonde-llm recipe credit . \
  --author "@handle" \
  --repo "https://github.com/org/repo" \
  --commit "<sha-or-tag>" \
  --kind adapted \
  --what "short description of the trick"

# Or one-off on a standalone run:
--credit "@handle (https://github.com/org/repo): short description of the trick"
```

Done when every borrowed trick or upstream patch behind the current change has an entry before the verification run starts.

## 2. Check the `/v1` contract

```sh
sonde-llm check --base-url http://127.0.0.1:8000/v1 [--api-key-env API_KEY] --json-out check.json
```

To enforce model- or hardware-specific thresholds (context window, parsers, cliff budgets, VRAM floor), generate an annotated `./sonde-llm.yaml` once with `sonde-llm init --profile-only` (auto-discovered from cwd or `$SONDE_PROFILE`; pass `--no-profile` to force zero-config discovery).

Add `--replay` to test growing multi-turn sessions with prefix reuse and mid-stream cancellation. Done when every supported capability is `PASS` and any `WARN`/`FAIL` row's `detail` and `fix` have been inspected.

## 3. Measure speed and render a shareable dark card

```sh
sonde-llm bench --quick \
  --base-url http://127.0.0.1:8000/v1 \
  --recipe-name "Model + Quant/Engine" \
  --out bench.json \
  --card-out bench.png
```

Runs `floor@c1`, `floor@c4`, cached `ceiling`, a `4K → 32K` prefill ramp (auto-capped to the server's context window), and greedy determinism, auto-detecting local NVIDIA (`nvidia-smi`), AMD ROCm (`amd-smi`/`rocm-smi`), or Apple Silicon (`sysctl`) hardware on localhost. Pass `--no-telemetry` if the server exposes no `/metrics` endpoint.

Done when `bench.json` has zero cell errors (`err = 0`) and `bench.png` is written.

## 4. Gate quant or kernel fidelity with teacher-forced KL

1. Record the BF16 / baseline reference once on the 8-domain frozen corpus (`code`, `structured`, `stem`, `agentic`, `long_context`, `multilingual`, `chat`, `raw_anchor`):

```sh
sonde-llm kl record \
  --corpus-preset extended \
  --base-url http://127.0.0.1:8000/v1 \
  --label BF16 \
  --out ref-kl.json
```

2. Score each candidate against that reference (auto-detects the corpus preset from `ref-kl.json`):

```sh
sonde-llm kl score \
  --ref ref-kl.json \
  --base-url http://127.0.0.1:8001/v1 \
  --label "MyQuant-3.5bpw" \
  --json-out cand-kl.json \
  --card-out cand-kl.png
```

Report **Mean KL (nats)**, **Top-1 / Top-5**, **High-conf flips (`p ≥ 0.90`)**, **ΔPPL (%)**, and the worst domain. For lossless kernel changes, also run `sonde-llm identity record` on both builds and `sonde-llm identity compare base-id.json cand-id.json`.

Done when `cand-kl.json` and `cand-kl.png` are saved (or `kl score` reports clearly that the engine lacks prompt logprobs).

## 5. Compare arms side by side

```sh
sonde-llm compare \
  --arm base=base-bench.json \
  --arm cand=cand-bench.json \
  --kl base=base-kl.json \
  --kl cand=cand-kl.json \
  --card-out compare.png \
  --html compare.html
```

Done when `compare.png` (and optional `compare.html`) shows both speed and fidelity deltas together against the baseline.

## When to graduate to full lab skills

- Multi-day optimization, Kineto profiling, or paired `measure`/`verdict` A/B loops → [`serve-optimize`](../serve-optimize/SKILL.md)
- Full profile-enforced `qualify` gates and recipe publishing → [`serve-qualify`](../serve-qualify/SKILL.md)
- Hugging Face quant Pareto cards (`sonde-llm quant-card`) → [`quant-card`](../quant-card/SKILL.md)
- Digest-pinned Docker `bake` / `promote` / `publish` / `ship` → [`serve-release`](../serve-release/SKILL.md)
