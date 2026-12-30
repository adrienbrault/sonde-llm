---
name: quant-card
description: Gate quantized checkpoint fidelity and generate Hugging Face quant model cards with sonde-llm (`kl`, `numerics`, `identity`, `quant-card`, `hygiene`). Use when evaluating a quantized checkpoint against a BF16/FP8 reference, checking decode-path KL divergence, or rendering dark-mode Pareto/category charts and a Hugging Face README.md.
---

# Quantization gating and model card

Use `sonde-llm` to measure checkpoint fidelity against a reference and generate a reproducible Hugging Face model card without hand-rolling chart or README scripts.

## 1. Measure fidelity against the reference

Choose the gate matching what changed:

- **Teacher-forced prompt logprob KL (primary quant accuracy metric):**
  1. Record the BF16 / reference model once (defaults to the 8-domain `extended` corpus covering `code`, `structured`, `stem`, `agentic`, `long_context`, `multilingual`, `chat`, and `raw_anchor`; pass `--concurrency 4` to pipeline short/medium items, or sample a chat-templated `sampled/v2` suite first with `sonde-llm kl sample --base-url <ref-url>/v1 --out corpus.json.gz`, which defaults to `--concurrency 4`, and pass `--corpus corpus.json.gz`; add `--depths 16000,64000` for real long-context KV/RoPE):
     `sonde-llm kl record [--corpus corpus.json.gz] [--concurrency 4] --base-url <ref-url>/v1 --profile <profile> --image-digest <sha256> --out ref-kl.json`
  2. Score each quantized candidate against that reference (reports Mean/p95 KL, bounded Total Variation mean / CVaR 10% / CVaR 1% with item-level bootstrap `±` SE and top-k tail bound, Answer Nats, Top-1/Top-5, Margin-confident flips at `≥ 1 nat` + Preserved Continuations, `p ≥ 0.90` flips, ΔPPL, and CoT hesitation-marker drift; add `--early-stop` with `--max-kl` / `--max-tv` / `--max-cvar1-tv` / `--min-top1` on inner-loop trials to abort failing quants after a few items, `--concurrency 4` for fast short/medium screening, and `--card-out cand-kl.png` for a standalone 1600×900 dark PNG card):
     `sonde-llm kl score --ref ref-kl.json [--corpus corpus.json.gz] [--concurrency 4] [--early-stop --max-kl 0.05 [--max-tv 0.05] [--max-cvar1-tv 0.40]] --base-url <cand-url>/v1 --profile <profile> --image-digest <sha256> --json-out cand-kl.json [--card-out cand-kl.png]`
  3. **Prune multi-arm screening sweeps (`kl select`):** once 2+ candidate records exist, run `sonde-llm kl select --ref ref-kl.json cand1.json cand2.json ... --corpus corpus.json.gz --corpus-out pruned.json.gz` to run a G-theory reliability study (`G`, `Phi`, `n(G >= 0.90)`) and emit a SHA-verified high-signal subset for faster inner-loop iteration (still score final candidates on the full corpus).
  4. Attach `--kl-report cand-kl.json` to `sonde-llm qualify` — or fuse KL directly into one qualification boot with `sonde-llm qualify --kl-ref ref-kl.json [--kl-corpus corpus.json.gz] [--kl-max-kl 0.05]` — so throughput and KL divergence travel together in the receipt and appear in `sonde-llm compare --html --card-out`.

- **Multi-stream decode-path KL (`WITHIN_FLOOR` / `SHIFT`):**
  For deep-context or KV/kernel numerics checks along greedy decode trajectories:
  1. Capture 1–2 baseline references:
     `sonde-llm numerics --base-url <ref-url>/v1 --label ref1 --save-ref ref1.json`
  2. Gate the candidate live against one or more `--ref` files (auto-inherits streams/batch/depth/length/top-k/seed from the first `--ref`; pass `--save-ref cand.json` to keep the capture for zero-boot offline `--cand cand.json --ref other.json` re-comparisons, `--early-stop` to abort early on proven shifts, or fuse directly into `sonde-llm qualify --numerics-ref ref1.json`):
     `sonde-llm numerics --base-url <cand-url>/v1 --ref ref1.json [--ref ref2.json] --save-ref cand.json [--early-stop] --json-out numerics-verdict.json`
  Exits 0 on `WITHIN_FLOOR`, 1 on `SHIFT`.

- **Greedy token identity & reasoning drift (lossless / kernel exactness):**
  `sonde-llm identity record` on the reference, then `sonde-llm identity compare` against the candidate (reports first diverging token ID plus CoT reasoning length ratio & hesitation count delta; use `sonde-llm identity repeat` to check whether a server's greedy decode forks on its own).

## 2. Generate Pareto/category charts and HF `README.md`

Write a `sonde-llm/quant-card/v1` JSON spec listing the reference and quantized points (`gpu_gib`, optional `host_gib`/`disk_gib`/`kv_pool_tokens`, `mean_kl` or `kl_frozen_json`/`kl_sampled_json`, optional category breakdowns, eval scores, and `credits` attributing any adapted quant format, calibration dataset, or kernel trick), then run:

```bash
sonde-llm quant-card \
  --spec quant-card.json \
  --out-dir <hf-repo>/assets \
  --readme-out <hf-repo>/README.md \
  --png
```

- Writes dark-mode opaque `pareto.svg` (and `categories.svg` when categories are present), plus `.png` rasterizations with `--png`.
- Updates `<hf-repo>/README.md` safely: refuses to overwrite an existing README that lacks `sonde-llm:quant-table` managed markers unless `--force` is passed.

## 3. Hygiene check before publishing to Hugging Face

```bash
sonde-llm hygiene <hf-repo> --deny-file <private-deny-file> --git-history
```

Done when it prints `HYGIENE_OK` and every chart, table row, and checkpoint revision in the README traces back to a saved `kl` / `numerics` / `qualify` receipt. Keep personal agent sessions and session-derived workload measurements out of public model cards.
