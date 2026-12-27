---
name: quant-card
description: Gate quantized checkpoint fidelity and generate Hugging Face quant model cards with sonde-llm (`kl`, `numerics`, `identity`, `quant-card`, `hygiene`). Use when evaluating a quantized checkpoint against a BF16/FP8 reference, checking decode-path KL divergence, or rendering dark-mode Pareto/category charts and a Hugging Face README.md.
---

# Quantization gating and model card

Use `sonde-llm` to measure checkpoint fidelity against a reference and generate a reproducible Hugging Face model card without hand-rolling chart or README scripts.

## 1. Measure fidelity against the reference

Choose the gate matching what changed:

- **Teacher-forced prompt logprob KL (primary quant accuracy metric):**
  1. Record the BF16 / reference model once (add `--corpus-preset extended` for the 8-domain corpus covering `code`, `structured`, `stem`, `agentic`, `long_context`, `multilingual`, `chat`, and `raw_anchor`):
     `sonde-llm kl record [--corpus-preset extended] --base-url <ref-url>/v1 --profile <profile> --image-digest <sha256> --out ref-kl.json`
  2. Score each quantized candidate against that reference (reports Mean/p95 KL, Top-1/Top-5, High-Confidence Flips at `p ≥ 0.90`, and Perplexity / ΔPPL; add `--card-out cand-kl.png` for a standalone 1600×900 dark PNG card):
     `sonde-llm kl score --ref ref-kl.json --base-url <cand-url>/v1 --profile <profile> --image-digest <sha256> --json-out cand-kl.json [--card-out cand-kl.png]`
  3. Attach `--kl-report cand-kl.json` to `sonde-llm qualify` so throughput and KL divergence travel together in the receipt (and appear in `sonde-llm compare --html --card-out`).

- **Multi-stream decode-path KL (`WITHIN_FLOOR` / `SHIFT`):**
  For deep-context or KV/kernel numerics checks along greedy decode trajectories:
  1. Capture 1–2 baseline references:
     `sonde-llm numerics --base-url <ref-url>/v1 --label ref1 --save-ref ref1.json`
  2. Gate the candidate live (or offline via `--cand cand.json`):
     `sonde-llm numerics --base-url <cand-url>/v1 --ref ref1.json --json-out numerics-verdict.json`
  Exits 0 on `WITHIN_FLOOR`, 1 on `SHIFT`.

- **Greedy token identity (lossless / kernel exactness):**
  `sonde-llm identity record` on the reference, then `sonde-llm identity compare` against the candidate (or `sonde-llm identity repeat` to check whether a server's greedy decode forks on its own).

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
