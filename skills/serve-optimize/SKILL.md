---
name: serve-optimize
description: Optimize a new or existing LLM serving recipe end-to-end with sonde-llm: roofline ceiling math, Day-0 boot-time optimization, 60 s smoke gating, Kineto step profiling, isolated microbenchmark hill-climbing, and guarded serving confirmation. Use when bringing up a new model or planning the next performance wave.
---

# Optimize a serving recipe

Systematic, low-waste optimization loop for OpenAI-compatible LLM servers. Complements `serve-qualify` (contract verification) and `serve-release` (digest bake, promote, publish). Every phase ends on a hard gate so GPU time is spent only on proven bottlenecks.

| Phase | Goal | Typical time |
|---|---|---|
| 0. Roofline + Day-0 starter | Know physical ceiling; start at ~85–90% of optimal on Boot #1 | 5 min (CPU) |
| 1. Boot-time optimization | Shrink restart latency before running dozens of experiment boots | 15–30 min |
| 2. Smoke & baseline | Prove correctness, cliffs, and VRAM floor on Boot #1 | ~6 min |
| 3. Profile first | Measure real step-time shares (`c1/c4/c8+`); skip buckets <20% | ~15 min |
| 4. Isolated hill-climb | Optimize #1 bucket in 5–10 s microbenchmarks before touching full serving | 30–120 min |
| 5. Guarded confirmation & ship | Confirm end-to-end gain, check regressions, release & render | ~15 min |

## 0. Roofline ceiling, landscape survey, and Day-0 starter (CPU only)

1. **Compute the physical decode roofline** before tuning a single flag:
   - `weight_floor_ms = active_weight_bytes_per_step / aggregate_HBM_bandwidth_B_per_s × 1000`
   - `tok_s_ceiling ≈ (1000 / weight_floor_ms) × expected_accepted_tokens_per_step`
   - Record this number. If Day-0 is at `<50%` of roofline, major kernel/graph/config gains remain; if `>80%`, focus on speculative decoding, KV capacity, concurrency, or collectives instead of minor flags.
2. **5-minute landscape survey & provenance (before writing custom kernels):** check upstream engine PRs/nightlies, existing community/official drafters (`MTP`, `DFlash2`, `EAGLE3`), and proven MoE/GEMM backends (`Humming`, `FlashInfer`, etc.) for this architecture. Whenever you adapt or build on another repo's kernel, patch, calibration set, or serving trick, record credit immediately with `sonde-llm recipe credit <recipe> --author <author> --repo <url> --commit <sha> --kind adapted --what "<summary>"` (or `--credit` on `bench`/`qualify`) so provenance travels automatically into `SOURCE-INVENTORY.json`, receipts, PNG cards, and READMEs.
3. **Default to lossless + `c16` from Day 0:**
   - Optimize **losslessly** on top of the chosen checkpoint and approved KV precision (kernels, scheduling, target-verified drafters); never propose lossy dense/lm_head re-quantization unless the user asks.
   - Include **`c1 / c4 / c8 / c16`** (`--max-num-seqs 16`) in the Day-0 profile from the start so receipt comparability never breaks mid-sprint.
   - Whenever raising `--max-num-batched-tokens > 2048`, **always pair `--long-prefill-token-threshold 2048`** so lone prefills run fast without causing decode pauses on concurrent streams.
4. **Start the recipe as its own repository on Day 1**, before Boot #1, public-ready from its first commit:
   - `sonde-llm recipe init <recipe> --name "<model> on <hardware>" --author <name> [--engine tabby]` scaffolds README.md in the fixed section order with the managed blocks `render --readme` fills, docs/CHECKPOINT.md and docs/CONFIGURATION.md (served flags with their reasons, and how the model, KV pool and slots fit), CLAUDE.md and its AGENTS.md symlink, a Dockerfile with one stage per release, LICENSE, THIRD_PARTY.md, SOURCE-INVENTORY.json, patches/README.md, scripts/host.env.example and .gitignore.
   - `sonde-llm init --out <recipe>/scripts` (`--engine`, `--model`, `--served-name`, `--tp`, `--interconnect`, parsers, `--image-digest`) writes the Day-0 starter there: `scripts/serve.sh` and `scripts/profile.json`. Add `overlay/` for the bind-mounted patched files of Phase 1 and `bench/results/` for receipts.
   - Replace every `_To write` line, `git init`, and make commit #1 only once `sonde-llm recipe lint <recipe>` prints `RECIPE_LINT_OK` and `sonde-llm hygiene <recipe> --deny-file <private deny file> --git-history` prints `HYGIENE_OK`; both run again before every later commit.
   - Private host glue stays in the private infrastructure repository, never in the recipe: the real `scripts/host.env` (git-ignored in the recipe), GPU locks, gateway wrappers, scratch rounds, traces and raw logs. Its wrappers call the recipe's `scripts/serve.sh` rather than copying or editing it. Commit the recipe locally; pushing it public is the owner's call.
5. **Run static preflight** before stopping any live service:
   `sonde-llm preflight --launcher <recipe>/scripts/serve.sh --profile <recipe>/scripts/profile.json --strict`
   Fix every missing Day-0 setting (`fp8` KV, prefix caching, async scheduling, chunked prefill, PCIe IPC all-reduce for TP≥2, reasoning/tool parsers, compile-cache isolation) before Boot #1.
6. **CPU dry-run on limit/overlay changes:** whenever raising a serving limit (`max_num_seqs`, `max_model_len`, KV offload size) or mounting an overlay, grep the staged image + overlays for that limit and run a `--gpus none` config-init dry-run before taking GPUs down.

## 1. Optimize boot time FIRST (highest compound-interest win)

Do this before running any multi-boot experiment series. Saving 4 minutes per boot saves >1.5 hours over 25 trials.

1. **Measure the first boot's phase breakdown** from server logs: weight load time, `torch.compile` / AOT compile time, Triton/FlashInfer autotune time, CUDA graph capture time, and warmup time.
2. **Eliminate repeat cold work:**
   - Mount persistent, **image-digest-isolated** caches for `torch.compile`, Triton, FlashInfer, and autotune tables (never share AOT caches across engine/CUDA upgrades).
   - Verify **warm boot #2** skips compilation and autotune completely.
   - Keep weights on fast local NVMe (avoid network/slow-disk reads during load).
   - Capture only the CUDA graph shapes the workload actually uses; avoid redundant LoRA/bucket graph sets unless needed.
3. **Iterate without Docker rebuilds:** bind-mount patched `.py` files from the recipe's `overlay/` read-only (`-v overlay/patched.py:<installed>:ro`) over the pinned base image during experiments; bake an image only once a winner is ready to qualify.
4. **Chain back-to-back experiment windows:** when multiple trials are queued, keep the daily down between successful trials (restoring automatically on failure, abort, or end of batch) rather than paying a full daily restore between every trial.

## 2. Boot #1 smoke and baseline

1. Run `sonde-llm gate --smoke --base-url <url>/v1 --profile <profile.json> --json-out smoke.json`.
   - Must exit 0 with no FAIL: verifies basic coherence, deep-context recall, prefix reuse, post-262K decode (N14), VRAM headroom sampled *during* deep cold prefill (N16), and `0` uncorrected ECC errors.
2. Capture a baseline qualification receipt and reference KL record:
   `sonde-llm kl record --base-url <url>/v1 --profile <profile.json> --image-digest <sha256> --out ref-kl.json`
   `sonde-llm qualify --base-url <url>/v1 --profile <profile.json> --launcher <serve.sh> --boot-log boot.log --image-digest <sha256> --out-dir baseline/`
   Compare against Phase 0's roofline ceiling.

## 3. Profile before optimizing (no blind tuning)

Run one short Kineto / profiler capture across target concurrencies (`c1`, `c4`, `c8`, and `c16` if relevant) with fixed draft width, and reduce the traces with **`sonde-llm profile reduce`** (never write ad-hoc Python Chrome-trace parsers):

- **Integrated capture + reduce during `measure`:** pass `--pre-shape-cmd` / `--post-shape-cmd` (to start/stop the server's profiler around each shape) and `--profile-trace-dir <dir> --profile-reduce-preset <default|moe-sm80|moe-sm120|dense-cuda> --profile-reduce-out profile.json`.
- **Offline reduction of existing traces:** `sonde-llm profile reduce <trace.json[.gz]...> --preset <moe-sm80|moe-sm120|dense-cuda|default> [--buckets custom.json] --json-out profile.json`.
- **Critical-path, Amdahl priority queue & multi-stream overlap check before writing kernels:** run `sonde-llm profile what-if <trace.json[.gz]...> --preset <name> --scale "<REGEX=FACTOR>" [--targets-out targets.json]` to rank exposed operators by exact Amdahl ceiling (`primary_target` / `launch_bound_fuse` / `overlapped_skip`), verify how much of a target bucket is genuinely **exposed** on the critical path (vs hidden behind a sibling stream), and check `Multi-Stream Launch-Queue / SM Starvation` before investing in overlap or collective kernels.

Bucket step time into:
- MoE / MLP compute (by quant format)
- Dense GEMMs
- Collectives (all-reduce transfer vs rank-wait, all-gather)
- Attention + sparse indexer
- Speculative drafter + sampling
- Host / scheduler / GPU idle gap

**Gate:** Do not write custom kernels for any bucket owning `<20%` of the target step time unless a sharp non-linear cliff (e.g. a 2× jump at a specific row count) points to a trivial tile/threshold bug.

**Hypothesis fan-out (optional, recommended before Phase 4):** once the profile table is ready, fan out a short read-only brainstorm in parallel across multiple model families/sub-agents (15 min hard timeout, strict 5-idea cap per agent: target bucket, mechanism, projected % gain, cheapest falsification test). Deduplicate against the ledger, prefer ideas testable via isolated microbenchmarks or **within-boot runtime switches**, and rank the queue by `bucket_share × expected_gain / effort`. Only the driving agent touches GPUs or promotes winners.

## 4. Isolated hill-climbing (fast proxy yardsticks)

Never tune kernels or tile shapes inside a slow, noisy end-to-end speculative serving loop.

1. **CPU-only pre-GPU gate (run before booking a GPU):** clear every applicable CPU check on the real patched code (test the real functions, not toy simulators) until all pass:
   - **Python patches:** run `py_compile`, static AST checks for CUDA-graph host syncs (`.item()`/`.cpu()`/`.tolist()`/`.synchronize()`), pooled-stream or default-GPU-0 leaks (`device.index or 0`), and `mkstemp` mode clobbers; run unit/property tests against adversarial inputs (mixed-sign/tie/all-`-inf` BF16 tensors, malformed env strings, concurrency hangs with a hard timeout) with line coverage confirming newly added branches execute (`≥85%` on changed lines).
   - **Native C++ extensions:** compile with `-Wall -Wextra -Werror -fsanitize=address,undefined` (and `-fsanitize=thread` for concurrent queues/caches) and run CPU tests to catch OOB accesses, UB shifts, and lost-wakeup/eviction races.
   - **CUDA kernels:** compile offline on CPU (`nvcc -arch=sm_<XX> -cubin -Xptxas=-v` and `cuobjdump --dump-resource-usage`) and confirm zero register spills (`lmem == 0`, `STACK == 0`), barrier count within budget, and exact SM occupancy including architecture-reserved SMEM per CTA and carveout rounding.
   - **Artifact & symbol parity:** confirm patched files match the live built/loaded source paths and expected exported symbols (`nm -D`) rather than dead copies.
2. **Isolate the target op or subsystem:** build a 5–15 second standalone microbenchmark (exact served shapes, CUDA events / `triton.testing.do_bench`, `<0.3%` noise) with a hard exactness/tolerance check (`EXACT=PASS`, `MEDIAN_US=<float>`).
3. **Dirty-GPU & real-skew check for multi-stream / collective kernels:** before promoting any cross-stream overlap, barrier, or collective kernel from an idle microbench, re-test it under competing sibling-stream SM load and real captured per-rank / per-expert skew distributions (not uniform synthetic tensors on an idle GPU).
4. **Run a keep/restore loop:** edit → verify exactness → measure → keep if faster, auto-restore on discard or crash, and log 1 compact JSONL line per trial (never commit dead experiments or multi-MB raw dumps to the repo).
5. **Only advance winners** whose projected end-to-end exposed step gain (`profile what-if`) clears `≥2–3%` (or fixes a concrete cliff/capacity bottleneck).

## 5. Guarded serving confirmation and release

1. **Boot & GPU-budget discipline (no redundant boots):**
   - **≤ 1 boot per arm during a screen:** run cheap per-arm probes (`decode_agree`, cached-vs-cold two-turn, append TTFT) inside the same boot right after `measure` before stopping the server — never compose separate helper scripts that each boot, run a 2-minute probe, and stop.
   - **Winner-only KL and full fidelity:** pick the speed winner from `verdict` / step time first; run KL and full fidelity checks only on the winning arm (plus the control if not already recorded), never unconditionally on every arm in a screen.
   - **Qualify once per wave:** if a cheap sibling screen is already running or queued that could stack onto the same release, fold its winner in *before* spending ~1 h on `gate --strict` + `bench --mode qualify`.
   - **Match block count to the deciding metric:** use 3–4 blocks when step time + `--guard` decides; do not burn 6+ blocks chasing ±10% single-boot `c1` tok/s noise.
2. **Confirm on one serving boot:**
   - **Probe every post-edit kernel change live before baking:** after any kernel/barrier/threshold tweak following an earlier probe, re-run a ~45 s live prefill + decode check against the exact edited code before baking or starting a full qualification.
   - **In-boot runtime switches (never hand-roll HTTP A/B scripts):** put risky runtime choices (barriers, stream splits, dispatch thresholds) behind a file/command toggle and screen them with `sonde-llm measure --inboot-pairs <N> --run-dir <dir> --toggle-file <path>` (or `--toggle-cmd <cmd>`, `--pre-shape-cmd`/`--post-shape-cmd`) + `--off-val`/`--on-val`, then `sonde-llm verdict --run-dir <dir> --guard`.
   - **Keep fail-fast guards active on every newly baked image:** pass `--screen-first --baseline <daily-qualify.json>` (and optionally `--fail-fast-delta -3.0`, `--target-rse 0.005`, `--floor-deep-concurrency 1,8` for multi-stream coding-agent decode at depth reusing the prefill ramp's cached prefix, `--ceiling-shared-prefix` for ~4× faster shared-prefix `ceiling@c{max}` warm-up, fused `--kl-ref <ref-kl.json>`, and repeatable fused `--numerics-ref <ref-numerics.json>`) to `sonde-llm qualify`. `--baseline` prints live `% vs base` deltas on every cell in stderr and `status.json`, `--screen-first` defaults to concurrent `floor@c*` plus the lowest `>= 32k` baseline prefill rung, `--target-rse 0.005` stops floor cells at balanced prompt-cycle boundaries using within-prompt ANOVA RSE on Cycle 2+, `--kl-ref` runs `kl score --early-stop` right after `--screen-first` and attaches `kl.json` automatically before `cliff`/full `bench`, `--numerics-ref` runs multi-stream decode-path KL in the same boot (auto-matching ref shape and saving `numerics-capture.json` for zero-boot offline `--cand` re-comparisons against additional refs), and regressed candidates abort early with exit code 3 (`screen-abort.json` / `fail-fast-abort.json`) or exit 1 (`kl` / `numerics`) while winners continue in the same boot and reuse screened cells. When re-baselining a profile, `bench.floor_cycles`, `bench.floor_deep_max_tokens`, and `bench.prefill_decode_min_depth` cut qualify wall time further while preserving balanced prompt cycles.
   - For kernel/graph changes: measure `--class kernel` (one prompt set per block; step time decides, tokens per step reported apart; add `--target-rse 0.005` on multi-pass shapes to stop early once clean passes converge), check fixed-draft step time + `sonde-llm gate --smoke`, then `sonde-llm verdict --kl-report kl.json` (add `--guard` for the 4% regression margin; do not chase `±1%` end-to-end flatness proofs while adaptive speculative decoding is active). The KL report must be re-judged from its metrics against declared thresholds (a `status` label alone is not evidence) and bound to every paired candidate block's image digest, or the kernel `PASS` is withheld.
   - For numerics/quant/attention/drafter changes: run `sonde-llm kl score --ref ref-kl.json --base-url <url>/v1 --profile <profile.json> --image-digest <sha256> --json-out kl.json` (add `--early-stop --max-kl ...` to abort failing inner-loop trials after a few items via empirical-Bernstein e-processes, `--concurrency 4` for fast short/medium screening, or prune a multi-arm screening corpus with `sonde-llm kl select --ref ref.json cand1.json cand2.json --corpus corpus.json.gz --corpus-out pruned.json.gz`; use `sonde-llm numerics --early-stop` for multi-stream decode-path KL) and attach `--kl-report kl.json` (or pass `--kl-ref` directly to `qualify`) and `--boot-log boot.log` to `sonde-llm qualify` so TPS, KL divergence, and KV pool travel together in the receipt.
3. **Compare & ship cleanly:** compare receipts with `sonde-llm diff old.json new.json` or multi-arm `sonde-llm compare --arm base=old.json --arm cand=new.json --html compare.html --card-out compare.png` (never ad-hoc Python diff scripts). Verify any adapted upstream patches/tricks are recorded in `SOURCE-INVENTORY.json` (`sonde-llm recipe credit`) before running `serve-release` (`bake` → `qualify` → `promote` → `publish` → `release ship`) to update charts, README managed blocks, history, and cards deterministically.
4. **Record 1-line verdicts** in the track's ledger (winner, key number, receipt link) and archive superseded logs to keep startup context small.

## Execution & reporting discipline

- **Never stall the GPU on non-blocking questions:** keep the next lossless experiment running, bundle optional decisions at the end, **lead every question with your clear recommendation**, and explain jargon in plain English.
- **Lead with the `qualify` scoreboard, not `measure`:** `sonde-llm measure` (pure cached steady-state decode) is an internal A/B screening instrument. User-facing milestone and promotion reports must lead with a **one-row-per-recipe `sonde-llm bench --mode qualify` table** showing **`per-stream / total`** in every multi-stream cell and a **`KV pool`** column:

  ```markdown
  | Recipe | c1 | c4 (stream / total) | c8 (stream / total) | c16 (stream / total) | c16 ceiling (stream / total) | Prefill | KV pool |
  ```

- **Standard 4-line milestone summary** (under the table, after every arm/boot, unprompted):
  1. **Speed:** `c1 / c4 / c8 / c16` (`per-stream / total`) vs baseline
  2. **Contract:** `sonde-llm gate` (`PASS / WARN / FAIL`)
  3. **Memory:** KV pool size + host RAM used/available + min free VRAM
  4. **Next:** what is running now and any recommendation.
