# Comparing Builds (`measure`, `verdict` and `score`)

`measure` and `verdict` provide a rigorous, paired sequential A/B test for comparing two builds or serving settings. `measure` collects one **block** of synchronized steady-state passes on the server; `verdict` reads block receipts offline and decides `PASS`, `FAIL`, `VOID`, or `MORE`.

## Before a long A/A: `identity repeat`

`--class identical` decides on step time and needs tokens per step decided flat, which holds only when the same prompts give the same tokens pass after pass. Some servers fork alone at c1, others only when batched at c4 or c8, and a shape that samples without a fixed seed forks by design; tokens per step then follows the text, so an A/A under class identical says `MORE` until tokens per step settles and ends `FAIL` ("still undecided at the cap of N pairs ... the owner's call") if it has not by `max_pairs`. It settles flat only when the fork noise is small. Run the short check first, on the shapes the comparison will measure:

```sh
sonde-llm identity repeat --base-url http://127.0.0.1:8000/v1 --profile p.yaml [--concurrency 1,4,8] [--repeats 4] [--max-tokens 256] --json-out repeat.json
```

- One level per `bench.shapes` entry, two shapes at one concurrency included; `--concurrency` picks the concurrencies (default every shape's), names the shapes it leaves out, and a concurrency no shape uses gets one level with the bench request alone.
- A level sends what `measure` sends for its shape: the bench request, then the shape's fields, sampling included. c streams on short frozen prompts, which stand in for the shape's context (the report says so), are each warmed first with the level's own request as `measure` prefills with its own, then send the same requests `--repeats` rounds together.
- A shape that samples (temperature above 0, or none set) without a fixed `seed` is not sent: its output differs by design.
- Per level it prints whether every round repeated round 1 on token IDs (else logprob tokens, else text, named), or the first divergence: round, stream, token index and both values.
- The advice, per level and for the comparison (a block's class covers every shape): output that repeats at every level supports `--class identical`; one level that forks or samples calls for `--class numerics` (decode rate decides, over fresh prompts per pass) or reading the blocks with `verdict --guard` (4 % margin; tokens per step refuses a PASS only on a credible regression). A level not measured, or a shape not checked, leaves the comparison without advice: run again.
- It is advice: exit `0` when every level ran to the end, `1` when discovery or a request failed (a fork seen in the rounds before the failure still stands), `2` on invalid options. A fork past `--max-tokens` is not seen, and text evidence cannot see a token-level fork that reads alike. Short frozen prompts sent whole (not streamed) can miss a fork that appears only at the shape's long context or only when streaming.

## How `measure` works

One `measure` run measures every shape in `bench.shapes` once and writes a `mode: "measure"` receipt (never publishable):

- A **shape** defines `id`, `concurrency`, `context_tokens`, `content` (`prose` or `code`), `answer_tokens` (default `1024`), `passes` (default `4`, range `2..64`), and optional per-shape `request` fields.
- `--seed` and `--block` deterministically generate every prompt as a function of `(seed, block, shape, pass, stream)`. Two arms measured with the same seed and block send byte-identical prompts (`prompts_sha256` proves it); different block indexes share no prefix so prefix caches cannot bias later blocks.
- `--receipt-out FILE` writes the block, overwriting; `--run-dir DIR` writes it as `DIR/<arm>-b<N>.json` and refuses an existing file without `--force`. One of the two is required. `--run ID` names the run recorded in the block (default: the directory's name); the id and an arm label given with `--run-dir` use letters, digits, `.`, `_`, `+`, `-`.
- With `--run-dir`, before the first request to the server, `measure` reads every `*.json` block already in `DIR` and exits `2` naming the file, the field and both values when the new block could not be compared with it: a different `tool_build`, `run` (when the block records one), `seed`, `class`, `shapes_sha256`, `verdict_sha256`, `skip_steps`, prompt-set digest, or `request_sha256` within the same arm. Everything comes from the profile and arguments, so the refusal costs no GPU time. Every `*.json` in `DIR` must be named `<arm>-b<N>.json`; a file that does not read, does not validate, is not a measure block, or carries another name is exit `2`, never skipped. A block without `tool_build` or a prompt-set digest (an older build) still passes, with a note that equality is not proven; an older block's digest is its `workload.components.prompts.sha256`, and two equal `-dirty` or `unknown` builds note the same.
- For each shape, `measure` prefills every pass's prompt set with a 1-token request, runs one untimed warm-up pass, then runs its timed **steady passes**:
  - All `c` streams start together on distinct warmed prompts.
  - The steady window runs from the latest stream's `bench.skip_steps`-th frame (default `16`) to the earliest stream's last frame, ensuring all `c` streams decode together with zero prefill overlap.
  - If the steady window covers less than half of a stream's decode steps, `measure` flags `short steady window` (raise `answer_tokens`).
  - An early stop or a failed request before any timed pass completed leaves the shape unmeasured and exits `1`. One after at least one timed pass completed makes the shape **partial**: `void: "partial: k of n timed passes (<why>)"` with `void_kind: partial`, its summary over the k passes that completed (`summary.passes`, beside the shape's `passes`). It is never retried, and `measure` exits `1`. A shape whose time budget ran out stays unmeasured, since that says nothing of the host.
  - Each prefill, warm-up and timed request carries its own `X-Request-Id`: 16 random hex digits drawn once per block, then a counter, so no id is derived from a prompt or sent twice. Only `measure`'s requests carry one. Under `experiment run`, each failed request is also journaled privately with that id ([`request_failed`](experiment-runner.md#measuring-blocks---pairs-n)).
  - Every timed request's own usage is checked against the prefix it was prefilled with. The shape records `prefix: {timed, missed, unreported}` over the kept attempt: `timed` requests completed; `missed`, those that left over 10 % of the prompt and more than a 256-token cache page uncached (`cached_tokens`), so their prompt was evicted after the prefill and prefilled again beside the other streams; `unreported`, those whose usage carried no `cached_tokens` or no `prompt_tokens`, so a miss could not be seen. A partial eviction under 10 % of a long prompt is not a miss (a known limit). When every timed request reported 0 cached tokens the shape also records `cache_off: true`: prefix caching off, or every prompt evicted whole. That is a regime, not a disturbance: no retry, no void, and the note says the timed passes include prefill (`verdict` warns, and compares the shape only with the same regime). A request that read any part of its prefix is never this regime: short of the rule above it is a miss. A retry whose regime differs from the first attempt's (one read no cached prefix, the other did) voids the shape (`prefix_miss`).
  - After a shape's timed passes, one where some but not all timed requests missed (`prefix_miss`), `bunched_frames` or a stall cost (`ln(step_ms / step_ms_ex_stalls)`) past **max(its rule margin, 4 %)** is measured once more on the same prompt sets. The 4 % floor is the regression guard a later `verdict --guard` may read the block with (`measure` cannot see that flag, and a cell the guard accepts must not be voided; a loss between the two is still refused from the live pair). The better attempt (no partial prefix miss first, then no bunched frames, then lower stall cost) is kept with `retried: true`; if it is still disturbed, or the retry fails, the shape carries `void: "<why>"` (for a miss, `prefix_miss (k of n timed request(s) missed their prefilled prefix)`) with its numbers kept, and `measure` exits `1`. `void_kind` names why: `prefix_miss`, `bunched_frames` or `stall_cost` (the kept attempt's first, in that order), `prefix_regime_mismatch` (the two attempts in different prefix regimes; its `void` text still starts `prefix_miss`), `retry_unmeasured`, or `partial` (above). A block written before `void_kind` has none and reads as before. `verdict` drops that shape's pairs from the reported read (see below). `unreported` above 0 never voids or retries: `verdict` warns.

### Change classes (`--class`)

Declare what the candidate is allowed to change **before** measuring:

- **`--class identical`** — for bitwise-unchanged changes (e.g. scheduler, launcher, or identical-math kernel tweaks). Reuses one prompt set across a block's passes and decides on **stall-free step time** (while still verifying tokens per step did not regress).
- **`--class numerics`** — for changes that can shift token acceptance or numerics. Draws a fresh prompt set per pass and decides on **per-stream decode rate**.
- **`--class kernel`** — for kernel or graph changes that keep one prompt set per block (like `identical`): **stall-free step time** decides at the rule's margin; **tokens per step** is reported (`acceptance`) and never blocks; **per-stream decode rate** refuses a `PASS` only on a credible regression past the margin; a frames flag still switches to decode rate. A kernel `PASS` additionally needs a judged KL report (`verdict --kl-report`) whose metrics pass its declared thresholds and whose `candidate_image_digest` is on **every paired candidate block**.

### Step clock, frames, and hardware checks

For every pass, `measure` reconstructs the engine's **step clock** from stream frame timestamps and records:

- **Step time** (window span / steps), **stalls** (gaps > 3× pass median), and **stall-free step time**.
- **Tokens per step** and **per-stream decode rate** (exact over the steady window when `bench.continuous_usage: true`, otherwise marked `*` over whole requests).
- **Frame health flags**:
  - `counter_mismatch` / `merged_outputs`: when Prometheus counters are scraped before and after each pass, generated tokens and ITL output counts must match streamed usage and reconstructed steps.
  - `bunched_frames`: >5% of window frames arrived without a distinct step on the clock.
  - `skipped_frames`: >1% double-step gaps across single-stream passes (pooled per shape).
- **GPU state** (`telemetry.nvidia_smi: true`): records power limit, draw, temperature, SM/memory clocks, throttle reasons, driver version, GPU UUIDs/bus IDs, pstate, and PCIe link generation/width once before and once after each block (never mid-pass).
- **Prometheus block telemetry** (`--telemetry` or `--metrics-url URL`): scrapes `/metrics` before and after each block to record `block.telemetry`: mean engine `step_ms` (from vLLM/generic step or ITL duration `_sum`/`_count` deltas), speculative `accepted_per_step`, `kv_cache_usage`, and `preemptions` (dropping counter deltas if `process_start_time_seconds` changed).

### In-boot interleaved capture (`measure --inboot-pairs`)

For runtime-togglable features against one already-running server, `measure --inboot-pairs N --run-dir DIR` captures `N` interleaved OFF/ON pairs in the seed's randomized arm order without restarting or re-priming:

```sh
sonde-llm measure --base-url http://127.0.0.1:8000/v1 --profile p.yaml --seed s1 --class identical \
  --inboot-pairs 3 --toggle-file /run/flag --off-val 0 --on-val 1 --telemetry --run-dir out/
```

- `--toggle-file PATH` writes `--off-val` (base) / `--on-val` (candidate) before each block; `--toggle-cmd CMD` runs `sh -c CMD` with `SONDE_ARM`, `SONDE_VAL`, and `SONDE_BLOCK` in the environment.
- Every block is stamped with one shared `boot_id` and `inboot: true`, reuses one sizing pass, and aborts if `process_start_time_seconds` changes mid-run.

### Warm-append contention shape (`kind: warm_append_contention`)

A `bench.shapes` entry with `"kind": "warm_append_contention"` holds `concurrency` cached decode streams while injecting repeated warm-append prefill requests (`append_tokens`, default `256`; `append_reps`, default `3`):

- Measures append TTFT (`append_ttft_s_p50`) and background decode pace (`bg_decode_pace_p50`, `bg_pace_ratio_p50`) as the **median across all observed reps** across all passes.
- Gates correctness via first-token top-k logprob forward KL (`top_logprobs`, default `5`; `max_kl`, default `0.05` nats) against an idle reference rather than 1-token greedy ID equality, so exact ties never false-fail while corrupted attention/KV fails cleanly (`kl_breach`).

### White-box profiling (`--profile-hook` and `profile reduce`)

- `measure --profile-hook CMD` and `screen --profile-hook CMD` run `sh -c CMD` before and after each measured shape with `SONDE_PHASE=before|after`, `SONDE_SHAPE`, `SONDE_ARM`, `SONDE_BLOCK`, and `SONDE_OUT_DIR` in the environment. If the hook writes `$SONDE_OUT_DIR/profile-summary.json` (`step_ms`, `buckets`, `top_kernels`), it is attached to the shape receipt.
- `sonde-llm profile reduce <trace.json[.gz]...> [--rules rules.json] [--steps N] [--json-out summary.json]` reduces PyTorch Kineto / Chrome traces offline into generic kernel buckets (MoE, Dense GEMM, Collectives/All-Reduce, All-Gather, Attention/Indexer, Drafter/Sampling, Norms/Elementwise, Other) and top-15 kernels by GPU ms. Its `--json-out` schema feeds directly into `$SONDE_OUT_DIR/profile-summary.json`.

A flagged shape automatically falls back from step time to decode rate (except `skipped_frames`, which `verdict` tests across block pairs for chance).

## How `verdict` decides

Run `sonde-llm verdict out/*.json` offline (exit codes: `0` PASS, `1` FAIL/VOID, `2` not comparable, `3` MORE). Before measuring block 0, `sonde-llm verdict --seed <S>` prints the randomized first-pair arm order. `verdict --run-dir DIR [--base A] [--candidate B]` reads `DIR/A-b<N>.json` and `DIR/B-b<N>.json` instead of naming files (labels default `base` and `candidate`); naming files still works.

### Comparability checks (exit 2)

`verdict` refuses to compare blocks when any of the following fail:

- Mismatched `seed`, `class`, shape definitions, `skip_steps`, verdict rule, GPU power limits, or `prompts_sha256` within a pair.
- Two runs (blocks whose `run` ids are both known and differ), or two tool builds (both known and differ). A block without `run` or `tool_build` (an older build) is still read; a missing build warns that the builds are unknown, and equal `-dirty` or `unknown` builds warn that equality is not proven.
- Differing shared request extras (unless `--allow-request-diff` is passed for a request-level switch).
- Overlapping wall-clock measurement times, duplicate/relabelled blocks, or unmeasured shapes.
- Missing GPU state (unless `--waive-gpu-state`), mid-block power-limit or GPU-count changes, mismatched driver/card set/post-pass PCIe link width, or active hardware/thermal/power-brake throttling.

### Void cells and dropped pairs

`measure` marks a shape `void` when a partial prefix miss, bunched frames or a stall cost past its threshold survive the one retry, or when its timed passes stopped after at least one completed (`partial`; see above). A partial is a void like any other: no statistic changes for it. `verdict` drops that pair for that shape alone from the **reported** read: the look, stalls, frames flags, tokens-per-step check and same-arm controls read the remaining pairs. Every dropped pair is printed in the terminal and Markdown, and `ShapeVerdict.void` lists the block indices per arm in JSON. Because looks count the remaining pairs, a shape left short of `min_pairs` says `MORE`, never `PASS` — until the physical pairs reach `max_pairs`, where an all-void arm ends `FAIL` ("N pairs measured, M dropped, still short of the first look: re-measure the voided blocks") instead of asking forever.

A void may only remove evidence, never add a `PASS`: `verdict` also reads a **shadow** over every paired block that keeps the void cells' summaries (but not their frames flags, which stay out of the statistic in both reads), and a `PASS` must survive both reads. So a base-only void cannot discard the candidate's one slow or stalled pair, an equal-count both-void cannot discard a candidate stall, a void cell's `bunched_frames` cannot switch the shadow to decode rate and let a 30 % slower / 30 % higher-acceptance trade pass, and a `PASS` is refused when the candidate arm voided more pairs than the base on any shape. The same-arm control warning also counts non-void blocks, so a PASS whose control a void reduced says so.

A shape whose timed requests reported no cached tokens in some block (`prefix.unreported` above 0) is a warning, `<shape>: cache service unverified`, naming the blocks per arm: never a `FAIL`, never a refusal, and the outcome and exit code are unchanged.

A shape whose cells record `prefix.cache_off` is a warning, `<shape>: prefix cache off or every prompt evicted: timed passes include prefill`, naming the blocks per arm. Two arms that are both cache off compare as before, so a server without prefix caching stays measurable; their timed passes include the prefill on both sides. A paired block whose base and candidate cells differ in `cache_off` makes the comparison `VOID` (`<shape>: prefix_regime_mismatch in block(s) ...`, exit `1`), so one arm's total eviction never reads as a gain or a loss.

Blocks measured before `prefix` was recorded are read in memory and never rewritten. A shape whose receipt carries the eviction note that `measure` wrote for it (`<shape>: k of n timed request(s) left over 10 % of the prompt ... their prompts were evicted after the prefill ...`) is `void` (`prefix_miss`) whatever its `k of n`: an old note cannot tell a server that cached nothing from one that served part of every prefix, and a garbled count is no evidence of a clean cell. A note belongs to the longest shape ID it starts with, followed by `: `, so shape `x` never reads shape `x: y`'s note. Without the note, the block reads exactly as before. A verdict an earlier build printed on blocks carrying that note was not a decision: run the current `verdict` on the same blocks (nothing is re-measured). `score`, `plan` and `experiment` read blocks the same way.

### Experimental design (inferred from `boot_id`)

- **Same-boot design** (runtime switch): both arms share one `boot_id`, so boot-to-boot variance cancels within every pair.
- **In-boot sequential mode** (`verdict --inboot`, or auto-detected when every block carries `inboot: true`): requires `same-boot`, drops cross-boot floors, and starts sequential looks at `min_pairs = 2` so 2–3 short interleaved pairs can decide 1–2 % wins without stalling on `MORE`.
- **Metric override** (`verdict --metric step-ms|engine-step-ms|decode-tok-s|ttft`): decides every shape directly on the chosen metric. `step-ms` (per-shape `step_ms_ex_stalls`) and `engine-step-ms` (`block.telemetry.step_ms` from `/metrics`) decide directly on step time without speculative acceptance variance masking wins.
- **One-boot-per-arm design** (build or flag change): one `boot_id` per arm; requires `bench.verdict.boot_floors` per shape. Multiple boots within one arm are refused.
- Blocks without a `boot_id` require `--assume-same-boot` or `--assume-different-boots`.

### Sequential decision rule

For each paired block, `d = ln(candidate / base)` (positive = faster). From `min_pairs` to `max_pairs`, each new pair is a sequential look with mean `d̄` and half-width `h` calibrated so each one-sided error stays at `α` over all looks:

- **`gain`**: `d̄ - h > 0`
- **`regression`**: `d̄ + h < -margin`
- **`flat`**: `d̄ - h > -margin`
- **`undecided`**: otherwise (`MORE`, exit 3, printing the next block index and randomized arm order)

While `MORE`, the terminal prints `≈N more pair(s) to reach the first look at M pairs` for a shape still short of it, or `≈N more pair(s) to decide at this variance` for shapes undecided on their deciding statistic (the largest need; JSON `next.pairs_estimate`, per shape `pairs_to_decide`). A shape no look within the cap would decide is named (`not decidable ... for <shape>`) and omits `next.pairs_estimate` (the key is absent, not null) rather than hiding it behind another shape's number; a shape at the physical cap toward an all-void arm ends `FAIL`, not `MORE`. It is an estimate and never changes an outcome. Each shape also carries `step_pct` and `tokens_per_step_pct`, the percent forms (`100·(exp(x) − 1)`) of the two log ratios.

Across boots, each shape's boot floor enters via its 95% upper confidence bound (`h = t·s/√n + z·bound`). If two paired blocks ran more than 24 hours apart, `verdict` warns about potential calendar drift.

### Safeguards against false PASS

Even when shapes pass, `verdict` refuses `PASS` (or marks `VOID`) if:

- The candidate stalled significantly more than base, or stalls cost more than `margin`.
- Under `--class identical`, total step time (including stalls) is slower than `margin`, or tokens per step credibly regressed.
- A frozen `flat`/`gain` shape turns into a `regression` when all pairs are included (`VOID`).
- A paired block's base and candidate cells differ in `prefix.cache_off` (`prefix_regime_mismatch`, `VOID`).
- On a single boot, a pair ran in the opposite arm order from the seed's balanced schedule.
- Same-arm split-half controls (early vs late blocks within each arm, when `>= 2 * min_pairs` blocks exist) show a credible `gain` or `regression`, indicating drift or contamination (`VOID`).

## Fidelity from a KL report (`--kl-report`)

`sonde-llm verdict ... --kl-report kl.json` reads a `kl compare` / `kl score --json-out` report through the same reader as `bench --kl-report` and shows it beside the outcome: status, its own thresholds, mean KL and top-1 agreement, and the candidate image it names, in the terminal, Markdown and JSON (`fidelity`). It never changes the outcome for `identical` or `numerics`.

Under `--class kernel`, a speed `PASS` additionally needs the report re-judged from its numbers: valid thresholds, in-range metrics with real coverage (`positions > 0`, `uncovered == 0`), `mean_kl <= max_kl`, `top1_agreement >= min_top1`, and no `breaches`, whatever its `status` label says (a stale or edited report that claims `PASS` while its metrics breach or cover nothing is not evidence), and its `candidate_image_digest` on **every paired candidate block** (not one digest found anywhere in the arm). A missing report, no thresholds, invalid thresholds, an image missing from any paired candidate block, another image, or a failing/contradicted report withholds the `PASS` (`FAIL`) with the recomputed breach quoted; `speed` still prints what speed alone decided. A speed `FAIL`, `VOID` or `MORE` is not rewritten by the fidelity gate: the sequential loop runs `verdict` after every pair before any KL exists and must keep printing its speed answer and `next`. The reference side of the report is not bound to the base arm (the plan binds the candidate only): a residual.

## Regression guard mode (`--guard`)

On servers with adaptive speculative decoding or greedy near-tie forks, tokens per step naturally fluctuate by a few percent between runs. Attempting a 1% flatness proof there is noisy.

Enable **regression guard** mode either in the profile (`bench.verdict.guard: true`) or at read time (`sonde-llm verdict --guard ...`):

- Default `margin` becomes **4%** (explicit margins above 4% still apply).
- Under **`--class identical`**, **stall-free step time** decides (falling back to decode rate on flagged frames); tokens per step and decode rate refuse a `PASS` only on a credible `regression` past the margin, and an undecided tokens-per-step look is noted rather than demanding more pairs.
- Under **`--class numerics`** (drafter, draft-width, or numerics changes), **per-stream decode rate (`tok/s`)** decides directly at the guard margin so changes that trade slower steps for higher acceptance pass when net decode speeds up.
- Under **`--class kernel`**, step time decides like `identical`; tokens per step is reported and never blocks, decode rate refuses a `PASS` only on a credible regression past the margin, and `verdict --kl-report` gates the `PASS`.
- Kernel or graph changes smaller than ~4% still belong to an op microbenchmark or a fixed-draft step-time benchmark outside `sonde-llm`.

## Fast workload screen (`screen`)

`sonde-llm screen` runs a fast workload-weighted screening pass over the top-weight cells of a private `sonde-llm/workload/v1` profile:

```sh
sonde-llm screen --base-url http://127.0.0.1:8000/v1 --profile p.yaml --workload-profile workload.json \
  --top-cells 3 --inboot-pairs 2 --toggle-file /run/flag --telemetry --metric step-ms \
  --kl-canary 64 --kl-ref ref.json --json-out screen.json
```

- Selects the top `--top-cells` (default `3`) highest-weight shapes present in both `bench.shapes` and the workload profile, captures `--inboot-pairs` interleaved blocks, and optionally runs a fast teacher-forced KL canary (`--kl-canary <positions>` against `--kl-ref`, gated by `--max-kl` / `--max-pos-kl`).
- Scores the paired deltas (`step-ms`, `engine-step-ms`, `decode-tok-s`, or `ttft`) directly against the workload weights and prints one headline line (`KEEP` exit `0`, `KILL` exit `1`, or `ESCALATE` exit `3`) with `+X.XX% workload time (±Y.YY%)` and KL canary mean/max nats.

## Workload score (`score`)

`sonde-llm score` is a sibling of `verdict`, not a flag on it. It runs the same `verdict` gate once over completed `measure` blocks (comparability, pairing, voids, boot design, PASS/FAIL/VOID/MORE), then weighs every covered shape by a private workload profile. It is **not a promotion gate**: it does not read daily acceptance, qualify, serving, tail-latency or capacity gates, and it says so in every result. It cannot turn a non-PASS verdict into a score PASS.

```sh
sonde-llm score out/base-b0.json out/candidate-b0.json ... --workload workload.json --json-out score.json
sonde-llm score --run-dir out --base base --candidate candidate --workload workload.json --out score/
sonde-llm score --qualify-base old-base.json --qualify-candidate old-candidate.json --workload workload.json --out score/
```

The profile is `sonde-llm/workload/v1`:

```json
{"schema": "sonde-llm/workload/v1", "name": "private workload profile", "objective": "improvement",
 "margin_s_per_request_hour": 0.0, "min_coverage": 0.8,
 "weights": {"code@c1": 120.0, "code@c4": 900.0}}
```

- `weights` keys are exact `ShapeConfig.id` values; each value is baseline model-request seconds per baseline request-hour. At concurrency c one baseline hour holds more than 3600 request-seconds, so the weights are not required to sum to 3600: coverage is `covered_weight / the profile's own total`.
- `objective` is `improvement` (the paired lower bound must be above 0) or `rebase` (the lower bound must not be below `-margin_s_per_request_hour`; that margin is required and >= 0). `min_coverage` is in [0, 1] and is reported, but a `decided` result requires complete coverage regardless.
- The profile is read at score time. The tool cannot prove it predates the measurements; it freezes the exact bytes and their sha256 at this invocation. `--out DIR` copies the bytes to `DIR/workload-profile.json` and refuses to overwrite a `workload-score.json` with another profile's sha256 unless `--force`, which records `reweighted_from`.

Measurements:

- `T = ttft_s_p50 + answer_tokens / decode_tok_s` per shape and arm; TTFT and decode are exclusive and no aggregate throughput is mixed in. Every timed pass in both arms must have `gen_tokens == answer_tokens × the shape's concurrency` (every concurrent stream generates the fixed answer length), a summary, no void on that pair, and positive finite TTFT and decode; otherwise the shape's weight is uncovered.
- Per pair `d_b = ln(T_base / T_candidate)` through `stats::rule::speed_log_ratio` (positive: the candidate is faster); per-pair `s_i = Σ_covered w_b · (1 − exp(−d_b))`. The headline is `mean(s_i)` and each shape's `saved_s_per_request_hour` is the mean over pairs of the same term, so the table adds up to the headline.
- **Unit.** The "request-hour" of `saved_s_per_request_hour`, `covered_saved_s_per_request_hour` and `margin_s_per_request_hour` is one busy server-hour of the baseline, the hour the weights are per (`sum_of_pool_unions/v1` when they come from `session weights`). It is not 3600 request-seconds: at concurrency c one busy hour holds c × 3600 of them. The names are kept; [`session coverage`](session-coverage.md) spells out both units (`s_per_busy_hour`, `s_per_3600_request_s`).
- A pair is dropped whole when any covered shape is void in either arm; the weight vector never changes between pairs. Fewer than 2 usable pairs means no paired interval (`insufficient`).
- `decode_in_window: true` (every current `measure` block) makes the decode term a modeled whole-answer time (`modeled_decode`); there is no modeled TTFT and no answer-length scaling. Any modeled shape, any uncovered shape, or a one-boot-per-arm design prevents `decided` and reports `covered` with a paired-only interval (which excludes the verdict's boot floor).

Decisions and exits: `decided` 0; `not_met`, `covered`, `blocked` (verdict not PASS) and `insufficient` (fewer than 2 usable pairs, also flagged beside `blocked`) 1; `not_decidable` (old `qualify` receipts with no measure block), invalid profiles and incomparable blocks 2. The score never uses `verdict`'s exit code. `decided` needs verdict PASS, full coverage, no modeled decode, a same-boot design, every pair usable and no covered shape with a credible regression (`credibly_positive(&[-d_b]) == Some(true)`); a net gain cannot hide a covered regression, which ends `not_met` with the shape named. `not_decidable` is a first-class result: the JSON lists the readable qualify cells and the unreadable pieces. Beside the decision, `score.objective_met` copies the objective's own test on the interval, whatever the decision (null without usable pairs), so a reader such as `experiment run` never recomputes it.

Artifacts: `--json-out` writes `sonde-llm/workload-score/v1` JSON, `--markdown-out` writes Markdown, and `--out DIR` writes `workload-score.json`, `workload-score.md` and the exact `workload-profile.json`. Buckets are sorted by shape ID and every field except `created_utc` is deterministic for the same inputs. The receipt names the gates it did not read.

## Planning an experiment (`plan`)

`sonde-llm plan` is an offline plan written before any GPU time: which cells a run can decide, what it costs, which faults stand, and one next action. It opens no socket, reads only the files it is given, and adds no decision of its own: when evidence is given it runs `verdict` (and `score`, when verdict reads the blocks) once and reports what they say.

```sh
sonde-llm plan --profile p.yaml --workload workload.json --base base --candidate candidate \
  --objective improvement --boot-layout one-boot-per-arm --budget-minutes 120 --seed s1 \
  --cell code@c4=fresh,warm,decode_tok_s --boot-audit base=base-boot.log --cost restore=60 \
  [--evidence out/] [--assume code@c4=0.05] [--keep code@c1] [--base-image-digest sha256:...] --out plan/
```

- A cell is `SHAPE=PROMPTS,CACHE,STATISTIC`: prompts `fixed`, `fresh` or `frozen`; cache `warm`, `cold` or `append`; statistic `step_ms_ex_stalls`, `decode_tok_s`, `ttft_s_p50` or `prefill_tok_s`. A fixed table maps it to one row, first match: `fixed,warm,step_ms_ex_stalls` (`measure --class identical` or `kernel`, from `--fixed-class`) and `fresh,warm,decode_tok_s` (`measure --class numerics`) are decidable; `fixed,warm,decode_tok_s` and warm TTFT run but verdict does not decide on them (`not_decidable`); frozen histories, cold or append caches, and anything else have no runner (`unsupported_combination`). A cell is never run as another row. One plan is one class.
- Selection keeps up to three cells that can move the objective (a workload weight and a nonzero `--assume`), cheapest first; none left is `nothing_selected`, which blocks the plan. `--keep SHAPE` keeps a cell whatever its weight or cost. It is not `verdict --guard` (the 4 % regression rule): plan.json records a kept cell as `guard: true` (and the shapes under `inputs.guards`), plan.md as `(kept)`.
- Across boots (`--boot-layout one-boot-per-arm`) every measured shape needs a boot floor bound to a statistic, class, shape definition and the base build (the [`calibration` binding](profiles.md#boot-floors-and-their-binding-benchverdictboot_floors)). `measure` has no shape filter, so this covers every profile shape: a selected cell's floor is bound to the row it decides on or is restated to, any other shape's to what `verdict` decides it on in this run (its class's statistic, or the statistic same-class evidence was decided on) and the run's class. No floor is `floor_missing`, a shape-only floor `floor_binding_missing`, any differing or unknown key `floor_binding_mismatch`. plan.md lists each shape's required binding, its `shape_sha256` included, under "Boot floors". `verdict` does not read the binding yet; the plan does.
- The estimate adds measurement per block (shape spans from same-class evidence), one boot per arm (`--boot-audit` `ready_s`, a lower bound, or `--cost boot.ARM=`), arm switches on the same boot and one restore. A missing source is never 0: the total prints as `>= KNOWN s, unknown: [names]`. Floor calibration is priced apart, under `estimate.calibration`.
- `--evidence` reads `measure` blocks and hand-written [legacy pairs](#legacy-pairs-sonde-llmlegacy-pairv1); a directory must hold at least one `.json` file. Other receipts and `sonde-llm/legacy-summary/v1` are listed, not read; any other schema or version is refused (exit `2`) without echoing it. Legacy evidence is shown, descriptive only. Differing samplers or unequal work on any shape the run measures, selected or not, block the plan (`sampler_drift`, `history_drift`). `verdict` reads this run's own blocks alone (no `evidence_mismatch`, no legacy gap); other blocks only price and describe the run, so they never relax what its own blocks show. When `verdict` refuses this run's blocks of both arms, the plan is blocked (`evidence_incomparable`, next `remeasure`); one arm only prices it. Only this run's blocks of its class say which statistic `verdict` decides a shape on. A `decidable` plan prints what it rests on: no frames flag switching a step-time shape to decode rate, and, across boots, frames staying flagged for a shape bound to decode rate because the evidence was flagged.
- Output: `DIR/plan.json` (`sonde-llm/experiment-plan/v1`) and `DIR/plan.md`, with labels, shape IDs, hashes and numbers only (no path, model, boot ID or free text from an input). `--created-utc` freezes the one clock reading: with it, the same inputs give byte-identical files. Exit `0` decidable, `1` descriptive or blocked, `2` invalid input. `decidable` is verdict-level. Beside it the plan prints the best score decision the run can reach: `decided` on the same boot when the profile's shapes carry every weighted shape and `bench.continuous_usage` is off (no modeled decode term), else `covered` with the reasons.

### Legacy pairs (`sonde-llm/legacy-pair/v1`)

A comparison run by a driver other than `measure` reaches the plan as a hand-written summary, one file per pair of runs:

```json
{"schema": "sonde-llm/legacy-pair/v1", "base": "base", "candidate": "candidate", "design": "one-boot-per-arm",
 "history": "frozen",
 "sampler": {"base": {"temperature": 0.0}, "candidate": {"temperature": 0.0}},
 "shapes": [{"id": "code@c4", "requests": 20, "prompts_equal": 20, "generated_tokens": {"base": 4000, "candidate": 4000},
             "decode_tok_s_p50": {"base": 100.0, "candidate": 110.0}, "ttft_s_p50": {"base": 0.2, "candidate": 0.2}}]}
```

| Field | Meaning |
|---|---|
| `base`, `candidate` | The plan's `--base` and `--candidate` labels. |
| `design` | `same-boot` or `one-boot-per-arm`; one boot per arm adds the limit that boot order and cross-boot variance sit inside the arm difference. |
| `history` | `frozen`: both arms resent one recorded history; `own`: each arm resent its own generation (`history_drift`). |
| `sampler` | Per arm, request parameters only: `temperature`, `top_p`, `top_k`, `min_p`, `typical_p`, `seed`, `max_tokens`, `max_completion_tokens`, `min_tokens`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `ignore_eos`. A key differing between the arms or between pairs is `sampler_drift`. |
| `shapes[]` | `id` (a shape of the profile's `bench.shapes`), `requests`, `prompts_equal` (at most `requests`; fewer is `history_drift`), per-arm `generated_tokens` (unequal is `history_drift`), and optional per-arm p50 `decode_tok_s_p50` and `ttft_s_p50`, shown as ratios without an interval. |

An unknown field, a shape outside the profile or another sampler key is refused (exit `2`, naming a position, a line and column, or a schema field, never the file's text), so nothing written by hand reaches the plan. A legacy pair carries no spans or boot timings: it prices nothing.

## Profile settings (`bench.verdict`)

The verdict rule is hashed into every block receipt so it cannot change mid-comparison:

| Key | Default | Description |
|---|---|---|
| `guard` | `false` | Read the comparison as a regression guard (4% default margin). |
| `margin` | `0.01` (`0.04` with `guard`) | Allowed log-ratio regression margin. |
| `alpha` | `0.05` | One-sided error rate across all sequential looks. |
| `min_pairs` / `max_pairs` | `3` / `12` | Minimum and maximum paired blocks (from calibrated combinations). |
| `shape_margins` | `{}` | Per-shape margin overrides. |
| `boot_floors` | `{}` | Per-shape across-boot variance: `{"sd": <f64>, "boots": <u32>}`, with an optional `calibration` binding that `plan` checks ([profiles](profiles.md#boot-floors-and-their-binding-benchverdictboot_floors)). |
| `gain_shapes` | `[]` | Shapes that must show a credible `gain` (not just `flat`) for `PASS`. |

## Logprob divergence (`kl`)

`measure` and `verdict` decide speed; `identity` says whether greedy output stayed token-identical. `kl` measures how far a build's next-token distributions moved from a reference's, which is what a quantization, a KV-cache format or a kernel change trades for speed:

```sh
# Once, on the reference (e.g. the bf16 build)
sonde-llm kl record --base-url http://127.0.0.1:8000/v1 --label bf16 --out ref.json

# Each candidate: record it the same way and compare in one step
sonde-llm kl score --ref ref.json --base-url http://127.0.0.1:8000/v1 --label q4 \
  --max-kl 0.05 --min-top1 0.95 --out cand.json --json-out kl.json

# Speed and divergence in one receipt
sonde-llm bench --base-url ... --profile p.yaml --mode qualify --kl-report kl.json --receipt-out receipt.json
```

- **Teacher-forced.** Both servers score the same frozen corpus (two items each of code, math and reasoning, JSON and tool syntax, prose) on `/v1/completions`, so every position compares the same context. `record` asks for vLLM's `prompt_logprobs` and falls back to `echo` with `logprobs`; a server with neither (a chat-only one) is refused with that reason (exit 1, no record): compare its greedy output with `identity` instead.
- **Metrics.** Mean and p95 forward KL(P_ref ‖ P_cand) in nats over each position's top-k (`--top-logprobs`, default 20, at least 5; vLLM caps it at its `--max-logprobs`), with the rest of each distribution as one bucket: a reference token missing from the candidate's top-k gets at most the candidate's k-th probability and an even share of the mass it left outside its top-k. Then top-1 agreement, top-5 overlap, the mean |Δ logprob| of the corpus tokens themselves, a per-category breakdown, and the five positions diverging most with the text before them.
- **Thresholds and exits.** `--max-kl` bounds the mean KL (nats), `--min-top1` the top-1 agreement (a fraction, 0.95 for 95 %). A breach exits 1; positions with logprobs on one side only are WARN (exit 1 under `--strict`); without thresholds the comparison is measured, not judged. Records of another corpus, or tokenized differently (another token count, or another token at a position both name), exit 2.
- **Matching.** Alternatives are matched by token ID when both records carry IDs (`prompt_logprobs` always does), else by token text (`echo`). Each position's own token comes from the response's `prompt_token_ids` (vLLM's `return_token_ids`) or `/tokenize`; a `prompt_logprobs` response that leaves one unplaced falls back to `echo`, and a server with neither is refused. `score` records the candidate with the reference's top-k and method first, and refuses a reference of another corpus before recording.
- **Files.** Every command that reads a record or a report (`kl compare`, `kl score --ref`, `--corpus`, `bench --kl-report`) reads it through one reader: plain or gzip (recognised by its content, not its name), of the current schema or the pre-rename `serve-kit/kl/v1` and `serve-kit/kl-compare/v1`. An unknown schema, a corrupt or truncated gzip, or a reference of another corpus exits 2 naming the file, before `kl score` contacts the server. An `--out` or `--json-out` path ending in `.gz` writes gzip, so archives need no inflated scratch copy.
- **Provenance.** A record carries a `producer` block: the engine and its version (as the server names them on `/v1/models` and `/version`), the execution path (`prompt_logprobs`, `echo`, or an external producer's own, such as `reference-forward`), the checkpoint (`--checkpoint-id`), the harness and caveats. The comparison report keeps both sides' blocks as written (`reference_producer`, `candidate_producer`). When the engines (both named) or the execution paths differ, the verdict says the KL mixes engine and quantization differences unless a same-harness control is given: the reference's checkpoint scored the candidate's way and compared against the same reference. A program that writes records itself follows [the producer schema](kl-records.md).
- **Across checkpoints, corpora and boots.** `sonde-llm kl table <reports or directories> [--arm NAME=LABEL,...] [--markdown-out t.md] [--json-out t.json]` reads comparison reports offline. Directories are searched for `*.json` and `*.json.gz`: JSON that is not a comparison report (another schema, or not an object) is skipped, files that are not JSON, corrupt gzip, or a comparison report that does not parse are listed as unreadable, and a file whose content (gunzipped) equals one already read, such as `x.json` beside `x.json.gz` or one directory given twice, is read once and listed as a duplicate. A side's identity is the checkpoint its record names (`producer.checkpoint`, `--checkpoint-id`), else its label as `--arm` maps it, else its label; failing those, the reference is known by its model and a candidate by its report's path, which makes it its own arm, never a control. Runs are grouped by corpus, k (`top_logprobs`) and reference: its identity, model, image and harness (engine and execution path). In a group, a run whose candidate identity equals the reference's is a control (a reference repeat); every other run belongs to the arm of its identity, image, engine, engine version and execution path. The group keeps the producer block of its first report's reference (engine version, caveats, other keys) and lists its caveats. Every run is kept (mean KL, p95, top-1), beside the arm's mean over its runs, its boot spread (max − min of mean KL), its per-category min–max and its count; a single run is marked as one. Two harnesses match when their execution paths are equal and they do not name two different engines. The floor is the highest KL among the controls whose harness matches the reference's; an arm's same-harness floor is the highest among the controls on its execution path and, if it names one, its engine. Arms are sorted by mean KL, and each pair of adjacent arms is ranked only when all of these hold, else listed as not resolved with the first that fails: (1) when their harnesses differ at all (an unnamed engine against a named one included), each arm whose harness does not match the reference's (both, when they name two different engines) has a same-harness floor; (2) they are not both single runs; (3) their runs do not overlap (runs that interleave say the order reverses between runs); (4) the difference of their means exceeds the widest of each multi-run arm's boot spread, the group's widest boot spread when one of them is a single run, the spread of two or more controls whose harness matches each arm's, and the same-harness floors of (1). An arm without a run on a corpus its reference has another report on (controls included), and an `--arm` name none of whose labels occurs in any report, are listed as missing. JSON schema `sonde-llm/kl-table/v1`; exit 2 when a file named is not a report, no report is found, or the reports are of two text tiers. A table of raw-tier reports is lab-only ([session split](session-split.md#the-text-tier-through-the-kl-chain)).
- **Text tier.** A corpus drawn from a session corpus by `session export` carries its `text_tier` through `kl sample`, `kl record`, `kl export`, `kl compare` and `kl score`; inputs of different tiers exit 2. A raw-tier output goes only into a directory holding a `.sonde-private` marker (refused before any request), a raw-tier comparison names tokens by ID with no context, and a raw-tier receipt attachment carries a keyed corpus hash. Raw-tier KL is lab-only: its receipt is not publishable, rendered rows read `lab-only (raw tier)` without numbers, and the history chart refuses it. See [session split](session-split.md#the-text-tier-through-the-kl-chain).
- **On a receipt.** `bench --kl-report kl.json` attaches the comparison under the name `kl`; `--kl-report NAME=PATH`, repeatable, attaches several under their names (letters, digits, `.`, `_`, `+`, `-`), such as `bf16=kl-bf16.json` and `bf16-kv=kl-kv.json`, and a name given twice exits 2. Each one that scored another image than `--image-digest` is refused (exit 2), one that names no image is noted, and the receipt's Markdown and the README numbers block show one row per report (name, reference, mean KL, top-1 agreement, status), a comparison without thresholds reading as measured, not judged. Receipts written with the single `kl` field read as one report named `kl`.

### Sampled corpora and prompt manifests

The frozen corpus is short raw text. `kl sample` writes a corpus the reference itself sampled, as exact prompt and completion token IDs, either from built-in code and prose prompts at context depths (`--depths 16000,64000`) or from a prompt manifest (`--prompts`) of chat messages, tool schemas and request extras such as a thinking switch. `kl record --corpus` and `kl score --corpus` then teacher-force only the completion tokens, so the comparison covers the chat template and the model's own outputs.

```sh
sonde-llm kl sample --base-url http://127.0.0.1:8000/v1 --prompts prompts.json --max-tokens 512 --out corpus.json
sonde-llm kl record --base-url http://127.0.0.1:8000/v1 --corpus corpus.json --label bf16 --out ref.json
sonde-llm kl score --ref ref.json --corpus corpus.json --base-url http://127.0.0.1:8000/v1 --json-out kl.json
```

```json
{"schema": "sonde-llm/kl-prompts/v1", "prompts": [
  {"id": "tool-0-think", "category": "tool-think",
   "messages": [{"role": "user", "content": "What is the weather in Oslo tomorrow?"}],
   "tools": [{"type": "function", "function": {"name": "get_weather",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
   "extra_body": {"chat_template_kwargs": {"enable_thinking": true}},
   "max_tokens": 256}
]}
```

- **Rendering.** Each entry is rendered as the built-in prompts are: `/tokenize` with its `messages`, `tools` and `extra_body`, then `/v1/chat/completions` with the same fields, a per-item seed and `return_token_ids`; the two prompt token lists must match. `extra_body` is merged into both requests and may not set the fields `kl sample` sets itself or their aliases (`model`, `messages`, `tools`, `max_tokens`, `max_completion_tokens`, `n`, `seed`, `stream`, `return_token_ids`, `add_generation_prompt`, `prompt`). Entries without `max_tokens` use `--max-tokens`.
- **Refusals.** A wrong schema, an unknown entry field, a missing or duplicate id, an empty category, messages without a `role`, tools that are not objects, a reserved `extra_body` key or `max_tokens` 0 exit 2 naming the entry. A manifest given to `--corpus` exits 2: it has no tokens until `kl sample` samples it.
- **Hash.** A `sonde-llm/kl-corpus/v2` corpus stores each item's `prompt_sha256` (the prompt as sent: `messages`, `tools`, `extra_body`) and hashes `[id, category, prompt_sha256, prompt_token_ids, completion_token_ids]` per item, so two manifests that differ only in thinking on or off never compare, even where the template renders them alike. Corpora under any other schema (v1, external tools) keep the v1 hash over token IDs only.

### Export for an outside scorer

`kl export` writes a reference record and its corpus as one versioned bundle, so a scorer in another language can score a candidate on the same token IDs without reading this source:

```sh
sonde-llm kl export --ref ref.json --corpus corpus.json --out bundle.json   # omit --corpus for the frozen corpus
```

```json
{
  "schema": "sonde-llm/kl-export/v1",
  "tool": {"name": "sonde-llm", "version": "0.1.0"},
  "created_utc": "2026-12-08T12:00:00Z",
  "corpus_sha256": "sha256:…",
  "corpus_hash": "sampled/v2",
  "bundle_sha256": "sha256:…",
  "reference": {"model": "org/model", "label": "bf16", "method": "prompt_logprobs", "top_logprobs": 20,
                "created_utc": "2026-12-08T11:00:00Z"},
  "items": [{
    "id": "chat-0", "category": "chat",
    "prompt": {"messages": [{"role": "user", "content": "Hi"}],
               "extra_body": {"chat_template_kwargs": {"enable_thinking": false}}},
    "prompt_sha256": "sha256:…",
    "token_ids": [101, 102, 103, 201, 202],
    "scored_from": 3,
    "positions": [
      {"id": 201, "logprob": -0.11, "top": [{"id": 201, "logprob": -0.11}, {"id": 305, "logprob": -2.4}]},
      {"id": 202, "logprob": -0.02, "top": [{"id": 202, "logprob": -0.02}, {"id": 17, "logprob": -4.1}]}
    ]
  }]
}
```

- **Scoring.** Send each item's `token_ids` as the prompt to `/v1/completions` (`max_tokens` 1, `prompt_logprobs` k); positions `scored_from` onward pair with `positions` in order, and each carries the reference's token, its logprob and its top-k (most likely first). A position with an empty `top` is context only (the frozen corpus's first token). `category` is what `kl compare` groups by; the metrics are those above.
- **Hashes.** Each is `sha256:` and a hex digest. `bundle_sha256` and `prompt_sha256` hash canonical JSON: keys sorted, no whitespace, UTF-8, floats written as Python's `repr` writes them (the shortest digits that read back to the same double, an exact tie rounded to even; `1e-05`, `0.0001`, `1e+16`), which is byte for byte Python's `json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)` of `json.loads` of the bundle text (integers within 64 bits; an integer `-0` reads as `0`, as in Python). Every float in the bundle reads back to the double that was hashed. `bundle_sha256` covers the whole bundle without its own key, so token IDs, positions, categories and reference metadata are all pinned: check it first. `prompt_sha256` covers the item's `prompt`. `corpus_hash` names how `corpus_sha256` is recomputed, with `corpus_category` in place of `category` where present and `token_ids` split at `scored_from`: `frozen` is the sha256 of `id\0category\0text\0` over the items in order; `sampled/v1` of the compact JSON `[[id, category, prompt_token_ids, completion_token_ids], ...]`; `sampled/v2` adds `prompt_sha256` after `category`.
- **Refusals.** A reference of another corpus, one that misses an item or tokenized it otherwise (a scored position without its token ID included), a sampled reference without its `--corpus`, and an `echo` record of the frozen corpus (no token IDs) exit 2. Records under the pre-rename `serve-kit/kl/v1` schema export as `kl compare` reads them.
