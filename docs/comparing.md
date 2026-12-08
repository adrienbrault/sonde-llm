# Comparing Builds (`measure` and `verdict`)

`measure` and `verdict` provide a rigorous, paired sequential A/B test for comparing two builds or serving settings. `measure` collects one **block** of synchronized steady-state passes on the server; `verdict` reads block receipts offline and decides `PASS`, `FAIL`, `VOID`, or `MORE`.

## How `measure` works

One `measure` run measures every shape in `bench.shapes` once and writes a `mode: "measure"` receipt (never publishable):

- A **shape** defines `id`, `concurrency`, `context_tokens`, `content` (`prose` or `code`), `answer_tokens` (default `1024`), `passes` (default `4`, range `2..64`), and optional per-shape `request` fields.
- `--seed` and `--block` deterministically generate every prompt as a function of `(seed, block, shape, pass, stream)`. Two arms measured with the same seed and block send byte-identical prompts (`prompts_sha256` proves it); different block indexes share no prefix so prefix caches cannot bias later blocks.
- For each shape, `measure` prefills every pass's prompt set with a 1-token request, runs one untimed warm-up pass, then runs its timed **steady passes**:
  - All `c` streams start together on distinct warmed prompts.
  - The steady window runs from the latest stream's `bench.skip_steps`-th frame (default `16`) to the earliest stream's last frame, ensuring all `c` streams decode together with zero prefill overlap.
  - If the steady window covers less than half of a stream's decode steps, `measure` flags `short steady window` (raise `answer_tokens`).
  - Any early stop or request failure leaves the shape unmeasured and exits `1`.

### Change classes (`--class`)

Declare what the candidate is allowed to change **before** measuring:

- **`--class identical`** — for bitwise-unchanged changes (e.g. scheduler, launcher, or identical-math kernel tweaks). Reuses one prompt set across a block's passes and decides on **stall-free step time** (while still verifying tokens per step did not regress).
- **`--class numerics`** — for changes that can shift token acceptance or numerics. Draws a fresh prompt set per pass and decides on **per-stream decode rate**.

### Step clock, frames, and hardware checks

For every pass, `measure` reconstructs the engine's **step clock** from stream frame timestamps and records:

- **Step time** (window span / steps), **stalls** (gaps > 3× pass median), and **stall-free step time**.
- **Tokens per step** and **per-stream decode rate** (exact over the steady window when `bench.continuous_usage: true`, otherwise marked `*` over whole requests).
- **Frame health flags**:
  - `counter_mismatch` / `merged_outputs`: when Prometheus counters are scraped before and after each pass, generated tokens and ITL output counts must match streamed usage and reconstructed steps.
  - `bunched_frames`: >5% of window frames arrived without a distinct step on the clock.
  - `skipped_frames`: >1% double-step gaps across single-stream passes (pooled per shape).
- **GPU state** (`telemetry.nvidia_smi: true`): records power limit, draw, temperature, SM/memory clocks, throttle reasons, driver version, GPU UUIDs/bus IDs, pstate, and PCIe link generation/width once before and once after each block (never mid-pass).

A flagged shape automatically falls back from step time to decode rate (except `skipped_frames`, which `verdict` tests across block pairs for chance).

## How `verdict` decides

Run `sonde-llm verdict out/*.json` offline (exit codes: `0` PASS, `1` FAIL/VOID, `2` not comparable, `3` MORE). Before measuring block 0, `sonde-llm verdict --seed <S>` prints the randomized first-pair arm order.

### Comparability checks (exit 2)

`verdict` refuses to compare blocks when any of the following fail:

- Mismatched `seed`, `class`, shape definitions, `skip_steps`, verdict rule, GPU power limits, or `prompts_sha256` within a pair.
- Differing shared request extras (unless `--allow-request-diff` is passed for a request-level switch).
- Overlapping wall-clock measurement times, duplicate/relabelled blocks, or unmeasured shapes.
- Missing GPU state (unless `--waive-gpu-state`), mid-block power-limit or GPU-count changes, mismatched driver/card set/post-pass PCIe link width, or active hardware/thermal/power-brake throttling.

### Experimental design (inferred from `boot_id`)

- **Same-boot design** (runtime switch): both arms share one `boot_id`, so boot-to-boot variance cancels within every pair.
- **One-boot-per-arm design** (build or flag change): one `boot_id` per arm; requires `bench.verdict.boot_floors` per shape. Multiple boots within one arm are refused.
- Blocks without a `boot_id` require `--assume-same-boot` or `--assume-different-boots`.

### Sequential decision rule

For each paired block, `d = ln(candidate / base)` (positive = faster). From `min_pairs` to `max_pairs`, each new pair is a sequential look with mean `d̄` and half-width `h` calibrated so each one-sided error stays at `α` over all looks:

- **`gain`**: `d̄ - h > 0`
- **`regression`**: `d̄ + h < -margin`
- **`flat`**: `d̄ - h > -margin`
- **`undecided`**: otherwise (`MORE`, exit 3, printing the next block index and randomized arm order)

Across boots, each shape's boot floor enters via its 95% upper confidence bound (`h = t·s/√n + z·bound`). If two paired blocks ran more than 24 hours apart, `verdict` warns about potential calendar drift.

### Safeguards against false PASS

Even when shapes pass, `verdict` refuses `PASS` (or marks `VOID`) if:

- The candidate stalled significantly more than base, or stalls cost more than `margin`.
- Under `--class identical`, total step time (including stalls) is slower than `margin`, or tokens per step credibly regressed.
- A frozen `flat`/`gain` shape turns into a `regression` when all pairs are included (`VOID`).
- On a single boot, a pair ran in the opposite arm order from the seed's balanced schedule.
- Same-arm split-half controls (early vs late blocks within each arm, when `>= 2 * min_pairs` blocks exist) show a credible `gain` or `regression`, indicating drift or contamination (`VOID`).

## Regression guard mode (`--guard`)

On servers with adaptive speculative decoding or greedy near-tie forks, tokens per step naturally fluctuate by a few percent between runs. Attempting a 1% flatness proof there is noisy.

Enable **regression guard** mode either in the profile (`bench.verdict.guard: true`) or at read time (`sonde-llm verdict --guard ...`):

- Default `margin` becomes **4%** (explicit margins above 4% still apply).
- Under **`--class identical`**, **stall-free step time** decides (falling back to decode rate on flagged frames); tokens per step and decode rate refuse a `PASS` only on a credible `regression` past the margin, and an undecided tokens-per-step look is noted rather than demanding more pairs.
- Under **`--class numerics`** (drafter, draft-width, or numerics changes), **per-stream decode rate (`tok/s`)** decides directly at the guard margin so changes that trade slower steps for higher acceptance pass when net decode speeds up.
- Kernel or graph changes smaller than ~4% belong to an op microbenchmark or a fixed-draft step-time benchmark outside `sonde-llm`.

## Profile settings (`bench.verdict`)

The verdict rule is hashed into every block receipt so it cannot change mid-comparison:

| Key | Default | Description |
|---|---|---|
| `guard` | `false` | Read the comparison as a regression guard (4% default margin). |
| `margin` | `0.01` (`0.04` with `guard`) | Allowed log-ratio regression margin. |
| `alpha` | `0.05` | One-sided error rate across all sequential looks. |
| `min_pairs` / `max_pairs` | `3` / `12` | Minimum and maximum paired blocks (from calibrated combinations). |
| `shape_margins` | `{}` | Per-shape margin overrides. |
| `boot_floors` | `{}` | Per-shape across-boot variance: `{"sd": <f64>, "boots": <u32>}`. |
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
- **Across checkpoints, corpora and boots.** `sonde-llm kl table <reports or directories> [--arm NAME=LABEL,...] [--markdown-out t.md] [--json-out t.json]` reads comparison reports offline. Directories are searched for `*.json` and `*.json.gz`: JSON that is not a comparison report (another schema, or not an object) is skipped, files that are not JSON, corrupt gzip, or a comparison report that does not parse are listed as unreadable, and a file whose content (gunzipped) equals one already read, such as `x.json` beside `x.json.gz` or one directory given twice, is read once and listed as a duplicate. A side's identity is the checkpoint its record names (`producer.checkpoint`, `--checkpoint-id`), else its label as `--arm` maps it, else its label; failing those, the reference is known by its model and a candidate by its report's path, which makes it its own arm, never a control. Runs are grouped by corpus, k (`top_logprobs`) and reference: its identity, model, image and harness (engine and execution path). In a group, a run whose candidate identity equals the reference's is a control (a reference repeat); every other run belongs to the arm of its identity, image, engine, engine version and execution path. The group keeps the producer block of its first report's reference (engine version, caveats, other keys) and lists its caveats. Every run is kept (mean KL, p95, top-1), beside the arm's mean over its runs, its boot spread (max − min of mean KL), its per-category min–max and its count; a single run is marked as one. Two harnesses match when their execution paths are equal and they do not name two different engines. The floor is the highest KL among the controls whose harness matches the reference's; an arm's same-harness floor is the highest among the controls on its execution path and, if it names one, its engine. Arms are sorted by mean KL, and each pair of adjacent arms is ranked only when all of these hold, else listed as not resolved with the first that fails: (1) when their harnesses differ at all (an unnamed engine against a named one included), each arm whose harness does not match the reference's (both, when they name two different engines) has a same-harness floor; (2) they are not both single runs; (3) their runs do not overlap (runs that interleave say the order reverses between runs); (4) the difference of their means exceeds the widest of each multi-run arm's boot spread, the group's widest boot spread when one of them is a single run, the spread of two or more controls whose harness matches each arm's, and the same-harness floors of (1). An arm without a run on a corpus its reference has another report on (controls included), and an `--arm` name none of whose labels occurs in any report, are listed as missing. JSON schema `sonde-llm/kl-table/v1`; exit 2 when a file named is not a report or no report is found.
- **On a receipt.** `bench --kl-report kl.json` attaches the comparison; one that scored another image than `--image-digest` is refused (exit 2), one that names no image is noted, and a comparison without thresholds renders as measured, not judged.
