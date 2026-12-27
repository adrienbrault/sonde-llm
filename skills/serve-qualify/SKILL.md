---
name: serve-qualify
description: Qualify an OpenAI-compatible LLM server or serving recipe with sonde-llm (preflight, smoke, qualify, release ship, measure, verdict, hygiene). Use when gating a launcher change before a boot, checking a fresh boot, qualifying and shipping a recipe's numbers and card, or comparing two builds' speed.
---

# Qualify a serving recipe

sonde-llm answers one question per need in its `NEEDS.md`: does this listener do what coding agents depend on? Four loops, each with its own budget; every step ends on its completion criterion. `sonde-llm <command> --help` has every flag.

| When | Steps | Typical time |
|---|---|---|
| A launcher or profile change, before stopping anything | 1 | under a second |
| Right after every boot | 2 | about a minute |
| A promotion or any published number | 3, 4 | about 6–8 minutes |
| Two builds or settings to compare | 5 | about 2 minutes per block, 3–6 block pairs |

A new model starts from `sonde-llm init` (`--engine`, `--model`, `--served-name`, `--out`, plus `--tp`, `--interconnect`, the template's parsers and `--image-digest` as the recipe needs): it writes a starter `serve.sh` with the Day-0 serving settings and its `profile.json`, which step 1 checks. Host glue (GPU locks, gateways, private paths) wraps the starter in its own script rather than editing it.

## 1. Preflight (before touching the server)

`sonde-llm preflight --launcher <serve script or argv.json> --profile <profile> --strict`

Done when it prints `PREFLIGHT_OK`. A FAIL names the launcher line to fix; fix it before stopping or restarting anything, so a broken candidate costs no downtime. A WARN means the analyzer could not follow part of the launcher: answer it in the profile (`env` for branch inputs, numbered `env` keys for the launcher's arguments, `launcher_commands` for helpers that start no server or wrappers that start TabbyAPI, `sourced_files` for a sourced library's local copy) or simplify the launcher; never accept it. Every answer is echoed in the `launcher-boundary` row.

## 2. Smoke the fresh boot

`sonde-llm gate --smoke --base-url <url>/v1 --profile <profile> [--launcher <script>] --json-out smoke.json`

Run it right after the boot, before users or a long benchmark touch the server, without `--strict`. Done when it exits 0 with no FAIL row. It covers the regressions that reached production: known answers, image read, prefix cache (its detail says whether the warm output equals the cold one; the N19 row `prefix-cache-identity` fails on any difference, on evidence short of token IDs over every generated token, or on an unproven hit, and exists only for recipes whose profile sets `cache_identity_gate`), efforts, tools, reasoning history (N13), decode collapse with a stream past ~262K context (N14, with the long stream's own rate), deep prefix reuse (warm TTFT against the cold prefill), a cold prefill during decode (N15), and the minimum free VRAM sampled during the deep cold prefill (N16, `telemetry.nvidia_smi`; set `telemetry.min_free_mib` per recipe from a measured operating point). A FAIL is a broken or degraded boot: roll back or fix before exposing it. A WARN is missing evidence (no token IDs, no Prometheus counters); read its detail once per recipe. A smoke report is never gate evidence for a publishable receipt.

## 3. Qualify (unified gate + bench)

`sonde-llm qualify --base-url <url>/v1 --profile <profile> --launcher <script> --image-digest <sha256 of the served image, from docker inspect --format '{{.Image}}' <container>> [--boot-log boot.log | --boot-audit boot-audit.json | --kv-pool <tokens>] [--kl-report kl.json] [--prefill-ramp 32k,64k,128k,256k,500k] [--screen-first --baseline <daily-qualify.json>] [--status-file status.json] --out-dir out`

Unified `qualify` is the primary promotion path: it runs `boot-audit` (when `--boot-log` is passed), `gate --replay --strict` (with deep prefill deferred to `bench` so the server only pays one cold deep prefill, and failing fast right after `live` checks if any fail), and `bench --mode qualify` (attaching the `nvidia-smi` / `host-memory` sampler around `bench`'s deep prefill ramp, reusing `ceiling@c1` for determinism and ramp prefixes for `floor-long`), writing `boot-audit.json`, `gate.json`, `qualify.json`, and a self-contained dark-mode `report.html` (printed as a clickable `file://` URL; disable with `--no-html`, or render offline from any receipt with `sonde-llm render --receipt qualify.json --html report.html`) under `--out-dir`.

**Fail-fast candidate screening (`--screen-first`):** when qualifying a candidate against a daily baseline, pass `--screen-first --baseline <daily-qualify.json>` (optional `--screen-cells`, `--screen-min-delta-pct`, default `-2`). After live checks pass, `qualify` screens the concurrent floor cells first: if any regresses past the threshold or errors, it aborts with **exit code 3** and writes `<out-dir>/screen-abort.json` without burning `cliff`/full `bench`; otherwise it continues in the same boot and reuses the screened cells.

When comparing a candidate build against a reference baseline, record the reference once (`sonde-llm kl record --out ref-kl.json`) and score the candidate (`sonde-llm kl score --ref ref-kl.json --image-digest <sha256> --json-out kl.json`) so teacher-forced KL divergence travels with the speed receipt via `--kl-report kl.json`. When checking through a shared gateway whose `/metrics` belongs to another backend, pass `--no-telemetry`.

Done when `qualify` exits 0, `out/gate.json` has status PASS under `--strict`, and `qualify` prints no `not publishable:` line (every cell without errors, a `sha256` image digest, a PASS full `gate` report, deterministic greedy output or a profile whose `bench.determinism_advisory` names why this engine's greedy output may differ); its `note:` lines say which cells were skipped and why. The default sizes take about 18 minutes on a two-GPU server; `bench.floor_requests_c1` 12, `floor_requests` 40, `code_gen_tokens` 2048 and `ceiling_rounds` 1 bring it to about 6. Compare against the previous receipt with `sonde-llm diff old.json out/qualify.json` (exits nonzero on regression beyond threshold), or compare multiple arms with `sonde-llm compare --arm base=old.json --arm cand=out/qualify.json [--kl cand=kl.json] [--eval cand=eval.json] --html compare.html` (self-contained dark-mode HTML + Markdown/JSON tables). `--mode sweep` (`bench --mode sweep`) explores a concurrency curve and is never publishable.

When reporting `qualify` results or promotions to the user, lead with one row per recipe showing **`per-stream / total`** in every multi-stream cell plus **Prefill** and **KV pool** (`| Recipe | c1 | c4 (stream / total) | c8 (stream / total) | c16 (stream / total) | c16 ceiling (stream / total) | Prefill | KV pool |`). Keep `measure` blocks as internal A/B screening evidence rather than the user-facing headline table.

**Debugging or fallback flags:**
- Read every non-PASS row's `detail` and `fix` in `out/gate.json`: SKIP and WARN are missing evidence, never a pass, and a row's detail says which evidence it used (token IDs beat counts).
- Before rerunning a whole qualification for one failed live row, replay that row: `sonde-llm gate --only <row> --base-url <url>/v1 --profile <profile> --repeats 20 [--max-tokens <n>] [--margin] --json-out only.json` sends the row's own request and matcher N times, one at a time as the gate does, and prints each repeat's verdict, finish reason, completion tokens against the effective `max_tokens`, and with `--margin` the first answer token's top-1 minus top-2 logprob. A row that fails only at the gate's budget passes at a larger `--max-tokens`; `--concurrency C` stresses batching. Multi-row and stateful rows are refused with the replayable list, and the report is never gate evidence.
- When choosing between candidate builds of one model (a quantization, a kernel, a cache layout), add `--behaviour` to `qualify` (or `gate`): long exact counts beside churning requests (N20), cached against cold follow-ups that resend generated token IDs (N21), and decode against the same server's teacher-forced prefill (N22), each beside its concurrency-1 control. Run it on the reference build first and declare the profile's `behaviour` thresholds from that run.
- Without a profile, `sonde-llm check --base-url <url>/v1 [--replay]` describes a server; that run reports and never certifies. If you must run the two steps separately, use `gate --replay --strict --defer-deep-prefill --json-out gate.json` followed by `bench --mode qualify --sample-vram --gate-report gate.json --receipt-out qualify.json`.

## 4. Ship (render, README, cards, lint, hygiene)

`sonde-llm release ship --repo <repo> --receipt out/qualify.json [--stage-dir bench/results/<slug> --sanitize OLD=NEW] [--kl out/kl.json] [--publish-record out/publish.json] [--chart-label "<label>" --release-label "<tag>" --release-desc "<desc>"] [--card-recipe <card repo>/recipes/<id>.json --card-cmd "<cmd>" --card-out-src <png>]`

`release ship` is the primary path to publish a qualified receipt: with `--stage-dir` (and repeatable `--sanitize OLD=NEW`), it copies and scrubs `qualify.json`, sibling `gate.json`, `--kl`, and `--publish-record` into the recipe repo and upserts `bench/history-chart.json` with the post-sanitization SHA-256 and `kl_nats`; then renders the decode/prefill/history charts (`docs/img`), updates the recipe repo's `README.md` `numbers` and `progression` managed blocks plus `docker pull <repo>@sha256:...` (and the hashed card PNG reference when `--card-cmd` is configured), syncs all receipt/KL/provenance fields into `<card repo>/recipes/<id>.json` while preserving custom human labels (failing on any broken card invariant), and runs `sonde-llm recipe lint <repo>` (`RECIPE_LINT_OK`). Run `sonde-llm hygiene <repo> --deny-file <private deny file> --git-history` (`HYGIENE_OK`) before pushing. Use `--dry-run` to preview and `--check` to verify zero drift.

When customizing chart or README paths manually, use `sonde-llm render --receipt out/qualify.json [--history older.json ...] --out <docs dir> [--readme <repo>/README.md --history-dir <results>] [--card-recipe <card repo>/recipes/<id>.json]`, `sonde-llm recipe init <dir>`, `sonde-llm recipe lint <repo>`, and `sonde-llm hygiene <repo> --deny-file <private deny file> --git-history`. Numbers in prose come from the generated Markdown, never typed.

## 5. Compare two builds

- **In-boot runtime switches (preferred when toggling a flag/file/clock without rebooting):**
  `sonde-llm measure --inboot-pairs <N> --base-url <url>/v1 --profile <profile> --seed <S> --class <identical|kernel|numerics> --run-dir out [--toggle-file <path> | --toggle-cmd <sh-cmd>] [--off-val <v> --on-val <v>] [--pre-shape-cmd <cmd> --post-shape-cmd <cmd>] [--profile-trace-dir <dir> --profile-reduce-preset <preset>]`
  Then decide with `sonde-llm verdict --run-dir out --guard` (auto-detects `inboot: true`; `--baseline` is an alias for `--base`).
- **Across-boot blocks:**
  `sonde-llm measure --base-url <url>/v1 --profile <profile with bench.shapes> --seed <S> --block <n> --arm <base|candidate> --class <identical|kernel|numerics> --receipt-out out/b<n>-<arm>.json [--raw-out out/b<n>-<arm>.jsonl]`

End-to-end comparisons are a **regression guard** of a few percent: put `"guard": true` in the profile's `bench.verdict` (margin 4 % unless set) before measuring, or read blocks already measured with `sonde-llm verdict --guard`. Under `--class identical`, step time decides and tokens per step / decode rate refuse a PASS only on a credible loss past the margin; under `--class numerics` (drafter, draft-width, or numerics changes), per-stream decode rate decides directly at the guard margin. A kernel or graph change smaller than that belongs to an op microbenchmark or a fixed-draft step-time measurement, not to this loop. A 1 % flatness rule (no `guard`) is for runtime switches inside one boot on a server whose greedy decode repeats across batches; servers with adaptive speculative decoding usually fork.

Name the class before measuring: `identical` for a change that leaves greedy output bitwise unchanged, `numerics` for anything that can move acceptance or the work per step. First run `sonde-llm identity repeat --base-url <url>/v1 --profile <profile with bench.shapes>` (a minute or two): where a shape's output forks (batched, or sampling without a seed), tokens per step follows the text, so class identical says MORE until it settles and FAIL if still undecided at max_pairs (it settles flat only on small fork noise); follow its advice (`numerics`, or read with `--guard`), and run it again when it gives none. Give the shapes `request` `{"temperature": 0}` for greedy decode. Blocks copy the rule, so it cannot change within a comparison. Give both arms the same `--boot-id` when they run in one process (one image). Across boots, measure the base arm on the candidate's day and set `boot_floors`; a `note:` that a shape can never be flat across boots means: switch both arms inside one boot, or calibrate its floor on more boots. Measure on a quiet host: concurrent CPU load on the server's host multiplies the pair spread (one A/A: 0.35–1 % quiet against 2–6 % under a benchmark's containers).

Then loop:

1. `sonde-llm verdict --seed <S> [--base <label>] [--candidate <label>]` prints the first pair's order (`next: block 0: measure <arm>, then <arm>`) and exits 3.
2. Measure the printed block of each arm, in the printed order, with the same seed; each block exits 0 when every shape was measured. On one boot a pair measured in another order refuses the PASS.
3. Run `sonde-llm verdict out/*.json [--markdown-out verdict.md] [--json-out verdict.json]`. While it exits 3 (MORE), go back to step 2 with the block and order it printed. Exit 0 is PASS, 1 FAIL or VOID (the reasons name the shape, the regression, the stalls or the drift), 2 not comparable (the message names the difference: fix it and re-measure, never edit a receipt). With `telemetry.nvidia_smi`, blocks on another driver, another card set or another after-pass PCIe link width are not comparable; a `warning:` that one of these is unknown means it was not checked for those blocks (an older block, or a field the driver does not report).

A shape flagged `bunched_frames`, `merged_outputs` or `counter_mismatch` is judged on decode rate only. Blocks are never publishable, and `diff` and `render` refuse them.
