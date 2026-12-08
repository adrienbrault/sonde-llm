---
name: serve-qualify
description: Qualify an OpenAI-compatible LLM server or serving recipe with sonde-llm (preflight, smoke, gate, bench, render, measure, verdict, hygiene). Use when gating a launcher change before a boot, checking a fresh boot, measuring and publishing a recipe's numbers and card, or comparing two builds' speed.
---

# Qualify a serving recipe

sonde-llm answers one question per need in its `NEEDS.md`: does this listener do what coding agents depend on? Four loops, each with its own budget; every step ends on its completion criterion. `sonde-llm <command> --help` has every flag.

| When | Steps | Typical time |
|---|---|---|
| A launcher or profile change, before stopping anything | 1 | under a second |
| Right after every boot | 2 | about a minute |
| A promotion or any published number | 3, 4, 5 | about 8 minutes |
| Two builds or settings to compare | 6 | about 2 minutes per block, 3–6 block pairs |

A new model starts from `sonde-llm init` (`--engine`, `--model`, `--served-name`, `--out`, plus `--tp`, `--interconnect`, the template's parsers and `--image-digest` as the recipe needs): it writes a starter `serve.sh` with the Day-0 serving settings and its `profile.json`, which step 1 checks. Host glue (GPU locks, gateways, private paths) wraps the starter in its own script rather than editing it.

## 1. Preflight (before touching the server)

`sonde-llm preflight --launcher <serve script or argv.json> --profile <profile> --strict`

Done when it prints `PREFLIGHT_OK`. A FAIL names the launcher line to fix; fix it before stopping or restarting anything, so a broken candidate costs no downtime. A WARN means the analyzer could not follow part of the launcher: answer it in the profile (`env` for branch inputs, numbered `env` keys for the launcher's arguments, `launcher_commands` for helpers that start no server or wrappers that start TabbyAPI, `sourced_files` for a sourced library's local copy) or simplify the launcher; never accept it. Every answer is echoed in the `launcher-boundary` row.

## 2. Smoke the fresh boot

`sonde-llm gate --smoke --base-url <url>/v1 --profile <profile> [--launcher <script>] --json-out smoke.json`

Run it right after the boot, before users or a long benchmark touch the server, without `--strict`. Done when it exits 0 with no FAIL row. It covers the regressions that reached production: known answers, image read, prefix cache (its detail says whether the warm output equals the cold one; the N19 row `prefix-cache-identity` fails on any difference, on evidence short of token IDs over every generated token, or on an unproven hit, and exists only for recipes whose profile sets `cache_identity_gate`), efforts, tools, reasoning history (N13), decode collapse with a stream past ~262K context (N14, with the long stream's own rate), deep prefix reuse (warm TTFT against the cold prefill), a cold prefill during decode (N15), and the minimum free VRAM sampled during the deep cold prefill (N16, `telemetry.nvidia_smi`; set `telemetry.min_free_mib` per recipe from a measured operating point). A FAIL is a broken or degraded boot: roll back or fix before exposing it. A WARN is missing evidence (no token IDs, no Prometheus counters); read its detail once per recipe. A smoke report is never gate evidence for a publishable receipt.

## 3. Gate

`sonde-llm gate --base-url <url>/v1 --profile <profile> --launcher <script> --replay --strict --json-out gate.json`

Done when `gate.json` has status PASS under `--strict`. Read every non-PASS row's `detail` and `fix`: SKIP and WARN are missing evidence, never a pass, and a row's detail says which evidence it used (token IDs beat counts). Before rerunning a whole gate for one failed live row, replay that row: `sonde-llm gate --only <row> --base-url <url>/v1 --profile <profile> --repeats 20 [--max-tokens <n>] [--margin] --json-out only.json` sends the row's own request and matcher N times, one at a time as the gate does, and prints each repeat's verdict, finish reason, completion tokens against the effective `max_tokens`, and with `--margin` the first answer token's top-1 minus top-2 logprob (a near tie shows as a small margin). A row that fails only at the gate's budget passes at a larger `--max-tokens`; the report states both. `--concurrency C` is a stress option: repeats in flight share batches, so a row that fails only then points at batching, not at the row. Multi-row and stateful rows are refused with the replayable list, and the report is never gate evidence (`bench` refuses it). The cliff rows load the server for about a minute: run them on a server that is not serving users, or accept that users share it. Without a profile, `sonde-llm check --base-url <url>/v1 [--replay]` describes a server; that run reports and never certifies.

When choosing between candidate builds of one model (a quantization, a kernel, a cache layout), add `--behaviour`: long exact counts beside churning requests (N20), cached against cold follow-ups that resend generated token IDs (N21), and decode against the same server's teacher-forced prefill (N22), each beside its concurrency-1 control. Run it on the reference build first and declare the profile's `behaviour` thresholds from that run: a reference can miss a long count too.

## 4. Bench

`sonde-llm bench --base-url <url>/v1 --profile <profile> --mode qualify --image-digest <sha256 of the served image, from docker inspect --format '{{.Image}}' <container>> --gate-report gate.json [--kl-report kl.json] [--boot-audit boot.log | --kv-pool <tokens>] --receipt-out receipt.json`

When comparing a candidate build against a reference baseline, record the reference once (`sonde-llm kl record --out ref-kl.json`) and score the candidate (`sonde-llm kl score --ref ref-kl.json --image-digest <sha256> --json-out kl.json`) so teacher-forced KL divergence travels with the speed receipt. When checking through a shared gateway whose `/metrics` belongs to another backend, pass `--no-telemetry` to `gate` / `cliff`.

Done when bench prints no `not publishable:` line (every cell without errors, a sha256 image digest, a PASS full `gate` report, deterministic greedy output, or a profile whose `bench.determinism_advisory` names why this engine's greedy output may differ); its `note:` lines say which cells were skipped and why. The default sizes take about 18 minutes on a two-GPU server; `bench.floor_requests_c1` 12, `floor_requests` 40, `code_gen_tokens` 2048 and `ceiling_rounds` 1 bring it to about 6. Compare against the previous receipt with `sonde-llm diff old.json receipt.json`: a regression beyond the threshold exits nonzero. `--mode sweep` explores a concurrency curve and is never publishable.

When reporting `qualify` results or promotions to the user, lead with one row per recipe showing **`per-stream / total`** in every multi-stream cell plus **Prefill** and **KV pool** (`| Recipe | c1 | c4 (stream / total) | c8 (stream / total) | c16 (stream / total) | c16 ceiling (stream / total) | Prefill | KV pool |`). Keep `measure` blocks as internal A/B screening evidence rather than the user-facing headline table.

## 5. Render and publish

`sonde-llm render --receipt receipt.json [--history older.json ...] --out <docs dir> [--card-recipe <card repo>/recipes/<id>.json]`

Done when the charts, the `recipe-card-<sha8>.png`, `recipe.md` (its Headline table first) and `card-data.json` are regenerated from receipts only, and, with `--card-recipe`, `<docs dir>/<id>.json` is written (exit 2 names a card invariant the numbers break; nothing is written then). Copy that recipe JSON into the card repository and validate it there; replace any old card file and its link in the same change. In a recipe repository, `sonde-llm render --receipt receipt.json --readme <repo>/README.md --history-dir <results> [--card <themed card PNG>]` rewrites the README's managed blocks (card, numbers, progression) and nothing else, refusing another variant's or an unpublishable receipt; `sonde-llm recipe init <dir>` scaffolds a new recipe repository with those blocks, and `sonde-llm recipe lint <repo>` must print `RECIPE_LINT_OK` before each commit. Numbers in prose come from the generated Markdown, never typed. Before pushing a public recipe repository, `sonde-llm hygiene <repo> --deny-file <private deny file> --git-history` must print `HYGIENE_OK`.

## 6. Compare two builds

`sonde-llm measure --base-url <url>/v1 --profile <profile with bench.shapes> --seed <S> --block <n> --arm <base|candidate> --class <identical|numerics> --receipt-out out/b<n>-<arm>.json [--raw-out out/b<n>-<arm>.jsonl]`

End-to-end comparisons are a **regression guard** of a few percent: put `"guard": true` in the profile's `bench.verdict` (margin 4 % unless set) before measuring, or read blocks already measured with `sonde-llm verdict --guard`. Under `--class identical`, step time decides and tokens per step / decode rate refuse a PASS only on a credible loss past the margin; under `--class numerics` (drafter, draft-width, or numerics changes), per-stream decode rate decides directly at the guard margin. A kernel or graph change smaller than that belongs to an op microbenchmark or a fixed-draft step-time measurement, not to this loop. A 1 % flatness rule (no `guard`) is for runtime switches inside one boot on a server whose greedy decode repeats across batches; servers with adaptive speculative decoding usually fork.

Name the class before measuring: `identical` for a change that leaves greedy output bitwise unchanged, `numerics` for anything that can move acceptance or the work per step. First run `sonde-llm identity repeat --base-url <url>/v1 --profile <profile with bench.shapes>` (a minute or two): where a shape's output forks (batched, or sampling without a seed), tokens per step follows the text, so class identical says MORE until it settles and FAIL if still undecided at max_pairs (it settles flat only on small fork noise); follow its advice (`numerics`, or read with `--guard`), and run it again when it gives none. Give the shapes `request` `{"temperature": 0}` for greedy decode. Blocks copy the rule, so it cannot change within a comparison. Give both arms the same `--boot-id` when they run in one process (one image). Across boots, measure the base arm on the candidate's day and set `boot_floors`; a `note:` that a shape can never be flat across boots means: switch both arms inside one boot, or calibrate its floor on more boots. Measure on a quiet host: concurrent CPU load on the server's host multiplies the pair spread (one A/A: 0.35–1 % quiet against 2–6 % under a benchmark's containers).

Then loop:

1. `sonde-llm verdict --seed <S> [--base <label>] [--candidate <label>]` prints the first pair's order (`next: block 0: measure <arm>, then <arm>`) and exits 3.
2. Measure the printed block of each arm, in the printed order, with the same seed; each block exits 0 when every shape was measured. On one boot a pair measured in another order refuses the PASS.
3. Run `sonde-llm verdict out/*.json [--markdown-out verdict.md] [--json-out verdict.json]`. While it exits 3 (MORE), go back to step 2 with the block and order it printed. Exit 0 is PASS, 1 FAIL or VOID (the reasons name the shape, the regression, the stalls or the drift), 2 not comparable (the message names the difference: fix it and re-measure, never edit a receipt). With `telemetry.nvidia_smi`, blocks on another driver, another card set or another after-pass PCIe link width are not comparable; a `warning:` that one of these is unknown means it was not checked for those blocks (an older block, or a field the driver does not report).

A shape flagged `bunched_frames`, `merged_outputs` or `counter_mismatch` is judged on decode rate only. Blocks are never publishable, and `diff` and `render` refuse them.
