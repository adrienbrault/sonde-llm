# Session replay (`replay run`, `replay pair`)

`sonde-llm replay run` replays a [session corpus](session-corpus.md) against one serving arm and writes a private run record. In frozen mode (`sonde-llm/session-replay-run/v1`) every turn is fixed work: it is sent from its recorded history, never from the arm's own earlier replies, with the corpus's sampler and its recorded output count forced, so two arms run with one seed and block send byte-identical requests. Requests go one at a time, except in a [steady cohort](#steady-cohort). The design behind it is [replay-followup.md](replay-followup.md).

```sh
sonde-llm replay run corpus.jsonl --mode frozen --profile profile.json --base-url http://127.0.0.1:8000/v1 \
  --arm base --seed s1 --block 0 --cache cold --private-dir lab/
# the candidate, on its own server, with the same seed and block
sonde-llm replay run corpus.jsonl --mode frozen --profile cand.json --base-url http://127.0.0.1:8001/v1 \
  --arm candidate --seed s1 --block 0 --cache cold --private-dir lab/
```

The corpus goes through the same validator as `session check`, so a corpus that check refuses reaches no server. [`replay pair`](#pairing-two-runs) joins two records offline, and the planner still marks frozen cells `unsupported`. [Live mode](#live-replay) instead feeds each arm its own replies, for tool flow and session behaviour. A [steady cohort](#steady-cohort) (`--cache warm`) replays recorded turns together at c4 or c8, each with its prefix warmed and every timed request checked against its expected cache hit.

## What a turn sends

The request is built from the corpus line, never from the profile's bench request, and only these recorded fields are forwarded:

- sampler: `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`;
- thinking: `reasoning_effort`, `chat_template_kwargs`, `thinking_token_budget`, `reasoning_budget_tokens`;
- `tools`, `tool_choice`, `parallel_tool_calls`, `response_format`.

Recorded `stop` strings are dropped in both arms, because a stop ends a stream before its forced count; the turn records `stop_dropped` as a request deviation. Every other recorded key is recorded only, counted as `not_forwarded`: by name when it is on a closed list of known request fields (`max_tokens`, `seed`, `stream`, `n`, `user`, `metadata`, `logit_bias`, ...), and as `unlisted_key` otherwise, since a key's name may be corpus text. No profile extra reaches the request except the forcing key, so the sampler is always the corpus's; a turn with no sampler field records its sampler as `missing`, and the server's defaults apply in both arms. A sampler value other than a number, a bool or null is sent as recorded but recorded as its JSON type only (`string`, `array` or `object`), never its text.

The runner sets `model`, `stream` with usage, `max_tokens` (`budget.frozen`), `seed`, the forcing key and a leading tag. The tag and the seed come from sha256 of (seed, block, session, turn index), as `measure` derives its prompts: the first 8 bytes, in hex, lead the first message's content as `[tag] `, and the next 8 bytes, cut to 31 bits, are the seed. Turns of different blocks therefore share no prefix a cache could serve. A first message without text or parts to lead is `untaggable`.

Where the server has `/tokenize` (`input.template_sha256` is not `unknown`), each turn's prompt is rendered under its tag and under a second tag, and the first ID where they differ is the turn's `tag_position`: the shared opening a template renders before the first message, such as a tool block. A tag starting past one cache page (256 tokens) cannot keep turns apart, so the turn is `untaggable` and nothing is sent. Without `/tokenize`, `tag_position` is `unknown`.

## Forcing

The profile declares the mechanisms: `bench.length_field` (such as `min_tokens`), and `ignore_eos` when `cliff.request` sets it to the boolean `true`. No other key of `cliff.request` is read. Without either, frozen mode refuses before any request.

One probe per run, on the arm's input path, establishes which one the server honours. A control on a prompt that stops early ("Reply with the single word OK.") and the forced requests share the prompt, temperature 0 and `max_tokens` (1,024): only the forcing key differs. The control must stop with usage by half that cap; then each declared mechanism, length field first, is asked for all 1,024. The first that delivers them is recorded as `forcing: length_field:<name>` or `ignore_eos`, so a server that ignores the key but varies its reply length never passes. None refuses frozen mode with exit 2 and points at live mode: an unforced run would keep only the turns where both arms happened to run long, coverage chosen by outcome.

The same control must report cached tokens (`usage.prompt_tokens_details.cached_tokens`): without them no turn's cache preparation can be checked, so frozen mode refuses with exit 2 before any turn.

`max_tokens`, and the length field when that is the mechanism, carry `budget.frozen`. Tokens past the model's own stop count as work, not as a valid call. A turn that ends short of `budget.frozen` is `early_stop`, a gap, as `measure` treats a short stream.

## Input evidence

The input path is negotiated once per run, never per turn from an error body.

- **Template identity.** `/tokenize` renders a fixed conversation (a tool, a thinking block in history, and an image when the profile declares `vision`); the sha256 of its IDs is `input.template_sha256`, or `unknown` when the server has no `/tokenize`. `unknown` equals nothing.
- **Token IDs.** Under `--force-input-tokens auto` (the default) or `require`, those IDs go to `/completions` as a streamed prompt. When usage counts exactly them and reports cached tokens, the arm sends token IDs: each turn's messages and template fields (`tools`, `chat_template_kwargs`, `reasoning_effort`) go to `/tokenize`, and the IDs to `/completions` with the other fields. The turn records `input_token_sha256`. `/completions` cannot honour `tool_choice`, `response_format` or `parallel_tool_calls`: each present is a request deviation (`tool_choice_dropped`, ...). The fixed conversation is also rendered under two `reasoning_effort` values: when their IDs are equal the template does not read it, `input.reasoning_effort_rendered` is `false`, and each turn whose request sets it records `reasoning_effort_not_rendered`.
- **Text.** Otherwise, or under `never`, the arm sends chat requests and records why in `input.text_reason`: `never_requested`, `no_tokenize`, `token_prompt_refused` or `token_prompt_unproven`. `require` refuses a text arm with exit 2 before any turn.

## Cache preparation

- `--cache cold`: no turn is prepared, and none may read past its tag: its cached tokens must not exceed `tag_position`, or one cache page (256 tokens, a template's shared opening) when that is `unknown`.
- `--cache append`: a turn whose history class is `extends` is prepared by sending its previous turn's messages, under the measured turn's own tag, for one token. The measured turn must then read that preparation from the cache, and no more: its cached tokens may exceed the preparation's prompt by one token at most (an engine that caches the generated token), and it may miss part of it only within `measure`'s rule for a cache hit (`cache_missed_past` in `src/bench/runner.rs`: missed when more than 10 % and more than one page short). A preparation under its own tag would differ from the first token and fail every turn. First, retried, rewritten (`history_rewritten`) and unrelated turns are not append turns: they go cold, and the record says `cache_preparation: cold`.

A turn whose check fails, or whose reply reports no cached tokens, is `cache_prep_violated`. A turn that reads more than it was prepared to read found an earlier run's prompts in the cache: the same seed and block replayed twice on one server send the same prompts. A new `--block` changes every tag and seed, and only records of one seed and block pair, so it does not help: an A/A control on one server process, or an A/B on one host whose disk cache tier survives a restart, cannot give a pairable pair today. Replay each arm on a fresh server process, with any disk cache tier cleared or off, as `experiment run` boots each arm under one boot per arm. A new block for one arm means replaying the other arm at that block too.

## Images

A corpus line lists its images as `sha256:` references. A message part `{"type": "image_url", "image_url": {"url": "sha256:<hex>"}}` places one: the replay resolves the listed image's `private_ref` under `--private-dir` (no path out of it), checks the file's sha256, and sends it inline as a data URL (PNG, JPEG, GIF or WebP). A listed image with no reference, a missing file, another hash, an unplaced listed image or any other `image_url` part leaves the turn `image_unavailable`. A part that is neither `text` nor `image_url` (`input_image`, `video_url`, `input_audio`, a file) is never forwarded, since an engine may fetch its URL from another host: the turn is `unsupported_part`, and nothing is sent. Token IDs cannot carry pixels, so an image turn on a token-ID arm is `image_on_token_input`; run `--force-input-tokens never` to cover image turns.

## Turn status

| status | meaning |
|---|---|
| `completed` | terminal, `budget.frozen` tokens or more, cache preparation held: fixed work |
| `early_stop` | fewer than `budget.frozen` tokens |
| `cache_prep_violated` | the cold or append check failed (a read past the tag, more than the preparation, or a miss `measure` would call one), or cached tokens were not reported |
| `image_unavailable`, `image_on_token_input` | see Images; nothing sent |
| `no_frozen_budget` | `budget.frozen` is null or 0; nothing sent |
| `untaggable` | no text to lead with the tag, or the tag starts past one cache page; nothing sent |
| `unsupported_part` | a content part neither text nor `image_url`; nothing sent |
| `no_usage` | the reply carried no `completion_tokens` |
| `error` | the request failed: `error_category` holds the HTTP status and a closed category, never the body |
| `prefix_miss`, `no_cached_tokens` | a [steady cohort](#steady-cohort)'s timed request read less than its expected hit (or more than its prompt), or reported no cached tokens |

Only `completed` turns have `fixed_work: true`. Every other status is a gap, never paired work.

## The run record

Written to `--private-dir/replay-<arm>-b<block>.json`, only into a directory holding a `.sonde-private` marker; an existing record is refused, not overwritten, at the start and again at the write, so a concurrent run of the same arm and block cannot replace it. Remove it only to replace it with a replay on a fresh server process (see [Cache preparation](#cache-preparation)); a record at another `--block` would not pair with the other arm's.

| field | meaning |
|---|---|
| `schema`, `tool`, `created_utc`, `mode` | `sonde-llm/session-replay-run/v1`, the tool build, UTC time, `frozen` |
| `text_tier`, `corpus_sha256` | the corpus's tier and the sha256 of its bytes |
| `arm`, `seed`, `block`, `model` | as given, and the served model |
| `concurrency` | 1, here and on every turn |
| `cache`, `forcing`, `input` | the run's cache mode, the probed mechanism, and the negotiated input (`requested`, `evidence`, `template_sha256`, `text_reason`, `reasoning_effort_rendered`: null on a text arm) |
| `serving_key`, `recorded_class_split_describes_replayed_tokens` | `--serving-key`, and whether every turn was recorded on it. The replay forces the recorded count of serving tokens and generates its own class mix, so a turn recorded on another serving key (or `unknown`, or with no `--serving-key`) records `false` |
| `counts`, `not_forwarded`, `request_deviations` | turns per status, and the per-turn lists summed |
| `turns[]` | per turn: `line`, `turn_index`, `corpus_request_sha256`, `lineage_group` (an ordinal, never a session ID: what a pair report's floor counts), `history`, `cache_preparation`, `tag_position`, `budget`, `sampler`, `request_deviation`, `not_forwarded`, `input_evidence`, `input_token_sha256`, `sent_request_sha256`, `sent_request_sha256_without_forcing`, `status`, `fixed_work`, `error_category`, `concurrency`, `recorded_class_split_describes_replayed_tokens`, `prep_prompt_tokens`, `prompt_tokens`, `cached_tokens`, `completion_tokens`, `finish_reason`, `ttft_s`, `wall_s`, `decode_tok_s` |

`sent_request_sha256` is the canonical JSON of the body sent without `model`, as `measure`'s request hash leaves it out, so two checkpoints served under different names pair. The tag, the seed and the forcing key stay in it. `sent_request_sha256_without_forcing` also leaves the forcing key out, for a later pair of engines that force differently.

## Steady cohort

```sh
sonde-llm replay run corpus.jsonl --mode frozen --profile profile.json --base-url http://127.0.0.1:8000/v1 \
  --arm base --seed s1 --block 0 --blocks 3 --cache warm --concurrency 8 --repetitions 3 --class thinking \
  --cohort-tokens 1024 [--min-input-tokens 100000] --private-dir lab/
# then --block 1 and --block 2, and the same three blocks on the candidate's own server
sonde-llm replay pair --base lab/replay-base-b0.json --base lab/replay-base-b1.json --base lab/replay-base-b2.json \
  --candidate lab/replay-candidate-b0.json --candidate lab/replay-candidate-b1.json \
  --candidate lab/replay-candidate-b2.json --json-out lab/pair.json
```

`--cache warm` measures per-stream decode with N recorded sampled-thinking or tool turns decoding together and no cold prefill beside any of them. It answers a serving comparison at c4 or c8, which a c1 replay cannot. It needs `--concurrency` (2 or more), `--repetitions`, `--blocks` (above `--block`; a pair needs 3 or more), `--class` and `--cohort-tokens`. All of them and `--min-input-tokens` are refused with `cold` or `append`: sessions at concurrency, cold first turns beside warm ones, are a later slice, and `replay pair` never joins them with a cohort. Each run is one block, and records `sonde-llm/session-replay-run/v2`, so a build without the cohort rule refuses it. C1 records keep `v1` and their bytes.

- **The cohort.** A turn is eligible when:
  - its class matches: `thinking` when `recorded.class_tokens.thinking` is at least half of `recorded.output_tokens`; `tool` when it finished on `tool_calls` with `class_tokens.tool` above 0;
  - it is sampled: a recorded temperature of 0 is excluded, and a missing sampler stays `missing`;
  - it has at least `--min-input-tokens` recorded input tokens;
  - it carries no image, so both arms draw the same turns before any request;
  - its first message can lead the tag.

  Eligible turns are ordered by sha256 of (seed, request hash), and the first N of distinct lineage groups are taken. The block is not in the key, so every block and both arms replay the same N turns, under `cohort.selection_sha256`; tags and seeds still change per block. Fewer than N exits 2 before any request: a cohort is never shrunk.
- **One length.** `--cohort-tokens` replaces each turn's recorded budget, since unequal lengths end streams at different times. The turn records the deviation `budget_cohort`, and its recorded class split never describes the replayed tokens. This is a decode screen, not a request-time replay.
- **Usage on every frame.** Every cohort request asks for `stream_options.continuous_usage_stats`, as `measure` does under `bench.continuous_usage`. A server whose first warm-up comes back without usage on its token's frame exits 2 before any timed request, as frozen mode refuses a server without cached tokens.
- **Warm-up and two probes.** After the forcing probe, each stream sends its exact timed body for one token, without the forcing key: its warm-up. It then sends that twice more at once, before the next stream's warm-up: its probes (warm-up₁, probe₁, probe₁, warm-up₂, ...). The two probes must read equal cached tokens, and that read is the stream's expected hit H, page rounding included. A probe that re-prefilled an evicted tail re-caches it, so the next one reads more.
  - Two probes that read apart, a probe under 0.9 of the prompt, or one without cached tokens stops the block as `warmup_unproven` before any timed request. On an engine with a coarse cache granule, a short prompt can fail the 0.9 floor, since its rounded tail is over 10 %; `--min-input-tokens` keeps such turns out.
  - The warm-up's own read is recorded, never gated: a prefix already cached is harmless when every timed request must still hit.
- **Every timed request** must read H ≤ `cached_tokens` ≤ `prompt_tokens`, on every repetition, the first included. Under H (or over the prompt) it is `prefix_miss`. A later warm-up that evicted an earlier stream's prefix, or an eviction between repetitions, shows there. No `cached_tokens` is `no_cached_tokens`, which never passes. A read above H means both probes read a degraded hit: the row stays `completed`, and `missing_evidence` counts it as `expected_hit_unstable`.
- **Barrier.** A repetition sends its N prebuilt bodies together, once every stream of the previous one ended. A failed request ends the block (`stopped: error`).
- **In-window rates.** Per repetition, the window runs from the latest stream's `bench.skip_steps`-th frame to the earliest stream's last frame, where every stream decodes. Each row's `window_decode_tok_s` is its tokens inside that window over its time there, counted from the usage on every frame (`pass::analyze`'s exact in-window rates, the ones `measure` reports as `decode_in_window`). It is the rate a pair compares. A stream that accepts fewer tokens a step, or stalls, lives longer than the others; the steps it decodes with fewer streams stay out of every rate. `window_s` is the window's span and `window_tokens_min` the fewest tokens any stream decoded in it. Under 32, or with no window, the repetition is `short_window`. The record keeps `skip_steps`, and two arms whose `skip_steps` differ never join. Frames that lost their usage mid-run count as `no_frame_usage`. Each row's `decode_tok_s` stays the whole-stream rate, as at c1, recorded and never compared.
- **Overlap, information only.** Per stream, the share of its decode steps past `bench.skip_steps` that the window held; `overlap` is the lowest. It shows how unequal the streams' lives were, and gates nothing: the rates already leave the rest out. `decode_aggregate_tok_s` sits beside it.
- **Preemptions.** Around each repetition, the profile's Prometheus metrics (`telemetry.metrics_url`, default `<server>/metrics`) are read as `bench`'s cell pressure reads them: a read-only GET, only when that URL is on the base URL's own host. `preemptions` is the counter's growth, or null when it cannot be read: no endpoint, no counter, a counter that went backwards, or a URL on another host. The scrape's notes name the URL and are dropped.

The record adds, beside the c1 fields (`concurrency` is N, `cache` is `warm`):

| field | meaning |
|---|---|
| `regime`, `declared` | `steady_cohort`; `blocks`, `repetitions`, `cohort_tokens` |
| `cohort` | `class`, `min_input_tokens`, `eligible` (turns that passed), `selection_sha256` |
| `stopped` | `warmup_unproven`, `error`, or null |
| `missing_evidence` | counts by label: `no_cached_tokens`, `no_usage`, `no_timing` and `expected_hit_unstable` per row, `no_preemption_counter` and `no_frame_usage` per repetition |
| `warmups[]` | per stream: `stream`, `status` (`ok`, `warmup_unproven`, `error`), `prompt_tokens`, `cached_tokens` (the warm-up's), `probe_cached_tokens` (the two probes' reads; equal, they are H) |
| `repetitions[]` | `index`, `window_s`, `window_tokens_min`, `overlap` (information only), `decode_aggregate_tok_s`, `preemptions` |
| `turns[]` | one row per (repetition, stream), with `repetition`, `stream`, `expected_cached_tokens` (H), `window_decode_tok_s` and `prep_prompt_tokens` (the warm-up's prompt) |

Exits 0 only when the block itself can pair `ok`: no gap, no missing evidence, every declared repetition run, at least 32 tokens per stream in every window, and no preemption. Exits 1 otherwise, and 2 as frozen mode does, on a short cohort, or on a server without usage on every frame.

**Pairing.** `replay pair` takes every block record of each arm, `--base` and `--candidate` once per block. All records must share the tier, corpus, seed, concurrency, `declared` and `selection_sha256`. Each side's records must name one `arm`, and the two sides different ones, so a record swapped between `--base` and `--candidate`, or given on both, exits 2. Each arm holds each block at most once, within `declared.blocks`. Anything else exits 2, and so do a c1 record beside a cohort's, a record of another regime, an unknown `missing_evidence` label and a negative preemption count. Rows join by (block, repetition, stream) under the c1 join conditions and compare `window_decode_tok_s`. The pair re-reads every row and record rather than trusting a row's `status`: each completed row's `cached_tokens` against its `expected_cached_tokens` and `prompt_tokens`, each record's `missing_evidence` (the larger of its count and the rows' stands), and the rows as exactly one per declared (repetition, stream). The pair gets one status:

| status | when, on either arm |
|---|---|
| `broken` | a fault observed: `prefix_miss` (a read under H or over the prompt), `preempted` (counter growth other than 0), `early_stop`, `error`, any c1 join gap except `no_timing` (`deviation_mismatch`, `request_mismatch`, ...), `blocks_short` or `repetitions_short` (fewer records or repetitions than declared), `rows_unkeyed` (a (repetition, stream) row twice, missing or out of range) |
| `unproven` | evidence absent: `no_cached_tokens`, `no_usage`, `no_timing`, `no_preemption_counter`, `no_frame_usage`, `warmup_unproven`, `expected_hit_unstable` (a read above H), `short_window` (a window under 32 tokens for some stream, or none), `too_few_blocks` (under 3 declared) |
| `ok` | neither |

`broken` wins over `unproven`. `reasons[]` lists each as `reason`, `arm` (`base`, `candidate`, or `pair` for a join gap and `too_few_blocks`), `block` and `count`. The unproven reasons are the missing evidence, named; none is ever passed. One bad request breaks the whole pair, not its row: dropping the row would select coverage by outcome. Only `ok` writes `ratios` and a per-block `decode_tok_s_ratio`. `ratios.decode_tok_s` (higher is better, from `window_decode_tok_s`), `wall_s` and `ttft_s` (lower is better) are ln(candidate / base) per joined row, averaged per block. The interval is over those block means (`interval_unit: block`): the streams of one repetition share a batch and are not independent. Under 3 blocks it has one degree of freedom or none, so the pair is `too_few_blocks`. `boot_floor_excluded` is `true`, and no floor folds the cell (`warm@c<N>`), which is declared, not drawn from the corpus. `blocks[]` gives each block's lowest overlap per arm, as information. The console's first line is the status and its reasons. Exit 0 only on `ok`, 1 otherwise with the report written, 2 on a refusal.

**Limits.**
- An engine that exports no preemption counter is always `unproven`.
- An engine that sends no usage on every streamed frame cannot run a cohort (exit 2), and one whose cached prefix grows after a generation, so that a timed request reads above two equal probes, is always `unproven` (`expected_hit_unstable`).
- A record deleted and its block re-run until clean cannot be seen offline.
- An engine that misreports `cached_tokens` is not detected.
- Repetitions resend one byte-identical request, so they are not independent samples.
- The token-ID path of a cohort is not covered by the test mock, whose batch-engine model paces only chat requests.

## Live replay

```sh
sonde-llm replay run corpus.jsonl --mode live --profile profile.json --base-url http://127.0.0.1:8000/v1 \
  --arm base --seed s1 --block 0 --private-dir lab/
```

`--mode live` runs each session of the corpus as a chain on this arm's own replies, one request at a time in corpus order. From the second turn on, a request holds the arm's fresh output, so a live record is evidence about tool flow and session behaviour, never a speed comparison: every turn has `fixed_work: false`, and `replay pair` refuses the record as `not_fixed_work`.

- **The first turn** of a session is sent from the corpus, its first message led by the tag of (seed, block, that turn). Every later request of the session keeps that tag, so the arm's own prefix stays cacheable from turn to turn, and `cached_tokens` shows how much of it the server reused.
- **A later turn is on the chain** when its history class is `extends` and the turn it extends has the chain's last messages (the chain's last turn, or a retry of it). Its continuation is the corpus's messages past that turn's: the recorded reply, then one or more `user` or `tool` messages. The request is the arm's previous request, the arm's own reply in place of the recorded one, then those messages. When several turns extend the chain's last turn this way, the first in corpus order takes the chain.
- **The reply as resent**: the arm's content and tool calls, and its reasoning only when the recorded reply carries a non-empty `reasoning_content` or `reasoning`, under that field, as the recording client resent its own. Each tool result goes with the recorded call it answers, named by its id, and is sent with the arm's call at that call's position. The recorded calls' ids must be non-empty and distinct, or no result maps to a single call (`unfit_history`). A recorded call that no result answers is sent as recorded: the arm's call at its position, with no result invented for it.
- **Divergence.** A recorded tool result answers the recorded call, so the arm's reply must make the same calls: the same count and, position by position, the same name and the same arguments (the same string, or the same parsed JSON). Otherwise that reply's turn records `chain: diverged` and a `divergence`: `no_tool_call` (the recording called a tool, the arm did not), `unexpected_tool_call`, `tool_count`, `tool_name` or `tool_arguments`. Calls that match but whose ids are empty or repeat are `ambiguous_call_ids`: a result sent with them could not be linked to one call. The session's chain ends there, and its later turns are `not_sent`: no tool result is invented or attached to another call. A reply that fits feeds the next request (`chain: continued`).
- **Off the chain.** A helper, retried, rewritten or unrelated turn, or one extending such a turn, is `off_chain`: not sent, and the chain goes on with the next turn that extends it. So is a turn that extends the chain's last turn with `user` messages alone and no reply, such as a side request appended to the history. A helper that appends a reply and then a `user` instruction to the chain's last turn has the main thread's shape and cannot be told apart: it fits and takes the chain, and the main thread's next turn is then `off_chain`. This is a known limit.
- **The request.** The closed list of forwarded fields of [What a turn sends](#what-a-turn-sends), with the corpus's sampler, and the recorded `stop` strings, which live mode sends. `max_tokens` is `budget.cap`; there is no forcing key and no forcing probe, whatever the profile declares. The seed comes from (seed, block, turn). Requests are chat requests, where a reply's tool calls and reasoning are parsed: `input.evidence` is `text` with `text_reason: live_mode`, and `input.template_sha256` still identifies the template. `--cache` and `--force-input-tokens require` are refused.
- **Tool validity**, one label per call of each completed reply (a `no_usage` reply's calls are not counted), against the turn's own `request.tools`, the first check that fails: `undeclared_name`, `arguments_not_json_object`, `missing_required_key` (of the tool's `parameters.required`), else `valid`. It is a schema check of every call, not `check`'s fixed `read_file` probe.

| status | meaning |
|---|---|
| `completed` | sent; a terminal reply with usage |
| `error`, `no_usage` | sent; the request failed, or the reply carried no `completion_tokens`. The chain ends |
| `no_cap`, `untaggable`, `image_unavailable`, `unsupported_part` | not sent: a null `budget.cap`, a first message without text to tag, or an image or another part as under [Images](#images) (on a later turn, those in its new messages). The chain ends |
| `unfit_history` | not sent: the continuation is not one recorded assistant reply, with non-empty distinct call ids, followed by user or tool messages, each tool result answering one of its calls by id. The chain ends |
| `off_chain` | not sent; the chain goes on |
| `not_sent` | not sent: the session's chain had ended |

The record is written to `--private-dir/replay-<arm>-b<block>.live.json`, under the same marker rule, and an existing one is refused. Its schema is `sonde-llm/session-replay-live/v1`, with `mode: live`, `forcing: none` and no `cache`: a reader of fixed-work records refuses it on the schema alone. Beside the header fields (`text_tier`, `corpus_sha256`, `arm`, `seed`, `block`, `model`, `concurrency`, `input`, `serving_key`, `counts`, `not_forwarded`):

| field | meaning |
|---|---|
| `divergences` | sessions per divergence label |
| `tool_calls`, `tool_calls_valid`, `tool_validity_rate` | over every completed reply; the rate is null without calls |
| `sessions[]` | per session, in corpus order: `session` (an ordinal, never its ID), `lineage_group`, `turns`, `turns_completed_before_divergence` (the session's completed turns: in a session that diverged, those up to and including the turn whose reply diverged, since nothing is sent past it; in any other session, all of them), `ended` (`end`, `diverged`, or the status that stopped the chain), and the same three tool-call fields |
| `turns[]` | per turn: `line`, `turn_index`, `corpus_request_sha256`, `lineage_group`, `session`, `history`, `budget`, `sampler`, `not_forwarded`, `status`, `fixed_work` (`false`), `chain`, `divergence`, `error_category`, `tool_validity`, `prompt_tokens`, `cached_tokens`, `completion_tokens`, `finish_reason`, `ttft_s`, `wall_s`, `decode_tok_s` |

A completed turn's `chain` says what became of its reply: `continued`, it fed the next on-chain request, which was sent whatever its outcome; `diverged`, its calls did not match those that turn's recorded continuation answers, or their ids were ambiguous; `end`, no request was built on it, because no later turn extended it on the chain, or because the next one that did was not sent for want of what it needed (`no_cap`, `untaggable`, `image_unavailable`, `unsupported_part`, `unfit_history`).

No turn carries a hash of its sent body: from the second turn on, that body holds the arm's output.

## Pairing two runs

```sh
sonde-llm replay pair --base lab/replay-base-b0.json --candidate lab/replay-candidate-b0.json --json-out lab/pair.json
```

`replay pair` joins two run records turn by turn, offline: it opens no socket. Both records must be frozen (a live record is refused as `not_fixed_work`) and share the tier, `corpus_sha256`, seed, block and turns (line, request hash, lineage group); anything else exits 2. A record without `lineage_group` was written by an older build: re-run `replay run`. Each arm runs on its own fresh server process, at the same seed and block (see [Cache preparation](#cache-preparation)).

A turn pairs when both records completed it as fixed work and agree on:

- input evidence (a token-ID arm never pairs with a text arm) and input identity: `input_token_sha256` on token arms, `input.template_sha256` on text arms, where `unknown` equals nothing, itself included;
- `budget`, the forcing mechanism, the request deviation set and `cache_preparation`;
- `sent_request_sha256`. Under `--allow-forcing-diff`, arms that force differently (`min_tokens` on one engine, `ignore_eos` on another) join on `sent_request_sha256_without_forcing` instead, and the report says so.

Every other turn is a gap, counted under the first reason it meets in this order: the base's status, then the candidate's (`early_stop`, `cache_prep_violated`, `untaggable`, `error`, ...), `input_mismatch`, `input_unknown`, `budget_mismatch`, `forcing_mismatch`, `deviation_mismatch`, `cache_prep_mismatch`, `request_mismatch`, and `no_timing` (a wall or TTFT time missing or not positive on either side).

Cells are keyed by cache preparation (`cold`, `append`): the records carry no depth bucket, and the history class mostly decides the preparation. A gap counts in the base turn's cell.

The unit of the statistics is the lineage group, not the turn: a group's turns share history and server state and run back to back, so a load or thermal episode in either run moves the whole group. Each group's mean ln ratio counts once. `ln_mean` is the mean of those group means, the point estimate, and the interval comes from the same helpers (`paired_summary`, `credible_lower`, `credible_upper`) over them. Each arm ran once, so no run-to-run or boot variance enters it: `boot_floor_excluded` is `true`, as `score` records for one boot per arm. Read the interval as the spread across lineage groups within these two runs, never as a bound on a rerun or another boot.

| field | meaning |
|---|---|
| `schema`, `tool`, `mode`, `text_tier` | `sonde-llm/replay-pair/v1`, the tool build, `frozen`, the records' tier |
| `cell`, `floor` | `cache_preparation`; 5 paired turns and 3 lineage groups |
| `interval_unit`, `boot_floor_excluded` | `lineage_group`; `true` (one run per arm) |
| `forcing` | each arm's mechanism kind (`length_field` or `ignore_eos`, never the field's name), whether they differ, and whether the join left the forcing key out |
| `input` | each arm's input evidence, `token_ids` or `text` |
| `coverage` | over all turns: `turns`, `paired`, `share` (paired over turns) and `gaps` by reason |
| `cells` | per cell: the same `coverage`, `paired_lineage_groups`, and `wall_s` and `ttft_s`. Each is ln(candidate / base) over the lineage groups' mean ln ratios: `ln_mean`, `ln_sd`, `ln_lower` and `ln_upper` (one-sided 95 % bounds of the mean, together a 90 % interval), and `ratio`, exp(`ln_mean`). Above 1 the candidate took longer. Under two groups the interval is null and `no_interval` says why (`no_pair`, `one_lineage_group`) |
| `cells_withheld` | the paired turns together are under the floor, so no cell with a pair is written |

A cell with pairs under the floor folds into `other`, as `session check` folds its cells, and all of them do when the paired turns together are under it. A cell with gaps and no pair carries no ratio, so it keeps its name with its coverage (0 %) and gap counts, even when the paired cells are withheld. The top-level coverage is always written. The report is descriptive: no PASS or FAIL. `verdict` and `score` do not read it, and the planner's frozen rows stay `unsupported`.

The console prints the same aggregates. The report holds no turn, hash, ID, arm, model or seed.

- **Raw tier: a lab file.** A raw-tier pair report is private, by the owner default that figures from a private corpus stay in the lab: `--json-out` must name a file in a directory holding `.sonde-private` (exit 2 otherwise, before anything is written), and its `text_tier` line makes `hygiene` flag any copy in a publishable tree. The floor protects nothing there; it only withholds ratios from the lab on a small corpus.
- **Synthetic tier: shareable.** Its strings, keys and lines are scanned with the credential rules, the raw-tier line rule and `--deny-file` before it is written.
- **`--deny-file`** is read and validated whenever it is given, with or without `--json-out`: an unreadable, empty or invalid file exits 2. The console lines are scanned with it and the credential rules on both tiers. A hit prints and writes nothing.

Exit codes of `replay pair`:

- 0: at least one turn paired, and the report written when asked;
- 1: no turn paired (the report is still written), or the console or report matched a hygiene rule (nothing printed or written), or the report could not be written;
- 2: a record that does not parse, is not frozen or was written by an older build, two records that differ in tier, corpus, seed, block or turns, a raw-tier report outside a marked directory, or an unreadable, empty or invalid `--deny-file`.

A [steady cohort](#steady-cohort)'s blocks pair under their own rule and exit codes.

## Privacy

The run record is private. It holds counts, timings, finish reasons (a closed set), hashes, closed labels and error categories: never model output, reasoning, tool-call arguments, an error body, a session ID, a message or an image reference. The console prints counts and closed labels and names files by role, not by path. In live mode the arm's replies stay in memory, only to build the next request, and are dropped with the run: no reply text, reasoning, tool name or argument reaches the record, stdout or stderr. A raw-tier corpus is sent only to the profile's endpoint: the profile must declare `server_port`, and `--base-url` must use it at a loopback host (`localhost`, `127.0.0.0/8`, `::1`) or at the profile's [`server_host`](profiles.md#core-sections). No other host is contacted: no redirect, no proxy. The one metrics read is a steady cohort's: a read-only GET of the profile's metrics URL around each repetition, only when that URL is on the base URL's own host. It sends no corpus text, and only the preemption count is recorded.

## Exit codes

Of `replay run --mode frozen`:

- 0: the record is written and every turn completed;
- 1: the record is written with gaps, or the server could not be reached or the record written;
- 2: an invalid corpus, profile or flag, an unmarked `--private-dir`, an existing record, a raw-tier corpus off the profile's endpoint, no forcing mechanism, a server that reports no cached tokens, or a text arm under `--force-input-tokens require`.

Under `--cache warm`, 0 means the block can pair `ok`, and 2 also covers fewer eligible turns than `--concurrency` and a server without usage on every frame ([Steady cohort](#steady-cohort)).

Of `replay run --mode live`:

- 0: the record is written with no gap: every request sent completed, and no turn lacked what it needed. A divergence, an off-chain turn and the turns after a divergence are outcomes, not gaps;
- 1: the record is written with a gap (`error`, `no_usage`, `no_cap`, `untaggable`, `image_unavailable`, `unsupported_part`, `unfit_history`), or the server could not be reached or the record written;
- 2: an invalid corpus, profile or flag (`--cache`, `--force-input-tokens require`), an unmarked `--private-dir`, an existing record, or a raw-tier corpus off the profile's endpoint.
