# Benchmarking, Sweeps, and Rendering

`sonde-llm` separates **qualification** (fixed-work, publishable receipts), **exploration** (adaptive concurrency sweeps to find the knee), and **A/B comparison** (paired sequential blocks — see [Comparing builds](comparing.md)).

Every published table, chart, and recipe card is rendered directly from JSON receipts so numbers are never typed by hand.

## Qualifying a recipe (`bench --mode qualify`)

Rather than an arbitrary grid, `bench` measures honest operating bounds at realistic agent sampling (`temperature: 1.0, top_p: 0.95` by default — override via `bench.request` for the model's recommended sampler, or `{"temperature": 0}` to opt back into greedy) plus a standalone greedy N12 determinism digest:

1. **Floor** — fresh 2K prefixes with reasoning decode at the target concurrency (`c1`, `c4`, `c8`, …), a **deep thinking floor (`floor-deep@c1`)** at fixed 128K cached context (capped cleanly inside `max_model_len`, configurable via `bench.floor_deep_tokens` / `bench.floor_deep_requests`, set `0` to disable) reusing the prefill ramp's cached prefix with long-horizon reasoning prompts (`thinking/v1`), and a mixed-depth cell (`floor-long@cN`) with one high-context stream alongside the others.
2. **Ceiling** — steady-state decode on cached code prompts (one distinct prompt per stream) at one stream and at full concurrency.
3. **Prefill curve** — a chained 2× geometric ramp from 4K up to ~95 % of `max_model_len`, growing one prefix-cached prompt so each rung prefills only the newly appended tokens (`(prompt_tokens - cached_tokens) / TTFT`) and measures sampled single-stream decode at each depth. The entire curve costs the same GPU time as a single full-context prefill; if the server does not report `cached_tokens`, remaining rungs switch to fresh cold nonces so no rate is guessed. Override depths with `bench.prefill_ramp` (or set `[]` for the legacy single-length cold `bench.prefill_tokens` cell).

### Honest metrics

- **Per-stream decode**: median (`p50`) and slow-tail `p10` of `(n - 1) / (t_last - t_first)` across streams.
- **Thinking-phase decode**: when a request stays inside thinking or reports exact reasoning tokens (`usage.completion_tokens_details.reasoning_tokens` or per-frame continuous usage), `thinking_decode_tok_s_p50` / `p10` isolate thinking-phase speed from faster answer tokens.
- **Decode aggregate**: the actual sum of concurrently decoding streams' rates over the overlap window — **never** `per-stream median × stream count`.
- **Secondary metrics**: TTFT p50/p99, TTFA p50, engine step time, tokens per step, and end-to-end burst (generated tokens / wall time) are reported separately.
- **Context depth**: a prefill rung's or deep floor's depth is its target in 1,024-token units with an upper-case `K` at every size (`4K`, `128K`, `501K`, `1024K`), the same string the cell ID carries in lower case (`prefill@501k`, `prefill@1024k`). Charts, tables and cards use that one label; the measured prompt median stays in full digits beside it.
- **Rates and counts** use decimal units with lower-case suffixes (`950`, `31.3k`, `2.46M`), never the depth's 1,024-token units.
- **Mixed cell depth & speed**: `floor-long@cN` records both `long_prompt_tokens` and `long_decode_tok_s_p50` (the long stream's own measured prompt tokens and decode rate, kept separate from the shorter concurrent streams), shown in the numbers table and the cell's chart tooltip.

### Cache pressure per cell

A cell whose KV cache fills to the brim can preempt a request and recompute it inside the cell's time: its throughput drops at unchanged step times, which reads as a slower build. While each qualify cell runs, `bench` scrapes the server's Prometheus metrics (`telemetry.metrics_url`, default `<server root>/metrics`, filtered by `telemetry.metrics_model` as the gate's telemetry row reads them) just before the cell, every half second on a task of its own, and just after it. The cell records `pressure`:

- `samples`: the scrapes that answered.
- `kv_peak_pct`: the highest `vllm:kv_cache_usage_perc` or `vllm:gpu_cache_usage_perc` (the fullest engine when several label sets report one), in percent, from the scrapes while the cell ran. The scrapes around it read an idle server, so a cell that ends before its first in-cell scrape (half a second in, such as a short prefill rung) records none.
- `preemptions`: `vllm:num_preemptions_total` just after the cell minus just before it. It is absent unless both of those scrapes answered and carried the counter, and when the counter went down at any scrape or `process_start_time_seconds` changed (a restart, or a URL that answers from more than one serving process); each of these gets a note naming the cell. A restart that the server does not show in a start time, and whose counter regrows past its old value between two scrapes, is not detected.

A cell that preempted gets a receipt note, and the rendered numbers table shows Peak KV and Preemptions columns with one line per preempted cell. Such a cell is labelled `capacity-bound` in the numbers table, charts and card: its number is still shown, but read as the bound rather than as the server's speed. The card and README progression keep the label beside the value, and `diff` reports a drop on a cell that is capacity-bound on either side as a note, never as a regression. A cell without pressure data is not labelled and makes no claim. A server without metrics, or without either series, costs one note; the run never fails for it. `bench --no-telemetry` reads no metrics at all (for a server behind a shared gateway, or to keep the scrapes off the serving process while it is timed): cells carry no `pressure`, a sweep does not use its preemptions stop rule, and the receipt notes it.

### Fixed-length generation

Answers that stop early before `max_tokens` cover less work than requested and are counted and flagged. To force fixed-length decode:

- Set `cliff.request: {"ignore_eos": true}` (or your engine's equivalent).
- If the engine ignores `ignore_eos` and honors a minimum-length parameter instead, set `bench.length_field` (for example `"min_tokens"`). Every bench cell and sweep request will set that field to its own `max_tokens` (avoiding HTTP 500 errors from engines like TabbyAPI when a static `min_tokens` exceeds a cell's `max_tokens`). The gate's cliff decode streams (every stream of `cliff/long-concurrency`, the N15 decode streams of `cliff/mixed-prefill` and `cliff/prefill-contention`) set it too: they must still be decoding when their window ends, and a model that stops on its own (a fast drafter counts a hundred numbers in under a second) leaves the window uncovered and the row at WARN. When `cliff/long-concurrency`'s short streams decode together for less than half their time (a fast engine finishing a short answer before the last stream's prefill ends), its baseline runs once more with answers eight times longer.

### Diverse workloads, memory telemetry, speculative stats, and roofline

- **Diverse single-stream workloads (`--workloads` / `bench.workloads`):** Runs 4 built-in single-stream cases (greedy Python code, greedy Rust code, stochastic prose at `temperature=0.7, top_p=0.95`, and greedy OpenAI multi-tool calling) — or custom `bench.workloads` entries from the profile — recording throughput, TTFT, and tool-call counts on `receipt.workloads` and as `workload.*` rows in `compare`.
- **Peak memory watermark (`--sample-vram`):** Samples GPU VRAM (`nvidia-smi`) or Apple Silicon unified memory (`sysctl`, `vm_stat`, `memory_pressure -Q`, `ioreg AGXAccelerator`) around the prefill ramp in both `qualify` and `quick` runs, recording `hardware.memory` (`peak_used_mib`, `min_free_mib`, `min_free_pressure_pct`) and surfacing `hardware.peak_memory_gb` in `compare`.
- **Speculative decoding stats (`--server-log` / `--boot-audit`):** Parses `MTP[...]` runtime cycle lines (`tok/cycle`, `accept%`, `backbone_ms/cyc`, `mtp_ms/cyc`, `sample_ms/cyc`, `cache_ms/cyc`) and optimization lines (FitQ, A8, sparse MXFP4, paged cache) into `receipt.speculative` and `compare` (`spec.*`).
- **Exact-KL attachment (`--kl-report [NAME=]PATH`):** Accepts both full `sonde-llm/kl-compare/v1` reports and compact external exact-KL JSON (`mean_kl_nats`, `p95_kl_nats`, `hiconf_flips`, `hiconf_total`, `top1_agree_pct`, `delta_nll`). `compare` automatically reads KL attached to arm receipts and renders a prominent Fidelity strip at the top of comparison cards and HTML.
- **DRAM roofline annotation (`--dram-bw-gbs`, `--active-bytes-gb`):** Records hardware memory bandwidth and active decode weight bytes on `receipt.hardware` and displays the c1 decode roofline percentage in `bench` output, single-receipt cards, and `compare` (`hardware.roofline_pct`).
- **N12 determinism diagnostics:** When two identical greedy requests diverge, `receipt.determinism.divergence` records `first_diff_index`, normalized Levenshtein edit distance, `similarity_pct`, classification (`late_tie_flip` vs `early_divergence`), and short fork snippets.

### Release manifest

With `--checkpoint-revision` or `--checkpoint-dir` (and `--image-digest`, plus `--boot-audit` or `--launcher` for the flags), `bench` records a release manifest in the receipt's `recipe.manifest`: the image, the checkpoint's identity and the resolved serving flags under one sha256. `release promote` and `release publish` then require that manifest (`--manifest`) and compare it. See [Recipe images and release](../RECIPES.md#release-manifest-image-checkpoint-and-flags-as-one-unit).

## Concurrency sweeps (`bench --mode sweep`)

`bench --mode sweep` finds a server's saturation knee in a few minutes using one closed-loop climb across concurrency levels without draining between them. Sweep receipts have `mode: "sweep"` and are never publishable.

### How a sweep runs

- Each stream sends short floor-style requests with a fresh prefix per request (preventing prefix-cache inflation) and immediately resubmits when a request finishes.
- A level's measurement window opens once every stream has emitted output plus `settle_s`.
- The window splits into equal batches (each at least `sub_window_s` and at least the level's median request duration) and settles once at least 3 batches have relative standard error `<= rse` and total duration `>= window_min_s` (or closes at `window_max_s`, flagged `unsettled`).
- Every level reports three distinct rates:
  - **Throughput**: all generated tokens inside the window divided by window duration (includes prefill, queueing, and resubmission; drives stop rules and knee detection).
  - **Per-stream decode (p50 / p10)**: each stream's decode tokens over its decode-active time inside the window.
  - **Decode aggregate**: sum of active streams' decode rates during instants when all `c` streams decode together.
- After the sweep ends, every level is recomputed from complete request data and the stop rule is re-verified (`stop_confirmed`).

### Stop rules and knee detection

The climb stops on the first matching condition (`stop_reason`):

| Stop reason | Trigger | Exit code |
|---|---|---|
| `saturated` | Throughput gained less than `min_gain` over the previous level. | `0` |
| `collapse` | Throughput dropped past the noise band (2× combined RSE). | `0` |
| `stream_floor` | Per-stream decode p50 fell below `min_stream_tok_s`. | `0` |
| `ttft_ceiling` | TTFT p90 exceeded `ttft_p90_max_s`. | `0` |
| `levels_exhausted` | Reached the last configured concurrency level. | `0` |
| `errors` | Any request failed during or approaching the level. | `1` |
| `preemptions` | Prometheus preemption counter increased (`telemetry.metrics_url`; not used with `--no-telemetry`). | `1` |
| `queued` | Some streams emitted no output within `window_max_s`. | `1` |
| `budget` | Wall-clock `--budget` (default 15 min) expired. | `1` |

When `saturated` or `collapse` occurs more than two streams above the last good level, `sonde-llm` automatically refines the midpoint once by ramping streams down. The **knee** is the highest level that gained at least `min_gain` over every lower level without errors, preemptions, or floor violations.

### Profile settings (`bench.sweep`)

| Key | Default | Description |
|---|---|---|
| `levels` | `[1, 2, 4, 8, 12, 16, 24, 32, 48, 64]` | Concurrency ladder (last value is the cap). |
| `max_tokens` | `256` | Output tokens per sweep request. |
| `settle_s` | `3` | Warm-up seconds after all streams emit output. |
| `sub_window_s` | `2` | Minimum sub-window duration. |
| `window_min_s` / `window_max_s` | `15` / `60` | Minimum and maximum measurement window per level. |
| `rse` | `0.03` | Target relative standard error to settle early. |
| `min_gain` | `0.05` | Minimum fractional throughput gain to avoid saturation. |
| `min_stream_tok_s` | *(none)* | Optional per-stream p50 floor. |
| `ttft_p90_max_s` | *(none)* | Optional TTFT p90 ceiling. |

## Rendering, history, and diffs

- **`sonde-llm render`**: deterministically generates SVG charts (`sweep.svg` for sweeps, floor/ceiling charts for qualify receipts), a `1600x900` PNG recipe card, Markdown tables, and `card-data.json`. Every chart SVG's root carries `data-sonde-llm-build` (the tool build) and `data-sonde-llm-receipt` (`sha256:<64 hex>` of the receipt file's bytes): the build is provenance, the receipt hash binds the chart to its evidence.
  - `--card-recipe <recipe.json>` updates the measured fields of an existing card JSON in place while preserving field order and enforcing card invariants (exits 2 without writing on failure).
  - `--readme README.md [--history-dir <results>]` rewrites only the managed marker blocks (`card`, `numbers`, `progression`) of a recipe README. It refuses unpublishable receipts or mismatched `variant` labels unless overridden. `--only card,progression` (or a repeated `--only`) re-renders only the named blocks and keeps every other block and every line outside them byte for byte; it refuses a name the README lacks, a variant switch, and `progression` without `--history-dir`. The progression is described [below](#the-readme-progression).
  - Evidence a README must carry is declared on its numbers block: `<!-- sonde-llm:numbers:start receipt=bench/receipt.json kl=bf16,bf16-kv -->` names the receipt file the numbers come from (relative to the README, inside the repository) and the named KL reports (`bench --kl-report NAME=PATH`) it must carry. `render --readme` keeps both attributes and refuses, writing nothing, a declared path that is absolute or resolves outside the repository, a receipt whose bytes differ from the declared file, and one that lacks a declared report. `sonde-llm recipe lint <repo>` fails when the declared receipt is an absolute path, leaves the repository (through `..` or a symlink), is missing, is not a receipt, lacks a declared KL report, or no longer matches the sha256 the numbers block quotes (rule `evidence`); when a link to a `.json` or `.json.gz` file in README.md, THIRD_PARTY.md or docs/*.md does not resolve inside the repository (rule `link`); when a link whose text quotes a hash points at a file with another hash (rule `hash`); and when an SVG the README shows from `docs/img/` carries no `data-sonde-llm-receipt` stamp or one that differs from the declared receipt's sha256 (rule `chart`; the stamp's renderer build is printed and never compared); and, when `receipt=` is declared, when a serving number in a top-level bullet above the numbers block (`tok/s`, `t/s`, TTFT `s`/`ms`, or a `K` depth on a line naming tokens, context, window, length or depth) is not a value the declared receipt renders at the printed precision and the bullet neither links in-repo JSON evidence nor carries `prose-ok:` (rule `number`). Without `receipt=` the summary says charts were not checked and numbers were not traced. Links are read inline and reference-style (`<…>` destinations and titles included), percent-decoded, from the linking file or, when they start with `/`, from the repository root; code spans, fenced and indented code are not read. A quoted hash is `sha256`, `sha-256`, `SHA256` or `SHA-256` followed by a space, `:` or `=` and 8 to 64 hex digits, compared in any case. Links to other files and to URLs are not checked. Known gaps: a code fence inside a blockquote, or indented four spaces or more in a list item, is read as text (its links are checked), and lint does not read `.gitignore`, so an evidence file Git will not publish passes. `recipe lint --file` lints prose only and says the evidence was not checked.
- **`sonde-llm history <results-dir>`**: scans a results directory recursively and outputs one deterministic, newest-first Markdown progression table (plus optional `--json-out` index with file SHA-256s), skipping `measure` blocks and flagging unreadable receipts. A Release column (after Image) and a Description column (before File) appear when any receipt has a label or a description; the JSON index adds `release`, `description`, `prefill_tok_s` and `prefill_cold` per receipt. A row waived for a receipt (`release promote/publish --waive`, recorded in `<stem>.waivers.json` beside it) is appended to the Gate column as `<row> FAIL, waived: <reason>` (after the full gate's own status, which may be PASS when the row is another attached report's), so its FAIL always shows, and only while the receipt's bytes still match the waiver's sha256; `render` shows it on the card and in `recipe.md` the same way. It shows each receipt's build and workload, and marks a workload boundary (see below).
- **`sonde-llm diff <base> <new>`**: compares two receipts cell by cell (or two sweeps with matching settings by knee and peak) and exits `1` if throughput, decode, or prefill drops past `--threshold-pct`. A workload difference or an unknown workload is printed as a note under the header; it does not change the exit code.

### The README progression

`render --readme --history-dir <results>` fills the `progression` block with the qualify receipts of the README's model and variant (publishable ones unless `--allow-unpublishable`), newest first, one row per release:

| Column | Holds |
|---|---|
| Release | The release label in bold, then the UTC date measured as `` `YY-MM-DD` ``. The label is the release note's, else `bench --release`, else the image tag, else the first 12 hex digits of the image digest. |
| Floor cN (tok/s) | The floor cell's decode aggregate with its per-stream decode p50 in parentheses; a column no kept receipt measured is dropped. |
| TTFT (s) | TTFT p50 at one stream and at the highest kept floor concurrency, one value per line (`0.12<br>0.35`); only the concurrencies kept. |
| Prefill | The mean appended-prefill rate over the prefill steps on a cached prefix (`cached_tokens_p50 > 0`), else the mean cold prefill rate followed by ` cold`, else `—`. |
| KV pool | The served pool in tokens. |
| Receipt | The first 8 hex digits of the receipt file's sha256: the evidence link. |
| Description | The release's one-line Markdown description, else `—`. |

Rates and the KV pool print with three significant digits (`950`, `31.3k`, `123k`, `2.46M`). The five newest rows show; the rest follow in a collapsible `<details>` table with the same header, whose summary reads `Earlier releases (N)`, or `Earlier releases (N; workload changed: <components>)` when a workload boundary falls exactly between the last row shown and the first folded one. Any other boundary keeps its marker row.

The label and description come from `bench --release LABEL --description TEXT`, recorded in the receipt's `recipe.release` and `recipe.description`. The label takes letters, digits, `.`, `_`, `+` and `-` (as a variant); the description is one non-blank line of Markdown (links and code render) without `|`, since it is a table cell. The image tag is no label: one tag can serve several releases. For receipts measured before a release was named, or renamed after the decision, write a release note beside the receipt, `<stem>.release.json`:

```json
{"schema": "sonde-llm/release-note/v1", "release": "r3", "description": "Faster decode kernel ([Verdict][v3])"}
```

Either field may be left out; a field the note sets wins over the receipt's. A note is presentation, not evidence: it does not bind to the receipt's sha256, so editing it never changes what qualified. A note that cannot be read, has another schema, an unknown field or a value a receipt could not hold is listed as unreadable (by `history`, and in `render --readme`'s report), and its receipt keeps its own label.

### Earlier measurements, before qualification receipts

A measurement taken before receipts existed is a hand-written sidecar, `sonde-llm/legacy-summary/v1`, anywhere under the results directory:

```json
{"schema": "sonde-llm/legacy-summary/v1", "model": "org/model", "variant": "base", "measured_utc": "2026-01-01T10:00:00Z", "release": "r0", "description": "Copied from the old table", "source": "bench/old.md", "floor": [{"concurrency": 1, "decode_aggregate_tok_s": 80.0, "decode_tok_s_p50": 82.0, "ttft_s_p50": 0.4}], "prefill_tok_s": 9000.0, "kv_pool_tokens": 100000}
```

Only `schema`, `model`, `measured_utc` and `floor` are required; `variant` defaults to `base`. `history` prints the summaries in a second table (Model, Release, its floor concurrencies, TTFT, Prefill, KV pool, Description, Source and File), and `render --readme --history-dir` appends a collapsible `Earlier measurements, before qualification receipts (N)` table to the progression of the same model and variant, with the progression's columns and `—` for Receipt. An unknown field, another schema, a `measured_utc` that is not RFC 3339, or a release, description or source a table could not hold is listed as unreadable. A summary is presentation, not evidence: it is never a receipt, never a row of the progression, never satisfies `receipt=` on the numbers block, and is never read by `diff`.

### Build and workload in receipts

Two receipts of one crate version can come from different code, and two runs of one build can ask the server for different work (a new default floor, a longer prompt). Every receipt therefore records:

- **`tool_build`**: the exact build, as `sonde-llm --version` prints it: the short commit of the sonde-llm repository itself, with `-dirty` when the binary's sources had uncommitted changes, `SONDE_LLM_BUILD` when set at build time, else `unknown` (no git, or a copy inside another repository).
- **`workload`**: `{"sha256", "components"}`, the sha256 of the canonical JSON (keys sorted) of named components with the values in effect after the served window capped them: `mode`; `generator` (a hash of the prompt builders' output on fixed inputs long enough to draw every filler word, code identifier and operator, so a change to the synthetic text or a template changes it); `api`; `request` (the shared request settings: streaming, temperature, `cliff.request` and `bench.request` extras, without the per-request length; values hash as written, so `1` and `1.0` differ, as they do in the request); `length_field`; `prompts` (the categories, count and hash of the prompts kept after `bench.floor_categories`, grouped by category in file order within each, as every mode consumes them: reordering across categories keeps the hash); then per mode, for qualify `floor`, `floor_long`, `ceiling`, `prefill` (ramp depths or the cold length) and `vision`; for a sweep `prefix_tokens` and `sweep` (the whole `bench.sweep`); for a measure block `shapes`, `skip_steps`, `continuous_usage` and `class`. The per-run nonce that keeps prefixes uncached and the measured filler words per token are left out, so one profile run twice against one server gives one hash. A receipt whose hash does not match its components is refused.

`history` groups receipts into progressions (same mode, model and variant, in time order). Where two consecutive receipts of a progression record different workloads, the Workload column names the components that changed, and the README progression (`render --readme --history-dir`) gets a row between them saying the numbers above and below do not compare. Where two consecutive receipts record different builds, the newer Build cell reads `<build> (changed)` and the JSON index sets `build_changed: true`; it stays a marker — no boundary row, and the README progression has no Build column. A receipt written before workloads were recorded shows `unknown` and claims no boundary; a new build alone is none.

## Release-history charts

```sh
sonde-llm history bench/results --chart-out docs/img
sonde-llm history bench/results --chart-spec bench/history-chart.json --chart-out docs/img
```

The first command draws every qualification run in chronological order for one model and variant, including repeats. For a recipe's served history, pass a spec that selects the exact runs. Both layouts use the same data. Embed `docs/img/release-history.svg` in the README and link `release-history-wide.png` for sharing. Each mark has an exact-value tooltip. The SVG root records input hashes.

```json
{
  "title": "Serving history",
  "aggregate_concurrency": 8,
  "ttft_concurrency": 16,
  "releases": [
    {"label": "v1", "source": "initial/qualify.json", "floor_method": "Mixed prompts", "prefill_method": "Cold ramp"},
    {"label": "v2", "source": "update/qualify.json", "floor_method": "Writing and reasoning"}
  ]
}
```

Paths resolve under the results directory. Rows are oldest first. An optional `sha256` (`sha256:<hex>`) pins the source bytes. Explicit method names apply from that row onward. Changed fingerprints, named method changes and cold/append transitions break the corresponding lines. Old receipts with unknown methods are isolated points unless the author supplies the method. A legacy-summary row requires `"legacy": true`, a label and its hash. Legacy values are hollow points. Dashed lines connect adjacent values with an explicitly shared benchmark method. KV pool sizes share a unit across methods. A new measurement of the same release can have its own row.

Qualification decode is floor per-stream p50 at each recorded concurrency. A legacy summary can supply the measured stream mean as `decode_tok_s_mean`. Use one statistic per row and name it in `floor_method`. Aggregate is the measured floor aggregate. TTFT uses the recorded floor p50 and p99. Both small panels default to the highest floor concurrency in the selection. Prefill is the mean of cached-append rungs when present, otherwise the cold-rung mean. A missing measurement leaves a gap. Incomplete, short or preempted cells are excluded. A prefill point uses eligible rungs of the same cache method. KV capacity is reported in millions of GPU tokens. A selected run's optional `boot_log` supplies the exact pool from that boot when an older receipt omitted it.

A row's optional `kl` identifies a comparison file. Both `kl` and `boot_log` use `{"path": "…", "sha256": "sha256:…"}` on a pinned receipt. The boot log belongs in its run directory. The KL candidate must match its model and image digest. Select one reference, corpus and method throughout a chart. The mean is plotted in nats. To draw a workload score, pin both chart rows, list each row's measured arm names in `arms`, and add `"score": {"path": "scores/change.json", "sha256": "sha256:<hex>", "base": 1, "pairs": [["sha256:<base block>", "sha256:<candidate block>"]]}` to the candidate. The one-based base index names its baseline. Scores share one profile and use covered seconds saved per baseline request-hour. Whiskers represent paired-only bounds. Hollow scores lack a decided gain. Tooltips show the score decision, pair count, coverage and modeled share. Arm names in the spec document the recipe author’s mapping from paired measure blocks to qualification runs. The renderer checks the exact set of original block hashes and number of pairs against the declaration, in addition to the score-file pin. Reviewed public labels belong in the spec. Private profiles and comparisons can live in a separate private results directory.

A recipe with a separately modeled workload estimate can add a `projection` file reference (path and SHA-256) to the candidate row. It plots as a separate modeled workload score with sensitivity whiskers. Its schema is `sonde-llm/workload-projection/v1`. Set `baseline_sha256` and `candidate_sha256` to the adjacent pinned receipts, `profile` to the public workload label, and `saved_s_per_request_hour`, `sensitivity_low` and `sensitivity_high` to signed seconds per baseline request-hour. Document the estimation method with the recipe.

Rebuild the synthetic example with `python3 scripts/example-history.py --out /tmp/history-example`.
