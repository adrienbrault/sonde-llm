# Session weights: a workload profile from a session corpus

`sonde-llm session weights CORPUS --blend personal=0.7,trial=0.3 --baseline-serving KEY --baseline-receipt R… --map MAP.json --private-dir D --out DIR` turns a [session corpus](session-corpus.md) into the weights `score` reads: baseline model-request seconds per busy server-hour, per cell. It reads the corpus through the same validator as `session check`, runs offline and opens no socket. Two runs on the same inputs write the same bytes, and so do two orders of the corpus's lines.

It writes two files, both or neither, and a third with `--strata`:
- `DIR/session-weights.json` (`sonde-llm/session-weights/v1`), floored and shareable: the measured, `modeled_seconds` and uncovered rows behind the weights. It is scanned, then written first.
- `D/workload.json`, the unchanged `sonde-llm/workload/v1` that `score --workload` reads. It is private and unfloored, so `D` must hold a `.sonde-private` marker.
- With `--strata`, `D/workload-strata.json` (`sonde-llm/workload-strata/v1`), private: decode seconds per stratum, the uncovered turns and the denominators that [`session coverage`](session-coverage.md#strata-sonde-llmworkload-stratav1) reads, bound to the corpus bytes' sha256.

All or none holds across runs too. An earlier `workload.json` and `workload-strata.json` are removed before anything is written; if one cannot be, nothing changes. A write that fails removes what the run wrote, so no private file is left without the `session-weights.json` of its own run.

## The map

`sonde-llm/session-weights-map/v1` is a private JSON file. Unknown fields are refused. Its sha256 goes into `session-weights.json`; `workload.json` has no field for it.

| Field | Meaning |
|---|---|
| `schema` | `sonde-llm/session-weights-map/v1`. |
| `name`, `objective`, `min_coverage`, `margin_s_per_request_hour` | Copied into `workload.json`, which requires the first three (`margin_s_per_request_hour` is required for `rebase`). |
| `baseline` | `{"serving_key", "model", "image_digest"}`. `--baseline-serving` must equal `serving_key`, which cannot be `unknown`. Every `--baseline-receipt` must carry `model` and `image_digest` (`sha256:…`). |
| `depth_edges` | Token edges, strictly increasing: depth bucket i holds prompts of `[edges[i], edges[i+1])` tokens. |
| `concurrency_edges`, `concurrency_levels` | Edges strictly increasing, one level per bucket: bucket i is `[edges[i], edges[i+1])`, labelled `levels[i]`, which must lie inside it. |
| `class_content` | Optional: the content (`prose` or `code`) a generation class picks when two shapes match its cell. By default `code` picks `code` and the other classes pick `prose`. |

```json
{
  "schema": "sonde-llm/session-weights-map/v1",
  "name": "agent sessions",
  "objective": "improvement",
  "min_coverage": 0.8,
  "baseline": {"serving_key": "eng-a", "model": "mock-model", "image_digest": "sha256:<64 hex>"},
  "depth_edges": [0, 4096, 32768, 131072],
  "concurrency_edges": [1, 1.5, 3, 6],
  "concurrency_levels": [1, 2, 4]
}
```

## Cells

- **Prefill cells** are `prefill/<cold|append>/d<lo>-<hi>/c<level>`. A turn is an append when its history extends an earlier turn of its session (`History::Extends`) and its cache read covers at least 0.9 of that turn's prompt, the full-read rule of `check --replay`. Its fresh tokens are then `input_tokens − cached_input_tokens`. Every other turn is cold, and all its prompt tokens are fresh. The rule is a cliff: a 95 % read prices the 5 % unread, an 80 % read prices the whole prompt. Retried and unrelated turns count every prompt token as fresh, whatever they read from cache.
- **Decode cells** are `decode/<class>/d<lo>-<hi>/c<level>`, one per generation class with tokens: `thinking`, `prose`, `code` and `tool`.
- **Depth** is the turn's `input_tokens`.
- **Concurrency** is the time-weighted overlap of the turn's shifted interval with the covered intervals of its **pool**, the turn included. A pool is one kind and one serving key, and an `unknown` key is its session's alone. That is deliberately stricter than one pool per lineage group: an `unknown` key says nothing about which server a sub-agent or a helper used, so no two `unknown` sessions are assumed to share one.
- A depth or a concurrency outside every bucket is uncovered, never rounded to a neighbour.

## Seconds per turn

- **Measured**: the turn's `serving_key` equals `--baseline-serving` and its three times exist. Its prefill seconds are `ttft_s − submit_s`. Its decode seconds, `end_s − ttft_s`, split by class tokens over `output_tokens`. Output tokens outside the four classes make the turn uncovered (`unclassified_output`), and so does decode time without a class split (`no_class_tokens`).
- **`modeled_seconds`**: any other turn with a submit time and token counts.
  - Its prefill seconds are its fresh tokens divided by `prefill_tok_s` of the ramp rung with the smallest depth at or above the turn's depth. There is no interpolation.
  - Its decode seconds are each class's tokens divided by the mapped shape's `ShapeSummary.decode_tok_s`. That rate needs a summary, no `unmeasured` and no `void`, and a finite value above 0.
  - A turn short of any one rate is uncovered as a whole, because its interval cannot be modeled.
  - A row counts, in turns, the assumptions its rungs made, read from each rung's evidence (`cached_tokens_p50` above 0 marks an append rung; the ramp measures a rung cold on a cache miss or on a server that reports no cached tokens):
    - `append_rate_for_cold`: a cold cell priced on an append rung;
    - `cold_rate_for_append`: an append cell priced on a cold rung;
    - `c1_rate_at_cN`: a cell above c1, priced on a one-stream rung.
- **Uncovered**: reported as turns with a reason, never as 0 s. The reasons are `no_submit_time`, `no_counts`, `depth_outside_buckets`, `concurrency_outside_buckets`, `unclassified_output`, `depth_above_ramp`, `no_shape`, `no_baseline_rate` and `no_class_tokens`.

**A turn is covered or uncovered as a whole.** A turn with any part short of a cell or a rate is uncovered, measured or modeled. It is in no pool and no busy time: it holds its place in its session's chain with its recorded duration, and nothing else. A measured turn's seconds are known, so its uncovered rows report them, outside the weights. Busy time is therefore exactly the covered turns' time, and every second in it is in a weight.

**Build binding.** A receipt whose model or image digest differs from the map's baseline, or that records no digest, is refused (exit 2). A `measure` block is read from its comparability key, and any other receipt from its recipe. So measured seconds of one build never sum with modeled seconds of another. Decode shapes come from `measure` blocks, and the prefill ramp from bench receipts. A shape ID in two receipts, or two rungs at one depth, is refused. Each modeled row names its rate sources as `receipt_<n>/shape_<m>` or `receipt_<n>/rung_<depth>`. `receipt_<n>` is the n-th `--baseline-receipt`, whose sha256 the file lists. `shape_<m>` is the m-th shape in ID order.

## Intervals: `causal_shift/v1`

Agent sessions are closed loops: a turn is sent after the turns it waits on end, plus a tool or user wait. Turns are placed in recorded submit order (ties by end, session and turn index, never by file order).
- A turn's **ordered predecessors** are:
  - every turn of its session, and of its sub-agent sessions (a `parent` link to it), whose recorded end is at or before the turn's recorded submit. A parent turn therefore waits for every sub-agent that ended before it, not only the one that ended last in the recording.
  - the turn it extends or retries, even when the recording shows no end before this submit, in three cases. Its recorded end is unknown (the gap counts as 0). Its recorded end is at most 0.05 s after this submit, which is clock jitter (`ORDER_JITTER_S`). Or this turn's messages carry its reply: it extends that turn, and the next message after that turn's messages is an assistant message. Otherwise the recording shows the two in flight together, as with a retry or a parallel sample (identical messages) or an extension sent before the reply, and they stay parallel.
- A turn with no predecessor there takes them from its origin session (any link kind), up the lineage chain. A resumed, forked or compacted session thus starts with its origin's accumulated shift.
- `start` is the latest of: its submit; each predecessor's submit plus that predecessor's shift; each predecessor's shifted end plus the recorded gap. Then `end = start + seconds`. The shift, `start − submit`, never goes negative. A slower baseline delays everything that waited on the turn; a faster one only shortens intervals and widens idle gaps.
- Turns with no such ordering were parallel in the recording and stay parallel. Some turns stay open-loop for want of evidence: a rewritten or unrelated turn after a turn with no recorded end, and a parent's turn after a sub-agent turn with no recorded end.

Example: one session recorded off the baseline at [0,5] and [6,11], each turn modeled at 20 s. The intervals are [0,20] and [21,41], with `B = 40` and `S = 40`. That is 3600 request-seconds per busy server-hour, all at c1.

## Levels: `monotone_ascent_restart/v1`

Modeled decode rates depend on a turn's level, and the level depends on the intervals those rates give. A plain iteration of "each turn takes the level its interval gives" often cycles, so levels ascend instead:
- Levels start at the first bucket. Each round models every turn at its level, places the intervals and computes each turn's overlap bucket. Every level then rises to that bucket if it is higher, and never falls. Outside every bucket is the top: a turn that reaches it is uncovered, and leaves its pool.
- The ascent ends when no level rises. Each round but the last raises at least one level, so it ends within turns × levels raising rounds plus the final one, whatever the corpus or the order of its lines.

An ascent can stick a turn above the level its final interval gives. Three ways:
- **Its own share.** A slower stream lengthens the turn and lowers its share of the overlap. A turn whose level at c1 gives c2 and at c2 gives c1 has no self-consistent level; it stays at c2.
- **A shift.** A slower stream elsewhere shifts a turn away from the turn it overlapped. Both keep the level of their early overlap, and weight that belongs at c1 is counted at c2.
- **The top.** Turns that overflow the top bucket early stay uncovered, even after the turn that pushed them over moves away. Their weight is dropped from the profile, and they show as `concurrency_outside_buckets`.

So when the ascent leaves any covered turn above its interval's level, or a turn uncovered at the top whose interval now fits a bucket, it runs once more, starting from the levels the final intervals give. The second result is kept only if it leaves no turn so; otherwise the first stands. The restart recovers the shift and top cases when a consistent answer exists near them, and cannot help the own-share case. The levels are then never below the turns' overlap, and can be above it.

`held_above_overlap` reports what is left: the covered turns whose final level is above the one their final interval gives, their seconds, and their share of the weight. Turns stuck uncovered at the top are in the `concurrency_outside_buckets` rows. A map whose top edge sits low leaves real concurrency out of the pools; widen the map when those rows are large.

## Busy time: `sum_of_pool_unions/v1`

A kind's busy time `B_k` is the sum, over the kind's pools, of each pool's union of covered intervals. That is the grouping concurrency uses, so the unit is the busy server-hour. Two overlapping sessions on two serving keys, or on `unknown` keys, count as two servers each at c1, not as one server at c1 that is busy twice over.

## The blend

`W_k[cell] = S_k[cell] × 3600 / B_k`, then `W[cell] = Σ b_k × W_k[cell]`.
- With `--blend kind=share,…` the shares are finite, above 0 and sum to 1.
- With `--blend pooled`, `b_k = B_k / Σ B`, which gives the pooled seconds over the summed busy time.
- A blend kind with `B_k = 0`, or a corpus kind missing from `--blend`, is an input error (exit 2).

At concurrency c, one busy server-hour holds c × 3600 request-seconds. The weights therefore sum to 3600 times the blended mean concurrency.

## Shape match

A decode cell maps to a baseline `measure` shape when the concurrency is equal and the cell's depth bucket holds the shape's `context_tokens`.
- When two shapes match, the class picks content, as `class_content` says.
- If that leaves none or several, the command refuses and names the shape IDs (exit 2). The check covers every bucket and level, whether or not a turn lands there.
- A cell never maps to two shapes. Classes that land on one shape fold into it by summing, and `folds` lists them.
- A decode cell with no shape keeps its cell ID in `workload.json`, and so does every prefill cell. `score` reports both as not measured in these blocks.

## `session-weights.json`

This file is shareable. It is written only after the same scan as the summary, which covers its strings, keys and lines. It holds no session or turn ID, no text and no free string, and serving keys appear only as numbered labels. Its partitions are floored as the summary's are: a cell under 5 turns or 3 lineage groups folds into `other`, and named cells follow until `other` passes too.

It holds **no token sum**. The `session check` summary of the same corpus writes token sums per kind. Any token sum here, such as the tokens of an uncovered row or of all uncovered turns, could be subtracted from those to recover turns under the floor.

**Every seconds figure rests on the floor.** A figure is written only when the turns that contribute seconds to it pass the floor, not merely the turns of its row. Otherwise it is null, and `withheld` names the field and a reason: `under_floor` (too few turns or lineage groups behind it), `no_measured_turns` (an uncovered row of modeled turns, whose seconds are unknown) or `folded_kinds`. Figures that one could difference against each other are floored together:
- **Kinds are floored on their covered turns**, the turns behind their busy time. A kind with too few folds into `other`. The total busy time, which a pooled row's weight over its seconds gives, less the written kinds is then `other`'s, which passes the floor.
- **Cells are written per kind.** Under `--blend` shares each kind weighs a second at its own `3600 × share / busy_s`, so a row that mixed kinds would split its seconds by kind through its weight. A kind's measured and `modeled_seconds` cells are floored as one partition, so whatever its busy time holds beyond its named cells is in its `other` row, which passes the floor. The kinds folded into `other` write no cells.
- **`prefill_share`** is withheld unless the turns whose prefill is not in a written named row (it is in an `other` row or a folded kind) pass the floor: the share less the written prefill rows is their prefill.
- An uncovered row's `seconds` needs its measured turns to pass the floor; `total_shift_s` its shifted turns; `held_above_overlap`'s seconds and share its held turns.

| Field | Meaning |
|---|---|
| `corpus_tier` | `raw` or `synthetic`. |
| `interval_rule`, `level_rule`, `busy_rule` | `causal_shift/v1`, `monotone_ascent_restart/v1`, `sum_of_pool_unions/v1`. |
| `map_sha256` | The map bytes' sha256. |
| `baseline` | `serving`: `serving_<n>` in the summary's numbering, or null when no turn ran on it; `receipts`: each receipt's sha256, in argument order. |
| `floor`, `turns` | As in the summary. |
| `blend` | `shares` or `pooled`. |
| `held_above_overlap` | `turns`, `seconds` and `weight_share` of the covered turns held above their interval's level. |
| `kinds` | Per kind, floored on covered turns: `turns`, `lineage_groups`, `covered_turns`, `share`, `busy_s`, `shifted_turns`, `total_shift_s`, and `cells`. |
| `kinds.<kind>.cells` | Per `measured/<cell>` or `modeled_seconds/<cell>`, floored within the kind: `turns`, `lineage_groups`, `seconds`, `weight` (its share of `W`), `shape`, `rate_sources`, and `assumptions` (turns per assumption). Null for `other`. |
| `uncovered` | Per `<reason>/<cell>` (or `<reason>/<family>` when the cell is unknown), floored: `turns`, `lineage_groups`, and `seconds`, the measured turns' recorded seconds, outside the weights. |
| `folds` | `shape_<m>`: the written cells that fold into it. |
| `coverage` | `prefill_share`, the prefill cells' share of the weight, `min_coverage`, and the note below. |

**Coverage note.** Cold and append prefill cells never map to a `measure` shape, because measure always prefills and warms. They keep their cell ID, and `score` reports them as not measured in these blocks. Coverage therefore stays below 1 by the prefill share until a paired cold or append runner exists. When that share exceeds `1 − min_coverage`, `score` answers "not covered". The note and the share are printed and stored.

## Exit codes

- 0: every file was written.
- 1: `session-weights.json` matched a hygiene rule (nothing written), an earlier `workload.json` or `workload-strata.json` could not be removed (nothing written), or a write failed (no file is left).
- 2: an invalid input: the corpus, deny file, map, a receipt or the blend. Also exit 2: a receipt of another build, an ambiguous shape, a blend kind without busy time, a corpus kind missing from `--blend`, a derived workload `score` would refuse, or a private directory without its marker.

Errors name a field, a line or an argument position, never a corpus value or an input path. The one exception: the ambiguity and duplicate-shape errors name the receipts' shape IDs, which are the lab's, not the corpus's.
