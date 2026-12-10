# Session coverage: what a set of patches would save of a workload

`sonde-llm session coverage --strata S --coverage C --patches P --private-dir D` answers one question offline: given a workload's baseline decode seconds and the steps the engine actually ran, how much model-request time would a set of candidate patches save? Every decode second is attributed once, to a class, to `unchanged` or to an uncovered reason, and every saved second is labelled measured or modeled. It is a report, not a gate: like [`score`](comparing.md#workload-score-score), it never promotes.

All three inputs and the report are private. `D` must hold a `.sonde-private` marker, and nothing is written anywhere else. There is no shareable output in v1. Two runs on the same inputs write the same bytes, and the order of classes, patches, attributes or rows in the inputs does not change a byte of the figures: rows are summed sorted and classes in ID order.

## Inputs

Each file is JSON with a `schema` field. Unknown fields are refused (exit 2), and so is any problem below. Errors and the terminal name an input's entries by their position in its file, such as "class 2 of the patches file", never by ID; IDs appear only in the report.

### Strata: `sonde-llm/workload-strata/v1`

`session weights … --strata` writes it into its private directory as `workload-strata.json`, with `source: session_weights`. A private converter writes it with `source: external`. Strata from an external source never count as measured. `source` is self-declared, so `session_weights` is only as trustworthy as whoever wrote the file.

| Field | Meaning |
|---|---|
| `source` | `session_weights` or `external`. |
| `workload_sha256` | The workload the strata come from. For `session weights`, it is the corpus bytes' sha256, as `session split` records it. A converter names the sha256 of the source it read. |
| `map_sha256`, `baseline.image_digest` | The bins and the baseline build. The coverage file must name the same two, and the patches file the same image. |
| `busy_rule` | `sum_of_pool_unions/v1` (busy server-time, as in `session weights`) or `single_union/v1` (one union of every interval). |
| `denominators` | `request_s`, `decode_s`, `busy_s` and `clock_span_s`. Each is finite. `request_s`, `busy_s` and `clock_span_s` are above 0, and `decode_s` is at most `request_s`. |
| `strata.<key>` | `measured_s` and `modeled_s`, the stratum's baseline decode seconds by how they were found, and optional `assumptions`. |
| `uncovered.<reason>` | Turns the source left out of every stratum: `turns`, `timed_turns` (those whose seconds are known) and their `decode_s`. |

The strata and the uncovered turns' `decode_s` must sum to `decode_s` to 1e-9 relative, or the file is refused. Turns left uncovered stay in every denominator: their known seconds are in `request_s`, `decode_s`, `busy_s` and `clock_span_s`, and turns without known seconds are counted as `turns_without_seconds`. While any uncovered turn exists, the result is never `measured`.

From `session weights`:
- A stratum is `d<lo>-<hi>/c<level>`, pooled over generation classes and kinds. Per-kind breakdown: not in v1.
- `measured_s` and `modeled_s` are the decode seconds of its `measured/` and `modeled_seconds/` cells.
- The uncovered rows keep `session weights`' reasons.
- `request_s` adds every known prefill second to `decode_s`.
- `busy_s` and `clock_span_s` cover every turn whose seconds are known, placed by `causal_shift/v1`. An uncovered measured turn keeps its recorded duration at its shifted start, so this busy time can exceed the one behind the weights.

### Engine coverage: `sonde-llm/engine-coverage/v1`

The adapter's file: the steps the engine ran, per stratum.

| Field | Meaning |
|---|---|
| `map_sha256`, `baseline.image_digest` | Must equal the strata's. |
| `min_samples` | Required, at least 1. A sample is used for a stratum when its selected rows hold at least this many observed engine steps, Σ request-steps ÷ b (`>=`). Under a proxy that is the raw engine-step count at its b. For a non-proxy stratum it is an engine-step equivalent: a step whose requests fall in several strata counts a fraction in each. |
| `attrs` | The step attributes every row carries, such as `b`, `k` and `rows`. `b` is required, and at least 1 on every row and step time. The adapter computes derived ones, such as rows = b×(K+1); sonde never does. |
| `samples.<id>` | `provenance` (`counter` or `log`), `observed_on` (the strata's `workload_sha256`, or null when sampled off the workload), `rows: [{attrs, steps}]` and optional `assumptions`. |
| `strata.<key>` | `b` (present exactly when the stratum is a proxy, at least 1), `samples` (an ordered preference list) and `step_ms: [{attrs, ms, basis}]`. |

- **`steps` are request-steps.** A step at batch b counts b, once for each request in it. Weighting by request-steps makes a row's share of a stratum's request-seconds right when b varies inside a stratum. Under a proxy every selected row has the same b, so b cancels.
- **Selection.** A proxy stratum selects a sample's rows at its `b`; any other stratum selects all of them. Rows of 0 steps are dropped. The stratum takes the first listed sample whose selected rows hold at least `min_samples` observed engine steps (request-steps ÷ b). A sample's total does not count: only its selected rows do. Zero selected rows is sparse.
- **Listing a sample first claims it.** For a stratum that is not a proxy, the first listed sample declares that its rows are that stratum's own request-steps. That is the adapter's word, like `observed_on`. sonde can only catch two strata that both list one sample first (`mix_pooled`). A sample that holds other strata's steps is listed first by every stratum it pools, or by none.
- **Step times** match a row on every declared attribute exactly. A repeated entry is refused.
- **Binding.** A sample observed on another workload, a stratum key the strata file does not hold, or another map or image is refused.
- A `basis` is `{"measured": "sha256:<receipt>"}` or `{"modeled": "<name>"}`. The receipt is declared, not read.

### Patches: `sonde-llm/coverage-patches/v1`

| Field | Meaning |
|---|---|
| `baseline.image_digest` | Must equal the strata's: a saving measured against another baseline is refused. |
| `patches` | 1 to 8 unique patch IDs, none holding `+`, which joins a subset's IDs into its key. |
| `attr` | The one step attribute the classes partition, one of the coverage `attrs`. |
| `unchanged` | The values of `attr` that no patch changes. |
| `classes` | `[{id, requires, values, savings}]`. `requires` is a non-empty set of the patches a step needs before it changes. `savings: [{stratum, value, ms, basis}]` holds one saving per stratum and value of the class, finite, of either sign. A saving above the step time of a row it applies to is refused, naming its position. |

**A disjoint partition, checked at load.** Each value of `attr` belongs to at most one list. A value in two lists (two classes, or a class and `unchanged`) is refused, naming both. A row whose value is in no list is uncovered (`unclassified`), never a silent zero. A step that needs two patches is an ordinary class with `requires: [A, B]`. Applying a subset S saves exactly the classes whose `requires` S holds, so "A alone", "B alone", "both" and "B's extra over A" (both minus A alone) come from one attribution, and no step is counted twice. A step that two subsets change by different amounts cannot be expressed in v1.

## The sum

For a stratum with `S` seconds, selected rows `r` of `n_r` request-steps and step time `t_r`:
- the row holds `S · n_r · t_r / Σ n·t` seconds, which go to its class, to `unchanged` or to `unclassified`;
- a class row saves `S · n_r · saving_ms / Σ n·t`;
- a class row without a saving for its stratum and value is uncovered `no_saving`, that row alone.

A stratum is wholly uncovered with one reason:
- `no_coverage`: the coverage file has no entry for it;
- `no_sample`: its entry lists none;
- `sparse_sample`: no listed sample reaches `min_samples`;
- `no_step_time`: a selected row has no step time. Re-normalizing over the timed rows would inflate the others.

The strata file's uncovered turns with known seconds are `outside_strata`. Those without are `outside_strata_without_seconds`: `null` seconds and their `turns`, never 0 s. Every percentage is a share of known seconds. An uncovered second has no saving figure.

**Measured** needs every one of these:
- strata from `session weights`, from the stratum's `measured_s`;
- a stratum that is not a proxy;
- the first listed sample, observed on this workload, with no assumption, and listed first by no other stratum;
- measured step times;
- a measured saving.

Anything else is modeled. The covered decode seconds and the saved seconds under each label are listed:
- `external_strata`;
- `batch_from_client_overlap` (a proxy);
- `mix_sampled_off_workload`;
- `mix_borrowed` (not the first listed sample);
- `mix_pooled` (a non-proxy stratum's sample that another stratum also lists first, so the mix is not the stratum's own);
- `step_time_modeled`;
- `saving_modeled`;
- `stratum_seconds_modeled` (the stratum's `modeled_s` share);
- the declared assumptions `stratum_split_by_marginal`, `mixed_steps_as_decode` and `decode_time_as_steps`.

A zero saving is covered, and its class is listed under `no_gain`. A negative saving is summed with its sign, and its class is listed under `regressions`.

## `coverage-report.json` (`sonde-llm/coverage-report/v1`)

| Field | Meaning |
|---|---|
| `denominators` | First, as on the terminal: `request_h`, `decode_h`, `busy_h`, `clock_span_h`, the same in seconds, `busy_rule` and `turns_without_seconds`. |
| `status` | `measured`, `modeled` or `partial`. |
| `source`, `inputs` | The strata's source; each input's sha256, the workload's and the image digest. |
| `partition` | Decode seconds per class, `unchanged` and `uncovered.<reason>`, each as `seconds`, `pct_of_decode_s` and `pct_of_request_s` (`null` with `turns` for `outside_strata_without_seconds`). `outside_decode` is `request_s − decode_s`. |
| `savings` | Per class, per patch subset (sorted IDs joined by `+`) and `total`, each split into `measured`, `modeled` and `total`. Each of those gives `saved_s`, `pct_of_request_s`, `s_per_3600_request_s`, `s_per_busy_hour` and `s_per_clock_hour`. |
| `labels` | Per label: `decode_s` and `saved_s`. |
| `no_gain`, `regressions`, `uncovered_turns` | As above. |
| `strata` | Per stratum: `decode_s`, its uncovered reason or its `sample`, and its labels. |

**Units.** `s_per_3600_request_s` is per 3600 request-seconds. `s_per_busy_hour` is per busy server-hour under `busy_rule`, which is the unit of `score`'s `saved_s_per_request_hour`. At concurrency c, one busy hour holds c × 3600 request-seconds, so the two differ.

## Status and exit codes

- 0: `measured`. Nothing is uncovered, modeled or labelled, and the strata came from `session weights`.
- 1: `modeled` (nothing uncovered, but something modeled or labelled) or `partial` (some second or turn uncovered); the report is written. Exit 1 also covers the case where the partition misses `decode_s` by more than 1e-9 relative, which is an attribution fault, and an earlier report that cannot be removed: then nothing is written.
- 2: an invalid input (including a `b` below 1 or a saving above its step time), a value in two lists, inputs bound to another workload, map or image, or a private directory without its marker.

An earlier `coverage-report.json` is removed first, and a new one is written only when the run completes, so no report outlives a refused or failed run.

## What a converter supplies, and what sonde does

The converter, outside sonde:
- splits load bins into strata, labelling the split (`stratum_split_by_marginal`);
- pools each depth's counters into one sample, and lists each stratum's samples in preference order (an engine sample that two strata list first is `mix_pooled`);
- sets `min_samples` to the reference model's raw engine-step threshold, and writes `steps = b · n` for a row of n engine steps at batch b in a pooled or proxy sample (a stratum's own sample holds only its own requests' request-steps);
- writes a step time for every attribute combination of every candidate sample's selected rows, and a saving for every class value per stratum, already interpolated or scaled and tagged measured or modeled. A missing step time uncovers its stratum, and a missing saving uncovers its row;
- runs once per input set for low and high cases. sonde has no ranges.

sonde does the rest:
- binding and selection;
- the borrow label;
- time shares, the partition and the sums;
- denominators and labels.
