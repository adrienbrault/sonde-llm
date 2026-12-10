# Offline experiment planner (phase 1 design)

Status: rev 5, 2026-12-10. Rev 2 passed its review (GO) with seven P2 items; each is settled here and tagged "(rev 3:
P2-n)". The implementation's gating reviews are settled in place, tagged "(rev 4)" and "(rev 5)". The importer/replay
and the resumable runner are later, separately reviewed slices. The planner adds selection and readiness checks only: no
second verdict, score or statistical family.

## Interface

```sh
sonde-llm plan --profile P.yaml --workload W.json --base A --candidate B \
  --objective improvement|rebase [--margin-s-per-request-hour M] \
  --boot-layout same-boot|one-boot-per-arm --budget-minutes N --seed S \
  --cell SHAPE=PROMPTS,CACHE,STATISTIC... [--fixed-class identical|kernel] [--base-image-digest D] \
  [--boot-audit ARM=FILE]... [--cost boot.ARM|switch|restore=SECONDS]... [--evidence DIR|FILE]... \
  [--assume SHAPE=LOG_RATIO]... [--keep SHAPE]... [--created-utc T] --out DIR
```

It writes `DIR/plan.json` (`sonde-llm/experiment-plan/v1`) and `DIR/plan.md`, opens no socket, and is deterministic from
its inputs (`created_utc` defaults to now; tests pass it). Exit 0 `decidable`, 1 `descriptive` or `blocked`, 2 invalid
input. `--objective`/margin must equal the workload profile's (score reads the profile). `--evidence` reads `measure`
block receipts and declared legacy pairs, read-only; other receipts and `sonde-llm/legacy-summary/v1` are listed as
legacy and not read; any other schema or version is refused without echoing it (rev 5); a directory without a `.json`
file is refused (rev 4). `--boot-audit` takes an audit JSON or a raw log that reaches its ready line, else it is refused
(rev 4); only `ready_s` is copied, and an arm given both an audit and `--cost boot.ARM` is refused. `--keep` is not
`verdict --guard`; plan.json records a kept cell as `guard: true`. Output carries labels, shape ids, hashes and numbers
only: no path, model, boot id, run id or free text from an input.

## Reuse

`verdict::verdict` once over this run's own measure blocks, those with no `evidence_mismatch` key and no legacy gap, so
another run's block never relaxes what they show (rev 5); the rest only price and describe the run (refused:
`verdict::design_of`, the same checks up to the boot design, tells a missing floor from incomparable blocks);
`score::score` once when verdict reads them, else the workload weights only; `stats::rule::{pair_order,
floor_upper_bound, speed_log_ratio}` and `stats::mean`. Legacy bytes are never rewritten; a missing field is `unknown`.

## Cell table

`--cell` names three independent axes. The first matching row wins, top to bottom; anything else is row 10,
`unsupported`, the fail-closed default with its own reason (rev 3: P2-2; rev 4). A cell is never run as another row;
`next` may offer the nearest decidable row for the operator to restate.

| # | prompts | cache | statistic | state | runner, or reason |
|---|---|---|---|---|---|
| 1 | frozen | any | any | unsupported | no command replays recorded histories |
| 2 | any | cold | any | unsupported | measure prefills and warms every set; bench's cold prefill is single-arm |
| 3 | any | append | any | unsupported | no paired runner appends; bench's prefill ramp is single-arm |
| 4 | fixed | warm | `step_ms_ex_stalls` | decidable | `measure --class F` (F from `--fixed-class`; kernel adds `verdict --kl-report`) |
| 5 | fresh | warm | `decode_tok_s` | decidable | `measure --class numerics` |
| 6 | fixed | warm | `decode_tok_s` | descriptive | `measure --class F`: verdict decides on step time (decode only after a frames flag, or as a refuse-only look) |
| 7 | fixed, fresh | warm | `ttft_s_p50` | descriptive | measure records it on warmed prompts; no `Statistic` variant |
| 8 | fresh | warm | `step_ms_ex_stalls` | unsupported | numerics always decides on decode |
| 9 | fixed, fresh | warm | `prefill_tok_s` | unsupported | measure records no prefill rate |

Fault `unsupported_combination` means no runner; `not_decidable` means it runs but verdict has no deciding statistic for
it (rev 3: P2-1). `--fixed-class` is required when a cell has fixed prompts. One plan is one run of one class: cells
whose rows imply two classes are refused (deviation from rev 2's "two runs, each priced"; plan each class).

## Statistic, floors and bindings

- **Which statistic (rev 3: P2-3).** When verdict reads evidence of the run's class, a shape's deciding statistic is
  `ShapeVerdict.statistic`, else the class's; evidence of another class names none (rev 4). A cell asking another is
  `not_decidable` with verdict's own `statistic_reason`. A step-time `decidable` is printed conditional on no frames
  flag, for the selected cells and, across boots, every other measured shape decided on step time (rev 4); across boots,
  a shape outside the selection bound to decode rate because same-class evidence was flagged is printed conditional on
  its frames staying flagged (rev 5). Under a guard rule or class kernel across boots, verdict's refuse-only decode look
  reads the step-time floor: an unbound limit.
- **Which floor (rev 3: P2-7).** The prospective run is judged on `--profile`'s `bench.verdict` (its blocks will copy
  it); evidence on its own copied rule. A difference between them in `verdict_sha256`, class, seed, shapes or request
  hash is fault `evidence_mismatch`: those blocks cannot join this run's directory. Adding a binding changes
  `verdict_sha256`.
- **Binding (rev 3: P2-4).** Optional `BootFloor.calibration`, omitted when absent so every existing hash stays: match
  keys `statistic`, `class`, `shape_sha256` (this shape's definition with `skip_steps` and `continuous_usage`, so a
  subset profile keeps its floor), `model`, `image_digest`; recorded provenance, printed when it differs and never
  matched: `tool_build` (a rebuild is named, not invalidating), `seed`, `blocks` (per calibration boot) and
  `blocks_sha256` (sha256 of the sorted calibrating files' sha256s). One-boot-per-arm needs, for every measured shape, a
  bound floor whose keys equal the required binding: for a selected cell, the statistic and class of the row it decides
  on or is restated to; for any other shape, what verdict decides it on in this run and the run's class (rev 4); and the
  base build (`--base-image-digest`, else the base evidence; `model` from the base evidence, else the profile). No entry
  is `floor_missing`, a shape-only entry `floor_binding_missing`, any differing or unknown key `floor_binding_mismatch`
  (key names only). Verdict does not read the binding yet; the plan says so.
- **What `decidable` means (rev 3: P2-7).** Verdict can decide every selected shape. Beside it the plan prints the best
  score decision: `decided` needs one boot, every weighted shape measured (measure runs every profile shape) and no
  modeled decode, which only `bench.continuous_usage` with a server sending usage on every frame produces. The plan
  prints `decided` as reachable when all three hold, else `covered` with the reasons (rev 4).

## Selection, blocks and coverage

Up to three cells, cheapest measured cost first; an unknown cost is ranked after every known one; ties go to the larger
weighted effect `weight × (1 − e^−a)` (`--assume`), then the shape id. Effect 0, or no workload weight, cannot move the
objective; with no cell left the plan is `nothing_selected` (rev 4). Every `--keep` cell is kept whatever its weight.
Blocks are indexes `0..pairs_low`, arm order `pair_order(seed, index)`, and one row per (block, arm, profile shape)
naming `<arm>-b<N>.json` and the profile's `passes` (measure has no shape filter; a subset needs its own profile).
Pairs: `min_pairs`, or the largest `pairs_to_decide` of the selected shapes when verdict reads the evidence; high end
`max_pairs`. Coverage is exact workload weight over the selected shapes, uncovered ids named (`coverage_partial`).

## Cost model

| component | per | source |
|---|---|---|
| `measurement.ARM` | block | same-class evidence with an equal shape definition: per shape, last pass end of the previous shape (or `Block.started_unix_s`) to its own last pass end, the last shape closed at `Block.ended_unix_s` (rev 3: P2-5); a shape without a pass is unknown; mean over the arm's blocks; `retried` shapes counted |
| `boot.ARM` | run | `--boot-audit` `ready_s` (lower bound: it starts at the first log line), else `--cost` (declared); one per arm, or one (`boot.BASE`) on the same boot |
| `switch` | arm change | same boot only, count from the `pair_order` schedule; `--cost switch=` |
| `restore` | run | `--cost restore=` |

A missing source is `unknown`, never 0. Totals at the low and high pair counts print as `>= KNOWN s, unknown: [names]`
whenever a component is unknown, also when every one is (`>= 0.0 s, unknown: [...]`); `>= KNOWN s` when a counted part
is a lower bound; else `KNOWN s`. `fits_budget` is read at the low count: `no` when the known part exceeds the budget
(fault `over_budget`), `unknown` with any unknown or lower-bound part, else `yes`. Calibration is not in the run
total (rev 3: P2-6): `estimate.calibration` prices it apart (`next` cites it), as at least 2 boots of the base build,
each one boot plus the base arm's first-look layout (blocks `0..min_pairs`), with the bound factor `floor_upper_bound(1,
k)` for 2–5 boots.

## Faults, decision and next

Blocking (`blocked`): `sampler_drift`, `history_drift`, `evidence_incomparable` for this run's own blocks of both arms
(informational for one arm only, rev 4; other blocks never reach verdict, rev 5), `over_budget`, `nothing_selected`.
Design, per shape (`descriptive`): `unsupported_combination`, `not_decidable`, `floor_missing`, `floor_binding_missing`,
`floor_binding_mismatch`. Informational: `cost_unknown`, `coverage_partial`, `legacy_evidence`, `evidence_mismatch`,
`ttft_warm` (measure's TTFT is on prefilled, warmed prompts: its first timed pass is warm, never cold). Each cell takes
the worst of its own faults, the global ones, and two kinds that name another shape, because measure has no shape filter
and verdict reads every measured shape: any blocking fault (rev 4) and the floor faults of shapes no selected cell
names. The plan takes the worst selected cell, so `next` and readiness agree. `next` is one action, first match (rev 3):
drift → `confirm_pinned`; blocking incomparable → `remeasure`; over budget → `stop`; nothing selected → `select_cell`;
an unsupported or not-decidable cell → `restate_cell` (decode → `fresh,warm,decode_tok_s`, step →
`fixed,warm,step_ms_ex_stalls`, else drop it); a floor fault → `same_boot_switch` when `--cost switch=` is given, else
`calibrate_floor`; an unknown cost → `supply_cost` (audit or declare boot, switch and restore; measure one block per arm
for measurement); else `run`.

A legacy pair (`sonde-llm/legacy-pair/v1`, hand-written for a non-`measure` driver) declares `base`, `candidate`,
`design`, `history` (`frozen` or `own`), per-arm `sampler`, and per shape `requests`, `prompts_equal`, per-arm
`generated_tokens` and optional p50 decode and TTFT. Shape ids must be the profile's and sampler keys request parameters
(`temperature`, `top_p`, `top_k`, `min_p`, `typical_p`, `seed`, `max_tokens`, `max_completion_tokens`, `min_tokens`,
the three penalties, `ignore_eos`); anything else is refused (exit 2), so no free text reaches a plan (rev 4), nor
stderr: a refusal names a position, a line and column, or a schema field (rev 5). Samplers differing within a pair or
between pairs of the same arms is `sampler_drift`; `own` history, unequal prompts or unequal work is `history_drift`. It
carries no spans or boot timings, so it prices nothing.

## Expected outputs (synthetic fixtures; private evidence stays in the lab)

**Drafter (rev 3: one `next`, calibration priced).** Three blocks per arm, class `identical`, one boot per arm, two deep
shapes, a guard rule without floors, a boot audit for the base only, a workload with a third shape. Cells
`fixed,warm,decode_tok_s` for both. Output `descriptive`: `not_decidable` ×2, `floor_missing` ×2 (required binding
`decode_tok_s`, `numerics`, base build), `ttft_warm`, `coverage_partial` naming the third shape, `cost_unknown` for
`boot.candidate` and `restore`. Verdict refuses the evidence at the missing floor (one boot per arm); the blocks still
show a descriptive per-stream decode loss with no interval. Rows: blocks 0–2 × both arms × both shapes, each one file
and one measured shape. Estimate `>= X s, unknown: [boot.candidate, restore]` with both arms' measurement measured and
the base boot a lower bound; calibration apart, `>= Y s`. Next: `restate_cell` to `fresh,warm,decode_tok_s` (`measure
--class numerics`).

**Depth replay (rev 3: both sampler pairs, one rendering).** Two legacy pairs (screen, replay) of the same arms and
shapes, samplers differing between them, own-history follow-ups; a profile with a shape-only floor on one shape; one
boot per arm. Cells `frozen,append,decode_tok_s` and `frozen,append,ttft_s_p50`. Output `blocked`: `sampler_drift`,
`history_drift` ×2, `unsupported_combination` ×2 (row 1), `floor_binding_missing` and `floor_missing`, `legacy_evidence`
×2, `coverage_partial`, `cost_unknown` for every component; limit: boot order and cross-boot variance sit inside the arm
difference. Estimate `>= 0.0 s, unknown: [...]`. Next: `confirm_pinned` (identical frozen inputs, a common sampler and
fixed budgets, which needs the replay runner); no verdict or promotion from the archived pairs.

## Compatibility, size and falsifiers

`measure`, `verdict`, `score`, `history`, the renderer, their outputs and exit maps, and every receipt's bytes are
unchanged; `verdict::design_of` is a refactor of verdict's own checks. Profiles carrying `calibration` are refused by
older builds (forward-only). Receipts alone cannot answer a new shape's boot noise, a legacy floor's statistic or build,
cold TTFT from measure, uncaptured boot/switch/restore time, unrecorded sampler or history differences, or quality, live
behaviour and reproduction after a reboot. Size: a `plan/` module of files at most about 450 lines each (rev 4), CLI and
output under 200, `calibration` under 40; no new dependency. First test: `RUST_TEST_THREADS=1 cargo test --all-features
--test experiment_planner`.

The design fails if the plan says `decidable` with a missing or unbound floor, drift, or warmed TTFT as cold; keeps step
time for a drafter; weights unmeasured shapes, hides coverage or drops a kept shape; duplicates verdict, score or
statistics; is nondeterministic, invents a cost or prints an unknown as 0 or inside one total; leaks a path or private
string; runs a cell as another row; or changes any existing hash, outcome or receipt.
