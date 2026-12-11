# Experiment runner and the host adapter

`sonde-llm experiment run` runs a saved plan (`sonde-llm plan`) against a host through a **host adapter**: an executable you write for your host, which the runner calls once per verb. The runner never learns how a host boots, and the adapter never learns what the run measures. Every step is journaled before it happens, so a later invocation reconciles the host before it does anything else.

This build runs `experiment adapter-test`, which makes each of an adapter's checks fail on its own with no lease and no downtime; `--pairs 0`, the adapter conformance run; `--pairs N`, which measures up to N pairs of blocks under one lease with a `verdict` look after each pair, scores a PASS, writes a shareable report and, with `--qualify`, qualifies an eligible candidate; and `experiment status`. Adopt it on a host in [this order](#adopting-a-host).

```sh
sonde-llm experiment adapter-test --adapter ./host-adapter --out adapter-test/ [--verify-timeout 60]
sonde-llm experiment run --plan plan/plan.json --profile p.yaml --workload workload.json \
  --adapter ./host-adapter --run-dir runs/drafter-r1 --pairs 0 [--hold 3600] \
  [--acquire-timeout 600] [--boot-timeout 1800] [--verify-timeout 60] [--restore-timeout 600]
sonde-llm experiment run ... --run-dir runs/drafter-r2 --pairs 6 --hold 7200 [--qualify] [--keep-down]
sonde-llm experiment status --run-dir runs/drafter-r2
```

- **`--keep-down` (chained windows):** when set and the run finishes cleanly with success (exit `0`), skips the final daily-restore step so a chained next experiment can start immediately without paying the restore+stop tax. Records `attempt_closed` with `outcome: "kept_down"` (`kept_down: true`) in the journal, `status.restoration: "kept_down"` (`status.kept_down: true`) in `report.json`, and prints `closed(kept_down)` / `kept_down: true` in `experiment status`. On any error, failure, non-PASS verdict, qualification failure, or signal/abort, always restores the daily as before.

## Generic GPU-slot runner (`sonde-llm run`)

For standalone CUDA microbenches and ad-hoc GPU scripts that need an exclusive GPU slot without writing a full experiment plan:

```sh
sonde-llm run --adapter ./host-adapter [--arm base] [--hold 1800] [--keep-down] [--json-out slot.json] -- ./my-bench.sh
```

1. Calls `verify` (pre-check hardware; refuses with exit `2` on failing checks).
2. Calls `boot` to acquire the exclusive slot / stop the daily, then `verify` again.
3. Executes `<CMD...>` in its own process group with stdout/stderr streamed live (`SONDE_LEASE` and `SONDE_BASE_URL` exported), bounded by the remaining hold and signal handlers.
4. Calls `verify` (post-check hardware).
5. If `--keep-down` is set and the command exited `0` with passing pre/post checks and no signal/timeout, leaves the daily down (`kept_down: true`); on any error, non-zero exit, failed check, timeout, or signal, always calls `restore`.

- The run directory's name is the run id: letters, digits, `.`, `_`, `+` or `-`. Each attempt holds one lease, keyed `<run>.<nonce>.<attempt>`. The nonce is 16 random hex digits, drawn once when the journal is created, so two run directories that share a name never send the same key.
- The profile and workload must be the plan's own (pinned by sha256). A blocked plan, one with no runnable cell, or a class `kernel` plan is refused.
- `--pairs` is required: `0`, or at most the plan's `pairs_high`. On one boot per arm it is the pair count, fixed before the base boots, and refused when its known cost exceeds the plan's budget.
- `--hold` defaults, for a measuring run, to the requested `--pairs` priced from the plan's components +25 %: each arm's `measurement.<arm>` once per block of that arm, one `switch` per change of arm in the seed's order, and each per-run cost (boots, restore) once. No component may be unknown or a lower bound; otherwise `--hold` is required. For the conformance run it defaults to the run's own steps +25 %: the base boot, the candidate's boot (or its switch on `same-boot`), two verifies at `--verify-timeout`, and the restore. The plan must price each of them, and none may be a lower bound; otherwise `--hold` is required.
- **The conformance run boots without preflight.** No `preflight` runs on an arm's argv before its real boot, and the run prints so. A measuring run preflights each dry-run argv first.
- The conformance run takes these steps, and sends no request to any arm:
  1. `verify`, to journal what serves before the run. Its [checks](#itemized-checks) are judged: one that fails refuses before the lease.
  2. A dry-run `boot` of each arm, which states its [forced values](#forced-values) or refuses one the engine does not support. On `same-boot` both must report one image digest, since one process serves one image; two images refuse with exit 2 (`image_mismatch`) before the lease. A measuring run checks the same.
  3. A real `boot` of each arm, base first. Its argv must equal its dry run's byte for byte, its image and model too, and its boot id must follow the plan's layout.
  4. A `verify` that the arm serves on that boot, with its checks and forced values.
  5. A `restore`, judged by a `verify` after it when the adapter itemizes checks.

The first matching row is the exit. No error reaches the CLI's generic 1. Exit 2 means the host or the inputs are wrong and an operator must fix them before any retry, so a failed check or forced value is 2 before or after the lease, in a qualify attempt too.

| exit | when |
|---|---|
| 5 | restoration failed or unknown, a check failed at the verify after the restore, or cleanup outstanding from an earlier attempt: no boot until a later run's reconcile clears it (`next: clear_cleanup`) |
| 4 | incomplete: a verb that timed out, failed or was interrupted, the host not acquired, the lease lost (at a boot or at a verify, even beside a failing check), the hold exhausted before any look, a measure error or panic, a block unmeasured on its retry, a second block with a failed request (`requests_failed`), or a signal during reconcile (after a clean restore); or a qualification stopped before its judgement other than by a check or a forced value (`next: qualify`, or `new_run` when the candidate is stale) |
| 2 | refused: inputs, pins, an unusable plan, an unknown hold, `--pairs` over the budget, an argv, identity, image or layout mismatch, a wrong arm served, a failed check (`check_failed`, `checks_contradict`, `checks_missing`), a forced value the engine does not support (`forced_unsupported`) or does not apply (`forced_not_effective`), a stale arm, a run its journal shows cannot be completed (`next: new_run`), a preflight FAIL, measure's own precheck, a block file that cannot be set aside, blocks verdict cannot compare, or a missing boot floor (`next: calibrate_floor`) |
| 6 | qualification failed: the gate or bench exited non-zero, or the receipt is not publishable |
| 1 | verdict FAIL or VOID, or a PASS on a descriptive plan |
| 3 | verdict MORE, a stop on the budget or the hold included (`next: new_run`) |
| 0 | conformance: every arm booted and verified, and the restore was clean; measuring: PASS on a decidable plan, measurement complete, qualification not run (`next: qualify` when eligible) or passed |

## Measuring blocks (`--pairs N`)

The blocks are `measure` blocks, measured in-process exactly as `measure --run-dir RUN/blocks` would. The runner sequences them; it computes no statistic.

- **Order.** On one boot (`same-boot`), pair by pair in the seed's arm order: the plan's `blocks.order`, which must be that order, continued past `pairs_low` by the same rule. One boot per arm: the base arm's N blocks, then the candidate's.
- **Before the lease is acquired**, the attempt takes a dry run of each arm, then:
  - **Staleness.** An arm that already has blocks must still have the image digest, argv (sha256) and model of the boot they were measured on. Otherwise it is stale: refused with exit 2, naming the field and both values, with no boot and no request.
  - **Preflight.** Each dry-run argv goes through `preflight` with the plan's profile, and any FAIL row refuses (exit 2). The rows are on stderr.
  - **Precheck.** `measure`'s own check of `RUN/blocks` (a stray file, a block it cannot compare) refuses the same way.
- **Each block:**
  1. The runner boots the arm, or switches to it on one boot.
  2. After a boot or switch, a `verify` must show the journaled arm on the journaled boot. The wrong arm is refused before any request.
  3. The hold gate: the block's cost is the larger of the plan's `measurement.<arm>` figure and the longest block seen in this run, plus the restore.
  4. `block_started` is journaled.
  5. The block is measured. It records the adapter's boot id as an argument (`boot.source: argument`), its image digest, and the run id. Its requests end with the hold left before the restore.
  6. The write path: a temp in `RUN/tmp/`, fsynced, renamed into `RUN/blocks/<arm>-b<N>.json`, and the directory fsynced. Then `block_measured` is journaled with the file's sha256.
  7. A `verify` after the block must show the arm still on that boot. If it does not, the block is set aside (`verify_failed`) and the run stops. That verify also covers the arm's next block, and under one boot per arm the base's last block is verified before the candidate boots.

  Nothing else ever lands in `RUN/blocks/`. A panic inside the measurement is a failure like a measure error (`measure_panicked`): the block is set aside and the restore runs.
- **A void shape is kept**, since voids are verdict's to read. A partial shape (`void_kind: partial`: its timed passes stopped after at least one completed) is a void like any other: its block lands and its key is never measured again, as a retry on a count would be optional stopping. **A block with an unmeasured shape** is moved to `RUN/set-aside/` and measured again at once, before the pair's other arm, so the seed's order holds. Unmeasured again, it is set aside too, and the run stops (exit 4).
- **A failed request** is journaled as it fails, as `request_failed`. Each request a block sends carries its own `X-Request-Id` ([comparing](comparing.md#how-measure-works)). The record holds:
  - `arm`, `block`, `shape` and `phase` (`prefill`, `warmup` or `timed`), with `pass` (timed only), `batch` (the prompt set) and `stream`;
  - `request_id`, `started` (the seq of its block's `block_started`) and `attempt`;
  - `error_kind` (`http`, `timeout`, `transport`, `protocol` or `config`), `status` and `error_category`, the safe label sonde gives an HTTP error body;
  - `reply`, `reply_bytes` and `reply_sha256`: an HTTP error's reply as the client kept it (its first 400 bytes), with every credential shape the hygiene scan knows redacted to its label, then its size and sha256 before redaction;
  - `engine_alive`: one `GET /v1/models` straight after the pass, true when it lists models, false otherwise (no answer within 10 s included), null when the block's time budget had run out and left no time to ask. It runs inside the block's task, so a signal still ends it.

  The reply text and the request id stay in the private journal. Stdout prints the phase, kind, status and category. The shareable report copies the position and the enums, numbers and sha256 only. Once the block's time budget (the hold left before the restore) has run out, a request that timed out is not journaled: a timeout of the budget says nothing of the host. Any other failure in that pass, such as an HTTP reply the server sent before, still is.
- **A second block with a failed request stops the run**, exit 4 (`requests_failed`). It counts each start of a block, a retry's included, in one attempt: an earlier invocation's attempts never count. Before it, every path keeps its rule. A block with an unmeasured shape is set aside and retried once, and a retry left unmeasured again stops as `unmeasured`. A block with a void shape is kept. A failed verify after a block gives `verify_failed`. The journal's `failure` record keeps the first failure.
- **A key is never measured twice.** A key journaled measured is skipped, and `force` is never passed.
- **A look after each pair.** After the verify that follows a pair's last block, the runner runs `verdict` in-process over `RUN/blocks/`, exactly as `verdict --run-dir RUN/blocks` reads it, and acts on its outcome; it computes no statistic, decision or ratio of its own. PASS, FAIL and VOID end the measurement. MORE, on one boot, measures verdict's `next.block` in `next.arms` order, while the pairs stay at most `--pairs` and the next pair fits both the budget and the hold. Blocks verdict cannot compare are refused (`not_comparable`); under one boot per arm, past every other check, the refusal is a missing boot floor (`floor_missing`). A `next` that is not the schedule's next key is refused (`next_mismatch`).
- **One boot per arm** measures its fixed `--pairs`. The candidate gets a look after each of its blocks and stops early on PASS, FAIL or VOID. MORE at the end needs a new run.
- **The budget and the hold for the next pair.** A pair's cost is the largest pair wall time this run observed (the first block's start to the last block's end), else the plan's when it prices both arms and two switches; never an unknown. The restore estimate is reserved when the plan knows it. Past `pairs_low`, a pair that does not fit the plan's `budget_minutes` from the attempt's start, or whose cost nothing knows, stops the run (`stopped_by: budget`); a pair the remaining hold does not cover stops it too (`stopped_by: hold`). Both exit 3. Each check is journaled as `pair_checked`.
- **A PASS is scored** once with the plan's workload, as `score --run-dir` would, into `RUN/score/workload-score.json` (private).

## Qualification (`--qualify`)

A candidate is **eligible** when verdict says PASS, the plan is `decidable`, the measurement is complete, and score is `decided` or `covered` with `objective_met` true and no regression. Without `--qualify` an eligible run exits 0 with `next: qualify`, the candidate's label, and the command on stderr.

With `--qualify`, the runner runs this very build (`current_exe()`) twice as a child, each in its own process group, the whole group killed at the hold or on a signal:

1. `gate --strict --json-out RUN/qualify/<n>-gate.json --launcher RUN/qualify/<n>-argv.json` against the candidate's base URL and model, with the plan's profile. The launcher is the boot's argv as a JSON array.
2. Only when the gate exits 0: `bench --mode qualify --image-digest <boot's digest> --gate-report <that report> --receipt-out RUN/qualify/<n>-receipt.json`.

It passes when both exit 0 and the receipt is publishable by its own judgement; any other exit, or an unpublishable receipt, fails it. Each child's exit and wall time is journaled as `qualify_step`, the judgement as `qualified`, with both exits and the report's and receipt's sha256. Their stdout, stderr and files stay under `RUN/qualify/` (private). The first `qualified` is final: neither a later run nor an attempt that reconcile continues qualifies the candidate again.

- **One boot per arm:** on the candidate's live boot, after a verify and the hold gate, before the restore.
- **Same boot:** a runtime switch is not the candidate as served. After this run's restore and a clean cleanup check, a new attempt (`purpose: qualify`) takes a new lease, takes the candidate's dry run (still the measured candidate, else stale), boots the candidate alone, verifies it, qualifies it, and restores. Reconcile never continues a qualify attempt.

**A stop before the judgement is not a failure.** A signal, the host not acquired, a hold too short, a child a signal ended, or a stale candidate journals the attempt's failure but no `qualified`: the report says `qualification: not_run` with that reason, the run exits 4 with `next: qualify`, and a later run with `--qualify` qualifies the candidate on a boot of its own under a new lease. A stale candidate cannot be qualified again (`next: new_run`). None of this touches the measurement. A class `kernel` plan is refused before any of this.

## The report

Every measuring run ends by writing `RUN/report.json` (`sonde-llm/experiment-report/v1`) and `RUN/report.md`, both or neither. They are **shareable**: a closed vocabulary of arm labels and shape ids from the plan, enums, sha256 values, numbers and journal seqs. Free text (failure details, adapter strings, verdict's notes and reasons, paths, URLs) stays in the private journal. Both pass the hygiene scan (`shareable_json`, and the same rules line by line for the Markdown) before either is written; a match withholds both and says so on stderr. An earlier run's report is removed first, so it never stands for this one.

The Markdown keeps coverage, status, next, the arms, failed requests, verdict, guards, score and minutes; the attempts and the qualification's record are in report.json.

- `coverage` (first line of the Markdown): status, share and uncovered shapes, from score when it ran, else from the plan.
- `status`: `measurement` (`complete`, `stopped`, `incomplete`, `refused`), `stopped_by` (`budget`, `hold`), the verdict outcome, `qualification` (`not_run`, `passed`, `failed`), the last attempt's restoration and the outstanding count; `eligible`, `readiness`, `plan_sha256`.
- `next`: one token (`qualify`, `new_run`, `calibrate_floor`, `clear_cleanup`) with the arm labels it concerns, or null.
- `baseline` and `candidate`: label, image digest, argv sha256 and boot count of the measuring attempts, and `forced_unconfirmed`, the count of forced values that went unconfirmed, only when there are any. The Markdown adds a line for them.
- `verdict`: outcome, design, pairs, and per shape only `id`, `statistic`, `margin`, `decision`, `all_pairs`, the void block indices per arm, `voids` and `pairs_to_decide`. `voids` lists each void cell's `arm`, `block` and `void_kind` (null in a block written before it), and for a partial one the timed passes `observed` and `required`. The Markdown adds a line per partial cell under the verdict table: shape, arm, block and observed/required passes.
- `guards`: each `--keep` cell's decision; one verdict has not decided is `not_decided`, never dropped.
- `score`: decision, covered saved request-seconds per request-hour with its bounds, `credible_positive`, `paired_only`, `boot_floor_excluded`, `objective_met` and the regressions.
- `minutes`: actual against estimated per plan component (`measurement.<arm>`, `boot.<arm>`, `switch`, `restore`), with each boot's bootaudit `ready_s`. An unknown estimate shows its actual and "estimate unknown" and stays out of `delta_s`; a lower bound prints `>=`. Only measuring attempts fill the rows. Host waiting (`waited_s`) and qualification (`qualification_s`: the children, and a qualify attempt's boot and restore) each have their own line. The plan's low and high totals are copied.
- `attempts`: purpose, the first failure (phase, kind, seq), the restore outcome (`restored`, `recovered`, `deferred`, `not_held`, `expired`, or the outstanding reason), whether the route was verified, the route target's image digest, outstanding cleanup (reason, seq; null once a later reconcile restored it), blocks set aside, and `request_failed`: each failed request's `arm`, `block`, `shape`, `phase`, `pass`, `batch`, `stream`, `error_kind`, `status`, `error_category`, `reply_bytes`, `reply_sha256`, `engine_alive` and `seq`, never its reply text or request id. The Markdown adds one line per failed request with the same fields.
- `qualification`: the first judgement (status, attempt, seq, both exits, the gate report's and receipt's sha256, publishable), or `not_run` with the reason this run stopped before one; null when it was not attempted.

**What a later invocation can reuse.** A boot never comes back, and verdict refuses an arm on two boots.

| the run stopped by | same boot | one boot per arm |
|---|---|---|
| a crash (SIGKILL, power, a lost workstation), with the lease alive and the arm still on its boot | every block: the attempt continues | every block: the attempt continues |
| any restore: Ctrl-C, SIGTERM, SIGHUP, an error, expiry | nothing: the run is over, `next: new_run` | a complete base arm, if the candidate has no block; else nothing |

The runner reads this from the journal before any lease. A run that is over is refused with exit 2 and `next: new_run`, with zero adapter calls. Only measured blocks strand a run: one whose attempts restored before any block was measured can run again. There is no way to retire one arm's blocks and measure them again, because that would be optional stopping; start a new run instead. Blocks from another run directory are never imported.

SIGINT, SIGTERM and SIGHUP end the run through a restore. During a block, the measurement is dropped and the open block is set aside before the restore. A signal that arrives during a restore is journaled and does not cut the restore short. During reconcile it still ends the run: exit 4, with no new lease. During the final restore of a passing run there is nothing left to stop, so the run keeps its exit. A closed stdout or stderr, or a hung-up terminal, never stops a restore: print errors are ignored. SIGKILL and power loss are left to the host's own expiry and to the next invocation's reconcile.

## Adopting a host

1. **`adapter-test`, at any time.** It calls only `verify`, which is read-only, on a lease key no run uses: no lease, no boot, no restore, no downtime. Fix every row it fails.
2. **The conformance run (`--pairs 0`), in a window the host's owner approved.** It boots each arm and restores, which is real downtime. Before the lease, its dry runs refuse a forced value the engine does not support, and its first verify refuses a failing check. After the restore, a verify judges the route's checks. Run it again after any change to the adapter, the image or the engine.
3. **Measuring runs, with one sonde build per comparison.** Install it by commit or image digest, keep one binary path per run directory, and never upgrade inside a comparison. The journal header pins both tool builds, so a later invocation from another build is refused, naming the field.

Injection proves the adapter's aggregation: that each check reaches the reply on its own. It does not prove that a real command fails when it should; the conformance run's real restore is the first time that is seen.

## The adapter contract (`sonde-llm/host-adapter/v1`)

**One invocation per verb.** The runner starts the adapter in its own process group, with `RUN/adapter/` as its working directory. A relative `--adapter` (here and in `adapter-test`) resolves against the invocation's working directory, once, as the arguments are read; one that does not exist is refused (exit 2).

- The request is on stdin, and stderr is kept as a private log.
- The adapter writes one reply JSON on stdout and exits 0, failing checks included. Any other exit, or a malformed reply, makes the verb's effect unknown.
- The runner reads the reply when the adapter exits, not at pipe EOF.
- **The kill timer has no grace period.** If the adapter has not exited when the verb's timeout runs out, the runner kills its whole process group with SIGKILL and journals the verb as `unknown`. An unknown always leads to a `restore`. Reply before `timeout_s`: an adapter that spends its whole budget and then replies `failed` is killed first. A boot's timer is `--boot-timeout` plus `--acquire-timeout`.
- **Unknown fields are refused at every level**, nested objects included: one extra key makes the verb `unknown`.
- The adapter inherits the runner's environment.
- **An orphaned verb can run concurrently with the next invocation.** A runner that crashes (SIGKILL, power) does not kill its adapter. The next invocation's reconcile then calls `verify` and `restore` on the same lease while the old verb may still be running. Serialize your verbs per lease, and keep each verb idempotent on its key.

Every request carries these fields:

| field | meaning |
|---|---|
| `schema` | `sonde-llm/host-adapter/v1` |
| `verb` | `boot`, `verify` or `restore` |
| `lease` | `<run>.<nonce>.<attempt>`. It may contain `+`: escape it before using it in a unit or file name. |
| `timeout_s` | the verb's own budget |
| `arm`, `call`, `dry_run`, `hold_s`, `acquire_timeout_s` | `boot` only. `call` is the journal seq of the boot's intent record. |
| `inject` | `verify` from `adapter-test` only: the id of the one check to report failed. A run never sends it. |

Every reply carries one envelope:

| field | meaning |
|---|---|
| `schema` | `sonde-llm/host-adapter/v1` |
| `state` | this lease: `none`, `queued`, `held`, `expired` or `released` |
| `held` | this lease holds the host's exclusive lock now, or ever did |
| `lease_remaining_s` | seconds left of the hold, relative so clock skew does not matter; required when `state` is `held` |
| `holder`, `holder_name` | `self`, `other` or `none`; `holder_name` names another holder (journaled privately) |
| `serving` | `{kind: arm\|route\|none, id, boot_id, image_digest, model}`: what serves now. `id` and `image_digest` are required unless `kind` is `none`. |
| `route_target` | `{id, image_digest}`: what the host would restore, whatever serves now |

Every image digest, `serving`'s and `route_target`'s included, is `sha256:<64 lowercase hex>`. A `held` state needs `held: true`, and `waited_s` is seconds ≥ 0.

The verbs add their own fields:

- **`boot`** makes this arm the one served. It returns `argv` (JSON argv), `image_digest` (`sha256:<64 hex>`) and `model`. A real boot also returns `boot_id` and `base_url`, and may return `api_key_env`, `boot_log` (the log's text, never a host path) and `waited_s`.
  - The same `boot_id` as the previous arm is a runtime switch (layout `same-boot`); a new one is a boot (`one-boot-per-arm`).
  - Boot is idempotent on (`lease`, `arm`, `call`).
  - **`dry_run: true`** returns the identity and argv and touches nothing. Keep argv canonical, with no volatile port, directory or timestamp, because a real boot's argv must equal its dry run's byte for byte. It may add `forced` or `refused` ([forced values](#forced-values)).
  - A real boot may add `effective`.
- **`verify`** is read-only. It returns the envelope, and may add `checks` and `ok` ([itemized checks](#itemized-checks)) and `effective`.
- **`restore`** adds `status`: `restored`, `deferred`, `not_held` or `failed`. It is idempotent on `lease`: a second call returns the first status again.

### The hold

- The first `boot` of a lease acquires the host for `hold_s`, counted from acquisition and **enforced on the host**: a runner that dies still ends in the host restoring itself.
- The holder (a transient service unit, say) must live outside the adapter's process group and session, with its stdio closed. Give it a stop timeout longer than a restore, so a timeout kill of the adapter never releases the lock while a server still holds the GPUs.
- `boot` waits through the host's queue for at most `acquire_timeout_s`. A lease not acquired in time replies `held: false`.
- **A verb on an `expired` or `released` lease has no effect, and says so in `state`.** Nothing ever re-acquires on the same key: a new attempt uses a new key. There is no renew verb.
- The runner starts no boot or switch unless the remaining hold covers that step plus the restore. A step's cost is the larger of the plan's figure and the longest seen in this run. A cost neither the plan nor the run knows counts as 0, so the gate is only as good as the plan's prices. Each check is journaled as `hold_checked`, with its known, observed, left and needed seconds.

### How the runner judges a restore

| outcome | clean only when |
|---|---|
| `restored` | the lease held, and `serving` is `kind: route` with the `route_target`'s id and image digest |
| `deferred` | the lease held, `holder: other`, and `holder_name` is set. The route check is skipped: the route is down by design while the next holder runs. |
| `not_held` | the lease never held (`held: false`). Remove only this lease's own queued holder, and touch neither the route nor the GPUs. |
| `expired` | judged from the envelope: the route serves as declared, or another holder is named |
| `recovered` | only at a later reconcile of an attempt a `failed` restore left outstanding (`restore_failed`, or `restore_check_failed` after it): the lease held and is `released`, and `serving` is the route target, as for `restored`; and only for an adapter that itemizes checks, so a verify after the restore always judges it. Without them the attempt stays outstanding. The restore still says `failed`; the first failure stays in the journal. |

A lease still `held` or `queued` after a restore is never clean. Anything else, a timeout included, is `outstanding`, never assumed restored.

When the journal shows that an attempt's adapter itemized checks, its restore is also judged by its post-conditions if it shows the route (`restored`, `recovered`, or `expired` with the route serving) or the attempt was left `restore_check_failed`. The runner calls `verify` straight after it, shielded from signals like the restore itself. Any check that fails there, or a verify that cannot be read, leaves the attempt `outstanding` with reason `restore_check_failed`, exit 5. The original failure is kept. A restore is idempotent and returns its first reply, but the verify reads the host again, in whichever later invocation reconciles the attempt. So the cleanup clears only once that verify passes: after the owner fixes the check by hand. It clears only on a restore that shows the route: while another holder serves, the check reads `null`, which is never judged, and the attempt stays outstanding (`route_not_shown`).

### Itemized checks

A `verify` reply may itemize the host's checks, such as a power limit, clocks or the route's health:

```json
"checks": [{"id": "route-health", "ok": true}, {"id": "arm-clocks", "ok": null}, {"id": "power-limit", "ok": false, "detail": "450 W, want 400 W"}],
"ok": false
```

- `id` is the adapter's own name, unique within the reply. `ok` is required: `true`, `false`, or `null` when the check does not apply to what serves now. `detail` is optional. The ids and details are private: they reach the journal and stderr, never stdout or the report. In a failure's detail and on stderr, control characters are escaped and each detail is cut at 200 characters.
- **Checks are scoped by serving kind.** Each reply lists every check the adapter knows. A check that applies only while an arm serves, or only while the route serves, is `null` in the other state, and so is one about another holder's arm. Do not report a check that does not apply as `true`, which would hide it, or as `false`, which would stop a run mid-window.
- The runner judges every item wherever it calls `verify`: before the lease, after each boot and block, at reconcile, and after the restore. Any `false` is a named failure, `check_failed`, which carries every failing id in the journal's `failure` record (`checks`). A verify that exits non-zero is unknown (exit 4), but a valid reply beside it is still read: its failing ids reach the failure record and stderr.
- A lost lease comes first: a verify while the attempt holds its lease, a continued attempt's first included, that shows the lease expired or released is `lease_lost` (exit 4) even beside a failing check, and still names its ids. A failing check beside the wrong arm is `check_failed`, and its detail names the arm served.
- `ok` is optional: the adapter's own verdict over its items. One that disagrees with them, `ok: true` beside a failed item or `ok: false` with none, is `checks_contradict`.
- The first itemized verify of an attempt fixes its ids, read back from the journal, so they hold across invocations. A later verify that leaves one out, sends `checks: []` or sends no `checks` is `checks_missing`, naming what is missing: an omitted id never passes. Until an attempt itemizes, it is held to the run's last itemized ids, so a new attempt whose verify sends none is `checks_missing` too.
- `checks` and `ok` belong to `verify` replies only. An adapter that never sends them runs as before, with no verify after its restore.
- At reconcile, an attempt that could continue (its lease still holds its arm on its boot) does not when a check fails: it is restored, with `check_failed` as its failure. On an attempt that cannot continue, the failing ids join the `runner_lost` failure that reconcile records when the attempt has none yet. Either way they are printed on stderr and kept in the verify's own journal record.

### Forced values

A **dry run** states the values its arm forces on the engine, as the code that builds its argv applies them:

```json
"forced": {"max_num_seqs": 8}
```

Or it refuses one, naming the engine's own supported list, read from the engine rather than copied by hand:

```json
"refused": {"param": "max_num_seqs", "value": 4, "supported": [1, 2, 3, 5]}
```

- A refusal is `forced_unsupported`, exit 2, before the lease: no boot, no downtime. A `refused` whose `value` its own `supported` holds, or whose list is empty, is an invalid reply. `forced` and `refused` belong to dry runs only.
- A real boot and each `verify` may report `effective`, the engine's own reading of each forced parameter now. A value may be `null` while the engine cannot tell yet, at boot for instance. Numbers compare by value, so `8` and `8.0` agree.
- A known `effective` value that differs from the arm's `forced` is `forced_not_effective`, exit 2. At a boot, it refuses before any request. At the verify after a block, the block is set aside (`verify_failed`), so the cost is one block. A value still `null`, or absent, is checked again at the next verify, the one after the arm's first block included.
- A forced value that no reading has confirmed by the verify after the arm's first block is journaled `forced_unconfirmed`, once per attempt, with its count on stdout and its name on stderr. A continued attempt counts the readings its journal holds, the boot's included. The report gives the arm's count. It is not a blocker.

## `experiment adapter-test`

```sh
sonde-llm experiment adapter-test --adapter ./host-adapter --out adapter-test/ [--verify-timeout 60]
```

It calls `verify` once clean, then once per check that reply lists, with `inject: <id>`. `--out` is the adapter's working directory, where each call leaves its request, reply and stderr (private). It takes no lease, and makes no boot, no restore and no journal.

- **The clean call** must list at least one check, and none may fail or contradict its `ok`. With zero checks there is nothing to inject: it fails.
- **Each injected call** passes only when it lists the clean call's ids, reports the injected one `false` (even one that is `null` in the clean call), keeps every other check's clean value, and does not say `ok: true`.
- Stdout has one row per check, `check N/M: pass` or `fail` with a reason (`not_failed`, `others_changed`, `ids_changed`, `contradiction`, `unknown`, `invalid`); the ids and details are on stderr.
- Exits 0 when every row passed; 1 when a row failed, or the clean call did; 2 on invalid input; 4 when interrupted (the adapter's process group is killed, as in a run).

An aggregate that masks all but its last line, such as `(set -e; a; b; c) || fail=1` (bash ignores `set -e` inside a subshell on the left of `||`), fails every row but the last.

### A skeleton

The verify and the dry run of an adapter in Python. Each check runs on its own through `run_item`, which honours `inject` before anything else. A failing command never stops the next check, and nothing relies on `set -e`. The lease, the envelope and the other verbs are your host's.

```python
#!/usr/bin/env python3
import json, subprocess, sys

req = json.load(sys.stdin)

# Each check: its id, the serving kind it applies to, a command that exits 0 when the check holds.
CHECKS = [
    ("route-health", "route", ["curl", "-fsS", "http://127.0.0.1:8000/health"]),
    ("route-power-limit", "route", ["./check-power-limit", "route"]),
    ("arm-power-limit", "arm", ["./check-power-limit", "arm"]),
]


def run_item(check_id, applies, argv):
    if req.get("inject") == check_id:  # through the same path as a real failure, even where it would not apply
        return {"id": check_id, "ok": False, "detail": "injected"}
    if not applies:
        return {"id": check_id, "ok": None}
    done = subprocess.run(argv, capture_output=True, text=True)
    return {"id": check_id, "ok": done.returncode == 0, "detail": done.stderr.strip()[-200:] or None}


reply = envelope(req["lease"])  # schema, state, held, holder, serving, route_target: read from your host
if req["verb"] == "verify":
    kind = reply["serving"]["kind"]
    reply["checks"] = [run_item(i, k == kind, argv) for i, k, argv in CHECKS]
    reply["ok"] = all(c["ok"] is not False for c in reply["checks"])
    reply["effective"] = {"max_num_seqs": engine_reading("max_num_seqs")}  # None until the engine can tell
elif req["verb"] == "boot" and req["dry_run"]:
    argv, forced = launcher(req["arm"])  # forced: what this argv sets, from the code that builds it
    supported = engine_supported()  # from the engine itself
    reply.update(argv=argv, image_digest=IMAGE_DIGEST, model=MODEL)
    bad = [(p, v) for p, v in forced.items() if p in supported and v not in supported[p]]
    if bad:
        reply["refused"] = {"param": bad[0][0], "value": bad[0][1], "supported": supported[bad[0][0]]}
    else:
        reply["forced"] = forced
print(json.dumps(reply))  # then exit 0, failing checks included
```

## Journal, reconcile and status

`RUN/` holds:

- `plan.json`, the copied plan bytes;
- `journal.jsonl`;
- `run.lock`, held for the whole run, so a second live runner is refused;
- `adapter/`, where each verb leaves `<seq>-<verb>.in.json`, `.out.json` and `.err.log`;
- `blocks/`, the measured blocks and nothing else; `tmp/`, a block being written; `set-aside/`, blocks never to be paired;
- `looks/<seq>.json`, each look's whole verdict; `score/workload-score.json`; `qualify/`, the children's argv, output, gate report and receipt;
- `report.json` and `report.md`, the shareable report.

The journal, `adapter/`, `looks/`, `score/` and `qualify/` are **private**: they keep adapter free text such as holder names, model ids and failure details. Stdout carries labels, enums, numbers and journal seqs only, and free text goes to stderr.

- The journal is one JSON record per line. Each record is appended and fsynced, and `seq` is gapless from the header's 0.
- The header pins the profile and workload sha256, both tool builds, the seed, class, labels, layout, the three key hashes and, last, the plan's sha256. A later invocation that changes any of them is refused, naming the first changed field and both values. The header also carries the lease nonce.
- A failed append is cut back to the last whole record, so later records stay gapless and parseable. If even that fails, nothing more is written, and the run exits 5 after still attempting its restore.
- Record kinds:
  - `header`;
  - `attempt_opened`;
  - `hold_checked`;
  - `boot_started` and `boot_finished`, `verify_started` and `verify_finished`, `restore_started` and `restore_finished`; an unknown `verify_finished` keeps a reply with checks that came with a non-zero exit;
  - `forced_unconfirmed`, with the arm and the names of its forced values that no reading confirmed;
  - `arm_ready`, with the boot's id, image digest, argv sha256, model and base URL, the plan component it is priced as (`boot.<arm>` or `switch`), its wall and waited seconds, and bootaudit's `ready_s`;
  - `attempt_continued`, when reconcile continues an attempt;
  - `preflight_checked`, with each arm's row and FAIL counts;
  - `block_started`, with the arm, index, boot id and image digest; `block_measured`, with the file's sha256, `adopted`, the wall seconds and any void shapes; `block_set_aside`, with a reason code (below);
  - `request_failed`, each failed measure request, with its reply redacted ([above](#measuring-blocks---pairs-n));
  - `look`, with the pairs, outcome, verdict's next, and the look file and its sha256; `pair_checked`; `scored`, with the decision, `objective_met` and the score file's sha256;
  - `qualify_step`, and `qualified`, the judgement (written once);
  - `report_written`, with both files' sha256;
  - `failure`: the attempt's first failure, written once, before its restore, with the failing check ids (`checks`) when a check failed;
  - `signal_ignored`;
  - `attempt_closed` or `attempt_outstanding`; after the verify that judges a restore, `attempt_outstanding` carries `restore_check_failed`, that verify's failure (or `route_not_shown`), the failing ids and the detail;
  - `torn_tail_dropped`;
  - `run_finished`, with the exit and, when the run knows it, the next action.
- A torn last line, from a write cut short, is truncated away and noted with its length and sha256. Any other bad line, or a `seq` gap, refuses (exit 2) with the file untouched.

**Reconcile** runs first on every invocation, blocks then host.

1. **Blocks.**
   - A block journaled measured must still hash as journaled. A different sha256, or a missing file, is exit 2, after the host is reconciled.
   - A block only started adopts its file from `blocks/` or `tmp/`, journaled `adopted: true`, when all of these hold:
     - the file validates as a measure block;
     - its `boot.source` is `argument`;
     - its run, seed, index, arm, key hashes, boot id and image digest are the journal's;
     - it started no earlier than `block_started`;
     - every shape has a summary.
   - Any other file moves to `set-aside/` with its reason code: `unreadable`, `invalid`, `not_a_block`, `other_block`, `key_mismatch`, `boot_mismatch`, `started_early`, `unmeasured` or `duplicate`. A start with no file at all is `not_written`. A file in `blocks/` for a key journaled set aside and never measured (a move that a power loss undid) moves again as `stray`.
   - A running measurement sets aside with `interrupted`, `unmeasured`, `measure_error`, `measure_panicked`, `unwritable` or `verify_failed`.
   - Every move is a rename into `set-aside/` with both directories fsynced, then journaled. A move that fails journals nothing and stops the run with exit 2 (`set_aside_failed`, naming the file and the error), after the restore: the file never stays in `blocks/` for a later step, and the next invocation moves it.
2. **Host.** Each attempt the journal leaves open is verified. One left serving, whose lease still holds its journaled arm on its journaled boot, continues, unless the inputs no longer match the pins. Every other one is restored and judged as above. An attempt still outstanding blocks every boot (exit 5) until a later reconcile clears it.

`experiment status` is offline and read-only: it ignores a torn tail and only probes the lock. It prints each attempt's state (`open`, `booting(arm)`, `serving(arm)`, `measuring(arm, bN)`, `restoring`, `closed(outcome)`, `outstanding(reason)`), the outstanding count, and one next action:

- `wait_for_runner`: a runner holds the run;
- `clear_cleanup`: an attempt is outstanding;
- `reconcile`: an attempt was left open;
- `next_block`: the last conformance run passed;
- `qualify`: the candidate is eligible and was not qualified, or its qualification stopped before a judgement;
- `new_run`: the journal shows this run cannot be completed, or verdict wants more pairs;
- `calibrate_floor`: a shape's boot floor is missing;
- `none`: the run decided (exit 0, 1 or 6);
- `run`: run again.

It exits 0. It exits 5 with cleanup outstanding, or with an attempt left open by a runner that is gone ("reconcile needed": the host may still be held). It exits 2 when the journal cannot be read.
