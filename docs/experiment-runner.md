# Experiment runner and the host adapter

`sonde-llm experiment run` runs a saved plan (`sonde-llm plan`) against a host through a **host adapter**: an executable you write for your host, which the runner calls once per verb. The runner never learns how a host boots, and the adapter never learns what the run measures. Every step is journaled before it happens, so a later invocation reconciles the host before it does anything else.

This build runs `--pairs 0`, the adapter conformance run; `--pairs N`, which measures N pairs of blocks under one lease and stops there, leaving the verdict to you; and `experiment status`. The per-pair verdict loop, score, qualification and the report come later. Run the conformance run on each host before spending GPU time on a comparison.

```sh
sonde-llm experiment run --plan plan/plan.json --profile p.yaml --workload workload.json \
  --adapter ./host-adapter --run-dir runs/drafter-r1 --pairs 0 [--hold 3600] \
  [--acquire-timeout 600] [--boot-timeout 1800] [--verify-timeout 60] [--restore-timeout 600]
sonde-llm experiment run ... --run-dir runs/drafter-r2 --pairs 3 --hold 7200
sonde-llm experiment status --run-dir runs/drafter-r2
sonde-llm verdict --run-dir runs/drafter-r2/blocks --base base --candidate candidate
```

- The run directory's name is the run id: letters, digits, `.`, `_`, `+` or `-`. Each attempt holds one lease, keyed `<run>.<nonce>.<attempt>`. The nonce is 16 random hex digits, drawn once when the journal is created, so two run directories that share a name never send the same key.
- The profile and workload must be the plan's own (pinned by sha256). A blocked plan, one with no runnable cell, or a class `kernel` plan is refused.
- `--pairs` is required: `0`, or at most the plan's `pairs_high`.
- `--hold` defaults, for a measuring run, to the requested `--pairs` priced from the plan's components +25 %: each arm's `measurement.<arm>` once per block of that arm, one `switch` per change of arm in the seed's order, and each per-run cost (boots, restore) once. No component may be unknown or a lower bound; otherwise `--hold` is required. For the conformance run it defaults to the run's own steps +25 %: the base boot, the candidate's boot (or its switch on `same-boot`), two verifies at `--verify-timeout`, and the restore. The plan must price each of them, and none may be a lower bound; otherwise `--hold` is required.
- **The conformance run boots without preflight.** No `preflight` runs on an arm's argv before its real boot, and the run prints so. A measuring run preflights each dry-run argv first.
- The conformance run takes these steps, and sends no request to any arm:
  1. `verify`, to journal what serves before the run.
  2. A dry-run `boot` of each arm. On `same-boot` both must report one image digest, since one process serves one image; two images refuse with exit 2 (`image_mismatch`) before the lease. A measuring run checks the same.
  3. A real `boot` of each arm, base first. Its argv must equal its dry run's byte for byte, its image and model too, and its boot id must follow the plan's layout.
  4. A `verify` that the arm serves on that boot.
  5. A `restore`.

| exit | when |
|---|---|
| 0 | conformance: every arm booted and verified, and the restore was clean |
| 3 | measuring: every requested block measured, and the restore was clean (or no lease was taken: every block was already measured). No verdict has run, so this is never a pass: `next: verdict`, with the command on stderr |
| 2 | refused: inputs, pins, an unusable plan, an unknown hold, an argv, identity, image or layout mismatch, a wrong arm served, a stale arm, a run its journal shows cannot be completed (`next: new_run`), a preflight FAIL, measure's own precheck, a block file that cannot be set aside (after a clean restore) |
| 4 | incomplete: a verb that timed out, failed or was interrupted, the host not acquired, the lease lost (at a boot or at a verify), the hold exhausted, a measure error or panic, a block unmeasured on its retry, or a signal during reconcile (after a clean restore) |
| 5 | restoration failed or unknown, or cleanup outstanding from an earlier attempt: no boot until a later run's reconcile clears it |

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
- **A void shape is kept**, since voids are verdict's to read. **A block with an unmeasured shape** is moved to `RUN/set-aside/` and measured again at once, before the pair's other arm, so the seed's order holds. Unmeasured again, it is set aside too, and the run stops (exit 4).
- **A key is never measured twice.** A key journaled measured is skipped, and `force` is never passed.
- The run ends after the requested blocks with exit 3 and `next: verdict`. Run `sonde-llm verdict --run-dir RUN/blocks --base B --candidate C` yourself; the runner prints it on stderr.

**What a later invocation can reuse.** A boot never comes back, and verdict refuses an arm on two boots.

| the run stopped by | same boot | one boot per arm |
|---|---|---|
| a crash (SIGKILL, power, a lost workstation), with the lease alive and the arm still on its boot | every block: the attempt continues | every block: the attempt continues |
| any restore: Ctrl-C, SIGTERM, SIGHUP, an error, expiry | nothing: the run is over, `next: new_run` | a complete base arm, if the candidate has no block; else nothing |

The runner reads this from the journal before any lease. A run that is over is refused with exit 2 and `next: new_run`, with zero adapter calls. Only measured blocks strand a run: one whose attempts restored before any block was measured can run again. There is no way to retire one arm's blocks and measure them again, because that would be optional stopping; start a new run instead. Blocks from another run directory are never imported.

SIGINT, SIGTERM and SIGHUP end the run through a restore. During a block, the measurement is dropped and the open block is set aside before the restore. A signal that arrives during a restore is journaled and does not cut the restore short. During reconcile it still ends the run: exit 4, with no new lease. During the final restore of a passing run there is nothing left to stop, so the run keeps its exit: 0 for conformance, 3 for a measuring run. A closed stdout or stderr, or a hung-up terminal, never stops a restore: print errors are ignored. SIGKILL and power loss are left to the host's own expiry and to the next invocation's reconcile.

## The adapter contract (`sonde-llm/host-adapter/v1`)

**One invocation per verb.** The runner starts the adapter in its own process group, with `RUN/adapter/` as its working directory.

- The request is on stdin, and stderr is kept as a private log.
- The adapter writes one reply JSON on stdout. It exits 0 only with a valid reply; any other exit, or a malformed reply, makes the verb's effect unknown.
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
  - **`dry_run: true`** returns the identity and argv and touches nothing. Keep argv canonical, with no volatile port, directory or timestamp, because a real boot's argv must equal its dry run's byte for byte.
- **`verify`** is read-only. It returns the envelope alone.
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

A lease still `held` or `queued` after a restore is never clean. Anything else, a timeout included, is `outstanding`, never assumed restored.

## Journal, reconcile and status

`RUN/` holds:

- `plan.json`, the copied plan bytes;
- `journal.jsonl`;
- `run.lock`, held for the whole run, so a second live runner is refused;
- `adapter/`, where each verb leaves `<seq>-<verb>.in.json`, `.out.json` and `.err.log`;
- `blocks/`, the measured blocks and nothing else; `tmp/`, a block being written; `set-aside/`, blocks never to be paired.

The journal and `adapter/` are **private**: they keep adapter free text such as holder names, model ids and failure details. Stdout carries labels, enums, numbers and journal seqs only, and free text goes to stderr.

- The journal is one JSON record per line. Each record is appended and fsynced, and `seq` is gapless from the header's 0.
- The header pins the profile and workload sha256, both tool builds, the seed, class, labels, layout, the three key hashes and, last, the plan's sha256. A later invocation that changes any of them is refused, naming the first changed field and both values. The header also carries the lease nonce.
- A failed append is cut back to the last whole record, so later records stay gapless and parseable. If even that fails, nothing more is written, and the run exits 5 after still attempting its restore.
- Record kinds:
  - `header`;
  - `attempt_opened`;
  - `hold_checked`;
  - `boot_started` and `boot_finished`, `verify_started` and `verify_finished`, `restore_started` and `restore_finished`;
  - `arm_ready`, with the boot's id, image digest, argv sha256, model and base URL;
  - `attempt_continued`, when reconcile continues an attempt;
  - `preflight_checked`, with each arm's row and FAIL counts;
  - `block_started`, with the arm, index, boot id and image digest; `block_measured`, with the file's sha256, `adopted`, the wall seconds and any void shapes; `block_set_aside`, with a reason code (below);
  - `failure`: the attempt's first failure, written once, before its restore;
  - `signal_ignored`;
  - `attempt_closed` or `attempt_outstanding`;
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
- `verdict`: every requested block is measured;
- `new_run`: the journal shows this run cannot be completed;
- `run`: run again.

It exits 0. It exits 5 with cleanup outstanding, or with an attempt left open by a runner that is gone ("reconcile needed": the host may still be held). It exits 2 when the journal cannot be read.
