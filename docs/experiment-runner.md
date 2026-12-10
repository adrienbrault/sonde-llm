# Experiment runner and the host adapter

`sonde-llm experiment run` runs a saved plan (`sonde-llm plan`) against a host through a **host adapter**: an executable you write for your host, which the runner calls once per verb. The runner never learns how a host boots, and the adapter never learns what the run measures. Every step is journaled before it happens, so a later invocation reconciles the host before it does anything else.

This build runs `--pairs 0`, the adapter conformance run, and `experiment status`. Measurement, verdicts and the report come later. Run the conformance run on each host before spending GPU time on a comparison.

```sh
sonde-llm experiment run --plan plan/plan.json --profile p.yaml --workload workload.json \
  --adapter ./host-adapter --run-dir runs/drafter-r1 --pairs 0 [--hold 3600] \
  [--acquire-timeout 600] [--boot-timeout 1800] [--verify-timeout 60] [--restore-timeout 600]
sonde-llm experiment status --run-dir runs/drafter-r1
```

- The run directory's name is the run id: letters, digits, `.`, `_`, `+` or `-`. Each attempt holds one lease, keyed `<run>.<nonce>.<attempt>`. The nonce is 16 random hex digits, drawn once when the journal is created, so two run directories that share a name never send the same key.
- The profile and workload must be the plan's own (pinned by sha256). A blocked plan, one with no runnable cell, or a class `kernel` plan is refused.
- `--hold` defaults to the conformance run's own steps +25 %: the base boot, the candidate's boot (or its switch on `same-boot`), two verifies at `--verify-timeout`, and the restore. The plan must price each of them, and none may be a lower bound; otherwise `--hold` is required.
- **The conformance run boots without preflight.** No `preflight` runs on an arm's argv before its real boot, and the run prints so. A measuring run will preflight each dry-run argv first.
- The conformance run takes these steps, and sends no request to any arm:
  1. `verify`, to journal what serves before the run.
  2. A dry-run `boot` of each arm.
  3. A real `boot` of each arm, base first. Its argv must equal its dry run's byte for byte, its image and model too, and its boot id must follow the plan's layout.
  4. A `verify` that the arm serves on that boot.
  5. A `restore`.

| exit | when |
|---|---|
| 0 | every arm booted and verified, and the restore was clean |
| 2 | refused: inputs, pins, an unusable plan, an unknown hold, an argv, identity or layout mismatch, a wrong arm served (after a clean restore) |
| 4 | incomplete: a verb that timed out, failed or was interrupted, the host not acquired, the lease lost (at a boot or at the verify after it), the hold exhausted, or a signal during reconcile (after a clean restore) |
| 5 | restoration failed or unknown, or cleanup outstanding from an earlier attempt: no boot until a later run's reconcile clears it |

SIGINT, SIGTERM and SIGHUP end the run through a restore. A signal that arrives during a restore is journaled and does not cut the restore short. During reconcile it still ends the run: exit 4, with no new lease. During the final restore of a passing run there is nothing left to stop, so the run still exits 0. A closed stdout or stderr, or a hung-up terminal, never stops a restore: print errors are ignored. SIGKILL and power loss are left to the host's own expiry and to the next invocation's reconcile.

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
- `adapter/`, where each verb leaves `<seq>-<verb>.in.json`, `.out.json` and `.err.log`.

The journal and `adapter/` are **private**: they keep adapter free text such as holder names, model ids and failure details. Stdout carries labels, enums, numbers and journal seqs only, and free text goes to stderr.

- The journal is one JSON record per line. Each record is appended and fsynced, and `seq` is gapless from the header's 0.
- The header pins the profile and workload sha256, both tool builds, the seed, class, labels, layout, the three key hashes and, last, the plan's sha256. A later invocation that changes any of them is refused, naming the first changed field and both values. The header also carries the lease nonce.
- A failed append is cut back to the last whole record, so later records stay gapless and parseable. If even that fails, nothing more is written, and the run exits 5 after still attempting its restore.
- Record kinds:
  - `header`;
  - `attempt_opened`;
  - `hold_checked`;
  - `boot_started` and `boot_finished`, `verify_started` and `verify_finished`, `restore_started` and `restore_finished`;
  - `arm_ready`;
  - `failure`: the attempt's first failure, written once, before its restore;
  - `signal_ignored`;
  - `attempt_closed` or `attempt_outstanding`;
  - `torn_tail_dropped`;
  - `run_finished`.
- A torn last line, from a write cut short, is truncated away and noted with its length and sha256. Any other bad line, or a `seq` gap, refuses (exit 2) with the file untouched.

**Reconcile** runs first on every invocation. Each attempt the journal leaves open is verified, then restored, and judged as above. An attempt still outstanding blocks every boot (exit 5) until a later reconcile clears it.

`experiment status` is offline and read-only: it ignores a torn tail and only probes the lock. It prints each attempt's state (`open`, `booting(arm)`, `serving(arm)`, `restoring`, `closed(outcome)`, `outstanding(reason)`), the outstanding count, and one next action:

- `wait_for_runner`: a runner holds the run;
- `clear_cleanup`: an attempt is outstanding;
- `reconcile`: an attempt was left open;
- `next_block`: the last run passed;
- `run`: run again.

It exits 0. It exits 5 with cleanup outstanding, or with an attempt left open by a runner that is gone ("reconcile needed": the host may still be held). It exits 2 when the journal cannot be read.
