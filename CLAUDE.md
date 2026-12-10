# sonde-llm agent instructions

`AGENTS.md` is a symlink to this file. sonde-llm qualifies OpenAI-compatible LLM servers: `init` writes a Day-0 starter launcher and profile, `preflight` reads a launcher and profile, `check` probes the listener (N01–N13), `cliff` loads it (N14–N16), `bench` writes `receipt.json`, `measure` writes one block of a speed comparison, `verdict` decides a comparison from blocks, `score` weighs a comparison's blocks by a private workload profile, `plan` plans a comparison offline before any GPU time (which cells a run can decide, its cost, its faults and one next action), `experiment` runs a saved plan through a host adapter, journaled and reconciled (`adapter-test`, which makes each of an adapter's itemized checks fail on its own with no lease; the `--pairs 0` adapter conformance run; blocks measured under the lease with a verdict look per pair, score, a shareable report and, with `--qualify`, qualification of an eligible candidate; and `status`), `identity` records greedy output token by token and names the first divergence between two records, `kl` scores a frozen corpus teacher-forced and measures a candidate's next-token distributions against a reference's, `boot-audit` reads a boot log into phase timings, the KV pool and flags, `render` turns receipts into charts and tables, `history` lists a results directory's receipts as one progression table, `recipe` scaffolds and lints a public recipe repository, `release` promotes one image digest, `session check` validates a session corpus offline and summarizes it, `session weights` derives a private workload profile and a shareable weights file from one, `session split` assigns its lineage groups to a calibration and an evaluation side, `session export` writes private KL prompts and calibration text from those sides, `session kl-coverage` floors their KL per category, `replay run --mode frozen` replays a session corpus as fixed work against one arm into a private run record, `replay run --mode live` runs its sessions on an arm's own replies (tool validity, divergence) into a private record that never pairs, `replay pair` joins two frozen run records offline into paired request-time ratios with coverage. `sonde-llm --help` is the command reference.

## Before every commit

Run `QC_DENY_FILE=<deny file> scripts/qc.sh` and commit only when it ends with `QC_OK`; the repository that hosts this package names its deny file in its own instructions. It runs, in order: `cargo fmt --check`, clippy with `-D warnings` on all targets and features, the lean (`--no-default-features`) and full feature builds, `cargo test`, and `sonde-llm hygiene` over the files and the commit messages that touched them. Without a deny file it ends with `QC_GENERIC_ONLY` instead. `QC_DOCKER=1` adds the image build and a `--help` run inside it.

Integration tests start mock servers on `127.0.0.1`; an environment that forbids loopback binding fails them with "Operation not permitted", which is the environment and not the code.

## Contract rules

- **Every finding names a need.** A new check gets a row in `needs.json` (the source of truth, with its `category`) and the matching section under that category in `NEEDS.md`; `tests/needs_registry.rs` and `every_row_maps_to_the_needs_registry` hold the three in step.
- **Incomplete coverage is WARN or FAIL, never PASS.** A probe emits exactly one row: a panic, timeout or cancelled stream becomes that row's FAIL or WARN through `check::run_probe`. A terminal completion means `finish_reason` in stop/length/tool_calls and not cancelled (`Completion::terminal_ok`).
- **Auto mode reports, profile mode enforces.** Without a profile, an absent capability is SKIP and a surprising one WARN (`Ctx::absent`, `Ctx::soft`); with a profile, a declared requirement that fails is FAIL.
- **Evidence beats declarations.** A count that only grew is weaker than token IDs that changed with the injected text; say which evidence a row used in its detail.

## Generic code, private profiles

The crate is meant to split into its own public repository unchanged. Hostnames, IPs, filesystem layouts, model names, launcher quirks and credentials belong in target profiles and deny files kept outside this directory; the code reads them as data. `sonde-llm hygiene --deny-file <file>` scans the package for the owner's private patterns, and the deny file lives with the private repository, never in here. Real launchers and recorded sessions are private: tests use synthetic fixtures under `tests/fixtures/`.

Secrets reach sonde-llm only as the name of an environment variable (`--api-key-env`). Redirects are refused and no proxy is used, so a key never leaves for another host. The launcher analyzer is inert: it never executes the script and reads branch inputs from `profile.env`, never from the process environment.

## Style

Rust 2024, `rustfmt.toml` (width 120). Prefer an established crate to hand-written parsing or maths (brush-parser for shell, monty for the Python judge, fancy-regex, num-rational). Comments say why in a line or two. Statistics go through `stats.rs` (nearest-rank percentiles).
