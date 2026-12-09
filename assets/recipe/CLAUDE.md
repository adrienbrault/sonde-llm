# Working agreement: {{name}}

Read this agreement before changing the repository. `AGENTS.md` is a symlink to this file.

## Scope

_To write: what this repository holds and the box it serves on._

## Visibility

This repository is public: treat every file and every commit as published.

- Stage explicit paths only; never `git add .` or `git add -A`.
- Keep host paths, private hostnames and addresses, credentials, machine identifiers, session links and assistant attribution out of files and commit messages.
- `scripts/host.env` is local and ignored by git; `scripts/host.env.example` documents its keys.
- Keep `LICENSE` (MIT for original work) and `THIRD_PARTY.md`. Credit every patch, kernel and idea with its origin, commit and licence in the change that introduces it.
- Every file under `patches/` and `docker/` carries an `SPDX-License-Identifier` header in its first 10 lines, or is listed by path with its SPDX expression in `SOURCE-INVENTORY.json` or a `THIRD_PARTY.md` row, with its upstream and full commit hash when taken from elsewhere (an inventory entry with neither is one original file that cannot carry a comment); `sonde-llm recipe lint` checks it.

## README

- The section order is fixed: recipe card, one line on the repository, **Goal** with its Model, Engine, Window and KV pool, and Enabled features bullets, `## Numbers` (charts, `### Quality against BF16`, `### Serving checks and probes`), `## Quick start`, `## Changes, configs, and patches applied` (newest first), `## Progression across served configurations` (newest first), `## Hardware`, `## Method, caveats and repository map` (ending with the licence line).
- Every section except the changes and the progression describes only the current release. Every served flag and environment variable, with its reason, and how the model, KV pool and slots fit in memory, go in `docs/CONFIGURATION.md`; rebuilding or switching the checkpoint goes in `docs/CHECKPOINT.md`.
- The `sonde-llm:card`, `sonde-llm:numbers` and `sonde-llm:progression` blocks are generated. Update them with `sonde-llm render --receipt <receipt.json> --out docs/img --readme README.md --history-dir <results>`, never by hand; it refuses a receipt of another variant than the README's and a receipt that is not publishable.
- Report the per-stream decode rate and a measured decode aggregate (the sum of concurrent streams' rates); never multiply a per-stream figure by the concurrency. Report time to first token separately.

## Prose

- `sonde-llm recipe lint` passes before every commit: plain declarative prose (no evaluative or promotional words, exclamation marks or questions in running text), recipe card images named by their sha256, no card image the README no longer shows, well-formed managed blocks, README link text without backticks (bold a headline number instead), and no scaffold text left to write.
- A line that must keep a flagged word (a quoted error string, a proper name) carries `prose-ok: <reason>`.
- Every performance number carries its UTC date, workload, concurrency and configuration.
- A paragraph occupies one source line.

## Image

`Dockerfile` follows sonde-llm's recipe image layout: the base pinned by digest, slow layers first and patches last, every patch asserting it applied, the engine proven at build time, one stage per release with the served release last.
