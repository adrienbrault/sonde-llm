# Third-party components

Every component this recipe builds on, with its source, upstream commit and licence. A change that introduces a component adds its row.

A file under `patches/` or `docker/` taken from elsewhere is listed by its repository-relative path in backticks (a path ending in `/` covers every file below it), with its upstream commit (the full 40- or 64-hex hash) in one column and its SPDX expression in the licence column, here or in `SOURCE-INVENTORY.json`. An original file that cannot carry a comment (JSON, binary data) is listed in `SOURCE-INVENTORY.json` with its SPDX expression and neither upstream nor commit, one entry per file. `sonde-llm recipe lint` checks that every file there carries an `SPDX-License-Identifier` header or such a listing.

| Component | Source | Commit | Licence (SPDX) |
| --- | --- | --- | --- |
| Engine image | `{{engine_image}}` | _To write: image digest_ | _To write: SPDX expression_ |
| Model | _To write: checkpoint repository_ | _To write: revision commit_ | _To write: SPDX expression_ |
