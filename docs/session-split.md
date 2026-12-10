# Session split and export: KL prompts and calibration text from a session corpus

A [session corpus](session-corpus.md) can feed the `kl` chain and a quantizer's calibration set without the two seeing the same text. `session split` assigns every lineage group to a calibration or an evaluation side. `session export` then writes KL prompts from the evaluation side only and calibration text from the calibration side only. The `kl` commands sample and score those prompts, carrying the corpus's text tier. `session kl-coverage` sums the result per category. Every step is offline except `kl sample`, `kl record` and `kl score`, and every corpus reader goes through the `session check` validator.

```sh
sonde-llm session split corpus.jsonl --seed s1 --holdout 0.3 --private-dir lab --json-out split-summary.json
sonde-llm session export corpus.jsonl --split lab/split.json --per-class 50 --seed s1 --private-dir lab
sonde-llm kl sample --base-url http://127.0.0.1:8000/v1 --prompts lab/kl-prompts.json --out lab/corpus.json
sonde-llm kl record --base-url http://127.0.0.1:8000/v1 --corpus lab/corpus.json --out lab/ref.json
sonde-llm kl score --ref lab/ref.json --corpus lab/corpus.json --base-url http://127.0.0.1:8001/v1 --json-out lab/kl.json
sonde-llm session kl-coverage lab/kl.json --sampled lab/corpus.json --id-map lab/id-map.json --out lab
```

`lab` is a directory that holds a `.sonde-private` marker file.

## The text tier through the `kl` chain

The prompts manifest, the sampled corpus, the record, the export bundle, the comparison report and a receipt's KL summary each take an optional top-level `text_tier`, `raw` or `synthetic`. Absent means public, and then nothing is written for it, so a file of the built-in corpus or of a hand-written manifest is the same bytes as before the field existed.

The tier is bound where a hash can bind it:
- **Manifest entries.** Each entry of a tiered manifest repeats the tier. `kl sample` refuses an entry whose tier is not the manifest's, and a build that predates the tier refuses the entry as an unknown field.
- **The corpus hash.** A tiered corpus's `corpus_sha256` is the sha256 of `[items hash, tier]`, and records and bundles carry that hash. A corpus copy without its tier fails its hash at `kl record`, `kl export` and `kl score`, in this build and in older ones. Public hashes are unchanged.
- **The bundle.** `bundle_sha256` covers the tier too.
- **Records.** A record has no hash of its own: two records both stripped of their tier compare as public.

| Command | Takes the tier from | Writes it into |
|---|---|---|
| `kl sample` | the `--prompts` manifest | the sampled corpus |
| `kl record` | the `--corpus` (the built-in corpus is public) | the record |
| `kl export` | the record and its corpus | the bundle, under `bundle_sha256` |
| `kl compare` | the two records | the comparison report |
| `kl score` | the reference record and its corpus | the candidate record and the report |
| `bench --kl-report` | the report | the receipt's KL summary |
| `verdict --kl-report` | the report | its `fidelity` block |
| `scripts/kl_score.py` | the bundle | its candidate record and score |

Two inputs whose tiers differ are refused (exit 2), a public one against a private one included.

On the raw tier:
1. **Marked directories.** Every file of the chain, and a `kl table` of raw-tier reports, goes into a directory holding the marker. A path elsewhere is refused (exit 2) before any request is sent, and the error names the flag, not the path. A link in that directory is refused too.
2. **No token text in a comparison.** The comparison names tokens by ID (`#123`), in its JSON and on the console. It omits `worst[].context`, and its errors name tokens by ID too. Positions, IDs and probabilities remain.
3. **A quiet console.** The `kl` commands name the file they wrote by its flag (`the --out file`) and print no corpus hash, and their errors name no corpus hash. `kl table` prints a count only.
4. **Keyed corpus hash on a receipt.** `bench --kl-report` reads a raw-tier report only from a marked directory, and keeps `text_tier` on the receipt. It replaces `corpus_sha256` with `hmac-sha256:<hex>`, its HMAC-SHA256 under a salt drawn at attach time. The salt and the hash it keys are kept beside the report, in `kl-attach-<first 16 hex>.json`.

KL measured on a private corpus is lab-only: no reader can reproduce it without the corpus, so it never goes on a public page. The commands that render KL for publication enforce this:
- **Receipts.** A receipt carrying a raw-tier KL report is not publishable, so `render --readme` refuses it without `--allow-unpublishable`.
- **Rendered rows.** `render` (the README's numbers block and `recipe.md`) shows a raw-tier report's row as `lab-only (raw tier)`, without its numbers.
- **`kl table`.** Raw-tier reports with public ones exit 2. Raw-tier reports alone give a table whose JSON and Markdown carry the tier. Their corpus hashes are keyed under a salt drawn per table and kept nowhere, so the table groups by corpus and names none.
- **History chart.** `history --chart-spec` refuses a pinned raw-tier KL report.
- **Verdict.** The fidelity line reads `raw tier, lab-only`.

`sonde-llm hygiene` flags any line that labels its `text_tier` as raw. It reads gzip files inflated, as far as they inflate when truncated, with an archive's NUL bytes read as line breaks, so a `.tar.gz` is read too. A file that inflates past 256 MiB is a hit of its own. Hygiene therefore flags every raw-tier file of the chain, a `.json.gz` record, a receipt with a raw-tier attachment and a raw-tier `kl table`. It does not read a `.zip`. A recipe card may publish `bundle.json` only when it carries no raw tier.

**`content_synthetic`.** KL measured on the synthetic tier measures generated text. It is never reported as workload fidelity, and it never decides a workload question; `kl-coverage.json` marks it. The kernel `PASS` gate of `verdict --kl-report` is unchanged. It reads a report's overall KL and top-1 on every tier, as it always has on the built-in corpus, which is synthetic too.

## `session split`

`session split CORPUS --seed S --holdout F --private-dir D [--single-group calibration|evaluation] [--json-out SUMMARY] [--deny-file F]`

- **Groups and strata.** Lineage groups are the connected components of the sessions over every lineage link. A group's stratum is its kinds, joined by `+`. Within a stratum, groups are ordered by sha256 of the seed and the group's first session ID. The first `round(F × n)` of them, at least one and at most n − 1, go to evaluation, the rest to calibration.
- **One group.** A stratum of one group needs `--single-group` to say which side it goes to.
- **Shared text is refused.** Two things may not appear on both sides: a `corpus_request_sha256`, and a non-system message of 64 or more estimated tokens. A message is compared without its call IDs (`tool_call_id`, `tool_calls[].id`), which a client draws per session, so one tool output read in two sessions is shared text. The estimate is `session check`'s: canonical JSON bytes / 4, rounded up. The error counts both and names the first pair of lines.
- **Shared by design.** System messages and tool definitions are allowed on both sides, and `shared_by_both_sides` counts the distinct ones that are. Only the role `system` counts as a system message: a long `developer` message on both sides is refused.

`split.json` (`sonde-llm/session-split/v1`) is private and written only into `D`:

| Field | Meaning |
|---|---|
| `text_tier` | The corpus's tier. |
| `corpus_sha256` | sha256 of the corpus file's bytes: `session export` reads that file only. |
| `seed`, `holdout`, `single_group` | As given. |
| `shared_by_both_sides` | `system_messages` and `tool_definitions`, as above. |
| `groups` | Per group: `side`, `stratum`, `key` (the sha256 that ordered it) and `sessions`. |

`sonde-llm/session-split-summary/v1` is shareable. It is printed, and written to `--json-out` when given. It holds `corpus_tier`, the floor, `holdout`, `shared_by_both_sides`, and per side `totals` and `by_kind`. These are counts of turns, sessions and lineage groups, with no ID or token sum. Each side is floored as the corpus summary is: a kind under 5 turns or 3 lineage groups folds into `other`, and a side under the floor as a whole writes `totals` null. The summary is scanned before anything is written, as `session check`'s is.

Exit codes:
- 0: written;
- 1: the summary matched a hygiene rule (nothing written), or a write failed;
- 2: an invalid corpus or deny file, a private directory without its marker, a stratum of one group without `--single-group`, a holdout outside (0, 1), or text on both sides.

## `session export`

`session export CORPUS --split SPLIT --per-class N --seed S --private-dir D [--deny-file F]`

- **Category.** Each turn's category is its recorded turn's dominant class, from `recorded.class_tokens`: `reasoning` (thinking), `code`, `prose` or `tool-syntax` (tool). A tie goes to `tool-syntax`, then `code`, `reasoning`, `prose`. The files label it `recorded_class`: it describes the recorded turn, not the completion `kl sample` will draw. A thinking reference can spend most of a `tool-syntax` entry reasoning, so `kl-coverage` counts the disagreements.
- **Left out.** Two kinds of turn are left out and counted: a turn with images (no image bytes reach `kl sample`), and one without class tokens.
- **The split is checked.** `session split` is deterministic, so export recomputes the split from the corpus and the split's recorded seed, holdout and single-group side. It refuses a `split.json` that differs, such as one edited to move a session away from its lineage group.
- **Selection.** Per side and category, up to N turns are taken, in sha256 order of the seed, session ID and turn index. A `corpus_request_sha256` is taken once per side, whatever its category.
- **Opaque IDs.** Every entry's ID is `t` and 24 hex digits of HMAC-SHA256 over its session and turn index. The salt is drawn fresh for each export and kept nowhere, so two exports share no ID. `id-map.json` maps each ID back.

It writes three private files into `D`, all three or none:

- **`kl-prompts.json`**: a `sonde-llm/kl-prompts/v1` manifest of the evaluation side only, with the corpus's `text_tier` and `category_source: recorded_class`. Each entry carries the tier, the turn's `messages` and its request's `tools`, and `max_tokens` from `budget.frozen` when that is at least 1. The rest of the request goes into `extra_body`, except the keys `kl sample` sets itself (`model`, `messages`, `max_tokens`, `max_completion_tokens`, `n`, `seed`, `stream`, `return_token_ids`, `add_generation_prompt`, `prompt`). Those are stripped, and counted per key. The manifest is checked as `kl sample` reads it before it is written.
- **`calibration.jsonl`**: the calibration side only, one entry per line. Each line holds `text_tier`, `id`, `category`, `messages`, and `tools` when the request had them. The tier is on every line, so hygiene flags a raw-tier copy wherever it lands.
- **`id-map.json`** (`sonde-llm/session-id-map/v1`): `text_tier`, `category_source`, the `stripped` and `excluded` counts, and per entry its `id`, `side`, `recorded_class`, `group` (the split's key), `session_id` and `turn_index`.

The console prints counts per side and category, the stripped keys and the turns left out, and no ID.

Exit codes:
- 0: written;
- 1: a write failed (none of the three is left);
- 2: an invalid corpus, deny file or split, a split of another corpus or tier, a split that is not the one `session split` gives, `--per-class 0`, no evaluation entry, or a private directory without its marker.

## `session kl-coverage`

`session kl-coverage REPORT --sampled CORPUS --id-map MAP --out D`

It reads a `kl compare` or `kl score` report of the corpus `kl sample` drew from an export's `kl-prompts.json`, that corpus, and the export's `id-map.json`. The map supplies each entry's lineage group, which the floor needs and the report does not hold. It writes `kl-coverage.json` (`sonde-llm/kl-coverage/v1`) into `D`, which must hold the marker. The file is a lab file: typed and floored like a shareable one, and carrying `text_tier`.

| Field | Meaning |
|---|---|
| `text_tier`, `content_synthetic` | The inputs' tier; `content_synthetic` is true on the synthetic tier. |
| `category_source` | `recorded_class`. |
| `floor` | 5 entries and 3 lineage groups. A category under it folds into `other`, and named categories follow until `other` passes. |
| `categories` | Per category: `entries`, `lineage_groups`, `positions`, `mean_kl` and `top1_agreement` (weighted by positions; null without positions), and `finish_disagreements`. That last field counts a `tool-syntax` entry whose sampled completion did not finish `tool_calls`, and any other entry whose completion did. |

Per-position class splits are not measured. Tool correctness is a behavioural check, never a KL figure.

Exit codes:
- 0: written;
- 1: a write failed;
- 2: inputs of different tiers, a report of another corpus, an item that is not an evaluation entry of the map, a category outside the four, or a directory without its marker.
