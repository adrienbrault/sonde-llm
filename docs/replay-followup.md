# Frozen-turn replay for serving screens (follow-up design)

Status: the corpus schema and `session check` are implemented ([session-corpus.md](session-corpus.md), which
supersedes the provisional field list below), and so are frozen replay, live replay, the steady cohort and
`replay pair` ([replay.md](replay.md)). Recorded 2026-12-10 after a serving screen exposed the
need for a reusable, sanitized session corpus that can be replayed as fixed work. This is separate from
`check --replay`'s synthetic session and from `identity`/`measure`'s built-in prompts.

**Coordination:** the current native MTP screen freezes its binary for both arms. That pin is screen-local: it does
not block independent offline Sonde replay design or development in scope. A tested upgrade is announced for a
subsequent comparison, with its build identity and receipt evidence, not injected into an in-flight screen.

## Goal

Replay turns from a sanitized, recorded session corpus so a later serving screen measures the same inputs and the
same output budget, while keeping the raw corpus private. Two modes share one corpus and one per-turn schema but are
never compared with each other:

- **Frozen-turn replay** — each turn is replayed independently from the corpus history. The exact input sent and its
  hash are fixed, the output budget is fixed, and the turn is a repeatable decode screen. Missing or partial evidence
  is missing, never zero.
- **Live end-to-end** — one free-running session: each generated turn feeds the next. This measures real session
  behavior, cache classes and tool flow. Its later inputs contain fresh model output, so it is not a fixed-work screen
  and must not be presented as one.

## Corpus (private input)

A versioned private file, provisionally `sonde-llm/session-replay-corpus/v1`, one turn per record:

```text
schema, source_label, turn_id, messages, request, images?, expect?, max_tokens, max_completion_tokens?
```

- `messages`/`request` are the turn's exact chat history and request options; image parts carry a content hash, not
  raw image bytes. `expect` is optional evidence for a live smoke check, never a speed comparison.
- The corpus is sanitized before it reaches Sonde. Sanitization replaces private text/tool values while preserving
  structure and the token budget; the raw source is never copied into a receipt, chart or public fixture. The
  corpus's own sha256 is recorded; the sanitizer's provenance is outside the public artifacts.
- Validation: known schema, non-empty turn ids, monotonically ordered turns, no duplicate ids, finite positive
  budgets, request fields the backend accepts, and no secret/private-pattern hits in the sanitized bytes. Invalid
  corpus is an input error, never a skipped turn.
- Public examples use synthetic histories and synthetic tool results only.

## Per-turn pins

Each frozen turn records, before any request:

- `request_sha256` — canonical JSON of the exact sanitized request (messages, tools, request fields, image content
  hashes). This is the stable per-turn input hash: reserialization, turn order or budget changes move it.
- `budget` — the exact `max_tokens` (or `max_completion_tokens`) and the request's length field/`ignore_eos` setup.
  A budget mismatch invalidates the turn.
- `input_token_sha256` and `forced_tokens` — only when the backend supplies a complete prompt tokenization and accepts
  token-ID prompt input. The token hash covers the exact prompt IDs after the backend's template, with the
  tokenizer/template identity recorded; a short or missing ID list is not exact.
- `input_evidence` — `token_ids` or `text`; `exact_input` is true only for a complete token-ID input. A text fallback
  is a valid measurement, but its input hash identifies rendered text, not a cross-backend token sequence.

## Modes

### Frozen-turn replay

- The turn's input is the corpus history up to that turn, including recorded assistant/tool results, so a turn can be
  replayed alone without a preceding live session.
- Send the exact token IDs when the backend supports token-ID prompts and the tokenization is complete; otherwise
  send the rendered text and set `exact_input: false`. The mode is selected once by capability negotiation, not by
  guessing from an error body: a refused capability is recorded as unsupported, not silently retried as exact.
- The output budget is fixed. The screen requests that budget through the profile's length mechanism
  (`length_field`, `ignore_eos`, or `min_tokens`); a completion that stops short is marked `early_stop` and is
  missing fixed work, not a full-budget sample.
- The generated output is free-running; exact forcing applies to the **input**, never to the model's output. This is
  what makes the turn repeatable while still measuring real decode.
- Each turn emits one run record keyed by `turn_id`, `request_sha256`, `budget`, `exact_input` and evidence. A later
  paired screen can compare only records with the same corpus sha, turn set and budgets.
- Default screen execution is cold; an optional warm/cold control reuses the same prefix deliberately and records
  both, as `measure` does. A screen never mixes cold and warm runs silently.

### Live end-to-end

- Run the corpus's sessions in order, sending each generated response into the next turn. Do not apply frozen input
  hashes to later turns: their inputs contain fresh output.
- Record per-turn actual metrics, cache classes and tool behavior; label the run `live` and `not_fixed_work`. It is
  evidence about a session, not a turnaround comparison.
- Live and frozen records are not joined, paired or ranked in one table.

## Exact-token accounting

When the backend supports exact input:

- Count `forced_tokens`, `total_input_tokens` and `forced_fraction`.
- `exact_input: true` requires every prompt token to be forced: a partial prompt, an untemplated text fallback, or a
  tokenizer that cannot reproduce the recorded history is `exact_input: false` with the reason.
- Record the tokenizer identity and template hash on the turn, and on the run. Two records with different tokenizer
  or template identities do not compare as the same input.
- The receipt and console state `input: token_ids (N forced)`, `input: text (exact unavailable)` or
  `input: partial (N/M forced; not exact)`. No row passes as exact by implication.

## Run record (private corpus, public-safe projection)

A versioned run record, provisionally `sonde-llm/session-replay-run/v1`, holds only:

- `corpus_sha256`, mode (`frozen`/`live`), tool build, profile hash and the runner's declared turn set.
- Per turn: `turn_id`, `request_sha256`, optional `input_token_sha256`, `budget`, `input_evidence`,
  `forced_fraction`, `exact_input`, prompt/generated token counts, TTFT, per-stream decode, finish reason and
  missing/early-stop markers.
- No raw messages, tool arguments, image bytes, local paths or source labels in the public projection. A private
  sidecar may keep paths for the owner; it is never copied into a recipe or chart.

## CLI sketch (names provisional)

```sh
sonde-llm replay corpus.jsonl --mode frozen --profile profile.yaml --receipt-out replay.json
sonde-llm replay corpus.jsonl --mode live   --profile profile.yaml --receipt-out live.json
```

`--mode frozen|live` is mandatory. `--force-input-tokens auto|require|never` controls exact token forcing:
`auto` uses token IDs only after a successful capability/tokenization probe, `require` refuses the run when exact
input is unavailable, and `never` always uses rendered text. Budgets come from the corpus, never from a flag that
can silently disagree with it; a flag that changes the corpus budget is an input error.

## Acceptance checks

- A corpus version has one deterministic `corpus_sha256`; reserializing it does not change per-turn
  `request_sha256`, while changing a message, request field, image hash or budget does.
- `exact_input: true` only with complete token IDs and a matching tokenizer/template; unsupported token forcing falls
  back to text with explicit accounting, or refuses under `require`.
- Early-stop, error, preempted and missing-token turns are gaps/missing evidence; they never count as full-budget
  fixed work.
- Live records never compare with frozen records; mixed corpus hashes, turn sets or budgets are refused.
- Synthetic fixtures exercise multi-turn history, a tool result, an image-hash turn, a budget mismatch, a forced and
  a text-only path, and a sanitizer test that proves no private sentinel reaches the public projection.
- Raw messages and paths are absent from receipts, charts, logs and README artifacts.

## Non-goals

- Recording sessions, collecting prompts in public, or promising sanitization of arbitrary secrets.
- Using frozen forcing to fabricate model output; only the input prompt is forced.
- Host, GPU or serving-configuration changes.
