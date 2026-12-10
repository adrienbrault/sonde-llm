# Session corpus: the schema for adapters

A session corpus is a recorded agent workload, one turn per JSONL line (one line per model request), under the schema `sonde-llm/session-replay-corpus/v1`. An adapter outside sonde-llm writes it from its own transcripts and logs; sonde-llm never opens those sources. `sonde-llm session check CORPUS` validates a corpus offline and writes a shareable summary. Every later session reader (workload weights, [`session weights`](session-weights.md); the calibration/evaluation split and KL export, [`session split`](session-split.md); frozen and live replay, [`replay run`](replay.md)) goes through the same validator, so a corpus that fails `session check` reaches no server. The file is UTF-8 without a byte-order mark, and integers stay within 64 bits. The design behind it is [replay-followup.md](replay-followup.md).

## Tiers

Every line carries `text_tier`, and a corpus holds one tier: two tiers in one file are refused.

- `raw`: the real text. The file is private. It may be written only into a directory that holds a `.sonde-private` marker file, and is sent only to the endpoint of the profile a replay names.
- `synthetic`: generated text for public fixtures and tests. It is held to the owner's `--deny-file` patterns.

`sonde-llm hygiene` flags a tree that holds a `.sonde-private` marker, and any line that labels its `text_tier` as raw in JSON, in plain or gzip files. Schema strings, such as the one above, are not flagged.

Credential shapes (private keys, cloud, GitHub, Hugging Face, Slack and API tokens, bearer headers, JSON web tokens; the regexes are `SECRET_PATTERNS` in `src/hygiene.rs`) fail `session check` on both tiers, whatever the caller passes: the adapter redacts them with the same set. The deny file is a hard gate on the synthetic tier only, because a raw corpus holds the owner's words by definition.

## Line fields

| Field | Required | Meaning |
|---|---|---|
| `schema` | yes | `sonde-llm/session-replay-corpus/v1`. |
| `text_tier` | yes | `raw` or `synthetic`, the same on every line. |
| `session_id` | yes | Non-empty. Never written to a shareable output. |
| `turn_index` | yes | An integer, strictly increasing within a session in file order. Gaps are allowed. Sessions may interleave. |
| `source_kind` | yes | The workload kind, such as `personal` or `trial`: lowercase letters, digits, `_` and `-`, 32 characters at most, starting with a letter. It is a public label: the summary prints it when its cell passes the floor. A kind is never a person, client, project or host name; the summary is held to the deny file only when `--deny-file` is given. |
| `serving_key` | yes | The engine and build that served this turn, per turn rather than per session, or `unknown`: letters, digits and `._:+-`, 128 characters at most. `unknown` never equals another session's `unknown`, so readers that compute overlap keep each unknown session apart. The summary numbers keys rather than printing them. |
| `lineage` | no | Links to other sessions in the corpus: `[{"kind": "parent" \| "resume" \| "fork" \| "compact", "session_id": ...}]`. The same on every line of a session, with at most one link: a session has one origin. Every target must exist and differ from the session itself, and the links, of any kind, form no cycle: a link points back in time. A session whose origin is a `parent` is a sub-agent. A compaction may start a new session linked with `compact`, or stay in the session, where it counts as rewritten history only if the first message is stable (see history classes). The connected components over all links are the lineage groups. |
| `messages` | yes | The chat history sent, as OpenAI messages, each with a `role`; reasoning a client resends stays in its assistant message's `reasoning_content`. Strip transport-only markers that move between turns, such as cache breakpoints: otherwise no turn extends the one before it. |
| `messages_source` | yes | `as_sent`, or `reconstructed` when the adapter rebuilt part of it, such as a system prompt the transcript left out. |
| `request` | no | The request options as sent: sampler, thinking settings, `tools`, `tool_choice` and so on. Absent or an object, never null, as `check --replay --recorded` reads it. |
| `request_source` | yes | `as_sent` or `reconstructed`, as for messages. |
| `expect` | no | Evidence for a smoke check, as `check --replay --recorded` reads it; absent or an object, never null. Never a speed comparison. |
| `budget` | yes | `{"cap", "frozen"}`, each an integer or null. `cap` is the client's recorded output limit, at least 1. `frozen` is the recorded output-token count that frozen replay forces: it must not exceed `cap`, and equals `recorded.output_tokens` whenever both are known, whatever the count's provenance, so replay forces the count that weights read. |
| `images` | no | `[{"sha256": "sha256:<64 lowercase hex>", "private_ref": ...}]`, never image bytes. `private_ref` names a file under the private directory for a raw-tier replay. A message part `{"type": "image_url", "image_url": {"url": "sha256:<hex>"}}` places an image ([replay](replay.md#images)). |
| `corpus_request_sha256` | yes | `sha256:` + hex SHA-256 of the canonical JSON of `{"messages", "request", "budget": {"cap", "frozen"}, "images": [sha256, ...]}`. The canonical JSON has sorted keys, compact separators, UTF-8 and floats as Python's `repr`, so it equals Python's `json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`. Reserializing a line keeps the hash, and any change to a covered field moves it. `session check` recomputes it and refuses a stale one. |
| `recorded` | yes | What the source recorded; see below. |

A line whose `request` uses only the ten keys `check --replay --recorded` reads (`max_tokens`, `max_completion_tokens`, `temperature`, `reasoning_effort`, `chat_template_kwargs`, `thinking_token_budget`, `reasoning_budget_tokens`, `tools`, `tool_choice`, `parallel_tool_calls`) runs there unchanged. A line that keeps another field, such as `top_p`, is replay-only. Any other top-level key is refused.

## `recorded`

| Field | Meaning |
|---|---|
| `submit_s`, `ttft_s`, `end_s` | Seconds from one origin common to the corpus (by convention the earliest submit; not checked), so overlap within and across sessions can be computed. Each is non-negative, and they are in order. |
| `input_tokens` | The **whole prompt**, cache reads and cache writes included. |
| `cached_input_tokens` | Prompt tokens read from a cache. Above `input_tokens` is refused. |
| `cache_write_tokens` | Optional: prompt tokens written to a cache. Reads plus writes above `input_tokens` is refused. |
| `output_tokens` | All completion tokens, thinking and tool calls included. |
| `class_tokens` | `{"thinking", "prose", "code", "tool"}`: the output split by class, summing to at most `output_tokens`. |
| `finish_reason` | `stop`, `length`, `tool_calls`, `content_filter`, `interrupted` or null. |
| `streamed_copies_dropped` | The streamed copies of this request that the adapter collapsed into the last complete one. Default 0. |
| `provenance` | One entry per field above, from `submit_s` to `class_tokens`: `source_usage`, `tokenizer`, `estimated` or `missing`. |

**Missing is null, never 0.** A field with a value needs a provenance other than `missing`. A null or absent field has provenance `missing` or none. A 0 labelled `missing` is refused.

## What `session check` refuses and what it counts

An error names the line and the field, never a value: a corpus holds private text. All problems are listed, the command exits 2, and nothing is written.

Refused:
- an unknown or malformed field;
- a credential shape, on either tier;
- a deny-file pattern, on the synthetic tier;
- two tiers in one corpus;
- a turn index not above the session's previous one;
- a null `request` or `expect`;
- lineage that varies within a session, an unresolved link, two origins or a cycle of links;
- `frozen` above `cap`, or unequal to `output_tokens`;
- class tokens above `output_tokens`;
- cached tokens above input;
- a value labelled `missing`;
- a stale `corpus_request_sha256`.

Counted, and kept:
- **History classes.** Each turn is compared with the earlier turns of its session. The same messages as an earlier turn: a retry of the latest such turn. Else, when some earlier turns' messages are followed here by at least one more message: it extends the one with the longest messages (the latest of equals), whose index replay's append preparation uses. Else, when an earlier turn has the same first message: rewritten history (compaction or an edit). Else unrelated: a helper or side request inside the session. A main turn after a helper, even one that repeats the opening, still extends the longest main turn before it. The class keys on the first message: a client without a stable first message (no system prompt, or one that changes between turns) gets its in-session compactions counted as unrelated, so such a client starts a new session with a `compact` link instead. Replay relies only on the extended turn; rewritten and unrelated turns are both prepared cold.
- **Reconstructed messages and requests.**
- **Rendered-size mismatches.** The offline estimate of the prompt is the canonical JSON bytes of `messages` and `request.tools` divided by 4, rounded up. It reads no tokenizer, counts no image tokens (so an image turn can count as a mismatch) and is labelled an estimate. A line counts when that estimate is below 0.5× or above 2× `recorded.input_tokens`.
- **Replay-only lines.**
- **Streamed copies dropped, usage-less turns** (neither input nor output from the source's usage), **sub-agent turns and interrupted turns.**

## The summary

`sonde-llm/session-summary/v1` is shareable: typed, aggregates only, and with no session or turn ID, text, tool name or path.

| Field | Meaning |
|---|---|
| `corpus_tier` | `raw` or `synthetic`, a closed label. The raw-tier line rule of `hygiene` is keyed on `text_tier` and passes it, rightly: the summary holds no text. |
| `floor` | `min_turns` 5 and `min_lineage_groups` 3. In each partition (and for provenance, in each field), a cell with fewer turns or fewer distinct lineage groups folds into `other`; while `other` is non-empty and still under the floor, the smallest named cell folds in too. So no written cell, and no total minus the written cells, describes fewer turns or groups than the floor. Token sums appear only in `totals` and `by_kind`; every other partition carries counts only. Cells of two partitions can nest (every turn of one serving key may share one kind), and subtracting one's token sums from the other's would recover turns under the floor; with one token partition, the only difference left is `totals` minus `by_kind` cells, which is itself floored. |
| `turns` | The corpus's turn count, always written. |
| `rendered_size` | The estimator and its bounds, as above. |
| `totals` | `turns`, `sessions`, `lineage_groups` and the sums of `input_tokens`, `cached_input_tokens`, `cache_write_tokens` and `output_tokens`. Null values add nothing to these sums: the provenance cells count them. A corpus under the floor as a whole writes `totals` as null and every partition empty: its turn count, timing coverage and reasons only. |
| `by_kind` | The same cell per `source_kind`, floored: the one partition with token sums. |
| `by_serving_key` | Per serving key, as `serving_<n>` numbered in sorted key order, or `unknown`, floored: `turns`, `sessions` and `lineage_groups` only. |
| `by_provenance` | Per `<field>.<provenance>`, such as `input_tokens.missing`, floored per field, the remainder `<field>.other`: counts only, as for serving keys. |
| `timing` | The turns that carry `submit_s`, `ttft_s`, `end_s`, and all three. |
| `reasons` | One count per reconciliation reason: `streamed_copies_dropped` (a sum of copies), and `usage_less`, `sub_agent`, `interrupted`, `history_rewritten`, `history_retry`, `history_unrelated`, `messages_reconstructed`, `request_reconstructed`, `rendered_size_mismatch` and `replay_only` (turns). An import compares them with its own counts field by field. |

Before the summary is written or printed, its decoded strings, its keys and its serialized lines are scanned with the credential rules, the raw-tier rule and the deny file. On a hit nothing is written, and the command exits 1, naming the rule.

Exit codes:
- 0: the corpus is valid;
- 1: the summary was refused, or could not be written (an I/O error, as for `kl` and `score`);
- 2: the corpus or the deny file is invalid.

The command is offline and opens no socket. Two runs on one corpus write the same bytes.

## Example line

A synthetic line from `tests/fixtures/session/corpus.jsonl`, shown indented. In the corpus it is one compact line.

```json
{
  "schema": "sonde-llm/session-replay-corpus/v1",
  "text_tier": "synthetic",
  "session_id": "sid-0",
  "turn_index": 0,
  "source_kind": "personal",
  "serving_key": "eng-a",
  "lineage": [],
  "messages": [
    {"role": "system", "content": "fjord kestrel juniper fjord fjord birch heron garnet cobalt indigo indigo lumen"},
    {"role": "user", "content": "onyx ember amber ember garnet ember heron birch"}
  ],
  "messages_source": "as_sent",
  "request": {"max_tokens": 256, "temperature": 0.5},
  "request_source": "as_sent",
  "budget": {"cap": 256, "frozen": 40},
  "images": [],
  "recorded": {
    "submit_s": 0.0, "ttft_s": 0.25, "end_s": 1.5,
    "input_tokens": 49, "cached_input_tokens": 0, "output_tokens": 40,
    "class_tokens": {"thinking": 0, "prose": 40, "code": 0, "tool": 0},
    "finish_reason": "stop",
    "streamed_copies_dropped": 0,
    "provenance": {
      "submit_s": "source_usage", "ttft_s": "source_usage", "end_s": "source_usage",
      "input_tokens": "source_usage", "cached_input_tokens": "source_usage", "output_tokens": "source_usage",
      "class_tokens": "estimated"
    }
  },
  "corpus_request_sha256": "sha256:1af2d28733f026f044ae694252a4ccd35421d6a67a9217e7b423aaeb664544ee"
}
```

The fixture's text comes from a generator keyed by session and message position, never by content (`tests/session_corpus.rs`); `SONDE_BLESS=1` regenerates it.
