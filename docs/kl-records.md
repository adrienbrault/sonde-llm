# KL records: the schema for producers

`kl compare` reads any file in this shape, whoever wrote it. When an engine cannot go through `kl record` (it refuses prompt logprobs, say, and a reference forward pass scores its weights instead), the program that scores it writes one of these, and `kl compare` measures it against a reference exactly as it measures a record sonde wrote. Two records compare only when they cover the same corpus with the same tokenization: the same `corpus_sha256`, the same item ids, the same number of positions per item, and the same token at every position both name. The file is JSON, plain or gzip.

## Fields

| Field | Required | Meaning |
|---|---|---|
| `schema` | yes | `sonde-llm/kl/v1` (the pre-rename `serve-kit/kl/v1` still reads). Any other value is refused, exit 2. |
| `tool` | yes | `{"name": "...", "version": "..."}`: the program that wrote the file. |
| `created_utc` | yes | When the record was made, RFC 3339. |
| `model` | yes | The model as served or loaded. A different model on the two sides is noted, not refused. |
| `method` | yes | How the logprobs were obtained: `prompt_logprobs` or `echo` through a serving route, or the producer's own path (the same value as `producer.execution`, such as `reference-forward`). Different methods compare, with a note. |
| `corpus_sha256` | yes | The corpus: `kl record`'s frozen corpus hash, or the `corpus_sha256` of the `kl sample` corpus scored. |
| `top_logprobs` | yes | k, the alternatives kept at each position. A comparison uses the smaller k of the two records; `kl record` keeps 20 by default and at least 5 (top-5 agreement). |
| `items` | yes | One per corpus item: `{"id", "category", "positions"}`, ids as in the corpus. `category` names the per-category breakdown. |
| `label` | no | A short name for the arm or the boot. |
| `image_digest` | no | `sha256:<64 hex>` of the image scored. |
| `producer` | no | Who computed the logprobs and how; see below. |
| `text_tier` | no | `raw` or `synthetic`: the tier of the session corpus the scored corpus came from ([session split](session-split.md)). Absent: public. `kl compare` refuses two records of different tiers, and on the raw tier names tokens by ID only. A raw-tier record is private: write it only into a directory holding a `.sonde-private` marker. A tiered `corpus_sha256` covers the tier; a record has no hash of its own, so two records both stripped of it compare as public. |

Top-level keys outside this list are not read, and `kl compare` lists them in a note. Provenance goes under `producer`.

## Positions and alternatives

`positions` lists an item's scored tokens in order. Position *i* holds:

- `id` (integer) and `text` (string), at least one: token *i* itself. Tokenization is checked on them: when both records name a position's token (by id, else by text) and the two differ, the records do not compare (exit 2).
- `logprob`: the natural-log probability (nats) of token *i* given every token before it.
- `top`: the k most likely tokens at position *i* given every token before it, most likely first, each `{"id", "text", "logprob"}` with a natural-log `logprob`. Alternatives match by `id` when every alternative on both sides carries one, else by `text`.

The first position of a frozen-corpus item has no context: give its token only, without `logprob` or `top`. Any later position without `top` counts as uncovered and makes the comparison WARN. For a `kl sample` corpus, positions cover the completion tokens only; the prompt is their context.

## Producer

Every field is optional, and every key a producer adds under `producer` is kept as written: it travels into the comparison report as `reference_producer` or `candidate_producer`.

| Field | Meaning |
|---|---|
| `engine` | The software that computed the logprobs (`vllm`, `torch`, ...). `kl record` fills it with the model's `owned_by` on `/v1/models`. |
| `engine_version` | Its version. `kl record` reads `/version` when the server has one. |
| `execution` | How: `prompt_logprobs` or `echo` (teacher-forced through a serving route; `kl record` copies `method`), `reference-forward` (a forward pass outside the serving engine), or another path the producer names. |
| `checkpoint` | The weights scored: `org/repo@revision`, or a file's `sha256:...`. `kl record --checkpoint-id` sets it. `kl table` identifies a side by it before any label or `--arm` mapping, so boots of one checkpoint on one image and harness form one arm, and two checkpoints never merge. |
| `harness` | What drove the engine and how: device, batch size, activation route. |
| `caveats` | A list of strings: what the numbers do not cover. |

## Same-harness control

When the reference and the candidate differ in engine (both named) or in execution path, `kl compare` notes that the KL mixes engine and quantization differences. A same-harness control separates the two: the reference's own checkpoint scored the candidate's way (the same engine and execution path), compared against the same reference. Its KL is what the engine difference alone gives. Give both comparison reports to `kl table`. It reads a report as a control when its candidate's identity (the checkpoint its record names, else its label as `--arm` maps it, else its label) equals the reference's. The candidate's same-harness floor is the highest KL among the controls on its execution path and, if it names its engine, on that engine; a control by an unnamed engine does not count for a named one. Two arms whose harnesses differ at all (execution path or engine, an unnamed engine against a named one included) are ranked only when each one run otherwise than the reference, and both when they name two different engines, has such a floor, and only when the difference of their means exceeds it (as well as the boot and control spreads, see [comparing](comparing.md)).

## Minimal example

Two positions scored on one item, by an offline forward pass:

<!-- minimal-record -->
```json
{
  "schema": "sonde-llm/kl/v1",
  "tool": {"name": "my-forward", "version": "1"},
  "created_utc": "2026-01-01T00:00:00Z",
  "model": "org/model",
  "method": "reference-forward",
  "corpus_sha256": "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "top_logprobs": 2,
  "producer": {
    "engine": "torch",
    "execution": "reference-forward",
    "checkpoint": "org/model@0123abc",
    "harness": "one card, batch 1, bf16",
    "caveats": ["a reference forward pass, not the serving engine"]
  },
  "items": [
    {
      "id": "doc-0",
      "category": "prose",
      "positions": [
        {"id": 11},
        {"id": 42, "text": " the", "logprob": -0.4, "top": [{"id": 42, "text": " the", "logprob": -0.4}, {"id": 7, "text": " a", "logprob": -1.3}]},
        {"id": 99, "text": " end", "logprob": -2.1, "top": [{"id": 5, "text": " start", "logprob": -0.9}, {"id": 99, "text": " end", "logprob": -2.1}]}
      ]
    }
  ]
}
```

## Scoring a bundle outside sonde-llm

`kl export` bundles a reference so another program can score a candidate on the same token IDs (see [comparing](comparing.md), "Export for an outside scorer"). `scripts/kl_score.py` is such a program: Python 3.9+, standard library only, no sonde-llm install and no contact with the reference server.

```sh
python3 scripts/kl_score.py record  --bundle bundle.json --base-url http://HOST:PORT/v1 --model MODEL --out candidate.json
python3 scripts/kl_score.py compare --bundle bundle.json candidate.json --json-out score.json
```

`record` verifies the bundle first, then sends each item's `token_ids` to `/v1/completions` (`max_tokens` 1, `prompt_logprobs` k, greedy) and writes a `sonde-llm/kl/v1` candidate record: the same shape `kl record` writes, so `kl compare` reads it too. `compare` verifies the bundle again, checks the candidate's corpus, item ids, position counts and tokens, and writes `sonde-llm/kl-score/v1`: mean, p95 and max KL, top-1 and top-5 agreement, the mean |Δ logprob| of the corpus tokens and the positions it covers, per-category rows, and an `estimator` block naming what the number is:

```json
"estimator": {
  "name": "topk-tail-bucket",
  "k": 20,
  "floor": 1e-10,
  "reference_tail_mass_mean": 0.0007,
  "candidate_tail_mass_mean": 0.0011,
  "uncovered_positions": 0
}
```

The estimator is the forward KL over the reference's top-k plus one bucket for the rest of each distribution, with a floor so a token one side never ranked keeps the divergence finite; the two tail masses are the mean mass each side left outside its top-k, and `uncovered_positions` counts the positions a side gave no top-k for. The arithmetic is `kl compare`'s, and the numbers match it on the same records. The `estimator` block travels with the score, so a reader knows which tail the top-k did not cover.

A recipe card that links this script can publish `score.json` beside the `bundle.json` it scored, when the bundle carries no raw `text_tier` (`sonde-llm hygiene` flags one that does), link the script (for example at `<recipe repo>/scripts/kl_score.py` or its upstream path), and quote the `estimator` block with the score.

Both outputs carry the bundle's `text_tier`. On the raw tier they go only into a directory holding a `.sonde-private` marker, checked before any request.

Exit 2: the bundle does not verify (schema, `bundle_sha256`, a prompt hash, the corpus hash, or a position against `token_ids`), the candidate is of another corpus, tier or record schema, an item is missing, a position count differs, a token at a position differs, or a raw-tier output is outside a marked directory. Exit 1: the server refuses `prompt_logprobs`, has no route, or returns a body without usable positions.
