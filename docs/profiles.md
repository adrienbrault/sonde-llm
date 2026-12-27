# Target Profiles

A target profile (JSON or YAML) declares what a serving recipe promises and lets you customize checks, thresholds, concurrency shapes, and telemetry for your target model and hardware. Without a profile, `sonde-llm check` runs in **discovery mode**: absent capabilities report `SKIP` and surprising behavior reports `WARN`. With a profile, every declared requirement is enforced and any miss is `FAIL`.

**Discovery & starter:** pass `--profile <path>`, set `SONDE_PROFILE=<path>`, or place a `sonde-llm.yaml` (`sonde-llm.yml` / `sonde-llm.json`) in your working directory (auto-discovered by every command; pass `--no-profile` to force zero-config mode). To scaffold an annotated starter for any bare-metal or custom `/v1` server (no Docker required), run:

```sh
sonde-llm init --profile-only
```

Unknown keys are rejected so a typo can never silently disable a check. Host-specific details (paths, ports, launcher branch inputs, degraded-mode patterns) belong in the profile, never in `sonde-llm` itself.

## Minimal example

```yaml
model: my-model
server_port: 8000
context_window: 131072
context_margin: 8192
concurrency: 8
interconnect: pcie

vision: true
min_images: 12

reasoning_parser: deepseek_r1
tool_parser: deepseek_v3
reasoning_history: all_turns

efforts: [low, medium, high]
template_efforts: [low, medium, high]

cliff:
  long_tokens: 96000
  decode_tokens: 256
  prefill_tokens: 8000
  deep_warm_ttft_ratio: 0.25
  prefill_contention_min: 0.50

telemetry:
  nvidia_smi: true
  metrics_url: http://127.0.0.1:8000/metrics
  min_free_mib: 1024
```

You can also pass `--client-config <path> --provider <name>` to read client-side expectations (context window, image support, streaming usage, thinking budget) directly from a coding client's configuration.

## Core sections

| Field | Purpose |
|---|---|
| `model`, `server_port` | Served model ID and listener port. |
| `server_host` | Optional: the listener's host when it is not loopback. A raw-tier session corpus is replayed only to `server_port` at a loopback host or this one ([replay](replay.md#privacy)). A bare host name or address: no scheme, port, path or credentials. |
| `context_window`, `context_margin` | Advertised client window and required safety margin below the engine's `max_model_len` (N09). |
| `concurrency` | Target number of concurrent coding-agent sessions (N11, N14). |
| `interconnect` | `pcie` or `nvlink` for tensor-parallel launches; used by `day0-allreduce` (N17). |
| `vision`, `min_images`, `text_only_reason` | Image input contract and minimum screenshots retained across resent history (N01, N02). |
| `reasoning_parser`, `tool_parser`, `reasoning_history` | Expected parsers and which turns retain prior reasoning in resent history (N07, N08, N13). |
| `efforts`, `template_efforts`, `effort_aliases` | Reasoning effort levels offered by clients and supported by the chat template (N05). |
| `anthropic` | Enables N18 (`/v1/messages` thinking blocks, `tool_use`, and `cache_read_input_tokens`). Fields: `path` (default `/v1/messages`), `version`, `thinking`, `cache_tokens`. |
| `variant` | Configuration variant served by this profile (default `base`, e.g. `lora`). Recorded in receipts so `render --readme` never mixes variants in one README. |
| `fallback_patterns` | Log or flag patterns indicating a degraded fallback mode (N01). |

Benchmark prompts are the built-in `builtin/v1` set unless `bench.dataset` names a JSONL prompt set; `bench.dataset_id` names that set in receipts (`prompt_set.id`) and defaults to its path. Every receipt records the set's id, sha256 and kept count at the top level, outside the workload hash, so a prompt set that changes under one id is visible without moving the workload boundary.

Optional `bench` fields also support diverse real-world workloads and decode roofline annotation:
- `bench.run_workloads: true` (or `bench.workloads: [{id, kind, prompt, max_tokens, temperature, top_p, tools, request}]`) runs single-stream code, stochastic prose, and tool-calling workloads during `bench` / `qualify` (equivalent to `--workloads`).
- `bench.dram_bandwidth_gbs` and `bench.active_bytes_gb` record memory bandwidth and active decode weights (GB) to annotate single-stream decode roofline efficiency on receipts, cards, and `compare` tables.

## Prefix cache and cache identity (N04, N19)

`check` probes prefix caching with a cold/warm pair configured via `cache_records`, `cache_request`, and `cache_ttft_ratio`:

- The prompt asks the model to copy back one record from a long document and compares the warm (cache-hit) output to the cold output using the strongest evidence returned (token IDs, else logprob tokens, else text).
- If a proven cache hit is not faster on the first warm call (some engines pay a one-time kernel compile on the first prefix hit after boot), `sonde-llm` times a second warm hit and records both TTFTs in the detail.
- Set `cache_request` to request token IDs (e.g. `{"return_token_ids": true}`) and logprobs (`{"logprobs": true}`) when the server supports them. When both sends return logprobs, the pair also reports `max_abs_delta_logprob` over the positions they share.
- Set `cache_identity_gate: true` to enable the **N19** (`prefix-cache-identity`) hard gate: it passes only on a proven hit, two terminal completions, and identical token IDs over every generated token. It fails on any divergence, partial/text-only evidence, or incomplete response.
- Set `cache_max_drift` (nats) to hold the pair's logprobs to a declared gap. It opts the N19 row in on its own and fails a larger `max_abs_delta_logprob`, or a pair without logprobs to measure; without it the gap is reported only.
- `prefix-append` sends the same kind of document cold, then the document plus one short new user turn. A proven hit must reach its first token within `cache_append_ttft_ratio` × the cold TTFT (default `cache_ttft_ratio`); in discovery mode an unproven hit is SKIP and a slow one WARN, against a profile each is FAIL.
- `--replay`'s `session-metrics` reports every follow-up turn's cache class (`full`, `partial`, `miss`, `unreported`) against the previous prompt size. `replay_cache_full_floor` (a fraction in (0,1]) fails when fewer follow-ups are `full`; without it the classes are reported only.

## KV-tier persistence (N24)

A recipe whose KV tier keeps prefixes across a restart (a persistent cache tier) declares it:

```yaml
kv_tier:
  persist: true
```

`check --tier-seed FILE` caches four nonce-unique prefixes, proves each is a hit on a resend, and writes their prompts, digests, prompt sizes, cold TTFTs and the server's `process_start_time_seconds`. Restart the server, then `check --tier-verify FILE` resends each once for one token: the row passes only when the start time changed and every prefix read at least 0.9 × its prompt from the cache; without `kv_tier.persist` a lost prefix warns, with it, fails. The same start time or none on either side warns "restart not shown"; no `cached_tokens` is SKIP in discovery mode and FAIL under the declaration. Each kept prefix's first-send TTFT is reported against the seed's cold prefill. A wrong-schema or edited seed file is refused with exit 2.

## Concurrent behaviour probes (N20–N23)

`check --behaviour` and `gate --behaviour` add the opt-in behaviour layer. Each probe runs at its concurrency and again one request at a time (its control), and the row reports both, so a server that disagrees with itself without concurrency is not blamed on concurrency. Both runs send the same fixed prompts, so a reference and a candidate see the same prompts too, each run under its own `cache_salt` once a three-request check shows that the salt isolates. Where it does not (the salt is refused, ignored, or unverified because the server reports no cached tokens), the detail says that the control may have read what the concurrent run cached, and no disagreement is placed on either run. `greedy-repeat` (N23) is the exception: it uses the bench request settings and no cache salt, so its rounds always read fresh prompts. Every field is optional; the defaults keep the layer to a few minutes.

```yaml
behaviour:
  budget_s: 300                      # cap of the whole layer
  request: {reasoning_effort: none}  # extra fields on every behaviour chat request (no penalties, stop or n; greedy-repeat uses bench.request)
  count:                             # N20 count-churn
    streams: 4                       # counting streams at once
    numbers: 200                     # each counts 1..numbers, one per line
    churn: 2                         # workers sending short requests around them
    min_exact: 4                     # declared: fewer exact streams in either run fails
  two_turn:                          # N21 two-turn-replay
    streams: 4                       # conversations at once
    turn1_tokens: 1024               # turn 1's cap; raise it past the engine's cache block
    turn2_tokens: 32                 # the follow-up, sent from the cache and cold (fresh cache_salt)
    min_equal: 4                     # declared: fewer streams equal cached vs. cold fails
    max_drift: 0.5                   # declared: a larger |Δ logprob| cached vs. cold, or a stream without logprobs, fails
  decode_prefill:                    # N22 decode-prefill
    requests: 4                      # generations at once, then each scored teacher-forced
    max_tokens: 128
    min_agreement: 0.9               # declared: share of generated tokens that are prefill's argmax (absent: under 0.9 warns)
    max_mean_drift: 0.05             # declared: mean |decode - prefill| logprob, nats (absent: over 0.1 warns)
    max_drift: 1.0                   # declared: largest single |decode - prefill| logprob
  repeat:                            # N23 greedy-repeat
    rounds: 3                        # sends of bench's determinism prompt in each run
    streams: 4                       # streams decoding together in the loaded run (the prompt and 3 distractors)
    min_identical: 3                 # declared: fewer rounds repeating the first digest in either run fails
```

Without a threshold a disagreement reports `WARN`; a declared threshold missed in either run is `FAIL`. Missing evidence (including a refused evidence field or route) is `SKIP` in discovery mode, `FAIL` when the profile declares a threshold for that probe, and `WARN` otherwise; a request refused for anything else, such as a prompt over the window, fails the row. `greedy-repeat` can still compare text when token IDs are refused; that text-only evidence reports `WARN` at best and fails a declared `min_identical`. Set thresholds from the reference build's own run: a reference can miss a long count too.

## Boot floors and their binding (`bench.verdict.boot_floors`)

A comparison whose arms run on different boots needs, for every shape, a boot floor: how much two boots of one build differ (`sd`, a log ratio) and how many boots it was estimated from (`boots`, at least 2). [Comparing builds](comparing.md#experimental-design-inferred-from-boot_id) explains how `verdict` uses it. A floor may also say what it was calibrated on:

```yaml
bench:
  verdict:
    boot_floors:
      code@c4:
        sd: 0.006
        boots: 3
        calibration:
          statistic: decode_tok_s        # or step_ms_ex_stalls
          class: numerics                # identical, numerics or kernel
          shape_sha256: "sha256:…"       # a one-boot-per-arm `sonde-llm plan` prints it
          model: my-model                # the base build's served model
          image_digest: "sha256:…"       # and image
          tool_build: "abc1234"          # provenance from here on: named when it differs, never matched
          seed: calib-1
          blocks: 3                      # blocks per calibration boot
          blocks_sha256: "sha256:…"      # of the sorted sha256s of the calibrating block files
```

A one-boot-per-arm `sonde-llm plan` prints each shape's required binding, `shape_sha256` included, in plan.md under "Boot floors" and in plan.json at `boots.shapes[].required`. `calibration` is optional and left out of the rule's hash when absent, so existing profiles and blocks keep their `verdict_sha256`; adding it changes the hash, so blocks measured before cannot share a run directory with blocks measured after. `verdict` does not read it. `sonde-llm plan` reads a floor without it as unbound (legacy) and supports a one-boot-per-arm decision only with a binding whose first five keys equal the shape's: its deciding statistic, the class of the row that decides it, the shape's own definition hash (so a profile listing a subset of the shapes keeps the floor), and the base build. Older builds refuse a profile that carries it.

## Static launcher analysis (`preflight`)

`sonde-llm preflight` parses launcher shell scripts inertly (using `brush-parser` — the script is never executed) and reads branch inputs from `profile.env` rather than the process environment.

For external scripts or wrappers that `preflight` cannot inspect directly, declare them explicitly. Every declaration used during analysis is reported in the `launcher-boundary` finding:

- **`env`**: environment variables passed to the launcher. Numeric keys (`"1"`, `"2"`, …) supply the launcher's positional arguments.
- **`launcher_commands`**: maps a command path or basename to:
  - `inert`: starts no server, so commands after it are still analyzed (e.g. a GPU lock or power-cap helper).
  - `tabbyapi`: a wrapper invoking TabbyAPI's entry point; `preflight` reads the generated config passed via `--config` (or bind-mounted) and treats `--port` as the listener.
- **`sourced_files`**: maps a sourced file path or basename to a local copy (relative to the profile) read in its place.

A launcher whose argv is built dynamically and cannot be read statically is expected to implement `--print-argv`: print the final server argv as a JSON array and exit `0` without starting anything. `preflight --launcher -` and `gate --launcher -` read that JSON (or a shell script) from stdin, so the operator runs `<launcher> --print-argv | sonde-llm preflight --launcher - --profile <profile>`. sonde-llm never runs the launcher: the analyzer stays inert, and the rows are the rows of the same text in a file, located at `-:<line>`.

## Day-0 settings and explicit acceptances (N17)

`preflight` checks a baseline set of Day-0 serving settings:

| Row ID | What it checks |
|---|---|
| `day0-kv-dtype` | KV cache uses 8 bits or fewer. |
| `day0-async-scheduling` | Async scheduling is enabled. |
| `day0-chunked-prefill` | Chunked prefill is enabled. |
| `day0-allreduce` | Custom all-reduce is configured appropriately for `interconnect` under tensor parallelism. |
| `day0-cuda-graphs` | CUDA graphs are enabled with an explicit capture cap. |
| `day0-compile-cache` | Engine compile cache is mounted and keyed by image digest. |
| `day0-triton-cache` | Triton cache lives inside a persistent mount. |
| `day0-reasoning-history` | `reasoning_history` is explicitly declared. |
| `day0-tensor-parallel` | TabbyAPI uses tensor parallelism rather than a naive GPU split. |

If a launcher intentionally deviates from a Day-0 row, document it in `day0_accept`:

```yaml
day0_accept:
  day0-allreduce: "PCIe host without P2P; custom all-reduce disabled"
```

- An accepted row reports `PASS` with `accepted by the profile: <reason>`.
- If the row would have passed without the override, `preflight` notes `accepted, and it passes without the acceptance` so stale overrides surface immediately.
- Unknown row IDs or empty reasons are rejected (exit 2).
