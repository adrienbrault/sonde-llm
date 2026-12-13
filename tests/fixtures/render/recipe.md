## Example 27B on two GPUs

Measured 2026-12-03 with sonde-llm 0.1.0 in qualify mode.

### Headline

| Headline | Value |
| --- | ---: |
| 1 agent · fresh prompts | 88.4 tok/s |
| 1 agent · cached code | 171.2 tok/s |
| 1 agent · first token | 410 ms |
| 1 agent · request time | 12.0 s |
| 8 agents · fresh prompts, summed | 331.7 tok/s |
| 8 agents · fresh prompts, each | 44.9 tok/s |
| 8 agents · first token | 1.42 s |
| 8 agents · request time | 24.2 s |
| Cold prefill · 64K | 9,090.2 tok/s |

One-agent rates are per-stream decode p50 at one stream; the summed rate is the decode aggregate of the floor cell with the most streams, and each is its per-stream p50. First token is TTFT p50; request time is TTFT p50 plus median generated tokens over decode p50. These are the numbers of card-data.json, rounded the same way.

### Numbers

| Cell | Depth | Requests | Errors | Prompt tokens p50 | Max tokens | Generated p50 | Early stops | Decode p50 (tok/s) | Decode p10 (tok/s) | Decode aggregate (tok/s) | Burst, end to end (tok/s) | TTFT p50 (s) | TTFT p99 (s) | Request time p50 (s) | Step p50 (ms) | Tokens per step | Prefill (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Floor · 1 stream | — | 36 | 0 | 2,380 | 1,024 | 1,024 | 0 | 88.4 | 81.2 | 84.9 | 80.6 | 0.41 | 0.93 | 12.0 | 22.1 | 1.96 | — |
| Floor · 4 streams | — | 120 | 0 | 2,391 | 1,024 | 1,024 | 0 | 61.7 | 52.3 | 228.6 | 210.3 | 0.88 | 2.71 | 17.5 | 31.4 | 1.92 | — |
| Floor · 8 streams | — | 120 | 0 | 2,388 | 1,024 | 1,024 | 0 | 44.9 | 36.0 | 331.7 | 298.4 | 1.42 | 4.85 | 24.2 | 42.8 | 1.90 | — |
| Floor + long context · 8 streams | — | 120 | 0 | 2,402 | 1,024 | 1,024 | 0 | 38.1 | 29.4 | 280.3 | 251.7 | 1.61 | 38.2 | 28.5 | 49.9 | 1.89 | — |
| Ceiling · 1 stream | — | 4 | 0 | 65,611 | 8,192 | 8,192 | 0 | 171.2 | 165.0 | 168.9 | 165.2 | 0.62 | 0.70 | 48.5 | 17.6 | 3.02 | — |
| Ceiling · 8 streams | — | 16 | 0 | 65,609 | 8,192 | 8,192 | 0 | 71.5 | 66.8 | 561.0 | 520.8 | 1.10 | 1.95 | 116 | 40.3 | 2.88 | — |
| Cold prefill · 64K | 64K | 3 | 0 | 65,540 | 1 | 1 | 0 | — | — | — | — | 7.21 | 7.33 | — | — | — | 9,090.2 |

Decode p50 and p10 are per-stream rates (tokens after the first over first-to-last frame time). Decode aggregate sums concurrent stream rates while all streams decode together. Burst is total generated tokens over cell wall time, including prefill and queueing. TTFT is time to the first output frame; request time is TTFT p50 plus median generated tokens over decode p50. Early stops are answers that ended before max tokens.

### Gates

- gate: **PASS** (31 pass, 0 fail, 0 warn, 1 skip)

| Gate | Layer | Check | Need | Status |
| --- | --- | --- | --- | --- |
| gate | live | effort-and-reasoning | N05,N07 | SKIP |

### Determinism

The same greedy request gave identical output twice in this run (compared by token IDs, digest `token_ids:sha256:cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd`). It matches the reference digest.

### Provenance

- Tool: sonde-llm 0.1.0
- Created: `2026-12-03T09:00:00Z`
- Model: example/Model-27B
- Engine: vllm-0.31.0
- Max context: 262,144 tokens
- Image: `ghcr.io/example/recipe:2026-12-03`
- Digest: `ghcr.io/example/recipe@sha256:abababababababababababababababababababababababababababababababab`
- Hardware: 2 × Example GPU 32GB (32,607 MiB, 575 W) · PCIe 5.0 x8/x8

### Progression

Headline numbers per measurement; this run in bold.

| Measured | Mode | Ceiling · 1 stream (tok/s) | Ceiling decode aggregate (tok/s) | Floor decode aggregate (tok/s) | Cold prefill (tok/s) | Failed requests | Gates |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 2026-11-20 | qualify | 162.8 | 524.7 (8 streams) | 312.4 (8 streams) | 8,646.4 | none | WARN |
| **2026-12-03** | qualify | 171.2 | 561.0 (8 streams) | 331.7 (8 streams) | 9,090.2 | none | PASS |
