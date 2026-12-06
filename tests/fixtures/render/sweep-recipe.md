## Example 27B on two GPUs

Measured 2026-12-03 with sonde-llm 0.1.0 in sweep mode (an exploration curve, not a qualification).

**Not publishable:** mode sweep (an exploration curve; publishable numbers come from qualify); no sha256 image digest recorded; no gate report attached; no determinism check.

### Concurrency sweep

| Streams | Window (s) | Throughput (tok/s) | Decode aggregate (tok/s) | Per stream p50 (tok/s) | Per stream p10 (tok/s) | TTFT p50 (s) | TTFT p90 (s) | Requests | Errors | Preemptions | Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 16.0 | 92.1 | 98.4 | 98.4 | 98.4 | 0.41 | 0.52 | 2 | 0 | 0 |  |
| 2 | 16.0 | 176.3 | 189.0 | 94.5 | 93.8 | 0.44 | 0.61 | 4 | 0 | 0 |  |
| 4 | 18.0 | 330.2 | 352.4 | 88.1 | 86.9 | 0.52 | 0.80 | 7 | 0 | 0 |  |
| 8 | 16.0 | 571.8 | 610.4 | 76.3 | 74.0 | 0.66 | 1.12 | 12 | 0 | 0 |  |
| 12 | 22.0 | 750.6 | 802.8 | 66.9 | 63.1 | 0.81 | 1.49 | 19 | 0 | 0 |  |
| 14 | 20.0 | 776.2 | 828.8 | 59.2 | 56.0 | 0.97 | 1.86 | 21 | 0 | 0 | refined |
| 16 | 60.0 | 786.9 | 841.6 | 52.6 | 49.8 | 1.10 | 2.31 | 55 | 0 | 0 | unsettled, inconclusive |

Knee: 12 streams. Peak: 786.9 tok/s throughput at 16 streams. Stopped: saturated (c16: throughput 786.9 tok/s, +4.8 % against c12's 750.6: under the +5.0 % min\_gain (noise band 9.8 %)).

Notes:

- c16: the window closed at 60 s before its throughput settled (RSE 4.1 %, settled at 3.0 %)
- c16: the gain stayed within the noise band of the +5.0 % min\_gain up to window\_max\_s 60 s (c16: throughput 786.9 tok/s, +4.8 % against c12's 750.6); the stop rule used the point estimate
- sweep: 14 request(s) still streaming at the stop were closed (deliberately)

Each level adds streams to one closed loop without draining it. A level's window opens once each of its streams has produced output, plus a settling time, and closes once the throughputs of at least three equal batches (each at least one request long) settle, or at the maximum window. Throughput is every token emitted inside the window over its length, prefill, queueing and resubmission included: what saturates. A stream's decode rate is its tokens after each request's first frame over the time between its first and last frames inside the window; per-stream p50 and p10 are over the level's streams. The decode aggregate is, as in the cells, the sum of the rates of the streams decoding together, over the instants when all of them did (none above a server's concurrency limit). TTFT covers the requests submitted during the level, to their first output frame; one still waiting when the sweep stopped counts its wait so far. The knee is set only when the curve bent: the highest level that still gained the minimum throughput over every lower level without errors, preemptions or a broken floor. The peak is the highest throughput. Flags: unsettled (the window closed before its batches settled), inconclusive (the gain stayed inside the noise band, so the stop used the point estimate), cut (errors, queueing or the budget ended the level early), errors, preemptions, refined (measured between two climbed levels after the stop). A sweep explores a server; it is not a qualification.

### Gates

No gate report in this receipt.

### Determinism

Not measured in this run.

### Provenance

- Tool: sonde-llm 0.1.0
- Created: `2026-12-03T10:00:00Z`
- Model: example/Model-27B
- Max context: 262,144 tokens
- Image: `ghcr.io/example/recipe:2026-12-03`
- Hardware: PCIe 5.0 x8/x8
