# {{name}}

<!-- sonde-llm:card:start -->

_To write: `sonde-llm render --receipt <receipt.json> --readme README.md` places the recipe card here._

<!-- sonde-llm:card:end -->

_To write: one line on what this repository holds (serving configuration, image sources, launch scripts and measurements) for which model on which hardware._

**Goal.** _To write: one sentence on the workload this recipe serves and how it balances quality, speed and concurrency._

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - _To write: the checkpoint as a link, with its VRAM and host RAM footprint_
    - _To write: its precision breakdown, one sub-bullet per part (quantized layers, what stays BF16)_
  - _To write: the paired drafter as a link, or delete this line_
- **Engine** ([Dockerfile](Dockerfile) · [Configuration](docs/CONFIGURATION.md))
  - _To write: the base image as a link, extended by the Dockerfile; two or three sub-bullets on what its stages add_
  - _To write: the launcher, `scripts/serve.sh` (`sonde-llm init --out scripts` writes it), and the frontend, KV cache type and kernels it selects_
- **Window and KV pool**
  - **_To write_** tokens per request
  - **_To write_** concurrent slots
  - **_To write_** KV tokens (_To write: the KV cache type, and the pool as a multiple of the window_)
- **Enabled features** ([All settings](docs/CONFIGURATION.md))
  - _To write: speculative decoding (the drafter and its drafts per step), or delete this line_
  - _To write: prefix caching and chunked prefill_
  - _To write: vision (images per prompt), or delete this line_

## Numbers

_To write: the UTC date, GPU power limits and temperature, then the receipt links (Qualify receipt · Full table · Gate report)._

_To write: one sentence on the **floor** (uncached writing and reasoning prompts, prefill mixed with decode) and the **ceiling** (cached code prompts)._

_To write: from the repository root, `sonde-llm render --receipt <receipt.json> --out docs/img --readme README.md` writes the two charts below (`decode.svg`, `prefill.svg`) and fills the managed blocks; the images stay missing until then. Each chart may be followed by a collapsible `<details>` block holding its full table._

<p align="center">
  <img src="docs/img/decode.svg" alt="Decode throughput: aggregate output tok/s by concurrent streams for each workload" width="49%" />
  <img src="docs/img/prefill.svg" alt="Prefill and decode by context depth: appended prefill tok/s and single-stream decode tok/s" width="49%" />
</p>

<!-- sonde-llm:numbers:start -->

_To write: `sonde-llm render --receipt <receipt.json> --readme README.md` fills this block from a qualify receipt._

<!-- sonde-llm:numbers:end -->

### Quality against BF16

_To write: a table of mean next-token KL divergence and top-1 agreement against the BF16 checkpoint, one row per checkpoint (plain names, KV pool, receipt links)._

- _To write: one trade-off bullet: the KL gained or lost against the speed and KV pool it costs, with its receipts_

### Serving checks and probes

- **Long context and prefill contention** _To write: cold and cached long-prompt TTFT, and the longest inter-token gap of running streams during a cold prefill, with the gate report link_
- **Vision** _To write: the screenshots answered per prompt and their TTFT, or delete this bullet_
- **Verification gate** _To write: the strict checks passed and any miss, with the gate report link_

## Quick start

_To write: the prerequisites in two lines: the OS, GPUs and their memory, host RAM, driver and container runtime; then the first boot's compile time and where its caches go._

```sh
# _To write: copy scripts/host.env.example to scripts/host.env and set its paths, fetch the checkpoint, build the image, start scripts/serve.sh
```

To rebuild the checkpoint from BF16 or switch checkpoints, see [docs/CHECKPOINT.md](docs/CHECKPOINT.md).

**_To write: the one requirement clients must meet (for example, sending each assistant turn's reasoning back in history), or delete this line._**

## Changes, configs, and patches applied

_To write: one line naming the base image and linking the Dockerfile, the launcher and docs/CONFIGURATION.md._

- **_To write: the newest release_**: what it changed, with its receipt links
  - _To write: the measured change in speed, KV pool, TTFT or KL, as signed percentages_
- **Base**: _To write: the unmodified engine configuration this recipe starts from, with its receipt_

## Progression across served configurations

Newest first; the five newest releases, earlier ones folded below.

<!-- sonde-llm:progression:start -->

_To write: `sonde-llm render --receipt <receipt.json> --readme README.md --history-dir <results>` fills this table from the qualify receipts under the results directory. To add the release chart above this table, run `sonde-llm history <results> --chart-out docs/img` and embed `docs/img/release-history.svg`._

<!-- sonde-llm:progression:end -->

## Hardware

| Part | Details |
| --- | --- |
| GPUs | _To write: the GPUs and their memory, the links between them (PCIe generation and lanes, **PCIe P2P enabled** when it is, NVLink) and their power limits_ |
| Host and memory | _To write: the CPU, the host memory and what the server pins in it_ |

## Method, caveats and repository map

- **Method**: every number in the managed blocks comes from a `sonde-llm bench --mode qualify` receipt that a full `sonde-llm gate` passed, measured on the image digest it names.
- **_To write: a caveat_**: what it affects and how a reader works around it
- **Repository map**
  - _To write: **Build and config:** links to the Dockerfile, the launcher and docs/CONFIGURATION.md_
  - _To write: **Benchmarks and licences:** links to the receipts and THIRD_PARTY.md_

Original work in this repository is under the MIT licence ([LICENSE](LICENSE)); third-party components keep their own licences ([THIRD_PARTY.md](THIRD_PARTY.md)).
