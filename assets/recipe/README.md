# {{name}}

<!-- sonde-llm:card:start -->

_To write: `sonde-llm render <receipt.json> --readme README.md` places the recipe card here._

<!-- sonde-llm:card:end -->

_To write: one line on what this repository holds (serving configuration, image sources, launch scripts and measurements) for which model on which hardware._

**Goal.** _To write: the workload this recipe serves (for example, many coding agents from one desktop box) and how the configuration follows from it._

- **Model**: _To write: the checkpoint, its source and licence, and the served name._
- **Engine**: _To write: the engine, its version and image digest; every patch is credited in [THIRD_PARTY.md](THIRD_PARTY.md)._
- **Window and KV pool**: _To write: the context window per request, the KV cache type and pool, and the slots that share it._
- **Enabled**: _To write: the features a client can rely on (images, reasoning, tool calls)._

[Quick start](#quick-start)

## Numbers

<!-- sonde-llm:numbers:start -->

_To write: `sonde-llm render <receipt.json> --readme README.md` fills this block from a qualify receipt._

<!-- sonde-llm:numbers:end -->

## Quick start

_To write: copy `scripts/host.env.example` to `scripts/host.env`, set its paths, start the server and send a first request. `sonde-llm init` writes a starter launcher and profile with the Day-0 serving settings._

## How the configuration fits

_To write: how the model, the KV pool and the slots fit in the GPUs' memory, and what limits the window._

## Progression across served configurations

Newest first. This is the only section that describes earlier configurations; every other section describes the current release.

<!-- sonde-llm:progression:start -->

_To write: `sonde-llm render <receipt.json> --readme README.md --history-dir <results>` fills this table from the qualify receipts under the results directory._

<!-- sonde-llm:progression:end -->

## Served configuration

_To write: the served flags and environment, each with the reason it is set._

## Hardware

_To write: the GPUs, their links and power limits, the CPU and memory._

## Method, caveats and repository map

Every number in the managed blocks comes from a `sonde-llm bench --mode qualify` receipt that a full `sonde-llm gate` passed, measured on the image digest it names.

_To write: other measurements and their method, known caveats, and a map of the repository's directories._

## License

Original work in this repository is under the MIT licence ([LICENSE](LICENSE)); third-party components keep their own licences ([THIRD_PARTY.md](THIRD_PARTY.md)).
