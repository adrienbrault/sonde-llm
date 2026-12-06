#!/usr/bin/env bash
# vLLM starter written by `sonde-llm init`: one detached container with the Day-0 serving settings, each with why it
# is on. Host glue (GPU locks, gateways, power limits, private paths) belongs in a wrapper that calls this script and
# sets CACHE_ROOT where the default does not suit the host. Before every boot:
#   sonde-llm preflight --launcher serve.sh --profile profile.json --strict
# Left out on purpose: --enforce-eager (no CUDA graphs), a CUDA graph capture size below --max-num-seqs (mixed steps
# would run uncaptured) and --disable-custom-all-reduce (NCCL rings instead of the custom all-reduce).
set -euo pipefail

NAME={{name}}
PORT={{port}}
# Pinned by digest: a tag can move under a qualified recipe.{{digest_note}}
IMAGE_SHA256={{digest}}
IMAGE_DIGEST=sha256:$IMAGE_SHA256
IMAGE={{image}}@$IMAGE_DIGEST
# One cache per image: a compile cache shared across images can load a stale ahead-of-time artifact.
CACHE_ROOT=${CACHE_ROOT:-/var/cache/sonde-llm}
CACHE_DIR=$CACHE_ROOT/vllm-$IMAGE_SHA256
{{model_vars}}
mkdir -p "$CACHE_DIR"{{more_dirs}}

DOCKER=(
  -d --name "$NAME"
  # The GPUs the tensor-parallel size uses.
  --gpus {{tp}}
  # PyTorch passes tensors between the engine's processes through shared memory.
  --ipc host
  # Loopback only: the server has no API key, so expose it through an authenticating gateway.
  -p "127.0.0.1:$PORT:$PORT"
  # Compiled graphs and JIT-built kernels (torch.compile, Inductor, FlashInfer) persist across boots of this image.
  -v "$CACHE_DIR:/root/.cache"
  # Triton defaults to ~/.triton, outside the mounted cache: every boot would recompile its kernels.
  -e TRITON_CACHE_DIR=/root/.cache/triton
  {{model_mount}}
)
VLLM=(
  {{model_arg}}
  --served-model-name {{served_name}}
  --port "$PORT"
  --max-model-len {{max_model_len}}
  # The agents served at once; the profile's concurrency matches it.
  --max-num-seqs {{max_num_seqs}}
  --tensor-parallel-size {{tp}}
  # 8-bit KV cache: about twice the context and agents in the same memory.
  --kv-cache-dtype fp8
  # Agents resend their whole history: a cached prefix skips its prefill.
  --enable-prefix-caching
  # usage.prompt_tokens_details.cached_tokens shows clients (and sonde-llm) the prefix cache at work.
  --enable-prompt-tokens-details
  # The next step is scheduled while the GPU runs this one: no idle gap between steps.
  --async-scheduling
  # A long prompt prefills in chunks between decode steps instead of stalling every stream.
  --enable-chunked-prefill
  {{modality}}
  {{parsers}}
)
docker run "${DOCKER[@]}" "$IMAGE" "${VLLM[@]}"
