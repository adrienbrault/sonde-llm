#!/usr/bin/env bash
# Synthetic launcher: a vLLM container that keeps the engine's default port 8000 and publishes it elsewhere.
set -euo pipefail
IMAGE=${IMAGE:-example/vllm:latest}
MODEL_DIR=${MODEL_DIR:-/models/example}
docker run -d --name example-serve --gpus all --ipc host -p 0.0.0.0:8020:8000 \
  -v "$MODEL_DIR":/model:ro -e HF_HUB_OFFLINE=1 \
  "$IMAGE" /model \
  --served-model-name example-model --host 0.0.0.0 \
  --limit-mm-per-prompt '{"image":16}' --enable-prefix-caching --enable-prompt-tokens-details \
  --max-model-len 131072 --max-num-seqs 8 \
  --enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think
