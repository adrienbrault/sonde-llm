#!/usr/bin/env bash
# Synthetic launcher: the engine's argv written as one simple `bash -c` string (the real daily's shape).
set -euo pipefail
IMAGE=${IMAGE:-example/vllm:latest}
MODEL_DIR=${MODEL_DIR:-/models/example}
docker run -d --name example-serve --gpus all --ipc host -p 8000:8000 --entrypoint bash \
  "$IMAGE" -c 'exec python3 -m vllm.entrypoints.openai.api_server --served-model-name example-model \
    --host 0.0.0.0 --port 8000 --max-model-len 131072 --max-num-seqs 8 \
    --limit-mm-per-prompt "{\"image\":16}" --enable-prefix-caching --enable-prompt-tokens-details \
    --enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think'
