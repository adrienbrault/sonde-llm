#!/usr/bin/env bash
# Synthetic launcher: a `bash -c` string with more than one command: the analysis must warn, never guess.
set -euo pipefail
IMAGE=${IMAGE:-example/vllm:latest}
docker run -d --name example-serve --gpus all -p 8000:8000 --entrypoint bash \
  "$IMAGE" -c 'exec python3 -m vllm.entrypoints.openai.api_server --served-model-name example-model \
    --port 8000 --enable-prefix-caching && echo started'
