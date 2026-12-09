#!/usr/bin/env bash
# Synthetic launcher: the healthy container written with attached short options (`-p8000:8000`, `-eVAR=1`, `-vSRC:DST`).
set -euo pipefail
IMAGE=${IMAGE:-example/vllm:latest}
MODEL_DIR=${MODEL_DIR:-/models/example}
docker run -d --name example-serve --gpus all --ipc host -p8000:8000 \
  -v"$MODEL_DIR":/model:ro -eHF_HUB_OFFLINE=1 -u1000 \
  "$IMAGE" /model \
  --served-model-name example-model --host 0.0.0.0 --port 8000 \
  --limit-mm-per-prompt '{"image":16}' --enable-prefix-caching --enable-prompt-tokens-details \
  --max-model-len 131072 --max-num-seqs 8 \
  --enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think
echo "serving on :8000"
