#!/usr/bin/env bash
# TabbyAPI starter written by `sonde-llm init`: one detached container with the Day-0 serving settings, each with why
# it is on. Host glue (GPU locks, gateways, power limits, private paths) belongs in a wrapper that calls this script
# and sets CACHE_ROOT where the default does not suit the host. Before every boot:
#   sonde-llm preflight --launcher serve.sh --profile profile.json --strict
set -euo pipefail

NAME={{name}}
PORT={{port}}
# Pinned by digest: a tag can move under a qualified recipe.{{digest_note}}
IMAGE_SHA256={{digest}}
IMAGE_DIGEST=sha256:$IMAGE_SHA256
IMAGE={{image}}@$IMAGE_DIGEST
# One cache per image: what an image builds at boot is never loaded by another one.
CACHE_ROOT=${CACHE_ROOT:-/var/cache/sonde-llm}
CACHE_DIR=$CACHE_ROOT/tabbyapi-$IMAGE_SHA256
# The checkpoint, mounted read-only.
MODEL_DIR={{model_dir}}
# Written at every boot from the settings below, so this script stays their one source.
CONFIG=$CACHE_ROOT/tabbyapi-$NAME.yml
mkdir -p "$CACHE_DIR"

cat > "$CONFIG" <<YML
network:
  host: 0.0.0.0
  port: $PORT
  # The port is published on loopback only (below): authenticate in a gateway in front of it.
  disable_auth: true
model:
  model_dir: /models
  # TabbyAPI serves a model under its directory name, so the checkpoint is mounted as /models/{{served_name}}.
  model_name: {{served_name}}
  max_seq_len: {{max_model_len}}
  # The agents served at once; the profile's concurrency matches it.
  max_batch_size: {{max_num_seqs}}
  # 8-bit keys and values: about twice the context and agents in the same memory.
  cache_mode: 8,8
  {{tensor_parallel}}
  {{modality}}
  # Reasoning is returned in reasoning_content; TabbyAPI takes the tags from the chat template.
  reasoning: true
  # Tool calls come back structured{{tool_why}}.
  tool_format: {{tool_format}}
YML

DOCKER=(
  -d --name "$NAME"
  # The GPUs the tensor-parallel size uses.
  --gpus {{tp}}
  # Shared memory for the engine's processes, as TabbyAPI's own compose file sets it.
  --shm-size 8g
  # Loopback only: authentication is off (see the config), so expose it through an authenticating gateway.
  -p "127.0.0.1:$PORT:$PORT"
  -v "$CACHE_DIR:/root/.cache"
  -v "$MODEL_DIR:/models/{{served_name}}:ro"
  -v "$CONFIG:/app/config.yml:ro"
)
# The image's entry point is python3: main.py is TabbyAPI's server, and it reads /app/config.yml.
docker run "${DOCKER[@]}" "$IMAGE" main.py
