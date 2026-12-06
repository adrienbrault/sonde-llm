#!/usr/bin/env bash
# Synthetic launcher: a vLLM container whose flags depend on the environment.
set -euo pipefail
IMAGE=${IMAGE:-example/vllm:latest}
MODEL_DIR=${MODEL_DIR:-/models/example}
NAME=example-serve
PORT=${PORT:-8000}
MAXLEN=${MAXLEN:-131072}
SEQS=${SEQS:-8}
[[ $SEQS =~ ^[0-9]+$ ]] || { echo 'SEQS must be an integer' >&2; exit 2; }

if [[ ${VISION:-1} == 1 ]]; then
  MM_ARGS=(--limit-mm-per-prompt "{\"image\":${MAX_IMAGES:-16}}")
else
  MM_ARGS=(--language-model-only)
fi
if [[ ${PREFIX_CACHE:-1} == 1 ]]; then CACHE_ARGS=(--enable-prefix-caching); else CACHE_ARGS=(--no-enable-prefix-caching); fi
PARSER_ARGS=(--enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think)

if docker inspect "$NAME" >/dev/null 2>&1; then
  echo "$NAME already exists" >&2
  exit 1
fi
# A helper container is not the server.
docker run --rm --pull=never --network none "$IMAGE" python3 /opt/check.py
docker run -d --name "$NAME" --gpus all --ipc host -p "$PORT:$PORT" \
  -v "$MODEL_DIR:/model:ro" -e HF_HUB_OFFLINE=1 \
  "$IMAGE" /model \
  --served-model-name example-model --host 0.0.0.0 --port "$PORT" \
  "${MM_ARGS[@]}" "${CACHE_ARGS[@]}" --enable-prompt-tokens-details \
  --max-model-len "$MAXLEN" --max-num-seqs "$SEQS" \
  "${PARSER_ARGS[@]}"
echo "serving on :$PORT"
