#!/usr/bin/env bash
# Synthetic launcher: a vLLM container with every Day-0 setting; the tests take them away one at a time.
set -euo pipefail
IMAGE_DIGEST=sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
IMAGE=example/vllm@$IMAGE_DIGEST
CACHE_ROOT=${CACHE_ROOT:-/var/cache/serve}
CACHE_DIR=$CACHE_ROOT/vllm-${IMAGE_DIGEST#sha256:}
SEQS=${SEQS:-8}
TP=${TP:-2}
SPEC_ARGS=()
if [[ -n ${SPEC:-} ]]; then SPEC_ARGS=(--speculative-config "{\"method\":\"ngram\",\"num_speculative_tokens\":$SPEC}"); fi
CAP_ARGS=()
if [[ -n ${CAP:-} ]]; then CAP_ARGS=(--max-cudagraph-capture-size "$CAP"); fi
docker run -d --name example-serve --gpus all --ipc host -p 8000:8000 \
  -v "$CACHE_DIR":/root/.cache -e TRITON_CACHE_DIR=/root/.cache/triton \
  -v /models/example:/model:ro \
  "$IMAGE" /model \
  --served-model-name example-model --port 8000 --limit-mm-per-prompt '{"image":16}' \
  --max-model-len 131072 --max-num-seqs "$SEQS" --tensor-parallel-size "$TP" \
  --kv-cache-dtype fp8 --async-scheduling --enable-chunked-prefill \
  --enable-prefix-caching --enable-prompt-tokens-details \
  --enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think \
  "${SPEC_ARGS[@]}" "${CAP_ARGS[@]}"
