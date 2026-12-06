#!/usr/bin/env bash
# Synthetic launcher: a boolean flag written before the positional model path.
MM_ARGS=(--language-model-only)
exec vllm serve "${MM_ARGS[@]}" /models/example --port 8000 --max-model-len 131072 --max-num-seqs 8 \
  --enable-prefix-caching --enable-prompt-tokens-details --limit-mm-per-prompt '{"image":16}' \
  --enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think
