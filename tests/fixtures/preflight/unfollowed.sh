#!/usr/bin/env bash
# Synthetic launcher: two routes serve (one too small); the others end in code this analysis does not follow, or serve nothing.
small() { exec vllm serve /models/example --max-num-seqs 2 --no-enable-prefix-caching; }
FLAGS=(--port 8000 --max-model-len 131072 --enable-prefix-caching --enable-prompt-tokens-details
  --enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think --language-model-only)
case "$ROUTE" in
  legacy) bash ./legacy-launcher.sh ;;
  small) small ;;
  pinned) exec numactl --cpunodebind=0 vllm serve /models/example --max-num-seqs 2 "${FLAGS[@]}" ;;
  missing) echo "model missing; nothing served" >&2 ;;
  fast) exec vllm serve /models/example --max-num-seqs 8 "${FLAGS[@]}" ;;
  *) exit 2 ;;
esac
