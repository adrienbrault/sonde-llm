#!/usr/bin/env bash
# Synthetic launcher: the serving mode comes from an environment variable the launcher does not default.
if [[ $MODE == fast ]]; then
  CACHE=(--enable-prefix-caching)
  SEQS=8
elif [[ $MODE == safe ]]; then
  CACHE=(--no-enable-prefix-caching)
  SEQS=2
else
  echo "MODE must be fast or safe" >&2
  exit 2
fi
exec vllm serve /models/example --port 8000 --max-model-len 131072 --max-num-seqs "$SEQS" "${CACHE[@]}" \
  --enable-prompt-tokens-details --enable-auto-tool-choice \
  --tool-call-parser example_tools --reasoning-parser example_think --language-model-only
