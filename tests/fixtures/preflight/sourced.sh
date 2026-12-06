#!/usr/bin/env bash
# Synthetic launcher: a site file may override the slots and the context length.
SEQS=8
case "$SITE" in
  source) source /etc/serve/site.env ;;
  dot) . ./site.env ;;
  eval) eval "$(cat /etc/serve/overrides)" ;;
  export) export $(grep -v '^#' /etc/serve/site.env | xargs) ;;
  none) ;;
esac
exec vllm serve /models/example --port 8000 --max-num-seqs "$SEQS" --max-model-len "${MAXLEN:-131072}" \
  --enable-prefix-caching --enable-prompt-tokens-details --enable-auto-tool-choice \
  --tool-call-parser example_tools --reasoning-parser example_think --language-model-only
