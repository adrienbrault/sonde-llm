#!/usr/bin/env bash
# Synthetic launcher: a big boot falls through to the capped settings.
case "$BOOT" in
  big) SEQS=8 ;&
  capped) SEQS=2 ;;
  *) exit 2 ;;
esac
exec vllm serve /models/example --port 8000 --max-num-seqs "$SEQS" --max-model-len 131072 \
  --enable-prefix-caching --enable-prompt-tokens-details --enable-auto-tool-choice \
  --tool-call-parser example_tools --reasoning-parser example_think --language-model-only
