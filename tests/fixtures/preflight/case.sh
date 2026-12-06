#!/usr/bin/env bash
# Synthetic launcher: named boot sizes.
BOOT=${BOOT:-small}
case "$BOOT" in
  small) MAXLEN=32768; SEQS=2 ;;
  large|x*) MAXLEN=262144; SEQS=8 ;;
  *) echo "unknown BOOT=$BOOT" >&2; exit 2 ;;
esac
python3 -m vllm.entrypoints.openai.api_server --model /models/example --port 8000 \
  --max-model-len "$MAXLEN" --max-num-seqs "$SEQS" --enable-prefix-caching --enable-prompt-tokens-details \
  --enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think --language-model-only
