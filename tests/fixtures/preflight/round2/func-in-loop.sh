#!/usr/bin/env bash
SEQS=8
halve() { SEQS=2; }
for gpu in /dev/nvidia[0-9]; do
  [[ -e "$gpu" ]] || halve
done
exec vllm serve /models/m --max-num-seqs "$SEQS" --port 8000 --max-model-len 131072 --enable-prefix-caching --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think --language-model-only
