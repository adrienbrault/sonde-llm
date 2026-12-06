#!/usr/bin/env bash
# Synthetic launcher: strict-mode IFS keeps each flag group one argv word.
set -euo pipefail
IFS=$'\n\t'
CACHE="--enable-prefix-caching --enable-prompt-tokens-details"
PARSERS="--enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think"
exec vllm serve /models/example --port 8000 --max-model-len 131072 --max-num-seqs 8 --language-model-only $CACHE $PARSERS
