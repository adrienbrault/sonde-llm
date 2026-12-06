#!/usr/bin/env bash
SEQS=8
setup() { cap() { SEQS=2; }; }
setup
cap
exec vllm serve /models/m --max-num-seqs "$SEQS" --port 8000 --max-model-len 131072 --enable-prefix-caching --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think --language-model-only
