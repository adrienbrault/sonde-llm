#!/usr/bin/env bash
SEQS=8
shrink() { SEQS=2; }
maybe() { [[ -e /dev/nvidia1 ]] || shrink; }
if maybe; then :; fi
exec vllm serve /models/m --max-num-seqs "$SEQS" --port 8000 --max-model-len 131072 --enable-prefix-caching --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think --language-model-only
