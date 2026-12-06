#!/usr/bin/env bash
SEQS=8
CACHE=--enable-prefix-caching
degrade() { SEQS=2; CACHE=--no-enable-prefix-caching; }
tune() { if [[ ! -e /dev/nvidia1 ]]; then degrade; fi; }
tune
exec vllm serve /models/m --max-num-seqs "$SEQS" --port 8000 --max-model-len 131072 $CACHE --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think --language-model-only
