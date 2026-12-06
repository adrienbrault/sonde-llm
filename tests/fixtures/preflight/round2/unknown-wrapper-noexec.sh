#!/usr/bin/env bash
if [[ -e /dev/nvidia1 ]]; then
  numactl --cpunodebind=0 vllm serve /models/m --max-num-seqs 2 --port 8000 --max-model-len 131072 --enable-prefix-caching --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think --language-model-only
  exit 1
fi
exec vllm serve /models/m --max-num-seqs 8 --port 8000 --max-model-len 131072 --enable-prefix-caching --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think --language-model-only
