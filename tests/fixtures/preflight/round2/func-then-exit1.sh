#!/usr/bin/env bash
small() { vllm serve /models/m --max-num-seqs 2 --no-enable-prefix-caching --port 8000; }
if [[ ! -e /dev/nvidia1 ]]; then
  small
  echo "server exited" >&2
  exit 1
fi
exec vllm serve /models/m --max-num-seqs 8 --port 8000 --max-model-len 131072 --enable-prefix-caching --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think --language-model-only
