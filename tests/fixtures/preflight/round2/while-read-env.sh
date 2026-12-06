#!/usr/bin/env bash
SEQS=8
while IFS='=' read -r k v; do
  printf -v "$k" '%s' "$v"
done < /etc/serve/site.env
exec vllm serve /models/m --max-num-seqs "$SEQS" --port 8000 --max-model-len 131072 --enable-prefix-caching --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think --language-model-only
