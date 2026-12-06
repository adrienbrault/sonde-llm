#!/usr/bin/env bash
# Synthetic launcher: a power-limit helper runs before the server and starts nothing.
set -euo pipefail
bash /opt/serve/power.sh stock | grep -i '^WARN' || true
exec vllm serve /models/example --port 8000 --max-num-seqs 8 --max-model-len 131072 \
  --enable-prefix-caching --enable-prompt-tokens-details --enable-auto-tool-choice \
  --tool-call-parser example_tools --reasoning-parser example_think --language-model-only
