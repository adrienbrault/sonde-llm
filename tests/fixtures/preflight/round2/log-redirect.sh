#!/usr/bin/env bash
set -euo pipefail
exec > >(tee -a /var/log/serve.log) 2>&1
exec vllm serve /models/m --max-num-seqs 8 --port 8000 --max-model-len 131072 --enable-prefix-caching --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser example_tools --reasoning-parser example_think --language-model-only
