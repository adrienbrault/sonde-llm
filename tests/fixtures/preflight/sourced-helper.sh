#!/usr/bin/env bash
# Synthetic launcher: a sourced helper library sets the sizes and defines the lock.
set -euo pipefail
D=/opt/serve
. "$D/lib/serve-lib.sh"
take_lock
exec vllm serve /models/example --port 8000 --max-num-seqs "$SEQS" --max-model-len "$MAXLEN" \
  --enable-prefix-caching --enable-prompt-tokens-details --enable-auto-tool-choice \
  --tool-call-parser example_tools --reasoning-parser example_think --language-model-only
