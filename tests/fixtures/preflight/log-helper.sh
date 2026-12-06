#!/usr/bin/env bash
# Synthetic launcher: a log helper called at the top level, inside loops and on error paths, then one server.
set -euo pipefail
LOG=${LOG:-/var/log/serve.log}
log() { echo "$(date -Is) [serve] $*" | tee -a "$LOG"; }
log "starting"
for dev in /dev/nvidia0 /dev/nvidia1; do
  [[ -e "$dev" ]] || { log "missing $dev"; exit 1; }
done
while read -r line; do log "note: $line"; done < /etc/serve/notes.txt
[[ -d /models/m ]] || { log "no model"; exit 1; }
log "serving"
exec vllm serve /models/m --max-num-seqs 8 --port 8000 --max-model-len 131072 --enable-prefix-caching \
  --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser example_tools \
  --reasoning-parser example_think --language-model-only
