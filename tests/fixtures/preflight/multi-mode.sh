#!/usr/bin/env bash
# Synthetic multi-mode launcher: subcommands, a boot function with its own arguments, local and loop-built arrays,
# and arithmetic; only the managed arm, run by a service unit, serves.
set -euo pipefail
NAME=example
MAXLEN=${MAXLEN:-131072}
TP=${TP:-2}
DP=${DP:-1}
DENV="EXAMPLE_FAST=1 EXAMPLE_GRAPHS=1"
denv=(); for e in $DENV; do denv+=(-e "$e"); done
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a /var/log/example.log; }
lock() { . /opt/serve/lib/serve-lib.sh; take_lock; }
boot() {
  local gpus='"device=0"' args=()
  if [[ ${1:-manual} == manual ]]; then lock; fi
  (( TP * DP == 2 )) && gpus='"device=0,1"'
  (( TP * DP <= 2 )) || { log "TP*DP must be at most 2"; exit 1; }
  args+=(--max-num-seqs 8 --enable-prompt-tokens-details)
  log "booting $NAME"
  docker run -d --name "$NAME" --gpus "$gpus" -p 0.0.0.0:8000:8000 "${denv[@]}" example/vllm /models/example \
    --served-model-name example --port 8000 --max-model-len "$MAXLEN" --tensor-parallel-size "$TP" \
    --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser example_tools \
    --reasoning-parser example_think --language-model-only "${args[@]}"
}
case ${1:-} in
  on) boot manual ;;
  managed-boot)
    [[ ${INVOCATION_ID:-} ]] || exit 2
    boot managed
    ;;
  status) echo "status" ;;
  *) echo "usage: $0 on|managed-boot|status" >&2; exit 2 ;;
esac
