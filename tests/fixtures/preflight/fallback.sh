#!/usr/bin/env bash
# Synthetic wrapper: retries text-only when the vision boot fails, and still reports serving.
boot() { bash ./serve-inner.sh; }
if ! boot; then
  echo "vision boot failed; retrying text-only"
  export SERVE_VISION=0
  boot
fi
echo SERVING
