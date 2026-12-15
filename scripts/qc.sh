#!/usr/bin/env bash
# The quality bar every commit passes. Prints QC_OK last when everything is green, including the scan for the
# owner's private patterns; without a deny file the last line says the scan covered generic secrets only.
#   QC_DOCKER=1     also build the image and run --help inside it
#   QC_DENY_FILE=f  private patterns for `sonde-llm hygiene` (kept outside this package)
set -euo pipefail
# Resolve the deny file against the caller's directory before moving to the package.
if [[ -n "${QC_DENY_FILE:-}" ]]; then
  QC_DENY_FILE="$(cd "$(dirname "$QC_DENY_FILE")" && pwd)/$(basename "$QC_DENY_FILE")"
fi
cd "$(dirname "$0")/.."

step() { printf '\n== %s\n' "$*"; }

step fmt
cargo fmt --check
step clippy
cargo clippy --all-targets --all-features -- -D warnings
step "lean build (no default features)"
cargo check --all-targets --no-default-features
step "full build (all features)"
cargo check --all-features
step test
cargo test --all-features
step hygiene
history=()
git rev-parse --is-inside-work-tree >/dev/null 2>&1 && history=(--git-history)
cargo run --quiet --release -- hygiene . ${QC_DENY_FILE:+--deny-file "$QC_DENY_FILE"} "${history[@]}"
if [[ "${QC_DOCKER:-0}" == 1 ]]; then
  step docker
  docker build -t sonde-llm:qc .
  docker run --rm sonde-llm:qc --help >/dev/null
  docker image inspect sonde-llm:qc --format 'image size: {{.Size}} bytes'
fi
if [[ -n "${QC_DENY_FILE:-}" ]]; then
  echo QC_OK
else
  echo "QC_GENERIC_ONLY: green, but private patterns were not scanned (set QC_DENY_FILE)"
fi
