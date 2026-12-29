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

target_dir="${CARGO_TARGET_DIR:-target}"

step fmt
cargo fmt --check
step clippy
cargo clippy --all-targets --all-features -- -D warnings
step "lean build (no default features)"
# Isolate the lean check's target dir so feature-set changes never churn target/debug fingerprints.
CARGO_TARGET_DIR="${target_dir}/lean" cargo check --all-targets --no-default-features
step test
if command -v cargo-nextest >/dev/null 2>&1; then
  cargo nextest run --all-features
else
  cargo test --all-features
fi
step hygiene
history=()
git rev-parse --is-inside-work-tree >/dev/null 2>&1 && history=(--git-history)
# Reuse the --all-features binary already compiled above rather than triggering a default-feature rebuild.
cargo build --quiet --all-features --bin sonde-llm
"${target_dir}/debug/sonde-llm" hygiene . ${QC_DENY_FILE:+--deny-file "$QC_DENY_FILE"} "${history[@]}"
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
