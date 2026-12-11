#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build the release binary, run the library tests, and install it.
#   SONDE_INSTALL_DIR   destination directory (default: $HOME/.local/bin)
#   --record-tested     also copy the binary to
#                       ${XDG_DATA_HOME:-$HOME/.local/share}/sonde-llm/tested/<short-sha>/sonde-llm
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

record_tested=0
for arg in "$@"; do
  case "$arg" in
    --record-tested) record_tested=1 ;;
    *)
      echo "unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

cargo build --release --all-features
cargo test --lib

dest_dir="${SONDE_INSTALL_DIR:-$HOME/.local/bin}"
mkdir -p "$dest_dir"
tmp="$(mktemp "$dest_dir/sonde-llm.XXXXXX")"
cleanup() {
  if [[ -n "${tmp:-}" && -e "$tmp" ]]; then
    rm -f "$tmp"
  fi
}
trap cleanup EXIT
cp -f target/release/sonde-llm "$tmp"
chmod 755 "$tmp"
mv -f "$tmp" "$dest_dir/sonde-llm"
tmp=""
trap - EXIT

installed="$dest_dir/sonde-llm"
sha="$(git -C "$root" rev-parse HEAD)"
if [[ "$record_tested" -eq 1 ]]; then
  short="$(git -C "$root" rev-parse --short HEAD)"
  record_dir="${XDG_DATA_HOME:-$HOME/.local/share}/sonde-llm/tested/$short"
  mkdir -p "$record_dir"
  cp -f "$installed" "$record_dir/sonde-llm"
  chmod 755 "$record_dir/sonde-llm"
fi

"$installed" --version
echo "git $sha"
