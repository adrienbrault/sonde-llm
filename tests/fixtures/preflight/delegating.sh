#!/usr/bin/env bash
# Synthetic wrapper: hands the listener settings to another launcher.
set -euo pipefail
env LISTEN_PORT=8000 CONTEXT=131072 SLOTS=8 bash ./serve-inner.sh
