#!/usr/bin/env bash
# Synthetic launcher: a script that writes a TabbyAPI-shaped config and runs a validator over it, never a server.
set -euo pipefail
CFG=config.yml
cat > "$CFG" <<YML
network:
  host: 0.0.0.0
model:
  model_name: example-exl3
  max_seq_len: 131072
  max_batch_size: 8
  tool_format: example_tools
  reasoning: true
  vision: true
YML
python3 /opt/validate.py --config "$CFG"
exit 0
