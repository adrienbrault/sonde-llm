#!/usr/bin/env bash
# Synthetic launcher: TabbyAPI whose listener comes from the generated config, not from $PORT.
PORT=${PORT:-5000}
CFG=config.yml
cat > "$CFG" <<YML
network:
  host: 0.0.0.0
  port: 5001
model:
  model_name: example-exl3
  max_seq_len: 131072
  max_batch_size: 8
  tool_format: example_tools
  reasoning: true
  vision: true
YML
exec python3 main.py --config "$CFG"
