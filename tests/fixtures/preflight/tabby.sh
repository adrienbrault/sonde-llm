#!/usr/bin/env bash
# Synthetic launcher: TabbyAPI with a generated config.
PORT=${PORT:-5000}
CFG=config.yml
cat > "$CFG" <<YML
network:
  host: 0.0.0.0
model:
  model_name: example-exl3
  max_seq_len: ${MAX_SEQ_LEN:-131072}
  max_batch_size: ${BATCH:-8}
  tool_format: example_tools # matches the template
  reasoning: true
  vision: ${VISION:-true}
YML
exec python3 main.py --config "$CFG" --port "$PORT"
