#!/usr/bin/env bash
# Synthetic launcher: TabbyAPI over two GPUs, its generated config carrying the Day-0 settings.
PORT=${PORT:-5000}
CFG=config.yml
cat > "$CFG" <<YML
network:
  host: 0.0.0.0
model:
  model_name: example-exl3
  max_seq_len: 131072
  max_batch_size: 8
  cache_mode: ${CACHE_MODE:-8,8}
  gpu_split: [${GPU_SPLIT:-24, 24}]
  tensor_parallel: ${TP:-true}
  tool_format: example_tools
  reasoning: true
  vision: true
YML
exec python3 main.py --config "$CFG" --port "$PORT"
