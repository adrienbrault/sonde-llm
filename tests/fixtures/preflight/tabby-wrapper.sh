#!/usr/bin/env bash
# Synthetic launcher: TabbyAPI runs behind a wrapper script in a container that bind-mounts the generated config.
set -uo pipefail
PORT=${PORT:-5000}
CFG=/opt/serve/config.yml
cat > "$CFG" <<YML
model:
  model_name: example-exl3
  max_seq_len: 131072
  max_batch_size: 8
  tool_format: example_tools
  reasoning: true
  vision: true
network:
  web_ui: false
YML
# Validate the config inside the image first: this container serves nothing.
docker run --rm -v "$CFG":/app/config.yml:ro --entrypoint python3 example/tabby -c "import config" || exit 3
docker run -d --name tabby -p 0.0.0.0:$PORT:$PORT -v "$CFG":/app/config.yml:ro \
  -v /opt/serve/audit_wrapper.py:/app/audit_wrapper.py:ro \
  --entrypoint python3 example/tabby audit_wrapper.py --host 0.0.0.0 --port $PORT --disable-auth true
