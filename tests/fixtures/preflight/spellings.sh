#!/usr/bin/env bash
# Synthetic launcher: vLLM's underscore and dotted spellings override the dashed flags.
exec vllm serve /models/example --port 8000 --max-model-len 131072 --max-num-seqs 8 --enable-prefix-caching \
  --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser example_tools \
  --reasoning-parser example_think --max_num_seqs 2 --no_enable_prefix_caching --limit-mm-per-prompt.image 4
