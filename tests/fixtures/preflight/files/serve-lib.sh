# Synthetic helper library: variables and functions only.
SEQS=${SEQS:-8}
MAXLEN=131072
take_lock() { exec 9> /run/serve.lock; flock 9; }
