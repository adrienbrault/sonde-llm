#!/bin/sh
# Stands in for nvidia-smi behind telemetry.command_prefix ["sh", <this script>, <dir>]: the n-th call prints
# <dir>/<n>.csv if it exists, else <dir>/default.csv, and hangs instead when <dir>/<n>.hang exists.
dir=$1
n=$(( $(cat "$dir/calls" 2>/dev/null || echo 0) + 1 ))
echo "$n" > "$dir/calls"
if [ -e "$dir/$n.hang" ]; then exec sleep 60; fi
if [ -e "$dir/$n.csv" ]; then cat "$dir/$n.csv"; else cat "$dir/default.csv"; fi
