#!/usr/bin/env bash
set -euo pipefail

BIN_PATH="${1:-./forward}"
OUT_CSV="${2:-forward_runtime.csv}"
B=32

if [[ ! -x "$BIN_PATH" ]]; then
  echo "Error: executable not found or not executable: $BIN_PATH" >&2
  exit 1
fi

echo "N,B,runtime_ms" > "$OUT_CSV"

for ((N=32; N<=32768; N*=2)); do
  "$BIN_PATH" "$N" "$B" >> "$OUT_CSV"
done
