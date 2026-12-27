#!/usr/bin/env bash
# Run the lesson examples and edge cases in Triton's CPU interpreter.
set -eu
cd "$(dirname "$0")"
export TRITON_INTERPRET=1
python3 -c 'import triton, torch; print("triton", triton.__version__, "| torch", torch.__version__)'

for file in [0-9][0-9]_*.py; do
  echo "== $file =="
  python3 "$file"
done
python3 -m unittest -v test_kernels
