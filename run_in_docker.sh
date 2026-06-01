#!/usr/bin/env bash
# Execute every lesson inside the container with Triton's CPU interpreter.
# Each file's harness runs the real @triton.jit kernel and asserts it matches
# the PyTorch reference (torch.allclose). Exit status per file = pass/fail.
set -u

echo "== environment =="
python3 -c "import triton, torch; print('triton', triton.__version__, '| torch', torch.__version__)"
echo "TRITON_INTERPRET=${TRITON_INTERPRET:-unset}"
echo

pass=0
fail=0
failed_files=""

for f in $(ls | grep -E '^[0-9]{2}_.*\.py$' | sort); do
  echo "=================== $f ==================="
  if TRITON_INTERPRET=1 python3 "$f"; then
    echo ">>> $f: PASS"
    pass=$((pass + 1))
  else
    echo ">>> $f: FAIL"
    fail=$((fail + 1))
    failed_files="$failed_files $f"
  fi
  echo
done

echo "================ SUMMARY ================"
echo "passed: $pass   failed: $fail"
[ -n "$failed_files" ] && echo "failing:$failed_files"
exit 0
