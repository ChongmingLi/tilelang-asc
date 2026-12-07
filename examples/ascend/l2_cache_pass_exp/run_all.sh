#!/usr/bin/env bash
# Runs the stages of the AutoL2Cache full-chain experiment in order.
#
#   bash examples/ascend/l2_cache_pass_exp/run_all.sh              # S0-S5
#   STAGES=0,1,2 bash examples/ascend/l2_cache_pass_exp/run_all.sh # selected stages
#   L2EXP_OUT=/tmp/l2 bash examples/ascend/l2_cache_pass_exp/run_all.sh
#   L2EXP_IGNORE_STATIC=1 bash examples/ascend/l2_cache_pass_exp/run_all.sh  # run the device stages even if S2/S3 failed
#
# S0 environment, S1 unit tests, S2 static chain (IR, lowered IR, source),
# S3 device binary, S4 device correctness, S5 performance. S2 and S3 need the
# Ascend backend built; S3 also needs bisheng; S4 and S5 need an NPU.
#
# Every stage writes <out-dir>/logs/<stage>.log; the result JSON files and
# SUMMARY.md are written next to them. The exit status is non-zero when a
# check failed or a stage could not run.

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../../.." && pwd)"
OUT_DIR="${L2EXP_OUT:-$ROOT/l2_cache_pass_exp_out}"
STAGES="${STAGES:-0,1,2,3,4,5}"
PY="${PYTHON:-python3}"
STAGE_TIMEOUT="${STAGE_TIMEOUT:-5400}"

has_stage() { [[ ",$STAGES," == *",$1,"* ]]; }

cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT_DIR/logs"
: > "$OUT_DIR/stage_status.txt"
declare -A RC

run_stage() {
  local number="$1" name="$2"
  shift 2
  local log="$OUT_DIR/logs/S${number}_${name}.log"
  local start=$SECONDS
  printf '\n== S%s %s ==\n' "$number" "$name"
  timeout "$STAGE_TIMEOUT" "$@" > "$log" 2>&1
  local rc=$?
  RC["S$number"]=$rc
  echo "S$number $name rc=$rc seconds=$((SECONDS - start))" | tee -a "$OUT_DIR/stage_status.txt"
  if [[ $rc -ne 0 ]]; then
    echo "--- last lines of $log ---"
    tail -n 25 "$log"
  fi
}

# S0 exits with status 3 when the toolkit cannot compile tilelang device code.
device_compile_broken() {
  [[ "${RC[S0]:-0}" -eq 3 ]]
}

# Succeeds when S2 or S3 ran and failed; the device stages are then skipped.
static_failed() {
  local bad=()
  for number in 2 3; do
    if has_stage "$number" && [[ "${RC[S$number]:-0}" -ne 0 ]]; then bad+=("S$number"); fi
  done
  [[ ${#bad[@]} -eq 0 || "${L2EXP_IGNORE_STATIC:-0}" == "1" ]] && return 1
  STATIC_FAILURES="${bad[*]}"
  return 0
}

npu_visible() {
  "$PY" -c 'import torch, torch_npu, sys; sys.exit(0 if torch.npu.is_available() else 1)' >/dev/null 2>&1
}

if has_stage 0; then
  run_stage 0 env "$PY" "$HERE/s0_env.py" --out-dir "$OUT_DIR"
fi

if has_stage 1; then
  run_stage 1 pytest "$PY" -m pytest -q "${L2EXP_PYTEST_TARGET:-testing/ascend/transform/test_ascend_auto_l2_cache.py}" \
    --junitxml "$OUT_DIR/logs/S1_pytest.xml" ${L2EXP_PYTEST_EXTRA:-}
fi

if has_stage 2; then
  run_stage 2 static-chain "$PY" "$HERE/s2_static_chain.py" --out-dir "$OUT_DIR"
fi

if device_compile_broken; then
  echo "Skipping S3, S4 and S5: S0 found that this machine cannot compile tilelang device code (see logs/S0_env.log)."
  echo "S3 S4 S5 skipped: device code does not compile on this machine" >> "$OUT_DIR/stage_status.txt"
elif has_stage 3 && ! static_failed; then
  run_stage 3 binary "$PY" "$HERE/s3_binary.py" --out-dir "$OUT_DIR"
fi

if has_stage 4 || has_stage 5; then
  if device_compile_broken; then
    :
  elif static_failed; then
    echo "Skipping the device stages because ${STATIC_FAILURES} failed. Fix the static stages first, or set L2EXP_IGNORE_STATIC=1."
    echo "S4 S5 skipped: ${STATIC_FAILURES} failed" >> "$OUT_DIR/stage_status.txt"
  elif ! npu_visible; then
    echo "No NPU is visible: skipping S4 and S5."
    echo "S4 S5 skipped: no NPU" >> "$OUT_DIR/stage_status.txt"
  else
    if has_stage 4; then
      run_stage 4 device "$PY" "$HERE/s4_device.py" --out-dir "$OUT_DIR"
    fi
    if has_stage 5; then
      run_stage 5 perf "$PY" "$HERE/s5_perf.py" --out-dir "$OUT_DIR" ${L2EXP_PERF_ARGS:-}
    fi
  fi
fi

printf '\n== summary ==\n'
"$PY" "$HERE/summarize.py" --out-dir "$OUT_DIR" > "$OUT_DIR/logs/summary.log" 2>&1
summary_rc=$?
cat "$OUT_DIR/logs/summary.log"
exit $summary_rc