#!/usr/bin/env bash
# AutoL2Cache full experiment on an Ascend 950 (A5) server.
#
#   bash examples/ascend/l2_cache_pass_exp/run_all.sh                 # S0-S7
#   STAGES=0,1,2 bash examples/ascend/l2_cache_pass_exp/run_all.sh   # pick stages
#   L2EXP_FULL_REGRESSION=1 bash examples/ascend/l2_cache_pass_exp/run_all.sh   # + S8
#
# Assumes tilelang has already been built from this checkout (EXPERIMENT.md
# step 2). Every stage logs to $L2EXP_OUT/logs/<stage>.log; Report-based
# stages also write $L2EXP_OUT/<stage>.json. Exit status is non-zero if any
# stage that ran reported a FAIL or ERROR.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
EXP="examples/ascend/l2_cache_pass_exp"
PY="${PYTHON:-python}"
OUT="${L2EXP_OUT:-$ROOT/l2_cache_pass_exp_out}"
LOGS="$OUT/logs"
mkdir -p "$LOGS"
# SUMMARY.md describes this run only; never merge stale JSON from an earlier
# partial run in the same output directory.
rm -f "$OUT"/s[0-9]_*.json "$OUT/s5_verbose_sites.json" "$OUT/SUMMARY.md"
export PYTHONPATH="$ROOT:$ROOT/examples/ascend:${PYTHONPATH:-}"
export TILELANG_DEFAULT_TARGET="${TILELANG_DEFAULT_TARGET:-ascend}"   # AscendC backend, not PTO
export ASCEND_NPU_ARCH="${ASCEND_NPU_ARCH:-dav-3510}"
export PYTHONDONTWRITEBYTECODE=1
STAGES="${STAGES:-0,1,2,3,4,5,6,7}"

has() { [[ ",$STAGES," == *",$1,"* ]]; }

# Load CANN like the CI does (ascend950-ci.yml) unless the caller already did.
if ! command -v bisheng >/dev/null 2>&1; then
  for f in "${ASCEND_HOME_PATH:-}/set_env.sh" "${ASCEND_TOOLKIT_HOME:-}/set_env.sh" \
           /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/cann-*/set_env.sh; do
    if [[ -f "$f" ]]; then source "$f"; break; fi
  done
fi
export LD_LIBRARY_PATH="/usr/local/Ascend/lib64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver_libs:${LD_LIBRARY_PATH:-}"

RESULT="$OUT/stage_status.txt"
: > "$RESULT"
overall=0

run() { # name, then the command
  local name="$1"; shift
  local start=$SECONDS
  echo; echo "=== [$name] $*"
  if "$@" > "$LOGS/$name.log" 2>&1; then rc=0; else rc=$?; fi
  echo "=== [$name] exit=$rc ($((SECONDS - start)) s) log: $LOGS/$name.log"
  tail -n 3 "$LOGS/$name.log" | sed 's/^/    /'
  printf '%s\t%s\t%s\n' "$name" "$rc" "$((SECONDS - start))" >> "$RESULT"
  [[ $rc -ne 0 ]] && overall=1
  return 0
}

echo "repo: $ROOT"
echo "out:  $OUT"
echo "stages: $STAGES"

if has 0; then run s0_env "$PY" "$EXP/s0_env.py" --out-dir "$OUT"; fi

if has 1; then
  # The pass file has 13 test functions / 18 collected cases, then run every
  # host-only transform test that touches copy lowering.
  run s1_unit_tests "$PY" -m pytest -v -p no:cacheprovider "testing/ascend/transform/test_ascend_auto_l2_cache.py"
  run s1_transform_tests "$PY" -m pytest -q -p no:cacheprovider -x -n 8 testing/ascend/transform
fi

if has 2; then run s2_ir_matrix "$PY" "$EXP/s2_ir_matrix.py" --out-dir "$OUT"; fi
if has 3; then run s3_codegen "$PY" "$EXP/s3_codegen.py" --out-dir "$OUT"; fi
if has 5; then run s5_verbose "$PY" "$EXP/s5_verbose.py" --out-dir "$OUT"; fi

# Correctness and performance are gated by all requested static stages. This
# prevents interpreting device numbers after an environment/IR/codegen mismatch.
if [[ $overall -eq 0 ]]; then
  if has 4; then run s4_device_correctness "$PY" "$EXP/s4_device_correctness.py" --out-dir "$OUT"; fi
else
  if has 4; then printf 's4_device_correctness\tSKIP\t0\n' >> "$RESULT"; fi
fi
if [[ $overall -eq 0 ]]; then
  if has 6; then run s6_threshold "$PY" "$EXP/s6_threshold.py" --out-dir "$OUT"; fi
else
  if has 6; then printf 's6_threshold\tSKIP\t0\n' >> "$RESULT"; fi
fi
if [[ $overall -eq 0 ]]; then
  if has 7; then run s7_perf "$PY" "$EXP/s7_perf.py" --out-dir "$OUT"; fi
else
  if has 7; then printf 's7_perf\tSKIP\t0\n' >> "$RESULT"; fi
fi

if [[ "${L2EXP_FULL_REGRESSION:-0}" == "1" ]]; then
  run s8_examples "$PY" -m pytest -q -p no:cacheprovider -n 4 examples/ascend
  run s8_ascend_tests "$PY" -m pytest -q -p no:cacheprovider -n 32 -m "not pto" testing/ascend
fi

run summary "$PY" "$EXP/summarize.py" --out-dir "$OUT"
echo; echo "stage status (name, exit code, seconds):"; cat "$RESULT"
echo "summary: $OUT/SUMMARY.md"
exit $overall
