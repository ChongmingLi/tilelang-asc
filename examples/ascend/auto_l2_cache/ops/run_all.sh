#!/usr/bin/env bash
# AutoL2Cache operator experiments: static analysis, then device correctness and timing.
#
#   bash examples/ascend/auto_l2_cache/ops/run_all.sh
#   bash examples/ascend/auto_l2_cache/ops/run_all.sh --only add_rmsnorm_4096x4096,softmax_8192x4096
#   bash examples/ascend/auto_l2_cache/ops/run_all.sh --samples 3 --no-hot
#
# Needs a built tilelang with the Ascend backend and, for the second stage, an NPU.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../../../.." && pwd)"
OUT_DIR="${ROOT}/auto_l2_cache_ops_out"
ONLY="*"
SAMPLES=11
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift ;;
    --only) ONLY="$2"; shift ;;
    --samples) SAMPLES="$2"; shift ;;
    --no-hot) EXTRA+=("--no-hot") ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

cd "${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_NPU_ARCH="${ASCEND_NPU_ARCH:-dav-3510}"
PY="${PYTHON:-python3}"

if [[ -n "${CANN_SET_ENV:-}" ]]; then
  # shellcheck disable=SC1090
  source "${CANN_SET_ENV}"
fi

mkdir -p "${OUT_DIR}"

echo "== stage 1: static access-pattern analysis"
"${PY}" -u "${HERE}/analyze.py" --out-dir "${OUT_DIR}" --only "${ONLY}" | tee "${OUT_DIR}/analyze.log"

echo "== stage 2: device correctness and timing"
"${PY}" -u "${HERE}/bench.py" --out-dir "${OUT_DIR}" --only "${ONLY}" --samples "${SAMPLES}" "${EXTRA[@]}" | tee "${OUT_DIR}/bench.log"
