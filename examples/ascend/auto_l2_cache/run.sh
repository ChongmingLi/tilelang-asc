#!/usr/bin/env bash
# One-shot experiment runner for the AutoL2Cache pass on Ascend (A5).
#
# Usage (repository root, after sourcing the Ascend environment):
#   bash examples/ascend/auto_l2_cache/run.sh                 # static checks + bench if NPU present
#   bash examples/ascend/auto_l2_cache/run.sh --build         # pip install -e . first
#   bash examples/ascend/auto_l2_cache/run.sh --skip-bench    # static checks only
#   bash examples/ascend/auto_l2_cache/run.sh --device        # also run device-correctness cases
#
# The script never edits the repository.  All artifacts go to --out-dir
# (default auto_l2_cache_out/).

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../../.." && pwd)"
OUT_DIR="${ROOT}/auto_l2_cache_out"
BUILD=0
DEVICE=0
SKIP_PYTEST=0
SKIP_E2E=0
SKIP_BENCH=0
SKIP_FULLCHAIN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build) BUILD=1 ;;
    --device) DEVICE=1 ;;
    --skip-pytest) SKIP_PYTEST=1 ;;
    --skip-e2e) SKIP_E2E=1 ;;
    --skip-bench) SKIP_BENCH=1 ;;
    --skip-fullchain) SKIP_FULLCHAIN=1 ;;
    --out-dir) OUT_DIR="$2"; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

cd "${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "${OUT_DIR}"

log() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }

# ---------------------------------------------------------------------------
# 0. environment
# ---------------------------------------------------------------------------
PY="${PYTHON:-python3}"

log "environment"
# Optional: the CANN distribution to use, for when the container default is
# older than the one tilelang's templates need:
#   CANN_SET_ENV=/data/shared/cann/cann93/cann-9.3.0-beta.1/set_env.sh bash run.sh
if [[ -n "${CANN_SET_ENV:-}" ]]; then
  # shellcheck disable=SC1090
  source "${CANN_SET_ENV}"
fi
# The stages import tilelang, which loads torch and torch_npu; a pair that
# cannot load together aborts before any check runs, so test it first.
if ! "$PY" -c "import tilelang" >/dev/null 2>&1; then
  echo "ERROR: '$PY' cannot import tilelang; pick another interpreter with PYTHON=/path/to/python" >&2
  exit 2
fi
export ASCEND_NPU_ARCH="${ASCEND_NPU_ARCH:-dav-3510}"
echo "  repo           : ${ROOT}"
echo "  ASCEND_NPU_ARCH: ${ASCEND_NPU_ARCH}"
echo "  python         : $("${PY}" -c 'import sys; print(sys.executable)')"
echo "  bisheng        : $(command -v bisheng || echo '<not found>')"
echo "  msprof         : $(command -v msprof || echo '<not found>')"

if [[ "${BUILD}" == "1" ]]; then
  log "build (pip install -e .)"
  "${PY}" -m pip install -e . -v --no-build-isolation
fi

"${PY}" - <<'PY'
import sys
try:
    import tilelang
    from tilelang.testing import ascend_backend_compiled
except Exception as err:  # noqa: BLE001
    print(f"FATAL: cannot import tilelang with the Ascend backend: {err}", file=sys.stderr)
    sys.exit(1)
print(f"  tilelang       : {tilelang.__version__} ({tilelang.__file__})")
print(f"  ascend backend : {ascend_backend_compiled()}")
if not ascend_backend_compiled():
    print("FATAL: Ascend backend is not built (configure with USE_ASCEND=ON)", file=sys.stderr)
    sys.exit(1)
PY

NPU_OK=0
if "${PY}" -c 'import torch, torch_npu; raise SystemExit(0 if torch.npu.is_available() else 1)' >/dev/null 2>&1; then
  NPU_OK=1
fi
echo "  NPU available  : ${NPU_OK}"

# ---------------------------------------------------------------------------
# 1. IR-level pytest suite (already in the repo)
# ---------------------------------------------------------------------------
if [[ "${SKIP_PYTEST}" == "0" ]]; then
  log "pytest: testing/ascend/transform/test_ascend_auto_l2_cache.py"
  "${PY}" -m pytest testing/ascend/transform/test_ascend_auto_l2_cache.py -x -q \
    --junitxml "${OUT_DIR}/pytest_auto_l2_cache.xml" | tee "${OUT_DIR}/pytest_auto_l2_cache.log"
fi

# ---------------------------------------------------------------------------
# 2. existing full-chain probe (decode defaults, all four DMA paths)
# ---------------------------------------------------------------------------
if [[ "${SKIP_FULLCHAIN}" == "0" ]]; then
  log "existing probe: example_l2_cache_full_chain.py (env,lower,codegen)"
  PROBE=examples/ascend/l2_cache_chain_exp/example_l2_cache_full_chain.py
  if [[ -f "${PROBE}" ]]; then
    "${PY}" "${PROBE}" --stage env,lower,codegen --out-dir "${OUT_DIR}/full_chain" \
      | tee "${OUT_DIR}/full_chain.log"
  else
    echo "  skipped: ${PROBE} not found"
  fi
fi

# ---------------------------------------------------------------------------
# 3. end-to-end functional checks (static)
# ---------------------------------------------------------------------------
if [[ "${SKIP_E2E}" == "0" ]]; then
  log "e2e static checks (annotations + lowered DMA operands)"
  "${PY}" examples/ascend/auto_l2_cache/e2e_check.py --out-dir "${OUT_DIR}/e2e" \
    | tee "${OUT_DIR}/e2e_static.log"
fi

# ---------------------------------------------------------------------------
# 4. end-to-end device correctness (optional)
# ---------------------------------------------------------------------------
if [[ "${DEVICE}" == "1" && "${NPU_OK}" == "1" ]]; then
  log "e2e device correctness"
  "${PY}" examples/ascend/auto_l2_cache/e2e_check.py --device --out-dir "${OUT_DIR}/e2e_device" \
    | tee "${OUT_DIR}/e2e_device.log"
fi

# ---------------------------------------------------------------------------
# 5. performance A/B (optional, needs NPU)
# ---------------------------------------------------------------------------
if [[ "${SKIP_BENCH}" == "0" && "${NPU_OK}" == "1" ]]; then
  log "performance A/B (stream / reuse / threshold)"
  "${PY}" examples/ascend/auto_l2_cache/bench.py --out-dir "${OUT_DIR}/bench" \
    | tee "${OUT_DIR}/bench.log"
fi

# ---------------------------------------------------------------------------
# 6. summary
# ---------------------------------------------------------------------------
log "summary"
OUT_DIR="${OUT_DIR}" "${PY}" - <<'PY'
import json
import os
from pathlib import Path

out = Path(os.environ["OUT_DIR"])
rows = []
for name in ("e2e/report.json", "e2e_device/report.json"):
    path = out / name
    if path.exists():
        rows += json.loads(path.read_text())
bad = [r for r in rows if r.get("status") != "OK"]
print(f"  e2e checks: {len(rows) - len(bad)} ok / {len(bad)} bad")
for r in bad:
    print(f"    FAIL {r.get('case')}: {r.get('note', '')} {r.get('notes', '')}")
bench = out / "bench/bench.json"
if bench.exists():
    print(f"  bench rows: {len(json.loads(bench.read_text()))}")
print(f"  artifacts : {out.resolve()}")
PY

echo
echo "Done.  See ${OUT_DIR} for logs and reports."
