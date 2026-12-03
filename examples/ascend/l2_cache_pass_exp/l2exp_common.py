"""Shared helpers for the AutoL2Cache (``tl.AutoL2Cache``) server experiments.

The scripts in this directory exercise the pass at three levels:

1. TIR: which ``tl.tileop.ascend_copy`` sites receive ``l2_cache_ctrl_auto``.
2. Lowering / codegen: the L2 operand of every DMA call in the lowered IR and
   in the generated AscendC source.
3. Device: correctness and latency of the compiled kernels on an Ascend 950.

Run from the repository root with the local checkout first on ``sys.path``
(``PYTHONPATH=.``) so the freshly built backend is the one being tested.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

MIB = 1 << 20

# PassContext keys; mirror tilelang.transform.pass_config.PassConfigKey.
ENABLE_KEY = "tl.enable_auto_l2_cache"
VERBOSE_KEY = "tl.auto_l2_cache_verbose"
EXPERIMENTAL_KEY = "tl.auto_l2_cache_experimental"
SIZE_KEY = "tl.l2_cache_size_bytes"

# Annotation keys written by the pass / read by copy lowering.
AUTO_KEY = "l2_cache_ctrl_auto"
USER_KEY = "l2_cache_ctrl"
REASON_KEY = "l2_cache_policy_reason"

ARCH = "dav-3510"
OTHER_ARCH = "dav-c220"  # no hardware profile: the pass must be a no-op.

# Default dav-3510 profile: 128 MiB L2, bypass threshold = capacity / 4.
DEFAULT_L2_BYTES = 128 * MIB
DEFAULT_THRESHOLD = DEFAULT_L2_BYTES // 4

# DMA path -> (lowered builtin, index of its L2 operand, codegen cast type).
PATHS = {
    "gm2ub": ("tl.ascend_copy_gm_to_ubuf", 8, "asc_load_l2_cache_mode"),
    "ub2gm": ("tl.ascend_copy_ubuf_to_gm", 5, "asc_store_l2_cache_mode"),
    "gm2l1": ("tl.ascend_copy_gm_to_cbuf", 4, "asc_load_l2_cache_mode"),
    "l0c2gm": ("tl.ascend_copy_matrix_cc_to_gm", 7, "asc_store_l2_cache_mode"),
}
PATH_DEFAULT = {"gm2ub": 0, "ub2gm": 4, "gm2l1": 0, "l0c2gm": 0}
LOAD_CAST, STORE_CAST = "asc_load_l2_cache_mode", "asc_store_l2_cache_mode"

# One verbose line of the pass:
#   [AutoL2Cache] X load: streaming load bypasses L2 (bypass from 33554432 bytes; footprint >= 67108864)
VERBOSE_RE = re.compile(
    r"\[AutoL2Cache\] (\S+) (load|store): (.*?) \(bypass from (-?\d+) bytes; footprint >= (-?\d+)\)"
)

REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# Pass configuration
# ---------------------------------------------------------------------------


def l2_config(enabled=True, verbose=False, experimental=False, l2_bytes=None) -> dict:
    """PassContext config for one AutoL2Cache run.

    ``enabled=None`` omits the enable key to test the pipeline's default-off
    behavior. ``l2_bytes=None`` keeps the 128 MiB / 32 MiB hardware profile.
    """
    cfg = {
        VERBOSE_KEY: bool(verbose),
        EXPERIMENTAL_KEY: bool(experimental),
    }
    if enabled is not None:
        cfg[ENABLE_KEY] = bool(enabled)
    if l2_bytes is not None:
        cfg[SIZE_KEY] = int(l2_bytes)
    return cfg


def snapshot_before_l2_pass(func, target="ascend"):
    """Run the Ascend pipeline prefix up to, not including, AutoL2Cache.

    The pass list mirrors tilelang/ascend/pipeline.py so the IR handed to the
    pass is the IR it sees in a real ``tilelang.compile``. Optional,
    context-gated passes (LetInline, race check, PTO normalisation) are left
    out because the experiment never enables them.
    """
    import tilelang  # noqa: F401
    from tilelang import tvm
    from tilelang import transform as tl_transform
    from tilelang.ascend import transform as ascend
    from tvm import tirx

    target = tvm.target.Target(target)
    mod = tvm.IRModule({"main": func.with_attr("global_symbol", "main")})
    mod = tirx.transform.BindTarget(target)(mod)
    mod = tl_transform.MaterializeKernelLaunch(
        lower_grid_binding=True,
        lower_thread_binding=False,
        default_threads=None,
        unsupported_annotations=["cluster_dims"],
        launch_dim_tags=["cthread"],
    )(mod)
    mod = tl_transform.AddWrapperForSingleBufStore()(mod)
    mod = tl_transform.LegalizeNegativeIndex()(mod)
    mod = tl_transform.InjectAssumes()(mod)
    mod = ascend.RewriteDualCopy()(mod)
    mod = ascend.LegalizeSimdMerging()(mod)
    mod = tl_transform.Simplify()(mod)
    mod = tl_transform.CanonicalizeLegacyReducer()(mod)
    mod = tl_transform.VerifyReducerEpoch()(mod)
    mod = tl_transform.VerifyBufferInit()(mod)
    mod = ascend.UnrollLoopSkipVF()(mod)
    mod = tl_transform.Simplify()(mod)
    mod = ascend.AscendLayoutInference()(mod)
    mod = tl_transform.ReducerPlanAndMaterialize()(mod)
    mod = ascend.NormalizeAscendFractalStorage()(mod)
    mod = ascend.InsertNd2Nz()(mod)
    tilelang.ascend.analysis.VFChecker()(mod)
    mod = ascend.AscendInsertOOBPadding()(mod)
    return mod


def run_pass(mod, arch=ARCH, **flags):
    """Run AutoL2Cache on ``mod`` under the given configuration (see l2_config)."""
    from tilelang import tvm
    from tilelang.ascend import transform as ascend

    with tvm.transform.PassContext(config=l2_config(**flags)):
        return ascend.AutoL2Cache(arch)(mod)


def run_pipeline(func, target="ascend", **flags):
    """Run the pipeline prefix and then the pass, as the real pipeline does."""
    return run_pass(snapshot_before_l2_pass(func, target), **flags)


# ---------------------------------------------------------------------------
# IR / source inspection
# ---------------------------------------------------------------------------


def _int(value):
    return None if value is None else int(value)


def _text(value):
    return None if value is None else str(value.value if hasattr(value, "value") else value)


def _calls(ir):
    from tilelang import tvm
    from tvm import tirx
    from tvm.tirx.stmt_functor import post_order_visit

    if isinstance(ir, tvm.IRModule):
        bodies = [func.body for func in ir.functions.values()]
    else:
        bodies = [ir.body]
    found = []
    for body in bodies:
        post_order_visit(body, lambda node: found.append(node) if isinstance(node, tirx.Call) else None)
    return [call for call in found if isinstance(call.op, tvm.ir.Op)]


def _region_scope(region):
    """Storage scope of the buffer viewed by a semantic ``tl.region`` call."""
    from tvm import tirx

    if not isinstance(region, tirx.Call) or not region.args:
        return None
    base = region.args[0]
    return base.buffer.scope() if isinstance(base, tirx.BufferLoad) else None


def copy_annotations(mod):
    """Auto / user L2 annotation and GM status of every semantic copy."""
    rows = []
    for call in _calls(mod):
        if call.op.name != "tl.tileop.ascend_copy":
            continue
        ann = call.annotations
        src_scope = _region_scope(call.args[0])
        dst_scope = _region_scope(call.args[1])
        rows.append(
            {
                "auto": _int(ann.get(AUTO_KEY)),
                "user": _int(ann.get(USER_KEY)),
                "reason": _text(ann.get(REASON_KEY)),
                "src_scope": src_scope,
                "dst_scope": dst_scope,
                "gm": src_scope == "global" or dst_scope == "global",
            }
        )
    return rows


def auto_modes(mod):
    """Sorted list of l2_cache_ctrl_auto values (None = path default)."""
    return sorted((row["auto"] for row in copy_annotations(mod)), key=lambda v: (v is None, v))


def lowered_operands(func, target="ascend", return_ir=False):
    """L2 operand of every lowered DMA call, grouped by path.

    Honors the PassContext that is current when called. With ``return_ir``,
    also returns the device TIR script for independent artifact inspection.
    """
    import tilelang

    device_mod = tilelang.lower(func, target=target).device_mod
    out = {path: [] for path in PATHS}
    names = {info[0]: path for path, info in PATHS.items()}
    for call in _calls(device_mod):
        path = names.get(call.op.name)
        if path is not None:
            out[path].append(_int(call.args[PATHS[path][1]]))
    return (out, device_mod.script()) if return_ir else out


def source_operands(source):
    """Integers inside static_cast<asc_*_l2_cache_mode>(N) in generated source."""
    out = {}
    for cast in (LOAD_CAST, STORE_CAST):
        out[cast] = [int(m) for m in re.findall(r"static_cast<" + cast + r">\s*\(\s*(\d+)\s*\)", source)]
    return out


def compile_kernel(func, target="ascend", **flags):
    """Compile with explicit, cache-keyed AutoL2Cache pass configuration."""
    import tilelang
    from tilelang import tvm

    cfg = l2_config(**flags)
    # The explicit pass_configs argument is part of JITKernel's cache key. The
    # ambient context alone is not: using only the context can reuse an off
    # kernel for an on/experimental request and invalidate the experiment.
    with tvm.transform.PassContext(config=cfg):
        return tilelang.compile(func, target=target, out_idx=None, pass_configs=cfg)


def parse_verbose(text):
    """Rows parsed from captured verbose logs."""
    rows = []
    for m in VERBOSE_RE.finditer(text):
        rows.append(
            {
                "buffer": m.group(1),
                "kind": m.group(2),
                "reason": m.group(3),
                "bypass_from": int(m.group(4)),
                "footprint": int(m.group(5)),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


def npu_facts():
    """What the host reports about the NPU; every field may be missing."""
    facts = {}
    try:
        out = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=60)
        facts["npu_smi"] = out.stdout.strip()
    except (OSError, subprocess.SubprocessError) as err:  # noqa: BLE001
        facts["npu_smi"] = f"unavailable: {err}"
    try:
        import torch
        import torch_npu  # noqa: F401

        facts["torch"] = torch.__version__
        facts["torch_npu_available"] = bool(torch.npu.is_available())
        if facts["torch_npu_available"]:
            facts["device_name"] = str(torch.npu.get_device_name(0))
    except Exception as err:  # noqa: BLE001 - the host may have no torch_npu
        facts["torch_npu_error"] = f"{type(err).__name__}: {err}"
    try:
        from tilelang.carver.arch.driver.ascend_driver import (
            get_l2_cache_size,
            get_num_cube_cores,
            get_num_vector_cores,
        )

        facts["driver_l2_bytes"] = get_l2_cache_size(0)
        facts["vector_cores"] = get_num_vector_cores(0)
        facts["cube_cores"] = get_num_cube_cores(0)
    except Exception as err:  # noqa: BLE001
        facts["driver_error"] = f"{type(err).__name__}: {err}"
    return facts


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


class Report:
    """Collects (stage, case, expected, actual, status) rows and saves JSON."""

    def __init__(self, stage: str):
        self.stage = stage
        self.rows: list[dict] = []
        self.extra: dict = {}

    def add(self, case, expected, actual, status, note=""):
        assert status in ("OK", "FAIL", "SKIP", "ERROR"), status
        self.rows.append(
            {"stage": self.stage, "case": case, "expected": str(expected), "actual": str(actual), "status": status, "note": note}
        )
        mark = {"OK": "ok  ", "FAIL": "FAIL", "SKIP": "skip", "ERROR": "ERR "}[status]
        print(f"  [{mark}] {case}: expected={expected} actual={actual}" + (f" ({note})" if note else ""))
        return status == "OK"

    def check(self, case, expected, actual, note=""):
        return self.add(case, expected, actual, "OK" if expected == actual else "FAIL", note)

    def skipped(self, case, why):
        return self.add(case, "-", why, "SKIP")

    def error(self, case, err):
        return self.add(case, "-", f"{type(err).__name__}: {str(err).splitlines()[0] if str(err) else ''}", "ERROR")

    @property
    def failed(self):
        return any(row["status"] in ("FAIL", "ERROR") for row in self.rows)

    def save(self, out_dir):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{self.stage}.json"
        counts = {s: sum(r["status"] == s for r in self.rows) for s in ("OK", "FAIL", "SKIP", "ERROR")}
        payload = {"stage": self.stage, "counts": counts, "rows": self.rows, "extra": self.extra}
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n{self.stage}: {counts}  -> {path}")
        return counts


def finish(report: Report, out_dir):
    counts = report.save(out_dir)
    return 1 if counts["FAIL"] or counts["ERROR"] else 0


def repo_path(*parts):
    return REPO_ROOT.joinpath(*parts)


def add_repo_to_path():
    """Put the repository root and examples/ascend on sys.path."""
    examples = str(REPO_ROOT / "examples" / "ascend")
    for entry in (str(REPO_ROOT), examples):
        if entry not in sys.path:
            sys.path.insert(0, entry)
