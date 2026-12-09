"""Full-chain experiment for the Ascend L2 cache hint (``l2_cache_ctrl``).

The probe follows the same value through every layer of the stack:

  L1 Python boundary   ``l2_cache_ctrl`` name -> integer
                       (``tilelang/ascend/language/copy_op.py``)
  L2 TIR               ``tl.tileop.ascend_copy`` annotations["l2_cache_ctrl"]
  L3 Lower             builtin arg of ``tl.ascend_copy_{gm_to_ubuf, ubuf_to_gm,
                       gm_to_cbuf, matrix_cc_to_gm}``
  L4 Codegen           ``static_cast<asc_{load,store}_l2_cache_mode>(N)`` for
                       AscendC, bare immediate / mnemonic for PTO
  L5 Device            every documented-legal value on every GM-crossing DMA
                       path still produces correct data
  L6 Hardware          the same kernel times differently for reuse vs bypass
                       policies (msprof), i.e. the hint reaches the L2 controller

DMA paths exercised (the only four that carry an L2 control field):

  gm2ub   GM -> UB   T.copy(gm, ub, l2_cache_ctrl=...)
  ub2gm   UB -> GM   T.copy(ub, gm, l2_cache_ctrl=...)
  gm2l1   GM -> L1   T.copy(gm, l1, l2_cache_ctrl=...)   (ND2NZ, then a GEMM)
  l0c2gm  L0C -> GM  T.copy(l0c, gm, l2_cache_ctrl=...)  (after a GEMM)

Usage on an Ascend 950 host (repository root, from source build):

    # L1-L4 only: no NPU, no bisheng
    python examples/ascend/l2_cache_chain_exp/example_l2_cache_full_chain.py

    # everything, including device correctness and the msprof timing probe
    python examples/ascend/l2_cache_chain_exp/example_l2_cache_full_chain.py --stage all \
        --run-device --bench

    # hardware behaviour only, sweep the working set to locate L2 capacity
    python examples/ascend/l2_cache_chain_exp/example_l2_cache_full_chain.py --stage perf --bench \
        --reuse-sizes 4,8,16,32,64,128,192

Policy values follow the dav-3510 (Ascend 950) enums, see
``tilelang/ascend/language/copy_op.py`` and ``src/ascend/op/copy.cc``:

  LD (gm2ub)        : 0, 1, 2, 4, 5, 6
  LD (gm2l1)        : 0, 1, 2, 4
  ST (ub2gm)        : 0, 1, 2, 4, 12
  ST (l0c2gm)       : 0, 1, 2, 4

tilelang's name table is a superset, so ``--include-illegal`` additionally
pushes the values dav-3510 does not define. That path is off by default: an
undefined immediate can abort the device.
"""

# Keep annotations eager: nested PrimFunc shapes reference factory-local values, which
# eager ``get_type_hints`` cannot resolve from postponed annotation strings.
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import tilelang

try:
    import tilelang.ascend.language as T
except ModuleNotFoundError as err:  # pragma: no cover - environment guard
    raise SystemExit(
        f"error: {err}\n"
        "The interpreter resolved tilelang to a copy without the Ascend backend.\n"
        "Run from the repository root with the local package first:\n"
        "    PYTHONPATH=. python examples/ascend/l2_cache_chain_exp/example_l2_cache_full_chain.py"
    ) from None

# ---------------------------------------------------------------------------
# Probes and policy tables
# ---------------------------------------------------------------------------

ROWS, COLS, DTYPE = 64, 512, "bfloat16"  # one 64 KiB GM<->UB tile
M = N = K = 64  # one 64x64x64 bf16 GEMM, feeds both L1 and L0C

# Lowered builtin op, L2 control arg index, codegen cast type, source call name.
PATH_INFO = {
    "gm2ub": ("tl.ascend_copy_gm_to_ubuf", 8, "asc_load_l2_cache_mode", "asc_copy_gm2ub_align"),
    "ub2gm": ("tl.ascend_copy_ubuf_to_gm", 5, "asc_store_l2_cache_mode", "asc_copy_ub2gm_align"),
    "gm2l1": ("tl.ascend_copy_gm_to_cbuf", 4, "asc_load_l2_cache_mode", "asc_copy_gm2l1_nd2nz"),
    "l0c2gm": ("tl.ascend_copy_matrix_cc_to_gm", 7, "asc_store_l2_cache_mode", "asc_copy_l0c2gm"),
}

# Values dav-3510 actually defines, per path (see the enum docs cited above).
LEGAL = {
    "gm2ub": (0, 1, 2, 4, 5, 6),
    "gm2l1": (0, 1, 2, 4),
    "ub2gm": (0, 1, 2, 4, 12),
    "l0c2gm": (0, 1, 2, 4),
}

# Path default applied by copy.cc when the annotation is absent
# (L2CacheCtrlOr default; UB->GM uses kStoreDefaultL2CacheCtrl=4).
DEFAULT_CTRL = {"gm2ub": 0, "ub2gm": 4, "gm2l1": 0, "l0c2gm": 0}

# tilelang's LD/ST namespaces (mirrors copy_op.py::_L2_CACHE_CTRL_MAP).
LOAD_NAMES = {
    0: "normal_fv",
    1: "normal_lv",
    2: "normal_pers",
    3: "normal_pref",
    4: "notalloc_keep",
    5: "notalloc_clean",
    6: "notalloc_drop",
}
STORE_NAMES = {0: "normal_fv", 1: "normal_lv", 2: "normal_pers", 3: "normal_red", 4: "notalloc_ci", 5: "notalloc_pw", 6: "notalloc_pi"}

# PTO UB->GM emits the mnemonic instead of the integer (codegen_pto.cc kNames).
PTO_ST_MNEMONICS = [
    "nmfv",
    "nmlv",
    "nmprs",
    "nmred",
    "naci",
    "napw",
    "napi",
    "nared",
    "wbhfv",
    "wbhlv",
    "wbhprs",
    "wbhred",
    "wtsfv",
    "wtslv",
    "wtsprs",
    "wtsred",
]


def build_probe(path: str, ctrl: int | None):
    """Smallest kernel that exercises ``path`` once with ``ctrl`` on that DMA.

    ``ctrl=None`` leaves the annotation off so the path default is observable.
    """
    if path in ("gm2ub", "ub2gm"):

        @T.prim_func
        def main(KV: T.Tensor((ROWS, COLS), DTYPE), OUT: T.Tensor((ROWS, COLS), DTYPE)):
            with T.Kernel(1):
                ub = T.alloc_shared((ROWS, COLS), DTYPE)
                T.copy(KV, ub, l2_cache_ctrl=ctrl if path == "gm2ub" else None)
                T.copy(ub, OUT, l2_cache_ctrl=ctrl if path == "ub2gm" else None)

        return main

    l1_ctrl = ctrl if path == "gm2l1" else None
    l0c_ctrl = ctrl if path == "l0c2gm" else None

    @T.prim_func
    def main(A: T.Tensor((M, K), DTYPE), B: T.Tensor((N, K), DTYPE), C: T.Tensor((M, N), "float32")):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((M, K), DTYPE)
            b_l1 = T.alloc_l1((N, K), DTYPE)
            c_l0c = T.alloc_l0c((M, N), "float32")
            T.copy(A, a_l1, l2_cache_ctrl=l1_ctrl)
            T.copy(B, b_l1)
            T.gemm(a_l1, b_l1, c_l0c, transpose_B=True, clear_accum=True)
            T.copy(c_l0c, C, l2_cache_ctrl=l0c_ctrl)

    return main


# ---------------------------------------------------------------------------
# IR / source inspection helpers
# ---------------------------------------------------------------------------


def _all_calls(ir) -> list:
    from tilelang import tvm
    from tvm import tirx

    if isinstance(ir, tvm.IRModule):
        bodies = [func.body for func in ir.functions.values()]
    else:
        bodies = [ir.body]
    found: list = []
    for body in bodies:
        tvm.tirx.stmt_functor.post_order_visit(body, lambda node: found.append(node) if isinstance(node, tirx.Call) else None)
    return found


def tir_annotations(func) -> list[int]:
    """``l2_cache_ctrl`` values visible on the frontend tile ops."""
    out = []
    for call in _all_calls(func):
        if call.op.name != "tl.tileop.ascend_copy":
            continue
        ctrl = call.annotations.get("l2_cache_ctrl")
        if ctrl is not None:
            out.append(int(ctrl))
    return out


def builtin_arg(device_mod, path: str) -> int:
    """Read the L2 control operand out of an already-lowered device module."""
    builtin, index, _, _ = PATH_INFO[path]
    values = []
    for call in _all_calls(device_mod):
        if call.op.name != builtin:
            continue
        arg = call.args[index]
        values.append(arg.value if hasattr(arg, "value") else int(arg))
    if not values:
        raise RuntimeError(f"lowered IR has no {builtin} call")
    return values[0]


def lowered_arg(func, path: str) -> int | None:
    """Read the L2 control operand out of the lowered builtin call."""
    return builtin_arg(tilelang.lower(func, target="ascend").device_mod, path)


def _call_args(source: str, name: str) -> list[str] | None:
    """Top-level arguments of the first ``name(...)`` call in ``source``."""
    start = source.find(name + "(")
    if start < 0:
        return None
    pos = start + len(name) + 1
    depth, current, args = 1, [], []
    while pos < len(source):
        ch = source[pos]
        if ch in "([{":
            depth += 1
            current.append(ch)
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                args.append("".join(current).strip())
                break
            current.append(ch)
        elif ch == "," and depth == 1:
            args.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
        pos += 1
    return args


def ascendc_operand(source: str, path: str) -> int | None:
    """Integer inside ``static_cast<asc_*_l2_cache_mode>(N)`` for ``path``."""
    _, _, cast, call_name = PATH_INFO[path]
    args = _call_args(source, call_name)
    if args is None:
        return None
    pattern = re.compile(r"static_cast<" + cast + r">\s*\(\s*(\d+)\s*\)")
    for arg in args:
        match = pattern.search(arg)
        if match:
            return int(match.group(1))
    return None


def pto_operand(source: str, path: str) -> int | str | None:
    """L2 operand of the PTO call: integer for three paths, mnemonic for UB->GM."""
    if path == "gm2ub":
        args = _call_args(source, "pto.mte_gm_ub")
        return int(args[2]) if args and args[2].isdigit() else None
    if path == "ub2gm":
        args = _call_args(source, "pto.mte_ub_gm")
        if not args:
            return None
        for arg in args:
            match = re.search(r'l2_cache\s*=\s*"(\w+)"', arg)
            if match:
                return match.group(1)
        return None
    if path == "gm2l1":
        args = _call_args(source, "pto.mte_gm_l1_frac")
        if not args:
            return None
        match = re.search(r"ctrl\s*=\s*\(\s*(\d+)\s*,", args[-1])
        return int(match.group(1)) if match else None
    args = _call_args(source, "pto.mte_l0c_gm")
    return int(args[7]) if args and args[7].isdigit() else None


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


class Report:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, stage: str, subject: str, expected, actual, status: str, note: str = "") -> None:
        self.rows.append({"stage": stage, "subject": subject, "expected": expected, "actual": actual, "status": status, "note": note})

    def failures(self) -> list[dict]:
        return [row for row in self.rows if row["status"] not in ("OK", "SKIP", "EXPECTED-REJECT", "SCOPED")]

    def summary(self) -> None:
        print("\n== summary ==")
        for stage in ("L0", "L1", "L2", "L3", "L4a", "L4b", "L5", "L6"):
            rows = [row for row in self.rows if row["stage"] == stage]
            if not rows:
                continue
            bad = [row for row in rows if row["status"] not in ("OK", "SKIP", "EXPECTED-REJECT", "SCOPED")]
            print(f"  {stage:<4} {len(rows) - len(bad):>4} ok / {len(bad):>3} bad  ({len(rows)} checks)")
        if self.failures():
            print("\n  FAILURES")
            for row in self.failures():
                print(f"    {row['stage']} {row['subject']:<16} expected={row['expected']!r} actual={row['actual']!r} {row['note']}")


def stage_env(report: Report) -> None:
    print("== L0 environment ==")
    print(f"  tilelang          : {tilelang.__version__} ({Path(tilelang.__file__).parent})")
    try:
        from tilelang.testing import ascend_backend_compiled

        print(f"  ascend backend    : {ascend_backend_compiled()}")
    except Exception as err:  # noqa: BLE001 - backend may not be built
        print(f"  ascend backend    : <unknown: {err}>")
    print(f"  ASCEND_NPU_ARCH   : {os.environ.get('ASCEND_NPU_ARCH', '<unset, default dav-3510>')}")
    print(f"  TILELANG_CACHE_DIR: {os.environ.get('TILELANG_CACHE_DIR', '~/.tilelang/cache')}")
    bisheng = shutil.which("bisheng") or os.environ.get("BISHENG_HOME")
    print(f"  bisheng           : {bisheng or '<not found>'}")
    if bisheng and os.path.isfile(bisheng):
        try:
            version = subprocess.run([bisheng, "--version"], capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
            print(f"  bisheng version   : {version[0] if version else '<empty>'}")
        except Exception as err:  # noqa: BLE001
            print(f"  bisheng version   : <error: {err}>")
    print(f"  msprof            : {shutil.which('msprof') or '<not found>'}")

    try:
        import torch
        import torch_npu  # noqa: F401

        print(f"  torch / torch_npu : {torch.__version__} / {torch_npu.__version__}")
        if torch.npu.is_available():
            print(f"  device            : {torch.npu.get_device_name(0)}")
            report.add("L0", "npu", "available", torch.npu.get_device_name(0), "OK")
        else:
            print("  device            : <torch.npu.is_available() is False>")
            report.add("L0", "npu", "available", "unavailable", "SKIP")
    except ImportError as err:
        print(f"  torch / torch_npu : <not importable: {err}>")
        report.add("L0", "npu", "available", "not importable", "SKIP")


def stage_python(report: Report) -> None:
    """L1: the name table is the only place a policy is a string."""
    print("\n== L1 python boundary ==")
    from tilelang.ascend.language.copy_op import _L2_CACHE_CTRL_MAP, _normalize_l2_cache_ctrl

    cases = []
    for name, value in sorted(_L2_CACHE_CTRL_MAP.items(), key=lambda item: (item[1], item[0])):
        cases.append((name, name.lower(), value))
        cases.append((name, "l2_cache_hint_" + name.lower(), value))
    for expected, name in {**LOAD_NAMES, **STORE_NAMES}.items():
        cases.append((f"name({expected})", name, expected))
    for name, spelling, expected in cases:
        actual = _normalize_l2_cache_ctrl(spelling)
        report.add("L1", spelling, expected, actual, "OK" if actual == expected else "MISMATCH")
    print(f"  name/suffix/case normalization: {len(cases)} spellings checked")

    for value in (0, 6, 15, 16, 99):
        actual = _normalize_l2_cache_ctrl(value)
        report.add("L1", f"raw int {value}", value, actual, "OK" if actual == value else "MISMATCH")
    print("  raw integers pass through unchanged (including out-of-range 99: no range check at this layer)")

    try:
        _normalize_l2_cache_ctrl("definitely_not_a_policy")
        report.add("L1", "unknown name", "ValueError", "accepted", "MISMATCH")
    except ValueError:
        report.add("L1", "unknown name", "ValueError", "ValueError", "OK")

    # annotations dict wins over the keyword, then both are normalized once.
    @T.prim_func
    def precedence(A: T.Tensor((16,), "float32"), B: T.Tensor((16,), "float32")):
        with T.Kernel(1):
            T.copy(A, B, l2_cache_ctrl=0, annotations={"l2_cache_ctrl": "normal_lv"})

    actual = tir_annotations(precedence)
    report.add("L1", "annotations precedence", [1], actual, "OK" if actual == [1] else "MISMATCH")


def stage_tir(report: Report, paths: list[str], sweep: str) -> None:
    """L2: the durable encoding on the tile op must be an integer."""
    print("\n== L2 TIR annotation ==")
    for path in paths:
        for ctrl in policy_sweep(path, sweep):
            actual = tir_annotations(build_probe(path, ctrl))
            status = "OK" if actual == [ctrl] else "MISMATCH"
            report.add("L2", f"{path}/{ctrl}", [ctrl], actual, status)
        default = tir_annotations(build_probe(path, None))
        report.add("L2", f"{path}/default", [], default, "OK" if default == [] else "MISMATCH")
        print(f"  {path:<6} annotated copies carry plain ints; default builds carry none")


def stage_lower(report: Report, paths: list[str], out_dir: Path) -> None:
    """L3: the path default is applied and the integer lands in the builtin arg."""
    print("\n== L3 lowered builtin args ==")
    for path in paths:
        lowered = tilelang.lower(build_probe(path, None), target="ascend")
        # Artifact for the no-annotation build, so the default is inspectable
        # without trusting report.json.
        (out_dir / f"lowered_{path}_default.ir").write_text(str(lowered.device_mod))
        actual = builtin_arg(lowered.device_mod, path)
        expected = DEFAULT_CTRL[path]
        report.add("L3", f"{path}/default", expected, actual, "OK" if actual == expected else "MISMATCH")
        for ctrl in (0, 1, 2, 4):
            actual = lowered_arg(build_probe(path, ctrl), path)
            report.add("L3", f"{path}/{ctrl}", ctrl, actual, "OK" if actual == ctrl else "MISMATCH")
        print(f"  {path:<6} default={expected} (copy.cc L2CacheCtrlOr)")


def stage_codegen(report: Report, paths: list[str], sweep: str, out_dir: Path) -> None:
    """L4: AscendC static_cast and PTO immediates/mnemonics match the input."""
    print("\n== L4 codegen ==")
    pto_error = None
    pto_failures = 0
    for path in paths:
        values = policy_sweep(path, sweep)
        for ctrl in values:
            func = build_probe(path, ctrl)
            source = tilelang.lower(func, target="ascend").kernel_source
            (out_dir / f"ascendc_{path}_{ctrl}.cce").write_text(source)
            actual = ascendc_operand(source, path)
            status = "OK" if actual == ctrl else "MISMATCH"
            if ctrl > 15:
                # 16 is the INVALID sentinel; C cannot spell it, so static_cast
                # of an out-of-domain enum value is the expected outcome.
                status = "SCOPED"
            report.add("L4a", f"{path}/{ctrl}", ctrl, actual, status)

            if pto_error is not None:
                continue
            try:
                pto_source = tilelang.lower(func, target="pto").kernel_source
            except Exception as err:  # noqa: BLE001 - PTO is optional
                detail = f"{type(err).__name__}: {str(err).splitlines()[0]}"
                # 16 is out of the encodable domain, so a rejection is a finding.
                if ctrl > 15:
                    report.add("L4b", f"{path}/{ctrl}", "rejected", detail, "EXPECTED-REJECT")
                    continue
                report.add("L4b", f"{path}/{ctrl}", ctrl, detail, "SKIP")
                pto_failures += 1
                if pto_failures >= 2:
                    pto_error = detail
                continue
            (out_dir / f"pto_{path}_{ctrl}.pto").write_text(pto_source)
            raw = pto_operand(pto_source, path)
            actual = PTO_ST_MNEMONICS.index(raw) if isinstance(raw, str) and raw in PTO_ST_MNEMONICS else raw
            status = "OK" if actual == ctrl else "MISMATCH"
            report.add("L4b", f"{path}/{ctrl}", ctrl, actual, status)

        # No-annotation build: the path default gets its own inspectable
        # artifacts (CCE + PTO), independent of report.json.
        expected = DEFAULT_CTRL[path]
        lowered = tilelang.lower(build_probe(path, None), target="ascend")
        (out_dir / f"ascendc_{path}_default.cce").write_text(lowered.kernel_source)
        actual = ascendc_operand(lowered.kernel_source, path)
        report.add("L4a", f"{path}/default", expected, actual, "OK" if actual == expected else "MISMATCH")

        if pto_error is None:
            try:
                pto_default = tilelang.lower(build_probe(path, None), target="pto").kernel_source
            except Exception as err:  # noqa: BLE001 - PTO is optional
                report.add("L4b", f"{path}/default", expected, f"{type(err).__name__}: {str(err).splitlines()[0]}", "SKIP")
            else:
                (out_dir / f"pto_{path}_default.pto").write_text(pto_default)
                raw = pto_operand(pto_default, path)
                actual = PTO_ST_MNEMONICS.index(raw) if isinstance(raw, str) and raw in PTO_ST_MNEMONICS else raw
                report.add("L4b", f"{path}/default", expected, actual, "OK" if actual == expected else "MISMATCH")

        print(f"  {path:<6} AscendC cast + PTO operand swept over {len(values)} values; default={expected}")
    if pto_error:
        print(f"  PTO codegen unavailable after repeated failures: {pto_error}")


def stage_device(report: Report, paths: list[str], include_illegal: bool) -> None:
    """L5: every legal value still moves the right bytes through the DMA."""
    print("\n== L5 device correctness ==")
    try:
        import torch
        import torch_npu  # noqa: F401
    except ImportError as err:
        print(f"  SKIP: {err}")
        report.add("L5", "torch_npu", "importable", str(err), "SKIP")
        return

    if not torch.npu.is_available():
        print("  SKIP: no NPU visible")
        report.add("L5", "npu", "available", "unavailable", "SKIP")
        return

    # Generate test data on CPU.  Some CANN installations do not provide the
    # dynamic-shape StatelessNormal kernel used by ``torch.randn(device="npu")``.
    generator = torch.Generator(device="cpu").manual_seed(0)
    kv_cpu = torch.randn(ROWS, COLS, generator=generator, device="cpu").to(torch.bfloat16)
    a_cpu = torch.randn(M, K, generator=generator, device="cpu").to(torch.bfloat16)
    b_cpu = torch.randn(N, K, generator=generator, device="cpu").to(torch.bfloat16)
    kv = kv_cpu.to("npu")
    a = a_cpu.to("npu")
    b = b_cpu.to("npu")
    ref = a_cpu.float() @ b_cpu.float().T

    for path in paths:
        values = list(LEGAL[path])
        if include_illegal:
            values += [v for v in range(16) if v not in LEGAL[path]]
            print(f"  {path}: WARNING sweeping undocumented values {[v for v in values if v not in LEGAL[path]]}")
        for ctrl in values:
            label = f"{path}/{ctrl}"
            try:
                kernel = tilelang.compile(build_probe(path, ctrl), target="ascend", out_idx=-1)
                if path in ("gm2ub", "ub2gm"):
                    out = kernel(kv)
                    torch.testing.assert_close(out.cpu(), kv.cpu())
                else:
                    out = kernel(a, b)
                    torch.testing.assert_close(out.cpu(), ref.cpu(), rtol=1e-2, atol=1e-2)
                status = "OK"
            except Exception as err:  # noqa: BLE001 - record, keep sweeping
                status = "FAIL"
                print(f"  {label:<12} FAIL {type(err).__name__}: {str(err).splitlines()[0]}")
            report.add("L5", label, "correct", status, status)
            if status == "OK":
                print(f"  {label:<12} OK")
            torch.npu.synchronize()


def _reuse_probe(nbytes: int, ctrl: int, blocks: int, passes: int, tile_bytes: int = 32 * 1024):
    elems = nbytes // 2
    tile_elems = tile_bytes // 2
    tiles_per_pass = elems // tile_elems

    @T.prim_func
    def main(X: T.Tensor((elems,), DTYPE)):
        with T.Kernel(blocks):
            ub = T.alloc_shared((tile_elems,), DTYPE)
            for _ in T.serial(passes):
                for it in T.serial(tiles_per_pass):
                    T.copy(X[it * tile_elems : (it + 1) * tile_elems], ub, l2_cache_ctrl=ctrl)

    return main


def _stream_probe(nbytes: int, ctrl: int, blocks: int, tile_bytes: int = 32 * 1024):
    elems = nbytes // 2
    tile_elems = tile_bytes // 2
    per_block = elems // blocks
    iters = per_block // tile_elems

    @T.prim_func
    def main(X: T.Tensor((elems,), DTYPE)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile_elems,), DTYPE)
            for it in T.serial(iters):
                begin = bx * per_block + it * tile_elems
                T.copy(X[begin : begin + tile_elems], ub, l2_cache_ctrl=ctrl)

    return main


def stage_perf(report: Report, args: argparse.Namespace) -> None:
    """L6: the policy changes L2 traffic, measured end to end with msprof."""
    print("\n== L6 hardware behaviour ==")
    try:
        import torch
        import torch_npu  # noqa: F401
    except ImportError as err:
        print(f"  SKIP: {err}")
        report.add("L6", "torch_npu", "importable", str(err), "SKIP")
        return
    from tilelang.profiler.msprof import bench_with_msprof

    if not torch.npu.is_available():
        print("  SKIP: no NPU visible")
        report.add("L6", "npu", "available", "unavailable", "SKIP")
        return

    if args.bench_warmup <= 0 or args.bench_repeat <= 0:
        raise SystemExit("--bench-warmup and --bench-repeat must be positive for the msprof stage")

    def measure(prog_builder, nbytes, ctrl, blocks):
        kernel = tilelang.compile(prog_builder(nbytes, ctrl, blocks), target="ascend", out_idx=None)
        # The read-only probes do not consume values, so avoid both random
        # initialization and the NPU StatelessNormal kernel entirely.
        x = torch.empty(nbytes // 2, device="npu", dtype=torch.bfloat16)

        def run():
            return kernel(x)

        run()
        torch.npu.synchronize()
        for _ in range(args.bench_warmup):
            run()
        torch.npu.synchronize()

        # Call msprof directly.  do_bench pre-warms its generic flush buffer
        # with an NPU reduction that is unavailable in some CANN installations.
        cache = torch.empty(args.flush_mb * 1024 * 1024 // 4, dtype=torch.int32, device="npu")
        ms = float(bench_with_msprof(run, cache, args.bench_repeat))
        del cache, x
        return ms

    reuse_sizes = [int(s) * 1024 * 1024 for s in args.reuse_sizes.split(",")]
    stream_sizes = [int(s) * 1024 * 1024 for s in args.stream_sizes.split(",")]

    print("  A. reuse: every block walks the same working set, %d passes" % args.bench_passes)
    print("     logical bytes = blocks * passes * size; bypass makes all of it hit DRAM")
    print(f"     {'size(MiB)':>9} " + " ".join(f"{name:>10}" for name in args.bench_policies.split(",")))
    for nbytes in reuse_sizes:
        line = f"     {nbytes // 1024 // 1024:>9} "
        for name in args.bench_policies.split(","):
            ctrl = _policy_value(name)
            ms = measure(lambda size, c, blocks: _reuse_probe(size, c, blocks, args.bench_passes), nbytes, ctrl, args.bench_blocks)
            gbps = args.bench_blocks * args.bench_passes * nbytes / (ms * 1e6)
            line += f" {ms * 1000:7.1f}us"
            report.add("L6", f"reuse/{nbytes // 1024 // 1024}MiB/{name}", "faster-if-cached", f"{ms * 1000:.1f}us {gbps:.0f}GB/s", "OK")
        print(line)

    print("\n  B. stream: each block reads its own disjoint slice once")
    print(f"     {'size(MiB)':>9} " + " ".join(f"{name:>10}" for name in args.bench_policies.split(",")))
    for nbytes in stream_sizes:
        line = f"     {nbytes // 1024 // 1024:>9} "
        for name in args.bench_policies.split(","):
            ctrl = _policy_value(name)
            ms = measure(_stream_probe, nbytes, ctrl, args.bench_blocks)
            gbps = nbytes / (ms * 1e6)
            line += f" {ms * 1000:7.1f}us"
            report.add("L6", f"stream/{nbytes // 1024 // 1024}MiB/{name}", "allocation-overhead", f"{ms * 1000:.1f}us {gbps:.0f}GB/s", "OK")
        print(line)

    print("\n  Interpretation: in A, normal_lv/pers should be far faster than notalloc_* while the")
    print("  working set fits L2; the size where the curves converge marks the L2 capacity. In B all")
    print("  policies move the same bytes, so a gap isolates the L2 allocation/management overhead.")
    print("  normal_pers lines may also survive msprof's flush kernel between reps.")


def _policy_value(name: str) -> int:
    from tilelang.ascend.language.copy_op import _normalize_l2_cache_ctrl

    if name.isdigit():
        return int(name)
    return _normalize_l2_cache_ctrl(name)


def policy_sweep(path: str, sweep: str) -> list[int]:
    if sweep == "legal":
        return list(LEGAL[path])
    values = list(range(16))
    if path in ("gm2ub", "gm2l1"):
        values.append(16)  # LD INVALID sentinel
    return values


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", default="env,python,tir,lower,codegen", help="comma list: env,python,tir,lower,codegen,device,perf,all")
    parser.add_argument("--paths", default="gm2ub,ub2gm,gm2l1,l0c2gm", help="DMA paths to probe")
    parser.add_argument("--sweep", choices=["all", "legal"], default="all", help="policy values for the codegen stage")
    parser.add_argument("--run-device", action="store_true", help="enable the device correctness stage")
    parser.add_argument("--bench", action="store_true", help="enable the msprof timing stage")
    parser.add_argument("--include-illegal", action="store_true", help="also push values dav-3510 does not define (risky)")
    parser.add_argument("--out-dir", type=Path, default=Path("l2_cache_full_chain_out"), help="scratch directory")
    parser.add_argument("--reuse-sizes", default="4,8,16,32,64,128,192", help="reuse working-set sizes in MiB")
    parser.add_argument("--stream-sizes", default="256,512", help="stream working-set sizes in MiB")
    parser.add_argument("--bench-blocks", type=int, default=32)
    parser.add_argument("--bench-passes", type=int, default=4)
    parser.add_argument("--bench-warmup", type=int, default=5)
    parser.add_argument("--bench-repeat", type=int, default=10)
    parser.add_argument("--flush-mb", type=int, default=256, help="L2 flush buffer used between msprof reps; raise it if L2 > 256 MiB")
    parser.add_argument("--bench-policies", default="normal_fv,normal_lv,normal_pers,notalloc_keep,notalloc_clean")
    args = parser.parse_args()

    stages = {stage.strip() for stage in args.stage.split(",") if stage.strip()}
    if "all" in stages:
        stages = {"env", "python", "tir", "lower", "codegen"}
        if args.run_device:
            stages.add("device")
        if args.bench:
            stages.add("perf")
    paths = [path.strip() for path in args.paths.split(",") if path.strip()]
    for path in paths:
        if path not in PATH_INFO:
            raise SystemExit(f"unknown path {path!r}; expected one of {sorted(PATH_INFO)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = Report()

    if "env" in stages:
        stage_env(report)
    if "python" in stages:
        stage_python(report)
    if "tir" in stages:
        stage_tir(report, paths, args.sweep)
    if "lower" in stages:
        stage_lower(report, paths, args.out_dir)
    if "codegen" in stages:
        stage_codegen(report, paths, args.sweep, args.out_dir)
    if "device" in stages:
        stage_device(report, paths, args.include_illegal)
    if "perf" in stages:
        stage_perf(report, args)

    report_path = args.out_dir / "report.json"
    report_path.write_text(json.dumps(report.rows, indent=2))
    report.summary()
    print(f"\nreport: {report_path.resolve()}")
    print(f"sources: {args.out_dir.resolve()}")
    return 1 if report.failures() else 0


if __name__ == "__main__":
    sys.exit(main())
