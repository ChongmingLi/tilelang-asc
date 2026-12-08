"""End-to-end functional checks for the AutoL2Cache pass on Ascend (A5).

For every case in ``cases.py`` this script

1. lowers the kernel with ``tl.enable_auto_l2_cache=True`` and captures the IR
   right after ``tl.AutoL2Cache`` and after ``tl.AscendLowerTileOp``;
2. asserts the ``l2_cache_ctrl`` value of every copy after the pass;
3. asserts the L2 operand of every lowered DMA builtin;
4. optionally runs the kernel on the NPU and compares against a reference.

It also runs four independent checks that do not need a case kernel:

* **opt-in**       the pass does nothing when ``tl.enable_auto_l2_cache`` is unset;
* **arch gate**    an unknown arch leaves the IR untouched;
* **verbose**      ``tl.auto_l2_cache_verbose`` adds ``l2_cache_policy_reason``;
* **idempotent**   running the pass twice is a no-op.

Usage (repository root, Ascend backend built):

    python examples/ascend/auto_l2_cache/e2e_check.py            # static checks only
    python examples/ascend/auto_l2_cache/e2e_check.py --device   # also run on the NPU
    python examples/ascend/auto_l2_cache/e2e_check.py --case stream_vecadd,gemm_gm2l1
"""

import argparse
import json
import sys
from pathlib import Path

import tilelang
import tilelang.ascend.language as T
from tilelang import tvm
from tvm import tirx

sys.path.insert(0, str(Path(__file__).parent))
from cases import CASES, N_BIG, Case, all_names  # noqa: E402

AUTO_KEY = "l2_cache_ctrl"  # the pass writes into the same annotation as a user hint
USER_KEY = "l2_cache_ctrl"
REASON_KEY = "l2_cache_policy_reason"
ARCH = "dav-3510"

# lowered builtin -> L2 operand index
BUILTIN_INDEX = {
    "tl.ascend_copy_gm_to_ubuf": 8,
    "tl.ascend_copy_ubuf_to_gm": 5,
    "tl.ascend_copy_gm_to_cbuf": 4,
    "tl.ascend_copy_matrix_cc_to_gm": 7,
}


# ---------------------------------------------------------------------------
# IR helpers
# ---------------------------------------------------------------------------


def _lower(func):
    """Lower one kernel.

    Unlike tilelang.compile, tilelang.lower does not enter a target context,
    which the layout inference of T.Parallel regions requires.
    """
    with tvm.target.Target("ascend"):
        return tilelang.lower(func, target="ascend")


def _calls(ir, op_name: str) -> list:
    """All Call nodes with ``op_name`` in the module, in statement order."""
    bodies = [func.body for func in ir.functions.values()] if isinstance(ir, tvm.IRModule) else [ir.body]
    found = []
    for body in bodies:
        tvm.tirx.stmt_functor.post_order_visit(body, lambda n: found.append(n) if isinstance(n, tirx.Call) and n.op.name == op_name else None)
    return found


def _annotations(ir, key: str) -> list:
    out = []
    for call in _calls(ir, "tl.tileop.ascend_copy"):
        value = call.annotations.get(key)
        out.append(None if value is None else int(value))
    return out


def _builtin_args(ir, op_name: str) -> list[int]:
    idx = BUILTIN_INDEX[op_name]
    return [int(call.args[idx]) for call in _calls(ir, op_name)]


def _lower_with_capture(func, config: dict):
    snapshots: dict[str, object] = {}

    @tvm.ir.instrument.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name in ("tl.AutoL2Cache", "tl.AscendLowerTileOp"):
                snapshots[info.name] = mod

    settings = {"tl.enable_auto_l2_cache": True}
    settings.update(config)
    with tvm.transform.PassContext(config=settings, instruments=[Capture()]):
        artifact = _lower(func)
    return artifact, snapshots


# ---------------------------------------------------------------------------
# Device reference inputs
# ---------------------------------------------------------------------------


def _device_inputs(case: Case, torch):
    """Return (args, reference) for the cases that run on the NPU."""
    n = N_BIG
    if case.name in ("stream_vecadd", "explicit_user"):
        a = torch.randn(n, device="npu")
        b = torch.randn(n, device="npu")
        return (a, b), a + b
    if case.name == "local_var":
        x = torch.randn(n, device="npu")
        return (x,), x.clone()
    if case.name == "gemm_gm2l1":
        x = torch.randn(8192, 8192, device="npu").to(torch.bfloat16)
        w = torch.randn(256, 8192, device="npu").to(torch.bfloat16)
        return (x, w), x.float() @ w.float().T
    raise ValueError(f"no device reference for {case.name}")


# ---------------------------------------------------------------------------
# Per-case check
# ---------------------------------------------------------------------------


def check_case(case: Case, out_dir: Path, run_device: bool, torch) -> dict:
    row = {"case": case.name, "status": "OK", "notes": []}

    def fail(msg: str):
        row["status"] = "FAIL"
        row["notes"].append(msg)

    artifact, snapshots = _lower_with_capture(case.build(), case.config)
    (out_dir / f"{case.name}.cce").write_text(artifact.kernel_source)

    auto_ir = snapshots.get("tl.AutoL2Cache")
    if auto_ir is None:
        fail("AutoL2Cache did not run (pipeline guard rejected it)")
        return row
    (out_dir / f"{case.name}_after_auto.ir").write_text(str(auto_ir))

    # 1. annotations written by the pass
    if case.auto is not None:
        actual = _annotations(auto_ir, AUTO_KEY)
        if actual != case.auto:
            fail(f"auto annotations {actual} != expected {case.auto}")
    if case.user is not None:
        # The leading copies carry the values the kernel author wrote.
        actual_user = _annotations(auto_ir, USER_KEY)[: len(case.user)]
        if actual_user != case.user:
            fail(f"user annotations {actual_user} != expected {case.user}")

    # 2. lowered DMA operands
    lower_ir = snapshots.get("tl.AscendLowerTileOp")
    if lower_ir is None:
        fail("AscendLowerTileOp snapshot missing")
    else:
        (out_dir / f"{case.name}_lowered.ir").write_text(str(lower_ir))
        for op, expected in case.builtin.items():
            actual = _builtin_args(lower_ir, op)
            if actual != expected:
                fail(f"{op} L2 args {actual} != expected {expected}")

    # 3. device correctness
    if run_device and case.device:
        try:
            args, reference = _device_inputs(case, torch)
            # The pass is opt-in: compile the kernel with it enabled, as the static check above did.
            kernel = tilelang.compile(case.build(), target="ascend", out_idx=-1, pass_configs={"tl.enable_auto_l2_cache": True, **case.config})
            result = kernel(*args)
            torch.testing.assert_close(result.cpu(), reference.cpu(), rtol=1e-2, atol=1e-2)
            row["notes"].append("device OK")
        except Exception as err:  # noqa: BLE001
            fail(f"device: {type(err).__name__}: {str(err).splitlines()[0]}")
    elif case.device:
        row["notes"].append("device skipped")

    row["note"] = case.note
    return row


# ---------------------------------------------------------------------------
# Independent checks (no case kernel needed)
# ---------------------------------------------------------------------------


def check_opt_in() -> dict:
    """With the flag unset the pass must be a no-op."""
    from cases import _copy_stream, N_BIG

    with tvm.transform.PassContext(config={}):
        baseline = _lower(_copy_stream(N_BIG), target="ascend").device_mod
    with tvm.transform.PassContext(config={"tl.enable_auto_l2_cache": False}):
        same = _lower(_copy_stream(N_BIG), target="ascend").device_mod
    try:
        tvm.ir.assert_structural_equal(baseline, same)
        return {"case": "opt_in_disabled", "status": "OK", "note": "IR identical with flag unset"}
    except Exception as err:  # noqa: BLE001
        return {"case": "opt_in_disabled", "status": "FAIL", "note": str(err).splitlines()[0]}


def check_arch_gate() -> dict:
    """An unknown arch must leave the module unchanged."""
    from tilelang.ascend import transform
    from cases import _copy_stream, N_BIG

    before = tvm.IRModule.from_expr(_copy_stream(N_BIG).with_attr("global_symbol", "main"))
    with tvm.transform.PassContext(config={"tl.enable_auto_l2_cache": True}):
        after = transform.AutoL2Cache("dav-c220")(before)
    try:
        tvm.ir.assert_structural_equal(before, after)
        return {"case": "arch_gate", "status": "OK", "note": "unknown arch is a no-op"}
    except Exception as err:  # noqa: BLE001
        return {"case": "arch_gate", "status": "FAIL", "note": str(err).splitlines()[0]}


def check_verbose() -> dict:
    """Verbose mode must attach l2_cache_policy_reason."""
    from cases import _copy_stream, N_BIG

    _, snapshots = _lower_with_capture(_copy_stream(N_BIG), {"tl.auto_l2_cache_verbose": True})
    auto_ir = snapshots.get("tl.AutoL2Cache")
    if auto_ir is None:
        return {"case": "verbose_reason", "status": "FAIL", "note": "AutoL2Cache did not run"}
    reasons = [c.annotations.get(REASON_KEY) for c in _calls(auto_ir, "tl.tileop.ascend_copy")]
    if any(r is not None for r in reasons):
        return {"case": "verbose_reason", "status": "OK", "note": f"reasons present: {reasons}"}
    return {"case": "verbose_reason", "status": "FAIL", "note": "no reason annotation found"}


def check_idempotent() -> dict:
    """Running the pass twice must be a no-op."""
    from tilelang.ascend import transform
    from cases import _copy_stream, N_BIG

    before = tvm.IRModule.from_expr(_copy_stream(N_BIG).with_attr("global_symbol", "main"))
    settings = {"tl.enable_auto_l2_cache": True, "tl.l2_cache_size_bytes": 4096}
    with tvm.transform.PassContext(config=settings):
        once = transform.AutoL2Cache(ARCH)(before)
        twice = transform.AutoL2Cache(ARCH)(once)
    try:
        tvm.ir.assert_structural_equal(once, twice)
        return {"case": "idempotent", "status": "OK", "note": "second run is a no-op"}
    except Exception as err:  # noqa: BLE001
        return {"case": "idempotent", "status": "FAIL", "note": str(err).splitlines()[0]}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", default="", help="comma-separated case names (default: all)")
    parser.add_argument("--device", action="store_true", help="also run the device-correctness cases on the NPU")
    parser.add_argument("--out-dir", type=Path, default=Path("auto_l2_cache_out"), help="scratch directory")
    args = parser.parse_args()

    names = [n.strip() for n in args.case.split(",") if n.strip()] or all_names()
    unknown = [n for n in names if n not in CASES]
    if unknown:
        raise SystemExit(f"unknown cases: {unknown}; available: {all_names()}")

    torch = None
    if args.device:
        try:
            import torch
            import torch_npu  # noqa: F401
        except ImportError as err:
            print(f"SKIP device checks: {err}")
            args.device = False
        else:
            if not torch.npu.is_available():
                print("SKIP device checks: no NPU visible")
                args.device = False

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    # Independent checks first (cheap, no device needed).
    rows.append(check_opt_in())
    rows.append(check_arch_gate())
    rows.append(check_verbose())
    rows.append(check_idempotent())

    for name in names:
        case = CASES[name]
        print(f"[{name}] {case.note}")
        row = check_case(case, args.out_dir, args.device, torch)
        rows.append(row)
        status = row["status"]
        print(f"  -> {status}  {row.get('note', '')}")
        for note in row["notes"]:
            print(f"     {note}")

    report = args.out_dir / "report.json"
    report.write_text(json.dumps(rows, indent=2))

    bad = [r for r in rows if r["status"] != "OK"]
    print("\n== summary ==")
    print(f"  {len(rows) - len(bad)} ok / {len(bad)} bad  ({len(rows)} checks)")
    for r in bad:
        print(f"  FAIL {r['case']}: {r.get('note', '')} {r.get('notes', '')}")
    print(f"\nreport: {report.resolve()}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
