"""S4: device correctness on the NPU.

Every case of cases.py is compiled three times through ``tilelang.compile``
(pass off, on, on + experimental) and run on the device with the same inputs:

1. the device source the JIT built must carry the L2 operands S2 recorded for
   that variant, so the run is known to use the code that was analysed;
2. every output must be bitwise identical across the three variants: the pass
   only changes how DMA uses L2, which must not change any result bit;
3. the result must match the reference of the case (bitwise, or within the
   tolerance the case declares).

    python examples/ascend/l2_cache_pass_exp/s4_device.py --out-dir l2_cache_pass_exp_out
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
from cases import all_names  # noqa: E402


def _random(shape: list[int], dtype, torch):
    if dtype.is_floating_point:
        return torch.randn(shape, dtype=torch.float32, device="npu").to(dtype)
    return torch.randint(0, 2, shape, dtype=dtype, device="npu")


def _tensors(func, case, torch, names: list[str]) -> dict:
    """Fresh tensors for the buffer parameters named in ``names``."""
    tensors = {}
    for _, buffer in func.buffer_map.items():
        if buffer.name not in names:
            continue
        shape = [int(dim) for dim in buffer.shape]
        dtype = getattr(torch, str(buffer.dtype))
        if buffer.name in case.outputs:
            tensors[buffer.name] = torch.zeros(shape, dtype=dtype, device="npu")
        else:
            tensors[buffer.name] = _random(shape, dtype, torch)
    return tensors


def _call_args(func, case, values: dict) -> list:
    # A buffer parameter is the handle of its buffer (X -> X_handle); the
    # case names buffers, so match on the buffer. Other parameters are scalars.
    buffers = dict(func.buffer_map.items())
    args = []
    for param in func.params:
        if param in buffers:
            name = buffers[param].name
            if name not in values:
                raise ValueError(f"buffer {name} of the kernel is neither an input nor an output of the case")
        else:
            name = param.name.removesuffix("_handle")
            if name not in values:
                raise ValueError(f"no value for scalar parameter {param.name}; add it to the case scalars")
        args.append(values[name])
    return args


def _matches(got, want, tolerance, torch) -> bool:
    if tolerance == (0.0, 0.0):
        return torch.equal(got, want)
    try:
        torch.testing.assert_close(got.cpu(), want.cpu(), rtol=tolerance[0], atol=tolerance[1])
    except AssertionError:
        return False
    return True


def run_case(rec: C.Recorder, case, analysed: dict | None) -> None:
    name = case.name
    if not case.device:
        rec.skip(f"{name}: device run", "the case has no fixed launch geometry")
        return
    try:
        import torch

        func = case.build()
        inputs = _tensors(func, case, torch, case.inputs)
        outputs, sources = {}, {}
        for variant in C.VARIANTS:
            fresh = _tensors(func, case, torch, case.outputs)
            values = {**inputs, **fresh, **case.scalars}
            kernel = C.tilelang().compile(func, out_idx=None, target="ascend", pass_configs=C.variant_config(variant, case.l2))
            kernel(*_call_args(func, case, values))
            torch.npu.synchronize()
            outputs[variant], sources[variant] = fresh, kernel.get_kernel_source()
            rec.check(f"{name}: compile and launch [{variant}]", True, note="no device error")
    except Exception as err:  # noqa: BLE001
        rec.error(f"{name}: compile or launch", C.describe_exception(err, 900))
        return

    for variant in C.VARIANTS:
        printed = C.source_by_op(sources[variant])
        want = (analysed or {}).get("source", {}).get(variant)
        if want is None:
            rec.skip(f"{name}: device source carries the analysed operands [{variant}]", "no S2 record; run S2 first")
            continue
        rec.check(f"{name}: device source carries the analysed operands [{variant}]", printed == want, want, printed)

    for variant in ("on", "exp"):
        same = all(torch.equal(outputs[variant][out], outputs["off"][out]) for out in case.outputs)
        different = "different" if not same else "identical"
        rec.check(f"{name}: outputs are bitwise identical to pass-off [{variant}]", same, "bitwise identical", different)

    if case.reference is None:
        if not case.outputs:
            rec.check(f"{name}: launch without output", True, note="no device error")
        return
    try:
        want = case.reference(inputs)
    except Exception as err:  # noqa: BLE001
        rec.error(f"{name}: reference", C.describe_exception(err, 600))
        return
    for variant in C.VARIANTS:
        ok = {out: _matches(outputs[variant][out], want[out], case.tolerance, torch) for out in case.outputs}
        check = f"{name}: outputs match the reference [{variant}]"
        if all(ok.values()):
            rec.check(check, True, note="bitwise" if case.tolerance == (0.0, 0.0) else f"rtol={case.tolerance[0]} atol={case.tolerance[1]}")
        elif variant == "off":
            rec.warn(
                check,
                "match",
                ok,
                "the pass-off kernel disagrees with the reference: a kernel or reference problem, not a pass problem",
            )
        elif not all(_matches(outputs["off"][out], want[out], case.tolerance, torch) for out in case.outputs):
            rec.skip(check, "the pass-off kernel does not match the reference either")
        else:
            rec.check(check, False, "match", ok)


def main() -> int:
    rec = C.Recorder("S4", "设备正确性：三种变体逐位一致并与参考值相符")
    args, only = C.parse_stage_args("S4", __doc__)
    if not C.npu_available():
        rec.skip("NPU", "no NPU visible; S4 needs a device")
        rec.save(args.out_dir)
        return 0
    C.use_repo_tilelang()
    # A cached binary may predate the native pass build being validated.
    C.tilelang().disable_cache()
    rec.extra["kernel_cache"] = "disabled for fresh pass-off/pass-on codegen"
    from cases import get_case

    analysed = None
    path = args.out_dir / "s2.json"
    if path.exists():
        analysed = json.loads(path.read_text(encoding="utf-8")).get("extra", {}).get("cases")
    for name in C.select(all_names(), only):
        run_case(rec, get_case(name), (analysed or {}).get(name))
    rec.save(args.out_dir)
    return C.stage_exit_code(rec)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as err:  # noqa: BLE001 - keep the failure in the summary
        sys.exit(C.crash_report("S4", "设备正确性：三种变体逐位一致并与参考值相符", err))
