"""Stage 0: environment and build sanity checks for the AutoL2Cache experiments.

Checks, in order: the imported tilelang is this checkout and has the Ascend
backend; the pass and its config keys are registered; bisheng is usable; a
probe kernel compiles and its generated source carries L2 operands; the NPU
and driver answer. No check here needs the NPU except the device facts.

    python examples/ascend/l2_cache_pass_exp/s0_env.py --out-dir l2_cache_pass_exp_out
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from l2exp_common import ARCH, ENABLE_KEY, REPO_ROOT, Report, finish, npu_facts  # noqa: E402
from l2exp_kernels import small_gemm, stream_load  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("l2_cache_pass_exp_out"))
    args = parser.parse_args()
    report = Report("s0_env")
    print("== S0 environment ==")

    report.check("python >= 3.10", True, sys.version_info >= (3, 10), platform.python_version())
    report.add(
        "python version (CI uses 3.12)",
        "3.12 recommended",
        platform.python_version(),
        "OK",
        "on 3.14 parameter annotations are evaluated lazily; kernels whose annotations use names absent from the body need the get_func_nonlocals fix in tilelang/language/eager/utils.py",
    )
    try:
        import tilelang
        import tilelang.testing
        from tilelang import tvm
        from tilelang import transform as tl_transform
        from tilelang.ascend import transform as ascend
        from tilelang.transform import PassConfigKey

        location = Path(tilelang.__file__).resolve()
        report.check("tilelang imported from this checkout", True, REPO_ROOT in location.parents, str(location))
        report.check("ascend backend compiled (USE_ASCEND=ON)", True, tilelang.testing.ascend_backend_compiled())
        report.check("PassConfigKey.TL_ENABLE_AUTO_L2_CACHE", "tl.enable_auto_l2_cache", PassConfigKey.TL_ENABLE_AUTO_L2_CACHE.value)
        report.check("PassConfigKey.TL_L2_CACHE_SIZE_BYTES", "tl.l2_cache_size_bytes", PassConfigKey.TL_L2_CACHE_SIZE_BYTES.value)
        pas = ascend.AutoL2Cache(ARCH)
        report.check("tl.transform.AutoL2Cache registered", "tl.AutoL2Cache", str(pas.info.name))
        report.check("kL2CacheCtrlAutoAnnotation in copy.h", True, "kL2CacheCtrlAutoAnnotation" in (REPO_ROOT / "src/ascend/op/copy.h").read_text(encoding="utf-8"))
    except Exception as err:  # noqa: BLE001
        report.error("tilelang import / registration", err)
        return finish(report, args.out_dir)

    try:
        from tilelang.contrib import bisheng

        bisheng_path = bisheng.find_bisheng_path()
        bisheng_version = bisheng.get_bisheng_version()
        report.check("bisheng found", True, bool(bisheng_path), str(bisheng_path))
        report.check("bisheng version is non-empty", True, bool(bisheng_version), str(bisheng_version))
        report.check("resolved npu arch (target attr or ASCEND_NPU_ARCH)", ARCH, bisheng.get_npu_arch(), f"ASCEND_NPU_ARCH={os.environ.get('ASCEND_NPU_ARCH')!r}")
    except Exception as err:  # noqa: BLE001
        report.error("bisheng", err)

    # Compile without touching the NPU: the pass must run inside the real pipeline.
    try:
        from l2exp_common import compile_kernel, source_operands

        probe = stream_load(blocks=4, iters=2)
        off = compile_kernel(probe, enabled=False).get_kernel_source()
        on = compile_kernel(probe, enabled=True).get_kernel_source()
        compile_kernel(probe, enabled=True, verbose=True)  # verbose must not break the pipeline
        loads_off, loads_on = source_operands(off)["asc_load_l2_cache_mode"], source_operands(on)["asc_load_l2_cache_mode"]
        report.check("probe kernel compiles; GM->UB operand present", True, len(loads_off) > 0, str(loads_off))
        report.check("probe below the 32 MiB threshold is unchanged", True, off == on, f"on={loads_on}")
        gemm_src = compile_kernel(small_gemm(), enabled=True).get_kernel_source()
        ops = source_operands(gemm_src)
        report.check("GEMM probe has load and store L2 operands", True, bool(ops["asc_load_l2_cache_mode"]) and bool(ops["asc_store_l2_cache_mode"]), str(ops))
    except Exception as err:  # noqa: BLE001
        report.error("compile smoke test", err)

    facts = npu_facts()
    report.extra["facts"] = facts
    for key, value in facts.items():
        if key != "npu_smi":
            print(f"  {key}: {value}")
    print("\n  npu-smi info:\n" + "\n".join("    " + line for line in facts.get("npu_smi", "").splitlines()))
    report.check("torch_npu sees an NPU", True, facts.get("torch_npu_available", False))
    name = str(facts.get("device_name", "")).lower()
    report.check("device is an Ascend 950 (dav-3510 profile)", True, "950" in name, f"device_name={facts.get('device_name')!r}")
    l2 = facts.get("driver_l2_bytes")
    if l2 is not None:
        report.add("driver L2 size vs 128 MiB profile (informational)", 128 << 20, l2, "OK", "a different value only matters for O4; the threshold stays capacity/4")
    return finish(report, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
