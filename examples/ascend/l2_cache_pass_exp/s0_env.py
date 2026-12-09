"""S0: environment preflight of the AutoL2Cache full-chain experiment.

Checks that the server runs the tilelang of this repository, that the Ascend
backend and the new pass are compiled in, that the pipeline inserts the pass
when it is enabled, and reports the NPU and toolchain it found.

    python examples/ascend/l2_cache_pass_exp/s0_env.py --out-dir l2_cache_pass_exp_out
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402

ROUTE_GM_TO_UB, CLS_STREAMING, CLS_UNKNOWN = 1, 2, 1


def main() -> int:
    rec = C.Recorder("S0", "环境自检")
    args, _ = C.parse_stage_args("S0", __doc__)
    info = C.env_info()
    rec.extra["env"] = info

    C.use_repo_tilelang()
    info = C.env_info()

    def inside_repo(path: str | None) -> bool:
        return bool(path) and Path(path).resolve().is_relative_to(C.REPO_ROOT)

    rec.check("python >= 3.10", tuple(int(part) for part in info["python"].split(".")[:2]) >= (3, 10), ">= 3.10", info["python"])

    tilelang_file = info.get("tilelang_file")
    if "tilelang_import_error" in info:
        rec.error("tilelang imports", info["tilelang_import_error"])
    else:
        rec.check("tilelang comes from this repository", inside_repo(tilelang_file), str(C.REPO_ROOT), tilelang_file)

    if "tilelang_import_error" not in info:
        try:
            from tilelang.testing import ascend_backend_compiled
            from tilelang.transform import PassConfigKey

            rec.check("Ascend backend is compiled in", ascend_backend_compiled())
            keys = {key.value for key in PassConfigKey}
            wanted = {C.ENABLE, C.VERBOSE, C.EXPERIMENTAL, C.L2_SIZE}
            rec.check("the four PassContext keys exist", wanted <= keys, sorted(wanted), sorted(wanted & keys))

            from tilelang.ascend import transform

            rec.check("transform.AutoL2Cache is registered", callable(getattr(transform, "AutoL2Cache", None)))
            bypass = transform.L2DecideCachePolicyMode(ROUTE_GM_TO_UB, True, CLS_STREAMING, 128 << 20, C.DEFAULT_L2_BYTES, False)
            small = transform.L2DecideCachePolicyMode(ROUTE_GM_TO_UB, True, CLS_STREAMING, 64 << 20, C.DEFAULT_L2_BYTES, False)
            unknown = transform.L2DecideCachePolicyMode(ROUTE_GM_TO_UB, True, CLS_UNKNOWN, 64 << 20, C.DEFAULT_L2_BYTES, False)
            rec.check("policy: a 128 MiB streaming load bypasses a 128 MiB L2", bypass == 4, 4, bypass)
            rec.check("policy: an isolated 64 MiB stream keeps the default", small == -1, -1, small)
            rec.check("policy: an unproven load records no mode", unknown == -1, -1, unknown)
        except Exception as err:  # noqa: BLE001
            rec.error("pass registration", C.describe_exception(err))

        try:
            import tvm

            from tilelang.contrib import bisheng

            arch = bisheng.get_target_npu_arch(tvm.target.Target("ascend"))
            rec.extra["arch"] = arch
            rec.check(
                "target \"ascend\" resolves to the profiled arch",
                arch == C.ARCH,
                C.ARCH,
                arch,
                "the pass leaves other archs unchanged; later stages can only confirm the pass-off behaviour",
            )
        except Exception as err:  # noqa: BLE001
            rec.error("arch resolution", C.describe_exception(err))

        try:
            from cases import stream_load

            from tilelang.ascend import transform

            enabled = C.lower_with_trace(stream_load(), C.variant_config("on", C.SMALL_L2_BYTES))
            disabled = C.lower_with_trace(stream_load(), C.variant_config("off"))
            before, _ = C.same_point_module(disabled, enabled)
            sites = C.diff_sites(C.semantic_sites(before), C.semantic_sites(enabled["snapshots"].get(C.PASS_NAME)))
            wired = C.PASS_NAME in enabled["order"] and sites is not None and sites[0]["auto"] == 4
            rec.check(
                "pipeline: the enabled pass annotates a streaming load",
                wired,
                "pass inserted, auto=4",
                {"passes": C.PASS_NAME in enabled["order"], "sites": sites},
            )

            rec.check(
                "pipeline: the pass is not inserted when the flag is unset",
                C.PASS_NAME not in disabled["order"],
                "absent",
                C.PASS_NAME in disabled["order"],
            )
            explicit_off = C.lower_with_trace(stream_load(), C.variant_config("on", enable=False))
            rec.check(
                "pipeline: the pass is not inserted when the flag is False",
                C.PASS_NAME not in explicit_off["order"],
                "absent",
                C.PASS_NAME in explicit_off["order"],
            )
        except Exception as err:  # noqa: BLE001
            rec.error("pipeline wiring", C.describe_exception(err))

    if "bisheng" in info:
        rec.check("bisheng compiler found", bool(info["bisheng"]), None, f"{info['bisheng']} ({info.get('bisheng_version')})")
    elif "tilelang_import_error" not in info:
        rec.warn("bisheng compiler found", info.get("bisheng_error", "not found"), None, "S3 needs bisheng; S2 does not")

    # S3, S4 and S5 all build device code. tilelang's Ascend templates need
    # the CANN version the repository CI uses (9.3.0); on an older toolkit
    # every kernel fails in the headers, whatever the pass does.
    rec.extra["cann_home"] = os.environ.get("ASCEND_TOOLKIT_HOME")
    if "bisheng" in info and "tilelang_import_error" not in info:
        try:
            from cases import stream_load

            source = C.lower_with_trace(stream_load(), {})["artifact"].kernel_source
            binary = C.device_binary(source)
            rec.check("device code compiles on this machine", True, "a pass-off kernel builds", {"bytes": binary["bytes"]})
        except Exception as err:  # noqa: BLE001
            rec.add(
                "device code compiles on this machine",
                C.STATUS_FAIL,
                "a pass-off kernel builds",
                None,
                C.compiler_errors(err) + " | this toolkit cannot compile tilelang's Ascend templates; the CI image uses CANN 9.3.0",
            )

    if info.get("npu_available"):
        name = info.get("npu_name", "")
        if "950" in name or "dav-3510" in name:
            rec.check("NPU is an Ascend 950", True, "device name contains 950", name)
        else:
            rec.warn(
                "NPU is an Ascend 950",
                "device name contains 950",
                name,
                "the pass leaves other devices unchanged; S4 and S5 can only confirm the pass-off behaviour",
            )
    elif "tilelang_import_error" not in info:
        rec.skip("NPU is an Ascend 950", f"no NPU visible ({info.get('torch_error', 'torch.npu.is_available() is False')})")

    rec.save(args.out_dir)
    # Exit status 3 tells run_all.sh that no stage can build device code.
    broken = any(row["check"] == "device code compiles on this machine" and row["status"] == C.STATUS_FAIL for row in rec.rows)
    return 3 if broken else C.stage_exit_code(rec)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as err:  # noqa: BLE001 - keep the failure in the summary
        sys.exit(C.crash_report("S0", "环境自检", err))
