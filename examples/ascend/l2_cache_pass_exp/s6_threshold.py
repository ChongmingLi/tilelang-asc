"""Stage 6: the bypass threshold (capacity / 4), on the IR and on the device.

Part A (IR only, no NPU)
    * Footprint sweep with the default profile: a one-pass load must get mode 4
      exactly when its footprint is >= 32 MiB (128 MiB / 4).
    * ``tl.l2_cache_size_bytes`` sweep with a fixed 64 MiB footprint: mode 4
      exactly when footprint >= size / 4.

Part B (device)
    Streaming loads of 1 .. 256 MiB, each as three kernels: explicit mode 0,
    explicit mode 4, and no hint with the pass on. Two timing conditions:
      cold  - do_bench(msprof) flushes L2 before every repetition
      warm  - event timing of (mode-0 reader ; kernel) minus the reader alone,
              i.e. the input was just brought into L2 by another kernel
    The warm/cold gap per size is the evidence for or against the 1/4 ratio
    (progress.md O1): below some footprint a small stream is better served
    from L2, above it bypassing is at least neutral.

    python examples/ascend/l2_cache_pass_exp/s6_threshold.py --out-dir l2_cache_pass_exp_out [--no-device]
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import l2exp_kernels as K  # noqa: E402
from l2exp_common import (  # noqa: E402
    DEFAULT_L2_BYTES,
    DEFAULT_THRESHOLD,
    MIB,
    PATHS,
    Report,
    compile_kernel,
    copy_annotations,
    finish,
    run_pass,
    snapshot_before_l2_pass,
    source_operands,
)

BLOCKS, TILE = 32, K.TILE_BYTES
L2_SWEEP = [4 * 1024, 1 * MIB, 16 * MIB, 64 * MIB, 128 * MIB, 256 * MIB, 512 * MIB]
FOOTPRINT_ITERS = [1, 8, 16, 31, 32, 33, 64, 128]  # x 1 MiB (32 cores x 32 KiB tiles)
DEVICE_SIZES_MIB = [1, 4, 16, 32, 64, 128, 256]
LOAD_CAST = PATHS["gm2ub"][2]


def modes(mod):
    return sorted(row["auto"] for row in copy_annotations(mod) if row["auto"] is not None)


def part_a(report: Report) -> None:
    print("\n-- A1: footprint sweep, default profile (bypass from %d bytes)" % DEFAULT_THRESHOLD)
    for iters in FOOTPRINT_ITERS:
        func = K.stream_load(BLOCKS, TILE, iters)
        after = run_pass(snapshot_before_l2_pass(func))
        expected = [4] if iters * MIB >= DEFAULT_THRESHOLD else []
        report.check(f"A1/footprint_{iters}MiB", expected, modes(after))

    print("\n-- A2: tl.l2_cache_size_bytes sweep, 64 MiB footprint")
    before = snapshot_before_l2_pass(K.stream_load(BLOCKS, TILE, 64))
    for l2 in L2_SWEEP:
        after = run_pass(before, l2_bytes=l2)
        expected = [4] if 64 * MIB >= l2 // 4 else []
        report.check(f"A2/l2_{l2 // MIB}MiB(threshold {l2 // 4 // MIB}MiB)", expected, modes(after))


def part_b(report: Report, args) -> None:
    print("\n-- B: device sweep (cold = L2 flushed per rep, warm = input left in L2)")
    try:
        import torch
        import torch_npu  # noqa: F401

        from tilelang.profiler import do_bench

        assert torch.npu.is_available(), "no NPU visible"
        torch.manual_seed(0)
    except Exception as err:  # noqa: BLE001
        report.skipped("B/device", f"{type(err).__name__}: {err}")
        return

    def measure_cold(kernel, x):
        return do_bench(lambda: kernel(x), backend="msprof", _n_warmup=args.warmup, _n_repeat=args.repeat, cache_size=args.flush_mb)

    def timed(fn, iters):
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.npu.synchronize()
        return start.elapsed_time(end) / iters  # ms

    table = []
    report.extra["device_table"] = table
    report.extra["default_profile"] = {"l2_bytes": DEFAULT_L2_BYTES, "threshold_bytes": DEFAULT_THRESHOLD}
    for size_mib in DEVICE_SIZES_MIB:
        iters = size_mib  # 32 cores x 32 KiB x iters = iters MiB
        x = torch.randn(iters * MIB // 2, device="npu").to(torch.bfloat16)
        kernels = {
            "ctrl0": compile_kernel(K.stream_load(BLOCKS, TILE, iters, ctrl=0), enabled=False),
            "ctrl4": compile_kernel(K.stream_load(BLOCKS, TILE, iters, ctrl=4), enabled=False),
            "pass": compile_kernel(K.stream_load(BLOCKS, TILE, iters), enabled=True),
        }
        src = {name: source_operands(kernel.get_kernel_source())[LOAD_CAST] for name, kernel in kernels.items()}
        dma_ok = report.check(f"B/{size_mib}MiB/load_dma_not_eliminated", True, all(bool(values) for values in src.values()), str(src))
        if src["pass"] == src["ctrl0"]:
            equals = "ctrl0"
        elif src["pass"] == src["ctrl4"]:
            equals = "ctrl4"
        else:
            equals = "other"
        policy_ok = report.check(f"B/{size_mib}MiB/pass_source_equals", "ctrl4" if size_mib * MIB >= DEFAULT_THRESHOLD else "ctrl0", equals, str(src))
        if not (dma_ok and policy_ok):
            report.skipped(f"B/{size_mib}MiB/timing", "static operand gate failed")
            del x, kernels
            continue

        samples = {name: [] for name in kernels}
        for _ in range(args.samples):  # interleave variants against drift
            for name, kernel in kernels.items():
                samples[name].append(measure_cold(kernel, x))

        warm = {}
        try:
            reader = kernels["ctrl0"]
            for _ in range(3):
                reader(x), kernels["ctrl0"](x), kernels["ctrl4"](x), kernels["pass"](x)
            torch.npu.synchronize()
            base = timed(lambda: reader(x), args.warm_iters)
            for name in ("ctrl0", "ctrl4", "pass"):
                pair = timed(lambda: (reader(x), kernels[name](x)), args.warm_iters)
                warm[name] = max(pair - base, 0.0)
        except Exception as err:  # noqa: BLE001 - event timing is not available everywhere
            report.skipped(f"B/{size_mib}MiB/warm", f"{type(err).__name__}: {err}")
            warm = {}

        row = {
            "size_mib": size_mib,
            "pass_source_equals": equals,
            "cold_us": {name: statistics.median(values) * 1000 for name, values in samples.items()},
            "cold_us_all": {name: [v * 1000 for v in values] for name, values in samples.items()},
            "warm_us": {name: value * 1000 for name, value in warm.items()},
        }
        row["cold_gbps"] = {name: size_mib * MIB / (value * 1000) if value > 0 else 0.0 for name, value in row["cold_us"].items()}
        report.check(
            f"B/{size_mib}MiB/cold_measurement_valid",
            True,
            all(math.isfinite(value) and value > 0 for value in row["cold_us"].values()),
            str(row["cold_gbps"]),
        )
        table.append(row)
        cold_us = row["cold_us"]
        line = f"     {size_mib:>4} MiB  cold: mode0 {cold_us['ctrl0']:8.1f} us  mode4 {cold_us['ctrl4']:8.1f} us  pass {cold_us['pass']:8.1f} us  (pass == {equals})"
        if warm:
            line += f"  | warm: mode0 {row['warm_us']['ctrl0']:8.1f} us  mode4 {row['warm_us']['ctrl4']:8.1f} us"
        print(line)
        del x, kernels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("l2_cache_pass_exp_out"))
    parser.add_argument("--no-device", action="store_true", help="run part A only")
    parser.add_argument("--samples", type=int, default=5, help="do_bench samples per cell (median is reported)")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--flush-mb", type=int, default=256, help="L2 flush buffer; raise it if the L2 exceeds 256 MiB")
    parser.add_argument("--warm-iters", type=int, default=200)
    args = parser.parse_args()
    report = Report("s6_threshold")
    print("== S6 bypass threshold ==")
    try:
        part_a(report)
    except Exception as err:  # noqa: BLE001
        report.error("A/ir", err)
    if not args.no_device:
        try:
            part_b(report, args)
        except Exception as err:  # noqa: BLE001 - preserve the JSON on a device/profiler failure
            report.error("B/device_sweep", err)
    return finish(report, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
