"""Stage 7: end-to-end latency of real operators, pass off vs on (needs NPU).

Each operator is compiled with the pass off, on, and on + experimental, then
sampled in an interleaved order with do_bench(msprof) so that drift affects
all variants equally. Outputs are first checked bitwise identical across
variants, and for operators whose sites the pass does not change the
generated source must be byte-identical too.

    python examples/ascend/l2_cache_pass_exp/s7_perf.py --out-dir l2_cache_pass_exp_out
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import l2exp_kernels as K  # noqa: E402
from l2exp_common import Report, compile_kernel, finish  # noqa: E402

MODES = ("off", "on", "experimental")


def scenarios(torch):
    def vecadd():
        n = 2**26  # A and B are 256 MiB each: streamed once
        a, b = torch.randn(n, device="npu"), torch.randn(n, device="npu")
        return K.vecadd(n), (lambda: [a, b, torch.empty(n, device="npu")]), {2: n}, 3 * n * 4  # two reads + one write

    def rmsnorm():
        batch, d = 8192, 4096  # X is 128 MiB: streamed once
        x = torch.randn(batch * d, device="npu")
        w = torch.randn(d, device="npu")
        return K.rmsnorm(batch, d), (lambda: [x, torch.empty(batch * d, device="npu"), w, torch.empty(batch, device="npu"), 1e-6]), {1, 3}, (2 * batch * d + d + batch) * 4

    def copy_out():
        n = 32 * 64 * K.tile_elems(K.TILE_BYTES, K.BF16)  # 64 MiB in, 64 MiB out
        x = torch.randn(n, device="npu").to(torch.bfloat16)
        return K.copy_out(32, K.TILE_BYTES, 64), (lambda: [x, torch.empty_like(x)]), {1: n}, 2 * n * 2  # one read + one write of bf16

    def gemm():
        m = k = n = 4096  # X and W tiles are shared across cores: no change expected
        a = torch.randn(m, k, device="npu").to(torch.bfloat16)
        b = torch.randn(n, k, device="npu").to(torch.bfloat16)
        return K.gemm(m, k, n), (lambda: [a, b, torch.empty(m, n, device="npu")]), {2: m * n}, None

    # name, factory, sites expected to change (False -> source must be identical)
    return [
        ("vecadd_2^26", vecadd, True),
        ("rmsnorm_8192x4096", rmsnorm, True),
        ("copy_out_64MiB", copy_out, True),
        ("persistent_gemm_4096", gemm, False),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("l2_cache_pass_exp_out"))
    parser.add_argument("--samples", type=int, default=5, help="do_bench samples per variant (median is reported)")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--flush-mb", type=int, default=256)
    parser.add_argument("--tolerance", type=float, default=0.03, help="allowed slowdown of the pass-on variant (fraction)")
    parser.add_argument("--only", default="", help="comma list of scenario names (default: all)")
    args = parser.parse_args()
    report = Report("s7_perf")
    print("== S7 operator latency ==")
    try:
        import torch
        import torch_npu  # noqa: F401

        from tilelang.profiler import do_bench

        assert torch.npu.is_available(), "no NPU visible"
        torch.manual_seed(0)
    except Exception as err:  # noqa: BLE001
        report.skipped("device", f"{type(err).__name__}: {err}")
        return finish(report, args.out_dir)

    wanted = {name.strip() for name in args.only.split(",") if name.strip()}
    table = []
    for name, factory, changes in scenarios(torch):
        if wanted and name not in wanted:
            continue
        print(f"\n-- {name}")
        try:
            func, make_args, outputs, traffic = factory()
            kernels = {mode: compile_kernel(func, enabled=mode != "off", experimental=mode == "experimental") for mode in MODES}
            sources = {mode: kernel.get_kernel_source() for mode, kernel in kernels.items()}
            valid = report.check(f"{name}/source_changes_with_pass", changes, sources["on"] != sources["off"])

            results = {}
            for mode in MODES:
                run_args = make_args()
                kernels[mode](*run_args)
                torch.npu.synchronize()
                results[mode] = run_args
            for pos in outputs:
                for mode in MODES[1:]:
                    valid = report.check(f"{name}/arg{pos}/bitwise_equal_{mode}_vs_off", True, torch.equal(results["off"][pos], results[mode][pos])) and valid
            if not valid:
                report.skipped(f"{name}/performance", "source or bitwise correctness gate failed")
                continue

            samples = {mode: [] for mode in MODES}
            for _ in range(args.samples):
                for mode in MODES:
                    run_args = make_args()
                    samples[mode].append(
                        do_bench(lambda kernel=kernels[mode], a=run_args: kernel(*a), backend="msprof", _n_warmup=args.warmup, _n_repeat=args.repeat, cache_size=args.flush_mb)
                    )
            med = {mode: statistics.median(values) for mode, values in samples.items()}
            row = {"name": name, "median_us": {m: v * 1000 for m, v in med.items()}, "samples_us": {m: [s * 1000 for s in v] for m, v in samples.items()}}
            if traffic:
                row["gbps"] = {m: traffic / (med[m] * 1e6) for m in MODES}
            table.append(row)
            print(f"     median us: " + "  ".join(f"{m}={v * 1000:9.1f}" for m, v in med.items()))
            for mode in MODES[1:]:
                slowdown = med[mode] / med["off"] - 1.0
                status = "OK" if slowdown <= args.tolerance else "FAIL"
                report.add(f"{name}/{mode}_not_slower_than_off", f"slowdown <= {args.tolerance:.0%}", f"{slowdown:+.1%}", status, f"{med['off'] * 1000:.1f} us -> {med[mode] * 1000:.1f} us")
            del kernels, results, run_args
        except Exception as err:  # noqa: BLE001
            report.error(name, err)
    report.extra["table"] = table
    return finish(report, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
