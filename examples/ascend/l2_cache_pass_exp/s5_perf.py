"""S5: performance on the NPU.

Three measurements, each compiling several variants of one kernel and timing
them in an interleaved order so that machine drift affects every variant alike:

A/B         a 256 MiB-per-tensor vector add. ``off`` (path default), ``on``
            (the pass), ``exp`` (experimental) are compared with kernels that
            carry the same mode as a user hint (``manual_0``, ``manual_4``).
            Cold timing: the L2 is flushed before every repetition.
threshold   1 to 128 MiB per input tensor, modes 0 and 4 and the pass.
            Cold timing, and warm timing: a mode-0 reader loads the inputs
            right before the measured kernel, so they may still be in L2.
            This is the situation the L2/4 bypass threshold exists for.
operators   the repository's vecadd, rmsnorm and GEMM examples, pass off /
            on / experimental.

Timings are reported, not judged, except where the docstring of a group says
otherwise. Use --samples to raise the number of timing samples.

    python examples/ascend/l2_cache_pass_exp/s5_perf.py --out-dir l2_cache_pass_exp_out --samples 5
    python examples/ascend/l2_cache_pass_exp/s5_perf.py --group threshold --sizes 4,16,32,64
"""

from __future__ import annotations

import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
from cases import vecadd_stream  # noqa: E402

MIB = 1 << 20
GROUPS = ("ab", "threshold", "operators")
THRESHOLD_MIB = 32  # the default profile bypasses from 32 MiB per site


# do_bench backend of the cold timings; select_cold_backend() lowers it to
# "event" on a machine where msprof reports no kernel.
COLD_BACKEND = "msprof"


def cold_ms(fn, flush_mb: int, warmup: int, repeat: int) -> float:
    from tilelang.profiler import do_bench

    return float(do_bench(fn, backend=COLD_BACKEND, _n_warmup=warmup, _n_repeat=repeat, cache_size=flush_mb))


def select_cold_backend(rec: C.Recorder, args, torch) -> None:
    """Use msprof when it returns data on this machine, otherwise NPU events.

    msprof timing needs profiler metrics that some toolchains do not provide;
    it then reports no kernel at all. Event timing works everywhere but
    includes the launch overhead of a few microseconds in every sample.
    """
    global COLD_BACKEND
    from tilelang.profiler import do_bench

    probe = torch.zeros(1 << 22, dtype=torch.int32, device="npu")
    reader = lambda: probe.view(-1, 4096).sum(dim=1, dtype=probe.dtype)  # noqa: E731
    try:
        ms = float(do_bench(reader, backend="msprof", _n_warmup=1, _n_repeat=2, cache_size=args.flush_mb))
        works = math.isfinite(ms) and ms > 0
    except Exception as err:  # noqa: BLE001
        works, ms = False, C.describe_exception(err, 200)
    if works:
        rec.check("cold timing method", True, "msprof", "msprof")
    else:
        COLD_BACKEND = "event"
        rec.warn(
            "cold timing method",
            "msprof",
            "event (every sample includes the launch overhead)",
            f"msprof returned no kernel time on this machine: {ms}",
        )
    rec.extra["cold_timing"] = COLD_BACKEND


def warm_pair(preload, fn, flush_mb: int, repeat: int) -> dict:
    """Event time of ``preload(); fn()`` minus the time of ``preload()`` alone.

    do_bench flushes L2 before every repetition, so each timed pair starts
    cold and the preload brings the inputs back into L2 for ``fn``.
    """
    from tilelang.profiler import do_bench

    shared = dict(backend="event", _n_warmup=2, _n_repeat=repeat, cache_size=flush_mb, return_mode="median")
    pair = float(do_bench(lambda: (preload(), fn()), **shared))
    alone = float(do_bench(preload, **shared))
    return {"pair_ms": pair, "preload_ms": alone, "delta_ms": pair - alone}


class Sampler:
    """Cold timing that visits every variant once per sample."""

    def __init__(self, args) -> None:
        self.args = args

    def run(self, rec: C.Recorder, label: str, fns: dict) -> dict:
        samples = {name: [] for name in fns}
        try:
            for _ in range(self.args.samples):
                for name, fn in fns.items():
                    samples[name].append(cold_ms(fn, self.args.flush_mb, self.args.warmup, self.args.repeat))
        except Exception as err:  # noqa: BLE001
            rec.error(f"{label}: cold timing", C.describe_exception(err, 600))
            return {}
        medians = {}
        for name, values in samples.items():
            valid = [value for value in values if math.isfinite(value) and value > 0]
            rec.check(f"{label}: cold timing is valid [{name}]", len(valid) == len(values) and bool(valid), "positive durations", values)
            if valid:
                medians[name] = statistics.median(valid)
        return medians


def ratio(new: float, base: float) -> float:
    return (new - base) / base * 100.0


def _compile(func, config: dict):
    return C.tilelang().compile(func, out_idx=None, target="ascend", pass_configs=config)


def _operands(kernel) -> dict:
    return C.source_by_op(kernel.get_kernel_source())


def group_ab(rec: C.Recorder, args, torch) -> None:
    n = 1 << 26
    specs = {
        "off": ({}, lambda: vecadd_stream(n)),
        "on": ({C.ENABLE: True}, lambda: vecadd_stream(n)),
        "exp": ({C.ENABLE: True, C.EXPERIMENTAL: True}, lambda: vecadd_stream(n)),
        "manual_0": ({}, lambda: vecadd_stream(n, ctrl_load=0)),
        "manual_4": ({}, lambda: vecadd_stream(n, ctrl_load=4)),
    }
    label = "A/B 256 MiB vecadd"
    try:
        kernels = {name: _compile(build(), config) for name, (config, build) in specs.items()}
        a, b = (torch.randn(n, device="npu") for _ in range(2))
        out = torch.zeros(n, device="npu")
    except Exception as err:  # noqa: BLE001
        rec.error(f"{label}: compile", C.describe_exception(err, 900))
        return
    operands = {name: _operands(kernel) for name, kernel in kernels.items()}
    rec.extra["ab"] = {"operands": operands}
    rec.check(f"{label}: the pass chooses the manual mode 4", operands["on"] == operands["manual_4"], operands["manual_4"], operands["on"])
    rec.check(f"{label}: pass-off equals manual mode 0", operands["off"] == operands["manual_0"], operands["manual_0"], operands["off"])

    medians = Sampler(args).run(rec, label, {name: (lambda kernel=kernel: kernel(a, b, out)) for name, kernel in kernels.items()})
    if not medians:
        return
    row = {"cold_ms": medians, "bytes": 3 * n * 4}
    if "on" in medians and "off" in medians:
        row["on_vs_off_pct"] = ratio(medians["on"], medians["off"])
        rec.check(
            f"{label}: the pass is not slower than pass-off by more than {args.tol:.0%}",
            row["on_vs_off_pct"] <= args.tol * 100,
            f">= -{args.tol:.0%}",
            f"{row['on_vs_off_pct']:+.1f}%",
        )
    if "on" in medians and "manual_4" in medians:
        row["on_vs_manual_4_pct"] = ratio(medians["on"], medians["manual_4"])
        gap = abs(row["on_vs_manual_4_pct"])
        if gap > args.tol * 100:
            rec.warn(
                f"{label}: the pass matches manual mode 4",
                f"within {args.tol:.0%}",
                row["on_vs_manual_4_pct"],
                "raise --samples if the gap stays",
            )
        else:
            rec.check(f"{label}: the pass matches manual mode 4", True, note=f"{row['on_vs_manual_4_pct']:+.1f}%")
    for name in ("manual_4", "exp"):
        if name in medians and "off" in medians:
            row[f"{name}_vs_off_pct"] = ratio(medians[name], medians["off"])
    rec.extra["ab"].update(row)
    print(f"  cold L2: {json.dumps(row, indent=None)}")


def group_threshold(rec: C.Recorder, args, torch) -> None:
    tile, blocks = 2048, 64
    label = "threshold"
    rows = []
    for mib in args.sizes:
        n = mib * MIB // 4
        try:
            specs = {
                "manual_0": ({}, lambda: vecadd_stream(n, blocks, tile, ctrl_load=0)),
                "manual_4": ({}, lambda: vecadd_stream(n, blocks, tile, ctrl_load=4)),
                "on": ({C.ENABLE: True}, lambda: vecadd_stream(n, blocks, tile)),
            }
            kernels = {name: _compile(build(), config) for name, (config, build) in specs.items()}
            a, b = (torch.randn(n, device="npu") for _ in range(2))
        except Exception as err:  # noqa: BLE001
            rec.error(f"{label} {mib} MiB: compile", C.describe_exception(err, 900))
            continue
        operands = {name: _operands(kernel) for name, kernel in kernels.items()}
        want = "manual_4" if mib >= THRESHOLD_MIB else "manual_0"
        rec.check(f"{label} {mib} MiB: the pass chooses {want}", operands["on"] == operands[want], operands[want], operands["on"])

        def runner(kernel, a=a, b=b):
            out = torch.zeros(n, device="npu")
            return lambda: kernel(a, b, out)

        fns = {name: runner(kernel) for name, kernel in kernels.items()}
        row = {"mib": mib, "operands": operands}
        medians = Sampler(args).run(rec, f"{label} {mib} MiB", fns)
        row["cold_ms"] = medians
        try:
            pre = torch.zeros(n, device="npu")
            preload = lambda: kernels["manual_0"](a, b, pre)  # noqa: E731
            row["warm_ms"] = {name: warm_pair(preload, fn, args.flush_mb, args.repeat) for name, fn in fns.items()}
        except Exception as err:  # noqa: BLE001
            rec.skip(f"{label} {mib} MiB: warm timing", f"event timing unavailable: {C.describe_exception(err, 200)}")
        rows.append(row)
        cold = {name: round(value * 1000, 1) for name, value in medians.items()}
        warm = {name: round(value["delta_ms"] * 1000, 1) for name, value in row.get("warm_ms", {}).items()}
        print(f"  {mib:>4} MiB per tensor: cold us {cold} | warm us {warm}")
    rec.extra["threshold"] = rows
    rec.extra["threshold_note"] = (
        "warm = event time of (mode-0 reader of the same inputs, then the kernel) minus the reader alone; "
        "a warm advantage of mode 0 that vanishes well below 32 MiB would argue for a lower threshold"
    )


def _example(name: str):
    path = C.REPO_ROOT / "examples" / "ascend" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def group_operators(rec: C.Recorder, args, torch) -> None:
    rows = []
    try:
        vecadd = _example("example_vecadd").vector_add(1 << 26, "simt")
        rmsnorm = _example("example_rmsnorm").rms_norm_fwd(4096, 4096)
        gemm = _example("example_gemm").gemm(2048, 2048, 2048, dtype="bfloat16")
    except Exception as err:  # noqa: BLE001
        rec.error("operators: build the example kernels", C.describe_exception(err, 900))
        return
    batch, d, eps = 4096, 4096, 1e-6
    operators = [
        ("vecadd_2^26", vecadd, -1, [torch.randn(1 << 26, device="npu"), torch.randn(1 << 26, device="npu")], 3 * (1 << 26) * 4),
        (
            "rmsnorm_4096x4096",
            rmsnorm,
            [1, 3],
            [torch.randn(batch * d, device="npu"), torch.randn(d, device="npu"), eps],
            (2 * batch * d + d + batch) * 4,
        ),
        (
            "gemm_2048_bf16",
            gemm,
            -1,
            [torch.randn(2048, 2048, device="npu").to(torch.bfloat16), torch.randn(2048, 2048, device="npu").to(torch.bfloat16)],
            2 * 2048**3 * 2 + 2048**2 * 4,
        ),
    ]
    configs = {"off": {}, "on": {C.ENABLE: True}, "exp": {C.ENABLE: True, C.EXPERIMENTAL: True}}
    for name, func, out_idx, inputs, nbytes in operators:
        try:
            kernels = {
                variant: C.tilelang().compile(func, out_idx=out_idx, target="ascend", pass_configs=config)
                for variant, config in configs.items()
            }
            results = {variant: kernel(*inputs) for variant, kernel in kernels.items()}
        except Exception as err:  # noqa: BLE001
            rec.error(f"operators {name}: compile or run", C.describe_exception(err, 900))
            continue
        base = results["off"] if isinstance(results["off"], (tuple, list)) else [results["off"]]
        for variant in ("on", "exp"):
            got = results[variant] if isinstance(results[variant], (tuple, list)) else [results[variant]]
            same = len(got) == len(base) and all(torch.equal(x, y) for x, y in zip(got, base))
            different = "different" if not same else "identical"
            rec.check(f"operators {name}: outputs are bitwise identical to pass-off [{variant}]", same, "bitwise identical", different)
        operands = {variant: _operands(kernel) for variant, kernel in kernels.items()}
        changed = {variant: operands[variant] != operands["off"] for variant in ("on", "exp")}
        row = {"operands": operands, "source_changed": changed, "bytes": nbytes}
        if changed["on"] or changed["exp"]:
            fns = {variant: (lambda kernel=kernel: kernel(*inputs)) for variant, kernel in kernels.items()}
            medians = Sampler(args).run(rec, f"operators {name}", fns)
            row["cold_ms"] = medians
            if "on" in medians and "off" in medians:
                row["on_vs_off_pct"] = ratio(medians["on"], medians["off"])
                rec.check(
                    f"operators {name}: the pass is not slower than pass-off by more than {args.tol:.0%}",
                    row["on_vs_off_pct"] <= args.tol * 100,
                    f">= -{args.tol:.0%}",
                    f"{row['on_vs_off_pct']:+.1f}%",
                )
            if "exp" in medians and "off" in medians:
                row["exp_vs_off_pct"] = ratio(medians["exp"], medians["off"])
        else:
            rec.skip(f"operators {name}: timing", "the pass changed no operand, so all variants run the same code")
        rows.append(row)
    rec.extra["operators"] = rows


def _add_arguments(parser) -> None:
    parser.add_argument("--group", default="ab,threshold,operators", help="comma list: ab,threshold,operators")
    parser.add_argument("--samples", type=int, default=3, help="cold timing samples per variant; the variants alternate within a sample")
    parser.add_argument("--warmup", type=int, default=5, help="warmup launches per timing")
    parser.add_argument("--repeat", type=int, default=10, help="timed launches per sample")
    parser.add_argument("--flush-mb", type=int, default=256, help="L2 flush buffer in MiB; at least twice the L2 size")
    parser.add_argument("--tol", type=float, default=0.05, help="slowdown of the pass against pass-off that still passes, as a fraction")
    parser.add_argument(
        "--sizes",
        type=lambda text: [int(item) for item in text.split(",") if item.strip()],
        default=[1, 4, 16, 32, 64, 128],
        help="MiB per input tensor for the threshold group",
    )


def main() -> int:
    rec = C.Recorder("S5", "性能：A/B、阈值扫描、真实算子")
    args, _ = C.parse_stage_args("S5", __doc__, default_only="", add_arguments=_add_arguments)
    if not C.npu_available():
        rec.skip("NPU", "no NPU visible; S5 needs a device")
        rec.save(args.out_dir)
        return 0
    C.use_repo_tilelang()
    import torch

    groups = {name.strip() for name in args.group.split(",") if name.strip()}
    unknown = groups - set(GROUPS)
    if unknown:
        rec.error("groups", f"unknown groups {sorted(unknown)}; choose from {list(GROUPS)}")
    select_cold_backend(rec, args, torch)
    runners = {"ab": group_ab, "threshold": group_threshold, "operators": group_operators}
    for group in GROUPS:
        if group in groups:
            runners[group](rec, args, torch)
    rec.save(args.out_dir)
    return C.stage_exit_code(rec)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as err:  # noqa: BLE001 - keep the failure in the summary
        sys.exit(C.crash_report("S5", "性能：A/B、阈值扫描、真实算子", err))
