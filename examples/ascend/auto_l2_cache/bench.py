"""Performance A/B for the AutoL2Cache pass on Ascend (A5).

Three measurements, all with a full L2 flush between repetitions. Timings
come from msprof where it reports kernel time; on a machine where it does
not, NPU events are used instead and the report says so.

* **stream**    large one-pass vector add.  ``on`` should match the manual
  NOTALLOC_KEEP policy and beat the default NORMAL_FIRST_VICTIM.
* **reuse**     small working set re-read many times.  ``on`` must be identical
  to ``off`` (the pass writes nothing for reuse).
* **threshold** tiny one-pass vector add.  ``on`` must not bypass L2 (the
  isolated footprint is below capacity), so ``on`` ≈ ``off``.

Usage (repository root, NPU available):

    python examples/ascend/auto_l2_cache/bench.py                 # all three
    python examples/ascend/auto_l2_cache/bench.py --group stream
    python examples/ascend/auto_l2_cache/bench.py --group stream --n 1073741824 --repeat 20
"""

import argparse
import json
import sys
from pathlib import Path

import tilelang

sys.path.insert(0, str(Path(__file__).parent))
from cases import N_BIG, N_SMALL, _copy_stream, _reuse  # noqa: E402

DEFAULT_STREAM_N = 2**30  # 4 GiB per fp32 tensor

# do_bench backend of the timings; select_timing() lowers it to "event" on a
# machine where msprof reports no kernel.
TIMING = "msprof"


def select_timing(args) -> str:
    """Use msprof when it returns data on this machine, otherwise NPU events."""
    global TIMING
    import torch
    from tilelang.profiler import do_bench

    probe = torch.zeros(1 << 22, dtype=torch.int32, device="npu")
    reader = lambda: probe.view(-1, 4096).sum(dim=1, dtype=probe.dtype)  # noqa: E731
    try:
        ms = float(do_bench(reader, backend="msprof", _n_warmup=1, _n_repeat=2, cache_size=args.flush_mb))
        works = ms > 0
    except Exception:  # noqa: BLE001 - any failure means msprof cannot be used here
        works = False
    if not works:
        TIMING = "event"
    note = "" if works else " (msprof reported no kernel; every sample includes the launch overhead)"
    print(f"timing: {TIMING}{note}")
    return TIMING


def time_ms(fn, args) -> float:
    """Median milliseconds of one launch; the L2 is flushed before each repetition."""
    from tilelang.profiler import do_bench

    return float(do_bench(fn, backend=TIMING, _n_warmup=args.warmup, _n_repeat=args.repeat, cache_size=args.flush_mb))


def _measure(group, configs, inputs, out_idx, args, bytes_moved) -> list[dict]:
    """Time every configuration of one group; the pass configuration also reaches the kernel cache."""
    rows = []
    for name, (config, build) in configs.items():
        kernel = tilelang.compile(build(), target="ascend", out_idx=out_idx, pass_configs=config)
        ms = time_ms(lambda: kernel(*inputs), args)
        gbps = bytes_moved / (ms * 1e6)
        rows.append({"group": group, "config": name, "us": round(ms * 1000, 2), "gbps": round(gbps, 1), "timing": TIMING})
        print(f"  {group}/{name:<12} {ms * 1000:8.1f} us  {gbps:7.1f} GB/s")
    return rows


def _bench_group_stream(torch, args) -> list[dict]:
    n = args.n
    inputs = (torch.randn(n, device="npu"), torch.randn(n, device="npu"))
    on = {"tl.enable_auto_l2_cache": True}
    configs = {
        "off": ({}, lambda: _copy_stream(n)),
        "on": (on, lambda: _copy_stream(n)),
        "manual_fv": ({}, lambda: _copy_stream(n, ctrl_a=0, ctrl_b=0)),
        "manual_lv": ({}, lambda: _copy_stream(n, ctrl_a=1, ctrl_b=1)),
        "manual_keep": ({}, lambda: _copy_stream(n, ctrl_a=4, ctrl_b=4)),
    }
    # Two inputs are read and one output is written.
    return _measure("stream", configs, inputs, -1, args, 3 * n * 4)


def _bench_group_reuse(torch, args) -> list[dict]:
    inputs = (torch.randn(N_BIG, device="npu"),)
    on = {"tl.enable_auto_l2_cache": True}
    configs = {
        "off": ({}, lambda: _reuse(N_BIG)),
        "on": (on, lambda: _reuse(N_BIG)),
        "manual_fv": ({}, lambda: _reuse(N_BIG, ctrl=0)),
        "manual_lv": ({}, lambda: _reuse(N_BIG, ctrl=1)),
        "manual_keep": ({}, lambda: _reuse(N_BIG, ctrl=4)),
    }
    # 32 blocks read the whole working set in 4 passes.
    return _measure("reuse", configs, inputs, None, args, 32 * 4 * N_BIG * 4)


def _bench_group_threshold(torch, args) -> list[dict]:
    inputs = (torch.randn(N_SMALL, device="npu"), torch.randn(N_SMALL, device="npu"))
    on = {"tl.enable_auto_l2_cache": True}
    configs = {
        "off": ({}, lambda: _copy_stream(N_SMALL, tile=1024)),
        "on": (on, lambda: _copy_stream(N_SMALL, tile=1024)),
    }
    return _measure("threshold", configs, inputs, -1, args, 3 * N_SMALL * 4)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", default="stream,reuse,threshold", help="comma list: stream,reuse,threshold")
    parser.add_argument("--n", type=int, default=DEFAULT_STREAM_N, help="stream tensor length (elements)")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--flush-mb", type=int, default=256, help="L2 flush buffer in MiB between reps")
    parser.add_argument("--out-dir", type=Path, default=Path("auto_l2_cache_out"))
    args = parser.parse_args()

    try:
        import torch
        import torch_npu  # noqa: F401
    except ImportError as err:
        raise SystemExit(f"torch/torch_npu is required for the bench: {err}") from None
    if not torch.npu.is_available():
        raise SystemExit("no NPU visible")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    select_timing(args)
    rows = []
    groups = {g.strip() for g in args.group.split(",") if g.strip()}

    if "stream" in groups:
        print(f"\n== stream (N={args.n}, {args.n * 4 / 2**30:.2f} GiB per tensor) ==")
        rows += _bench_group_stream(torch, args)
    if "reuse" in groups:
        print(f"\n== reuse (working set {N_BIG * 4 / 2**20:.0f} MiB, 32 blocks x 4 passes) ==")
        rows += _bench_group_reuse(torch, args)
    if "threshold" in groups:
        print(f"\n== threshold (working set {N_SMALL * 4 / 2**10:.0f} KiB) ==")
        rows += _bench_group_threshold(torch, args)

    report = args.out_dir / "bench.json"
    report.write_text(json.dumps(rows, indent=2))

    # Interpretation hints (not hard assertions: timing varies by machine).
    print("\n== interpretation ==")
    by_group = {}
    for row in rows:
        by_group.setdefault(row["group"], {})[row["config"]] = row
    if "stream" in by_group:
        g = by_group["stream"]
        if "on" in g and "manual_keep" in g and "off" in g:
            print(f"  stream: on={g['on']['gbps']} GB/s, manual_keep={g['manual_keep']['gbps']} GB/s, off={g['off']['gbps']} GB/s")
            print("  expect: on ~= manual_keep > off (bypassing L2 for one-pass data)")
    if "reuse" in by_group:
        g = by_group["reuse"]
        if "on" in g and "off" in g:
            print(f"  reuse: on={g['on']['gbps']} GB/s, off={g['off']['gbps']} GB/s")
            print("  expect: on ~= off (pass writes nothing for reuse)")
    if "threshold" in by_group:
        g = by_group["threshold"]
        if "on" in g and "off" in g:
            print(f"  threshold: on={g['on']['gbps']} GB/s, off={g['off']['gbps']} GB/s")
            print("  expect: on ~= off (isolated footprint below L2 capacity, no bypass)")

    print(f"\nreport: {report.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
