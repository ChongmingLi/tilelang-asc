"""测量本机 L2 的有效容量（按 kernel 的 L2 计数器）。

方法：被测 kernel 在**同一次 launch 内**把同一块 X MiB 读两遍，两次 copy 都显式
钉成 `l2_cache_ctrl=0`（用户提示优先，pass 不会改写），因此只有默认的分配行为。

  X <= C 时：第一遍全部未命中并分配（victim = X），第二遍全部命中（hit = X）。
  X >  C 时：第一遍 victim = X；第二遍的前 X-C 字节又被挤出（victim = X-C），
             只有最后 C 字节命中（hit = C）。
  两种情况都满足 hit ~= min(X, C)，victim ~= 2X - hit。

于是 hit 随 X 增长直到饱和，饱和点就是有效容量 C。与"预读 kernel + 被测 kernel"的
两段式相比，本方法不依赖跨 launch 的驻留，对同卡上其它进程的中等强度干扰更稳。

    python examples/ascend/auto_l2_cache/ops/capacity_probe.py --out-dir auto_l2_cache_ops_out
    python examples/ascend/auto_l2_cache/ops/capacity_probe.py --sizes 64,96,128,160,192,256
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3]))
sys.path.insert(0, str(HERE.parents[1] / "l2_cache_pass_exp"))

import common as C  # noqa: E402
from pmu_probe import COUNTERS  # noqa: E402
from regression import _number, _rows  # noqa: E402

MIB = 1 << 20
CORES = 64
TILE = 4096  # 64 cores x 4096 fp32 = 1 MiB per launch step


def _lang():
    import tilelang.ascend.language as T

    return T


def read_twice(n: int, tile: int = TILE, dtype: str = "float32"):
    """Read the whole tensor twice inside one launch, both copies pinned to mode 0."""
    if n % (CORES * tile):
        raise ValueError(f"read_twice expects n divisible by {CORES * tile}")
    iterations = n // (CORES * tile)
    threads = min(512, tile)
    T = _lang()

    @T.prim_func
    def main(X: T.Tensor((n,), dtype)):
        with T.Kernel(CORES) as core_id:
            ub = T.alloc_shared((tile,), dtype)
            sink = T.alloc_shared((tile,), dtype)
            T.annotate_buffer_versions({ub: 2})
            for t in T.serial(iterations):
                base = (t * CORES + core_id) * tile
                T.copy(X[base : base + tile], ub, l2_cache_ctrl=0)
                with T.SimtVF(threads=threads):
                    for i in T.Parallel(tile, coalesced_width=T.int32(1)):
                        sink[i] = ub[i]
            for t2 in T.serial(iterations):
                base = (t2 * CORES + core_id) * tile
                T.copy(X[base : base + tile], ub, l2_cache_ctrl=0)
                with T.SimtVF(threads=threads):
                    for i in T.Parallel(tile, coalesced_width=T.int32(1)):
                        sink[i] = ub[i]

    return main


def _profile(measured, tensor, scratch, trace_dir: Path, steps: int, torch, torch_npu):
    """Median counters of the measured kernel, L2 flushed before every launch."""
    import shutil

    shutil.rmtree(trace_dir, ignore_errors=True)
    trace_dir.mkdir(parents=True, exist_ok=True)

    def step():
        scratch.sum()
        measured(tensor)
        torch.npu.synchronize()

    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=steps, repeat=1, skip_first=0),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(trace_dir)),
        experimental_config=torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            aic_metrics=torch_npu.profiler.AiCMetrics.L2Cache,
            l2_cache=True,
            data_simplification=False,
        ),
    ) as prof:
        for _ in range(steps):
            step()
            prof.step()

    # kernel_details and op_summary do not always agree on the counter scale, so
    # read exactly one of them: kernel_details first, op_summary only as a fallback.
    launches, source = [], None
    for prefix in ("kernel_details", "op_summary"):
        for path in sorted(trace_dir.rglob("*.csv")):
            if not path.name.startswith(prefix):
                continue
            for row in _rows(path):
                if str(row.get("Name") or row.get("Op Name") or "") == "main_kernel":
                    launches.append({key: _number(row.get(key)) for key in COUNTERS})
        if launches:
            source = prefix
            break
    if not launches:
        return {"error": "no main_kernel rows"}
    medians = {key: statistics.median([row[key] for row in launches if row.get(key) is not None]) for key in COUNTERS}
    return {
        "launches": len(launches),
        "counter_source": source,
        "medians": medians,
        "hit_mib": medians["aiv_read_local_l2_hit"] * 128 / MIB,
        "victim_mib": medians["aiv_read_local_l2_victim"] * 128 / MIB,
        "miss_mib": medians["aiv_read_local_l2_miss"] * 256 / MIB,
        "aiv_time_us": medians["aiv_time(us)"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("auto_l2_cache_ops_out"))
    parser.add_argument("--sizes", default="16,32,48,64,80,96,112,128,144,160,176,192,224,256,320,384,512")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--flush-mb", type=int, default=256)
    parser.add_argument("--repeat-sweep", type=int, default=1, help="repeat the whole sweep and keep every round")
    args = parser.parse_args()

    C.use_repo_tilelang()
    import torch
    import torch_npu  # noqa: F401

    if not torch.npu.is_available():
        raise SystemExit("no NPU visible")
    tilelang = C.tilelang()
    tilelang.disable_cache()

    sizes = [int(item) for item in args.sizes.split(",") if item.strip()]
    scratch = torch.ones((args.flush_mb << 20) // 4, dtype=torch.int32, device="npu")
    rounds = []
    for round_index in range(args.repeat_sweep):
        rows = []
        print(f"--- round {round_index + 1}/{args.repeat_sweep} ---")
        print(f"{'X MiB':>7} | {'hit MiB':>9} | {'victim MiB':>11} | {'miss MiB':>9} | {'hit/X':>6} | {'t us':>8}")
        for mib in sizes:
            n = mib * MIB // 4
            measured = tilelang.compile(read_twice(n), out_idx=None, target="ascend")
            tensor = torch.randn(n, device="npu")
            for _ in range(3):
                measured(tensor)
            torch.npu.synchronize()
            record = _profile(measured, tensor, scratch, args.out_dir / "capacity" / f"x{mib}", args.steps, torch, torch_npu)
            record["x_mib"] = mib
            record["elements"] = n
            rows.append(record)
            ratio = record.get("hit_mib", float("nan")) / mib
            print(
                f"{mib:>7} | {record.get('hit_mib', float('nan')):>9.2f} | {record.get('victim_mib', float('nan')):>11.2f} |"
                f" {record.get('miss_mib', float('nan')):>9.2f} | {ratio:>6.2f} | {record.get('aiv_time_us', float('nan')):>8.2f}",
                flush=True,
            )
            del tensor
            torch.npu.empty_cache()
        rounds.append(rows)

    path = args.out_dir / "capacity" / "capacity_probe.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sizes_mib": sizes, "steps": args.steps, "rounds": rounds}, indent=2), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())