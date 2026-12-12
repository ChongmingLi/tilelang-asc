"""Manual l2_cache_mode A/B on a streaming half matrix add.

The operator is the same shape as the AutoL2Cache exp_c case -- two [8192, 8192]
half matrices, Z = X + Y, split over 64 AIV cores with Ping-Pong double buffering --
but every ``l2_cache_ctrl`` is written by hand, so the AutoL2Cache pass is not
involved at all (``tl.enable_auto_l2_cache`` stays unset). The only difference
between the two variants is the load mode:

    fv    asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM (0)
    keep  asc_load_l2_cache_mode::NOTALLOC_KEEP       (4)

The script compiles both, writes the generated AscendC out, prints the DMA mode
operands side by side, checks the result against a reference, and then times and
profiles the two variants with randomly alternating rounds.

    python examples/ascend/l2_mode_manual/run.py --rounds 21
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

import tilelang
import tilelang.ascend.language as T

ARCH = "dav-3510"
PROFILE_TAG = "vec"
OUT = Path("l2_mode_manual_out")
M = 8192
N = 8192
BLOCKS = 64
TILE_ROWS = 1
NUM_STAGES = 2
CUBE_M = 8192
CUBE_N = 8192
CUBE_K = 8192
# UB->GM keeps its path default (NOTALLOC_CLEAN, 4) and L0C->GM keeps its path
# default (NORMAL_FIRST_VICTIM, 0) in both variants, so only the loads differ.
STORE_MODE = {"vec": 4, "cube": 0}

# name -> (label, load mode, AscendC enumerator)
VARIANTS = {
    "fv": ("NORMAL_FIRST_VICTIM", 0, "asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM"),
    "keep": ("NOTALLOC_KEEP", 4, "asc_load_l2_cache_mode::NOTALLOC_KEEP"),
}

AI_CORE_FIELDS = (
    ("Task Duration(us)", "任务总时间（算子执行时间以该参数为准）"),
    ("aiv_total_cycles", "Task 执行总 cycle 数"),
    ("aiv_mte2_time(us)", "MTE2（GM → AI Core 搬运）耗时"),
    ("aiv_mte2_ratio", "MTE2 cycle 占 total cycle 比例"),
    ("aiv_mte3_time(us)", "MTE3（UB → GM 搬运）耗时"),
    ("aiv_mte3_ratio", "MTE3 cycle 占 total cycle 比例"),
    ("aiv_vec_time(us)", "vec（向量运算）耗时"),
    ("aiv_vec_ratio", "vec cycle 占 total cycle 比例"),
)
L2_FIELDS = (
    ("Task Duration(us)", "任务总时间"),
    ("aiv_total_cycles", "Task 执行总 cycle 数"),
    ("aiv_write_local_l2_hit", "写 Cache 命中次数（对应指南 aiv_write_cache_hit）"),
    ("aiv_write_local_l2_miss", "写 Cache 缺失次数（对应指南 aiv_write_cache_miss_allocate）"),
    ("aiv_read_local_l2_hit", "读 Cache 命中次数"),
    ("aiv_read_local_l2_miss", "读 Cache 缺失次数"),
    ("aiv_read_local_l2_victim", "读 Cache 未命中并触发换出的次数"),
)
# The Cube path reports on the AIC counters; the vector path on the AIV ones.
AI_CORE_FIELDS_CUBE = (
    ("Task Duration(us)", "任务总时间（算子执行时间以该参数为准）"),
    ("aic_total_cycles", "Task 执行总 cycle 数（Cube）"),
    ("aic_mte1_time(us)", "MTE1（L1 → L0 搬运）耗时"),
    ("aic_mte1_ratio", "MTE1 cycle 占比"),
    ("aic_mte2_time(us)", "MTE2（GM → L1 搬运）耗时"),
    ("aic_mte2_ratio", "MTE2 cycle 占比"),
    ("aic_mte3_time(us)", "MTE3 耗时（Cube 路径上写回走 fixpipe，这里恒为 0）"),
    ("aic_mte3_ratio", "MTE3 cycle 占比"),
    ("aic_fixpipe_time(us)", "fixpipe（L0C → GM 写回）耗时"),
    ("aic_fixpipe_ratio", "fixpipe cycle 占比"),
    ("aic_mac_time(us)", "mac（矩阵乘）耗时"),
    ("aic_mac_ratio", "mac cycle 占比"),
)
L2_FIELDS_CUBE = (
    ("Task Duration(us)", "任务总时间"),
    ("aic_total_cycles", "Task 执行总 cycle 数（Cube）"),
    ("aic_write_local_l2_hit", "写 Cache 命中次数"),
    ("aic_write_local_l2_miss", "写 Cache 缺失后重新分配次数"),
    ("aic_read_local_l2_hit", "读 Cache 命中次数"),
    ("aic_read_local_l2_miss", "读 Cache 缺失次数"),
    ("aic_read_local_l2_victim", "读 Cache 未命中并触发换出的次数"),
)
FIELDS = {
    "vec": (AI_CORE_FIELDS, L2_FIELDS),
    "cube": (AI_CORE_FIELDS_CUBE, L2_FIELDS_CUBE),
}
L2_COUNTERS = tuple(name for name, _ in L2_FIELDS) + tuple(name for name, _ in L2_FIELDS_CUBE)
PIPE_COUNTERS = tuple(name for name, _ in AI_CORE_FIELDS) + tuple(name for name, _ in AI_CORE_FIELDS_CUBE)


def build(load_mode: int):
    """Z = X + Y with every l2_cache_ctrl written by hand."""
    rows_per_block = M // BLOCKS
    iterations = rows_per_block // TILE_ROWS

    @T.prim_func
    def main(X: T.Tensor((M, N), "float16"), Y: T.Tensor((M, N), "float16"), Z: T.Tensor((M, N), "float16")):
        with T.Kernel(BLOCKS) as bx:
            x_ub = T.alloc_shared((TILE_ROWS, N), "float16")
            y_ub = T.alloc_shared((TILE_ROWS, N), "float16")
            z_ub = T.alloc_shared((TILE_ROWS, N), "float16")
            T.annotate_buffer_versions({x_ub: NUM_STAGES, y_ub: NUM_STAGES, z_ub: NUM_STAGES})
            for step in T.Pipelined(iterations, num_stages=NUM_STAGES):
                row = bx * rows_per_block + step * TILE_ROWS
                T.copy(X[row : row + TILE_ROWS, :], x_ub, l2_cache_ctrl=load_mode)
                T.copy(Y[row : row + TILE_ROWS, :], y_ub, l2_cache_ctrl=load_mode)
                with T.SimtVF(threads=2048):
                    for i, j in T.Parallel(TILE_ROWS, N):
                        z_ub[i, j] = x_ub[i, j] + y_ub[i, j]
                T.copy(z_ub, Z[row : row + TILE_ROWS, :], l2_cache_ctrl=STORE_MODE)

    return main


def build_cube(load_mode: int, store_mode: int = 0):
    """C = X @ W^T through the Cube path, every l2_cache_ctrl written by hand.

    The GM->L1 loads take the load mode under test; the L0C->GM store keeps
    NORMAL_FIRST_VICTIM (0), which is that path's default and does allocate in
    L2 -- the store therefore pollutes L2 in both variants, which is what makes
    the load bypass observable.
    """
    tile_m, tile_n, tile_k = 128, 128, 64
    m_tiles, n_tiles, k_tiles = CUBE_M // tile_m, CUBE_N // tile_n, CUBE_K // tile_k
    out_tiles = m_tiles * n_tiles
    tiles_per_block = out_tiles // BLOCKS

    @T.prim_func
    def main(
        X: T.Tensor((CUBE_M, CUBE_K), "bfloat16"),
        W: T.Tensor((CUBE_N, CUBE_K), "bfloat16"),
        C: T.Tensor((CUBE_M, CUBE_N), "float32"),
    ):
        with T.Kernel(BLOCKS) as bx:
            res = T.alloc_l0c((tile_m, tile_n), "float32")
            x_l1 = T.alloc_l1((tile_m, tile_k), "bfloat16")
            w_l1 = T.alloc_l1((tile_n, tile_k), "bfloat16")
            for t in T.serial(tiles_per_block):
                tile_idx = t * BLOCKS + bx
                m_tile = tile_idx // n_tiles
                n_tile = tile_idx % n_tiles
                for kt in T.serial(k_tiles):
                    T.copy(
                        X[m_tile * tile_m : (m_tile + 1) * tile_m, kt * tile_k : (kt + 1) * tile_k],
                        x_l1,
                        l2_cache_ctrl=load_mode,
                    )
                    T.copy(
                        W[n_tile * tile_n : (n_tile + 1) * tile_n, kt * tile_k : (kt + 1) * tile_k],
                        w_l1,
                        l2_cache_ctrl=load_mode,
                    )
                    T.gemm(x_l1, w_l1, res, transpose_B=True, clear_accum=kt == 0)
                T.copy(
                    res,
                    C[m_tile * tile_m : (m_tile + 1) * tile_m, n_tile * tile_n : (n_tile + 1) * tile_n],
                    l2_cache_ctrl=store_mode,
                )

    return main


def operands(source: str) -> dict:
    """The L2 mode operand of every generated DMA call."""
    import re

    load = re.findall(r"static_cast<asc_load_l2_cache_mode>\((\d+)\)", source)
    store = re.findall(r"static_cast<asc_store_l2_cache_mode>\((\d+)\)", source)
    return {"load": [int(v) for v in load], "store": [int(v) for v in store]}


def profile(kernel, args, torch, torch_npu, metric_name: str, counters, steps: int = 3) -> dict:
    import csv
    import shutil

    trace_dir = OUT / "pmu" / f"{PROFILE_TAG}_{metric_name}"
    shutil.rmtree(trace_dir, ignore_errors=True)
    trace_dir.mkdir(parents=True, exist_ok=True)
    scratch = torch.ones((256 << 20) // 4, dtype=torch.int32, device="npu")
    for _ in range(3):
        kernel(*args)
    torch.npu.synchronize()

    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=steps, repeat=1, skip_first=0),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(trace_dir)),
        experimental_config=torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            aic_metrics=getattr(torch_npu.profiler.AiCMetrics, metric_name),
            l2_cache=True,
            data_simplification=False,
        ),
    ) as prof:
        for _ in range(steps):
            scratch.sum()
            kernel(*args)
            torch.npu.synchronize()
            prof.step()

    def number(value):
        try:
            return float(str(value).strip())
        except (TypeError, ValueError):
            return None

    launches = []
    for path in sorted(trace_dir.rglob("*.csv")):
        if not (path.name.startswith("kernel_details") or path.name.startswith("op_summary")):
            continue
        with path.open(encoding="utf-8", errors="replace") as handle:
            for row in csv.DictReader(handle):
                if str(row.get("Name") or row.get("Op Name") or "") == "main_kernel":
                    launches.append({key: number(row.get(key)) for key in counters})
    if not launches:
        return {"error": "no main_kernel rows in the profiler output"}
    medians = {}
    for key in counters:
        values = [row[key] for row in launches if row.get(key) is not None]
        medians[key] = statistics.median(values) if values else None
    return {"launches": launches, "medians": medians}


def time_ms(fn) -> float:
    from tilelang.profiler import do_bench

    for backend in ("msprof", "event"):
        try:
            return float(do_bench(fn, backend=backend, _n_warmup=5, _n_repeat=10, return_mode="median"))
        except Exception:  # noqa: BLE001 - fall back to the next backend
            continue
    raise RuntimeError("no timing backend worked")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--case", choices=("vec", "cube"), default="vec")
    args = parser.parse_args()
    global PROFILE_TAG
    PROFILE_TAG = args.case
    OUT.mkdir(parents=True, exist_ok=True)

    import torch
    import torch_npu  # noqa: F401

    if not torch.npu.is_available():
        raise SystemExit("no NPU visible")
    tilelang.disable_cache()

    if args.case == "vec":
        tensors = (
            torch.randn(M, N, device="npu").to(torch.float16),
            torch.randn(M, N, device="npu").to(torch.float16),
            torch.zeros(M, N, device="npu", dtype=torch.float16),
        )
        expected = tensors[0].float() + tensors[1].float()
        make = lambda mode: build(mode)  # noqa: E731
        shape = [M, N]
    else:
        tensors = (
            torch.randn(CUBE_M, CUBE_K, device="npu").to(torch.bfloat16),
            torch.randn(CUBE_N, CUBE_K, device="npu").to(torch.bfloat16),
            torch.zeros(CUBE_M, CUBE_N, device="npu", dtype=torch.float32),
        )
        expected = tensors[0].float() @ tensors[1].float().T
        make = lambda mode: build_cube(mode, STORE_MODE["cube"])  # noqa: E731
        shape = [CUBE_M, CUBE_N, CUBE_K]

    record = {"case": args.case, "shape": shape, "blocks": BLOCKS, "rounds": args.rounds, "variants": {}}
    kernels = {}
    for name, (label, mode, enumerator) in VARIANTS.items():
        kernel = tilelang.compile(make(mode), out_idx=None, target="ascend")  # pass stays disabled
        source = kernel.get_kernel_source()
        (args.out / f"kernel_{args.case}_{name}.asc").write_text(source, encoding="utf-8")
        kernel(*tensors)
        torch.npu.synchronize()
        diff = float((tensors[2].float() - expected).abs().max().item())
        record["variants"][name] = {
            "label": label,
            "load_mode": mode,
            "enumerator": enumerator,
            "operands": operands(source),
            "source": str(args.out / f"kernel_{args.case}_{name}.asc"),
            "max_abs_diff": diff,
        }
        kernels[name] = kernel
        print(f"[{name}] {label} ({enumerator})")
        print(f"    DMA mode operands: {record['variants'][name]['operands']}")
        print(f"    max |out - reference| = {diff:.3e}")

    # ---- timing: random alternation ----------------------------------------
    rows = {name: [] for name in kernels}
    order = list(kernels)
    for _ in range(args.rounds):
        random.shuffle(order)
        for name in order:
            rows[name].append(time_ms(lambda kernel=kernels[name]: kernel(*tensors)))
    for name, samples in rows.items():
        record["variants"][name]["samples_ms"] = samples
        record["variants"][name]["median_ms"] = statistics.median(samples)
        record["variants"][name]["min_ms"] = min(samples)
        record["variants"][name]["max_ms"] = max(samples)
        record["variants"][name]["stdev_ms"] = statistics.pstdev(samples) if len(samples) > 1 else 0.0
    base = record["variants"]["fv"]["median_ms"]
    for name in record["variants"]:
        record["variants"][name]["vs_fv_pct"] = round(100.0 * (record["variants"][name]["median_ms"] / base - 1.0), 3)

    # ---- counters ----------------------------------------------------------
    for name, kernel in kernels.items():
        record["variants"][name]["ai_core"] = profile(kernel, tensors, torch, torch_npu, "PipeUtilization", PIPE_COUNTERS)
        record["variants"][name]["l2"] = profile(kernel, tensors, torch, torch_npu, "L2Cache", L2_COUNTERS)

    # ---- report ------------------------------------------------------------
    ai_fields, l2_fields = FIELDS[args.case]
    prefix = "aiv" if args.case == "vec" else "aic"

    print("\n== 表1 AI Core 性能指标 ==")
    print(f"{'字段':<24}{'含义':<34}{'fv':>14}{'keep':>14}")
    for field, meaning in ai_fields:
        a = record["variants"]["fv"]["ai_core"].get("medians", {}).get(field)
        b = record["variants"]["keep"]["ai_core"].get("medians", {}).get(field)
        print(f"{field:<24}{meaning:<34}{_fmt(a):>14}{_fmt(b):>14}")

    print("\n== 表2 L2 Cache 性能指标 ==")
    print(f"{'字段':<30}{'含义':<44}{'fv':>14}{'keep':>14}")
    for field, meaning in l2_fields:
        a = record["variants"]["fv"]["l2"].get("medians", {}).get(field)
        b = record["variants"]["keep"]["l2"].get("medians", {}).get(field)
        print(f"{field:<30}{meaning:<44}{_fmt(a):>14}{_fmt(b):>14}")

    for name in ("fv", "keep"):
        m = record["variants"][name]["l2"].get("medians", {})
        hit = m.get(f"{prefix}_read_local_l2_hit") or 0
        miss = m.get(f"{prefix}_read_local_l2_miss") or 0
        victim = m.get(f"{prefix}_read_local_l2_victim") or 0
        total = hit + miss + victim
        record["variants"][name]["l2_hit_ratio"] = hit / total if total else None
        print(f"[{name}] L2 Cache 命中率 = {hit:.0f} / ({hit:.0f} + {miss:.0f} + {victim:.0f}) = "
              f"{100.0 * hit / total if total else float('nan'):.4f}%")

    print("\n== 计时（21 轮随机交替）==")
    for name in ("fv", "keep"):
        v = record["variants"][name]
        print(f"[{name}] median={v['median_ms']:.4f} ms  min={v['min_ms']:.4f}  max={v['max_ms']:.4f}  "
              f"stdev={v['stdev_ms']:.4f}  Δ vs fv={v['vs_fv_pct']:+.3f}%")

    (args.out / f"result_{args.case}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return 0


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}" if abs(value) < 1e6 else f"{value:.0f}"


if __name__ == "__main__":
    raise SystemExit(main())
