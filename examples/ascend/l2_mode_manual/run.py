"""Manual l2_cache_mode A/B on a streaming add and on a Cube GEMM.

Every ``l2_cache_ctrl`` of both operators is written by hand, so the AutoL2Cache
pass is not involved at all (``tl.enable_auto_l2_cache`` stays unset). Each
variant names a load mode and a store mode:

    python examples/ascend/l2_mode_manual/run.py --case vec  --rounds 21
    python examples/ascend/l2_mode_manual/run.py --case cube --rounds 21

``vec``  Z = X + Y on two [8192, 8192] half matrices, 64 AIV cores, Ping-Pong
         double buffering. The store is UB->GM, whose path default is
         NOTALLOC_CLEAN (4), so it never allocates in L2.
``cube`` C = X @ W^T on [8192, 8192] bf16 matrices, 64 blocks. The store is
         L0C->GM, whose path default is NORMAL_FIRST_VICTIM (0) and therefore
         does allocate in L2 -- the thrash-prone baseline.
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
OUT = Path("l2_mode_manual_out")
PROFILE_TAG = "vec"

M = 8192
N = 8192
BLOCKS = 64
TILE_ROWS = 1
NUM_STAGES = 2
CUBE_M = 8192
CUBE_N = 8192
CUBE_K = 8192

LOAD_ENUM = {0: "asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM", 4: "asc_load_l2_cache_mode::NOTALLOC_KEEP"}
STORE_ENUM = {0: "asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM", 4: "asc_store_l2_cache_mode::NOTALLOC_CLEAN"}

# case -> name -> (label, load mode, store mode). The first entry is the baseline.
VARIANTS = {
    "vec": {
        "fv": ("load NORMAL_FIRST_VICTIM / store NOTALLOC_CLEAN", 0, 4),
        "keep": ("load NOTALLOC_KEEP / store NOTALLOC_CLEAN", 4, 4),
    },
    "cube": {
        "fv": ("load NORMAL_FIRST_VICTIM / store NORMAL_FIRST_VICTIM", 0, 0),
        "keep": ("load NOTALLOC_KEEP / store NORMAL_FIRST_VICTIM", 4, 0),
        "best": ("load NORMAL_FIRST_VICTIM / store NOTALLOC_CLEAN", 0, 4),
    },
}

AI_CORE_FIELDS = (
    ("Task Duration(us)", "task total time (authoritative)"),
    ("aiv_total_cycles", "total cycles (AIV)"),
    ("aiv_mte2_time(us)", "MTE2 GM->core time"),
    ("aiv_mte2_ratio", "MTE2 cycle ratio"),
    ("aiv_mte3_time(us)", "MTE3 UB->GM time"),
    ("aiv_mte3_ratio", "MTE3 cycle ratio"),
    ("aiv_vec_time(us)", "vec compute time"),
    ("aiv_vec_ratio", "vec cycle ratio"),
)
L2_FIELDS = (
    ("Task Duration(us)", "task total time"),
    ("aiv_total_cycles", "total cycles (AIV)"),
    ("aiv_write_local_l2_hit", "write cache hit"),
    ("aiv_write_local_l2_miss", "write miss, reallocate"),
    ("aiv_read_local_l2_hit", "read cache hit"),
    ("aiv_read_local_l2_miss", "read cache miss"),
    ("aiv_read_local_l2_victim", "read miss that evicts"),
)
AI_CORE_FIELDS_CUBE = (
    ("Task Duration(us)", "task total time (authoritative)"),
    ("aic_total_cycles", "total cycles (Cube)"),
    ("aic_mte1_time(us)", "MTE1 L1->L0 time"),
    ("aic_mte1_ratio", "MTE1 cycle ratio"),
    ("aic_mte2_time(us)", "MTE2 GM->L1 time"),
    ("aic_mte2_ratio", "MTE2 cycle ratio"),
    ("aic_mte3_time(us)", "MTE3 time (0 on Cube: write-back is fixpipe)"),
    ("aic_mte3_ratio", "MTE3 cycle ratio"),
    ("aic_fixpipe_time(us)", "fixpipe L0C->GM write-back time"),
    ("aic_fixpipe_ratio", "fixpipe cycle ratio"),
    ("aic_mac_time(us)", "mac (matmul) time"),
    ("aic_mac_ratio", "mac cycle ratio"),
)
L2_FIELDS_CUBE = (
    ("Task Duration(us)", "task total time"),
    ("aic_total_cycles", "total cycles (Cube)"),
    ("aic_write_local_l2_hit", "write cache hit"),
    ("aic_write_local_l2_miss", "write miss, reallocate"),
    ("aic_read_local_l2_hit", "read cache hit"),
    ("aic_read_local_l2_miss", "read cache miss"),
    ("aic_read_local_l2_victim", "read miss that evicts"),
)
FIELDS = {"vec": (AI_CORE_FIELDS, L2_FIELDS), "cube": (AI_CORE_FIELDS_CUBE, L2_FIELDS_CUBE)}
PIPE_COUNTERS = tuple(name for name, _ in AI_CORE_FIELDS) + tuple(name for name, _ in AI_CORE_FIELDS_CUBE)
L2_COUNTERS = tuple(name for name, _ in L2_FIELDS) + tuple(name for name, _ in L2_FIELDS_CUBE)


def build(load_mode: int, store_mode: int = 4):
    """Z = X + Y on the vector path, every l2_cache_ctrl written by hand."""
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
                T.copy(z_ub, Z[row : row + TILE_ROWS, :], l2_cache_ctrl=store_mode)

    return main


def build_cube(load_mode: int, store_mode: int = 0):
    """C = X @ W^T on the Cube path, every l2_cache_ctrl written by hand."""
    tile_m, tile_n, tile_k = 128, 128, 64
    m_tiles, n_tiles, k_tiles = CUBE_M // tile_m, CUBE_N // tile_n, CUBE_K // tile_k
    tiles_per_block = (m_tiles * n_tiles) // BLOCKS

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


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}" if abs(value) < 1e6 else f"{value:.0f}"


def main() -> int:
    global PROFILE_TAG

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--case", choices=("vec", "cube"), default="vec")
    args = parser.parse_args()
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
        make = lambda load, store: build(load, store)  # noqa: E731
        shape = [M, N]
    else:
        tensors = (
            torch.randn(CUBE_M, CUBE_K, device="npu").to(torch.bfloat16),
            torch.randn(CUBE_N, CUBE_K, device="npu").to(torch.bfloat16),
            torch.zeros(CUBE_M, CUBE_N, device="npu", dtype=torch.float32),
        )
        expected = tensors[0].float() @ tensors[1].float().T
        make = lambda load, store: build_cube(load, store)  # noqa: E731
        shape = [CUBE_M, CUBE_N, CUBE_K]

    record = {"case": args.case, "shape": shape, "blocks": BLOCKS, "rounds": args.rounds, "variants": {}}
    kernels = {}
    variants = VARIANTS[args.case]
    for name, (label, load_mode, store_mode) in variants.items():
        kernel = tilelang.compile(make(load_mode, store_mode), out_idx=None, target="ascend")
        source = kernel.get_kernel_source()
        (args.out / f"kernel_{args.case}_{name}.asc").write_text(source, encoding="utf-8")
        kernel(*tensors)
        torch.npu.synchronize()
        diff = float((tensors[2].float() - expected).abs().max().item())
        record["variants"][name] = {
            "label": label,
            "load_mode": load_mode,
            "store_mode": store_mode,
            "load_enumerator": LOAD_ENUM[load_mode],
            "store_enumerator": STORE_ENUM[store_mode],
            "operands": operands(source),
            "source": str(args.out / f"kernel_{args.case}_{name}.asc"),
            "max_abs_diff": diff,
        }
        kernels[name] = kernel
        print(f"[{name}] {label}")
        print(f"    load  {LOAD_ENUM[load_mode]}")
        print(f"    store {STORE_ENUM[store_mode]}")
        print(f"    DMA mode operands: {record['variants'][name]['operands']}")
        print(f"    max |out - reference| = {diff:.3e}")

    # ---- timing: random alternation ----------------------------------------
    rows = {name: [] for name in kernels}
    order = list(kernels)
    for _ in range(args.rounds):
        random.shuffle(order)
        for name in order:
            rows[name].append(time_ms(lambda kernel=kernels[name]: kernel(*tensors)))
    base_name = next(iter(variants))
    base = None
    for name, samples in rows.items():
        record["variants"][name]["samples_ms"] = samples
        record["variants"][name]["median_ms"] = statistics.median(samples)
        record["variants"][name]["min_ms"] = min(samples)
        record["variants"][name]["max_ms"] = max(samples)
        record["variants"][name]["stdev_ms"] = statistics.pstdev(samples) if len(samples) > 1 else 0.0
    base = record["variants"][base_name]["median_ms"]
    for name in record["variants"]:
        record["variants"][name]["vs_base_pct"] = round(100.0 * (record["variants"][name]["median_ms"] / base - 1.0), 3)

    # ---- counters ----------------------------------------------------------
    for name, kernel in kernels.items():
        record["variants"][name]["ai_core"] = profile(kernel, tensors, torch, torch_npu, "PipeUtilization", PIPE_COUNTERS)
        record["variants"][name]["l2"] = profile(kernel, tensors, torch, torch_npu, "L2Cache", L2_COUNTERS)

    # ---- report ------------------------------------------------------------
    names = list(variants)
    ai_fields, l2_fields = FIELDS[args.case]
    prefix = "aiv" if args.case == "vec" else "aic"
    head = "".join(f"{n:>16}" for n in names)

    print("\n== Table 1: AI Core metrics ==")
    print(f"{'field':<24}{'meaning':<46}{head}")
    for field, meaning in ai_fields:
        cells = "".join(f"{_fmt(record['variants'][n]['ai_core'].get('medians', {}).get(field)):>16}" for n in names)
        print(f"{field:<24}{meaning:<46}{cells}")

    print("\n== Table 2: L2 Cache metrics ==")
    print(f"{'field':<30}{'meaning':<40}{head}")
    for field, meaning in l2_fields:
        cells = "".join(f"{_fmt(record['variants'][n]['l2'].get('medians', {}).get(field)):>16}" for n in names)
        print(f"{field:<30}{meaning:<40}{cells}")

    for name in names:
        m = record["variants"][name]["l2"].get("medians", {})
        hit = m.get(f"{prefix}_read_local_l2_hit") or 0
        miss = m.get(f"{prefix}_read_local_l2_miss") or 0
        victim = m.get(f"{prefix}_read_local_l2_victim") or 0
        total = hit + miss + victim
        record["variants"][name]["l2_hit_ratio"] = hit / total if total else None
        print(f"[{name}] L2 hit rate = {hit:.0f} / ({hit:.0f} + {miss:.0f} + {victim:.0f}) = "
              f"{100.0 * hit / total if total else float('nan'):.4f}%")

    print(f"\n== timing ({args.rounds} rounds, random alternation) ==")
    for name in names:
        v = record["variants"][name]
        print(f"[{name}] median={v['median_ms']:.4f} ms  min={v['min_ms']:.4f}  max={v['max_ms']:.4f}  "
              f"stdev={v['stdev_ms']:.4f}  vs {base_name}={v['vs_base_pct']:+.3f}%")

    (args.out / f"result_{args.case}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
