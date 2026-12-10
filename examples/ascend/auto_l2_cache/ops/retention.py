"""kReusePossible 正向实验：读—读区间压力决定保留哪一段复用。

结构：P1 读一遍 → P2 读一遍 → S 流式读一遍 → P1 再读一遍 → P2 再读一遍。

  P1（--p1-mib，默认 80）被正向证明读—读复用，两次读之间夹着 S（--s-mib，
  默认 60），区间压力 = 80 + 60 = 140 MiB ≥ 容量 → AutoL2Cache 给 mode 1。
  P2（--p2-mib，默认 20）同样被证明复用，但区间压力 = 20 + 60 = 80 MiB < 容量
  → 保持路径默认。
  S 是两次读之间的可证明流式 load，kernel 级压力 = 60 + (80 + 20) = 160 MiB
  ≥ 容量 → mode 4。

所以 pass 的输出是 [P1=1, P2=0, S=4, P1=1, P2=0]：只保留区间压力达到容量的
那一段复用，而不是"有复用就全部保留"。对照组用来检验这个选择是否划算：

  off                 全部路径默认
  on                  pass 的自动结果
  auto_manual         手工写成 (1, 0, 4)，应与 on 逐字节相同
  retain_p1           只保留 P1
  retain_all          P1 与 P2 都保留，不旁路 S
  bypass_only         只旁路 S
  retain_all_bypass   P1 与 P2 都保留，同时旁路 S
  retain_p2_bypass    只保留 pass 放弃的 P2，同时旁路 S

    python examples/ascend/auto_l2_cache/ops/retention.py --out-dir auto_l2_cache_ops_out
    python examples/ascend/auto_l2_cache/ops/retention.py --p1-mib 80 --p2-mib 20 --s-mib 60 --counters
"""

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3]))
sys.path.insert(0, str(HERE.parents[1] / "l2_cache_pass_exp"))

import analyze as A  # noqa: E402
import common as C  # noqa: E402
import registry  # noqa: E402
from bench import BACKEND  # noqa: E402
from pmu_probe import COUNTERS  # noqa: E402
from regression import _number, _rows, cold_matrix, interval_overlap  # noqa: E402

MIB = 1 << 20
FP32 = "float32"
READER_TILE = 4096
BLOCKS = 64
TILE = 2048  # 8 KiB fp32 per block step, so 0.5 MiB is one launch step
DECLARED = ["p1a", "p2a", "s", "p1b", "p2b"]


def _lang():
    import tilelang.ascend.language as T

    return T


def retention_kernel(p1_mib: int, p2_mib: int, s_mib: int, ctrl_p1=None, ctrl_p2=None, ctrl_s=None):
    """P1 and P2 are each read twice, with one streamed read of S in between."""
    elems = lambda mib: mib * MIB // 4  # noqa: E731 - one-liner keeps the sizes readable
    p1, p2, s = elems(p1_mib), elems(p2_mib), elems(s_mib)
    step = BLOCKS * TILE
    if p1 % step or p2 % step or s % step:
        raise ValueError(f"working-set sizes must be multiples of one launch step ({step * 4} bytes)")
    it1, it2, it3 = p1 // step, p2 // step, s // step
    T = _lang()

    @T.prim_func
    def main(P1: T.Tensor((p1,), FP32), P2: T.Tensor((p2,), FP32), S: T.Tensor((s,), FP32)):
        with T.Kernel(BLOCKS) as bx:
            ub = T.alloc_shared((TILE,), FP32)
            for i in T.serial(it1):
                begin = (i * BLOCKS + bx) * TILE
                T.copy(P1[begin : begin + TILE], ub, l2_cache_ctrl=ctrl_p1)
            for j in T.serial(it2):
                begin = (j * BLOCKS + bx) * TILE
                T.copy(P2[begin : begin + TILE], ub, l2_cache_ctrl=ctrl_p2)
            for k in T.serial(it3):
                begin = (k * BLOCKS + bx) * TILE
                T.copy(S[begin : begin + TILE], ub, l2_cache_ctrl=ctrl_s)
            for i2 in T.serial(it1):
                begin = (i2 * BLOCKS + bx) * TILE
                T.copy(P1[begin : begin + TILE], ub, l2_cache_ctrl=ctrl_p1)
            for j2 in T.serial(it2):
                begin = (j2 * BLOCKS + bx) * TILE
                T.copy(P2[begin : begin + TILE], ub, l2_cache_ctrl=ctrl_p2)

    return main


def _analysis(build, capacity: int | None = None) -> dict:
    """Sites, verdicts and verbose reasons of the kernel under the current pass."""
    on_config = {C.ENABLE: True}
    if capacity:
        on_config[C.L2_SIZE] = int(capacity)
    traces = {
        "off": C.lower_with_trace(build(), {}),
        "on": C.lower_with_trace(build(), on_config),
    }
    verbose = C.lower_with_trace(build(), {**on_config, C.VERBOSE: True})
    off_snapshot, _ = C.same_point_module(traces["off"], traces["on"])
    off_sites, _ = A.analyze_module(off_snapshot)
    on_sites, unmodeled = A.analyze_module(traces["on"]["snapshots"].get(C.PASS_NAME))
    loud_sites, _ = A.analyze_module(verbose["snapshots"].get(C.PASS_NAME))
    sites = []
    for index, (off_site, on_site, loud_site) in enumerate(zip(off_sites, on_sites, loud_sites)):
        parsed = A._parse_reason(loud_site["reason"])
        sites.append(
            {
                "order": index,
                "site": DECLARED[index] if index < len(DECLARED) else f"site{index}",
                "buffer": on_site["buffer"],
                "direction": on_site["direction"],
                "route": on_site["route"],
                "region": on_site["region"],
                "gm_shape": on_site["gm_shape"],
                "gm_strides": on_site["gm_strides"],
                "user_hint": off_site["ctrl"],
                "auto_value": None if off_site["ctrl"] is not None else on_site["ctrl"],
                "final_value": on_site["ctrl"],
                "class": parsed.get("cls"),
                "total_bytes": parsed.get("total"),
                "kernel_streaming_bytes": parsed.get("stream"),
                "reused_working_set_bytes": parsed.get("reuse"),
                "chosen_mode": parsed.get("mode"),
                "reason": loud_site["reason"],
            }
        )
    return {
        "sites": sites,
        "unmodeled_gm_access": unmodeled,
        "decisions": {site["site"]: site["final_value"] for site in sites},
        "variants": {
            variant: {
                "lowered_operands": C.operands_by_op(C.dma_operands(trace["artifact"].device_mod)),
                "source_operands": C.source_by_op(trace["artifact"].kernel_source),
            }
            for variant, trace in traces.items()
        },
    }


def _groups(capacity: int | None = None) -> dict:
    """PassContext config and (P1, P2, S) hints of every measured group."""
    on_config = {C.ENABLE: True}
    if capacity:
        on_config[C.L2_SIZE] = int(capacity)
    return {
        "off": ({}, (None, None, None)),
        "on": (on_config, (None, None, None)),
        "auto_manual": ({}, (1, 0, 4)),
        "retain_p1": ({}, (1, 0, 0)),
        "retain_all": ({}, (1, 1, 0)),
        "bypass_only": ({}, (0, 0, 4)),
        "retain_all_bypass": ({}, (1, 1, 4)),
        "retain_p2_bypass": ({}, (0, 1, 4)),
    }


def _counter(name, group, build, call, preload_tensors, out_dir: Path, args, torch, torch_npu, tilelang) -> dict:
    """Per-kernel L2 counters of one group, cold and warm."""
    import shutil

    config, ctrl = _groups()[group]
    kernel = tilelang.compile(build(*ctrl), out_idx=None, target="ascend", pass_configs=config)
    readers = [
        tilelang.compile(registry.ops.preload_reader(tensor.numel(), READER_TILE), out_idx=None, target="ascend")
        for tensor in preload_tensors
    ]
    scratch = torch.ones((256 << 20) // 4, dtype=torch.int32, device="npu")
    for _ in range(3):
        kernel(*call)
    torch.npu.synchronize()

    result = {"case": name, "group": group, "ctrl": ctrl}
    for mode in ("cold", "warm"):
        trace_dir = out_dir / "retention" / name / f"{group}_{mode}"
        shutil.rmtree(trace_dir, ignore_errors=True)
        trace_dir.mkdir(parents=True, exist_ok=True)

        def step():
            if mode == "cold":
                scratch.sum()
            else:
                for reader, tensor in zip(readers, preload_tensors):
                    reader(tensor)
            kernel(*call)
            torch.npu.synchronize()

        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=args.steps, repeat=1, skip_first=0),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(trace_dir)),
            experimental_config=torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                aic_metrics=torch_npu.profiler.AiCMetrics.L2Cache,
                l2_cache=True,
                data_simplification=False,
            ),
        ) as prof:
            for _ in range(args.steps):
                step()
                prof.step()

        launches = []
        for path in sorted(trace_dir.rglob("*.csv")):
            if path.name.startswith("kernel_details") or path.name.startswith("op_summary"):
                for row in _rows(path):
                    if str(row.get("Name") or row.get("Op Name") or "") == "main_kernel":
                        launches.append({key: _number(row.get(key)) for key in COUNTERS})
        if not launches:
            result[mode] = {"error": "no main_kernel rows"}
            continue
        medians = {key: statistics.median([row[key] for row in launches if row.get(key) is not None]) for key in COUNTERS}
        result[mode] = {
            "launches": launches,
            "medians": medians,
            "hbm_read_bytes": medians["aiv_read_local_l2_miss"] * 256,
            "l2_alloc_bytes": medians["aiv_read_local_l2_victim"] * 128,
            "l2_hit_bytes": medians["aiv_read_local_l2_hit"] * 128,
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("auto_l2_cache_ops_out"))
    parser.add_argument("--p1-mib", type=int, default=80)
    parser.add_argument("--p2-mib", type=int, default=20)
    parser.add_argument("--s-mib", type=int, default=60)
    parser.add_argument("--samples", type=int, default=11)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--flush-mb", type=int, default=256)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--capacity-mib", type=int, default=0, help="override tl.l2_cache_size_bytes for the on group; 0 keeps the profile")
    parser.add_argument("--counters", action="store_true", default=False)
    parser.add_argument("--counter-groups", default="off,on,auto_manual,retain_all_bypass,bypass_only,retain_p1")
    args = parser.parse_args()

    C.use_repo_tilelang()
    import torch
    import torch_npu  # noqa: F401

    if not torch.npu.is_available():
        raise SystemExit("no NPU visible")
    tilelang = C.tilelang()
    tilelang.disable_cache()

    name = f"retention_p1{args.p1_mib}_p2{args.p2_mib}_s{args.s_mib}"
    build = lambda *ctrl: retention_kernel(args.p1_mib, args.p2_mib, args.s_mib, *ctrl)  # noqa: E731
    capacity = args.capacity_mib * MIB if args.capacity_mib else None
    analysis = _analysis(build, capacity)
    groups = _groups(capacity)

    p1 = torch.randn(args.p1_mib * MIB // 4, device="npu")
    p2 = torch.randn(args.p2_mib * MIB // 4, device="npu")
    s = torch.randn(args.s_mib * MIB // 4, device="npu")
    call = (p1, p2, s)

    kernels, seconds, fingerprints, errors = {}, {}, {}, {}
    for group, (config, ctrl) in groups.items():
        try:
            start = time.perf_counter()
            kernels[group] = tilelang.compile(build(*ctrl), out_idx=None, target="ascend", pass_configs=config)
            seconds[group] = round(time.perf_counter() - start, 3)
            source = kernels[group].get_kernel_source()
            binary = C.device_binary(source)
            fingerprints[group] = {
                "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "elf_sha256": binary["sha256"],
                "elf_bytes": binary["bytes"],
                "operands": C.source_modes(source),
            }
        except Exception as err:  # noqa: BLE001
            errors[group] = C.describe_exception(err, 900)

    record = {
        "experiment": "retention",
        "case": name,
        "capacity_override_bytes": capacity,
        "p1_mib": args.p1_mib,
        "p2_mib": args.p2_mib,
        "s_mib": args.s_mib,
        "logical_bytes": (args.p1_mib * 2 + args.p2_mib * 2 + args.s_mib) * MIB,
        "analysis": analysis,
        "groups": {group: {"config": config, "ctrl": ctrl} for group, (config, ctrl) in groups.items()},
        "compile_seconds": seconds,
        "fingerprints": fingerprints,
        "errors": errors,
        "timing": {
            "backend": BACKEND,
            "samples": args.samples,
            "warmup": args.warmup,
            "repeat": args.repeat,
            "flush_mb": args.flush_mb,
        },
    }
    record["cold"] = cold_matrix(kernels, {group: call for group in kernels}, args, torch)
    base = record["cold"].get("off")
    if base:
        record["cold_vs_off_pct"] = {
            group: (stats["median_ms"] - base["median_ms"]) / base["median_ms"] * 100
            for group, stats in record["cold"].items()
        }
        record["cold_interval_overlap_with_off"] = {
            group: interval_overlap(stats, base) for group, stats in record["cold"].items() if group != "off"
        }
    record["auto_equals_manual"] = {
        "on_vs_auto_manual": record["fingerprints"].get("on", {}).get("elf_sha256")
        == record["fingerprints"].get("auto_manual", {}).get("elf_sha256"),
    }
    if args.counters:
        counter_groups = [item.strip() for item in args.counter_groups.split(",") if item.strip()]
        record["counters"] = [
            _counter(name, group, build, call, [p1, p2, s], args.out_dir, args, torch, torch_npu, tilelang)
            for group in counter_groups
            if group in groups
        ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "retention" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())