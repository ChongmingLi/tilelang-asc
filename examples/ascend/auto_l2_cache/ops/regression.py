"""Regression analysis experiments for the AutoL2Cache pass.

Four experiments, all reusing the kernels and the timing helpers of this
directory:

``site-matrix``   every subset of the load sites pinned to NOTALLOC_KEEP(4),
                  everything else at the path default, plus off / on.  Cold
                  timing, interleaved, ``--samples`` rounds.
``working-set``   the same group set over a sweep of working-set sizes.
``multisite``     ``site-matrix`` for a kernel with three load sites.
``warm-verify``   counter-based warm / cold measurement.  Instead of
                  ``time(preload + kernel) - time(preload)`` this profiles the
                  pair and reads the measured kernel's own ``aiv_time`` and L2
                  counters, so no subtraction is involved and the cache state is
                  observable instead of assumed.

    python examples/ascend/auto_l2_cache/ops/regression.py site-matrix --case softmax_maskrow_8192x4096
    python examples/ascend/auto_l2_cache/ops/regression.py working-set --sizes 16,32,64,96,128,160,256
    python examples/ascend/auto_l2_cache/ops/regression.py multisite --case add_rmsnorm_4096x4096
    python examples/ascend/auto_l2_cache/ops/regression.py warm-verify --case softmax_maskrow_8192x4096
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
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
from bench import BACKEND, cold_ms, select_backend  # noqa: E402
from pmu_probe import COUNTERS  # noqa: E402

MIB = 1 << 20
READER_TILE = 4096


# ---------------------------------------------------------------------------
# Groups
# ---------------------------------------------------------------------------


def site_subsets(analysis: dict) -> dict:
    """One group per subset of the load sites pinned to mode 4."""
    sites = analysis["sites"]
    loads = [site["site"] for site in sites if site["direction"] == "load"]
    stores = [site["site"] for site in sites if site["direction"] == "store"]
    defaults = analysis["path_defaults"]
    groups = {}
    for bits in itertools.product((0, 1), repeat=len(loads)):
        ctrl = {site: (4 if bit else defaults[site]) for site, bit in zip(loads, bits)}
        for site in stores:
            ctrl[site] = defaults[site]
        chosen = [site for site, bit in zip(loads, bits) if bit]
        label = "bypass_" + ("_".join(chosen) if chosen else "none")
        groups[label] = ctrl
    return groups


def all_groups(analysis: dict) -> dict:
    """off / on plus one group per load-site subset."""
    groups = {"off": ({}, None), "on": ({C.ENABLE: True}, None)}
    for label, ctrl in site_subsets(analysis).items():
        groups[label] = ({}, ctrl)
    return groups


def compile_groups(name: str, groups: dict, tilelang) -> tuple[dict, dict, dict, dict]:
    kernels, seconds, fingerprints, errors = {}, {}, {}, {}
    for group, (config, ctrl) in groups.items():
        try:
            start = time.perf_counter()
            kernels[group] = tilelang.compile(registry.build(name, ctrl), out_idx=None, target="ascend", pass_configs=config)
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
    return kernels, seconds, fingerprints, errors


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


def cold_matrix(kernels: dict, calls: dict, args, torch) -> dict:
    """Interleaved cold timing of every group."""
    order = list(calls)
    samples = {group: [] for group in order}
    for _ in range(args.samples):
        random.shuffle(order)
        for group in order:
            try:
                samples[group].append(cold_ms(lambda kernel=kernels[group], call=calls[group]: kernel(*call), args.flush_mb, args.warmup, args.repeat))
            except Exception as err:  # noqa: BLE001
                samples[group].append(float("nan"))
                print(f"   cold {group} failed: {C.describe_exception(err, 200)}", flush=True)
    stats = {}
    for group, values in samples.items():
        valid = [value for value in values if math.isfinite(value) and value > 0]
        if not valid:
            continue
        stats[group] = {
            "samples_ms": values,
            "median_ms": statistics.median(valid),
            "min_ms": min(valid),
            "max_ms": max(valid),
            "spread_pct": (max(valid) - min(valid)) / statistics.median(valid) * 100,
        }
    return stats


def interval_overlap(a: dict, b: dict) -> bool:
    return a["max_ms"] >= b["min_ms"] and b["max_ms"] >= a["min_ms"]


# ---------------------------------------------------------------------------
# Counter-based warm / cold measurement
# ---------------------------------------------------------------------------


def _rows(path: Path):
    import csv

    with path.open(encoding="utf-8", errors="replace") as handle:
        return list(csv.DictReader(handle))


def _number(value):
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def warm_verify(name: str, group: str, groups: dict, out_dir: Path, args, torch, torch_npu, tilelang) -> dict:
    """Profile ``preload + kernel`` and ``flush + kernel`` and read the kernel's own counters."""
    config, ctrl = groups[group]
    kernel = tilelang.compile(registry.build(name, ctrl), out_idx=None, target="ascend", pass_configs=config)
    inputs = registry.make_inputs(name, torch)
    outputs = registry.make_outputs(name, torch)
    call = registry.assemble(name, inputs, outputs)
    preload_tensors = [tensor.reshape(-1) if tensor.dim() > 1 else tensor for tensor in registry.preload_tensors(name, inputs)]
    readers = [tilelang.compile(registry.ops.preload_reader(tensor.numel(), READER_TILE), out_idx=None, target="ascend") for tensor in preload_tensors]
    scratch = torch.ones((256 << 20) // 4, dtype=torch.int32, device="npu")
    for _ in range(3):
        kernel(*call)
    torch.npu.synchronize()

    result = {"case": name, "group": group, "ctrl": ctrl, "operands": C.source_modes(kernel.get_kernel_source())}
    for mode in ("cold", "warm"):
        trace_dir = out_dir / "regression" / name / f"{group}_{mode}"
        import shutil

        shutil.rmtree(trace_dir, ignore_errors=True)  # never read a previous run into this one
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
        read_total = medians["aiv_read_local_l2_hit"] + medians["aiv_read_local_l2_miss"] + medians["aiv_read_local_l2_victim"]
        result[mode] = {
            "launches": launches,
            "medians": medians,
            "hbm_read_bytes": medians["aiv_read_local_l2_miss"] * 256,
            "l2_alloc_bytes": medians["aiv_read_local_l2_victim"] * 128,
            "l2_hit_bytes": medians["aiv_read_local_l2_hit"] * 128,
            "read_accesses": read_total,
        }
    return result


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def run_site_matrix(args, torch, torch_npu, tilelang) -> dict:
    name = args.case
    analysis = json.loads((args.out_dir / "analysis" / f"{name}.json").read_text(encoding="utf-8"))
    groups = all_groups(analysis)
    inputs = registry.make_inputs(name, torch)
    outputs = registry.make_outputs(name, torch)
    call = registry.assemble(name, inputs, outputs)
    kernels, seconds, fingerprints, errors = compile_groups(name, groups, tilelang)
    calls = {group: call for group in kernels}
    record = {
        "experiment": "site-matrix",
        "case": name,
        "kwargs": registry.CASES[name]["kwargs"],
        "analysis": {
            "site_count": analysis["site_count"],
            "decisions": analysis["decisions"],
            "kernel_summary": analysis["kernel_summary"],
            "sites": [
                {
                    "site": site["site"],
                    "buffer": site["buffer"],
                    "direction": site["direction"],
                    "route": site["route"],
                    "region": site["region"],
                    "gm_shape": site["gm_shape"],
                    "gm_strides": site["gm_strides"],
                    "block_domain": site["block_domain"],
                    "loops": [(item["var"], item["min"], item["extent"]) for item in site["loops"]],
                    "class": site["class"],
                    "total_bytes": site["total_bytes_lower_bound"],
                    "auto_value": site["auto_value"],
                }
                for site in analysis["sites"]
            ],
            "unmodeled_gm_access": analysis["unmodeled_gm_access"],
        },
        "groups": {group: {"config": config, "ctrl": ctrl} for group, (config, ctrl) in groups.items()},
        "compile_seconds": seconds,
        "fingerprints": fingerprints,
        "errors": errors,
        "timing": {"backend": BACKEND, "samples": args.samples, "warmup": args.warmup, "repeat": args.repeat, "flush_mb": args.flush_mb},
    }
    record["cold"] = cold_matrix(kernels, calls, args, torch)
    base = record["cold"].get("bypass_none")
    if base:
        record["cold_vs_default_pct"] = {
            group: (stats["median_ms"] - base["median_ms"]) / base["median_ms"] * 100 for group, stats in record["cold"].items()
        }
        record["cold_interval_overlap_with_default"] = {
            group: interval_overlap(stats, base) for group, stats in record["cold"].items() if group != "bypass_none"
        }
    return record


def run_working_set(args, torch, torch_npu, tilelang) -> dict:
    records = []
    for size in args.sizes:
        name = f"softmax_maskrow_ws{size}"
        if name not in registry.CASES:
            print(f"   skip unknown case {name}", flush=True)
            continue
        analysis_path = args.out_dir / "analysis" / f"{name}.json"
        if not analysis_path.exists():
            analysed = A.analyze_case(name, args.out_dir)
            analysis_path.parent.mkdir(parents=True, exist_ok=True)
            analysis_path.write_text(json.dumps(analysed, indent=2, ensure_ascii=False), encoding="utf-8")
        analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
        groups = all_groups(analysis)
        inputs = registry.make_inputs(name, torch)
        outputs = registry.make_outputs(name, torch)
        call = registry.assemble(name, inputs, outputs)
        kernels, seconds, fingerprints, errors = compile_groups(name, groups, tilelang)
        record = {
            "experiment": "working-set",
            "case": name,
            "working_set_mib": size,
            "kwargs": registry.CASES[name]["kwargs"],
            "logical_bytes": registry.CASES[name]["bytes"],
            "analysis": {
                "decisions": analysis["decisions"],
                "kernel_summary": analysis["kernel_summary"],
                "per_site_total_bytes": {site["site"]: site["total_bytes_lower_bound"] for site in analysis["sites"]},
            },
            "compile_seconds": seconds,
            "fingerprints": fingerprints,
            "errors": errors,
        }
        record["cold"] = cold_matrix(kernels, {group: call for group in kernels}, args, torch)
        base = record["cold"].get("bypass_none")
        if base:
            record["cold_vs_default_pct"] = {
                group: (stats["median_ms"] - base["median_ms"]) / base["median_ms"] * 100 for group, stats in record["cold"].items()
            }
        records.append(record)
        print(f"   ws{size}: decisions={analysis['decisions']} streaming={analysis['kernel_summary']['streaming_bytes'] / MIB:.0f} MiB", flush=True)
    return {"experiment": "working-set", "records": records}


def run_multisite(args, torch, torch_npu, tilelang) -> dict:
    record = run_site_matrix(args, torch, torch_npu, tilelang)
    record["experiment"] = "multisite"
    return record


def run_warm_verify(args, torch, torch_npu, tilelang) -> dict:
    name = args.case
    analysis = json.loads((args.out_dir / "analysis" / f"{name}.json").read_text(encoding="utf-8"))
    groups = all_groups(analysis)
    records = []
    for group in [g.strip() for g in args.groups.split(",") if g.strip()]:
        if group not in groups:
            print(f"   skip unknown group {group}", flush=True)
            continue
        print(f"== warm-verify {name} / {group}", flush=True)
        record = warm_verify(name, group, groups, args.out_dir, args, torch, torch_npu, tilelang)
        records.append(record)
        for mode in ("cold", "warm"):
            payload = record.get(mode, {})
            if "error" in payload:
                print(f"   {mode}: {payload['error']}", flush=True)
                continue
            medians = payload["medians"]
            print(
                "   {mode}: aiv_time={time:.2f}us hit={hit:.0f} miss={miss:.0f} victim={victim:.0f} "
                "hbm_read={hbm:.1f}MiB l2_alloc={alloc:.1f}MiB".format(
                    mode=mode,
                    time=medians["aiv_time(us)"] or 0.0,
                    hit=medians["aiv_read_local_l2_hit"],
                    miss=medians["aiv_read_local_l2_miss"],
                    victim=medians["aiv_read_local_l2_victim"],
                    hbm=payload["hbm_read_bytes"] / MIB,
                    alloc=payload["l2_alloc_bytes"] / MIB,
                ),
                flush=True,
            )
    return {"experiment": "warm-verify", "case": name, "records": records}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=("site-matrix", "working-set", "multisite", "warm-verify", "mixed"))
    parser.add_argument("--out-dir", type=Path, default=Path("auto_l2_cache_ops_out"))
    parser.add_argument("--case", default="softmax_maskrow_8192x4096")
    parser.add_argument("--groups", default="off,on,bypass_none,bypass_x,bypass_mask,bypass_x_mask")
    parser.add_argument("--sizes", type=lambda text: [int(item) for item in text.split(",") if item.strip()], default=[16, 32, 64, 96, 128, 160, 256])
    parser.add_argument("--samples", type=int, default=11)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--flush-mb", type=int, default=256)
    parser.add_argument("--steps", type=int, default=5, help="profiled launches per cache state in warm-verify")
    parser.add_argument("--reuse-mib", type=int, default=112)
    parser.add_argument("--stream-mib", type=int, default=16)
    parser.add_argument("--counters", action="store_true", default=False)
    parser.add_argument("--counter-groups", default="off,on,reuse1_stream4,reuse0_stream4,reuse1_stream0")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    C.use_repo_tilelang()
    import torch
    import torch_npu  # noqa: F401

    if not torch.npu.is_available():
        raise SystemExit("no NPU visible")
    tilelang = C.tilelang()
    tilelang.disable_cache()
    random.seed(args.seed)
    select_backend(torch, args.flush_mb)

    runners = {
        "site-matrix": run_site_matrix,
        "working-set": run_working_set,
        "multisite": run_multisite,
        "warm-verify": run_warm_verify,
        "mixed": run_mixed,
    }
    record = runners[args.experiment](args, torch, torch_npu, tilelang)
    suffix = "sweep" if args.experiment == "working-set" else (f"{args.reuse_mib}_{args.stream_mib}" if args.experiment == "mixed" else args.case)
    path = args.out_dir / "regression" / f"{args.experiment}_{suffix}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    print(f"wrote {path}")
    return 0



# ---------------------------------------------------------------------------
# Mixed: a stream polluting a reused working set
# ---------------------------------------------------------------------------


def _mixed_builder(reuse_mib: int, stream_mib: int):
    from cases import mixed_reuse_stream

    def build(ctrl_reuse=None, ctrl_stream=None):
        return mixed_reuse_stream(reuse_mib, stream_mib, ctrl_reuse=ctrl_reuse, ctrl_stream=ctrl_stream)

    return build


def _mixed_analysis(build, out_dir: Path, name: str) -> dict:
    """Sites, verdicts and reasons of the Mixed kernel under the current pass."""
    traces = {
        "off": C.lower_with_trace(build(), {}),
        "on": C.lower_with_trace(build(), {C.ENABLE: True}),
    }
    verbose = C.lower_with_trace(build(), {C.ENABLE: True, C.VERBOSE: True})
    off_snapshot, _ = C.same_point_module(traces["off"], traces["on"])
    off_sites, _ = A.analyze_module(off_snapshot)
    on_sites, unmodeled = A.analyze_module(traces["on"]["snapshots"].get(C.PASS_NAME))
    loud_sites, _ = A.analyze_module(verbose["snapshots"].get(C.PASS_NAME))
    declared = ["a1", "b", "a2"]
    sites = []
    for index, (off_site, on_site, loud_site) in enumerate(zip(off_sites, on_sites, loud_sites)):
        parsed = A._parse_reason(loud_site["reason"])
        sites.append(
            {
                "order": index,
                "site": declared[index] if index < len(declared) else f"site{index}",
                "buffer": on_site["buffer"],
                "direction": on_site["direction"],
                "route": on_site["route"],
                "region": on_site["region"],
                "gm_shape": on_site["gm_shape"],
                "gm_strides": on_site["gm_strides"],
                "block_domain": _block_domain(on_site["context"]),
                "loops": [(item["var"], item["min"], item["extent"]) for item in on_site["context"] if item["kind"] == "for"],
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


def _mixed_groups(analysis: dict) -> dict:
    groups = {
        "off": ({}, (None, None)),
        "on": ({C.ENABLE: True}, (None, None)),
    }
    for reuse in (0, 1, 4):
        for stream in (0, 1, 4):
            groups[f"reuse{reuse}_stream{stream}"] = ({}, (reuse, stream))
    return groups


def _mixed_counter(name, group, build, call, preload_tensors, out_dir, args, torch, torch_npu, tilelang) -> dict:
    import shutil

    config, ctrl = _mixed_groups({})[group]
    kernel = tilelang.compile(build(*ctrl), out_idx=None, target="ascend", pass_configs=config)
    readers = [tilelang.compile(registry.ops.preload_reader(tensor.numel(), READER_TILE), out_idx=None, target="ascend") for tensor in preload_tensors]
    scratch = torch.ones((256 << 20) // 4, dtype=torch.int32, device="npu")
    for _ in range(3):
        kernel(*call)
    torch.npu.synchronize()

    result = {"case": name, "group": group, "ctrl": ctrl}
    for mode in ("cold", "warm"):
        trace_dir = out_dir / "regression" / name / f"{group}_{mode}"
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


def run_mixed(args, torch, torch_npu, tilelang) -> dict:
    reuse_mib, stream_mib = args.reuse_mib, args.stream_mib
    name = f"mixed_{reuse_mib}_{stream_mib}"
    build = _mixed_builder(reuse_mib, stream_mib)
    analysis = _mixed_analysis(build, args.out_dir, name)
    groups = _mixed_groups(analysis)
    a = torch.randn(reuse_mib * MIB // 4, device="npu")
    b = torch.randn(stream_mib * MIB // 4, device="npu")
    call = (a, b)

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
        "experiment": "mixed",
        "case": name,
        "reuse_mib": reuse_mib,
        "stream_mib": stream_mib,
        "logical_bytes": (reuse_mib * 2 + stream_mib) * MIB,
        "analysis": analysis,
        "groups": {group: {"config": config, "ctrl": ctrl} for group, (config, ctrl) in groups.items()},
        "compile_seconds": seconds,
        "fingerprints": fingerprints,
        "errors": errors,
        "timing": {"backend": BACKEND, "samples": args.samples, "warmup": args.warmup, "repeat": args.repeat, "flush_mb": args.flush_mb},
    }
    record["cold"] = cold_matrix(kernels, {group: call for group in kernels}, args, torch)
    base = record["cold"].get("off")
    if base:
        record["cold_vs_off_pct"] = {group: (stats["median_ms"] - base["median_ms"]) / base["median_ms"] * 100 for group, stats in record["cold"].items()}
        record["cold_interval_overlap_with_off"] = {
            group: interval_overlap(stats, base) for group, stats in record["cold"].items() if group != "off"
        }
    record["auto_equals_manual"] = {
        "on_vs_reuse1_stream4": record["fingerprints"].get("on", {}).get("elf_sha256") == record["fingerprints"].get("reuse1_stream4", {}).get("elf_sha256"),
        "off_vs_reuse0_stream0": record["fingerprints"].get("off", {}).get("elf_sha256") == record["fingerprints"].get("reuse0_stream0", {}).get("elf_sha256"),
    }
    if args.counters:
        counter_groups = [g.strip() for g in args.counter_groups.split(",") if g.strip()]
        record["counters"] = [
            _mixed_counter(name, group, build, call, [a, b], args.out_dir, args, torch, torch_npu, tilelang)
            for group in counter_groups
            if group in groups
        ]
    return record


def _block_domain(context: list) -> list:
    """Block iteration domain of a site, from its enclosing context."""
    loops = [item for item in context if item["kind"] == "for"]
    realizes = [item for item in context if item["kind"] == "block_realize"]
    root_iters = realizes[0]["iter_vars"] if realizes else []
    domains = [item["iter_var"] for item in context if item["kind"] == "attr" and "iter_var" in item]
    domains += [
        {"var": item["var"], "extent": item["extent"], "iter_type": item["for_kind"], "thread_tag": str(item["thread_binding"])}
        for item in loops
        if item.get("thread_binding")
    ]
    block_loops = [item for item in domains if item["thread_tag"] and "block" in str(item["thread_tag"])]
    return [{"var": item["var"], "extent": item["extent"], "binding": str(item["thread_tag"])} for item in block_loops] or root_iters

if __name__ == "__main__":
    sys.exit(main())
