"""Device correctness and performance of the AutoL2Cache operator experiments.

For every case this stage compiles the policy groups, checks their outputs and
times them on the NPU:

| group            | what it is                                                        |
|------------------|-------------------------------------------------------------------|
| off              | pass disabled, no hint (baseline)                                  |
| on               | pass enabled, no hint (the automatic policy)                       |
| manual_default   | every site pinned to the path default                              |
| manual_auto      | every site pinned to what ``on`` chose                             |
| manual_lv        | every load pinned to NORMAL_LAST_VICTIM (1), stores at the default |
| manual_bypass    | every load pinned to NOTALLOC_KEEP (4), stores at the default      |

Groups whose configuration is identical to an earlier one are not compiled
twice; they are recorded as aliases.

Cold timing flushes the L2 before every repetition.  Warm timing runs a
mode-0 reader over the same inputs first and reports
``time(preload + kernel) - time(preload)``.  That is an approximation: nothing
verifies that the inputs stayed in L2, and when the preloaded bytes exceed the
L2 capacity the preload cannot warm anything, which the record flags in
``warm_meaningful``.

Both timings visit every group once per sample in a shuffled order, so machine
drift affects all groups alike.

    python examples/ascend/auto_l2_cache/ops/bench.py --out-dir auto_l2_cache_ops_out
    python examples/ascend/auto_l2_cache/ops/bench.py --only add_rmsnorm_4096x4096 --samples 11
    python examples/ascend/auto_l2_cache/ops/bench.py --stage warm     # re-measure warm only
"""

from __future__ import annotations

import argparse
import json
import math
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

MIB = 1 << 20
BACKEND = "msprof"
READER_TILE = 4096
L2_CAPACITY = 128 * MIB


def select_backend(torch, flush_mb: int) -> str:
    """msprof when it reports a kernel on this machine, otherwise NPU events."""
    global BACKEND
    from tilelang.profiler import do_bench

    probe = torch.zeros(1 << 22, dtype=torch.int32, device="npu")
    reader = lambda: probe.view(-1, 4096).sum(dim=1, dtype=probe.dtype)  # noqa: E731
    try:
        ms = float(do_bench(reader, backend="msprof", _n_warmup=1, _n_repeat=2, cache_size=flush_mb))
        works = math.isfinite(ms) and ms > 0
    except Exception:  # noqa: BLE001
        works = False
    if not works:
        BACKEND = "event"
    return BACKEND


def cold_ms(fn, flush_mb: int, warmup: int, repeat: int) -> float:
    from tilelang.profiler import do_bench

    return float(do_bench(fn, backend=BACKEND, _n_warmup=warmup, _n_repeat=repeat, cache_size=flush_mb, return_mode="median"))


def warm_once(preload, fn, flush_mb: int, repeat: int) -> dict:
    from tilelang.profiler import do_bench

    shared = dict(backend="event", _n_warmup=2, _n_repeat=repeat, cache_size=flush_mb, return_mode="median")
    pair = float(do_bench(lambda: (preload(), fn()), **shared))
    alone = float(do_bench(preload, **shared))
    return {"pair_ms": pair, "preload_ms": alone, "delta_ms": pair - alone}


def ratio(new: float, base: float) -> float:
    return (new - base) / base * 100.0


def load_analysis(name: str, out_dir: Path) -> dict:
    path = out_dir / "analysis" / f"{name}.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            pass
    return A.analyze_case(name, out_dir)


def build_groups(analysis: dict) -> tuple[dict, dict]:
    """Policy groups of one case, deduplicated, plus the alias map."""
    sites = analysis["sites"]
    names = [site["site"] for site in sites]
    loads = {site["site"] for site in sites if site["direction"] == "load"}
    defaults = analysis["path_defaults"]
    decisions = analysis["decisions"]

    def pin(mapping):
        return {site: mapping(site) for site in names}

    raw = {
        "off": ({}, None),
        "on": ({C.ENABLE: True}, None),
        "manual_default": ({}, pin(lambda site: defaults[site])),
        "manual_auto": ({}, pin(lambda site: decisions[site] if decisions[site] is not None else defaults[site])),
        "manual_lv": ({}, pin(lambda site: 1 if site in loads else defaults[site])),
        "manual_bypass": ({}, pin(lambda site: 4 if site in loads else defaults[site])),
    }
    groups, aliases, seen = {}, {}, {}
    for group, (config, ctrl) in raw.items():
        key = (json.dumps(config, sort_keys=True), json.dumps(ctrl, sort_keys=True))
        if key in seen:
            aliases.setdefault(seen[key], []).append(group)
            continue
        seen[key] = group
        groups[group] = (config, ctrl)
    return groups, aliases


def compile_groups(name: str, groups: dict, torch, tilelang) -> tuple[dict, dict, dict, dict]:
    kernels, compile_seconds, operands, errors = {}, {}, {}, {}
    for group, (config, ctrl) in groups.items():
        try:
            start = time.perf_counter()
            kernels[group] = tilelang.compile(registry.build(name, ctrl), out_idx=None, target="ascend", pass_configs=config)
            compile_seconds[group] = round(time.perf_counter() - start, 3)
            operands[group] = C.source_modes(kernels[group].get_kernel_source())
        except Exception as err:  # noqa: BLE001
            errors[group] = C.describe_exception(err, 900)
    return kernels, compile_seconds, operands, errors


def measure_warm(name: str, record: dict, kernels: dict, calls: dict, inputs, args, torch, tilelang) -> None:
    """Interleaved warm-L2 estimate; updates ``record`` in place."""
    preload_tensors = [tensor.reshape(-1) if tensor.dim() > 1 else tensor for tensor in registry.preload_tensors(name, inputs)]
    preload_bytes = sum(tensor.numel() * tensor.element_size() for tensor in preload_tensors)
    readers = [tilelang.compile(registry.ops.reader(tensor.numel(), READER_TILE), out_idx=None, target="ascend") for tensor in preload_tensors]

    def preload():
        for reader, tensor in zip(readers, preload_tensors):
            reader(tensor)

    order = list(calls)
    rows = {group: [] for group in order}
    for _ in range(args.samples):
        random.shuffle(order)
        for group in order:
            try:
                rows[group].append(warm_once(preload, lambda kernel=kernels[group], call=calls[group]: kernel(*call), args.flush_mb, args.repeat))
            except Exception as err:  # noqa: BLE001
                record.setdefault("errors", {})[f"warm_{group}"] = C.describe_exception(err, 600)
    warm = {}
    for group, samples in rows.items():
        if not samples:
            continue
        stats = {"samples": samples}
        for key in ("pair_ms", "preload_ms", "delta_ms"):
            values = [row[key] for row in samples]
            stats[key] = statistics.median(values)
            stats[f"{key}_min"] = min(values)
            stats[f"{key}_max"] = max(values)
        warm[group] = stats
    record["warm"] = warm
    record["warm_preload_bytes"] = preload_bytes
    record["warm_meaningful"] = preload_bytes <= L2_CAPACITY
    record["warm_note"] = (
        "delta_ms = time(preload + kernel) - time(preload), both with an L2 flush before every repetition. "
        "Approximate: nothing verifies that the inputs stayed in L2, and a preload larger than the L2 capacity "
        "cannot warm anything (see warm_meaningful)."
    )
    if "off" in warm:
        record["warm_vs_off_pct"] = {group: ratio(stats["delta_ms"], warm["off"]["delta_ms"]) for group, stats in warm.items()}


def bench_case(name: str, out_dir: Path, args, torch) -> dict:
    import tilelang

    spec = registry.CASES[name]
    analysis = load_analysis(name, out_dir)
    path = out_dir / "bench" / f"{name}.json"
    previous = None
    if args.stage != "all" and path.exists():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            previous = None

    record = previous or {
        "case": name,
        "op": spec["op"],
        "kwargs": spec["kwargs"],
        "logical_bytes": spec["bytes"],
        "analysis_summary": {
            "site_count": analysis.get("site_count"),
            "auto_site_count": analysis.get("auto_site_count"),
            "decisions": analysis.get("decisions"),
            "kernel_summary": analysis.get("kernel_summary"),
        },
        "timing_backend": BACKEND,
        "samples": args.samples,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "flush_mb": args.flush_mb,
    }
    groups, aliases = build_groups(analysis)
    record["aliases"] = aliases
    auto_group = "manual_auto" if "manual_auto" in groups else next((target for target, names in aliases.items() if "manual_auto" in names), None)
    record["manual_auto_group"] = auto_group

    inputs = registry.make_inputs(name, torch)
    kernels, compile_seconds, operands, errors = compile_groups(name, groups, torch, tilelang)
    if args.stage == "all":
        record["compile_seconds"] = compile_seconds
        record["source_operands"] = operands
        record["source_operands_note"] = "per operand kind (load / store), read from static_cast<asc_*_l2_cache_mode> in the AscendC source"
        record["groups"] = list(groups)
    if errors:
        record.setdefault("errors", {}).update(errors)
    if "on" not in kernels or "off" not in kernels:
        return record
    if auto_group and auto_group in operands and "on" in operands:
        record["manual_auto_matches_on"] = operands[auto_group] == operands["on"]

    # ---- correctness -------------------------------------------------------
    if args.stage == "all":
        correctness = {}
        reference = registry.reference(name, inputs, torch)
        base_outputs = None
        for group in groups:
            if group not in kernels:
                continue
            outputs = registry.make_outputs(name, torch)
            try:
                kernels[group](*registry.assemble(name, inputs, outputs))
                torch.npu.synchronize()
            except Exception as err:  # noqa: BLE001
                correctness[group] = {"error": C.describe_exception(err, 600)}
                continue
            row = {"outputs": len(outputs)}
            errors_ref = []
            for index, (got, want) in enumerate(zip(outputs, reference)):
                diff = (got.float() - want.float()).abs()
                denom = want.float().abs().clamp_min(1e-30)
                errors_ref.append(
                    {
                        "index": index,
                        "max_abs_err": float(diff.max()),
                        "max_rel_err": float((diff / denom).max()),
                    }
                )
            row["reference_errors"] = errors_ref
            if base_outputs is None:
                base_outputs = [tensor.clone() for tensor in outputs]
                row["bitwise_equal_to_off"] = True
            else:
                row["bitwise_equal_to_off"] = all(torch.equal(got, want) for got, want in zip(outputs, base_outputs))
            correctness[group] = row
            del outputs
            torch.npu.empty_cache()
        record["correctness"] = correctness

    # ---- performance -------------------------------------------------------
    shared_outputs = registry.make_outputs(name, torch)
    calls = {group: registry.assemble(name, inputs, shared_outputs) for group in groups if group in kernels}
    order = list(calls)
    changed = operands.get("on") != operands.get("off")
    record["pass_changed_operands"] = changed

    if args.stage in ("all", "cold"):
        cold = {group: [] for group in order}
        for _ in range(args.samples):
            random.shuffle(order)
            for group in order:
                try:
                    cold[group].append(cold_ms(lambda kernel=kernels[group], call=calls[group]: kernel(*call), args.flush_mb, args.warmup, args.repeat))
                except Exception as err:  # noqa: BLE001
                    record.setdefault("errors", {})[f"cold_{group}"] = C.describe_exception(err, 600)
        cold_stats = {}
        for group, values in cold.items():
            valid = [value for value in values if math.isfinite(value) and value > 0]
            if not valid:
                continue
            median = statistics.median(valid)
            cold_stats[group] = {
                "samples_ms": values,
                "median_ms": median,
                "min_ms": min(valid),
                "max_ms": max(valid),
                "gbps": round(spec["bytes"] / (median * 1e6), 1),
            }
        record["cold"] = cold_stats
        if "off" in cold_stats:
            record["cold_vs_off_pct"] = {group: ratio(stats["median_ms"], cold_stats["off"]["median_ms"]) for group, stats in cold_stats.items()}

    if args.stage in ("all", "warm") and changed and args.hot:
        measure_warm(name, record, kernels, calls, inputs, args, torch, tilelang)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("auto_l2_cache_ops_out"))
    parser.add_argument("--only", default="*")
    parser.add_argument("--samples", type=int, default=11)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--flush-mb", type=int, default=256)
    parser.add_argument("--no-hot", dest="hot", action="store_false", default=True)
    parser.add_argument("--stage", default="all", choices=("all", "cold", "warm"))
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
    print(f"timing backend: {BACKEND}; stage: {args.stage}", flush=True)

    names = [name for name in registry.all_names() if "*" in args.only or name in {n.strip() for n in args.only.split(",")}]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for name in names:
        print(f"== bench {name}", flush=True)
        try:
            record = bench_case(name, args.out_dir, args, torch)
        except Exception as err:  # noqa: BLE001
            record = {"case": name, "error": C.describe_exception(err, 2000)}
        records.append(record)
        path = args.out_dir / "bench" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        import os

        os.replace(tmp, path)
        if "error" in record:
            print(f"   ERROR {record['error']}", flush=True)
            continue
        cold = record.get("cold", {})
        if cold and args.stage in ("all", "cold"):
            line = "  ".join(f"{group}={stats['median_ms']:.4f}" for group, stats in cold.items())
            print(f"   cold median ms: {line}", flush=True)
        if record.get("cold_vs_off_pct") and args.stage in ("all", "cold"):
            line = "  ".join(f"{group}={value:+.2f}%" for group, value in record["cold_vs_off_pct"].items())
            print(f"   vs off: {line}", flush=True)
        if record.get("warm_vs_off_pct") and args.stage in ("all", "warm"):
            line = "  ".join(f"{group}={value:+.2f}%" for group, value in record["warm_vs_off_pct"].items())
            print(f"   warm vs off: {line}", flush=True)
    (args.out_dir / "bench.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
