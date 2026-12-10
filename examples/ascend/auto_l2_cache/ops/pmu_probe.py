"""Hardware-counter experiment for the AutoL2Cache operator experiments.

The first PMU probe in this repository asked for ``AiCMetrics.PipeUtilization``
and only exported TLB hit/miss rates.  Asking for ``AiCMetrics.L2Cache`` makes
the toolchain export per-launch L2 counters:

* ``aiv_read_local_l2_hit`` / ``_miss`` / ``_victim``
* ``aiv_write_local_l2_hit`` / ``_miss`` / ``_victim``
* ``aiv_time(us)`` and ``aiv_total_cycles``

The ``l2_cache.csv`` table additionally carries a ``Victim Rate``; its ``Hit
Rate`` column is reported as ``N/A`` on this chip, so the hit rate has to be
derived from the per-core counters.

Two cache states are measured:

* ``cold``  a 256 MiB torch reduction runs before every measured launch, so the
  inputs are not resident in L2;
* ``warm``  nothing runs between launches, so the inputs stay as resident as
  the previous launch left them.

Every profiled step contains both the flush and the measured kernel; the
counters are read from the rows whose kernel name is ``main_kernel``.

    python examples/ascend/auto_l2_cache/ops/pmu_probe.py --case add_rmsnorm_4096x4096 \
        --groups off,on,manual_bypass --steps 3
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3]))
sys.path.insert(0, str(HERE.parents[1] / "l2_cache_pass_exp"))

import common as C  # noqa: E402
import registry  # noqa: E402

FLUSH_BYTES = 256 << 20
COUNTERS = (
    "aiv_read_local_l2_hit",
    "aiv_read_local_l2_miss",
    "aiv_read_local_l2_victim",
    "aiv_write_local_l2_hit",
    "aiv_write_local_l2_miss",
    "aiv_write_local_l2_victim",
    "aiv_total_cycles",
    "aiv_time(us)",
    "aic_total_cycles",
    "aicore_time(us)",
)


def group_config(name: str, group: str, analysis: dict):
    """PassContext config and explicit hints of one policy group."""
    sites = analysis["sites"]
    names = [site["site"] for site in sites]
    loads = {site["site"] for site in sites if site["direction"] == "load"}
    defaults = analysis["path_defaults"]
    decisions = analysis["decisions"]
    if group == "off":
        return {}, None
    if group == "on":
        return {C.ENABLE: True}, None
    if group == "manual_default":
        return {}, {site: defaults[site] for site in names}
    if group == "manual_auto":
        return {}, {site: decisions[site] if decisions[site] is not None else defaults[site] for site in names}
    if group == "manual_lv":
        return {}, {site: 1 if site in loads else defaults[site] for site in names}
    if group == "manual_bypass":
        return {}, {site: 4 if site in loads else defaults[site] for site in names}
    raise ValueError(group)


def _rows(path: Path):
    with path.open(encoding="utf-8", errors="replace") as handle:
        return list(csv.DictReader(handle))


def _number(value):
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def collect(name: str, group: str, mode: str, analysis: dict, out_dir: Path, steps: int, torch, torch_npu, tilelang) -> dict:
    config, ctrl = group_config(name, group, analysis)
    kernel = tilelang.compile(registry.build(name, ctrl), out_idx=None, target="ascend", pass_configs=config)
    inputs = registry.make_inputs(name, torch)
    outputs = registry.make_outputs(name, torch)
    call = registry.assemble(name, inputs, outputs)
    scratch = torch.ones(FLUSH_BYTES // 4, dtype=torch.int32, device="npu")
    for _ in range(3):
        kernel(*call)
    torch.npu.synchronize()

    trace_dir = out_dir / "pmu" / name / f"{group}_{mode}"
    import shutil

    shutil.rmtree(trace_dir, ignore_errors=True)  # never read a previous run into this one
    trace_dir.mkdir(parents=True, exist_ok=True)

    def step():
        if mode == "cold":
            scratch.sum()
        kernel(*call)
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

    launches = []
    for path in sorted(trace_dir.rglob("*.csv")):
        if path.name.startswith("kernel_details") or path.name.startswith("op_summary"):
            for row in _rows(path):
                if str(row.get("Name") or row.get("Op Name") or "") == "main_kernel":
                    launches.append({key: _number(row.get(key)) for key in COUNTERS})
    if not launches:
        return {"group": group, "mode": mode, "error": "no main_kernel rows in the profiler output"}

    medians = {key: statistics.median([row[key] for row in launches if row.get(key) is not None]) for key in COUNTERS}
    read_total = medians["aiv_read_local_l2_hit"] + medians["aiv_read_local_l2_miss"] + medians["aiv_read_local_l2_victim"]
    write_total = medians["aiv_write_local_l2_hit"] + medians["aiv_write_local_l2_miss"] + medians["aiv_write_local_l2_victim"]
    return {
        "group": group,
        "mode": mode,
        "config": config,
        "ctrl": ctrl,
        "operands": C.source_modes(kernel.get_kernel_source()),
        "launches": launches,
        "medians": medians,
        "derived": {
            "read_accesses": read_total,
            "write_accesses": write_total,
            "read_miss_ratio": medians["aiv_read_local_l2_miss"] / read_total if read_total else None,
            "read_hit_ratio": medians["aiv_read_local_l2_hit"] / read_total if read_total else None,
            "read_victim_ratio": medians["aiv_read_local_l2_victim"] / read_total if read_total else None,
        },
        "l2_cache_table": [
            {key: row.get(key) for key in ("Task Id", "Hit Rate", "Victim Rate", "Op Name")}
            for path in sorted(trace_dir.rglob("l2_cache*.csv"))
            for row in _rows(path)
        ],
        "soc_pmu_table": [
            {key: row.get(key) for key in ("Task Id", "TLB Hit Rate", "TLB Miss Rate", "Op Name")}
            for path in sorted(trace_dir.rglob("soc_pmu*.csv"))
            for row in _rows(path)
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("auto_l2_cache_ops_out"))
    parser.add_argument("--case", default="add_rmsnorm_4096x4096")
    parser.add_argument("--groups", default="off,on,manual_bypass")
    parser.add_argument("--modes", default="cold,warm")
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()

    C.use_repo_tilelang()
    import torch
    import torch_npu

    if not torch.npu.is_available():
        raise SystemExit("no NPU visible")
    tilelang = C.tilelang()
    tilelang.disable_cache()

    analysis = json.loads((args.out_dir / "analysis" / f"{args.case}.json").read_text(encoding="utf-8"))
    records = []
    for group in [g.strip() for g in args.groups.split(",") if g.strip()]:
        for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
            print(f"== pmu {args.case} / {group} / {mode}", flush=True)
            record = collect(args.case, group, mode, analysis, args.out_dir, args.steps, torch, torch_npu, tilelang)
            records.append(record)
            path = args.out_dir / "pmu" / args.case / f"{group}_{mode}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
            if "error" in record:
                print(f"   ERROR {record['error']}", flush=True)
                continue
            medians = record["medians"]
            derived = record["derived"]
            print(
                "   read hit/miss/victim = {hit:.0f}/{miss:.0f}/{victim:.0f}  read_miss_ratio={ratio:.4f}  "
                "write hit/miss = {whit:.0f}/{wmiss:.0f}  aiv_time={time:.2f}us".format(
                    hit=medians["aiv_read_local_l2_hit"],
                    miss=medians["aiv_read_local_l2_miss"],
                    victim=medians["aiv_read_local_l2_victim"],
                    ratio=derived["read_miss_ratio"] or 0.0,
                    whit=medians["aiv_write_local_l2_hit"],
                    wmiss=medians["aiv_write_local_l2_miss"],
                    time=medians["aiv_time(us)"] or 0.0,
                ),
                flush=True,
            )
    summary = args.out_dir / "pmu" / f"{args.case}_summary.json"
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
