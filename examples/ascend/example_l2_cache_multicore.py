#!/usr/bin/env python
"""Multi-core L2 cache policy experiment for Ascend (dav-3510).

The single-core experiment (``example_l2_cache_full_chain.py``) proves that
``l2_cache_ctrl`` reaches the DMA instruction.  This one measures what the hint
is worth when several AI cores run concurrently, which is the regime FlashMLA
actually runs in.

Hypotheses
----------
H1  L2 is shared: N cores reading the *same* working set scale on L2 bandwidth
    with ``normal_*``, but saturate at HBM bandwidth with ``notalloc_*``.
H2  A streaming read (each core owns a disjoint slice) has no reuse, so
    ``notalloc_*`` should win slightly by skipping allocate/evict work.
H3  A UB->GM store with a bypass policy (``notalloc_ci`` = path default 4)
    leaves L2 to the concurrent shared reads, while ``normal_fv`` stores
    evict them.

Stages
------
env      device / core count / L2 size / msprof facts
static   the requested policy really lands in the multi-core CCE
correct  the multi-core store kernel reproduces its input (bit exact)
scaling  core-count sweep: aggregate GB/s and per-core efficiency
matrix   policy x cores matrix for the reuse and stream patterns
store    store policy comparison while all cores read a shared set
all      every stage above

Examples
--------
    python examples/ascend/example_l2_cache_multicore.py --stage static
    python examples/ascend/example_l2_cache_multicore.py --stage all --quick
    python examples/ascend/example_l2_cache_multicore.py --stage matrix \
        --cores 1,8,16,32 --policies normal_pers,notalloc_clean --reuse-mb 16

Notes
-----
``T.Kernel(N)`` is a 1-D grid of AI cores (``bx`` is the core index), so the
core count is a compile-time constant and every (pattern, cores, policy) cell
is its own device binary.  Every timing rep is preceded by an L2 flush kernel
(``cache_size`` MiB) that the profiler excludes, so each rep starts cold.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path

import tilelang

import tilelang.ascend.language as T

DTYPE = "bfloat16"
ELEM_BYTES = 2
TILE_BYTES = 32 * 1024

# dav-3510 encodings actually defined by asc-devkit enum.h (see
# docs/l2_cache_ctrl_full_chain.md).  LD and ST share integers, not meaning.
LEGAL_LOAD = (0, 1, 2, 4, 5, 6)
LEGAL_STORE = (0, 1, 2, 4, 12)

# codegen call and cast type per DMA path used by the probes below.
STATIC_CALLS = {
    "load": ("asc_copy_gm2ub_align", "asc_load_l2_cache_mode"),
    "store": ("asc_copy_ub2gm_align", "asc_store_l2_cache_mode"),
}


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------


def _align(nbytes: int, unit: int) -> int:
    return nbytes // unit * unit


def _tile_shape(nbytes: int, tile_bytes: int) -> tuple[int, int, int]:
    """(elements, tile elements, tiles) for an exactly divisible working set."""
    if nbytes % tile_bytes:
        raise ValueError(f"working set {nbytes} B is not a multiple of {tile_bytes} B")
    elems = nbytes // ELEM_BYTES
    tile = tile_bytes // ELEM_BYTES
    return elems, tile, elems // tile


def reuse_probe(blocks: int, ctrl: int, ws_bytes: int, passes: int, tile_bytes: int = TILE_BYTES):
    """Every core re-reads the whole shared working set ``passes`` times."""
    elems, tile, tiles = _tile_shape(ws_bytes, tile_bytes)

    @T.prim_func
    def main(X: T.Tensor((elems,), DTYPE)):
        with T.Kernel(blocks):
            ub = T.alloc_shared((tile,), DTYPE)
            for _ in T.serial(passes):
                for it in T.serial(tiles):
                    T.copy(X[it * tile : (it + 1) * tile], ub, l2_cache_ctrl=ctrl)

    return main


def stream_probe(blocks: int, ctrl: int, total_bytes: int, tile_bytes: int = TILE_BYTES):
    """Each core reads its own disjoint slice once; returns the used byte count."""
    elems = total_bytes // ELEM_BYTES
    tile = tile_bytes // ELEM_BYTES
    per_block = elems // blocks // tile * tile
    if per_block == 0:
        raise ValueError(f"{blocks} cores cannot each own one {tile_bytes} B tile of {total_bytes} B")
    iters = per_block // tile
    used = per_block * blocks * ELEM_BYTES

    @T.prim_func
    def main(X: T.Tensor((elems,), DTYPE)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), DTYPE)
            for it in T.serial(iters):
                begin = bx * per_block + it * tile
                T.copy(X[begin : begin + tile], ub, l2_cache_ctrl=ctrl)

    return main, used


def store_probe(blocks: int, load_ctrl: int, store_ctrl: int, ws_bytes: int, passes: int, tile_bytes: int = TILE_BYTES):
    """All cores read the same set and each writes its own slice of ``OUT``."""
    elems, tile, tiles = _tile_shape(ws_bytes, tile_bytes)

    @T.prim_func
    def main(X: T.Tensor((elems,), DTYPE), OUT: T.Tensor((blocks * elems,), DTYPE)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), DTYPE)
            base = bx * elems
            for _ in T.serial(passes):
                for it in T.serial(tiles):
                    lo = it * tile
                    T.copy(X[lo : lo + tile], ub, l2_cache_ctrl=load_ctrl)
                    T.copy(ub, OUT[base + lo : base + lo + tile], l2_cache_ctrl=store_ctrl)

    return main


# ---------------------------------------------------------------------------
# Source / policy helpers
# ---------------------------------------------------------------------------


def policy_value(name: str) -> int:
    from tilelang.ascend.language.copy_op import _normalize_l2_cache_ctrl

    return int(name) if name.isdigit() else _normalize_l2_cache_ctrl(name)


def _call_operand(source: str, call: str, cast: str) -> int | None:
    """Integer inside ``static_cast<cast>(N)`` of the first ``call(...)``."""
    start = source.find(call + "(")
    if start < 0:
        return None
    pos, depth = start + len(call) + 1, 1
    while pos < len(source) and depth:
        if source[pos] == "(":
            depth += 1
        elif source[pos] == ")":
            depth -= 1
        pos += 1
    match = re.search(r"static_cast<" + re.escape(cast) + r">\s*\(\s*(\d+)\s*\)", source[start:pos])
    return int(match.group(1)) if match else None


def resolve_cores(spec: str) -> list[int]:
    if spec != "auto":
        return sorted({int(v) for v in spec.split(",") if v.strip()})
    total = None
    try:
        from tilelang.carver.arch.driver.ascend_driver import get_num_vector_cores

        total = get_num_vector_cores()
    except Exception:  # noqa: BLE001 - host may have no NPU
        total = None
    total = int(total) if total else 32
    cores, value = [], 1
    while value < total:
        cores.append(value)
        value *= 2
    cores.append(total)
    return sorted(set(cores))


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


class Report:
    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.metrics: list[dict] = []

    def add(self, stage: str, subject: str, expected, actual, status: str, note: str = "") -> None:
        self.rows.append({"stage": stage, "subject": subject, "expected": expected, "actual": actual, "status": status, "note": note})

    def measure(self, pattern: str, size_mb: float, cores: int, policy: str, ms: float, gbps: float, note: str = "") -> None:
        self.metrics.append(
            {"pattern": pattern, "size_mb": size_mb, "cores": cores, "policy": policy, "ms": ms, "gbps": gbps, "note": note}
        )
        self.add(pattern, f"{size_mb:g}MiB/{cores}c/{policy}", "measured", f"{ms * 1000:.1f}us {gbps:.0f}GB/s", "OK")

    def failures(self) -> list[dict]:
        return [row for row in self.rows if row["status"] not in ("OK", "SKIP", "EXPECTED-REJECT", "SCOPED")]

    def summary(self) -> None:
        print("\n== summary ==")
        stages: list[str] = []
        for row in self.rows:
            if row["stage"] not in stages:
                stages.append(row["stage"])
        for stage in stages:
            rows = [row for row in self.rows if row["stage"] == stage]
            bad = [row for row in rows if row["status"] not in ("OK", "SKIP", "EXPECTED-REJECT", "SCOPED")]
            print(f"  {stage:<14} {len(rows) - len(bad):>4} ok / {len(bad):>3} bad  ({len(rows)} rows)")
        if self.failures():
            print("\n  FAILURES")
            for row in self.failures():
                print(f"    {row['stage']} {row['subject']:<24} expected={row['expected']!r} actual={row['actual']!r} {row['note']}")


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def stage_env(report: Report) -> None:
    print("\n== env ==")
    print(f"  tilelang: {tilelang.__version__} ({Path(tilelang.__file__).parent})")
    print(f"  msprof  : {shutil.which('msprof') or '<not found>'}")
    try:
        import torch
        import torch_npu  # noqa: F401  (registers the "npu" backend)
    except ImportError as err:
        print(f"  torch_npu: unavailable ({err})")
        report.add("env", "torch_npu", "importable", str(err), "SKIP")
        return
    if not torch.npu.is_available():
        print("  npu: unavailable")
        report.add("env", "npu", "available", "unavailable", "SKIP")
        return
    prop = torch.npu.get_device_properties(0)
    for key in ("name", "vector_core_num", "cube_core_num", "L2_cache_size", "total_memory"):
        if not hasattr(prop, key):
            continue
        value = getattr(prop, key)
        shown = f"{int(value) // (1 << 20)} MiB" if key in ("L2_cache_size", "total_memory") else value
        print(f"  {key:<16}: {shown}")
        report.add("env", key, "-", shown, "OK")


def _require_device(report: Report, stage: str) -> bool:
    try:
        import torch
        import torch_npu  # noqa: F401  (registers the "npu" backend)
    except ImportError as err:
        print(f"  SKIP: {err}")
        report.add(stage, "torch_npu", "importable", str(err), "SKIP")
        return False
    if not torch.npu.is_available():
        print("  SKIP: no NPU visible")
        report.add(stage, "npu", "available", "unavailable", "SKIP")
        return False
    return True


def stage_static(report: Report, args: argparse.Namespace, out_dir: Path) -> None:
    """Verify on the real multi-core kernel body that the policy is emitted."""
    print("\n== static: policy inside the multi-core CCE ==")
    src_dir = out_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    ws = _align(args.reuse_mb[0] << 20, TILE_BYTES)

    cases = [("reuse", "load", name, reuse_probe(1, policy_value(name), ws, 1)) for name in args.policies]
    cases += [
        ("store", "store", name, store_probe(1, policy_value(args.store_load_policy), policy_value(name), ws, 1))
        for name in args.store_policies
    ]
    for pattern, path, name, func in cases:
        expected = policy_value(name)
        source = tilelang.lower(func, target="ascend").kernel_source
        (src_dir / f"{pattern}_{path}_{name}.cce").write_text(source)
        call, cast = STATIC_CALLS[path]
        actual = _call_operand(source, call, cast)
        status = "OK" if actual == expected else "MISMATCH"
        report.add("static", f"{pattern}/{path}/{name}", expected, actual, status)
        print(f"  {pattern:<6} {path:<6} {name:<14} static_cast={actual} {'OK' if status == 'OK' else 'MISMATCH'}")


def stage_correct(report: Report, args: argparse.Namespace, cores: list[int]) -> None:
    print("\n== correct: multi-core kernels ==")
    if not _require_device(report, "correct"):
        return
    import torch

    blocks = min(cores[-1], 8)
    ws = _align(min(args.reuse_mb[0] << 20, 8 << 20), TILE_BYTES)
    x = torch.randn(ws // ELEM_BYTES, device="npu").to(torch.bfloat16)

    for name in args.store_policies:
        probe = store_probe(blocks, policy_value(args.store_load_policy), policy_value(name), ws, 1)
        kernel = tilelang.compile(probe, target="ascend", out_idx=None)
        out = torch.empty(blocks * ws // ELEM_BYTES, device="npu", dtype=torch.bfloat16)
        kernel(x, out)
        torch.npu.synchronize()
        ok = torch.equal(out.view(blocks, -1), x.unsqueeze(0).expand(blocks, -1))
        report.add("correct", f"store/{name}", "bit-exact copy", "match" if ok else "mismatch", "OK" if ok else "FAIL")
        print(f"  store {name:<14} {'OK' if ok else 'MISMATCH'}")

    for label, probe, tensors in (
        ("reuse", reuse_probe(blocks, 0, ws, args.passes), (x,)),
        ("stream", stream_probe(blocks, 0, blocks * ws)[0], (torch.randn(blocks * ws // ELEM_BYTES, device="npu").to(torch.bfloat16),)),
    ):
        try:
            kernel = tilelang.compile(probe, target="ascend", out_idx=None)
            kernel(*tensors)
            torch.npu.synchronize()
            status = "OK"
        except Exception as err:  # noqa: BLE001 - record, keep going
            status = "FAIL"
            print(f"  {label}: {type(err).__name__}: {str(err).splitlines()[0]}")
        report.add("correct", f"{label}/{blocks}c", "runs", status, "OK" if status == "OK" else "FAIL")
        if status == "OK":
            print(f"  {label:<6} {blocks}c OK")


def _tensor(nbytes: int):
    import torch

    return torch.randn(nbytes // ELEM_BYTES, device="npu").to(torch.bfloat16)


def _measure(kernel, tensors, args: argparse.Namespace) -> float:
    from tilelang.profiler import do_bench

    return do_bench(
        lambda: kernel(*tensors),
        backend="msprof",
        _n_warmup=args.warmup,
        _n_repeat=args.repeat,
        cache_size=args.flush_mb,
    )


def stage_scaling(report: Report, args: argparse.Namespace, cores: list[int]) -> None:
    """Core-count sweep with the pattern's natural policy."""
    print("\n== scaling: aggregate bandwidth vs core count ==")
    if not _require_device(report, "scaling"):
        return
    stream_total = _align(args.stream_mb << 20, TILE_BYTES)
    reuse_ws = _align(args.reuse_mb[-1] << 20, TILE_BYTES)
    stream_ctrl = policy_value(args.scaling_policy)
    reuse_ctrl = policy_value(args.scaling_reuse_policy)

    stream_x = _tensor(stream_total)
    reuse_x = _tensor(reuse_ws)
    print(f"  stream total={stream_total >> 20}MiB ({args.scaling_policy}), reuse ws={reuse_ws >> 20}MiB ({args.scaling_reuse_policy})")
    print(f"  {'cores':>5} {'stream us':>10} {'GB/s':>8} {'eff%':>6} {'reuse us':>10} {'GB/s':>8} {'eff%':>6}")

    base_gbps: dict[str, float] = {}
    for blocks in cores:
        stream_func, stream_bytes = stream_probe(blocks, stream_ctrl, stream_total)
        stream_k = tilelang.compile(stream_func, target="ascend", out_idx=None)
        s_ms = _measure(stream_k, (stream_x,), args)
        s_gbps = stream_bytes / (s_ms * 1e6)

        reuse_k = tilelang.compile(reuse_probe(blocks, reuse_ctrl, reuse_ws, args.passes), target="ascend", out_idx=None)
        r_ms = _measure(reuse_k, (reuse_x,), args)
        r_gbps = blocks * args.passes * reuse_ws / (r_ms * 1e6)

        if not base_gbps:
            base_gbps.update(stream=s_gbps, reuse=r_gbps)
        s_eff = 100.0 * s_gbps / (blocks * base_gbps["stream"])
        r_eff = 100.0 * r_gbps / (blocks * base_gbps["reuse"])
        print(f"  {blocks:>5} {s_ms * 1000:>10.1f} {s_gbps:>8.0f} {s_eff:>6.1f} {r_ms * 1000:>10.1f} {r_gbps:>8.0f} {r_eff:>6.1f}")
        report.measure("scaling/stream", stream_bytes >> 20, blocks, args.scaling_policy, s_ms, s_gbps)
        report.measure("scaling/reuse", reuse_ws >> 20, blocks, args.scaling_reuse_policy, r_ms, r_gbps)


def stage_matrix(report: Report, args: argparse.Namespace, cores: list[int]) -> None:
    """Policy x cores for both access patterns."""
    print("\n== matrix: policy x cores ==")
    if not _require_device(report, "matrix"):
        return
    for pattern in args.patterns:
        sizes = args.reuse_mb if pattern == "reuse" else [args.stream_mb]
        for size in sizes:
            nbytes = _align(size << 20, TILE_BYTES)
            tensors = (_tensor(nbytes),)
            print(f"\n  {pattern} {nbytes >> 20}MiB  rows=cores, cols=policy")
            print(f"    {'cores':>5} " + " ".join(f"{name:>16}" for name in args.policies) + "   (us / GB/s)")
            for blocks in cores:
                cells = []
                for name in args.policies:
                    ctrl = policy_value(name)
                    if pattern == "reuse":
                        kernel = tilelang.compile(reuse_probe(blocks, ctrl, nbytes, args.passes), target="ascend", out_idx=None)
                        logical = blocks * args.passes * nbytes
                    else:
                        probe, logical = stream_probe(blocks, ctrl, nbytes)
                        kernel = tilelang.compile(probe, target="ascend", out_idx=None)
                    ms = _measure(kernel, tensors, args)
                    gbps = logical / (ms * 1e6)
                    report.measure(pattern, nbytes >> 20, blocks, name, ms, gbps, note="matrix")
                    cells.append(f"{ms * 1000:7.1f}/{gbps:6.0f}")
                print(f"    {blocks:>5} " + " ".join(f"{cell:>16}" for cell in cells))


def stage_store(report: Report, args: argparse.Namespace, cores: list[int]) -> None:
    """Store policy under concurrent shared reads (H3)."""
    print("\n== store: bypass vs allocate under shared reads ==")
    if not _require_device(report, "store"):
        return
    import torch

    blocks = cores[-1]
    ws = _align(min(args.store_mb << 20, args.reuse_mb[0] << 20), TILE_BYTES)
    x = _tensor(ws)
    out = torch.empty(blocks * ws // ELEM_BYTES, device="npu", dtype=torch.bfloat16)
    ld_ctrl = policy_value(args.store_load_policy)

    read_only = tilelang.compile(reuse_probe(blocks, ld_ctrl, ws, args.passes), target="ascend", out_idx=None)
    ro_ms = _measure(read_only, (x,), args)
    ro_gbps = blocks * args.passes * ws / (ro_ms * 1e6)
    report.measure("store/read-only", ws >> 20, blocks, args.store_load_policy, ro_ms, ro_gbps, note="baseline")

    print(f"  {blocks} cores, ws={ws >> 20}MiB, {args.passes} passes, load={args.store_load_policy}")
    print(f"  read-only baseline: {ro_ms * 1000:.1f}us {ro_gbps:.0f}GB/s")
    print(f"  {'store policy':<16} {'us':>9} {'read GB/s':>10} {'write GB/s':>11} {'vs base':>8}")
    for name in args.store_policies:
        probe = store_probe(blocks, ld_ctrl, policy_value(name), ws, args.passes)
        kernel = tilelang.compile(probe, target="ascend", out_idx=None)
        ms = _measure(kernel, (x, out), args)
        moved = blocks * args.passes * ws
        read_gbps = write_gbps = moved / (ms * 1e6)
        report.measure("store", ws >> 20, blocks, name, ms, read_gbps, note="read+write")
        print(f"  {name:<16} {ms * 1000:>9.1f} {read_gbps:>10.0f} {write_gbps:>11.0f} {ro_ms / ms:>7.2f}x")


def stage_conclusions(report: Report) -> None:
    """Derived comparisons; measurements are reported, not asserted."""
    print("\n== conclusions (derived from the matrix/store rows) ==")
    reuse = [row for row in report.metrics if row["pattern"] == "reuse"]
    by_size: dict[float, list[dict]] = {}
    for row in reuse:
        by_size.setdefault(row["size_mb"], []).append(row)
    for size, rows in sorted(by_size.items()):
        max_cores = max(row["cores"] for row in rows)
        rows = [row for row in rows if row["cores"] == max_cores]
        cached = [row for row in rows if row["policy"].startswith("normal")]
        bypass = [row for row in rows if row["policy"].startswith("notalloc")]
        if cached and bypass:
            best_cached = min(cached, key=lambda row: row["ms"])
            best_bypass = min(bypass, key=lambda row: row["ms"])
            speedup = best_bypass["ms"] / best_cached["ms"]
            print(
                f"  reuse {size:g}MiB @{max_cores}c: {best_cached['policy']} "
                f"{best_cached['gbps']:.0f}GB/s vs {best_bypass['policy']} "
                f"{best_bypass['gbps']:.0f}GB/s -> {speedup:.2f}x"
            )
            report.add("summary", f"reuse/{size:g}MiB/@{max_cores}c", "cached >= bypass", f"{speedup:.2f}x", "OK")

    stream = [row for row in report.metrics if row["pattern"] == "stream"]
    if stream:
        peak = max(row["gbps"] for row in stream)
        sat = min(row["cores"] for row in stream if row["gbps"] >= 0.9 * peak)
        print(f"  stream peak {peak:.0f}GB/s, >=90% reached at {sat} cores")
        report.add("summary", "stream/saturation", "cores at >=90% peak", sat, "OK")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Multi-core L2 cache policy experiment.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--stage", default="all", help="comma list of env,static,correct,scaling,matrix,store or 'all'")
    parser.add_argument("--cores", default="auto", help="'auto' or a comma list, e.g. 1,2,4,8,16,32")
    parser.add_argument("--policies", default="normal_lv,normal_pers,notalloc_clean", help="load-side policy names")
    parser.add_argument("--store-policies", default="normal_fv,notalloc_ci,wts_fv", help="store-side policy names")
    parser.add_argument("--scaling-policy", default="normal_fv", help="load policy for the stream scaling row")
    parser.add_argument("--scaling-reuse-policy", default="normal_pers", help="load policy for the reuse scaling row")
    parser.add_argument("--store-load-policy", default="normal_pers", help="load policy held fixed in the store stage")
    parser.add_argument("--patterns", default="reuse,stream", help="matrix patterns")
    parser.add_argument("--reuse-mb", default="8,32", help="shared working-set sizes in MiB")
    parser.add_argument("--stream-mb", type=int, default=512, help="total stream bytes in MiB")
    parser.add_argument("--store-mb", type=int, default=8, help="shared working-set size for the store stage")
    parser.add_argument("--passes", type=int, default=4, help="reuse passes per block")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--flush-mb", type=int, default=256, help="L2 flush buffer between reps; raise it if L2 > 256 MiB")
    parser.add_argument("--quick", action="store_true", help="tiny preset for a smoke run")
    parser.add_argument("--out-dir", type=Path, default=Path("l2_cache_multicore_out"))
    args = parser.parse_args()

    if args.quick:
        args.cores = "1,4"
        args.policies = "normal_pers,notalloc_clean"
        args.reuse_mb = "8"
        args.stream_mb = 64
        args.store_mb = 8
        args.passes = 2
        args.warmup, args.repeat = 5, 10

    args.patterns = [p.strip() for p in args.patterns.split(",") if p.strip()]
    args.policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    args.store_policies = [p.strip() for p in args.store_policies.split(",") if p.strip()]
    args.reuse_mb = [int(v) for v in args.reuse_mb.split(",") if v.strip()]
    bad_patterns = [p for p in args.patterns if p not in ("reuse", "stream")]
    if bad_patterns:
        parser.error(f"unknown pattern(s): {bad_patterns}")
    cores = resolve_cores(args.cores)

    all_stages = ("env", "static", "correct", "scaling", "matrix", "store")
    stages = list(all_stages) if args.stage == "all" else [s.strip() for s in args.stage.split(",")]
    unknown = [s for s in stages if s not in all_stages]
    if unknown:
        parser.error(f"unknown stage(s): {unknown}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = Report()

    print(f"cores={cores} policies={args.policies} store={args.store_policies}")
    if "env" in stages:
        stage_env(report)
    if "static" in stages:
        stage_static(report, args, args.out_dir)
    if "correct" in stages:
        stage_correct(report, args, cores)
    if "scaling" in stages:
        stage_scaling(report, args, cores)
    if "matrix" in stages:
        stage_matrix(report, args, cores)
    if "store" in stages:
        stage_store(report, args, cores)
    if report.metrics:
        stage_conclusions(report)

    report.summary()
    (args.out_dir / "report.json").write_text(json.dumps(report.rows, indent=2))
    if report.metrics:
        with (args.out_dir / "results.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(report.metrics[0]))
            writer.writeheader()
            writer.writerows(report.metrics)
    print(f"\nartifacts: {args.out_dir.resolve()}")

    if report.failures():
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
