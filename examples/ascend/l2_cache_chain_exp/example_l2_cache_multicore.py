#!/usr/bin/env python
"""Multi-core L2 cache policy experiment for Ascend (dav-3510).

``example_l2_cache_full_chain.py`` checks the Python -> TIR -> lowering ->
codegen chain.  This script studies load/store policies with multi-block
kernels.  Here ``cores=N`` is shorthand for a compile-time ``T.Kernel(N)``
grid; it does not by itself prove that all N blocks are resident concurrently.

Hypotheses (to test, not assumptions baked into the pass/fail status)
---------------------------------------------------------------------
H1  Shared read-only working sets can benefit from an allocating load policy.
H2  Disjoint streaming reads have no source-level reuse, so allocation may add
    overhead instead of improving hit rate.
H3  Store policies can change combined read/write time and cache interference.
    The store probe does not isolate store-only latency or prove an eviction
    mechanism without hardware counters.

Stages
------
env      device / vector core count / L2 size / msprof facts
static   requested policies in the generated multi-block AscendC source
correct  bit-exact store output plus launch checks for the read-only probes
scaling  grid-size sweep: aggregate GB/s and efficiency relative to the first
         selected grid size
matrix   policy x grid-size matrix for reuse and stream patterns
store    combined read/write comparison against a read-only baseline
all      every stage above

Examples (run from the repository root)
---------------------------------------
    python examples/ascend/l2_cache_chain_exp/example_l2_cache_multicore.py --stage static
    python examples/ascend/l2_cache_chain_exp/example_l2_cache_multicore.py --stage all --quick
    python examples/ascend/l2_cache_chain_exp/example_l2_cache_multicore.py --stage matrix \
        --cores 1,8,16,32 --policies normal_pers,notalloc_clean --reuse-mb 16

Measurement
-------------
Each reported latency is the median of ``--samples`` complete timing samples;
min/max, every sample, and the resolved backend are retained in
``results.csv``.  Each sample performs an initial launch, ``--warmup`` warmup
launches, then ``--repeat`` profiled launches.  ``--timing-backend auto`` uses
msprof and switches the whole run to NPU events if msprof captures no target
kernel.  Both backends use the TileLang flush kernel before profiled launches.
Warmup calls are not individually flushed, and persistent lines may survive a
flush, so "cold cache" is not a general guarantee.  Bandwidth is calculated
from logical DMA requests, not from measured HBM/L2 traffic.
"""

# Keep annotations eager: nested PrimFunc shapes reference factory-local values, which
# eager ``get_type_hints`` cannot resolve from postponed annotation strings.
import argparse
import csv
import json
import math
import re
import shutil
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import tilelang

import tilelang.ascend.language as T

DTYPE = "bfloat16"
ELEM_BYTES = 2
TILE_BYTES = 32 * 1024

# dav-3510 encodings used by this experiment.  Integer values outside these
# sets are rejected even though the Python normalization API itself allows
# arbitrary integers.  LD and ST share integers, not meanings.
LEGAL_LOAD = (0, 1, 2, 4, 5, 6)
LEGAL_STORE = (0, 1, 2, 4, 12)

# Codegen call and cast type per DMA path used by the probes below.
STATIC_CALLS = {
    "load": ("asc_copy_gm2ub_align", "asc_load_l2_cache_mode"),
    "store": ("asc_copy_ub2gm_align", "asc_store_l2_cache_mode"),
}


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------


def _tile_shape(nbytes: int, tile_bytes: int = TILE_BYTES) -> tuple[int, int, int]:
    """Return (elements, tile elements, tiles) for an exact working set."""
    if nbytes <= 0 or nbytes % ELEM_BYTES:
        raise ValueError(f"working set must be a positive multiple of {ELEM_BYTES} B, got {nbytes} B")
    if tile_bytes <= 0 or tile_bytes % ELEM_BYTES:
        raise ValueError(f"tile size must be a positive multiple of {ELEM_BYTES} B, got {tile_bytes} B")
    if nbytes % tile_bytes:
        raise ValueError(f"working set {nbytes} B is not a multiple of {tile_bytes} B")
    elems = nbytes // ELEM_BYTES
    tile = tile_bytes // ELEM_BYTES
    return elems, tile, elems // tile


def reuse_probe(blocks: int, ctrl: int, ws_bytes: int, passes: int, tile_bytes: int = TILE_BYTES):
    """Every block re-reads the whole shared working set ``passes`` times."""
    if blocks <= 0 or passes <= 0:
        raise ValueError(f"blocks and passes must be positive, got {blocks} and {passes}")
    elems, tile, tiles = _tile_shape(ws_bytes, tile_bytes)

    @T.prim_func
    def main(X: T.Tensor((elems,), DTYPE)):
        with T.Kernel(blocks):
            ub = T.alloc_shared((tile,), DTYPE)
            for _ in T.serial(passes):
                for it in T.serial(tiles):
                    T.copy(X[it * tile : (it + 1) * tile], ub, l2_cache_ctrl=ctrl)

    return main


def _stream_shape(blocks: int, total_bytes: int, tile_bytes: int = TILE_BYTES) -> tuple[int, int, int]:
    """Return (elements per block, iterations, bytes actually read).

    The final partial per-block tile, if any, is deliberately excluded.  Keep
    this geometry helper free of ``T.prim_func`` so CLI validation does not
    eagerly build kernels before the selected stages run.
    """
    if blocks <= 0:
        raise ValueError(f"blocks must be positive, got {blocks}")
    elems, tile, _ = _tile_shape(total_bytes, tile_bytes)
    per_block = elems // blocks // tile * tile
    if per_block == 0:
        raise ValueError(f"{blocks} blocks cannot each own one {tile_bytes} B tile of {total_bytes} B")
    return per_block, per_block // tile, per_block * blocks * ELEM_BYTES


def stream_probe(blocks: int, ctrl: int, total_bytes: int, tile_bytes: int = TILE_BYTES):
    """Each block reads a disjoint slice once; return the function and bytes used."""
    elems, tile, _ = _tile_shape(total_bytes, tile_bytes)
    per_block, iters, used = _stream_shape(blocks, total_bytes, tile_bytes)

    @T.prim_func
    def main(X: T.Tensor((elems,), DTYPE)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), DTYPE)
            for it in T.serial(iters):
                begin = bx * per_block + it * tile
                T.copy(X[begin : begin + tile], ub, l2_cache_ctrl=ctrl)

    return main, used


def store_probe(blocks: int, load_ctrl: int, store_ctrl: int, ws_bytes: int, passes: int, tile_bytes: int = TILE_BYTES):
    """Read a shared set and write each block's own OUT slice on every pass."""
    elems, tile, tiles = _tile_shape(ws_bytes, tile_bytes)
    if blocks <= 0 or passes <= 0:
        raise ValueError(f"blocks and passes must be positive, got {blocks} and {passes}")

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


def policy_value(name: str, path: str) -> int:
    from tilelang.ascend.language.copy_op import _normalize_l2_cache_ctrl

    value = int(name) if name.isdigit() else _normalize_l2_cache_ctrl(name)
    legal = LEGAL_LOAD if path == "load" else LEGAL_STORE if path == "store" else None
    if legal is None:
        raise ValueError(f"unknown policy path {path!r}; expected 'load' or 'store'")
    if value not in legal:
        raise ValueError(f"{name!r} resolves to {value}, outside the dav-3510 {path} set {legal}")
    return value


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
        cores = sorted({int(v.strip()) for v in spec.split(",") if v.strip()})
        if not cores or cores[0] <= 0:
            raise ValueError(f"--cores must contain positive integers, got {spec!r}")
        return cores
    try:
        from tilelang.carver.arch.driver.ascend_driver import get_num_vector_cores

        total = get_num_vector_cores()
    except Exception:  # noqa: BLE001 - static-only host may have no NPU
        total = None
    # Static-only runs need a deterministic grid even without torch_npu.
    total = int(total) if total else 32
    if total <= 0:
        raise ValueError(f"invalid vector core count {total}")
    cores, value = [], 1
    while value < total:
        cores.append(value)
        value *= 2
    cores.append(total)
    return sorted(set(cores))


# ---------------------------------------------------------------------------
# Reporting and measurement
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Timing:
    median_ms: float
    min_ms: float
    max_ms: float
    samples_ms: tuple[float, ...]
    backend: str


class Report:
    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.metrics: list[dict] = []

    def add(self, stage: str, subject: str, expected, actual, status: str, note: str = "") -> None:
        self.rows.append({"stage": stage, "subject": subject, "expected": expected, "actual": actual, "status": status, "note": note})

    def measure(
        self,
        pattern: str,
        size_mb: float,
        cores: int,
        policy: str,
        timing: Timing,
        read_bytes: int,
        write_bytes: int = 0,
        note: str = "",
    ) -> None:
        ms = timing.median_ms
        read_gbps = read_bytes / (ms * 1e6)
        write_gbps = write_bytes / (ms * 1e6)
        total_gbps = (read_bytes + write_bytes) / (ms * 1e6)
        self.metrics.append(
            {
                "pattern": pattern,
                "size_mb": size_mb,
                "cores": cores,
                "policy": policy,
                "ms": ms,
                "min_ms": timing.min_ms,
                "max_ms": timing.max_ms,
                "sample_count": len(timing.samples_ms),
                "samples_ms": json.dumps(timing.samples_ms),
                "timing_backend": timing.backend,
                "read_bytes": read_bytes,
                "write_bytes": write_bytes,
                "read_gbps": read_gbps,
                "write_gbps": write_gbps,
                "gbps": total_gbps,
                "note": note,
            }
        )
        actual = (
            f"{ms * 1000:.1f}us total={total_gbps:.0f}GB/s "
            f"range={timing.min_ms * 1000:.1f}..{timing.max_ms * 1000:.1f}us backend={timing.backend}"
        )
        self.add(pattern, f"{size_mb:g}MiB/{cores}c/{policy}", "measured", actual, "OK", note)

    def failures(self) -> list[dict]:
        return [row for row in self.rows if row["status"] not in ("OK", "SKIP")]

    def summary(self) -> None:
        print("\n== summary ==")
        stages: list[str] = []
        for row in self.rows:
            if row["stage"] not in stages:
                stages.append(row["stage"])
        for stage in stages:
            rows = [row for row in self.rows if row["stage"] == stage]
            bad = [row for row in rows if row["status"] not in ("OK", "SKIP")]
            print(f"  {stage:<14} {len(rows) - len(bad):>4} ok / {len(bad):>3} bad  ({len(rows)} rows)")
        for row in self.failures():
            print(f"  FAIL {row['stage']} {row['subject']}: expected={row['expected']!r} actual={row['actual']!r} {row['note']}")


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def stage_env(report: Report) -> None:
    print("\n== env ==")
    package_dir = Path(tilelang.__file__).parent
    print(f"  tilelang: {tilelang.__version__} ({package_dir})")
    if "site-packages" in package_dir.parts:
        print("  WARNING: tilelang is imported from site-packages; run the repository copy with PYTHONPATH=<repo> for source changes")
    msprof = shutil.which("msprof")
    print(f"  msprof  : {msprof or '<not found>'}")
    report.add("env", "msprof", "available" if msprof else "optional for static stages", msprof or "not found", "OK" if msprof else "SKIP")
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
    if shutil.which("msprof") is None and stage != "correct":
        print("  SKIP: msprof is required for timing stages")
        report.add(stage, "msprof", "available", "not found", "SKIP")
        return False
    return True


def stage_static(report: Report, args: argparse.Namespace, cores: list[int], out_dir: Path) -> None:
    """Verify policy operands on kernels with the largest selected grid."""
    print("\n== static: policy inside multi-block AscendC ==")
    src_dir = out_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    blocks = cores[-1]
    ws = args.reuse_mb[0] << 20

    cases = [("reuse", "load", name, reuse_probe(blocks, policy_value(name, "load"), ws, 1)) for name in args.policies]
    cases += [
        (
            "store",
            "store",
            name,
            store_probe(blocks, policy_value(args.store_load_policy, "load"), policy_value(name, "store"), ws, 1),
        )
        for name in args.store_policies
    ]
    for pattern, path, name, func in cases:
        expected = policy_value(name, path)
        source = tilelang.lower(func, target="ascend").kernel_source
        (src_dir / f"{pattern}_{path}_{name}_{blocks}b.cce").write_text(source)
        call, cast = STATIC_CALLS[path]
        actual = _call_operand(source, call, cast)
        status = "OK" if actual == expected else "MISMATCH"
        report.add("static", f"{pattern}/{path}/{name}/{blocks}b", expected, actual, status)
        print(f"  {pattern:<6} {path:<6} {name:<14} grid={blocks:<3} static_cast={actual} {status}")


def stage_correct(report: Report, args: argparse.Namespace, cores: list[int]) -> None:
    print("\n== correct: multi-block kernels ==")
    if not _require_device(report, "correct"):
        return
    import torch

    blocks = cores[-1]
    ws = min(args.reuse_mb[0] << 20, 1 << 20)
    try:
        # Generate on CPU: some CANN installations lack the dynamic-shape
        # StatelessNormal kernel required by ``torch.randn(device="npu")``.
        x = _random_bf16_tensor(ws // ELEM_BYTES, seed=0).to("npu")
    except Exception as err:  # noqa: BLE001 - report setup failures as correctness failures
        report.add("correct", "input/x", "CPU random -> NPU", f"{type(err).__name__}: {str(err).splitlines()[0]}", "FAIL")
        print(f"  input FAIL {type(err).__name__}: {str(err).splitlines()[0]}")
        return

    # This is the numerical check: every block's output must reproduce X.
    for name in args.store_policies:
        try:
            probe = store_probe(blocks, policy_value(args.store_load_policy, "load"), policy_value(name, "store"), ws, 1)
            kernel = tilelang.compile(probe, target="ascend", out_idx=None)
            out = torch.empty(blocks * ws // ELEM_BYTES, device="npu", dtype=torch.bfloat16)
            kernel(x, out)
            torch.npu.synchronize()
            # Compare on CPU to avoid depending on an NPU comparison kernel.
            ok = torch.equal(out.cpu().view(blocks, -1), x.cpu().unsqueeze(0).expand(blocks, -1))
            if not ok:
                raise AssertionError("store output differs from the replicated input")
        except Exception as err:  # noqa: BLE001 - retain all case results
            report.add("correct", f"store/{name}/{blocks}b", "bit-exact copy", f"{type(err).__name__}: {str(err).splitlines()[0]}", "FAIL")
            print(f"  store {name:<14} FAIL {type(err).__name__}: {str(err).splitlines()[0]}")
        else:
            report.add("correct", f"store/{name}/{blocks}b", "bit-exact copy", "match", "OK")
            print(f"  store {name:<14} {blocks}b OK (bit exact)")

    # The performance read probes have no output tensor.  Only claim launch and
    # completion here; the store probe above covers GM->UB->GM data correctness.
    try:
        stream_x = _random_bf16_tensor(blocks * ws // ELEM_BYTES, seed=1).to("npu")
    except Exception as err:  # noqa: BLE001 - report setup failures as correctness failures
        report.add("correct", "input/stream", "CPU random -> NPU", f"{type(err).__name__}: {str(err).splitlines()[0]}", "FAIL")
        print(f"  stream input FAIL {type(err).__name__}: {str(err).splitlines()[0]}")
        return
    for label, probe, tensors in (
        ("reuse", reuse_probe(blocks, 0, ws, args.passes), (x,)),
        ("stream", stream_probe(blocks, 0, blocks * ws)[0], (stream_x,)),
    ):
        try:
            kernel = tilelang.compile(probe, target="ascend", out_idx=None)
            kernel(*tensors)
            torch.npu.synchronize()
        except Exception as err:  # noqa: BLE001 - record, keep going
            actual = f"{type(err).__name__}: {str(err).splitlines()[0]}"
            report.add("correct", f"{label}/{blocks}b", "launch completes", actual, "FAIL", "read-only probe has no output")
            print(f"  {label}: {actual}")
        else:
            report.add("correct", f"{label}/{blocks}b", "launch completes", "OK", "OK", "launch-only; no numerical output")
            print(f"  {label:<6} {blocks}b launch OK (no numerical output)")


def _random_bf16_tensor(numel: int, seed: int):
    """Deterministic CPU random bf16 data; callers copy it to the NPU."""
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(numel, generator=generator, device="cpu").to(torch.bfloat16)


def _tensor(nbytes: int):
    import torch

    # Performance probes only move data; random initialization is unnecessary.
    return torch.empty(nbytes // ELEM_BYTES, device="npu", dtype=torch.bfloat16)


def _msprof_sample(run, args: argparse.Namespace) -> float:
    """Average target-kernel latency from one msprof capture."""
    import torch
    from tilelang.profiler.msprof import bench_with_msprof

    cache = torch.empty(args.flush_mb * 1024 * 1024 // 4, dtype=torch.int32, device="npu")
    value = float(bench_with_msprof(run, cache, args.repeat))
    del cache
    return value


def _event_sample(run, args: argparse.Namespace) -> float:
    """Average target-kernel latency measured by NPU events around each launch."""
    import torch
    from tilelang.profiler.msprof import get_msprof_cache_flush_kernel

    cache = torch.empty(args.flush_mb * 1024 * 1024 // 4, dtype=torch.int32, device="npu")
    flush_kernel = get_msprof_cache_flush_kernel(int(cache.numel()))
    flush_kernel(cache)
    torch.npu.synchronize()

    starts = [torch.npu.Event(enable_timing=True) for _ in range(args.repeat)]
    ends = [torch.npu.Event(enable_timing=True) for _ in range(args.repeat)]
    for start, end in zip(starts, ends):
        # Same-stream ordering makes the start event execute after the flush.
        flush_kernel(cache)
        start.record()
        run()
        end.record()
    torch.npu.synchronize()
    del cache
    return statistics.mean(start.elapsed_time(end) for start, end in zip(starts, ends))


def _measure(kernel, tensors, args: argparse.Namespace) -> Timing:
    import torch

    def run():
        return kernel(*tensors)

    backend = args.timing_backend
    used_backend = "msprof" if backend == "auto" else backend
    samples = []
    for _ in range(args.samples):
        run()
        torch.npu.synchronize()
        for _ in range(args.warmup):
            run()
        torch.npu.synchronize()

        if backend == "auto":
            if getattr(args, "_msprof_disabled", False):
                backend = used_backend = "event"
            else:
                try:
                    value = _msprof_sample(run, args)
                except RuntimeError as err:
                    if "No profiled kernels remain after excluding the msprof flush kernel" not in str(err):
                        raise
                    print("  WARNING: msprof captured no target-kernel records; using NPU events for all remaining cases")
                    args._msprof_disabled = True
                    backend = used_backend = "event"
        if backend == "msprof":
            value = _msprof_sample(run, args)
        elif backend == "event":
            value = _event_sample(run, args)
        else:
            raise RuntimeError(f"unsupported timing backend {backend!r}")

        value = float(value)
        if not math.isfinite(value) or value <= 0:
            raise RuntimeError(f"{used_backend} returned an invalid latency: {value!r} ms")
        samples.append(value)
    return Timing(statistics.median(samples), min(samples), max(samples), tuple(samples), used_backend)


def stage_scaling(report: Report, args: argparse.Namespace, cores: list[int]) -> None:
    """Fixed-total stream and fixed-shared-set reuse grid-size sweeps."""
    print("\n== scaling: aggregate bandwidth vs grid size ==")
    if not _require_device(report, "scaling"):
        return
    stream_total = args.stream_mb << 20
    reuse_ws = args.reuse_mb[-1] << 20
    stream_ctrl = policy_value(args.scaling_policy, "load")
    reuse_ctrl = policy_value(args.scaling_reuse_policy, "load")

    stream_x = _tensor(stream_total)
    reuse_x = _tensor(reuse_ws)
    print(f"  stream total={stream_total >> 20}MiB ({args.scaling_policy}), reuse ws={reuse_ws >> 20}MiB ({args.scaling_reuse_policy})")
    print(f"  efficiency is relative to the first selected grid size ({cores[0]}), not necessarily one block")
    print(f"  {'blocks':>6} {'stream us':>10} {'GB/s':>8} {'eff%':>6} {'reuse us':>10} {'GB/s':>8} {'eff%':>6}")

    base_gbps: dict[str, float] = {}
    for blocks in cores:
        stream_func, stream_bytes = stream_probe(blocks, stream_ctrl, stream_total)
        stream_k = tilelang.compile(stream_func, target="ascend", out_idx=None)
        s_timing = _measure(stream_k, (stream_x,), args)
        s_gbps = stream_bytes / (s_timing.median_ms * 1e6)

        reuse_k = tilelang.compile(reuse_probe(blocks, reuse_ctrl, reuse_ws, args.passes), target="ascend", out_idx=None)
        r_timing = _measure(reuse_k, (reuse_x,), args)
        reuse_bytes = blocks * args.passes * reuse_ws
        r_gbps = reuse_bytes / (r_timing.median_ms * 1e6)

        if not base_gbps:
            base_gbps.update(stream=s_gbps, reuse=r_gbps)
        s_eff = 100.0 * s_gbps / (blocks * base_gbps["stream"] / cores[0])
        r_eff = 100.0 * r_gbps / (blocks * base_gbps["reuse"] / cores[0])
        print(
            f"  {blocks:>6} {s_timing.median_ms * 1000:>10.1f} {s_gbps:>8.0f} {s_eff:>6.1f} "
            f"{r_timing.median_ms * 1000:>10.1f} {r_gbps:>8.0f} {r_eff:>6.1f}"
        )
        report.measure("scaling/stream", stream_bytes >> 20, blocks, args.scaling_policy, s_timing, stream_bytes, note=f"fixed total; baseline={cores[0]} blocks")
        report.measure("scaling/reuse", reuse_ws >> 20, blocks, args.scaling_reuse_policy, r_timing, reuse_bytes, note=f"shared set; baseline={cores[0]} blocks")


def stage_matrix(report: Report, args: argparse.Namespace, cores: list[int]) -> None:
    """Policy x grid size for both access patterns."""
    print("\n== matrix: policy x grid size ==")
    if not _require_device(report, "matrix"):
        return
    for pattern in args.patterns:
        sizes = args.reuse_mb if pattern == "reuse" else [args.stream_mb]
        for size in sizes:
            nbytes = size << 20
            tensors = (_tensor(nbytes),)
            print(f"\n  {pattern} {nbytes >> 20}MiB  rows=grid size, cols=policy")
            print(f"    {'blocks':>6} " + " ".join(f"{name:>22}" for name in args.policies) + "   (median us / logical GB/s)")
            for blocks in cores:
                cells = []
                for name in args.policies:
                    ctrl = policy_value(name, "load")
                    if pattern == "reuse":
                        kernel = tilelang.compile(reuse_probe(blocks, ctrl, nbytes, args.passes), target="ascend", out_idx=None)
                        logical = blocks * args.passes * nbytes
                    else:
                        probe, logical = stream_probe(blocks, ctrl, nbytes)
                        kernel = tilelang.compile(probe, target="ascend", out_idx=None)
                    timing = _measure(kernel, tensors, args)
                    gbps = logical / (timing.median_ms * 1e6)
                    report.measure(pattern, nbytes >> 20, blocks, name, timing, logical, note="matrix")
                    cells.append(f"{timing.median_ms * 1000:8.1f}/{gbps:7.0f}")
                print(f"    {blocks:>6} " + " ".join(f"{cell:>22}" for cell in cells))


def stage_store(report: Report, args: argparse.Namespace, cores: list[int]) -> None:
    """Combined read/write policy comparison; not an isolated store benchmark."""
    print("\n== store: combined read/write comparison ==")
    if not _require_device(report, "store"):
        return
    import torch

    blocks = cores[-1]
    ws = args.store_mb << 20
    x = _tensor(ws)
    out = torch.empty(blocks * ws // ELEM_BYTES, device="npu", dtype=torch.bfloat16)
    ld_ctrl = policy_value(args.store_load_policy, "load")

    read_only = tilelang.compile(reuse_probe(blocks, ld_ctrl, ws, args.passes), target="ascend", out_idx=None)
    ro_timing = _measure(read_only, (x,), args)
    moved = blocks * args.passes * ws
    ro_gbps = moved / (ro_timing.median_ms * 1e6)
    report.measure("store/read-only", ws >> 20, blocks, args.store_load_policy, ro_timing, moved, note="baseline; reads only")

    print(f"  {blocks} blocks, ws={ws >> 20}MiB, {args.passes} passes, load={args.store_load_policy}")
    print(f"  read-only baseline: {ro_timing.median_ms * 1000:.1f}us {ro_gbps:.0f}GB/s")
    print(f"  {'store policy':<16} {'us':>9} {'read GB/s':>10} {'write GB/s':>11} {'total GB/s':>11} {'time/base':>10}")
    for name in args.store_policies:
        probe = store_probe(blocks, ld_ctrl, policy_value(name, "store"), ws, args.passes)
        kernel = tilelang.compile(probe, target="ascend", out_idx=None)
        timing = _measure(kernel, (x, out), args)
        read_gbps = write_gbps = moved / (timing.median_ms * 1e6)
        total_gbps = 2 * moved / (timing.median_ms * 1e6)
        report.measure("store", ws >> 20, blocks, name, timing, moved, moved, note="logical reads + writes; writes repeat the same OUT slices")
        print(
            f"  {name:<16} {timing.median_ms * 1000:>9.1f} {read_gbps:>10.0f} {write_gbps:>11.0f} "
            f"{total_gbps:>11.0f} {timing.median_ms / ro_timing.median_ms:>9.2f}x"
        )


def stage_conclusions(report: Report) -> None:
    """Descriptive matrix/store comparisons; never turn a hypothesis into OK/FAIL."""
    print("\n== observations (matrix/store rows) ==")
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
            ratio = best_bypass["ms"] / best_cached["ms"]
            print(
                f"  reuse {size:g}MiB @{max_cores}b: fastest normal={best_cached['policy']} "
                f"{best_cached['ms'] * 1000:.1f}us, fastest notalloc={best_bypass['policy']} "
                f"{best_bypass['ms'] * 1000:.1f}us, time ratio={ratio:.2f}x"
            )
            report.add("summary", f"reuse/{size:g}MiB/@{max_cores}b", "descriptive ratio", f"{ratio:.2f}x", "OK", "not a hypothesis pass/fail check")

    stream = [row for row in report.metrics if row["pattern"] == "stream"]
    groups: dict[tuple[float, str], list[dict]] = {}
    for row in stream:
        groups.setdefault((row["size_mb"], row["policy"]), []).append(row)
    for (size, policy), rows in sorted(groups.items()):
        core_counts = {row["cores"] for row in rows}
        if len(core_counts) < 2:
            continue
        peak_row = max(rows, key=lambda row: row["gbps"])
        peak = peak_row["gbps"]
        sweep_limit = max(core_counts)
        if peak_row["cores"] == sweep_limit:
            print(
                f"  stream {size:g}MiB/{policy}: observed peak {peak:.0f}GB/s is at the sweep limit "
                f"({sweep_limit} blocks); no plateau established"
            )
            report.add(
                "summary",
                f"stream/{size:g}MiB/{policy}",
                "observed peak location",
                f"{sweep_limit} blocks/{peak:.0f}GB/s",
                "OK",
                "peak is at the sweep limit; saturation is not established",
            )
            continue
        reached = min(row["cores"] for row in rows if row["gbps"] >= 0.9 * peak)
        print(f"  stream {size:g}MiB/{policy}: observed peak {peak:.0f}GB/s at {peak_row['cores']} blocks; >=90% at {reached} blocks")
        report.add("summary", f"stream/{size:g}MiB/{policy}", "observed >=90% of own sweep peak", reached, "OK", "not proof of hardware saturation")

    store = [row for row in report.metrics if row["pattern"] == "store"]
    baseline = [row for row in report.metrics if row["pattern"] == "store/read-only"]
    if store and baseline:
        baseline_ms = min(row["ms"] for row in baseline)
        best_ms = min(row["ms"] for row in store)
        for row in sorted(store, key=lambda item: item["ms"]):
            relative = row["ms"] / best_ms
            added = row["ms"] - baseline_ms
            print(
                f"  store {row['size_mb']:g}MiB/{row['cores']}b/{row['policy']}: {row['ms'] * 1000:.1f}us, "
                f"{relative:.2f}x of fastest store, +{added * 1000:.1f}us over read-only"
            )
            report.add(
                "summary",
                f"store/{row['size_mb']:g}MiB/{row['cores']}b/{row['policy']}",
                "descriptive store comparison",
                f"{relative:.2f}x fastest; +{added * 1000:.1f}us over read-only",
                "OK",
                "combined read/write time; not isolated store latency",
            )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> list[int]:
    args.patterns = [p.strip() for p in args.patterns.split(",") if p.strip()]
    args.policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    args.store_policies = [p.strip() for p in args.store_policies.split(",") if p.strip()]
    try:
        args.reuse_mb = [int(v.strip()) for v in args.reuse_mb.split(",") if v.strip()]
        bad_patterns = [p for p in args.patterns if p not in ("reuse", "stream")]
        if bad_patterns:
            raise ValueError(f"unknown pattern(s): {bad_patterns}")
        if not args.policies or not args.store_policies or not args.reuse_mb:
            raise ValueError("policy lists and --reuse-mb must not be empty")
        if any(size <= 0 for size in args.reuse_mb) or args.stream_mb <= 0 or args.store_mb <= 0:
            raise ValueError("working-set sizes must be positive")
        if args.passes <= 0 or args.samples <= 0 or args.flush_mb <= 0:
            raise ValueError("--passes, --samples and --flush-mb must be positive")
        if args.warmup <= 0 or args.repeat <= 0:
            raise ValueError("--warmup and --repeat must be positive; automatic counts are disabled for this experiment")
        for name in args.policies + [args.scaling_policy, args.scaling_reuse_policy, args.store_load_policy]:
            policy_value(name, "load")
        for name in args.store_policies:
            policy_value(name, "store")
        cores = resolve_cores(args.cores)
        # Validate geometry without constructing PrimFuncs: selected stages may
        # not need stream/reuse kernels at all, and eager annotation resolution
        # must not happen during argument validation.
        for blocks in cores:
            _stream_shape(blocks, args.stream_mb << 20)
        for size in args.reuse_mb + [args.store_mb]:
            _tile_shape(size << 20)
    except ValueError as err:
        parser.error(str(err))
    return cores


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Multi-block L2 cache policy experiment.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--stage", default="all", help="comma list of env,static,correct,scaling,matrix,store or 'all'")
    parser.add_argument("--cores", default="auto", help="compile-time grid sizes: 'auto' or a comma list, e.g. 1,2,4,8,16,32")
    parser.add_argument("--policies", default="normal_lv,normal_pers,notalloc_clean", help="load-side policy names")
    parser.add_argument("--store-policies", default="normal_fv,notalloc_ci,wts_fv", help="store-side policy names")
    parser.add_argument("--scaling-policy", default="normal_fv", help="load policy for the stream scaling row")
    parser.add_argument("--scaling-reuse-policy", default="normal_pers", help="load policy for the reuse scaling row")
    parser.add_argument("--store-load-policy", default="normal_pers", help="load policy held fixed in the store stage")
    parser.add_argument("--patterns", default="reuse,stream", help="matrix patterns")
    parser.add_argument("--reuse-mb", default="8,32", help="shared working-set sizes in MiB")
    parser.add_argument("--stream-mb", type=int, default=512, help="total stream buffer size in MiB")
    parser.add_argument("--store-mb", type=int, default=8, help="shared working-set size for the store stage")
    parser.add_argument("--passes", type=int, default=4, help="reuse passes per block")
    parser.add_argument("--warmup", type=int, default=20, help="warmup launches before each timing sample")
    parser.add_argument("--repeat", type=int, default=30, help="profiled launches in each timing sample")
    parser.add_argument("--samples", type=int, default=3, help="independent complete timing samples per case")
    parser.add_argument(
        "--timing-backend",
        choices=("auto", "msprof", "event"),
        default="auto",
        help="auto falls back to NPU events for the whole run when msprof captures no target kernels",
    )
    parser.add_argument("--flush-mb", type=int, default=256, help="L2 flush buffer between msprof reps; raise it if L2 > 256 MiB")
    parser.add_argument("--quick", action="store_true", help="small smoke-run preset")
    parser.add_argument("--out-dir", type=Path, default=Path("l2_cache_multicore_out"))
    args = parser.parse_args()

    if args.quick:
        args.cores = "1,4"
        args.policies = "normal_pers,notalloc_clean"
        args.reuse_mb = "8"
        args.stream_mb = 64
        args.store_mb = 8
        args.passes = 2
        args.warmup, args.repeat, args.samples = 5, 10, 1

    cores = _validate_args(parser, args)
    all_stages = ("env", "static", "correct", "scaling", "matrix", "store")
    stages = list(all_stages) if args.stage == "all" else [s.strip() for s in args.stage.split(",") if s.strip()]
    unknown = [s for s in stages if s not in all_stages]
    if unknown or not stages:
        parser.error(f"unknown or empty stage(s): {unknown or args.stage!r}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = Report()

    print(f"grid sizes={cores} load policies={args.policies} store policies={args.store_policies} samples={args.samples}")
    if "env" in stages:
        stage_env(report)
    if "static" in stages:
        stage_static(report, args, cores, args.out_dir)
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
    return 1 if report.failures() else 0


if __name__ == "__main__":
    sys.exit(main())
