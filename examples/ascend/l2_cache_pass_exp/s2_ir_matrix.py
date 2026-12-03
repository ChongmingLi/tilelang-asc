"""Stage 2: TIR feature matrix of the AutoL2Cache pass (no NPU needed).

For every kernel the script runs the real pipeline prefix, then the pass with
a chosen configuration, and compares the ``l2_cache_ctrl_auto`` values of all
semantic copies with the expectation. Expected values are written as
``{mode: count}`` over the sites that received a mode; every other site must
keep its default (no annotation).

Small synthetic kernels use a 4 KiB L2 (bypass from 1 KiB, as the unit tests
do) so that the classification is tested independently of the threshold.
Kernels marked "default" run with the real dav-3510 profile (bypass from
32 MiB) and therefore also test the footprint arithmetic.

    python examples/ascend/l2_cache_pass_exp/s2_ir_matrix.py --out-dir l2_cache_pass_exp_out
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import l2exp_kernels as K  # noqa: E402
from l2exp_common import OTHER_ARCH, REASON_KEY, Report, copy_annotations, finish, run_pass, snapshot_before_l2_pass  # noqa: E402

SMALL_L2 = 4096  # bypass from 1 KiB

# name, builder, l2_bytes (None = dav-3510 default), {mode: count} by default,
# {mode: count} with tl.auto_l2_cache_experimental (None = not checked), note.
CASES = [
    ("stream_load", lambda: K.stream_load(32, K.TILE_BYTES, 4), SMALL_L2, {4: 1}, {4: 1}, "each core reads its own slice once"),
    ("stream_load_below_threshold", lambda: K.stream_load(1, 512, 1), SMALL_L2, {}, None, "512 B < 1 KiB threshold"),
    ("stream_load_at_default_threshold", lambda: K.stream_load(32, K.TILE_BYTES, 32), None, {4: 1}, None, "32 MiB footprint == threshold -> bypass"),
    ("stream_load_just_below_default_threshold", lambda: K.stream_load(32, K.TILE_BYTES, 31), None, {}, None, "31 MiB footprint < threshold -> default"),
    ("shared_across_blocks", lambda: K.shared_load(), SMALL_L2, {}, {1: 1}, "every core reads the same tile"),
    ("reuse_within_block", lambda: K.reuse_load(), SMALL_L2, {}, {}, "one core re-reads its tile"),
    ("scalar_index_inlined", lambda: K.scalar_index_load(), SMALL_L2, {4: 1}, None, "index cell holds bx*tile on every iteration"),
    ("scalar_index_loop_carried", lambda: K.scalar_index_load(loop_carried=True), SMALL_L2, {}, None, "index cell is updated inside the loop"),
    ("conditional_copy", lambda: K.conditional_load(), SMALL_L2, {}, None, "copy under a runtime if: footprint unknown"),
    ("load_then_store", lambda: K.copy_out(32, K.TILE_BYTES, 1), SMALL_L2, {4: 1}, {4: 1}, "streaming X load; OUT store touched once"),
    ("store_then_read", lambda: K.store_then_read(32, K.TILE_BYTES, 1), SMALL_L2, {4: 1}, {4: 1, 1: 1}, "C is stored and read back; experimental gives the store mode 1"),
    ("user_hint_wins", lambda: K.stream_load(32, K.TILE_BYTES, 4, ctrl=2), SMALL_L2, {}, None, "l2_cache_ctrl=2: no auto annotation"),
    ("small_gemm_default_profile", lambda: K.small_gemm(), None, {}, {}, "8 KiB inputs stay below 32 MiB"),
    ("block_private_gemm", lambda: K.block_private_gemm(), None, {4: 1}, {4: 1, 1: 1}, "A streams (32 MiB, GM->L1); B shared; C stored once"),
    ("block_shared_gemm", lambda: K.block_shared_gemm(), None, {}, {1: 2}, "X and W shared across cores (GM->L1)"),
    ("dynamic_shape_stream", lambda: K.stream_load(32, K.TILE_BYTES, symbolic_iters="ITERS"), None, {}, None, "symbolic trip count: footprint lower bound is unknown (-1)"),
    ("vecadd_256MiB_inputs", lambda: K.vecadd(2**26), None, {4: 2}, {4: 2}, "A and B stream once each; C stored once"),
    ("rmsnorm_128MiB_input", lambda: K.rmsnorm(8192, 4096), None, {4: 1}, {4: 1, 1: 1}, "X streams; W shared; Y/RSTD stored once"),
    ("persistent_gemm_4096", lambda: K.gemm(2048, 2048, 2048), None, {}, {1: 2}, "X and W tiles shared across cores; C stored once"),
]


def modes_of(mod):
    return Counter(row["auto"] for row in copy_annotations(mod) if row["auto"] is not None)


def same_mod(a, b):
    from tilelang import tvm

    try:
        tvm.ir.assert_structural_equal(a, b)
        return True
    except Exception:  # noqa: BLE001 - assert_structural_equal raises on a mismatch
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("l2_cache_pass_exp_out"))
    parser.add_argument("--only", default="", help="comma list of case names (default: all)")
    args = parser.parse_args()
    report = Report("s2_ir_matrix")
    print("== S2 TIR feature matrix ==")
    wanted = {name.strip() for name in args.only.split(",") if name.strip()}

    for name, build, l2_bytes, expected, experimental, note in CASES:
        if wanted and name not in wanted:
            continue
        print(f"\n-- {name}: {note}")
        flags = {} if l2_bytes is None else {"l2_bytes": l2_bytes}
        try:
            before = snapshot_before_l2_pass(build())
            after = run_pass(before, **flags)
            report.check(f"{name}/auto_modes", dict(expected), dict(modes_of(after)))
            rows = copy_annotations(after)
            report.check(f"{name}/no_reason_annotation_without_verbose", True, all(row["reason"] is None for row in rows))

            if name == "user_hint_wins":
                report.check(f"{name}/user_annotation", {2}, set(row["user"] for row in rows))

            if experimental is not None:
                after_exp = run_pass(before, experimental=True, **flags)
                report.check(f"{name}/experimental_modes", dict(experimental), dict(modes_of(after_exp)))

            verbose = run_pass(before, verbose=True, **flags)
            vrows = copy_annotations(verbose)
            gm_rows = [row for row in vrows if row["gm"]]
            report.check(f"{name}/verbose_reason_on_every_gm_site", True, bool(gm_rows) and all(row["reason"] for row in gm_rows), "; ".join(str(r["reason"]) for r in gm_rows))
            report.check(f"{name}/verbose_keeps_modes", dict(modes_of(after)), dict(modes_of(verbose)))

            if name in ("stream_load", "block_private_gemm", "vecadd_256MiB_inputs"):
                report.check(f"{name}/idempotent", True, same_mod(run_pass(after, **flags), after))
                report.check(f"{name}/disabled_is_noop", True, same_mod(run_pass(before, enabled=False, **flags), before))
                report.check(f"{name}/omitted_enable_key_is_noop", True, same_mod(run_pass(before, enabled=None, **flags), before))
                report.check(f"{name}/unsupported_arch_is_noop", True, same_mod(run_pass(before, arch=OTHER_ARCH, **flags), before))
        except Exception as err:  # noqa: BLE001 - one bad kernel must not stop the matrix
            report.error(name, err)

    report.extra["reason_key"] = REASON_KEY
    return finish(report, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
