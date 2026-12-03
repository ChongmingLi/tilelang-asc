"""Stage 3: lowering and codegen operands of the pass (bisheng needed, no NPU).

For every kernel the script builds three variants through the real
``tilelang.compile`` pipeline (pass off, pass on, pass on + experimental) and
reads the L2 operand of every DMA call from

* the lowered device TIR (builtin argument 8 / 5 / 4 / 7), and
* the generated AscendC source (``static_cast<asc_*_l2_cache_mode>(N)``).

Off-variant operands normally equal the path defaults (gm2ub 0, ub2gm 4,
gm2l1 0, l0c2gm 0); explicit user hints and dual_copy's UB->GM default 0 are
checked separately. The on-variant expectations are written per path as
``{mode: count}``. A case may additionally require the generated source to be
byte-identical to the off-variant.

    python examples/ascend/l2_cache_pass_exp/s3_codegen.py --out-dir l2_cache_pass_exp_out
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import l2exp_kernels as K  # noqa: E402
from l2exp_common import LOAD_CAST, PATH_DEFAULT, Report, STORE_CAST, compile_kernel, finish, l2_config, lowered_operands, source_operands  # noqa: E402

# name, builder, {path: {mode: count}} with the pass on, {path: {mode: count}}
# with the pass on + experimental (None = skip), source must equal the off build.
CASES = [
    ("stream_64MiB", lambda: K.stream_load(32, K.TILE_BYTES, 64), {"gm2ub": {4: 1}}, None, False),
    ("stream_16MiB_below_threshold", lambda: K.stream_load(32, K.TILE_BYTES, 16), {"gm2ub": {0: 1}}, None, True),
    ("shared_64MiB", lambda: K.shared_load(32, K.TILE_BYTES, 64), {"gm2ub": {0: 1}}, {"gm2ub": {1: 1}}, True),
    ("copy_out_64MiB", lambda: K.copy_out(32, K.TILE_BYTES, 64), {"gm2ub": {4: 1}, "ub2gm": {4: 1}}, None, False),
    ("store_then_read_64MiB", lambda: K.store_then_read(32, K.TILE_BYTES, 64), {"gm2ub": {0: 1, 4: 1}, "ub2gm": {4: 1}}, {"gm2ub": {0: 1, 4: 1}, "ub2gm": {1: 1}}, False),
    ("block_private_gemm", lambda: K.block_private_gemm(), {"gm2l1": {0: 1, 4: 1}, "l0c2gm": {0: 1}}, {"gm2l1": {1: 1, 4: 1}, "l0c2gm": {0: 1}}, False),
    ("block_shared_gemm", lambda: K.block_shared_gemm(), {"gm2l1": {0: 2}, "l0c2gm": {0: 1}}, {"gm2l1": {1: 2}, "l0c2gm": {0: 1}}, True),
    ("user_hint_2", lambda: K.stream_load(32, K.TILE_BYTES, 64, ctrl=2), {"gm2ub": {2: 1}}, None, True),
    ("vecadd_256MiB", lambda: K.vecadd(2**26), {"gm2ub": {4: 2}, "ub2gm": {4: 1}}, None, False),
    ("persistent_gemm_2048", lambda: K.gemm(2048, 2048, 2048), None, None, True),
]

CAST_OF = {"gm2ub": "asc_load_l2_cache_mode", "ub2gm": "asc_store_l2_cache_mode", "gm2l1": "asc_load_l2_cache_mode", "l0c2gm": "asc_store_l2_cache_mode"}
# T.dual_copy explicitly supplies UB->GM mode 0, unlike ordinary T.copy's 4.
OFF_DEFAULT_OVERRIDES = {
    "user_hint_2": {"gm2ub": 2},
    "persistent_gemm_2048": {"ub2gm": 0},
}


def count(values):
    return dict(Counter(values))


def lowered(func, target="ascend", **flags):
    from tilelang import tvm

    with tvm.transform.PassContext(config=l2_config(**flags)):
        return lowered_operands(func, target=target, return_ir=True)


def compact(ops):
    return {path: count(values) for path, values in ops.items() if values}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("l2_cache_pass_exp_out"))
    parser.add_argument("--only", default="", help="comma list of case names (default: all)")
    args = parser.parse_args()
    report = Report("s3_codegen")
    print("== S3 lowering / codegen operands ==")
    wanted = {name.strip() for name in args.only.split(",") if name.strip()}
    report.extra["path_defaults"] = PATH_DEFAULT

    for name, build, expected, experimental, identical in CASES:
        if wanted and name not in wanted:
            continue
        print(f"\n-- {name}")
        try:
            func = build()
            ir_dir = args.out_dir / "ir" / name
            src_dir = args.out_dir / "sources" / name
            ir_dir.mkdir(parents=True, exist_ok=True)
            src_dir.mkdir(parents=True, exist_ok=True)

            off_ops, off_ir = lowered(func, enabled=False)
            (ir_dir / "off.tir").write_text(off_ir, encoding="utf-8")
            off_src = compile_kernel(func, enabled=False).get_kernel_source()
            (src_dir / "off.cce").write_text(off_src, encoding="utf-8")

            off_default = {**PATH_DEFAULT, **OFF_DEFAULT_OVERRIDES.get(name, {})}
            bad = {p: v for p, v in off_ops.items() if any(mode != off_default[p] for mode in v)}
            report.check(f"{name}/off_lowered_operands_are_expected", {}, bad, str(compact(off_ops)))

            def variant(label, expected_ops, expect_identical):
                ops, device_ir = lowered(func, enabled=True, experimental=label == "experimental")
                (ir_dir / f"{label}.tir").write_text(device_ir, encoding="utf-8")
                src = compile_kernel(func, enabled=True, experimental=label == "experimental").get_kernel_source()
                (src_dir / f"{label}.cce").write_text(src, encoding="utf-8")
                casts = source_operands(src)
                expected_lowered = compact(off_ops) if expected_ops is None else expected_ops
                report.check(f"{name}/{label}/lowered_operands", expected_lowered, compact(ops))
                if expected_ops is not None:
                    # Codegen may emit one source call per TIR call or share a
                    # helper, so only the set of distinct operands is compared.
                    for cast in (LOAD_CAST, STORE_CAST):
                        want = sorted({mode for path, modes in expected_ops.items() if CAST_OF[path] == cast for mode in modes})
                        report.check(f"{name}/{label}/source_operand_set[{cast}]", want, sorted(set(casts[cast])))
                same = src == off_src
                report.check(f"{name}/{label}/source_identical_to_off", expect_identical, same)
                report.extra.setdefault("sources", {})[f"{name}/{label}"] = {
                    "lowered": compact(ops),
                    "casts": {cast: count(vals) for cast, vals in casts.items() if vals},
                    "identical_to_off": same,
                    "ir": str(ir_dir / f"{label}.tir"),
                    "cce": str(src_dir / f"{label}.cce"),
                }
                return src

            variant("on", expected, identical)
            if experimental is not None:
                variant("experimental", experimental, False)

            if name == "stream_64MiB":
                # The flags must reach the pass through tilelang.compile as well.
                disabled = compile_kernel(func, enabled=False).get_kernel_source()
                report.check(f"{name}/disabled_equals_off", True, disabled == off_src)
                default_off = compile_kernel(func, enabled=None).get_kernel_source()
                report.check(f"{name}/omitted_enable_key_defaults_to_off", True, default_off == off_src)
                # Check the arch gate before vendor compilation: an A5 toolchain
                # need not support emitting a dav-c220 binary.
                other_ops, other_ir = lowered(func, target={"kind": "ascend", "arch": "dav-c220"}, enabled=True)
                (ir_dir / "unsupported_dav-c220.tir").write_text(other_ir, encoding="utf-8")
                report.check(f"{name}/unsupported_arch_lowered_equals_off", compact(off_ops), compact(other_ops))
        except Exception as err:  # noqa: BLE001
            report.error(name, err)

    return finish(report, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
