"""Stage 4: device correctness with the pass off / on / experimental (needs NPU).

Every kernel is compiled three times (off, on, on + experimental) and run on
the same inputs. The three outputs must be bitwise identical to each other,
because the pass may only change the L2 operand of DMA copies, and each must
match its reference. A DMA whose auto-selected mode were illegal would fault
or corrupt data here.

    python examples/ascend/l2_cache_pass_exp/s4_device_correctness.py --out-dir l2_cache_pass_exp_out
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import l2exp_kernels as K  # noqa: E402
from l2exp_common import Report, compile_kernel, finish  # noqa: E402

BF16 = K.BF16
MODES = ("off", "on", "experimental")


def randn(torch, shape, dtype):
    return torch.randn(*shape, device="npu").to(getattr(torch, dtype))


def empty(torch, shape, dtype="float32"):
    return torch.empty(shape, dtype=getattr(torch, dtype), device="npu")


# A case is (name, kernel builder, make(torch) -> (make_args, ref_by_position),
#            tolerance, exact). ``make_args`` returns the full argument list with
# the same inputs and freshly allocated outputs on every call; ``ref_by_position``
# maps an output argument position to its reference tensor. ``exact`` asks for a
# bitwise match instead of a tolerance match.
def all_cases(torch):
    """Return lazy cases so --only does not allocate every large input."""

    def copy_case(n_tiles):
        def make():
            n = 32 * n_tiles * K.tile_elems(K.TILE_BYTES, BF16)
            x = randn(torch, (n,), BF16)
            return (lambda: [x, torch.empty_like(x)]), {1: x}

        return make

    def vecadd_case():
        def make():
            n = 2**26
            a, b = randn(torch, (n,), "float32"), randn(torch, (n,), "float32")
            return (lambda: [a, b, empty(torch, (n,))]), {2: a + b}

        return make

    def rmsnorm_case():
        def make():
            batch, d = 8192, 4096
            x2 = randn(torch, (batch, d), "float32")
            w = randn(torch, (d,), "float32")
            rstd = torch.rsqrt(x2.square().mean(-1) + 1e-6)
            args = lambda: [  # noqa: E731
                x2.flatten(),
                empty(torch, (batch * d,)),
                w,
                empty(torch, (batch,)),
                1e-6,
            ]
            return args, {1: (x2 * rstd.unsqueeze(-1) * w).flatten(), 3: rstd}

        return make

    def private_gemm_case():
        def make():
            blocks, m, n, k = 32, 128, 128, 4096
            a = randn(torch, (blocks * m, k), BF16)
            b = randn(torch, (n, k), BF16)
            ref = torch.einsum("bmk,nk->bmn", a.float().view(blocks, m, k), b.float()).reshape(blocks * m, n)
            return (lambda: [a, b, empty(torch, (blocks * m, n))]), {2: ref}

        return make

    def shared_gemm_case():
        def make():
            blocks, m, n, k = 32, 128, 128, 4096
            x = randn(torch, (m, k), BF16)
            w = randn(torch, (n, k), BF16)
            ref = (x.float() @ w.float().T).unsqueeze(0).expand(blocks, m, n).reshape(blocks * m, n)
            return (lambda: [x, w, empty(torch, (blocks * m, n))]), {2: ref}

        return make

    def gemm_case():
        def make():
            m = k = n = 2048
            a = randn(torch, (m, k), BF16)
            b = randn(torch, (n, k), BF16)
            return (lambda: [a, b, empty(torch, (m, n))]), {2: a.float() @ b.float().T}

        return make

    def stream_case():
        def make():
            n = 32 * 64 * K.tile_elems(K.TILE_BYTES, BF16)
            x = randn(torch, (n,), BF16)
            return (lambda: [x]), {}

        return make

    return [
        ("copy_out_64MiB", lambda: K.copy_out(32, K.TILE_BYTES, 64), copy_case(64), 0.0, True),
        ("store_then_read_64MiB", lambda: K.store_then_read(32, K.TILE_BYTES, 64), copy_case(64), 0.0, True),
        ("vecadd_2^26", lambda: K.vecadd(2**26), vecadd_case(), 1e-5, False),
        ("rmsnorm_8192x4096", lambda: K.rmsnorm(8192, 4096), rmsnorm_case(), 1e-3, False),
        ("block_private_gemm", K.block_private_gemm, private_gemm_case(), 2e-2, False),
        ("block_shared_gemm", K.block_shared_gemm, shared_gemm_case(), 2e-2, False),
        ("persistent_gemm_2048", lambda: K.gemm(2048, 2048, 2048), gemm_case(), 1e-2, False),
        ("stream_load_64MiB_no_output", lambda: K.stream_load(32, K.TILE_BYTES, 64), stream_case(), 0.0, True),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("l2_cache_pass_exp_out"))
    parser.add_argument("--only", default="", help="comma list of case names (default: all)")
    args = parser.parse_args()
    report = Report("s4_device_correctness")
    print("== S4 device correctness ==")
    try:
        import torch
        import torch_npu  # noqa: F401

        assert torch.npu.is_available(), "no NPU visible"
        torch.manual_seed(0)
    except Exception as err:  # noqa: BLE001
        report.skipped("device", f"{type(err).__name__}: {err}")
        return finish(report, args.out_dir)

    wanted = {name.strip() for name in args.only.split(",") if name.strip()}
    for name, build, make_case, tol, exact in all_cases(torch):
        if wanted and name not in wanted:
            continue
        print(f"\n-- {name}")
        try:
            make_args, ref = make_case()
            results = {}
            for mode in MODES:
                kernel = compile_kernel(build(), enabled=mode != "off", experimental=mode == "experimental")
                run_args = make_args()
                kernel(*run_args)
                torch.npu.synchronize()
                results[mode] = run_args
        except Exception as err:  # noqa: BLE001
            report.error(name, err)
            continue
        positions = sorted(ref) if ref else [0]
        for pos in positions:
            label = f"arg{pos}"
            base = results["off"][pos]
            for mode in MODES[1:]:
                same = torch.equal(base, results[mode][pos])
                report.check(f"{name}/{label}/bitwise_equal_{mode}_vs_off", True, same)
            for mode in MODES:
                out = results[mode][pos]
                if pos not in ref:
                    report.add(f"{name}/{mode}/launch_succeeded", True, True, "OK")
                    continue
                expected = ref[pos]
                if exact:
                    ok, detail = torch.equal(out, expected), "bitwise"
                else:
                    ok, detail = torch.allclose(out, expected, rtol=tol, atol=tol), f"max_abs_diff={float((out - expected).abs().max()):.3g}"
                report.check(f"{name}/{label}/{mode}_matches_reference", True, ok, "bitwise" if exact else f"allclose(rtol=atol={tol}), {detail}")
    return finish(report, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
