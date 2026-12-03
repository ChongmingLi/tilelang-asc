"""Dump the Ascend C code generated for every ``l2_cache_ctrl`` policy.

FlashMLA picks its KV-gather policy in ``examples/ascend/flashmla/kernel.py``::

    gather_cache_policy = "normal_lv" if not decode or cache_hint else "notalloc_clean"

and forwards it to the KV-gather ``T.copy`` calls as ``l2_cache_ctrl``.  The
policy is a compile-time constant: it is normalized to an integer at the Python
boundary and codegen emits ``static_cast<asc_load_l2_cache_mode>(N)`` for the
GM->UB gather path and ``static_cast<asc_store_l2_cache_mode>(N)`` for UB->GM
write-back.

This probe compiles the smallest kernel that exercises each DMA path once per
policy name, then reports the integer that ends up inside the generated Ascend
C call.  Default mode only lowers (no NPU, no bisheng, no torch); ``--jit``
additionally runs bisheng to produce the device binary, and ``--run`` executes
the kernel to check that the value is also accepted at run time.

Any host with a built tilelang::

    python examples/ascend/example_l2_cache_policy.py

Ascend host, full chain including bisheng + device execution::

    python examples/ascend/example_l2_cache_policy.py --jit --run
"""

import argparse
import re
import sys
from pathlib import Path

import tilelang

try:
    import tilelang.ascend.language as T
except ModuleNotFoundError as err:
    _pkg = Path(tilelang.__file__).resolve().parent
    _repo = next((p for p in Path(__file__).resolve().parents if (p / "tilelang" / "ascend").is_dir()), None)
    raise SystemExit(
        f"error: {err}\n\n"
        f"  imported tilelang : {_pkg}\n"
        f"  has ascend subdir : {(_pkg / 'ascend').is_dir()}\n"
        f"  repo with ascend  : {_repo}\n\n"
        "The interpreter resolved tilelang to a copy without the Ascend backend.\n"
        "Run the probe from the repository root so the local package wins:\n"
        "    cd <repo> && PYTHONPATH=. python examples/example_l2_cache_policy.py\n"
        "or\n"
        "    cd <repo> && python -m examples.example_l2_cache_policy\n"
        "Build/install the tree first if the native libs are missing:\n"
        "    USE_ASCEND=ON USE_CUDA=OFF python -m pip install -e . -v --no-build-isolation"
    ) from None

ROWS = 32
WIDTH = 512
DTYPE = "bfloat16"

# Mirrors tilelang/ascend/language/copy_op.py::_L2_CACHE_CTRL_MAP, split into
# the two hardware namespaces (same integer, different meaning per path).
# Values are lowercased on purpose: normalization is case-insensitive and
# FlashMLA passes lowercase names.
LOAD_POLICIES = [
    ("normal_fv", 0),
    ("normal_lv", 1),  # FlashMLA prefill gather / decode with cache_hint=1
    ("normal_pers", 2),
    ("normal_pref", 3),
    ("notalloc_keep", 4),
    ("notalloc_clean", 5),  # FlashMLA decode gather default
    ("notalloc_drop", 6),
    ("ids_fv", 8),
    ("ids_lv", 9),
    ("ids_pers", 10),
    ("ids_pref", 11),
    ("exclusiv_fv", 12),
    ("exclusiv_lv", 13),
    ("exclusiv_pers", 14),
    ("exclusiv_pref", 15),
    ("invalid", 16),
]

STORE_POLICIES = [
    ("normal_fv", 0),
    ("normal_lv", 1),
    ("normal_pers", 2),
    ("normal_red", 3),
    ("notalloc_ci", 4),  # path default for UB->GM stores is integer 4
    ("notalloc_pw", 5),
    ("notalloc_pi", 6),
    ("notalloc_red", 7),
    ("wbh_fv", 8),
    ("wbh_lv", 9),
    ("wbh_pers", 10),
    ("wbh_red", 11),
    ("wts_fv", 12),
    ("wts_lv", 13),
    ("wts_pers", 14),
    ("wts_red", 15),
]

_LOAD_CALL_RE = re.compile(r"asc_copy_gm2ub_align\([^;]*?(static_cast<asc_load_l2_cache_mode>\((\d+)\))")
_STORE_CALL_RE = re.compile(r"asc_copy_ub2gm_align\([^;]*?(static_cast<asc_store_l2_cache_mode>\((\d+)\))")


def make_probe(policy, path):
    """One GM->UB gather plus one UB->GM write-back, policy on `path` only.

    The policy field lives on the DMA instruction, not on the copy geometry, so
    a plain tile copy exposes exactly the same operand the FlashMLA strided
    gather emits.
    """
    if path not in ("load", "store"):
        raise ValueError(f"path must be 'load' or 'store', got {path!r}")

    @T.prim_func
    def main(
        KV: T.Tensor((ROWS, WIDTH), DTYPE),
        OUT: T.Tensor((ROWS, WIDTH), DTYPE),
    ):
        with T.Kernel(1):
            tile = T.alloc_shared((ROWS, WIDTH), DTYPE)
            if path == "load":
                T.copy(KV, tile, l2_cache_ctrl=policy)
                T.copy(tile, OUT)
            else:
                T.copy(KV, tile)
                T.copy(tile, OUT, l2_cache_ctrl=policy)

    return main


def emit_source(policy, path, *, jit, run):
    func = make_probe(policy, path)
    if not jit and not run:
        # Source-only path: lowering + Ascend C codegen, no bisheng, no device.
        return tilelang.lower(func, target="ascend").kernel_source

    kernel = tilelang.compile(func, target="ascend", out_idx=-1)
    source = kernel.get_kernel_source()
    if run:
        import torch

        try:
            import torch_npu  # noqa: F401  (registers the "npu" backend)
        except ImportError:
            pass
        kv = torch.randn((ROWS, WIDTH), device="npu").to(torch.bfloat16)
        torch.testing.assert_close(kernel(kv).cpu(), kv.cpu())
    return source


def probe(policies, path, *, jit, run, out_dir):
    call_re = _LOAD_CALL_RE if path == "load" else _STORE_CALL_RE
    failures = 0
    for policy, expected in policies:
        try:
            source = emit_source(policy, path, jit=jit, run=run)
        except Exception as err:  # noqa: BLE001 - report, keep sweeping
            detail = (str(err).strip().splitlines() or [""])[0]
            # Values past 15 cannot be encoded in the 4-bit instruction field,
            # so a rejection there is a finding, not a broken probe.
            out_of_range = expected > 15
            print(
                f"{path:<5} {policy:<14} expect={expected:<3} "
                f"{'REJECTED' if out_of_range else 'ERROR'}: "
                f"{type(err).__name__}: {detail}"
            )
            if not out_of_range:
                failures += 1
            continue
        (out_dir / f"{path}_{policy}.cpp").write_text(source)

        found = call_re.search(source)
        actual = int(found.group(2)) if found else None
        status = "OK" if actual == expected else f"MISMATCH (found {actual})"
        failures += status != "OK"
        print(
            f"{path:<5} {policy:<14} expect={expected:<3} "
            f"{found.group(1) if found else '<no static_cast found>':<50} {status}"
        )
    return failures


def main():
    parser = argparse.ArgumentParser(
        description="Dump the Ascend C generated for every l2_cache_ctrl policy.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--path", choices=["load", "store", "both"], default="both", help="DMA path to probe (default: both)")
    parser.add_argument("--jit", action="store_true", help="compile the device binary with bisheng (needs CANN)")
    parser.add_argument("--run", action="store_true", help="execute the kernel and check the identity copy (needs an NPU)")
    parser.add_argument("--out-dir", type=Path, default=Path("l2_cache_policy_src"), help="directory for the generated sources")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    targets = ["load", "store"] if args.path == "both" else [args.path]

    failures = 0
    for path in targets:
        print(f"\n=== {path.upper()} path ({'GM->UB gather' if path == 'load' else 'UB->GM write-back'}) ===")
        failures += probe(
            LOAD_POLICIES if path == "load" else STORE_POLICIES,
            path,
            jit=args.jit,
            run=args.run,
            out_dir=args.out_dir,
        )

    print(f"\nGenerated sources written to {args.out_dir.resolve()}")
    print(
        "Reminder: dav-3510 only defines LD {0,1,2,4,5,6} and ST {0,1,2,4,12}.\n"
        "The other in-range names still reach the C source as raw static_cast "
        "operands; out-of-range ones (LD 16) may be rejected before codegen, "
        "which is reported as REJECTED instead of failing the sweep."
    )
    if failures:
        print(f"\n{failures} policy/path combination(s) did not match the Python map")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
