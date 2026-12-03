"""Kernels used by the AutoL2Cache experiments.

Every builder returns a frontend ``@T.prim_func`` so the kernels go through
the same pipeline prefix (layout inference, OOB padding, ...) as a real
compile before the pass sees them. The docstring of each builder states the
access pattern it is meant to produce; the expected verdicts live in the
stage scripts.
"""

from __future__ import annotations

import functools

from l2exp_common import add_repo_to_path

add_repo_to_path()

import tilelang  # noqa: E402,F401
import tilelang.ascend.language as T  # noqa: E402

BF16 = "bfloat16"
TILE_BYTES = 32 * 1024  # one 32 KiB GM<->UB tile, the size earlier probes used.


def frontend_target(build):
    """Run a kernel builder inside the Ascend target context.

    tilelang.jit enters the target context before it runs a kernel function;
    builders called directly must do the same, because frontend constructs
    such as T.SimtVF read the current target and raise
    "Target context required" without it.
    """

    @functools.wraps(build)
    def wrapper(*args, **kwargs):
        from tilelang import tvm

        with tvm.target.Target("ascend"):
            return build(*args, **kwargs)

    return wrapper


def elem_bytes(dtype):
    return {"bfloat16": 2, "float16": 2, "float32": 4}[dtype]


def tile_elems(tile_bytes, dtype):
    elems = tile_bytes // elem_bytes(dtype)
    if elems * elem_bytes(dtype) != tile_bytes:
        raise ValueError(f"{tile_bytes} B is not a whole number of {dtype} elements")
    return elems


# ---------------------------------------------------------------------------
# GM -> UB loads
# ---------------------------------------------------------------------------


@frontend_target
def stream_load(blocks=32, tile_bytes=TILE_BYTES, iters=1, dtype=BF16, ctrl=None, symbolic_iters=None):
    """Each core reads its own disjoint slice exactly once: a one-pass stream.

    ``ctrl`` adds an explicit user hint; ``symbolic_iters`` makes the trip
    count a symbolic variable (dynamic shape). Footprint = blocks * iters * tile_bytes.
    """
    tile = tile_elems(tile_bytes, dtype)
    trips = iters if symbolic_iters is None else T.symbolic(symbolic_iters)

    # Annotation extents may only use names the body also uses: the eager
    # frontend resolves closure variables through the function's free
    # variables, which annotation-only names are not part of on Python >= 3.14.
    @T.prim_func
    def main(X: T.Tensor((blocks * tile * trips,), dtype)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), dtype)
            for it in T.serial(trips):
                begin = (bx * trips + it) * tile
                T.copy(X[begin : begin + tile], ub, l2_cache_ctrl=ctrl)

    return main


@frontend_target
def shared_load(blocks=32, tile_bytes=TILE_BYTES, iters=4, dtype=BF16):
    """Every core reads the same tile: bytes are shared across blocks."""

    @T.prim_func
    def main(X: T.Tensor((tile_elems(tile_bytes, dtype),), dtype)):
        with T.Kernel(blocks):
            ub = T.alloc_shared((tile_elems(tile_bytes, dtype),), dtype)
            for _ in T.serial(iters):
                T.copy(X, ub)

    return main


@frontend_target
def reuse_load(blocks=32, tile_bytes=TILE_BYTES, iters=4, dtype=BF16):
    """One core re-reads its own tile ``iters`` times: reuse inside a block."""
    tile = tile_elems(tile_bytes, dtype)

    @T.prim_func
    def main(X: T.Tensor((blocks * tile,), dtype)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), dtype)
            for _ in T.serial(iters):
                begin = bx * tile
                T.copy(X[begin : begin + tile], ub)

    return main


@frontend_target
def scalar_index_load(blocks=32, tile_bytes=TILE_BYTES, dtype=BF16, loop_carried=False):
    """The GM index comes from a scalar cell.

    loop_carried=False: the kernel copies the block's own tile once, from a
    cell holding ``bx * tile``, so the pass may inline it. loop_carried=True:
    the cell is updated inside the loop, so the index is state the pass must
    not trust. The trip count is the scalar argument ``trips`` (at most 64):
    with a constant trip count the loop could be unrolled before the pass
    sees the kernel, which turns every index into a constant and hides the
    loop-carried read.
    """
    tile = tile_elems(tile_bytes, dtype)

    # 64 is the largest trip count the caller may pass; a literal keeps the
    # annotation free of names the body does not use.
    @T.prim_func
    def main(X: T.Tensor((blocks * tile * 64,), dtype), trips: T.int32):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), dtype)
            idx = T.alloc_var("int32")
            if loop_carried:
                idx = 0
                for _ in T.serial(trips):
                    begin = idx
                    T.copy(X[begin : begin + tile], ub)
                    idx = idx + tile
            else:
                idx = bx * tile
                T.copy(X[idx : idx + tile], ub)

    return main


@frontend_target
def conditional_load(blocks=32, tile_bytes=TILE_BYTES, iters=4, dtype=BF16):
    """The copy sits under a runtime ``if``: its execution count is unknown."""
    tile = tile_elems(tile_bytes, dtype)

    @T.prim_func
    def main(X: T.Tensor((blocks * tile * iters,), dtype), flag: T.int32):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), dtype)
            for it in T.serial(iters):
                begin = (bx * iters + it) * tile
                if flag > 0:
                    T.copy(X[begin : begin + tile], ub)

    return main


# ---------------------------------------------------------------------------
# Loads + stores
# ---------------------------------------------------------------------------


@frontend_target
def copy_out(blocks=32, tile_bytes=TILE_BYTES, iters=1, dtype=BF16, store_ctrl=None):
    """Streaming X load plus a UB->GM store that nothing else touches."""
    tile = tile_elems(tile_bytes, dtype)

    @T.prim_func
    def main(
        X: T.Tensor((blocks * tile * iters,), dtype),
        OUT: T.Tensor((blocks * tile * iters,), dtype),
    ):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), dtype)
            for it in T.serial(iters):
                begin = (bx * iters + it) * tile
                T.copy(X[begin : begin + tile], ub)
                T.copy(ub, OUT[begin : begin + tile], l2_cache_ctrl=store_ctrl)

    return main


@frontend_target
def store_then_read(blocks=32, tile_bytes=TILE_BYTES, iters=1, dtype=BF16):
    """Stores to C and reads the same bytes back inside one kernel."""
    tile = tile_elems(tile_bytes, dtype)

    @T.prim_func
    def main(
        X: T.Tensor((blocks * tile * iters,), dtype),
        C: T.Tensor((blocks * tile * iters,), dtype),
    ):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), dtype)
            ub2 = T.alloc_shared((tile,), dtype)
            for it in T.serial(iters):
                begin = (bx * iters + it) * tile
                T.copy(X[begin : begin + tile], ub)
                T.copy(ub, C[begin : begin + tile])
                T.copy(C[begin : begin + tile], ub2)

    return main


# ---------------------------------------------------------------------------
# Cube paths: GM -> L1 loads and L0C -> GM stores
# ---------------------------------------------------------------------------


@frontend_target
def small_gemm():
    """One 64^3 bf16 GEMM on one core (8 KiB per input): everything is below
    the default threshold, so no site may change."""

    @T.prim_func
    def main(
        A: T.Tensor((64, 64), BF16),
        B: T.Tensor((64, 64), BF16),
        C: T.Tensor((64, 64), "float32"),
    ):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((64, 64), BF16)
            b_l1 = T.alloc_l1((64, 64), BF16)
            c_l0c = T.alloc_l0c((64, 64), "float32")
            T.copy(A, a_l1)
            T.copy(B, b_l1)
            T.gemm(a_l1, b_l1, c_l0c, transpose_B=True, clear_accum=True)
            T.copy(c_l0c, C)

    return main


@frontend_target
def block_private_gemm(blocks=32, M=128, N=128, K=4096, dtype=BF16, tile_k=128):
    """C[b] = A[b] @ B.T. A rows are private to each core (a one-pass stream,
    blocks*M*K*2 bytes in total); the same B is read by every core (shared
    across blocks); each core stores its own C rows."""
    KT = K // tile_k

    @T.prim_func
    def main(
        A: T.Tensor((blocks * M, KT * tile_k), dtype),
        B: T.Tensor((N, KT * tile_k), dtype),
        C: T.Tensor((blocks * M, N), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            a_l1 = T.alloc_l1((M, tile_k), dtype)
            b_l1 = T.alloc_l1((N, tile_k), dtype)
            c_l0c = T.alloc_l0c((M, N), "float32")
            for kt in T.serial(KT):
                T.copy(A[bx * M : (bx + 1) * M, kt * tile_k : (kt + 1) * tile_k], a_l1)
                T.copy(B[0:N, kt * tile_k : (kt + 1) * tile_k], b_l1)
                T.gemm(a_l1, b_l1, c_l0c, transpose_B=True, clear_accum=kt == 0)
            T.copy(c_l0c, C[bx * M : (bx + 1) * M, 0:N])

    return main


@frontend_target
def block_shared_gemm(blocks=32, M=128, N=128, K=4096, dtype=BF16, tile_k=128):
    """Every core computes the same X @ W.T: both inputs are shared across blocks."""
    KT = K // tile_k

    @T.prim_func
    def main(
        X: T.Tensor((M, KT * tile_k), dtype),
        W: T.Tensor((N, KT * tile_k), dtype),
        C: T.Tensor((blocks * M, N), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            a_l1 = T.alloc_l1((M, tile_k), dtype)
            b_l1 = T.alloc_l1((N, tile_k), dtype)
            c_l0c = T.alloc_l0c((M, N), "float32")
            for kt in T.serial(KT):
                T.copy(X[0:M, kt * tile_k : (kt + 1) * tile_k], a_l1)
                T.copy(W[0:N, kt * tile_k : (kt + 1) * tile_k], b_l1)
                T.gemm(a_l1, b_l1, c_l0c, transpose_B=True, clear_accum=kt == 0)
            T.copy(c_l0c, C[bx * M : (bx + 1) * M, 0:N])

    return main


# ---------------------------------------------------------------------------
# Real operators from examples/ascend
# ---------------------------------------------------------------------------


@frontend_target
def vecadd(n=2**26, mode="simt"):
    """A + B elementwise; each of A and B is read once (4 B * n bytes each)."""
    from example_vecadd import vector_add

    return vector_add(n, mode)


@frontend_target
def rmsnorm(batch=8192, d=4096):
    """X is read once (streaming), W is read by every core (shared)."""
    from example_rmsnorm import rms_norm_fwd

    return rms_norm_fwd(batch, d)


@frontend_target
def gemm(m=4096, k=4096, n=4096):
    """Persistent GEMM: X and W tiles are shared across cores."""
    from example_gemm import gemm as example_gemm

    return example_gemm(m, k, n)
