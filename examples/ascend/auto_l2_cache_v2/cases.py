"""Kernels of the AutoL2Cache v2 experiments.

Every case is a ``T.prim_func`` plus the tensors it reads and writes. The
driver (``run.py``) analyzes the pass decision, runs the kernel on the NPU and
times it; nothing here knows about cache modes.
"""

import tilelang
import tilelang.ascend.language as T

# No `from __future__ import annotations` here: T.prim_func evaluates the
# annotations of a kernel, and a local shape such as n_b is only in scope when
# the annotation is still an expression.

ARCH = "dav-3510"
DTYPE = "float32"


def exp_a(tile: int = 8192, a_tiles: int = 2048, stream_tiles: int = 4096):
    """A -> B -> A with a reused working set of ``a_tiles`` tiles.

    One block walks all ``a_tiles`` tiles of A, streams ``stream_tiles`` tiles
    of B, and then walks A again. With the defaults A is 64 MiB read twice
    around a 128 MiB stream, so the reused working set is no longer negligible
    next to the stream. B is a proven one-pass stream and the two passes over
    A are a proven reuse, so the policy is expected to retain A and bypass B.
    """
    n_a = tile * a_tiles
    n_b = tile * stream_tiles

    @T.prim_func
    def main(A: T.Tensor((n_a,), DTYPE), B: T.Tensor((n_b,), DTYPE), C: T.Tensor((tile,), DTYPE)):
        with T.Kernel(1):
            a1 = T.alloc_shared((tile,), DTYPE)
            a2 = T.alloc_shared((tile,), DTYPE)
            b = T.alloc_shared((tile,), DTYPE)
            c = T.alloc_shared((tile,), DTYPE)
            for it in T.serial(a_tiles):
                T.copy(A[it * tile : (it + 1) * tile], a1)
                with T.SimtVF(threads=2048):
                    for i in T.Parallel(tile):
                        c[i] = a1[i] * T.float32(1e-3)
            for step in T.serial(stream_tiles):
                T.copy(B[step * tile : (step + 1) * tile], b)
                with T.SimtVF(threads=2048):
                    for i in T.Parallel(tile):
                        c[i] = c[i] + b[i] * T.float32(1e-6)
            for it in T.serial(a_tiles):
                T.copy(A[it * tile : (it + 1) * tile], a2)
                with T.SimtVF(threads=2048):
                    for i in T.Parallel(tile):
                        c[i] = c[i] + a2[i] * T.float32(1e-3)
            T.copy(c, C[0:tile])

    return main


def exp_a_small(tile: int = 8192, stream_tiles: int = 4096):
    """A -> B -> A with a single reused tile (32 KiB).

    The earlier shape of the experiment: the reused working set is negligible
    next to the stream, which is what made the bypass a net loss.
    """
    n_b = tile * stream_tiles

    @T.prim_func
    def main(A: T.Tensor((tile,), DTYPE), B: T.Tensor((n_b,), DTYPE), C: T.Tensor((tile,), DTYPE)):
        with T.Kernel(1):
            a1 = T.alloc_shared((tile,), DTYPE)
            a2 = T.alloc_shared((tile,), DTYPE)
            b = T.alloc_shared((tile,), DTYPE)
            T.copy(A[0:tile], a1)
            for step in T.serial(stream_tiles):
                T.copy(B[step * tile : (step + 1) * tile], b)
                with T.SimtVF(threads=2048):
                    for i in T.Parallel(tile):
                        a1[i] = a1[i] + b[i] * T.float32(1e-3)
            T.copy(A[0:tile], a2)
            with T.SimtVF(threads=2048):
                for i in T.Parallel(tile):
                    a2[i] = a2[i] + a1[i]
            T.copy(a2, C[0:tile])

    return main


def exp_b(tile: int = 8192, blocks: int = 8, iters: int = 4096):
    """A parameter every block reads, next to a private stream.

    ``W`` is read by every block, so it must never be bypassed; ``X`` is a
    private one-pass stream.
    """
    n = tile * blocks * iters

    @T.prim_func
    def main(X: T.Tensor((n,), DTYPE), W: T.Tensor((tile,), DTYPE), C: T.Tensor((n,), DTYPE)):
        with T.Kernel(blocks) as bx:
            w = T.alloc_shared((tile,), DTYPE)
            x = T.alloc_shared((tile,), DTYPE)
            T.copy(W[0:tile], w)
            for step in T.serial(iters):
                begin = (step * blocks + bx) * tile
                T.copy(X[begin : begin + tile], x)
                with T.SimtVF(threads=2048):
                    for i in T.Parallel(tile):
                        x[i] = x[i] * w[i]
                T.copy(x, C[begin : begin + tile])

    return main


def vecadd(n: int = 1 << 28, blocks: int = 8, tile: int = 8192):
    """Streaming vector addition with a configurable core grid."""
    if n % (blocks * tile):
        raise ValueError("n must be a multiple of blocks * tile")
    iterations = n // (blocks * tile)

    @T.prim_func
    def main(A: T.Tensor((n,), DTYPE), B: T.Tensor((n,), DTYPE), C: T.Tensor((n,), DTYPE)):
        with T.Kernel(blocks) as bx:
            a = T.alloc_shared((tile,), DTYPE)
            b = T.alloc_shared((tile,), DTYPE)
            c = T.alloc_shared((tile,), DTYPE)
            for step in T.serial(iterations):
                begin = (step * blocks + bx) * tile
                T.copy(A[begin : begin + tile], a)
                T.copy(B[begin : begin + tile], b)
                with T.SimtVF(threads=2048):
                    for i in T.Parallel(tile):
                        c[i] = a[i] + b[i]
                T.copy(c, C[begin : begin + tile])

    return main


def reread(tile: int = 8192, passes: int = 4, tiles: int = 64):
    """One block walks the same tiles ``passes`` times: same-site reuse."""
    n = tile * tiles

    @T.prim_func
    def main(X: T.Tensor((n,), DTYPE), C: T.Tensor((tile,), DTYPE)):
        with T.Kernel(1):
            x = T.alloc_shared((tile,), DTYPE)
            c = T.alloc_shared((tile,), DTYPE)
            T.copy(X[0:tile], c)
            for _ in T.serial(passes):
                for it in T.serial(tiles):
                    T.copy(X[it * tile : (it + 1) * tile], x)
                    with T.SimtVF(threads=2048):
                        for i in T.Parallel(tile):
                            c[i] = c[i] + x[i]
            T.copy(c, C[0:tile])

    return main


def rmsnorm(batch: int = 4096, d: int = 4096):
    """The repository RMSNorm example."""
    from examples.ascend.example_rmsnorm import rms_norm_fwd

    return rms_norm_fwd(batch, d)


def gemm(M: int = 4096, N: int = 4096, K: int = 4096, dtype: str = "bfloat16"):
    """The repository GEMM example."""
    from examples.ascend.example_gemm import gemm as gemm_program

    return gemm_program(M, K, N, dtype=dtype, out_dtype="float32")


# name -> (builder, description)
CASES = {
    "exp_a": (exp_a, "A -> B -> A with a 64 MiB reused working set"),
    "exp_a_small": (exp_a_small, "A -> B -> A with a single reused 32 KiB tile"),
    "exp_b": (exp_b, "shared parameter next to a private stream"),
    "vecadd": (vecadd, "streaming vector add"),
    "reread": (reread, "the same tiles read several times"),
    "rmsnorm": (rmsnorm, "repository RMSNorm"),
    "gemm": (gemm, "repository GEMM"),
}
