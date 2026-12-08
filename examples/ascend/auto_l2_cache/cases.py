"""Kernel factories and expectations for the AutoL2Cache end-to-end checks.

Every case returns a ``T.prim_func`` plus the values the pass is expected to
produce.  The checker (``e2e_check.py``) reads the annotations on
``tl.tileop.ascend_copy`` right after ``tl.AutoL2Cache`` and the L2 operand of
the lowered DMA builtins, so the expectations here are about *what the pass
writes*, not about hardware timing.

Conventions
-----------
* ``auto``   expected ``l2_cache_ctrl`` per ``tl.tileop.ascend_copy`` in
  statement order, after the pass.  ``None`` means "no annotation" (the path default).
* ``user``   expected explicit ``l2_cache_ctrl`` values, same order.
* ``builtin`` lowered DMA builtin -> expected L2 operand values, same order.
  Indices: gm2ub=8, ub2gm=5, gm2l1=4, l0c2gm=7.
* ``device`` also run the kernel on the NPU and compare against a reference.
"""

from dataclasses import dataclass, field
from typing import Any, Callable

import tilelang.ascend.language as T

# ---------------------------------------------------------------------------
# Small helpers shared by several cases
# ---------------------------------------------------------------------------

BLOCKS = 64
TILE = 8192  # 32 KiB fp32 tile
DTYPE = "float32"


def _copy_stream(n: int, blocks: int = BLOCKS, tile: int = TILE, iterations: int = 1, ctrl_a=None, ctrl_b=None):
    """A/B are read once per block, on disjoint slices -> streaming."""
    iterations = n // (blocks * tile) if iterations is None else iterations

    @T.prim_func
    def main(A: T.Tensor((n,), DTYPE), B: T.Tensor((n,), DTYPE), C: T.Tensor((n,), DTYPE)):
        with T.Kernel(blocks) as bx:
            a = T.alloc_shared((tile,), DTYPE)
            b = T.alloc_shared((tile,), DTYPE)
            c = T.alloc_shared((tile,), DTYPE)
            for step in T.serial(iterations):
                begin = (step * blocks + bx) * tile
                T.copy(A[begin : begin + tile], a, l2_cache_ctrl=ctrl_a)
                T.copy(B[begin : begin + tile], b, l2_cache_ctrl=ctrl_b)
                # 2048 threads as in example_vecadd; with 256 threads half of the
                # elements came out wrong with and without the pass.
                with T.SimtVF(threads=2048):
                    for i in T.Parallel(tile):
                        c[i] = a[i] + b[i]
                T.copy(c, C[begin : begin + tile])

    return main


def _reuse(n: int, blocks: int = 32, passes: int = 4, tile: int = TILE, ctrl=None):
    """Every block walks the *same* working set repeatedly -> reuse."""
    elems = n

    @T.prim_func
    def main(X: T.Tensor((elems,), DTYPE)):
        with T.Kernel(blocks):
            ub = T.alloc_shared((tile,), DTYPE)
            for _ in T.serial(passes):
                for it in T.serial(elems // tile):
                    T.copy(X[it * tile : (it + 1) * tile], ub, l2_cache_ctrl=ctrl)

    return main


def _shared(n: int, blocks: int = BLOCKS, tile: int = TILE):
    """Every block reads X[0:tile] -> shared across blocks."""
    iterations = n // (blocks * tile)

    @T.prim_func
    def main(X: T.Tensor((n,), DTYPE)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), DTYPE)
            for _ in T.serial(iterations):
                T.copy(X[0:tile], ub)

    return main


def _conditional(n: int, blocks: int = BLOCKS, tile: int = TILE):
    """Copy sits under an ``if`` -> execution count unknown."""
    iterations = n // (blocks * tile)

    @T.prim_func
    def main(X: T.Tensor((n,), DTYPE)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), DTYPE)
            for step in T.serial(iterations):
                if bx % 2 == 0:
                    begin = (step * blocks + bx) * tile
                    T.copy(X[begin : begin + tile], ub)

    return main


def _local_var(n: int, blocks: int = BLOCKS, tile: int = TILE):
    """Tile origin comes from a ``T.alloc_var`` scalar -> still streaming."""
    iterations = n // (blocks * tile)

    @T.prim_func
    def main(X: T.Tensor((n,), DTYPE), OUT: T.Tensor((n,), DTYPE)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), DTYPE)
            m = T.alloc_var("int32")
            for step in T.serial(iterations):
                m = (step * blocks + bx) * tile
                T.copy(X[m : m + tile], ub)
                T.copy(ub, OUT[m : m + tile])

    return main


def _while_loop(n: int, blocks: int = BLOCKS, tile: int = TILE):
    """Copy inside a ``while`` loop -> pass bails out."""
    iterations = n // (blocks * tile)

    @T.prim_func
    def main(X: T.Tensor((n,), DTYPE)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), DTYPE)
            i = T.alloc_var("int32")
            i = 0
            while i < iterations:
                begin = (i * blocks + bx) * tile
                T.copy(X[begin : begin + tile], ub)
                i += 1

    return main


def _opaque_index(n: int, blocks: int = BLOCKS, tile: int = TILE):
    """Index depends on a value loaded from GM -> opaque."""
    iterations = n // (blocks * tile)

    @T.prim_func
    def main(X: T.Tensor((n,), DTYPE), IDS: T.Tensor((1,), "int32")):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), DTYPE)
            idx = T.alloc_var("int32")
            for step in T.serial(iterations):
                idx = IDS[0] + (step * blocks + bx) * tile
                T.copy(X[idx : idx + tile], ub)

    return main


def _store_only(n: int, blocks: int = BLOCKS, tile: int = TILE):
    """Only a UB->GM store, no load at all."""
    iterations = n // (blocks * tile)

    @T.prim_func
    def main(OUT: T.Tensor((n,), DTYPE)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), DTYPE)
            for step in T.serial(iterations):
                begin = (step * blocks + bx) * tile
                T.copy(ub, OUT[begin : begin + tile])

    return main


def _non_gm():
    """UB -> L1 copy: not a GM-crossing path, so nothing to annotate."""
    m, k = 64, 64

    @T.prim_func
    def main(A: T.Tensor((m, k), "bfloat16")):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((m, k), "bfloat16")
            ub = T.alloc_shared((m, k), "bfloat16")
            T.copy(A, ub)
            T.copy(ub, a_l1)

    return main


def _gemm_gm2l1(m_dim: int = 8192, k_dim: int = 8192, n_dim: int = 256, blocks: int = 32):
    """A is streamed per block row; W is shared by every block."""
    tile_m, tile_k, tile_n = 256, 256, n_dim
    m_tiles, n_tiles, k_tiles = m_dim // tile_m, n_dim // tile_n, k_dim // tile_k
    out_tiles = m_tiles * n_tiles

    @T.prim_func
    def main(X: T.Tensor((m_dim, k_dim), "bfloat16"), W: T.Tensor((n_dim, k_dim), "bfloat16"), C: T.Tensor((m_dim, n_dim), "float32")):
        with T.Kernel(blocks) as bx:
            x_l1 = T.alloc_l1((tile_m, tile_k), "bfloat16")
            w_l1 = T.alloc_l1((tile_n, tile_k), "bfloat16")
            res = T.alloc_l0c((tile_m, tile_n), "float32")
            for tile_idx in T.serial(out_tiles):
                m_tile = tile_idx // n_tiles
                n_tile = tile_idx % n_tiles
                for kt in T.serial(k_tiles):
                    T.copy(X[m_tile * tile_m : (m_tile + 1) * tile_m, kt * tile_k : (kt + 1) * tile_k], x_l1)
                    T.copy(W[n_tile * tile_n : (n_tile + 1) * tile_n, kt * tile_k : (kt + 1) * tile_k], w_l1)
                    T.gemm(x_l1, w_l1, res, transpose_B=True, clear_accum=kt == 0)
                T.copy(res, C[m_tile * tile_m, n_tile * tile_n])

    return main


# ---------------------------------------------------------------------------
# Case table
# ---------------------------------------------------------------------------


@dataclass
class Case:
    name: str
    build: Callable[[], Any]
    auto: list[int | None] | None = None
    user: list[int] | None = None
    builtin: dict[str, list[int]] = field(default_factory=dict)
    config: dict = field(default_factory=dict)
    device: bool = False
    note: str = ""


N_BIG = BLOCKS * TILE * 2  # 2 iterations, 4 MiB of fp32 per tensor
N_SMALL = BLOCKS * 1024  # 256 KiB, below the 32 MiB bypass threshold

CASES: dict[str, Case] = {
    "stream_vecadd": Case(
        name="stream_vecadd",
        build=lambda: _copy_stream(N_BIG),
        auto=[4, 4, None],
config={"tl.l2_cache_size_bytes": 1 << 20},  # 4 MiB footprint: bypass from 256 KiB
        builtin={"tl.ascend_copy_gm_to_ubuf": [4, 4], "tl.ascend_copy_ubuf_to_gm": [4]},
        device=True,
        note="A/B are one-pass streams -> NOTALLOC_KEEP(4); C store keeps its default 4",
    ),
    "stream_small": Case(
        name="stream_small",
        build=lambda: _copy_stream(N_SMALL, tile=1024),
        auto=[None, None, None],
        builtin={"tl.ascend_copy_gm_to_ubuf": [0, 0], "tl.ascend_copy_ubuf_to_gm": [4]},
        note="256 KiB footprint is below L2/4 -> no annotation",
    ),
    "reuse_loop": Case(
        name="reuse_loop",
        build=lambda: _reuse(N_BIG),
        auto=[None],
        builtin={"tl.ascend_copy_gm_to_ubuf": [0]},
        note="Same working set re-read by every block -> reuse, keep default 0",
    ),
    "shared_blocks": Case(
        name="shared_blocks",
        build=lambda: _shared(N_BIG),
        auto=[None],
        builtin={"tl.ascend_copy_gm_to_ubuf": [0]},
        note="Every block reads X[0:tile] -> shared across blocks, keep default 0",
    ),
    "shared_experimental": Case(
        name="shared_experimental",
        build=lambda: _shared(N_BIG),
        auto=[1],
        builtin={"tl.ascend_copy_gm_to_ubuf": [1]},
        config={"tl.auto_l2_cache_experimental": True},
        note="Experimental rule: shared load gets NORMAL_LAST_VICTIM(1)",
    ),
    "conditional": Case(
        name="conditional",
        build=lambda: _conditional(N_BIG),
        auto=[None],
        builtin={"tl.ascend_copy_gm_to_ubuf": [0]},
        note="Copy under an if -> footprint unknown, keep default 0",
    ),
    "local_var": Case(
        name="local_var",
        build=lambda: _local_var(N_BIG),
        auto=[4, None],
        builtin={"tl.ascend_copy_gm_to_ubuf": [4], "tl.ascend_copy_ubuf_to_gm": [4]},
config={"tl.l2_cache_size_bytes": 1 << 20},  # 4 MiB footprint: bypass from 256 KiB
        device=True,
        note="Scalar-cell tile origin is inlined -> still proven streaming",
    ),
    "explicit_user": Case(
        name="explicit_user",
        build=lambda: _copy_stream(N_BIG, ctrl_a=1),
        auto=[1, 4, None],
config={"tl.l2_cache_size_bytes": 1 << 20},  # 4 MiB footprint: bypass from 256 KiB
        user=[1],
        builtin={"tl.ascend_copy_gm_to_ubuf": [1, 4], "tl.ascend_copy_ubuf_to_gm": [4]},
        device=True,
        note="User hint on A wins (1); B is still auto-annotated (4)",
    ),
    "non_gm_copy": Case(
        name="non_gm_copy",
        build=_non_gm,
        auto=[None, None],
        builtin={"tl.ascend_copy_gm_to_ubuf": [0]},
        note="UB->L1 is not a GM path -> nothing to annotate",
    ),
    "while_loop": Case(
        name="while_loop",
        build=lambda: _while_loop(N_BIG),
        auto=[None],
        builtin={"tl.ascend_copy_gm_to_ubuf": [0]},
        note="While loops are not modelled -> keep default 0",
    ),
    "opaque_index": Case(
        name="opaque_index",
        build=lambda: _opaque_index(N_BIG),
        auto=[None],
        builtin={"tl.ascend_copy_gm_to_ubuf": [0]},
        note="Index reads GM state -> opaque, keep default 0",
    ),
    "store_only": Case(
        name="store_only",
        build=lambda: _store_only(N_BIG),
        auto=[None],
        builtin={"tl.ascend_copy_ubuf_to_gm": [4]},
        note="No load at all; UB->GM store keeps its default 4",
    ),
    "gemm_gm2l1": Case(
        name="gemm_gm2l1",
        build=_gemm_gm2l1,
        auto=[None, None, None],
        builtin={"tl.ascend_copy_gm_to_cbuf": [0, 0], "tl.ascend_copy_matrix_cc_to_gm": [0]},
        device=True,
        note="Every block reads all of X and W (shared across blocks, default 0); fixpipe store default 0",
    ),
}


def get_case(name: str) -> Case:
    return CASES[name]


def all_names() -> list[str]:
    return list(CASES)
