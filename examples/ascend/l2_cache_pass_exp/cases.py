"""Kernels and expectations of the AutoL2Cache full-chain experiment.

A case is a kernel factory plus what the pass is expected to do to it. Every
stage (static chain, device binary, device correctness) runs the same cases,
so a device result can always be traced back to the IR verdict it came from.

Expectations
------------
``sites``      per semantic copy in statement order: the user hint it must keep
               and the value the pass must write (``S(user, auto)``). They are
               read from a pass-off / pass-on pair, because the pass stores its
               value in the same annotation as a user hint.
``reasons``    substring each site's verbose reason must contain.
``lowered``    distinct L2 operand values per lowered DMA builtin.
``source_changed``
               whether the generated AscendC source must differ from the
               pass-off source.

The expectations come from reading the pass (``Classify`` in
l2_cache_access_analysis.cc and ``DecideL2CachePolicy`` in
l2_cache_policy.cc); they have not been confirmed on an Ascend machine.

Most cases lower the L2 capacity to 4 KiB so that whole-kernel cache pressure
is visible without multi-megabyte inputs. The threshold itself is covered by
the sweeps at the end of this file, which use the real profile.
"""

from dataclasses import dataclass, field
from typing import Any, Callable

from common import DEFAULT_L2_BYTES, SMALL_L2_BYTES, S

GM2UB = "tl.ascend_copy_gm_to_ubuf"
UB2GM = "tl.ascend_copy_ubuf_to_gm"
GM2L1 = "tl.ascend_copy_gm_to_cbuf"
L0C2GM = "tl.ascend_copy_matrix_cc_to_gm"

FP32 = "float32"
BF16 = "bfloat16"


def _lang():
    import tilelang.ascend.language as T

    return T


@dataclass
class Case:
    name: str
    note: str
    build: Callable[[], Any]
    # PassContext override of tl.l2_cache_size_bytes; None keeps the profile.
    l2: int | None = SMALL_L2_BYTES
    sites: dict[str, list[dict]] = field(default_factory=dict)
    reasons: dict[str, list[str]] = field(default_factory=dict)
    lowered: dict[str, dict[str, list[int]]] = field(default_factory=dict)
    source_changed: dict[str, bool] = field(default_factory=dict)
    # Device run: which parameters are inputs and outputs (by buffer name),
    # values of scalar parameters, and an optional reference.
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    scalars: dict = field(default_factory=dict)
    reference: Callable | None = None
    # (rtol, atol) against the reference; (0, 0) demands bitwise equality.
    tolerance: tuple[float, float] = (0.0, 0.0)
    device: bool = True

    def __post_init__(self) -> None:
        # Unless a case says otherwise, the experimental variant behaves like
        # the default one.
        for table in (self.sites, self.reasons, self.lowered, self.source_changed):
            if "on" in table:
                table.setdefault("exp", table["on"])

    def expect_sites(self, variant: str) -> list[dict] | None:
        return self.sites.get(variant)

    def expect_reasons(self, variant: str) -> list[str] | None:
        return self.reasons.get(variant)

    def expect_lowered(self, variant: str) -> dict[str, list[int]] | None:
        return self.lowered.get(variant)

    def expect_source_changed(self, variant: str) -> bool | None:
        return self.source_changed.get(variant)


# ---------------------------------------------------------------------------
# Kernel factories
# ---------------------------------------------------------------------------


def stream_load(blocks: int = 64, tile: int = 8192, iters: int = 2, ctrl=None):
    """Each block reads its own slice once: a one-pass stream."""
    total = blocks * tile * iters
    T = _lang()

    @T.prim_func
    def main(X: T.Tensor((total,), FP32)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), FP32)
            for step in T.serial(iters):
                begin = (step * blocks + bx) * tile
                T.copy(X[begin : begin + tile], ub, l2_cache_ctrl=ctrl)

    return main


def symbolic_stream_load(blocks: int = 64, tile: int = 8192, max_iters: int = 64):
    """A one-pass stream whose trip count is a kernel argument."""
    total = blocks * tile * max_iters
    T = _lang()

    @T.prim_func
    def main(X: T.Tensor((total,), FP32), trips: T.int32):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), FP32)
            for step in T.serial(trips):
                begin = (step * blocks + bx) * tile
                T.copy(X[begin : begin + tile], ub)

    return main


def vecadd_stream(n: int, blocks: int = 64, tile: int = 8192, ctrl_load=None, ctrl_store=None):
    """C = A + B over one pass: two streamed loads and one write-once store."""
    if n <= 0 or n % (blocks * tile):
        raise ValueError(f"n must be a positive multiple of {blocks * tile}")
    iters = n // (blocks * tile)
    T = _lang()

    @T.prim_func
    def main(A: T.Tensor((n,), FP32), B: T.Tensor((n,), FP32), C: T.Tensor((n,), FP32)):
        with T.Kernel(blocks) as bx:
            a = T.alloc_shared((tile,), FP32)
            b = T.alloc_shared((tile,), FP32)
            c = T.alloc_shared((tile,), FP32)
            for step in T.serial(iters):
                begin = (step * blocks + bx) * tile
                T.copy(A[begin : begin + tile], a, l2_cache_ctrl=ctrl_load)
                T.copy(B[begin : begin + tile], b, l2_cache_ctrl=ctrl_load)
                with T.SimtVF(threads=2048):
                    for i in T.Parallel(tile):
                        c[i] = a[i] + b[i]
                T.copy(c, C[begin : begin + tile], l2_cache_ctrl=ctrl_store)

    return main


def mixed_reuse_stream(reuse_mib: int = 112, stream_mib: int = 16, blocks: int = 64, tile: int = 2048, ctrl_reuse=None, ctrl_stream=None):
    """Read A, stream B, then read A again to expose B's cache pollution."""
    elems_per_mib = (1 << 20) // 4
    reuse_elems, stream_elems = reuse_mib * elems_per_mib, stream_mib * elems_per_mib
    step_elems = blocks * tile
    if reuse_elems % step_elems or stream_elems % step_elems:
        raise ValueError("working-set sizes must be multiples of one launch step")
    reuse_iters, stream_iters = reuse_elems // step_elems, stream_elems // step_elems
    T = _lang()

    @T.prim_func
    def main(A: T.Tensor((reuse_elems,), FP32), B: T.Tensor((stream_elems,), FP32)):
        with T.Kernel(blocks) as bx:
            a_ub = T.alloc_shared((tile,), FP32)
            b_ub = T.alloc_shared((tile,), FP32)
            for step in T.serial(reuse_iters):
                begin = (step * blocks + bx) * tile
                T.copy(A[begin : begin + tile], a_ub, l2_cache_ctrl=ctrl_reuse)
            for step in T.serial(stream_iters):
                begin = (step * blocks + bx) * tile
                T.copy(B[begin : begin + tile], b_ub, l2_cache_ctrl=ctrl_stream)
            for step in T.serial(reuse_iters):
                begin = (step * blocks + bx) * tile
                T.copy(A[begin : begin + tile], a_ub, l2_cache_ctrl=ctrl_reuse)

    return main


def copy_out(blocks: int = 64, tile: int = 8192, iters: int = 2, read_back: bool = False):
    """OUT = X through UB: a streamed load and a UB->GM store.

    With ``read_back`` a scalar of OUT is loaded after the loop, which makes
    the store a write-then-read site.
    """
    total = blocks * tile * iters
    T = _lang()

    @T.prim_func
    def main(X: T.Tensor((total,), FP32), OUT: T.Tensor((total,), FP32)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), FP32)
            for step in T.serial(iters):
                begin = (step * blocks + bx) * tile
                T.copy(X[begin : begin + tile], ub)
                T.copy(ub, OUT[begin : begin + tile])
            if read_back:
                first = T.alloc_var(FP32)
                first = OUT[0]

    return main


def shared_across_blocks(blocks: int = 64, tile: int = 8192):
    """Every block reads the same tile: shared across blocks."""
    T = _lang()

    @T.prim_func
    def main(X: T.Tensor((blocks * tile,), FP32)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), FP32)
            for step in T.serial(2):
                T.copy(X[0:tile], ub)

    return main


def reuse_within_block(blocks: int = 64, tile: int = 8192):
    """Every block reads its own tile twice: reuse within one block."""
    T = _lang()

    @T.prim_func
    def main(X: T.Tensor((blocks * tile,), FP32)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), FP32)
            for step in T.serial(4):
                T.copy(X[bx * tile : (bx + 1) * tile], ub)

    return main


def scalar_index_inlined(blocks: int = 64, tile: int = 8192):
    """The tile origin is a scalar cell whose value is known at the copy."""
    total = blocks * tile * 2
    T = _lang()

    @T.prim_func
    def main(X: T.Tensor((total,), FP32)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), FP32)
            origin = T.alloc_var("int32")
            for step in T.serial(2):
                origin = (step * blocks + bx) * tile
                T.copy(X[origin : origin + tile], ub)

    return main


def scalar_index_loop_carried(blocks: int = 64, tile: int = 8192):
    """The index cell is rewritten by the loop that encloses the copy."""
    total = blocks * tile * 4
    T = _lang()

    @T.prim_func
    def main(X: T.Tensor((total,), FP32)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), FP32)
            origin = T.alloc_var("int32")
            origin = 0
            for step in T.serial(4):
                T.copy(X[origin : origin + tile], ub)
                origin = origin + tile

    return main


def conditional_copy(blocks: int = 64, tile: int = 8192):
    """The copy sits under a runtime condition: its footprint has no lower bound."""
    total = blocks * tile * 2
    T = _lang()

    @T.prim_func
    def main(X: T.Tensor((total,), FP32)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), FP32)
            for step in T.serial(2):
                if bx % 2 == 0:
                    begin = (step * blocks + bx) * tile
                    T.copy(X[begin : begin + tile], ub)

    return main


def two_disjoint_loads(blocks: int = 64, tile: int = 8192):
    """Two statements read disjoint halves of X: both are one-pass streams."""
    half = blocks * tile * 2
    T = _lang()

    @T.prim_func
    def main(X: T.Tensor((2 * half,), FP32)):
        with T.Kernel(blocks) as bx:
            first = T.alloc_shared((tile,), FP32)
            second = T.alloc_shared((tile,), FP32)
            for step in T.serial(2):
                begin = (step * blocks + bx) * tile
                T.copy(X[begin : begin + tile], first)
                T.copy(X[begin + half : begin + half + tile], second)

    return main


def same_bytes_twice(blocks: int = 64, tile: int = 8192):
    """Two statements read the same bytes: neither is a one-pass stream."""
    total = blocks * tile
    T = _lang()

    @T.prim_func
    def main(X: T.Tensor((total,), FP32)):
        with T.Kernel(blocks) as bx:
            first = T.alloc_shared((tile,), FP32)
            second = T.alloc_shared((tile,), FP32)
            T.copy(X[bx * tile : (bx + 1) * tile], first)
            T.copy(X[bx * tile : (bx + 1) * tile], second)

    return main


def while_copy(blocks: int = 64, tile: int = 8192):
    """The copy sits in a while loop, which the analysis does not model."""
    total = blocks * tile * 4
    T = _lang()

    @T.prim_func
    def main(X: T.Tensor((total,), FP32)):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), FP32)
            step = T.alloc_var("int32")
            step = 0
            while step < 4:
                begin = (step * blocks + bx) * tile
                T.copy(X[begin : begin + tile], ub)
                step = step + 1

    return main


def opaque_index(blocks: int = 64, tile: int = 8192):
    """The index depends on a value loaded from GM: not resolvable."""
    total = blocks * tile * 2
    T = _lang()

    @T.prim_func
    def main(X: T.Tensor((total,), FP32), IDS: T.Tensor((1,), "int32")):
        with T.Kernel(blocks) as bx:
            ub = T.alloc_shared((tile,), FP32)
            origin = T.alloc_var("int32")
            for step in T.serial(2):
                origin = IDS[0] + (step * blocks + bx) * tile
                T.copy(X[origin : origin + tile], ub)

    return main


def block_private_gemm(blocks: int = 8, tile_m: int = 256, tile_n: int = 256, tile_k: int = 256, k: int = 8192):
    """C[bx] = X[bx] @ W.T on the cube core: X is private to a block, W is read by every block.

    Exercises the GM->L1 load and the L0C->GM store, which the vector cases
    do not reach.
    """
    m = blocks * tile_m
    T = _lang()

    @T.prim_func
    def main(X: T.Tensor((m, k), BF16), W: T.Tensor((tile_n, k), BF16), C: T.Tensor((m, tile_n), FP32)):
        with T.Kernel(blocks) as bx:
            x_l1 = T.alloc_l1((tile_m, tile_k), BF16)
            w_l1 = T.alloc_l1((tile_n, tile_k), BF16)
            res = T.alloc_l0c((tile_m, tile_n), FP32)
            for kt in T.serial(k // tile_k):
                T.copy(X[bx * tile_m : (bx + 1) * tile_m, kt * tile_k : (kt + 1) * tile_k], x_l1)
                T.copy(W[0:tile_n, kt * tile_k : (kt + 1) * tile_k], w_l1)
                T.gemm(x_l1, w_l1, res, transpose_B=True, clear_accum=kt == 0)
            T.copy(res, C[bx * tile_m, 0])

    return main


def _same_as_input(inputs: dict) -> dict:
    return {"OUT": inputs["X"].clone()}


def _gemm_reference(inputs: dict) -> dict:
    return {"C": inputs["X"].float() @ inputs["W"].float().T}


# ---------------------------------------------------------------------------
# Case table
# ---------------------------------------------------------------------------

STREAM_NOTE = "one-pass loads bypass L2 when kernel cache pressure reaches capacity"

CASES: dict[str, Case] = {
    "stream_load": Case(
        name="stream_load",
        note=STREAM_NOTE,
        build=stream_load,
        sites={"on": [S(auto=4)]},
        reasons={"on": ["bypasses L2"]},
        lowered={"on": {GM2UB: [4]}},
        source_changed={"on": True},
        inputs=["X"],
    ),
    "stream_small": Case(
        name="stream_small",
        note="512-byte stream is below the 1 KiB threshold of the small profile",
        build=lambda: stream_load(blocks=8, tile=16, iters=1),
        sites={"on": [S()]},
        reasons={"on": ["below the bypass threshold"]},
        lowered={"on": {GM2UB: [0]}},
        source_changed={"on": False},
        inputs=["X"],
    ),
    "shared_across_blocks": Case(
        name="shared_across_blocks",
        note="every block reads the same tile: default keeps it, experimental pins it in L2",
        build=shared_across_blocks,
        sites={"on": [S()], "exp": [S(auto=1)]},
        reasons={"on": ["shared across blocks"], "exp": ["shared across blocks (experimental)"]},
        lowered={"on": {GM2UB: [0]}, "exp": {GM2UB: [1]}},
        source_changed={"on": False, "exp": True},
        inputs=["X"],
    ),
    "reuse_within_block": Case(
        name="reuse_within_block",
        note="one block re-reads its tile: reuse, no mode in either variant",
        build=reuse_within_block,
        sites={"on": [S()]},
        reasons={"on": ["reuse possible"]},
        lowered={"on": {GM2UB: [0]}},
        source_changed={"on": False},
        inputs=["X"],
    ),
    "scalar_index_inlined": Case(
        name="scalar_index_inlined",
        note="tile origin held in a scalar cell is inlined: still a one-pass stream",
        build=scalar_index_inlined,
        sites={"on": [S(auto=4)]},
        reasons={"on": ["bypasses L2"]},
        lowered={"on": {GM2UB: [4]}},
        source_changed={"on": True},
        inputs=["X"],
    ),
    "scalar_index_loop_carried": Case(
        name="scalar_index_loop_carried",
        note="the loop that encloses the copy rewrites the index cell: index not trusted",
        build=scalar_index_loop_carried,
        sites={"on": [S()]},
        reasons={"on": ["unresolved state"]},
        lowered={"on": {GM2UB: [0]}},
        source_changed={"on": False},
        inputs=["X"],
    ),
    "conditional_copy": Case(
        name="conditional_copy",
        note="copy under a runtime if: footprint unknown, so no bypass",
        build=conditional_copy,
        sites={"on": [S()]},
        reasons={"on": ["unknown footprint"]},
        lowered={"on": {GM2UB: [0]}},
        source_changed={"on": False},
        inputs=["X"],
    ),
    "copy_out": Case(
        name="copy_out",
        note="streamed load bypasses; the write-once store keeps its default",
        build=copy_out,
        sites={"on": [S(auto=4), S()]},
        reasons={"on": ["bypasses L2", "write-once store"]},
        lowered={"on": {GM2UB: [4], UB2GM: [4]}},
        source_changed={"on": True},
        inputs=["X"],
        outputs=["OUT"],
        reference=_same_as_input,
    ),
    "store_then_read": Case(
        name="store_then_read",
        note="OUT is read back after the store: default keeps the store, experimental pins it",
        build=lambda: copy_out(read_back=True),
        sites={"on": [S(auto=4), S()], "exp": [S(auto=4), S(auto=1)]},
        reasons={"on": ["bypasses L2", "write then read"], "exp": ["bypasses L2", "write then read (experimental)"]},
        lowered={"on": {GM2UB: [4], UB2GM: [4]}, "exp": {GM2UB: [4], UB2GM: [1]}},
        source_changed={"on": True, "exp": True},
        inputs=["X"],
        outputs=["OUT"],
        reference=_same_as_input,
    ),
    "user_hint_wins": Case(
        name="user_hint_wins",
        note="an explicit l2_cache_ctrl=2 is kept and the pass writes nothing",
        build=lambda: stream_load(ctrl=2),
        sites={"on": [S(user=2)]},
        reasons={"on": ["explicit"]},
        lowered={"on": {GM2UB: [2]}},
        source_changed={"on": False},
        inputs=["X"],
    ),
    "two_disjoint_loads": Case(
        name="two_disjoint_loads",
        note="two statements on one storage with provably disjoint ranges: both bypass",
        build=two_disjoint_loads,
        sites={"on": [S(auto=4), S(auto=4)]},
        reasons={"on": ["bypasses L2", "bypasses L2"]},
        lowered={"on": {GM2UB: [4]}},
        source_changed={"on": True},
        inputs=["X"],
    ),
    "same_bytes_twice": Case(
        name="same_bytes_twice",
        note="two statements read the same bytes: neither is a one-pass stream",
        build=same_bytes_twice,
        sites={"on": [S(), S()]},
        reasons={"on": ["another site may touch the same bytes"] * 2},
        lowered={"on": {GM2UB: [0]}},
        source_changed={"on": False},
        inputs=["X"],
    ),
    "while_copy": Case(
        name="while_copy",
        note="copy inside a while loop: not modelled, default kept",
        build=while_copy,
        sites={"on": [S()]},
        reasons={"on": ["inside a while loop"]},
        lowered={"on": {GM2UB: [0]}},
        source_changed={"on": False},
        inputs=["X"],
    ),
    "opaque_index": Case(
        name="opaque_index",
        note="index reads a value loaded from GM: default kept",
        build=opaque_index,
        sites={"on": [S()]},
        reasons={"on": ["unresolved state"]},
        lowered={"on": {GM2UB: [0]}},
        source_changed={"on": False},
        inputs=["X", "IDS"],
    ),
    "symbolic_trips": Case(
        name="symbolic_trips",
        note="symbolic trip count: no positive footprint bound, default kept",
        build=symbolic_stream_load,
        sites={"on": [S()]},
        reasons={"on": ["unknown footprint"]},
        lowered={"on": {GM2UB: [0]}},
        source_changed={"on": False},
        inputs=["X"],
        device=False,
    ),
    "block_private_gemm": Case(
        name="block_private_gemm",
        note="GM->L1: private X bypasses, shared W is pinned only experimentally; L0C->GM store keeps its default",
        build=block_private_gemm,
        sites={"on": [S(auto=4), S(), S()], "exp": [S(auto=4), S(auto=1), S()]},
        reasons={
            "on": ["bypasses L2", "shared across blocks", "write-once store"],
            "exp": ["bypasses L2", "shared across blocks (experimental)", "write-once store"],
        },
        lowered={"on": {GM2L1: [0, 4], L0C2GM: [0]}, "exp": {GM2L1: [1, 4], L0C2GM: [0]}},
        source_changed={"on": True, "exp": True},
        inputs=["X", "W"],
        outputs=["C"],
        reference=_gemm_reference,
        tolerance=(2e-2, 2e-2),
    ),
}


def all_names() -> list[str]:
    return list(CASES)


def get_case(name: str) -> Case:
    return CASES[name]


# ---------------------------------------------------------------------------
# Threshold sweeps (real 128 MiB profile, isolated streams bypass at capacity)
# ---------------------------------------------------------------------------

SWEEP_BLOCK = 64
SWEEP_TILE = 2048  # 8 KiB per tile, so 1 MiB is 2 iterations per block


def sweep_iters(total_bytes: int) -> int:
    """Iterations per block of a stream whose footprint is ``total_bytes``."""
    tiles = total_bytes // (SWEEP_TILE * 4)
    if total_bytes % (SWEEP_TILE * 4) or tiles % SWEEP_BLOCK:
        raise ValueError(f"{total_bytes} bytes is not a multiple of one sweep step ({SWEEP_BLOCK * SWEEP_TILE * 4} bytes)")
    return tiles // SWEEP_BLOCK


# Footprints around the default 128 MiB capacity.
FOOTPRINT_SWEEP_MIB = (1, 32, 64, 127, 128, 129, 256)
# L2 capacities for a fixed 64 MiB stream; bypass while 64 MiB >= L2 capacity.
CAPACITY_SWEEP_MIB = (4 / 1024, 1, 16, 64, 128, 256, 512)


def sweep_stream(total_bytes: int):
    return stream_load(blocks=SWEEP_BLOCK, tile=SWEEP_TILE, iters=sweep_iters(total_bytes))


def bypass_expected(total_bytes: int, l2_bytes: int = DEFAULT_L2_BYTES) -> bool:
    """The isolated-stream policy rule, independent of the IR analysis."""
    return total_bytes >= l2_bytes
