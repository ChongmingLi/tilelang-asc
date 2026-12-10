"""Real-operator kernels for the AutoL2Cache operator experiments (Ascend).

Every builder returns a ``T.prim_func`` and takes one ``l2_cache_ctrl`` keyword
per GM access site, so the same kernel can be compiled as pass-off, pass-on and
as an explicit manual policy without touching the pass.

The kernels follow ``examples/ascend/example_rmsnorm.py``: a 64-core AIV launch,
``T.Pipelined`` row tiles, double-buffered UB input tiles and a ``T.SimtVF``
region that keeps the whole row in registers.  The fused add+RMSNorm reuses that
structure and adds the residual stream, so the add happens on chip: no GM round
trip for the intermediate sum.
"""


import tilelang
import tilelang.ascend.language as T

N_CORES = 64
# The SIMT-usable part of the 216 KiB UB, as in example_rmsnorm.py.
UB_BUDGET = 208 * 1024
MIB = 1 << 20


def _threads_for(rows: int, tile: int) -> int:
    if rows == 1:
        threads = 256 if tile > 4096 else 128
    else:
        threads = 256 if rows == 4 else 512
    return min(threads, tile)


# ---------------------------------------------------------------------------
# P0: fused add + RMSNorm
# ---------------------------------------------------------------------------


def add_rmsnorm(
    batch: int,
    d: int,
    dtype: str = "float32",
    *,
    ctrl_x=None,
    ctrl_r=None,
    ctrl_w=None,
    ctrl_y=None,
    ctrl_res=None,
    ctrl_rstd=None,
):
    """``res = x + r`` and ``y = rmsnorm(res) * w`` in one launch.

    GM access sites: ``W`` (read by every core), ``X`` and ``R`` (each core
    reads its own row tiles once), ``Y``, ``RES`` and ``RSTD`` (stores).
    """
    if d <= 0 or batch <= 0 or batch % N_CORES:
        raise ValueError("add_rmsnorm expects batch divisible by 64 and d > 0")
    TILE = tilelang.next_power_of_2(d)
    N = batch * d
    # UB: x_ub and r_ub are double buffered, y_ub is single buffered, plus w_ub.
    rows = 8
    while rows > 1 and (5 * rows + 1) * d * 4 > UB_BUDGET:
        rows //= 2
    if batch % (N_CORES * rows):
        raise ValueError(f"add_rmsnorm expects batch divisible by {N_CORES * rows}")
    iterations = batch // (N_CORES * rows)
    threads = _threads_for(rows, TILE)

    @T.prim_func
    def main(
        X: T.Tensor((N,), dtype),
        R: T.Tensor((N,), dtype),
        W: T.Tensor((d,), dtype),
        Y: T.Tensor((N,), dtype),
        RES: T.Tensor((N,), dtype),
        RSTD: T.Tensor((batch,), "float32"),
        eps: T.float32,
    ):
        with T.Kernel(N_CORES) as core_id:
            w_ub = T.alloc_shared((d,), dtype)
            x_ub = T.alloc_shared(rows * d, "float32")
            r_ub = T.alloc_shared(rows * d, "float32")
            y_ub = T.alloc_shared(rows * d, "float32")
            z_rstd_ub = T.alloc_shared((rows,), "float32")
            T.annotate_buffer_versions({x_ub: 2, r_ub: 2, y_ub: 1, z_rstd_ub: 2})
            T.copy(W[:d], w_ub[:d], l2_cache_ctrl=ctrl_w)
            for t in T.Pipelined(iterations, num_stages=2):
                row_id = (t * N_CORES + core_id) * rows
                base = row_id * d
                T.copy(X[base : base + rows * d], x_ub, l2_cache_ctrl=ctrl_x)
                T.copy(R[base : base + rows * d], r_ub, l2_cache_ctrl=ctrl_r)
                with T.SimtVF(threads=threads):
                    x_frag = T.alloc_fragment((rows, TILE), "float32")
                    for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
                        x_frag[r, i] = T.if_then_else(i < d, x_ub[r * d + i] + r_ub[r * d + i], T.float32(0))
                    sum_sq = T.alloc_reducer((rows,), "float32", op="sum")
                    T.reducer_init(sum_sq)
                    for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
                        if i < d:
                            T.reducer_update(sum_sq[r], x_frag[r, i] * x_frag[r, i])
                    sum_result = T.alloc_fragment((rows,), "float32")
                    T.finalize_reducer(sum_sq, sum_result)
                    for r in T.Parallel(rows):
                        sum_result[r] = T.rsqrt(sum_result[r] / d + eps)
                    w_frag = T.alloc_fragment((TILE,), "float32")
                    for i in T.Parallel(TILE, coalesced_width=T.int32(1)):
                        w_frag[i] = T.if_then_else(i < d, w_ub[i], T.float32(0))
                    for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
                        if i < d:
                            y_ub[r * d + i] = x_frag[r, i] * sum_result[r] * w_frag[i]
                            # The residual sum is written back in place: r_ub is
                            # free once the add has been consumed.
                            r_ub[r * d + i] = x_frag[r, i]
                    T.copy(sum_result, z_rstd_ub[:rows])
                T.copy(y_ub, Y[base : base + rows * d], l2_cache_ctrl=ctrl_y)
                T.copy(r_ub, RES[base : base + rows * d], l2_cache_ctrl=ctrl_res)
                T.copy(z_rstd_ub[:rows], RSTD[row_id : row_id + rows], l2_cache_ctrl=ctrl_rstd)

    return main


def add_rmsnorm_ref(x, r, w, eps):
    """PyTorch reference of the fused kernel."""
    s = x.float().reshape(-1, w.numel()) + r.float().reshape(-1, w.numel())
    rstd = torch_rsqrt(s.pow(2).mean(-1) + eps)
    y = s * rstd.unsqueeze(-1) * w.float().unsqueeze(0)
    return y, s, rstd


def torch_rsqrt(value):
    import torch

    return torch.rsqrt(value)


# ---------------------------------------------------------------------------
# P0: row-wise softmax (optionally fused scale + additive mask)
# ---------------------------------------------------------------------------


def softmax(
    rows_total: int,
    d: int,
    dtype: str = "float32",
    *,
    scale: float = 1.0,
    mask: str | None = None,
    ctrl_x=None,
    ctrl_mask=None,
    ctrl_y=None,
):
    """``y = softmax(x * scale + mask)`` over the last dimension.

    ``mask`` selects the fused variant: ``None`` is plain softmax, ``"row"``
    reads a per-row additive mask (one GM stream per row tile) and ``"shared"``
    reads one mask vector that every core reuses.
    """
    if d <= 0 or rows_total <= 0 or rows_total % N_CORES:
        raise ValueError("softmax expects rows_total divisible by 64 and d > 0")
    if mask not in (None, "row", "shared"):
        raise ValueError("mask must be None, 'row' or 'shared'")
    TILE = tilelang.next_power_of_2(d)
    N = rows_total * d
    use_row_mask = mask == "row"
    use_shared_mask = mask == "shared"
    # UB: x_ub is double buffered and doubles as the output tile; the row mask
    # needs a second double-buffered tile.
    per_row_tiles = 2 + (2 if use_row_mask else 0)
    rows = 8
    while rows > 1 and per_row_tiles * rows * d * 4 > UB_BUDGET:
        rows //= 2
    if rows_total % (N_CORES * rows):
        raise ValueError(f"softmax expects rows_total divisible by {N_CORES * rows}")
    iterations = rows_total // (N_CORES * rows)
    threads = _threads_for(rows, TILE)

    @T.prim_func
    def main(
        X: T.Tensor((N,), dtype),
        MASK: T.Tensor((N if use_row_mask else d,), dtype),
        Y: T.Tensor((N,), dtype),
    ):
        with T.Kernel(N_CORES) as core_id:
            x_ub = T.alloc_shared(rows * d, "float32")
            m_ub = T.alloc_shared((rows * d) if use_row_mask else d, "float32")
            T.annotate_buffer_versions({x_ub: 2, m_ub: 2 if use_row_mask else 1})
            for t in T.Pipelined(iterations, num_stages=2):
                row_id = (t * N_CORES + core_id) * rows
                base = row_id * d
                T.copy(X[base : base + rows * d], x_ub, l2_cache_ctrl=ctrl_x)
                if use_row_mask:
                    T.copy(MASK[base : base + rows * d], m_ub, l2_cache_ctrl=ctrl_mask)
                if use_shared_mask:
                    T.copy(MASK[:d], m_ub[:d], l2_cache_ctrl=ctrl_mask)
                with T.SimtVF(threads=threads):
                    x_frag = T.alloc_fragment((rows, TILE), "float32")
                    for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
                        if use_row_mask:
                            x_frag[r, i] = T.if_then_else(i < d, x_ub[r * d + i] * scale + m_ub[r * d + i], T.float32(0))
                        if use_shared_mask:
                            x_frag[r, i] = T.if_then_else(i < d, x_ub[r * d + i] * scale + m_ub[i], T.float32(0))
                        if not use_row_mask and not use_shared_mask:
                            x_frag[r, i] = T.if_then_else(i < d, x_ub[r * d + i] * scale, T.float32(0))
                    row_max = T.alloc_reducer((rows,), "float32", op="max")
                    T.reducer_init(row_max)
                    for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
                        if i < d:
                            T.reducer_update(row_max[r], x_frag[r, i])
                    max_result = T.alloc_fragment((rows,), "float32")
                    T.finalize_reducer(row_max, max_result)
                    for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
                        if i < d:
                            x_frag[r, i] = T.exp(x_frag[r, i] - max_result[r])
                    row_sum = T.alloc_reducer((rows,), "float32", op="sum")
                    T.reducer_init(row_sum)
                    for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
                        if i < d:
                            T.reducer_update(row_sum[r], x_frag[r, i])
                    sum_result = T.alloc_fragment((rows,), "float32")
                    T.finalize_reducer(row_sum, sum_result)
                    for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
                        if i < d:
                            x_ub[r * d + i] = x_frag[r, i] / sum_result[r]
                T.copy(x_ub, Y[base : base + rows * d], l2_cache_ctrl=ctrl_y)

    return main


# ---------------------------------------------------------------------------
# P1: LayerNorm
# ---------------------------------------------------------------------------


def layernorm(
    batch: int,
    d: int,
    dtype: str = "float32",
    *,
    ctrl_x=None,
    ctrl_w=None,
    ctrl_b=None,
    ctrl_y=None,
):
    """``y = (x - mean) / sqrt(var + eps) * w + b`` with mean and variance on chip."""
    if d <= 0 or batch <= 0 or batch % N_CORES:
        raise ValueError("layernorm expects batch divisible by 64 and d > 0")
    TILE = tilelang.next_power_of_2(d)
    N = batch * d
    rows = 8
    while rows > 1 and (2 * rows + 2) * d * 4 > UB_BUDGET:
        rows //= 2
    if batch % (N_CORES * rows):
        raise ValueError(f"layernorm expects batch divisible by {N_CORES * rows}")
    iterations = batch // (N_CORES * rows)
    threads = _threads_for(rows, TILE)

    @T.prim_func
    def main(
        X: T.Tensor((N,), dtype),
        W: T.Tensor((d,), dtype),
        B: T.Tensor((d,), dtype),
        Y: T.Tensor((N,), dtype),
        eps: T.float32,
    ):
        with T.Kernel(N_CORES) as core_id:
            w_ub = T.alloc_shared((d,), dtype)
            b_ub = T.alloc_shared((d,), dtype)
            x_ub = T.alloc_shared(rows * d, "float32")
            T.annotate_buffer_versions({x_ub: 2})
            T.copy(W[:d], w_ub[:d], l2_cache_ctrl=ctrl_w)
            T.copy(B[:d], b_ub[:d], l2_cache_ctrl=ctrl_b)
            for t in T.Pipelined(iterations, num_stages=2):
                row_id = (t * N_CORES + core_id) * rows
                base = row_id * d
                T.copy(X[base : base + rows * d], x_ub, l2_cache_ctrl=ctrl_x)
                with T.SimtVF(threads=threads):
                    x_frag = T.alloc_fragment((rows, TILE), "float32")
                    for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
                        x_frag[r, i] = T.if_then_else(i < d, x_ub[r * d + i], T.float32(0))
                    sum_x = T.alloc_reducer((rows,), "float32", op="sum")
                    T.reducer_init(sum_x)
                    for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
                        if i < d:
                            T.reducer_update(sum_x[r], x_frag[r, i])
                    mean = T.alloc_fragment((rows,), "float32")
                    T.finalize_reducer(sum_x, mean)
                    for r in T.Parallel(rows):
                        mean[r] = mean[r] / d
                    sum_var = T.alloc_reducer((rows,), "float32", op="sum")
                    T.reducer_init(sum_var)
                    for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
                        if i < d:
                            T.reducer_update(sum_var[r], (x_frag[r, i] - mean[r]) * (x_frag[r, i] - mean[r]))
                    var = T.alloc_fragment((rows,), "float32")
                    T.finalize_reducer(sum_var, var)
                    for r in T.Parallel(rows):
                        var[r] = T.rsqrt(var[r] / d + eps)
                    w_frag = T.alloc_fragment((TILE,), "float32")
                    b_frag = T.alloc_fragment((TILE,), "float32")
                    for i in T.Parallel(TILE, coalesced_width=T.int32(1)):
                        w_frag[i] = T.if_then_else(i < d, w_ub[i], T.float32(0))
                        b_frag[i] = T.if_then_else(i < d, b_ub[i], T.float32(0))
                    for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
                        if i < d:
                            x_ub[r * d + i] = (x_frag[r, i] - mean[r]) * var[r] * w_frag[i] + b_frag[i]
                T.copy(x_ub, Y[base : base + rows * d], l2_cache_ctrl=ctrl_y)

    return main


# ---------------------------------------------------------------------------
# P1: transpose (strided 2-D GM regions) and its contiguous control
# ---------------------------------------------------------------------------


def transpose(h: int, w: int, th: int, tw: int, dtype: str = "float32", *, ctrl_x=None, ctrl_y=None):
    """``Y[w, h] = X[h, w]`` with 2-D tiles: both GM regions are strided."""
    if h % th or w % tw:
        raise ValueError("transpose expects tile sizes dividing the matrix")
    tiles_h, tiles_w = h // th, w // tw
    total = tiles_h * tiles_w
    if total % N_CORES:
        raise ValueError(f"transpose expects a tile count divisible by {N_CORES}")
    iterations = total // N_CORES
    threads = min(512, th * tw)

    @T.prim_func
    def main(X: T.Tensor((h, w), dtype), Y: T.Tensor((w, h), dtype)):
        with T.Kernel(N_CORES) as core_id:
            x_ub = T.alloc_shared((th, tw), dtype)
            y_ub = T.alloc_shared((tw, th), dtype)
            T.annotate_buffer_versions({x_ub: 2})
            for t in T.serial(iterations):
                tile_id = t * N_CORES + core_id
                i0 = (tile_id // tiles_w) * th
                j0 = (tile_id % tiles_w) * tw
                T.copy(X[i0 : i0 + th, j0 : j0 + tw], x_ub, l2_cache_ctrl=ctrl_x)
                with T.SimtVF(threads=threads):
                    for a, b in T.Parallel(th, tw, coalesced_width=T.int32(1)):
                        y_ub[b, a] = x_ub[a, b]
                T.copy(y_ub, Y[j0 : j0 + tw, i0 : i0 + th], l2_cache_ctrl=ctrl_y)

    return main


def copy_flat(h: int, w: int, tile: int, dtype: str = "float32", *, ctrl_x=None, ctrl_y=None):
    """``Y = X`` with 1-D contiguous tiles: the contiguous control of transpose."""
    n = h * w
    if n % (N_CORES * tile):
        raise ValueError(f"copy_flat expects n divisible by {N_CORES * tile}")
    iterations = n // (N_CORES * tile)
    threads = min(512, tile)

    @T.prim_func
    def main(X: T.Tensor((n,), dtype), Y: T.Tensor((n,), dtype)):
        with T.Kernel(N_CORES) as core_id:
            x_ub = T.alloc_shared((tile,), dtype)
            y_ub = T.alloc_shared((tile,), dtype)
            T.annotate_buffer_versions({x_ub: 2})
            for t in T.serial(iterations):
                base = (t * N_CORES + core_id) * tile
                T.copy(X[base : base + tile], x_ub, l2_cache_ctrl=ctrl_x)
                with T.SimtVF(threads=threads):
                    for i in T.Parallel(tile, coalesced_width=T.int32(1)):
                        y_ub[i] = x_ub[i]
                T.copy(y_ub, Y[base : base + tile], l2_cache_ctrl=ctrl_y)

    return main


def reader(n: int, tile: int, dtype: str = "float32", *, ctrl=None):
    """Read a whole tensor once with the given L2 mode and no GM store.

    Used as the warm-L2 preload: it brings the inputs into L2 with the default
    mode right before the measured kernel.
    """
    if n % (N_CORES * tile):
        raise ValueError(f"reader expects n divisible by {N_CORES * tile}")
    iterations = n // (N_CORES * tile)
    threads = min(512, tile)

    @T.prim_func
    def main(X: T.Tensor((n,), dtype)):
        with T.Kernel(N_CORES) as core_id:
            ub = T.alloc_shared((tile,), dtype)
            sink = T.alloc_shared((tile,), dtype)
            T.annotate_buffer_versions({ub: 2})
            for t in T.serial(iterations):
                base = (t * N_CORES + core_id) * tile
                T.copy(X[base : base + tile], ub, l2_cache_ctrl=ctrl)
                with T.SimtVF(threads=threads):
                    for i in T.Parallel(tile, coalesced_width=T.int32(1)):
                        sink[i] = ub[i]

    return main


def preload_reader(n: int, tile: int, dtype: str = "float32", *, ctrl=None):
    """Same as :func:`reader`, but compiled as a differently named kernel.

    The counter-based warm measurement profiles ``preload + kernel`` in one
    step; both must be distinguishable in the profiler output, so the preload
    kernel deliberately does not use the ``main`` function name.
    """
    if n % (N_CORES * tile):
        raise ValueError(f"preload_reader expects n divisible by {N_CORES * tile}")
    iterations = n // (N_CORES * tile)
    threads = min(512, tile)

    @T.prim_func
    def preload(X: T.Tensor((n,), dtype)):
        with T.Kernel(N_CORES) as core_id:
            ub = T.alloc_shared((tile,), dtype)
            sink = T.alloc_shared((tile,), dtype)
            T.annotate_buffer_versions({ub: 2})
            for t in T.serial(iterations):
                base = (t * N_CORES + core_id) * tile
                T.copy(X[base : base + tile], ub, l2_cache_ctrl=ctrl)
                with T.SimtVF(threads=threads):
                    for i in T.Parallel(tile, coalesced_width=T.int32(1)):
                        sink[i] = ub[i]

    return preload
