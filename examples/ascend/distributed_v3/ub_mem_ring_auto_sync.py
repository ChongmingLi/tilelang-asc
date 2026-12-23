"""Multi-slot UB_MEM ring pull over a shared UB arena with zero manual sync."""

import numpy as np

import tilelang
from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T

BLOCKS = 4
GROUPS = 2
ROWS_PER_GROUP = 24  # 6 iterations per block per group -> exercises 4-slot wraparound across groups
TOTAL_ROWS = GROUPS * ROWS_PER_GROUP
WIDTH = 64  # 256 bytes per FP32 row
RING_SLOTS = 4
ARENA_BYTES = 16 * 1024
BIAS_OFFSET = 0  # [0, 256) bytes
OUT_OFFSET = 1024  # [1024, 1280) bytes
RING_OFFSET = 4096  # [4096, 5120) bytes: 4 x 256-byte FP32 slots


@tilelang.jit(target="ascend", execution_backend="distributed")
def ub_mem_ring_auto_sync():
    @T.prim_func
    def ring_pull_add(
        X: T.Tensor((TOTAL_ROWS, WIDTH), "float32"),
        Bias: T.Tensor((WIDTH,), "float32"),
        Y: T.Tensor((TOTAL_ROWS, WIDTH), "float32"),
    ):
        with T.Kernel(BLOCKS, mesh=(2,)) as (rank, bx):
            arena = T.alloc_shared((ARENA_BYTES,), "uint8")
            bias_ub = T.Buffer((WIDTH,), "float32", data=arena.data, elem_offset=BIAS_OFFSET // 4)
            out_ub = T.Buffer((RING_SLOTS, WIDTH), "float32", data=arena.data, elem_offset=OUT_OFFSET // 4)
            pull_ring = T.Buffer((RING_SLOTS, WIDTH), "float32", data=arena.data, elem_offset=RING_OFFSET // 4)
            T.annotate_manual_multi_buffer({pull_ring: RING_SLOTS, out_ub: RING_SLOTS})

            T.copy(Bias, bias_ub)
            for grp in T.serial(GROUPS):
                for r in T.serial(bx, ROWS_PER_GROUP, BLOCKS):
                    row = grp * ROWS_PER_GROUP + r
                    slot = (grp * 2 + r // BLOCKS) % RING_SLOTS
                    T.copy(T.remote(X[row, :], peer=1 - rank), pull_ring[slot, :])
                    with T.SimdVF():
                        val = T.simd.vadd(T.simd.vld(pull_ring[slot, 0]), T.simd.vld(bias_ub[0]))
                        T.simd.vsts(out_ub[slot, 0], val)
                    T.copy(out_ub[slot, :], Y[row, :])

    return ring_pull_add


# Keep the PrimFunc available to callers that inspect the generated code.
ring_pull_add = ub_mem_ring_auto_sync.get_tir()


def check(ctx, kernel):
    rng = np.random.default_rng(7)
    inputs = rng.standard_normal((2, TOTAL_ROWS, WIDTH), dtype=np.float32)
    biases = rng.standard_normal((2, WIDTH), dtype=np.float32)
    x = dist.alloc_window((TOTAL_ROWS, WIDTH), "float32", ctx=ctx)
    bias = dist.alloc_local((WIDTH,), "float32", mesh=ctx)
    y = dist.alloc_local((TOTAL_ROWS, WIDTH), "float32", mesh=ctx)
    for rank in range(2):
        x.copy_from(rank, inputs[rank])
        bias.copy_from(rank, biases[rank])

    dist.wait(dist.launch(kernel, x, bias, y, ctx=ctx))
    for rank in range(2):
        expected = inputs[1 - rank] + biases[rank][None, :]
        np.testing.assert_allclose(y.numpy(rank), expected, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    from _mesh_example import run_example

    run_example(ub_mem_ring_auto_sync, check)
