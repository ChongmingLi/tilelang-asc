"""Exchange half-rows over UB_MEM and UB_CTP, then reduce the inbox with CCU."""

import numpy as np

import tilelang
from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T

ROWS, HALF = 2, 64
SHAPE = (ROWS, 2 * HALF)


@tilelang.jit(target="ascend", pass_configs={"tl.ascend.mc2_engine": "ccu"})
def mixed_all_reduce():
    @T.prim_func
    def exchange_reduce(x: T.Tensor(SHAPE, "float32"), inbox: T.Tensor(SHAPE, "float32"), y: T.Tensor(SHAPE, "float32")):
        with T.Kernel(ROWS, mesh=(2,)) as (rank, bx):
            # Swap halves so that reducing x directly would give a different result.
            ub = T.alloc_shared((HALF,), "float32")
            T.copy(T.remote(x[bx, HALF:], peer=1 - rank), ub)
            T.ascend_set_flag("MTE2_MTE3", 0)
            T.ascend_wait_flag("MTE2_MTE3", 0)
            T.copy(ub, inbox[bx, :HALF])

            ch = T.channel(1 - rank, protocol="ub_ctp", lane=bx)
            T.read(ch, T.remote(x[bx, :HALF], peer=1 - rank), inbox[bx, HALF:])
            T.drain(ch)

            # The grid-wide commit synchronizes both producers before AIV 0 submits.
            work = T.mc2_all_reduce(inbox, y, op="sum", commit=True)
            T.mc2_wait(work)

    return exchange_reduce


def check(ctx, kernel):
    # Leave the start of the window untouched to detect accidental use as MC2 scratch.
    guard = dist.alloc_window(SHAPE, "float32", ctx=ctx)
    x = dist.alloc_window(SHAPE, "float32", ctx=ctx)
    inbox = dist.alloc_window(SHAPE, "float32", ctx=ctx)
    y = dist.alloc_local(SHAPE, "float32", ctx=ctx)

    inputs = np.arange(2 * ROWS * 2 * HALF, dtype=np.float32).reshape(2, *SHAPE)
    expected = np.roll(inputs[::-1], HALF, axis=-1)
    for rank in range(2):
        guard.copy_from(rank, np.full(SHAPE, -1 - rank, dtype=np.float32))
        x.copy_from(rank, inputs[rank])
        inbox.copy_from(rank, np.full(SHAPE, np.nan, dtype=np.float32))
        y.copy_from(rank, np.full(SHAPE, np.nan, dtype=np.float32))

    dist.wait(kernel(x, inbox, y, ctx=ctx))
    for rank in range(2):
        np.testing.assert_array_equal(x.numpy(rank), inputs[rank], err_msg=f"x, rank {rank}")
        np.testing.assert_array_equal(inbox.numpy(rank), expected[rank], err_msg=f"inbox, rank {rank}")
        np.testing.assert_array_equal(y.numpy(rank), expected.sum(axis=0), err_msg=f"y, rank {rank}")
        np.testing.assert_array_equal(guard.numpy(rank), -1 - rank, err_msg=f"guard, rank {rank}")


if __name__ == "__main__":
    from _mesh_example import run_example

    run_example(mixed_all_reduce, check, mc2_engine="ccu")
