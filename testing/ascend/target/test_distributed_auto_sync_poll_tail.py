"""Regression: Sync-Only must never leave a kernel with zero synchronization.

A window-scope ``T.wait_until`` emits a progress handoff (event 7, S->MTE2).
Sync-Only strips it (``strip_progress_handoffs``) and disables the device
template copy (``TL_V3_SYNC_MANAGED``), expecting ``InsertSync`` to re-create an
acquire edge.  When the poll is the last statement there is no local consumer,
so ``InsertSync`` inserts nothing and the kernel loses *all* synchronization.
``examples/ascend/distributed_v3/ub_ctp_lanes.py`` then hangs on real hardware
(``aclrtSynchronizeStreamWithTimeout``), while the same kernel compiles and runs
correctly with ``tl.ascend_sync_mode="manual"``.
"""

import re

import tilelang
from tilelang import tvm
from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import export_source
from examples.ascend.distributed_v3 import ub_ctp_lanes

_SYNC_RE = re.compile(r"asc_sync_(?:notify|wait)\(")


def _sync_count(source: str) -> int:
    return len(_SYNC_RE.findall(source))


def _trailing_poll_kernel():
    BLOCKS, WIDTH = 32, 128

    @T.prim_func
    def exchange_rows(
        X: T.Tensor((BLOCKS, WIDTH), "float32"),
        Y: T.Tensor((BLOCKS, WIDTH), "float32"),
        Ready: T.Tensor((BLOCKS, 8), "uint64"),
    ):
        with T.Kernel(BLOCKS, mesh=(2,)) as (rank, bx):
            p = 1 - rank
            ch = T.channel(p, protocol="ub_ctp", lane=bx)
            T.write(ch, X[bx, :], T.remote(Y[bx, :], peer=p), notify=(T.remote(Ready[bx, 0], peer=p), 1))
            T.drain(ch)
            T.wait_until(Ready[bx, 0], 1, cond="eq", scope="window")

    return exchange_rows


def test_trailing_window_poll_keeps_synchronization():
    with tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ASCEND_SYNC_MODE: "auto"}):
        a = export_source(_trailing_poll_kernel(), backend="aiv_comm")
    assert _sync_count(a.source) > 0, (
        "Sync-Only stripped the progress handoff and InsertSync inserted nothing: "
        "the kernel lost every synchronization instruction"
    )


def test_ub_ctp_lanes_example_keeps_synchronization():
    with tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ASCEND_SYNC_MODE: "auto"}):
        a = export_source(ub_ctp_lanes.exchange_rows, backend="aiv_comm")
    assert _sync_count(a.source) > 0, "ub_ctp_lanes must not be left without synchronization in auto mode"