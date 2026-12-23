"""Automatic synchronization (Sync-Only mode) for V3 distributed kernels."""

import re

import pytest
import tilelang
from examples.ascend.distributed_v3 import (
    hybrid_gemm,
    hybrid_gemm_auto_sync,
    ub_ctp_reduce_scatter,
    ub_ctp_reduce_scatter_auto_sync,
    ub_mem_add,
    ub_mem_add_auto_sync,
)
from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import export_source


def _has_event7(source: str) -> bool:
    return bool(re.search(r"asc_sync_(?:notify|wait)\([^)]*\b7\b", source))


def _kernel_body(source: str) -> str:
    idx = source.index("extern \"C\"") if "extern \"C\"" in source else source.index("__global__")
    return source[source.index("{", idx) :]


def test_ub_mem_add_auto_sync():
    a = export_source(ub_mem_add_auto_sync.pull_add_auto, backend="aiv_comm")
    body = _kernel_body(a.source)
    assert a.blocks == ub_mem_add_auto_sync.ROWS
    assert a.protocols == ("ub_mem",)
    assert a.plan == ("pull",)
    assert "#define TL_V3_SYNC_MANAGED 1" in a.source
    assert "PIPE_ALL" not in a.source
    assert not _has_event7(a.source)
    assert "simd_inst::vadd" in a.source
    assert body.index(".Pull(") < body.index("PIPE_MTE2, PIPE_V") < body.index("_simd_vf_0(")
    assert body.index("_simd_vf_0(") < body.index("PIPE_V, PIPE_MTE3")


def test_ub_ctp_reduce_scatter_auto_sync():
    a = export_source(ub_ctp_reduce_scatter_auto_sync.reduce_scatter_auto, backend="aiv_comm")
    body = _kernel_body(a.source)
    assert a.blocks == 1
    assert a.protocols == ("ub_ctp",)
    assert a.plan == ("read", "read", "commit", "drain")
    assert "#define TL_V3_SYNC_MANAGED 1" in a.source
    assert "PIPE_ALL" not in a.source
    assert not _has_event7(a.source)
    assert "simd_inst::vadd" in a.source
    drain_pos = body.index(".Drain(")
    assert (
        drain_pos
        < body.index("PIPE_S, PIPE_MTE2", drain_pos)
        < body.index("Inbox", drain_pos)
        < body.index("PIPE_MTE2, PIPE_V", drain_pos)
        < body.index("_simd_vf_0(", drain_pos)
        < body.index("PIPE_V, PIPE_MTE3", drain_pos)
    )


def test_hybrid_gemm_auto_sync():
    a = export_source(hybrid_gemm_auto_sync.sharded_linear_auto, backend="aiv_comm")
    assert a.mixed and a.blocks == 1
    assert a.protocols == ("ub_mem", "ub_ctp")
    assert a.plan == ("pull", "write", "drain", "wait_until")
    assert "#define TL_V3_SYNC_MANAGED 1" in a.source
    assert "PIPE_ALL" not in a.source
    assert not _has_event7(a.source)
    assert a.source.count("GemmConservative<") == 2
    assert "PIPE_MTE2, PIPE_MTE3" in a.source
    assert "_arrive(" in a.source and "_wait(" in a.source
    assert a.source.index(".WriteNotify(") < a.source.index(".Drain(") < a.source.index(".Poll(")
    assert tuple(a.device_params[i] for i in a.signal_params) == ("Ready",)
    assert {a.device_params[i] for i in a.window_params} == {"X", "Send", "Y", "Ready"}


@pytest.mark.parametrize(
    "func",
    [
        ub_mem_add.pull_add,
        ub_ctp_reduce_scatter.reduce_scatter,
        hybrid_gemm.sharded_linear,
    ],
)
def test_manual_examples_silently_fall_back(func):
    a = export_source(func, backend="aiv_comm")
    assert "#define TL_V3_SYNC_MANAGED 1" not in a.source


def test_sync_mode_manual_disables_auto_sync():
    with tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ASCEND_SYNC_MODE: "manual"}):
        a = export_source(ub_mem_add_auto_sync.pull_add_auto, backend="aiv_comm")
    assert "#define TL_V3_SYNC_MANAGED 1" not in a.source
    assert "PIPE_MTE2, PIPE_V" not in a.source


def test_consume_token_precise_acquire_and_erasure():
    WIDTH = 64

    @T.prim_func
    def token_acquire(
        Scale: T.Tensor((WIDTH,), "float32"),
        LocalX: T.Tensor((WIDTH,), "float32"),
        Act: T.Tensor((WIDTH,), "float32"),
        Ready: T.Tensor((1,), "uint64"),
        Y: T.Tensor((WIDTH,), "float32"),
    ):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            s_ub = T.alloc_shared((WIDTH,), "float32")
            lx_ub = T.alloc_shared((WIDTH,), "float32")
            act_ub = T.alloc_shared((WIDTH,), "float32")
            out_ub = T.alloc_shared((WIDTH,), "float32")

            # Prefetch Scale before waiting on the remote activation.
            T.copy(Scale, s_ub)
            tok = T.wait_until(Ready[0], 1, cond="eq", scope="window")
            # Unrelated local load should NOT be blocked by the acquire token.
            T.copy(LocalX, lx_ub)
            act_ready = T.consume_token(Act, tok)
            T.copy(act_ready, act_ub)

            with T.SimdVF():
                tmp = T.simd.vadd(T.simd.vld(s_ub[0]), T.simd.vld(lx_ub[0]))
                res = T.simd.vadd(tmp, T.simd.vld(act_ub[0]))
                T.simd.vsts(out_ub[0], res)
            T.copy(out_ub, Y)

    a = export_source(token_acquire, backend="aiv_comm")
    body = _kernel_body(a.source)
    assert "#define TL_V3_SYNC_MANAGED 1" in a.source
    assert "ascend_consume_token" not in a.source
    assert "PIPE_ALL" not in a.source
    assert not _has_event7(a.source)
    # Scale prefetch precedes Poll; LocalX load precedes WaitFlag<S_MTE2>; Act load follows WaitFlag<S_MTE2>.
    scale_pos = body.index("Scale")
    poll_pos = body.index(".Poll(")
    dsb_pos = body.index("asc_sync_data_barrier(DSB_DDR)")
    localx_pos = body.index("LocalX")
    wait_s_mte2_pos = body.index("asc_sync_wait(PIPE_S, PIPE_MTE2")
    act_pos = body.index("Act")
    assert scale_pos < poll_pos < dsb_pos < localx_pos < wait_s_mte2_pos < act_pos


def test_default_acquire_without_consume_token():
    WIDTH = 64

    @T.prim_func
    def default_acquire(
        Act: T.Tensor((WIDTH,), "float32"),
        Ready: T.Tensor((1,), "uint64"),
        Y: T.Tensor((WIDTH,), "float32"),
    ):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            act_ub = T.alloc_shared((WIDTH,), "float32")
            T.wait_until(Ready[0], 1, cond="eq", scope="window")
            T.copy(Act, act_ub)
            T.copy(act_ub, Y)

    a = export_source(default_acquire, backend="aiv_comm")
    body = _kernel_body(a.source)
    assert "#define TL_V3_SYNC_MANAGED 1" in a.source
    assert "PIPE_ALL" not in a.source
    assert not _has_event7(a.source)
    assert (
        body.index(".Poll(")
        < body.index("asc_sync_data_barrier(DSB_DDR)")
        < body.index("PIPE_S, PIPE_MTE2")
        < body.index("Act")
    )


def test_release_atomic_store_auto_inserts_mte3_s():
    WIDTH = 64

    @T.prim_func
    def publish_payload(
        X: T.Tensor((WIDTH,), "float32"),
        Payload: T.Tensor((WIDTH,), "float32"),
        Flag: T.Tensor((1,), "uint64"),
    ):
        with T.Kernel(1):
            ub = T.alloc_shared((WIDTH,), "float32")
            T.copy(X, ub)
            T.copy(ub, Payload)
            T.atomic_store(Flag[0], 1, memory_order="release")

    with tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ASCEND_SYNC_MODE: "sync_only"}):
        src = tilelang.lower(publish_payload, target="ascend", runtime_only=True).kernel_source
    body = _kernel_body(src)
    assert "PIPE_ALL" not in src
    assert not _has_event7(src)
    assert (
        body.index("Payload")
        < body.index("PIPE_MTE3, PIPE_S")
        < body.index("asc_sync_data_barrier(DSB_DDR)")
        < body.index("asc_atomic_exch(")
    )
