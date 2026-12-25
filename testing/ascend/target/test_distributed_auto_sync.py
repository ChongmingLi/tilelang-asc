"""Automatic synchronization for Ascend distributed V3 kernels."""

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
from tilelang.ascend import transform as ascend_transform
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
    assert a.source.index(".WriteNotify(") < a.source.index(".Drain(") < a.source.index("tl_commrw::wait_flag(")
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


def test_disable_auto_schedule_falls_back_to_manual():
    with tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}):
        a = export_source(ub_mem_add_auto_sync.pull_add_auto, backend="aiv_comm")
    assert "#define TL_V3_SYNC_MANAGED 1" not in a.source
    assert "PIPE_MTE2, PIPE_V" not in a.source


def test_default_acquire_orders_subsequent_gm_read():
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
        body.index("tl_commrw::wait_flag(")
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
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            ub = T.alloc_shared((WIDTH,), "float32")
            T.copy(T.remote(X[:], peer=1 - rank), ub)
            T.copy(ub, Payload)
            T.atomic_store(Flag[0], 1, memory_order="release")

    a = export_source(publish_payload, backend="aiv_comm")
    body = _kernel_body(a.source)
    assert "#define TL_V3_SYNC_MANAGED 1" in a.source
    assert "PIPE_ALL" not in a.source
    assert not _has_event7(a.source)
    assert (
        body.index("Payload")
        < body.index("PIPE_MTE3, PIPE_S")
        < body.index("asc_sync_data_barrier(DSB_DDR)")
        < body.index("asc_atomic_exch(")
    )


def test_auto_schedule_preserve_order_freezes_stages():
    WIDTH = 64

    @T.prim_func
    def local_copy(X: T.Tensor((WIDTH,), "float32"), Y: T.Tensor((WIDTH,), "float32")):
        with T.Kernel(1):
            ub = T.alloc_shared((WIDTH,), "float32")
            T.copy(X, ub)
            T.copy(ub, Y)

    mod = tilelang.tvm.IRModule({"main": local_copy})
    mod = tilelang.tvm.tirx.transform.BindTarget(tilelang.tvm.target.Target("ascend"))(mod)
    mod = tilelang.transform.MaterializeKernelLaunch(
        lower_grid_binding=True,
        lower_thread_binding=False,
        default_threads=None,
        unsupported_annotations=["cluster_dims"],
        launch_dim_tags=["cthread"],
    )(mod)
    mod = ascend_transform.NormalizeControlFlowForSchedule()(mod)
    mod = ascend_transform.MaterializeScheduleUnits()(mod)
    mod = ascend_transform.AssignCore()(mod)
    # preserve_order=True bypasses Z3 scheduling and EstimateLatency, freezing
    # every unscheduled unit to stage 0 so InsertSync can run directly.
    mod = ascend_transform.AutoSchedule(preserve_order=True)(mod)

    stages = []

    def visit(node):
        if isinstance(node, tilelang.tvm.tirx.AttrStmt) and node.attr_key == "tl.schedule_unit":
            stages.append(int(node.node["stage"]))

    tilelang.tvm.tirx.stmt_functor.post_order_visit(mod["main"].body, visit)
    assert stages and all(stage == 0 for stage in stages)


def test_mixed_local_and_distributed_module_unified_pipeline():
    from tilelang.backend.module import create_backend_context
    from tilelang.engine.lower import lower_to_host_device_ir

    WIDTH = 64

    @T.prim_func
    def local_add(X: T.Tensor((WIDTH,), "float32"), Y: T.Tensor((WIDTH,), "float32")):
        with T.Kernel(1):
            ub = T.alloc_shared((WIDTH,), "float32")
            T.copy(X, ub)
            T.copy(ub, Y)

    mod = tilelang.tvm.IRModule(
        {
            "local_add": local_add,
            "pull_add_auto": ub_mem_add_auto_sync.pull_add_auto,
        }
    )
    context = create_backend_context("ascend", None, "auto")
    _, device, _, _, _ = lower_to_host_device_ir(mod, context)
    assert "local_add_kernel" in device
    assert "pull_add_auto_kernel" in device
    assert not bool(device["local_add_kernel"].attrs.get("tl.distributed.auto_sync", False))
    assert bool(device["pull_add_auto_kernel"].attrs.get("tl.distributed.auto_sync", False))
