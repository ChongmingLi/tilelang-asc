"""Phase 2 auto-sync tests: 1D byte-span Z3 aliasing, multi-slot rings, and T.sync_scope."""

import re

import pytest
import tilelang
from examples.ascend.distributed_v3 import ub_mem_ring_auto_sync
from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import export_source


def _kernel_body(source: str) -> str:
    idx = source.index('extern "C"') if 'extern "C"' in source else source.index("__global__")
    return source[source.index("{", idx) :]


def _has_event7(source: str) -> bool:
    return bool(re.search(r"asc_sync_(?:notify|wait)\([^)]*\b7\b", source))


def test_ub_byte_span_disjoint_views_no_false_sync():
    """Distinct typed/offset views in one 192 KiB UB arena prove zero false conflict."""
    ARENA = 192 * 1024

    @T.prim_func
    def disjoint_arena(
        A: T.Tensor((1024,), "uint8"),
        B: T.Tensor((1024,), "uint8"),
        C: T.Tensor((256,), "int32"),
        OutA: T.Tensor((1024,), "uint8"),
        OutB: T.Tensor((1024,), "uint8"),
    ):
        with T.Kernel(1):
            arena = T.alloc_shared((ARENA,), "uint8")
            fc1_ub = T.Buffer((65536,), "uint8", data=arena.data, elem_offset=0)
            pull_slot = T.Buffer((7392,), "uint8", data=arena.data, elem_offset=75776)
            records = T.view(arena, (ARENA // 4,), "int32")

            # Write fc1_ub [0, 1024) on MTE2, then write records [147456, 148480) on MTE2,
            # then copy fc1_ub out on MTE3 while loading pull_slot [75776, 76800) on MTE2.
            # Because fc1_ub and pull_slot are disjoint in bytes, MTE3(fc1_ub) -> MTE2(pull_slot)
            # must NOT emit an MTE3_MTE2 WAR barrier!
            T.copy(A, fc1_ub[:1024])
            T.copy(C, records[36864 : 36864 + 256])
            T.copy(fc1_ub[:1024], OutA)
            T.copy(B, pull_slot[:1024])
            T.copy(pull_slot[:1024], OutB)

    with tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ASCEND_SYNC_MODE: "sync_only"}):
        src = tilelang.lower(disjoint_arena, target="ascend", runtime_only=True).kernel_source
    body = _kernel_body(src)
    assert "PIPE_ALL" not in src
    # Genuine RAW syncs (MTE2 -> MTE3) exist, but NO false MTE3 -> MTE2 WAR between disjoint views!
    assert "PIPE_MTE2, PIPE_MTE3" in body
    assert "PIPE_MTE3, PIPE_MTE2" not in body


def test_ub_byte_span_overlapping_views_still_syncs():
    """Overlapping views of different dtypes on one UB arena MUST still synchronize."""

    @T.prim_func
    def overlapping_arena(
        A: T.Tensor((256,), "float32"),
        B: T.Tensor((1024,), "uint8"),
        OutA: T.Tensor((256,), "float32"),
        OutB: T.Tensor((1024,), "uint8"),
    ):
        with T.Kernel(1):
            arena = T.alloc_shared((4096,), "uint8")
            # view_a covers bytes [0, 1024); view_b covers bytes [512, 1536) -> overlaps [512, 1024)!
            view_a = T.Buffer((256,), "float32", data=arena.data, elem_offset=0)
            view_b = T.Buffer((1024,), "uint8", data=arena.data, elem_offset=512)

            T.copy(A, view_a)
            T.copy(view_a, OutA)
            T.copy(B, view_b)
            T.copy(view_b, OutB)

    with tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ASCEND_SYNC_MODE: "sync_only"}):
        src = tilelang.lower(overlapping_arena, target="ascend", runtime_only=True).kernel_source
    body = _kernel_body(src)
    assert "PIPE_MTE2, PIPE_MTE3" in body
    assert "PIPE_MTE3, PIPE_MTE2" in body


def test_ep8_routes_pack_auto_sync():
    """ep8_routes pack_planes style kernel compiles cleanly with 0 manual flags and 0 PIPE_ALL."""
    STRIDE = 344064

    @T.prim_func
    def pack_planes_auto(
        x: T.Tensor((327680,), "uint8"),
        sf: T.Tensor((10240,), "uint8"),
        ids: T.Tensor((3072,), "uint8"),
        probs: T.Tensor((1536,), "uint8"),
        tx: T.Tensor((STRIDE,), "uint8"),
    ):
        with T.Kernel(32) as bx:
            scratch = T.alloc_shared((10752,), "uint8")
            T.copy(x[bx * 10240 : bx * 10240 + 10240], scratch[:10240])
            T.copy(sf[bx * 320 : bx * 320 + 320], scratch[10240:10560])
            T.copy(ids[bx * 96 : bx * 96 + 96], scratch[10560:10656])
            if bx < 16:
                T.copy(probs[bx * 96 : bx * 96 + 96], scratch[10656:10752])
            T.copy(scratch[:10240], tx[bx * 10240 : bx * 10240 + 10240])
            T.copy(scratch[10240:10560], tx[327680 + bx * 320 : 328000 + bx * 320])
            T.copy(scratch[10560:10656], tx[337920 + bx * 96 : 338016 + bx * 96])
            if bx < 16:
                T.copy(scratch[10656:10752], tx[340992 + bx * 96 : 341088 + bx * 96])

    with tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ASCEND_SYNC_MODE: "sync_only"}):
        src = tilelang.lower(pack_planes_auto, target="ascend", runtime_only=True).kernel_source
    body = _kernel_body(src)
    assert "PIPE_ALL" not in src
    assert "PIPE_MTE2, PIPE_MTE3" in body


def test_pull_expert_rows_6_slot_strided_nested_ring():
    """6-slot strided nested ring on shared UB arena produces 1:1 seed/slot/drain flags."""
    CORES = 32
    PULL_SLOTS = 6
    ROW_BYTES = 256
    ARENA = 192 * 1024

    @T.prim_func
    def pull_ring_kernel(
        Src: T.Tensor((512, ROW_BYTES), "uint8"),
        Dst: T.Tensor((512, ROW_BYTES), "uint8"),
        Lengths: T.Tensor((4,), "int32"),
        Fc1Out: T.Tensor((1024,), "uint8"),
    ):
        with T.Kernel(CORES) as core:
            arena = T.alloc_shared((ARENA,), "uint8")
            fc1_ub = T.Buffer((65536,), "uint8", data=arena.data, elem_offset=0)
            pull_ring = T.Buffer((PULL_SLOTS, ROW_BYTES), "uint8", data=arena.data, elem_offset=75776)
            T.annotate_manual_multi_buffer({pull_ring: PULL_SLOTS})

            # Unrelated non-ring view on the same arena before the ring loop.
            T.copy(Src[0, :ROW_BYTES], fc1_ub[:ROW_BYTES])
            T.copy(fc1_ub[:ROW_BYTES], Fc1Out[:ROW_BYTES])

            for expert in T.serial(4):
                for row in T.serial(core, Lengths[expert], CORES):
                    slot = (expert * 3 + row // CORES) % PULL_SLOTS
                    T.copy(Src[expert * 128 + row, :], pull_ring[slot, :])
                    T.copy(pull_ring[slot, :], Dst[expert * 128 + row, :])

    with tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ASCEND_SYNC_MODE: "sync_only"}):
        src = tilelang.lower(pull_ring_kernel, target="ascend", runtime_only=True).kernel_source
    body = _kernel_body(src)
    assert "PIPE_ALL" not in src
    # Verify 6-slot MTE3_MTE2 seed (0..5) and drain (0..5) at kernel boundaries.
    for slot_id in range(PULL_SLOTS):
        assert f"asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>({slot_id}))" in body
        assert f"asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>({slot_id}))" in body
    # Inside the nested loop, per-slot dynamic flag IDs are used (no extra outer-loop constant stall).
    loop_start = body.index("for (int32_t expert")
    loop_end = body.rindex("}")
    # Only the 6 boundary seeds before `for expert`, and per-slot dynamic wait/notify inside!
    pre_loop = body[:loop_start]
    assert pre_loop.count("asc_sync_notify(PIPE_MTE3, PIPE_MTE2") == PULL_SLOTS
    # Inside `for expert` (before inner loop), NO outer-loop MTE3_MTE2 stall!
    inner_start = body.index("for (int32_t ", loop_start + 1)
    between_loops = body[loop_start:inner_start]
    assert "PIPE_MTE3, PIPE_MTE2" not in between_loops
    # No false MTE3_MTE2 conflict between fc1_ub and pull_ring before the loop.
    assert pre_loop.count("asc_sync_wait(PIPE_MTE3, PIPE_MTE2") == 0
    # Per-slot dynamic flag expression `(expert * 3 + ...) % 6` is emitted inside the loop.
    assert "% 6" in body[inner_start:]


def test_dynamic_counter_4_slot_return_ring():
    """4-slot return ring indexed by a dynamic counter slot = sent % 4 emits 4-slot flags."""
    RETURN_SLOTS = 4
    ROW_BYTES = 256

    @T.prim_func
    def return_ring_kernel(
        Src: T.Tensor((32, ROW_BYTES), "uint8"),
        Mask: T.Tensor((32,), "int32"),
        Dst: T.Tensor((32, ROW_BYTES), "uint8"),
    ):
        with T.Kernel(1):
            arena = T.alloc_shared((16384,), "uint8")
            return_ring = T.Buffer((RETURN_SLOTS, ROW_BYTES), "uint8", data=arena.data, elem_offset=4096)
            T.annotate_manual_multi_buffer({return_ring: RETURN_SLOTS})
            sent = T.alloc_var("int32", 0)
            for i in T.serial(32):
                if Mask[i] > 0:
                    slot = sent % RETURN_SLOTS
                    T.copy(Src[i, :], return_ring[slot, :])
                    T.copy(return_ring[slot, :], Dst[i, :])
                    sent = sent + 1

    with tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ASCEND_SYNC_MODE: "sync_only"}):
        src = tilelang.lower(return_ring_kernel, target="ascend", runtime_only=True).kernel_source
    body = _kernel_body(src)
    assert "PIPE_ALL" not in src
    for slot_id in range(RETURN_SLOTS):
        assert f"asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>({slot_id}))" in body
        assert f"asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>({slot_id}))" in body


def test_sync_scope_manual_exempts_intra_and_syncs_boundaries():
    """T.sync_scope('manual') preserves manual flags, avoids whole-kernel fallback, and syncs boundaries."""
    ROWS, WIDTH = 4, 64

    @T.prim_func
    def scoped_kernel(
        X: T.Tensor((ROWS, WIDTH), "float32"),
        Z: T.Tensor((ROWS, WIDTH), "float32"),
        Y: T.Tensor((ROWS, WIDTH), "float32"),
    ):
        with T.Kernel(ROWS, mesh=(2,)) as (rank, row):
            local = T.alloc_shared((WIDTH,), "float32")
            remote = T.alloc_shared((WIDTH,), "float32")
            extra = T.alloc_shared((WIDTH,), "float32")
            total = T.alloc_shared((WIDTH,), "float32")
            final = T.alloc_shared((WIDTH,), "float32")

            # Auto-synced prefix: load extra on MTE2, consumed after manual scope.
            T.copy(Z[row, :], extra)

            # Manual escape hatch: user explicitly owns MTE2->V sync using event 3.
            with T.sync_scope("manual"):
                T.copy(X[row, :], local)
                T.copy(T.remote(X[row, :], peer=1 - rank), remote)
                T.ascend_set_flag("MTE2_V", 3)
                T.ascend_wait_flag("MTE2_V", 3)
                with T.SimdVF():
                    val = T.simd.vadd(T.simd.vld(local[0]), T.simd.vld(remote[0]))
                    T.simd.vsts(total[0], val)

            # Auto-synced suffix: reads `extra` (from prefix MTE2) and `total` (from manual V),
            # then copies `final` to Y (auto V->MTE3!).
            with T.SimdVF():
                out = T.simd.vadd(T.simd.vld(total[0]), T.simd.vld(extra[0]))
                T.simd.vsts(final[0], out)
            T.copy(final, Y[row, :])

    a = export_source(scoped_kernel, backend="aiv_comm")
    body = _kernel_body(a.source)
    # Did NOT fall back to whole-kernel manual mode!
    assert "#define TL_V3_SYNC_MANAGED 1" in a.source
    assert "PIPE_ALL" not in a.source
    assert not _has_event7(a.source)
    # User's manual MTE2_V(3) is preserved inside the manual block.
    assert "asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(3))" in body
    assert "asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(3))" in body
    # Auto-allocated MTE2_V (guarding prefix `extra` -> suffix VF) does NOT collide with event 3!
    mte2_v_notifies = re.findall(r"asc_sync_notify\(PIPE_MTE2, PIPE_V, static_cast<event_t>\((\d+)\)\)", body)
    assert "3" in mte2_v_notifies
    assert any(ev != "3" for ev in mte2_v_notifies)
    # Auto-inserted boundary V_MTE3 guards suffix VF -> Y copy!
    assert body.index("_simd_vf_1(") < body.index("PIPE_V, PIPE_MTE3") < body.index("Y[")


def test_sync_scope_manual_under_manual_mode_stripped():
    """T.sync_scope('manual') is cleanly stripped when whole-kernel mode is manual."""
    ROWS, WIDTH = 4, 64

    @T.prim_func
    def manual_scoped(X: T.Tensor((ROWS, WIDTH), "float32"), Y: T.Tensor((ROWS, WIDTH), "float32")):
        with T.Kernel(ROWS, mesh=(2,)) as (rank, row):
            tmp = T.alloc_shared((WIDTH,), "float32")
            with T.sync_scope("manual"):
                T.copy(T.remote(X[row, :], peer=1 - rank), tmp)
                T.ascend_set_flag("MTE2_MTE3", 0)
                T.ascend_wait_flag("MTE2_MTE3", 0)
                T.copy(tmp, Y[row, :])

    with tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ASCEND_SYNC_MODE: "manual"}):
        a = export_source(manual_scoped, backend="aiv_comm")
    assert "#define TL_V3_SYNC_MANAGED 1" not in a.source
    assert "tl.ascend_sync_scope" not in a.source
    assert "PIPE_MTE2, PIPE_MTE3" in a.source


def test_sync_scope_invalid_mode():
    with pytest.raises(ValueError, match="auto.*manual"):
        T.sync_scope("invalid")


def test_ub_mem_ring_auto_sync_export():
    """Dual-NPU multi-slot UB_MEM ring example exports clean 4-slot flags with 0 PIPE_ALL."""
    a = export_source(ub_mem_ring_auto_sync.ring_pull_add, backend="aiv_comm")
    body = _kernel_body(a.source)
    assert a.blocks == ub_mem_ring_auto_sync.BLOCKS
    assert a.protocols == ("ub_mem",)
    assert a.plan == ("pull",)
    assert "#define TL_V3_SYNC_MANAGED 1" in a.source
    assert "PIPE_ALL" not in a.source
    assert not _has_event7(a.source)
    # 4-slot V_MTE2 and MTE3_V rings seeded/drained across nested grp/r loops.
    for slot_id in range(ub_mem_ring_auto_sync.RING_SLOTS):
        assert f"asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>({slot_id}))" in body
        assert f"asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>({slot_id}))" in body
        assert f"asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>({slot_id}))" in body
        assert f"asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>({slot_id}))" in body
