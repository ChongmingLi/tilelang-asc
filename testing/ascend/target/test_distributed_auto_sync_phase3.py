"""Phase 3 tests: T.CrossCoreRing, per-core explicit Cube/Vector Sync-Only, and MegaMoE."""

from __future__ import annotations

from collections import Counter
import importlib.util
from pathlib import Path
import re

import pytest
import tilelang
from tilelang import tvm
from tilelang.ascend import language as T
from tilelang.ascend import transform as ascend_transform
from tilelang.ascend.distributed.codegen import export_source
from tilelang.ascend.transform.cross_core_ring import lower_cross_core_rings
from tvm import IRModule, tirx

_REPO_ROOT = Path(__file__).resolve().parents[3]
_EXAMPLES_DIR = _REPO_ROOT / "examples" / "ascend" / "distributed_v3"


def _load_example(filename: str):
    path = _EXAMPLES_DIR / filename
    spec = importlib.util.spec_from_file_location(f"_phase3_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module, path


def _collect_cross_core_calls(stmt):
    found = []

    def visit(node):
        if isinstance(node, tirx.Call) and hasattr(node.op, "name"):
            if node.op.name in {"tl.ascend_cross_core_set_flag", "tl.ascend_cross_core_wait_flag"}:
                found.append((node.op.name, int(node.args[0].value), str(node.args[1].value), node.args[2]))

    tirx.stmt_functor.post_order_visit(stmt, visit)
    return found


def test_cross_core_ring_bank_allocation_and_asymmetric_pipe_inference():
    @T.prim_func
    def mixed_three_rings(
        W: T.Tensor((3, 16, 16), "float16"),
        Out1: T.Tensor((16, 16), "float16"),
        Out2: T.Tensor((16, 16), "float32"),
        Flags: T.Tensor((32,), "uint32"),
    ):
        with T.MixedKernel(1, sids=2) as (bx, sid):
            l1_ring = T.alloc_l1((3, 16, 16), "float16")
            ub_shared = T.alloc_shared((16, 16), "float16")
            weight_ring = T.CrossCoreRing(l1_ring, slots=3, producer="vector0", consumer="cube", name="weight_ring")
            fc1_pipe = T.CrossCoreRing(ub_shared, slots=1, producer="cube", consumer="vector1", name="fc1_pipe")
            fc2_tickets = T.CrossCoreRing(Out2, slots=2, producer="cube", consumer="vector1", name="fc2_tickets")

            with T.Cube():
                a_l1 = T.alloc_l1((16, 16), "float16")
                a_l0 = T.alloc_l0a((16, 16), "float16")
                b_l0 = T.alloc_l0b((16, 16), "float16")
                acc = T.alloc_l0c((16, 16), "float32")
                T.copy(W[0, :, :], a_l1)
                T.copy(a_l1, a_l0)
                with weight_ring.consume(0):
                    T.copy(l1_ring[0, :, :], b_l0)
                T.gemm(a_l0, b_l0, acc, clear_accum=True)
                with fc1_pipe.produce(0):
                    T.copy(acc, ub_shared)
                with fc2_tickets.produce(1):
                    T.copy(acc, Out2)

            with T.Vector():
                if sid == 0:
                    stage = T.alloc_shared((16, 16), "float16")
                    T.copy(W[0, :, :], stage)
                    with weight_ring.produce(0):
                        T.copy(stage, l1_ring[0, :, :])
                else:
                    with fc1_pipe.consume(0):
                        with T.SimdVF():
                            m = T.simd.pset(16)
                            v = T.simd.vld(ub_shared[0, 0])
                            T.simd.vsts(ub_shared[0, 0], v, m, dist="NORM_B16")
                        T.copy(ub_shared, Out1)
                    with fc2_tickets.consume(1):
                        Flags[0] = T.uint32(1)

    mod = tilelang.transform.MaterializeKernelLaunch(
        lower_grid_binding=True,
        lower_thread_binding=False,
        default_threads=None,
        unsupported_annotations=["cluster_dims"],
        launch_dim_tags=["cthread"],
    )(IRModule({"main": mixed_three_rings}))
    mod = lower_cross_core_rings(mod)
    func = mod["main"]

    # Partition calls by CUBE vs VECTOR branches.
    cube_calls = []
    aiv0_calls = []
    aiv1_calls = []

    def inspect_blocks(stmt):
        if isinstance(stmt, tirx.SBlock):
            if stmt.name_hint == "CUBE":
                cube_calls.extend(_collect_cross_core_calls(stmt.body))
                return
            if stmt.name_hint == "VECTOR":
                def find_if(node):
                    if isinstance(node, tirx.IfThenElse):
                        aiv0_calls.extend(_collect_cross_core_calls(node.then_case))
                        aiv1_calls.extend(_collect_cross_core_calls(node.else_case))
                        return False
                    return True

                tirx.stmt_functor.pre_order_visit(stmt.body, find_if)
                return
        if isinstance(stmt, tirx.SBlockRealize):
            inspect_blocks(stmt.block)
            return
        if hasattr(stmt, "body"):
            inspect_blocks(stmt.body)
        elif isinstance(stmt, tirx.SeqStmt):
            for c in stmt.seq:
                inspect_blocks(c)

    inspect_blocks(func.body)

    # weight_ring (AIV0 <-> Cube): slots 0..2 on both Cube and AIV0, MTE3 / MTE1.
    assert any(op == "tl.ascend_cross_core_set_flag" and pipe == "PIPE_MTE3" and int(fid.value) == 0 for op, _, pipe, fid in aiv0_calls)
    assert any(op == "tl.ascend_cross_core_wait_flag" and pipe == "PIPE_MTE1" and int(fid.value) == 0 for op, _, pipe, fid in cube_calls)
    # Seed on Cube for weight_ring covers 0, 1, 2; drain on AIV0 covers 0, 1, 2.
    cube_mte1_sets = [int(fid.value) for op, _, pipe, fid in cube_calls if op == "tl.ascend_cross_core_set_flag" and pipe == "PIPE_MTE1"]
    aiv0_mte3_waits = [int(fid.value) for op, _, pipe, fid in aiv0_calls if op == "tl.ascend_cross_core_wait_flag" and pipe == "PIPE_MTE3"]
    assert sorted(cube_mte1_sets) == [0, 0, 1, 2]
    assert sorted(aiv0_mte3_waits) == [0, 0, 1, 2]

    # fc1_pipe (Cube -> AIV1): bank 16 on Cube, local 0 on AIV1; asymmetric PIPE_V wait + PIPE_MTE3 arrive!
    assert any(op == "tl.ascend_cross_core_wait_flag" and pipe == "PIPE_V" and int(fid.value) == 0 for op, _, pipe, fid in aiv1_calls)
    assert any(op == "tl.ascend_cross_core_set_flag" and pipe == "PIPE_MTE3" and int(fid.value) == 0 for op, _, pipe, fid in aiv1_calls)
    assert any(op == "tl.ascend_cross_core_set_flag" and pipe == "PIPE_FIX" and int(fid.value) == 16 for op, _, pipe, fid in cube_calls)

    # fc2_tickets (Cube -> AIV1): non-overlapping bank 17..18 on Cube, local 1..2 on AIV1; PIPE_FIX / PIPE_S.
    assert any(op == "tl.ascend_cross_core_set_flag" and pipe == "PIPE_FIX" and int(fid.value) == 18 for op, _, pipe, fid in cube_calls)
    assert any(op == "tl.ascend_cross_core_wait_flag" and pipe == "PIPE_S" and int(fid.value) == 2 for op, _, pipe, fid in aiv1_calls)
    assert any(op == "tl.ascend_cross_core_set_flag" and pipe == "PIPE_S" and int(fid.value) == 2 for op, _, pipe, fid in aiv1_calls)


def test_cross_core_ring_validation_errors():
    # Invalid role pairing (vector0 -> vector1 is illegal for Mode-4)
    with pytest.raises(ValueError, match="must connect 'cube' with a vector role"):
        T.CrossCoreRing(None, slots=1, producer="vector0", consumer="vector1")

    # Out-of-range slots
    with pytest.raises(ValueError, match=r"\[1, 16\]"):
        T.CrossCoreRing(None, slots=17, producer="cube", consumer="vector0")

    # Mismatched core placement (producer='cube' used in Vector)
    @T.prim_func
    def wrong_core(A: T.Tensor((16,), "float32")):
        with T.MixedKernel(1, sids=1) as (bx, sid):
            ring = T.CrossCoreRing(A, slots=1, producer="cube", consumer="vector0", name="bad")
            with T.Cube():
                with ring.consume(0):
                    A[0] = T.float32(0)
            with T.Vector(1):
                with ring.produce(0):
                    A[0] = T.float32(1)

    with pytest.raises(ValueError, match="requires role 'vector0'"):
        lower_cross_core_rings(IRModule({"main": wrong_core}))

    # vector1 inside T.Vector(1)
    @T.prim_func
    def wrong_subcore(A: T.Tensor((16,), "float32")):
        with T.MixedKernel(1, sids=1) as (bx, sid):
            ring = T.CrossCoreRing(A, slots=1, producer="cube", consumer="vector1", name="bad_sub")
            with T.Cube():
                with ring.produce(0):
                    A[0] = T.float32(0)
            with T.Vector(1):
                with ring.consume(0):
                    A[0] = T.float32(1)

    with pytest.raises(ValueError, match="requires role 'vector1'"):
        lower_cross_core_rings(IRModule({"main": wrong_subcore}))

    # Unbalanced split-phase acquire without release
    @T.prim_func
    def unbalanced(A: T.Tensor((16,), "float32")):
        with T.MixedKernel(1, sids=1) as (bx, sid):
            ring = T.CrossCoreRing(A, slots=1, producer="cube", consumer="vector0", name="unbal")
            with T.Cube():
                ring.acquire_produce(0)
            with T.Vector(1):
                with ring.consume(0):
                    A[0] = T.float32(1)

    with pytest.raises(ValueError, match="unbalanced acquire_produce/release_produce"):
        lower_cross_core_rings(IRModule({"main": unbalanced}))

    # Bank exhaustion (>16 slots on one AIV bank)
    @T.prim_func
    def bank_overflow(A: T.Tensor((16,), "float32")):
        with T.MixedKernel(1, sids=1) as (bx, sid):
            r1 = T.CrossCoreRing(A, slots=10, producer="cube", consumer="vector0", name="r1")
            r2 = T.CrossCoreRing(A, slots=8, producer="cube", consumer="vector0", name="r2")
            with T.Cube():
                with r1.produce(0):
                    A[0] = T.float32(0)
                with r2.produce(0):
                    A[0] = T.float32(1)
            with T.Vector(1):
                with r1.consume(0):
                    A[0] = T.float32(2)
                with r2.consume(0):
                    A[0] = T.float32(3)

    with pytest.raises(ValueError, match="cannot allocate 8 contiguous Mode-4 flag"):
        lower_cross_core_rings(IRModule({"main": bank_overflow}))


@pytest.mark.parametrize("sync_mode", ["sync_only", "auto"])
def test_hybrid_gemm_ring_auto_sync_codegen(sync_mode):
    mod, path = _load_example("hybrid_gemm_ring_auto_sync.py")
    src_text = path.read_text(encoding="utf-8")
    for forbidden in (
        "ascend_pipe_barrier",
        "ascend_set_flag",
        "ascend_wait_flag",
        "ascend_cross_core_set_flag",
        "ascend_cross_core_wait_flag",
    ):
        assert forbidden not in src_text

    with tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ASCEND_SYNC_MODE: sync_mode}):
        code = export_source(mod.sharded_linear_ring_auto_sync).source
    assert "TL_V3_SYNC_MANAGED" in code
    assert "asc_sync();" not in code, f"Unexpected PIPE_ALL in hybrid_gemm_ring_auto_sync ({sync_mode}):\n{code}"
    assert "static_cast<event_t>(7)" not in code
    # Both peer_x_ring (id 0) and send_ring (id 1) lowered to Mode-4 intra_arrive/wait.
    assert "asc_sync_intra_arrive(PIPE_MTE3, 0)" in code
    assert "asc_sync_intra_wait(PIPE_MTE2, 0)" in code
    assert "asc_sync_intra_arrive(PIPE_FIX, 1)" in code
    assert "asc_sync_intra_wait(PIPE_S, 1)" in code
    # Automatic L1 intra-core sync inserted in both Cube and Vector.
    assert "asc_sync_notify(PIPE_MTE2, PIPE_MTE3" in code
    assert "asc_sync_notify(PIPE_MTE2, PIPE_MTE1" in code
    assert "asc_sync_notify(PIPE_M, PIPE_FIX" in code


def test_dual_subcore_ring_sync_only_codegen():
    M, K, N = 32, 64, 64

    @T.prim_func
    def dual_subcore_ring(
        X: T.Tensor((M, K), "float32"),
        W: T.Tensor((N, K), "float32"),
        StageIn: T.Tensor((M, K), "float32"),
        StageOut: T.Tensor((M, N), "float32"),
        Y: T.Tensor((M, N), "float32"),
    ):
        with T.MixedKernel(1, sids=2) as (bx, sid):
            in_ring = T.CrossCoreRing(StageIn, slots=1, producer="vector0", consumer="cube", name="in_ring")
            out_ring = T.CrossCoreRing(StageOut, slots=1, producer="cube", consumer="vector1", name="out_ring")

            with T.Cube():
                x_l1 = T.alloc_l1((M, K), "float32")
                w_l1 = T.alloc_l1((N, K), "float32")
                acc = T.alloc_l0c((M, N), "float32")
                T.set_hf32_mode(None)
                T.copy(W, w_l1)
                with in_ring.consume(0):
                    T.copy(StageIn, x_l1)
                T.gemm(x_l1, w_l1, acc, transpose_B=True, clear_accum=True)
                with out_ring.produce(0):
                    T.copy(acc, StageOut)

            with T.Vector():
                if sid == 0:
                    ub0 = T.alloc_shared((M, K), "float32")
                    T.copy(X, ub0)
                    with in_ring.produce(0):
                        T.copy(ub0, StageIn)
                else:
                    ub1 = T.alloc_shared((M, N), "float32")
                    with out_ring.consume(0):
                        T.copy(StageOut, ub1)
                    T.copy(ub1, Y)

    with tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ASCEND_SYNC_MODE: "sync_only"}):
        artifact = tilelang.lower(dual_subcore_ring, target="ascend")
    code = artifact.kernel_source
    assert "asc_sync();" not in code
    # Cube talks to AIV0 via ID 0 and AIV1 via ID 16.
    assert "asc_sync_intra_wait(PIPE_MTE2, 0)" in code
    assert "asc_sync_intra_arrive(PIPE_FIX, 16)" in code
    # AIV0 and AIV1 each use local ID 0 on their own bank.
    assert "asc_sync_intra_arrive(PIPE_MTE3, 0)" in code
    assert "asc_sync_intra_wait(PIPE_MTE2, 0)" in code
    # Auto L1 intra-core sync inside both AIV0 and AIV1.
    assert code.count("asc_sync_notify(PIPE_MTE2, PIPE_MTE3") >= 2


def test_ep8_mega_moe_stage4_auto_sync_codegen():
    mod, path = _load_example("ep8_mega_moe_stage4_auto_sync.py")
    src_text = path.read_text(encoding="utf-8")

    # Zero manual sync primitives in the auto-sync MegaMoE kernel source.
    for forbidden in (
        "_fence(",
        "ascend_set_flag(",
        "ascend_wait_flag(",
        "ascend_pipe_barrier(",
        "ascend_cross_core_set_flag(",
        "ascend_cross_core_wait_flag(",
    ):
        assert forbidden not in src_text, f"Found manual sync primitive {forbidden!r} in {path.name}"

    prim_func = mod._decode_kernel.get_tir()
    with tvm.transform.PassContext(config=mod.JIT["pass_configs"]):
        artifact = tilelang.lower(prim_func, target="ascend")
    code = artifact.kernel_source

    # Zero PIPE_ALL barriers in the entire generated MegaMoE AscendC kernel.
    assert "asc_sync();" not in code, "Unexpected PIPE_ALL barrier in ep8_mega_moe_stage4_auto_sync AscendC!"

    # All 3 CrossCoreRing channels lowered with exact hardware pipes and AIV0/AIV1 banks:
    # - weight_ring: AIV0 PIPE_MTE3 (0..2) <-> Cube PIPE_MTE1 (0..2)
    assert "asc_sync_intra_arrive(PIPE_MTE3," in code
    assert "asc_sync_intra_wait(PIPE_MTE1," in code
    # - fc1_pipe: Cube PIPE_FIX (16) <-> AIV1 PIPE_V wait / PIPE_MTE3 arrive (0)
    assert "asc_sync_intra_arrive(PIPE_FIX, 16)" in code
    assert "asc_sync_intra_wait(PIPE_V, 0)" in code
    assert "asc_sync_intra_arrive(PIPE_MTE3, 0)" in code
    # - fc2_tickets: Cube PIPE_FIX (17..18) <-> AIV1 PIPE_S (1..2)
    assert "asc_sync_intra_wait(PIPE_FIX, 17)" in code
    assert "asc_sync_intra_wait(PIPE_FIX, 18)" in code
    assert "asc_sync_intra_wait(PIPE_S," in code
    assert "asc_sync_intra_arrive(PIPE_S," in code

    # Intra-core multi-slot sync flags automatically generated for Cube and Vector rings.
    assert "asc_sync_notify(PIPE_MTE2, PIPE_MTE1," in code
    assert "asc_sync_notify(PIPE_MTE1, PIPE_M," in code
    assert "asc_sync_notify(PIPE_MTE2, PIPE_MTE3," in code
    assert "asc_sync_notify(PIPE_V, PIPE_MTE3," in code
    assert "asc_sync_notify(PIPE_MTE3, PIPE_V," in code
    assert "asc_sync_notify(PIPE_MTE2, PIPE_V," in code
    # Dynamic-bound pull/return rings must use explicit modulo slot expressions,
    # never a loop-bound iteration formula that diverges across experts.
    for line in code.splitlines():
        if "__loop_bound" in line:
            assert not any(k in line for k in ("asc_sync_notify", "asc_sync_wait", "asc_lock(", "asc_unlock(")), (
                f"Dynamic loop bound leaked into sync flag ID: {line}"
            )
    # Unit-flag controlled GEMM/FIX pairs should not emit redundant M<->FIX sync.
    assert not re.search(r"asc_sync_notify\(PIPE_M,\s*PIPE_FIX", code)

    # Every emitted intra-core flag and spilled mutex pair must be strictly balanced.
    notifies = Counter(re.findall(r"asc_sync_notify\(([^)]+)\)", code))
    waits = Counter(re.findall(r"asc_sync_wait\(([^)]+)\)", code))
    assert notifies == waits
    locks = Counter(re.findall(r"asc_lock\(([^)]+)\)", code))
    unlocks = Counter(re.findall(r"asc_unlock\(([^)]+)\)", code))
    assert locks == unlocks


def test_rewrite_flag_to_buf_per_core_pools():
    """CUBE, AIV0, and AIV1 must each get independent 8-slot flag and 32-slot mutex pools."""
    set_flag_op = tvm.ir.Op.get("tl.ascend_set_flag")
    wait_flag_op = tvm.ir.Op.get("tl.ascend_wait_flag")

    def make_flag_pairs(event: str, count: int) -> tirx.Stmt:
        stmts = []
        for idx in range(count):
            stmts.append(tirx.Evaluate(tirx.Call("handle", set_flag_op, [tirx.StringImm(event), tirx.IntImm("int32", idx)])))
            stmts.append(tirx.Evaluate(tirx.Call("handle", wait_flag_op, [tirx.StringImm(event), tirx.IntImm("int32", idx)])))
        return tirx.SeqStmt(stmts)

    # Each physical core spills 16 slots (24 total > 8, so 8 kept + 16 spilled).
    # Globally 16 * 3 = 48 > 32, which would fail without per-core pooling, while
    # each core independently uses only 16 <= 32 mutex slots.
    cube_block = tirx.SBlock([], [], [], "CUBE", make_flag_pairs("MTE2_MTE1", 24))
    sid = tirx.Var("sid", "int32")
    aiv_branch = tirx.IfThenElse(
        sid == 0,
        make_flag_pairs("MTE2_V", 24),
        make_flag_pairs("MTE2_MTE3", 24),
    )
    sid_iv = tirx.IterVar(tvm.ir.Range(0, 2), sid, tirx.IterVar.ThreadIndex, "cthread")
    vec_body = tirx.AttrStmt(sid_iv, "thread_extent", tirx.IntImm("int32", 2), aiv_branch)
    vec_block = tirx.SBlock([], [], [], "VECTOR", vec_body)
    func = tirx.PrimFunc([], tirx.SeqStmt([cube_block, vec_block]))

    mod = ascend_transform.RewriteFlagToBuf()(IRModule({"main": func}))
    rewritten = mod["main"]

    buf_ids_by_pipe = {}

    def collect_bufs(node):
        if isinstance(node, tirx.Call) and hasattr(node.op, "name") and node.op.name == "tl.ascend_get_buf":
            pipe = str(node.args[0].value)
            buf_id = int(node.args[1].value)
            buf_ids_by_pipe.setdefault(pipe, set()).add(buf_id)

    tirx.stmt_functor.post_order_visit(rewritten.body, collect_bufs)
    # Each physical core independently starts spilling from buf_id 0..15.
    assert min(buf_ids_by_pipe["PIPE_MTE1"]) == 0
    assert max(buf_ids_by_pipe["PIPE_MTE1"]) == 15
    assert min(buf_ids_by_pipe["PIPE_V"]) == 0
    assert max(buf_ids_by_pipe["PIPE_V"]) == 15
    assert min(buf_ids_by_pipe["PIPE_MTE3"]) == 0
    assert max(buf_ids_by_pipe["PIPE_MTE3"]) == 15


def test_lower_scheduled_tir_conditional_let_in_distributed_slice_offset():
    """Guarded scalar Bind used in a distributed T.copy slice offset must not dangle after LowerAccessPtr."""

    @T.prim_func
    def guarded_slice_pull(
        Src: T.Tensor((256,), "uint8"),
        Dst: T.Tensor((256,), "uint8"),
        PeerOffsets: T.Tensor((2,), "int64"),
        Flag: T.Tensor((1,), "int32"),
        rank: T.int32,
    ):
        with T.Kernel(1) as bx:
            peer = 1 - rank
            ring = T.alloc_shared((128,), "uint8")
            peer_offsets = T.alloc_shared((2,), "int64")
            T.copy(PeerOffsets, peer_offsets)
            for i in T.serial(2):
                if Flag[0] > 0:
                    off = i * 64
                    T.copy(
                        T.remote(Src[off : off + 64], peer=peer, peer_offsets=peer_offsets),
                        ring[off : off + 64],
                    )
                    T.copy(ring[off : off + 64], Dst[off : off + 64])

    with tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ASCEND_SYNC_MODE: "sync_only"}):
        code = tilelang.lower(guarded_slice_pull, target="ascend").kernel_source

    assert "asc_sync();" not in code
    assert "asc_sync_notify(PIPE_MTE2, PIPE_MTE3" in code


def test_ascend_copy_fp8_stripes_auto_sync_v_mte3():
    """ascend_copy_fp8_stripes must emit tl.access_ptr so Sync-Only inserts 2-slot V<->MTE3 sync."""

    @T.prim_func
    def fp8_stripe_ring(Src: T.Tensor((4, 65536), "uint8")):
        with T.MixedKernel(1, sids=1) as (bx, sid):
            l1 = T.alloc_l1((3, 256, 256), "float8_e4m3fn")
            with T.Cube():
                pass
            with T.Vector(1):
                arena = T.alloc_shared((224 * 1024,), "uint8")
                expanded = T.Buffer((2 * 65536,), "uint8", data=arena.data, elem_offset=65536)
                T.annotate_manual_multi_buffer({expanded: 2, l1: 3})
                for k in T.serial(4):
                    with T.SimdVF():
                        mask = T.simd.pset(8)
                        zero = T.simd.vdup(T.uint8(0), "uint8")
                        for i in range(256):
                            T.simd.vsts(expanded[(k % 2) * 65536 + i * 256], zero, mask, dist="NORM_B8")
                    T.ascend_copy_fp8_stripes(
                        l1[k % 3, 0, 0],
                        expanded[(k % 2) * 65536],
                        stripe_bytes=256,
                        src_pitch_bytes=256,
                    )

    # Frontend call must use tl.access_ptr (not raw tvm_access_ptr) so MemoryDetector tracks regions.
    access_ptrs = []

    def visit(node):
        if isinstance(node, tirx.Call) and hasattr(node.op, "name") and node.op.name == "tl.ascend_copy_ubuf_to_cbuf":
            access_ptrs.extend([node.args[0].op.name, node.args[1].op.name])

    tirx.stmt_functor.post_order_visit(fp8_stripe_ring.body, visit)
    assert access_ptrs == ["tl.access_ptr", "tl.access_ptr"]

    with tvm.transform.PassContext(
        config={
            tilelang.PassConfigKey.TL_ASCEND_SYNC_MODE: "sync_only",
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        }
    ):
        code = tilelang.lower(fp8_stripe_ring, target="ascend").kernel_source

    assert "asc_sync();" not in code
    assert "asc_sync_notify(PIPE_V, PIPE_MTE3," in code
    assert "asc_sync_wait(PIPE_V, PIPE_MTE3," in code
    assert "asc_sync_notify(PIPE_MTE3, PIPE_V," in code
    assert "asc_sync_wait(PIPE_MTE3, PIPE_V," in code
    # 2-slot modulo sync on expanded (k & 1).
    assert "(k & 1)" in code or "(k % 2)" in code


def test_manual_multi_buffer_expands_to_bound_l0sf_and_subsampled_scale_page():
    """Manual multi-buffer counts must propagate to bound L0SF buffers and cover sub-sampled scale pages."""

    @T.prim_func
    def blockscaled_gemm(
        A: T.Tensor((128, 7168), "float8_e4m3fn"),
        A_sf: T.Tensor((128, 112), "int16"),
        B: T.Tensor((256, 7168), "float8_e4m3fn"),
        B_sf: T.Tensor((112, 256), "int16"),
        C: T.Tensor((128, 256), "bfloat16"),
    ):
        with T.Kernel(1) as bx:
            a_l1 = T.alloc_l1((2, 128, 256), "float8_e4m3fn")
            b_l1 = T.alloc_l1((2, 256, 256), "float8_e4m3fn")
            a_sf_l1 = T.alloc_l1((2, 128, 32), "int16")
            b_sf_l1 = T.alloc_l1((2, 256, 32), "int16")
            a_l0 = T.alloc_l0a((2, 128, 256), "float8_e4m3fn")
            b_l0 = T.alloc_l0b((2, 128, 256), "float8_e4m3fn")
            a_sf_l0 = T.alloc_l0a_sf(a_l0, sf_dtype="int16")
            b_sf_l0 = T.alloc_l0b_sf(b_l0, sf_dtype="int16")
            acc = T.alloc_l0c((2, 128, 128), "float32")
            T.annotate_manual_multi_buffer(a_l1, b_l1, a_sf_l1, b_sf_l1, a_l0)
            T.set_mmad_direction("n")
            for k in T.serial(28):
                bank = k % 2
                page = (k // 8) % 2
                sf_off = (k % 8) * 4
                T.copy(A[:, k * 256 : k * 256 + 256], a_l1[bank, :, :])
                T.copy(B[:, k * 256 : k * 256 + 256], b_l1[bank, :, :])
                if k % 8 == 0:
                    cnt = T.min(32, 112 - k * 4)
                    T.copy(A_sf[:, k * 4 : k * 4 + cnt], a_sf_l1[page, :, :cnt])
                    T.copy(B_sf[k * 4 : k * 4 + cnt, :], b_sf_l1[page, :, :cnt], transpose=True)
                T.copy(a_l1[bank, :, :], a_l0[bank, :, :], l0_pitch=8)
                T.copy(a_sf_l1[page, :, sf_off : sf_off + 4], a_sf_l0[bank, :, :])
                for half in T.unroll(2, explicit=True):
                    T.copy(b_l1[bank, half * 128 : half * 128 + 128, :], b_l0[half, :, :], l0_pitch=8)
                    T.copy(b_sf_l1[page, half * 128 : half * 128 + 128, sf_off : sf_off + 4], b_sf_l0[half, :, :])
                    T.gemm_blockscaled(
                        a_l0[bank, :, :],
                        b_l0[half, :, :],
                        acc[half, :, :],
                        a_sf_l0[bank, :, :],
                        b_sf_l0[half, :, :],
                        transpose_B=True,
                        clear_accum=(k == 0),
                    )
            for half in T.unroll(2, explicit=True):
                T.copy(acc[half, :, :], C[:, half * 128 : half * 128 + 128], l0_pitch=8)

    with tvm.transform.PassContext(
        config={
            tilelang.PassConfigKey.TL_ASCEND_SYNC_MODE: "sync_only",
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        }
    ):
        code = tilelang.lower(blockscaled_gemm, target="ascend").kernel_source

    assert "asc_sync();" not in code
    # Both L1 scale pages must still have MTE1->MTE2 WAR protection despite k // 8 sub-sampling.
    assert "asc_sync_notify(PIPE_MTE1, PIPE_MTE2," in code
    assert "asc_sync_wait(PIPE_MTE1, PIPE_MTE2," in code
    # Bound a_sf_l0 must inherit 2-version bank pipelining from a_l0 (not serialize at 1-slot before l12l0a_mx).
    l0a_mx_idx = code.index("asc_copy_l12l0a_mx(")
    l0b_0_idx = code.index("asc_copy_l12l0b(")
    assert l0a_mx_idx < l0b_0_idx
    notifies = Counter(re.findall(r"asc_sync_notify\(([^)]+)\)", code))
    waits = Counter(re.findall(r"asc_sync_wait\(([^)]+)\)", code))
    assert notifies == waits


def test_mapped_copy_preserves_ring_view_in_dynamic_loop():
    """T.copy with T.remote(..., peer_offsets=...) must preserve the caller UB view for per-slot ring sync."""

    @T.prim_func
    def dynamic_pull_ring(
        Src: T.Tensor((4096,), "uint8"),
        Dst: T.Tensor((16, 256), "uint8"),
        Lengths: T.Tensor((4,), "int32"),
        PeerOffsets: T.Tensor((2,), "int64"),
        rank: T.int32,
    ):
        with T.Kernel(1) as bx:
            arena = T.alloc_shared((8192,), "uint8")
            peer_offsets = T.Buffer((2,), "int64", data=arena.data, elem_offset=0)
            lengths = T.Buffer((4,), "int32", data=arena.data, elem_offset=16)
            pull_ring = T.Buffer((6 * 256,), "uint8", data=arena.data, elem_offset=4096)
            T.annotate_manual_multi_buffer({pull_ring: 6})
            T.copy(PeerOffsets, peer_offsets)
            T.copy(Lengths, lengths)
            for expert in T.serial(4):
                for row in T.serial(T.min(8, lengths[expert])):
                    slot = (expert * 3 + row) % 6
                    off = slot * 256
                    src_off = (expert * 8 + row) * 256
                    T.copy(
                        T.remote(Src[src_off : src_off + 256], peer=1 - rank, peer_offsets=peer_offsets),
                        pull_ring[off : off + 256],
                    )
                    T.copy(pull_ring[off : off + 256], Dst[expert * 4 + row % 4, :])

    with tvm.transform.PassContext(
        config={
            tilelang.PassConfigKey.TL_ASCEND_SYNC_MODE: "sync_only",
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        }
    ):
        code = tilelang.lower(dynamic_pull_ring, target="ascend").kernel_source

    assert "asc_sync();" not in code
    # Sync flag/lock IDs must use the exact modulo-6 slot expression, NEVER a dynamic __loop_bound!
    for line in code.splitlines():
        if "__loop_bound" in line:
            assert not any(k in line for k in ("asc_sync_notify", "asc_sync_wait", "asc_lock(", "asc_unlock(")), (
                f"Dynamic loop bound leaked into sync flag ID: {line}"
            )
    assert "% 6" in code
    assert code.count("asc_sync_notify(PIPE_MTE3, PIPE_MTE2,") >= 6
    notifies = Counter(re.findall(r"asc_sync_notify\(([^)]+)\)", code))
    waits = Counter(re.findall(r"asc_sync_wait\(([^)]+)\)", code))
    assert notifies == waits
