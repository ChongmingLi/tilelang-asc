"""AutoL2Cache sets l2_cache_ctrl on copies without a user hint, and leaves
user hints alone."""

import pytest
from tilelang import tvm, transform as tl_transform
from tilelang.ascend import transform
from tilelang.ascend.pipeline import allow_auto_l2_cache
from tvm import tirx
from testing.ascend._ir import calls, copy, kernel

ARCH = "dav-3510"
USER_KEY = "l2_cache_ctrl"
REASON_KEY = "l2_cache_policy_reason"
# Ordinals of the C++ enums L2Route and L2AccessClass.
ROUTE = {"gm_to_ub": 1, "gm_to_l1": 2, "ub_to_gm": 3, "l0c_to_gm": 4}
CLS = {"explicit": 0, "unknown": 1, "streaming": 2, "reuse": 3, "store_default": 4}
# A 256-byte L2 makes whole-kernel cache-pressure cases cheap to construct.
SMALL_L2 = 256
VERBOSE = "tl.auto_l2_cache_verbose"


def _run(before, arch=ARCH, **config):
    settings = {"tl.l2_cache_size_bytes": SMALL_L2}
    settings.update(config)
    with tvm.transform.PassContext(config=settings):
        return transform.AutoL2Cache(arch)(before)


def _copy_calls(ir):
    return calls(ir, "tl.tileop.ascend_copy")


def _modes(ir):
    """l2_cache_ctrl of every semantic copy, in statement order."""
    return [int(call.annotations[USER_KEY]) if USER_KEY in call.annotations else None for call in _copy_calls(ir)]


def _reasons(ir):
    return [str(call.annotations[REASON_KEY]) for call in _copy_calls(ir)]


def _decide(cls, *, route="gm_to_ub", is_load=True, total_bytes=1 << 20):
    return transform.L2DecideCachePolicyMode(ROUTE[route], is_load, CLS[cls], total_bytes, SMALL_L2)


def _block(var, num_blocks):
    return tirx.IterVar(tvm.ir.Range(0, num_blocks), var, tirx.IterVar.ThreadIndex, "blockIdx.x")


def _streaming_load(num_blocks=8, tile=64, loops=1, index=None, annotations=None, dst_scope="shared.dyn"):
    """Each block and loop step reads its own tile of A: a one-pass stream."""
    a = tirx.decl_buffer((num_blocks * tile * loops,), "float32", name="A")
    ub = tirx.decl_buffer((tile,), "float32", name="ub", scope=dst_scope)
    bx, step = tirx.Var("bx", "int32"), tirx.Var("step", "int32")
    start = (step * num_blocks + bx) * tile if index is None else index(bx, step)
    body = copy(a, ub, src_indices=[start], src_shape=[tile], annotations=annotations)
    body = tirx.For(step, 0, loops, tirx.ForKind.SERIAL, body)
    body = tirx.AttrStmt(_block(bx, num_blocks), "thread_extent", num_blocks, body)
    return kernel(body, buffers=[ub], params=[a])


def _independent_streams(num_streams=8, num_blocks=8, tile=4, non_restrict=False):
    """Small inputs that are significant only as a whole-kernel working set."""
    buffers = [tirx.decl_buffer((num_blocks * tile,), "float32", name=f"A{i}") for i in range(num_streams)]
    local = [tirx.decl_buffer((tile,), "float32", name=f"ub{i}", scope="shared.dyn") for i in range(num_streams)]
    bx = tirx.Var("bx", "int32")
    statements = [copy(src, dst, src_indices=[bx * tile], src_shape=[tile]) for src, dst in zip(buffers, local)]
    statement = statements[0] if len(statements) == 1 else tirx.SeqStmt(statements)
    body = tirx.AttrStmt(_block(bx, num_blocks), "thread_extent", num_blocks, statement)
    annotations = {"tl.non_restrict_params": [buffer.data for buffer in buffers]} if non_restrict else None
    return kernel(body, buffers=local, params=buffers, annotations=annotations)


def _stream_with_reuse(*, shared=False, conditional=False):
    """A 128-byte stream and a 3968-byte private reused working set."""
    num_blocks, stream_tile, reuse_tile = 8, 4, 124
    stream = tirx.decl_buffer((num_blocks * stream_tile,), "float32", name="stream")
    reused = tirx.decl_buffer((num_blocks * reuse_tile,), "float32", name="reused")
    stream_ub = tirx.decl_buffer((stream_tile,), "float32", name="stream_ub", scope="shared.dyn")
    reuse_ub = tirx.decl_buffer((reuse_tile,), "float32", name="reuse_ub", scope="shared.dyn")
    bx, step = tirx.Var("bx", "int32"), tirx.Var("step", "int32")
    streamed = copy(stream, stream_ub, src_indices=[bx * stream_tile], src_shape=[stream_tile])
    reuse_start = 0 if shared else bx * reuse_tile
    reread = copy(reused, reuse_ub, src_indices=[reuse_start], src_shape=[reuse_tile])
    cond = tirx.Var("cond", "int32")
    if conditional:
        reread = tirx.IfThenElse(cond > 0, reread, None)
    body = tirx.SeqStmt([streamed, tirx.For(step, 0, 2, tirx.ForKind.SERIAL, reread)])
    body = tirx.AttrStmt(_block(bx, num_blocks), "thread_extent", num_blocks, body)
    params = [stream, reused, cond] if conditional else [stream, reused]
    return kernel(body, buffers=[stream_ub, reuse_ub], params=params)


# ---- policy -----------------------------------------------------------------


@pytest.mark.parametrize(
    "cls,is_load,total_bytes,expected",
    [
        ("explicit", True, 1 << 20, -1),
        ("unknown", True, 1 << 20, -1),
        ("streaming", True, 256, 4),
        ("streaming", True, 255, -1),
        ("streaming", True, -1, -1),
        ("streaming", False, 1 << 20, -1),
        ("reuse", True, 1 << 20, -1),
        ("store_default", False, 1 << 20, -1),
        ("store_default", True, 1 << 20, -1),
    ],
)
def test_policy_decision_table(cls, is_load, total_bytes, expected):
    assert _decide(cls, is_load=is_load, total_bytes=total_bytes) == expected


@pytest.mark.parametrize("route", ["gm_to_ub", "gm_to_l1"])
def test_policy_bypasses_streaming_loads_on_both_load_routes(route):
    assert _decide("streaming", route=route) == 4


@pytest.mark.parametrize("route", ["ub_to_gm", "l0c_to_gm"])
def test_policy_keeps_both_store_routes_at_their_default(route):
    assert _decide("store_default", route=route, is_load=False) == -1


def test_policy_unsupported_route_falls_back_without_raising():
    assert transform.L2DecideCachePolicyMode(0, True, CLS["streaming"], 1 << 20, SMALL_L2) == -1


def test_policy_reason_names_class_footprint_and_mode():
    reason = transform.L2DecideCachePolicyReason(ROUTE["gm_to_ub"], True, CLS["streaming"], 4096, SMALL_L2)
    assert "bypass" in reason
    assert "class=streaming" in reason and "total_bytes>=4096" in reason and "mode=4" in reason
    reason = transform.L2DecideCachePolicyReason(ROUTE["gm_to_ub"], True, CLS["streaming"], -1, SMALL_L2)
    assert "total_bytes>=unknown" in reason and "mode=default" in reason


# ---- analysis and orchestration ---------------------------------------------


def test_one_pass_load_gets_notalloc_keep_and_lowering_uses_it():
    after = _run(_streaming_load())
    assert _modes(after) == [4]
    with tvm.target.Target("ascend"):
        lowered = tl_transform.LowerAccessPtr()(transform.AscendLowerTileOp()(after))
    (call,) = calls(lowered, "tl.ascend_copy_gm_to_ubuf")
    assert int(call.args[8]) == 4


def test_load_below_the_bypass_threshold_keeps_the_default():
    # 2 blocks x 4 bytes is far below the 64-byte threshold.
    assert _modes(_run(_streaming_load(num_blocks=2, tile=1))) == [None]


def test_gm_to_l1_load_gets_notalloc_keep():
    assert _modes(_run(_streaming_load(dst_scope="shared.l1"))) == [4]


def _periodic_load(dst_scope, with_subcore):
    num_blocks, jobs, period, tile = 8, 4, 4, 64
    a = tirx.decl_buffer((num_blocks * jobs * tile,), "float32", name="A")
    dst = tirx.decl_buffer((tile,), "float32", name="dst", scope=dst_scope)
    bx, sid, step = (tirx.Var(name, "int32") for name in ("bx", "sid", "step"))
    query = bx + (step // period) * num_blocks
    load = copy(a, dst, src_indices=[query * tile], src_shape=[tile])
    body = tirx.For(step, 0, jobs * period, tirx.ForKind.SERIAL, tirx.IfThenElse(step % period == 0, load, None))
    if with_subcore:
        sid_iv = tirx.IterVar(tvm.ir.Range(0, 2), sid, tirx.IterVar.ThreadIndex, "cthread")
        body = tirx.AttrStmt(sid_iv, "thread_extent", 2, body)
    body = tirx.AttrStmt(_block(bx, num_blocks), "thread_extent", num_blocks, body)
    return kernel(body, buffers=[dst], params=[a])


@pytest.mark.parametrize(
    "dst_scope,with_subcore,expected",
    [("shared.l1", True, 4), ("shared.dyn", True, None), ("shared.dyn", False, 4)],
)
def test_periodic_guard_and_cube_subcore_domain(dst_scope, with_subcore, expected):
    after = _run(_periodic_load(dst_scope, with_subcore), **{VERBOSE: True})
    assert _modes(after) == [expected]
    if expected == 4:
        # Four of sixteen iterations execute on each of eight blocks:
        # 64 float32s * 4 * 8 = 8192 bytes (sid is not a Cube execution).
        assert "total_bytes>=8192" in _reasons(after)[0]


def test_scalar_cell_index_is_inlined():
    num_blocks, tile = 8, 64
    a = tirx.decl_buffer((num_blocks * tile,), "float32", name="A")
    ub = tirx.decl_buffer((tile,), "float32", name="ub", scope="shared.dyn")
    m = tirx.decl_buffer((1,), "int32", name="m", scope="local.var")
    bx = tirx.Var("bx", "int32")
    load = copy(a, ub, src_indices=[m[0]], src_shape=[tile])
    body = tirx.SeqStmt([tirx.BufferStore(m, bx * tile, [0]), load])
    body = tirx.AttrStmt(_block(bx, num_blocks), "thread_extent", num_blocks, body)
    assert _modes(_run(kernel(body, buffers=[ub, m], params=[a]))) == [4]


def test_loop_carried_scalar_index_is_not_trusted():
    num_blocks, tile = 8, 64
    a = tirx.decl_buffer((num_blocks * tile,), "float32", name="A")
    ub = tirx.decl_buffer((tile,), "float32", name="ub", scope="shared.dyn")
    m = tirx.decl_buffer((1,), "int32", name="m", scope="local.var")
    bx, i = tirx.Var("bx", "int32"), tirx.Var("i", "int32")
    init = tirx.BufferStore(m, tirx.IntImm("int32", 0), [0])
    advance = tirx.For(i, 0, 4, tirx.ForKind.SERIAL, tirx.BufferStore(m, m[0] + tile, [0]))
    load = copy(a, ub, src_indices=[m[0]], src_shape=[tile])
    body = tirx.SeqStmt([init, advance, load])
    body = tirx.AttrStmt(_block(bx, num_blocks), "thread_extent", num_blocks, body)
    assert _modes(_run(kernel(body, buffers=[ub, m], params=[a]))) == [None]


def _bind_index_load(hazard):
    """The copy index is `begin`, which a flat Bind defines as idx[0]."""
    num_blocks, tile = 8, 64
    a = tirx.decl_buffer((num_blocks * tile,), "float32", name="A")
    ub = tirx.decl_buffer((tile,), "float32", name="ub", scope="shared.dyn")
    idx = tirx.decl_buffer((1,), "int32", name="idx", scope="local.var")
    bx, i, begin = tirx.Var("bx", "int32"), tirx.Var("i", "int32"), tirx.Var("begin", "int32")
    init = tirx.BufferStore(idx, bx * tile, [0])
    if hazard:
        # The loop body stores idx, so after the loop idx holds the value of
        # an earlier iteration rather than the one recorded above.
        advance = tirx.For(i, 0, 4, tirx.ForKind.SERIAL, tirx.BufferStore(idx, idx[0] + tile, [0]))
        init = tirx.SeqStmt([init, advance])
    load = copy(a, ub, src_indices=[begin], src_shape=[tile])
    body = tirx.SeqStmt([init, tirx.Bind(begin, idx[0]), load])
    body = tirx.AttrStmt(_block(bx, num_blocks), "thread_extent", num_blocks, body)
    return kernel(body, buffers=[ub, idx], params=[a])


def test_bind_index_follows_its_definition_to_a_trusted_cell():
    assert _modes(_run(_bind_index_load(hazard=False))) == [4]


def test_bind_index_to_a_loop_carried_cell_is_not_trusted():
    after = _run(_bind_index_load(hazard=True), **{VERBOSE: True})
    assert _modes(after) == [None]
    assert "unresolved" in _reasons(after)[0]


@pytest.mark.parametrize(
    "case,index,loops",
    [
        ("block-invariant", lambda bx, step: 0, 1),
        ("loop-reuse", lambda bx, step: bx * 64, 4),
    ],
)
def test_reused_loads_keep_the_default(case, index, loops):
    assert _modes(_run(_streaming_load(loops=loops, index=index))) == [None]


def test_load_inside_an_if_keeps_the_default():
    # Under an if the number of executions is unknown, so is the footprint.
    a = tirx.decl_buffer((8 * 64,), "float32", name="A")
    ub = tirx.decl_buffer((64,), "float32", name="ub", scope="shared.dyn")
    bx, step = tirx.Var("bx", "int32"), tirx.Var("step", "int32")
    load = copy(a, ub, src_indices=[bx * 64], src_shape=[64])
    body = tirx.For(step, 0, 1, tirx.ForKind.SERIAL, tirx.IfThenElse(step < 1, load, None))
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, body)
    assert _modes(_run(kernel(body, buffers=[ub], params=[a]))) == [None]


def test_load_read_twice_keeps_the_default():
    a = tirx.decl_buffer((8 * 64,), "float32", name="A")
    ub = tirx.decl_buffer((64,), "float32", name="ub", scope="shared.dyn")
    bx = tirx.Var("bx", "int32")
    # Two distinct statements: a traversal visits one shared statement object once.
    first = copy(a, ub, src_indices=[bx * 64], src_shape=[64])
    second = copy(a, ub, src_indices=[bx * 64], src_shape=[64])
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, tirx.SeqStmt([first, second]))
    assert _modes(_run(kernel(body, buffers=[ub], params=[a]))) == [None, None]


def _two_loads_per_iteration(second_index):
    a = tirx.decl_buffer((8 * 16,), "float32", name="A")
    first_ub = tirx.decl_buffer((1,), "float32", name="first", scope="shared.dyn")
    second_ub = tirx.decl_buffer((1,), "float32", name="second", scope="shared.dyn")
    bx, i = tirx.Var("bx", "int32"), tirx.Var("i", "int32")
    first = copy(a, first_ub, src_indices=[bx * 16 + i], src_shape=[1])
    second = copy(a, second_ub, src_indices=[second_index(bx, i)], src_shape=[1])
    body = tirx.For(i, 0, 8, tirx.ForKind.SERIAL, tirx.SeqStmt([first, second]))
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, body)
    return kernel(body, buffers=[first_ub, second_ub], params=[a])


def test_sites_overlapping_across_iterations_keep_the_default():
    # A[i] and A[i+1] never overlap within one iteration, but iteration i of
    # the first copy and iteration i-1 of the second read the same byte.
    before = _two_loads_per_iteration(lambda bx, i: bx * 16 + i + 1)
    after = _run(before, **{VERBOSE: True})
    assert _modes(after) == [None, None]
    assert all("another site may touch the same bytes" in reason for reason in _reasons(after))


def test_disjoint_sites_on_one_storage_both_bypass():
    before = _two_loads_per_iteration(lambda bx, i: bx * 16 + 8 + i)
    assert _modes(_run(before)) == [4, 4]


def test_multiple_small_streams_use_the_kernel_wide_footprint():
    # Each site transfers 128 bytes, below both the old L2/4 rule and the L2
    # capacity. Together they transfer 1024 bytes and cannot all stay resident.
    before = _independent_streams()
    assert _modes(_run(before, **{"tl.l2_cache_size_bytes": 1024})) == [4] * 8


def test_small_isolated_stream_keeps_the_default():
    before = _independent_streams(num_streams=1)
    assert _modes(_run(before, **{"tl.l2_cache_size_bytes": 1024})) == [None]


def test_non_restrict_streams_are_not_counted_as_independent_storage():
    before = _independent_streams(num_streams=2, non_restrict=True)
    assert _modes(_run(before, **{"tl.l2_cache_size_bytes": 256})) == [None, None]


def test_sub_byte_elements_do_not_claim_byte_wise_streaming():
    a = tirx.decl_buffer((512,), "float4_e2m1fn", name="A")
    ub = tirx.decl_buffer((64,), "float4_e2m1fn", name="ub", scope="shared.dyn")
    bx = tirx.Var("bx", "int32")
    load = copy(a, ub, src_indices=[bx * 64], src_shape=[64])
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, load)
    assert _modes(_run(kernel(body, buffers=[ub], params=[a]))) == [None]


def test_stream_bypasses_to_preserve_a_private_reused_working_set():
    # 128 + 3968 = 4096 bytes. The stream precedes the reads, so it creates no
    # pressure between two reads and must not trigger read retention.
    after = _run(_stream_with_reuse(), **{"tl.l2_cache_size_bytes": 4096, VERBOSE: True})
    assert _modes(after) == [4, None]
    assert "preserve reuse" in _reasons(after)[0]
    assert "proven local reuse" not in _reasons(after)[1]


def test_unproven_reuse_is_not_retained_under_stream_pressure():
    a = tirx.decl_buffer((8 * 16,), "float32", name="A")
    b = tirx.decl_buffer((8 * 8 * 8,), "float32", name="B")
    first_ub = tirx.decl_buffer((1,), "float32", name="first", scope="shared.dyn")
    second_ub = tirx.decl_buffer((1,), "float32", name="second", scope="shared.dyn")
    stream_ub = tirx.decl_buffer((8,), "float32", name="stream", scope="shared.dyn")
    bx, i = tirx.Var("bx", "int32"), tirx.Var("i", "int32")
    first = copy(a, first_ub, src_indices=[bx * 16 + i], src_shape=[1])
    second = copy(a, second_ub, src_indices=[bx * 16 + i + 1], src_shape=[1])
    streamed = copy(b, stream_ub, src_indices=[(i * 8 + bx) * 8], src_shape=[8])
    body = tirx.For(i, 0, 8, tirx.ForKind.SERIAL, tirx.SeqStmt([first, second, streamed]))
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, body)
    assert _modes(_run(kernel(body, buffers=[first_ub, second_ub, stream_ub], params=[a, b]))) == [None, None, 4]


def _full_working_set_and_stream():
    num_blocks, reuse_tile, stream_tile = 8, 124, 4
    reused = tirx.decl_buffer((num_blocks * reuse_tile,), "float32", name="reused")
    stream = tirx.decl_buffer((num_blocks * stream_tile,), "float32", name="stream")
    reuse_ub = tirx.decl_buffer((reuse_tile,), "float32", name="reuse_ub", scope="shared.dyn")
    stream_ub = tirx.decl_buffer((stream_tile,), "float32", name="stream_ub", scope="shared.dyn")
    bx = tirx.Var("bx", "int32")

    def read():
        return copy(reused, reuse_ub, src_indices=[bx * reuse_tile], src_shape=[reuse_tile])

    streamed = copy(stream, stream_ub, src_indices=[bx * stream_tile], src_shape=[stream_tile])
    write = copy(reuse_ub, reused, dst_indices=[bx * reuse_tile], dst_shape=[reuse_tile])

    def before(body):
        body = tirx.AttrStmt(_block(bx, num_blocks), "thread_extent", num_blocks, body)
        return kernel(body, buffers=[reuse_ub, stream_ub], params=[reused, stream])

    return read, write, streamed, before


def test_stream_between_two_reads_of_a_full_working_set_bypasses():
    read, _, streamed, before = _full_working_set_and_stream()
    after = _run(before(tirx.SeqStmt([read(), streamed, read()])), **{"tl.l2_cache_size_bytes": 4096})
    assert _modes(after) == [1, 4, 1]


def test_stream_after_two_reads_does_not_create_retroactive_pressure():
    read, _, streamed, before = _full_working_set_and_stream()
    after = _run(before(tirx.SeqStmt([read(), read(), streamed])), **{"tl.l2_cache_size_bytes": 4096})
    assert _modes(after) == [None, None, 4]


def test_store_then_load_is_not_read_reuse():
    read, write, streamed, before = _full_working_set_and_stream()
    # The stream is between the store and load. If store->load were incorrectly
    # accepted as read reuse, this exact interval would trigger retention.
    after = _run(before(tirx.SeqStmt([write, streamed, read()])), **{"tl.l2_cache_size_bytes": 4096})
    assert _modes(after) == [None, 4, None]


def test_block_invariant_reuse_creates_no_cache_pressure():
    # Every block reads the same tile, so the reread is unknown rather than a
    # reused working set: it adds nothing to the pressure of the 128-byte
    # stream, which stays below the 4096-byte capacity.
    assert _modes(_run(_stream_with_reuse(shared=True), **{"tl.l2_cache_size_bytes": 4096})) == [None, None]


def test_conditional_reuse_does_not_create_cache_pressure():
    before = _stream_with_reuse(conditional=True)
    assert _modes(_run(before, **{"tl.l2_cache_size_bytes": 4096})) == [None, None]


def test_disjoint_views_of_one_storage_both_bypass():
    a = tirx.decl_buffer((1024,), "float32", name="A")
    a_view = tirx.decl_buffer((512,), "float32", data=a.data, elem_offset=512, name="A_view")
    first_ub = tirx.decl_buffer((64,), "float32", name="first", scope="shared.dyn")
    second_ub = tirx.decl_buffer((64,), "float32", name="second", scope="shared.dyn")
    bx = tirx.Var("bx", "int32")
    first = copy(a, first_ub, src_indices=[bx * 64], src_shape=[64])
    second = copy(a_view, second_ub, src_indices=[bx * 64], src_shape=[64])
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, tirx.SeqStmt([first, second]))
    assert _modes(_run(kernel(body, buffers=[first_ub, second_ub], params=[a]))) == [4, 4]


def test_overlapping_views_keep_the_default():
    # A_view[0:64] starts at element 64 of A, so the second copy overlaps the
    # first block of the first copy. Physical view bounds must preserve reuse.
    a = tirx.decl_buffer((1024,), "float32", name="A")
    a_view = tirx.decl_buffer((64,), "float32", data=a.data, elem_offset=64, name="A_view")
    ub = tirx.decl_buffer((64,), "float32", name="ub", scope="shared.dyn")
    bx = tirx.Var("bx", "int32")
    first = copy(a, ub, src_indices=[bx * 128 + 64], src_shape=[64])
    second = copy(a_view, ub, src_indices=[0], src_shape=[64])
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, tirx.SeqStmt([first, second]))
    assert _modes(_run(kernel(body, buffers=[ub], params=[a]))) == [None, None]


@pytest.mark.parametrize("vf_access", ["load", "store"])
def test_gm_access_inside_vf_prevents_streaming(vf_access):
    a = tirx.decl_buffer((512,), "float32", name="A")
    ub = tirx.decl_buffer((64,), "float32", name="ub", scope="shared.dyn")
    bx = tirx.Var("bx", "int32")
    load = copy(a, ub, src_indices=[bx * 64], src_shape=[64])
    if vf_access == "load":
        vf_body = tirx.Evaluate(a[0])
    else:
        vf_body = tirx.BufferStore(a, tirx.FloatImm("float32", 1), [0])
    vf = tirx.SBlock([], [], [], "SIMT_VF", vf_body)
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, tirx.SeqStmt([load, vf]))
    assert _modes(_run(kernel(body, buffers=[ub], params=[a]))) == [None]


def test_dynamic_gm_index_keeps_the_default():
    a = tirx.decl_buffer((512,), "float32", name="A")
    ids = tirx.decl_buffer((1,), "int32", name="ids")
    ub = tirx.decl_buffer((64,), "float32", name="ub", scope="shared.dyn")
    bx = tirx.Var("bx", "int32")
    load = copy(a, ub, src_indices=[ids[0] + bx * 64], src_shape=[64])
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, load)
    assert _modes(_run(kernel(body, buffers=[ub], params=[a, ids]))) == [None]


def test_raw_gm_pointer_escape_prevents_streaming():
    a = tirx.decl_buffer((512,), "float32", name="A")
    ub = tirx.decl_buffer((64,), "float32", name="ub", scope="shared.dyn")
    bx = tirx.Var("bx", "int32")
    load = copy(a, ub, src_indices=[bx * 64], src_shape=[64])
    consume = tirx.Evaluate(tirx.call_extern("int32", "consume_gm", a.data))
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, tirx.SeqStmt([load, consume]))
    assert _modes(_run(kernel(body, buffers=[ub], params=[a]))) == [None]


def test_float_guard_does_not_reach_the_integer_solver():
    a = tirx.decl_buffer((512,), "float32", name="A")
    ub = tirx.decl_buffer((64,), "float32", name="ub", scope="shared.dyn")
    bx = tirx.Var("bx", "int32")
    cond = tirx.Var("cond", "float32")
    load = copy(a, ub, src_indices=[bx * 64], src_shape=[64])
    body = tirx.IfThenElse(cond > 0, load, None)
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, body)
    assert _modes(_run(kernel(body, buffers=[ub], params=[a, cond]))) == [None]


def test_while_loop_keeps_the_default():
    a = tirx.decl_buffer((512,), "float32", name="A")
    ub = tirx.decl_buffer((64,), "float32", name="ub", scope="shared.dyn")
    i = tirx.decl_buffer((1,), "int32", name="i", scope="local.var")
    bx = tirx.Var("bx", "int32")
    load = copy(a, ub, src_indices=[i[0] * 64 + bx * 64], src_shape=[64])
    advance = tirx.BufferStore(i, i[0] + 1, [0])
    body = tirx.SeqStmt([tirx.BufferStore(i, tirx.IntImm("int32", 0), [0]), tirx.While(i[0] < 1, tirx.SeqStmt([load, advance]))])
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, body)
    assert _modes(_run(kernel(body, buffers=[ub, i], params=[a]))) == [None]


def test_user_hint_is_left_alone():
    # 2 would not have been the pass's choice, and a malformed hint is still
    # the user's: neither is replaced.
    before = _streaming_load(annotations={USER_KEY: tirx.IntImm("int32", 2)})
    tvm.ir.assert_structural_equal(_run(before), before)
    before = _streaming_load(annotations={USER_KEY: tirx.StringImm("normal")})
    tvm.ir.assert_structural_equal(_run(before), before)


def test_shared_loads_and_read_back_stores_keep_the_default():
    # Two blocks may transfer the same bytes, so no reuse interval can be
    # proven: the load stays unknown and keeps its path default.
    after = _run(_streaming_load(index=lambda bx, step: 0), **{VERBOSE: True})
    assert _modes(after) == [None]
    assert "blocks may transfer the same bytes" in _reasons(after)[0]
    c = tirx.decl_buffer((8 * 64,), "float32", name="C")
    ub = tirx.decl_buffer((64,), "float32", name="ub", scope="shared.dyn")
    bx = tirx.Var("bx", "int32")
    store = copy(ub, c, dst_indices=[bx * 64], dst_shape=[64])
    read_back = tirx.Evaluate(c[0])
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, tirx.SeqStmt([store, read_back]))
    before = kernel(body, buffers=[ub], params=[c])
    after = _run(before, **{VERBOSE: True})
    assert _modes(after) == [None]
    assert "store keeps the path default" in _reasons(after)[0]


def test_lowered_dma_operands_keep_the_path_defaults():
    # Nothing is annotated, so lowering must emit the path default of each
    # route at the operand position the AscendC codegen prints.
    a = tirx.decl_buffer((8 * 64,), "float32", name="A")
    c = tirx.decl_buffer((8 * 64,), "float32", name="C")
    ub = tirx.decl_buffer((64,), "float32", name="ub", scope="shared.dyn")
    bx = tirx.Var("bx", "int32")
    load = copy(a, ub, src_indices=[bx * 64], src_shape=[64])
    store = copy(ub, c, dst_indices=[bx * 64], dst_shape=[64])
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, tirx.SeqStmt([load, store]))
    after = _run(kernel(body, buffers=[ub], params=[a, c]), **{"tl.l2_cache_size_bytes": 1 << 20})
    assert _modes(after) == [None, None]
    with tvm.target.Target("ascend"):
        lowered = tl_transform.LowerAccessPtr()(transform.AscendLowerTileOp()(after))
    (gm_to_ub,) = calls(lowered, "tl.ascend_copy_gm_to_ubuf")
    (ub_to_gm,) = calls(lowered, "tl.ascend_copy_ubuf_to_gm")
    assert int(gm_to_ub.args[8]) == 0
    assert int(ub_to_gm.args[5]) == 4


def test_verbose_mode_records_the_reason():
    plain = _run(_streaming_load())
    assert _modes(plain) == [4]
    assert REASON_KEY not in _copy_calls(plain)[0].annotations
    verbose = _run(_streaming_load(), **{VERBOSE: True})
    (call,) = _copy_calls(verbose)
    assert "bypass" in str(call.annotations[REASON_KEY])


def test_stores_and_non_gm_copies_keep_their_default():
    c = tirx.decl_buffer((8 * 64,), "float32", name="C")
    ub = tirx.decl_buffer((64,), "float32", name="ub", scope="shared.dyn")
    l1 = tirx.decl_buffer((64,), "float32", name="l1", scope="shared.l1")
    bx = tirx.Var("bx", "int32")
    store = copy(ub, c, dst_indices=[bx * 64], dst_shape=[64])
    local = copy(ub, l1)
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, tirx.SeqStmt([store, local]))
    before = kernel(body, buffers=[ub, l1], params=[c])
    assert _modes(_run(before)) == [None, None]


def test_pass_runs_only_for_a_profiled_arch_and_is_gated_by_the_pipeline():
    before = _streaming_load()
    tvm.ir.assert_structural_equal(transform.AutoL2Cache("dav-c220")(before), before)
    with tvm.transform.PassContext(config={}):
        assert allow_auto_l2_cache() is False
    with tvm.transform.PassContext(config={"tl.enable_auto_l2_cache": True}):
        assert allow_auto_l2_cache() is True


def test_proof_budget_exhaustion_falls_back_safely():
    num_sites, num_blocks, tile = 36, 8, 64
    a = tirx.decl_buffer((num_sites * num_blocks * tile,), "float32", name="A")
    local = [tirx.decl_buffer((tile,), "float32", name=f"ub{i}", scope="shared.dyn") for i in range(num_sites)]
    bx = tirx.Var("bx", "int32")
    statements = [
        copy(a, dst, src_indices=[site * tile + bx * num_sites * tile], src_shape=[tile])
        for site, dst in enumerate(local)
    ]
    body = tirx.AttrStmt(_block(bx, num_blocks), "thread_extent", num_blocks, tirx.SeqStmt(statements))
    after = _run(kernel(body, buffers=local, params=[a]), **{VERBOSE: True})
    assert set(_modes(after)) <= {None, 4}
    assert any("proof budget exhausted" in reason for reason in _reasons(after))


def test_pass_is_idempotent():
    once = _run(_streaming_load(), **{VERBOSE: True})
    tvm.ir.assert_structural_equal(_run(once, **{VERBOSE: True}), once)
