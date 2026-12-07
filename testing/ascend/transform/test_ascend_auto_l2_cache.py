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
CLS = {"explicit": 0, "unknown": 1, "streaming": 2, "shared": 3, "reuse": 4, "write_once": 5, "write_then_read": 6}
# A 256-byte L2 bypasses from 64 bytes, so small test buffers can clear the threshold.
SMALL_L2 = 256
EXPERIMENTAL = "tl.auto_l2_cache_experimental"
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


def _decide(cls, *, route="gm_to_ub", is_load=True, total_bytes=1 << 20, experimental=False):
    return transform.L2DecideCachePolicyMode(ROUTE[route], is_load, CLS[cls], total_bytes, SMALL_L2, experimental)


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


# ---- policy -----------------------------------------------------------------


@pytest.mark.parametrize(
    "cls,is_load,total_bytes,experimental,expected",
    [
        ("explicit", True, 1 << 20, False, -1),
        ("unknown", True, 1 << 20, False, -1),
        ("streaming", True, 64, False, 4),
        ("streaming", True, 63, False, -1),
        ("streaming", True, -1, False, -1),
        ("streaming", False, 1 << 20, False, -1),
        ("shared", True, 1 << 20, False, -1),
        ("shared", True, 1 << 20, True, 1),
        ("shared", False, 1 << 20, True, -1),
        ("reuse", True, 1 << 20, True, -1),
        ("write_once", False, 1 << 20, True, -1),
        ("write_then_read", False, 1 << 20, False, -1),
        ("write_then_read", False, 1 << 20, True, 1),
        ("write_then_read", True, 1 << 20, True, -1),
    ],
)
def test_policy_decision_table(cls, is_load, total_bytes, experimental, expected):
    assert _decide(cls, is_load=is_load, total_bytes=total_bytes, experimental=experimental) == expected


@pytest.mark.parametrize("route", ["gm_to_ub", "gm_to_l1"])
def test_policy_bypasses_streaming_loads_on_both_load_routes(route):
    assert _decide("streaming", route=route) == 4


@pytest.mark.parametrize("route", ["ub_to_gm", "l0c_to_gm"])
def test_policy_experimental_store_rule_applies_to_both_store_routes(route):
    assert _decide("write_then_read", route=route, is_load=False, experimental=True) == 1


def test_policy_reason_names_class_footprint_and_mode():
    reason = transform.L2DecideCachePolicyReason(ROUTE["gm_to_ub"], True, CLS["streaming"], 4096, SMALL_L2, False)
    assert "bypass" in reason
    assert "class=streaming" in reason and "total_bytes>=4096" in reason and "mode=4" in reason
    reason = transform.L2DecideCachePolicyReason(ROUTE["gm_to_ub"], True, CLS["streaming"], -1, SMALL_L2, False)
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


def test_aliased_buffer_objects_are_not_proven_disjoint():
    # A_view[0:64] is a view starting at element 64 of A, so the first block
    # of the second copy reads bytes the first copy reads. Their index ranges
    # cannot be compared.
    a = tirx.decl_buffer((1024,), "float32", name="A")
    a_view = tirx.decl_buffer((64,), "float32", data=a.data, elem_offset=64, name="A_view")
    ub = tirx.decl_buffer((64,), "float32", name="ub", scope="shared.dyn")
    bx = tirx.Var("bx", "int32")
    first = copy(a, ub, src_indices=[bx * 128 + 64], src_shape=[64])
    second = copy(a_view, ub, src_indices=[0], src_shape=[64])
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, tirx.SeqStmt([first, second]))
    assert _modes(_run(kernel(body, buffers=[ub], params=[a]))) == [None, None]


def test_user_hint_is_left_alone():
    # 2 would not have been the pass's choice, and a malformed hint is still
    # the user's: neither is replaced.
    before = _streaming_load(annotations={USER_KEY: tirx.IntImm("int32", 2)})
    tvm.ir.assert_structural_equal(_run(before), before)
    before = _streaming_load(annotations={USER_KEY: tirx.StringImm("normal")})
    tvm.ir.assert_structural_equal(_run(before), before)


def test_experimental_mode_keeps_shared_loads_and_read_back_stores_in_l2():
    assert _modes(_run(_streaming_load(index=lambda bx, step: 0), **{EXPERIMENTAL: True})) == [1]
    c = tirx.decl_buffer((8 * 64,), "float32", name="C")
    ub = tirx.decl_buffer((64,), "float32", name="ub", scope="shared.dyn")
    bx = tirx.Var("bx", "int32")
    store = copy(ub, c, dst_indices=[bx * 64], dst_shape=[64])
    read_back = tirx.Evaluate(c[0])
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, tirx.SeqStmt([store, read_back]))
    before = kernel(body, buffers=[ub], params=[c])
    assert _modes(_run(before)) == [None]
    assert _modes(_run(before, **{EXPERIMENTAL: True})) == [1]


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


def test_pass_is_idempotent():
    once = _run(_streaming_load(), **{VERBOSE: True})
    tvm.ir.assert_structural_equal(_run(once, **{VERBOSE: True}), once)
