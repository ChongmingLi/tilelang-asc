"""AutoL2Cache annotates proven one-pass loads; lowering reads the auto key only
when the user gave no l2_cache_ctrl."""

import pytest
from tilelang import tvm, transform as tl_transform
from tilelang.ascend import transform
from tilelang.layout import make_ascend_l0c_layout, make_ascend_nz_layout
from tvm import tirx
from testing.ascend._ir import calls, copy, kernel

ARCH = "dav-3510"
AUTO_KEY = "l2_cache_ctrl_auto"
USER_KEY = "l2_cache_ctrl"
# A 4 KiB L2 bypasses from 1 KiB, so small test buffers can clear the threshold.
SMALL_L2 = 4096


def _run(before, arch=ARCH, **config):
    settings = {"tl.enable_auto_l2_cache": True, "tl.l2_cache_size_bytes": SMALL_L2}
    settings.update(config)
    with tvm.transform.PassContext(config=settings):
        return transform.AutoL2Cache(arch)(before)


def _auto_modes(ir):
    """l2_cache_ctrl_auto of every semantic copy, in statement order."""
    found = []
    for call in calls(ir, "tl.tileop.ascend_copy"):
        found.append(int(call.annotations[AUTO_KEY]) if AUTO_KEY in call.annotations else None)
    return found


def _block(var, num_blocks):
    return tirx.IterVar(tvm.ir.Range(0, num_blocks), var, tirx.IterVar.ThreadIndex, "blockIdx.x")


def _streaming_load(num_blocks=8, tile=64, loops=1, index=None, annotations=None):
    """Each block and loop step reads its own tile of A: a one-pass stream."""
    a = tirx.decl_buffer((num_blocks * tile * loops,), "float32", name="A")
    ub = tirx.decl_buffer((tile,), "float32", name="ub", scope="shared.dyn")
    bx, step = tirx.Var("bx", "int32"), tirx.Var("step", "int32")
    start = (step * num_blocks + bx) * tile if index is None else index(bx, step)
    body = copy(a, ub, src_indices=[start], src_shape=[tile], annotations=annotations)
    body = tirx.For(step, 0, loops, tirx.ForKind.SERIAL, body)
    body = tirx.AttrStmt(_block(bx, num_blocks), "thread_extent", num_blocks, body)
    return kernel(body, buffers=[ub], params=[a])


@pytest.mark.parametrize(
    "src_scope,dst_scope,op_name,arg_index,default,layout_side,shape,dtype",
    [
        ("global", "shared.dyn", "tl.ascend_copy_gm_to_ubuf", 8, 0, None, (64,), "float32"),
        ("shared.dyn", "global", "tl.ascend_copy_ubuf_to_gm", 5, 4, None, (64,), "float32"),
        ("global", "shared.l1", "tl.ascend_copy_gm_to_cbuf", 4, 0, "dst", (64, 64), "bfloat16"),
        ("shared.l0c", "global", "tl.ascend_copy_matrix_cc_to_gm", 7, 0, "src", (32, 64), "float32"),
    ],
    ids=["gm-to-ub", "ub-to-gm", "gm-to-l1", "l0c-to-gm"],
)
def test_lowering_reads_the_auto_key_only_without_a_user_hint(src_scope, dst_scope, op_name, arg_index, default, layout_side, shape, dtype):
    src = tirx.decl_buffer(shape, dtype, name="src", scope=src_scope)
    dst = tirx.decl_buffer(shape, dtype, name="dst", scope=dst_scope)
    layouts = {}
    if layout_side == "dst":
        layouts[dst] = make_ascend_nz_layout(dst)
    elif layout_side == "src":
        layouts[src] = make_ascend_l0c_layout(src)

    def lowered(annotations):
        before = kernel(
            copy(src, dst, annotations=annotations),
            buffers=[b for b in (src, dst) if b.scope() != "global"],
            params=[b for b in (src, dst) if b.scope() == "global"],
            annotations={"layout_map": layouts},
        )
        with tvm.target.Target("ascend"):
            after = tl_transform.LowerAccessPtr()(transform.AscendLowerTileOp()(before))
        (call,) = calls(after, op_name)
        return int(call.args[arg_index])

    assert lowered({}) == default
    assert lowered({AUTO_KEY: tirx.IntImm("int32", 1)}) == 1
    assert lowered({USER_KEY: tirx.IntImm("int32", 1), AUTO_KEY: tirx.IntImm("int32", 2)}) == 1
    assert lowered({AUTO_KEY: tirx.StringImm("notalloc_keep")}) == default
    # A malformed user hint keeps today's behaviour instead of falling back.
    assert lowered({USER_KEY: tirx.StringImm("normal"), AUTO_KEY: tirx.IntImm("int32", 2)}) == default


def test_one_pass_load_gets_notalloc_keep_and_lowering_uses_it():
    after = _run(_streaming_load())
    assert _auto_modes(after) == [4]
    with tvm.target.Target("ascend"):
        lowered = tl_transform.LowerAccessPtr()(transform.AscendLowerTileOp()(after))
    (call,) = calls(lowered, "tl.ascend_copy_gm_to_ubuf")
    assert int(call.args[8]) == 4


def test_load_below_the_bypass_threshold_keeps_the_default():
    # 2 blocks x 4 bytes is far below the 1 KiB threshold.
    assert _auto_modes(_run(_streaming_load(num_blocks=2, tile=1))) == [None]


def test_scalar_cell_index_is_inlined():
    num_blocks, tile = 8, 64
    a = tirx.decl_buffer((num_blocks * tile,), "float32", name="A")
    ub = tirx.decl_buffer((tile,), "float32", name="ub", scope="shared.dyn")
    m = tirx.decl_buffer((1,), "int32", name="m", scope="local.var")
    bx = tirx.Var("bx", "int32")
    load = copy(a, ub, src_indices=[m[0]], src_shape=[tile])
    body = tirx.SeqStmt([tirx.BufferStore(m, bx * tile, [0]), load])
    body = tirx.AttrStmt(_block(bx, num_blocks), "thread_extent", num_blocks, body)
    assert _auto_modes(_run(kernel(body, buffers=[ub, m], params=[a]))) == [4]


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
    assert _auto_modes(_run(kernel(body, buffers=[ub, m], params=[a]))) == [None]


def test_user_hint_wins_over_the_pass():
    after = _run(_streaming_load(annotations={USER_KEY: tirx.IntImm("int32", 1)}))
    (call,) = calls(after, "tl.tileop.ascend_copy")
    assert int(call.annotations[USER_KEY]) == 1
    assert AUTO_KEY not in call.annotations


@pytest.mark.parametrize(
    "case,index,loops",
    [
        ("block-invariant", lambda bx, step: 0, 1),
        ("loop-reuse", lambda bx, step: bx * 64, 4),
        ("conditional", None, 1),
    ],
)
def test_reused_or_unproven_loads_keep_the_default(case, index, loops):
    if case != "conditional":
        before = _streaming_load(loops=loops, index=index)
    else:
        # Under an if the number of executions is unknown, so is the footprint.
        a = tirx.decl_buffer((8 * 64,), "float32", name="A")
        ub = tirx.decl_buffer((64,), "float32", name="ub", scope="shared.dyn")
        bx, step = tirx.Var("bx", "int32"), tirx.Var("step", "int32")
        load = copy(a, ub, src_indices=[bx * 64], src_shape=[64])
        body = tirx.For(step, 0, 1, tirx.ForKind.SERIAL, tirx.IfThenElse(step < 1, load, None))
        body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, body)
        before = kernel(body, buffers=[ub], params=[a])
    assert _auto_modes(_run(before)) == [None]


def test_load_read_twice_keeps_the_default():
    a = tirx.decl_buffer((8 * 64,), "float32", name="A")
    ub = tirx.decl_buffer((64,), "float32", name="ub", scope="shared.dyn")
    bx = tirx.Var("bx", "int32")
    load = copy(a, ub, src_indices=[bx * 64], src_shape=[64])
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, tirx.SeqStmt([load, load]))
    assert _auto_modes(_run(kernel(body, buffers=[ub], params=[a]))) == [None, None]


def test_experimental_mode_keeps_block_shared_loads_in_l2():
    before = _streaming_load(index=lambda bx, step: 0)
    assert _auto_modes(_run(before, **{"tl.auto_l2_cache_experimental": True})) == [1]


def test_verbose_mode_records_the_reason():
    after = _run(_streaming_load(), **{"tl.auto_l2_cache_verbose": True})
    (call,) = calls(after, "tl.tileop.ascend_copy")
    assert "bypass" in str(call.annotations["l2_cache_policy_reason"])


def test_stores_and_non_gm_copies_keep_their_default():
    c = tirx.decl_buffer((8 * 64,), "float32", name="C")
    ub = tirx.decl_buffer((64,), "float32", name="ub", scope="shared.dyn")
    l1 = tirx.decl_buffer((64,), "float32", name="l1", scope="shared.l1")
    bx = tirx.Var("bx", "int32")
    store = copy(ub, c, dst_indices=[bx * 64], dst_shape=[64])
    local = copy(ub, l1)
    body = tirx.AttrStmt(_block(bx, 8), "thread_extent", 8, tirx.SeqStmt([store, local]))
    before = kernel(body, buffers=[ub, l1], params=[c])
    assert _auto_modes(_run(before)) == [None, None]


def test_pass_is_opt_in_and_arch_gated():
    before = _streaming_load()
    with tvm.transform.PassContext(config={}):
        tvm.ir.assert_structural_equal(transform.AutoL2Cache(ARCH)(before), before)
    tvm.ir.assert_structural_equal(_run(before, arch="dav-c220"), before)


def test_pass_is_idempotent():
    once = _run(_streaming_load())
    tvm.ir.assert_structural_equal(_run(once), once)
