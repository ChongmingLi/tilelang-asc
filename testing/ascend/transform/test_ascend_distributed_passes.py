"""End-to-end pass-pipeline tests; stop immediately before device CodeGen."""

import pytest

import tilelang.ascend.language as T
from tilelang import tvm
from tilelang.ascend import transform as ascend_transform
from tilelang.ascend.transform.distributed import prepare_distributed
from tilelang.backend.module import create_backend_context
from tilelang.engine.lower import _prepare_device_codegen_mod, lower_to_host_device_ir

ir, tirx = tvm.ir, tvm.tirx
DIST = "tl.distributed."
TEAM = "tl.ascend_team_"
COMM = "tl.ascend_comm_"


def _calls(body):
    out = []

    def visit(node):
        if isinstance(node, tirx.Call) and isinstance(node.op, ir.Op):
            out.append(node)

    tirx.stmt_functor.post_order_visit(body, visit)
    return out


def _lower(func, *, auto=True):
    with tvm.transform.PassContext(config={"tl.enable_auto_schedule": auto}):
        context = create_backend_context("ascend", None, "auto")
        host, device, _, _, _ = lower_to_host_device_ir(func, context)
        for f in host.functions.values():
            assert not any(c.op.name.startswith((DIST, TEAM, COMM)) for c in _calls(f.body))
        return _prepare_device_codegen_mod(device)


@pytest.mark.parametrize("auto", [True, False])
def test_preserve_transfer_regions_and_order(auto):
    @T.prim_func
    def send(X: T.Tensor((64,), "float32"), Y: T.Tensor((64,), "float32")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            ch = T.channel(1 - rank, protocol="ub_ctp")
            T.write(ch, X[8:16], T.remote(Y[24:32], peer=1 - rank), commit=False)
            T.commit(ch)
            T.drain(ch)

    device = _lower(send, auto=auto)["send_kernel"]
    calls = _calls(device.body)
    transfers = [op.op.name for op in calls if op.op.name.startswith((DIST + "v3_", TEAM, COMM))]
    assert transfers == [COMM + "write_impl", COMM + "commit_impl", COMM + "drain_impl"]
    regions = [op for op in calls if op.op.name == DIST + "region"]
    assert sorted((int(r.args[1]), int(r.args[2])) for r in regions) == [(8, 8), (24, 8)]


def test_plain_sibling_still_uses_same_automatic_pipeline():
    @T.prim_func
    def local_copy(X: T.Tensor((64,), "float32"), Y: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            tmp = T.alloc_shared((64,), "float32")
            T.copy(X, tmp)
            T.copy(tmp, Y)

    @T.prim_func
    def publish(S: T.Tensor((1,), "uint64")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            ch = T.channel(1 - rank, protocol="ub_ctp")
            T.write(ch, 1, T.remote(S[0], peer=1 - rank))
            T.drain(ch)

    alone = _lower(local_copy)["local_copy_kernel"]
    pair = _lower(tvm.IRModule({"local_copy": local_copy, "publish": publish}))
    ir.assert_structural_equal(alone, pair["local_copy_kernel"], map_free_vars=True)
    assert any(c.op.name == COMM + "write_value_impl" for c in _calls(pair["publish_kernel"].body))


def test_transfer_lowering_stages():
    @T.prim_func
    def exchange(X: T.Tensor((64,), "float32"), Y: T.Tensor((64,), "float32"), S: T.Tensor((4,), "uint64")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            p = 1 - rank
            ch = T.channel(p, protocol="ub_ctp")
            T.read(ch, T.remote(X[8:16], peer=p), Y[16:24], commit=False)
            T.write(ch, X[24:32], T.remote(Y[32:40], peer=p), commit=False)
            T.commit(ch)
            T.drain(ch)
            T.write(ch, 11, T.remote(S[0], peer=p))
            T.drain(ch)
            T.write(ch, X[:8], T.remote(Y[:8], peer=p), notify=(T.remote(S[1], peer=p), 12))
            T.drain(ch)

    def transfers(f):
        return [c for c in _calls(f.body) if c.op.name.startswith((TEAM, COMM))]

    team = [TEAM + n for n in ("get", "put", "flush", "drain", "put_value", "drain", "put_with_notify", "drain")]
    comm = [COMM + n for n in ("read", "write", "commit", "drain", "write_value", "drain", "write_with_notify", "drain")]
    device = [n + "_impl" for n in comm]
    assert [c.op.name for c in transfers(exchange)] == team
    prepared = prepare_distributed(tvm.IRModule({"exchange": exchange}))
    expanded = ascend_transform.AscendExpandTeamOps()(prepared)
    primitives = transfers(expanded["exchange"])
    assert [c.op.name for c in primitives] == comm
    for op, primitive in zip(transfers(prepared["exchange"]), primitives):
        if op.op.name == TEAM + "drain":
            assert len(op.args) == 3 and int(primitive.args[3]) == 1
            ir.assert_structural_equal(op.args, primitive.args[:-2])
        else:
            ir.assert_structural_equal(op.args, primitive.args[:-1])
        assert primitive.args[-1].op.name == DIST + "context"

    lowered = ascend_transform.AscendLowerComm()(expanded)
    impls = transfers(lowered["exchange"])
    assert [c.op.name for c in impls] == device
    for primitive, impl in zip(primitives, impls):
        ir.assert_structural_equal(primitive.args, impl.args)

    kernel = _lower(exchange)["exchange_kernel"]
    assert not any(c.op.name == "tirx.call_extern" for c in _calls(kernel.body))
    calls = transfers(kernel)
    assert [c.op.name for c in calls] == device
    read, write, commit, drain, value, _, notify, _ = calls
    ir.assert_structural_equal(commit.args[:3], drain.args[:3])
    assert commit.args[-1].op.name == drain.args[-1].op.name == DIST + "context"
    for op, masks in ((read, (1, 2)), (write, (2, 1)), (notify, (2, 1))):
        remote, local = op.args[2].args[0], op.args[3]
        assert (int(remote.args[3]), int(local.args[3])) == masks
    assert int(value.args[3]) == 11
    assert int(notify.args[4].args[0].args[1]) == 1 and int(notify.args[5]) == 12


def test_wait_lowering_stages():
    @T.prim_func
    def wait(F: T.Tensor((2, 8), "uint64"), C: T.Tensor((4,), "uint32")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            T.wait_until(F[1, 0], 7, cond="eq", scope="window")
            T.wait_until(C[2], 3)

    calls = _calls(wait.body)
    assert any(c.op.name == "tl.ascend_team_wait" for c in calls)
    assert any(c.op.name == "tl.ascend_ubmem_wait_until_local" for c in calls)

    prepared = prepare_distributed(tvm.IRModule({"wait": wait}))
    expanded = ascend_transform.AscendExpandTeamOps()(prepared)
    calls = _calls(expanded["wait"].body)
    assert not any(c.op.name == "tl.ascend_team_wait" for c in calls)
    (comm,) = [c for c in calls if c.op.name == "tl.ascend_comm_wait_flag"]
    region, epoch, ctx = comm.args
    assert region.op.name == DIST + "region" and int(region.args[3]) == 3
    assert int(epoch) == 7 and ctx.op.name == DIST + "context"

    comm_impl = ir.Op.get("tl.ascend_comm_wait_flag_impl")
    local_impl = ir.Op.get("tl.ascend_ubmem_wait_until_local_impl")
    lowered = ascend_transform.AscendLowerComm()(expanded)
    calls = _calls(lowered["wait"].body)
    (window,) = [c for c in calls if c.op.same_as(comm_impl)]
    ir.assert_structural_equal(window.args, comm.args)
    (ubmem,) = [c for c in calls if c.op.name == "tl.ascend_ubmem_wait_until_local"]

    lowered = ascend_transform.AscendLowerUBMem()(lowered)
    (local,) = [c for c in _calls(lowered["wait"].body) if c.op.same_as(local_impl)]
    ir.assert_structural_equal(local.args, ubmem.args)

    calls = _calls(_lower(wait)["wait_kernel"].body)
    unexpected = {"tirx.call_extern", "tl.ascend_team_wait", "tl.ascend_comm_wait_flag", "tl.ascend_ubmem_wait_until_local"}
    assert not any(c.op.name in unexpected for c in calls)
    window, local = [c for c in calls if c.op.same_as(comm_impl) or c.op.same_as(local_impl)]
    assert window.op.same_as(comm_impl) and local.op.same_as(local_impl)
    region, epoch, ctx = window.args
    assert region.op.name == DIST + "region" and int(region.args[1]) == 8 and int(region.args[3]) == 3
    assert int(epoch) == 7 and ctx.op.name == DIST + "context"
    address, target = local.args
    assert address.op.name == "tirx.address_of" and int(target) == 3
