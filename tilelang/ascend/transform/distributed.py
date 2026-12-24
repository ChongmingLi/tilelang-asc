"""Preserve mesh regions and communication order through Ascend lowering."""

from math import prod

from tvm import arith, ir, tirx

PRESERVE_ORDER = "tl.distributed.preserve_order"
AUTO_SYNC = "tl.distributed.auto_sync"
_PREFIX = "tl.distributed."
_TEAM_PREFIX = "tl.ascend_team_"
# Map both frontend team ops and post-lowering device intrinsics into the shared
# V3 operation vocabulary used by footprint analysis and protocol verification.
_COMM_OPS = {
    "tl.ascend_team_get": "v3_read",
    "tl.ascend_team_put": "v3_write",
    "tl.ascend_team_put_value": "v3_write_value",
    "tl.ascend_team_put_with_notify": "v3_write_notify",
    "tl.ascend_team_flush": "v3_commit",
    "tl.ascend_team_drain": "v3_drain",
    "tl.ascend_team_wait": "v3_wait",
    "tl.ascend_comm_read_impl": "v3_read",
    "tl.ascend_comm_write_impl": "v3_write",
    "tl.ascend_comm_write_value_impl": "v3_write_value",
    "tl.ascend_comm_write_with_notify_impl": "v3_write_notify",
    "tl.ascend_comm_commit_impl": "v3_commit",
    "tl.ascend_comm_drain_impl": "v3_drain",
    "tl.ascend_comm_wait_flag_impl": "v3_wait",
}

_MANUAL_SYNC_OPS = {
    "tl.ascend_set_flag",
    "tl.ascend_wait_flag",
    "tl.ascend_pipe_barrier",
    "tl.ascend_cross_core_set_flag",
    "tl.ascend_cross_core_wait_flag",
    "tl.ascend_get_buf",
    "tl.ascend_rls_buf",
}

_TEMP_CALL_ANNOTATIONS = (
    "tl.distributed.drain_writes",
    "tl.distributed.drain_reads",
    "tl.distributed.mc2_reads",
    "tl.distributed.mc2_writes",
    "tl.ascend.core_hint",
    "tl.ascend.memory_order",
    "tl.ascend.progress_handoff",
)

_MC2_PREPARE_OPS = {
    "tl.distributed.mc2_all_gather",
    "tl.distributed.mc2_all_reduce",
    "tl.distributed.mc2_reduce_scatter",
    "tl.distributed.mc2_all_to_all",
    "tl.distributed.mc2_all_to_all_varlen",
    "tl.distributed.mc2_all_to_all_v_write",
}

_COMM_DATA = {"v3_read", "v3_write", "v3_write_notify", "v3_write_value"}
_COMM_CONTROL = {"v3_commit", "v3_drain"}


def preserves_order(func):
    return bool(func.attrs and func.attrs.get(PRESERVE_ORDER, False))


def _op_name(node):
    return node.op.name if isinstance(node, tirx.Call) and isinstance(node.op, ir.Op) else ""


def _name(node):
    name = _op_name(node)
    return _COMM_OPS.get(name, name.removeprefix(_PREFIX))


def _mc2_world_arg(name):
    # Fixed layouts end with ranks/count/stride/repeat/commit. Variable
    # layouts supply tables instead and window writes have one round.
    return {"mc2_all_to_all_varlen": -3, "mc2_all_to_all_v_write": -2}.get(name, -5)


def has_manual_sync_or_core_blocks(func):
    """Return True if func has user-written sync flags or explicit CUBE/VECTOR blocks."""
    found = False

    def visit(node):
        nonlocal found
        if isinstance(node, tirx.SBlock) and node.name_hint in {"CUBE", "VECTOR"}:
            found = True
            return False
        if isinstance(node, tirx.Call):
            if _op_name(node) in _MANUAL_SYNC_OPS and not (node.annotations and node.annotations.get("tl.ascend.progress_handoff")):
                found = True
                return False
        return not found

    tirx.stmt_functor.pre_order_visit(func.body, visit)
    return found


def has_buffer_alias_map(func):
    """Return True if InsertSync + LowerScheduledTIR already attached tl.buffer_alias_map."""
    found = False

    def visit(node):
        nonlocal found
        if isinstance(node, tirx.AttrStmt) and node.attr_key == "tl.buffer_alias_map":
            found = True
            return False
        return not found

    tirx.stmt_functor.pre_order_visit(func.body, visit)
    return found


def has_progress_handoff(func):
    """Return True if func contains compiler-emitted progress handoff flags.

    ``T.wait_until`` / ``T.atomic_store`` emit ``ascend_set_flag``/``wait_flag``
    pairs tagged with ``tl.ascend.progress_handoff``.  Automatic distributed
    sync strips them (``strip_progress_handoffs``) and disables the device-
    template copy (``TL_V3_SYNC_MANAGED``), expecting ``InsertSync`` to
    re-create the acquire edge.
    """
    found = False

    def visit(node):
        nonlocal found
        if isinstance(node, tirx.Call) and node.annotations and node.annotations.get("tl.ascend.progress_handoff"):
            found = True
            return False
        return not found

    tirx.stmt_functor.pre_order_visit(func.body, visit)
    return found


def has_any_sync_op(func):
    """Return True if func still contains any Ascend synchronization intrinsic."""
    found = False

    def visit(node):
        nonlocal found
        if isinstance(node, tirx.Call) and _op_name(node) in _MANUAL_SYNC_OPS:
            found = True
            return False
        return not found

    tirx.stmt_functor.pre_order_visit(func.body, visit)
    return found


def _lower_region(arg, *, remotely_mutable=False):
    """Turn an element region into an address descriptor, not a scalar load."""
    if _op_name(arg) != "tl.region":
        return arg
    base, access, *extents = arg.args
    if not isinstance(base, tirx.BufferLoad) or not isinstance(access, tirx.IntImm):
        raise ValueError("Expected a distributed buffer region")
    buf = base.buffer
    # The frontend only accepts compact contiguous GM. Reconstruct row-major
    # offset and element count without multiplying in int32 first.
    offset, count = tirx.const(0, "int64"), tirx.const(1, "int64")
    for index, size in zip(base.indices, buf.shape):
        offset = offset * tirx.Cast("int64", size) + tirx.Cast("int64", index)
    for extent in extents:
        count *= tirx.Cast("int64", extent)
    # A local wait reads a slot that a peer writes. Mark its backing storage
    # mutable for parameter annotation; this does not imply a local store.
    mask = tirx.const(3, "int32") if remotely_mutable else access
    args = [buf.data, tirx.Cast("int64", buf.elem_offset) + offset, count, mask]
    # Unlike generic tvm_access_ptr, this descriptor is not lowered into an
    # address_of that drops the count and the registered allocation base.
    return tirx.Call("handle", ir.Op.get(_PREFIX + "region"), args, span=arg.span)


def _same_comm_domain(a, b, analyzer):
    def peer(op):
        return op.args[2] if _name(op) in _COMM_CONTROL else op.args[2].args[1]

    return (
        ir.structural_equal(a.args[0], b.args[0])
        and analyzer.can_prove(a.args[1] == b.args[1])
        and analyzer.can_prove(peer(a) == peer(b))
    )


def _annotate_completion_footprints(body):
    """Attach local GM completion regions onto v3_drain / mc2_commit / mc2_wait.

    Called before scheduling so MemoryAccessDetector sees exact GM read/write
    footprints at completion points while keeping tl.region intact.
    """
    analyzer = arith.Analyzer()
    drain_writes: dict[tirx.Call, list[tirx.PrimExpr]] = {}
    drain_reads: dict[tirx.Call, list[tirx.PrimExpr]] = {}
    mc2_reads: dict[tirx.Call, list[tirx.PrimExpr]] = {}
    mc2_writes: dict[tirx.Call, list[tirx.PrimExpr]] = {}

    def collect(node):
        if not isinstance(node, tirx.SeqStmt):
            return
        pending, submitted = [], []
        mc2_work: dict[tirx.Var, tuple[list[tirx.PrimExpr], list[tirx.PrimExpr]]] = {}
        for stmt in node.seq:
            if isinstance(stmt, tirx.Bind) and _op_name(stmt.value) in _MC2_PREPARE_OPS:
                call = stmt.value
                op_name = _op_name(call)
                reads = [call.args[0]] if len(call.args) >= 1 and _op_name(call.args[0]) == "tl.region" else []
                writes = []
                if op_name != "tl.distributed.mc2_all_to_all_v_write" and len(call.args) >= 2 and _op_name(call.args[1]) == "tl.region":
                    writes = [call.args[1]]
                mc2_work[stmt.var] = (reads, writes)
                continue
            if not isinstance(stmt, tirx.Evaluate):
                continue
            op = stmt.value
            full = _op_name(op)
            if full == "tl.distributed.mc2_commit" and op.args and op.args[0] in mc2_work:
                reads, _ = mc2_work[op.args[0]]
                if reads:
                    mc2_reads[op] = reads
                continue
            if full == "tl.distributed.mc2_wait" and op.args and op.args[0] in mc2_work:
                _, writes = mc2_work[op.args[0]]
                if writes:
                    mc2_writes[op] = writes
                continue
            name = _name(op)
            if name in {"v3_read", "v3_write"} and int(op.args[4]) == 0:
                pending.append(op)
                continue
            if name == "v3_commit":
                submitted.extend(pending)
                pending.clear()
                continue
            if name == "v3_drain":
                completed = [item for item in submitted if _same_comm_domain(item, op, analyzer)]
                writes = [item.args[3] for item in completed if _name(item) == "v3_read" and _op_name(item.args[3]) == "tl.region"]
                reads = [
                    item.args[3]
                    for item in completed
                    if _name(item) in {"v3_write", "v3_write_notify"} and _op_name(item.args[3]) == "tl.region"
                ]
                if writes:
                    drain_writes[op] = writes
                if reads:
                    drain_reads[op] = reads
                submitted = [item for item in submitted if not _same_comm_domain(item, op, analyzer)]
            elif name in _COMM_DATA:
                submitted.append(op)

    tirx.stmt_functor.post_order_visit(body, collect)
    if not (drain_writes or drain_reads or mc2_reads or mc2_writes):
        return body

    def rewrite(node):
        extra = {}
        if node in drain_writes:
            extra["tl.distributed.drain_writes"] = drain_writes[node]
        if node in drain_reads:
            extra["tl.distributed.drain_reads"] = drain_reads[node]
        if node in mc2_reads:
            extra["tl.distributed.mc2_reads"] = mc2_reads[node]
        if node in mc2_writes:
            extra["tl.distributed.mc2_writes"] = mc2_writes[node]
        if not extra:
            return None
        ann = dict(node.annotations) if node.annotations else {}
        ann.update(extra)
        return tirx.Call(node.dtype, node.op, node.args, ann, node.span)

    return tirx.stmt_functor.ir_transform(body, None, rewrite, ["tirx.Call"])


def _mark_distributed_func(func):
    """Validate distributed calls and preserve tl.region until after InsertSync."""
    mesh = func.attrs is not None and "tl.distributed.mesh_shape" in func.attrs
    detected = False
    dual_copy = False

    def visit(node):
        nonlocal detected, dual_copy
        name = _op_name(node)
        if name == "tl.tileop.ascend_copy" and "dual_dst_ctl" in node.annotations:
            dual_copy = True
        if not name.startswith((_PREFIX, _TEAM_PREFIX)):
            return
        if not mesh:
            raise ValueError("Distributed operations require explicit mesh= on T.Kernel or T.MixedKernel")
        detected = True

    tirx.stmt_functor.post_order_visit(func.body, visit)
    if not detected:
        return func
    if dual_copy:
        raise ValueError("Distributed compilation does not support combining distributed communication with T.dual_copy in the same kernel")
    body = _annotate_completion_footprints(func.body)
    return func.with_body(body).with_attr(PRESERVE_ORDER, True)


@tirx.transform.prim_func_pass(opt_level=0, name="tl.MarkDistributed")
def mark_distributed(func, _mod, _ctx):
    return _mark_distributed_func(func)


@tirx.transform.prim_func_pass(opt_level=0, name="tl.StripProgressHandoffs")
def strip_progress_handoffs(func, _mod, _ctx):
    """Remove hardcoded event-7 progress handoffs on distributed kernels when InsertSync owns synchronization."""
    if not preserves_order(func):
        return func

    def rewrite(stmt):
        if isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call):
            if stmt.value.annotations and stmt.value.annotations.get("tl.ascend.progress_handoff"):
                return tirx.Evaluate(tirx.const(0, "int32"))
        return None

    body = tirx.stmt_functor.ir_transform(func.body, None, rewrite, ["tirx.Evaluate"])
    return func.with_body(body)


def _is_zero_literal(expr):
    while isinstance(expr, tirx.Cast):
        expr = expr.value
    return isinstance(expr, tirx.IntImm) and int(expr.value) == 0


def _has_mc2_call(stmt):
    found = False

    def visit(node):
        nonlocal found
        if _op_name(node).startswith("tl.distributed.mc2_"):
            found = True
            return False
        return not found

    tirx.stmt_functor.pre_order_visit(stmt, visit)
    return found


def _has_buffer_load(expr):
    found = False

    def visit(node):
        nonlocal found
        if isinstance(node, tirx.BufferLoad):
            found = True

    tirx.stmt_functor.post_order_visit(expr, visit)
    return found


def _coalesce_mc2_ifs(body):
    """Merge consecutive single-branch IfThenElse blocks with equal pure conditions when MC2 ops appear.

    LowerScheduledTIR emits one guarded statement per schedule unit (before the
    late MergeIfStmt pass). Merging adjacent identically-guarded MC2 steps here
    allows _restore_mc2_work_binds to recover SSA Bind handles inside the block.
    """

    def rewrite_seq(node):
        seq = list(node.seq)
        out = []
        changed = False
        i = 0
        while i < len(seq):
            cur = seq[i]
            if isinstance(cur, tirx.IfThenElse) and cur.else_case is None and not _has_buffer_load(cur.condition):
                j = i + 1
                while (
                    j < len(seq)
                    and isinstance(seq[j], tirx.IfThenElse)
                    and seq[j].else_case is None
                    and ir.structural_equal(seq[j].condition, cur.condition)
                ):
                    j += 1
                if j - i > 1 and any(_has_mc2_call(seq[k]) for k in range(i, j)):
                    merged = []
                    for k in range(i, j):
                        then_case = seq[k].then_case
                        if isinstance(then_case, tirx.SeqStmt):
                            merged.extend(then_case.seq)
                        else:
                            merged.append(then_case)
                    out.append(tirx.IfThenElse(cur.condition, tirx.SeqStmt(merged), None))
                    changed = True
                    i = j
                    continue
            out.append(cur)
            i += 1
        if not changed:
            return None
        return out[0] if len(out) == 1 else tirx.SeqStmt(out)

    return tirx.stmt_functor.ir_transform(body, None, rewrite_seq, ["tirx.SeqStmt"])


def _restore_mc2_work_binds(body):
    """Restore guarded MC2 prepare handles hoisted to 1-element local.var buffers by LowerScheduledTIR.

    LowerScheduledTIR lowers conditional ``work = T.mc2_*(...)`` bindings into
    a 1-element ``local.var`` buffer and splits consecutive guarded statements.
    The MC2 protocol verifier expects SSA ``Bind`` variables inside the
    collective block, so coalesce identically-guarded MC2 blocks and
    re-materialize any single-assignment MC2 handle whose uses stay in the same
    sequence as its prepare store.
    """
    body = _coalesce_mc2_ifs(body)
    mc2_stores: list[tuple[tirx.Var, tirx.SeqStmt, tirx.BufferStore]] = []
    other_stores: list[tirx.BufferStore] = []
    all_loads: list[tirx.BufferLoad] = []

    def collect(node):
        if isinstance(node, tirx.SeqStmt):
            for child in node.seq:
                if (
                    isinstance(child, tirx.BufferStore)
                    and child.buffer.scope() == "local.var"
                    and len(child.indices) == 1
                    and _is_zero_literal(child.indices[0])
                    and _op_name(child.value) in _MC2_PREPARE_OPS
                ):
                    mc2_stores.append((child.buffer.data, node, child))
        if isinstance(node, tirx.BufferStore) and node.buffer.scope() == "local.var":
            if _op_name(node.value) not in _MC2_PREPARE_OPS:
                other_stores.append(node)
        elif isinstance(node, tirx.BufferLoad) and node.buffer.scope() == "local.var":
            all_loads.append(node)

    tirx.stmt_functor.post_order_visit(body, collect)
    if not mc2_stores:
        return body

    # Group MC2 prepare stores by buffer data Var identity (same_as) to avoid
    # PrimExpr.__eq__ semantics on tirx.Var keys.
    grouped: list[tuple[tirx.Var, list[tuple[tirx.SeqStmt, tirx.BufferStore]]]] = []
    for data_var, seq_node, store_node in mc2_stores:
        for existing_var, entries in grouped:
            if existing_var.same_as(data_var):
                entries.append((seq_node, store_node))
                break
        else:
            grouped.append((data_var, [(seq_node, store_node)]))

    # Select handles written once by an MC2 prepare op (plus optional zero init)
    # whose reads all occur after the store inside the exact same SeqStmt.
    restorable: list[tuple[tirx.Var, tirx.Var]] = []
    init_stores: list[tirx.BufferStore] = []
    for data_var, entries in grouped:
        if len(entries) != 1:
            continue
        seq_node, store_node = entries[0]
        others = [s for s in other_stores if s.buffer.data.same_as(data_var)]
        if any(not (_is_zero_literal(s.value) and len(s.indices) == 1 and _is_zero_literal(s.indices[0])) for s in others):
            continue
        seq_loads: list[tirx.BufferLoad] = []

        def collect_seq_loads(n):
            if isinstance(n, tirx.BufferLoad) and n.buffer.data.same_as(data_var):
                seq_loads.append(n)

        seq_list = list(seq_node.seq)
        store_idx = next(i for i, s in enumerate(seq_list) if s.same_as(store_node))
        later_stmts = seq_list[store_idx + 1 :]
        if later_stmts:
            # Visit as one SeqStmt so DAG-shared BufferLoad nodes are counted
            # once, matching post_order_visit(body, collect).
            tail = later_stmts[0] if len(later_stmts) == 1 else tirx.SeqStmt(later_stmts)
            tirx.stmt_functor.post_order_visit(tail, collect_seq_loads)
        total_loads = [ld for ld in all_loads if ld.buffer.data.same_as(data_var)]
        if len(seq_loads) != len(total_loads):
            continue
        if any(len(ld.indices) != 1 or not _is_zero_literal(ld.indices[0]) for ld in total_loads):
            continue
        restorable.append((data_var, tirx.Var(store_node.buffer.name, store_node.value.dtype)))
        init_stores.extend(others)

    if not restorable:
        return body

    def lookup_var(data_var):
        for old_var, new_var in restorable:
            if data_var.same_as(old_var):
                return new_var
        return None

    noop = tirx.Evaluate(tirx.const(0, "int32"))

    def rewrite_load(node):
        new_var = lookup_var(node.buffer.data)
        if new_var is not None:
            return new_var
        return None

    def rewrite_stmt(stmt):
        if isinstance(stmt, tirx.AllocBuffer):
            if lookup_var(stmt.buffer.data) is not None:
                return noop
        if isinstance(stmt, tirx.BufferStore):
            if any(stmt.same_as(s) for s in init_stores):
                return noop
            new_var = lookup_var(stmt.buffer.data)
            if new_var is not None and _op_name(stmt.value) in _MC2_PREPARE_OPS:
                return tirx.Bind(new_var, stmt.value)
        if isinstance(stmt, tirx.SeqStmt):
            filtered = [s for s in stmt.seq if not s.same_as(noop)]
            if len(filtered) != len(stmt.seq):
                if not filtered:
                    return noop
                return filtered[0] if len(filtered) == 1 else tirx.SeqStmt(filtered)
        if isinstance(stmt, tirx.SBlock):
            kept = [b for b in stmt.alloc_buffers if lookup_var(b.data) is None]
            if len(kept) != len(stmt.alloc_buffers):
                return tirx.SBlock(
                    stmt.iter_vars,
                    stmt.reads,
                    stmt.writes,
                    stmt.name_hint,
                    stmt.body,
                    stmt.init,
                    kept,
                    stmt.match_buffers,
                    stmt.annotations,
                )
        return None

    body = tirx.stmt_functor.ir_transform(body, None, rewrite_load, ["tirx.BufferLoad"])
    body = tirx.stmt_functor.ir_transform(
        body, None, rewrite_stmt, ["tirx.AllocBuffer", "tirx.BufferStore", "tirx.SeqStmt", "tirx.SBlock"]
    )
    return body


def _lower_distributed_regions_func(func):
    """Lower distributed tl.region descriptors and clean temporary scheduling annotations."""

    def rewrite_call(node):
        name = _op_name(node)
        annotations = node.annotations
        cleaned_ann = annotations
        ann_changed = False
        if annotations:
            cleaned = {k: v for k, v in annotations.items() if str(k) not in _TEMP_CALL_ANNOTATIONS}
            if len(cleaned) != len(annotations):
                cleaned_ann = cleaned
                ann_changed = True
        if name.startswith((_PREFIX, _TEAM_PREFIX)):
            mutates_remotely = name in {"tl.ascend_team_wait", "tl.distributed.v3_poll", "tl.distributed.v3_read_signal"}
            args = [_lower_region(arg, remotely_mutable=mutates_remotely) for arg in node.args]
            if name.startswith("tl.distributed.mc2_") and name not in {"tl.distributed.mc2_commit", "tl.distributed.mc2_wait"}:
                index = _mc2_world_arg(name.removeprefix(_PREFIX))
                if isinstance(args[index], tirx.IntImm) and args[index].value == 0:
                    world = prod(int(n) for n in func.attrs["tl.distributed.mesh_shape"])
                    args[index] = tirx.const(world, "uint32")
            args_changed = any(not a.same_as(b) for a, b in zip(args, node.args))
            if args_changed or ann_changed:
                return tirx.Call(node.dtype, node.op, args, cleaned_ann, node.span)
            return None
        if ann_changed:
            return tirx.Call(node.dtype, node.op, node.args, cleaned_ann, node.span)
        return None

    body = tirx.stmt_functor.ir_transform(func.body, None, rewrite_call, ["tirx.Call"])
    body = _restore_mc2_work_binds(body)
    return func.with_body(body)


@tirx.transform.prim_func_pass(opt_level=0, name="tl.LowerDistributedRegions")
def lower_distributed_regions(func, _mod, _ctx):
    return _lower_distributed_regions_func(func)


@tirx.transform.prim_func_pass(opt_level=0, name="tl.PrepareDistributed")
def prepare_distributed(func, _mod, _ctx):
    """Backward-compatible single-step wrapper combining mark and region lowering."""
    return _lower_distributed_regions_func(_mark_distributed_func(func))


def has_distributed_calls(func):
    """See through host/device splitting, which does not copy the marker."""
    found = False

    def visit(node):
        nonlocal found
        name = _op_name(node)
        found |= name.startswith((_PREFIX, _TEAM_PREFIX)) or name in _COMM_OPS
        return not found

    tirx.stmt_functor.pre_order_visit(func.body, visit)
    return found


def add_launch_record(mod):
    """Expose the rank-local GM record to both host wrappers before ABI lowering.

    The runtime supplies checked device addresses and MC2 scalar values.
    Keep DSL order on the host and let the split call carry the permutation
    to device order.
    """
    devices = {gv for gv, func in mod.functions.items() if isinstance(func, tirx.PrimFunc) and has_distributed_calls(func)}
    for gv, func in list(mod.functions.items()):
        if not isinstance(func, tirx.PrimFunc):
            continue
        record = tirx.Var("tl_dist_record", "int64")
        if gv in devices:
            mod.update_func(gv, tirx.PrimFunc([*func.params, record], func.body, func.ret_type, func.buffer_map, func.attrs, func.span))
        elif preserves_order(func):

            def append_record(call, record=record):
                if isinstance(call.op, ir.GlobalVar) and call.op in devices:
                    return tirx.Call(call.dtype, call.op, [*call.args, record], call.annotations, span=call.span)

            body = tirx.stmt_functor.ir_transform(func.body, None, append_record, ["tirx.Call"])
            args = [func.buffer_map[p].data if p in func.buffer_map else p for p in func.params]
            mod.update_func(gv, tirx.PrimFunc([*args, record], body, func.ret_type, {}, func.attrs, func.span))
    return mod
