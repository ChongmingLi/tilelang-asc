"""Lower declarative T.CrossCoreRing channels into Mode-4 cross-core flags."""

from __future__ import annotations

from dataclasses import dataclass, field

from tvm import arith, ir, tirx

CROSS_CORE_RING_ATTR = "tl.ascend_cross_core_ring"
CROSS_CORE_RING_OP = "tl.ascend_cross_core_ring_op"
CROSS_CORE_RING_FLAG_ANN = "tl.ascend.cross_core_ring_flag"

_CUBE_PIPES = frozenset({"PIPE_S", "PIPE_M", "PIPE_MTE1", "PIPE_MTE2", "PIPE_FIX"})
_VECTOR_PIPES = frozenset({"PIPE_S", "PIPE_V", "PIPE_MTE2", "PIPE_MTE3"})
_L1_SCOPES = frozenset({"shared.l1", "shared.l1.dyn"})
_UB_SCOPES = frozenset({"shared", "shared.dyn"})
_L0_AB_SCOPES = frozenset(
    {
        "shared.l0a",
        "shared.l0a.dyn",
        "shared.l0b",
        "shared.l0b.dyn",
        "shared.l0a.sf",
        "shared.l0b.sf",
    }
)
_L0C_SCOPES = frozenset({"shared.l0c", "shared.l0c.dyn"})
_MODE4_SLOTS_PER_BANK = 16


def _op_name(node) -> str:
    return node.op.name if isinstance(node, tirx.Call) and isinstance(node.op, ir.Op) else ""


def _extract_buffer(expr):
    if isinstance(expr, tirx.BufferLoad):
        return expr.buffer
    if isinstance(expr, tirx.Call) and _op_name(expr) in {"tl.region", "tl.access_ptr"} and expr.args:
        if isinstance(expr.args[0], tirx.BufferLoad):
            return expr.args[0].buffer
    return None


def _copy_pipe(src_buf, dst_buf) -> str:
    if src_buf is None or dst_buf is None:
        return "PIPE_S"
    src_scope = src_buf.scope()
    dst_scope = dst_buf.scope()
    if src_scope == "global" and dst_scope in (_UB_SCOPES | _L1_SCOPES):
        return "PIPE_MTE2"
    if src_scope in _UB_SCOPES and dst_scope in ({"global"} | _L1_SCOPES):
        return "PIPE_MTE3"
    if src_scope in _L1_SCOPES and dst_scope in _L0_AB_SCOPES:
        return "PIPE_MTE1"
    if src_scope in _L0C_SCOPES and dst_scope in ({"global"} | _UB_SCOPES):
        return "PIPE_FIX"
    return "PIPE_V"


def _stmt_touches_var(node, target_var) -> bool:
    if target_var is None or node is None:
        return False
    found = False

    def visit(n):
        nonlocal found
        if isinstance(n, tirx.BufferLoad) and n.buffer.data.same_as(target_var):
            found = True
            return False
        if isinstance(n, tirx.BufferStore) and n.buffer.data.same_as(target_var):
            found = True
            return False
        if isinstance(n, tirx.Var) and n.same_as(target_var):
            found = True
            return False
        return not found

    tirx.stmt_functor.pre_order_visit(node, visit)
    return found


def _call_pipe(call: tirx.Call) -> str | None:
    name = _op_name(call)
    if not name:
        return None
    if name in {"tl.tileop.ascend_copy", "tl.tileop.copy"} and len(call.args) >= 2:
        return _copy_pipe(_extract_buffer(call.args[0]), _extract_buffer(call.args[1]))
    if name in {"tl.ascend_copy_gm_to_cbuf", "tl.ascend_copy_gm_to_ubuf", "tl.ascend_fill_l1", "tl.distributed.v3_pull"}:
        return "PIPE_MTE2"
    if name in {"tl.ascend_copy_ubuf_to_cbuf", "tl.ascend_copy_ubuf_to_gm", "tl.ascend_nd2nz_post_copy"}:
        return "PIPE_MTE3"
    if name in {
        "tl.ascend_load_cbuf_to_ca",
        "tl.ascend_load_cbuf_to_cb",
        "tl.ascend_load_ca_sf",
        "tl.ascend_load_cb_sf",
    }:
        return "PIPE_MTE1"
    if name in {"tl.ascend_copy_matrix_cc_to_ub", "tl.ascend_copy_matrix_cc_to_gm"}:
        return "PIPE_FIX"
    if name in {"tl.tileop.gemm", "tl.tileop.gemm_blockscaled", "tl.ascend_mad", "tl.ascend_mad_mx"}:
        return "PIPE_M"
    if name in {"tl.tileop.reduce", "tl.tileop.finalize_reducer", "tl.ascend_nd2nz_scatter"} or name.startswith("tl.simd."):
        return "PIPE_V"
    if name in {
        "tl.region",
        "tl.tileop.region",
        "tl.access_ptr",
        "tl.distributed.remote",
        "tl.distributed.region",
        "tl.distributed.rank",
        "tl.distributed.world_size",
        CROSS_CORE_RING_OP,
    }:
        return None
    if name.startswith("tl.distributed.") or name in {
        "tl.ascend_wait_control",
        "tl.ascend_control_store",
        "tl.ascend_control_load",
        "tl.ascend_consume_token",
    }:
        return "PIPE_S"
    return None


def _collect_pipe_events(stmt, buf_data) -> list[tuple[str, bool]]:
    """Collect (pipe, touches_buf_data) in program order for a statement."""
    events: list[tuple[str, bool]] = []

    def walk(node):
        if node is None:
            return
        if isinstance(node, tirx.SeqStmt):
            for child in node.seq:
                walk(child)
            return
        if isinstance(node, tirx.SBlock):
            if node.name_hint in {"SIMD_VF", "SIMT_VF"}:
                events.append(("PIPE_V", _stmt_touches_var(node, buf_data)))
                return
            walk(node.body)
            return
        if isinstance(node, tirx.SBlockRealize):
            walk(node.block)
            return
        if isinstance(node, tirx.IfThenElse):
            walk(node.then_case)
            if node.else_case is not None:
                walk(node.else_case)
            return
        if isinstance(node, tirx.AttrStmt):
            walk(node.body)
            return
        if isinstance(node, (tirx.For, tirx.While)):
            walk(node.body)
            return
        if isinstance(node, tirx.Evaluate):
            if isinstance(node.value, tirx.Call):
                pipe = _call_pipe(node.value)
                if pipe is not None:
                    events.append((pipe, _stmt_touches_var(node.value, buf_data)))
            return
        if isinstance(node, tirx.BufferStore):
            events.append(("PIPE_S", _stmt_touches_var(node, buf_data)))
            return

    walk(stmt)
    return events


def _infer_wait_arrive_pipes(stmt, buf_data, allowed_pipes: frozenset[str]) -> tuple[str, str]:
    events = [(p, t) for p, t in _collect_pipe_events(stmt, buf_data) if p in allowed_pipes]
    if buf_data is not None:
        matched = [p for p, t in events if t]
        if matched:
            return matched[0], matched[-1]
    non_scalar = [p for p, _ in events if p != "PIPE_S"]
    if non_scalar:
        return non_scalar[0], non_scalar[-1]
    return "PIPE_S", "PIPE_S"


def _match_subcore_condition(cond, cthread_vars) -> tuple[int, int] | None:
    """If cond partitions subcores on a cthread var, return (then_sid, else_sid)."""
    if isinstance(cond, tirx.EQ):
        lhs, rhs = cond.a, cond.b
        if isinstance(lhs, tirx.Var) and any(lhs.same_as(v) for v in cthread_vars) and isinstance(rhs, tirx.IntImm):
            val = int(rhs.value)
            if val in (0, 1):
                return (val, 1 - val)
        if isinstance(rhs, tirx.Var) and any(rhs.same_as(v) for v in cthread_vars) and isinstance(lhs, tirx.IntImm):
            val = int(lhs.value)
            if val in (0, 1):
                return (val, 1 - val)
    if isinstance(cond, tirx.NE):
        lhs, rhs = cond.a, cond.b
        if isinstance(lhs, tirx.Var) and any(lhs.same_as(v) for v in cthread_vars) and isinstance(rhs, tirx.IntImm):
            val = int(rhs.value)
            if val in (0, 1):
                return (1 - val, val)
        if isinstance(rhs, tirx.Var) and any(rhs.same_as(v) for v in cthread_vars) and isinstance(lhs, tirx.IntImm):
            val = int(lhs.value)
            if val in (0, 1):
                return (1 - val, val)
    return None


@dataclass
class _RingInfo:
    ring_id: str
    slots: int
    producer: str
    consumer: str
    buf_data: tirx.Var | None = None
    producer_wait_pipe: str = "AUTO"
    producer_arrive_pipe: str = "AUTO"
    consumer_wait_pipe: str = "AUTO"
    consumer_arrive_pipe: str = "AUTO"
    has_produce: bool = False
    has_consume: bool = False
    has_acquire_produce: bool = False
    has_release_produce: bool = False
    has_acquire_consume: bool = False
    has_release_consume: bool = False
    has_explicit_seed: bool = False
    has_explicit_drain: bool = False
    produce_bodies: list = field(default_factory=list)
    consume_bodies: list = field(default_factory=list)
    producer_block_stmt: tirx.Stmt | None = None
    consumer_block_stmt: tirx.Stmt | None = None
    base_id: int = -1


def _role_matches_context(role: str, core: str | None, subcore: int | None, vector_count: int) -> bool:
    if role == "cube":
        return core == "cube"
    if core != "vector":
        return False
    if role == "vector":
        return True
    if role == "vector0":
        return subcore in (0, None)
    if role == "vector1":
        if vector_count < 2:
            return False
        return subcore in (1, None)
    return False


def _make_flag_call(is_set: bool, pipe: str, flag_id: tirx.PrimExpr) -> tirx.Stmt:
    op = ir.Op.get("tl.ascend_cross_core_set_flag" if is_set else "tl.ascend_cross_core_wait_flag")
    call = tirx.Call(
        "handle",
        op,
        [tirx.IntImm("int32", 4), tirx.StringImm(pipe), flag_id],
        annotations={CROSS_CORE_RING_FLAG_ANN: tirx.IntImm("int32", 1)},
    )
    return tirx.Evaluate(call)


def _emit_ring_flags(
    is_set: bool,
    role: str,
    other_role: str,
    pipe: str,
    slot_expr: tirx.PrimExpr,
    base_id: int,
    vector_count: int,
) -> list[tirx.Stmt]:
    analyzer = arith.Analyzer()

    def make_id(offset: int) -> tirx.PrimExpr:
        expr = tirx.IntImm("int32", base_id + offset) + tirx.Cast("int32", slot_expr)
        return analyzer.simplify(expr)

    if role != "cube":
        return [_make_flag_call(is_set, pipe, make_id(0))]

    # Cube side addresses AIV0 as 0..15 and AIV1 as 16..31.
    if other_role == "vector0" or (other_role == "vector" and vector_count == 1):
        return [_make_flag_call(is_set, pipe, make_id(0))]
    if other_role == "vector1":
        return [_make_flag_call(is_set, pipe, make_id(_MODE4_SLOTS_PER_BANK))]
    return [
        _make_flag_call(is_set, pipe, make_id(0)),
        _make_flag_call(is_set, pipe, make_id(_MODE4_SLOTS_PER_BANK)),
    ]


def _flatten_stmts(stmts: list[tirx.Stmt]) -> tirx.Stmt:
    flat: list[tirx.Stmt] = []
    for s in stmts:
        if s is None:
            continue
        if isinstance(s, tirx.SeqStmt):
            flat.extend(s.seq)
        else:
            flat.append(s)
    if not flat:
        return tirx.Evaluate(tirx.const(0, "int32"))
    if len(flat) == 1:
        return flat[0]
    return tirx.SeqStmt(flat)


def has_cross_core_rings(func: tirx.PrimFunc) -> bool:
    """Return True if func contains any declarative T.CrossCoreRing markers."""
    found = False

    def visit(node):
        nonlocal found
        if isinstance(node, tirx.AttrStmt) and node.attr_key == CROSS_CORE_RING_ATTR:
            found = True
            return False
        if isinstance(node, tirx.Call) and _op_name(node) == CROSS_CORE_RING_OP:
            found = True
            return False
        return not found

    tirx.stmt_functor.pre_order_visit(func.body, visit)
    return found


def _as_str(val) -> str:
    return val.value if isinstance(val, tirx.StringImm) else str(val)


def _lower_cross_core_rings_func(func: tirx.PrimFunc) -> tirx.PrimFunc:
    if not has_cross_core_rings(func):
        return func

    rings: dict[str, _RingInfo] = {}
    ring_order: list[str] = []
    reserved_banks: list[set[int]] = [set(), set()]
    kernel_vector_count = 2
    cube_block_stmt = None
    vector_block_stmt = None
    has_explicit_cube = False
    has_explicit_vector = False
    analyzer = arith.Analyzer()

    def register_meta(meta, op_kind: str, slot_expr: tirx.PrimExpr, core, subcore, vector_count, body, enclosing_core_stmt):
        ring_id = _as_str(meta["ring_id"])
        slots = int(meta["slots"].value)
        producer = _as_str(meta["producer"])
        consumer = _as_str(meta["consumer"])
        buf_data = meta["buf_data"] if "buf_data" in meta else None
        p_wait = _as_str(meta["producer_wait_pipe"])
        p_arrive = _as_str(meta["producer_arrive_pipe"])
        c_wait = _as_str(meta["consumer_wait_pipe"])
        c_arrive = _as_str(meta["consumer_arrive_pipe"])

        if isinstance(slot_expr, tirx.IntImm):
            sv = int(slot_expr.value)
            if sv < 0 or sv >= slots:
                raise ValueError(f"CrossCoreRing {ring_id!r} slot {sv} out of range [0, {slots})")
        else:
            bound = analyzer.const_int_bound(slot_expr)
            if bound.max_value < 0 or bound.min_value >= slots:
                raise ValueError(
                    f"CrossCoreRing {ring_id!r} slot expression {slot_expr} is provably outside [0, {slots})"
                )

        if ring_id not in rings:
            rings[ring_id] = _RingInfo(
                ring_id=ring_id,
                slots=slots,
                producer=producer,
                consumer=consumer,
                buf_data=buf_data,
                producer_wait_pipe=p_wait,
                producer_arrive_pipe=p_arrive,
                consumer_wait_pipe=c_wait,
                consumer_arrive_pipe=c_arrive,
            )
            ring_order.append(ring_id)
        info = rings[ring_id]
        if (info.slots, info.producer, info.consumer) != (slots, producer, consumer):
            raise ValueError(f"CrossCoreRing {ring_id!r} has inconsistent declaration across sites")

        is_prod_op = op_kind in {"produce", "acquire_produce", "release_produce", "drain"}
        expected_role = info.producer if is_prod_op else info.consumer
        if core is None:
            raise ValueError(
                f"CrossCoreRing {ring_id!r} operation {op_kind!r} requires explicit T.Cube()/T.Vector() blocks"
            )
        if not _role_matches_context(expected_role, core, subcore, vector_count):
            loc = core if subcore is None else f"{core}{subcore}"
            raise ValueError(
                f"CrossCoreRing {ring_id!r} operation {op_kind!r} requires role {expected_role!r}, "
                f"but appeared inside {loc!r} (vector_count={vector_count})"
            )

        if op_kind == "produce":
            info.has_produce = True
            info.produce_bodies.append(body)
            info.producer_block_stmt = enclosing_core_stmt
        elif op_kind == "consume":
            info.has_consume = True
            info.consume_bodies.append(body)
            info.consumer_block_stmt = enclosing_core_stmt
        elif op_kind == "acquire_produce":
            info.has_produce = True
            info.has_acquire_produce = True
            info.producer_block_stmt = enclosing_core_stmt
        elif op_kind == "release_produce":
            info.has_produce = True
            info.has_release_produce = True
            info.producer_block_stmt = enclosing_core_stmt
        elif op_kind == "acquire_consume":
            info.has_consume = True
            info.has_acquire_consume = True
            info.consumer_block_stmt = enclosing_core_stmt
        elif op_kind == "release_consume":
            info.has_consume = True
            info.has_release_consume = True
            info.consumer_block_stmt = enclosing_core_stmt
        elif op_kind == "seed":
            info.has_explicit_seed = True
            info.consumer_block_stmt = enclosing_core_stmt
        elif op_kind == "drain":
            info.has_explicit_drain = True
            info.producer_block_stmt = enclosing_core_stmt
        else:
            raise ValueError(f"Unsupported CrossCoreRing operation {op_kind!r}")

    def collect(stmt, core, subcore, vector_count, cthread_vars, enclosing_core_stmt):
        nonlocal kernel_vector_count, cube_block_stmt, vector_block_stmt, has_explicit_cube, has_explicit_vector
        if stmt is None:
            return
        if isinstance(stmt, tirx.SeqStmt):
            for child in stmt.seq:
                collect(child, core, subcore, vector_count, cthread_vars, enclosing_core_stmt)
            return
        if isinstance(stmt, tirx.SBlock):
            if stmt.name_hint == "CUBE":
                has_explicit_cube = True
                cube_block_stmt = stmt.body
                collect(stmt.body, "cube", None, vector_count, cthread_vars, stmt.body)
                return
            if stmt.name_hint == "VECTOR":
                has_explicit_vector = True
                vc = int(stmt.annotations["vector_count"].value) if stmt.annotations and "vector_count" in stmt.annotations else 2
                kernel_vector_count = vc
                vector_block_stmt = stmt.body
                sc = 0 if vc == 1 else None
                collect(stmt.body, "vector", sc, vc, cthread_vars, stmt.body)
                return
            collect(stmt.body, core, subcore, vector_count, cthread_vars, enclosing_core_stmt)
            return
        if isinstance(stmt, tirx.SBlockRealize):
            collect(stmt.block, core, subcore, vector_count, cthread_vars, enclosing_core_stmt)
            return
        if isinstance(stmt, tirx.AttrStmt):
            if stmt.attr_key == "thread_extent" and isinstance(stmt.node, tirx.IterVar) and stmt.node.thread_tag == "cthread":
                next_vars = (*cthread_vars, stmt.node.var)
                collect(stmt.body, core, subcore, vector_count, next_vars, enclosing_core_stmt)
                return
            if stmt.attr_key == CROSS_CORE_RING_ATTR:
                meta = stmt.node
                register_meta(meta, _as_str(meta["op"]), stmt.value, core, subcore, vector_count, stmt.body, enclosing_core_stmt)
                collect(stmt.body, core, subcore, vector_count, cthread_vars, enclosing_core_stmt)
                return
            collect(stmt.body, core, subcore, vector_count, cthread_vars, enclosing_core_stmt)
            return
        if isinstance(stmt, tirx.IfThenElse):
            split = _match_subcore_condition(stmt.condition, cthread_vars) if core == "vector" and subcore is None else None
            if split is not None:
                then_sid, else_sid = split
                collect(stmt.then_case, core, then_sid, vector_count, cthread_vars, stmt.then_case)
                if stmt.else_case is not None:
                    collect(stmt.else_case, core, else_sid, vector_count, cthread_vars, stmt.else_case)
                return
            collect(stmt.then_case, core, subcore, vector_count, cthread_vars, enclosing_core_stmt)
            if stmt.else_case is not None:
                collect(stmt.else_case, core, subcore, vector_count, cthread_vars, enclosing_core_stmt)
            return
        if isinstance(stmt, tirx.For):
            next_vars = cthread_vars
            if stmt.thread_binding is not None and stmt.thread_binding.thread_tag == "cthread":
                next_vars = (*cthread_vars, stmt.loop_var)
            elif stmt.annotations and "launch_dim_tag" in stmt.annotations and _as_str(stmt.annotations["launch_dim_tag"]) == "cthread":
                next_vars = (*cthread_vars, stmt.loop_var)
            collect(stmt.body, core, subcore, vector_count, next_vars, enclosing_core_stmt)
            return
        if isinstance(stmt, tirx.While):
            collect(stmt.body, core, subcore, vector_count, cthread_vars, enclosing_core_stmt)
            return
        if isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call):
            call = stmt.value
            name = _op_name(call)
            if name == CROSS_CORE_RING_OP:
                op_kind = str(call.args[1].value)
                register_meta(call.annotations, op_kind, call.args[2], core, subcore, vector_count, None, enclosing_core_stmt)
                return
            if name in {"tl.ascend_cross_core_set_flag", "tl.ascend_cross_core_wait_flag"} and len(call.args) == 3:
                fid = call.args[2]
                bound = analyzer.const_int_bound(fid)
                if bound.min_value >= 0 and bound.max_value < 32 and bound.max_value - bound.min_value < 32:
                    for v in range(int(bound.min_value), int(bound.max_value) + 1):
                        if core == "cube":
                            bank = 1 if v >= _MODE4_SLOTS_PER_BANK else 0
                            reserved_banks[bank].add(v % _MODE4_SLOTS_PER_BANK)
                        elif subcore in (0, 1):
                            reserved_banks[subcore].add(v % _MODE4_SLOTS_PER_BANK)
                        else:
                            reserved_banks[0].add(v % _MODE4_SLOTS_PER_BANK)
                            reserved_banks[1].add(v % _MODE4_SLOTS_PER_BANK)

    collect(func.body, None, None, 2, (), None)

    if not has_explicit_cube or not has_explicit_vector:
        raise ValueError("T.CrossCoreRing requires both T.Cube() and T.Vector() blocks in the kernel")

    # Validate completeness, infer hardware pipes, and allocate Mode-4 flag IDs.
    for rid in ring_order:
        info = rings[rid]
        if not info.has_produce or not info.has_consume:
            raise ValueError(
                f"CrossCoreRing {rid!r} must have both producer ({info.producer}) and consumer ({info.consumer}) operations"
            )
        if info.has_acquire_produce != info.has_release_produce:
            raise ValueError(f"CrossCoreRing {rid!r} has unbalanced acquire_produce/release_produce")
        if info.has_acquire_consume != info.has_release_consume:
            raise ValueError(f"CrossCoreRing {rid!r} has unbalanced acquire_consume/release_consume")

        def resolve_side_pipes(role: str, explicit_w: str, explicit_a: str, bodies, fallback_stmt):
            allowed = _CUBE_PIPES if role == "cube" else _VECTOR_PIPES
            if explicit_w != "AUTO" and explicit_a != "AUTO":
                return explicit_w, explicit_a
            inferred_w = None
            inferred_a = None
            if bodies:
                for b in bodies:
                    w, a = _infer_wait_arrive_pipes(b, info.buf_data, allowed)
                    if inferred_w is None:
                        inferred_w, inferred_a = w, a
                    elif w != "PIPE_S" and inferred_w == "PIPE_S":
                        inferred_w = w
                    if a != "PIPE_S":
                        inferred_a = a
            elif fallback_stmt is not None and info.buf_data is not None:
                inferred_w, inferred_a = _infer_wait_arrive_pipes(fallback_stmt, info.buf_data, allowed)
            else:
                inferred_w, inferred_a = "PIPE_S", "PIPE_S"
            return (
                explicit_w if explicit_w != "AUTO" else inferred_w,
                explicit_a if explicit_a != "AUTO" else inferred_a,
            )

        info.producer_wait_pipe, info.producer_arrive_pipe = resolve_side_pipes(
            info.producer,
            info.producer_wait_pipe,
            info.producer_arrive_pipe,
            info.produce_bodies,
            info.producer_block_stmt if info.producer_block_stmt is not None else (cube_block_stmt if info.producer == "cube" else vector_block_stmt),
        )
        info.consumer_wait_pipe, info.consumer_arrive_pipe = resolve_side_pipes(
            info.consumer,
            info.consumer_wait_pipe,
            info.consumer_arrive_pipe,
            info.consume_bodies,
            info.consumer_block_stmt if info.consumer_block_stmt is not None else (cube_block_stmt if info.consumer == "cube" else vector_block_stmt),
        )

        # Allocate contiguous Mode-4 flag IDs per bank.
        vec_role = info.consumer if info.producer == "cube" else info.producer
        if vec_role == "vector0" or (vec_role == "vector" and kernel_vector_count == 1):
            banks = (0,)
        elif vec_role == "vector1":
            banks = (1,)
        else:
            banks = (0, 1)

        chosen = -1
        for base in range(_MODE4_SLOTS_PER_BANK - info.slots + 1):
            if all((base + s) not in reserved_banks[b] for b in banks for s in range(info.slots)):
                chosen = base
                break
        if chosen < 0:
            raise ValueError(
                f"CrossCoreRing {rid!r} cannot allocate {info.slots} contiguous Mode-4 flag slot(s) "
                f"in bank(s) {banks} without colliding with other rings or explicit cross-core flags"
            )
        for b in banks:
            for s in range(info.slots):
                reserved_banks[b].add(chosen + s)
        info.base_id = chosen

    def make_seed_stmts(info: _RingInfo) -> list[tirx.Stmt]:
        stmts: list[tirx.Stmt] = []
        for s in range(info.slots):
            stmts.extend(
                _emit_ring_flags(
                    is_set=True,
                    role=info.consumer,
                    other_role=info.producer,
                    pipe=info.consumer_arrive_pipe,
                    slot_expr=tirx.IntImm("int32", s),
                    base_id=info.base_id,
                    vector_count=kernel_vector_count,
                )
            )
        return stmts

    def make_drain_stmts(info: _RingInfo) -> list[tirx.Stmt]:
        stmts: list[tirx.Stmt] = []
        for s in range(info.slots):
            stmts.extend(
                _emit_ring_flags(
                    is_set=False,
                    role=info.producer,
                    other_role=info.consumer,
                    pipe=info.producer_wait_pipe,
                    slot_expr=tirx.IntImm("int32", s),
                    base_id=info.base_id,
                    vector_count=kernel_vector_count,
                )
            )
        return stmts

    # Group auto-seeds and auto-drains by owning role.
    auto_seeds: dict[str, list[tirx.Stmt]] = {"cube": [], "vector": [], "vector0": [], "vector1": []}
    auto_drains: dict[str, list[tirx.Stmt]] = {"cube": [], "vector": [], "vector0": [], "vector1": []}
    for rid in ring_order:
        info = rings[rid]
        if not info.has_explicit_seed:
            auto_seeds[info.consumer].extend(make_seed_stmts(info))
        if not info.has_explicit_drain:
            auto_drains[info.producer].extend(make_drain_stmts(info))

    def inject_vector_boundary(body: tirx.Stmt, cthread_vars, vector_count: int) -> tirx.Stmt:
        """Place auto-seeds at start and auto-drains at end of Vector (or subcore branches)."""
        if isinstance(body, tirx.AttrStmt) and body.attr_key == "thread_extent" and isinstance(body.node, tirx.IterVar) and body.node.thread_tag == "cthread":
            inner = inject_vector_boundary(body.body, (*cthread_vars, body.node.var), vector_count)
            return tirx.AttrStmt(body.node, body.attr_key, body.value, inner)

        seed_all = auto_seeds["vector"]
        drain_all = auto_drains["vector"]
        seed0, drain0 = auto_seeds["vector0"], auto_drains["vector0"]
        seed1, drain1 = auto_seeds["vector1"], auto_drains["vector1"]

        if vector_count == 1:
            return _flatten_stmts([*seed_all, *seed0, body, *drain0, *drain_all])

        # If body is a top-level subcore split `if sid == 0: ... else: ...`,
        # place per-subcore seeds/drains directly inside their branch so
        # SplitExplicitCoreRoots sees a clean top-level subcore partition.
        target_if = body
        if isinstance(body, tirx.SeqStmt) and len(body.seq) == 1:
            target_if = body.seq[0]
        if isinstance(target_if, tirx.IfThenElse):
            split = _match_subcore_condition(target_if.condition, cthread_vars)
            if split is not None:
                then_sid, else_sid = split
                then_seed = seed0 if then_sid == 0 else seed1
                then_drain = drain0 if then_sid == 0 else drain1
                else_seed = seed0 if else_sid == 0 else seed1
                else_drain = drain0 if else_sid == 0 else drain1
                new_then = _flatten_stmts([*seed_all, *then_seed, target_if.then_case, *then_drain, *drain_all])
                if target_if.else_case is not None:
                    new_else = _flatten_stmts([*seed_all, *else_seed, target_if.else_case, *else_drain, *drain_all])
                elif else_seed or else_drain or seed_all or drain_all:
                    new_else = _flatten_stmts([*seed_all, *else_seed, *else_drain, *drain_all])
                else:
                    new_else = None
                return tirx.IfThenElse(target_if.condition, new_then, new_else)

        sid_var = cthread_vars[-1] if cthread_vars else None
        prefix = list(seed_all)
        suffix = list(drain_all)
        if seed0 and sid_var is not None:
            prefix.append(tirx.IfThenElse(sid_var == 0, _flatten_stmts(seed0), None))
        if seed1 and sid_var is not None:
            prefix.append(tirx.IfThenElse(sid_var == 1, _flatten_stmts(seed1), None))
        if drain0 and sid_var is not None:
            suffix.append(tirx.IfThenElse(sid_var == 0, _flatten_stmts(drain0), None))
        if drain1 and sid_var is not None:
            suffix.append(tirx.IfThenElse(sid_var == 1, _flatten_stmts(drain1), None))
        return _flatten_stmts([*prefix, body, *suffix])

    def rewrite(stmt, cthread_vars):
        if stmt is None:
            return None
        if isinstance(stmt, tirx.SeqStmt):
            return _flatten_stmts([rewrite(c, cthread_vars) for c in stmt.seq])
        if isinstance(stmt, tirx.SBlock):
            new_body = rewrite(stmt.body, cthread_vars)
            if stmt.name_hint == "CUBE":
                if auto_seeds["cube"] or auto_drains["cube"]:
                    new_body = _flatten_stmts([*auto_seeds["cube"], new_body, *auto_drains["cube"]])
            elif stmt.name_hint == "VECTOR":
                vc = int(stmt.annotations["vector_count"].value) if stmt.annotations and "vector_count" in stmt.annotations else 2
                if any(auto_seeds[k] or auto_drains[k] for k in ("vector", "vector0", "vector1")):
                    new_body = inject_vector_boundary(new_body, cthread_vars, vc)
            if new_body.same_as(stmt.body):
                return stmt
            return tirx.SBlock(
                stmt.iter_vars,
                stmt.reads,
                stmt.writes,
                stmt.name_hint,
                new_body,
                stmt.init,
                stmt.alloc_buffers,
                stmt.match_buffers,
                stmt.annotations,
            )
        if isinstance(stmt, tirx.SBlockRealize):
            new_block = rewrite(stmt.block, cthread_vars)
            if new_block.same_as(stmt.block):
                return stmt
            return tirx.SBlockRealize(stmt.iter_values, stmt.predicate, new_block)
        if isinstance(stmt, tirx.AttrStmt):
            if stmt.attr_key == "thread_extent" and isinstance(stmt.node, tirx.IterVar) and stmt.node.thread_tag == "cthread":
                new_body = rewrite(stmt.body, (*cthread_vars, stmt.node.var))
                if new_body.same_as(stmt.body):
                    return stmt
                return tirx.AttrStmt(stmt.node, stmt.attr_key, stmt.value, new_body)
            if stmt.attr_key == CROSS_CORE_RING_ATTR:
                meta = stmt.node
                info = rings[_as_str(meta["ring_id"])]
                op_kind = _as_str(meta["op"])
                slot_expr = stmt.value
                inner = rewrite(stmt.body, cthread_vars)
                if op_kind == "produce":
                    waits = _emit_ring_flags(
                        False, info.producer, info.consumer, info.producer_wait_pipe, slot_expr, info.base_id, kernel_vector_count
                    )
                    sets = _emit_ring_flags(
                        True, info.producer, info.consumer, info.producer_arrive_pipe, slot_expr, info.base_id, kernel_vector_count
                    )
                    return _flatten_stmts([*waits, inner, *sets])
                if op_kind == "consume":
                    waits = _emit_ring_flags(
                        False, info.consumer, info.producer, info.consumer_wait_pipe, slot_expr, info.base_id, kernel_vector_count
                    )
                    sets = _emit_ring_flags(
                        True, info.consumer, info.producer, info.consumer_arrive_pipe, slot_expr, info.base_id, kernel_vector_count
                    )
                    return _flatten_stmts([*waits, inner, *sets])
                raise ValueError(f"Unexpected scoped CrossCoreRing op {op_kind!r}")
            new_body = rewrite(stmt.body, cthread_vars)
            if new_body.same_as(stmt.body):
                return stmt
            return tirx.AttrStmt(stmt.node, stmt.attr_key, stmt.value, new_body)
        if isinstance(stmt, tirx.IfThenElse):
            new_then = rewrite(stmt.then_case, cthread_vars)
            new_else = rewrite(stmt.else_case, cthread_vars) if stmt.else_case is not None else None
            if new_then.same_as(stmt.then_case) and (new_else is None or new_else.same_as(stmt.else_case)):
                return stmt
            return tirx.IfThenElse(stmt.condition, new_then, new_else)
        if isinstance(stmt, tirx.For):
            next_vars = cthread_vars
            if stmt.thread_binding is not None and stmt.thread_binding.thread_tag == "cthread":
                next_vars = (*cthread_vars, stmt.loop_var)
            elif stmt.annotations and "launch_dim_tag" in stmt.annotations and _as_str(stmt.annotations["launch_dim_tag"]) == "cthread":
                next_vars = (*cthread_vars, stmt.loop_var)
            new_body = rewrite(stmt.body, next_vars)
            if new_body.same_as(stmt.body):
                return stmt
            return tirx.For(
                stmt.loop_var,
                stmt.min,
                stmt.extent,
                stmt.kind,
                new_body,
                stmt.thread_binding,
                stmt.annotations,
                stmt.step,
            )
        if isinstance(stmt, tirx.While):
            new_body = rewrite(stmt.body, cthread_vars)
            if new_body.same_as(stmt.body):
                return stmt
            return tirx.While(stmt.condition, new_body)
        if isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call) and _op_name(stmt.value) == CROSS_CORE_RING_OP:
            call = stmt.value
            info = rings[str(call.args[0].value)]
            op_kind = str(call.args[1].value)
            slot_expr = call.args[2]
            if op_kind == "seed":
                return _flatten_stmts(make_seed_stmts(info))
            if op_kind == "drain":
                return _flatten_stmts(make_drain_stmts(info))
            if op_kind == "acquire_produce":
                return _flatten_stmts(
                    _emit_ring_flags(
                        False, info.producer, info.consumer, info.producer_wait_pipe, slot_expr, info.base_id, kernel_vector_count
                    )
                )
            if op_kind == "release_produce":
                return _flatten_stmts(
                    _emit_ring_flags(
                        True, info.producer, info.consumer, info.producer_arrive_pipe, slot_expr, info.base_id, kernel_vector_count
                    )
                )
            if op_kind == "acquire_consume":
                return _flatten_stmts(
                    _emit_ring_flags(
                        False, info.consumer, info.producer, info.consumer_wait_pipe, slot_expr, info.base_id, kernel_vector_count
                    )
                )
            if op_kind == "release_consume":
                return _flatten_stmts(
                    _emit_ring_flags(
                        True, info.consumer, info.producer, info.consumer_arrive_pipe, slot_expr, info.base_id, kernel_vector_count
                    )
                )
            raise ValueError(f"Unsupported CrossCoreRing op {op_kind!r}")
        return stmt

    new_body = rewrite(func.body, ())
    return func.with_body(new_body)


@tirx.transform.prim_func_pass(opt_level=0, name="tl.LowerCrossCoreRings")
def lower_cross_core_rings(func, _mod, _ctx):
    return _lower_cross_core_rings_func(func)
