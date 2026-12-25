"""Check CommRW completion domains in straight-line TIR before device export."""

from tvm import arith, ir, tirx

from .distributed import _name

_DATA = {"v3_read", "v3_write", "v3_write_notify", "v3_write_value"}
_CONTROL = {"v3_commit", "v3_drain"}
_CTP = _DATA | _CONTROL
# Read/write operands are (workspace, lane, remote, local, mode, context).
_MODE = 4
# Drain operands are (workspace, lane, peer, reads, context).
_DRAIN_READS = 3
_PUBLIC = {"v3_write_notify": "write", "v3_write_value": "write", "v3_wait": "wait_until", "v3_read_signal": "atomic_load"}


def _lane_count(kernel, analyzer):
    """Prove one issuer per SQ. Only 32 static bx values are possible.

    Specialize block predicates (including bx == 0 and bx < N). When
    a predicate depends on runtime data, check both paths conservatively.
    """
    blocks = int(kernel.attrs["thread_extent"]["blockIdx.x"])
    if not 1 <= blocks <= 32:
        raise ValueError("CommRW supports 1 to 32 blocks")
    bindings = []

    def find_block(node):
        if isinstance(node, tirx.AttrStmt) and node.attr_key == "thread_extent" and node.node.thread_tag == "blockIdx.x":
            bindings.append(node.node.var)

    tirx.stmt_functor.post_order_visit(kernel.body, find_block)
    if blocks > 1 and len(bindings) != 1:
        raise ValueError("Expected one CommRW block binding")
    lanes = 1

    def specialize(expr, bx, env):
        vmap = dict(env)
        if bindings:
            vmap[bindings[0]] = tirx.const(bx, "int32")
        if vmap:
            expr = tirx.stmt_functor.substitute(expr, vmap)
        return analyzer.simplify(expr)

    def check(stmt, active, env):
        if not active:
            return
        nonlocal lanes
        if isinstance(stmt, tirx.SeqStmt):
            local_env = dict(env)
            for item in stmt.seq:
                if isinstance(item, tirx.Bind):
                    local_env[item.var] = tirx.stmt_functor.substitute(item.value, local_env) if local_env else item.value
                    check(tirx.Evaluate(item.value), active, local_env)
                else:
                    check(item, active, local_env)
            return
        if isinstance(stmt, tirx.IfThenElse):
            yes, no = [], []
            for bx in active:
                cond = specialize(stmt.condition, bx, env)
                if not isinstance(cond, tirx.IntImm) or int(cond):
                    yes.append(bx)
                if not isinstance(cond, tirx.IntImm) or not int(cond):
                    no.append(bx)
            check(stmt.then_case, yes, env)
            if stmt.else_case is not None:
                check(stmt.else_case, no, env)
            return

        def visit(node):
            nonlocal lanes
            if isinstance(node, (tirx.SeqStmt, tirx.IfThenElse)):
                check(node, active, env)
                return node
            if isinstance(node, tirx.Call) and _name(node) in _CTP:
                for bx in active:
                    lane = specialize(node.args[1], bx, env)
                    if not isinstance(lane, tirx.IntImm) or int(lane) != bx:
                        raise ValueError("CommRW requires a single SQ owner per lane: use lane=bx or guard lane 0 with bx == 0")
                lanes = max(lanes, max(active) + 1)
            return None

        tirx.stmt_functor.ir_transform(stmt, visit, None, ["tirx.SeqStmt", "tirx.IfThenElse", "tirx.Call"])

    check(kernel.body, range(blocks), {})
    return lanes


def prepare_aiv_comm(kernel):
    required, verified, tails = set(), set(), set()
    write_only_drains = set()
    operations = []
    analyzer = arith.Analyzer()
    protocols = set()

    def same_domain(a, b):
        def peer(op):
            return op.args[2] if _name(op) in _CONTROL else op.args[2].args[1]

        return (
            ir.structural_equal(a.args[0], b.args[0])
            and analyzer.can_prove(a.args[1] == b.args[1])
            and analyzer.can_prove(peer(a) == peer(b))
        )

    def verify(seq):
        pending, submitted = [], []
        for stmt in seq:
            op = stmt.value if isinstance(stmt, tirx.Evaluate) else None
            name = _name(op)
            if name in _DATA:
                for item in submitted:
                    if ir.structural_equal(item.args[0], op.args[0]) and not same_domain(item, op):
                        raise ValueError("Drain the channel before reusing its workspace for different peers or lanes")
            if name in {"v3_read", "v3_write"} and int(op.args[_MODE]) == 0:
                pending.append(op)
                continue
            if name == "v3_commit":
                if not 1 <= len(pending) <= 8:
                    raise ValueError("CommRW commit requires 1..8 contiguous staged transfers")
                if not all(same_domain(item, op) for item in pending):
                    raise ValueError("CommRW commit cannot span different peers or workspaces or lanes")
                submitted.extend(pending)
                tails.add(pending[-1])
                verified.update(pending)
                pending.clear()
            elif pending:
                raise ValueError("CommRW staged transfers must be followed by commit in the same block")

            if name == "v3_drain":
                completed = [item for item in submitted if same_domain(item, op)]
                if not completed:
                    raise ValueError("CommRW drain requires a matching submission in the same block")
                if all(_name(item) != "v3_read" for item in completed):
                    write_only_drains.add(op)
                submitted = [item for item in submitted if not same_domain(item, op)]
            elif name in _DATA:
                submitted.append(op)
            elif submitted and not isinstance(stmt, (tirx.Evaluate, tirx.Bind, tirx.BufferStore)):
                raise ValueError("Drain CommRW submissions before leaving straight-line control flow")
            if name in _CTP:
                verified.add(op)
        if submitted:
            raise ValueError("Missing CommRW drain before leaving this block")

    def visit(node):
        if isinstance(node, tirx.SeqStmt):
            verify(node.seq)
        elif isinstance(node, tirx.Call):
            name = _name(node)
            if name in _CTP:
                required.add(node)
                protocols.add("ub_ctp")
            if name == "v3_pull":
                protocols.add("ub_mem")
            if name in {"v3_wait", "v3_read_signal"}:
                protocols.add("ub_ctp")
            if name.startswith("v3_"):
                operations.append(_PUBLIC.get(name, name[3:]))

    tirx.stmt_functor.post_order_visit(kernel.body, visit)
    if required != verified:
        raise ValueError("Unclosed CommRW batch, unmatched commit or missing drain")

    def rewrite(node):
        if node in write_only_drains:
            index, value = _DRAIN_READS, 0
        elif node in tails:
            index, value = _MODE, 2
        else:
            return None
        args = list(node.args)
        args[index] = tirx.const(value, "int32")
        return tirx.Call(node.dtype, node.op, args, node.annotations, node.span)

    body = tirx.stmt_functor.ir_transform(kernel.body, None, rewrite, ["tirx.Call"])
    paths = tuple(path for path in ("ub_mem", "ub_ctp") if path in protocols)
    lanes = _lane_count(kernel, analyzer) if required else 1
    return kernel.with_body(body).with_attr("tl.distributed.v3", 1), paths, tuple(operations), lanes
