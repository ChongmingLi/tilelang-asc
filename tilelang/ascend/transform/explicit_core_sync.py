"""Per-core Sync-Only isolation for explicit T.Cube() / T.Vector() blocks."""

from __future__ import annotations

from tvm import tirx

from .cross_core_ring import _match_subcore_condition

_EXPLICIT_SHELL_NAME = "tilelang_root_explicit_shell"
_EXPLICIT_CORE_MASK = "tl.explicit_core_mask"

_CORE_VECTOR0 = 1
_CORE_CUBE = 2
_CORE_VECTOR_ALL = 5

_PROPAGATED_MAP_KEYS = (
    "layout_map",
    "tl.l0_sf_bindings",
    "tl.manual_multi_buffer",
    "tl.manual_multi_buffer_views",
    "tl.buffer_versions_map",
    "tl.buffer_version_modes",
)
_PROPAGATED_SCALAR_KEYS = (
    "tl.unlimit_memory_scopes",
)


def has_explicit_core_blocks(func: tirx.PrimFunc) -> bool:
    """Return True if func contains explicit SBlock('CUBE') or SBlock('VECTOR')."""
    found = False

    def visit(node):
        nonlocal found
        if isinstance(node, tirx.SBlock) and node.name_hint in {"CUBE", "VECTOR"}:
            found = True
            return False
        return not found

    tirx.stmt_functor.pre_order_visit(func.body, visit)
    return found


def _merge_annotations(outer_ann, inner_ann, extra: dict) -> dict:
    merged: dict = {}
    for key in _PROPAGATED_MAP_KEYS:
        combined: dict = {}
        for src in (outer_ann, inner_ann):
            if src and key in src:
                val = src[key]
                for k, v in val.items():
                    combined[k] = v
        if combined:
            merged[key] = combined
    for key in _PROPAGATED_SCALAR_KEYS:
        if inner_ann and key in inner_ann:
            merged[key] = inner_ann[key]
        elif outer_ann and key in outer_ann:
            merged[key] = outer_ann[key]
    merged.update(extra)
    return merged


def _make_inner_root(body: tirx.Stmt, alloc_buffers, annotations: dict) -> tirx.SBlock:
    return tirx.SBlock(
        [],
        [],
        [],
        "tilelang_root",
        body,
        None,
        list(alloc_buffers),
        [],
        annotations,
    )


def _split_explicit_core_roots_func(func: tirx.PrimFunc) -> tirx.PrimFunc:
    if not has_explicit_core_blocks(func):
        return func

    def wrap_vector_body(stmt, outer_ann, vec_ann, vec_allocs, cthread_vars, vector_count: int):
        if (
            isinstance(stmt, tirx.AttrStmt)
            and stmt.attr_key == "thread_extent"
            and isinstance(stmt.node, tirx.IterVar)
            and stmt.node.thread_tag == "cthread"
        ):
            inner_stmt, remaining_allocs = wrap_vector_body(
                stmt.body,
                outer_ann,
                vec_ann,
                vec_allocs,
                (*cthread_vars, stmt.node.var),
                vector_count,
            )
            return tirx.AttrStmt(stmt.node, stmt.attr_key, stmt.value, inner_stmt), remaining_allocs

        target = stmt
        if isinstance(stmt, tirx.SeqStmt) and len(stmt.seq) == 1:
            target = stmt.seq[0]

        if vector_count == 2 and isinstance(target, tirx.IfThenElse):
            split = _match_subcore_condition(target.condition, cthread_vars)
            if split is not None:
                # Each subcore branch gets an isolated pure-Vector tilelang_root
                # so AIV0 and AIV1 never interfere on UB or atomic-synced GM.
                branch_ann = _merge_annotations(
                    outer_ann,
                    vec_ann,
                    {
                        _EXPLICIT_CORE_MASK: tirx.IntImm("int32", _CORE_VECTOR0),
                        "vector_count": tirx.IntImm("int32", 1),
                    },
                )
                new_then = _make_inner_root(target.then_case, [], branch_ann)
                new_else = _make_inner_root(target.else_case, [], branch_ann) if target.else_case is not None else None
                return tirx.IfThenElse(target.condition, new_then, new_else), vec_allocs

        mask = _CORE_VECTOR0 if vector_count == 1 else _CORE_VECTOR_ALL
        ann = _merge_annotations(
            outer_ann,
            vec_ann,
            {
                _EXPLICIT_CORE_MASK: tirx.IntImm("int32", mask),
                "vector_count": tirx.IntImm("int32", vector_count),
            },
        )
        return _make_inner_root(stmt, vec_allocs, ann), []

    def rewrite_inside_root(stmt, outer_ann, cthread_vars):
        if stmt is None:
            return None
        if isinstance(stmt, tirx.SeqStmt):
            return tirx.SeqStmt([rewrite_inside_root(c, outer_ann, cthread_vars) for c in stmt.seq])
        if isinstance(stmt, tirx.SBlock):
            if stmt.name_hint == "CUBE":
                ann = _merge_annotations(
                    outer_ann,
                    stmt.annotations,
                    {_EXPLICIT_CORE_MASK: tirx.IntImm("int32", _CORE_CUBE)},
                )
                inner = _make_inner_root(stmt.body, stmt.alloc_buffers, ann)
                return tirx.SBlock(
                    stmt.iter_vars,
                    stmt.reads,
                    stmt.writes,
                    stmt.name_hint,
                    inner,
                    stmt.init,
                    [],
                    stmt.match_buffers,
                    stmt.annotations,
                )
            if stmt.name_hint == "VECTOR":
                vc = int(stmt.annotations["vector_count"].value) if stmt.annotations and "vector_count" in stmt.annotations else 2
                new_body, kept_allocs = wrap_vector_body(stmt.body, outer_ann, stmt.annotations, stmt.alloc_buffers, cthread_vars, vc)
                return tirx.SBlock(
                    stmt.iter_vars,
                    stmt.reads,
                    stmt.writes,
                    stmt.name_hint,
                    new_body,
                    stmt.init,
                    kept_allocs,
                    stmt.match_buffers,
                    stmt.annotations,
                )
            return stmt
        if isinstance(stmt, tirx.SBlockRealize):
            new_block = rewrite_inside_root(stmt.block, outer_ann, cthread_vars)
            return tirx.SBlockRealize(stmt.iter_values, stmt.predicate, new_block)
        if isinstance(stmt, tirx.AttrStmt):
            next_vars = cthread_vars
            if stmt.attr_key == "thread_extent" and isinstance(stmt.node, tirx.IterVar) and stmt.node.thread_tag == "cthread":
                next_vars = (*cthread_vars, stmt.node.var)
            return tirx.AttrStmt(stmt.node, stmt.attr_key, stmt.value, rewrite_inside_root(stmt.body, outer_ann, next_vars))
        if isinstance(stmt, tirx.IfThenElse):
            return tirx.IfThenElse(
                stmt.condition,
                rewrite_inside_root(stmt.then_case, outer_ann, cthread_vars),
                rewrite_inside_root(stmt.else_case, outer_ann, cthread_vars) if stmt.else_case is not None else None,
            )
        if isinstance(stmt, tirx.For):
            return tirx.For(
                stmt.loop_var,
                stmt.min,
                stmt.extent,
                stmt.kind,
                rewrite_inside_root(stmt.body, outer_ann, cthread_vars),
                stmt.thread_binding,
                stmt.annotations,
                stmt.step,
            )
        return stmt

    def walk_outer(stmt, cthread_vars):
        if stmt is None:
            return None
        if isinstance(stmt, tirx.SBlock):
            if stmt.name_hint == "tilelang_root":
                if not _contains_core_block(stmt.body):
                    return stmt
                new_body = rewrite_inside_root(stmt.body, stmt.annotations, cthread_vars)
                return tirx.SBlock(
                    stmt.iter_vars,
                    stmt.reads,
                    stmt.writes,
                    _EXPLICIT_SHELL_NAME,
                    new_body,
                    stmt.init,
                    stmt.alloc_buffers,
                    stmt.match_buffers,
                    stmt.annotations,
                )
            return tirx.SBlock(
                stmt.iter_vars,
                stmt.reads,
                stmt.writes,
                stmt.name_hint,
                walk_outer(stmt.body, cthread_vars),
                stmt.init,
                stmt.alloc_buffers,
                stmt.match_buffers,
                stmt.annotations,
            )
        if isinstance(stmt, tirx.SBlockRealize):
            return tirx.SBlockRealize(stmt.iter_values, stmt.predicate, walk_outer(stmt.block, cthread_vars))
        if isinstance(stmt, tirx.AttrStmt):
            next_vars = cthread_vars
            if stmt.attr_key == "thread_extent" and isinstance(stmt.node, tirx.IterVar) and stmt.node.thread_tag == "cthread":
                next_vars = (*cthread_vars, stmt.node.var)
            return tirx.AttrStmt(stmt.node, stmt.attr_key, stmt.value, walk_outer(stmt.body, next_vars))
        if isinstance(stmt, tirx.SeqStmt):
            return tirx.SeqStmt([walk_outer(c, cthread_vars) for c in stmt.seq])
        if isinstance(stmt, tirx.IfThenElse):
            return tirx.IfThenElse(
                stmt.condition,
                walk_outer(stmt.then_case, cthread_vars),
                walk_outer(stmt.else_case, cthread_vars) if stmt.else_case is not None else None,
            )
        if isinstance(stmt, tirx.For):
            return tirx.For(
                stmt.loop_var,
                stmt.min,
                stmt.extent,
                stmt.kind,
                walk_outer(stmt.body, cthread_vars),
                stmt.thread_binding,
                stmt.annotations,
                stmt.step,
            )
        return stmt

    return func.with_body(walk_outer(func.body, ()))


def _contains_core_block(stmt) -> bool:
    found = False

    def visit(node):
        nonlocal found
        if isinstance(node, tirx.SBlock) and node.name_hint in {"CUBE", "VECTOR"}:
            found = True
            return False
        return not found

    tirx.stmt_functor.pre_order_visit(stmt, visit)
    return found


def _restore_explicit_core_roots_func(func: tirx.PrimFunc) -> tirx.PrimFunc:
    has_shell = False

    def check(node):
        nonlocal has_shell
        if isinstance(node, tirx.SBlock) and node.name_hint == _EXPLICIT_SHELL_NAME:
            has_shell = True
            return False
        return not has_shell

    tirx.stmt_functor.pre_order_visit(func.body, check)
    if not has_shell:
        return func

    def unwrap_inner_roots(stmt, collected_allocs: list):
        if stmt is None:
            return None
        if isinstance(stmt, tirx.SBlock) and stmt.name_hint == "tilelang_root":
            for buf in stmt.alloc_buffers:
                if not any(b.same_as(buf) for b in collected_allocs):
                    collected_allocs.append(buf)
            return stmt.body
        if isinstance(stmt, tirx.SeqStmt):
            return tirx.SeqStmt([unwrap_inner_roots(c, collected_allocs) for c in stmt.seq])
        if isinstance(stmt, tirx.AttrStmt):
            return tirx.AttrStmt(stmt.node, stmt.attr_key, stmt.value, unwrap_inner_roots(stmt.body, collected_allocs))
        if isinstance(stmt, tirx.IfThenElse):
            return tirx.IfThenElse(
                stmt.condition,
                unwrap_inner_roots(stmt.then_case, collected_allocs),
                unwrap_inner_roots(stmt.else_case, collected_allocs) if stmt.else_case is not None else None,
            )
        if isinstance(stmt, tirx.For):
            return tirx.For(
                stmt.loop_var,
                stmt.min,
                stmt.extent,
                stmt.kind,
                unwrap_inner_roots(stmt.body, collected_allocs),
                stmt.thread_binding,
                stmt.annotations,
                stmt.step,
            )
        if isinstance(stmt, tirx.SBlockRealize):
            return tirx.SBlockRealize(stmt.iter_values, stmt.predicate, unwrap_inner_roots(stmt.block, collected_allocs))
        return stmt

    def restore(stmt):
        if stmt is None:
            return None
        if isinstance(stmt, tirx.SBlock):
            if stmt.name_hint == _EXPLICIT_SHELL_NAME:
                return tirx.SBlock(
                    stmt.iter_vars,
                    stmt.reads,
                    stmt.writes,
                    "tilelang_root",
                    restore(stmt.body),
                    stmt.init,
                    stmt.alloc_buffers,
                    stmt.match_buffers,
                    stmt.annotations,
                )
            if stmt.name_hint in {"CUBE", "VECTOR"}:
                allocs = list(stmt.alloc_buffers)
                new_body = unwrap_inner_roots(stmt.body, allocs)
                return tirx.SBlock(
                    stmt.iter_vars,
                    stmt.reads,
                    stmt.writes,
                    stmt.name_hint,
                    new_body,
                    stmt.init,
                    allocs,
                    stmt.match_buffers,
                    stmt.annotations,
                )
            return tirx.SBlock(
                stmt.iter_vars,
                stmt.reads,
                stmt.writes,
                stmt.name_hint,
                restore(stmt.body),
                stmt.init,
                stmt.alloc_buffers,
                stmt.match_buffers,
                stmt.annotations,
            )
        if isinstance(stmt, tirx.SBlockRealize):
            return tirx.SBlockRealize(stmt.iter_values, stmt.predicate, restore(stmt.block))
        if isinstance(stmt, tirx.SeqStmt):
            return tirx.SeqStmt([restore(c) for c in stmt.seq])
        if isinstance(stmt, tirx.AttrStmt):
            return tirx.AttrStmt(stmt.node, stmt.attr_key, stmt.value, restore(stmt.body))
        if isinstance(stmt, tirx.IfThenElse):
            return tirx.IfThenElse(
                stmt.condition,
                restore(stmt.then_case),
                restore(stmt.else_case) if stmt.else_case is not None else None,
            )
        if isinstance(stmt, tirx.For):
            return tirx.For(
                stmt.loop_var,
                stmt.min,
                stmt.extent,
                stmt.kind,
                restore(stmt.body),
                stmt.thread_binding,
                stmt.annotations,
                stmt.step,
            )
        return stmt

    return func.with_body(restore(func.body))


@tirx.transform.prim_func_pass(opt_level=0, name="tl.SplitExplicitCoreRoots")
def split_explicit_core_roots(func, _mod, _ctx):
    return _split_explicit_core_roots_func(func)


@tirx.transform.prim_func_pass(opt_level=0, name="tl.RestoreExplicitCoreRoots")
def restore_explicit_core_roots(func, _mod, _ctx):
    return _restore_explicit_core_roots_func(func)
