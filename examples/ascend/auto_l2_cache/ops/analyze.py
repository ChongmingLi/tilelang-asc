"""Static access-pattern analysis of the AutoL2Cache operator experiments.

For every case this stage lowers the kernel with the pass off, on and
on+verbose, and records what the analysis actually saw:

* every GM access site (a ``tl.tileop.ascend_copy`` whose source or destination
  is a global buffer), with its route, direction, region and execution context;
* the pass verdict of each site: class, byte lower bounds, chosen mode and the
  verbose reason, plus whether the value came from the kernel author or from
  the pass;
* GM accesses the pass cannot model (plain BufferLoad/BufferStore on GM and GM
  operands of other calls);
* the lowered DMA operands and the operands printed in the AscendC source.

Nothing here needs an NPU.  The result drives the manual-policy groups of
``bench.py``: ``decisions`` is the per-site mode the pass chose.

    python examples/ascend/auto_l2_cache/ops/analyze.py --out-dir auto_l2_cache_ops_out
    python examples/ascend/auto_l2_cache/ops/analyze.py --only add_rmsnorm_4096x4096
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3]))
sys.path.insert(0, str(HERE.parents[1] / "l2_cache_pass_exp"))

import common as C  # noqa: E402
import registry  # noqa: E402

GM = "global"
# The Ascend pipeline treats both spellings as the same tile copy.
COPY_OPS = (C.COPY_OP, "tl.tileop.copy")
REGION_OPS = ("tl.region", "T.region", "region")
# L2 operand lowering uses when a copy carries no annotation.
PATH_DEFAULT = {"GM->UB": 0, "GM->L1": 0, "UB->GM": 4, "L0C->GM": 0}
REASON_RE = re.compile(
    r"^(?P<text>.*?)\s*\[class=(?P<cls>[^,\]]+),\s*total_bytes>=(?P<total>[^,\]]+),"
    r"\s*kernel_streaming_bytes>=(?P<stream>[^,\]]+),\s*reused_working_set_bytes>=(?P<reuse>[^,\]]+),"
    r"\s*mode=(?P<mode>[^\]]+)\]"
)


# ---------------------------------------------------------------------------
# IR reading
# ---------------------------------------------------------------------------


def _decode_region(arg):
    """Decode one ``T.region(buffer[...], access, extents...)`` copy argument."""
    from tvm import tirx

    if not isinstance(arg, tirx.Call):
        return None
    if C._op_name(arg) not in REGION_OPS:
        return None
    load = arg.args[0] if arg.args else None
    buffer = getattr(load, "buffer", None)
    if buffer is None:
        return None
    return {
        "buffer": buffer,
        "name": str(buffer.name),
        "scope": str(buffer.scope()),
        "dtype": str(buffer.dtype),
        "shape": [str(s) for s in buffer.shape],
        "strides": [str(s) for s in buffer.strides],
        "elem_offset": str(buffer.elem_offset),
        "indices": [str(i) for i in getattr(load, "indices", [])],
        "extents": [str(e) for e in arg.args[2:]],
        "access": int(arg.args[1]) if len(arg.args) > 1 else None,
    }


def _route(src, dst):
    if src["scope"] == GM:
        if dst["scope"].startswith("shared.l1"):
            return "GM->L1"
        if dst["scope"].startswith("shared.l0"):
            return None
        return "GM->UB"
    if dst["scope"] == GM:
        if src["scope"].startswith("shared.l0c"):
            return "L0C->GM"
        if src["scope"].startswith("shared.l1"):
            return None
        return "UB->GM"
    return None


def _parse_reason(reason):
    if not reason:
        return {}
    match = REASON_RE.match(reason)
    if not match:
        return {"text": reason}
    out = {key: match.group(key).strip() for key in ("text", "cls", "mode")}
    for key in ("total", "stream", "reuse"):
        raw = match.group(key).strip()
        try:
            out[key] = int(raw)
        except ValueError:
            out[key] = raw
    return out


class _Sink:
    def __init__(self):
        self.sites = []
        self.unmodeled = []

    def expr(self, node, ctx):
        from tvm import tirx

        if isinstance(node, tirx.Call):
            name = C._op_name(node)
            if name in COPY_OPS:
                src = _decode_region(node.args[0]) if len(node.args) > 0 else None
                dst = _decode_region(node.args[1]) if len(node.args) > 1 else None
                if src is None or dst is None:
                    return
                route = _route(src, dst)
                if route is None:
                    return
                gm = src if src["scope"] == GM else dst
                ctrl = node.annotations[C.USER_KEY] if C.USER_KEY in node.annotations else None
                reason = node.annotations[C.REASON_KEY] if C.REASON_KEY in node.annotations else None
                self.sites.append(
                    {
                        "order": len(self.sites),
                        "buffer": gm["name"],
                        "direction": "load" if src["scope"] == GM else "store",
                        "route": route,
                        "dtype": gm["dtype"],
                        "region": {"indices": gm["indices"], "extents": gm["extents"]},
                        "gm_shape": gm["shape"],
                        "gm_strides": gm["strides"],
                        "ctrl": None if ctrl is None else int(ctrl),
                        "reason": None if reason is None else str(reason),
                        "context": list(ctx),
                    }
                )
                return
            # Any other call: a GM operand is an access the pass cannot model.
            for arg in node.args:
                for buffer in _gm_buffers(arg):
                    self.unmodeled.append({"kind": "call_operand", "op": name, "buffer": buffer, "context": list(ctx)})
            return
        if isinstance(node, tirx.BufferLoad):
            buffer = _gm_buffers(node)
            if buffer:
                self.unmodeled.append({"kind": "buffer_load", "buffer": buffer[0], "context": list(ctx)})

    def store(self, node, ctx):
        buffers = _gm_buffers(node)
        if buffers:
            self.unmodeled.append({"kind": "buffer_store", "buffer": buffers[0], "context": list(ctx)})


def _gm_buffers(node):
    """Names of global buffers a node reads or writes."""
    from tvm import tirx

    found = []

    def visit(inner):
        buffer = getattr(inner, "buffer", None)
        if buffer is not None and str(buffer.scope()) == GM:
            name = str(buffer.name)
            if name not in found:
                found.append(name)

    if isinstance(node, (tirx.BufferLoad, tirx.BufferStore, tirx.BufferRegion)):
        visit(node)
        return found
    if isinstance(node, tirx.Call):
        for arg in node.args:
            visit(arg)
            if isinstance(arg, tirx.Call):
                for inner in arg.args:
                    visit(inner)
    return found


def _walk(node, ctx, sink):
    from tvm import tirx

    if node is None:
        return
    if isinstance(node, tirx.For):
        loop = {
            "kind": "for",
            "var": str(node.loop_var),
            "min": str(node.min),
            "extent": str(node.extent),
            "step": str(node.step) if getattr(node, "step", None) is not None else None,
            "for_kind": str(node.kind),
            "thread_binding": str(node.thread_binding) if getattr(node, "thread_binding", None) is not None else None,
        }
        _walk(node.body, ctx + [loop], sink)
        return
    if isinstance(node, tirx.IfThenElse):
        _walk(node.then_case, ctx + [{"kind": "if", "cond": str(node.condition)}], sink)
        if node.else_case is not None:
            _walk(node.else_case, ctx + [{"kind": "if", "cond": "!(" + str(node.condition) + ")"}], sink)
        return
    if isinstance(node, tirx.While):
        _walk(node.body, ctx + [{"kind": "while", "cond": str(node.condition)}], sink)
        return
    if isinstance(node, tirx.AttrStmt):
        entry = {"kind": "attr", "key": str(node.attr_key), "node": str(node.node)[:60]}
        inner = node.node
        if hasattr(inner, "var") and hasattr(inner, "dom"):
            entry["iter_var"] = {
                "var": str(inner.var),
                "extent": str(inner.dom.extent),
                "iter_type": str(inner.iter_type),
                "thread_tag": str(inner.thread_tag) if getattr(inner, "thread_tag", None) is not None else None,
            }
        _walk(node.body, ctx + [entry], sink)
        return
    if isinstance(node, tirx.SeqStmt):
        for item in node.seq:
            _walk(item, ctx, sink)
        return
    if isinstance(node, tirx.SBlock):
        _walk(node.body, ctx + [{"kind": "block", "name": str(node.name_hint)}], sink)
        return
    if isinstance(node, tirx.SBlockRealize):
        block = node.block
        iters = [
            {
                "var": str(iter_var.var),
                "extent": str(iter_var.dom.extent),
                "iter_type": str(iter_var.iter_type),
            }
            for iter_var in block.iter_vars
        ]
        _walk(block, ctx + [{"kind": "block_realize", "iter_vars": iters}], sink)
        return
        return
    if isinstance(node, tirx.Bind):
        _walk(node.body, ctx, sink)
        return
    if isinstance(node, tirx.Evaluate):
        sink.expr(node.value, ctx)
        return
    if isinstance(node, tirx.BufferStore):
        sink.store(node, ctx)
        return
    if isinstance(node, tirx.DeclBuffer):
        _walk(node.body, ctx, sink)
        return
    # Anything else: look inside without claiming to know the context.
    tirx.stmt_functor.post_order_visit(node, lambda inner: sink.expr(inner, ctx + [{"kind": "opaque", "type": type(inner).__name__}]))


def analyze_module(mod):
    sink = _Sink()
    for _, func in C._functions(mod):
        _walk(func.body, [], sink)
    return sink.sites, sink.unmodeled


# ---------------------------------------------------------------------------
# Log capture (the verbose kernel summary is printed, not annotated)
# ---------------------------------------------------------------------------


class _Capture:
    def __init__(self):
        self.text = ""

    def __enter__(self):
        self._out, self._err = os.dup(1), os.dup(2)
        self._tmp = open(os.devnull, "w")
        self._file = open("/tmp/_auto_l2_capture.log", "w+")
        os.dup2(self._file.fileno(), 1)
        os.dup2(self._file.fileno(), 2)
        return self

    def __exit__(self, *exc):
        os.dup2(self._out, 1)
        os.dup2(self._err, 2)
        os.close(self._out)
        os.close(self._err)
        self._file.flush()
        self._file.seek(0)
        self.text = self._file.read()
        self._file.close()
        self._tmp.close()
        return False


def _kernel_summary(log_text):
    summary = {}
    for line in log_text.splitlines():
        if "[AutoL2Cache] kernel summary:" not in line:
            continue
        for key, value in re.findall(r"(\w+)>=?(-?\d+)", line.split("kernel summary:", 1)[1]):
            summary[key] = int(value)
    return summary


# ---------------------------------------------------------------------------
# One case
# ---------------------------------------------------------------------------


def analyze_case(name: str, out_dir: Path, capacity: int | None = None) -> dict:
    spec = registry.CASES[name]
    record = {
        "case": name,
        "op": spec["op"],
        "kwargs": spec["kwargs"],
        "note": spec["note"],
        "logical_bytes": spec["bytes"],
        "declared_sites": spec["sites"],
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    configs = {
        "off": C.variant_config("off"),
        "on": C.variant_config("on", capacity),
    }
    traces, timings = {}, {}
    for variant, config in configs.items():
        start = time.perf_counter()
        traces[variant] = C.lower_with_trace(registry.build(name), config)
        timings[variant] = round(time.perf_counter() - start, 3)
    start = time.perf_counter()
    with _Capture() as capture:
        verbose = C.lower_with_trace(registry.build(name), C.variant_config("on", capacity, verbose=True))
    timings["on_verbose"] = round(time.perf_counter() - start, 3)
    record["lower_seconds"] = timings

    on_trace = traces["on"]
    off_snapshot, point = C.same_point_module(traces["off"], on_trace)
    record["ir_compared_after"] = point
    off_sites, _ = analyze_module(off_snapshot)
    on_sites, on_unmodeled = analyze_module(on_trace["snapshots"].get(C.PASS_NAME))
    loud_sites, _ = analyze_module(verbose["snapshots"].get(C.PASS_NAME))
    record["unmodeled_gm_access"] = on_unmodeled

    if len(off_sites) != len(on_sites) or len(on_sites) != len(loud_sites):
        record["error"] = f"site count mismatch: off={len(off_sites)} on={len(on_sites)} verbose={len(loud_sites)}"
        return record

    declared = spec["sites"]
    sites = []
    for index, (off_site, on_site, loud_site) in enumerate(zip(off_sites, on_sites, loud_sites)):
        parsed = _parse_reason(loud_site["reason"])
        context = on_site["context"]
        loops = [item for item in context if item["kind"] == "for"]
        realizes = [item for item in context if item["kind"] == "block_realize"]
        root_iters = realizes[0]["iter_vars"] if realizes else []
        domains = [item["iter_var"] for item in context if item["kind"] == "attr" and "iter_var" in item]
        domains += [
            {
                "var": item["var"],
                "extent": item["extent"],
                "iter_type": item["for_kind"],
                "thread_tag": str(item["thread_binding"]),
            }
            for item in loops
            if item.get("thread_binding")
        ]
        block_loops = [item for item in domains if item["thread_tag"] and "block" in str(item["thread_tag"])]
        simt_loops = [item for item in domains if item["thread_tag"] and "thread" in str(item["thread_tag"])]
        block_vars = [item["var"] for item in block_loops] or [item["var"] for item in root_iters]
        block_domain = [
            {"var": item["var"], "extent": item["extent"], "binding": str(item["thread_tag"])} for item in block_loops
        ] or root_iters
        thread_domain = [
            {"var": item["var"], "extent": item["extent"], "binding": str(item["thread_tag"])} for item in simt_loops
        ]
        user = off_site["ctrl"]
        auto = None if user is not None else on_site["ctrl"]
        site_name = declared[index] if index < len(declared) else f"site{index}"
        sites.append(
            {
                "order": index,
                "site": site_name,
                "buffer": on_site["buffer"],
                "direction": on_site["direction"],
                "route": on_site["route"],
                "dtype": on_site["dtype"],
                "region": on_site["region"],
                "gm_shape": on_site["gm_shape"],
                "gm_strides": on_site["gm_strides"],
                "path_default": PATH_DEFAULT[on_site["route"]],
                "loops": loops,
                "block_vars": block_vars,
                "block_domain": block_domain,
                "thread_domain": thread_domain,
                "in_while": any(item["kind"] == "while" for item in context),
                "conditional": any(item["kind"] == "if" for item in context),
                "user_hint": user,
                "auto_value": auto,
                "final_value": on_site["ctrl"],
                "modified_by_pass": auto is not None,
                "class": parsed.get("cls"),
                "total_bytes_lower_bound": parsed.get("total"),
                "kernel_streaming_bytes": parsed.get("stream"),
                "reused_working_set_bytes": parsed.get("reuse"),
                "chosen_mode": parsed.get("mode"),
                "reason": loud_site["reason"],
                "reason_text": parsed.get("text"),
            }
        )
    record["site_count"] = len(sites)
    record["sites"] = sites
    record["modified_sites"] = [site["site"] for site in sites if site["modified_by_pass"]]
    record["auto_site_count"] = len(record["modified_sites"])
    record["kernel_summary"] = _kernel_summary(capture.text)
    record["decisions"] = {site["site"]: site["final_value"] for site in sites}
    record["path_defaults"] = {site["site"]: site["path_default"] for site in sites}

    variants = {}
    for variant, trace in traces.items():
        artifact = trace["artifact"]
        lowered = C.operands_by_op(C.dma_operands(artifact.device_mod))
        source = artifact.kernel_source
        variants[variant] = {
            "lowered_operands": lowered,
            "source_operands": C.source_by_op(source),
            "pass_ran": C.PASS_NAME in trace["order"],
        }
        case_dir = out_dir / "ir" / name
        C.write_text(case_dir / f"lowered_{variant}.ir", str(artifact.device_mod))
        C.write_text(case_dir / f"source_{variant}.asc", source)
    C.write_text(out_dir / "ir" / name / "after_pass_on.ir", str(on_trace["snapshots"].get(C.PASS_NAME)))
    record["variants"] = variants
    record["source_changed"] = {
        variant: variants[variant]["source_operands"] != variants["off"]["source_operands"] for variant in variants
    }
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("auto_l2_cache_ops_out"))
    parser.add_argument("--only", default="*", help="comma separated case names, or *")
    parser.add_argument("--capacity", type=int, default=None, help="override tl.l2_cache_size_bytes")
    args = parser.parse_args()

    C.use_repo_tilelang()
    names = [name for name in registry.all_names() if "*" in args.only or name in {n.strip() for n in args.only.split(",")}]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for name in names:
        print(f"== analyze {name}", flush=True)
        try:
            record = analyze_case(name, args.out_dir, args.capacity)
        except Exception as err:  # noqa: BLE001
            record = {"case": name, "error": C.describe_exception(err, 2000)}
        records.append(record)
        path = args.out_dir / "analysis" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        if "error" in record:
            print(f"   ERROR {record['error']}", flush=True)
        else:
            print(
                f"   sites={record['site_count']} auto={record['auto_site_count']} "
                f"decisions={record['decisions']} summary={record['kernel_summary']}",
                flush=True,
            )
    (args.out_dir / "analysis.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

