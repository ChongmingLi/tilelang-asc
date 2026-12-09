"""Shared helpers for the AutoL2Cache full-chain experiment.

Only the standard library is imported at module level; tilelang is imported
inside the functions that need it. The text helpers (operand extraction, site
comparison) and the summarizer can therefore be checked on a machine that has
no tilelang build.

Terms
-----
site      one semantic ``tl.tileop.ascend_copy`` call, i.e. one ``T.copy``
user      the ``l2_cache_ctrl`` value written by the kernel author
auto      the ``l2_cache_ctrl`` value the pass wrote. The pass stores it in the
          same annotation as a user hint, so a site has an auto value when the
          pass-off IR carries none at that site and the pass-on IR does.
variant   off  : ``tl.enable_auto_l2_cache`` unset
          on   : ``tl.enable_auto_l2_cache=True``
          exp  : on, plus ``tl.auto_l2_cache_experimental=True``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2]

# PassContext keys, spelled as in tilelang/transform/pass_config.py.
ENABLE = "tl.enable_auto_l2_cache"
VERBOSE = "tl.auto_l2_cache_verbose"
EXPERIMENTAL = "tl.auto_l2_cache_experimental"
L2_SIZE = "tl.l2_cache_size_bytes"

# Call annotations written by the pass (l2_cache_access_analysis.h,
# auto_l2_cache_pass.cc).
USER_KEY = "l2_cache_ctrl"
REASON_KEY = "l2_cache_policy_reason"
L2_KEYS = (USER_KEY, REASON_KEY)

ARCH = "dav-3510"
OTHER_ARCH = "dav-c220"
PASS_NAME = "tl.AutoL2Cache"
COPY_OP = "tl.tileop.ascend_copy"
VARIANTS = ("off", "on", "exp")

MIB = 1 << 20
DEFAULT_L2_BYTES = 128 * MIB
# Small enough that classification cases can construct whole-kernel cache
# pressure cheaply; an isolated stream bypasses at the configured capacity.
SMALL_L2_BYTES = 4096

# L2 operand of each DMA builtin that reaches GM: operand kind, argument
# position (argument lists in src/ascend/op/builtin.h) and the value lowering
# uses when the copy carries no l2_cache_ctrl (L2HwProfile::PathDefault).
DMA_OPERAND = {
    "tl.ascend_copy_gm_to_ubuf": ("load", 8, 0),
    "tl.ascend_copy_ubuf_to_gm": ("store", 5, 4),
    "tl.ascend_copy_gm_to_cbuf": ("load", 4, 0),
    "tl.ascend_copy_matrix_cc_to_gm": ("store", 7, 0),
}
# How codegen prints that operand in the AscendC source (codegen_ascend.cc).
SOURCE_CAST = re.compile(r"static_cast<asc_(load|store)_l2_cache_mode>\(\s*(\d+)\s*\)")

STATUS_OK = "OK"
STATUS_WARN = "WARN"
STATUS_FAIL = "FAIL"
STATUS_ERROR = "ERROR"
STATUS_SKIP = "SKIP"
STATUSES = (STATUS_OK, STATUS_WARN, STATUS_FAIL, STATUS_ERROR, STATUS_SKIP)


def use_repo_tilelang() -> None:
    """Put the repository first on sys.path so its tilelang is the one imported."""
    root = str(REPO_ROOT)
    if sys.path[0] != root:
        sys.path.insert(0, root)


def tilelang():
    """Import tilelang after putting the repository first on sys.path."""
    import tilelang

    return tilelang


def variant_config(variant: str, l2_bytes: int | None = None, verbose: bool = False, enable: bool | None = None) -> dict:
    """PassContext config of one variant.

    ``enable`` overrides the switch of the variant, which is how the
    "flag set to False" run is produced.
    """
    config = {}
    enabled = variant != "off" if enable is None else enable
    if enabled:
        config[ENABLE] = True
    if variant == "exp":
        config[EXPERIMENTAL] = True
    if l2_bytes is not None:
        config[L2_SIZE] = int(l2_bytes)
    if verbose:
        config[VERBOSE] = True
    return config


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


def _jsonable(value):
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


class Recorder:
    """Collects named checks of one stage and writes them to JSON."""

    def __init__(self, stage: str, title: str = "") -> None:
        self.stage = stage
        self.title = title
        self.rows = []
        self.extra = {}

    def add(self, check: str, status: str, expected=None, actual=None, note: str = "") -> bool:
        row = {
            "stage": self.stage,
            "check": check,
            "status": status,
            "expected": _jsonable(expected),
            "actual": _jsonable(actual),
            "note": note,
        }
        self.rows.append(row)
        suffix = f"  ({note})" if note else ""
        print(f"[{self.stage}] {status:<5} {check}{suffix}", flush=True)
        return status in (STATUS_OK, STATUS_WARN)

    def check(self, check: str, ok: bool, expected=None, actual=None, note: str = "") -> bool:
        return self.add(check, STATUS_OK if ok else STATUS_FAIL, expected, actual, note)

    def skip(self, check: str, note: str = "") -> bool:
        return self.add(check, STATUS_SKIP, note=note)

    def warn(self, check: str, expected=None, actual=None, note: str = "") -> bool:
        return self.add(check, STATUS_WARN, expected, actual, note)

    def error(self, check: str, note: str) -> bool:
        return self.add(check, STATUS_ERROR, note=note)

    def counts(self) -> dict:
        found = Counter(row["status"] for row in self.rows)
        return {status: found.get(status, 0) for status in STATUSES}

    def failed(self) -> bool:
        counts = self.counts()
        return counts[STATUS_FAIL] > 0 or counts[STATUS_ERROR] > 0

    def crashed(self) -> bool:
        return self.counts()[STATUS_ERROR] > 0 and self.counts()[STATUS_FAIL] == 0

    def save(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "stage": self.stage,
            "title": self.title,
            "tilelang_file": _tilelang_file(),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "counts": self.counts(),
            "rows": self.rows,
            "extra": json.loads(json.dumps(self.extra, default=str)),
        }
        path = out_dir / f"{self.stage.lower()}.json"
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path


def _tilelang_file() -> str | None:
    try:
        import tilelang

        return str(getattr(tilelang, "__file__", None))
    except Exception:  # noqa: BLE001 - the caller reports the import failure
        return None


def crash_report(stage: str, title: str, err: BaseException) -> int:
    """Record an exception that escaped a stage, so it still reaches the summary."""
    recorder = Recorder(stage, title)
    recorder.error(f"{stage} could not run", describe_exception(err, 2000))
    out_dir = Path("l2_cache_pass_exp_out")
    if "--out-dir" in sys.argv:
        out_dir = Path(sys.argv[sys.argv.index("--out-dir") + 1])
    try:
        recorder.save(out_dir)
    except OSError:
        print(traceback.format_exc(), file=sys.stderr)
    return 2


def stage_exit_code(recorder: Recorder) -> int:
    """0 nothing failed, 1 a check failed, 2 the stage could not run."""
    if recorder.crashed():
        return 2
    return 1 if recorder.failed() else 0


def parse_stage_args(stage: str, doc: str, default_only: str | None = "*", add_arguments=None):
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("l2_cache_pass_exp_out"), help="directory for JSON and artifacts")
    parser.add_argument("--only", default=default_only, help="comma-separated case names, or *")
    if add_arguments is not None:
        add_arguments(parser)
    args = parser.parse_args()
    only = {name.strip() for name in args.only.split(",") if name.strip()}
    return args, only


def select(names, only):
    return [name for name in names if "*" in only or name in only]


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def env_info() -> dict:
    """Facts about the interpreter, the source tree and the NPU toolchain."""
    info = {"python": sys.version.split()[0], "repo_root": str(REPO_ROOT), "env": {}}
    for key in ("ASCEND_NPU_ARCH", "TILELANG_EXECUTION_BACKEND", "TILELANG_DEFAULT_TARGET", "L2EXP_FULL_REGRESSION"):
        info["env"][key] = os.environ.get(key)
    try:
        import tilelang

        info["tilelang_version"] = getattr(tilelang, "__version__", None)
        info["tilelang_file"] = str(getattr(tilelang, "__file__", None))
    except Exception as err:  # noqa: BLE001 - reported by the caller
        info["tilelang_import_error"] = f"{type(err).__name__}: {err}"
        return info
    try:
        import torch

        info["torch"] = torch.__version__
        info["npu_available"] = bool(getattr(torch, "npu", None) and torch.npu.is_available())
        if info["npu_available"]:
            info["npu_name"] = str(torch.npu.get_device_name(0))
    except Exception as err:  # noqa: BLE001
        info["torch_error"] = f"{type(err).__name__}: {err}"
    try:
        from tilelang.contrib import bisheng

        info["bisheng"] = bisheng.find_bisheng_path()
        info["bisheng_version"] = bisheng.get_bisheng_version()
    except Exception as err:  # noqa: BLE001
        info["bisheng_error"] = f"{type(err).__name__}: {err}"
    return info


def compiler_errors(err: BaseException, limit: int = 4) -> str:
    """The first ``error:`` lines of a failed device compilation.

    The compiler wraps its output in a long RuntimeError that ends with the
    whole source; the lines that name the problem are what a reader needs.
    """
    lines = [line.strip() for line in str(err).splitlines() if "error:" in line]
    if not lines:
        return describe_exception(err, 400)
    return "; ".join(line[:200] for line in lines[:limit])


def npu_available() -> bool:
    try:
        import torch
        import torch_npu  # noqa: F401

        return bool(torch.npu.is_available())
    except Exception:  # noqa: BLE001
        return False


def describe_exception(err: BaseException, limit: int = 400) -> str:
    text = "".join(traceback.format_exception_only(type(err), err)).strip()
    tail = traceback.extract_tb(err.__traceback__)[-1] if err.__traceback__ else None
    if tail is not None:
        text = f"{tail.filename}:{tail.lineno} ({tail.name}): {text}"
    return text if len(text) <= limit else text[: limit - 3] + "..."


# ---------------------------------------------------------------------------
# Lowering
# ---------------------------------------------------------------------------


def lower_with_trace(func, config: dict, target="ascend") -> dict:
    """Lower ``func`` under ``config`` and record the IR after every pass.

    Returns ``artifact`` (the CompiledArtifact), ``order`` (pass names in run
    order) and ``snapshots`` (IR after the first run of each named pass).
    """
    import tilelang
    import tvm

    order, snapshots = [], {}

    @tvm.ir.instrument.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            name = getattr(info, "name", None)
            if not name:
                return
            order.append(str(name))
            snapshots.setdefault(str(name), mod)

    # tilelang.lower does not enter a target context by itself, which the
    # layout inference of some regions requires; tilelang.compile does.
    with tvm.transform.PassContext(config=dict(config), instruments=[Capture()]):
        with tvm.target.Target(target):
            artifact = tilelang.lower(func, target=target)
    return {"artifact": artifact, "order": order, "snapshots": snapshots}


def same_point_module(off_trace: dict, on_trace: dict):
    """Pass-off IR at the point where the pass-on run is about to run the pass.

    The pass is absent from the pass-off pipeline, so the pass-off snapshot is
    taken after the pass that precedes it in the pass-on run. The pass only
    annotates, so the pass-on IR after it is compared with that snapshot. The
    pass that follows it is not suitable: it rewrites control flow.
    """
    order = on_trace["order"]
    if PASS_NAME not in order:
        return None, None
    index = order.index(PASS_NAME)
    if index == 0:
        return None, None
    before_name = order[index - 1]
    return off_trace["snapshots"].get(before_name), before_name


# ---------------------------------------------------------------------------
# Reading IR and source text
# ---------------------------------------------------------------------------


def _functions(mod):
    from tvm import tirx

    if mod is None:
        raise ValueError("no IR module: the requested pass did not run, so there is no snapshot to read")
    if isinstance(mod, tirx.PrimFunc):
        return [("main", mod)]
    items = sorted((str(name), func) for name, func in mod.functions.items())
    return [(name, func) for name, func in items if isinstance(func, tirx.PrimFunc)]


def _op_name(node):
    try:
        return str(node.op.name)
    except AttributeError:
        return None


def _int_or_text(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return str(value)


def semantic_sites(mod) -> list[dict]:
    """Every semantic copy, in statement order, with its L2 annotations.

    ``ctrl`` is the l2_cache_ctrl value or None; ``reason`` is the
    l2_cache_policy_reason annotation, which only a verbose run writes.
    """
    from tvm import tirx

    found = []
    for _, func in _functions(mod):
        tirx.stmt_functor.post_order_visit(
            func.body,
            lambda node: found.append(node) if isinstance(node, tirx.Call) and _op_name(node) == COPY_OP else None,
        )
    sites = []
    for call in found:
        ctrl = call.annotations[USER_KEY] if USER_KEY in call.annotations else None
        reason = call.annotations[REASON_KEY] if REASON_KEY in call.annotations else None
        sites.append({"ctrl": None if ctrl is None else _int_or_text(ctrl), "reason": None if reason is None else str(reason)})
    return sites


def diff_sites(off: list[dict], on: list[dict]):
    """Per-site user and auto values of a pass-off / pass-on pair.

    ``value`` is the l2_cache_ctrl the pass-on IR carries. Returns None when
    the two IRs do not have the same number of copies.
    """
    if len(off) != len(on):
        return None
    result = []
    for off_site, on_site in zip(off, on):
        user = off_site["ctrl"]
        result.append(
            {
                "user": user,
                "auto": None if user is not None else on_site["ctrl"],
                "value": on_site["ctrl"],
                "reason": on_site["reason"],
            }
        )
    return result


def compare_sites(actual, expected: list[dict]) -> list[str]:
    """Differences between a diff_sites() result and the expected site list."""
    if actual is None:
        return ["the pass-off and pass-on IRs do not have the same number of copies"]
    if len(actual) != len(expected):
        return [f"{len(actual)} copies, expected {len(expected)}"]
    problems = []
    for index, (got, want) in enumerate(zip(actual, expected)):
        value = want["user"] if want["user"] is not None else want["auto"]
        if got["user"] != want["user"] or got["auto"] != want["auto"] or got["value"] != value:
            problems.append(
                f"site {index}: user={got['user']} auto={got['auto']} value={got['value']}, "
                f"expected user={want['user']} auto={want['auto']}"
            )
    return problems


def S(user=None, auto=None) -> dict:  # noqa: N802 - short expectation helper
    """Expected user / auto value of one site."""
    return {"user": user, "auto": auto}


def dma_operands(mod) -> list[dict]:
    """L2 operand of every lowered DMA builtin, in statement order."""
    from tvm import tirx

    operands = []
    for _, func in _functions(mod):
        def visit(node):
            if isinstance(node, tirx.Call):
                spec = DMA_OPERAND.get(_op_name(node) or "")
                if spec is not None:
                    kind, index, _ = spec
                    operands.append({"op": _op_name(node), "kind": kind, "mode": _int_or_text(node.args[index])})

        tirx.stmt_functor.post_order_visit(func.body, visit)
    return operands


def operands_by_op(operands: list[dict]) -> dict:
    """Distinct L2 operand values per builtin, sorted."""
    by_op = {}
    for item in operands:
        by_op.setdefault(item["op"], set()).add(item["mode"])
    return {op: sorted(modes) for op, modes in by_op.items()}


def compare_by_op(actual_by_op: dict, expected_by_op: dict) -> list[str]:
    problems = []
    for op, modes in expected_by_op.items():
        if actual_by_op.get(op) != sorted(modes):
            problems.append(f"{op}: {actual_by_op.get(op, 'absent')}, expected {sorted(modes)}")
    for op in actual_by_op:
        if op not in expected_by_op:
            problems.append(f"unexpected {op} with {actual_by_op[op]}")
    return problems


def source_modes(source: str) -> dict:
    """L2 operand values printed in an AscendC source, per operand kind."""
    modes = {"load": [], "store": []}
    for kind, mode in SOURCE_CAST.findall(source):
        modes[kind].append(int(mode))
    return modes


def source_by_op(source: str) -> dict:
    """Source-text operands reshaped like operands_by_op(), by operand kind."""
    modes = source_modes(source)
    by_kind = {"load": [], "store": []}
    for op, (kind, _, _) in DMA_OPERAND.items():
        by_kind[kind].append(op)
    result = {}
    for kind, ops in by_kind.items():
        values = sorted(set(modes[kind]))
        for op in ops:
            result[op] = values
    return result


def tir_operands_reach_source(tir_by_op: dict, source: str) -> list[str]:
    """Builtins whose lowered-TIR operand values are not all printed in the source."""
    source_counts = Counter(SOURCE_CAST.findall(source))
    problems = []
    for op, modes in tir_by_op.items():
        kind = DMA_OPERAND[op][0]
        for mode in modes:
            if source_counts[(kind, str(mode))] == 0:
                problems.append(f"{op} operand {mode} has no static_cast<asc_{kind}_l2_cache_mode> in the source")
    return problems


def strip_l2_annotations(mod):
    """Copy of ``mod`` without the two L2 annotations on semantic copies."""
    import tvm
    from tvm import tirx
    from tvm.tirx.stmt_functor import ir_transform

    def strip(node):
        if isinstance(node, tirx.Call) and _op_name(node) == COPY_OP and any(key in node.annotations for key in L2_KEYS):
            kept = {str(key): node.annotations[key] for key in node.annotations.keys() if str(key) not in L2_KEYS}
            return tirx.Call(node.dtype, node.op, node.args, annotations=kept or None)
        return None

    if isinstance(mod, tirx.PrimFunc):
        return mod.with_body(ir_transform(mod.body, None, strip))
    functions = {}
    for name, func in mod.functions.items():
        functions[name] = func.with_body(ir_transform(func.body, None, strip)) if isinstance(func, tirx.PrimFunc) else func
    return tvm.IRModule(functions)


def modules_equal(a, b) -> bool:
    """Structural equality; falls back to the printed IR when the deep comparison cannot be used."""
    import tvm

    try:
        tvm.ir.assert_structural_equal(a, b)
        return True
    except Exception:  # noqa: BLE001 - fall through to the printed form
        pass
    return str(a) == str(b)


# ---------------------------------------------------------------------------
# Device binary
# ---------------------------------------------------------------------------


def device_binary(source: str, arch: str = ARCH, path: Path | None = None) -> dict:
    """Build the device ELF the way the JIT adapter does and fingerprint it.

    Mirrors tilelang_callback_ascend_compile: the template include path, the
    output format of the binary cache and the same compiler entry point.
    The ELF is also written to ``path`` when given, for disassembly.
    """
    from tilelang.cache.ascend_binary_cache import AscendBinaryCache
    from tilelang.contrib import bisheng
    from tilelang.env import TILELANG_TEMPLATE_PATH

    options = ["-I" + TILELANG_TEMPLATE_PATH]
    data = bytes(bisheng.compile_ascend(source, AscendBinaryCache.binary_format, arch, options=options))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def load_stage_results(out_dir: Path) -> list[dict]:
    results = []
    for path in sorted(out_dir.glob("s[0-9]*.json")):
        try:
            results.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as err:
            results.append({"stage": path.stem, "title": "", "counts": {}, "rows": [], "extra": {}, "error": str(err)})
    return results


def render_summary(results: list[dict]) -> str:
    lines = ["# AutoL2Cache 全链路实验汇总", ""]
    total = Counter()
    for result in results:
        for status, count in (result.get("counts") or {}).items():
            total[status] += count
    lines.append("## 总览")
    lines.append("")
    lines.append("| 阶段 | 说明 | OK | WARN | FAIL | ERROR | SKIP |")
    lines.append("|---|---|---|---|---|---|---|")
    for result in results:
        counts = result.get("counts") or {}
        name = f"`{result.get('stage', '?')}`"
        title = result.get("title", "")
        if result.get("error"):
            title = f"{title}（结果文件无法读取：{result['error']}）"
        body = [counts.get(status, 0) for status in STATUSES if status != STATUS_SKIP]
        cells = [name, title, *body, counts.get(STATUS_SKIP, 0)]
        lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
    lines.append("")
    lines.append(
        f"合计：OK {total.get('OK', 0)}，WARN {total.get('WARN', 0)}，FAIL {total.get('FAIL', 0)}，"
        f"ERROR {total.get('ERROR', 0)}，SKIP {total.get('SKIP', 0)}"
    )
    lines.append("")

    for result in results:
        bad = [row for row in result.get("rows", []) if row["status"] in (STATUS_FAIL, STATUS_ERROR, STATUS_WARN)]
        if not bad:
            continue
        lines.append(f"## {result.get('stage')} 需要关注的检查项")
        lines.append("")
        lines.append("| 检查项 | 状态 | 期望 | 实际 | 说明 |")
        lines.append("|---|---|---|---|---|")

        def cell(value) -> str:
            text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
            return text.replace("|", "\\|").replace("\n", " ") or " "

        for row in bad:
            cells = [row["check"], row["status"], row.get("expected"), row.get("actual"), row.get("note", "")]
            lines.append("| " + " | ".join(cell(value) for value in cells) + " |")
        lines.append("")

    skipped = [row for result in results for row in result.get("rows", []) if row["status"] == STATUS_SKIP]
    if skipped:
        lines.append("## 跳过的检查项")
        lines.append("")
        for row in skipped:
            note = row.get("note", "")
            lines.append(f"- `{row['check']}`" + (f"：{note}" if note else ""))
        lines.append("")
    return "\n".join(lines)
