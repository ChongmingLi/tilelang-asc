"""Case registry shared by the AutoL2Cache operator experiments.

One entry per (operator, shape).  ``sites`` lists the GM access sites of the
kernel in lexical order, which is how the analysis stage and the manual-policy
groups address them.
"""

from __future__ import annotations

import ops

MIB = 1 << 20

CASES: dict[str, dict] = {}


def _add(name, op, kwargs, out_idx, sites, nbytes, note=""):
    CASES[name] = {
        "name": name,
        "op": op,
        "kwargs": kwargs,
        "out_idx": out_idx,
        "sites": sites,
        "bytes": nbytes,
        "note": note,
    }


# --- P0: fused add + RMSNorm -------------------------------------------------
for batch in (512, 2048, 4096, 16384):
    n = batch * 4096
    _add(
        f"add_rmsnorm_{batch}x4096",
        "add_rmsnorm",
        dict(batch=batch, d=4096),
        [3, 4, 5],
        ["w", "x", "r", "y", "res", "rstd"],
        (3 * n + 4096 + batch) * 4,
        "fused add + RMSNorm; X and R are two independent streams, W is shared",
    )

# --- P0: softmax -------------------------------------------------------------
for rows_total in (512, 4096, 8192, 16384):
    n = rows_total * 4096
    _add(
        f"softmax_{rows_total}x4096",
        "softmax",
        dict(rows_total=rows_total, d=4096, scale=0.5, mask=None),
        [2],
        ["x", "y"],
        2 * n * 4,
        "row-wise softmax; X is one stream, the reduction stays on chip",
    )
_add(
    "softmax_32768x1024",
    "softmax",
    dict(rows_total=32768, d=1024, scale=0.5, mask=None),
    [2],
    ["x", "y"],
    2 * 32768 * 1024 * 4,
    "short rows: 128 MiB of X in 32 KiB row tiles",
)
_add(
    "softmax_4096x8192",
    "softmax",
    dict(rows_total=4096, d=8192, scale=0.5, mask=None),
    [2],
    ["x", "y"],
    2 * 4096 * 8192 * 4,
    "long rows: 128 MiB of X in 64 KiB row tiles",
)
_add(
    "softmax_maskrow_8192x4096",
    "softmax",
    dict(rows_total=8192, d=4096, scale=0.5, mask="row"),
    [2],
    ["x", "mask", "y"],
    3 * 8192 * 4096 * 4,
    "fused scale + per-row mask + softmax; the mask is a second stream",
)
_add(
    "softmax_maskshared_8192x4096",
    "softmax",
    dict(rows_total=8192, d=4096, scale=0.5, mask="shared"),
    [2],
    ["x", "mask", "y"],
    (2 * 8192 * 4096 + 4096) * 4,
    "fused scale + broadcast mask + softmax; the mask is shared across cores",
)

# --- P1: LayerNorm -----------------------------------------------------------
for batch in (1024, 4096, 8192, 16384):
    n = batch * 4096
    _add(
        f"layernorm_{batch}x4096",
        "layernorm",
        dict(batch=batch, d=4096),
        [3],
        ["w", "b", "x", "y"],
        (2 * n + 2 * 4096) * 4,
        "LayerNorm; mean and variance are two reductions over the same tile",
    )

# --- P1: transpose and its contiguous control --------------------------------
for h, tile in ((4096, 64), (8192, 64), (8192, 128)):
    _add(
        f"transpose_{h}x{h}_t{tile}",
        "transpose",
        dict(h=h, w=h, th=tile, tw=tile),
        [1],
        ["x", "y"],
        2 * h * h * 4,
        "2-D tiles: both GM regions are strided",
    )
for h in (4096, 8192):
    _add(
        f"copy_flat_{h}x{h}_t4096",
        "copy_flat",
        dict(h=h, w=h, tile=4096),
        [1],
        ["x", "y"],
        2 * h * h * 4,
        "contiguous control of the transpose cases",
    )


def build(name: str, ctrl: dict | None = None):
    """The kernel of one case, with an explicit ``l2_cache_ctrl`` per site."""
    spec = CASES[name]
    kwargs = dict(spec["kwargs"])
    for site, value in (ctrl or {}).items():
        kwargs[f"ctrl_{site}"] = value
    return getattr(ops, spec["op"])(**kwargs)


# Argument order of each kernel signature, so a call can be assembled from
# separate input and output lists (the benchmark passes preallocated outputs).
SIGNATURE = {
    "add_rmsnorm": ("in", "in", "in", "out", "out", "out", "in"),
    "softmax": ("in", "in", "out"),
    "layernorm": ("in", "in", "in", "out", "in"),
    "transpose": ("in", "out"),
    "copy_flat": ("in", "out"),
}


def make_inputs(name: str, torch):
    """Device inputs of one case, in kernel-argument order."""
    spec = CASES[name]
    op, kw = spec["op"], spec["kwargs"]
    torch.manual_seed(1234)
    if op == "add_rmsnorm":
        n, d = kw["batch"] * kw["d"], kw["d"]
        return [torch.randn(n, device="npu"), torch.randn(n, device="npu"), torch.randn(d, device="npu"), 1e-6]
    if op == "softmax":
        n, d = kw["rows_total"] * kw["d"], kw["d"]
        x = torch.randn(n, device="npu")
        if kw["mask"] == "row":
            m = torch.zeros(kw["rows_total"], d, device="npu")
            m[:, d // 2 :] = -1e4
            m = m.reshape(-1)
        elif kw["mask"] == "shared":
            m = torch.zeros(d, device="npu")
            m[d // 2 :] = -1e4
        else:
            m = torch.zeros(d, device="npu")
        return [x, m]
    if op == "layernorm":
        n, d = kw["batch"] * kw["d"], kw["d"]
        return [torch.randn(n, device="npu"), torch.randn(d, device="npu"), torch.randn(d, device="npu"), 1e-5]
    if op == "transpose":
        return [torch.randn(kw["h"], kw["w"], device="npu")]
    if op == "copy_flat":
        return [torch.randn(kw["h"] * kw["w"], device="npu")]
    raise ValueError(op)


def make_outputs(name: str, torch):
    """Preallocated output buffers of one case, in kernel-argument order."""
    spec = CASES[name]
    op, kw = spec["op"], spec["kwargs"]
    if op == "add_rmsnorm":
        n, d = kw["batch"] * kw["d"], kw["d"]
        return [torch.zeros(n, device="npu"), torch.zeros(n, device="npu"), torch.zeros(kw["batch"], device="npu")]
    if op == "softmax":
        n = kw["rows_total"] * kw["d"]
        return [torch.zeros(n, device="npu")]
    if op == "layernorm":
        return [torch.zeros(kw["batch"] * kw["d"], device="npu")]
    if op == "transpose":
        return [torch.zeros(kw["w"], kw["h"], device="npu")]
    if op == "copy_flat":
        return [torch.zeros(kw["h"] * kw["w"], device="npu")]
    raise ValueError(op)


def assemble(name: str, inputs, outputs):
    """Full kernel argument list in signature order."""
    spec = CASES[name]
    order = SIGNATURE[spec["op"]]
    args, ins, outs = [], list(inputs), list(outputs)
    for kind in order:
        args.append(ins.pop(0) if kind == "in" else outs.pop(0))
    if ins or outs:
        raise ValueError(f"{name}: argument count mismatch")
    return args


def reference(name: str, inputs, torch):
    """Reference outputs of one case, in the order ``out_idx`` returns them."""
    spec = CASES[name]
    op, kw = spec["op"], spec["kwargs"]
    if op == "add_rmsnorm":
        x, r, w, eps = inputs
        d = kw["d"]
        s = (x + r).reshape(-1, d)
        rstd = torch.rsqrt(s.pow(2).mean(-1) + eps)
        y = s * rstd.unsqueeze(-1) * w.unsqueeze(0)
        return [y.reshape(-1), s.reshape(-1), rstd]
    if op == "softmax":
        x, m = inputs
        d = kw["d"]
        logits = x.reshape(-1, d) * kw["scale"]
        if kw["mask"] == "row":
            logits = logits + m.reshape(-1, d)
        elif kw["mask"] == "shared":
            logits = logits + m.unsqueeze(0)
        return [torch.softmax(logits, dim=-1).reshape(-1)]
    if op == "layernorm":
        x, w, b, eps = inputs
        d = kw["d"]
        return [torch.nn.functional.layer_norm(x.reshape(-1, d), (d,), w, b, eps).reshape(-1)]
    if op == "transpose":
        return [inputs[0].t().contiguous()]
    if op == "copy_flat":
        return [inputs[0]]
    raise ValueError(op)


def all_names() -> list[str]:
    return list(CASES)


def preload_tensors(name: str, inputs) -> list:
    """The GM tensors a warm-L2 preload has to bring into L2."""
    spec = CASES[name]
    op = spec["op"]
    if op in ("add_rmsnorm",):
        return [inputs[0], inputs[1]]
    if op == "softmax":
        return [inputs[0]] + ([inputs[1]] if spec["kwargs"]["mask"] == "row" else [])
    if op == "layernorm":
        return [inputs[0]]
    return [inputs[0]]

# --- working-set sweep for the per-row mask softmax -------------------------
# ``mib`` is the total streaming working set (X + per-row MASK); each tensor is
# half of it.  The row length stays at 4096 so only the row count changes.
for mib in (16, 32, 64, 96, 128, 160, 256):
    rows_total = (mib * MIB // 2) // (4096 * 4)
    _add(
        f"softmax_maskrow_ws{mib}",
        "softmax",
        dict(rows_total=rows_total, d=4096, scale=0.5, mask="row"),
        [2],
        ["x", "mask", "y"],
        3 * rows_total * 4096 * 4,
        f"working-set sweep point: {mib} MiB of streaming reads (X + per-row MASK)",
    )
