"""Smoke test: compile every operator kernel at a small shape and check it on the NPU.

    python examples/ascend/auto_l2_cache/ops/smoke.py [--op add_rmsnorm,softmax,...]
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import tilelang  # noqa: E402

import ops  # noqa: E402


def _source_operands(kernel) -> dict:
    import re

    text = kernel.get_kernel_source()
    return {kind: sorted({int(m.group(2)) for m in re.finditer(r"static_cast<asc_(load|store)_l2_cache_mode>\(\s*(\d+)\s*\)", text) if m.group(1) == kind}) for kind in ("load", "store")}


def case_add_rmsnorm(torch):
    batch, d, eps = 512, 1024, 1e-6
    func = ops.add_rmsnorm(batch, d)
    kernel = tilelang.compile(func, out_idx=[3, 4, 5], target="ascend")
    x = torch.randn(batch * d, device="npu")
    r = torch.randn(batch * d, device="npu")
    w = torch.randn(d, device="npu")
    y, res, rstd = kernel(x, r, w, eps)
    torch.npu.synchronize()
    s = (x + r).reshape(batch, d)
    ref_rstd = torch.rsqrt(s.pow(2).mean(-1) + eps)
    ref_y = s * ref_rstd.unsqueeze(-1) * w.unsqueeze(0)
    err = (y.reshape(batch, d) - ref_y).abs().max().item()
    print(f"  add_rmsnorm max|dy| = {err:.3e}  res_ok={torch.equal(res, s.reshape(-1))}  rstd_err={(rstd - ref_rstd).abs().max().item():.3e}")
    return _source_operands(kernel)


def case_softmax(torch, mask=None, d=1024, rows_total=512):
    func = ops.softmax(rows_total, d, scale=0.5, mask=mask)
    kernel = tilelang.compile(func, out_idx=[2], target="ascend")
    x = torch.randn(rows_total * d, device="npu")
    if mask == "row":
        m = torch.zeros(rows_total, d, device="npu")
        m[:, d // 2 :] = -1e4
        m = m.reshape(-1)
    elif mask == "shared":
        m = torch.zeros(d, device="npu")
        m[d // 2 :] = -1e4
    else:
        m = torch.zeros(d, device="npu")
    y = kernel(x, m)
    torch.npu.synchronize()
    logits = x.reshape(rows_total, d) * 0.5
    if mask == "row":
        logits = logits + m.reshape(rows_total, d)
    elif mask == "shared":
        logits = logits + m.unsqueeze(0)
    ref = torch.softmax(logits, dim=-1)
    err = (y.reshape(rows_total, d) - ref).abs().max().item()
    print(f"  softmax(mask={mask}) max|dy| = {err:.3e}")
    return _source_operands(kernel)


def case_layernorm(torch):
    batch, d, eps = 512, 1024, 1e-5
    func = ops.layernorm(batch, d)
    kernel = tilelang.compile(func, out_idx=[3], target="ascend")
    x = torch.randn(batch * d, device="npu")
    w = torch.randn(d, device="npu")
    b = torch.randn(d, device="npu")
    y = kernel(x, w, b, eps)
    torch.npu.synchronize()
    xr = x.reshape(batch, d)
    ref = torch.nn.functional.layer_norm(xr, (d,), w, b, eps)
    err = (y.reshape(batch, d) - ref).abs().max().item()
    print(f"  layernorm max|dy| = {err:.3e}")
    return _source_operands(kernel)


def case_transpose(torch):
    h, w, th, tw = 512, 512, 64, 64
    func = ops.transpose(h, w, th, tw)
    kernel = tilelang.compile(func, out_idx=[1], target="ascend")
    x = torch.randn(h, w, device="npu")
    y = kernel(x)
    torch.npu.synchronize()
    err = (y - x.t()).abs().max().item()
    print(f"  transpose max|dy| = {err:.3e}")
    return _source_operands(kernel)


def case_copy_flat(torch):
    h, w, tile = 512, 512, 4096
    func = ops.copy_flat(h, w, tile)
    kernel = tilelang.compile(func, out_idx=[1], target="ascend")
    x = torch.randn(h * w, device="npu")
    y = kernel(x)
    torch.npu.synchronize()
    print(f"  copy_flat equal = {torch.equal(y, x)}")
    return _source_operands(kernel)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", default="add_rmsnorm,softmax,softmax_row,softmax_shared,layernorm,transpose,copy_flat")
    args = parser.parse_args()
    import torch
    import torch_npu  # noqa: F401

    cases = {
        "add_rmsnorm": case_add_rmsnorm,
        "softmax": lambda t: case_softmax(t, None),
        "softmax_row": lambda t: case_softmax(t, "row"),
        "softmax_shared": lambda t: case_softmax(t, "shared"),
        "layernorm": case_layernorm,
        "transpose": case_transpose,
        "copy_flat": case_copy_flat,
    }
    failures = 0
    for name in [n.strip() for n in args.op.split(",") if n.strip()]:
        print(f"== {name}")
        try:
            operands = cases[name](torch)
            print(f"  operands: {operands}")
        except Exception:  # noqa: BLE001
            failures += 1
            traceback.print_exc()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
