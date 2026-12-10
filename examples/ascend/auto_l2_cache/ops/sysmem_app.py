"""Loop one kernel long enough for msprof system sampling to see it.

Used with ``msprof --sys-hardware-mem on --llc-profiling read,write`` to get an
independent HBM / LLC bandwidth measurement that does not depend on the AIC
counter units.

    python examples/ascend/auto_l2_cache/ops/sysmem_app.py --case softmax_8192x4096 --group on --seconds 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3]))
sys.path.insert(0, str(HERE.parents[1] / "l2_cache_pass_exp"))

import common as C  # noqa: E402
import pmu_probe  # noqa: E402
import registry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("auto_l2_cache_ops_out"))
    parser.add_argument("--case", default="softmax_8192x4096")
    parser.add_argument("--group", default="on")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--flush", action="store_true", help="evict L2 before every launch")
    args = parser.parse_args()

    C.use_repo_tilelang()
    import torch
    import torch_npu

    tilelang = C.tilelang()
    tilelang.disable_cache()
    analysis = json.loads((args.out_dir / "analysis" / f"{args.case}.json").read_text(encoding="utf-8"))
    config, ctrl = pmu_probe.group_config(args.case, args.group, analysis)
    kernel = tilelang.compile(registry.build(args.case, ctrl), out_idx=None, target="ascend", pass_configs=config)
    inputs = registry.make_inputs(args.case, torch)
    outputs = registry.make_outputs(args.case, torch)
    call = registry.assemble(args.case, inputs, outputs)
    scratch = torch.ones((256 << 20) // 4, dtype=torch.int32, device="npu")

    for _ in range(5):
        kernel(*call)
    torch.npu.synchronize()

    launches = 0
    start = time.perf_counter()
    while time.perf_counter() - start < args.seconds:
        if args.flush:
            scratch.sum()
        kernel(*call)
        launches += 1
        if launches % 2000 == 0:
            torch.npu.synchronize()
    torch.npu.synchronize()
    elapsed = time.perf_counter() - start
    print(json.dumps({"case": args.case, "group": args.group, "launches": launches, "elapsed_s": round(elapsed, 3)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
