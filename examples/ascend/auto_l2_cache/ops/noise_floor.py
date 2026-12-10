"""Measurement validity control: how much do identical binaries differ?

Compiles the same kernel configuration several times (the kernel cache is
disabled, so every copy is a fresh device binary), checks that the generated
source and the device ELF are byte-identical, and times the copies with the
same interleaved sampler the benchmark uses.  Any spread between the copies is
a property of the harness and of the device, not of the cache mode.

    python examples/ascend/auto_l2_cache/ops/noise_floor.py --only softmax_512x4096 --copies 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3]))
sys.path.insert(0, str(HERE.parents[1] / "l2_cache_pass_exp"))

import common as C  # noqa: E402
import registry  # noqa: E402
from bench import cold_ms, select_backend, BACKEND  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("auto_l2_cache_ops_out"))
    parser.add_argument("--only", default="softmax_512x4096,layernorm_1024x4096,add_rmsnorm_2048x4096,softmax_4096x4096")
    parser.add_argument("--copies", type=int, default=4)
    parser.add_argument("--samples", type=int, default=11)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--flush-mb", type=int, default=256)
    args = parser.parse_args()

    C.use_repo_tilelang()
    import torch
    import torch_npu  # noqa: F401

    if not torch.npu.is_available():
        raise SystemExit("no NPU visible")
    tilelang = C.tilelang()
    tilelang.disable_cache()
    random.seed(11)
    select_backend(torch, args.flush_mb)

    records = []
    for name in [n.strip() for n in args.only.split(",") if n.strip()]:
        print(f"== noise floor {name}", flush=True)
        inputs = registry.make_inputs(name, torch)
        outputs = registry.make_outputs(name, torch)
        call = registry.assemble(name, inputs, outputs)
        kernels, hashes = [], []
        for index in range(args.copies):
            kernel = tilelang.compile(registry.build(name), out_idx=None, target="ascend", pass_configs={})
            source = kernel.get_kernel_source()
            binary = C.device_binary(source)
            hashes.append({"source": hashlib.sha256(source.encode()).hexdigest()[:16], "elf": binary["sha256"][:16]})
            kernels.append(kernel)
        identical = len({(item["source"], item["elf"]) for item in hashes}) == 1
        samples = {index: [] for index in range(args.copies)}
        order = list(range(args.copies))
        for _ in range(args.samples):
            random.shuffle(order)
            for index in order:
                samples[index].append(cold_ms(lambda kernel=kernels[index]: kernel(*call), args.flush_mb, args.warmup, args.repeat))
        medians = {index: statistics.median(values) for index, values in samples.items()}
        reference = statistics.median(medians.values())
        record = {
            "case": name,
            "copies": args.copies,
            "binaries_identical": identical,
            "hashes": hashes,
            "timing_backend": BACKEND,
            "medians_ms": medians,
            "samples_ms": samples,
            "max_deviation_pct": max(abs(value - reference) / reference * 100 for value in medians.values()),
            "spread_pct": (max(medians.values()) - min(medians.values())) / reference * 100,
        }
        records.append(record)
        print(
            f"   identical={identical} medians={[round(v, 4) for v in medians.values()]} "
            f"spread={record['spread_pct']:.2f}%",
            flush=True,
        )
    path = args.out_dir / "noise_floor.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
