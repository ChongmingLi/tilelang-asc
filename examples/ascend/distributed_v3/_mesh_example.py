"""Common command line for the standalone two-rank examples."""

import argparse

from tilelang.ascend import distributed as dist


def run_example(make_kernel, check, *, mc2_engine=None):
    parser = argparse.ArgumentParser(description="Compile with the distributed JIT or check the result on two NPUs.")
    parser.add_argument("--devices", nargs=2, type=int, metavar=("RANK0", "RANK1"), help="physical device IDs in rank order")
    args = parser.parse_args()

    kernel = make_kernel()
    source = kernel.artifact.communication
    print(f"Compiled {source.symbol}", dict(protocols=source.protocols, lanes=source.lanes, operations=source.plan))
    if args.devices is None:
        return

    config = dist.InitConfig(protocols=source.protocols, lanes=source.lanes, mc2_engine=mc2_engine)
    ctx = dist.init(devices=args.devices, config=config)
    try:
        check(ctx, kernel)
        print("Both ranks match NumPy")
    finally:
        dist.finalize(ctx=ctx)
