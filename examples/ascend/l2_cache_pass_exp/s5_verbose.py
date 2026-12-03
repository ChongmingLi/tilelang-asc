"""Stage 5: verbose verdicts on real kernels through the real pipeline.

With ``tl.auto_l2_cache_verbose`` the pass logs one line per GM access site:

    [AutoL2Cache] X load: streaming load bypasses L2 (bypass from 33554432 bytes; footprint >= 67108864)

The C++ log goes to the process stderr, so every kernel is lowered in a child
process whose output is captured and parsed. Each case lists the
(direction, reason substring) pairs that must appear; the parsed lines are
stored in the JSON for the report.

    python examples/ascend/l2_cache_pass_exp/s5_verbose.py --out-dir l2_cache_pass_exp_out
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from l2exp_common import DEFAULT_THRESHOLD, Report, finish, parse_verbose, repo_path  # noqa: E402

# name, kernel builder (as source, evaluated in the child), [(direction, reason substring)]
CASES = [
    ("stream_load_64MiB", "stream_load(32, TILE_BYTES, 64)", [("load", "streaming load bypasses L2")]),
    ("stream_load_16MiB", "stream_load(32, TILE_BYTES, 16)", [("load", "streaming load below the bypass threshold")]),
    ("shared_load", "shared_load()", [("load", "shared across blocks")]),
    ("reuse_load", "reuse_load()", [("load", "reuse possible")]),
    ("scalar_index_loop_carried", "scalar_index_load(loop_carried=True)", [("load", "index reads unresolved state")]),
    ("conditional_load", "conditional_load()", [("load", "streaming load with unknown footprint")]),
    ("copy_out_64MiB", "copy_out(32, TILE_BYTES, 64)", [("load", "streaming load bypasses L2"), ("store", "write-once store keeps the path default")]),
    ("store_then_read_64MiB", "store_then_read(32, TILE_BYTES, 64)", [("load", "streaming load bypasses L2"), ("store", "write then read"), ("load", "reuse possible")]),
    ("dynamic_shape_stream", "stream_load(32, TILE_BYTES, symbolic_iters='ITERS')", [("load", "")]),
    ("user_hint", "stream_load(32, TILE_BYTES, 64, ctrl=2)", [("load", "explicit l2_cache_ctrl")]),
    ("vecadd_2^26", "vecadd(2**26)", [("load", "streaming load bypasses L2"), ("store", "write-once store keeps the path default")]),
    ("rmsnorm_8192x4096", "rmsnorm(8192, 4096)", [("load", "streaming load bypasses L2"), ("load", "shared across blocks"), ("store", "write-once store keeps the path default")]),
    ("persistent_gemm_2048", "gemm(2048, 2048, 2048)", [("load", "shared across blocks")]),
    ("block_private_gemm", "block_private_gemm()", [("load", "streaming load bypasses L2"), ("load", "shared across blocks"), ("store", "write-once store keeps the path default")]),
]


def child(expression: str) -> None:
    """Lower one kernel with verbose on; the pass log goes to stderr."""
    import tilelang
    from tilelang import tvm

    import l2exp_kernels as K
    from l2exp_common import l2_config

    func = eval(expression, vars(K))  # noqa: S307 - fixed strings from CASES
    with tvm.transform.PassContext(config=l2_config(enabled=True, verbose=True)):
        tilelang.lower(func, target="ascend")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("l2_cache_pass_exp_out"))
    parser.add_argument("--child", default="", help=argparse.SUPPRESS)
    parser.add_argument("--only", default="", help="comma list of case names (default: all)")
    args = parser.parse_args()
    if args.child:
        child(args.child)
        return 0

    report = Report("s5_verbose")
    report.extra["s5_verbose_sites"] = {}
    print("== S5 verbose verdicts ==")
    wanted = {name.strip() for name in args.only.split(",") if name.strip()}
    root = str(repo_path())
    env = {"PYTHONPATH": root + ":" + str(repo_path("examples", "ascend")) + ":" + str(HERE)}

    for name, expression, expected in CASES:
        if wanted and name not in wanted:
            continue
        print(f"\n-- {name}")
        try:
            proc = subprocess.run(
                [sys.executable, str(HERE / "s5_verbose.py"), "--child", expression],
                capture_output=True,
                text=True,
                timeout=1800,
                env={**os.environ, **env},
                cwd=root,
            )
        except (OSError, subprocess.SubprocessError) as err:
            report.error(name, err)
            continue
        rows = parse_verbose(proc.stderr + proc.stdout)
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
            report.add(name, "child exits 0", f"exit {proc.returncode}", "ERROR", " | ".join(tail))
            continue
        for row in rows:
            print(f"     {row['buffer']:<8} {row['kind']:<5} {row['reason']}  (bypass from {row['bypass_from']}, footprint >= {row['footprint']})")
        report.check(f"{name}/at_least_one_site_logged", True, bool(rows))
        for kind, substring in expected:
            hits = [r for r in rows if r["kind"] == kind and substring in r["reason"]]
            logged = "; ".join(f"{r['kind']} {r['reason']}" for r in rows) or "no site logged"
            report.check(f"{name}/has[{kind}: {substring or 'any'}]", True, bool(hits), f"{len(hits)} site(s); logged: {logged}")
        wrong = [r for r in rows if r["bypass_from"] != DEFAULT_THRESHOLD]
        report.check(f"{name}/threshold_in_log_is_{DEFAULT_THRESHOLD}", True, not wrong, "the pass must use the default profile here")
        report.extra["s5_verbose_sites"][name] = rows

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "s5_verbose_sites.json").write_text(json.dumps(report.extra["s5_verbose_sites"], indent=2), encoding="utf-8")
    return finish(report, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
