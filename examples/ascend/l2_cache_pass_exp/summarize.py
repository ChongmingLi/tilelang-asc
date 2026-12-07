"""Write SUMMARY.md from the stage results of an output directory.

    python examples/ascend/l2_cache_pass_exp/summarize.py --out-dir l2_cache_pass_exp_out

The exit status is 1 when any check failed or could not run, so the file can
be rebuilt on another machine after copying the directory back.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
from collections import Counter  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("l2_cache_pass_exp_out"))
    args = parser.parse_args()

    results = C.load_stage_results(args.out_dir)
    status = args.out_dir / "stage_status.txt"
    text = C.render_summary(results)
    if status.exists():
        text += "\n## 阶段退出码与耗时\n\n```\n" + status.read_text(encoding="utf-8").rstrip() + "\n```\n"
    (args.out_dir / "SUMMARY.md").write_text(text, encoding="utf-8")
    print(text)
    counts = Counter()
    for result in results:
        counts.update(result.get("counts") or {})
    # A stage that was killed by the timeout only leaves a non-zero exit status behind.
    if status.exists():
        for line in status.read_text(encoding="utf-8").splitlines():
            match = re.match(r"(S\d) \S+ rc=(\d+)", line)
            if match and int(match.group(2)) != 0 and not any(result.get("stage") == match.group(1).upper() for result in results):
                counts[C.STATUS_ERROR] += 1
                print(f"{match.group(1)} exited with status {match.group(2)} and wrote no result file")
    print(f"\nwrote {(args.out_dir / 'SUMMARY.md').resolve()}")
    return 1 if counts[C.STATUS_FAIL] or counts[C.STATUS_ERROR] else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as err:  # noqa: BLE001 - keep the failure in the summary
        sys.exit(C.crash_report("SUMMARY", "汇总", err))
