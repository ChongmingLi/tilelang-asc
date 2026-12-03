"""Merge the stage JSON files into one markdown report.

    python examples/ascend/l2_cache_pass_exp/summarize.py --out-dir l2_cache_pass_exp_out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(out_dir: Path):
    # s5_verbose_sites.json is a raw artifact, not a Report payload.
    paths = (path for path in sorted(out_dir.glob("s[0-9]_*.json")) if path.name != "s5_verbose_sites.json")
    return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in paths}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("l2_cache_pass_exp_out"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = load(args.out_dir)
    if not data:
        # pytest-only runs (for example STAGES=1) have stage_status.txt but no
        # Report JSON; that is not an experiment failure by itself.
        out = args.out_dir / "SUMMARY.md"
        out.write_text("# AutoL2Cache experiment summary\n\nNo JSON-producing stages were selected; see stage_status.txt.\n", encoding="utf-8")
        print(f"no JSON stage results in {args.out_dir}; see stage_status.txt")
        return 0

    lines = ["# AutoL2Cache experiment summary", "", "## Stage counts", "", "| stage | OK | FAIL | ERROR | SKIP |", "|---|---|---|---|---|"]
    failed = 1
    for stage, payload in data.items():
        c = payload["counts"]
        lines.append(f"| {stage} | {c['OK']} | {c['FAIL']} | {c['ERROR']} | {c['SKIP']} |")
    total = {k: sum(p["counts"][k] for p in data.values()) for k in ("OK", "FAIL", "ERROR", "SKIP")}
    lines.append(f"| **total** | **{total['OK']}** | **{total['FAIL']}** | **{total['ERROR']}** | **{total['SKIP']}** |")
    failed = total["FAIL"] > 0 or total["ERROR"] > 0

    lines += ["", "## Failures and errors", ""]
    bad = [row for payload in data.values() for row in payload["rows"] if row["status"] in ("FAIL", "ERROR")]
    lines += [f"- `{row['stage']}` {row['case']}: expected {row['expected']}, actual {row['actual']}" for row in bad] or ["- none"]

    if "s5_verbose_sites" in data.get("s5_verbose", {}).get("extra", {}):
        lines += ["", "## Verbose verdicts per site", "", "| kernel | buffer | dir | reason | footprint >= |", "|---|---|---|---|---|"]
        for kernel, rows in data["s5_verbose"]["extra"]["s5_verbose_sites"].items():
            lines += [f"| {kernel} | {r['buffer']} | {r['kind']} | {r['reason']} | {r['footprint']} |" for r in rows]

    table = data.get("s6_threshold", {}).get("extra", {}).get("device_table")
    if table:
        lines += ["", "## Bypass threshold on the device (us)", "", "| size | pass source == | cold mode 0 | cold mode 4 | cold pass | warm mode 0 | warm mode 4 |", "|---|---|---|---|---|---|---|"]
        for row in table:
            cold, warm = row["cold_us"], row.get("warm_us", {})
            lines.append(
                f"| {row['size_mib']} MiB | {row['pass_source_equals']} | {cold['ctrl0']:.1f} | {cold['ctrl4']:.1f} | {cold['pass']:.1f} | "
                + (f"{warm['ctrl0']:.1f} | {warm['ctrl4']:.1f} |" if warm else "- | - |")
            )

    table = data.get("s7_perf", {}).get("extra", {}).get("table")
    if table:
        lines += ["", "## Operator latency (median us, msprof, L2 flushed per rep)", "", "| operator | off | on | on+experimental | on vs off | experimental vs off |", "|---|---|---|---|---|---|"]
        for row in table:
            m = row["median_us"]
            lines.append(
                f"| {row['name']} | {m['off']:.1f} | {m['on']:.1f} | {m['experimental']:.1f} | {m['on'] / m['off'] - 1:+.1%} | {m['experimental'] / m['off'] - 1:+.1%} |"
            )

    facts = data.get("s0_env", {}).get("extra", {}).get("facts")
    if facts:
        lines += ["", "## Environment", ""] + [f"- {k}: {v}" for k, v in facts.items() if k != "npu_smi"]

    text = "\n".join(lines) + "\n"
    out = args.out_dir / "SUMMARY.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"written to {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
