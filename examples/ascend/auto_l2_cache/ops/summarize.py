"""Turn the analysis and bench JSON of the operator experiments into markdown tables.

    python examples/ascend/auto_l2_cache/ops/summarize.py --out-dir auto_l2_cache_ops_out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MIB = 1 << 20


def load(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_ms(value):
    return "-" if value is None else f"{value:.4f}"


def fmt_pct(value):
    return "-" if value is None else f"{value:+.2f}%"


def site_table(record: dict) -> list[str]:
    lines = [
        "| # | 站点 | buffer | 方向 | 路由 | 区域 extents | 类别 | total_bytes 下界 | 选定 mode | 被 Pass 改写 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for site in record["sites"]:
        lines.append(
            "| {order} | {site} | {buffer} | {direction} | {route} | {extents} | {cls} | {total} | {mode} | {mod} |".format(
                order=site["order"],
                site=site["site"],
                buffer=site["buffer"],
                direction=site["direction"],
                route=site["route"],
                extents="x".join(site["region"]["extents"]),
                cls=site["class"],
                total=site["total_bytes_lower_bound"],
                mode=site["chosen_mode"],
                mod="是" if site["modified_by_pass"] else "否",
            )
        )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("auto_l2_cache_ops_out"))
    args = parser.parse_args()
    out = args.out_dir
    analysis = [record for record in (load(path) for path in sorted((out / "analysis").glob("*.json"))) if record]
    bench = [record for record in (load(path) for path in sorted((out / "bench").glob("*.json"))) if record]

    lines = ["# AutoL2Cache 补充算子实验：数据汇总", ""]
    lines.append("## 1. 访问模式分析与自动策略")
    lines.append("")
    lines.append("| 用例 | 站点数 | 自动改写站点 | kernel 流式字节 | 复用工作集 | 判定 |")
    lines.append("|---|---|---|---|---|---|")
    for record in analysis:
        if "error" in record:
            lines.append(f"| {record['case']} | ERROR | | | | {record['error']} |")
            continue
        summary = record.get("kernel_summary", {})
        decisions = ", ".join(f"{key}={value if value is not None else 'default'}" for key, value in record["decisions"].items())
        lines.append(
            f"| {record['case']} | {record['site_count']} | {record['auto_site_count']} | "
            f"{summary.get('streaming_bytes', 0) / MIB:.0f} MiB | {summary.get('reused_working_set_bytes', 0) / 1024:.0f} KiB | {decisions} |"
        )
    lines.append("")

    lines.append("## 2. 各用例站点明细")
    lines.append("")
    for record in analysis:
        if "error" in record:
            continue
        lines.append(f"### {record['case']}")
        lines.append("")
        lines.append(f"- 说明：{record['note']}")
        lines.append(f"- 逻辑字节数：{record['logical_bytes'] / MIB:.0f} MiB")
        lines.append(f"- 未建模 GM 访问：{len(record['unmodeled_gm_access'])} 处")
        lines.append("")
        lines.extend(site_table(record))
        lines.append("")

    lines.append("## 3. 冷 L2 性能（中位数 [最小, 最大] ms，Δ 相对 off）")
    lines.append("")
    lines.append("| 用例 | 组 | 中位数 ms | 最小 | 最大 | Δ vs off | 与 off 区间重叠 | 逻辑 GB/s |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for record in bench:
        if "error" in record:
            lines.append(f"| {record['case']} | ERROR | | | | | | {record['error']} |")
            continue
        cold = record.get("cold", {})
        deltas = record.get("cold_vs_off_pct", {})
        for group, stats in cold.items():
            overlap = "-"
            if group != "off" and "off" in cold:
                base = cold["off"]
                overlap = "是" if (stats["max_ms"] >= base["min_ms"] and base["max_ms"] >= stats["min_ms"]) else "否"
            lines.append(
                "| {case} | {group} | {median} | {min} | {max} | {delta} | {overlap} | {gbps} |".format(
                    case=record["case"],
                    group=group,
                    median=fmt_ms(stats["median_ms"]),
                    min=fmt_ms(stats["min_ms"]),
                    max=fmt_ms(stats["max_ms"]),
                    delta=fmt_pct(deltas.get(group)),
                    overlap=overlap,
                    gbps=stats.get("gbps", "-"),
                )
            )
    lines.append("")

    lines.append("## 4. 热 L2（近似）")
    lines.append("")
    lines.append("| 用例 | 预读字节 | 预读能否装入 L2 | 组 | delta 中位数 ms | 最小 | 最大 | Δ vs off |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for record in bench:
        warm = record.get("warm") or {}
        deltas = record.get("warm_vs_off_pct", {})
        preload = record.get("warm_preload_bytes", 0)
        fits = "是" if record.get("warm_meaningful") else "否"
        for group, stats in warm.items():
            lines.append(
                "| {case} | {preload} MiB | {fits} | {group} | {median} | {min} | {max} | {delta} |".format(
                    case=record["case"],
                    preload=f"{preload / MIB:.0f}",
                    fits=fits,
                    group=group,
                    median=fmt_ms(stats["delta_ms"]),
                    min=fmt_ms(stats["delta_ms_min"]),
                    max=fmt_ms(stats["delta_ms_max"]),
                    delta=fmt_pct(deltas.get(group)),
                )
            )
    lines.append("")

    lines.append("## 5. 正确性")
    lines.append("")
    lines.append("| 用例 | 组 | 与 off 逐位一致 | 参考值最大绝对误差 | 参考值最大相对误差 |")
    lines.append("|---|---|---|---|---|")
    for record in bench:
        for group, row in (record.get("correctness") or {}).items():
            if "error" in row:
                lines.append(f"| {record['case']} | {group} | ERROR | {row['error']} | |")
                continue
            errors = row.get("reference_errors", [])
            abs_err = max((item["max_abs_err"] for item in errors), default=None)
            rel_err = max((item["max_rel_err"] for item in errors), default=None)
            lines.append(
                f"| {record['case']} | {group} | {'是' if row['bitwise_equal_to_off'] else '否'} | "
                f"{'-' if abs_err is None else f'{abs_err:.3e}'} | {'-' if rel_err is None else f'{rel_err:.3e}'} |"
            )
    lines.append("")

    lines.append("## 6. 编译耗时（秒）")
    lines.append("")
    groups = sorted({group for record in bench for group in (record.get("compile_seconds") or {})})
    lines.append("| 用例 | " + " | ".join(groups) + " |")
    lines.append("|---" * (len(groups) + 1) + "|")
    for record in bench:
        seconds = record.get("compile_seconds") or {}
        lines.append(f"| {record['case']} | " + " | ".join(str(seconds.get(group, "-")) for group in groups) + " |")
    lines.append("")

    lines.append("## 7. 一致性检查")
    lines.append("")
    lines.append("| 用例 | Pass 是否改变操作数 | manual_auto 所在组 | manual_auto 与 on 操作数一致 | 别名 |")
    lines.append("|---|---|---|---|---|")
    for record in bench:
        lines.append(
            f"| {record['case']} | {'是' if record.get('pass_changed_operands') else '否'} | "
            f"{record.get('manual_auto_group')} | {record.get('manual_auto_matches_on')} | "
            f"{json.dumps(record.get('aliases', {}), ensure_ascii=False)} |"
        )
    lines.append("")

    path = out / "SUMMARY.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
