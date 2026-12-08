"""S2: static chain from T.copy to the AscendC source (no bisheng, no NPU).

For every case in cases.py this stage lowers three variants (pass off, on,
on + experimental) through the real tilelang pipeline and follows the L2
operand through three layers:

1. semantic IR      the l2_cache_ctrl the pass wrote on each tl.tileop.ascend_copy,
                    read from a pass-off / pass-on pair of IRs taken at the same
                    pipeline point;
2. lowered IR       the L2 operand of every DMA builtin after tl.AscendLowerTileOp;
3. AscendC source   the static_cast<asc_(load|store)_l2_cache_mode>(N) operands
                    of the generated source.

It then sweeps the bypass threshold on the real 128 MiB profile.

    python examples/ascend/l2_cache_pass_exp/s2_static_chain.py --out-dir l2_cache_pass_exp_out
    python examples/ascend/l2_cache_pass_exp/s2_static_chain.py --only stream_load,copy_out
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
from cases import CAPACITY_SWEEP_MIB, FOOTPRINT_SWEEP_MIB, all_names, bypass_expected, sweep_stream  # noqa: E402

MIB = 1 << 20


def _kinds(by_op: dict) -> dict:
    """Distinct operand values per operand kind (load / store)."""
    kinds = {"load": set(), "store": set()}
    for op, modes in by_op.items():
        kinds[C.DMA_OPERAND[op][0]].update(modes)
    return {kind: sorted(values) for kind, values in kinds.items()}


def run_case(rec: C.Recorder, case, out_dir: Path, arch_gate: bool, records: dict) -> None:
    name = case.name
    traces = {}
    for variant in C.VARIANTS:
        try:
            traces[variant] = C.lower_with_trace(case.build(), C.variant_config(variant, case.l2))
        except Exception as err:  # noqa: BLE001
            rec.error(f"{name}: lower [{variant}]", C.describe_exception(err, 900))
            return

    on_trace = traces["on"]
    rec.check(f"{name}: the pipeline inserts the pass", C.PASS_NAME in on_trace["order"], "present", C.PASS_NAME in on_trace["order"])
    off_snapshot, point_name = C.same_point_module(traces["off"], on_trace)
    on_snapshot = on_trace["snapshots"].get(C.PASS_NAME)
    if off_snapshot is None or on_snapshot is None:
        rec.error(f"{name}: IR at the pass point", f"no snapshot after {C.PASS_NAME} or before it, after {point_name}")
        return
    rec.extra.setdefault("ir_compared_after", point_name)

    stripped_off = C.strip_l2_annotations(off_snapshot)
    only_annotations = C.modules_equal(C.strip_l2_annotations(on_snapshot), stripped_off)
    rec.check(f"{name}: the pass changes nothing but the L2 annotations", only_annotations)

    sites_off = C.semantic_sites(off_snapshot)
    record = {"sites": {}, "reasons": {}, "lowered": {}, "source": {}}
    records[name] = record
    C.write_text(out_dir / "ir" / name / "after_pass_on.ir", str(on_snapshot))

    for variant in ("on", "exp"):
        snapshot = traces[variant]["snapshots"].get(C.PASS_NAME)
        sites = C.semantic_sites(snapshot)
        actual = C.diff_sites(sites_off, sites)
        record["sites"][variant] = actual
        expected = case.expect_sites(variant)
        if expected is not None:
            problems = C.compare_sites(actual, expected)
            rec.check(f"{name}: pass verdict per copy [{variant}]", not problems, expected, actual, "; ".join(problems))

        want_reasons = case.expect_reasons(variant)
        if want_reasons is not None:
            try:
                verbose = C.lower_with_trace(case.build(), C.variant_config(variant, case.l2, verbose=True))
            except Exception as err:  # noqa: BLE001
                rec.error(f"{name}: lower [{variant}, verbose]", C.describe_exception(err, 900))
            else:
                loud = C.semantic_sites(verbose["snapshots"].get(C.PASS_NAME))
                reasons = [site["reason"] or "" for site in loud]
                record["reasons"][variant] = reasons
                problems = []
                if len(loud) != len(want_reasons):
                    problems.append(f"{len(loud)} copies, expected {len(want_reasons)}")
                for index, (got, want) in enumerate(zip(reasons, want_reasons)):
                    if want not in got:
                        problems.append(f"copy {index}: {got!r} does not contain {want!r}")
                if [site["ctrl"] for site in loud] != [site["ctrl"] for site in sites]:
                    problems.append("verbose mode changed the l2_cache_ctrl values")
                rec.check(f"{name}: verbose reason per copy [{variant}]", not problems, want_reasons, reasons, "; ".join(problems))
        if any(site["reason"] is not None for site in sites):
            rec.check(f"{name}: no reason annotation without verbose [{variant}]", False, "no l2_cache_policy_reason", "present")

    try:
        false_trace = C.lower_with_trace(case.build(), C.variant_config("off", case.l2, enable=False))
        before = C.strip_l2_annotations(false_trace["snapshots"].get(point_name))
        untouched = C.PASS_NAME not in false_trace["order"] and C.modules_equal(before, stripped_off)
        rec.check(f"{name}: flag set to False behaves like unset", untouched)
    except Exception as err:  # noqa: BLE001
        rec.error(f"{name}: lower [flag False]", C.describe_exception(err, 900))

    if arch_gate:
        other = {"kind": "ascend", "arch": C.OTHER_ARCH}
        try:
            other_on = C.lower_with_trace(case.build(), C.variant_config("on", case.l2), target=other)
            other_off = C.lower_with_trace(case.build(), C.variant_config("off", case.l2), target=other)
            other_after = other_on["snapshots"].get(C.PASS_NAME)
            other_before = C.same_point_module(other_off, other_on)[0] if other_after is not None else None
            same = other_after is None or (other_before is not None and C.semantic_sites(other_before) == C.semantic_sites(other_after))
            inserted = C.PASS_NAME in other_on["order"]
            rec.check(
                f"{name}: an arch without a profile is left unchanged",
                same,
                "identical copies",
                {"arch": C.OTHER_ARCH, "pass_inserted": inserted},
                "" if inserted else "the pipeline did not insert the pass for this arch",
            )
        except Exception as err:  # noqa: BLE001
            rec.warn(
                f"{name}: an arch without a profile is left unchanged",
                "identical copies",
                None,
                f"{C.OTHER_ARCH} cannot be lowered here: {C.describe_exception(err, 300)}",
            )

    user_values = {site["user"] for site in case.expect_sites("on") or []} - {None}
    sources = {}
    for variant in C.VARIANTS:
        artifact = traces[variant]["artifact"]
        source = artifact.kernel_source
        sources[variant] = source
        by_op = C.operands_by_op(C.dma_operands(artifact.device_mod))
        printed = C.source_by_op(source)
        record["lowered"][variant] = by_op
        record["source"][variant] = printed
        C.write_text(out_dir / "sources" / name / f"{variant}.asc", source)
        C.write_text(out_dir / "ir" / name / f"lowered_{variant}.ir", str(artifact.device_mod))

        expected = case.expect_lowered(variant)
        if expected is None and variant == "off":
            # Without the pass every operand is the path default of its route
            # or a user hint.
            default = {op: spec[2] for op, spec in C.DMA_OPERAND.items()}
            problems = [
                f"{item['op']} operand {item['mode']}"
                for item in C.dma_operands(artifact.device_mod)
                if item["mode"] != default[item["op"]] and item["mode"] not in user_values
            ]
            expected = "path default or user hint"
        else:
            problems = C.compare_by_op(by_op, expected) if expected is not None else []
        if expected is not None:
            rec.check(f"{name}: lowered DMA L2 operands [{variant}]", not problems, expected, by_op, "; ".join(problems))

        problems = C.tir_operands_reach_source(by_op, source)
        rec.check(f"{name}: every lowered operand appears in the source [{variant}]", not problems, by_op, printed, "; ".join(problems))
        tir_kinds, source_kinds = _kinds(by_op), _kinds(printed)
        extra = {kind: sorted(set(values) - set(tir_kinds[kind])) for kind, values in source_kinds.items()}
        extra = {kind: values for kind, values in extra.items() if values}
        if extra:
            rec.warn(
                f"{name}: source operands without a lowered DMA call [{variant}]",
                "none",
                extra,
                "printed by a builtin this experiment does not read; check it carries a legal mode",
            )
        if expected is not None and not isinstance(expected, str):
            want_kinds = _kinds(expected)
            rec.check(f"{name}: source L2 operands [{variant}]", source_kinds == want_kinds, want_kinds, source_kinds)

        changed = source != sources["off"]
        record.setdefault("source_changed", {})[variant] = changed
        want_changed = case.expect_source_changed(variant)
        if want_changed is not None and variant != "off":
            rec.check(f"{name}: source differs from pass-off as expected [{variant}]", changed == want_changed, want_changed, changed)


def _sweep_point(total: int, l2_bytes: int | None):
    """Auto value and verbose reason of one streaming load under one L2 capacity."""
    on = C.lower_with_trace(sweep_stream(total), C.variant_config("on", l2_bytes, verbose=True))
    if on["snapshots"].get(C.PASS_NAME) is None:
        raise ValueError(f"the pipeline did not run {C.PASS_NAME}; passes seen: {on['order']}")
    off = C.lower_with_trace(sweep_stream(total), {})
    sites = C.diff_sites(C.semantic_sites(C.same_point_module(off, on)[0]), C.semantic_sites(on["snapshots"].get(C.PASS_NAME)))
    if sites is None or len(sites) != 1:
        return None, f"{len(sites or [])} copies"
    return sites[0]["auto"], sites[0]["reason"]


def _sweep_row(rec: C.Recorder, label: str, total: int, l2_bytes: int) -> dict:
    want = 4 if bypass_expected(total, l2_bytes) else None
    try:
        got, reason = _sweep_point(total, l2_bytes)
    except Exception as err:  # noqa: BLE001
        rec.error(f"sweep {label}: lower", C.describe_exception(err, 600))
        return {"footprint_bytes": total, "l2_bytes": l2_bytes, "auto": None, "expected": want, "error": C.describe_exception(err)}
    verdict = "bypass" if want else "no mode"
    rec.check(f"sweep {label}: {verdict}", got == want, want, got, reason or "")
    return {"footprint_bytes": total, "l2_bytes": l2_bytes, "auto": got, "expected": want, "reason": reason}


def run_sweeps(rec: C.Recorder) -> None:
    """Bypass threshold on the real profile: vary the footprint, then the capacity."""
    # A1: default 128 MiB L2 (bypass from 32 MiB), footprint across the threshold.
    rec.extra["sweep_footprint"] = [
        _sweep_row(rec, f"A1 footprint {mib:g} MiB", mib * MIB, C.DEFAULT_L2_BYTES) for mib in FOOTPRINT_SWEEP_MIB
    ]
    # A2: fixed 64 MiB stream, L2 capacity across the threshold (bypass while L2 <= 256 MiB).
    rec.extra["sweep_capacity"] = [
        _sweep_row(rec, f"A2 L2 {mib:g} MiB, 64 MiB stream", 64 * MIB, int(mib * MIB)) for mib in CAPACITY_SWEEP_MIB
    ]


def main() -> int:
    rec = C.Recorder("S2", "静态链路：语义 IR → 降低后 IR → AscendC 源码")
    args, only = C.parse_stage_args("S2", __doc__)
    C.use_repo_tilelang()
    names = C.select(all_names(), only)
    records = {}
    rec.extra["cases"] = records
    for index, name in enumerate(names):
        from cases import get_case

        run_case(rec, get_case(name), args.out_dir, arch_gate=index == 0, records=records)
    if "*" in only:
        run_sweeps(rec)
    rec.save(args.out_dir)
    return C.stage_exit_code(rec)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as err:  # noqa: BLE001 - keep the failure in the summary
        sys.exit(C.crash_report("S2", "静态链路：语义 IR → 降低后 IR → AscendC 源码", err))
