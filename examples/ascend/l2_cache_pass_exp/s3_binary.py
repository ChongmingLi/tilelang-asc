"""S3: from the AscendC source to the device binary (bisheng, no NPU).

The JIT adapter builds the device code with
``tilelang.contrib.bisheng.compile_ascend(source, "aibin")``. This stage does
the same for every source of S2 and fingerprints the ELF, which closes the
last link that can be checked without running anything:

* a source that differs from the pass-off source must give a different binary,
  otherwise the operand was lost between the C++ text and the instructions;
* a source identical to the pass-off source should give an identical binary.

The ELFs are kept under ``<out-dir>/bin`` for disassembly on the server.

    python examples/ascend/l2_cache_pass_exp/s3_binary.py --out-dir l2_cache_pass_exp_out
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
from cases import all_names  # noqa: E402


def _source(case, variant: str, out_dir: Path) -> str | None:
    """The S2 source of one variant, lowered again when S2 did not save it."""
    path = out_dir / "sources" / case.name / f"{variant}.asc"
    if path.exists():
        return path.read_text(encoding="utf-8")
    try:
        return C.lower_with_trace(case.build(), C.variant_config(variant, case.l2))["artifact"].kernel_source
    except Exception:  # noqa: BLE001 - reported by the caller as a missing source
        return None


def run_case(rec: C.Recorder, case, out_dir: Path, table: dict) -> None:
    name = case.name
    row = {}
    table[name] = row
    binaries = {}
    for variant in C.VARIANTS:
        source = _source(case, variant, out_dir)
        if source is None:
            rec.error(f"{name}: source of the {variant} variant", "S2 did not save it and lowering it here failed")
            return
        try:
            binary = C.device_binary(source, path=out_dir / "bin" / f"{name}.{variant}.aibin")
        except Exception as err:  # noqa: BLE001
            rec.error(f"{name}: bisheng build [{variant}]", C.describe_exception(err, 600))
            return
        binaries[variant] = binary["sha256"]
        row[variant] = {"sha256": binary["sha256"], "bytes": binary["bytes"], "source_sha256": _sha(source)}
    rec.extra["cases"] = table

    for variant in ("on", "exp"):
        same_source = row[variant]["source_sha256"] == row["off"]["source_sha256"]
        same_binary = binaries[variant] == binaries["off"]
        if same_source:
            if same_binary:
                status, note = C.STATUS_OK, "same source, same binary"
            else:
                status, note = C.STATUS_WARN, "same source but a different binary; compare the ELFs in bin/ before trusting the hashes"
            rec.add(
                f"{name}: binary of the {variant} variant",
                status,
                expected="same as pass-off",
                actual={"same_binary": same_binary},
                note=note,
            )
        else:
            rec.check(
                f"{name}: binary of the {variant} variant differs from pass-off",
                not same_binary,
                "different binary",
                {"same_binary": same_binary},
                "the source differs but the device code does not",
            )


def _sha(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    rec = C.Recorder("S3", "设备二进制：AscendC 源码 → bisheng → 设备 ELF")
    args, only = C.parse_stage_args("S3", __doc__)
    C.use_repo_tilelang()
    from cases import get_case

    names = C.select(all_names(), only)
    table = {}
    rec.extra["cases"] = table
    for name in names:
        run_case(rec, get_case(name), args.out_dir, table)

    # Control: building the same source twice must give the same hash, or the
    # comparisons above say nothing.
    if names:
        source = _source(get_case(names[0]), "off", args.out_dir)
        if source is not None:
            try:
                first, second = C.device_binary(source), C.device_binary(source)
                rec.check("control: rebuilding a source gives the same binary", first["sha256"] == second["sha256"], first, second)
            except Exception as err:  # noqa: BLE001
                rec.error("control: rebuilding a source", C.describe_exception(err, 600))
    rec.save(args.out_dir)
    return C.stage_exit_code(rec)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as err:  # noqa: BLE001 - keep the failure in the summary
        sys.exit(C.crash_report("S3", "设备二进制：AscendC 源码 → bisheng → 设备 ELF", err))
