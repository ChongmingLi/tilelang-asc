from __future__ import annotations

import logging

from tvm import IRModule, s_tir, tirx
from tvm.target import Target

import tilelang
from tilelang.backend.pass_pipeline import PassPipeline
from tilelang.backend.pass_pipeline.pipeline_utils import (
    LayoutVisual,
    allow_global_thread_synchronization,
    allow_vectorize,
    should_disable_shared_memory_reuse,
    should_enable_race_check,
    should_force_let_inline,
)

from . import transform as ascend_transform
from .target import target_is_pto
from .transform.cross_core_ring import has_cross_core_rings, lower_cross_core_rings
from .transform.distributed import (
    AUTO_SYNC,
    has_any_sync_op,
    has_buffer_alias_map,
    has_manual_sync_ops,
    has_manual_sync_or_core_blocks,
    has_progress_handoff,
    lower_distributed_regions,
    mark_distributed,
    preserves_order,
    strip_progress_handoffs,
)
from .transform.explicit_core_sync import restore_explicit_core_roots, split_explicit_core_roots

_MERGE_UB_ALIGNMENT = 32


def allow_autoschedule(pass_ctx=None) -> bool:
    """Whether the Ascend auto-scheduler should run for this pass context.

    Ascend-owned: TL_ENABLE_AUTO_SCHEDULE only exists when the Ascend backend is
    compiled in, so this does not belong on the backend-neutral
    pipeline_utils surface. AutoSchedule schedules Ascend per-core tasks, so
    disabling it leaves the kernel unscheduled rather than handing it to another
    scheduler.
    """
    if pass_ctx is None:
        pass_ctx = tilelang.transform.get_pass_context()
    return pass_ctx.config.get(tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE, True)


def get_ascend_sync_mode(pass_ctx=None) -> str:
    """Resolve effective Ascend sync mode: 'auto', 'sync_only', or 'manual'."""
    if pass_ctx is None:
        pass_ctx = tilelang.transform.get_pass_context()
    explicit_mode = pass_ctx.config.get(tilelang.PassConfigKey.TL_ASCEND_SYNC_MODE, None)
    if explicit_mode is not None:
        mode = str(explicit_mode)
        if mode not in {"auto", "sync_only", "manual"}:
            raise ValueError(f"Unsupported tl.ascend_sync_mode={mode!r}; expected 'auto', 'sync_only', or 'manual'")
        return mode
    return "auto" if allow_autoschedule(pass_ctx=pass_ctx) else "manual"


def AscendPassPipelineBody(mod: IRModule, target: Target) -> IRModule:
    mod = tirx.transform.BindTarget(target)(mod)
    # Materialize the target-neutral kernel-launch nest emitted by T.Kernel.
    # Ascend's NPU launch is a real 1-D blockIdx.x core grid, so the grid loop
    # becomes a thread_extent AttrStmt; there is no threadIdx at kernel scope,
    # so the `tx/ty/tz = tl.launch_thread_idx(...)` placeholders are dropped.
    # Thread domains only exist inside T.SimtVF, which emits its own thread
    # scopes below the launch nest. `cthread` is Ascend's sub-block-id launch
    # dimension, emitted by T.MixedKernel and read back by the Ascend codegen.
    mod = tilelang.transform.MaterializeKernelLaunch(
        lower_grid_binding=True,
        lower_thread_binding=False,
        default_threads=None,
        unsupported_annotations=["cluster_dims"],
        launch_dim_tags=["cthread"],
    )(mod)
    pass_ctx = tilelang.transform.get_pass_context()
    sync_mode = get_ascend_sync_mode(pass_ctx=pass_ctx)
    disable_reuse = should_disable_shared_memory_reuse(pass_ctx=pass_ctx)

    if should_force_let_inline(pass_ctx=pass_ctx):
        mod = tilelang.transform.LetInline()(mod)
    mod = tilelang.transform.AddWrapperForSingleBufStore()(mod)
    mod = tilelang.transform.LegalizeNegativeIndex()(mod)
    mod = mark_distributed(mod)
    # Preserve CommRW ordering and MC2 task dependencies. Unrelated local
    # PrimFuncs in the same module can still use automatic scheduling.
    has_ordered = any(preserves_order(func) for func in mod.functions.values() if isinstance(func, tirx.PrimFunc))
    if has_ordered and target_is_pto(target):
        raise ValueError("Ascend distributed kernels only support the AscendC pass pipeline")
    if should_enable_race_check(pass_ctx=pass_ctx):
        mod = tilelang.transform.VerifyParallelLoop()(mod)
    mod = tilelang.transform.InjectAssumes()(mod)
    # PTO functions normalize VMI allocation markers onto the owning
    # allocations and lower ordinary VMI memory descriptors while the early
    # unroll still sees them.  The default mutator-with-analyzer supplies the
    # enclosing If/loop facts used by the descriptor proof; InjectAssumes only
    # contributes explicit assumption facts.  VerifyBufferInit and scheduling
    # both consume the descriptor produced here.
    if target_is_pto(target):
        mod = ascend_transform.NormalizePTOAllocMarkers()(mod)
        mod = ascend_transform.LegalizePTOVMIMemoryAccess()(mod)
    # Expand AIV-side dual copies before layout, OOB, and scheduling passes.
    # Reuse an enclosing cthread sid from an explicit T.Vector block; an
    # auto-scheduled mixed T.Kernel gets one synthesized before its core
    # sections are materialized. L0C->UB remains a hardware dual-destination
    # copy on AIC.
    mod = ascend_transform.RewriteDualCopy()(mod)
    # MODE_MERGING preserves inactive destination lanes, so it is a
    # read-modify-write operation rather than a pure value expression. Expose
    # the destination as an rw access before scheduling and dependency analysis.
    mod = ascend_transform.LegalizeSimdMerging()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.CanonicalizeLegacyReducer()(mod)
    mod = tilelang.transform.VerifyReducerEpoch()(mod)
    mod = tilelang.transform.VerifyBufferInit()(mod)

    # Materialize only user-requested explicit unrolls outside VF blocks so
    # LayoutInference and AutoSchedule can consume the expanded operations.
    mod = ascend_transform.UnrollLoopSkipVF()(mod)
    mod = tilelang.transform.Simplify()(mod)

    mod = ascend_transform.AscendLayoutInference()(mod)
    mod = tilelang.transform.ReducerPlanAndMaterialize()(mod)
    LayoutVisual(mod)
    mod = ascend_transform.NormalizeAscendFractalStorage()(mod)

    # Rewrite UB->L1 copies into NZ buffers as scatter+post_copy, using the NZ
    # layouts just inferred. Must run before AutoSchedule so it can schedule the
    # emitted ops.
    mod = ascend_transform.InsertNd2Nz()(mod)

    # Run VFChecker after InsertNd2Nz: the UB->L1 copies it would otherwise
    # reject (e.g. casting copies) are by now rewritten into a SIMD_VF scatter.
    tilelang.ascend.analysis.VFChecker()(mod)

    # Clamp DMA copy OOB tails and emit GM->L1 padding as semantic T.fill ops so
    # AutoSchedule sees each fill's exact L1 write region. LowerTileOp converts
    # them to ascend_fill_l1 after scheduling, which codegen emits as
    # asc_fill_l1. Must run before AutoSchedule.
    mod = ascend_transform.AscendInsertOOBPadding()(mod)

    # Lower declarative T.CrossCoreRing channels into balanced Mode-4 flags
    # after layouts/unrolling/nd2nz are finalized and before Sync-Only.
    ring_names = {
        gvar.name_hint
        for gvar, func in mod.functions.items()
        if isinstance(func, tirx.PrimFunc) and has_cross_core_rings(func)
    }
    if ring_names:
        mod = lower_cross_core_rings(mod)

    auto_sync_names: set[str] = set()
    if sync_mode != "manual":
        full_names: set[str] = set()
        for gvar, func in mod.functions.items():
            if not isinstance(func, tirx.PrimFunc):
                continue
            if sync_mode == "sync_only":
                if not has_manual_sync_ops(func):
                    auto_sync_names.add(gvar.name_hint)
            elif gvar.name_hint in ring_names:
                if not has_manual_sync_ops(func):
                    auto_sync_names.add(gvar.name_hint)
            elif preserves_order(func):
                # Default "auto" mode: distributed kernels without explicit
                # manual sync flags or core-partition blocks use Sync-Only;
                # kernels with manual flags silently fall back to manual mode.
                if not has_manual_sync_or_core_blocks(func):
                    auto_sync_names.add(gvar.name_hint)
            else:
                full_names.add(gvar.name_hint)

        if full_names:
            full_only = len(full_names) == len(mod.functions)
            sched = mod if full_only else IRModule({gv: f for gv, f in mod.functions.items() if gv.name_hint in full_names})
            sched = ascend_transform.NormalizeControlFlowForSchedule()(sched)
            sched = ascend_transform.NormalizeConflictHints()(sched)
            sched = ascend_transform.MaterializeScheduleUnits()(sched)
            sched = ascend_transform.AssignCore()(sched)
            sched = ascend_transform.AnnotateMultiBufferEligible()(sched)
            sched = ascend_transform.EstimateLatency()(sched)
            sched = ascend_transform.AutoSchedule()(sched)
            sched = ascend_transform.PrepareMultiBuffer()(sched)
            sched = ascend_transform.ResolveCore()(sched)
            sched = ascend_transform.InsertSync()(sched)
            sched = ascend_transform.MaterializeMultiBuffer()(sched)
            sched = ascend_transform.LowerScheduledTIR()(sched)
            sched = ascend_transform.RestoreWhileLoops()(sched)
            if full_only:
                mod = sched
            else:
                mod.update(sched)

        if auto_sync_names:
            sync_only_all = len(auto_sync_names) == len(mod.functions)
            sync_mod = mod if sync_only_all else IRModule({gv: f for gv, f in mod.functions.items() if gv.name_hint in auto_sync_names})
            # Snapshot the manual form so a kernel whose synchronization is
            # entirely removed by Sync-Only can be restored below.
            manual_snapshot = {
                gv.name_hint: f
                for gv, f in sync_mod.functions.items()
                if isinstance(f, tirx.PrimFunc)
            }
            sync_mod = strip_progress_handoffs(sync_mod)
            sync_mod = split_explicit_core_roots(sync_mod)
            sync_mod = ascend_transform.NormalizeControlFlowForSchedule()(sync_mod)
            sync_mod = ascend_transform.NormalizeConflictHints()(sync_mod)
            sync_mod = ascend_transform.MaterializeScheduleUnits()(sync_mod)
            sync_mod = ascend_transform.AssignCore()(sync_mod)
            sync_mod = ascend_transform.FreezeScheduleOrder()(sync_mod)
            sync_mod = ascend_transform.PrepareMultiBuffer()(sync_mod)
            sync_mod = ascend_transform.ResolveCore()(sync_mod)
            sync_mod = ascend_transform.InsertSync()(sync_mod)
            sync_mod = ascend_transform.MaterializeMultiBuffer()(sync_mod)
            sync_mod = ascend_transform.LowerScheduledTIR()(sync_mod)
            sync_mod = ascend_transform.RestoreWhileLoops()(sync_mod)
            sync_mod = restore_explicit_core_roots(sync_mod)

            # Safety net: Sync-Only strips the progress handoff and disables the
            # device-template copy (TL_V3_SYNC_MANAGED) on the assumption that
            # InsertSync re-creates an acquire edge.  A window-scope poll with no
            # local consumer produces no dependency, so InsertSync inserts
            # nothing and the kernel loses every synchronization instruction
            # (observed with examples/ascend/distributed_v3/ub_ctp_lanes.py,
            # which then hangs on hardware).  Restore the manual form instead of
            # silently emitting an unsynchronized kernel.
            reverted = set()
            for gv, func in sync_mod.functions.items():
                if not isinstance(func, tirx.PrimFunc):
                    continue
                original = manual_snapshot.get(gv.name_hint)
                if original is None:
                    continue
                if has_progress_handoff(original) and not has_any_sync_op(func):
                    reverted.add(gv.name_hint)
            for name in sorted(reverted):
                gvar = next(gv for gv in sync_mod.functions if gv.name_hint == name)
                sync_mod.update({gvar: manual_snapshot[name]})
                auto_sync_names.discard(name)
                logging.getLogger(__name__).warning(
                    "LocalPipeSync: kernel %s lost all synchronization under "
                    "tl.ascend_sync_mode; falling back to its manual form", name
                )

            if sync_only_all:
                mod = sync_mod
            else:
                mod.update(sync_mod)

    mod = lower_distributed_regions(mod)
    mod = tilelang.transform.Simplify()(mod)

    mod = ascend_transform.NormalizeBufferVersion()(mod)
    # The PTO target splits here: the formal PTO Parallel pipeline runs
    # Verify -> Legalize -> Vectorize (Legalize is currently a pass-through
    # placeholder). The AscendC SIMD_VF lowering only
    # handles the AscendC target and must not see PTO regions.
    if target_is_pto(target):
        mod = ascend_transform.VerifyParallelToPTO()(mod)
        mod = ascend_transform.LegalizeParallelToPTO()(mod)
        mod = ascend_transform.VectorizeParallelToPTO()(mod)
    else:
        mod = ascend_transform.AscendSimdVFLowerParallel()(mod)
    mod = ascend_transform.AscendLowerTileOp()(mod)
    mod = tilelang.transform.VerifyReducerConsumed()(mod)

    mod = tilelang.transform.DecoupleTypeCast()(mod)
    mod = tilelang.transform.LegalizeVectorizedLoop()(mod)
    mod = tilelang.transform.LegalizeSafeMemoryAccess()(mod)
    mod = tilelang.transform.LowerAccessPtr()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.HoistNonRestrictParams()(mod)

    mod = tilelang.transform.HoistGlobalBufferAllocations()(mod)
    mod = tilelang.transform.LowerOpaqueBlock()(mod)
    # Block lowering preserves the VMI allocation-kind carriers but
    # materializes each allocation before them.  Import matches carriers to
    # the final AllocBuffers by data Var identity and consumes them.
    if target_is_pto(target):
        mod = ascend_transform.ImportPTOAllocMarkers()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = ascend_transform.RewriteAscendBufferVersionLayout()(mod)
    mod = tirx.transform.NarrowDataType(32)(mod)
    mod = tilelang.transform.FlattenBuffer()(mod)
    mod = tilelang.transform.ConfigIndexBitwidth()(mod)
    mod = tirx.transform.Simplify()(mod)
    mod = tilelang.transform.VectorizeLoop(enable_vectorize=allow_vectorize(pass_ctx=pass_ctx))(mod)

    # Retype packed 4-bit float (float4_e2m1fn) storage into the 1-byte
    # packed-pair form (float4_e2m1fnx2) and halve fp4 offsets/indices, so
    # codegen only ever sees a valid 1-byte fp4 element. Must run after the
    # access_ptr/copy offsets are materialized and before MergeUBAllocations.
    mod = ascend_transform.RewriteFp4ToFp4x2()(mod)

    mod = tilelang.transform.LoopUnswitching()(mod)
    mod = tilelang.transform.UnrollLoop()(mod)
    mod = s_tir.transform.RenormalizeSplitPattern()(mod)
    mod = tirx.transform.Simplify()(mod)
    mod = ascend_transform.AscendRemoveNoOp()(mod)
    mod = s_tir.transform.HoistIfThenElse().passes[0](mod)
    mod = tirx.transform.Simplify()(mod)
    mod = ascend_transform.AscendRemoveNoOp()(mod)

    mod = tirx.transform.VerifyMemory()(mod)
    mod = tirx.transform.AnnotateEntryFunc()(mod)
    mod = s_tir.transform.InferFragment()(mod)
    mod = tilelang.transform.LowerThreadAllreduce()(mod)

    if allow_global_thread_synchronization(pass_ctx=pass_ctx):
        mod = ascend_transform.AscendThreadSync("global")(mod)
    mod = tilelang.transform.AnnotateDeviceRegions()(mod)
    mod = ascend_transform.MarkScalarDcacheBypass()(mod)
    mod = tilelang.transform.SplitHostDevice()(mod)
    mod = tilelang.transform.AnnotateReadOnlyParams()(mod)

    if auto_sync_names:
        auto_sync_device_names = auto_sync_names | {f"{name}_kernel" for name in auto_sync_names}
        updated = {}
        for gv, func in mod.functions.items():
            if isinstance(func, tirx.PrimFunc) and gv.name_hint in auto_sync_device_names:
                updated[gv] = func.with_attr(AUTO_SYNC, 1)
        if updated:
            mod.update(IRModule(updated))

    manual_funcs = IRModule({gv: f for gv, f in mod.functions.items() if isinstance(f, tirx.PrimFunc) and not has_buffer_alias_map(f)})
    if len(manual_funcs.functions) > 0:
        mod.update(ascend_transform.InferBufferAliases()(manual_funcs))
    mod = ascend_transform.MergeUBAllocations(
        align_bytes=_MERGE_UB_ALIGNMENT,
        disable_reuse=disable_reuse,
    )(mod)

    # Normalize each hard_event into its 8-slot flag namespace: compact sparse
    # out-of-range flag_ids when they fit, or spill excess blocks to the shared
    # get_buf/rls_buf mutex pool (knapsack) when capacity is exceeded.
    mod = ascend_transform.RewriteFlagToBuf()(mod)

    mod = ascend_transform.AscendThreadSync("shared")(mod)
    mod = ascend_transform.AscendThreadSync("shared.dyn")(mod)
    mod = tilelang.transform.MergeIfStmt()(mod)
    mod = tilelang.transform.MakePackedAPI()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.LowerDeviceKernelLaunch()(mod)
    # Verify PTO requirements on the final device TIR before code generation.
    # The current check proves masked-store destination alignment after all
    # layout and UB address rewrites.
    if target_is_pto(target):
        mod = ascend_transform.VerifyPTOCodegenLegality()(mod)
    return mod


ascend_pipeline = PassPipeline("ascend", AscendPassPipelineBody)
