/*!
 * \file tl/ascend/transform/l2_cache_access_analysis.h
 * \brief GM access analysis feeding the AutoL2Cache policy.
 *
 * The analysis runs on semantic tl.tileop.ascend_copy calls, before
 * scheduling lowers them to DMA intrinsics. For every copy that crosses GM it
 * answers two questions: which reuse class the site belongs to, and a lower
 * bound on the bytes it transfers per launch. Every reuse verdict is a proof;
 * when a proof fails the site stays in an unproven class, which the policy
 * maps to the path default. The analysis never rewrites IR.
 */

#ifndef TVM_TL_ASCEND_TRANSFORM_L2_CACHE_ACCESS_ANALYSIS_H_
#define TVM_TL_ASCEND_TRANSFORM_L2_CACHE_ACCESS_ANALYSIS_H_

#include "ascend/op/oob_padding.h"
#include "ascend/transform/l2_cache_policy.h"
#include "transform/common/constr_visitor.h"

#include <tvm/tirx/stmt.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace tvm {
namespace tl {
namespace ascend {

using StorageSet = std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual>;

/*! \brief Annotation key of the L2 cache mode of an Ascend copy (an IntImm).
 *         The user sets it through T.copy, and AutoL2Cache sets it for a copy
 *         that has none. Lowering reads it; no other code needs to know which
 *         of the two wrote a value. */
constexpr const char *kL2CacheCtrlAnnotation = "l2_cache_ctrl";

/*! \brief One DMA copy whose source or destination is in GM. */
struct GMAccessSite {
  /*! \brief The original tl.tileop.ascend_copy call; the rewrite target. */
  Call call;
  size_t order = 0; /*!< Lexical order among GM access sites. */

  // ---- what is accessed ----------------------------------------------------
  Buffer buffer; /*!< GM-side buffer */
  Var storage;   /*!< buffer->data; sites are compared by storage */
  DMAPath path = DMAPath::kNone;
  bool is_load = false;
  bool explicit_ctrl = false; /*!< carries a user l2_cache_ctrl */
  /*! \brief UB->GM store issued while ascend_set_atomic is armed. */
  bool atomic = false;

  // ---- where it executes ---------------------------------------------------
  // Instance variables of the site, outermost first. loop_extents and
  // loop_steps are parallel to loop_vars, block_extents to block_vars.
  std::vector<Var> loop_vars;
  std::vector<Var> block_vars;
  std::vector<PrimExpr> loop_mins;
  std::vector<PrimExpr> loop_extents;
  std::vector<Optional<PrimExpr>> loop_steps;
  std::vector<PrimExpr> block_extents;
  bool in_while = false;
  bool conditional = false;
  // Resolved guards on the path to the site. A footprint is computed only when
  // every guard has a supported exact execution-domain interpretation.
  std::vector<PrimExpr> guards;
  bool guards_resolved = true;
  /*! \brief Loop ranges, binds and guards on the path to the site. */
  ConstrSet ctx;

  // ---- verdict -------------------------------------------------------------
  Array<Range> region; /*!< GM-side ranges with scalar cells inlined */
  bool region_resolved = false; /*!< false when an index reads unresolved state */
  // Inclusive lower and exclusive upper bounds in the underlying storage's bit
  // coordinates. Unlike region, these bounds include elem_offset and strides,
  // so different Buffer views of one storage can be compared conservatively.
  PrimExpr storage_min_bit;
  PrimExpr storage_end_bit;
  bool storage_range_resolved = false;
  // No two loop/block executions of this site overlap, even when another site
  // reuses the same bytes. total_bytes is then also a unique-footprint bound.
  bool self_exclusive = false;
  // All executions in different blocks are disjoint. Loop iterations may reuse.
  bool block_private = false;
  // A positive read-read overlap proof, not a failed disjointness proof.
  bool reuse_proven = false;
  // Reused bytes plus streaming bytes between the two reads; -1 when no such
  // interval is proven. Retention never uses launch-wide unrelated traffic.
  int64_t reuse_pressure_bytes = -1;
  // Lower bounds in bytes; -1 when unknown.
  int64_t bytes_per_exec = -1;
  int64_t total_bytes = -1;
  L2AccessClass cls = L2AccessClass::kUnknown;
  /*! \brief Why the site is not streaming, when it is not. */
  std::string note;
};

/*! \brief All GM access sites of one PrimFunc. */
struct L2AccessAnalysis {
  std::vector<GMAccessSite> sites;
  // Storages touched outside the modeled DMA copies: a scalar BufferLoad or
  // BufferStore on GM, including a GM operand of another call or a parallel VF.
  StorageSet unmodeled_storages;
  // Lower bound on unique bytes of all proven streaming loads in the launch.
  int64_t kernel_streaming_bytes = 0;
  // Per-storage lower bounds are combined without double-counting overlapping
  // reuse sites. This is used only to estimate cache pressure, not correctness.
  int64_t reused_working_set_bytes = 0;
  size_t proof_queries = 0;
  bool proof_budget_exhausted = false;

  /*! \brief Collect and classify every GM access site of \p func. */
  static L2AccessAnalysis Analyze(const PrimFunc &func);
};

} // namespace ascend
} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_TRANSFORM_L2_CACHE_ACCESS_ANALYSIS_H_
