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
  std::vector<PrimExpr> loop_extents;
  std::vector<Optional<PrimExpr>> loop_steps;
  std::vector<PrimExpr> block_extents;
  bool in_while = false;
  // Enclosed by an if: the number of executions is unknown, so the footprint
  // has no lower bound.
  bool conditional = false;
  /*! \brief Loop ranges, binds and guards on the path to the site. */
  ConstrSet ctx;

  // ---- verdict -------------------------------------------------------------
  Array<Range> region; /*!< GM-side ranges with scalar cells inlined */
  bool region_resolved = false; /*!< false when an index reads unresolved state */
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
  // BufferStore on GM, including a GM operand of another call.
  StorageSet unmodeled_storages;

  /*! \brief Collect and classify every GM access site of \p func. */
  static L2AccessAnalysis Analyze(const PrimFunc &func);
};

} // namespace ascend
} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_TRANSFORM_L2_CACHE_ACCESS_ANALYSIS_H_
