/*!
 * \file tl/ascend/transform/l2_cache_access_analysis.h
 * \brief GM access analysis feeding the AutoL2Cache policy.
 *
 * The collector runs on semantic tl.tileop.ascend_copy calls, before
 * scheduling lowers them to DMA intrinsics. Every reuse verdict is a proof:
 * when a proof fails the site stays in an unproven class, which the policy
 * maps to the path default.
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

/*! \brief Whether a region index can be reasoned about. */
enum class L2IndexKind {
  kConstant,   /*!< region depends on no loop or block variable */
  kAnalyzable, /*!< region is arithmetic over known variables */
  kOpaque,     /*!< region reads state the analysis cannot resolve */
};

/*! \brief One DMA copy whose source or destination is in GM. */
struct GMAccessSite {
  /*! \brief The original tl.tileop.ascend_copy call. */
  Call call;
  Buffer buffer; /*!< GM-side buffer */
  Var storage;   /*!< buffer->data; sites are compared by storage */
  DMAPath path = DMAPath::kNone;
  bool is_load = false;
  bool is_store = false;
  bool explicit_ctrl = false;
  /*! \brief UB->GM store issued while ascend_set_atomic is armed. */
  bool atomic = false;

  Array<Range> region; /*!< GM-side ranges with scalar cells inlined */
  L2IndexKind index_kind = L2IndexKind::kOpaque;
  bool in_while = false;
  // Enclosed by an if: the number of executions is unknown, so the footprint
  // has no lower bound.
  bool conditional = false;
  // Instance variables of the site, outermost first. loop_extents and
  // loop_steps are parallel to loop_vars, block_extents to block_vars.
  std::vector<Var> loop_vars;
  std::vector<Var> block_vars;
  std::vector<PrimExpr> loop_extents;
  std::vector<Optional<PrimExpr>> loop_steps;
  std::vector<PrimExpr> block_extents;
  // Lower bounds; -1 when unknown.
  int64_t bytes_per_exec = -1;
  int64_t total_bytes = -1;
  /*! \brief Loop ranges and guards on the path to the site. */
  ConstrSet ctx;
  L2AccessClass cls = L2AccessClass::kUnknown;
  /*! \brief Why the site is not streaming, when it is not. */
  std::string note;
};

/*! \brief All GM access sites of one PrimFunc. */
struct L2AccessAnalysis {
  std::vector<GMAccessSite> sites;
  // Storages touched outside the modeled DMA copies: scalar BufferLoad or
  // BufferStore on GM, or a GM operand of another call.
  std::unordered_set<const VarNode *> unmodeled_storages;

  /*! \brief Collect and classify every GM access site of \p func. */
  static L2AccessAnalysis Analyze(const PrimFunc &func);
};

} // namespace ascend
} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_TRANSFORM_L2_CACHE_ACCESS_ANALYSIS_H_
