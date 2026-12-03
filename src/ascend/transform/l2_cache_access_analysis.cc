/*!
 * \file tl/ascend/transform/l2_cache_access_analysis.cc
 * \brief GM access analysis feeding the AutoL2Cache policy.
 */

#include "ascend/transform/l2_cache_access_analysis.h"

#include "ascend/op/builtin.h"
#include "ascend/op/copy.h"
#include "op/utils.h"
#include "transform/common/int64_promoter.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ir/cast.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {
namespace ascend {

using namespace tirx;

namespace {

constexpr unsigned kProverRLimit = 50000;

/*! \brief A single-cell buffer in scope local or local.var. */
bool IsScalarBuffer(const Buffer &buffer) {
  if (buffer.scope() != "local" && buffer.scope() != "local.var") {
    return false;
  }
  if (!buffer->dtype.is_scalar() || buffer->shape.empty()) {
    return false;
  }
  for (const PrimExpr &dim : buffer->shape) {
    const int64_t *size = as_const_int(dim);
    if (size == nullptr || *size != 1) {
      return false;
    }
  }
  return true;
}

/*!
 * \brief Whether \p expr contains a float-typed node.
 *
 * The Z3 prover aborts the process on such a node instead of reporting an
 * unproved result, so callers must not hand one to it.
 */
bool HasFloatNode(const PrimExpr &expr) {
  bool has_float = false;
  PostOrderVisit(expr, [&](const ObjectRef &node) {
    if (const auto *prim = node.as<PrimExprNode>()) {
      has_float = has_float || prim->dtype.is_float();
    }
  });
  return has_float;
}

/*! \brief Lower bound of \p expr under the facts in \p ana, or -1 when no
 *         positive lower bound is known. */
int64_t LowerBound(const PrimExpr &expr, arith::Analyzer *ana) {
  if (const int64_t *value = as_const_int(expr)) {
    return *value;
  }
  arith::ConstIntBound bound = ana->const_int_bound(expr);
  return bound->min_value > 0 ? bound->min_value : -1;
}

/*! \brief Multiply two lower bounds, propagating -1 and saturating. */
int64_t SaturatingMul(int64_t a, int64_t b) {
  if (a < 0 || b < 0) {
    return -1;
  }
  if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) {
    return std::numeric_limits<int64_t>::max();
  }
  return a * b;
}

int64_t TripCountLowerBound(const PrimExpr &extent,
                            const Optional<PrimExpr> &step,
                            arith::Analyzer *ana) {
  const int64_t trips = LowerBound(extent, ana);
  if (trips < 0) {
    return -1;
  }
  int64_t stride = 1;
  if (step.defined()) {
    const int64_t *value = as_const_int(step.value());
    if (value == nullptr || *value <= 0) {
      return -1;
    }
    stride = *value;
  }
  return trips / stride + (trips % stride != 0);
}

/*!
 * \brief Try to prove that two region instances never share an element.
 *
 * Modeled on RegionsMayConflict in auto_schedule/dependency_analysis.cc: both
 * constraint sets are replayed in one analyzer and only a proof counts.
 *
 * \param a_sub Rename of the first instance's variables, empty to share every
 *        variable with the second instance.
 * \param b_sub Rename of the second instance's variables.
 * \param differ Variables known to differ between the two instances.
 */
bool ProveRegionsDisjoint(const Array<Range> &a, const ConstrSet &a_ctx,
                          const Map<Var, PrimExpr> &a_sub,
                          const Array<Range> &b, const ConstrSet &b_ctx,
                          const Map<Var, PrimExpr> &b_sub,
                          const std::vector<Var> &differ) {
  if (a.size() != b.size() || a.empty()) {
    return false;
  }
  Map<Var, PrimExpr> a_rename = a_sub;
  Map<Var, PrimExpr> b_rename = b_sub;
  arith::Analyzer ana;
  ana.z3_prover.SetRLimit(kProverRLimit);
  ConstrSet a_local =
      a_rename.empty() ? a_ctx : a_ctx.RenameFrom("_l2a", a_rename);
  ConstrSet b_local =
      b_rename.empty() ? b_ctx : b_ctx.RenameFrom("_l2b", b_rename);
  ConstrSet instance_ctx;
  if (!differ.empty()) {
    PrimExpr different = Bool(false);
    for (const Var &var : differ) {
      different =
          different || (Substitute(var, a_rename) != Substitute(var, b_rename));
    }
    instance_ctx.AddConstr(different);
  }
  instance_ctx.Merge(a_local).Merge(b_local).Populate(ana);

  Int64Promoter promoter;
  // Widen before forming endpoints: casting a whole int32 expression hides
  // min/max tail bounds from the arithmetic simplifier.
  auto widen = [&promoter](const PrimExpr &expr,
                           const Map<Var, PrimExpr> &subs) {
    return cast(DataType::Int(64), promoter(Substitute(expr, subs)));
  };
  PrimExpr any_dim_disjoint = Bool(false);
  for (size_t i = 0; i < a.size(); ++i) {
    PrimExpr a_min = widen(a[i]->min, a_rename);
    PrimExpr a_extent = widen(a[i]->extent, a_rename);
    PrimExpr b_min = widen(b[i]->min, b_rename);
    PrimExpr b_extent = widen(b[i]->extent, b_rename);
    any_dim_disjoint = any_dim_disjoint || (a_extent <= 0) || (b_extent <= 0) ||
                       (a_min + a_extent <= b_min) ||
                       (b_min + b_extent <= a_min);
  }
  any_dim_disjoint = ana.Simplify(any_dim_disjoint);
  if (ana.CanProve(any_dim_disjoint)) {
    return true;
  }
  if (HasFloatNode(any_dim_disjoint)) {
    return false;
  }
  return ana.z3_prover.CanProve(any_dim_disjoint);
}

/*!
 * \brief Try to prove that two executions of \p site that differ in \p differ
 *        touch disjoint elements. The other instance variables are free.
 */
bool ProveSelfDisjoint(const GMAccessSite &site,
                       const std::vector<Var> &differ) {
  Map<Var, PrimExpr> a_sub, b_sub;
  auto rename = [&](const Var &var) {
    a_sub.Set(var, var.copy_with_suffix("_l2a"));
    b_sub.Set(var, var.copy_with_suffix("_l2b"));
  };
  for (const Var &var : site.loop_vars) {
    rename(var);
  }
  for (const Var &var : site.block_vars) {
    rename(var);
  }
  return ProveRegionsDisjoint(site.region, site.ctx, a_sub, site.region,
                              site.ctx, b_sub, differ);
}

/*!
 * \brief Try to prove that \p a and \p b touch disjoint elements in any pair
 *        of iterations.
 */
bool ProveSitesDisjoint(const GMAccessSite &a, const GMAccessSite &b) {
  // Distinct logical buffers on one storage (T.view / T.reshape) may use
  // different index spaces, so their regions are not comparable.
  if (!a.buffer.same_as(b.buffer) || a.index_kind == L2IndexKind::kOpaque ||
      b.index_kind == L2IndexKind::kOpaque) {
    return false;
  }
  Map<Var, PrimExpr> no_rename;
  return ProveRegionsDisjoint(a.region, a.ctx, no_rename, b.region, b.ctx,
                              no_rename, {});
}

/*! \brief Scalar cells stored somewhere inside each loop statement. */
using LoopStoreMap =
    std::unordered_map<const Object *, std::unordered_set<const VarNode *>>;

/*! \brief Record, per loop, the scalar cells stored anywhere in its body. */
class LoopCarriedStoreCollector : public StmtExprVisitor {
public:
  static LoopStoreMap Collect(const Stmt &body) {
    LoopCarriedStoreCollector collector;
    collector(body);
    return std::move(collector.stored_in_loop_);
  }

private:
  template <typename LoopNode> void VisitLoop(const LoopNode *op) {
    loops_.push_back(op);
    StmtExprVisitor::VisitStmt_(op);
    loops_.pop_back();
  }
  void VisitStmt_(const ForNode *op) override { VisitLoop(op); }
  void VisitStmt_(const WhileNode *op) override { VisitLoop(op); }
  void VisitStmt_(const BufferStoreNode *op) override {
    if (IsScalarBuffer(op->buffer)) {
      for (const Object *loop : loops_) {
        stored_in_loop_[loop].insert(op->buffer->data.get());
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  std::vector<const Object *> loops_;
  LoopStoreMap stored_in_loop_;
};

/*! \brief Last value stored into a scalar cell, and the number of loops that
 *         enclosed the store. */
struct ScalarValue {
  std::optional<PrimExpr> value; // nullopt: unknown
  size_t depth = 0;
};

using ScalarMap = std::unordered_map<const VarNode *, ScalarValue>;

struct LoopFrame {
  const Object *node;
  Optional<Var> var;         // undefined for a while loop
  Optional<PrimExpr> extent; // undefined for a while loop
  Optional<PrimExpr> step;
  bool is_while = false;
};

struct BlockFrame {
  Var var;
  PrimExpr extent;
};

/*!
 * \brief Collect every GM access site of a kernel and classify its reuse.
 *
 * Scalar cells (T.alloc_var) feeding a region index are inlined along the
 * lexical path. A value is only trusted when the analysis can show it is the
 * same in every iteration that reaches the site; otherwise the index is
 * opaque and the site keeps its path default.
 */
class GMAccessCollector : public ConstrVisitor {
public:
  GMAccessCollector(const LoopStoreMap &stored_in_loop,
                    const Array<Var> &params)
      : stored_in_loop_(stored_in_loop) {
    for (const Var &param : params) {
      known_vars_.insert(param.get());
    }
  }

  L2AccessAnalysis Run(const Stmt &body) {
    (*this)(body);
    ComputeFootprints();
    Classify();
    return std::move(analysis_);
  }

private:
  using Base = StmtExprVisitor;

  // ---- loops and blocks ---------------------------------------------------

  void VisitStmt_(const ForNode *op) override {
    LoopFrame frame;
    frame.node = op;
    frame.var = op->loop_var;
    frame.extent = op->extent;
    frame.step = op->step;
    frames_.push_back(frame);
    known_vars_.insert(op->loop_var.get());
    ConstrVisitor::VisitStmt_(op);
    known_vars_.erase(op->loop_var.get());
    frames_.pop_back();
  }

  void VisitStmt_(const WhileNode *op) override {
    LoopFrame frame;
    frame.node = op;
    frame.is_while = true;
    frames_.push_back(frame);
    ConstrVisitor::VisitStmt_(op);
    frames_.pop_back();
  }

  void VisitStmt_(const AttrStmtNode *op) override {
    const bool is_block = op->attr_key == tirx::attr::thread_extent;
    if (is_block) {
      IterVar iv = Downcast<IterVar>(op->node);
      block_frames_.push_back(BlockFrame{iv->var, op->value});
      known_vars_.insert(iv->var.get());
    }
    ConstrVisitor::VisitStmt_(op);
    if (is_block) {
      known_vars_.erase(block_frames_.back().var.get());
      block_frames_.pop_back();
    }
  }

  void VisitStmt_(const SBlockNode *op) override {
    if (op->name_hint == "SIMT_VF" || op->name_hint == "SIMD_VF") {
      // Vector regions are lowered per thread rather than as DMA, but their
      // scalar stores still invalidate the tracked values.
      PostOrderVisit(op->body, [&](const ObjectRef &node) {
        const auto *store = node.as<BufferStoreNode>();
        if (store && IsScalarBuffer(store->buffer)) {
          scalars_[store->buffer->data.get()] =
              ScalarValue{std::nullopt, frames_.size()};
        }
      });
      return;
    }
    Base::VisitStmt_(op);
  }

  // ---- control flow and scalar state --------------------------------------

  void VisitStmt_(const IfThenElseNode *op) override {
    const ScalarMap before = scalars_;
    Base::VisitExpr(op->condition);
    ScalarMap then_map;
    {
      auto guard = MakeGuard(op->condition);
      ++conditional_depth_;
      Base::VisitStmt(op->then_case);
      --conditional_depth_;
      then_map = scalars_;
    }
    ScalarMap else_map = before;
    if (op->else_case) {
      auto guard = MakeGuard(Not(op->condition));
      ++conditional_depth_;
      Base::VisitStmt(op->else_case.value());
      --conditional_depth_;
      else_map = scalars_;
    }
    scalars_ = MergeBranches(before, then_map, else_map, op->condition);
  }

  static bool SameValue(const std::optional<PrimExpr> &a,
                        const std::optional<PrimExpr> &b) {
    if (a.has_value() != b.has_value()) {
      return false;
    }
    return !a.has_value() || ExprDeepEqual()(a.value(), b.value());
  }

  static ScalarValue Find(const ScalarMap &map, const VarNode *cell) {
    auto it = map.find(cell);
    return it == map.end() ? ScalarValue{} : it->second;
  }

  static std::optional<PrimExpr> MergeValues(const PrimExpr &cond,
                                             const std::optional<PrimExpr> &a,
                                             const std::optional<PrimExpr> &b) {
    if (!a.has_value() || !b.has_value()) {
      return std::nullopt;
    }
    if (ExprDeepEqual()(a.value(), b.value())) {
      return a;
    }
    return Select(cond, a.value(), b.value());
  }

  ScalarMap MergeBranches(const ScalarMap &before, const ScalarMap &then_map,
                          const ScalarMap &else_map, const PrimExpr &cond) {
    ScalarMap out = before;
    const size_t depth = frames_.size();
    for (const auto &[cell, then_entry] : then_map) {
      const ScalarValue before_entry = Find(before, cell);
      const ScalarValue else_entry = Find(else_map, cell);
      const bool then_changed =
          then_entry.depth != before_entry.depth ||
          !SameValue(then_entry.value, before_entry.value);
      const bool else_changed =
          else_entry.depth != before_entry.depth ||
          !SameValue(else_entry.value, before_entry.value);
      if (!then_changed && !else_changed) {
        continue;
      }
      if (then_changed && else_changed) {
        out[cell] = ScalarValue{
            MergeValues(cond, then_entry.value, else_entry.value), depth};
        continue;
      }
      // Exactly one branch stores the cell; the other keeps the value held on
      // entry. That entry value only describes this iteration when no loop
      // enclosing the current point stores the cell.
      if (HasLoopCarriedHazard(cell, before_entry.depth)) {
        out[cell] = ScalarValue{std::nullopt, depth};
        continue;
      }
      out[cell] = ScalarValue{
          then_changed
              ? MergeValues(cond, then_entry.value, before_entry.value)
              : MergeValues(cond, before_entry.value, else_entry.value),
          depth};
    }
    return out;
  }

  /*!
   * \brief Whether a loop that encloses the current point but not the store
   *        that produced \p cell's entry value also stores \p cell.
   *
   * The value read may then come from an earlier iteration, so the entry
   * value does not describe it.
   */
  bool HasLoopCarriedHazard(const VarNode *cell, size_t entry_depth) const {
    for (size_t i = entry_depth; i < frames_.size(); ++i) {
      auto it = stored_in_loop_.find(frames_[i].node);
      if (it != stored_in_loop_.end() && it->second.count(cell)) {
        return true;
      }
    }
    return false;
  }

  /*! \brief Inline the tracked scalar cells into an expression. */
  struct ScalarResolver : public ExprMutator {
    explicit ScalarResolver(GMAccessCollector *collector)
        : collector_(collector) {}

    PrimExpr VisitExpr_(const BufferLoadNode *op) override {
      PrimExpr load = ExprMutator::VisitExpr_(op);
      const VarNode *cell = op->buffer->data.get();
      auto it = collector_->scalars_.find(cell);
      if (!IsScalarBuffer(op->buffer) || it == collector_->scalars_.end() ||
          !it->second.value.has_value() ||
          collector_->HasLoopCarriedHazard(cell, it->second.depth)) {
        opaque_ = true;
        return load;
      }
      return it->second.value.value();
    }

    GMAccessCollector *collector_;
    bool opaque_ = false;
  };

  /*! \brief \p expr with scalar cells inlined, or nullopt when a read is
   *         not tracked or not iteration-invariant. */
  std::optional<PrimExpr> Resolve(const PrimExpr &expr) {
    ScalarResolver resolver(this);
    PrimExpr resolved = resolver(expr);
    if (resolver.opaque_) {
      return std::nullopt;
    }
    return resolved;
  }

  void VisitStmt_(const BufferStoreNode *op) override {
    const bool is_scalar = IsScalarBuffer(op->buffer);
    std::optional<PrimExpr> resolved =
        is_scalar ? Resolve(op->value) : std::nullopt;
    Base::VisitStmt_(op);
    if (IsGlobalBuffer(op->buffer)) {
      analysis_.unmodeled_storages.insert(op->buffer->data.get());
    }
    if (is_scalar) {
      scalars_[op->buffer->data.get()] = ScalarValue{resolved, frames_.size()};
    }
  }

  void VisitExpr_(const BufferLoadNode *op) override {
    if (IsGlobalBuffer(op->buffer)) {
      analysis_.unmodeled_storages.insert(op->buffer->data.get());
    }
    Base::VisitExpr_(op);
  }

  // ---- copies -------------------------------------------------------------

  void VisitExpr_(const CallNode *op) override {
    if (IsAscendCopyCall(op)) {
      VisitCopyCall(op);
      return;
    }
    if (op->op.same_as(ascend_set_atomic())) {
      atomic_armed_ = true;
    } else if (op->op.same_as(ascend_set_atomic_none())) {
      atomic_armed_ = false;
    }
    ConstrVisitor::VisitExpr_(op);
  }

  void VisitCopyCall(const CallNode *op) {
    AscendCopy copy(op->args, op->annotations);
    // Visit the region expressions rather than the region loads, so the GM
    // operand of the copy is not taken for a scalar access while a scalar
    // read feeding an index still is.
    for (const Array<Range> &ranges : {copy->src_range, copy->dst_range}) {
      for (const Range &range : ranges) {
        Base::VisitExpr(range->min);
        Base::VisitExpr(range->extent);
      }
    }
    const DMAPath path = GetDMAPath(copy->src, copy->dst);
    if (path == DMAPath::kNone) {
      return;
    }
    const bool gm_is_src = path == DMAPath::kGMToUB || path == DMAPath::kGMToL1;

    GMAccessSite site;
    site.call = GetRef<Call>(op);
    site.buffer = gm_is_src ? copy->src : copy->dst;
    site.storage = site.buffer->data;
    site.path = path;
    site.is_load = gm_is_src;
    site.is_store = !gm_is_src;
    site.explicit_ctrl =
        op->annotations.Get(kL2CacheCtrlAnnotation).has_value();
    site.atomic = site.is_store && atomic_armed_;
    site.conditional = conditional_depth_ > 0;
    for (const LoopFrame &frame : frames_) {
      site.in_while = site.in_while || frame.is_while;
      if (frame.var.defined()) {
        site.loop_vars.push_back(frame.var.value());
        site.loop_extents.push_back(frame.extent.value());
        site.loop_steps.push_back(frame.step);
      }
    }
    for (const BlockFrame &frame : block_frames_) {
      site.block_vars.push_back(frame.var);
      site.block_extents.push_back(frame.extent);
    }
    site.ctx = GetConstrSet();
    ResolveRegion(site, gm_is_src ? copy->src_range : copy->dst_range);
    analysis_.sites.push_back(std::move(site));
  }

  /*! \brief Inline scalar cells into the region and grade its indices. */
  void ResolveRegion(GMAccessSite &site, const Array<Range> &ranges) {
    std::unordered_set<const VarNode *> known = known_vars_;
    for (const Constr &c : site.ctx.constrs_) {
      if (c.kind != Constr::kConstr) {
        known.insert(c.var.get());
      }
    }
    Array<Range> resolved;
    bool has_var = false;
    bool ok = true;
    for (const Range &range : ranges) {
      std::optional<PrimExpr> min = Resolve(range->min);
      std::optional<PrimExpr> extent =
          min.has_value() ? Resolve(range->extent) : std::nullopt;
      // Every variable of the resolved index must be an instance variable of
      // this site or a value fixed for the whole launch; anything else (an
      // out-of-scope loop variable, an untracked binding) is unknown state.
      const std::optional<PrimExpr> parts[2] = {min, extent};
      for (const std::optional<PrimExpr> &part : parts) {
        if (!part.has_value()) {
          ok = false;
          continue;
        }
        for (const Var &var : UndefinedVars(part.value())) {
          if (known.count(var.get())) {
            has_var = true;
          } else {
            ok = false;
          }
        }
      }
      if (!ok) {
        break;
      }
      resolved.push_back(Range::FromMinExtent(min.value(), extent.value()));
    }
    site.region = ok ? resolved : ranges;
    if (!ok) {
      site.index_kind = L2IndexKind::kOpaque;
    } else {
      site.index_kind =
          has_var ? L2IndexKind::kAnalyzable : L2IndexKind::kConstant;
    }
  }

  // ---- footprint and reuse ------------------------------------------------

  void ComputeFootprints() {
    for (GMAccessSite &site : analysis_.sites) {
      arith::Analyzer ana;
      site.ctx.Populate(ana);
      int64_t elements = 1;
      for (const Range &range : site.region) {
        elements = SaturatingMul(elements, LowerBound(range->extent, &ana));
      }
      const int64_t elem_bits = std::max<int64_t>(site.buffer->dtype.bits(), 1);
      site.bytes_per_exec =
          elements < 0 ? -1 : SaturatingMul(elements, elem_bits) / 8;
      int64_t total = site.bytes_per_exec;
      for (size_t i = 0; i < site.loop_extents.size(); ++i) {
        total =
            SaturatingMul(total, TripCountLowerBound(site.loop_extents[i],
                                                     site.loop_steps[i], &ana));
      }
      for (const PrimExpr &extent : site.block_extents) {
        total = SaturatingMul(total, LowerBound(extent, &ana));
      }
      site.total_bytes = site.conditional ? -1 : total;
    }
  }

  void Classify() {
    std::vector<GMAccessSite> &sites = analysis_.sites;
    for (size_t i = 0; i < sites.size(); ++i) {
      GMAccessSite &site = sites[i];
      if (site.explicit_ctrl) {
        site.cls = L2AccessClass::kExplicit;
        continue;
      }
      if (site.in_while || site.index_kind == L2IndexKind::kOpaque) {
        site.note = site.in_while ? "inside a while loop"
                                  : "index reads unresolved state";
        continue;
      }
      // Exclusive: no two executions of the site share an element.
      std::vector<Var> instance_vars = site.loop_vars;
      instance_vars.insert(instance_vars.end(), site.block_vars.begin(),
                           site.block_vars.end());
      const bool exclusive =
          instance_vars.empty() || ProveSelfDisjoint(site, instance_vars);
      if (!exclusive) {
        const bool block_exclusive =
            site.block_vars.empty() || ProveSelfDisjoint(site, site.block_vars);
        site.cls = block_exclusive ? L2AccessClass::kReusePossible
                                   : L2AccessClass::kSharedAcrossBlocks;
        continue;
      }
      const bool unmodeled =
          analysis_.unmodeled_storages.count(site.storage.get()) > 0;
      bool any_other = false;
      for (size_t j = 0; j < sites.size(); ++j) {
        any_other =
            any_other || (j != i && sites[j].storage.same_as(site.storage));
      }
      if (site.is_store) {
        site.cls = (any_other || unmodeled) ? L2AccessClass::kWriteThenRead
                                            : L2AccessClass::kWriteOnce;
        continue;
      }
      if (unmodeled) {
        site.note = "storage is also accessed outside DMA copies";
        continue;
      }
      bool disjoint = true;
      for (size_t j = 0; j < sites.size(); ++j) {
        const GMAccessSite &other = sites[j];
        if (j == i || !other.storage.same_as(site.storage)) {
          continue;
        }
        if (other.atomic || !ProveSitesDisjoint(site, other)) {
          disjoint = false;
          break;
        }
      }
      if (!disjoint) {
        site.cls = L2AccessClass::kReusePossible;
        site.note = "another site may touch the same bytes";
        continue;
      }
      site.cls = L2AccessClass::kStreaming;
    }
  }

  const LoopStoreMap &stored_in_loop_;
  std::unordered_set<const VarNode *> known_vars_;
  std::vector<LoopFrame> frames_;
  std::vector<BlockFrame> block_frames_;
  ScalarMap scalars_;
  size_t conditional_depth_ = 0;
  bool atomic_armed_ = false;
  L2AccessAnalysis analysis_;
};

} // namespace

L2AccessAnalysis L2AccessAnalysis::Analyze(const PrimFunc &func) {
  LoopStoreMap stored_in_loop = LoopCarriedStoreCollector::Collect(func->body);
  GMAccessCollector collector(stored_in_loop, func->params);
  return collector.Run(func->body);
}

} // namespace ascend
} // namespace tl
} // namespace tvm
