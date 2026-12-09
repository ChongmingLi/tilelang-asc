/*!
 * \file tl/ascend/transform/l2_cache_access_analysis.cc
 * \brief GM access analysis feeding the AutoL2Cache policy.
 *
 * The file is one pipeline, in program order, and each section has a single
 * job:
 *
 *   1. integer bounds        lower bounds and saturating arithmetic
 *   2. region prover         Z3-backed disjointness proofs
 *   3. loop-carried stores   scalar cells stored inside each loop body
 *   4. scalar state          which scalar cell holds which trusted value
 *   5. site collector        the visitor that records and resolves sites
 *   6. footprint and class   the per-site verdicts
 *
 * L2AccessAnalysis::Analyze at the bottom wires them together.
 */

#include "ascend/transform/l2_cache_access_analysis.h"

#include "ascend/op/builtin.h"
#include "ascend/op/copy.h"
#include "op/builtin.h"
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

// ============================================================================
// 1. Integer bounds
// ============================================================================

/*! \brief Lower bound of \p expr under the facts in \p ana, or -1 when no
 *         positive lower bound is known. */
int64_t LowerBound(const PrimExpr &expr, arith::Analyzer *ana) {
  if (const int64_t *value = as_const_int(expr)) {
    return *value;
  }
  arith::ConstIntBound bound = ana->const_int_bound(expr);
  return bound->min_value > 0 ? bound->min_value : -1;
}

int64_t SaturatingAdd(int64_t a, int64_t b) {
  if (a < 0 || b < 0) {
    return -1;
  }
  if (a > std::numeric_limits<int64_t>::max() - b) {
    return std::numeric_limits<int64_t>::max();
  }
  return a + b;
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

/*! \brief Lower bound on the trip count of a loop, or -1 when unknown. */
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

/*! \brief Whether \p expr contains a float-typed node.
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

/*! \brief Whether any constraint can introduce a float into Z3's journal. */
bool HasFloatNode(const ConstrSet &ctx) {
  for (const Constr &constr : ctx.constrs_) {
    if (constr.kind == Constr::kBindRange) {
      if (HasFloatNode(constr.range->min) ||
          HasFloatNode(constr.range->extent)) {
        return true;
      }
    } else if (HasFloatNode(constr.value)) {
      return true;
    }
  }
  return false;
}

/*! \brief A single-cell buffer in scope local or local.var, i.e. a T.alloc_var
 *         cell. */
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

// ============================================================================
// 2. Region prover
// ============================================================================

constexpr unsigned kProverRLimit = 50000;
constexpr size_t kMaxProofQueries = 512;
constexpr size_t kMaxNestedProofs = 4;

/*! \brief Deterministic per-function bound on pairwise proof work. */
struct ProofBudget {
  size_t queries = 0;
  size_t active = 0;
  bool exhausted = false;
};

struct ProofQuery {
  explicit ProofQuery(ProofBudget *budget) : budget(budget) {
    if (budget->queries >= kMaxProofQueries ||
        budget->active >= kMaxNestedProofs) {
      budget->exhausted = true;
      return;
    }
    ++budget->queries;
    ++budget->active;
    entered = true;
  }
  ~ProofQuery() {
    if (entered) {
      --budget->active;
    }
  }

  ProofBudget *budget;
  bool entered = false;
};

/*!
 * \brief Try to prove that two region instances never share an element.
 *
 * Modeled on RegionsMayConflict in auto_schedule/dependency_analysis.cc: both
 * constraint sets are replayed in one analyzer, and only a proof counts.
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
                          const std::vector<Var> &differ,
                          ProofBudget *budget) {
  ProofQuery query(budget);
  if (!query.entered || a.size() != b.size() || a.empty()) {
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
  if (HasFloatNode(any_dim_disjoint) || HasFloatNode(a_local) ||
      HasFloatNode(b_local) || HasFloatNode(instance_ctx)) {
    // Z3 creates integer atoms for opaque expressions. Asking it to bound a
    // floating-point atom is fatal, so an arithmetic non-proof is the final
    // verdict for these contexts.
    return false;
  }
  return ana.z3_prover.CanProve(any_dim_disjoint);
}

/*! \brief Rename every variable of \p vars on both sides of a proof. */
void RenameBothSides(const std::vector<Var> &vars, Map<Var, PrimExpr> *a_sub,
                     Map<Var, PrimExpr> *b_sub) {
  for (const Var &var : vars) {
    if (!a_sub->count(var)) {
      a_sub->Set(var, var.copy_with_suffix("_l2a"));
      b_sub->Set(var, var.copy_with_suffix("_l2b"));
    }
  }
}

/*!
 * \brief Try to prove that two executions of \p site that differ in \p differ
 *        touch disjoint elements. The other instance variables are free.
 */
bool ProveSelfDisjoint(const GMAccessSite &site,
                       const std::vector<Var> &differ, ProofBudget *budget) {
  Map<Var, PrimExpr> a_sub, b_sub;
  RenameBothSides(site.loop_vars, &a_sub, &b_sub);
  RenameBothSides(site.block_vars, &a_sub, &b_sub);
  return ProveRegionsDisjoint(site.region, site.ctx, a_sub, site.region,
                              site.ctx, b_sub, differ, budget);
}

/*!
 * \brief Try to prove that \p a and \p b touch disjoint elements in every
 *        pair of executions.
 *
 * Both sites are instantiated as independent executions, so every instance
 * variable is renamed per side. The pairs are not required to differ: two
 * sites of the same iteration read the same bytes when their regions agree,
 * which is the most common kind of reuse. Requiring a difference would hide
 * exactly those pairs and let a load that is read twice pass as one-pass.
 */
bool ProveSitesDisjoint(const GMAccessSite &a, const GMAccessSite &b,
                        ProofBudget *budget) {
  if (!a.storage.same_as(b.storage) || a.atomic || b.atomic ||
      !a.region_resolved || !b.region_resolved) {
    return false;
  }
  Array<Range> a_region = a.region;
  Array<Range> b_region = b.region;
  if (!a.buffer.same_as(b.buffer)) {
    // Different views have different index spaces. Compare their physical
    // bounding intervals instead. Bounding boxes may introduce false overlap,
    // but disjoint boxes are a sound proof for every contained access.
    if (!a.storage_range_resolved || !b.storage_range_resolved) {
      return false;
    }
    a_region = {Range::FromMinExtent(
        a.storage_min_bit, a.storage_end_bit - a.storage_min_bit)};
    b_region = {Range::FromMinExtent(
        b.storage_min_bit, b.storage_end_bit - b.storage_min_bit)};
  }
  Map<Var, PrimExpr> a_sub, b_sub;
  RenameBothSides(a.loop_vars, &a_sub, &b_sub);
  RenameBothSides(a.block_vars, &a_sub, &b_sub);
  RenameBothSides(b.loop_vars, &a_sub, &b_sub);
  RenameBothSides(b.block_vars, &a_sub, &b_sub);
  return ProveRegionsDisjoint(a_region, a.ctx, a_sub, b_region, b.ctx, b_sub,
                              {}, budget);
}

// ============================================================================
// 3. Loop-carried stores
// ============================================================================

using LoopStoreMap =
    std::unordered_map<Stmt, StorageSet, ObjectPtrHash, ObjectPtrEqual>;

/*! \brief Record, per loop statement, the scalar cells its body stores. */
class LoopCarriedStoreCollector : public StmtExprVisitor {
public:
  static LoopStoreMap Collect(const Stmt &body) {
    LoopCarriedStoreCollector collector;
    collector(body);
    return std::move(collector.stored_in_loop_);
  }

private:
  /*! \brief Visit the body of \p op with \p loop on the loop stack. The caller
   *         passes the handle because GetRef needs it spelled out. */
  template <typename LoopNode>
  void VisitLoop(Stmt loop, const LoopNode *op) {
    loops_.push_back(loop);
    StmtExprVisitor::VisitStmt_(op);
    loops_.pop_back();
  }

  void VisitStmt_(const ForNode *op) final { VisitLoop(GetRef<For>(op), op); }

  void VisitStmt_(const WhileNode *op) final {
    VisitLoop(GetRef<While>(op), op);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    if (IsScalarBuffer(op->buffer)) {
      for (const Stmt &loop : loops_) {
        stored_in_loop_[loop].insert(op->buffer->data);
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  std::vector<Stmt> loops_;
  LoopStoreMap stored_in_loop_;
};


/*! \brief Identity map from a variable to an expression. */
using VarMap = std::unordered_map<Var, PrimExpr, ObjectPtrHash, ObjectPtrEqual>;

// ============================================================================
// 4. Scalar state
// ============================================================================

/*! \brief Last value stored into a scalar cell, and the loop depth of that
 *         store. An unset value is unknown. */
struct ScalarValue {
  std::optional<PrimExpr> value;
  size_t depth = 0;
};

using ScalarMap =
    std::unordered_map<Var, ScalarValue, ObjectPtrHash, ObjectPtrEqual>;

/*!
 * \brief Which scalar cell holds which value, and whether that value can be
 *        trusted at the current point.
 *
 * A value read from a cell is trusted only while no loop that encloses the
 * read but not the store writes the cell. Such a loop makes the read observe
 * the value of an earlier iteration, or the initial value. Once the loop is left,
 * no value the loop wrote is trusted either.
 */
class ScalarState {
public:
  explicit ScalarState(const LoopStoreMap &stored_in_loop)
      : stored_in_loop_(stored_in_loop) {}

  void PushLoop(const Stmt &loop) { loops_.push_back(loop); }

  /*! \brief Leave \p loop. A cell its body wrote then holds the value of an
   *         earlier iteration at every point outside the loop, so that value
   *         is no longer trusted. */
  void LeaveLoop(const Stmt &loop) {
    loops_.pop_back();
    auto it = stored_in_loop_.find(loop);
    if (it == stored_in_loop_.end()) {
      return;
    }
    for (const Var &cell : it->second) {
      Invalidate(cell);
    }
  }

  size_t depth() const { return loops_.size(); }

  /*! \brief Record a store of \p value, which is unset when unknown. */
  void Store(const Var &cell, std::optional<PrimExpr> value) {
    values_[cell] = ScalarValue{std::move(value), loops_.size()};
  }

  /*! \brief Record that \p cell was written with an unknown value. */
  void Invalidate(const Var &cell) { Store(cell, std::nullopt); }

  ScalarMap Save() const { return values_; }

  /*! \brief The tracked state of \p cell, or unset when it is untracked. */
  std::optional<ScalarValue> Find(const Var &cell) const {
    auto it = values_.find(cell);
    if (it == values_.end()) {
      return std::nullopt;
    }
    return it->second;
  }

  /*!
   * \brief Whether a loop that encloses the current point but not the store
   *        that produced \p cell's value also stores \p cell.
   *
   * \param store_depth Loop depth at which that value was stored.
   */
  bool HasLoopCarriedHazard(const Var &cell, size_t store_depth) const {
    for (size_t i = store_depth; i < loops_.size(); ++i) {
      auto it = stored_in_loop_.find(loops_[i]);
      if (it != stored_in_loop_.end() && it->second.count(cell) > 0) {
        return true;
      }
    }
    return false;
  }

  /*!
   * \brief Merge the states of the two branches of an if into the state after
   *        it, starting from the state \p before on entry.
   *
   * A cell only one branch wrote keeps the entry value on the other path. That
   * entry value is only usable when it is itself trusted at the merge point.
   */
  void MergeBranches(const ScalarMap &before, const ScalarMap &then_state,
                     const ScalarMap &else_state, const PrimExpr &cond) {
    for (const auto &[cell, then_entry] : then_state) {
      const std::optional<ScalarValue> before_entry = FindIn(before, cell);
      const std::optional<ScalarValue> else_entry = FindIn(else_state, cell);
      const bool then_changed =
          Changed(then_entry, before_entry);
      const bool else_changed = Changed(else_entry, before_entry);
      if (!then_changed && !else_changed) {
        continue;
      }
      if (then_changed && else_changed) {
        Store(cell, MergeValues(cond, then_entry.value, else_entry->value));
        continue;
      }
      if (!before_entry.has_value() ||
          HasLoopCarriedHazard(cell, before_entry->depth)) {
        Invalidate(cell);
        continue;
      }
      Store(cell, then_changed
                      ? MergeValues(cond, then_entry.value,
                                    before_entry->value)
                      : MergeValues(cond, before_entry->value,
                                    else_entry->value));
    }
  }

private:
  static std::optional<ScalarValue> FindIn(const ScalarMap &state,
                                           const Var &cell) {
    auto it = state.find(cell);
    if (it == state.end()) {
      return std::nullopt;
    }
    return it->second;
  }

  /*! \brief Whether \p entry differs from \p before. Both describe the same
   *         cell, so an absent entry is an untracked value at depth 0. */
  static bool Changed(const std::optional<ScalarValue> &entry,
                      const std::optional<ScalarValue> &before) {
    const ScalarValue lhs = entry.value_or(ScalarValue{});
    const ScalarValue rhs = before.value_or(ScalarValue{});
    return lhs.depth != rhs.depth || !SameValue(lhs.value, rhs.value);
  }

  static bool SameValue(const std::optional<PrimExpr> &a,
                        const std::optional<PrimExpr> &b) {
    if (a.has_value() != b.has_value()) {
      return false;
    }
    return !a.has_value() || ExprDeepEqual()(a.value(), b.value());
  }

  static std::optional<PrimExpr> MergeValues(
      const PrimExpr &cond, const std::optional<PrimExpr> &a,
      const std::optional<PrimExpr> &b) {
    if (!a.has_value() || !b.has_value()) {
      return std::nullopt;
    }
    if (ExprDeepEqual()(a.value(), b.value())) {
      return a;
    }
    return Select(cond, a.value(), b.value());
  }

  const LoopStoreMap &stored_in_loop_;
  std::vector<Stmt> loops_;
  ScalarMap values_;
};

// ============================================================================
// 5. Site collector
// ============================================================================

/*! \brief One loop or kernel-launch dimension enclosing the current point. */
struct LoopFrame {
  Stmt node;
  Optional<Var> var;         // undefined for a while loop
  Optional<PrimExpr> min;    // undefined for a while loop
  Optional<PrimExpr> extent; // undefined for a while loop
  Optional<PrimExpr> step;
  bool is_while = false;
};

struct BlockFrame {
  Var var;
  PrimExpr extent;
  bool is_subcore = false;
};

// Defined in section 6; the collector schedules them after its walk.
void ComputeFootprint(GMAccessSite *site);
void Classify(L2AccessAnalysis *analysis);

/*!
 * \brief Inline the trusted scalar state and bind definitions of an index
 *        expression.
 *
 * The result is either an expression over instance variables and launch-wide
 * constants, or unresolved. Unresolved is a verdict, not an error: the site
 * keeps its path default.
 */
class IndexResolver : public ExprMutator {
public:
  /*!
   * \param state Scalar state at the site.
   * \param block_binds Iteration variables of enclosing realized blocks.
   * \param constrs Constraint stack of the visitor at the site.
   * \param params Scalar parameters of the function; launch-wide constants.
   * \param unmodeled Storages read outside DMA copies, extended in place.
   */
  IndexResolver(const ScalarState &state, const VarMap &block_binds,
                const std::vector<Constr> &constrs, const StorageSet &params,
                StorageSet *unmodeled)
      : state_(state), block_binds_(block_binds), constrs_(constrs),
        params_(params), unmodeled_(unmodeled) {}

  /*! \brief \p expr with trusted values inlined, or unset when \p expr reads
   *         state that cannot be resolved. */
  static std::optional<PrimExpr> Resolve(const PrimExpr &expr,
                                         const ScalarState &state,
                                         const VarMap &block_binds,
                                         const std::vector<Constr> &constrs,
                                         const StorageSet &params,
                                         StorageSet *unmodeled) {
    IndexResolver resolver(state, block_binds, constrs, params, unmodeled);
    PrimExpr resolved = resolver(expr);
    if (resolver.unresolved_) {
      return std::nullopt;
    }
    return resolved;
  }

  PrimExpr VisitExpr_(const VarNode *op) final {
    Var var = GetRef<Var>(op);
    if (params_.count(var) > 0 || IsInstanceVar(var)) {
      return var;
    }
    // A bind is a definition: begin = idx[0] arrives here as `begin`, so the
    // cell read and its loop-carried hazard are only visible by following it.
    const std::optional<PrimExpr> definition = FindBind(var);
    if (!definition.has_value() || resolving_.count(var) > 0) {
      unresolved_ = true;
      return var;
    }
    resolving_.insert(var);
    PrimExpr resolved = (*this)(definition.value());
    resolving_.erase(var);
    return resolved;
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    PrimExpr load = ExprMutator::VisitExpr_(op);
    if (IsGlobalBuffer(op->buffer)) {
      unmodeled_->insert(op->buffer->data);
    }
    if (!IsScalarBuffer(op->buffer)) {
      // A UB array read, such as a gather index table, is data-dependent.
      unresolved_ = true;
      return load;
    }
    const Var cell = op->buffer->data;
    const std::optional<ScalarValue> state = state_.Find(cell);
    if (!state.has_value() || !state->value.has_value() ||
        state_.HasLoopCarriedHazard(cell, state->depth)) {
      unresolved_ = true;
      return load;
    }
    return state->value.value();
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    PrimExpr call = ExprMutator::VisitExpr_(op);
    if (SideEffect(GetRef<PrimExpr>(op)) > CallEffectKind::kPure) {
      unresolved_ = true;
    }
    return call;
  }

private:
  using VarSet = std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual>;

  /*! \brief Whether \p var is a loop variable or a launch dimension, which
   *         the constraint stack holds as a range. */
  bool IsInstanceVar(const Var &var) const {
    for (const Constr &constr : constrs_) {
      if (constr.kind == Constr::kBindRange && constr.var.same_as(var)) {
        return true;
      }
    }
    return false;
  }

  /*! \brief The value \p var is bound to at the current point, innermost
   *         first, or unset when it is not bound here. */
  std::optional<PrimExpr> FindBind(const Var &var) const {
    auto block_bind = block_binds_.find(var);
    if (block_bind != block_binds_.end()) {
      return block_bind->second;
    }
    for (auto it = constrs_.rbegin(); it != constrs_.rend(); ++it) {
      if (it->kind == Constr::kBindValue && it->var.same_as(var)) {
        return it->value;
      }
    }
    return std::nullopt;
  }

  bool unresolved_ = false;
  const ScalarState &state_;
  const VarMap &block_binds_;
  const std::vector<Constr> &constrs_;
  const StorageSet &params_;
  StorageSet *unmodeled_;
  VarSet resolving_;
};

/*!
 * \brief Collect every GM access site of a kernel.
 *
 * The collector walks the kernel once. On the way it keeps the loop stack for
 * the scalar state and the constraint stack of ConstrVisitor for the proofs;
 * at every DMA copy it records a site and resolves its GM-side region.
 */
class SiteCollector : public ConstrVisitor {
public:
  SiteCollector(const LoopStoreMap &stored_in_loop, const StorageSet &params,
                StorageSet non_restrict, StorageSet global_storages)
      : state_(stored_in_loop), params_(params),
        non_restrict_(std::move(non_restrict)),
        global_storages_(std::move(global_storages)) {}

  L2AccessAnalysis Run(const Stmt &body) {
    (*this)(body);
    for (const GMAccessSite &site : analysis_.sites) {
      if (non_restrict_.count(site.storage) > 0) {
        analysis_.unmodeled_storages.insert(site.storage);
      }
    }
    for (GMAccessSite &site : analysis_.sites) {
      ComputeFootprint(&site);
    }
    Classify(&analysis_);
    return std::move(analysis_);
  }

private:
  // ---- loops, launch dimensions and blocks --------------------------------

  void VisitStmt_(const ForNode *op) final {
    For loop = GetRef<For>(op);
    LoopFrame frame;
    frame.node = loop;
    frame.var = op->loop_var;
    frame.min = op->min;
    frame.extent = op->extent;
    frame.step = op->step;
    frames_.push_back(frame);
    state_.PushLoop(loop);
    ConstrVisitor::VisitStmt_(op);
    state_.LeaveLoop(loop);
    frames_.pop_back();
  }

  void VisitStmt_(const WhileNode *op) final {
    While loop = GetRef<While>(op);
    LoopFrame frame;
    frame.node = loop;
    frame.is_while = true;
    frames_.push_back(frame);
    state_.PushLoop(loop);
    ConstrVisitor::VisitStmt_(op);
    state_.LeaveLoop(loop);
    frames_.pop_back();
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    // T.Kernel's launch dimensions reach this pass as thread_extent nodes.
    const bool is_block = op->attr_key == tirx::attr::thread_extent;
    if (is_block) {
      IterVar iv = Downcast<IterVar>(op->node);
      BlockFrame frame{iv->var, op->value, iv->thread_tag == "cthread"};
      block_frames_.push_back(frame);
    }
    ConstrVisitor::VisitStmt_(op);
    if (is_block) {
      block_frames_.pop_back();
    }
  }

  void VisitStmt_(const SBlockRealizeNode *op) final {
    // A realized block binds its iteration variables to outer expressions.
    std::vector<Var> bound;
    for (size_t i = 0; i < op->iter_values.size(); ++i) {
      if (i < op->block->iter_vars.size()) {
        Var var = op->block->iter_vars[i]->var;
        block_binds_[var] = op->iter_values[i];
        bound.push_back(var);
      }
    }
    ConstrVisitor::VisitStmt_(op);
    for (const Var &var : bound) {
      block_binds_.erase(var);
    }
  }

  void VisitStmt_(const SBlockNode *op) final {
    if (op->name_hint == "SIMT_VF" || op->name_hint == "SIMD_VF") {
      // A vector region executes per thread, so scalar writes are not
      // sequential state. Keep every GM access as an opaque alias even though
      // its precise per-thread execution domain is outside this analysis. In
      // particular, skipping the subtree must not make a neighbouring DMA load
      // look like a one-pass stream.
      PostOrderVisit(op->body, [&](const ObjectRef &node) {
        if (const auto *var = node.as<VarNode>()) {
          const Var handle = GetRef<Var>(var);
          if (handle.dtype().is_handle() && global_storages_.count(handle) > 0) {
            analysis_.unmodeled_storages.insert(handle);
          }
        }
        if (const auto *load = node.as<BufferLoadNode>()) {
          if (IsGlobalBuffer(load->buffer)) {
            analysis_.unmodeled_storages.insert(load->buffer->data);
          }
        }
        const auto *store = node.as<BufferStoreNode>();
        if (store == nullptr) {
          return;
        }
        if (IsGlobalBuffer(store->buffer)) {
          analysis_.unmodeled_storages.insert(store->buffer->data);
        }
        if (IsScalarBuffer(store->buffer)) {
          state_.Invalidate(store->buffer->data);
        }
      });
      return;
    }
    ConstrVisitor::VisitStmt_(op);
  }

  // ---- control flow and scalar state --------------------------------------

  void VisitStmt_(const IfThenElseNode *op) final {
    const ScalarMap before = state_.Save();
    ConstrVisitor::VisitExpr(op->condition);
    ScalarMap then_state;
    {
      auto guard = MakeGuard(op->condition);
      conditions_.push_back(op->condition);
      ++conditional_depth_;
      ConstrVisitor::VisitStmt(op->then_case);
      --conditional_depth_;
      conditions_.pop_back();
      then_state = state_.Save();
    }
    ScalarMap else_state = before;
    if (op->else_case) {
      auto guard = MakeGuard(Not(op->condition));
      conditions_.push_back(Not(op->condition));
      ++conditional_depth_;
      ConstrVisitor::VisitStmt(op->else_case.value());
      --conditional_depth_;
      conditions_.pop_back();
      else_state = state_.Save();
    }
    state_.MergeBranches(before, then_state, else_state, op->condition);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    const bool is_scalar = IsScalarBuffer(op->buffer);
    std::optional<PrimExpr> resolved;
    if (is_scalar) {
      resolved = ResolveIndex(op->value);
    }
    ConstrVisitor::VisitStmt_(op);
    if (IsGlobalBuffer(op->buffer)) {
      analysis_.unmodeled_storages.insert(op->buffer->data);
    }
    if (is_scalar) {
      state_.Store(op->buffer->data, resolved);
    }
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    if (IsGlobalBuffer(op->buffer)) {
      analysis_.unmodeled_storages.insert(op->buffer->data);
    }
    ConstrVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const VarNode *op) final {
    const Var var = GetRef<Var>(op);
    if (var.dtype().is_handle() && global_storages_.count(var) > 0) {
      // A raw GM pointer can be advanced or reinterpreted by an extern call;
      // structured accesses elsewhere in the kernel must not hide that escape.
      analysis_.unmodeled_storages.insert(var);
    }
    ConstrVisitor::VisitExpr_(op);
  }

  /*! \brief \p expr with trusted scalar state and bind definitions inlined,
   *         or unset when it reads state that cannot be resolved. */
  std::optional<PrimExpr> ResolveIndex(const PrimExpr &expr) {
    return IndexResolver::Resolve(expr, state_, block_binds_, constr_stack_,
                                  params_, &analysis_.unmodeled_storages);
  }

  // ---- copies ---------------------------------------------------------------

  void VisitExpr_(const CallNode *op) final {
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
        ConstrVisitor::VisitExpr(range->min);
        ConstrVisitor::VisitExpr(range->extent);
      }
    }
    const DMAPath path = GetDMAPath(copy->src, copy->dst);
    if (path == DMAPath::kNone) {
      return;
    }
    const bool gm_is_src =
        path == DMAPath::kGMToUB || path == DMAPath::kGMToL1;

    GMAccessSite site;
    site.call = GetRef<Call>(op);
    site.order = analysis_.sites.size();
    site.buffer = gm_is_src ? copy->src : copy->dst;
    site.storage = site.buffer->data;
    site.path = path;
    site.is_load = gm_is_src;
    site.explicit_ctrl =
        op->annotations.Get(kL2CacheCtrlAnnotation).has_value();
    site.atomic = !gm_is_src && atomic_armed_;
    site.conditional = conditional_depth_ > 0;
    for (const PrimExpr &condition : conditions_) {
      const std::optional<PrimExpr> resolved = ResolveIndex(condition);
      if (!resolved.has_value()) {
        site.guards_resolved = false;
      } else {
        site.guards.push_back(resolved.value());
      }
    }
    for (const LoopFrame &frame : frames_) {
      site.in_while = site.in_while || frame.is_while;
      if (frame.var.defined()) {
        site.loop_vars.push_back(frame.var.value());
        site.loop_mins.push_back(frame.min.value());
        site.loop_extents.push_back(frame.extent.value());
        site.loop_steps.push_back(frame.step);
      }
    }
    const bool cube_path =
        path == DMAPath::kGMToL1 || path == DMAPath::kL0CToGM;
    for (const BlockFrame &frame : block_frames_) {
      if (frame.is_subcore && cube_path) {
        // GM->L1 and L0C->GM execute on the shared Cube side of a mixed
        // kernel, not once per AIV cthread. Treating sid as an independent
        // launch dimension would hide real query-streaming reuse proofs.
        continue;
      }
      site.block_vars.push_back(frame.var);
      site.block_extents.push_back(frame.extent);
    }
    site.ctx = GetConstrSet();
    ResolveRegion(&site, gm_is_src ? copy->src_range : copy->dst_range);
    analysis_.sites.push_back(std::move(site));
  }

  /*! \brief Inline trusted state into the GM-side ranges of \p site. */
  void ResolveRegion(GMAccessSite *site, const Array<Range> &ranges) {
    std::vector<Range> resolved;
    resolved.reserve(ranges.size());
    for (const Range &range : ranges) {
      const std::optional<PrimExpr> min = ResolveIndex(range->min);
      const std::optional<PrimExpr> extent =
          min.has_value() ? ResolveIndex(range->extent) : std::nullopt;
      if (!min.has_value() || !extent.has_value()) {
        site->region = ranges;
        site->region_resolved = false;
        return;
      }
      resolved.push_back(Range::FromMinExtent(min.value(), extent.value()));
    }
    site->region = Array<Range>(resolved.begin(), resolved.end());
    site->region_resolved = true;
    ResolveStorageRange(site);
  }

  /*! \brief Compute a conservative physical hull for cross-view comparison. */
  void ResolveStorageRange(GMAccessSite *site) {
    const Buffer &buffer = site->buffer;
    arith::Analyzer ana;
    site->ctx.Populate(ana);
    if (!buffer->strides.empty()) {
      for (const PrimExpr &stride : buffer->strides) {
        const std::optional<PrimExpr> resolved = ResolveIndex(stride);
        if (!resolved.has_value() || !ana.CanProve(resolved.value() >= 0)) {
          return;
        }
      }
    }
    Array<PrimExpr> min_indices;
    Array<PrimExpr> max_indices;
    for (const Range &range : site->region) {
      if (!ana.CanProve(range->extent > 0)) {
        return;
      }
      min_indices.push_back(range->min);
      max_indices.push_back(range->min + range->extent - 1);
    }
    const Array<PrimExpr> min_offset = buffer->ElemOffset(min_indices);
    const Array<PrimExpr> max_offset = buffer->ElemOffset(max_indices);
    if (min_offset.size() != 1 || max_offset.size() != 1) {
      return;
    }
    const std::optional<PrimExpr> min = ResolveIndex(min_offset[0]);
    const std::optional<PrimExpr> max = ResolveIndex(max_offset[0]);
    if (!min.has_value() || !max.has_value()) {
      return;
    }
    const DataType bits_dtype = DataType::Int(64);
    const int64_t element_bits = static_cast<int64_t>(buffer->dtype.bits()) *
                                 buffer->dtype.lanes();
    const PrimExpr element_bits_expr = IntImm(bits_dtype, element_bits);
    site->storage_min_bit = cast(bits_dtype, min.value()) * element_bits_expr;
    site->storage_end_bit =
        (cast(bits_dtype, max.value()) + 1) * element_bits_expr;
    site->storage_range_resolved = true;
  }

  ScalarState state_;
  const StorageSet &params_;
  StorageSet non_restrict_;
  StorageSet global_storages_;
  std::vector<LoopFrame> frames_;
  std::vector<BlockFrame> block_frames_;
  VarMap block_binds_;
  size_t conditional_depth_ = 0;
  std::vector<PrimExpr> conditions_;
  bool atomic_armed_ = false;
  L2AccessAnalysis analysis_;
};

// ============================================================================
// 6. Footprint and class
// ============================================================================

/*! \brief Period of a `loop_var % period == 0` guard, or -1. */
int64_t ModuloZeroPeriod(const PrimExpr &guard, const Var &loop_var) {
  const auto *eq = guard.as<EQNode>();
  if (eq == nullptr) {
    return -1;
  }
  PrimExpr modulo;
  if (const int64_t *value = as_const_int(eq->a);
      value != nullptr && *value == 0) {
    modulo = eq->b;
  } else if (const int64_t *value = as_const_int(eq->b);
             value != nullptr && *value == 0) {
    modulo = eq->a;
  } else {
    return -1;
  }
  PrimExpr dividend;
  PrimExpr divisor;
  if (const auto *op = modulo.as<FloorModNode>()) {
    dividend = op->a;
    divisor = op->b;
  } else if (const auto *op = modulo.as<ModNode>()) {
    dividend = op->a;
    divisor = op->b;
  } else {
    return -1;
  }
  const int64_t *period = as_const_int(divisor);
  return dividend.same_as(loop_var) && period != nullptr && *period > 0
             ? *period
             : -1;
}

/*! \brief Exact-domain divisors for every loop, or empty when unsupported. */
std::vector<int64_t> ConditionalDivisors(const GMAccessSite &site) {
  if (!site.conditional) {
    return std::vector<int64_t>(site.loop_vars.size(), 1);
  }
  if (!site.guards_resolved) {
    return {};
  }
  std::vector<int64_t> divisors(site.loop_vars.size(), 1);
  for (const PrimExpr &guard : site.guards) {
    bool matched = false;
    for (size_t i = 0; i < site.loop_vars.size(); ++i) {
      const int64_t period = ModuloZeroPeriod(guard, site.loop_vars[i]);
      if (period < 0) {
        continue;
      }
      const int64_t *min = as_const_int(site.loop_mins[i]);
      const int64_t *step = site.loop_steps[i].defined()
                                ? as_const_int(site.loop_steps[i].value())
                                : nullptr;
      if (min == nullptr || *min != 0 ||
          (site.loop_steps[i].defined() &&
           (step == nullptr || *step != 1)) ||
          (divisors[i] != 1 && divisors[i] != period)) {
        return {};
      }
      divisors[i] = period;
      matched = true;
      break;
    }
    if (!matched) {
      return {};
    }
  }
  return divisors;
}

/*! \brief Lower bounds of the bytes \p site transfers. */
void ComputeFootprint(GMAccessSite *site) {
  arith::Analyzer ana;
  site->ctx.Populate(ana);
  int64_t elements = 1;
  for (const Range &range : site->region) {
    elements = SaturatingMul(elements, LowerBound(range->extent, &ana));
  }
  const int64_t elem_bits = std::max<int64_t>(site->buffer->dtype.bits(), 1) *
                            site->buffer->dtype.lanes();
  site->bytes_per_exec =
      elements < 0 ? -1 : SaturatingMul(elements, elem_bits) / 8;
  const std::vector<int64_t> divisors = ConditionalDivisors(*site);
  int64_t total = site->bytes_per_exec;
  for (size_t i = 0; i < site->loop_extents.size(); ++i) {
    int64_t trips = TripCountLowerBound(site->loop_extents[i],
                                        site->loop_steps[i], &ana);
    if (!divisors.empty() && divisors[i] > 1 && trips > 0) {
      // For min=0, step=1, this floor is a conservative lower bound of the
      // exact number of iterations satisfying loop_var % period == 0.
      trips /= divisors[i];
    }
    total = SaturatingMul(total, trips);
  }
  for (const PrimExpr &extent : site->block_extents) {
    total = SaturatingMul(total, LowerBound(extent, &ana));
  }
  site->total_bytes = site->conditional && divisors.empty() ? -1 : total;
}

/*! \brief Prove overlap of two unconditional reads in corresponding iterations. */
bool ProveSitesMustOverlap(const GMAccessSite &a, const GMAccessSite &b) {
  if (!a.is_load || !b.is_load || !a.buffer.same_as(b.buffer) || a.atomic ||
      b.atomic || a.conditional || b.conditional || a.in_while || b.in_while ||
      !a.region_resolved || !b.region_resolved ||
      a.loop_vars.size() != b.loop_vars.size() ||
      a.block_vars.size() != b.block_vars.size()) {
    return false;
  }
  Map<Var, PrimExpr> a_sub;
  Map<Var, PrimExpr> b_sub;
  for (size_t i = 0; i < a.loop_vars.size(); ++i) {
    Var common("l2_reuse_loop_" + std::to_string(i), a.loop_vars[i].dtype());
    a_sub.Set(a.loop_vars[i], common);
    b_sub.Set(b.loop_vars[i], common);
  }
  for (size_t i = 0; i < a.block_vars.size(); ++i) {
    Var common("l2_reuse_block_" + std::to_string(i), a.block_vars[i].dtype());
    a_sub.Set(a.block_vars[i], common);
    b_sub.Set(b.block_vars[i], common);
  }
  auto equal_after_substitution = [&](const PrimExpr &a_expr,
                                      const PrimExpr &b_expr) {
    return ExprDeepEqual()(Substitute(a_expr, a_sub),
                           Substitute(b_expr, b_sub));
  };
  arith::Analyzer ana;
  a.ctx.Populate(ana);
  for (size_t i = 0; i < a.loop_vars.size(); ++i) {
    if (!equal_after_substitution(a.loop_mins[i], b.loop_mins[i]) ||
        !equal_after_substitution(a.loop_extents[i], b.loop_extents[i]) ||
        a.loop_steps[i].defined() != b.loop_steps[i].defined() ||
        LowerBound(a.loop_extents[i], &ana) <= 0) {
      return false;
    }
    if (a.loop_steps[i].defined() &&
        !equal_after_substitution(a.loop_steps[i].value(),
                                  b.loop_steps[i].value())) {
      return false;
    }
  }
  for (size_t i = 0; i < a.block_vars.size(); ++i) {
    if (!equal_after_substitution(a.block_extents[i], b.block_extents[i]) ||
        LowerBound(a.block_extents[i], &ana) <= 0) {
      return false;
    }
  }
  if (a.region.size() != b.region.size()) {
    return false;
  }
  for (size_t i = 0; i < a.region.size(); ++i) {
    if (!equal_after_substitution(a.region[i]->min, b.region[i]->min) ||
        !equal_after_substitution(a.region[i]->extent, b.region[i]->extent)) {
      return false;
    }
  }
  return true;
}

/*! \brief Conservative lower bound of the distinct bytes a reuse site keeps. */
int64_t ReusedWorkingSetLowerBound(const GMAccessSite &site) {
  if (site.conditional || site.total_bytes <= 0) {
    // A guarded or dynamically empty reuse site need not occupy L2 at all.
    return -1;
  }
  int64_t working_set =
      site.self_exclusive ? site.total_bytes : site.bytes_per_exec;
  if (!site.self_exclusive && site.block_private) {
    arith::Analyzer ana;
    site.ctx.Populate(ana);
    for (const PrimExpr &extent : site.block_extents) {
      working_set = SaturatingMul(working_set, LowerBound(extent, &ana));
    }
  }
  return working_set;
}

/*! \brief Assign the reuse class of every site in \p analysis. */
void Classify(L2AccessAnalysis *analysis) {
  std::vector<GMAccessSite> &sites = analysis->sites;
  ProofBudget budget;

  // Phase 1 proves independence among executions of each site. A streaming
  // verdict is provisional until phase 2 compares it with every other site on
  // the same underlying storage.
  for (GMAccessSite &site : sites) {
    if (site.explicit_ctrl) {
      site.cls = L2AccessClass::kExplicit;
      continue;
    }
    if (budget.exhausted) {
      site.note = "disjointness proof budget exhausted";
      continue;
    }
    if (site.in_while) {
      site.note = "inside a while loop";
      continue;
    }
    if (!site.region_resolved) {
      site.note = "index reads unresolved state";
      continue;
    }
    if (site.buffer->dtype.bits() * site.buffer->dtype.lanes() < 8) {
      // Distinct packed elements can share one physical byte. Element-wise
      // disjointness is not byte-wise one-pass behaviour in that case.
      site.note = "sub-byte accesses may share a physical byte";
      continue;
    }
    std::vector<Var> instance_vars = site.loop_vars;
    instance_vars.insert(instance_vars.end(), site.block_vars.begin(),
                         site.block_vars.end());
    const bool exclusive =
        instance_vars.empty() || ProveSelfDisjoint(site, instance_vars, &budget);
    if (budget.exhausted) {
      site.note = "disjointness proof budget exhausted";
      continue;
    }
    site.self_exclusive = exclusive;
    site.block_private = exclusive;
    if (!exclusive) {
      site.block_private = site.block_vars.empty() ||
                           ProveSelfDisjoint(site, site.block_vars, &budget);
      if (budget.exhausted) {
        site.note = "disjointness proof budget exhausted";
        continue;
      }
      site.cls = site.block_private ? L2AccessClass::kReusePossible
                                    : L2AccessClass::kSharedAcrossBlocks;
      site.note = site.block_private
                      ? "iterations of one block may transfer the same bytes"
                      : "blocks may transfer the same bytes";
      continue;
    }
    const bool unmodeled =
        analysis->unmodeled_storages.count(site.storage) > 0;
    bool any_other = false;
    for (size_t j = 0; j < sites.size(); ++j) {
      any_other = any_other ||
                  (!sites[j].call.same_as(site.call) &&
                   sites[j].storage.same_as(site.storage));
    }
    if (!site.is_load) {
      site.cls = (any_other || unmodeled) ? L2AccessClass::kWriteThenRead
                                          : L2AccessClass::kWriteOnce;
      continue;
    }
    if (unmodeled) {
      site.note = "storage is also accessed outside DMA copies";
      continue;
    }
    site.cls = L2AccessClass::kStreaming;
  }

  // Cache symmetric proofs: disjointness does not depend on which endpoint is
  // visited first. This halves the quadratic portion of ordinary multi-copy
  // kernels, while the global budget bounds adversarial cases. Once a possible
  // overlap is found, further disjointness proofs are unnecessary for this
  // site; exact read-read overlap checks can still discover retention pairs.
  std::unordered_map<size_t, bool> pair_cache;
  std::unordered_map<size_t, std::pair<size_t, size_t>> proven_reuse_pairs;
  for (size_t i = 0; i < sites.size(); ++i) {
    GMAccessSite &site = sites[i];
    if (site.cls != L2AccessClass::kStreaming || !site.is_load) {
      continue;
    }
    for (size_t j = 0; j < sites.size(); ++j) {
      GMAccessSite &other = sites[j];
      if (i == j || !other.storage.same_as(site.storage)) {
        continue;
      }
      const size_t lo = std::min(i, j);
      const size_t hi = std::max(i, j);
      const size_t key = lo * sites.size() + hi;
      if (site.cls == L2AccessClass::kStreaming) {
        auto [it, inserted] = pair_cache.try_emplace(key, false);
        if (inserted) {
          it->second = ProveSitesDisjoint(site, other, &budget);
        }
        if (it->second) {
          continue;
        }
        if (budget.exhausted) {
          site.cls = L2AccessClass::kUnknown;
          site.note = "disjointness proof budget exhausted";
          break;
        }
        site.cls = L2AccessClass::kReusePossible;
        site.note = "another site may touch the same bytes";
      }
      if (!ProveSitesMustOverlap(site, other)) {
        continue;
      }
      proven_reuse_pairs.try_emplace(key, std::make_pair(i, j));
      site.reuse_proven = true;
      other.reuse_proven = true;
      if (other.cls == L2AccessClass::kStreaming) {
        // The earlier endpoint has already had its outer-loop iteration. It
        // must be reclassified here as well, or A -> B -> A would bypass the
        // first read despite the positive reuse proof.
        other.cls = L2AccessClass::kReusePossible;
        other.note = "another site may touch the same bytes";
      }
    }
  }

  // Retention is tied to a concrete read-read interval. Only streaming loads
  // strictly between those reads can create pressure for that interval; total
  // launch traffic before or after the reuse must not affect the decision.
  for (const auto &[key, pair] : proven_reuse_pairs) {
    GMAccessSite &first = sites[pair.first];
    GMAccessSite &last = sites[pair.second];
    const int64_t first_working_set = ReusedWorkingSetLowerBound(first);
    const int64_t last_working_set = ReusedWorkingSetLowerBound(last);
    if (first_working_set < 0 || last_working_set < 0) {
      continue;
    }
    const size_t begin = std::min(first.order, last.order);
    const size_t end = std::max(first.order, last.order);
    int64_t streaming_between = 0;
    for (const GMAccessSite &middle : sites) {
      if (middle.order > begin && middle.order < end && middle.is_load &&
          middle.cls == L2AccessClass::kStreaming && middle.total_bytes > 0) {
        streaming_between =
            SaturatingAdd(streaming_between, middle.total_bytes);
      }
    }
    if (streaming_between <= 0) {
      continue;
    }
    const int64_t pressure = SaturatingAdd(
        std::min(first_working_set, last_working_set), streaming_between);
    first.reuse_pressure_bytes =
        std::max(first.reuse_pressure_bytes, pressure);
    last.reuse_pressure_bytes = std::max(last.reuse_pressure_bytes, pressure);
  }

  using StorageBytes =
      std::unordered_map<Var, int64_t, ObjectPtrHash, ObjectPtrEqual>;
  StorageBytes reused_by_storage;
  for (GMAccessSite &site : sites) {
    if (!site.is_load || site.cls == L2AccessClass::kExplicit ||
        analysis->unmodeled_storages.count(site.storage) > 0) {
      continue;
    }
    if (site.cls == L2AccessClass::kStreaming && site.total_bytes >= 0) {
      analysis->kernel_streaming_bytes = SaturatingAdd(
          analysis->kernel_streaming_bytes, site.total_bytes);
      continue;
    }
    if (site.cls != L2AccessClass::kReusePossible &&
        site.cls != L2AccessClass::kSharedAcrossBlocks) {
      continue;
    }
    const int64_t working_set = ReusedWorkingSetLowerBound(site);
    if (working_set >= 0) {
      auto [it, inserted] = reused_by_storage.try_emplace(site.storage, 0);
      it->second = std::max(it->second, working_set);
    }
  }
  for (const auto &[storage, bytes] : reused_by_storage) {
    analysis->reused_working_set_bytes = SaturatingAdd(
        analysis->reused_working_set_bytes, bytes);
  }
  analysis->proof_queries = budget.queries;
  analysis->proof_budget_exhausted = budget.exhausted;
}

} // namespace

L2AccessAnalysis L2AccessAnalysis::Analyze(const PrimFunc &func) {
  StorageSet params;
  for (const Var &param : func->params) {
    params.insert(param);
  }
  StorageSet non_restrict;
  StorageSet global_storages;
  for (const auto &[var, buffer] : func->buffer_map) {
    if (IsGlobalBuffer(buffer)) {
      global_storages.insert(var);
    }
  }
  if (const auto vars = func->GetAttr<Array<Var>>(tl::attr::kNonRestrictParams)) {
    for (const Var &var : vars.value()) {
      non_restrict.insert(var);
    }
  }
  PostOrderVisit(func->body, [&](const ObjectRef &node) {
    if (const auto *load = node.as<BufferLoadNode>()) {
      if (IsGlobalBuffer(load->buffer)) {
        global_storages.insert(load->buffer->data);
      }
    }
    if (const auto *store = node.as<BufferStoreNode>()) {
      if (IsGlobalBuffer(store->buffer)) {
        global_storages.insert(store->buffer->data);
      }
    }
    const auto *block = node.as<SBlockNode>();
    if (block == nullptr) {
      return;
    }
    const auto it = block->annotations.find(tl::attr::kNonRestrictParams);
    if (it == block->annotations.end()) {
      return;
    }
    for (const Var &var : Downcast<Array<Var>>((*it).second)) {
      non_restrict.insert(var);
    }
  });
  const LoopStoreMap stored_in_loop =
      LoopCarriedStoreCollector::Collect(func->body);
  SiteCollector collector(stored_in_loop, params, std::move(non_restrict),
                          std::move(global_storages));
  return collector.Run(func->body);
}

} // namespace ascend
} // namespace tl
} // namespace tvm
