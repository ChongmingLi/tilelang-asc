/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file dependency_analysis.cc
 * \brief Shared schedule and synchronization dependency analysis.
 */

#include "./dependency_analysis.h"
#include "./task_annotations.h"
#include "ascend/op/builtin.h"
#include "ascend/op/utils.h"

#include <algorithm>
#include <functional>
#include <iterator>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <tvm/arith/analyzer.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/stmt_functor.h>

#include "ascend/layout/ascend_layouts.h"
#include "support/check.h"
#include "transform/common/attr.h"
#include "transform/common/constr_visitor.h"
#include "transform/common/int64_promoter.h"

namespace tvm {
namespace tl {
namespace ascend {

using namespace tirx;

// An undefined storage key groups explicit conflicts between distinct storage.
using CoveredDependencyMap =
    std::unordered_map<ffi::Optional<Var>, std::set<DependencyTaskPair>,
                       ffi::ObjectPtrHash, ffi::ObjectPtrEqual>;

struct TaskMemoryOrderInfo {
  bool is_acquire{false};
  bool is_release{false};
  bool is_consume_token{false};
  std::optional<int64_t> acquire_token_id;
  std::vector<int64_t> consumed_token_ids;
};

static TaskMemoryOrderInfo InspectTaskMemoryOrder(const TaskNode *task) {
  class Inspector : public StmtExprVisitor {
  public:
    TaskMemoryOrderInfo info;

  private:
    void VisitExpr_(const CallNode *op) final {
      if (op->op.same_as(tl::ascend_consume_token())) {
        info.is_consume_token = true;
        if (!op->args.empty()) {
          if (const auto *tok = op->args[0].as<IntImmNode>()) {
            info.consumed_token_ids.push_back(tok->value);
          }
        }
      }
      if (auto mo = op->annotations.Get("tl.ascend.memory_order")) {
        if (const auto *code = mo.value().as<IntImmNode>()) {
          if (code->value == 1) {
            info.is_acquire = true;
            if (auto tok = op->annotations.Get("tl.ascend.sync_token_id")) {
              if (const auto *tok_imm = tok.value().as<IntImmNode>()) {
                info.acquire_token_id = tok_imm->value;
              }
            }
          } else if (code->value == 2) {
            info.is_release = true;
          }
        }
      }
      StmtExprVisitor::VisitExpr_(op);
    }
  } inspector;
  inspector(task->stmt);
  return inspector.info;
}

// A bare buffer hint matches every region using its storage. A region hint
// matches only the same logical buffer and exact footprint.
static bool HintOperandMatches(const Any &hint, const BufferRegion &query) {
  if (auto var = hint.as<Var>())
    return var.value().same_as(query->buffer->data);
  BufferRegion hint_region = Downcast<BufferRegion>(hint);
  return hint_region->buffer.same_as(query->buffer) &&
         RegionsEqual(hint_region->region, query->region);
}

static ConflictHintList
ActiveConflictHints(ControlNode *loop, const ConflictHintList &root_hints) {
  if (loop == nullptr)
    return root_hints;
  auto ann = loop->control->annotations.Get("conflict_hint");
  return ann.has_value() ? ann.value().cast<ConflictHintList>()
                         : ConflictHintList{};
}

static bool IsConflictHint(const Array<Any> &hint) {
  ICHECK_EQ(hint.size(), 4u)
      << "conflict_hint annotation expects 4-element entries";
  const auto *is_conflict = hint[3].as<IntImmNode>();
  ICHECK(is_conflict != nullptr && is_conflict->dtype.is_bool())
      << "conflict_hint annotation expects a constant boolean polarity";
  return is_conflict->value;
}

// Return the suffix of the enclosing loop nest that forms one storage-local
// iteration space. Walk outward from `loop` until the parent contains another
// access to `storage` outside the child on this path. That parent is the scope
// where separate access sequences meet, so only its child-to-`loop` suffix is
// renamed when comparing two iterations. If no such parent exists, use the
// complete enclosing loop nest.
std::vector<const ControlNode *> StorageIterationNest(ControlNode *loop,
                                                      const Var &storage) {
  std::vector<const ControlNode *> controls = loop->GetAncestorControls();
  size_t first = 0;
  for (size_t i = controls.size(); i > 1; --i) {
    const ControlNode *parent = controls[i - 2];
    const IRStructure *path_child = controls[i - 1];
    ICHECK_EQ(path_child->GetParent(), parent);

    bool has_external_access =
        parent->task && parent->task->TouchesStorage(storage);
    for (const auto &child : parent->children) {
      if (child.get() != path_child && child->TouchesStorage(storage)) {
        has_external_access = true;
        break;
      }
    }
    if (has_external_access) {
      first = i - 1;
      break;
    }
  }
  return {controls.begin() + first, controls.end()};
}

static bool TryComputeByteSpan(const BufferRegion &region,
                               const Map<Var, PrimExpr> &sub,
                               FreshenMutableReads &freshen,
                               arith::Analyzer &ana, PrimExpr *byte_min,
                               PrimExpr *byte_end, PrimExpr *is_empty) {
  const Buffer &buffer = region->buffer;
  // L0A/L0B/L0C fractal views depend on dynamic hardware pitches; keep them
  // conservative across distinct Buffer objects.
  if (IsL0ABuffer(buffer) || IsL0BBuffer(buffer) || IsL0CBuffer(buffer))
    return false;
  int total_bits = buffer->dtype.bits() * buffer->dtype.lanes();
  if (total_bits <= 0 || total_bits % 8 != 0)
    return false;
  int64_t elem_bytes = total_bits / 8;

  const Array<Range> &rng = region->region;
  const size_t ndim = buffer->shape.size();
  if (rng.size() != ndim)
    return false;

  Int64Promoter promoter;
  auto widen = [&](const PrimExpr &expr) {
    return cast(DataType::Int(64), promoter(expr));
  };

  std::vector<PrimExpr> strides(ndim);
  if (buffer->strides.empty()) {
    PrimExpr stride = IntImm(DataType::Int(64), 1);
    for (size_t i = ndim; i-- > 0;) {
      strides[i] = stride;
      PrimExpr dim = widen(freshen(Substitute(buffer->shape[i], sub)));
      if (!ana.CanProve(dim >= 0))
        return false;
      stride = stride * dim;
    }
  } else if (buffer->strides.size() == ndim) {
    for (size_t i = 0; i < ndim; ++i) {
      PrimExpr s = widen(freshen(Substitute(buffer->strides[i], sub)));
      if (!ana.CanProve(s >= 0))
        return false;
      strides[i] = s;
    }
  } else {
    return false;
  }

  PrimExpr base_offset =
      buffer->elem_offset.defined()
          ? widen(freshen(Substitute(buffer->elem_offset, sub)))
          : IntImm(DataType::Int(64), 0);
  PrimExpr lin_min = base_offset;
  PrimExpr lin_max = base_offset;
  PrimExpr empty = Bool(false);
  for (size_t i = 0; i < ndim; ++i) {
    PrimExpr r_min = widen(freshen(Substitute(rng[i]->min, sub)));
    PrimExpr r_ext = widen(freshen(Substitute(rng[i]->extent, sub)));
    empty = empty || (r_ext <= 0);
    lin_min = lin_min + r_min * strides[i];
    lin_max =
        lin_max + (r_min + r_ext - IntImm(DataType::Int(64), 1)) * strides[i];
  }
  PrimExpr width = IntImm(DataType::Int(64), elem_bytes);
  *byte_min = lin_min * width;
  *byte_end = (lin_max + IntImm(DataType::Int(64), 1)) * width;
  *is_empty = empty;
  return true;
}

static bool BufferViewMatches(const Buffer &query, const Buffer &entry) {
  if (query.same_as(entry))
    return true;
  if (!query->data.same_as(entry->data))
    return false;
  ffi::StructuralEqual eq;
  if (query->dtype == entry->dtype &&
      eq(query->elem_offset, entry->elem_offset) &&
      eq(query->shape, entry->shape)) {
    return true;
  }
  // Also match same-span byte reinterpret views (e.g., uint8 vs int8 on a 1D
  // arena ring) without confusing distinct sub-buffers on the same storage.
  if (query->dtype.bits() == entry->dtype.bits() &&
      query->dtype.lanes() == entry->dtype.lanes() &&
      eq(query->elem_offset, entry->elem_offset) &&
      eq(query->shape, entry->shape)) {
    return true;
  }
  return false;
}

int ResolveManualBufferVersions(
    const ffi::Optional<Var> &storage, const Buffer &lhs_buffer,
    const Buffer &rhs_buffer, const BufferVersionMap &manual_buffer_versions,
    const BufferViewVersionMap &manual_buffer_view_versions) {
  if (!storage.has_value())
    return 0;
  int storage_view_count = 0;
  bool has_nonzero_offset_view = false;
  int same_view_match = 0;
  for (const auto &[view_buf, num_versions] : manual_buffer_view_versions) {
    if (!view_buf->data.same_as(storage.value()))
      continue;
    ++storage_view_count;
    if (view_buf->elem_offset.defined() && !is_zero(view_buf->elem_offset))
      has_nonzero_offset_view = true;
    if (BufferViewMatches(lhs_buffer, view_buf) &&
        BufferViewMatches(rhs_buffer, view_buf)) {
      same_view_match = std::max(same_view_match, num_versions);
    }
  }
  if (same_view_match > 0)
    return same_view_match;
  // If this storage carries view-scoped manual ring annotations (nonzero offset
  // or multiple views on a shared arena), leave cross-view or unrelated-view
  // pairs unversioned (single-slot sync).
  if (storage_view_count > 1 || has_nonzero_offset_view)
    return 0;
  auto it = manual_buffer_versions.find(storage.value());
  return it == manual_buffer_versions.end() ? 0 : (*it).second;
}

bool RegionsMayConflict(const ConstrSet &a_ctx, const BufferRegion &a_region,
                        const ConstrSet &b_ctx, const BufferRegion &b_region,
                        ControlNode *loop, int offset,
                        size_t num_storage_owners,
                        const ConflictHintList &root_conflicts,
                        Optional<PrimExpr> a_pitch,
                        Optional<PrimExpr> b_pitch) {
  const bool cross = offset != 0;
  if (cross && loop == nullptr)
    return false;

  bool declared_no_conflict = false;
  for (const Any &entry : ActiveConflictHints(loop, root_conflicts)) {
    Array<Any> hint = Downcast<Array<Any>>(entry);
    bool is_conflict = IsConflictHint(hint);
    int64_t cross_code = Downcast<IntImm>(hint[2])->value;
    if (cross_code != -1 && (cross_code == 1) != cross)
      continue;
    bool matches = (HintOperandMatches(hint[0], a_region) &&
                    HintOperandMatches(hint[1], b_region)) ||
                   (HintOperandMatches(hint[0], b_region) &&
                    HintOperandMatches(hint[1], a_region));
    if (!matches)
      continue;
    if (is_conflict)
      return true;
    declared_no_conflict = true;
  }
  // A forced conflict wins if contradictory declarations match.
  if (declared_no_conflict)
    return false;

  if (!a_region->buffer->data.same_as(b_region->buffer->data))
    return false;

  const bool same_buffer = a_region->buffer.same_as(b_region->buffer);
  const Array<Range> &a_rng = a_region->region;
  const Array<Range> &b_rng = b_region->region;
  if (same_buffer && a_rng.size() != b_rng.size())
    return true; // shape mismatch — be safe

  arith::Analyzer ana;
  ana.z3_prover.SetRLimit(50000);
  Map<Var, PrimExpr> a_sub, b_sub;
  ConstrSet a_local_ctx = a_ctx;
  ConstrSet b_local_ctx = b_ctx;
  ConstrSet loop_ctx;
  // Scheduled tasks can define condition snapshots outside the constraint
  // visitor's Bind stack. Rename all variables written in the compared
  // iteration scope, including these otherwise-free predicates. Sharing one
  // predicate between producer and consumer would incorrectly make opposite
  // branches mutually exclusive across different iterations.
  auto seed_iteration_vars = [&](const ControlNode *scope) {
    for (const Var &var : scope->GetWriteVars()) {
      if (!a_sub.count(var))
        a_sub.Set(var, var.copy_with_suffix("_p"));
      if (!b_sub.count(var))
        b_sub.Set(var, var.copy_with_suffix("_c"));
    }
  };
  if (cross) {
    if (offset < 0) {
      std::vector<const ControlNode *> iteration_nest =
          num_storage_owners > 1
              ? loop->GetAncestorControls()
              : StorageIterationNest(loop, a_region->buffer->data);
      ICHECK(!iteration_nest.empty());
      seed_iteration_vars(iteration_nest.front());
      Var pivot_lv = iteration_nest.front()->control->loop_var;
      a_local_ctx = a_local_ctx.RenameFrom("_p", a_sub, pivot_lv);
      b_local_ctx = b_local_ctx.RenameFrom("_c", b_sub, pivot_lv);
      if (num_storage_owners <= 1) {
        PrimExpr different_iteration = Bool(false);
        for (const ControlNode *control : iteration_nest) {
          Var iteration = control->control->loop_var;
          PrimExpr p = Substitute(iteration, a_sub);
          PrimExpr c = Substitute(iteration, b_sub);
          different_iteration = different_iteration || (p != c);
        }
        loop_ctx.AddConstr(different_iteration);
      }
    } else {
      seed_iteration_vars(loop);
      Var iteration = loop->control->loop_var;
      a_local_ctx = a_local_ctx.RenameFrom("_p", a_sub, iteration);
      b_local_ctx = b_local_ctx.RenameFrom("_c", b_sub, iteration);
      PrimExpr p = Substitute(iteration, a_sub);
      PrimExpr c = Substitute(iteration, b_sub);
      PrimExpr step = loop->control->step.has_value()
                          ? cast(iteration.dtype(), loop->control->step.value())
                          : IntImm(iteration.dtype(), 1);
      loop_ctx.AddConstr(c == p + IntImm(iteration.dtype(), offset) * step);
    }
  }
  loop_ctx.Merge(a_local_ctx).Merge(b_local_ctx).Populate(ana);

  FreshenMutableReads freshen_a(FreshenMutableReads::Mode::kSnapshot);
  FreshenMutableReads freshen_b(FreshenMutableReads::Mode::kSnapshot);

  // Same underlying storage but distinct logical Buffer views (e.g. T.view or
  // offset-sliced arena buffers): project both footprints to 1D half-open byte
  // spans and prove disjointness via Analyzer + Z3. Fall back conservatively to
  // conflict if either view cannot be safely bounded.
  if (!same_buffer) {
    PrimExpr a_min_b, a_end_b, a_empty;
    PrimExpr b_min_b, b_end_b, b_empty;
    if (!TryComputeByteSpan(a_region, a_sub, freshen_a, ana, &a_min_b, &a_end_b,
                            &a_empty) ||
        !TryComputeByteSpan(b_region, b_sub, freshen_b, ana, &b_min_b, &b_end_b,
                            &b_empty)) {
      return true;
    }
    PrimExpr bytes_disjoint = ana.Simplify(
        a_empty || b_empty || (a_end_b <= b_min_b) || (b_end_b <= a_min_b));
    return !(ana.CanProve(bytes_disjoint) ||
             ana.z3_prover.CanProve(bytes_disjoint));
  }

  const size_t ndim = a_rng.size();
  size_t compared_dims = ndim;
  const Buffer &buffer = a_region->buffer;
  if (IsL0ABuffer(buffer) || IsL0BBuffer(buffer) || IsL0CBuffer(buffer)) {
    bool same_pitch = false;
    if (a_pitch.defined() && b_pitch.defined()) {
      PrimExpr equal = freshen_a(Substitute(a_pitch.value(), a_sub)) ==
                       freshen_b(Substitute(b_pitch.value(), b_sub));
      same_pitch = ana.CanProve(equal) || ana.z3_prover.CanProve(equal);
    }
    // L0 matrix regions may overlap unless their pitches are provably equal.
    if (!same_pitch)
      compared_dims = ndim > 2 ? ndim - 2 : 0;
  }
  PrimExpr any_dim_disjoint = Bool(false);
  Int64Promoter promoter;
  auto widen_index = [&](const PrimExpr &value) {
    return cast(DataType::Int(64), promoter(value));
  };
  for (size_t i = 0; i < compared_dims; ++i) {
    // Widen the arithmetic before forming endpoints. Casting a whole int32
    // expression hides min/max tail bounds from the arithmetic simplifier.
    PrimExpr a_min = widen_index(freshen_a(Substitute(a_rng[i]->min, a_sub)));
    PrimExpr a_extent =
        widen_index(freshen_a(Substitute(a_rng[i]->extent, a_sub)));
    PrimExpr b_min = widen_index(freshen_b(Substitute(b_rng[i]->min, b_sub)));
    PrimExpr b_extent =
        widen_index(freshen_b(Substitute(b_rng[i]->extent, b_sub)));
    // A half-open endpoint can exceed the int32 index range by one even
    // for an ordinary single-element access.
    PrimExpr a_end = a_min + a_extent;
    PrimExpr b_end = b_min + b_extent;
    any_dim_disjoint = any_dim_disjoint || (a_extent <= 0) || (b_extent <= 0) ||
                       (a_end <= b_min) || (b_end <= a_min);
  }
  any_dim_disjoint = ana.Simplify(any_dim_disjoint);
  // Raw Z3 as a fallback catches the infeasible-context case that Analyzer's
  // constant-fold short-circuit misses.
  return !(ana.CanProve(any_dim_disjoint) ||
           ana.z3_prover.CanProve(any_dim_disjoint));
}

std::vector<DepInfo>
AnalyzeDependencies(std::vector<IRStructure *> nodes, ControlNode *loop,
                    const BufferVersionMap &manual_buffer_versions,
                    const MultiBufferOwnerMap &multi_buffer_owners,
                    DependencyCache *dependency_cache,
                    const ConflictHintList &root_conflicts,
                    const BufferViewVersionMap &manual_buffer_view_versions) {
  DependencyCache local_cache;
  DependencyCache &cache = dependency_cache ? *dependency_cache : local_cache;
  if (loop) {
    auto cache_it = cache.find(loop);
    if (cache_it != cache.end())
      return cache_it->second;
    std::stable_sort(nodes.begin(), nodes.end(),
                     [](const IRStructure *lhs, const IRStructure *rhs) {
                       return lhs->GetStage() < rhs->GetStage();
                     });
  }

  const size_t n = nodes.size();
  std::vector<DepInfo> deps;

  struct RegionAccess {
    TaskNode *task;
    BufferRegion region;
  };
  struct NodeAccesses {
    std::vector<RegionAccess> reads;
    std::vector<RegionAccess> writes;
    std::vector<TaskNode *> tasks;
  };
  std::vector<NodeAccesses> accesses(n);
  std::unordered_map<const TaskNode *, TaskMemoryOrderInfo> order_info;
  std::unordered_set<int64_t> consumed_tokens;
  for (size_t i = 0; i < n; ++i) {
    CollectAllTaskNodes(nodes[i], accesses[i].tasks);
    for (TaskNode *task : accesses[i].tasks) {
      TaskMemoryOrderInfo info = InspectTaskMemoryOrder(task);
      for (int64_t tok : info.consumed_token_ids)
        consumed_tokens.insert(tok);
      order_info.emplace(task, std::move(info));
      for (const BufferRegion &region : task->GetReadRegions())
        accesses[i].reads.push_back({task, region});
      for (const BufferRegion &region : task->GetWriteRegions())
        accesses[i].writes.push_back({task, region});
    }
  }

  std::function<void(IRStructure *, CoveredDependencyMap &)>
      collect_subtree_deps = [&](IRStructure *node, CoveredDependencyMap &out) {
        if (!node || !node->IsControl())
          return;
        auto *ctrl = static_cast<ControlNode *>(node);
        std::vector<IRStructure *> children;
        for (const auto &child : ctrl->children)
          children.push_back(child.get());
        auto child_deps = AnalyzeDependencies(
            children, ctrl, manual_buffer_versions, multi_buffer_owners, &cache,
            root_conflicts, manual_buffer_view_versions);
        for (const auto &cdep : child_deps) {
          auto &covered_pairs = out[cdep.storage];
          covered_pairs.insert(cdep.task_pairs.begin(), cdep.task_pairs.end());
        }
        for (auto *child : children)
          collect_subtree_deps(child, out);
      };
  auto subtree_covered = [&](IRStructure *node) {
    CoveredDependencyMap covered;
    collect_subtree_deps(node, covered);
    return covered;
  };

  auto get_manual_versions = [&](const ffi::Optional<Var> &storage,
                                 const Buffer &lhs_buf, const Buffer &rhs_buf) {
    return ResolveManualBufferVersions(storage, lhs_buf, rhs_buf,
                                       manual_buffer_versions,
                                       manual_buffer_view_versions);
  };
  auto get_num_storage_owners =
      [&](const ffi::Optional<Var> &storage) -> size_t {
    if (loop == nullptr || !storage.has_value())
      return 0;
    auto owners = multi_buffer_owners.find(storage.value());
    if (owners == multi_buffer_owners.end() ||
        std::find(owners->second.begin(), owners->second.end(), loop) ==
            owners->second.end()) {
      return 0;
    }
    return owners->second.size();
  };
  auto find_owner = [](const std::vector<ControlNode *> &owners,
                       const TaskNode *task) -> ControlNode * {
    ControlNode *result = nullptr;
    for (ControlNode *owner : owners) {
      if (!task->IsWithin(owner))
        continue;
      // Nested owners deliberately remain data dependencies here;
      // PrepareMultiBuffer diagnoses their overlapping ownership.
      if (result != nullptr)
        return nullptr;
      result = owner;
    }
    return result;
  };
  auto is_owner_exclusion = [&](const ffi::Optional<Var> &storage,
                                const TaskNode *lhs, const TaskNode *rhs) {
    if (!storage.has_value())
      return false;
    auto owners = multi_buffer_owners.find(storage.value());
    if (owners == multi_buffer_owners.end() || owners->second.size() <= 1)
      return false;
    ControlNode *lhs_owner = find_owner(owners->second, lhs);
    ControlNode *rhs_owner = find_owner(owners->second, rhs);
    return lhs_owner != nullptr && rhs_owner != nullptr &&
           lhs_owner != rhs_owner;
  };

  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) {
      if (loop == nullptr && i >= j)
        continue;
      struct PendingDependency {
        ffi::Optional<Var> storage;
        int distance;
        DependencyKind kind;
        std::set<DependencyTaskPair> task_pairs;
      };
      std::vector<PendingDependency> pending;

      auto add_pair = [&](const ffi::Optional<Var> &storage, int distance,
                          TaskNode *producer, TaskNode *consumer,
                          DependencyKind kind = DependencyKind::kData) {
        auto existing = std::find_if(
            pending.begin(), pending.end(), [&](const PendingDependency &dep) {
              return dep.storage.same_as(storage) && dep.distance == distance &&
                     dep.kind == kind;
            });
        if (existing == pending.end()) {
          pending.push_back({storage, distance, kind, {}});
          existing = std::prev(pending.end());
        }
        existing->task_pairs.emplace(producer, consumer);
      };

      auto consider = [&](const std::vector<RegionAccess> &lhs_accesses,
                          const std::vector<RegionAccess> &rhs_accesses,
                          bool skip_consume_token_target) {
        for (const RegionAccess &lhs : lhs_accesses) {
          for (const RegionAccess &rhs : rhs_accesses) {
            if (skip_consume_token_target &&
                order_info[rhs.task].is_consume_token) {
              continue;
            }
            if (IsSharedBuffer(lhs.region->buffer) &&
                IsSharedBuffer(rhs.region->buffer)) {
              // A common UB offset (e.g. a hardware dual-copy destination)
              // still names different physical memory on the two AIVs.
              auto local_sid = [](const TaskNode *task) -> std::optional<int> {
                if (IsVectorCore(task->GetCoreMask()))
                  return VectorSid(task->GetCoreMask());
                return GetTaskSubcore(task->stmt);
              };
              auto lhs_sid = local_sid(lhs.task), rhs_sid = local_sid(rhs.task);
              if (lhs_sid && rhs_sid && *lhs_sid != *rhs_sid)
                continue;
            }
            const Var &lhs_storage = lhs.region->buffer->data;
            const Var &rhs_storage = rhs.region->buffer->data;
            ffi::Optional<Var> storage;
            if (lhs_storage.same_as(rhs_storage))
              storage = lhs_storage;
            bool owner_exclusion =
                is_owner_exclusion(storage, lhs.task, rhs.task);
            // The i<j visit sees every cross-owner write/read, write/write,
            // and read/write conflict once. Such conflicts are undirected:
            // the scheduler chooses one physical owner order.
            if (owner_exclusion && i >= j)
              continue;
            int manual_versions = get_manual_versions(
                storage, lhs.region->buffer, rhs.region->buffer);
            if (manual_versions && !owner_exclusion) {
              bool found = false;
              for (int d = (i < j ? 0 : 1); d <= manual_versions; ++d) {
                if (RegionsMayConflict(lhs.task->outer_ctx, lhs.region,
                                       rhs.task->outer_ctx, rhs.region, loop, d,
                                       /*num_storage_owners=*/0, root_conflicts,
                                       lhs.task->GetL0Pitch(lhs_storage),
                                       rhs.task->GetL0Pitch(rhs_storage))) {
                  add_pair(storage, d, lhs.task, rhs.task);
                  found = true;
                  break;
                }
              }
              // A sub-sampled manual ring (e.g., scale_page = (k // 8) % 2)
              // can reuse a slot at distance > manual_versions. Fall back to a
              // general cross-iteration check so that WAR/RAW hazards beyond
              // manual_versions are never silently dropped; clamping distance
              // to manual_versions preserves N-deep pipelining while remaining
              // strictly stronger than the true conflict distance.
              if (!found && loop != nullptr &&
                  RegionsMayConflict(lhs.task->outer_ctx, lhs.region,
                                     rhs.task->outer_ctx, rhs.region, loop,
                                     /*offset=*/-1, /*num_storage_owners=*/0,
                                     root_conflicts,
                                     lhs.task->GetL0Pitch(lhs_storage),
                                     rhs.task->GetL0Pitch(rhs_storage))) {
                add_pair(storage, manual_versions, lhs.task, rhs.task);
              }
              continue;
            }
            for (int distance : {0, -1}) {
              if (distance == 0 && i >= j)
                continue;
              if (distance < 0 && loop == nullptr)
                continue;
              if (RegionsMayConflict(lhs.task->outer_ctx, lhs.region,
                                     rhs.task->outer_ctx, rhs.region, loop,
                                     distance, get_num_storage_owners(storage),
                                     root_conflicts,
                                     lhs.task->GetL0Pitch(lhs_storage),
                                     rhs.task->GetL0Pitch(rhs_storage))) {
                add_pair(storage, owner_exclusion ? 0 : distance, lhs.task,
                         rhs.task,
                         owner_exclusion ? DependencyKind::kOwnerExclusion
                                         : DependencyKind::kData);
                break;
              }
            }
          }
        }
      };
      consider(accesses[i].writes, accesses[j].reads, false);
      consider(accesses[i].writes, accesses[j].writes, true);
      consider(accesses[i].reads, accesses[j].writes, true);

      // One-way Acquire / Release boundaries (same-iteration program order i <
      // j).
      if (i < j) {
        // Default Acquire: wait_until whose token is NOT consumed via
        // T.consume_token orders subsequent GM reads without blocking earlier
        // prefetches.
        for (TaskNode *lhs_task : accesses[i].tasks) {
          const TaskMemoryOrderInfo &lhs_info = order_info[lhs_task];
          if (!lhs_info.is_acquire)
            continue;
          if (lhs_info.acquire_token_id.has_value() &&
              consumed_tokens.count(lhs_info.acquire_token_id.value())) {
            continue;
          }
          for (const RegionAccess &rhs : accesses[j].reads) {
            if (!IsGlobalBuffer(rhs.region->buffer))
              continue;
            if (order_info[rhs.task].is_acquire)
              continue;
            add_pair(ffi::Optional<Var>(), /*distance=*/0, lhs_task, rhs.task);
          }
        }
        // Release: atomic_store/atomic_add(release) waits for earlier GM writes
        // without blocking subsequent unrelated work.
        for (TaskNode *rhs_task : accesses[j].tasks) {
          if (!order_info[rhs_task].is_release)
            continue;
          for (const RegionAccess &lhs : accesses[i].writes) {
            if (!IsGlobalBuffer(lhs.region->buffer))
              continue;
            if (order_info[lhs.task].is_consume_token)
              continue;
            add_pair(ffi::Optional<Var>(), /*distance=*/0, lhs.task, rhs_task);
          }
        }
      }

      if (i == j && nodes[i]->IsControl()) {
        CoveredDependencyMap covered = subtree_covered(nodes[i]);
        for (PendingDependency &dep : pending) {
          auto covered_it = covered.find(dep.storage);
          if (covered_it == covered.end())
            continue;
          for (auto it = dep.task_pairs.begin(); it != dep.task_pairs.end();) {
            if (covered_it->second.count(*it)) {
              it = dep.task_pairs.erase(it);
            } else {
              ++it;
            }
          }
        }
      }

      for (PendingDependency &dep : pending) {
        if (dep.task_pairs.empty())
          continue;
        deps.push_back({nodes[i], nodes[j], std::move(dep.storage),
                        std::vector<DependencyTaskPair>(dep.task_pairs.begin(),
                                                        dep.task_pairs.end()),
                        dep.distance, dep.kind});
      }
    }
  }
  if (loop)
    cache.emplace(loop, deps);
  return deps;
}

} // namespace ascend
} // namespace tl
} // namespace tvm
