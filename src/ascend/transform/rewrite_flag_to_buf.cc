/*!
 * \file rewrite_flag_to_buf.cc
 * \brief Normalize each hard_event's synchronization into the 8-slot flag
 * namespace, spilling excess blocks to the shared asc_lock/asc_unlock mutex
 * pool.
 *
 * A set_flag/wait_flag event-pair (hard_event) owns only 8 event_id slots. A
 * sparse layout may use at most 8 slots while still containing an out-of-range
 * id, so every such layout is compacted into [0,8). When a hard_event's sync
 * points need more than 8 slots in total, some must spill to the shared 32-slot
 * asc_lock/asc_unlock mutex pool. To waste as few flag slots as possible, we
 * treat each sync point as an indivisible block (a contiguous event_id range of
 * size = its version count, since a dynamic event_id = iter%nv + base cannot be
 * split across the 8-boundary at runtime) and run a 0/1 knapsack (capacity 8)
 * per hard_event: the subset of blocks that fills the 8 flag slots best is KEPT
 * as set_flag/wait_flag (renumbered into [0,8)); the rest SPILL to the mutex
 * pool.
 *
 * Spill lowering (hard_event = "PROD_CONS", split at '_'):
 *   set_flag<PROD_CONS>(id):  asc_lock(PIPE_PROD, buf, ASC_LOCK_NON_BLOCK);
 *                             asc_unlock(PIPE_PROD, buf, ASC_LOCK_NON_BLOCK);
 *   wait_flag<PROD_CONS>(id): asc_lock(PIPE_CONS, buf, ASC_LOCK_BLOCK);
 *                             asc_unlock(PIPE_CONS, buf, ASC_LOCK_BLOCK);
 *
 * A hard_event whose sync points are already within [0,8) is unchanged. A
 * sparse hard_event with at most 8 live slots but an out-of-range id is
 * compacted without spilling.
 *
 * Must run after InferBufferAliases for manual schedules, because that pass
 * relies on set_flag/wait_flag as liveness-graph anchors and cannot model
 * asc_lock/asc_unlock. The standard pipeline places this after
 * MergeUBAllocations.
 */

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <array>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "ascend/op/builtin.h"
#include "transform/common/constr_visitor.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

// Total shared asc_lock/asc_unlock mutex slots available on the hardware.
constexpr int kMaxBufId = 32;

// Number of event_id slots a single set_flag/wait_flag event-pair supports.
constexpr int kFlagSlotsPerPair = 8;

// gemm_l1 / blockscaled_gemm_l1 templates hold a 2-slot double-buffer window
// [buf_offset, buf_offset+1] in the mutex pool (see src/tl_templates/ascend/
// gemm.h, sk & 1). Spilled flags must not reuse those slots.
constexpr int kGemmL1BufSlots = 2;

// Arg index of the buf_offset operand in each gemm_l1 intrinsic call.
constexpr int kGemmL1BufOffsetArg = 10;
constexpr int kBlockscaledGemmL1BufOffsetArg = 14;

// Split "PROD_CONS" -> {"PIPE_PROD", "PIPE_CONS"}.
std::pair<std::string, std::string> SplitHardEvent(const std::string &he) {
  size_t pos = he.find('_');
  ICHECK(pos != std::string::npos)
      << "RewriteFlagToBuf: malformed hard_event '" << he << "'";
  return {"PIPE_" + he.substr(0, pos), "PIPE_" + he.substr(pos + 1)};
}

std::optional<std::string> GetFlagHardEvent(const CallNode *call) {
  if (call == nullptr)
    return std::nullopt;
  if (!call->op.same_as(ascend_set_flag()) &&
      !call->op.same_as(ascend_wait_flag()))
    return std::nullopt;
  ICHECK_EQ(call->args.size(), 2u)
      << "RewriteFlagToBuf: set_flag/wait_flag expects 2 args";
  const auto *he = call->args[0].as<StringImmNode>();
  ICHECK(he) << "RewriteFlagToBuf: hard_event arg must be a StringImm";
  return std::string(he->value);
}

// A sync-point block: a contiguous [lo, hi] range of event_ids that must be
// placed together (all in flags, or all in the mutex pool).
struct Block {
  int64_t lo;
  int64_t hi;
  int64_t size() const { return hi - lo + 1; }
};

// Resolution for one block: whether it stays as flags, and the delta to add to
// the original event_id (new_id = event_id + delta).
struct BlockAssign {
  int64_t lo;
  int64_t hi;
  bool kept;
  int64_t delta;
};

using EventIdBounds = std::pair<int64_t, int64_t>;

// Physical execution domains with independent 8-slot flag namespaces and
// independent 32-slot asc_lock/asc_unlock mutex pools on Ascend dav-3510.
enum class CoreDomain : int {
  kDefault = 0,
  kCube = 1,
  kVector = 2,
  kVector0 = 3,
  kVector1 = 4,
  kCount = 5,
};

constexpr size_t kNumCoreDomains = static_cast<size_t>(CoreDomain::kCount);

const char *CoreDomainName(CoreDomain domain) {
  switch (domain) {
  case CoreDomain::kDefault:
    return "default";
  case CoreDomain::kCube:
    return "CUBE";
  case CoreDomain::kVector:
    return "VECTOR";
  case CoreDomain::kVector0:
    return "AIV0";
  case CoreDomain::kVector1:
    return "AIV1";
  case CoreDomain::kCount:
    break;
  }
  return "unknown";
}

struct FlagCallSite {
  CoreDomain domain;
  EventIdBounds range;
};

using FlagCallSites =
    std::unordered_map<const CallNode *, std::vector<FlagCallSite>>;

// Compute the bounded [min, max] range of event_id using an analyzer already
// populated with the current lexical ConstrSet.
EventIdBounds EventIdRange(arith::Analyzer &analyzer, const std::string &he,
                           const PrimExpr &event_id) {
  arith::ConstIntBound bound = analyzer.const_int_bound(event_id);
  ICHECK(bound->min_value != arith::ConstIntBound::kNegInf &&
         bound->max_value != arith::ConstIntBound::kPosInf)
      << "RewriteFlagToBuf: cannot bound event_id for hard_event '" << he
      << "'";
  ICHECK_GE(bound->min_value, 0)
      << "RewriteFlagToBuf: negative event_id for hard_event '" << he << "'";
  return {bound->min_value, bound->max_value};
}

// Phase A: collect, per physical core domain and hard_event, the raw event_id
// ranges of every flag call. Also tracks the highest buf_id reserved by
// gemm_l1 intrinsics per domain so spilled flags start allocating past them.
class FlagUsageCollector : public ConstrVisitor {
public:
  struct DomainUsage {
    std::unordered_map<std::string, std::vector<EventIdBounds>> ranges;
    std::vector<std::string> order; // first-encounter order
    // Highest buf_id reserved by gemm_l1 + 1 (0 if no gemm_l1 present).
    int64_t reserved_hwm = 0;
  };

  DomainUsage domains[kNumCoreDomains];
  // Preserve the exact domain and range proven at each call site so Phase B
  // does not repeat the analysis in a different traversal context.
  FlagCallSites call_sites;

  void VisitStmt_(const SBlockNode *op) final {
    CoreDomain saved = current_domain_;
    if (op->name_hint == "CUBE") {
      current_domain_ = CoreDomain::kCube;
    } else if (op->name_hint == "VECTOR") {
      current_domain_ = CoreDomain::kVector;
    }
    ConstrVisitor::VisitStmt_(op);
    current_domain_ = saved;
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      if (const auto *iv = op->node.as<IterVarNode>();
          iv != nullptr && iv->thread_tag == "cthread" &&
          is_const_int(op->value, 2)) {
        cthread_vars_.push_back(iv->var);
        ConstrVisitor::VisitStmt_(op);
        cthread_vars_.pop_back();
        return;
      }
    }
    ConstrVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const CallNode *op) final {
    if (std::optional<std::string> he = GetFlagHardEvent(op)) {
      arith::Analyzer analyzer;
      GetConstrSet().Populate(analyzer);
      CoreDomain domain = ResolveDomain(analyzer);
      EventIdBounds range = EventIdRange(analyzer, *he, op->args[1]);
      call_sites[op].push_back(FlagCallSite{domain, range});
      DomainUsage &usage = domains[static_cast<size_t>(domain)];
      auto it = usage.ranges.find(*he);
      if (it == usage.ranges.end()) {
        usage.order.push_back(*he);
        usage.ranges[*he] = {range};
      } else {
        it->second.push_back(range);
      }
    } else {
      ReserveGemmL1Bufs(op);
    }
    ConstrVisitor::VisitExpr_(op);
  }

private:
  CoreDomain ResolveDomain(arith::Analyzer &analyzer) const {
    if (current_domain_ != CoreDomain::kVector || cthread_vars_.empty()) {
      return current_domain_;
    }
    const Var &sid = cthread_vars_.back();
    PrimExpr zero = IntImm(sid.dtype(), 0);
    PrimExpr one = IntImm(sid.dtype(), 1);
    if (analyzer.CanProve(sid == zero) || analyzer.CanProve(sid != one)) {
      return CoreDomain::kVector0;
    }
    if (analyzer.CanProve(sid == one) || analyzer.CanProve(sid != zero)) {
      return CoreDomain::kVector1;
    }
    return CoreDomain::kVector;
  }

  // gemm_l1 templates internally occupy buf_ids [buf_offset, buf_offset+1].
  void ReserveGemmL1Bufs(const CallNode *op) {
    int arg_idx;
    if (op->op.same_as(ascend_gemm_l1())) {
      arg_idx = kGemmL1BufOffsetArg;
    } else if (op->op.same_as(ascend_blockscaled_gemm_l1())) {
      arg_idx = kBlockscaledGemmL1BufOffsetArg;
    } else {
      return;
    }
    ICHECK_LT(static_cast<size_t>(arg_idx), op->args.size())
        << "RewriteFlagToBuf: gemm_l1 call missing buf_offset arg";
    const auto *off = op->args[arg_idx].as<IntImmNode>();
    ICHECK(off) << "RewriteFlagToBuf: gemm_l1 buf_offset must be a constant";
    DomainUsage &usage = domains[static_cast<size_t>(current_domain_)];
    usage.reserved_hwm =
        std::max(usage.reserved_hwm, off->value + kGemmL1BufSlots);
  }

  CoreDomain current_domain_ = CoreDomain::kDefault;
  std::vector<Var> cthread_vars_;
};

// Coalesce raw ranges into sync-point blocks: merge only overlapping/contained
// ranges (a block absorbs its point-priming ids); adjacent-disjoint ranges
// (e.g. [0,3] and [4,7]) stay as separate sync points.
std::vector<Block>
CoalesceBlocks(std::vector<std::pair<int64_t, int64_t>> ranges) {
  std::sort(ranges.begin(), ranges.end());
  std::vector<Block> blocks;
  for (const auto &r : ranges) {
    if (!blocks.empty() && r.first <= blocks.back().hi) {
      blocks.back().hi = std::max(blocks.back().hi, r.second);
    } else {
      blocks.push_back(Block{r.first, r.second});
    }
  }
  return blocks;
}

// 0/1 knapsack (capacity kFlagSlotsPerPair): pick the subset of blocks whose
// total size is maximal but <= capacity. Returns a keep-flag per block.
std::vector<bool> KnapsackKeep(const std::vector<Block> &blocks) {
  const int cap = kFlagSlotsPerPair;
  int n = static_cast<int>(blocks.size());
  // parent[w] = index of the block added to first reach subset-sum w (-1 = the
  // empty base); prev_sum[w] = the sum before adding it.
  std::vector<int> parent(cap + 1, -2);
  std::vector<int> prev_sum(cap + 1, -1);
  parent[0] = -1;
  for (int i = 0; i < n; ++i) {
    int wi = static_cast<int>(blocks[i].size());
    if (wi > cap)
      continue; // a block larger than the flag budget can never be kept.
    for (int w = cap; w >= wi; --w) {
      if (parent[w] == -2 && parent[w - wi] != -2) {
        parent[w] = i;
        prev_sum[w] = w - wi;
      }
    }
  }
  int best_w = 0;
  for (int w = cap; w >= 0; --w) {
    if (parent[w] != -2) {
      best_w = w;
      break;
    }
  }
  std::vector<bool> kept(n, false);
  for (int w = best_w; w > 0;) {
    int i = parent[w];
    kept[i] = true;
    w = prev_sum[w];
  }
  return kept;
}

using DomainAssignMap =
    std::array<std::unordered_map<std::string, std::vector<BlockAssign>>,
               kNumCoreDomains>;

// Phase B: rewrite each flag call per its domain's block assignment.
class FlagToBufRewriter : public StmtExprMutator {
public:
  explicit FlagToBufRewriter(DomainAssignMap assign, FlagCallSites call_sites)
      : assign_(std::move(assign)), call_sites_(std::move(call_sites)) {}

  Stmt VisitStmt_(const EvaluateNode *op) final {
    const auto *call = op->value.as<CallNode>();
    if (call == nullptr)
      return StmtExprMutator::VisitStmt_(op);
    bool is_set = call->op.same_as(ascend_set_flag());
    bool is_wait = call->op.same_as(ascend_wait_flag());
    if (!is_set && !is_wait)
      return StmtExprMutator::VisitStmt_(op);

    auto site_it = call_sites_.find(call);
    ICHECK(site_it != call_sites_.end())
        << "RewriteFlagToBuf: missing collected site for flag call";
    size_t &site_index = call_site_indices_[call];
    ICHECK_LT(site_index, site_it->second.size())
        << "RewriteFlagToBuf: exhausted collected sites for flag call";
    const FlagCallSite &site = site_it->second[site_index++];

    const std::string &he = Downcast<StringImm>(call->args[0])->value;
    const auto &domain_assign = assign_[static_cast<size_t>(site.domain)];
    auto it = domain_assign.find(he);
    // hard_events that fit within 8 flag slots in this core domain are
    // untouched.
    if (it == domain_assign.end())
      return StmtExprMutator::VisitStmt_(op);

    PrimExpr event_id = call->args[1];
    const EventIdBounds &range = site.range;
    const BlockAssign *b = nullptr;
    for (const auto &ba : it->second) {
      if (ba.lo <= range.first && range.second <= ba.hi) {
        b = &ba;
        break;
      }
    }
    ICHECK(b != nullptr) << "RewriteFlagToBuf: event_id range [" << range.first
                         << "," << range.second
                         << "] not covered by any block for '" << he
                         << "' in domain " << CoreDomainName(site.domain);

    PrimExpr new_id = b->delta == 0
                          ? event_id
                          : event_id + IntImm(event_id.dtype(), b->delta);

    if (b->kept) {
      // Stay as a flag, only renumbered into [0,8).
      Op op_id = is_set ? ascend_set_flag() : ascend_wait_flag();
      return Evaluate(Call(DataType::Handle(), op_id, {StringImm(he), new_id}));
    }
    // Spill to the mutex pool as a back-to-back asc_lock/asc_unlock pair.
    auto pipes = SplitHardEvent(he);
    std::string pipe = is_set ? pipes.first : pipes.second;
    int mode = is_set ? 1 : 0;
    return SeqStmt({MakeBufOp(ascend_get_buf(), pipe, new_id, mode),
                    MakeBufOp(ascend_rls_buf(), pipe, new_id, mode)});
  }

private:
  static Stmt MakeBufOp(const Op &op, const std::string &pipe,
                        const PrimExpr &buf_id, int mode) {
    return Evaluate(
        Call(DataType::Handle(), op,
             {StringImm(pipe), buf_id, IntImm(DataType::Int(32), mode)}));
  }

  DomainAssignMap assign_;
  FlagCallSites call_sites_;
  std::unordered_map<const CallNode *, size_t> call_site_indices_;
};

PrimFunc RewriteFlagToBufFn(PrimFunc f) {
  FlagUsageCollector collector;
  collector(f->body);

  bool any_flags = false;
  for (size_t i = 0; i < kNumCoreDomains; ++i) {
    if (!collector.domains[i].order.empty()) {
      any_flags = true;
      break;
    }
  }
  if (!any_flags)
    return f;

  // Collapse subcore/core domains conservatively if flags appear outside their
  // physical split (e.g. unsplit VECTOR flags shared by AIV0 and AIV1, or
  // flags outside CUBE/VECTOR).
  const bool has_default =
      !collector.domains[static_cast<size_t>(CoreDomain::kDefault)]
           .order.empty();
  const bool has_unsplit_vector =
      !collector.domains[static_cast<size_t>(CoreDomain::kVector)]
           .order.empty();
  auto effective_domain = [&](CoreDomain d) -> CoreDomain {
    if (has_default)
      return CoreDomain::kDefault;
    if (has_unsplit_vector &&
        (d == CoreDomain::kVector0 || d == CoreDomain::kVector1)) {
      return CoreDomain::kVector;
    }
    return d;
  };

  FlagUsageCollector::DomainUsage merged[kNumCoreDomains];
  for (size_t i = 0; i < kNumCoreDomains; ++i) {
    CoreDomain src_domain = static_cast<CoreDomain>(i);
    CoreDomain dst_domain = effective_domain(src_domain);
    const auto &src = collector.domains[i];
    auto &dst = merged[static_cast<size_t>(dst_domain)];
    dst.reserved_hwm = std::max(dst.reserved_hwm, src.reserved_hwm);
    for (const std::string &he : src.order) {
      auto it = dst.ranges.find(he);
      if (it == dst.ranges.end()) {
        dst.order.push_back(he);
        dst.ranges[he] = src.ranges.at(he);
      } else {
        const auto &src_ranges = src.ranges.at(he);
        it->second.insert(it->second.end(), src_ranges.begin(),
                          src_ranges.end());
      }
    }
  }
  if (!has_default) {
    int64_t default_hwm =
        collector.domains[static_cast<size_t>(CoreDomain::kDefault)]
            .reserved_hwm;
    if (default_hwm > 0) {
      auto &cube = merged[static_cast<size_t>(CoreDomain::kCube)];
      cube.reserved_hwm = std::max(cube.reserved_hwm, default_hwm);
    }
  }
  for (auto &[_, sites] : collector.call_sites) {
    for (FlagCallSite &site : sites) {
      site.domain = effective_domain(site.domain);
    }
  }

  DomainAssignMap assign;
  bool any_rewrite = false;
  for (size_t d = 0; d < kNumCoreDomains; ++d) {
    auto &usage = merged[d];
    if (usage.order.empty())
      continue;
    CoreDomain domain = static_cast<CoreDomain>(d);
    // Start spilled buf_id allocation past the slots gemm_l1 reserves on this
    // physical core.
    int mutex_running = static_cast<int>(usage.reserved_hwm);
    bool has_spill = false;
    std::ostringstream layout;
    for (const std::string &he : usage.order) {
      std::vector<Block> blocks = CoalesceBlocks(usage.ranges[he]);
      int64_t total = 0;
      bool already_legal = true;
      for (const auto &b : blocks) {
        total += b.size();
        already_legal &= b.hi < kFlagSlotsPerPair;
      }
      if (total <= kFlagSlotsPerPair && already_legal)
        continue; // Already fits in the physical flag namespace.

      // A sparse out-of-range layout that still fits in 8 slots only needs
      // compaction. Use knapsack selection only when capacity is truly
      // exceeded.
      std::vector<bool> kept = total <= kFlagSlotsPerPair
                                   ? std::vector<bool>(blocks.size(), true)
                                   : KnapsackKeep(blocks);
      std::vector<BlockAssign> he_assign;
      int flag_running = 0;
      for (size_t i = 0; i < blocks.size(); ++i) {
        const Block &b = blocks[i];
        if (kept[i]) {
          ICHECK_LE(static_cast<int64_t>(flag_running) + b.size(),
                    static_cast<int64_t>(kFlagSlotsPerPair))
              << "RewriteFlagToBuf: compacted flag range exceeds [0,8) for '"
              << he << "' in domain " << CoreDomainName(domain);
          he_assign.push_back(
              BlockAssign{b.lo, b.hi, true, flag_running - b.lo});
          flag_running += static_cast<int>(b.size());
        } else {
          has_spill = true;
          he_assign.push_back(
              BlockAssign{b.lo, b.hi, false, mutex_running - b.lo});
          layout << "\n  " << he << ": event_id[" << b.lo << ".." << b.hi
                 << "] -> buf_id[" << mutex_running << ".."
                 << (mutex_running + b.size() - 1) << "]";
          mutex_running += static_cast<int>(b.size());
        }
      }
      assign[d][he] = std::move(he_assign);
      any_rewrite = true;
    }
    if (has_spill) {
      ICHECK_LE(mutex_running, kMaxBufId)
          << "RewriteFlagToBuf: total spilled mutex slots (" << mutex_running
          << ") exceed the shared pool of " << kMaxBufId << " in domain "
          << CoreDomainName(domain) << "." << layout.str();
    }
  }

  if (!any_rewrite)
    return f; // Nothing needs compaction or spilling.

  FlagToBufRewriter rewriter(std::move(assign),
                             std::move(collector.call_sites));
  f.CopyOnWrite()->body = rewriter(f->body);
  return f;
}

} // namespace

using namespace tirx::transform;

tvm::transform::Pass RewriteFlagToBuf() {
  auto pass_func = [=](PrimFunc f, const IRModule &m, const PassContext &ctx) {
    return RewriteFlagToBufFn(f);
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.RewriteFlagToBuf", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.RewriteFlagToBuf", RewriteFlagToBuf);
}

} // namespace tl
} // namespace tvm
